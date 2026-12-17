"""Notebook-facing controller API: prepare, train (2 GPUs), build selection, benchmark (2 GPUs), report, bundle."""
from pathlib import Path
from internvl_benchmark.store import atomic_json, identity, read_json
from internvl_router import stage
from internvl_router.config import TEST_COUNT
from internvl_router.state import read_run
from .config import (LOSSES, OUTPUTS, RANK, ROUTER_POOLS, SCHEMA, TARGET_MEAN_K, WEIGHT_ALPHA, eval_batch, micro_batch, validate_router_pools,
                     validate_target_mean_k, validate_weight_alpha, variant)
from .layer import LAYER, QUERY, SELECTION, LayerReader
from . import prepare as reg_prepare
from .state import execution_identity, read_reg_run

TRAIN_MODULE = 'internvl_router_reg.train_worker'
BENCH_MODULE = 'internvl_router_reg.bench_worker'


def _root(path):
    path = Path(path)
    return (path.parent if path.name in ('run.json', 'reg_run.json') else path).resolve()


def prepare(output, *, target_mean_k=TARGET_MEAN_K, weight_alpha=WEIGHT_ALPHA, router_pools=ROUTER_POOLS, **options):
    """Preparation (`internvl_router_reg.prepare.prepare`, every option passes through), then the regression run identity.

    `weight_alpha`: loss weights w = 1 + alpha*d (0 = unweighted). `router_pools`: router input pools to train per loss, the
    prepared POOL first, optionally 1 (read from the cache); each loss benchmarks the pool with the lowest weighted val MSE."""
    target = validate_target_mean_k(target_mean_k)
    alpha = validate_weight_alpha(weight_alpha)
    prepared_pool = options.get('pool', reg_prepare.DEFAULTS['pool'])
    pools = validate_router_pools(router_pools, prepared_pool)
    base_path = reg_prepare.prepare(output, **options)
    root = Path(base_path).resolve().parent
    base = read_run(root)
    if base['policy']['pool'] != prepared_pool:
        raise ValueError('Prepared POOL differs from the requested one')
    policy = dict(recipe=base['policy']['recipe'], target_mean_k=target, losses=list(LOSSES), outputs=OUTPUTS,
                  bench_batch=base['policy']['bench_batch'], test_count=base['policy']['test_count'], cells=base['policy']['cells'],
                  target='d_k = 1 - min(exp(-dNLL_k), 1) for K = 8..512', selection='argmax_k (1 - d_hat_k) - lambda * llm_prefill_tflops_k',
                  ranking=dict(layer=LAYER, query=QUERY, method=SELECTION),
                  lambda_calibration='bisection on the official-test predictions (no labels) to reach the target mean K',
                  pool=base['policy']['pool'], pools=list(pools), weight_alpha=alpha, weight='w = 1 + alpha * d per (row, K); loss = mean(w * l)',
                  micro_batch={str(p): micro_batch(p, base['policy']['recipe']['batch_size']) for p in pools},
                  eval_batch={str(p): eval_batch(p) for p in pools},
                  checkpoint='lowest (val_wmse, val_wloss), weighted by w (alpha 0: (val_mse, val_loss))',
                  pool_selection='per loss: lowest val_wmse of the best checkpoint; ties keep the earlier pool in pools')
    if len(pools) > 1:
        policy['pool1_parallel'] = ('after the prepared pool: each loss in turn on both GPUs, train frames split between the GPUs and '
                                    'resident on them; gradients summed g0 + g1 (gloo all_gather) before one clip and step')
    execution = {s: execution_identity(s) for s in ('train', 'benchmark')}
    dataset = base['identities']['dataset']
    shared = dict(dataset=dataset, policy=policy)
    run = dict(schema=SCHEMA, policy=policy, base_fingerprint=base['fingerprint'], execution=execution,
               identities=dict(dataset=dataset,
                               train={variant(l, p): identity(dict(shared, loss=l, pool=p, execution=execution['train']))
                                      for l in LOSSES for p in pools},
                               benchmark={l: identity(dict(shared, config=l, prompt=base['source']['prompt'], source=base['source']['measurement'],
                                                           execution=execution['benchmark'], selection=SELECTION)) for l in LOSSES}),
               files=dict(base['files']))
    run['fingerprint'] = identity(run)
    target_file = root / 'reg_run.json'
    if target_file.exists():
        if read_json(target_file) != run:
            raise ValueError('Regression run identity changed (options, inputs or code differ); choose a new OUTPUT')
    else:
        atomic_json(target_file, run)
    return target_file


def _pending_train(root, run):
    from .reporting import train_complete
    return [RANK[l] for l in LOSSES if not train_complete(root, run, l)]


def launch_train(path):
    root = _root(path)
    run = read_reg_run(root, check_execution=True, stage='train')
    pending = _pending_train(root, run)
    if not pending:
        return dict(id=None, participants=[])
    return stage.launch(root, 'train', run, module=TRAIN_MODULE, participants=pending)


def wait_train(path):
    root = _root(path)
    run = read_reg_run(root)
    recipe = run['policy']['recipe']
    from internvl_router.data import load_dataset
    rows = int((load_dataset(root / 'prepared', verify=False)['arrays']['split'] == 0).sum())
    per_variant = -(-rows // recipe['batch_size']) * recipe['epochs']
    # each rank: its own loss at the prepared pool, then every loss at POOL=1 together with the other rank
    steps = per_variant * (1 + (len(LOSSES) if len(run['policy']['pools']) > 1 else 0))
    active = root / 'stages' / 'train' / 'active.json'
    if not active.exists():
        return
    schedule = read_json(active)
    stage.wait(root, 'train', run, totals={r: steps for r in schedule['participants']},
               labels={r: LOSSES[r] for r in schedule['participants']}, complete=lambda: not _pending_train(root, run))


def finalize_train(path):
    """Once every variant finished: pick each loss's pool winner (selection/winners.json), then write the ragged selection
    (stable layer-17 last-query order + the winner's K per row) once."""
    import numpy as np
    from internvl_router.selection import build_selection
    from .reporting import variant_folder
    root = _root(path)
    run = read_reg_run(root)
    if _pending_train(root, run):
        raise ValueError('Training is incomplete for at least one loss')
    winners = write_winners(root, run)
    classes = {l: np.load(variant_folder(root, l, winners[l]['pool']) / 'official_classes.npy') for l in LOSSES}
    return build_selection(root, LayerReader(root / 'prompt'), classes, loss_names=LOSSES, fingerprint=run['fingerprint'])


def write_winners(root, run):
    """selection/winners.json: each loss's pool winner with both candidates' val numbers and the winner's classes checksum.
    Written once; a later different result stops the run."""
    from internvl_benchmark.store import digest
    from .reporting import choose_winners, read_winners, variant_folder
    root = Path(root)
    winners = choose_winners(root, run)
    for loss, w in winners.items():
        w['classes_sha256'] = digest(variant_folder(root, loss, w['pool']) / 'official_classes.npy')
    record = dict(fingerprint=run['fingerprint'], rule=run['policy']['pool_selection'], winners=winners)
    target = root / 'selection' / 'winners.json'
    if target.exists():
        if read_json(target) != record:
            raise ValueError('Pool winners changed after selection; choose a new OUTPUT')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(target, record)
    return read_winners(root, run)


def _pending_benchmark(root, run):
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.state import config_complete
    pending = []
    for loss in LOSSES:
        _, _, _, plan = configuration_plan(root, run, loss)
        if not config_complete(root, run, loss, plan):
            pending.append(RANK[loss])
    return pending


def launch_benchmark(path):
    from internvl_router.selection import verify_selection
    root = _root(path)
    run = read_reg_run(root, check_execution=True, stage='benchmark')
    verify_selection(root)
    pending = _pending_benchmark(root, run)
    if not pending:
        return dict(id=None, participants=[])
    return stage.launch(root, 'benchmark', run, module=BENCH_MODULE, participants=pending)


def wait_benchmark(path):
    root = _root(path)
    run = read_reg_run(root)
    active = root / 'stages' / 'benchmark' / 'active.json'
    if not active.exists():
        return
    schedule = read_json(active)
    stage.wait(root, 'benchmark', run, totals={r: TEST_COUNT for r in schedule['participants']},
               labels={r: f'{LOSSES[r]} router' for r in schedule['participants']}, complete=lambda: not _pending_benchmark(root, run))


def offline_report(path):
    from .reporting import offline_report as report
    return report(_root(path))


def benchmark_report(path, *, baseline_input='', per_k=True):
    from . import reporting
    root = _root(path)
    stage.ensure_idle(root)
    scores = reporting.score_benchmark(root, per_k=per_k)
    reporting.figures_benchmark(root)
    if baseline_input:
        reporting.attach_baselines(root, baseline_input)
    return scores
