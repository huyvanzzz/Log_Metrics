"""Notebook-facing controller API: prepare, train (2 GPUs), build selection, benchmark (2 GPUs), report, bundle."""
from pathlib import Path
from internvl_benchmark.store import read_json
from .config import K_VALUES, LOSSES, RANK, TEST_COUNT
from .prepare import prepare  # noqa: F401  (re-exported)
from . import stage
from .state import read_run

TRAIN_MODULE = 'internvl_router.train_worker'
BENCH_MODULE = 'internvl_router.bench_worker'


def _root(path):
    path = Path(path)
    return (path.parent if path.name == 'run.json' else path).resolve()


def _pending_train(root, run):
    from .reporting import train_complete
    return [RANK[l] for l in LOSSES if not train_complete(root, run, l)]


def launch_train(path):
    root = _root(path)
    run = read_run(root, check_execution=True, stage='train')
    pending = _pending_train(root, run)
    if not pending:
        return dict(id=None, participants=[])
    return stage.launch(root, 'train', run, module=TRAIN_MODULE, participants=pending)


def wait_train(path):
    root = _root(path)
    run = read_run(root)
    recipe = run['policy']['recipe']
    from .data import load_dataset
    rows = int((load_dataset(root / 'prepared', verify=False)['arrays']['split'] == 0).sum())
    steps = -(-rows // recipe['batch_size']) * recipe['epochs']
    schedule = read_json(root / 'stages' / 'train' / 'active.json') if (root / 'stages' / 'train' / 'active.json').exists() else None
    if schedule is None:
        return
    stage.wait(root, 'train', run, totals={r: steps for r in schedule['participants']},
               labels={r: LOSSES[r] for r in schedule['participants']}, complete=lambda: not _pending_train(root, run))


def finalize_train(path):
    """Once both losses finished: write the ragged selection (stable Sum24 order + K per row) once."""
    from internvl_sum24.data import SumReader
    import numpy as np
    from .selection import build_selection
    root = _root(path)
    run = read_run(root)
    if _pending_train(root, run):
        raise ValueError('Training is incomplete for at least one loss')
    classes = {l: np.load(root / 'train' / l / 'official_classes.npy') for l in LOSSES}
    return build_selection(root, SumReader(root / 'prompt'), classes, loss_names=LOSSES, fingerprint=run['fingerprint'])


def _pending_benchmark(root, run):
    from .bench_worker import configuration_plan
    from .state import config_complete
    pending = []
    for loss in LOSSES:
        _, _, _, plan = configuration_plan(root, run, loss)
        if not config_complete(root, run, loss, plan):
            pending.append(RANK[loss])
    return pending


def launch_benchmark(path):
    from .selection import verify_selection
    root = _root(path)
    run = read_run(root, check_execution=True, stage='benchmark')
    verify_selection(root)
    pending = _pending_benchmark(root, run)
    if not pending:
        return dict(id=None, participants=[])
    return stage.launch(root, 'benchmark', run, module=BENCH_MODULE, participants=pending)


def wait_benchmark(path):
    root = _root(path)
    run = read_run(root)
    if not (root / 'stages' / 'benchmark' / 'active.json').exists():
        return
    schedule = read_json(root / 'stages' / 'benchmark' / 'active.json')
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
