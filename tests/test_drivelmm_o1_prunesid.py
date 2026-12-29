"""PruneSID-Dyn on DriveLMM-o1: the choice of the tokens, a different number of tokens per question, the job script. CPU only, tiny model."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from tests.conftest import ROOT
from tests.test_drivelmm_o1_efficiency import _fake_bin
from tests.test_drivelmm_o1_prune import VIS, cached_equals_recompute, quiet, read_lines, run_setup, tiny_llm
from tests.test_drivelmm_o1_select import SCORES_T, rows_for, select_session

PAD = 65535


def test_the_four_configs():
    from drivelmm_o1_select import config
    assert [c['name'] for c in config.BASELINE_CONFIGS] == ['hawk_153', 'hawk_76', 'prunesid_dyn_153', 'prunesid_dyn_76']
    assert config.method_config('hawk_76') == dict(name='hawk_76', family='scores', score='hawk', keep=76, before=0)
    assert config.method_config('prunesid_dyn_153') == dict(name='prunesid_dyn_153', family='scores', score='prunesid', keep=153, before=0, dynamic=True, seed=0)


# ------------------------------------------------------------------ the choice

def frame(seed=0, tokens=96, hidden=48, groups=7):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(groups, hidden, generator=g)
    return centres[torch.randint(groups, (tokens,), generator=g)] + 0.6 * torch.randn(tokens, hidden, generator=g) + 0.5


def test_similarity_is_the_mean_cosine_over_the_pairs():
    from drivelmm_o1_select import prunesid
    x = frame(tokens=9)
    pairs = [float(torch.cosine_similarity(x[i].double(), x[j].double(), dim=0)) for i in range(9) for j in range(i)]
    assert prunesid.similarity_mean(x) == pytest.approx(np.mean(pairs), abs=1e-6)


@pytest.mark.parametrize('target', [153, 76])
def test_budgets_average_over_the_questions_to_the_target(target):
    from drivelmm_o1_select import prunesid
    rng = np.random.default_rng(0)
    rho, questions = rng.uniform(0.28, 0.38, 539), rng.integers(5, 11, 539)
    budgets, scale = prunesid.dynamic_budgets(rho, questions, target)
    assert np.average(budgets, weights=questions) == pytest.approx(target, abs=0.02)
    assert budgets.tolist() == [round(scale * (1 - r)) for r in rho]
    assert budgets[rho.argmin()] == budgets.max() > budgets.min() == budgets[rho.argmax()]      # varied image: more tokens


def test_redundant_tokens_are_dropped_from_the_strongest_down():
    from drivelmm_o1_select import prunesid
    similarity = np.array([[1, .9, .1, .1], [.9, 1, .1, .6], [.1, .1, 1, .1], [.1, .6, .1, 1]], dtype=np.float32)
    assert prunesid.suppress(similarity, np.array([.5, .8, .1, .3], dtype=np.float32), .5) == [1, 2]
    assert prunesid.suppress(similarity, np.array([.5, .8, .1, .3], dtype=np.float32), .7) == [1, 3, 2]


@pytest.mark.parametrize('budget,members,survivors,expected', [
    (8, [5, 3, 0, 4], [4, 1, 0, 2], [4, 2, 0, 2]),       # too few survivors: the limits grow, never above the members
    (6, [8, 3], [8, 3], [4, 2]),                         # 1 each + the rest in proportion to the survivors
    (8, [20, 3], [20, 3], [5, 3]),                       # at most 5 per group, the rest goes to the next group
])
def test_quotas_by_hand(budget, members, survivors, expected):
    from drivelmm_o1_select import prunesid
    assert prunesid.quotas(torch.tensor(members), torch.tensor(survivors), budget).tolist() == expected


@pytest.mark.parametrize('budget', [8, 17, 40])
def test_a_frame_gives_exactly_the_budget_in_image_order_and_does_not_touch_the_global_seed(budget):
    from drivelmm_o1_select import prunesid
    x = frame()
    torch.manual_seed(5)
    before = torch.random.get_rng_state()
    kept = prunesid.select_frame(x, budget, seed=0)
    assert torch.equal(before, torch.random.get_rng_state())
    assert len(kept) == budget and (np.diff(kept) > 0).all() and 0 <= kept[0] and kept[-1] < len(x)
    torch.manual_seed(99)
    assert prunesid.select_frame(x, budget, seed=0).tolist() == kept.tolist()


# ------------------------------------------------------------------ a different number of tokens per question

DYN_T = dict(SCORES_T, name='dyn_t', dynamic=True)


def uneven():
    rows, features = rows_for(DYN_T)
    for row, count in zip(rows, (10, 7, 9, 6)):
        row['selected'] = row['selected'][:count]
    return rows, features


def test_uneven_batch_equals_each_row_alone_and_uncached_recompute():
    rows, features = uneven()
    session = select_session(tiny_llm(), DYN_T, rows)
    cached_equals_recompute(session, rows, features)
    batched, _ = session.prefill(rows, features)
    token = batched[:, -1].argmax(-1, keepdim=True)
    step = session.decode(token)
    session.close()
    for i in range(4):
        alone = select_session(tiny_llm(), dict(SCORES_T, keep=len(rows[i]['selected'])), rows[i:i + 1])     # fixed count, old path
        single, _ = alone.prefill(rows[i:i + 1], features[i:i + 1])
        torch.testing.assert_close(batched[i:i + 1], single, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(step[i:i + 1], alone.decode(token[i:i + 1]), atol=1e-5, rtol=1e-5)
        alone.close()


def test_uneven_rows_are_refused_without_dynamic_and_bad_rows_always():
    rows, features = uneven()
    fixed = select_session(tiny_llm(), SCORES_T, rows)
    with pytest.raises(ValueError, match='selection'):
        fixed.prefill(rows, features)
    fixed.close()
    session = select_session(tiny_llm(), DYN_T, rows)
    for bad in ([], [0, 0, 1], [0, VIS], list(range(11))):
        with pytest.raises(ValueError, match='selection'):
            session.prefill([dict(rows[0], selected=bad)] + rows[1:], features)
    session.close()


def test_select_and_run_end_to_end(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_prune.acc import accuracy
    from drivelmm_o1_select import config, prunesid, runner
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    source.store.array = np.stack([frame(1, VIS, 64, 3).numpy(), frame(2, VIS, 64, 8).numpy()]).astype(np.float16)     # one dull, one varied image
    method = dict(config.method_config('prunesid_dyn_76'), keep=10)
    selected = runner.select(method, samples, None, tmp_path / 'sel', visual=VIS, features=source.store)
    np.testing.assert_array_equal(runner.load_selection(tmp_path / 'sel', method, samples), selected)
    kept = [row[row != PAD].tolist() for row in selected]
    budget = {s['frame']: len(k) for s, k in zip(samples, kept)}
    assert len(set(budget.values())) == 2 and all((row[len(k):] == PAD).all() for row, k in zip(selected, kept))
    for s, k in zip(samples, kept):
        assert k == prunesid.select_frame(torch.from_numpy(np.array(source.store.get(s['frame']))).float(), budget[s['frame']], seed=0).tolist()
    stats = json.loads((tmp_path / 'sel' / 'prunesid_dyn_76_stats.json').read_text())
    assert stats['tokens_mean'] == np.mean([len(k) for k in kept]) == pytest.approx(sum(stats['tokens_per_camera']))
    assert (stats['tokens_min'], stats['tokens_max']) == (min(budget.values()), max(budget.values())) and stats['scale'] > 0
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        whole = runner.run(engine, source, samples, method, tmp_path / 'whole', 2, monitor, selected=selected, log=quiet)
        runner.run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet, max_batches=1)
        part = runner.run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet)
        single = runner.run(engine, source, samples, method, tmp_path / 'single', 1, monitor, selected=selected, log=quiet)
    finally:
        monitor.stop()
    assert whole.answers() == part.answers() == single.answers() and len(whole.done) == len(samples)
    for record in read_lines(tmp_path / 'whole' / 'stages.jsonl'):
        k, (stage,) = kept[record['row']], record['stages']
        assert stage['indices'] == k and stage['keep'] == len(k) and record['layer_counts'] == [len(k)] * 3
        assert stage['camera_counts'] == np.bincount(np.array(k) // 4, minlength=6).tolist()
    assert accuracy(tmp_path / 'whole', samples)['missing'] == 0


# ------------------------------------------------------------------ the scripts of PruneSID and HAWK

SCRIPTS = {n: ROOT / 'scripts' / 'rtx_4090' / f'submit_{n}.sh' for n in ('prunesid', 'hawk', 'hawk_all_layers')}
SID, HAWK, HAWK_ALL = ['prunesid_dyn_153', 'prunesid_dyn_76'], ['hawk_153', 'hawk_76'], ['hawk_all_153', 'hawk_all_76']
WEIGHTS = dict(hawk='hawk_weights_8b.json', hawk_all_layers='hawk_weights_8b_all_layers.json')


def _bash():
    return shutil.which('bash') or pytest.skip('bash not available')


def fake_server(tmp_path, script, fakes, drop):
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731
    for name, body in fakes.items():
        (tmp_path / 'bin' / name).write_text('#!/usr/bin/env bash\nLOG="%s"\n%s\n' % (log.as_posix(), body), encoding='utf-8', newline='\n')
        (tmp_path / 'bin' / name).chmod(0o755)
    home.mkdir()
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home))
    for name in drop:
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        result = subprocess.run([_bash(), str(script)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8', timeout=60)
        return result, log.read_text(encoding='utf-8').splitlines()
    return go, home / 'my_drivelmmo1'


@pytest.fixture
def server(tmp_path):
    """FAKE_REPO: `old` = clone without the configs, `weights` = clone with the HAWK weights; FAKE_FAIL=<config>: its generate fails."""
    return lambda name: fake_server(tmp_path, SCRIPTS[name], {
        'python': '''line="python $*"; echo "${line//$'\\n'/ }" >> "$LOG"
if [ "$1" = "-c" ]; then
    case "$2" in *method_config*) if [ "${FAKE_REPO:-}" = old ]; then exit 1; fi;; esac
    exit 0
fi
cmd="$3"; cfg=""; out=""; sel=""
while [ $# -gt 0 ]; do case "$1" in --config) cfg="$2";; --out) out="$2";; --selection) sel="$2";; --cache-dir) test -f "$2/features.f16" || exit 1;; --weights) test -f "$2" || exit 1;; esac; shift; done
if [ "$cmd" = select ]; then echo x > "$out/$cfg.npz"; echo {} > "$out/${cfg}_stats.json"; fi
if [ "$cmd" = generate ]; then
    if [ "${FAKE_FAIL:-}" = "$cfg" ]; then echo "disk full" >&2; exit 1; fi
    test -f "$sel/$cfg.npz" || exit 1
fi''',
        'git': '''echo "git $*" >> "$LOG"
if [ "$1" = clone ]; then
    d="${@: -1}/drivelmm_o1_select/data"; mkdir -p "$d"
    if [ "${FAKE_REPO:-}" = weights ]; then echo {} > "$d/hawk_weights_8b.json"; echo {} > "$d/hawk_weights_8b_all_layers.json"; fi
fi''',
        'unzip': '''echo "unzip $*" >> "$LOG"; d="${@: -1}"; mkdir -p "$d/c"; echo {} > "$d/c/manifest.json"; echo x > "$d/c/features.f16"''',
    }, ('OUT_HOME', 'SEL_DIR', 'BATCH_SIZE', 'REPO_URL', 'REPO_BRANCH', 'CACHE_DATASET', 'CUDA_VISIBLE_DEVICES'))


def steps(calls):
    return [(c.split()[3], re.search(r'(?:--config |outputs_quality/)(\S+)', c).group(1)) for c in calls if c.startswith('python -m ')]


def wanted(names):
    return [(step, name) for name in names for step in ('select', 'generate', 'acc')]


@pytest.mark.parametrize('script', SCRIPTS.values(), ids=SCRIPTS)
def test_script_is_valid_bash_with_unix_line_endings(script):
    assert subprocess.run([_bash(), '-n', str(script)]).returncode == 0
    assert b'\r' not in script.read_bytes() and '--gpu-memory 26000' in script.read_text(encoding='utf-8')


@pytest.mark.parametrize('script,repo,names', [('prunesid', '', SID), ('hawk', 'weights', HAWK), ('hawk_all_layers', 'weights', HAWK_ALL)])
def test_script_runs_its_two_configs_and_skips_finished_ones(server, script, repo, names):
    go, home = server(script)
    result, calls = go(FAKE_REPO=repo)
    assert result.returncode == 0 and 'Done!' in result.stdout, result.stdout + result.stderr
    assert steps(calls) == wanted(names)
    for call in (c for c in calls if ' select ' in c):
        assert ('--checkpoint-dir' in call) == (script in WEIGHTS)
        assert re.findall(r'/drivelmm_o1_select/data/(\S+)', call) == ([WEIGHTS[script]] if script in WEIGHTS else [])
    work = re.search(r'/tmp/uet_drivelmmo1_\w+', ' '.join(calls)).group(0)
    assert subprocess.run([_bash(), '-c', f'test -e {work}']).returncode == 1
    for name in names:
        assert (home / 'outputs_quality' / name / f'{name}.npz').exists()
        (home / 'outputs_quality' / name / 'acc.json').write_text(json.dumps(dict(complete=True), indent=2))
    result, calls = go(FAKE_REPO=repo)
    assert result.returncode == 0 and not [c for c in calls if c.startswith('curl')]


def test_script_reuses_a_selection_and_stops_on_a_failure(server):
    go, _ = server('prunesid')
    result, calls = go(FAKE_FAIL='prunesid_dyn_153')
    assert result.returncode != 0 and 'Done!' not in result.stdout and steps(calls) == wanted(SID)[:2]
    assert steps(go()[1]) == [s for s in wanted(SID) if s != ('select', 'prunesid_dyn_153')]


@pytest.mark.parametrize('script,repo,message', [('prunesid', 'old', 'pushed'), ('hawk', 'old', 'pushed'), ('hawk', '', 'submit_hawk_weights.sh first'),
                                                 ('hawk_all_layers', 'old', 'pushed'), ('hawk_all_layers', '', 'submit_hawk_weights_all_layers.sh first')])
def test_script_stops_before_any_download_when_something_is_missing(server, script, repo, message):
    result, calls = server(script)[0](FAKE_REPO=repo)
    assert result.returncode == 2 and message in result.stderr and not [c for c in calls if c.startswith('curl')]
