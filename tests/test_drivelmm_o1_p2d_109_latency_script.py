"""scripts/rtx_4090/submit_efficiency_p2d_109.sh with fake nvidia-smi and git: what it checks and what it hands over."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'rtx_4090' / 'submit_efficiency_p2d_109.sh'
MEASURE = '#!/usr/bin/env bash\necho "MEASURE $CONFIGS ${OUT_HOME#$HOME/}"\nexit ${MEASURE_RC:-0}\n'


@pytest.fixture
def run(tmp_path):
    bash = shutil.which('bash') or pytest.skip('bash not available')
    tools = tmp_path / 'bin'
    tools.mkdir()
    (tmp_path / 'measure.sh').write_text(MEASURE, encoding='utf-8', newline='\n')
    fakes = {'nvidia-smi': 'echo "[HAMI-core Msg]: Initializing....."; echo "$UTIL"', 'sleep': ':',
             'git': 'for d in "$@"; do :; done\nmkdir -p "$d/drivelmm_o1_select" "$d/scripts/rtx_4090"\necho "$PUSHED" > "$d/drivelmm_o1_select/efficiency.py"\n'
                    'cp "$MEASURE_FILE" "$d/scripts/rtx_4090/submit_efficiency_p2d.sh"\necho CLONE'}
    for name, body in fakes.items():
        (tools / name).write_text(f'#!/usr/bin/env bash\n{body}\n', encoding='utf-8', newline='\n')
        os.chmod(tools / name, 0o755)

    def go(**extra):
        env = dict(os.environ, UTIL='0', PUSHED='AVERAGE_CONFIGS', MEASURE_FILE=(tmp_path / 'measure.sh').as_posix(), **{})
        env.update(extra)
        command = f'export PATH="$(cd "{tools.as_posix()}" && pwd):$PATH"; bash "{SCRIPT.as_posix()}"'
        return subprocess.run([bash, '-c', command], env=env, capture_output=True, text=True, encoding='utf-8', timeout=60)
    return go


def test_unix_line_endings():
    assert b'\r' not in SCRIPT.read_bytes()


def test_measures_only_109_in_its_own_folder(run):
    result = run(CONFIGS='prune2drive_153')
    assert result.returncode == 0, result.stderr
    assert 'MEASURE prune2drive_109 my_drivelmmo1/outputs_eff_p2d_109' in result.stdout


@pytest.mark.parametrize('extra, code, message', [(dict(UTIL='99'), 3, 'the GPU is in use'), (dict(UTIL='N/A'), 3, 'cannot read')])
def test_stops_before_the_download_unless_the_gpu_is_idle(run, extra, code, message):
    result = run(**extra)
    assert result.returncode == code and message in result.stderr and 'CLONE' not in result.stdout


def test_stops_when_the_branch_is_old_and_passes_a_failure_on(run):
    old = run(PUSHED='nothing')
    assert old.returncode == 2 and 'was it pushed' in old.stderr and 'MEASURE' not in old.stdout
    assert run(MEASURE_RC='5').returncode == 5
