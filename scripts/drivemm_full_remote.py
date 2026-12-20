"""Full-test Colab process. Runs independently of the SSH client and notebook kernel."""
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

OUTPUT = Path('/content/drivemm_attention')
RESULTS = Path('/content/drivemm_full')


def stage(state, **info):
    print(time.ctime(), state, flush=True)
    temp = OUTPUT / 'driver.tmp'
    temp.write_text(json.dumps(dict(state=state, heartbeat=time.time(), **info)))
    temp.replace(OUTPUT / 'status.json')


def run(official, restore):
    os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false',
                      HF_HUB_DISABLE_PROGRESS_BARS='1', HF_HUB_DOWNLOAD_TIMEOUT='120')
    stage('installing dependencies')
    constraints = OUTPUT / 'constraints.txt'
    constraints.write_text(''.join(f'{n}=={importlib.metadata.version(n)}\n' for n in ('torch','torchvision','numpy')))
    pip = [sys.executable, '-m', 'pip', 'install', '-q']
    subprocess.run(pip + ['-c', str(constraints), '-r', 'drivemm_baseline/requirements.txt'], check=True)
    subprocess.run(pip + ['--no-deps', official], check=True)
    if not shutil.which('java'):
        subprocess.run(['apt-get', 'update', '-qq'], check=True)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
    from drivemm_baseline import runtime, attention, store
    stage('downloading kaggle cache')
    cache = runtime.fetch_cache(OUTPUT, RESULTS, 'huyhuy12334/cache-drivemm-test/versions/1')
    stage('downloading and verifying model')
    model = runtime.fetch_model(OUTPUT, RESULTS)
    stage('preparing 16817 prompts')
    config = runtime.prepare(OUTPUT, RESULTS, cache_dir=cache, model_dir=model, attention=True)
    run_config = store.read_run(RESULTS)
    total = len(run_config['sample_ids'])
    if total != 16817 or run_config['layers'] != 32:
        raise ValueError('Unexpected test set or layer count')
    if restore:
        stage('restoring')
        while not (OUTPUT / 'restored').exists():
            time.sleep(5)
    pid = runtime.launch(config)
    worker = runtime._PROCESSES[pid]
    if worker.wait() != 0:
        raise RuntimeError('Worker failed. See worker.log')
    progress = json.loads((OUTPUT / 'status.json').read_bytes())
    if progress.pop('state') != 'complete' or progress['done'] != total:
        raise ValueError('Incomplete generation')
    progress.pop('heartbeat')
    stage('verifying attention', **progress)
    if attention.verify(RESULTS) != total:
        raise ValueError('Incomplete attention')
    stage('scoring', **progress)
    runtime.report(config)
    runtime.score(config)
    stage('complete', **progress)
    (OUTPUT / 'verified').write_text(run_config['fingerprint'])


if __name__ == '__main__':
    try:
        run(sys.argv[1], sys.argv[2] == 'restore')
    except Exception as exc:
        traceback.print_exc()
        stage('error', error=str(exc))
        raise
