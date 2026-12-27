"""Launch each training job in an independent process so seeds and CUDA memory are isolated."""
import os
from pathlib import Path
import subprocess
import sys
import time

from internvl_benchmark.store import read_json


def launch(jobs, work, output, source, devices):
    if not 1 <= devices <= 2:
        raise ValueError('Use one or two visible GPUs')
    for start in range(0, len(jobs), devices):
        group = jobs[start:start+devices]
        running = {}
        try:
            for gpu, (name, seed) in enumerate(group):
                label = f'{name}_{seed}'
                log = output/f'{label}.log'
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source),
                           OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
                print(f'GPU {gpu}: {label} · {log}', flush=True)
                command = [sys.executable, '-m', 'internvl_router_compression.worker',
                           str(work), str(output), name, str(seed)]
                with log.open('a', encoding='utf8') as stream:
                    running[label] = subprocess.Popen(command, cwd=source, env=env,
                                                     stdout=stream, stderr=subprocess.STDOUT)
            while running:
                for label, process in list(running.items()):
                    status = process.poll()
                    if status is None:
                        continue
                    if status:
                        raise RuntimeError((output/f'{label}.log').read_text(encoding='utf8')[-4000:])
                    del running[label]
                    info = read_json(output/label/'result.json')
                    print(label, 'validation MSE', info['metrics'][0]['mse'], flush=True)
                    yield info['metrics']
                if running:
                    time.sleep(3)
        finally:
            for process in running.values():
                if process.poll() is None:
                    process.terminate()
                    process.wait()


if __name__ == '__main__':
    from .inputs import Inputs
    from .experiment import fit
    work, output, name, seed = sys.argv[1:]
    work, output = Path(work), Path(output)
    config = read_json(work/'training_job.json')
    inputs = Inputs(work, config['frames'], 'cuda:0')
    fit(inputs, output, name, int(seed), config['budget'], 'cuda:0', **config['options'])
