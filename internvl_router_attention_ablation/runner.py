"""Separate processes isolate GPU memory. Each completed wave is exportable."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from filelock import FileLock
from internvl_benchmark.store import atomic_json, read_json, digest
from . import VARIANTS


def prepare_output(work, output, variants, resume, mode):
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= set(VARIANTS):
        raise ValueError('Select a nonempty subset of E0, E0.2, E1, E2, E3')
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if resume:
        src = Path(resume)
        if not (src/'version.json').exists():
            raise ValueError('Select the unpacked previous output folder with version.json')
        if src.resolve() != output.resolve():
            for f in src.rglob('*'):
                dest = output/f.relative_to(src)
                if f.is_file() and not dest.exists() and not f.name.endswith('.tmp'):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dest)
    from internvl_router_reg.state import execution_identity
    version = dict(mode=mode, execution=execution_identity('benchmark'),
                   ablation={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')})
    if (output/'version.json').exists() and read_json(output/'version.json') != version:
        raise ValueError('Source or software changed. Choose a new output folder.')
    for dest in (work, output):
        atomic_json(dest/'version.json', version)


def waves(mode, variants, work, output, source):
    import torch
    size = min(torch.cuda.device_count(), 2)
    if not size:
        raise RuntimeError('Enable a GPU on Kaggle')
    for start in range(0,len(variants),size):
        jobs = {}
        try:
            for gpu, name in enumerate(variants[start:start+size]):
                path = output/f'{name}.log'
                print(f'GPU {gpu} · {name}', flush=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source), PYTHONUNBUFFERED='1')
                with path.open('a',encoding='utf8') as log:
                    jobs[name] = subprocess.Popen([sys.executable, '-m', __package__+'.runner', mode, str(work),
                                                   str(output), name], cwd=source, env=env,
                                                  stdout=log, stderr=subprocess.STDOUT)
            while any(p.poll() is None for p in jobs.values()):
                for name,p in jobs.items():
                    if p.poll() not in (None,0):
                        raise RuntimeError((output/f'{name}.log').read_text()[-3500:])
                time.sleep(5)
            for name,p in jobs.items():
                lines = (output/f'{name}.log').read_text()
                if p.returncode:
                    raise RuntimeError(lines[-3500:])
                print(name, lines[-350:])
            yield tuple(jobs)
        finally:
            for p in jobs.values():
                if p.poll() is None:
                    p.terminate()
                    p.wait()


def bundle(output, mode):
    path = output.with_suffix('.zip')
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for f in output.rglob('*'):
            if not f.is_file() or f.name in ('inputs.jsonl','order.npy') or f.suffix in ('.tmp','.lock'):
                continue
            if mode == 'test' and 'batches' in f.parts:
                continue
            z.write(f, f.relative_to(output.parent))
    return path


if __name__ == '__main__':
    mode, work, output, name = sys.argv[1:]
    work, output = Path(work), Path(output)
    with FileLock(str(output/f'{name}.lock'), timeout=0):
        if mode == 'train':
            from .training import fit
            fit(work, output, name)
        elif mode == 'test':
            from .benchmark import generate
            generate(work, output, name)
        else:
            raise ValueError(mode)
