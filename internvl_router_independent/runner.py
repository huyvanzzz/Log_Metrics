"""Isolated GPU jobs and versioned, resumable experiment artifacts."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
import zipfile

from filelock import FileLock
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from . import SCHEMA, VARIANTS


def source_identity():
    from internvl_router_crb import model as baseline
    import torch
    package = Path(__file__).parent
    dependencies = Path(baseline.__file__).parent
    return dict(schema=SCHEMA, pinned_revision='cc60b773698c4d95705acb7632256f105105967a',
                source={p.name: digest(p) for p in sorted(package.glob('*.py')) if p.name != 'build.py'},
                crb={n: digest(dependencies/n) for n in ('model.py', 'data.py', 'reference.py', 'benchmark.py')},
                torch=torch.__version__)


def prepare_output(output, variants, resume='', *, cache=None, trained=None, target=64,
                   budget_targets=(32,64,128), mode='train'):
    from internvl_router_reg.config import validate_target_mean_k
    output = Path(output)
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= set(VARIANTS):
        raise ValueError('Select a nonempty subset of the six independent-encoder variants')
    output.mkdir(parents=True, exist_ok=True)
    if resume:
        src = Path(resume)
        if not (src/'version.json').is_file():
            raise ValueError('Select unpacked previous output with version.json')
        if src.resolve() != output.resolve():
            for file in src.rglob('*'):
                if file.is_file() and file.suffix not in ('.lock', '.tmp'):
                    dest = output/file.relative_to(src)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists() and digest(dest) != digest(file):
                        raise ValueError('Resume would overwrite different output: '+str(dest))
                    if not dest.exists():
                        shutil.copyfile(file, dest)
    version = dict(mode=mode, code=source_identity())
    if (output/'version.json').exists() and read_json(output/'version.json') != version:
        raise ValueError('Code/software changed; use a fresh output directory')
    atomic_json(output/'version.json', version)
    if mode == 'train':
        targets = sorted({validate_target_mean_k(v) for v in (*budget_targets, target)})
        settings = dict(target_mean_k=validate_target_mean_k(target), budget_targets=targets,
                        cache_fingerprint=read_json(Path(cache)/'independent_cache.json')['fingerprint'])
        if (output/'settings.json').exists() and read_json(output/'settings.json') != settings:
            raise ValueError('Cache or budget settings changed; use a fresh output')
        atomic_json(output/'settings.json', settings)
        shutil.copyfile(Path(cache)/'inputs_meta.json', output/'inputs_meta.json')
    elif mode == 'test':
        if cache is None or trained is None:
            raise ValueError('Official output must bind its feature cache and training artifacts')
        settings = dict(target_mean_k=validate_target_mean_k(target),
                        cache_fingerprint=read_json(Path(cache)/'independent_cache.json')['fingerprint'],
                        training_settings_sha=digest(Path(trained)/'settings.json'),
                        training_version_sha=digest(Path(trained)/'version.json'))
        if (output/'test_settings.json').exists() and read_json(output/'test_settings.json') != settings:
            raise ValueError('Official target/cache/training artifacts changed; choose a fresh test output')
        atomic_json(output/'test_settings.json', settings)
    else:
        raise ValueError('Expected train or test mode')
    return output


def waves(mode, variants, work, output, source):
    import torch
    slots = min(2, torch.cuda.device_count())
    if not slots:
        raise RuntimeError('Enable a Kaggle GPU')
    output = Path(output)
    for start in range(0, len(variants), slots):
        jobs = {}
        try:
            for gpu, name in enumerate(variants[start:start+slots]):
                with (output/f'{name}.log').open('a', encoding='utf-8') as log:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source), PYTHONUNBUFFERED='1')
                    jobs[name] = subprocess.Popen([sys.executable, '-m', __package__+'.runner', mode,
                                                   str(work), str(output), name], cwd=source, env=env,
                                                  stdout=log, stderr=subprocess.STDOUT)
            while any(p.poll() is None for p in jobs.values()):
                for name, process in jobs.items():
                    if process.poll() not in (None, 0):
                        raise RuntimeError((output/f'{name}.log').read_text(errors='replace')[-4000:])
                time.sleep(3)
            for name, process in jobs.items():
                if process.returncode:
                    raise RuntimeError((output/f'{name}.log').read_text(errors='replace')[-4000:])
                print('Completed', mode, name, flush=True)
            yield tuple(jobs)
        finally:
            for process in jobs.values():
                if process.poll() is None:
                    process.terminate()
                    process.wait()


def bundle(output):
    output = Path(output)
    path = output.with_suffix('.zip')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(output.rglob('*')):
            if (not file.is_file() or file.suffix in ('.tmp', '.lock') or 'batches' in file.parts or
                    file.name in ('inputs.jsonl', 'order.npy')):
                continue
            archive.write(file, file.relative_to(output.parent))
    return path


def checkpoint_input(explicit='', root='/kaggle/input'):
    if explicit:
        path = Path(explicit)
    else:
        paths = [p.parent for p in Path(root).rglob('settings.json')
                 if (p.parent/'version.json').exists() and
                 read_json(p.parent/'version.json').get('code', {}).get('schema') == SCHEMA]
        if len(paths) != 1:
            raise ValueError('Set TRAINED_INPUT to unpacked training output')
        path = paths[0]
    if read_json(path/'version.json') != dict(mode='train', code=source_identity()):
        raise ValueError('Training artifact code/software differs from this notebook')
    return path


if __name__ == '__main__':
    mode, work, output, name = sys.argv[1:]
    work, output = Path(work), Path(output)
    with FileLock(str(output/f'{name}.lock'), timeout=0):
        if mode == 'train':
            from .preflight import check
            from .training import fit
            atomic_json(output/f'{name}_preflight.json', check(work/'train', name))
            fit(work, output, name)
        elif mode == 'test':
            from .benchmark import generate
            generate(work, output, name)
        else:
            raise ValueError(mode)
