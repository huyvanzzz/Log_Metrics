"""Standard-library-only InternVL Git setup, embedded in the Kaggle notebook."""
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def ensure_no_workers(output_roots):
    runtime_names = ('internvl_benchmark.runtime', 'internvl_benchmark.workflow',
                     'internvl_lora.runtime', 'internvl_lora.cache',
                     'internvl_analysis.runtime', 'internvl_analysis.checkpoint',
                     'internvl_topk_benchmark.runtime', 'internvl_sum24.runtime',
                     'internvl_cdpruner.runtime')
    for name in runtime_names:
        module = sys.modules.get(name)
        if module is not None and any(process.poll() is None for process in getattr(module, '_PROCESSES', {}).values()):
            raise RuntimeError('A measurement worker is still running. Wait for it to finish before pulling source.')
    # Include custom output directories from loaded runtimes and sibling runs
    # after kernel restart. No measurement package needs importing before pull.
    roots = set(map(Path, output_roots)) | {Path('/kaggle/working/internvl2_5_2b_benchmark_outputs'),
        Path('/kaggle/tmp/internvl_lora_cache'), Path('/content/internvl_lora_outputs'),
        Path(tempfile.gettempdir())/'internvl-analysis-processes',
        Path(tempfile.gettempdir())/'internvl-topk-processes',
        Path(tempfile.gettempdir())/'internvl-sum24-processes',
        Path(tempfile.gettempdir())/'internvl-cdpruner-processes'}
    for root in list(roots):
        if root.parent.exists():
            roots.update(p.parent for p in root.parent.glob('*/worker[01].json'))
            roots.update(p.parent for p in root.parent.glob('*/cache_worker.json'))
            roots.update(p.parent for p in root.parent.glob('*/train_worker.json'))
            roots.update(p.parent for p in root.parent.glob('*/cache_worker[01].json'))
            roots.update(p.parent for p in root.parent.glob('*/calibration_worker.json'))
            roots.update(p.parent for p in root.parent.glob('*/test_worker.json'))
    for root in roots:
        paths = list(root.glob('worker[01].json'))
        paths += list(root.glob('cache_worker.json'))
        paths += list(root.glob('train_worker.json')) + list(root.glob('cache_worker[01].json'))
        paths += list(root.glob('calibration_worker.json')) + list(root.glob('test_worker.json'))
        paths += list(root.glob('worker-*.json'))
        for path in paths:
            pid = int(json.loads(path.read_text(encoding='utf-8'))['pid'])
            if pid <= 0:
                raise RuntimeError(f'Invalid worker PID in {path}; inspect the record before pulling.')
            process = next((getattr(sys.modules[name], '_PROCESSES', {}).get(pid)
                            for name in runtime_names if name in sys.modules
                            and pid in getattr(sys.modules[name], '_PROCESSES', {})), None)
            if process is not None and process.poll() is not None:
                continue
            procstat = Path(f'/proc/{pid}/stat')
            if procstat.exists() and procstat.read_text().rsplit(')', 1)[-1].split()[0] == 'Z':
                continue
            try:
                os.kill(pid, 0)
            except (OSError, ProcessLookupError):
                continue
            raise RuntimeError(f'A measurement worker PID {pid} may still be running ({path}). Finish it before pulling.')


def sync_source(repository, branch, directory, packages=('internvl_benchmark',)):
    directory = Path(directory).resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(directory), *args], text=True).strip()
    if directory.exists():
        if not (directory / '.git').exists():
            raise RuntimeError(f'{directory} is not a Git checkout. Choose a new SOURCE directory.')
        if git('remote', 'get-url', 'origin').rstrip('/') != str(repository).rstrip('/'):
            raise RuntimeError('Existing source checkout has a different origin; choose a new SOURCE directory.')
        if git('status', '--porcelain', '--untracked-files=no'):
            raise RuntimeError('Source checkout has local changes. Preserve them before pulling; no files were reset.')
        if git('branch', '--show-current') != branch:
            raise RuntimeError('Checkout branch differs from SOURCE_BRANCH. Use the matching branch or a new SOURCE directory.')
        subprocess.run(['git', '-C', str(directory), 'pull', '--ff-only', 'origin', branch], check=True)
    else:
        directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--depth', '1', '--single-branch', '--branch', branch,
                        str(repository), str(directory)], check=True)
    # Keep the historical source_archive_sha256 field reproducible without embedding stale source.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for package in packages:
            folder = directory / package
            if not folder.is_dir():
                raise RuntimeError(f'Missing source package after pull: {package}')
            for path in sorted(folder.iterdir()):
                if path.suffix in ('.py', '.txt'):
                    entry = zipfile.ZipInfo(path.relative_to(directory).as_posix(), (2026, 1, 1, 0, 0, 0))
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(entry, path.read_bytes())
    return dict(commit=git('rev-parse', 'HEAD'), sha256=hashlib.sha256(buffer.getvalue()).hexdigest())


def activate_source(directory, packages=('internvl_benchmark',)):
    directory = Path(directory).resolve()
    for package in packages:
        for path in (directory / package).glob('*.py'):
            Path(importlib.util.cache_from_source(str(path))).unlink(missing_ok=True)
    for name in list(sys.modules):
        if any(name == package or name.startswith(package + '.')
               for package in packages):
            del sys.modules[name]
    sys.path[:] = [str(directory)] + [entry for entry in sys.path if entry != str(directory)]
    importlib.invalidate_caches()
