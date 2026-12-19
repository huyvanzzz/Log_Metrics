"""Peak VRAM / RAM / disk per stage, sampled by a background thread, merged into resources.json."""
from contextlib import contextmanager
import platform
import shutil
import threading
import time
from pathlib import Path

from .files import read_json as _read, write_json as _json

PEAK_KEYS = ('rss_peak', 'ram_used_peak', 'gpu_device_used_peak', 'torch_allocated_peak', 'torch_reserved_peak')


class ResourceMonitor:
    """`gpu` = CUDA device index to watch (None: no GPU numbers). `paths`: folders whose filesystem usage is tracked."""

    def __init__(self, paths, interval=0.5, gpu=None):
        import psutil
        self._psutil = psutil
        self.process = psutil.Process()
        self.paths = [str(p) for p in paths]
        self.interval = interval
        self.gpu = gpu
        self._lock = threading.Lock()
        self._stage = None
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        values = dict(rss=self.process.memory_info().rss)
        memory = self._psutil.virtual_memory()
        values['ram_used'] = memory.total - memory.available
        values['disk_used'] = {p: shutil.disk_usage(p).used for p in self.paths}
        if self.gpu is not None:
            import torch
            free, total = torch.cuda.mem_get_info(self.gpu)
            values['gpu_device_used'] = total - free
        return values

    def _update(self):
        sample = self._sample()
        with self._lock:
            stage = self._stage
            if stage is None:
                return
            stage['rss_peak'] = max(stage['rss_peak'], sample['rss'])
            stage['ram_used_peak'] = max(stage['ram_used_peak'], sample['ram_used'])
            for path, used in sample['disk_used'].items():
                stage['disk_used_peak'][path] = max(stage['disk_used_peak'].get(path, 0), used)
            if 'gpu_device_used' in sample:
                stage['gpu_device_used_peak'] = max(stage['gpu_device_used_peak'], sample['gpu_device_used'])

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._update()

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    @contextmanager
    def stage(self, name):
        """Peaks reached while the block runs. The result dict is filled when the block ends."""
        result = {}
        start = self._sample()
        stage = dict(name=name, rss_peak=0, ram_used_peak=0, gpu_device_used_peak=0, disk_used_peak={})
        if self.gpu is not None:
            import torch
            torch.cuda.reset_peak_memory_stats(self.gpu)
        began = time.time()
        with self._lock:
            self._stage = stage
        self._update()
        try:
            yield result
        finally:
            self._update()
            with self._lock:
                self._stage = None
            result.update(seconds=time.time() - began, rss_peak=stage['rss_peak'], ram_used_peak=stage['ram_used_peak'],
                          disk_used_peak=stage['disk_used_peak'],
                          disk_growth={p: stage['disk_used_peak'].get(p, 0) - used for p, used in start['disk_used'].items()},
                          ram_used_start=start['ram_used'])
            if self.gpu is not None:
                import torch
                result.update(gpu_device_used_peak=stage['gpu_device_used_peak'],
                              torch_allocated_peak=int(torch.cuda.max_memory_allocated(self.gpu)),
                              torch_reserved_peak=int(torch.cuda.max_memory_reserved(self.gpu)))
            try:
                import resource  # Linux/Colab: lifetime peak RSS of this process (kB)
                result['maxrss_lifetime'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            except ImportError:
                result['maxrss_lifetime'] = None


def environment(paths):
    import importlib.metadata
    import psutil
    info = dict(python=platform.python_version(), platform=platform.platform(),
                ram_total=psutil.virtual_memory().total,
                disk={str(p): dict(total=shutil.disk_usage(p).total, free=shutil.disk_usage(p).free) for p in paths})
    for name in ('torch', 'transformers', 'tokenizers', 'accelerate', 'numpy', 'peft', 'einops', 'pycocoevalcap'):
        try:
            info[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info[name] = None
    try:
        import torch
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            info.update(gpu=properties.name, gpu_vram_total=int(properties.total_memory), cuda=torch.version.cuda)
    except ImportError:
        pass
    return info


def merge_stage(old, new):
    """Resumed runs add to a stage: peaks keep the maximum, seconds add up."""
    merged = dict(new)
    if not old:
        merged['sessions'] = 1
        return merged
    for key in PEAK_KEYS + ('maxrss_lifetime',):
        if key in old or key in new:
            merged[key] = max(old.get(key) or 0, new.get(key) or 0)
    merged['seconds'] = old.get('seconds', 0) + new.get('seconds', 0)
    paths = set(old.get('disk_used_peak', {})) | set(new.get('disk_used_peak', {}))
    merged['disk_used_peak'] = {p: max(old.get('disk_used_peak', {}).get(p, 0), new.get('disk_used_peak', {}).get(p, 0)) for p in paths}
    merged['disk_growth'] = {p: max(old.get('disk_growth', {}).get(p, 0), new.get('disk_growth', {}).get(p, 0)) for p in paths}
    merged['sessions'] = old.get('sessions', 1) + 1
    return merged


def save_stage(drive, name, result, env=None):
    path = Path(drive) / 'resources.json'
    data = _read(path) if path.exists() else dict(stages={})
    if env is not None:
        data['environment'] = env
    data['stages'][name] = merge_stage(data['stages'].get(name), result)
    _json(path, data)
    return data


@contextmanager
def measured(monitor, drive, name, env=None):
    """Run a block as a named stage and merge its peaks into `<drive>/resources.json` (also when the block raises)."""
    result = {}
    try:
        with monitor.stage(name) as result:
            yield result
    finally:
        if 'seconds' in result:
            save_stage(drive, name, result, env)


def format_resources(resources):
    """Plain-text table of every stage (GiB): the numbers to compare with another machine (e.g. an RTX 4090 box)."""
    GiB = 1024 ** 3
    env = resources.get('environment', {})
    lines = []
    if env:
        disks = ', '.join(f"{p}: {d['free'] / GiB:.0f}/{d['total'] / GiB:.0f} GiB free" for p, d in env.get('disk', {}).items())
        lines.append(f"{env.get('gpu', 'no GPU')} ({env.get('gpu_vram_total', 0) / GiB:.0f} GiB) | RAM {env.get('ram_total', 0) / GiB:.0f} GiB | {disks}")
        lines.append(f"python {env.get('python')} torch {env.get('torch')} transformers {env.get('transformers')} numpy {env.get('numpy')}")
    lines.append('stage                        seconds  rss_peak  ram_used_peak  vram_alloc_peak  vram_reserved_peak  vram_device_peak  disk_growth  disk_used_peak')
    for name, s in resources['stages'].items():
        growth = max(s.get('disk_growth', {}).values(), default=0)
        used = max(s.get('disk_used_peak', {}).values(), default=0)
        lines.append(f"{name:<28} {s.get('seconds', 0):>7.0f}  {s.get('rss_peak', 0) / GiB:>8.2f}  {s.get('ram_used_peak', 0) / GiB:>13.2f}  "
                     f"{s.get('torch_allocated_peak', 0) / GiB:>15.2f}  {s.get('torch_reserved_peak', 0) / GiB:>18.2f}  "
                     f"{s.get('gpu_device_used_peak', 0) / GiB:>16.2f}  {growth / GiB:>11.2f}  {used / GiB:>14.2f}")
    return '\n'.join(lines)
