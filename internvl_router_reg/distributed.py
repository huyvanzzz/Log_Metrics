"""Two-process data parallelism for POOL=1 training (one process per GPU, CPU gloo collectives).

Gradients are exchanged with all_gather and every rank adds them in the fixed order g0 + g1 on the CPU, so the summed
gradient (and therefore every parameter) is bit-identical on all ranks whatever reduction algorithm gloo uses. NCCL is not
used: the gradient vector is ~9 MB, and gloo avoids the NCCL peer-to-peer hangs reported on 2x T4 machines.

A file barrier (with the stage's own `check()`) is used wherever one rank may wait a long time (offline evaluation on rank 0,
the POOL=2 phase), and a watchdog thread ends the process if the peer fails, so no rank stays blocked in a collective."""
import contextlib
import datetime
import hashlib
import os
from pathlib import Path
import threading
import time

TIMEOUT_MINUTES = 60


class Sync:
    def __init__(self, rank, world):
        self.rank, self.world = int(rank), int(world)

    def combine(self, vector):
        """Sum of a 1-D CPU tensor over the ranks, added in rank order on every rank (bit-identical everywhere)."""
        import torch
        import torch.distributed as dist
        vector = vector.detach().contiguous()
        parts = [torch.empty_like(vector) for _ in range(self.world)]
        dist.all_gather(parts, vector)
        total = parts[0].clone()
        for part in parts[1:]:
            total += part
        return total

    def gather_object(self, value):
        import torch.distributed as dist
        out = [None] * self.world
        dist.all_gather_object(out, value)
        return out

    def from_rank0(self, value):
        return self.gather_object(value if self.rank == 0 else None)[0]

    def barrier(self):
        self.gather_object(None)


def gradient_vector(params):
    """Flat fp32 CPU copy of the gradients (zeros where a parameter received none)."""
    import torch
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1).float().cpu() for p in params])


def assign_gradients(params, vector):
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = vector[offset:offset + n].view_as(p).to(device=p.device, dtype=p.dtype).clone()
        offset += n
    if offset != vector.numel():
        raise ValueError('Gradient vector length differs from the parameters')


def parameter_digest(params):
    digest = hashlib.sha256()
    for p in params:
        digest.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextlib.contextmanager
def group(store_file, rank, world, *, timeout_minutes=TIMEOUT_MINUTES):
    """gloo process group over a file store (`store_file` must not exist yet; its folder must)."""
    import torch.distributed as dist
    store_file = Path(store_file)
    store_file.parent.mkdir(parents=True, exist_ok=True)
    if os.name != 'nt':
        os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')          # single machine: loopback only
    dist.init_process_group('gloo', init_method=store_file.resolve().as_uri(), world_size=world, rank=rank,
                            timeout=datetime.timedelta(minutes=timeout_minutes))
    try:
        yield Sync(rank, world)
    finally:
        dist.destroy_process_group()


def file_barrier(folder, name, rank, world, check, *, poll=1.0, timeout=None):
    """Every rank writes `<name>.<rank>` and waits for the others, running `check()` (peer failure / abort) while waiting."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{name}.{rank}').write_text(str(time.time()))
    started = time.monotonic()
    while not all((folder / f'{name}.{r}').exists() for r in range(world)):
        check()
        if timeout is not None and time.monotonic() - started > timeout:
            raise RuntimeError(f'Barrier {name} timed out')
        time.sleep(poll)


def watchdog(check, on_fail, *, interval=15.0):
    """Daemon thread: when `check()` raises (peer failed, died or stalled; stage aborted), call on_fail(error) and end the
    process, so a rank blocked in a collective does not wait for the gloo timeout. Returns a stop Event."""
    stop = threading.Event()

    def loop():
        while not stop.wait(interval):
            try:
                check()
            except Exception as error:          # noqa: BLE001 - any failure ends this worker
                try:
                    on_fail(error)
                finally:
                    os._exit(1)

    threading.Thread(target=loop, daemon=True).start()
    return stop
