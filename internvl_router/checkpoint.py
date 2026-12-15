"""Atomic router checkpoints with RNG state (torch.save of plain tensors, no pickled code objects)."""
import os
import random
from pathlib import Path
import numpy as np


def rng_state():
    import torch
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        state['cuda'] = [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]
    return state


def restore_rng(state):
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise RuntimeError('Checkpoint CUDA RNG does not match the visible devices')
        for i, value in enumerate(state['cuda']):
            torch.cuda.set_rng_state(value.cpu(), i)


def atomic_save(value, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return path


def load(path):
    import torch
    # RNG states hold numpy/python tuples, so a full (trusted, self-written) unpickle is required.
    return torch.load(path, map_location='cpu', weights_only=False)


def checkpoint_state(model, optimizer, scheduler, *, epochs_done, best, history, fingerprint, loss):
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                epochs_done=epochs_done, best=best, history=history, fingerprint=fingerprint, loss=loss, rng=rng_state())
