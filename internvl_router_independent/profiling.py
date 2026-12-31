"""Synchronized router profiling; cache-assisted generation is reported separately."""
import time
import torch


@torch.inference_mode()
def profile_router(model, data, rows, repeats=50):
    args = data.batch(rows)
    model.eval()
    device = next(model.parameters()).device
    gpu = device.type == 'cuda'
    for _ in range(5):
        model(*args)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    began = time.perf_counter()
    for _ in range(repeats):
        model(*args)
    if gpu:
        torch.cuda.synchronize(device)
    return dict(router_ms=(time.perf_counter()-began)*1000/repeats,
                batch_size=len(rows), repeats=repeats,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if gpu else None,
                scope='router forward with cached features on device; excludes IO/extraction/VLM')
