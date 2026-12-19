"""Batch-size calibration on the worst case: the longest prompts, generating as many tokens as the longest reference answer."""
import gc
import time


def candidate_sizes(limit=64):
    size, sizes = 1, []
    while size <= limit:
        sizes.append(size)
        size *= 2
    return sizes


def calibrate(generate, entries, new_tokens, monitor, sizes=None, torch_module=None, clock=time.perf_counter):
    """Try batch sizes in increasing order until the first CUDA OOM; return the table and the fastest passing size.

    `generate(entries_subset, new_tokens)` runs the batch; `entries` are sorted longest prompt first.
    """
    import torch
    torch = torch_module or torch
    sizes = sizes or candidate_sizes()
    trials = []
    for size in sizes:
        if size > len(entries):
            break
        subset = entries[:size]
        gc.collect()
        torch.cuda.empty_cache()
        record = dict(batch_size=size, new_tokens=new_tokens, prompt_tokens_max=max(len(e['ids']) for e in subset))
        try:
            with monitor.stage(f'calibration_b{size}') as stage:
                torch.cuda.synchronize()
                began = clock()
                generate(subset, new_tokens)
                torch.cuda.synchronize()
                seconds = clock() - began
            record.update(passed=True, seconds=seconds, questions_per_second=size / seconds,
                          torch_allocated_peak=stage['torch_allocated_peak'], torch_reserved_peak=stage['torch_reserved_peak'],
                          gpu_device_used_peak=stage['gpu_device_used_peak'], ram_used_peak=stage['ram_used_peak'])
        except torch.cuda.OutOfMemoryError:
            record.update(passed=False, error='CUDA out of memory')
            trials.append(record)
            gc.collect()
            torch.cuda.empty_cache()
            break
        trials.append(record)
    passed = [t for t in trials if t['passed']]
    if not passed or passed[0]['batch_size'] != 1:
        raise RuntimeError(f'Batch size 1 does not fit on this GPU for the worst-case prompt: {trials}')
    best = max(passed, key=lambda t: (t['questions_per_second'], t['batch_size']))
    return dict(new_tokens=new_tokens, trials=trials, selected=best)


def format_table(report):
    GiB = 1024 ** 3
    lines = [f"Worst case: longest prompts, {report['new_tokens']} new tokens each",
             'batch  longest prompt  peak allocated  peak reserved  device used  question/s  result']
    for t in report['trials']:
        if t['passed']:
            lines.append(f"{t['batch_size']:>5}  {t['prompt_tokens_max']:>14}  {t['torch_allocated_peak'] / GiB:>11.2f} GiB"
                         f"  {t['torch_reserved_peak'] / GiB:>9.2f} GiB  {t['gpu_device_used_peak'] / GiB:>7.2f} GiB"
                         f"  {t['questions_per_second']:>10.3f}  ok")
        else:
            lines.append(f"{t['batch_size']:>5}  {t['prompt_tokens_max']:>14}  {'':>15}  {'':>13}  {'':>11}  {'':>10}  out of memory")
    lines.append(f"Selected batch size: {report['selected']['batch_size']} (fastest that fits)")
    return '\n'.join(lines)
