"""Bounded actual-batch CUDA calibration; no optimizer updates."""
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from .backend import inspect_environment
from .model import supervised_loss,set_checkpointing,base_model

def _reserve_optimizer_memory(parameters,device):
    """Account for two FP32 Adam moments plus one FP32 foreach workspace."""
    count=sum(p.numel() for p in parameters)
    buffers=[torch.empty(count,device=device,dtype=torch.float32) for _ in range(3)]
    return buffers,3*count*4

def calibrate(model,batch_factory,output,seconds=180):
    env=inspect_environment()
    if not env['cuda_available']: raise RuntimeError('CUDA required for calibration')
    if not 0<seconds<=180: raise ValueError('Calibration budget must be in (0,180] seconds')
    device=next(model.parameters()).device
    if device.type!='cuda': raise RuntimeError('Calibration model must reside on CUDA')
    started=time.perf_counter(); deadline=started+seconds
    native=base_model(model); previous=getattr(native,'_training_checkpointing',False); training=model.training
    trainables=[p for p in model.parameters() if p.requires_grad]
    grads=[None if p.grad is None else p.grad.detach().clone() for p in trainables]
    states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    attempts=[]
    optimizer_reserve=[]
    try:
        optimizer_reserve,reserve_bytes=_reserve_optimizer_memory(trainables,device)
        model.train()
        sizes=[4,8,16,32,64]
        index=0
        while index<len(sizes) and time.perf_counter()<deadline:
            size=sizes[index]; index+=1
            passed=False
            for checkpoint in (False,True):
                if time.perf_counter()>=deadline: break
                batch=None; loss=None
                set_checkpointing(model,checkpoint); model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                record=dict(microbatch=size,gradient_accumulation_steps=64//size,checkpointing=checkpoint)
                try:
                    batch=batch_factory(size)
                    torch.cuda.synchronize(device); begin=time.perf_counter()
                    loss,tokens=supervised_loss(model,batch); loss.backward(); torch.cuda.synchronize(device)
                    elapsed=time.perf_counter()-begin
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite calibration loss')
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in trainables): raise RuntimeError('Missing or nonfinite calibration adapter gradients')
                    sequence_length=int(batch['input_ids'].shape[1] if 'input_ids' in batch else batch['inputs_embeds'].shape[1])
                    record.update(passed=True,sequence_length=sequence_length,seconds=elapsed,samples_per_second=size/elapsed,supervised_tokens=tokens,peak_vram_bytes=torch.cuda.max_memory_allocated(device))
                    passed=True
                except torch.cuda.OutOfMemoryError as exc:
                    record.update(passed=False,error='CUDA OOM')
                finally:
                    del loss,batch
                    model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                attempts.append(record)
            if size==4:
                if not passed: sizes=[4,2,1]; index=1
            elif size in (1,2) and passed: break
            elif size>4 and not passed: break
        passes=[x for x in attempts if x['passed']]
        if not passes: raise RuntimeError(f'No calibration batch passed: {attempts}')
        best=max(passes,key=lambda x:x['samples_per_second'])
        report=dict(optimizer_memory_reserve_bytes=reserve_bytes,optimizer_memory_reserve_policy='two FP32 AdamW moments plus one FP32 foreach workspace',environment=env,backend=getattr(native.model.layers[0].attention,'_training_backend','sdpa'),selection='fastest tested passing configuration',budget_seconds=seconds,elapsed_seconds=time.perf_counter()-started,attempts=attempts,selected=best)
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        Path(output).write_text(json.dumps(report,indent=2),encoding='utf-8')
        return report
    finally:
        optimizer_reserve.clear()
        set_checkpointing(model,previous); model.train(training)
        for p,g in zip(trainables,grads): p.grad=g
        random.setstate(states[0]); np.random.set_state(states[1]); torch.set_rng_state(states[2]); torch.cuda.set_rng_state_all(states[3])

