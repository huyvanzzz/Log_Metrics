"""Fresh CPU subprocess: validated FP32 LoRA merge, then FP16 artifact."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
from .checkpoint import validate_adapter_config,sha256_file,TARGETS

def verify_adapter_tensors(native,adapter):
    """PEFT can warn on unknown keys; analysis must reject them before loading."""
    from safetensors import safe_open
    targets={n:m for n,m in native.named_modules() if any(n.endswith(t) for t in TARGETS)}
    if len(targets)!=120:raise ValueError('Base does not expose 120 approved adapted modules')
    expected={}
    for name,module in targets.items():
        expected['base_model.model.'+name+'.lora_A.weight']=(32,module.in_features)
        expected['base_model.model.'+name+'.lora_B.weight']=(module.out_features,32)
    with safe_open(str(Path(adapter)/'adapter_model.safetensors'),framework='pt',device='cpu') as handle:
        if set(handle.keys())!=set(expected):raise ValueError('Adapter tensors missing, unexpected or outside approved modules')
        import torch
        for name,shape in expected.items():
            value=handle.get_tensor(name)
            if tuple(value.shape)!=shape or not torch.isfinite(value).all():raise ValueError('Invalid adapter tensor: '+name)

def merge_module(module):
    """Independent B@A oracle; only one module-sized copy exists at a time."""
    import torch
    with torch.inference_mode():
        expected=module.get_base_layer().weight.detach().clone()
        update=module.lora_B['default'].weight @ module.lora_A['default'].weight
        expected.add_(update,alpha=float(module.scaling['default']));del update
        if not torch.isfinite(expected).all():raise ValueError('Nonfinite merged weights')
        module.merge(safe_merge=True)
        torch.testing.assert_close(module.get_base_layer().weight,expected,atol=1e-6,rtol=1e-5)

def merge(request):
    import torch
    from peft import PeftModel
    from safetensors.torch import save_file
    from internvl_benchmark.adapter import load_llm
    source=Path(request['base_dir']);adapter=Path(request['adapter_dir']);root=Path(request['output'])
    validate_adapter_config(json.loads((adapter/'adapter_config.json').read_text()))
    import psutil
    free=psutil.virtual_memory().available
    if free<12*1024**3:raise MemoryError('FP32 merge requires at least 12 GiB available CPU RAM; close other workloads')
    if shutil.disk_usage(root.parent).free<5*1024**3:raise OSError('Insufficient disk for merged language artifact')
    started=time.monotonic();native=load_llm(source,'cpu')
    if any(p.dtype!=torch.float32 for p in native.parameters()):raise ValueError('Merge base must be FP32')
    verify_adapter_tensors(native,adapter)
    model=PeftModel.from_pretrained(native,str(adapter),is_trainable=False).eval()
    adapted=[(n,m) for n,m in model.named_modules() if hasattr(m,'lora_A') and 'default' in m.lora_A]
    if len(adapted)!=120:raise ValueError(f'Expected 120 adapted modules; got {len(adapted)}')
    # Module-wise merge and independent expected update: bounded by largest layer,
    # never clone the full base model. merge_and_unload skips already merged layers.
    with torch.inference_mode():
        for name,module in adapted:
            if not any(name.endswith('.'+t) for t in TARGETS):raise ValueError('Unexpected adapted module: '+name)
            if module.lora_A['default'].weight.dtype!=torch.float32 or module.lora_B['default'].weight.dtype!=torch.float32:raise ValueError('LoRA merge must be FP32')
            merge_module(module)
        model=model.merge_and_unload(safe_merge=True).half().eval()
        for value in model.parameters():
            if not torch.isfinite(value).all():raise ValueError('FP16 cast produced nonfinite weights')
    staging=root/'staging';staging.mkdir(parents=True,exist_ok=True)
    # Existing language-only loader expects this namespace, config and native code.
    # Independent CPU clones only for tied aliases are unnecessary: safetensors
    # receives each tensor separately under native language names.
    state={};seen=set()
    for name,value in model.state_dict().items():
        value=value.detach().cpu().contiguous()
        pointer=value.data_ptr()
        if pointer in seen:value=value.clone()
        seen.add(value.data_ptr());state['language_model.'+name]=value
    save_file(state,str(staging/'model.safetensors'))
    for path in source.iterdir():
        if path.is_file() and path.suffix in ('.py','.json','.model','.txt','.tiktoken') and path.name not in ('model.safetensors.index.json',):shutil.copy2(path,staging/path.name)
    files={p.name:sha256_file(p) for p in staging.iterdir() if p.is_file()}
    # Complete marker is last, after durable payload publication.
    for path in staging.iterdir():
        with path.open('rb') as handle:os.fsync(handle.fileno())
        os.replace(path,root/path.name)
    staging.rmdir()
    if os.name=='nt':peak=int(getattr(psutil.Process().memory_info(),'peak_wset',0))
    else:
        import resource
        peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    manifest=dict(schema='internvl-analysis-merged-v1',status='complete',dtype='float16',identity=request['identity'],files=files,
                  merge_modules=len(adapted),peak_rss_bytes=peak,elapsed_seconds=time.monotonic()-started)
    temporary=root/'manifest.json.tmp';temporary.write_text(json.dumps(manifest,indent=2),encoding='utf-8');os.replace(temporary,root/'manifest.json')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);args=parser.parse_args()
    merge(json.loads(Path(args.request).read_text(encoding='utf-8')))

if __name__=='__main__':main()
