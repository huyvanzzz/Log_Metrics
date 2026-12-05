"""CPU-only checkpoint controller. Torch/model allocations stay in child processes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from filelock import FileLock

MODEL_ID='OpenGVLab/InternVL2_5-2B'
REVISION='573169ee54df216786bb9a189e9a32a060a008cf'
TARGETS=('attention.wqkv','attention.wo','feed_forward.w1','feed_forward.w2','feed_forward.w3')
_PROCESSES={}

def sha256_file(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def base_identity(path):
    from internvl_benchmark.artifacts import model_identity
    return model_identity(path)

def validate_adapter_config(config):
    if config.get('peft_type')!='LORA' or config.get('r')!=32 or config.get('lora_alpha')!=64 or config.get('bias','none')!='none':
        raise ValueError('Adapter must use the approved rank32 alpha64 LoRA recipe')
    targets=config.get('target_modules',[])
    if not isinstance(targets,(list,tuple,set)) or not targets:
        raise ValueError('Unexpected adapter target modules: expected wqkv, wo, w1, w2, w3 or their full module paths')
    canonical=set()
    for target in targets:
        # PEFT accepts exact short suffixes as well as full native module paths.
        # Validate aliases without rewriting the uploaded config or tensor keys;
        # merge_worker independently verifies all 120 modules / 240 tensors.
        matched=[name for name in TARGETS if isinstance(target,str) and
                 (target==name.rsplit('.',1)[-1] or target==name or target.endswith('.'+name))]
        if len(matched)!=1:raise ValueError(f'Unexpected adapter target module: {target!r}')
        canonical.add(matched[0])
    if canonical!=set(TARGETS):raise ValueError('Incomplete adapter target modules')
    if config.get('base_model_name_or_path')!=MODEL_ID or config.get('revision')!=REVISION:raise ValueError('Adapter base identity differs from pinned InternVL')
    for name in ('modules_to_save','use_dora','use_rslora','rank_pattern','alpha_pattern','fan_in_fan_out','layer_replication','layers_to_transform'):
        if config.get(name):raise ValueError('Unsupported adapter option: '+name)
    return config

def resolve_adapter(repo,revision,*,adapter_input=None):
    if not repo or not revision:raise ValueError('ADAPTER_REPO and ADAPTER_REVISION are required')
    from huggingface_hub import HfApi,snapshot_download
    commit=HfApi().model_info(repo,revision=revision).sha
    if not isinstance(commit,str) or len(commit)!=40:raise ValueError('Adapter revision did not resolve to immutable commit')
    root=Path(adapter_input or snapshot_download(repo,revision=commit,allow_patterns=['adapter_config.json','adapter_model.safetensors']))
    config=validate_adapter_config(json.loads((root/'adapter_config.json').read_text(encoding='utf-8')))
    weights=root/'adapter_model.safetensors'
    if not weights.is_file():raise ValueError('Adapter safetensors weights missing')
    # Even explicitly supplied local weights must match the declared HF commit.
    remote=Path(snapshot_download(repo,revision=commit,allow_patterns=['adapter_config.json','adapter_model.safetensors']))
    hashes={n:sha256_file(root/n) for n in ('adapter_config.json','adapter_model.safetensors')}
    if any(sha256_file(remote/n)!=h for n,h in hashes.items()):raise ValueError('Local adapter does not match pinned HF commit')
    return dict(path=str(root.resolve()),repo=repo,revision=commit,hashes=hashes,config=config)

def verify_artifact(path):
    root=Path(path);manifest=root/'manifest.json'
    if not manifest.is_file():raise ValueError('Merged artifact is not complete')
    value=json.loads(manifest.read_text(encoding='utf-8'))
    if value.get('status')!='complete' or value.get('schema')!='internvl-analysis-merged-v1' or value.get('dtype')!='float16':raise ValueError('Merged artifact is not complete or has wrong schema')
    if not value.get('files'):raise ValueError('Merged artifact file hashes missing')
    for name,digest in value['files'].items():
        candidate=(root/name).resolve()
        if not candidate.is_relative_to(root.resolve()) or not candidate.is_file() or sha256_file(candidate)!=digest:raise ValueError('Merged artifact hash mismatch: '+name)
    return dict(value,path=str(root.resolve()),native_dir=str(root.resolve()))

def prepare_model(base_dir,adapter_repo,adapter_revision,destination,*,adapter_input=None):
    root=Path(destination);root.parent.mkdir(parents=True,exist_ok=True)
    adapter=resolve_adapter(adapter_repo,adapter_revision,adapter_input=adapter_input)
    identity=dict(base=base_identity(base_dir),adapter={k:v for k,v in adapter.items() if k not in ('path','config')},merge='fp32-cpu-to-fp16-v1',
                  merge_code={name:sha256_file(Path(__file__).parent/name) for name in ('checkpoint.py','merge_worker.py')})
    with FileLock(str(root)+'.lock'):
        if (root/'manifest.json').exists():
            result=verify_artifact(root)
            if result.get('identity')!=identity:raise ValueError('Merged artifact identity mismatch; choose a new directory')
            return dict(result,adapter_dir=adapter['path'])
        root.mkdir(parents=True,exist_ok=True)
        request=root.parent/(root.name+'.merge-request.json')
        request.write_text(json.dumps(dict(base_dir=str(Path(base_dir).resolve()),adapter_dir=adapter['path'],output=str(root.resolve()),identity=identity)),encoding='utf-8')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
        # Notebook sys.path changes are not inherited by a fresh Python process.
        source_root=str(Path(__file__).resolve().parent.parent)
        env['PYTHONPATH']=os.pathsep.join([source_root]+([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log=root.parent/(root.name+'.merge.log')
        with log.open('a',encoding='utf-8') as handle:
            process=subprocess.Popen([sys.executable,'-m','internvl_analysis.merge_worker','--request',str(request)],env=env,stdout=handle,stderr=subprocess.STDOUT)
            _PROCESSES[process.pid]=process
            registry=Path(tempfile.gettempdir())/'internvl-analysis-processes';registry.mkdir(parents=True,exist_ok=True)
            registration=registry/f'worker-{process.pid}.json';temporary=registration.with_suffix('.tmp')
            try:
                temporary.write_text(json.dumps(dict(pid=process.pid,stage='merge',output=str(root.resolve()))),encoding='utf-8');os.replace(temporary,registration)
                from tqdm.auto import tqdm
                print('CPU merge log:',log,flush=True)
                with tqdm(total=None,desc='FP32 CPU merge',unit='s',bar_format='{desc}: {elapsed}') as bar:
                    while True:
                        try:returncode=process.wait(timeout=1);break
                        except subprocess.TimeoutExpired:bar.update(1);bar.refresh()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                raise
            finally:
                registration.unlink(missing_ok=True);temporary.unlink(missing_ok=True);_PROCESSES.pop(process.pid,None)
        if returncode:raise RuntimeError('CPU merge subprocess failed; see '+str(log))
        result=verify_artifact(root)
        if result.get('identity')!=identity:raise ValueError('Merged artifact identity mismatch')
        return dict(result,adapter_dir=adapter['path'])

def load_merged(path,device):
    verify_artifact(path)
    from internvl_benchmark.adapter import load_llm,build_adapter
    return build_adapter(load_llm(path,device)).requires_grad_(False)

def load_reference(base_dir,adapter_dir,device):
    """Unmerged FP16 oracle; caller must release it before loading merged model."""
    import torch
    from peft import PeftModel
    from internvl_benchmark.adapter import load_llm,build_adapter
    validate_adapter_config(json.loads((Path(adapter_dir)/'adapter_config.json').read_text(encoding='utf-8')))
    native=load_llm(base_dir,device)
    model=PeftModel.from_pretrained(native,str(adapter_dir),is_trainable=False).to(dtype=torch.float16).eval()
    build_adapter(model.get_base_model())
    return model.get_base_model().requires_grad_(False)
