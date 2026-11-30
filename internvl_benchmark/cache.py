"""Crash resumable, integrity checked projected visual features."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path, PurePosixPath
import numpy as np

CAMERAS=('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')
PREPROCESS={'rgb':True,'resize':[448,448],'interpolation':'bicubic','mean':[.485,.456,.406],'std':[.229,.224,.225],'dynamic_tiles':False}

def _hash(path):
    h=hashlib.sha256();path=Path(path)
    from tqdm.auto import tqdm
    with path.open('rb') as f,tqdm(total=path.stat().st_size,desc=f'SHA256 {path.name}',unit='B',unit_scale=True,disable=path.stat().st_size<64*1024*1024) as progress:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block);progress.update(len(block))
    return h.hexdigest()

def _json(path,obj):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf8') as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def _read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def _paths(paths):
    values=[paths[k] for k in CAMERAS] if isinstance(paths,dict) else list(paths)
    if len(values)!=6:raise ValueError('Expected six camera paths')
    result=[]
    for raw in values:
        raw=str(raw).replace('\\','/');p=PurePosixPath(raw)
        if p.is_absolute() or '..' in p.parts or ':' in raw:raise ValueError('Unsafe image path')
        result.append(p.as_posix())
    return result

def frame_key(paths):return hashlib.sha256(json.dumps(_paths(paths),separators=(',',':')).encode()).hexdigest()
def _signature(path):
    s=Path(path).stat();return [s.st_size,s.st_mtime_ns]

def validate_cache(path,*,model_identity,frame_paths=None):
    path=Path(path).resolve();m=_read(path/'manifest.json');index=_read(path/'index.json')
    if not m.get('complete') or m['model_identity']!=model_identity:raise ValueError('Incomplete or incompatible cache')
    from .config import MODEL_ID,PREPARED_ID,PREPARED_REVISION,PREPARED_SHA256,IMAGE_ID,IMAGE_REVISION
    if model_identity.get('model_id')==MODEL_ID:
        if m['shape'][1:]!=[6,256,2048]:raise ValueError('Production cache geometry mismatch')
        expected={'prepared_id':PREPARED_ID,'prepared_revision':PREPARED_REVISION,'test_sha256':PREPARED_SHA256,
                  'image_id':IMAGE_ID,'image_revision':IMAGE_REVISION}
        parity=m.get('native_parity',{})
        if (any(m.get('sources',{}).get(k)!=v for k,v in expected.items())
            or parity.get('native_extract_feature')!='bitwise_equal'
            or parity.get('preprocessing')!='official_torchvision_equal'
            or parity.get('frame_key') not in index
            or parity.get('source_sha256')!=model_identity.get('config_code_tokenizer_hashes',{}).get('modeling_internvl_chat.py')):
            raise ValueError('Production cache provenance/native parity mismatch')
    if m['camera_order']!=list(CAMERAS) or m['preprocessing']!=PREPROCESS:raise ValueError('Cache preprocessing mismatch')
    if m['index_sha256']!=_hash(path/'index.json') or m['payload_sha256']!=_hash(path/'projected.npy'):raise ValueError('Cache checksum mismatch')
    if sorted(index.values())!=list(range(len(index))):raise ValueError('Invalid cache index')
    if frame_paths is not None and list(index)!=list(dict.fromkeys(frame_key(p) for p in frame_paths)):
        # JSON object order is not semantically significant; compare feature indices instead.
        expected={k:i for i,k in enumerate(dict.fromkeys(frame_key(p) for p in frame_paths))}
        if index!=expected:raise ValueError('Cache frame alignment mismatch')
    a=np.load(path/'projected.npy',mmap_mode='r',allow_pickle=False)
    if list(a.shape)!=m['shape'] or a.dtype!=np.float16 or a.shape[0]!=len(index) or a.shape[1]!=6:raise ValueError('Cache geometry/dtype mismatch')
    if len(m['frame_sha256'])!=len(index):raise ValueError('Missing frame checksums')
    for i,h in enumerate(m['frame_sha256']):
        if not np.isfinite(a[i]).all():raise ValueError('Nonfinite cache')
        if hashlib.sha256(a[i].tobytes()).hexdigest()!=h:raise ValueError('Frame checksum mismatch')
    return {'path':str(path),'manifest':m,'index':index,'signatures':{name:_signature(path/name) for name in ('manifest.json','index.json','projected.npy')}}

class CacheReader:
    def __init__(self,receipt):
        self.path=Path(receipt['path']);self.index=receipt['index'];self.manifest=receipt['manifest']
        for name,sig in receipt['signatures'].items():
            if _signature(self.path/name)!=sig:raise ValueError('Cache changed after validation')
        self.array=np.load(self.path/'projected.npy',mmap_mode='r',allow_pickle=False)
    def __getitem__(self,index):return self.array[index]

def open_cache(receipt):return CacheReader(receipt)

def _build_frames(path,frames,model_identity,extractor,*,geometry=(6,256,2048),source_identity=None):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    frames=list({frame_key(p):_paths(p) for p in frames}.values())
    index={frame_key(p):i for i,p in enumerate(frames)};shape=(len(frames),*geometry)
    identity={'model_identity':model_identity,'shape':list(shape),'camera_order':list(CAMERAS),'preprocessing':PREPROCESS,'sources':source_identity or {}}
    if (path/'manifest.json').exists():
        receipt=validate_cache(path,model_identity=model_identity,frame_paths=frames)
        if receipt['manifest']['shape']!=list(shape):raise ValueError('Cache geometry mismatch')
        return receipt
    progress=path/'progress.json'; hashes=[];parity={}
    if progress.exists():
        state=_read(progress)
        if state['identity']!=identity or state['index']!=index:raise ValueError('Partial cache identity mismatch')
        hashes=state['frame_sha256'];parity=state.get('native_parity',{});a=np.load(path/'projected.npy',mmap_mode='r+',allow_pickle=False)
        if a.shape!=shape or a.dtype!=np.float16:raise ValueError('Partial cache geometry mismatch')
        for i,h in enumerate(hashes):
            if hashlib.sha256(a[i].tobytes()).hexdigest()!=h or not np.isfinite(a[i]).all():raise ValueError('Partial frame corruption')
    else:
        a=np.lib.format.open_memmap(path/'projected.npy',mode='w+',dtype=np.float16,shape=shape)
        _json(progress,{'identity':identity,'index':index,'frame_sha256':[],'native_parity':{}})
    from tqdm.auto import tqdm
    for i in tqdm(range(len(hashes),len(frames)),initial=len(hashes),total=len(frames),desc='Project frames',unit='frame'):
        _json(path/'status.json',{'completed':i,'total':len(frames),'heartbeat':time.time(),'stage':'projecting'})
        value=extractor(frames[i])
        if value.dtype!=np.float16 or value.shape!=geometry or not np.isfinite(value).all():raise ValueError('Invalid projected feature dtype/geometry/values')
        a[i]=value;a.flush()
        with (path/'projected.npy').open('r+b') as f:os.fsync(f.fileno())
        hashes.append(hashlib.sha256(value.tobytes()).hexdigest())
        parity=getattr(extractor,'parity',{}) or parity
        _json(progress,{'identity':identity,'index':index,'frame_sha256':hashes,'native_parity':parity})
        _json(path/'status.json',{'completed':i+1,'total':len(frames),'heartbeat':time.time(),'stage':'projecting'})
    del a
    _json(path/'index.json',index)
    (path/'README.md').write_text('InternVL2.5 native projected image features. FP16 [frame, camera, 256, 2048].\nCamera order: '+', '.join(CAMERAS)+'\nRGB, bicubic 448x448, ImageNet normalization; one tile per camera. Frozen projector inference on the prepared test split only; no projector training or tuning.\n',encoding='utf8')
    # All frames were checked before their durable commit. Publish completion last.
    _json(path/'manifest.json',{**identity,'complete':True,'frame_sha256':hashes,'native_parity':parity,'payload_sha256':_hash(path/'projected.npy'),'index_sha256':_hash(path/'index.json')})
    _json(path/'status.json',{'completed':len(frames),'total':len(frames),'heartbeat':time.time(),'stage':'complete'})
    # The notebook parent performs full payload validation once before launch.
    return {'path':str(path.resolve()),'manifest':_read(path/'manifest.json'),'index':index,
            'signatures':{name:_signature(path/name) for name in ('manifest.json','index.json','projected.npy')}}


def _resolve_images(frames,image_input,destination,*,download_workers=8):
    """Fetch only missing test images; aggregate completion progress, shared 429 backoff."""
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from collections import defaultdict
    from email.utils import parsedate_to_datetime
    import datetime
    import threading
    from requests import ConnectionError,Timeout
    from huggingface_hub.utils import are_progress_bars_disabled,disable_progress_bars,enable_progress_bars
    from .artifacts import IMAGE_ID,IMAGE_REVISION
    if type(download_workers) is not int or not 1<=download_workers<=32:
        raise ValueError('IMAGE_DOWNLOAD_WORKERS must be an integer from 1 to 32')
    paths=list(dict.fromkeys(p for frame in frames for p in _paths(frame)))
    root=Path(image_input) if image_input else Path(destination)
    root.mkdir(parents=True,exist_ok=True)
    resolved={};missing=[];by_name=None
    for raw in paths:
        relative=raw[5:] if raw.startswith('data/') else raw
        candidates=[root/raw,root/relative]
        found=next((p for p in candidates if p.is_file()),None)
        if found is None and image_input:
            if by_name is None:
                by_name=defaultdict(list)
                for candidate in root.rglob('*'):
                    if candidate.is_file():by_name[candidate.name].append(candidate)
            matches=by_name[Path(raw).name]
            if len(matches)==1:found=matches[0]
        if found is not None:resolved[raw]=found
        elif image_input:raise FileNotFoundError(f'Missing requested image: {raw}')
        else:missing.append((raw,relative))
    if not missing:
        print(f'Reusing {len(resolved)} local test images; no image downloads.',flush=True)
        return resolved
    throttle=threading.Lock();next_allowed=[0.]
    def wait_for_server():
        while True:
            with throttle:delay=next_allowed[0]-time.monotonic()
            if delay<=0:return
            time.sleep(delay)
    def retry_delay(exc,attempt):
        response=getattr(exc,'response',None)
        header=response.headers.get('Retry-After') if response is not None else None
        if header is not None:
            try:return max(0.,float(header))
            except ValueError:
                try:
                    stamp=parsedate_to_datetime(header)
                    if stamp.tzinfo is None:stamp=stamp.replace(tzinfo=datetime.timezone.utc)
                    return max(0.,stamp.timestamp()-time.time())
                except (TypeError,ValueError,OverflowError):pass
        return float(2**attempt)
    def download(item):
        raw,relative=item
        from huggingface_hub import hf_hub_download
        for attempt in range(4):
            wait_for_server()
            try:return raw,Path(hf_hub_download(IMAGE_ID,relative,repo_type='dataset',revision=IMAGE_REVISION,local_dir=str(root)))
            except Exception as exc:
                response=getattr(exc,'response',None)
                status=response.status_code if response is not None else None
                transient=(status==429 or status is not None and 500<=status<600
                           or status is None and isinstance(exc,(ConnectionError,Timeout,OSError)))
                if not transient or attempt==3:raise
                delay=retry_delay(exc,attempt)
                if status==429:
                    with throttle:next_allowed[0]=max(next_allowed[0],time.monotonic()+delay)
                else:time.sleep(delay)
    from tqdm.auto import tqdm
    groups=('huggingface_hub.http_get','huggingface_hub.xet_get')
    old_bars={name:are_progress_bars_disabled(name) for name in groups}
    for name in groups:disable_progress_bars(name)
    try:
        with ThreadPoolExecutor(max_workers=min(download_workers,len(missing))) as pool, \
             tqdm(total=len(paths),initial=len(resolved),desc='Test images',unit='image') as progress:
            progress.set_postfix(workers=min(download_workers,len(missing)),reused=len(resolved))
            futures=[pool.submit(download,item) for item in missing]
            try:
                for future in as_completed(futures):
                    raw,path=future.result();resolved[raw]=path;progress.update(1)
            except BaseException:
                for future in futures:future.cancel()
                raise
    finally:
        for name,was_disabled in old_bars.items():
            if not was_disabled:enable_progress_bars(name)
    return resolved

def _project_native(vision,mlp,cfg,pixels):
    output=vision(pixel_values=pixels,output_hidden_states=cfg['select_layer']!=-1,return_dict=True)
    x=output.last_hidden_state if cfg['select_layer']==-1 else output.hidden_states[cfg['select_layer']]
    x=x[:,1:,:];n,t,c=x.shape;w=h=int(t**.5);scale=cfg['downsample_ratio']
    x=x.reshape(n,w,h,c).view(n,w,int(h*scale),int(c/scale)).permute(0,2,1,3).contiguous()
    x=x.view(n,int(h*scale),int(w*scale),int(c/(scale*scale)))
    if cfg['ps_version']!='v1':x=x.permute(0,2,1,3).contiguous()
    return mlp(x.reshape(n,-1,x.shape[-1]))

def _native_oracle(model_dir,vision,mlp,cfg):
    """Bind the exact pinned native methods without importing/constructing its LLM."""
    import ast
    import warnings
    from types import SimpleNamespace, MethodType
    tree=ast.parse((Path(model_dir)/'modeling_internvl_chat.py').read_text(encoding='utf8'))
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='InternVLChatModel')
    methods=[node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name in ('pixel_shuffle','extract_feature')]
    namespace={'warnings':warnings}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[])),str(Path(model_dir)/'modeling_internvl_chat.py'),'exec'),namespace)
    harness=SimpleNamespace(vision_model=vision,mlp1=mlp,select_layer=cfg['select_layer'],downsample_ratio=cfg['downsample_ratio'],ps_version=cfg['ps_version'])
    harness.pixel_shuffle=MethodType(namespace['pixel_shuffle'],harness)
    return MethodType(namespace['extract_feature'],harness)

def _native_extractor(model_dir,image_paths):
    """Instantiate only native vision encoder and MLP; never construct the LLM."""
    import torch
    from safetensors import safe_open
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from PIL import Image
    if not torch.cuda.is_available():raise RuntimeError('Projection requires CUDA device 0')
    root=Path(model_dir);cfg=_read(root/'config.json')
    llm=cfg['llm_config'];vcfg=cfg['vision_config']
    if (llm['hidden_size'],llm['num_hidden_layers'],llm['num_key_value_heads'],vcfg['hidden_size'],vcfg['patch_size'],cfg['downsample_ratio'],cfg['ps_version'])!=(2048,24,8,1024,14,.5,'v2'):raise ValueError('Pinned InternVL architecture mismatch')
    VisionConfig=get_class_from_dynamic_module('configuration_intern_vit.InternVisionConfig',str(root))
    VisionModel=get_class_from_dynamic_module('modeling_intern_vit.InternVisionModel',str(root))
    vc=VisionConfig(**cfg['vision_config']);vc.use_flash_attn=False
    vision=VisionModel(vc).eval()
    dim=vc.hidden_size*int(1/cfg['downsample_ratio'])**2;hidden=cfg['llm_config']['hidden_size']
    mlp=torch.nn.Sequential(torch.nn.LayerNorm(dim),torch.nn.Linear(dim,hidden),torch.nn.GELU(),torch.nn.Linear(hidden,hidden)).eval()
    vision_state={};mlp_state={}
    for shard in sorted(root.glob('*.safetensors')):
        with safe_open(str(shard),framework='pt',device='cpu') as f:
            for key in f.keys():
                if key.startswith('vision_model.'):vision_state[key[len('vision_model.'):]]=f.get_tensor(key)
                elif key.startswith('mlp1.'):mlp_state[key[len('mlp1.'):]]=f.get_tensor(key)
    vision.load_state_dict(vision_state,strict=True);mlp.load_state_dict(mlp_state,strict=True)
    del vision_state,mlp_state
    vision=vision.to(device='cuda:0',dtype=torch.float16);mlp=mlp.to(device='cuda:0',dtype=torch.float16)
    mean=torch.tensor(PREPROCESS['mean']).view(3,1,1);std=torch.tensor(PREPROCESS['std']).view(3,1,1)
    oracle=_native_oracle(root,vision,mlp,cfg)
    def extract(paths):
        pixels=[]
        originals=[]
        for path in paths:
            with Image.open(image_paths[path]) as image:
                image=image.convert('RGB')
                originals.append(image.copy())
                image=image.resize((448,448),resample=Image.Resampling.BICUBIC)
                x=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255
                pixels.append((x-mean)/std)
        with torch.inference_mode():
            batch=torch.stack(pixels).to('cuda:0',torch.float16)
            projected=_project_native(vision,mlp,cfg,batch)
            if not extract.parity:
                from torchvision import transforms
                official=transforms.Compose([transforms.Resize((448,448),interpolation=transforms.InterpolationMode.BICUBIC),transforms.ToTensor(),transforms.Normalize(mean=PREPROCESS['mean'],std=PREPROCESS['std'])])
                official_pixels=torch.stack([official(image) for image in originals])
                if not torch.equal(official_pixels,torch.stack(pixels)):raise ValueError('Official normalization parity failed')
                expected=oracle(batch)
                torch.testing.assert_close(projected,expected,rtol=0,atol=0)
                extract.parity={'native_extract_feature':'bitwise_equal','preprocessing':'official_torchvision_equal','source_sha256':_hash(root/'modeling_internvl_chat.py'),'frame_key':frame_key(paths)}
            return projected.cpu().numpy()
    extract.parity={}
    return extract

def build_cache(config_path):
    config=_read(config_path);model_id=config.get('model_identity')
    if model_id is None:
        from .artifacts import model_identity
        model_id=model_identity(config['model_dir'])
    frames=[];seen=set()
    with Path(config['prepared_file']).open(encoding='utf8') as f:
        for line in f:
            if not line.strip():continue
            row=json.loads(line);paths=row['camera_paths'];key=frame_key(paths)
            if key not in seen:frames.append(_paths(paths));seen.add(key)
    target=Path(config['output_cache'])
    if (target/'manifest.json').is_file():return validate_cache(target,model_identity=model_id,frame_paths=frames)
    target.mkdir(parents=True,exist_ok=True)
    _json(target/'status.json',{'completed':0,'total':len(frames),'heartbeat':time.time(),'stage':'images'})
    image_paths=_resolve_images(frames,config.get('image_input',''),target.parent/'requested_images')
    _json(target/'status.json',{'completed':0,'total':len(frames),'heartbeat':time.time(),'stage':'loading vision projector'})
    extractor=_native_extractor(config['model_dir'],image_paths)
    from .artifacts import PREPARED_ID,PREPARED_REVISION,IMAGE_ID,IMAGE_REVISION
    sources={'prepared_id':PREPARED_ID,'prepared_revision':PREPARED_REVISION,'test_sha256':_hash(config['prepared_file']),'image_id':IMAGE_ID,'image_revision':IMAGE_REVISION}
    return _build_frames(target,frames,model_id,extractor,source_identity=sources)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    build_cache(parser.parse_args().config)

if __name__=='__main__':main()
