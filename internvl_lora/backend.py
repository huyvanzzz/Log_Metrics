"""Verified fused attention selection; never enables CUDA math fallback."""
import contextlib
import platform
import torch

def inspect_environment():
    import sys
    system=platform.system().lower()
    machine=platform.machine().lower()
    platform_tag='linux_x86_64' if system=='linux' and machine in ('x86_64','amd64') else f'{system}_{machine}'
    result=dict(python=platform.python_version(),python_tag=f'cp{sys.version_info.major}{sys.version_info.minor}',platform_tag=platform_tag,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),torch=torch.__version__,cuda=torch.version.cuda,cuda_available=torch.cuda.is_available())
    if result['cuda_available']:
        p=torch.cuda.get_device_properties(0)
        result.update(gpu=p.name,total_vram=p.total_memory,compute_capability=list(torch.cuda.get_device_capability(0)))
    return result

def fused_context(device):
    if torch.device(device).type!='cuda': return contextlib.nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION])

def verify_backend(name,device='cuda:0'):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for fused training')
    with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
        q=torch.randn(2,8,128,64,device=device,dtype=torch.bfloat16,requires_grad=True)
        if name=='flash_attention_2':
            from flash_attn import flash_attn_func
            y=flash_attn_func(q.transpose(1,2),q.transpose(1,2),q.transpose(1,2),causal=True)
        elif name=='sdpa':
            with fused_context(device): y=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
        else: raise ValueError(f'Unsupported backend {name}')
        y.float().square().mean().backward()
        if not torch.isfinite(q.grad).all(): raise RuntimeError('Nonfinite fused backward')
        torch.cuda.synchronize(device)
    return name

def select_backend():
    env=inspect_environment()
    if not env['cuda_available']: raise RuntimeError('CUDA is required for full training')
    errors={}
    for name in ('flash_attention_2','sdpa'):
        try:
            verify_backend(name)
            return dict(environment=env,backend=name,verified_forward_backward=True)
        except (ImportError,OSError,RuntimeError) as exc: errors[name]=str(exc)
    raise RuntimeError(f'No verified fused attention backend: {errors}')

OFFICIAL_RELEASE='v2.8.3.post2'

def resolve_official_wheel(assets,environment):
    """Pure exact ABI resolver. Absence means fused SDPA, never a source build."""
    import re
    from urllib.parse import urlparse,unquote
    env=environment
    if not env.get('cuda') or not env.get('python_tag') or not env.get('platform_tag'): return None
    torch_version=re.match(r'(\d+)\.(\d+)',env['torch'])
    if not torch_version: return None
    version='.'.join(torch_version.groups())
    cuda_major=str(env['cuda']).split('.')[0]
    abi='TRUE' if env.get('cxx11_abi') else 'FALSE'
    tag=env['python_tag']; system=env['platform_tag']
    expected=f'flash_attn-2.8.3.post2+cu{cuda_major}torch{version}cxx11abi{abi}-{tag}-{tag}-{system}.whl'
    prefix=f'/Dao-AILab/flash-attention/releases/download/{OFFICIAL_RELEASE}/'
    matches=[]
    for asset in assets:
        url=asset.get('browser_download_url',''); parsed=urlparse(url)
        if asset.get('name')!=expected or parsed.scheme!='https' or parsed.netloc!='github.com': continue
        if unquote(parsed.path)!=prefix+expected or parsed.query or parsed.fragment: continue
        matches.append(url)
    return matches[0] if len(matches)==1 else None

def _release_assets():
    import requests
    response=requests.get(f'https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/{OFFICIAL_RELEASE}',timeout=20,headers={'Accept':'application/vnd.github+json'})
    response.raise_for_status()
    return response.json()['assets']

def _install_wheel(url):
    import subprocess,sys
    subprocess.run([sys.executable,'-m','pip','install','--no-deps',url],check=True,timeout=120)
    import importlib
    importlib.invalidate_caches()

def prepare_backend():
    """Verify installed FA2, then try one matching official binary, then SDPA."""
    env=inspect_environment()
    if not env['cuda_available']: raise RuntimeError('CUDA is required for full training')
    errors={}; wheel_url=None
    try:
        verify_backend('flash_attention_2')
        return dict(environment=env,backend='flash_attention_2',verified_forward_backward=True,wheel_url=None,attempts=errors)
    except (ImportError,OSError,RuntimeError) as exc: errors['installed_flash_attention_2']=str(exc)
    try:
        wheel_url=resolve_official_wheel(_release_assets(),env)
        if wheel_url:
            _install_wheel(wheel_url)
            verify_backend('flash_attention_2')
            return dict(environment=env,backend='flash_attention_2',verified_forward_backward=True,wheel_url=wheel_url,attempts=errors)
        errors['official_wheel']='No official wheel matches Python, Torch, CUDA major, CXX ABI and platform'
    except Exception as exc:
        errors['official_wheel']=f'{type(exc).__name__}: {exc}'
    try:
        verify_backend('sdpa')
    except (ImportError,OSError,RuntimeError) as exc:
        errors['sdpa']=str(exc)
        raise RuntimeError(f'No verified fused attention backend: {errors}') from exc
    return dict(environment=env,backend='sdpa',verified_forward_backward=True,wheel_url=wheel_url,attempts=errors)
