"""Resolve pinned artifacts; raw images are deliberately deferred until projection."""
from pathlib import Path
from .cache import _hash
from .config import PREPARED_SHA256

MODEL_ID='OpenGVLab/InternVL2_5-2B'
MODEL_REVISION='573169ee54df216786bb9a189e9a32a060a008cf'
PREPARED_ID='huyvanzzz/prepared_data'
PREPARED_REVISION='d2a6914f681dbb9148c4ac11e6fa92452010506e'
IMAGE_ID='minhdang0901/drivelm-nuscenes-v1-0'
IMAGE_REVISION='6c4336a5279eaba3f3dfc5b525cc6ba57d55d61a'

PINNED_FILES = {'added_tokens.json': {'size': 179, 'git_blob': '35f5893c8e29d6102945a953529819a2d56c62a9'}, 'config.json': {'size': 4053, 'git_blob': 'ecf99b56a4851e452eb5ee4e1d93ebd916a47855'}, 'configuration_intern_vit.py': {'size': 5548, 'git_blob': '7e630c456eb9cf350e55bf850c3ff72f445a7e17'}, 'configuration_internlm2.py': {'size': 7005, 'git_blob': '282b13b1e2066ecc074ecae87b35a19d251f0ed7'}, 'configuration_internvl_chat.py': {'size': 4088, 'git_blob': '50d3ee82772f8abb4fa1ae6a7c80899df7ddd941'}, 'conversation.py': {'size': 15309, 'git_blob': '5a771766f21ce3aeeb99b286fb8d188b0038a547'}, 'generation_config.json': {'size': 115, 'git_blob': 'd45dc4fdf649b1096e6d30f54fa59c1366ddecfb'}, 'model.safetensors': {'size': 4411571040, 'sha256': '2135909ed23cb6c934a57a9f7e194c6ab128042a76f8934cdedfa0194181f50d'}, 'modeling_intern_vit.py': {'size': 18106, 'git_blob': '233b0293451a13c7b5211d65633deb73a13b240c'}, 'modeling_internlm2.py': {'size': 61208, 'git_blob': '7c8c24d873f6ecd152d00fd65371e23ead981e1d'}, 'modeling_internvl_chat.py': {'size': 15988, 'git_blob': '6dd05026716317d3483b2abd4a573e61cf1048c7'}, 'preprocessor_config.json': {'size': 287, 'git_blob': 'dfd7e50d9d4e67cd679b16b337b419a0c6cfa849'}, 'special_tokens_map.json': {'size': 844, 'git_blob': 'cbf34a50d27c43ed8d1e2823b800b4e6f66e637a'}, 'tokenization_internlm2.py': {'size': 8791, 'git_blob': '1be581da37ef678de65f2737493fc0ed7160446e'}, 'tokenization_internlm2_fast.py': {'size': 7788, 'git_blob': 'aa0fccbd0f1d029d79e19821f2edcb01b594537c'}, 'tokenizer.model': {'size': 1477754, 'sha256': 'f868398fc4e05ee1e8aeba95ddf18ddcc45b8bce55d5093bead5bbf80429b48b'}, 'tokenizer_config.json': {'size': 4006, 'git_blob': 'c8e0cbeffaa659a63b960b3649d6a3360239b697'}}

def model_identity(directory, *, _expected_manifest=None):
    root=Path(directory)
    import hashlib
    expected=PINNED_FILES if _expected_manifest is None else _expected_manifest
    verified={}
    for name,meta in expected.items():
        path=root/name
        if not path.is_file() or path.stat().st_size!=meta['size']:raise ValueError(f'Pinned checkpoint file missing or size differs: {name}')
        if 'sha256' in meta:
            verified[name]=_hash(path)
            valid=verified[name]==meta['sha256']
        else:
            data=path.read_bytes();valid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==meta['git_blob']
        if not valid:raise ValueError(f'Pinned checkpoint hash mismatch: {name}')
    weights=sorted(root.glob('*.safetensors'))
    if {p.name for p in weights}!={name for name in expected if name.endswith('.safetensors')}:raise ValueError('Pinned checkpoint weight files differ')
    if not weights:raise ValueError('Checkpoint must contain safetensors weights')
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json','.py','.model','.txt','.tiktoken') and '.cache' not in p.relative_to(root).parts)
    return {'model_id':MODEL_ID,'revision':MODEL_REVISION,'weight_hashes':{p.name:verified.get(p.name) or _hash(p) for p in weights},'config_code_tokenizer_hashes':{p.relative_to(root).as_posix():_hash(p) for p in files}}

def resolve_artifacts(output,*,checkpoint='',prepared_input='',image_input=''):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if checkpoint:
        model=Path(checkpoint)
        if not (model/'config.json').is_file():
            found=list(model.rglob('config.json'))
            found=[p.parent for p in found if list(p.parent.glob('*.safetensors'))]
            if len(found)!=1:raise ValueError('Set CHECKPOINT to one InternVL checkpoint directory')
            model=found[0]
    else:
        from huggingface_hub import snapshot_download
        model=Path(snapshot_download(MODEL_ID,revision=MODEL_REVISION,allow_patterns=['*.json','*.py','*.safetensors','*.model','*.txt','*.tiktoken']))
    if prepared_input:
        prepared=Path(prepared_input)
        if prepared.is_dir():
            files=list(prepared.rglob('test.jsonl'))
            if len(files)!=1:raise ValueError('Expected one prepared test.jsonl')
            prepared=files[0]
    else:
        from huggingface_hub import hf_hub_download
        prepared=Path(hf_hub_download(PREPARED_ID,'test.jsonl',repo_type='dataset',revision=PREPARED_REVISION))
    if _hash(prepared)!=PREPARED_SHA256:raise ValueError('Pinned prepared test SHA256 mismatch')
    return {'model_dir':str(model.resolve()),'prepared_file':str(prepared.resolve()),'test_sha256':_hash(prepared),'model_identity':model_identity(model),'image_input':str(image_input)}
