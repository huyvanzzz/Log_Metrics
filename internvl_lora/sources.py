"""Pinned all-split source resolution; no benchmark identity is modified."""
import json
from pathlib import Path
from internvl_benchmark.artifacts import (MODEL_ID, MODEL_REVISION, PREPARED_ID, PREPARED_REVISION, IMAGE_ID, IMAGE_REVISION, model_identity)
from internvl_benchmark.cache import _hash, _paths, frame_key, CAMERAS
PREPARED_HASHES={'train':'ce83a4b7ff83d122a48c264a893cd21126b6e30c738ea8e0efc0ad76f27858d2','val':'cdba02f9602eebc508a83936205d3eff9aa2e4979d34fe9e18663915b62f8f2b','test':'0459b3120bcacd35044613ae89c653d01671344ae5bff28e701bd160cfc5c112'}
COUNTS=dict(train=341381,val=19785,test=16817)
FRAME_COUNTS=dict(train=3673,val=210,test=189)

def resolve_sources(checkpoint='',prepared_input=''):
    from huggingface_hub import snapshot_download,hf_hub_download
    if not checkpoint or not prepared_input:
        import shutil
        from huggingface_hub.constants import HF_HUB_CACHE
        storage=Path(HF_HUB_CACHE)
        while not storage.exists():storage=storage.parent
        # Conservative reservation before downloading either source; downloaded
        # weights/prepared inputs remain on this actual Hub-cache filesystem.
        required=(4411571040 if not checkpoint else 0)+(357664771 if not prepared_input else 0)
        if shutil.disk_usage(storage).free<required:raise OSError('Insufficient Hub-cache filesystem space for pinned sources')
    model=Path(checkpoint) if checkpoint else Path(snapshot_download(MODEL_ID,revision=MODEL_REVISION,allow_patterns=['*.json','*.py','*.safetensors','*.model','*.txt']))
    verified_model=model_identity(model)
    files={}
    for split in COUNTS:
        if prepared_input:
            found=list(Path(prepared_input).rglob(split+'.jsonl'))
            if len(found)!=1:raise ValueError('Expected exactly one '+split+'.jsonl')
            files[split]=str(found[0].resolve())
        else:files[split]=hf_hub_download(PREPARED_ID,split+'.jsonl',repo_type='dataset',revision=PREPARED_REVISION)
        if _hash(files[split])!=PREPARED_HASHES[split]:raise ValueError('Pinned prepared hash mismatch: '+split)
    return dict(model_dir=str(model.resolve()),model_identity=verified_model,prepared_files=files,prepared_hashes=dict(PREPARED_HASHES))

def frame_catalog(prepared_files,verify=True):
    frames=[];index={};counts={};splits={};owners={};sample_ids=set()
    for split in COUNTS:
        if verify and _hash(prepared_files[split])!=PREPARED_HASHES[split]:raise ValueError('Pinned prepared hash mismatch: '+split)
        keys=[];n=0
        with Path(prepared_files[split]).open(encoding='utf8') as f:
            for line in f:
                if not line.strip():continue
                row=json.loads(line);paths=_paths(row['camera_paths']);key=frame_key(paths);n+=1
                if key in owners and owners[key]!=split:raise ValueError('Frame overlap across splits')
                if verify or 'sample_id' in row:
                    sid=row.get('sample_id')
                    if not isinstance(sid,str) or sid in sample_ids:raise ValueError('Duplicate/missing prepared sample ID')
                    if sid!=f'{split}-{n-1}':raise ValueError('Original prepared sample ID mismatch')
                    sample_ids.add(sid)
                    if type(row.get('eval_id')) is not int or row['eval_id']!=n-1:raise ValueError('Original eval_id mismatch')
                    if row.get('split')!=split:raise ValueError('Prepared split mismatch')
                owners[key]=split
                if key not in index:index[key]=len(frames);frames.append(dict(zip(CAMERAS,paths)));keys.append(key)
        counts[split]=n;splits[split]=keys
    if verify and (counts!=COUNTS or {s:len(k) for s,k in splits.items()}!=FRAME_COUNTS or len({p for f in frames for p in f.values()})!=24432):raise ValueError('Prepared coverage mismatch')
    return dict(frames=frames,index=index,split_counts=counts,split_frames=splits,source_identity=dict(prepared_id=PREPARED_ID,prepared_revision=PREPARED_REVISION,prepared_hashes={s:_hash(p) for s,p in prepared_files.items()},image_id=IMAGE_ID,image_revision=IMAGE_REVISION))
