"""Notebook entrypoints. Large cache I/O stays on local disk during training."""
import gc
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import time
import zipfile

from internvl_benchmark.store import atomic_json,digest,identity,read_json

CACHE_FILES=('projected.npy','index.json','manifest.json','README.md')


@contextmanager
def notebook_compute(output,name):
    """A notebook-owned CUDA phase must not leave its kernel PID guard behind."""
    from filelock import FileLock
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    pidfile=output/f'{name}_worker.json'
    with FileLock(str(output/f'{name}.lock'),timeout=0):
        atomic_json(pidfile,dict(pid=os.getpid(),stage=name))
        try:yield
        finally:pidfile.unlink(missing_ok=True)


def download_cache_files(handle,directory,*,names=CACHE_FILES,downloader=None):
    if not re.fullmatch(r'[\w-]+/[\w-]+/versions/[1-9][0-9]*',handle):
        raise ValueError('Set CACHE_DATASET to the published owner/dataset/versions/N pinned handle')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    origin=directory/'.kaggle-source.json'
    if origin.exists() and read_json(origin)['handle']!=handle:
        raise ValueError('Cache download source differs; choose a new local directory')
    if downloader is None:
        import kagglehub
        downloader=kagglehub.dataset_download
    from tqdm.auto import tqdm
    for name in tqdm(names,desc='Kaggle cache files',unit='file'):
        if name not in CACHE_FILES:raise ValueError('Unexpected cache payload file')
        target=directory/name
        if target.is_file():continue
        # Per-file download avoids a second 24 GiB ZIP/extraction copy.
        found=Path(downloader(handle,path=name,output_dir=str(directory)))
        if not target.is_file():
            candidate=found/name if found.is_dir() else found
            if not candidate.is_file():raise FileNotFoundError(f'Download did not provide {name}')
            if candidate.resolve()!=target.resolve():shutil.move(str(candidate),str(target))
    atomic_json(origin,dict(handle=handle))
    return directory


def cache_metadata(local_root,*,cache_input='',dataset=''):
    if cache_input:
        root=Path(cache_input)
    else:
        root=download_cache_files(dataset,Path(local_root)/'projected_cache',names=('index.json','manifest.json','README.md'))
    manifest=read_json(root/'manifest.json');index=read_json(root/'index.json')
    from .cache import SCHEMA
    if manifest.get('schema')!=SCHEMA or not manifest.get('complete') or manifest['shape']!=[4072,6,256,2048]:
        raise ValueError('Expected a completed all-split InternVL LoRA cache')
    if digest(root/'index.json')!=manifest['index_sha256']:raise ValueError('Cache index checksum mismatch')
    return dict(path=str(root.resolve()),index=index,manifest=manifest)


def local_cache(local_root,metadata,*,cache_input='',dataset=''):
    destination=Path(local_root)/'projected_cache'
    destination.mkdir(parents=True,exist_ok=True)
    if cache_input:
        source=Path(cache_input).resolve()
        if source!=destination.resolve():
            required=sum((source/n).stat().st_size for n in CACHE_FILES if not (destination/n).exists())
            if shutil.disk_usage(destination).free<required+6*1024**3:
                raise OSError('Insufficient Colab local disk for cache plus training reserve')
            from tqdm.auto import tqdm
            for name in tqdm(CACHE_FILES,desc='Copy cache to Colab local disk',unit='file'):
                target=destination/name
                if target.exists():
                    if name=='projected.npy' and target.stat().st_size==(source/name).stat().st_size:continue
                    if name!='projected.npy' and digest(target)==digest(source/name):continue
                    raise ValueError('Existing local cache differs; choose a new local cache directory')
                temporary=target.with_suffix(target.suffix+'.copying')
                with (source/name).open('rb') as src,temporary.open('wb') as dst:
                    with tqdm(total=(source/name).stat().st_size,desc=name,unit='B',unit_scale=True) as progress:
                        for block in iter(lambda:src.read(8*1024*1024),b''):
                            dst.write(block);progress.update(len(block))
                    dst.flush();os.fsync(dst.fileno())
                os.replace(temporary,target)
    else:
        size=int(4072*6*256*2048*2)+256
        if not (destination/'projected.npy').exists() and shutil.disk_usage(destination).free<size+6*1024**3:
            raise OSError('Insufficient Colab local disk for cache')
        download_cache_files(dataset,destination)
    from .cache import validate_cache
    receipt=validate_cache(destination,model_identity=metadata['manifest']['model_identity'])
    if receipt['manifest']!=metadata['manifest']:raise ValueError('Downloaded cache metadata changed')
    return receipt


def prepare_colab_inputs(output,drive,metadata,*,checkpoint='',prepared_input=''):
    from .sources import resolve_sources,frame_catalog
    from .inputs import prepare_inputs,load_inputs
    root=Path(output);durable=Path(drive);root.mkdir(parents=True,exist_ok=True);durable.mkdir(parents=True,exist_ok=True)
    artifacts=resolve_sources(checkpoint,prepared_input)
    catalog=frame_catalog(artifacts['prepared_files'])
    if catalog['index']!=metadata['index'] or artifacts['model_identity']!=metadata['manifest']['model_identity']:
        raise ValueError('Prepared/checkpoint identity does not match projected cache')
    if metadata['manifest']['sources']!=catalog['source_identity']:
        raise ValueError('Cache prepared/image provenance mismatch')
    persistent=durable/'inputs'
    receipt=prepare_inputs(artifacts['prepared_files'],artifacts['model_dir'],metadata,persistent)
    local=root/'inputs'
    if not local.exists():
        temporary=root/'inputs.copying'
        if temporary.exists():
            # Preserve interrupted copies; a fresh unique directory makes retry unambiguous.
            temporary=root/f'inputs.copying-{time.time_ns()}'
        shutil.copytree(persistent,temporary)
        load_inputs(temporary)
        os.replace(temporary,local)
    loaded=load_inputs(local)
    if loaded.receipt['fingerprint']!=receipt['fingerprint']:raise ValueError('Local inputs differ from Drive inputs')
    artifacts.update(inputs_dir=str(local.resolve()),inputs_receipt=loaded.receipt)
    atomic_json(root/'artifacts.json',artifacts)
    return artifacts


def calibrate_training(output,drive,artifacts,receipt):
    with notebook_compute(output,'calibration'):
        return _calibrate_training(output,drive,artifacts,receipt)


def _calibrate_training(output,drive,artifacts,receipt):
    from .runtime import RECIPE,measurement_sources,versions
    previous=Path(drive)/'run.json'
    if previous.exists():
        old=read_json(previous)
        expected=dict(recipe=RECIPE,inputs=artifacts['inputs_receipt']['fingerprint'],
            model=artifacts['model_identity'],cache=receipt['manifest'],sources=measurement_sources(),versions=versions())
        if any(old['measurement'].get(k)!=v for k,v in expected.items()):
            raise ValueError('Existing Drive run identity differs; refusing a new calibration over that run')
        from .backend import prepare_backend
        backend=prepare_backend()
        selected=dict(old['measurement']['profile'],backend=backend['backend'],passed=True)
        return dict(backend=backend['backend'],selected=selected,environment=backend['environment'],
                    backend_resolution=backend,
                    resumed_profile=True,selection='existing run; microbatch/GAS preserved')
    from .backend import prepare_backend
    from .model import load_training_model,padded_preflight
    from .inputs import load_inputs
    from .data import make_loader
    from .calibration import calibrate
    import torch
    backend=prepare_backend()
    torch.manual_seed(42);np_seed=42
    import numpy as np
    np.random.seed(np_seed)
    model=load_training_model(artifacts['model_dir'],backend=backend['backend'])
    data=load_inputs(artifacts['inputs_dir']).split('train')
    # Profile the longest real examples, not repeated short dummy prompts.
    lengths=np.diff(data.parent.offsets)[data.start:data.end]
    longest=np.argsort(-lengths,kind='stable')[:64].tolist()
    class LongBatch:
        def __len__(self):return len(longest)
        def __getitem__(self,index):return data[longest[index]]
    def factory(size):return next(iter(make_loader(LongBatch(),receipt,size,shuffle=False,workers=0)))
    try:
        preflight=padded_preflight(model,data,receipt)
        report=calibrate(model,factory,Path(output)/'calibration.json')
        report.update(native_preflight=preflight,backend_resolution=backend)
        atomic_json(Path(output)/'calibration.json',report)
        atomic_json(Path(drive)/'calibration.json',report)
        return report
    finally:
        del model
        gc.collect();torch.cuda.empty_cache()


def zip_training_results(config_path):
    config=read_json(config_path);root=Path(config['output']);drive=Path(config['drive'])
    if not (drive/'training_complete.json').exists():raise ValueError('Training is incomplete; preserve Drive checkpoints for resume')
    complete=read_json(drive/'training_complete.json')
    if complete['fingerprint']!=config['fingerprint']:raise ValueError('Training completion identity mismatch')
    best=read_json(drive/'best'/'best.json')
    if best['fingerprint']!=config['fingerprint']:raise ValueError('Best adapter identity mismatch')
    best_path=(drive/'best'/best['path']).resolve()
    if best_path.parent!=(drive/'best').resolve():raise ValueError('Unsafe best adapter pointer')
    manifest=read_json(best_path/'complete.json')
    if any(digest(best_path/n)!=h for n,h in manifest['files'].items()):raise ValueError('Best adapter checksum mismatch')
    files=[(p,'best_adapter/'+p.relative_to(best_path).as_posix()) for p in best_path.rglob('*') if p.is_file()]
    from .checkpoint import latest_checkpoint
    latest=latest_checkpoint(drive/'checkpoints',fingerprint=config['fingerprint'])
    if latest:
        files += [(p,'latest_resume/'+p.relative_to(latest).as_posix()) for p in latest.rglob('*') if p.is_file()]
    for name in ('run.json','calibration.json','train.log','training.jsonl','validation.jsonl'):
        if (root/name).is_file():files.append((root/name,name))
    for name in ('run.json','calibration.json','training_complete.json'):
        if (drive/name).is_file():files.append((drive/name,'drive_provenance/'+name))
    for attempt in sorted((drive/'attempts').glob('*')):
        if (attempt/'environment.json').is_file():
            files.append((attempt/'environment.json','attempts/'+attempt.name+'/environment.json'))
        for marker in sorted(attempt.glob('segment-*/complete.json')):
            segment=read_json(marker)
            if segment['fingerprint']!=config['fingerprint']:raise ValueError('Attempt identity mismatch')
            for name,checksum in segment['files'].items():
                source=(marker.parent/name).resolve()
                if source.parent!=marker.parent.resolve() or digest(source)!=checksum:
                    raise ValueError('Attempt log checksum mismatch')
                files.append((source,'attempts/'+attempt.name+'/'+marker.parent.name+'/'+name))
            files.append((marker,'attempts/'+attempt.name+'/'+marker.parent.name+'/complete.json'))
    for p in sorted((root/'test').rglob('*')):
        if p.is_file() and not p.name.endswith('.lock'):files.append((p,'test/'+p.relative_to(root/'test').as_posix()))
    path=root/'internvl2_5_2b_lora_results.zip';temporary=path.with_suffix('.zip.partial')
    from tqdm.auto import tqdm
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
        with tqdm(total=sum(p.stat().st_size for p,_ in files),desc='ZIP LoRA results',unit='B',unit_scale=True) as bar:
            for file,name in files:
                with file.open('rb') as src,archive.open(name,'w',force_zip64=True) as dst:
                    for block in iter(lambda:src.read(8*1024*1024),b''):
                        dst.write(block);bar.update(len(block))
    os.replace(temporary,path)
    atomic_json(path.with_suffix('.zip.sha256.json'),{'sha256':digest(path,progress=True)})
    return path
