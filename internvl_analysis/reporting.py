"""CPU-only finalization, figures and allowlisted archives. Never loads model/cache."""
from pathlib import Path
import zipfile
import shutil
import subprocess
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,read_json,read_jsonl
from .storage import Journal,PromptShard,AttentionReader,finalize_prompt,shard_indices,atomic_npz
from .config import BATCH_SIZE,RANKING_LAYERS,LAYER_GROUPS,TOP_K,validate_batch_size
from .measurement import condition_specs

_VERIFIED={}


def _config(path):
    from .runtime import read_run
    return read_run(path,check_execution=False)


def _batches(config):
    batch_size=validate_batch_size(config.get("batch_size",BATCH_SIZE))
    for rank in range(2):
        indices=shard_indices(config['count'],rank)
        for start in range(0,len(indices),batch_size):
            ids=indices[start:start+batch_size]
            yield ids,f'batch-{ids[0]:06d}'


def verify_complete(path):
    config=_config(path);root=Path(config['output']);receipt=read_json(root/'complete.json')
    if not receipt.get('complete') or receipt.get('fingerprint')!=config['fingerprint']:raise ValueError('Incomplete results or identity mismatch')
    signatures=[]
    for name in receipt['files']:
        file=(root/name).resolve()
        if not file.is_relative_to(root.resolve()):raise ValueError('Unsafe result path')
        stat=file.stat();signatures.append((name,stat.st_size,stat.st_mtime_ns))
    from internvl_benchmark.store import identity
    key=(str(root.resolve()),identity(receipt),tuple(signatures))
    if key in _VERIFIED:return config,receipt
    for name,checksum in receipt['files'].items():
        file=(root/name).resolve()
        if not file.is_relative_to(root.resolve()) or digest(file)!=checksum:raise ValueError('Result checksum mismatch: '+name)
    _VERIFIED.clear();_VERIFIED[key]=True
    return config,receipt


def _publish(config,names):
    root=Path(config['output'])
    atomic_json(root/'metadata.json',dict(kind=config['kind'],fingerprint=config['fingerprint'],measurement=config['measurement'],
        source_provenance=config.get('source_provenance',{}),counts=config['count'],layer_ids=config['layers'],
        description='Reconstructed FP32 attention from FP16 InternVL after FP32 CPU LoRA merge. No image-only renormalization.',
        causal_definition='-expm1(mean_logp_changed - mean_logp_base); geometric-mean token probability ratio',
        localization_definition='Global 1536-token peak; correct camera and 16x16 cell center inside inclusive bbox; literal unique phrase eligibility.'))
    names=list(dict.fromkeys([*names,'metadata.json']))
    atomic_json(root/'complete.json',dict(complete=True,fingerprint=config['fingerprint'],files={n:digest(root/n) for n in names}))


def finalize_results(path):
    config=_config(path);root=Path(config['output']);rows=read_jsonl(config['inputs_file'])
    if (root/'complete.json').exists():verify_complete(path);return read_json(root/'summary.json')
    if len(rows)!=config['count'] or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Input coverage mismatch')
    if config['kind']=='prompt':
        export=finalize_prompt(config,rows,dict(measurement=config['measurement'],source_provenance=config.get('source_provenance',{})))
        reader=AttentionReader(export);total=np.zeros(reader.array.shape[1:],dtype=np.float64)
        for start in tqdm(range(0,len(rows),64),desc='Mean sample attention'):total+=reader.array[start:start+64].sum(0,dtype=np.float64)
        atomic_npz(root/'summary.npz',dict(visual_mean=(total/len(rows)).astype('f4'),count=np.array(len(rows))))
        summary=dict(kind='prompt',questions=len(rows),shape=list(reader.array.shape))
        names=['summary.npz',*[str(p.relative_to(root)) for p in export.iterdir() if p.is_file()]]
    else:
        journal=Journal(root/'state',config['fingerprint']);responses=[];seen=set();valid_count=0;excluded={}
        visual_sum=np.zeros((24,1536),dtype=np.float64);group_sum=np.zeros((24,3),dtype=np.float64);group_sq=np.zeros((24,3),dtype=np.float64)
        if config['kind']=='generated':
            reduced_visual=np.zeros((config['count'],24,1536),dtype='f4')
            reduced_groups=np.zeros((config['count'],24,3),dtype='f4')
            reduced_counts=np.zeros(config['count'],dtype='i8');reduced_valid=np.zeros(config['count'],dtype=bool)
        causal=[];localization=[];all_maps=[]
        for ids,key in tqdm(list(_batches(config)),desc='Verify committed batches'):
            generation=journal.load('generation',key);baseline=journal.load('baseline',key)
            if generation is None or baseline is None:raise ValueError('Incomplete generation/baseline coverage')
            meta,arrays=baseline
            if generation[0]['ids']!=ids or meta['ids']!=ids:raise ValueError('Committed batch IDs changed')
            records=generation[0]['records']
            if len(records)!=len(ids):raise ValueError('Generation count mismatch')
            for index,record in zip(ids,records):
                if index in seen or record['sample_id']!=rows[index]['sample_id']:raise ValueError('Duplicate/wrong sample ID')
                seen.add(index);responses.append(dict(rows[index],**record))
                if record['generation_status']!='valid':excluded[record['generation_status']]=excluded.get(record['generation_status'],0)+1
            valid=arrays['valid'].astype(bool)
            if len(valid)!=len(ids) or not np.array_equal(valid,np.array([r['generation_status']=='valid' for r in records])):raise ValueError('Eligibility mask mismatch')
            valid_count+=int(valid.sum())
            if config['kind']=='generated':
                reduced_visual[ids]=arrays['visual'];reduced_groups[ids]=arrays['groups']
                reduced_counts[ids]=arrays['counts'];reduced_valid[ids]=valid
                values=arrays['visual'][valid];groups=arrays['groups'][valid]
                if values.shape[1:]!=(24,1536) or groups.shape[1:]!=(24,3) or not np.isfinite(values).all() or not np.isfinite(groups).all():raise ValueError('Invalid reduced attention geometry')
                if not np.allclose(groups.sum(-1),1,atol=1e-5,rtol=1e-5):raise ValueError('Group attention mass mismatch')
                visual_sum+=values.sum(0,dtype=np.float64);group_sum+=groups.sum(0,dtype=np.float64);group_sq+=np.square(groups.astype('f8')).sum(0)
            else:
                conditions={}
                for spec in condition_specs():
                    saved=journal.load('condition_'+spec['key'],key)
                    if saved is None or saved[0]['ids']!=ids:raise ValueError('Incomplete causal condition coverage')
                    if not np.array_equal(saved[1]['valid'],valid) or not np.isfinite(saved[1]['drops']).all():raise ValueError('Causal eligibility/numerical mismatch')
                    conditions[spec['key']]=saved
                for slot,(index,record) in enumerate(zip(ids,records)):
                    item=dict(sample_id=rows[index]['sample_id'],eval_id=rows[index]['eval_id'],eligible=bool(valid[slot]),
                        generation_status=record['generation_status'],baseline_score=float(arrays['scores'][slot]) if valid[slot] else None,conditions={})
                    if valid[slot]:
                        for spec in condition_specs():
                            saved=conditions[spec['key']]
                            item['conditions'][spec['key']]=dict(score=float(saved[1]['scores'][slot]),drop=float(saved[1]['drops'][slot]),indices=saved[0]['selected_indices'][slot])
                        item['random']=dict(comp=float(np.mean([conditions[f'random_{r}_remove'][1]['drops'][slot] for r in range(3)])),
                            sgap=float(np.mean([conditions[f'random_{r}_keep'][1]['drops'][slot] for r in range(3)])))
                    causal.append(item)
                    decision_record=meta['records'][slot]
                    if decision_record['sample_id']!=rows[index]['sample_id']:raise ValueError('Localization row mismatch')
                    from .localization import evaluate_targets
                    for loc in decision_record['localization']:
                        maps=arrays['targetmaps'][loc['map_indices']]
                        evaluated=evaluate_targets(loc['decisions'],maps)
                        cursor=0
                        for target in evaluated:
                            if target['status']=='eligible':
                                target['map_index']=len(all_maps);all_maps.append(maps[cursor]);cursor+=1
                        localization.append(dict(sample_id=rows[index]['sample_id'],partition=loc['partition'],camera_paths=rows[index]['camera_paths'],targets=evaluated))
        if seen!=set(range(config['count'])):raise ValueError('Missing sample coverage')
        responses.sort(key=lambda r:r['eval_id']);atomic_jsonl(root/'responses.jsonl',responses)
        summary=dict(kind=config['kind'],questions=config['count'],valid_questions=valid_count,excluded=excluded)
        names=['responses.jsonl']
        if config['kind']=='generated':
            if valid_count:
                mean=group_sum/valid_count;std=np.sqrt(np.maximum(group_sq/valid_count-mean**2,0));visual=visual_sum/valid_count
            else:mean=group_sum;std=group_sq;visual=visual_sum
            atomic_npz(root/'summary.npz',dict(visual_mean=visual.astype('f4'),group_mean=mean.astype('f4'),group_std=std.astype('f4'),count=np.array(valid_count)))
            atomic_npz(root/'reduced.npz',dict(visual=reduced_visual,groups=reduced_groups,counts=reduced_counts,
                valid=reduced_valid,eval_ids=np.array([r['eval_id'] for r in rows],dtype='i8')))
            names+=['summary.npz','reduced.npz']
        else:
            from .localization import aggregate_localization
            summary['localization']=aggregate_localization(localization)
            atomic_jsonl(root/'causal.jsonl',sorted(causal,key=lambda r:r['eval_id']))
            atomic_jsonl(root/'localization_audit.jsonl',localization)
            atomic_npz(root/'localization_maps.npz',dict(maps=np.stack(all_maps).astype('f4') if all_maps else np.empty((0,6,1536),dtype='f4')))
            names+=['causal.jsonl','localization_audit.jsonl','localization_maps.npz']
    atomic_json(root/'summary.json',summary);names.append('summary.json');_publish(config,names)
    return summary


def figure_provenance(path,files,caption):
    config,complete=verify_complete(path);root=Path(config['output']);folder=root/'figures';folder.mkdir(exist_ok=True)
    source=Path(__file__).parent
    try:plot_commit=subprocess.check_output(['git','-C',str(source.parent),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):plot_commit=None
    value=dict(measurement_fingerprint=config['fingerprint'],measurement_source=config.get('source_provenance',{}),plotting_commit=plot_commit,
        plotting_sources={n:digest(source/n) for n in ('reporting.py','plotting.py')},caption=caption,
        files={str(Path(p).relative_to(root)):digest(p) for p in files})
    atomic_json(folder/'metadata.json',value);(folder/'caption.txt').write_text(caption+'\n',encoding='utf-8')


def plot_results(path,*,part='all',image_input='',dpi=300):
    config,_=verify_complete(path);root=Path(config['output']);out=root/'figures'
    from . import plotting
    files=[]
    if config['kind']=='prompt':
        mean=np.load(root/'summary.npz',allow_pickle=False)['visual_mean']
        if part in ('all','token'):files+=plotting.plot_token_atlas(mean,out,dpi=dpi)
        if part in ('all','spatial'):files+=plotting.plot_spatial_atlas(mean,out,dpi=dpi)
        if part in ('all','histogram'):files+=plotting.plot_layer_histogram(mean,out,dpi=dpi)
        caption='Last valid native prompt query including assistant suffix; mean heads then equal-weight samples. 24 layers, six cameras, 16x16 projected visual positions. No image-only normalization.'
    elif config['kind']=='generated':
        with np.load(root/'summary.npz',allow_pickle=False) as a:
            files+=plotting.plot_generated(a['group_mean'],a['group_std'],a['visual_mean'],out,dpi=dpi)
        caption='Generated content-token queries including self-key; mean heads then queries then equally weighted valid questions. SD across question means. Greedy natural EOS, max64. Histogram uses1536 averaged positions/layer.'
    else:
        summary=read_json(root/'summary.json');records=read_jsonl(root/'causal.jsonl');points=[]
        for record in records:
            if not record['eligible']:continue
            for layer in RANKING_LAYERS:
                for strategy in ('top','bottom'):
                    points.append(dict(layer=layer,strategy=strategy,comp=record['conditions'][f'{strategy}_{layer}_remove']['drop'],sgap=record['conditions'][f'{strategy}_{layer}_keep']['drop']))
                points.append(dict(layer=layer,strategy='random',**record['random']))
        if part in ('all','numeric'):
            files+=plotting.plot_causal_scatter(points,out,dpi=dpi)
            files+=plotting.plot_localization_bars(summary['localization'],out,dpi=dpi)
        if part in ('all','montage'):
            from .localization import select_examples,resolve_montage_images
            audits=read_jsonl(root/'localization_audit.jsonl');examples=select_examples(audits,summary['localization'])
            by_id={(r['sample_id'],r['partition'],t['target']['object_tag']):t for r in audits for t in r['targets'] if t['status']=='eligible'}
            with np.load(root/'localization_maps.npz',allow_pickle=False) as a:
                maps=a['maps']
                for partition,items in examples.items():
                    for item in items:
                        audit=by_id[(item['sample_id'],partition,item['target']['object_tag'])]
                        item['group_map']=maps[audit['map_index'],item['group_result']['layer_start']//4]
            images=resolve_montage_images([item for items in examples.values() for item in items],root/'montage_images',image_input=image_input or None)
            for partition,items in examples.items():files+=plotting.plot_montage(items,images,out,partition=partition,dpi=dpi)
        top_k=config.get('top_k',config.get('measurement',{}).get('policy',{}).get('k',TOP_K))
        caption=f'Causal: zero embeddings before block0, fixed original generated answer, geometric-mean token probability ratios; random{top_k} three repeats. Localization: exact phrase binding, global1536-token peak and bbox cell-center hit. Best-group examples are post-hoc, not independent validation.'
    # Keep earlier panels in the figure receipt when cells render individually.
    existing=[p for p in out.glob('*') if p.suffix in ('.png','.pdf')]
    figure_provenance(path,list(dict.fromkeys(existing+files)),caption)
    return files


def bundle_results(path):
    config,receipt=verify_complete(path);root=Path(config['output']);names=set(receipt['files'])|{'complete.json'}
    if (root/'figures'/'metadata.json').exists():
        figures=read_json(root/'figures'/'metadata.json')
        if figures['measurement_fingerprint']!=config['fingerprint']:raise ValueError('Figure identity mismatch')
        for name,checksum in figures['files'].items():
            candidate=(root/name).resolve()
            if not candidate.is_relative_to((root/'figures').resolve()) or candidate.suffix not in ('.png','.pdf') or digest(candidate)!=checksum:raise ValueError('Figure checksum/allowlist mismatch')
            names.add(name)
        names.update(('figures/metadata.json','figures/caption.txt'))
    archive=root/f'internvl_{config["kind"]}_results.zip';temporary=archive.with_suffix('.zip.tmp')
    total=sum((root/n).stat().st_size for n in names)
    if shutil.disk_usage(root).free<total+1024*1024:raise OSError('Insufficient disk for uncompressed results ZIP; preserve shards and choose storage with more space')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z,tqdm(total=total,desc='ZIP results',unit='B',unit_scale=True) as bar:
        for name in sorted(names):
            with (root/name).open('rb') as src,z.open(name,'w',force_zip64=True) as dest:
                for chunk in iter(lambda:src.read(4*1024*1024),b''):dest.write(chunk);bar.update(len(chunk))
    temporary.replace(archive);atomic_json(archive.with_suffix('.sha256.json'),dict(sha256=digest(archive),file=archive.name))
    return archive
