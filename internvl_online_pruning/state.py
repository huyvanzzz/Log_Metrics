"""Relative-path, checksummed per-config batch transactions."""
from pathlib import Path
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from .config import SCHEMA,config_name,method_config


def safe_path(root,name):
    root=Path(root).resolve();path=(root/name).resolve()
    if not path.is_relative_to(root):raise ValueError('Unsafe output path')
    return path


def read_run(root):
    root=Path(root);run=read_json(root/'run.json')
    if run.get('schema')!=SCHEMA or identity(run['experiment'])!=run['fingerprint']:raise ValueError('Run identity mismatch')
    if digest(root/'inputs.jsonl')!=run['inputs_sha256']:raise ValueError('Input mapping checksum mismatch')
    rows=read_jsonl(root/'inputs.jsonl')
    if 'mapping' in run['experiment'] and identity(rows)!=run['experiment']['mapping']:raise ValueError('Input mapping differs from experiment')
    if 'count' in run['experiment'] and len(rows)!=run['experiment']['count']:raise ValueError('Input count differs from experiment')
    return run


def initialize(root,experiment,rows,mode):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if 'count' in experiment and len(rows)!=experiment['count']:raise ValueError('Input count differs from experiment')
    with FileLock(str(root/'prepare.lock')):
        if (root/'run.json').exists():
            run=read_run(root)
            if mode=='measure':raise FileExistsError('Run exists; use auto/resume or a new OUTPUT')
            if run['experiment']!=experiment or read_jsonl(root/'inputs.jsonl')!=rows:raise ValueError('Resume identity mismatch; choose a new OUTPUT')
        else:
            if mode=='resume':raise FileNotFoundError('No run to resume')
            if (root/'inputs.jsonl').exists() and read_jsonl(root/'inputs.jsonl')!=rows:raise ValueError('Orphan inputs differ')
            atomic_jsonl(root/'inputs.jsonl',rows)
            run=dict(schema=SCHEMA,experiment=experiment,fingerprint=identity(experiment),inputs_sha256=digest(root/'inputs.jsonl'))
            atomic_json(root/'run.json',run)
    return run


class BatchStore:
    def __init__(self,root,run,method):
        self.root=Path(root);self.run=run;self.method=config_name(method)
        self.folder=self.root/'configs'/config_name(method)
        self.inputs=read_jsonl(self.root/'inputs.jsonl')
        self.batch=run['experiment']['batch_size'];self.count=len(self.inputs)
        self.spec=config_name(method)
        self.fingerprint=identity(dict(experiment=run['fingerprint'],method=self.method,selection=self.spec))

    def expected(self,start):
        if type(start) is not int or start<0 or start>=self.count or start%self.batch:raise ValueError('Invalid batch offset')
        return self.inputs[start:start+self.batch]

    def load(self,start):
        path=self.folder/'batches'/f'{start:06d}.json'
        if not path.exists():return None
        try:
            value=read_json(path);payload=value['payload']
            if identity(payload)!=value['sha256'] or payload['fingerprint']!=self.fingerprint or payload['start']!=start:raise ValueError('Batch checksum/identity mismatch')
            self._check(start,payload['rows'])
        except (KeyError,TypeError) as exc:raise ValueError('Corrupt batch receipt') from exc
        return payload

    def _check(self,start,rows):
        expected=self.expected(start)
        if len(rows)!=len(expected) or any(any(row.get(k)!=source[k] for k in ('sample_id','eval_id')) for row,source in zip(rows,expected)):
            raise ValueError('Batch sample IDs/order differ')
        for row,source in zip(rows,expected):
            if 'answer' in source and row.get('reference')!=source['answer']:raise ValueError('Prediction reference differs from prepared answer')
            if 'question' in source and row.get('question')!=source['question']:raise ValueError('Prediction question differs from prepared input')

            ids=row.get('generated_ids')
            if not isinstance(ids,list) or not ids or any(type(x) is not int for x in ids) or len(ids)>512:raise ValueError('Invalid generated IDs')
            if row.get('generated_length')!=len(ids):raise ValueError('Generated length mismatch')
            if 92542 in ids and (ids[-1]!=92542 or ids.count(92542)!=1):raise ValueError('Tokens after EOS')
            if row.get('stop_reason')!=('eos' if ids[-1]==92542 else 'length'):raise ValueError('Invalid stop reason')
            if not isinstance(row.get('prediction'),str):raise ValueError('Malformed prediction text')
            stages=row.get('stages');policy=method_config(self.method)['stages']
            if not isinstance(stages,list) or len(stages)!=len(policy):raise ValueError('Stage selections missing')
            previous=set(range(1536))
            for stage,wanted in zip(stages,policy):
                indices=stage.get('indices');counts=stage.get('camera_counts')
                if stage.get('before')!=wanted['before'] or stage.get('keep')!=wanted['keep']:raise ValueError('Stage policy mismatch')
                if not isinstance(indices,list) or any(type(i) is not int for i in indices) or indices!=sorted(set(indices)) or len(indices)!=wanted['keep'] or not set(indices)<=previous:raise ValueError('Stage indices mismatch')
                if counts!=[sum(i//256==c for i in indices) for c in range(6)]:raise ValueError('Stage camera counts mismatch')
                previous=set(indices)

    def commit(self,start,rows,timing):
        self._check(start,rows)
        if self.load(start) is not None:raise ValueError('Batch already committed')
        payload=dict(fingerprint=self.fingerprint,start=start,rows=rows,timing=timing)
        atomic_json(self.folder/'batches'/f'{start:06d}.json',dict(payload=payload,sha256=identity(payload)))

    def complete_rows(self):
        result=[]
        for start in range(0,self.count,self.batch):
            value=self.load(start)
            if value is None:raise ValueError(f'Incomplete config {self.method}, batch {start}')
            result.extend(value['rows'])
        return result

    def finalized_rows(self):
        """Portable completed exports need predictions, not partial batch journals."""
        meta=read_json(self.folder/'complete.json');path=self.folder/'predictions.jsonl'
        if meta['fingerprint']!=self.fingerprint or digest(path)!=meta['predictions_sha256']:raise ValueError('Final predictions checksum/identity mismatch')
        rows=read_jsonl(path)
        if len(rows)!=self.count or meta['count']!=self.count:raise ValueError('Final coverage differs')
        for start in range(0,self.count,self.batch):self._check(start,rows[start:start+self.batch])
        if (self.folder/'batches').exists() and rows!=self.complete_rows():raise ValueError('Final predictions differ from committed batches')
        stages_path=self.folder/'stages.jsonl'
        if stages_path.exists():
            stages=[dict(sample_id=r['sample_id'],eval_id=r['eval_id'],stages=r['stages']) for r in rows]
            if read_jsonl(stages_path)!=stages:raise ValueError('Final stages differ from predictions')
            if meta.get('stages_sha256') and digest(stages_path)!=meta['stages_sha256']:raise ValueError('Final stages checksum mismatch')
        elif meta.get('stages_sha256'):raise ValueError('Final stages missing')
        return rows
