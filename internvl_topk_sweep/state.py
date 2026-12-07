"""Checksummed pair-specific state; historical single-K state is never reused."""
from pathlib import Path
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from internvl_topk_benchmark.state import BatchStore as SingleKStore, safe_path
from .config import SCHEMA,configs,validate_options


def read_run(root):
    root=Path(root);run=read_json(root/'run.json');exp=run['experiment']
    if run.get('schema')!=SCHEMA or identity(exp)!=run['fingerprint']:raise ValueError('Run identity mismatch')
    if digest(root/'inputs.jsonl')!=run['inputs_sha256']:raise ValueError('Input mapping checksum mismatch')
    rows=read_jsonl(root/'inputs.jsonl')
    if len(rows)!=exp['count'] or identity(rows)!=exp['mapping']:raise ValueError('Input mapping identity mismatch')
    validate_options(exp['layer_ids'],exp['top_k_values'],exp['batch_size'])
    if exp['configs']!=configs(exp['layer_ids'],exp['top_k_values']):raise ValueError('Config schedule identity mismatch')
    return run


def initialize(root,experiment,rows,mode):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if mode not in ('measure','resume','auto'):raise ValueError('Invalid initialize mode')
    if len(rows)!=experiment['count'] or identity(rows)!=experiment['mapping']:raise ValueError('Input mapping identity mismatch')
    if experiment['configs']!=configs(experiment['layer_ids'],experiment['top_k_values']):raise ValueError('Invalid configs')
    with FileLock(str(root/'prepare.lock')):
        if (root/'run.json').exists():
            run=read_run(root)
            if mode=='measure':raise FileExistsError('Run exists; use auto/resume or new OUTPUT')
            if run['experiment']!=experiment or read_jsonl(root/'inputs.jsonl')!=rows:raise ValueError('Resume identity mismatch; choose a new OUTPUT')
        else:
            if mode=='resume':raise FileNotFoundError('No run to resume')
            if (root/'inputs.jsonl').exists() and read_jsonl(root/'inputs.jsonl')!=rows:raise ValueError('Orphan inputs differ')
            atomic_jsonl(root/'inputs.jsonl',rows)
            run=dict(schema=SCHEMA,experiment=experiment,fingerprint=identity(experiment),inputs_sha256=digest(root/'inputs.jsonl'))
            atomic_json(root/'run.json',run)
    return run


class BatchStore(SingleKStore):
    def __init__(self,root,run,config):
        if config not in run['experiment']['configs']:raise ValueError('Config not in run')
        super().__init__(root,dict(run,experiment=dict(run['experiment'],k=config['k'])),config['layer'])
        self.run=run;self.config=config;self.k=config['k'];self.name=config['name']
        self.fingerprint=identity(dict(experiment=run['fingerprint'],config=config,selection=self.spec))

    def _check(self,start,rows):
        super()._check(start,rows)
        for row in rows:
            ids=row.get('generated_ids')
            if not isinstance(ids,list) or not ids or len(ids)>512 or any(type(x) is not int or x<0 for x in ids):raise ValueError('Invalid generated IDs')
            eos=92542
            if eos in ids and (ids[-1]!=eos or ids.count(eos)!=1):raise ValueError('Tokens after EOS')
            if row.get('generated_length')!=len(ids) or row.get('stop_reason')!=('eos' if eos in ids else 'length'):raise ValueError('Generated length/stop reason mismatch')
            if not isinstance(row.get('prediction'),str) or not isinstance(row.get('reference'),str):raise ValueError('Malformed prediction/reference')

    def load(self,start):
        payload=super().load(start)
        if payload is not None and payload.get('start')!=start:raise ValueError('Batch start mismatch')
        return payload
