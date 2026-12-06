"""Separate, relocatable identities and atomic batch commits for the sum24 workflow."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from .config import SCHEMA


def execution_identity():
    root=Path(__file__).resolve().parents[1]
    names=[f'internvl_sum24/{n}.py' for n in ('config','data','state','probing','runtime','worker','benchmark','preflight')]
    names+=['internvl_analysis/'+n+'.py' for n in ('collector','measurement','localization','inputs','cache','checkpoint','merge_worker','parity','preflight')]
    names+=['internvl_benchmark/adapter.py','internvl_benchmark/preflight.py','internvl_topk_benchmark/config.py','internvl_topk_benchmark/data.py','internvl_topk_benchmark/runtime.py']
    return dict(sources={n:digest(root/n) for n in names},versions={n:importlib.metadata.version(n) for n in ('torch','transformers','tokenizers','numpy','peft','safetensors')})


def root_path(path):
    path=Path(path).resolve()
    return path.parent if path.name=='run.json' else path


def read_run(path,*,check_execution=False):
    root=root_path(path);run=read_json(root/'run.json')
    if run.get('schema')!=SCHEMA or identity({k:v for k,v in run.items() if k!='fingerprint'})!=run.get('fingerprint'):raise ValueError('Sum24 run identity mismatch')
    for name,checksum in run.get('files',{}).items():
        file=(root/name).resolve()
        if not file.is_relative_to(root) or digest(file)!=checksum:raise ValueError('Sum24 input checksum mismatch: '+name)
    if check_execution and run.get('execution')!=execution_identity():raise ValueError('Sum24 measurement code/libraries changed; choose a new OUTPUT')
    return run


def publish_run(root,run,full_rows,probe_rows):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def encoded(rows):return ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for r in rows).encode('utf-8')
    run=dict(run);run['schema']=SCHEMA;run['files']=dict(run.get('files',{}))
    for name,rows in (('inputs.jsonl',full_rows),('probing/inputs.jsonl',probe_rows)):
        run['files'][name]=hashlib.sha256(encoded(rows)).hexdigest()
    run.pop('fingerprint',None);run['fingerprint']=identity(run)
    with FileLock(str(root/'prepare.lock')):
        if (root/'run.json').exists():
            old=read_run(root)
            if old!=run:raise ValueError('Sum24 resume identity mismatch; choose a new OUTPUT')
            return old
        for name,rows in (('inputs.jsonl',full_rows),('probing/inputs.jsonl',probe_rows)):
            if (root/name).exists() and read_jsonl(root/name)!=rows:raise ValueError('Orphan mapping differs; choose a new OUTPUT')
        atomic_jsonl(root/'inputs.jsonl',full_rows);atomic_jsonl(root/'probing/inputs.jsonl',probe_rows)
        atomic_json(root/'run.json',run)
    return run


class BenchmarkStore:
    def __init__(self,root,run,name):
        if name not in ('top_k','base'):raise ValueError('Unknown sum24 benchmark config')
        self.root=root_path(root);self.run=run;self.name=name;self.folder=self.root/'benchmark'/name
        self.fingerprint=run['identities'][name];self.rows=read_jsonl(self.root/'inputs.jsonl')
        self.batch=run['policy']['batch_size']

    def _expected(self,start):
        if type(start) is not int or start<0 or start>=len(self.rows) or start%self.batch:raise ValueError('Invalid batch offset')
        return self.rows[start:start+self.batch]

    def _check(self,start,records):
        expected=self._expected(start)
        if len(records)!=len(expected) or any(any(row.get(k)!=source[k] for k in ('sample_id','eval_id')) for row,source in zip(records,expected)):raise ValueError('Benchmark sample membership/order mismatch')
        for source,row in zip(expected,records):
            if 'answer' in source and row.get('reference')!=source['answer']:raise ValueError('Reference differs from prepared answer')

    def load(self,start):
        path=self.folder/'batches'/f'{start:06d}.json'
        if not path.exists():return None
        try:
            saved=read_json(path);payload=saved['payload']
            if identity(payload)!=saved['sha256'] or payload['fingerprint']!=self.fingerprint or payload['start']!=start:raise ValueError('Benchmark batch checksum/identity mismatch')
            self._check(start,payload['rows']);return payload
        except (KeyError,TypeError) as exc:raise ValueError('Malformed benchmark commit') from exc

    def commit(self,start,records,timing):
        self._check(start,records)
        if self.load(start) is not None:raise ValueError('Benchmark batch already committed')
        value=dict(fingerprint=self.fingerprint,start=start,rows=records,timing=timing)
        atomic_json(self.folder/'batches'/f'{start:06d}.json',dict(payload=value,sha256=identity(value)))

    def complete_rows(self):
        records=[]
        for start in range(0,len(self.rows),self.batch):
            saved=self.load(start)
            if saved is None:raise ValueError(f'Incomplete {self.name} batch {start}')
            records.extend(saved['rows'])
        return records

    def finalized_rows(self):
        receipt=read_json(self.folder/'complete.json');path=self.folder/'predictions.jsonl'
        if receipt['fingerprint']!=self.fingerprint or digest(path)!=receipt['predictions_sha256']:raise ValueError('Completed benchmark checksum/identity mismatch')
        records=read_jsonl(path)
        if len(records)!=len(self.rows) or receipt.get('count')!=len(records):raise ValueError('Completed benchmark coverage mismatch')
        for start in range(0,len(records),self.batch):self._check(start,records[start:start+self.batch])
        if (self.folder/'batches').exists() and records!=self.complete_rows():raise ValueError('Completed predictions differ from journals')
        return records


def benchmark_store(root,run,name):return BenchmarkStore(root,run,name)


def config_complete(root,run,name):
    store=benchmark_store(root,run,name)
    if not (store.folder/'complete.json').exists():return False
    store.finalized_rows();return True
