"""Dynamic GPU queue with live worker progress; reuse completed checkpoints."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def launch(jobs,work,output,source,gpus=2):
    output=Path(output);pending=[];running={};completed=[]
    for job in jobs:
        folder=output/job['id'];folder.mkdir(parents=True,exist_ok=True)
        path=folder/'job.json'
        if path.exists() and json.loads(path.read_text(encoding='utf8'))!=job:
            raise ValueError('Existing job differs: '+job['id'])
        path.write_text(json.dumps(job,indent=2),encoding='utf8')
        done=folder/'complete.json'
        if done.exists():
            receipt=json.loads(done.read_text(encoding='utf8'))
            from internvl_benchmark.store import digest
            if receipt['job']!=job or receipt['best_sha']!=digest(folder/'best.pt'):
                raise ValueError('Completed job changed: '+job['id'])
            completed.append(job['id']);print('Verified completed:',job['id'],flush=True)
        else: pending.append(job)
    try:
        last=0.
        while pending or running:
            for gpu in range(gpus):
                if gpu in running or not pending: continue
                job=pending.pop(0);folder=output/job['id']
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(source),
                         PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
                with (folder/'worker.log').open('a',encoding='utf8') as log:
                    process=subprocess.Popen([sys.executable,'-m','internvl_router_attention_regularization.runtime',
                        str(work),str(output),str(folder/'job.json')],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
                running[gpu]=(process,folder,job['id'])
                print(f'GPU {gpu}: {job["id"]}',flush=True)
            for gpu,(process,folder,name) in list(running.items()):
                code=process.poll()
                if code is None: continue
                if code: raise RuntimeError((folder/'worker.log').read_text(encoding='utf8')[-8000:])
                print('Finished:',name,flush=True);completed.append(name);del running[gpu]
            if time.monotonic()-last>30:
                for gpu,(_,folder,name) in running.items():
                    progress=folder/'progress.json'
                    status=json.loads(progress.read_text(encoding='utf8')) if progress.exists() else {'stage':'initializing'}
                    print(f'GPU {gpu}: {name} · {status} · queued={len(pending)}',flush=True)
                last=time.monotonic()
            if running: time.sleep(2)
    finally:
        for process,_,_ in running.values():
            if process.poll() is None: process.terminate();process.wait()
    return completed
