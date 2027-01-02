"""Two independent subprocesses, one visible GPU each; no DDP batch-size change."""
import os
from pathlib import Path
import subprocess
import sys
import time


def run_jobs(jobs, source, log_root, gpu_count=2):
    if gpu_count not in (1,2):
        raise ValueError('Use one or two GPU workers')
    source,log_root=Path(source),Path(log_root)
    log_root.mkdir(parents=True,exist_ok=True)
    pending=list(enumerate(jobs))
    active={}
    try:
        while pending or active:
            for gpu in range(gpu_count):
                if gpu not in active and pending:
                    index,args=pending.pop(0)
                    log=log_root/f'job_{index:03d}.log'
                    stream=log.open('w',encoding='utf8')
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                             PYTHONUNBUFFERED='1',USE_TF='0',USE_FLAX='0')
                    proc=subprocess.Popen([sys.executable,str(source/'run.py'),*map(str,args)],
                        cwd=source,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    active[gpu]=(proc,stream,log)
                    print('GPU',gpu,'started',args,'log',log,flush=True)
            for gpu,(proc,stream,log) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    stream.close();del active[gpu]
                    if code:
                        raise RuntimeError(f'GPU {gpu} worker failed ({code}); see {log}\n'+log.read_text(encoding='utf8')[-6000:])
                    print('Completed',log,flush=True)
            if active:
                time.sleep(2)
    finally:
        for proc,stream,_ in active.values():
            proc.terminate();proc.wait();stream.close()
