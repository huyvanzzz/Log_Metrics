"""Two isolated GPU processes: one whole router experiment per GPU."""
import os
import subprocess
import sys
import time
from pathlib import Path
from .experiment import atomic_json


def launch(jobs, work, output, source, gpus):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(jobs),gpus):
        running = []
        try:
            for gpu,job in enumerate(jobs[start:start+gpus]):
                folder = output/job['id']
                folder.mkdir(parents=True,exist_ok=True)
                path = folder/'job.json'
                atomic_json(path,job)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(source),
                           OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                with (folder/'worker.log').open('a',encoding='utf8') as log:
                    p = subprocess.Popen([sys.executable,'-m','internvl_router_supervision.experiment',
                                          str(work),str(output),str(path)],env=env,cwd=source,
                                         stdout=log,stderr=subprocess.STDOUT)
                running.append((p,folder,job['id']))
                print(f'GPU {gpu}: {job["id"]}',flush=True)
            heartbeat = time.monotonic()
            while any(p.poll() is None for p,_,_ in running):
                for p,folder,name in running:
                    if p.poll() not in (None,0):
                        raise RuntimeError((folder/'worker.log').read_text(encoding='utf8')[-6000:])
                if time.monotonic()-heartbeat>30:
                    print('Running:',[name for p,_,name in running if p.poll() is None],flush=True)
                    heartbeat = time.monotonic()
                time.sleep(2)
            for p,folder,name in running:
                if p.returncode:
                    raise RuntimeError((folder/'worker.log').read_text(encoding='utf8')[-6000:])
                print('Finished',name,flush=True)
        finally:
            for p,_,_ in running:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
