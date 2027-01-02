"""Read-only local audit with explicit source and data provenance."""
import json
from pathlib import Path
import subprocess
import torch
import numpy as np
from bootstrap import activate, ROOT, REVISION
activate()
from internvl_router.config import ARCH, RECIPE
from internvl_router.labels import read_table,degradation,delta_matrix
from internvl_router_crb.data import NLL_SHA, CACHE_ID
from internvl_router_crb.reference import SPLIT


def main():
    results=dict(baseline_revision=REVISION,backbone=ARCH,base_recipe=RECIPE,actual_crb_epochs=10,
        expected_nll_sha=NLL_SHA,expected_projected_cache=CACHE_ID,
        split_counts=np.bincount(SPLIT).tolist(),torch=torch.__version__,cuda=torch.cuda.is_available(),
        gpu_count=torch.cuda.device_count(),tables=[])
    for name in ('router_nll.json','docs/router-result/data-router-gt/router_nll.json',
        'docs/router-result/data-router-generation/router-generation-34000/router_nll.json'):
        p=ROOT/name
        table=read_table(p,expected_sha=None,expected_count=None)
        d=degradation(delta_matrix(table['records']))
        results['tables'].append(dict(path=name,sha=table['sha256'],count=len(d),
            matches_training_protocol=table['sha256']==NLL_SHA,mean_d=d.mean(0).tolist(),
            finite=bool(np.isfinite(d).all()),manifest=p.with_name('manifest.json').exists(),
            export=p.with_name('export.json').exists()))
    out=Path(__file__).parent/'audit_results.json'
    out.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
