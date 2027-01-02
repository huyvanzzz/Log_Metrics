"""Verified CLI for the isolated RD experiment suite."""
import argparse
from pathlib import Path
from bootstrap import activate
activate()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--work',required=True);prep.add_argument('--nll',default='')
    prep.add_argument('--projected',default='');prep.add_argument('--base',default='')
    ids=sub.add_parser('bind-ids');ids.add_argument('--data',required=True);ids.add_argument('--nll',required=True)
    t=sub.add_parser('train');t.add_argument('--data',required=True);t.add_argument('--output',required=True)
    t.add_argument('--experiment',choices=['rd_e1','rd_e2','rd_e3','rd_e5','rd_e6'],required=True)
    t.add_argument('--gamma',type=float,default=0.);t.add_argument('--seed',type=int,default=42)
    t.add_argument('--device',default='cuda:0');t.add_argument('--selection',choices=['allocation','legacy_mse'],default='allocation')
    s=sub.add_parser('select');s.add_argument('--runs',nargs='+',required=True);s.add_argument('--output',required=True)
    e=sub.add_parser('evaluate');e.add_argument('--data',required=True);e.add_argument('--selection',required=True)
    e.add_argument('--output',required=True);e.add_argument('--device',default='cpu')
    e.add_argument('--targets',nargs='+',type=int,default=[64,76,153])
    o=sub.add_parser('prepare-official');o.add_argument('--work',required=True);o.add_argument('--trained-inputs',required=True)
    for key in ('projected','attention','base','prepared'):
        o.add_argument('--'+key,default='')
    r=sub.add_parser('route');r.add_argument('--work',required=True);r.add_argument('--selection',required=True)
    r.add_argument('--offline',required=True);r.add_argument('--output',required=True)
    r.add_argument('--experiment',required=True);r.add_argument('--target',type=int,default=64)
    r.add_argument('--mode',choices=['mean_k','mean_prefill_tflops'],default='mean_k');r.add_argument('--device',default='cuda:0')
    g=sub.add_parser('generate');g.add_argument('--work',required=True);g.add_argument('--output',required=True)
    g.add_argument('--batch-size',type=int,default=8);g.add_argument('--pilot-count',type=int,default=0)
    c=sub.add_parser('score');c.add_argument('--output',required=True)
    return p


def main():
    a=parser().parse_args()
    if a.command=='prepare':
        from internvl_router_crb.data import prepare_train,train_inputs
        from internvl_router_crb.reference import SPLIT
        from rd_router.data import bind_ids
        work=Path(a.work);work.mkdir(parents=True,exist_ok=True)
        prepare_train(work,work,SPLIT,a.nll,a.projected,a.base)
        records,_=train_inputs(a.nll,SPLIT)
        bind_ids(work,records)
    elif a.command=='bind-ids':
        from internvl_router_crb.data import train_inputs
        from internvl_router_crb.reference import SPLIT
        from rd_router.data import bind_ids
        records,_=train_inputs(a.nll,SPLIT)
        bind_ids(a.data,records)
    elif a.command=='train':
        from rd_router.data import Inputs
        from rd_router.training import train,RECIPE_E1
        train(Inputs(a.data,a.device),a.output,a.experiment,a.gamma,
              recipe=dict(RECIPE_E1,seed=a.seed),selection=a.selection)
    elif a.command=='select':
        from rd_router.evaluation import select_runs
        select_runs(a.runs,a.output)
    elif a.command=='evaluate':
        from rd_router.data import Inputs
        from rd_router.evaluation import evaluate
        evaluate(Inputs(a.data,a.device),a.selection,a.output,a.targets)
    elif a.command=='prepare-official':
        from internvl_router_crb.data import prepare_test
        work=Path(a.work);work.mkdir(parents=True,exist_ok=True)
        prepare_test(work,Path(a.trained_inputs),a.projected,a.attention,a.base,a.prepared)
    elif a.command=='route':
        from rd_router.official import route
        route(a.work,a.selection,a.offline,a.output,a.experiment,a.target,a.mode,a.device)
    elif a.command=='generate':
        from rd_router.official import generate
        generate(a.work,a.output,a.batch_size,pilot_count=a.pilot_count)
    elif a.command=='score':
        from rd_router.official import score
        score(a.output)


if __name__=='__main__':
    main()
