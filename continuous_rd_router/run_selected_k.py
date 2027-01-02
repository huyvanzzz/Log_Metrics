"""Internal-only evaluation CLI; fresh baseline generation is an inference phase, never training."""
import argparse
from pathlib import Path
import sys
from bootstrap import activate
activate()
helpers=Path(__file__).resolve().parent.parent/'drivelm_analysis'
if helpers.is_dir():sys.path.insert(0,str(helpers))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('plan');a.add_argument('--zip',required=True);a.add_argument('--nll',required=True)
    a.add_argument('--output',required=True);a.add_argument('--seed',type=int,default=42)
    a.add_argument('--targets',nargs='+',type=int,default=[8,16,32,64,76,128,153,256,512])
    a=sub.add_parser('prepare');a.add_argument('--output',required=True)
    for name in ('references','target-input','projected','base','merged','work'):a.add_argument('--'+name,default='')
    a.add_argument('--gpus',type=int,choices=(1,2),default=2);a.add_argument('--batch-size',type=int,default=4)
    a.add_argument('--parity-atol',type=float,default=.002);a.add_argument('--parity-rtol',type=float,default=.002)
    a.add_argument('--reference-mode',choices=['regenerate_internal','original'],default='regenerate_internal')
    a.add_argument('--generation-batch-size',type=int,default=4)
    a=sub.add_parser('worker');a.add_argument('--output',required=True);a.add_argument('--rank',type=int,required=True)
    a.add_argument('--preflight-only',action='store_true')
    a=sub.add_parser('launch');a.add_argument('--output',required=True);a.add_argument('--preflight-only',action='store_true')
    a=sub.add_parser('finalize');a.add_argument('--output',required=True)
    args=p.parse_args()
    if args.command=='plan':
        from selected_k_eval.plan import make_plan
        make_plan(args.zip,args.nll,args.output,seed=args.seed,targets=args.targets)
    elif args.command=='prepare':
        from selected_k_eval.runtime import prepare
        prepare(args.output,references=args.references,target_input=args.target_input,projected=args.projected,
            base=args.base,merged=args.merged,work=args.work,gpu_count=args.gpus,batch_size=args.batch_size,
            parity_atol=args.parity_atol,parity_rtol=args.parity_rtol,reference_mode=args.reference_mode,
            generation_batch_size=args.generation_batch_size)
    elif args.command=='worker':
        from selected_k_eval.runtime import worker
        worker(args.output,args.rank,preflight_only=args.preflight_only)
    elif args.command=='launch':
        from selected_k_eval.runtime import launch
        launch(args.output,preflight_only=args.preflight_only)
    elif args.command=='finalize':
        from selected_k_eval.report import finalize
        finalize(args.output)


if __name__=='__main__':main()
