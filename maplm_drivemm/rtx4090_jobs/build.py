"""Build a standalone shell payload for the 4090 submit scheduler."""
import argparse
import base64
from io import BytesIO
from pathlib import Path
import textwrap
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prune2drive', action='store_true', help='Package three independent RTX 4090 Prune2Drive jobs')
    modes.add_argument('--mvpruner', action='store_true', help='Package the sequential 90%% and 95%% sweep')
    modes.add_argument('--prompt-study', action='store_true', help='Package the single P1 job')
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    root = directory.parents[1]
    template = (directory / 'job.sh.in').read_text(encoding='utf-8')
    payload = BytesIO()
    with ZipFile(payload, 'w', ZIP_DEFLATED) as archive:
        for package in ('maplm_drivemm', 'drivemm_baseline', 'drivemm_cache', 'internvl_benchmark'):
            for path in sorted((root / package).rglob('*.py')):
                if path != directory / 'build.py' and not path.name.startswith('test_'):
                    archive.write(path, path.relative_to(root).as_posix())
    source = textwrap.fill(base64.b64encode(payload.getvalue()).decode('ascii'), width=100)
    args.output.mkdir(parents=True, exist_ok=True)
    template = template.replace('@SOURCE_ZIP@', source)
    if args.prompt_study or args.mvpruner or args.prune2drive:
        guard = (directory.parent / 'prompt_study' / 'scratch.sh.in').read_text(encoding='utf-8')
        template = template.replace('@JOB_GUARD@', guard.rstrip()).replace('@RUN_PYTHON@', 'run_python')
    else:
        template = template.replace('@JOB_GUARD@\n', '').replace('@RUN_PYTHON@', 'python')
    if args.prune2drive:
        from . import PRUNE2DRIVE_JOBS

        # All reports, including partial predictions, are written directly to persistent storage.
        start, rest = template.split('@COPY_START@')
        template = start + rest.split('@COPY_END@')[1].lstrip('\n')
        template = template.replace('@REPORT_NAME@', 'maplm-prune2drive-results')
        template = template.replace('@RUN_MODULE@', f'{__package__}.prune2drive').replace('@RUN_ACTION@', '')
        dependencies = (
            'nni==3.0 colorama==0.4.6 typeguard==4.1.2 cloudpickle json-tricks schema prettytable wcwidth '
            'astor responses simplejson websockets nvidia-ml-py scipy filelock tqdm '
        )
        for variant, (use_tpe, _) in PRUNE2DRIVE_JOBS.items():
            imports = f'from {__package__}.prune2drive import run'
            if use_tpe:
                imports += f'; from {__package__}.prune2drive import check_tpe_setup; check_tpe_setup()'
            check = f'''    run_python -c '{imports}' >> "$REPORT/setup.log" 2>&1 || exit $?'''
            script = template.replace('@EXTRA_DEPS@', dependencies if use_tpe else 'filelock tqdm ')
            script = script.replace('@CHECK_SETUP@', check)
            script = script.replace('@JOB_NAME@', f'maplm-p2d-{variant}')
            script = script.replace('@RUN_MODE@', f' --variant {variant} --report "$REPORT"')
            target = args.output / f'maplm-prune2drive-{variant}-4090.sh'
            target.write_bytes(script.encode('utf-8'))
            print(target)
        return

    template = template.replace('@COPY_START@\n', '').replace('@COPY_END@\n', '')
    template = template.replace('@EXTRA_DEPS@', '').replace('@CHECK_SETUP@', '')
    template = template.replace('@JOB_NAME@', 'maplm-fp16').replace('@REPORT_NAME@', 'maplm-fp16-results')
    if args.prompt_study:
        from ..prompt_study import VARIANTS
        for variant in VARIANTS:
            target = args.output / f'maplm-{variant}-fp16-4090.sh'
            script = template.replace('@RUN_MODULE@', 'maplm_drivemm.prompt_study')
            script = script.replace('@RUN_MODE@', f' --variant {variant} --report "$REPORT"').replace('@RUN_ACTION@', ' job')
            target.write_bytes(script.encode('utf-8'))
            print(target)
    else:
        name = 'maplm-mvpruner-90-95-4090.sh' if args.mvpruner else 'maplm-fp16-raw-images-4090.sh'
        target = args.output / name
        template = template.replace('@RUN_MODULE@', 'maplm_drivemm.rtx4090_jobs.run').replace('@RUN_ACTION@', '')
        template = template.replace('@RUN_MODE@', ' --mvpruner --report "$REPORT"' if args.mvpruner else '')
        target.write_bytes(template.encode('utf-8'))
        print(target)


if __name__ == '__main__':
    main()
