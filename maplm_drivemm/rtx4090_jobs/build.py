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
    parser.add_argument('--mvpruner', action='store_true', help='Package the sequential 90%% and 95%% sweep')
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
    name = 'maplm-mvpruner-90-95-4090.sh' if args.mvpruner else 'maplm-fp16-raw-images-4090.sh'
    target = args.output / name
    template = template.replace('@RUN_MODE@', ' --mvpruner' if args.mvpruner else '')
    target.write_bytes(template.replace('@SOURCE_ZIP@', source).encode('utf-8'))
    print(target)


if __name__ == '__main__':
    main()
