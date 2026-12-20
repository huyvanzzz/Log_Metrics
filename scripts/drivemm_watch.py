"""Poll an existing Colab kernel without occupying the runtime's single SSH slot."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def command(cli, args):
    target = ['-s', args.session] if args.session else []
    return [str(cli), 'exec', *target, '--timeout', '30']


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['monitor', 'logs', 'gpu'])
    parser.add_argument('-s', '--session', help='Existing Colab session name (default: only active session)')
    parser.add_argument('--output', default='/content/drivemm_attention', help='Worker output directory on Colab')
    parser.add_argument('--once', action='store_true', help='Read one snapshot and exit')
    args = parser.parse_args()
    cli = Path(sys.executable).with_name('colab.exe')
    source = Path(__file__).with_name('drivemm_watch_remote.py').read_text(encoding='utf8')
    # Keep viewer globals isolated and send the result through the notebook's stdout.
    sync_path = Path(__file__).resolve().parents[1] / 'attention_outputs/drivemm_full/sync.json'
    print('DriveMM | Connecting to existing Colab session. Ctrl+C closes this viewer only.', flush=True)
    try:
        while True:
            start = time.monotonic()
            sync = None
            if args.mode == 'monitor' and sync_path.is_file():
                try:
                    sync = json.loads(sync_path.read_bytes())
                except (OSError, ValueError):
                    pass
            script = source + f"\nmain({args.mode!r}, Path({args.output!r}), {sync!r})\n"
            code = f"exec({script!r}, {{'__name__': 'drivemm_snapshot'}})\n"
            result = subprocess.run(command(cli, args), input=code.encode(), stdout=subprocess.PIPE,
                                    env=dict(os.environ, PYTHONUTF8='1'))
            output = result.stdout.decode('utf8', 'replace').replace('\r\r\n', '\n')
            if result.returncode:
                print(output)
                print('Check that the runtime is active. For multiple sessions pass -s NAME. No GPU was requested.')
                return result.returncode
            if sys.stdout.isatty() and os.name == 'nt':
                os.system('cls')
            print(output.strip(), flush=True)
            if args.once:
                return 0
            time.sleep(max(0.5, 5 - (time.monotonic() - start)))
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        print('Viewer failed:', exc)
        return 1


if __name__ == '__main__':
    sys.exit(main())
