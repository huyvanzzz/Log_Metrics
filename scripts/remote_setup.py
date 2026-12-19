"""Runs ON the GPU machine (Colab runtime or any Linux box), from the unpacked code folder.

Keeps the runtime's own torch / torchvision / numpy (they are passed to pip as constraints), installs the pins of requirements.txt,
stops when pip reports a conflict involving a package this code uses, makes sure Java exists (METEOR) and runs the scoring preflight.
Same logic as the setup cell of the Part A notebook."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KEEP = ('torch', 'torchvision', 'numpy')
OURS = ('transformers', 'tokenizers', 'peft', 'accelerate', 'huggingface-hub', 'torch', 'numpy', 'einops', 'sentencepiece', 'pycocoevalcap',
        'kagglehub', 'safetensors')


def pip(*args, capture=False):
    return subprocess.run([sys.executable, '-m', 'pip', *args], capture_output=capture, text=True, check=not capture)


def conflicts(check_output):
    return [line for line in check_output.splitlines() if any(line.startswith(name + ' ') or (' requires ' + name) in line for name in OURS)]


def main():
    frozen = pip('freeze', capture=True).stdout.splitlines()
    constraints = ROOT / 'constraints.txt'
    constraints.write_text('\n'.join(line for line in frozen if line.split('==')[0].lower() in KEEP), encoding='utf-8')
    pip('install', '-q', '-r', str(ROOT / 'requirements.txt'), '-c', str(constraints))
    mine = conflicts(pip('check', capture=True).stdout)
    print('\n'.join(mine) or 'pip check: no conflict involving the packages this code uses')
    if mine:
        sys.exit('dependency conflict in the packages this code uses: stop and fix before running')
    if shutil.which('java') is None:                      # scoring (METEOR) needs Java
        subprocess.run('apt-get install -y -qq default-jre-headless', shell=True, check=True)
    subprocess.run([sys.executable, '-m', 'drivelmm_o1.cli', 'preflight'], check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
