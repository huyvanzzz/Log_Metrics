"""Atomic JSON state and streaming checksums, independent of Torch."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def digest(path, *, progress=False):
    from tqdm.auto import tqdm
    path = Path(path)
    value = hashlib.sha256()
    with path.open('rb') as stream, tqdm(total=path.stat().st_size, desc=f'Hash {path.name}',
            unit='B', unit_scale=True, disable=not progress) as bar:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(chunk)
            bar.update(len(chunk))
    return value.hexdigest()


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def atomic_json(path,value):
    return _atomic(path,lambda f:json.dump(value,f,ensure_ascii=False,sort_keys=True,allow_nan=False))


def atomic_jsonl(path,rows):
    def write(stream):
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
    return _atomic(path,write)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]
