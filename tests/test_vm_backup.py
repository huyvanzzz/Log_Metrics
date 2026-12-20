"""scripts/vm_backup.py: incremental attention chunks + predictions copy; a rebuild from the chunks equals the original arrays."""
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def _load(monkeypatch, src, dst, exit_file, log_file):
    for key, value in dict(BACKUP_SRC=src, BACKUP_DST=dst, BACKUP_EXIT=exit_file, BACKUP_LOG=log_file).items():
        monkeypatch.setenv(key, str(value))
    spec = importlib.util.spec_from_file_location('vm_backup_under_test', Path(__file__).parents[1] / 'scripts' / 'vm_backup.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, 'argv', ['vm_backup.py', 'full', '0.001'])
    spec.loader.exec_module(module)
    return module


def test_chunks_rebuild_the_attention_arrays(tmp_path, monkeypatch):
    src, dst = tmp_path / 'run', tmp_path / 'drive'
    src.mkdir()
    rng = np.random.default_rng(0)
    shape = (6, 2, 5)
    last = np.lib.format.open_memmap(src / 'attn_last.npy', mode='w+', dtype=np.float32, shape=shape)
    mean = np.lib.format.open_memmap(src / 'attn_mean.npy', mode='w+', dtype=np.float32, shape=shape)
    (src / 'run.json').write_text('{}')
    exit_file = tmp_path / 'full.exit'
    backup = _load(monkeypatch, src, dst, exit_file, tmp_path / 'full.log')
    (dst / 'attn_chunks').mkdir(parents=True)

    def finish(rows):
        for row in rows:
            last[row], mean[row] = rng.random(shape[1:]), rng.random(shape[1:])
        last.flush(); mean.flush()
        with open(src / 'predictions.jsonl', 'a') as handle:
            for row in rows:
                handle.write(json.dumps(dict(row=row, id=f's{row}')) + '\n')

    saved = backup.saved_rows()
    finish([0, 1, 2])
    assert backup.once(saved) is False and saved == {0, 1, 2}
    finish([5, 3])
    assert backup.once(saved) is False
    assert backup.once(saved) is False                                  # nothing new: no empty chunk
    assert len(glob.glob(str(dst / 'attn_chunks' / 'rows_*.npz'))) == 2
    finish([4])
    exit_file.write_text('0')
    assert backup.once(saved) is True                                   # the pass after the exit file is the last one
    assert (dst / 'run.json').exists() and len((dst / 'predictions.jsonl').read_text().splitlines()) == 6
    rebuilt = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for path in sorted(glob.glob(str(dst / 'attn_chunks' / 'rows_*.npz'))):
        with np.load(path) as chunk:
            rebuilt[0][chunk['rows']], rebuilt[1][chunk['rows']] = chunk['last'], chunk['mean']
    np.testing.assert_array_equal(rebuilt[0], np.asarray(last))
    np.testing.assert_array_equal(rebuilt[1], np.asarray(mean))
    # a restart resumes from what is on Drive instead of saving everything again
    assert backup.saved_rows() == {0, 1, 2, 3, 4, 5}


def test_a_line_being_written_is_not_copied(tmp_path, monkeypatch):
    src, dst = tmp_path / 'run', tmp_path / 'drive'
    src.mkdir(); (dst / 'attn_chunks').mkdir(parents=True)
    backup = _load(monkeypatch, src, dst, tmp_path / 'full.exit', tmp_path / 'full.log')
    (src / 'predictions.jsonl').write_bytes(b'{"row": 0, "id": "a"}\n{"row": 1, "id": "b"}\n{"row": 2, "id": "c", "ans')      # cut in the middle
    assert backup.copy_complete_lines(str(src / 'predictions.jsonl'), str(dst / 'predictions.jsonl')) == [0, 1]
    assert [json.loads(line)['row'] for line in (dst / 'predictions.jsonl').read_text().splitlines()] == [0, 1]
    (src / 'predictions.jsonl').write_bytes(b'{"row": 0, "id": "a"}\n{"row": 1, "id": "b"}\n{"row": 2, "id": "c"}\n')           # now finished
    assert backup.copy_complete_lines(str(src / 'predictions.jsonl'), str(dst / 'predictions.jsonl')) == [0, 1, 2]
    (src / 'predictions.jsonl').write_bytes(b'')
    assert backup.copy_complete_lines(str(src / 'predictions.jsonl'), str(dst / 'predictions.jsonl')) == []
