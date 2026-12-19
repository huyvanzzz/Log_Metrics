"""The exact commands the Colab script and the Kaggle notebook run, on the tiny checkpoint (CPU, fp32): cache -> generate (image / cache) -> score -> report."""
import json

from drivelmm_o1 import cli
from drivelmm_o1.files import read_json
from tests.conftest import make_samples


def test_notebook_commands_end_to_end(tiny_checkpoint, tmp_path, monkeypatch, capsys):
    samples = make_samples(tmp_path / 'img', count=6, frames=3)
    monkeypatch.setattr(cli, 'load_samples', lambda *a, **k: samples)
    cache, image_run, cache_run = tmp_path / 'cache', tmp_path / 'run_image', tmp_path / 'run_cache'
    cli.main(['cache', '--checkpoint-dir', str(tiny_checkpoint), '--image-root', str(tmp_path / 'img'), '--out', str(cache)])
    common = ['--checkpoint-dir', str(tiny_checkpoint), '--device', 'cpu', '--dtype', 'fp32', '--max-new-tokens', '6']
    cli.main(['generate', *common, '--image-root', str(tmp_path / 'img'), '--out', str(image_run)])
    cli.main(['generate', *common, '--cache-dir', str(cache), '--out', str(cache_run), '--batch-size', '2'])
    for run in (image_run, cache_run):
        cli.main(['score', '--run-dir', str(run)])
        scores = read_json(run / 'scores.json')
        assert scores['counts']['samples'] == 6 and scores['counts']['mcq'] == 3 and 'open_coco_direct' in scores
        merged = read_json(run / 'merge.json')
        assert merged['modules'] == 15 and merged['top1_agreement'] == 1.0 and merged['logit_max_abs_diff'] < 1e-4
        assert 'LoRA merged' in read_json(run / 'run.json')['merge']
        stages = read_json(run / 'resources.json')['stages']
        assert 'load_model' in stages and any(name.startswith('generate_') for name in stages)
    cli.main(['report', '--run-dir', str(cache_run), '--compare-with', str(image_run)])
    out = capsys.readouterr().out
    assert '"identical_answers": 1.0' in out
    cli.main(['resources', '--dir', str(cache_run)])
    assert 'ram_used_peak' in capsys.readouterr().out
    cli.main(['preflight'])
    assert (cache / 'resources.json').exists() and read_json(cache / 'manifest.json')['sha256']
