"""CPU tests for drivemm_baseline: prompt = the fork's, batching, receipts, calibration, tiny-model generation and the worker."""
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from drivemm_baseline import calibrate as calibration, data, monitor, prompt, store
from drivemm_baseline.sources import GENERATION

ROOT = Path(__file__).resolve().parents[1]
TINY_CONFIG = dict(
    architectures=['LlavaLlamaForCausalLM'], model_type='llama', hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=1000, max_position_embeddings=8192, rms_norm_eps=1e-5,
    rope_theta=500000.0, tie_word_embeddings=False, bos_token_id=1, eos_token_id=[3], pad_token_id=0, torch_dtype='float32',
    mm_vision_tower='google/siglip-so400m-patch14-384', mm_vision_select_layer=-2, mm_vision_select_feature='patch',
    mm_projector_type='mlp2x_gelu', mm_hidden_size=1152, image_aspect_ratio='square', mm_patch_merge_type='spatial_unpad',
    mm_newline_position='one_token', mm_tunable_parts='mm_vision_tower,mm_mlp_adapter,mm_language_model',
    mm_use_im_start_end=False, mm_use_im_patch_token=False, tokenizer_padding_side='right', tokenizer_model_max_length=32768)


@pytest.fixture(scope='module')
def tiny_model_dir(tmp_path_factory):
    """A random-weight Llava checkpoint whose config asks for the SigLIP tower, like the real DriveMM config."""
    pytest.importorskip('llava')
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    directory = tmp_path_factory.mktemp('tiny_drivemm')
    build = dict(TINY_CONFIG, mm_tunable_parts='mm_mlp_adapter,mm_language_model', delay_load=True)
    (directory / 'config.json').write_text(json.dumps(build))
    torch.manual_seed(0)
    model = LlavaLlamaForCausalLM(LlavaLlamaForCausalLM.config_class.from_pretrained(str(directory)))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.2)
    model.save_pretrained(directory)
    (directory / 'config.json').write_text(json.dumps(TINY_CONFIG))
    (directory / 'generation_config.json').write_text(json.dumps(
        dict(bos_token_id=1, do_sample=True, eos_token_id=[3], pad_token_id=0, temperature=0.6, top_p=0.9, max_length=131072)))
    return directory


@pytest.fixture
def tiny_model(tiny_model_dir, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')  # a tower build would try to download Google's SigLIP: fail instead
    from drivemm_baseline.model import load_model
    return load_model(tiny_model_dir, device='cpu').float()


def question(generator, text_tokens):
    return [-200] * 6 + torch.randint(10, 900, (text_tokens,), generator=generator).tolist()


# ---- prompt -------------------------------------------------------------------------------------------------------

def test_strip_markers_removes_exactly_the_last_two_image_tokens():
    ids = [5, -200, 6, -200, 7, -200, 8, -200, 9, -200, 10, -200, 11, -200, 12, -200, 13]
    assert prompt.strip_markers(ids) == [5, -200, 6, -200, 7, -200, 8, -200, 9, -200, 10, -200, 11, 12, 13]
    with pytest.raises(ValueError):
        prompt.strip_markers([-200] * 7)


def test_multi_prompt_is_the_forks_text():
    assert prompt.MULTI_PROMPT == ('1: <image> 2: <image> 3: <image> 4: <image> 5: <image> 6: <image>. These six images are the '
                                   'front view, front left view, front right view, back view, back left view and back right '
                                   'view of the ego vehicle.')


def test_generation_settings_are_the_forks():
    assert GENERATION == dict(do_sample=False, temperature=0, max_new_tokens=1024)


def test_official_train_file_is_checked_by_sha256(tmp_path, monkeypatch):
    fake = tmp_path / 'train.py'
    fake.write_text('def preprocess_llama3(): pass\n')
    monkeypatch.setattr(prompt, 'official_train_path', lambda: fake)
    with pytest.raises(ValueError, match='RoboTron-Drive'):
        prompt.load_preprocess_llama3()


def test_prompt_ids_equal_the_fork_pipeline_on_real_questions(tmp_path_factory):
    """MVPruner/Prune2Drive: "<image>\\n"+q -> [8:] -> multi_prompt+<image>+q+<image> -> preprocess_llama3 -> drop last two -200."""
    pytest.importorskip('llava')
    import copy
    import random
    import transformers
    try:
        from huggingface_hub import snapshot_download
        from drivemm_baseline.sources import MODEL_ID, MODEL_REVISION
        from drivemm_cache.sources import resolve_prepared
        model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=[
            'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json', 'generation_config.json'])
        prepared = resolve_prepared()
    except Exception as exc:  # offline
        pytest.skip(f'needs the Hugging Face Hub: {exc}')
    rows = [json.loads(line) for line in Path(prepared).read_text(encoding='utf-8').splitlines() if line.strip()]
    random.Random(0).shuffle(rows)
    source = prompt.official_train_path().read_text(encoding='utf-8').replace('\r', '')
    start = source.index('def preprocess_llama3(')
    function = source[start:source.index('\ndef ', start + 10)]
    from typing import Dict
    namespace = dict(copy=copy, torch=torch, transformers=transformers, Dict=Dict, IGNORE_INDEX=-100, IMAGE_TOKEN_INDEX=-200)
    exec(function, namespace)  # the real deepcopy, as in the fork (slow: about one second per question)
    plain = transformers.AutoTokenizer.from_pretrained(model_dir, use_fast=False)

    def fork(text):
        multi_prompt = (  # as in the fork's scripts/inference.py
            '1: <image> 2: <image> 3: <image> 4: <image> 5: <image> 6: <image>. '
            'These six images are the front view, front left view, front right view, '
            'back view, back left view and back right view of the ego vehicle.')
        merged = multi_prompt + '<image>' + ('<image>\n' + text)[8:] + '<image>'
        ids = namespace['preprocess_llama3']([[{'from': 'human', 'value': merged}, {'from': 'gpt', 'value': ''}]], plain,
                                             has_image=True)['input_ids'][:, :-1][0]
        markers = (ids == -200).nonzero(as_tuple=True)[0][-2:]
        keep = torch.ones(len(ids), dtype=torch.bool)
        keep[markers] = False
        return ids[keep].tolist()

    tokenizer = prompt.prepare_tokenizer(model_dir)
    preprocess = prompt.load_preprocess_llama3()
    for row in rows[:12]:
        assert prompt.build_input_ids(row['question'], tokenizer, preprocess) == fork(row['question'])


# ---- data ---------------------------------------------------------------------------------------------------------

def rows_file(tmp_path, count=4, **changes):
    path = tmp_path / 'test.jsonl'
    with path.open('w', encoding='utf-8') as handle:
        for i in range(count):
            row = dict(eval_id=i, sample_id=f's{i}', question=f'q{i}', answer=f'a{i}', split='test', camera_paths={})
            row.update(changes)
            handle.write(json.dumps(row) + '\n')
    return path


def test_read_rows_requires_sequential_eval_ids_and_unique_samples(tmp_path):
    assert [r['question'] for r in data.read_rows(rows_file(tmp_path), expected=4)] == ['q0', 'q1', 'q2', 'q3']
    with pytest.raises(ValueError):
        data.read_rows(rows_file(tmp_path), expected=5)
    with pytest.raises(ValueError):
        data.read_rows(rows_file(tmp_path, split='train'), expected=4)
    path = tmp_path / 'dup.jsonl'
    path.write_text('\n'.join(json.dumps(dict(eval_id=i, sample_id='same', question='q', answer='a', camera_paths={}))
                              for i in range(2)) + '\n')
    with pytest.raises(ValueError):
        data.read_rows(path, expected=2)


def test_plan_batches_group_one_frame_shortest_first():
    frame_of = {0: 5, 1: 5, 2: 5, 3: 2, 4: 5}
    lengths = {0: 30, 1: 10, 2: 20, 3: 99, 4: 15}
    assert data.plan_batches([0, 1, 2, 3, 4], frame_of, lengths, 3) == [(2, [3]), (5, [1, 4, 2]), (5, [0])]
    assert data.plan_batches([4, 0], frame_of, lengths, 8) == [(5, [4, 0])]


def test_download_cache_accepts_root_or_subfolder_layouts_and_a_pinned_handle(tmp_path):
    def serve(layout):
        def downloader(handle, path, output_dir):
            name = Path(path).name
            if layout == 'root' and '/' in path or layout == 'sub' and '/' not in path:
                raise FileNotFoundError(path)
            target = Path(output_dir) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(name)
            return str(target)
        return downloader
    for layout in ('root', 'sub'):
        folder = data.download_cache('owner/ds/versions/3', tmp_path / layout, downloader=serve(layout))
        assert sorted(p.name for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')) == sorted(data.CACHE_FILES)
        assert (folder / 'index.json').read_text() == 'index.json'
    for bad in ('', 'owner/ds', 'owner/ds/versions/0', 'a b/ds/versions/1'):
        with pytest.raises(ValueError):
            data.download_cache(bad, tmp_path / 'bad', downloader=serve('root'))
    with pytest.raises(ValueError):
        data.download_cache('owner/other/versions/1', tmp_path / 'root', downloader=serve('root'))
    with pytest.raises(FileNotFoundError):
        data.download_cache('owner/ds/versions/3', tmp_path / 'none', downloader=lambda *a, **k: (_ for _ in ()).throw(OSError('no')))


# ---- run store ----------------------------------------------------------------------------------------------------

def test_run_identity_and_receipts(tmp_path):
    config = store.init_run(tmp_path, dict(a=1), extra=1)
    assert store.init_run(tmp_path, dict(a=1), extra=2)['fingerprint'] == config['fingerprint']
    with pytest.raises(ValueError):
        store.init_run(tmp_path, dict(a=2))
    store.commit(tmp_path, config, 7, [dict(eval_id=0, sample_id='s0', prediction='x', new_tokens=3, finished=True),
                                       dict(eval_id=1, sample_id='s1', prediction='y', new_tokens=4, finished=False)], 2)
    done = store.committed(tmp_path, config)
    assert sorted(done) == [0, 1] and done[1]['batch_size'] == 2 and done[0]['prediction'] == 'x'
    receipt = next((tmp_path / 'receipts').glob('*.json'))
    original = receipt.read_text()
    receipt.write_text(original.replace('"x"', '"z"'))
    with pytest.raises(ValueError, match='mismatch'):
        store.committed(tmp_path, config)
    receipt.write_text(original)
    store.commit(tmp_path, config, 7, [dict(eval_id=1, sample_id='s1', prediction='again', new_tokens=1, finished=True)], 1)
    with pytest.raises(ValueError, match='two receipts'):
        store.committed(tmp_path, config)


# ---- monitor and calibration --------------------------------------------------------------------------------------

def test_monitor_records_peaks_and_merges_sessions(tmp_path):
    watcher = monitor.ResourceMonitor([tmp_path], interval=0.05).start()
    with watcher.stage('step') as result:
        blob = bytearray(40 * 1024 * 1024)
        (tmp_path / 'file.bin').write_bytes(bytes(blob))
        import time
        time.sleep(0.2)
    watcher.stop()
    assert result['rss_peak'] >= 40 * 1024 * 1024 and result['ram_used_peak'] > 0
    assert max(result['disk_used_peak'].values()) > 0 and result['seconds'] >= 0.2
    first = monitor.save_stage(tmp_path / 'drive', 'step', result, env={'gpu': None})
    second = monitor.save_stage(tmp_path / 'drive', 'step', dict(result, rss_peak=result['rss_peak'] * 2, seconds=1.0))
    stage = second['stages']['step']
    assert stage['sessions'] == 2 and stage['rss_peak'] == result['rss_peak'] * 2 and stage['seconds'] == result['seconds'] + 1.0
    assert first['environment'] == {'gpu': None}


class FakeMonitor:
    def __init__(self, allocated):
        self.allocated = allocated
        self.entered = []

    def stage(self, name):
        from contextlib import contextmanager

        @contextmanager
        def block():
            self.entered.append(name)
            result = {}
            yield result
            result.update(torch_allocated_peak=self.allocated[name], torch_reserved_peak=self.allocated[name] + 1,
                          gpu_device_used_peak=self.allocated[name] + 2, ram_used_peak=5)
        return block()


def fake_torch():
    cuda = types.SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None, OutOfMemoryError=MemoryError)
    return types.SimpleNamespace(cuda=cuda)


def test_calibration_picks_the_fastest_batch_and_stops_at_the_first_oom():
    calls = []

    def generate(subset, new_tokens):
        calls.append(len(subset))
        if len(subset) == 16:
            raise MemoryError
    entries = [dict(ids=[0] * (100 - i), eval_id=i, frame=0) for i in range(64)]
    monitor_ = FakeMonitor({f'calibration_b{n}': n * 100 for n in (1, 2, 4, 8, 16)})
    seconds = {1: 1.0, 2: 0.6, 4: 0.35, 8: 0.3}  # batch n takes seconds[n]
    ticks = iter([t for n in (1, 2, 4, 8) for t in (0.0, seconds[n])] + [0.0])
    report = calibration.calibrate(generate, entries, 700, monitor_, torch_module=fake_torch(), clock=lambda: next(ticks))
    assert calls == [1, 2, 4, 8, 16]
    assert [t['passed'] for t in report['trials']] == [True, True, True, True, False]
    # questions/second: 1/1.0, 2/0.6, 4/0.35, 8/0.3 -> batch 8 is the fastest
    assert report['selected']['batch_size'] == 8
    assert report['trials'][0]['torch_allocated_peak'] == 100
    table = calibration.format_table(report)
    assert 'Selected batch size: 8' in table and 'out of memory' in table


def test_calibration_fails_when_batch_one_does_not_fit():
    def generate(subset, new_tokens):
        raise MemoryError
    entries = [dict(ids=[0, 1], eval_id=0, frame=0)]
    with pytest.raises(RuntimeError, match='Batch size 1'):
        calibration.calibrate(generate, entries, 10, FakeMonitor({}), torch_module=fake_torch())


# ---- tiny official model ------------------------------------------------------------------------------------------

def test_model_loads_without_the_tower_and_batched_left_padded_greedy_equals_single(tiny_model):
    from drivemm_baseline.model import generate_batch
    assert not hasattr(tiny_model.get_vision_tower(), 'vision_tower')  # the tower was not built
    assert tiny_model.config.tokenizer_padding_side == 'left'
    generator = torch.Generator().manual_seed(1)
    questions = [question(generator, n) for n in (7, 12, 9)]
    features = [torch.randn(6, 729, 32, generator=generator) for _ in questions]
    single = [generate_batch(tiny_model, [q], [f], max_new_tokens=6, pad_id=0, eos_ids=(3,))[0][0]
              for q, f in zip(questions, features)]
    batched, finished = generate_batch(tiny_model, questions, features, max_new_tokens=6, pad_id=0, eos_ids=(3,))
    assert batched == single and len(batched) == 3
    assert all(len(sequence) == 6 for sequence in batched) and finished == [False] * 3
    assert len({tuple(s) for s in single}) > 1  # the questions really produce different answers


def test_generation_uses_the_cached_features_and_reports_eos(tiny_model):
    from drivemm_baseline.model import generate_batch
    generator = torch.Generator().manual_seed(2)
    q = question(generator, 8)
    one = 20 * torch.randn(6, 729, 32, generator=generator)  # strong enough to move the tiny random model
    two = 20 * torch.randn(6, 729, 32, generator=generator)
    a = generate_batch(tiny_model, [q], [one], max_new_tokens=8, pad_id=0, eos_ids=(3,))[0][0]
    b = generate_batch(tiny_model, [q], [two], max_new_tokens=8, pad_id=0, eos_ids=(3,))[0][0]
    assert a != b  # the image features change the answer
    sequence, finished = generate_batch(tiny_model, [q], [one], max_new_tokens=8, pad_id=0, eos_ids=tuple(a[:1]))
    assert finished == [True] and sequence[0] == a[:1]


# ---- worker -------------------------------------------------------------------------------------------------------

def make_run(tmp_path, count=5, frames=2):
    drive, output = tmp_path / 'drive', tmp_path / 'out'
    cache = tmp_path / 'cache'
    cache.mkdir()
    generator = np.random.default_rng(3)
    np.save(cache / 'features.npy', generator.normal(size=(frames, 6, 729, 32)).astype(np.float16))
    (cache / 'manifest.json').write_text('{}')
    (cache / 'index.json').write_text('{}')
    rng = torch.Generator().manual_seed(4)
    ids = {e: question(rng, 5 + e) for e in range(count)}
    drive.mkdir()
    (drive / 'inputs.json').write_text(json.dumps(dict(identity='x', input_ids={str(e): v for e, v in ids.items()})))
    config = store.init_run(drive, dict(test='worker'), frame_of={str(e): e % frames for e in range(count)},
                            sample_ids=[f's{e}' for e in range(count)], calibration_new_tokens=4)
    (drive / 'calibration.json').write_text(json.dumps(dict(
        fingerprint=config['fingerprint'], gpu=monitor.environment([tmp_path]).get('gpu'), new_tokens=4, trials=[], selected=dict(batch_size=2))))
    return drive, output, cache, config, ids


ORIGINALS = {}  # the unpatched functions, kept across repeated run_worker calls in one test


def run_worker(tmp_path, tiny_model_dir, monkeypatch, drive, output, cache, batch_size=None, fail_after=None):
    from drivemm_baseline import model as model_module, worker
    execution = tmp_path / 'execution.json'
    execution.write_text(json.dumps(dict(output=str(output), drive=str(drive), cache_dir=str(cache),
                                         model_dir=str(tiny_model_dir), prepared_file='', batch_size=batch_size, device='cpu')))
    output.mkdir(exist_ok=True)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setattr(prompt, 'prepare_tokenizer', lambda path: types.SimpleNamespace(
        decode=lambda tokens, skip_special_tokens=True: ' '.join(map(str, tokens))))
    real_generate = ORIGINALS.setdefault('generate_batch', model_module.generate_batch)
    calls = []

    def generate(model, input_ids, frame_features, **options):
        calls.append(len(input_ids))
        if fail_after is not None and len(calls) > fail_after:
            raise KeyboardInterrupt('simulated interruption')
        return real_generate(model, input_ids, frame_features, pad_id=0, eos_ids=(3,), **options)
    monkeypatch.setattr(model_module, 'generate_batch', generate)
    real_load = ORIGINALS.setdefault('load_model', model_module.load_model)
    monkeypatch.setattr(model_module, 'load_model', lambda path, device='cpu': real_load(path, device='cpu').float())
    monkeypatch.setitem(worker.GENERATION, 'max_new_tokens', 5)
    worker.run(execution)
    return calls


def test_worker_answers_everything_resumes_after_an_interruption_and_matches_a_clean_run(tmp_path, tiny_model_dir, monkeypatch):
    clean = tmp_path / 'clean'
    clean.mkdir()
    drive, output, cache, config, ids = make_run(clean)
    run_worker(clean, tiny_model_dir, monkeypatch, drive, output, cache)
    reference = store.committed(drive, config)
    assert sorted(reference) == [0, 1, 2, 3, 4]
    assert json.loads((output / 'status.json').read_text())['state'] == 'complete'
    assert all(r['batch_size'] == 2 for r in reference.values())
    assert 'load_model' in json.loads((drive / 'resources.json').read_text())['stages']
    assert 'generation' in json.loads((drive / 'resources.json').read_text())['stages']

    broken = tmp_path / 'broken'
    broken.mkdir()
    drive2, output2, cache2, config2, _ = make_run(broken)
    with pytest.raises(KeyboardInterrupt):
        run_worker(broken, tiny_model_dir, monkeypatch, drive2, output2, cache2, fail_after=1)
    assert json.loads((output2 / 'status.json').read_text())['state'] == 'error'
    partial = store.committed(drive2, config2)
    assert 0 < len(partial) < 5
    calls = run_worker(broken, tiny_model_dir, monkeypatch, drive2, output2, cache2, batch_size=1)
    final = store.committed(drive2, config2)
    assert sorted(final) == [0, 1, 2, 3, 4] and sum(calls) == 5 - len(partial)  # only the missing questions were generated
    assert all(final[e]['prediction'] == reference[e]['prediction'] for e in range(5))  # batch 2, 1 and clean agree


# ---- notebook -----------------------------------------------------------------------------------------------------

def test_notebook_matches_its_builder_and_is_wired():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import build_drivemm_baseline_notebook as builder
    notebook = builder.make_notebook()
    assert json.loads((ROOT / 'notebooks' / builder.NOTEBOOK).read_text(encoding='utf-8')) == notebook
    sources = [''.join(c['source']) for c in notebook['cells']]
    code = '\n'.join(s for c, s in zip(notebook['cells'], sources) if c['cell_type'] == 'code')
    assert "SOURCE_BRANCH = 'drivemm-7b'" in code and "'drivemm_baseline'" in code
    assert "transformers.__version__ != '4.46.3'" in code and "'torchvision', 'numpy'" in code
    assert "'--no-deps', 'git+https://github.com/zhijian11/RoboTron-Drive@d384f4363f1a882c8e92e96eb60268c84f879eac'" in code
    for name in ('fetch_cache', 'fetch_model', 'prepare', 'launch', 'wait', 'score', 'report'):
        assert f'runtime.{name}(' in code or f'import {name}' in code or f', {name}' in code, name
    config = next(s for c, s in zip(notebook['cells'], sources) if c['cell_type'] == 'code' and 'CACHE_DATASET' in s and 'DRIVE_RUN' in s)
    for line in ('CACHE_DATASET =', 'DRIVE_RUN =', 'BATCH_SIZE ='):
        assert any(l.startswith(line) for l in config.splitlines()), line  # top-level assignments


# ---- runtime ------------------------------------------------------------------------------------------------------

def test_score_and_report_on_a_finished_tiny_run(tmp_path, tiny_model_dir, monkeypatch):
    import shutil
    if shutil.which('java') is None:
        pytest.skip('the METEOR scorer needs Java')
    pytest.importorskip('pycocoevalcap')
    from drivemm_baseline import runtime
    drive, output, cache, config, ids = make_run(tmp_path)
    run_worker(tmp_path, tiny_model_dir, monkeypatch, drive, output, cache)
    done = store.committed(drive, config)
    prepared = tmp_path / 'test.jsonl'
    with prepared.open('w', encoding='utf-8') as handle:
        for e in range(5):
            answer = done[e]['prediction'] if e % 2 == 0 else f'a different reference {e}'
            handle.write(json.dumps(dict(eval_id=e, sample_id=f's{e}', question='q', answer=answer, split='test', camera_paths={})) + '\n')
    execution = tmp_path / 'execution.json'
    payload = json.loads(execution.read_text())
    execution.write_text(json.dumps(dict(payload, prepared_file=str(prepared))))
    result = runtime.score(execution)
    assert set(result['metrics']) == {'BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr'}
    assert sum(result['generation']['batch_sizes'].values()) == 5
    lines = (drive / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()
    assert [json.loads(l)['eval_id'] for l in lines] == [0, 1, 2, 3, 4]
    assert (drive / 'metrics.json').is_file()
    data_ = runtime.report(execution)
    assert {'load_model', 'generation'} <= set(data_['stages'])


def test_prepare_on_the_real_questions_with_a_stand_in_cache(tmp_path, monkeypatch):
    """The pinned test.jsonl and the DriveMM tokenizer, a cache stand-in: frames, tokens, identity, calibration length."""
    pytest.importorskip('llava')
    try:
        from huggingface_hub import snapshot_download
        from drivemm_baseline.sources import MODEL_ID, MODEL_REVISION
        from drivemm_cache.sources import resolve_prepared
        model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=[
            'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json', 'generation_config.json'])
        prepared = resolve_prepared()
    except Exception as exc:  # offline
        pytest.skip(f'needs the Hugging Face Hub: {exc}')
    from drivemm_baseline import runtime
    from drivemm_baseline.sources import PREPARED_SHA256
    from drivemm_cache.sources import read_frames
    from internvl_benchmark.cache import frame_key
    index = {frame_key(frame): row for row, frame in enumerate(read_frames(prepared))}
    reader = types.SimpleNamespace(
        manifest=dict(fingerprint='stand-in', features_sha256='stand-in', model=dict(revision=MODEL_REVISION),
                      shape=[189, 6, 729, 4096], sources=dict(prepared_sha256=PREPARED_SHA256)),
        row=lambda paths: index[frame_key(paths)])
    monkeypatch.setattr(runtime, 'load_cache', lambda directory: reader)
    drive, output = tmp_path / 'drive', tmp_path / 'out'
    path = runtime.prepare(output, drive, cache_dir=tmp_path, model_dir=model_dir, batch_size=None)
    config = store.read_run(drive)
    assert len(config['sample_ids']) == 16817 and set(config['frame_of'].values()) == set(range(189))
    assert 1 <= config['calibration_new_tokens'] <= 1024
    inputs = json.loads((drive / 'inputs.json').read_text())
    assert len(inputs['input_ids']) == 16817
    assert all(ids.count(-200) == 6 for ids in inputs['input_ids'].values())
    assert json.loads(path.read_text())['batch_size'] is None
    again = runtime.prepare(output, drive, cache_dir=tmp_path, model_dir=model_dir, batch_size=4)  # reuses everything
    assert json.loads(again.read_text())['batch_size'] == 4 and store.read_run(drive)['fingerprint'] == config['fingerprint']
