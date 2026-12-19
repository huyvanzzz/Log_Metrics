"""CPU unit tests for internvl_drivelm_val (data, cache, attention)."""
import json
from pathlib import Path

import numpy as np
import pytest

from internvl_drivelm_val import attention, cache, data
from internvl_drivelm_val.attention import _merge_shards, build_or_load_val_attention
from internvl_drivelm_val.cache import build_or_load_val_cache
from internvl_drivelm_val.data import (
    CAM_KEY_MAP,
    CAMERAS,
    CONFIG_NAMES,
    IMG_END_TOKEN_ID,
    IMG_TOKEN_ID,
    LAYERS,
    VISUAL,
    _resolve_image_path,
    find_val_json,
    parse_val_questions,
    tokenize_val_rows,
)


def _make_dummy_images(root: Path, frame_tag: str, subdir: str = 'samples') -> dict[str, str]:
    raw_paths = {}
    for raw_cam in CAM_KEY_MAP:
        cam_dir = root / subdir / raw_cam
        cam_dir.mkdir(parents=True, exist_ok=True)
        img_file = cam_dir / f'{frame_tag}_{raw_cam}.jpg'
        img_file.write_bytes(b'fake-jpg')
        raw_paths[raw_cam] = f'../nuscenes/samples/{raw_cam}/{img_file.name}'
    return raw_paths


def test_constants_contract():
    assert CONFIG_NAMES == ('Full_1536', 'L15_priortr_s_base', 'L15_priortr_s_plus_bias102')
    assert IMG_TOKEN_ID == 92546
    assert IMG_END_TOKEN_ID == 92545
    assert LAYERS == 24
    assert VISUAL == 1536
    assert CAMERAS == ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
    assert set(CAM_KEY_MAP.values()) == set(CAMERAS)


def test_find_val_json_variants(tmp_path: Path):
    # Direct child
    direct = tmp_path / 'v1_1_val_nus_q_only.json'
    direct.write_text('{}', encoding='utf-8')
    assert find_val_json(str(direct)) == direct.resolve()
    assert find_val_json(str(tmp_path)) == direct.resolve()

    # Nested rglob
    nested_root = tmp_path / 'nested_ds'
    nested_file = nested_root / 'a' / 'b' / 'v1_1_val_nus_q_only.json'
    nested_file.parent.mkdir(parents=True)
    nested_file.write_text('{}', encoding='utf-8')
    assert find_val_json(str(nested_root)) == nested_file.resolve()

    # Missing
    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        find_val_json(str(empty_dir))
    with pytest.raises(FileNotFoundError):
        find_val_json(str(tmp_path / 'does_not_exist'))


def test_resolve_image_path_prefixes_backslashes_and_fallback(tmp_path: Path):
    # Path under val_data/samples/CAM_FRONT/img1.jpg
    p1 = tmp_path / 'val_data' / 'samples' / 'CAM_FRONT' / 'img1.jpg'
    p1.parent.mkdir(parents=True)
    p1.write_bytes(b'x')

    assert _resolve_image_path(r'..\data\nuscenes\samples\CAM_FRONT\img1.jpg', tmp_path, {}) == p1.resolve()
    assert _resolve_image_path('nuscenes/samples/CAM_FRONT/img1.jpg', tmp_path, {}) == p1.resolve()
    assert _resolve_image_path('samples/CAM_FRONT/img1.jpg', tmp_path, {}) == p1.resolve()

    # Unique filename fallback
    p2 = tmp_path / 'weird_folder' / 'unique_cam.jpg'
    p2.parent.mkdir(parents=True)
    p2.write_bytes(b'y')
    idx = {'unique_cam.jpg': [p2]}
    assert _resolve_image_path('unknown/prefix/unique_cam.jpg', tmp_path, idx) == p2.resolve()

    # Ambiguous filename fallback raises FileNotFoundError
    p3a = tmp_path / 'dir_a' / 'dup.jpg'
    p3b = tmp_path / 'dir_b' / 'dup.jpg'
    p3a.parent.mkdir(parents=True)
    p3b.parent.mkdir(parents=True)
    p3a.write_bytes(b'a')
    p3b.write_bytes(b'b')
    with pytest.raises(FileNotFoundError):
        _resolve_image_path('other/dup.jpg', tmp_path, {'dup.jpg': [p3a, p3b]})

    # Completely missing
    with pytest.raises(FileNotFoundError):
        _resolve_image_path('samples/CAM_FRONT/missing.jpg', tmp_path, {})


def test_parse_val_questions_official_nested_order_and_dedup(tmp_path: Path):
    f0_paths = _make_dummy_images(tmp_path, 'frame0', subdir='nuscenes/samples')
    f1_paths = _make_dummy_images(tmp_path, 'frame1', subdir='nuscenes/samples')

    # Intentionally scramble QA category key order to verify canonical
    # perception + prediction + planning + behavior ordering!
    payload = {
        'sceneA': {
            'key_frames': {
                'kf1': {
                    'image_paths': f0_paths,
                    'QA': {
                        'behavior': [{'Q': '<image>\nBehavior Q?'}],
                        'planning': [{'Q': '<image>Planning Q?'}],
                        'perception': [
                            {'Q': '<image>\nPerception Q0?'},
                            {'Q': 'Perception Q1?'},
                        ],
                        'prediction': [{'Q': '<image>\nPrediction Q?'}],
                    },
                },
                'kf2': {
                    # Reuse identical frame0 images to verify deduplication
                    'image_paths': f0_paths,
                    'QA': {
                        'perception': [{'Q': 'Reuse frame0 Q?'}],
                    },
                },
            }
        },
        'sceneB': {
            'key_frames': {
                'kf3': {
                    'image_paths': f1_paths,
                    'QA': {
                        'planning': [{'Q': '<image>\nSceneB Planning?'}],
                    },
                }
            }
        },
    }
    json_path = tmp_path / 'v1_1_val_nus_q_only.json'
    json_path.write_text(json.dumps(payload), encoding='utf-8')

    rows, unique_frames = parse_val_questions(json_path, tmp_path)
    assert len(rows) == 7
    assert len(unique_frames) == 2

    # Verify exact DriveLM official IDs and category order
    assert [r['id'] for r in rows] == [
        'sceneA_kf1_0',
        'sceneA_kf1_1',
        'sceneA_kf1_2',
        'sceneA_kf1_3',
        'sceneA_kf1_4',
        'sceneA_kf2_0',
        'sceneB_kf3_0',
    ]
    assert [r['category'] for r in rows[:5]] == [
        'perception',
        'perception',
        'prediction',
        'planning',
        'behavior',
    ]

    # Verify raw_question preserved while leading <image>\n / <image> stripped for prompt question
    assert rows[0]['raw_question'] == '<image>\nPerception Q0?'
    assert rows[0]['question'] == 'Perception Q0?'
    assert rows[1]['raw_question'] == 'Perception Q1?'
    assert rows[1]['question'] == 'Perception Q1?'
    assert rows[3]['raw_question'] == '<image>Planning Q?'
    assert rows[3]['question'] == 'Planning Q?'

    # Verify frame deduplication & canonical camera order
    assert [r['feature_index'] for r in rows] == [0, 0, 0, 0, 0, 0, 1]
    assert [Path(p).name for p in unique_frames[0]] == [
        'frame0_CAM_FRONT.jpg',
        'frame0_CAM_FRONT_LEFT.jpg',
        'frame0_CAM_FRONT_RIGHT.jpg',
        'frame0_CAM_BACK.jpg',
        'frame0_CAM_BACK_LEFT.jpg',
        'frame0_CAM_BACK_RIGHT.jpg',
    ]
    assert list(rows[0]['camera_paths'].keys()) == list(CAMERAS)


def test_parse_val_questions_flat_list_fallback(tmp_path: Path):
    f0_paths = _make_dummy_images(tmp_path, 'flat0', subdir='samples')
    payload = [
        {'id': 'flat_0', 'question': '<image>\nFlat Q0?', 'image_paths': f0_paths},
        {'id': 'flat_1', 'question': 'Flat Q1?', 'image': f0_paths},
    ]
    json_path = tmp_path / 'flat.json'
    json_path.write_text(json.dumps(payload), encoding='utf-8')

    rows, unique_frames = parse_val_questions(json_path, tmp_path)
    assert len(rows) == 2
    assert len(unique_frames) == 1
    assert [r['id'] for r in rows] == ['flat_0', 'flat_1']
    assert rows[0]['raw_question'] == '<image>\nFlat Q0?'
    assert rows[0]['question'] == 'Flat Q0?'
    assert rows[0]['feature_index'] == 0
    assert rows[1]['feature_index'] == 0


def test_tokenize_val_rows_with_mock_tokenizer():
    class FakeConv:
        roles = ('user', 'assistant')

        def __init__(self):
            self.msgs = []

        def append_message(self, role, msg):
            self.msgs.append((role, msg))

        def get_prompt(self):
            return self.msgs[0][1] + '\nASSISTANT:'

    class FakeTokenizer:
        def convert_tokens_to_ids(self, tok):
            return {'<IMG_CONTEXT>': IMG_TOKEN_ID, '</img>': IMG_END_TOKEN_ID}[tok]

        def __call__(self, prompt, add_special_tokens=True, truncation=False):
            ids = [1]
            i = 0
            while i < len(prompt):
                if prompt.startswith('<IMG_CONTEXT>', i):
                    ids.append(IMG_TOKEN_ID)
                    i += len('<IMG_CONTEXT>')
                elif prompt.startswith('</img>', i):
                    ids.append(IMG_END_TOKEN_ID)
                    i += len('</img>')
                elif prompt.startswith('<img>', i):
                    ids.append(92544)
                    i += len('<img>')
                elif prompt[i] == '\n':
                    ids.append(13)
                    i += 1
                else:
                    ids.append(100 + (ord(prompt[i]) % 50))
                    i += 1
            return {'input_ids': ids}

    rows = [
        {'id': 's_f_0', 'question': 'What is ahead?', 'feature_index': 0},
        {'id': 's_f_1', 'question': 'Any pedestrians?', 'feature_index': 0},
    ]
    out = tokenize_val_rows(rows, model_dir='unused', tokenizer=FakeTokenizer(), conv_factory=FakeConv)
    assert len(out) == 2
    for r in out:
        assert len(r['image_positions']) == VISUAL
        assert r['img_end'] == r['image_positions'][-1] + 1
        assert r['input_ids'][r['img_end']] == IMG_END_TOKEN_ID
        assert r['prior_pos'] == r['img_end'] + 1
        assert r['prior_pos'] < r['prompt_length']
        assert r['prompt_length'] == len(r['input_ids'])


def test_build_or_load_val_cache_build_resume_and_external(tmp_path: Path):
    frames = [
        [str(tmp_path / f'f{f}_c{c}.jpg') for c in range(6)]
        for f in range(3)
    ]
    calls = []

    def failing_extractor(paths):
        idx = len(calls)
        calls.append(paths)
        if idx == 1:
            raise RuntimeError('Simulated crash on frame 1')
        return np.full((6, 256, 2048), float(idx + 1), dtype=np.float16)

    cache_dir = tmp_path / 'val_projected_cache'
    with pytest.raises(RuntimeError, match='Simulated crash'):
        build_or_load_val_cache(cache_dir, frames, 'unused', extractor_fn=failing_extractor)

    # Progress should record 1 completed frame
    prog = json.loads((cache_dir / 'progress.json').read_text(encoding='utf-8'))
    assert prog['completed'] == 1
    assert not (cache_dir / 'cache_meta.json').exists()

    # Resume: frame 0 must NOT be re-extracted
    resumed_calls = []

    def resuming_extractor(paths):
        resumed_calls.append(paths)
        val = 2.0 if len(resumed_calls) == 1 else 3.0
        return np.full((6, 256, 2048), val, dtype=np.float16)

    out_dir = build_or_load_val_cache(cache_dir, frames, 'unused', extractor_fn=resuming_extractor)
    assert out_dir == cache_dir
    assert len(resumed_calls) == 2
    assert (cache_dir / 'cache_meta.json').is_file()
    assert (cache_dir / 'index.json').is_file()
    assert not (cache_dir / 'progress.json').exists()

    arr = np.load(str(cache_dir / 'projected.npy'))
    assert arr.shape == (3, 6, 256, 2048)
    assert arr.dtype == np.float16
    assert np.all(arr[0] == 1.0)
    assert np.all(arr[1] == 2.0)
    assert np.all(arr[2] == 3.0)

    # Reload completed cache: extractor must not be invoked
    def forbid(_paths):
        raise AssertionError('Should not be called when cache is already complete')

    assert build_or_load_val_cache(cache_dir, frames, 'unused', extractor_fn=forbid) == cache_dir

    # External cache reuse via parent directory (containing val_projected_cache/)
    reused = build_or_load_val_cache(
        tmp_path / 'other_cache',
        frames,
        'unused',
        val_cache_input=str(tmp_path),
        extractor_fn=forbid,
    )
    assert reused == cache_dir.resolve()

    # Shape mismatch in external cache raises ValueError
    with pytest.raises(ValueError, match='shape mismatch'):
        build_or_load_val_cache(
            tmp_path / 'other_cache2',
            frames[:2],
            'unused',
            val_cache_input=str(cache_dir),
        )


def test_build_or_load_val_attention_build_reload_external_and_shard_merge(tmp_path: Path):
    rows = [
        {
            'row_index': i,
            'id': f'scene_kf_{i}',
            'feature_index': i % 2,
            'prompt_length': 1600 + i,
            'img_end': 1550,
            'prior_pos': 1551,
        }
        for i in range(5)
    ]
    attn_dir = tmp_path / 'val_attention_cache'
    cache_dir = tmp_path / 'val_projected_cache'
    cache_dir.mkdir()

    seen_batches = []

    def mock_collector(batch_rows, c_dir):
        assert c_dir == cache_dir
        seen_batches.append([r['id'] for r in batch_rows])
        b = len(batch_rows)
        attn_val = np.zeros((b, LAYERS, VISUAL), dtype=np.float32)
        prior_val = np.zeros((b, LAYERS, VISUAL), dtype=np.float32)
        for bi, r in enumerate(batch_rows):
            attn_val[bi] = float(r['row_index'] + 1)
            prior_val[bi] = float(r['row_index'] + 10)
        return {'attention': attn_val, 'prior_q': prior_val}

    out_dir = build_or_load_val_attention(
        attn_dir,
        rows,
        cache_dir,
        'unused',
        batch_size=2,
        collector_fn=mock_collector,
    )
    assert out_dir == attn_dir
    assert seen_batches == [['scene_kf_0', 'scene_kf_1'], ['scene_kf_2', 'scene_kf_3'], ['scene_kf_4']]

    attn_arr = np.load(str(attn_dir / 'attention.npy'))
    prior_arr = np.load(str(attn_dir / 'prior_q.npy'))
    assert attn_arr.shape == (5, LAYERS, VISUAL)
    assert prior_arr.shape == (5, LAYERS, VISUAL)
    assert attn_arr.dtype == np.float32
    assert prior_arr.dtype == np.float32
    for i in range(5):
        assert np.all(attn_arr[i] == float(i + 1))
        assert np.all(prior_arr[i] == float(i + 10))

    meta = json.loads((attn_dir / 'meta.json').read_text(encoding='utf-8'))
    assert meta['complete'] is True
    assert meta['count'] == 5
    assert meta['layers'] == 24
    assert meta['visual_tokens'] == 1536

    samples = [json.loads(line) for line in (attn_dir / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [s['id'] for s in samples] == [r['id'] for r in rows]

    # Reload without calling collector_fn
    def forbid(_batch, _c):
        raise AssertionError('Should not run collector when cache is already complete')

    assert build_or_load_val_attention(attn_dir, rows, cache_dir, 'unused', collector_fn=forbid) == attn_dir

    # External reuse via parent dir containing val_attention_cache/
    reused = build_or_load_val_attention(
        tmp_path / 'unused_attn',
        rows,
        cache_dir,
        'unused',
        val_attn_input=str(tmp_path),
        collector_fn=forbid,
    )
    assert reused == attn_dir.resolve()

    # Test 2-GPU shard merge & temp shard cleanup
    merge_dir = tmp_path / 'merged_attn'
    merge_dir.mkdir()
    (merge_dir / 'rows_input.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    for rank in range(2):
        idx = list(range(rank, 5, 2))
        s_attn = np.stack([np.full((LAYERS, VISUAL), float(g + 100), dtype=np.float32) for g in idx])
        s_prior = np.stack([np.full((LAYERS, VISUAL), float(g + 200), dtype=np.float32) for g in idx])
        np.save(str(merge_dir / f'shard_rank{rank}_attention.npy'), s_attn)
        np.save(str(merge_dir / f'shard_rank{rank}_prior_q.npy'), s_prior)
        (merge_dir / f'shard_rank{rank}_done.json').write_text(
            json.dumps({'rank': rank, 'world_size': 2, 'indices': idx, 'count': len(idx)}),
            encoding='utf-8',
        )

    _merge_shards(merge_dir, rows, world_size=2, ids_sha256=meta['ids_sha256'])
    m_attn = np.load(str(merge_dir / 'attention.npy'))
    m_prior = np.load(str(merge_dir / 'prior_q.npy'))
    for g in range(5):
        assert np.all(m_attn[g] == float(g + 100))
        assert np.all(m_prior[g] == float(g + 200))
    # Temp shard files must be cleaned up
    assert not list(merge_dir.glob('shard_rank*'))
    assert not (merge_dir / 'rows_input.jsonl').exists()


def test_execute_val_config_full_topk_and_atomic_resume(tmp_path: Path):
    from internvl_drivelm_val.worker import execute_val_config

    rows = [
        {
            'row_index': i,
            'eval_id': i,
            'id': f'scene0_kf0_{i}',
            'raw_question': f'<image>\nQuestion {i}?',
            'question': f'Question {i}?',
            'feature_index': i % 2,
        }
        for i in range(5)
    ]
    projected_arr = np.zeros((2, 6, 256, 2048), dtype=np.float16)

    # 1. Full_1536 (selection=None -> topk=False)
    full_calls = []

    def mock_full_gen(_model, _tok, batch, projected, *, topk):
        assert topk is False
        assert len(batch) == len(projected)
        for r in batch:
            assert 'selection' not in r
        full_calls.append([r['id'] for r in batch])
        return [
            {
                'prediction': f'full_ans_{r["eval_id"]}',
                'generated_ids': [10, 92542],
                'generated_length': 2,
                'stop_reason': 'eos',
            }
            for r in batch
        ]

    done_full = execute_val_config(
        tmp_path,
        config_name='Full_1536',
        batch_size=2,
        rows=rows,
        selection=None,
        model=None,
        tokenizer=None,
        projected_arr=projected_arr,
        attempt='a1',
        rank=0,
        generate_fn=mock_full_gen,
    )
    assert done_full == 5
    assert full_calls == [
        ['scene0_kf0_0', 'scene0_kf0_1'],
        ['scene0_kf0_2', 'scene0_kf0_3'],
        ['scene0_kf0_4'],
    ]

    b0 = [
        json.loads(line)
        for line in (tmp_path / 'configs' / 'Full_1536' / 'batches' / 'batch_000000.jsonl')
        .read_text(encoding='utf-8')
        .splitlines()
    ]
    assert b0[0]['id'] == 'scene0_kf0_0'
    assert b0[0]['eval_id'] == 0
    assert b0[0]['question'] == '<image>\nQuestion 0?'
    assert b0[0]['answer'] == 'full_ans_0'
    assert b0[0]['generated_length'] == 2
    assert b0[0]['stop_reason'] == 'eos'

    # 2. L15_priortr_s_base (selection provided -> topk=True) with simulated crash & atomic resume
    sel = np.tile(np.arange(64, dtype=np.uint16), (5, 1))
    topk_calls = []

    def failing_topk_gen(_model, _tok, batch, projected, *, topk):
        assert topk is True
        for r in batch:
            assert len(r['selection']) == 64
        topk_calls.append([r['id'] for r in batch])
        if len(topk_calls) == 2:
            raise RuntimeError('Simulated crash on batch 2')
        return [
            {
                'prediction': f'topk_ans_{r["eval_id"]}',
                'generated_ids': [20, 92542],
                'generated_length': 2,
                'stop_reason': 'eos',
            }
            for r in batch
        ]

    with pytest.raises(RuntimeError, match='Simulated crash'):
        execute_val_config(
            tmp_path,
            config_name='L15_priortr_s_base',
            batch_size=2,
            rows=rows,
            selection=sel,
            model=None,
            tokenizer=None,
            projected_arr=projected_arr,
            attempt='a1',
            rank=1,
            generate_fn=failing_topk_gen,
        )

    resumed_calls = []
    progress_events = []

    def resumed_topk_gen(_model, _tok, batch, projected, *, topk):
        assert topk is True
        resumed_calls.append([r['id'] for r in batch])
        return [
            {
                'prediction': f'topk_ans_{r["eval_id"]}',
                'generated_ids': [20, 92542],
                'generated_length': 2,
                'stop_reason': 'eos',
            }
            for r in batch
        ]

    done_topk = execute_val_config(
        tmp_path,
        config_name='L15_priortr_s_base',
        batch_size=2,
        rows=rows,
        selection=sel,
        model=None,
        tokenizer=None,
        projected_arr=projected_arr,
        attempt='a2',
        rank=1,
        generate_fn=resumed_topk_gen,
        progress=lambda **kw: progress_events.append(kw),
    )
    assert done_topk == 5
    # Batch 0 was already committed atomically and must NOT be re-run
    assert resumed_calls == [['scene0_kf0_2', 'scene0_kf0_3'], ['scene0_kf0_4']]
    assert [e['processed'] for e in progress_events] == [2, 4, 5]


def test_build_caches_zip_outputs_zip_and_zero_pii(tmp_path: Path):
    import zipfile
    from internvl_drivelm_val import build_val_outputs, run_val_benchmark
    from internvl_drivelm_val.runtime import build_caches_zip
    from internvl_drivelm_val.worker import execute_val_config

    root = tmp_path / 'val_run'
    cache_dir = root / 'val_projected_cache'
    attn_dir = root / 'val_attention_cache'
    cache_dir.mkdir(parents=True)
    attn_dir.mkdir(parents=True)

    # Populate minimal valid cache files for ZIP #1
    np.save(cache_dir / 'projected.npy', np.zeros((1, 6, 256, 2048), dtype=np.float16))
    (cache_dir / 'index.json').write_text('{"f0": 0}', encoding='utf-8')
    (cache_dir / 'cache_meta.json').write_text('{"complete": true}', encoding='utf-8')
    np.save(attn_dir / 'attention.npy', np.zeros((4, LAYERS, VISUAL), dtype=np.float32))
    np.save(attn_dir / 'prior_q.npy', np.zeros((4, LAYERS, VISUAL), dtype=np.float32))
    (attn_dir / 'samples.jsonl').write_text('{"id": "s_f_0"}\n', encoding='utf-8')
    (attn_dir / 'meta.json').write_text('{"complete": true}', encoding='utf-8')

    cache_zip = build_caches_zip(root, cache_dir, attn_dir)
    assert cache_zip == root / 'drivelm_val_caches.zip'
    assert cache_zip.is_file()
    with zipfile.ZipFile(cache_zip, 'r') as zf:
        names = set(zf.namelist())
        assert names == {
            'val_projected_cache/projected.npy',
            'val_projected_cache/index.json',
            'val_projected_cache/cache_meta.json',
            'val_attention_cache/attention.npy',
            'val_attention_cache/prior_q.npy',
            'val_attention_cache/samples.jsonl',
            'val_attention_cache/meta.json',
        }
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED

    # Populate all 3 configs' batches
    rows = [
        {
            'row_index': i,
            'eval_id': i,
            'id': f'sceneX_kfY_{i}',
            'raw_question': f'<image>\nVal Q{i}?',
            'question': f'Val Q{i}?',
            'feature_index': 0,
        }
        for i in range(4)
    ]
    projected_arr = np.zeros((1, 6, 256, 2048), dtype=np.float16)
    sel = np.tile(np.arange(64, dtype=np.uint16), (4, 1))

    (root / 'run.json').write_text(
        json.dumps(
            {
                'schema': 'internvl-drivelm-val-v1',
                'configs': list(CONFIG_NAMES),
                'k': 64,
                'batch_size_full': 2,
                'batch_size_topk': 2,
                'config_batch_sizes': {
                    'Full_1536': 2,
                    'L15_priortr_s_base': 2,
                    'L15_priortr_s_plus_bias102': 2,
                },
                'count': 4,
                'num_frames': 1,
                'num_gpus': 2,
            }
        ),
        encoding='utf-8',
    )
    (root / 'swap_stats.json').write_text(
        json.dumps({'count': 4, 'k': 64, 'bias_positions_total': 102}),
        encoding='utf-8',
    )

    for cname in CONFIG_NAMES:
        execute_val_config(
            root,
            config_name=cname,
            batch_size=2,
            rows=rows,
            selection=None if cname == 'Full_1536' else sel,
            model=None,
            tokenizer=None,
            projected_arr=projected_arr,
            attempt='t1',
            rank=0 if cname == 'Full_1536' else 1,
            generate_fn=lambda _m, _t, batch, _p, *, topk, c=cname: [
                {
                    'prediction': f'{c}_pred_{r["eval_id"]}',
                    'generated_ids': [1, 92542],
                    'generated_length': 2,
                    'stop_reason': 'eos',
                }
                for r in batch
            ],
        )

    report = build_val_outputs(root)
    outputs_zip = Path(report['outputs_zip'])
    assert outputs_zip == root / 'drivelm_val_outputs.zip'
    assert outputs_zip.is_file()
    assert report['cache_zip'] == str(cache_zip)

    pii_keys = {'email', 'team', 'authors', 'institution', 'country'}
    with zipfile.ZipFile(outputs_zip, 'r') as zf:
        zip_names = set(zf.namelist())
        assert zip_names == {
            'output_Full_1536.json',
            'output_L15_priortr_s_base.json',
            'output_L15_priortr_s_plus_bias102.json',
            'swap_stats.json',
            'run.json',
        }
        for name in zip_names:
            text = zf.read(name).decode('utf-8')
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                assert not (set(parsed.keys()) & pii_keys)
            elif isinstance(parsed, list):
                for item in parsed:
                    assert set(item.keys()) == {'id', 'question', 'answer'}
                    assert not (set(item.keys()) & pii_keys)

    for cname in CONFIG_NAMES:
        data_out = json.loads((root / f'output_{cname}.json').read_text(encoding='utf-8'))
        assert len(data_out) == 4
        assert [d['id'] for d in data_out] == [f'sceneX_kfY_{i}' for i in range(4)]
        assert len({d['id'] for d in data_out}) == 4
        assert [d['question'] for d in data_out] == [f'<image>\nVal Q{i}?' for i in range(4)]
        assert [d['answer'] for d in data_out] == [f'{cname}_pred_{i}' for i in range(4)]

    # Verify clean_raw_cache_after_done removes only raw cache dirs inside root when cache ZIP exists
    report2 = run_val_benchmark(root, clean_raw_cache_after_done=True)
    assert Path(report2['outputs_zip']).is_file()
    assert cache_zip.is_file()
    assert not cache_dir.exists()
    assert not attn_dir.exists()



def test_drivelm_val_notebook_ast_and_privacy():
    import ast

    nb_path = Path(__file__).resolve().parents[1] / 'notebooks' / 'kaggle_internvl_drivelm_val_official.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4 and nb['nbformat_minor'] == 5
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(codes) == 5
    for cell in codes:
        ast.parse(''.join(cell['source']))
    src = '\n'.join(''.join(c['source']) for c in codes)
    for token in (
        "VAL_DATASET_INPUT = ''",
        "VAL_CACHE_INPUT = ''",
        "VAL_ATTN_INPUT = ''",
        'prepare_val_run',
        'run_val_benchmark',
        'drivelm_val_caches.zip',
        'drivelm_val_outputs.zip',
        'CLEAN_RAW_CACHE_AFTER_ZIP = True',
    ):
        assert token in src
    c1 = ''.join(codes[0]['source'])
    assert c1.index("'pip'") < c1.index('\nimport transformers')
    lower_src = src.lower()
    for pii in ('email', 'institution', 'authors'):
        assert pii not in lower_src


def test_split_batch_starts_and_sharded_full_1536(tmp_path):
    from internvl_drivelm_val.runtime import _split_batch_starts, build_val_outputs
    from internvl_drivelm_val.worker import execute_val_config

    shards = _split_batch_starts(32, 8, num_gpus=2)
    assert shards == [[0, 8], [16, 24]]

    rows = [
        dict(id=f'id_{i}', eval_id=i, row_index=i, feature_index=0, raw_question=f'Q{i}')
        for i in range(32)
    ]
    proj = [np.zeros((6, 256, 4), dtype=np.float32)]

    def fake_gen(model, tokenizer, batch, projected, *, topk):
        assert topk is False
        return [dict(prediction=f"A{r['eval_id']}", generated_length=1, stop_reason='eos') for r in batch]

    for rank, s_list in enumerate(shards):
        done = execute_val_config(
            tmp_path,
            config_name='Full_1536',
            batch_size=8,
            rows=rows,
            selection=None,
            model=None,
            tokenizer=None,
            projected_arr=proj,
            attempt='att1',
            rank=rank,
            batch_starts=s_list,
            generate_fn=fake_gen,
        )
        assert done == 16

    (tmp_path / 'run.json').write_text(
        json.dumps(
            dict(
                schema='internvl-drivelm-val-v1',
                configs=['Full_1536', 'L15_priortr_s_base', 'L15_priortr_s_plus_bias102'],
                k=64,
                batch_size_full=8,
                batch_size_topk=8,
                config_batch_sizes={'Full_1536': 8, 'L15_priortr_s_base': 8, 'L15_priortr_s_plus_bias102': 8},
                count=32,
                num_frames=1,
                num_gpus=2,
            )
        ),
        encoding='utf-8',
    )
    rep = build_val_outputs(tmp_path, configs_to_include=['Full_1536'])
    assert list(rep['outputs'].keys()) == ['Full_1536']
    assert (tmp_path / 'output_Full_1536.json').is_file()
    assert (tmp_path / 'drivelm_val_outputs.zip').is_file()
    merged = json.loads((tmp_path / 'output_Full_1536.json').read_text(encoding='utf-8'))
    assert len(merged) == 32
    assert [r['answer'] for r in merged] == [f'A{i}' for i in range(32)]
