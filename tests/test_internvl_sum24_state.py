import pytest
from internvl_benchmark.store import atomic_json, read_json
from internvl_sum24.state import publish_run, read_run, benchmark_store


def fixture(root):
    rows = [dict(sample_id='s0', eval_id=0, answer='red')]
    policy = dict(batch_size=1, k=64, test_count=1, probing_count=0)
    run = publish_run(root, dict(policy=policy, identities=dict(top_k='top', base='full')), rows, [])
    return run, rows


def test_identity_mismatch_rejected_without_overwriting_mapping(tmp_path):
    run, rows = fixture(tmp_path)
    original = (tmp_path/'inputs.jsonl').read_bytes()
    changed = dict(run, policy=dict(run['policy'], batch_size=2))
    with pytest.raises(ValueError, match='resume identity'):
        publish_run(tmp_path, changed, [dict(rows[0], answer='blue')], [])
    assert (tmp_path/'inputs.jsonl').read_bytes() == original
    assert read_run(tmp_path) == run


def test_corrupted_commit_fails_instead_of_regeneration(tmp_path):
    run, rows = fixture(tmp_path)
    store = benchmark_store(tmp_path, run, 'base')
    record = dict(sample_id='s0', eval_id=0, reference='red', prediction='red')
    store.commit(0, [record], dict(attempt='one', seconds=1.))
    path = store.folder/'batches'/'000000.json'
    receipt = read_json(path)
    receipt['payload']['rows'][0]['prediction'] = 'blue'
    atomic_json(path, receipt)
    with pytest.raises(ValueError, match='checksum'):
        store.load(0)
    with pytest.raises(ValueError, match='checksum'):
        store.commit(0, [record], {})


def test_corrupted_input_mapping_rejected_after_relocation(tmp_path):
    import shutil
    run, _ = fixture(tmp_path/'source')
    shutil.copytree(tmp_path/'source', tmp_path/'moved')
    assert read_run(tmp_path/'moved') == run
    (tmp_path/'moved'/'inputs.jsonl').write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='input checksum'):
        read_run(tmp_path/'moved')
