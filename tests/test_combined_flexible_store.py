import json
import numpy as np
import pytest

from smolvlm_combined_topk.config import validate_settings
from smolvlm_combined_topk.store import (write_run, read_run, load_shard,
    finalize_export, open_attention, prepare_selections, load_selections)
from test_combined_topk_store import rows


def make_run(root, k=16, layers=(22, 9, 11)):
    settings = validate_settings(dict(top_k=k, layer_indices=list(layers)))
    path = write_run(root, dict(identity={'policy': 'test'}, settings=settings,
        geometry=[len(layers),384], layer_ids=list(layers), batch_size=64,
        shard_count=2), rows())
    return path, settings


@pytest.mark.parametrize('k', [1,16,32,384])
def test_dynamic_store_roundtrip_and_selection(tmp_path, k):
    path, settings = make_run(tmp_path, k)
    run = read_run(path)
    assert run['geometry'] == [3,384]
    assert 'settings' not in run['identity']
    for rank in range(2):
        shard = load_shard(run, rank)
        values = np.full(shard.array.shape, .001, np.float32)
        values[:,0,100] = .002
        shard.write(shard.global_rows, values)
        shard.commit()
    export = finalize_export(path, progress=False)
    result = open_attention(export)
    assert result.metadata['layer_ids'] == [22,9,11]
    assert result.attention.shape == (5,3,384)
    selection = prepare_selections(export, settings=settings)
    selected = load_selections(selection,22,settings=settings)
    expected = sorted(([100] + [i for i in range(384) if i !=100])[:k])
    assert selected['indices'][0].tolist() == expected
    assert selected['absolute_positions'][0].tolist() == expected
    assert prepare_selections(export, settings=settings) == selection
    other = dict(settings, top_k=2 if k !=2 else 3)
    with pytest.raises(ValueError):
        prepare_selections(export, settings=other)
    with pytest.raises(ValueError):
        make_run(tmp_path, k=2 if k !=2 else 3)
    original = json.loads(path.read_text())
    original['settings']['layer_indices'] = [9,22,11]
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError): read_run(path)


def test_measurement_identity_does_not_depend_on_k(tmp_path):
    first,_ = make_run(tmp_path/'a', 16)
    second,_ = make_run(tmp_path/'b', 32)
    assert read_run(first)['fingerprint'] == read_run(second)['fingerprint']
