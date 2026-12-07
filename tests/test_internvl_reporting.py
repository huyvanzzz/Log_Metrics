import json
import zipfile
from pathlib import Path

import pytest


def fixture_run(tmp_path):
    from internvl_benchmark.runtime import identity
    from internvl_benchmark.store import atomic_json, atomic_jsonl
    rows = [dict(row_index=i,sample_id=f'test-{i}',eval_id=i,answer='red',quota=2,
                 input_ids=[1],image_positions=[],selection=[3]) for i in range(3)]
    inputs = tmp_path/'inputs.jsonl'; atomic_jsonl(inputs,rows)
    config = dict(output=str(tmp_path),count=3,batch_size=16,schema_version=2,top_k=64,configs=['base','top_k'],
                  fingerprint='test',artifacts=dict(inputs_file=str(inputs)),source_commit='abc')
    run = atomic_json(tmp_path/'run.json',config)
    for name in config['configs']:
        atomic_json(tmp_path/'commands'/f'{name}.json',dict(started_at=10))
        for rank,subset in enumerate((rows[:2],rows[2:])):
            record = dict(fingerprint='test',rank=rank,config=name,batch_index=0,workload=2,
                predictions=[dict(row_index=r['row_index'],sample_id=r['sample_id'],prediction='red',
                                  generated_ids=[4,92542],quota=2) for r in subset])
            record['sha256']=identity(record)
            atomic_json(tmp_path/'batches'/name/f'gpu{rank}'/'000000.json',record)
            atomic_json(tmp_path/'attempts'/name/f'gpu{rank}'/'1.json',
                        dict(clean=True,resumed=False,started_at=10,finished_at=12+rank,elapsed_seconds=2+rank))
    return run


def test_report_coverage_wallclock_reuse_and_result_zip(tmp_path):
    from internvl_benchmark.report import report_run, zip_results
    run=fixture_run(tmp_path)
    calls=[]
    def scorer(rows,expected_count):
        calls.append(1)
        assert len(rows)==expected_count==3
        return dict(metrics={'BLEU-1':.5},diagnostics={'prediction_count':3},scoring_identity={'fixture':1})
    result=report_run(run,score_fn=scorer)
    assert result['top_k'] == 64
    assert 'Top-64' in (tmp_path/'README.md').read_text()
    assert 'base_to_top_k_wall_speedup' in result
    assert len(calls)==2
    assert result['configs']['base']['wall_seconds']==3
    assert result['configs']['base']['count']==3
    assert result['configs']['top_k']['useful_quota_tokens']==6
    report_run(run,score_fn=scorer)
    assert len(calls)==2
    archive=zip_results(run)
    with zipfile.ZipFile(archive) as z:
        assert 'summary.json' in z.namelist()
        assert 'predictions/base.jsonl' in z.namelist()
        assert not any(x.startswith(('batches/','cache/')) for x in z.namelist())
        assert z.testzip() is None
        manifest=json.loads(z.read('archive_manifest.json'))
        import hashlib
        assert all(hashlib.sha256(z.read(name)).hexdigest()==sha for name,sha in manifest['files'].items())


def test_corrupt_committed_batch_is_not_scored(tmp_path):
    from internvl_benchmark.report import report_run
    run=fixture_run(tmp_path)
    path=tmp_path/'batches/base/gpu0/000000.json'
    value=json.loads(path.read_text());value['predictions'][0]['prediction']='wrong'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        report_run(run,score_fn=lambda *a,**kw:pytest.fail('should not score'))


def test_zip_files_checks_hash_and_writes_only_requested_files(tmp_path):
    from internvl_benchmark.report import zip_files
    root=tmp_path/'cache';root.mkdir()
    (root/'projected.npy').write_bytes(b'features')
    (root/'checkpoint.safetensors').write_bytes(b'not allowed')
    path=zip_files(root,['projected.npy'],tmp_path/'cache.zip')
    with zipfile.ZipFile(path) as z: assert z.namelist()==['projected.npy']
    with pytest.raises(FileNotFoundError):zip_files(root,['missing'],tmp_path/'bad.zip')
    assert not (tmp_path/'bad.zip').exists()


def test_incomplete_attempt_is_never_reported_as_clean_and_exports_evidence(tmp_path):
    from internvl_benchmark.report import report_run,zip_results
    from internvl_benchmark.store import atomic_json
    run=fixture_run(tmp_path)
    atomic_json(tmp_path/'attempts/base/gpu0/0.json',
                dict(clean=True,resumed=False,started_at=1,finished_at=None,elapsed_seconds=None))
    atomic_json(tmp_path/'preflight/gpu0.json',{'passed':True})
    atomic_json(tmp_path/'memory/base/gpu0.json',{'peak_allocated_bytes':123})
    result=report_run(run,score_fn=lambda rows,expected_count:dict(metrics={},diagnostics={}))
    assert result['configs']['base']['wall_seconds'] is None
    archive=zip_results(run)
    with zipfile.ZipFile(archive) as z:
        assert 'preflight/gpu0.json' in z.namelist()
        assert 'memory/base/gpu0.json' in z.namelist()


def test_report_rejects_modified_mapping_even_if_sample_ids_unchanged(tmp_path):
    from internvl_benchmark.report import report_run
    from internvl_benchmark.store import atomic_json,digest,read_json
    run=fixture_run(tmp_path)
    config=read_json(run)
    path=Path(config['artifacts']['inputs_file'])
    config['measurement']={'inputs_sha256':digest(path)}
    atomic_json(run,config)
    path.write_text(path.read_text().replace('red','blue'))
    with pytest.raises(ValueError,match='inputs|mapping'):
        report_run(run,score_fn=lambda *a,**kw:pytest.fail('corrupted mapping'))


def test_resume_gate_replacement_cannot_change_original_config_timing(tmp_path):
    from internvl_benchmark.report import _config_timing
    from internvl_benchmark.store import atomic_json
    for rank in range(2):
        atomic_json(tmp_path/'attempts/base'/f'gpu{rank}'/'first.json',dict(clean=True,resumed=False,
            started_at=11,finished_at=12+rank,elapsed_seconds=2,controller_started_at=10))
    atomic_json(tmp_path/'commands/base.json',dict(started_at=100))
    result=_config_timing(tmp_path,'base')
    assert result['clean_uninterrupted'] and result['wall_seconds']==3


def test_report_rejects_legacy_run_schema(tmp_path):
    from internvl_benchmark.report import report_run
    from internvl_benchmark.store import atomic_json
    run = atomic_json(tmp_path/'run.json', dict(output=str(tmp_path),configs=['base','top32']))
    with pytest.raises(ValueError, match='legacy|schema'):
        report_run(run)
