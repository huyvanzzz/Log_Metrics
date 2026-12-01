import json
from pathlib import Path
import pytest


def test_cache_download_is_pinned_and_requests_only_selected_files(tmp_path):
    from internvl_lora.workflow import download_cache_files
    calls=[]
    def download(handle,*,path,output_dir):
        calls.append((handle,path)); p=Path(output_dir)/path;p.write_text('{}');return str(p)
    with pytest.raises(ValueError,match='versions'):
        download_cache_files('owner/cache',tmp_path,downloader=download)
    download_cache_files('owner/cache/versions/2',tmp_path,names=('index.json','manifest.json'),downloader=download)
    assert calls==[('owner/cache/versions/2','index.json'),('owner/cache/versions/2','manifest.json')]
    assert not (tmp_path/'projected.npy').exists()


def test_report_zip_does_not_package_cache_or_base_weights(tmp_path):
    from internvl_lora.workflow import zip_training_results
    from internvl_benchmark.store import atomic_json,digest
    drive=tmp_path/'drive';output=tmp_path/'out';drive.mkdir();output.mkdir()
    best=drive/'best'/'best-001';best.mkdir(parents=True)
    (best/'adapter_model.safetensors').write_bytes(b'adapter')
    atomic_json(best/'complete.json',{'fingerprint':'x','files':{'adapter_model.safetensors':digest(best/'adapter_model.safetensors')}})
    atomic_json(drive/'best'/'best.json',{'path':'best-001','fingerprint':'x'})
    (drive/'projected.npy').write_bytes(b'large cache')
    (output/'model.safetensors').write_bytes(b'base')
    (output/'train.log').write_text('training')
    atomic_json(drive/'training_complete.json',{'fingerprint':'x'})
    config=output/'run.json';atomic_json(config,{'output':str(output),'drive':str(drive),'fingerprint':'x'})
    path=zip_training_results(config)
    import zipfile
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        assert any('adapter_model' in n for n in names)
        assert not any(n.endswith('projected.npy') or n.endswith('/model.safetensors') for n in names)


def test_notebooks_are_reproducible_and_parse():
    import ast,importlib.util
    file=Path('scripts/build_internvl_lora_notebooks.py')
    assert file.exists(), 'LoRA notebook builder missing'
    spec=importlib.util.spec_from_file_location('lora_builder',file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for name,notebook in module.make_notebooks().items():
        assert json.loads((Path('notebooks')/name).read_text(encoding='utf8'))==notebook
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
                assert cell['execution_count'] is None and cell['outputs']==[]


def test_notebook_compute_guard_is_removed_on_error(tmp_path):
    from internvl_lora.workflow import notebook_compute
    with pytest.raises(RuntimeError,match='probe'):
        with notebook_compute(tmp_path,'calibration'):
            assert (tmp_path/'calibration_worker.json').is_file()
            raise RuntimeError('probe')
    assert not (tmp_path/'calibration_worker.json').exists()


@pytest.mark.parametrize('old_backend,new_backend',[('flash_attention_2','flash_attention_2'),
    ('flash_attention_2','sdpa'),('sdpa','flash_attention_2')])
def test_cold_resume_prepares_current_backend(tmp_path,monkeypatch,old_backend,new_backend):
    from internvl_lora.runtime import prepare_run,approved_profile
    from internvl_lora.workflow import _calibrate_training
    from test_lora_runtime import fixture_artifacts
    import internvl_lora.backend as backend
    artifacts=fixture_artifacts(tmp_path);cache=dict(manifest={},path='/cache')
    profile=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend=old_backend)
    prepare_run(tmp_path/'one',tmp_path/'drive',artifacts,cache,profile)
    calls=[]
    def prepare():
        calls.append('prepare_backend')
        return dict(backend=new_backend,environment={'gpu':'current'},verified_forward_backward=True)
    monkeypatch.setattr(backend,'prepare_backend',prepare)
    monkeypatch.setattr(backend,'verify_backend',lambda *a:pytest.fail('Do not blindly import the previous backend'))
    report=_calibrate_training(tmp_path/'two',tmp_path/'drive',artifacts,cache)
    assert calls==['prepare_backend'] and report['backend']==new_backend
    assert report['backend_resolution']['verified_forward_backward']
    selected=approved_profile(report,True)
    assert selected==dict(profile,backend=new_backend)
