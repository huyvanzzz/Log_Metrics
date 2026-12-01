import sys
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('values',[
    {'KAGGLE_API_TOKEN':'token-secret'},
    {'KAGGLE_USERNAME':'owner','KAGGLE_KEY':'key-secret'},
    {'KAGGLE_API_TOKEN':'token-secret','KAGGLE_USERNAME':'owner','KAGGLE_KEY':'key-secret'}])
def test_publish_reads_either_supported_secret_credentials(monkeypatch,values,capsys):
    import internvl_lora.publishing as publishing
    for key in ('KAGGLE_API_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY'):monkeypatch.delenv(key,raising=False)
    calls=[]
    class Secrets:
        def get_secret(self,key):
            calls.append(key)
            if key not in values:raise RuntimeError('secret missing')
            return values[key]
    monkeypatch.setitem(sys.modules,'kaggle_secrets',SimpleNamespace(UserSecretsClient=Secrets))
    def authenticate():
        import os
        assert os.environ.get('KAGGLE_API_TOKEN') or (os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY'))
        return 'client','owner'
    monkeypatch.setattr(publishing,'authenticate_publisher',authenticate)
    monkeypatch.setattr(publishing,'preflight_dataset',lambda api,handle:None)
    assert publishing.preflight_publish('owner/cache')=='client'
    captured=capsys.readouterr()
    assert 'token-secret' not in captured.out+captured.err
    assert 'key-secret' not in captured.out+captured.err
    import os
    for key in values:monkeypatch.delenv(key,raising=False)
