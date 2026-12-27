"""Offline tests for the Prune2Drive RTX 4090 payloads and Hub staging."""
import sys
from unittest.mock import Mock

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from requests import HTTPError, Response

from . import PRUNE2DRIVE_JOBS, build, hub


def http_error(status, **headers):
    response = Response()
    response.status_code = status
    response.headers.update(headers)
    return HTTPError(str(status), response=response)


@pytest.mark.parametrize('wrapped', [False, True])
def test_rate_limit_during_image_download(tmp_path, monkeypatch, wrapped):
    names = [f'data/test/images/fr1/{i}.jpg' for i in range(4)]
    transfers = []
    sleeps = []

    def download(repo, name, *, repo_type, revision, local_dir):
        assert (repo, repo_type, revision) == (hub.DATASET, 'dataset', hub.REVISION)
        dest = local_dir / name
        if dest.is_file():
            return dest
        transfers.append(name)
        if name == names[1] and transfers.count(name) == 1:
            error = http_error(429, **{'Retry-After': '65', 'RateLimit': 'resolvers;r=0;t=89'})
            if wrapped:
                raise LocalEntryNotFoundError('metadata unavailable') from error
            raise error
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'image')
        return dest

    def pause(delay):
        assert not set(names[2:]).intersection(transfers)
        sleeps.append(delay)

    monkeypatch.setattr(hub, 'hf_hub_download', download)
    monkeypatch.setattr(hub.time, 'sleep', pause)
    hub.stage_dataset(tmp_path, names + names)
    assert len(sleeps) == 1 and sleeps[0] >= 90
    assert sorted(transfers) == sorted(names + [names[1]])
    assert all((tmp_path / name).read_bytes() == b'image' for name in names)


def test_backoff_stops_and_preserves_non_limit_errors(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(hub.time, 'sleep', sleep)
    denied = Mock(side_effect=http_error(403))
    with pytest.raises(HTTPError, match='403'):
        hub.retry_hub(denied, 'private')
    sleep.assert_not_called()
    throttled = Mock(side_effect=[http_error(429) for _ in range(9)])
    with pytest.raises(RuntimeError, match='429'):
        hub.retry_hub(throttled, 'checkpoint')
    assert throttled.call_count == 9
    assert sleep.call_count == 8


def test_local_dataset_is_read_only(tmp_path, monkeypatch):
    name = 'data/train/train.json'
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_text('[]')
    download = Mock()
    monkeypatch.setattr(hub, 'hf_hub_download', download)
    hub.stage_dataset(tmp_path, [name], local_only=True)
    with pytest.raises(FileNotFoundError):
        hub.stage_dataset(tmp_path, ['data/test/test.json'], local_only=True)
    with pytest.raises(ValueError):
        hub.stage_dataset(tmp_path, ['data/../../other'])
    download.assert_not_called()
    assert path.read_text() == '[]'


def test_setup_for_all_three_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['build', '--prune2drive', str(tmp_path)])
    build.main()
    assert len(list(tmp_path.glob('*.sh'))) == 3
    for variant, (tuned, _) in PRUNE2DRIVE_JOBS.items():
        shell = (tmp_path / f'maplm-prune2drive-{variant}-4090.sh').read_text(encoding='utf-8')
        assert ('colorama==0.4.6' in shell) == tuned
        assert ('nni==3.0' in shell) == tuned
        if tuned:
            assert shell.index('check_tpe_setup()') < shell.index(f'--variant {variant}')
        assert f'maplm-p2d-{variant}.????????' in shell


def test_kaggle_download_retries_and_keeps_completed_files(tmp_path, monkeypatch):
    from . import kaggle_data
    response = Mock()
    response.headers = {'Content-Type': 'image/jpeg'}
    response.iter_content.return_value = iter([b'image'])
    response.raise_for_status.return_value = None
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    error = http_error(429, **{'Retry-After': '120'})
    get = Mock(side_effect=[error, response])
    monkeypatch.setattr(kaggle_data.requests, 'get', get)
    monkeypatch.setattr(kaggle_data.time, 'sleep', Mock())
    name = 'data/test/images/f/a.jpg'
    kaggle_data.stage_dataset(tmp_path, [name])
    assert (tmp_path / name).read_bytes() == b'image'
    kaggle_data.stage_dataset(tmp_path, [name])
    assert get.call_count == 2
    assert get.call_args.kwargs['params']['datasetVersionNumber'] == 1
    assert kaggle_data.time.sleep.call_args.args[0] >= 120
    assert not list(tmp_path.rglob('*.partial'))
