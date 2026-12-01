import random
from pathlib import Path

import numpy as np
import pytest
import torch


class Adapter(torch.nn.Linear):
    def save_pretrained(self, path, **kwargs):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / 'adapter.pt')


def test_checkpoint_restores_optimizer_cursor_and_rng(tmp_path):
    from internvl_lora.checkpoint import save_checkpoint, restore_checkpoint
    model = Adapter(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: .9 ** n)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step(); scheduler.step(); optimizer.zero_grad()
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    path = save_checkpoint(model, optimizer, scheduler, tmp_path/'local', tmp_path/'drive',
        state=dict(epoch=0, cursor=4, step=1), fingerprint='fixed')
    expected_random = (random.random(), np.random.rand(), torch.rand(2))
    with torch.no_grad():
        model.weight.zero_()
    state = restore_checkpoint(path, model, optimizer, scheduler, fingerprint='fixed',
        adapter_loader=lambda m, p: m.load_state_dict(torch.load(p/'adapter.pt', weights_only=True)))
    assert state == dict(epoch=0, cursor=4, step=1)
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v, expected[k])
    assert random.random() == expected_random[0]
    assert np.random.rand() == expected_random[1]
    torch.testing.assert_close(torch.rand(2), expected_random[2])
    assert optimizer.param_groups[0]['lr'] == pytest.approx(.018)


def test_missing_marker_and_corruption_never_resume(tmp_path):
    from internvl_lora.checkpoint import save_checkpoint, latest_checkpoint, verify_checkpoint
    model = Adapter(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
    path = save_checkpoint(model, opt, sched, tmp_path/'local', tmp_path/'drive',
                           state=dict(epoch=0,cursor=4,step=1), fingerprint='x')
    broken = tmp_path/'drive'/'checkpoint-999999999999'
    broken.mkdir(); (broken/'state.pt').write_bytes(b'incomplete')
    assert latest_checkpoint(tmp_path/'drive', fingerprint='x') == path
    with pytest.raises(ValueError, match='identity'):
        verify_checkpoint(path, fingerprint='other')
    (path/'state.pt').write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        verify_checkpoint(path, fingerprint='x')


def test_keep_two_complete_and_ignore_partial(tmp_path):
    from internvl_lora.checkpoint import save_checkpoint
    m = Adapter(1,1); o = torch.optim.SGD(m.parameters(), lr=.1)
    s = torch.optim.lr_scheduler.LambdaLR(o, lambda _:1)
    for step in range(3):
        save_checkpoint(m,o,s,tmp_path/'local',tmp_path/'drive',
                        state=dict(step=step,epoch=0,cursor=step),fingerprint='x')
    assert len(list((tmp_path/'drive').glob('*/complete.json'))) == 2


def test_malformed_newest_marker_falls_back_to_verified_previous(tmp_path):
    from internvl_lora.checkpoint import save_checkpoint,latest_checkpoint
    m=Adapter(1,1);o=torch.optim.SGD(m.parameters(),lr=.1);s=torch.optim.lr_scheduler.LambdaLR(o,lambda _:1)
    good=save_checkpoint(m,o,s,tmp_path/'local',tmp_path/'drive',state=dict(step=1),fingerprint='x')
    broken=tmp_path/'drive'/'checkpoint-999999999999';broken.mkdir()
    (broken/'complete.json').write_text('{')
    assert latest_checkpoint(tmp_path/'drive',fingerprint='x')==good
