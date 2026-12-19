"""Environment equivalence on a tiny random checkpoint (CPU): run once per environment, then compare the .npz files.

  python scripts/equivalence.py make  <ckpt_dir> <meta_dir>        # build the tiny checkpoint (any environment)
  python scripts/equivalence.py run   <ckpt_dir> <out.npz>         # logits + greedy tokens, original eager vs SDPA, + attention export
  python scripts/equivalence.py compare a.npz b.npz                # tokens must match exactly, floats within tolerance
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make(ckpt, meta):
    from drivelmm_o1 import sources
    from drivelmm_o1.remote.modeling_internvl_chat import InternVLChatModel
    from tests.conftest import tiny_config
    torch.manual_seed(0)
    model = InternVLChatModel(tiny_config(), use_flash_attn=False)
    for name, parameter in model.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=0.05)
    model.save_pretrained(ckpt, max_shard_size='1MB')
    for name in sources.META_FILES:
        if name not in ('config.json', 'model.safetensors.index.json'):
            shutil.copy(Path(meta) / name, Path(ckpt) / name)


def inputs():
    g = torch.Generator().manual_seed(7)
    body = torch.randint(3, 5000, (1, 30), generator=g)
    ids = torch.cat([torch.tensor([[1, 92543, 9081, 364, 92544]]), torch.full((1, 24), 92546), torch.tensor([[92545, 364]]), body,
                     torch.tensor([[92542, 364, 92543, 525, 11353, 364]])], dim=1)
    feats = torch.randn(6, 4, 64, generator=g)
    return ids, feats


@torch.no_grad()
def run(ckpt, out):
    import transformers
    from drivelmm_o1.attention import Capture, install
    from drivelmm_o1.model import load_model
    ids, feats = inputs()
    result = dict(transformers=np.array(transformers.__version__), python=np.array(sys.version.split()[0]))
    for label, patched in (('eager', False), ('sdpa', True)):
        capture = Capture(3, 24)
        model = load_model(ckpt, device='cpu', dtype=torch.float32, capture=capture if patched else None, merge=False)  # this script compares libraries, not the merge
        if not patched:  # undo the SDPA patch: the checkpoint's original eager attention
            for layer in model.language_model.base_model.model.model.layers:
                layer.attention.__dict__.pop('forward', None)
        model.img_context_token_id = 92546
        embeds = model.language_model.get_input_embeddings()(ids)
        embeds[ids == 92546] = feats.reshape(-1, 64)
        mask = torch.ones_like(ids)
        with torch.no_grad():
            if patched:
                capture.arm([int(torch.nonzero(ids[0] == 92545)[0]) + 1], [torch.nonzero(ids[0] == 92546)[:, 0]])
            result[f'{label}_logits'] = model.language_model(inputs_embeds=embeds, attention_mask=mask, use_cache=False).logits.numpy()
            if patched:
                last, mean = capture.disarm()
                result['attn_last'], result['attn_mean'] = last.numpy(), mean.numpy()
            tokens = model.generate(pixel_values=torch.zeros(1), visual_features=feats, input_ids=ids, attention_mask=mask,
                                    do_sample=False, num_beams=1, max_new_tokens=12, min_new_tokens=12, eos_token_id=92542, pad_token_id=2)
        # transformers 4.37.2 puts a BOS in front of generations that start from inputs_embeds; 4.46.3 does not
        result[f'{label}_tokens'] = tokens.numpy()[:, -12:]
    np.savez(out, **result)
    print('saved', out, 'transformers', transformers.__version__)


def compare(a, b):
    a, b = np.load(a), np.load(b)
    print('A:', a['transformers'], a['python'], '| B:', b['transformers'], b['python'])
    ok = True
    for key in a.files:
        if key in ('transformers', 'python'):
            continue
        if key.endswith('tokens'):
            same = np.array_equal(a[key], b[key])
            print(f'{key:14s} identical={same}')
        else:
            error = float(np.abs(a[key] - b[key]).max())
            same = error < 1e-4
            print(f'{key:14s} max|diff|={error:.2e}')
        ok &= bool(same)
    for env in (a, b):
        print('eager==sdpa tokens:', np.array_equal(env['eager_tokens'], env['sdpa_tokens']),
              'logits max diff %.2e' % np.abs(env['eager_logits'] - env['sdpa_logits']).max())
        ok &= np.array_equal(env['eager_tokens'], env['sdpa_tokens'])
    print('EQUIVALENT' if ok else 'DIFFERENT')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    {'make': make, 'run': run, 'compare': compare}[sys.argv[1]](*sys.argv[2:])
