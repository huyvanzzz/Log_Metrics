"""Part B driver: generate the answer and export per-layer attention in the same prefill pass, resumable.

Two visual sources feed the same `generate`: `ImageSource` (6 x 448 tiles through the model's own ViT, like MVPruner) and
`CacheSource` (fp16 Part A features through `visual_features`, ViT not needed)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import attention
from .attention import Capture
from .data import ImageResolver
from .files import read_json, write_json
from .images import load_pixel_values
from .monitor import measured
from .prompt import IMG_CONTEXT, NUM_IMAGE_TOKENS, TOKENS_PER_VIEW, NUM_VIEWS, build_query, build_question, spans

EOS_TEXT = '<|im_end|>'
LAYERS = 32


def ids_digest(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


class ImageSource:
    """Pixel path: decode + resize six jpgs per sample (MVPruner preprocessing) in a background thread."""
    mode = 'image'

    def __init__(self, image_root, samples, device, dtype=torch.bfloat16, workers=1, size=448):
        resolver = ImageResolver(image_root)
        self.paths, problems = resolver.check(samples)
        if problems:
            raise FileNotFoundError(f'{len(problems)} images missing, e.g. {problems[:3]}')
        self.device, self.dtype, self.size = device, dtype, size
        self.pool = ThreadPoolExecutor(workers)

    def prefetch(self, entries):
        return [self.pool.submit(load_pixel_values, [self.paths[p] for p in e['sample']['images']], self.size) for e in entries]

    def visual(self, entries, prefetched=None):
        futures = prefetched or self.prefetch(entries)
        pixels = torch.cat([f.result() for f in futures], dim=0).to(device=self.device, dtype=self.dtype)
        return dict(pixel_values=pixels)


class CacheSource:
    """Feature path: [6,256,4096] fp16 rows of the Part A cache; pixel_values is a placeholder the original generate() only tests for None."""
    mode = 'cache'

    def __init__(self, store, device, dtype=torch.bfloat16, tokens_per_view=TOKENS_PER_VIEW):
        self.store, self.device, self.dtype, self.tokens_per_view = store, device, dtype, tokens_per_view

    def prefetch(self, entries):
        return None

    def visual(self, entries, prefetched=None):
        rows = [torch.from_numpy(np.array(self.store.get(e['sample']['frame']))) for e in entries]
        features = torch.stack(rows).to(device=self.device, dtype=self.dtype).reshape(-1, self.tokens_per_view, rows[0].shape[-1])
        return dict(pixel_values=torch.zeros(1, device=self.device), visual_features=features)


class Engine:
    def __init__(self, model, tokenizer, capture=None, device='cuda:0', max_new_tokens=2000, min_new_tokens=1):
        self.model, self.tokenizer, self.device, self.capture = model, tokenizer, device, capture
        self.max_new_tokens, self.min_new_tokens = max_new_tokens, min_new_tokens
        self.eos_id = tokenizer.convert_tokens_to_ids(EOS_TEXT)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_id
        model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
        self.views, self.tokens_per_view = NUM_VIEWS, int(model.num_image_token)
        self.image_tokens = self.views * self.tokens_per_view
        self.layers = int(model.language_model.config.num_hidden_layers)

    def encode(self, sample):
        """Tokenise exactly like `model.chat` (one sample, no padding) and locate the image / question spans."""
        query, _ = build_query(build_question(sample), num_patches=self.views, num_image_token=self.tokens_per_view)
        ids = self.tokenizer(query)['input_ids']
        return dict(sample=sample, ids=ids, span=spans(ids, expected_image_tokens=self.image_tokens))

    def encode_all(self, samples):
        return [self.encode(s) for s in samples]

    @torch.no_grad()
    def generate(self, entries, visual, max_new_tokens=None, min_new_tokens=None, want_attention=True):
        """Left-padded batch generation. Returns one dict per entry: answer, new_tokens, eos, (attn_last, attn_mean)."""
        batch = len(entries)
        longest = max(len(e['ids']) for e in entries)
        input_ids = torch.full((batch, longest), self.pad_id, dtype=torch.long)
        mask = torch.zeros((batch, longest), dtype=torch.long)
        starts, image_index = [], []
        for b, entry in enumerate(entries):
            n, pad = len(entry['ids']), longest - len(entry['ids'])
            input_ids[b, pad:] = torch.tensor(entry['ids'])
            mask[b, pad:] = 1
            starts.append(pad + entry['span']['text_start'])
            image_index.append(torch.arange(entry['span']['image_start'], entry['span']['image_end']) + pad)
        use_capture = want_attention and self.capture is not None
        if use_capture:
            self.capture.arm(starts, image_index)
        attention.set_unpadded(self.model.language_model, all(len(e['ids']) == longest for e in entries))
        try:
            out = self.model.generate(input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device), **visual,
                                      do_sample=False, num_beams=1,
                                      max_new_tokens=max_new_tokens or self.max_new_tokens,
                                      min_new_tokens=self.min_new_tokens if min_new_tokens is None else min_new_tokens,
                                      eos_token_id=self.eos_id, pad_token_id=self.pad_id)
        except BaseException:
            if use_capture:
                self.capture.armed = False
            raise
        finally:
            attention.set_unpadded(self.model.language_model, False)
        last, mean = self.capture.disarm() if use_capture else (None, None)
        results = []
        for b in range(batch):
            tokens = out[b].tolist()
            stop = tokens.index(self.eos_id) + 1 if self.eos_id in tokens else len(tokens)
            text = self.tokenizer.decode(tokens[:stop], skip_special_tokens=True).split(EOS_TEXT)[0].strip()
            result = dict(answer=text, new_tokens=stop, eos=self.eos_id in tokens, prompt_tokens=len(entries[b]['ids']))
            if use_capture:
                result.update(attn_last=last[b].numpy(), attn_mean=mean[b].numpy())
            results.append(result)
        return results


class RunStore:
    """Output folder: run.json (identity), predictions.jsonl (done rows), attn_last.npy / attn_mean.npy [rows, 32, 1536]."""

    def __init__(self, directory, ids, identity, layers=LAYERS, image_tokens=NUM_IMAGE_TOKENS):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ids = list(ids)
        self.identity = dict(identity, ids_sha256=ids_digest(self.ids), rows=len(self.ids))
        meta = self.dir / 'run.json'
        if meta.exists():
            old = read_json(meta)
            if old != self.identity:
                raise ValueError(f'{meta} belongs to a different run: {old} != {self.identity}')
        else:
            write_json(meta, self.identity)
        shape = (len(self.ids), layers, image_tokens)
        self.attn = {}
        for name in ('attn_last', 'attn_mean'):
            path = self.dir / f'{name}.npy'
            self.attn[name] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+', dtype=np.float32, shape=shape)
        self.predictions = self.dir / 'predictions.jsonl'
        self.row_of = {i: r for r, i in enumerate(self.ids)}
        self.done = {}
        if self.predictions.exists():
            for line in self.predictions.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    record = json.loads(line)
                    if self.ids[record['row']] != record['id']:
                        raise ValueError('predictions.jsonl does not match run.json')
                    self.done[record['id']] = record

    def put(self, sample_id, result, extra):
        row = self.row_of[sample_id]
        if 'attn_last' in result:
            self.attn['attn_last'][row] = result['attn_last']
            self.attn['attn_mean'][row] = result['attn_mean']
            for array in self.attn.values():
                array.flush()
        record = dict(row=row, id=sample_id, answer=result['answer'], new_tokens=result['new_tokens'], eos=result['eos'],
                      prompt_tokens=result['prompt_tokens'], **extra)
        with open(self.predictions, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        self.done[sample_id] = record

    def answers(self):
        return {i: r['answer'] for i, r in self.done.items()}


def run(engine, source, samples, out_dir, batch_size, monitor, env=None, log=print, max_batches=None):
    """Generate for every sample not yet in `out_dir`. Batch 1 keeps file order; larger batches go longest-prompt first."""
    identity = dict(mode=source.mode, layers=engine.layers, image_tokens=engine.image_tokens, max_new_tokens=engine.max_new_tokens, min_new_tokens=engine.min_new_tokens,
                    greedy=True, template='internvl2_5', merge='LoRA merged once after load: fp32 per module -> weight dtype',
                    kernels='SDPA is_causal when the batch has no padding; lm_head on the last position only', attention='per-layer, mean over heads, image keys; last + mean-after-</img>')
    store = RunStore(out_dir, [s['id'] for s in samples], identity, engine.layers, engine.image_tokens)
    pending = [e for e in engine.encode_all([s for s in samples if s['id'] not in store.done])]
    if batch_size > 1:
        pending.sort(key=lambda e: -len(e['ids']))
    log(f'{len(store.done)}/{len(samples)} done; generating {len(pending)} ({source.mode} mode, batch {batch_size})')
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    if max_batches:
        batches = batches[:max_batches]
    began, tokens = time.time(), 0
    with measured(monitor, out_dir, f'generate_{source.mode}_b{batch_size}', env):
        ahead = source.prefetch(batches[0]) if batches else None
        for index, entries in enumerate(batches):
            visual_now = ahead
            ahead = source.prefetch(batches[index + 1]) if index + 1 < len(batches) else None
            visual = source.visual(entries, visual_now)
            tick = time.time()
            results = engine.generate(entries, visual)
            seconds = time.time() - tick
            for entry, result in zip(entries, results):
                store.put(entry['sample']['id'], result, dict(batch=len(entries), batch_seconds=round(seconds, 3)))
                tokens += result['new_tokens']
            done = index + 1
            if done % 10 == 0 or done == len(batches):
                elapsed = time.time() - began
                log(f'{done}/{len(batches)} batches, {tokens / elapsed:.1f} new tokens/s, {elapsed / done:.1f}s/batch')
    return store
