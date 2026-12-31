"""Small raw-image end-to-end latency sample using unchanged Layer-17 ranking.

This is separate from the full cache-assisted official benchmark. It includes
the upstream VLM encoder/connector and full-prompt ranking replay, rather than
adding unrelated cached timings into an alleged end-to-end measurement.
"""
from pathlib import Path
import time
import numpy as np
import torch

from internvl_benchmark.store import atomic_json, read_json, read_jsonl


@torch.inference_mode()
def profile_online(work, cache, trained, output, variants, target=64, count=8, image_input='', seed=42):
    from PIL import Image
    from transformers import AutoTokenizer
    from internvl_analysis.checkpoint import load_merged
    from internvl_analysis.collector import collect_prompt_attention
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_benchmark.cache import CAMERAS, _native_extractor
    from .images import resolve_images
    from internvl_router.pooled import pool_frame
    from internvl_router_reg.policy import choose, cost_matrix, K_ARRAY
    from internvl_router_reg.losses import predict_numpy
    from internvl_sum24.benchmark import generate_batch
    from .config import config_for
    from .data import Inputs
    from .features import FrozenEfficientNet, pool_features
    from .training import load_best, load_calibration
    if type(count) is not int or count < 1:
        raise ValueError('Online profile sample count must be positive')
    work, cache, trained, output = map(Path, (work, cache, trained, output))
    rows = read_jsonl(work/'inputs.jsonl')
    indices = np.sort(np.random.default_rng(seed).choice(len(rows), min(count, len(rows)), replace=False))
    selected = [rows[int(i)] for i in indices]
    paths = resolve_images([r['camera_paths'] for r in selected], image_input,
                           output.parent/'independent_images', download_workers=2)
    model_dir = read_json(work/'execution.json')['model_dir']
    llm = load_merged(model_dir, 'cuda:0').eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    native = _native_extractor(model_dir, paths)
    upstream = []
    for cell in native.__closure__ or ():
        if isinstance(cell.cell_contents, torch.nn.Module):
            cell.cell_contents.eval().requires_grad_(False)
            upstream.append(cell.cell_contents)
    text = Inputs(cache/'official', 'E0', 'cuda:0')
    native([selected[0]['camera_paths'][c] for c in CAMERAS])  # parity and warmup outside timing
    from internvl_benchmark.cache import CacheReader
    reference = CacheReader(read_json(work/'execution.json')['cache'])
    results = []
    for name in variants:
        config = config_for(name)
        torch.cuda.empty_cache()
        efficient = FrozenEfficientNet().cuda() if config.visual_encoder == 'efficientnet_b0' else None
        router = load_best(trained, name, 'cuda:0')
        _, point = load_calibration(trained, name, target)

        def run(index, check=False):
            row = rows[int(index)]
            camera_paths = [row['camera_paths'][c] for c in CAMERAS]
            times = {}
            torch.cuda.synchronize()
            began = last = time.perf_counter()

            def mark(key):
                nonlocal last
                torch.cuda.synchronize()
                now = time.perf_counter()
                times[key] = (now-last)*1000
                last = now

            projected = native(camera_paths).reshape(6, 256, 2048)
            mark('vlm_visual_ms')
            if check:
                np.testing.assert_allclose(projected, reference[row['feature_index']], atol=.005, rtol=.005)
            visual = None
            if config.visual_encoder == 'efficientnet_b0':
                pixels = []
                for path in camera_paths:
                    with Image.open(paths[path]) as image:
                        pixels.append(efficient.transform(image.convert('RGB')))
                global_, spatial = pool_features(efficient(torch.stack(pixels).cuda()))
                visual = (global_ if config.visual_pooling == 'global' else spatial).half()[None]
            elif config.visual_encoder == 'vlm':
                visual = torch.from_numpy(pool_frame(projected, 4)[None]).cuda()
            mark('router_visual_preparation_ms')
            _, q, mask = text.batch(np.array([index]))
            z = router(visual, q, mask)
            pred = predict_numpy(z.float().cpu().numpy())
            cls = choose(pred, cost_matrix(np.array([row['prompt_length']])), point['lam'])
            k = int(K_ARRAY[cls[0]])
            mark('router_and_allocation_ms')
            fused = fuse_and_compact(llm, [row], [projected], topk=False)
            width = fused['input_ids'].shape[1]
            fused['image_positions'] = [(np.asarray(row['image_positions'])+width-len(row['input_ids'])).tolist()]
            attention = collect_prompt_attention(llm, fused, layer_ids=[17])[0, 0].numpy()
            ranking = np.argsort(-attention, kind='stable')
            batch = [dict(row, selection=np.sort(ranking[:k]).tolist())]
            mark('layer17_ranking_ms')
            answer = generate_batch(llm, tokenizer, batch, [projected], name='top_k')[0]
            mark('generation_ms')
            times.update(end_to_end_ms=(time.perf_counter()-began)*1000, k=k,
                         generated_tokens=answer['generated_length'], eval_id=row['eval_id'])
            return times

        run(int(indices[0]), check=True)
        torch.cuda.reset_peak_memory_stats()
        trials = [run(int(i)) for i in indices]
        result = dict(variant=name, samples=trials,
                      mean_ms={k: float(np.mean([r[k] for r in trials])) for k in trials[0] if k.endswith('_ms')},
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      frozen_llm_parameters=sum(p.numel() for p in llm.parameters()),
                      frozen_vlm_visual_parameters=sum(p.numel() for m in upstream for p in m.parameters()),
                      additional_frozen_efficientnet=4007548 if config.visual_encoder == 'efficientnet_b0' else 0)
        atomic_json(output/name/'online_profile.json', result)
        results.append(result)
        del router, efficient
    atomic_json(output/'online_profile.json', dict(seed=seed, sample_indices=indices.tolist(), results=results,
                scope='batch=1 raw-image IO + native VLM vision/connector + optional EfficientNet + router/allocation + full Layer-17 ranking replay + pruned generation; excludes model loading/downloads/tokenization/warmup'))
    return results
