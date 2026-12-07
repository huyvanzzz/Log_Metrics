"""Direct attention from every valid nonvisual prompt query, summed over layers.

Queries before an image contribute zero to that image by the causal mask, but
remain in the per-sample query denominator. No generated or reference IDs enter
this forward; visual columns are never renormalized separately.
"""
import numpy as np
import torch


@torch.inference_mode()
def collect_prompt_mean_sum24(model, rows, projected, *, query_chunk_size=8):
    """Return ``scores`` FP32 NumPy [B,V] and integer ``query_counts``.

    Production V is 1536. Smaller geometry is accepted for offline fixtures;
    the run preparation/worker validates production geometry independently.
    """
    if isinstance(query_chunk_size, bool) or not isinstance(query_chunk_size, int) or query_chunk_size < 1:
        raise ValueError('query_chunk_size must be a positive integer')
    if len(model.model.layers) != 24:
        raise ValueError('prompt mean sum24 requires exactly 24 decoder layers')
    if not rows:
        raise ValueError('empty prompt batch')
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_analysis.collector import collect_replay_attention
    batch = fuse_and_compact(model, rows, projected, topk=False)
    mask = batch['attention_mask'].bool()
    width = mask.shape[1]
    queries, images = [], []
    for index, row in enumerate(rows):
        offset = width - len(row['input_ids'])
        image = [offset + int(position) for position in row['image_positions']]
        valid = mask[index].clone()
        valid[image] = False
        query = valid.nonzero(as_tuple=False).flatten().tolist()
        if not query:
            raise ValueError('prompt requires at least one nonvisual query')
        images.append(image)
        queries.append(query)
    result = collect_replay_attention(
        model, batch, queries, images, layer_ids=tuple(range(24)),
        query_chunk_size=query_chunk_size,
    )
    if result['layer_ids'] != list(range(24)):
        raise ValueError('collector returned unexpected layer axis')
    # Mean queries/heads is already done per sample inside the selected-row
    # observer. Only the layer axis is reduced here, with a FP64 accumulator.
    scores = result['visual'].double().sum(1).float().cpu().numpy()
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores.sum(-1, dtype=np.float64) > 24.0001).any():
        raise ValueError('invalid mean-query sum24 attention')
    return dict(scores=scores, query_counts=[len(query) for query in queries])


@torch.inference_mode()
def native_mean_oracle(model, row, projected, *, query_chunk_size=8):
    """Bounded single-prompt eager gate using the exact same pass's Q/K.

    Native attention matrices are reduced and released inside each attention
    call; only one reduced CPU visual vector per layer survives. No LM head,
    generation, or model copy is used. All forward methods restore on failure.
    """
    import inspect
    if len(model.model.layers) != 24:
        raise ValueError('native prompt mean probe requires 24 layers')
    image = [int(position) for position in row['image_positions']]
    image_set = set(image)
    queries = [i for i in range(len(row['input_ids'])) if i not in image_set]
    if not queries:
        raise ValueError('prompt requires at least one nonvisual query')
    expected = {}
    originals = []
    try:
        for index, layer in enumerate(model.model.layers):
            attention = layer.attention
            if not hasattr(attention, '_native_forward'):
                raise ValueError('native attention forward is unavailable for oracle')
            saved = attention.forward
            originals.append((attention, saved))
            def eager(*args, _attention=attention, _index=index, **kwargs):
                kwargs['output_attentions'] = True
                output, weights, cache = _attention._native_forward(*args, **kwargs)
                # Reduce heads before selecting queries, avoiding a second full
                # [H,T,T] tensor and discarding each layer's native matrix here.
                reduced = weights[0].float().mean(0)
                expected[_index] = reduced[queries][:, image].mean(0).cpu()
                return output, None, cache
            eager.__signature__ = inspect.signature(saved)
            attention.forward = eager
        actual = collect_prompt_mean_sum24(model, [row], projected, query_chunk_size=query_chunk_size)
        if len(expected) != 24:
            raise RuntimeError('native oracle did not observe all 24 layers')
        reference = torch.stack([expected[i] for i in range(24)]).double().sum(0).float()
        observed = torch.from_numpy(actual['scores'][0])
        torch.testing.assert_close(observed, reference, atol=24e-3, rtol=1e-2)
        error = (observed - reference).abs()
        return dict(native_mean_attention=True, query_count=len(queries),
                    max_absolute_error=float(error.max()),
                    mean_absolute_error=float(error.mean()), atol=24e-3, rtol=1e-2)
    finally:
        for attention, saved in originals:
            attention.forward = saved
