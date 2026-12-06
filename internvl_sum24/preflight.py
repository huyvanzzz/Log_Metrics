"""Bounded eager checks, same-prefix cached replay, and fixed-batch stress."""
import gc


def efficient_kernel_names(events):
    names = sorted({event.key for event in events if 'attention' in event.key.lower() or 'fmha' in event.key.lower()})
    if not any('flash' in name.lower() or 'efficient' in name.lower() for name in names):
        raise RuntimeError(f'No efficient CUDA SDPA kernel proven: {names}')
    return names


def batch_single_parity(batch_logits, singles, probes):
    from internvl_analysis.parity import compare_logits
    observed = batch_logits.detach().float().cpu()
    return {f'batch_single_{index}': compare_logits(observed[slot:slot+1], singles[index].detach().float().cpu())
            for slot, index in enumerate(probes)}


def numerical_preflight(model, tokenizer, rows, cache, selections, batch_size, *,
                        name='top_k', stage='benchmark', progress=lambda detail: None):
    import torch
    from transformers import GenerationConfig
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_benchmark.preflight import eager_oracle
    from internvl_analysis.parity import compare_logits
    from internvl_topk_benchmark.config import GENERATION
    device = model.get_input_embeddings().weight.device
    if device.type != 'cuda': raise RuntimeError('Production preflight requires CUDA')
    if any(p.dtype != torch.float16 for p in model.parameters()): raise ValueError('FP16 model required')
    if len(model.model.layers) != 24 or model.get_input_embeddings().weight.shape[1] != 2048:
        raise ValueError('Unexpected InternVL language architecture')
    if not rows or len(rows) < batch_size: raise ValueError('Preflight needs a full configured batch')
    if stage not in ('probing', 'benchmark') or name not in ('top_k', 'base'): raise ValueError('Unknown preflight stage')
    topk = stage == 'benchmark' and name == 'top_k'
    ordered = sorted(range(len(rows)), key=lambda i: (len(rows[i]['input_ids']), rows[i]['sample_id']))
    probes = list(dict.fromkeys([ordered[0], ordered[-1]]))[:min(2, batch_size)]
    report = dict(checks={}, batch_size=batch_size, stage=stage, config=name, same_prefix=True,
                  eager_prefix_tokens=8, atol=.1, rtol=.01)
    def mark(label, detail): report['checks'][label] = detail; progress(label)
    def row_at(i):
        row = dict(rows[i])
        if topk: row['selection'] = selections[i].tolist()
        return row
    def args(fused):
        return dict(inputs_embeds=fused['inputs_embeds'], attention_mask=fused['attention_mask'],
                    position_ids=fused['prompt_positions'])
    singles = {}
    with torch.inference_mode():
        # Eager attention is deliberately bounded independently of real prompt length.
        ids = torch.tensor(rows[probes[0]]['input_ids'][-8:], device=device)[None]
        native = model._native_forward(input_ids=ids, use_cache=False).logits[:, -1:]
        observed = model(input_ids=ids, use_cache=False).logits
        mark('last_position_head', compare_logits(observed, native))
        with eager_oracle(model): eager = model(input_ids=ids, use_cache=False).logits
        mark('bounded_eager_sdpa', compare_logits(observed, eager))
        del ids, native, observed, eager
        if stage == 'probing':
            # The native attention oracle is restricted to one shortest real prompt;
            # it retains only last-query visual vectors, never batch attention matrices.
            from internvl_analysis.preflight import _native_attention_probe
            oracle_row = rows[ordered[0]]
            mark('collector_native_attention', _native_attention_probe(model, oracle_row, [cache[oracle_row['feature_index']]]))
        for i in probes:
            row = row_at(i)
            fused = fuse_and_compact(model, [row], [cache[row['feature_index']]], topk=topk)
            if i == probes[0]:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                    output = model(**args(fused), use_cache=True)
                    torch.cuda.synchronize(device)
                mark('prefill_efficient_kernels', efficient_kernel_names(profile.key_averages()))
                del profile
            else:
                output = model(**args(fused), use_cache=True)
            expected = len(row['input_ids'])-len(row['image_positions'])+len(row['selection']) if topk else len(row['input_ids'])
            if int(fused['attention_mask'].sum()) != expected or output.past_key_values[0][0].shape[-2] != expected:
                raise ValueError('Physical prompt/KV geometry differs')
            visual = set(row['image_positions'])
            keep = {row['image_positions'][v] for v in row['selection']} if topk else visual
            positions = [j for j in range(len(row['input_ids'])) if j not in visual or j in keep]
            if fused['prompt_positions'][0].tolist() != positions: raise ValueError('Original RoPE positions differ')
            singles[i] = output.logits.detach().float().cpu()
            embeds, mask, positions = fused['inputs_embeds'], fused['attention_mask'], fused['prompt_positions']
            past, logits = output.past_key_values, output.logits
            del output
            for step in range(4):
                token = logits[:, -1].argmax(-1, keepdim=True)
                mask = torch.cat([mask, torch.ones_like(token)], dim=1)
                position = torch.full_like(token, len(row['input_ids'])+step)
                if i == probes[0] and step == 0:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                        decoded = model(input_ids=token, attention_mask=mask, position_ids=position, past_key_values=past, use_cache=True)
                        torch.cuda.synchronize(device)
                    mark('decode_efficient_kernels', efficient_kernel_names(profile.key_averages()))
                    del profile
                else:
                    decoded = model(input_ids=token, attention_mask=mask, position_ids=position, past_key_values=past, use_cache=True)
                embeds = torch.cat([embeds, model.get_input_embeddings()(token)], dim=1)
                positions = torch.cat([positions, position], dim=1)
                full = model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions, use_cache=False)
                mark(f'cached_{i}_{step}', compare_logits(decoded.logits, full.logits))
                past, logits = decoded.past_key_values, decoded.logits
                del decoded, full
            del fused, past, logits, embeds, mask, positions
        selected = [row_at(i) for i in probes]
        fused = fuse_and_compact(model, selected, [cache[r['feature_index']] for r in selected], topk=topk)
        observed = model(**args(fused), use_cache=False).logits
        for label, detail in batch_single_parity(observed, singles, probes).items(): mark(label, detail)
        del observed, singles, fused, selected
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        stress = [row_at(i) for i in reversed(ordered[-batch_size:])]
        features = [cache[r['feature_index']] for r in stress]
        if stage == 'probing':
            from internvl_analysis.collector import collect_prompt_attention, collect_replay_attention, prepare_replay_batch, score_fixed_answer
            from internvl_analysis.preflight import _generate
            fused = fuse_and_compact(model, stress, features, topk=False)
            width = fused['input_ids'].shape[1]
            fused['image_positions'] = [[width-len(row['input_ids'])+p for p in row['image_positions']] for row in stress]
            collect_prompt_attention(model, fused, layer_ids=list(range(24))); del fused
            generated = _generate(model, stress, features, force64=True)
            if any(len(ids) != 64 for ids in generated): raise ValueError('Probing stress did not execute 64 steps')
            replay = prepare_replay_batch(model, stress, features, generated, special_ids=())
            collect_replay_attention(model, replay, replay['content_query_positions'], prompt_mask=replay['prompt_mask'], layer_ids=list(range(24)))
            score_fixed_answer(model, replay)
            for i, positions in enumerate(replay['image_positions']): replay['inputs_embeds'][i, positions] = 0
            score_fixed_answer(model, replay)
            del replay, generated
            steps = 64
        else:
            fused = fuse_and_compact(model, stress, features, topk=topk)
            policy = GenerationConfig(**dict(GENERATION, min_new_tokens=512))
            output = model.generate(**fused, generation_config=policy)
            if output.shape[1]-fused['input_ids'].shape[1] != 512: raise ValueError('Stress did not execute 512 steps')
            del output, fused
            steps = 512
        report.update(stress_steps=steps, stress_batch=len(stress), peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)),
                      device=str(device), gpu=torch.cuda.get_device_name(device))
        del stress, features
    gc.collect(); torch.cuda.empty_cache()
    return report
