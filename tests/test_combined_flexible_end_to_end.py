"""Flexible combined CPU smoke with native attention/generation and fixture metrics.

The synthetic model has production layer/token geometry but width 16. Its two-token
generation budget is deliberately a test fixture; production remains 512 tokens.
"""
import json
import zipfile
import numpy as np
import pytest
import torch


def test_flexible_native_export_interrupt_resume_generation_metrics_zip(tmp_path,monkeypatch):
    from test_smolvlm_model import tiny_components
    from transformers import Idefics3ForConditionalGeneration
    from smolvlm_inference.model import CachedSmolVLM,CAMERA_ORDER
    from smolvlm_inference.cache import record_key
    from smolvlm_predictor_io.projected import ProjectedCache,FORMAT
    from smolvlm_attention.sample_store import atomic_json,digest,fingerprint
    from smolvlm_combined_topk.inputs import prepare_inputs,make_batch_builder
    from smolvlm_combined_topk.projected import ProjectedSmolVLM
    from smolvlm_combined_topk.config import validate_settings, run_configs
    from smolvlm_combined_topk.attention_worker import process_pending
    from smolvlm_attention.combined_collector import collect_combined_visual_attention
    from smolvlm_combined_topk.store import write_run,read_run,ShardStore,finalize_export,open_attention,prepare_selections
    from smolvlm_combined_topk.benchmark import prepare_benchmark,score_results,bundle_results
    from smolvlm_topk_benchmark.state import read_run as read_benchmark,load_selection,save_batch
    from smolvlm_topk_benchmark.generation import SharedCausalLM,fuse_batch,compact_prompt,generate_compacted,greedy_config
    previous_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        tiny,processor=tiny_components();config=tiny.config
        config.vision_config.image_size=64
        config.text_config.num_hidden_layers=30
        config.text_config.max_position_embeddings=2048
        native=Idefics3ForConditionalGeneration._from_config(config,
            attn_implementation={'vision_config':'eager','text_config':'sdpa'})
        native.generation_config=tiny.generation_config
        model=CachedSmolVLM(native,processor)
        settings=validate_settings(dict(top_k=16,layer_indices=[22,9,11]))
        layers=tuple(settings['layer_indices'])
        records=[dict(sample_id=f's{i}',eval_id=i,question=q,answer=a,
            camera_paths={camera:f'{camera}/{i}.jpg' for camera in CAMERA_ORDER})
            for i,(q,a) in enumerate((('What is visible?','A road.'),('What changed?','A person.'),('Which view?','Front.'),('What is ahead?','A car.'),('How is the road?','Clear.')))]
        prepared=tmp_path/'prepared';prepared.mkdir()
        (prepared/'test.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        cache_dir=tmp_path/'projected';cache_dir.mkdir()
        with torch.inference_mode():
            values=model._project(torch.randn(5,6,256,8),5).reshape(5,6,64,16).numpy()
        np.save(cache_dir/'projected.npy',values)
        atomic_json(cache_dir/'index.json',{record_key(r):i for i,r in enumerate(records)})
        manifest=dict(format=FORMAT,complete=True,identity={'synthetic_width':16},shape=list(values.shape),dtype='<f4',
            file_bytes=(cache_dir/'projected.npy').stat().st_size,
            payload_sha256=digest(cache_dir/'projected.npy'),index_sha256=digest(cache_dir/'index.json'))
        manifest['fingerprint']=fingerprint(manifest);atomic_json(cache_dir/'manifest.json',manifest)
        cache=ProjectedCache(cache_dir)
        prepared_inputs=prepare_inputs(model,cache,prepared,tmp_path/'inputs',{'synthetic':True},expected_count=5)
        builder=make_batch_builder(prepared_inputs['store'])
        adapter=ProjectedSmolVLM.from_model(model)
        def forbidden(*args,**kwargs):raise AssertionError('Projected pipeline called connector')
        monkeypatch.setattr(native.model.connector,'forward',forbidden)
        scores=collect_combined_visual_attention(adapter,builder(prepared_inputs['rows']),layers,8).numpy()
        assert scores.shape==(5,3,384) and np.isfinite(scores).all()
        checkpoint=tmp_path/'fixture.pt';checkpoint.write_bytes(b'synthetic checkpoint is never reloaded')
        receipt=tmp_path/'fixture_receipt.json';receipt.write_text('{}')
        run_path=write_run(tmp_path/'output',dict(identity=dict(policy='integration',checkpoint_sha256=digest(checkpoint),
            projected_fingerprint=manifest['fingerprint'],camera_order=CAMERA_ORDER),
            camera_order=CAMERA_ORDER,geometry=[3,384],layer_ids=list(layers),settings=settings,batch_size=64,shard_count=2,
            store=prepared_inputs['store'],projected_receipt=str(receipt),artifacts={'model':{'checkpoint':str(checkpoint)}}),prepared_inputs['rows'])
        run=read_run(run_path)
        # First shard deliberately writes out of source order and crashes before
        # publication. Resume must recompute only this uncommitted row.
        from smolvlm_combined_topk import store as store_module
        first=ShardStore(tmp_path/'output'/'shards'/'0',run['fingerprint'],[0,1,2],(3,384))
        measured=[]
        def measure(indices):
            measured.extend(indices)
            return collect_combined_visual_attention(adapter,builder(
                [prepared_inputs['rows'][i] for i in indices]),layers,8)
        original_atomic=store_module.atomic_json
        def interrupted(*args,**kwargs): raise OSError('simulated receipt interruption')
        monkeypatch.setattr(store_module,'atomic_json',interrupted)
        with pytest.raises(RuntimeError,match='no retry/reduction'):
            process_pending([2],first,measure)
        monkeypatch.setattr(store_module,'atomic_json',original_atomic)
        resumed=ShardStore(tmp_path/'output'/'shards'/'0',run['fingerprint'],[0,1,2],(3,384))
        assert resumed.completed==set()
        process_pending([2],resumed,measure)
        resumed=ShardStore(tmp_path/'output'/'shards'/'0',run['fingerprint'],[0,1,2],(3,384))
        assert resumed.completed=={2}
        process_pending([2,0,1],resumed,measure)
        assert measured==[2,2,0,1]
        second=ShardStore(tmp_path/'output'/'shards'/'1',run['fingerprint'],[3,4],(3,384))
        process_pending([4,3],second,measure)
        exported=finalize_export(run_path,progress=False)
        np.testing.assert_allclose(open_attention(exported).attention,scores,rtol=1e-5,atol=1e-6)
        assert open_attention(exported).metadata['layer_ids']==[22,9,11]
        selections=prepare_selections(exported,settings=settings)
        benchmark_path=prepare_benchmark(run_path,exported,selections)
        benchmark=read_benchmark(benchmark_path)
        causal=SharedCausalLM(native);generation=greedy_config(adapter,2)
        seen_logits=[]
        hook=causal.lm_head.register_forward_pre_hook(lambda module,args:seen_logits.append(args[0].shape[1]))
        try:
            for name in run_configs(run):
                keep=load_selection(benchmark,name)[0].tolist()
                compact=compact_prompt(fuse_batch(adapter,builder(prepared_inputs['rows'])),keep)
                assert ((compact['input_ids']==native.config.image_token_id)&compact['attention_mask'].bool()).sum(-1).tolist()==[16]*5
                generated=generate_compacted(causal,compact,processor.tokenizer,generation)
                predictions=[dict(g,sample_id=r['sample_id'],eval_id=r['eval_id'],reference=r['answer'])
                    for g,r in zip(generated,prepared_inputs['rows'])]
                save_batch(benchmark,name,0,predictions)
        finally:hook.remove()
        # GenerationMixin must request only the final-token LM-head projection.
        assert seen_logits and set(seen_logits)=={1}
        from smolvlm_topk_benchmark.scoring import METRICS
        identity=dict(pycocoevalcap_version='fixture',java_version='test',meteor_jar_sha256='jar',
            scorer_sources={'fixture':{'sha256':'fixture'}},tokenization='direct',meteor_sanitization='minimal')
        def scorer(output,**kwargs):
            result=dict(scoring_identity=identity,metrics={m:.5 for m in METRICS},
                diagnostics={'empty_prediction_count':0}) if kwargs else identity
            atomic_json(output,result)
            return result
        summary=score_results(benchmark_path,scorer_command=scorer,settings=settings)
        assert len(summary['results'])==3
        assert summary['baseline_available'] is False
        assert all(r['count']==5 for r in summary['results'])
        archive=bundle_results(benchmark_path,exported)
        with zipfile.ZipFile(archive) as zipped:
            names=zipped.namelist()
            assert 'attention/attention.npy' in names and 'benchmark/summary.csv' in names
            assert all(i.compress_type==zipfile.ZIP_STORED for i in zipped.infolist())
            assert not any('projected.npy' in name or '/shards/' in name or name.endswith('.pt') for name in names)
    finally:torch.set_num_threads(previous_threads)
