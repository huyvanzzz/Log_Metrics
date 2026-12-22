"""Build the Kaggle GT-vs-generation router experiment notebook."""

import json
from textwrap import dedent

from build_internvl_router_layer17_notebook import ROOT, benchmark, make_notebook, overlay, replace


def experiment_overlay():
    patches = overlay()
    prepare = patches['internvl_router/prepare.py']
    prepare = replace(prepare, "accept_cache_difference=False, test_cache_input=''):",
                      "accept_cache_difference=False, test_cache_input='', split_reference=None):")
    prepare = replace(prepare, "    old = None\n",
                      "    policy['split_reference'] = label_io.canonical_sha256(split_reference)\n"
                      "    policy['nll_table_sha256'] = label_io.canonical_sha256(router_nll)\n"
                      "    old = None\n")
    prepare = replace(prepare, "    table = label_io.read_table(router_path)\n",
                      "    if manifest['policy'].get('reference_source') == 'full_generation':\n"
                      "        exported = read_json(router_path.with_name('export.json'))\n"
                      "        table = label_io.read_table(router_path, expected_sha=exported['sha256'])\n"
                      "    else:\n"
                      "        table = label_io.read_table(router_path)\n")
    prepare = replace(prepare, "    chosen = split_io.make_split(records, classes, **{k: split_policy[k] for k in ('fractions', 'chunk_frames', 'embargo', 'seed')})",
                      "    anchor = label_io.read_table(split_reference)['records']\n"
                      "    for row, original in zip(records, anchor, strict=True):\n"
                      "        if any(row[k] != original[k] for k in ('frame_key', 'question', 'answer', 'qtype')):\n"
                      "            raise ValueError('Training target rows differ from the fixed GT split source')\n"
                      "    split_classes = label_io.first_pass_labels(label_io.delta_matrix(anchor), 0.95)\n"
                      "    chosen = split_io.make_split(anchor, split_classes, **{k: split_policy[k] for k in ('fractions', 'chunk_frames', 'embargo', 'seed')})\n"
                      "    del anchor")
    patches['internvl_router/prepare.py'] = prepare
    runtime = benchmark('internvl_router_reg/runtime.py')
    runtime = replace(runtime, 'from internvl_sum24.data import SumReader',
                      'from internvl_router.layer17_prompt import Layer17Reader')
    patches['internvl_router_reg/runtime.py'] = replace(runtime, "SumReader(root / 'prompt')", "Layer17Reader(root / 'prompt')")
    router = (ROOT / 'drivelm_analysis/router_kaggle.py').read_text(encoding='utf-8')
    patches['router_kaggle.py'] = replace(router, 'answer_policy="mean GT answer only; excludes EOS",',
        'answer_policy=("mean generated tokens; excludes terminal EOS except for empty generations"\n'
        '                               if policy.get("reference_source") == "full_generation"\n'
        '                               else "mean GT answer only; excludes EOS"),')
    patches['router_reference_experiment.py'] = (ROOT / 'drivelm_analysis/router_reference_experiment.py').read_text(encoding='utf-8')
    patches['router_oracle.py'] = (ROOT / 'drivelm_analysis/router_oracle.py').read_text(encoding='utf-8')
    return patches


def build():
    notebook = make_notebook(experiment_overlay())
    setup = ''.join(notebook['cells'][1]['source'])
    setup = replace(setup, "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_layer17')",
                    "OUTPUT_ROOT = Path('/kaggle/working/router_layer17_reference_comparison')")
    setup = replace(setup, "'internvl_online_pruning', 'internvl_router')",
                    "'internvl_online_pruning', 'internvl_router', 'internvl_router_reg')")
    setup = replace(setup, "SOURCE/'internvl_router/requirements.txt'", "SOURCE/'internvl_router_reg/requirements.txt'")
    cells = [
        ('markdown', '''
        # DriveLM layer 17 · GT vs. generation targets

        Enable **Internet and T4 ×2**. Attach the original layer-17 `router_nll.json` and its `manifest.json`, the same all-splits projected cache, and the full official-test prompt attention export. The exact layer-17 train target used to produce the GT NLL can be attached as `TARGET_INPUT`. When omitted, the notebook searches attached inputs or computes it and checks its checksum against the GT manifest.

        The full model generates one answer per training QA. Both full and pruned NLL score the same generated token IDs. An immediate EOS is scored as one EOS token so every QA retains a target. For each source, an independent oracle threshold matches the requested mean token budget as closely as the discrete choices permit. Oracle generation covers all 34,138 QA.

        Both regression losses use the seven degradation targets and one shared, frame-grouped 80/10/10 split, stratified using GT labels at τ = 0.95. Both sources are evaluated on all 16,817 official-test QA. The benchmark calibrates λ on the unlabeled test predictions to approach the requested mean K. Expect a long run. Each stage commits batches or checkpoints under `OUTPUT_ROOT`. Preserve this directory to resume another session and use `RUN_ORACLE` or `ROUTER_SOURCES` to schedule stages separately.
        '''),
        ('code', setup),
        ('code', '''
        # Kaggle inputs. Blank paths use auto-discovery where supported.
        GT_NLL = ''                 # router_nll.json, next to its original manifest.json
        PROJECTED_CACHE_INPUT = ''  # same all-splits projected cache as GT NLL
        TARGET_INPUT = ''           # layer-17 train targets.npy, samples.jsonl and manifest.json directory
        PROMPT_ATTENTION_INPUT = '' # full official-test native prompt attention export directory
        TEST_CACHE_INPUT = ''       # optional source test-only cache, to verify frame bytes
        BASE_INPUT = ''              # blank downloads the pinned model
        PREPARED_INPUT = ''          # blank downloads pinned official benchmark data
        ACCEPT_CACHE_DIFFERENCE = True  # benchmark's legacy test-only export behavior
        TARGET_MEAN_K = 64
        GENERATION_BATCH = 4         # per GPU, full prompt generation
        ORACLE_BATCH = 8             # per GPU, generation after pruning
        TARGET_BATCH = 8
        BENCH_BATCH = 8
        CHUNK_ROWS = 128
        BATCH_SIZES = dict(nll_ref=4, nll_8=16, nll_16=16, nll_32=16, nll_64=12,
                           nll_128=8, nll_256=8, nll_512=6)
        RUN_ORACLE = True
        ROUTER_SOURCES = ('gt', 'generation')
        if not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token:
                    os.environ['HF_TOKEN'] = token
            except Exception:
                pass
        '''),
        ('code', '''
        # Verify inputs and obtain the exact training attention ranking.
        import numpy as np
        import router_kaggle as rk
        from router_reference_experiment import choose_oracle, generation_nll, oracle_sweep, run_generation
        from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, read_json, read_jsonl
        from internvl_router.labels import read_table, delta_matrix
        from internvl_benchmark.scoring import score_rows, metric_preflight
        from internvl_topk_benchmark.data import find_export

        if GT_NLL:
            gt_path = Path(GT_NLL)
        else:
            matches = [p for p in Path('/kaggle/input').rglob('router_nll.json')
                       if (p.parent / 'manifest.json').is_file()]
            if len(matches) != 1:
                raise ValueError('Set GT_NLL to the original layer-17 router_nll.json')
            gt_path = matches[0]
        manifest = read_json(gt_path.with_name('manifest.json'))
        gt_policy = manifest['policy']
        if gt_policy.get('target_layers') != [17] or gt_policy.get('target_schema') != rk.TARGET_POLICY['schema']:
            raise ValueError('GT_NLL must be the original layer-17 table')
        if ROUTER_SOURCES:
            PROMPT_ATTENTION_INPUT = str(find_export(PROMPT_ATTENTION_INPUT))
            official_prompt = read_json(Path(PROMPT_ATTENTION_INPUT) / 'metadata.json')
            official_model = official_prompt['measurement']['model']
            if any(official_model[k] != gt_policy['model'][k] for k in ('base', 'adapter')):
                raise ValueError('Official-test attention must use the same base and LoRA as GT NLL')
            if official_prompt.get('layer_ids') != list(range(24)):
                raise ValueError('Attach the complete official-test last-prompt export with all 24 layers')
        gt_delta = delta_matrix(read_table(gt_path)['records'])
        rows, frames, subset_id, source = rk.read_subset(gt_path, 'main', include_source=True)
        if subset_id != gt_policy['subset_id'] or len(rows) != manifest['count']:
            raise ValueError('GT QA IDs differ from the original subset')
        devices = rk.gpu_devices(2)
        base, base_id = rk.get_base(BASE_INPUT)
        receipt = rk.find_cache(PROJECTED_CACHE_INPUT, frames, base_id, required_id=gt_policy['cache_id'])
        if receipt is None:
            raise FileNotFoundError('Attach the exact all-splits projected cache used for GT NLL')
        metric_preflight()
        merged, model_id = rk.prepare_llm(base, Path('/kaggle/tmp/router-reference-model'))
        if model_id != gt_policy['model']:
            raise ValueError('The merged model differs from the GT NLL checkpoint')
        base_policy = dict(subset_id=subset_id, cache_id=rk.cache_id(receipt), model=model_id,
                           dependency_revision=gt_policy['dependency_revision'])
        target_dir = OUTPUT_ROOT / 'train_attention' / rk.TARGET_DIRECTORY
        if TARGET_INPUT:
            target_dir, _ = rk.find_target(TARGET_INPUT, len(rows), subset_id)
        elif not (target_dir / 'manifest.json').is_file():
            attached = [p.parent for p in Path('/kaggle/input').rglob('targets.npy')
                        if (p.parent / 'manifest.json').is_file()
                        and read_json(p.parent / 'manifest.json').get('targets_sha256') == gt_policy['targets_sha256']]
            if len(attached) == 1:
                target_dir = attached[0]
            elif attached:
                raise ValueError('Multiple matching attention targets found. Set TARGET_INPUT.')
            else:
                generated_target = rk.run_parallel('target', rows, receipt, base, merged, target_dir.parent,
                                                    base_policy, devices, options=dict(batch_size=TARGET_BATCH))
                del generated_target
        target_receipt = rk.read_target_meta(target_dir, len(rows), subset_id)
        if target_receipt['targets_sha256'] != gt_policy['targets_sha256']:
            raise ValueError('Train attention differs from the GT measurement. Attach its original TARGET_INPUT.')
        targets = rk.open_target(target_dir, rows, base_policy)
        del targets
        nll_policy = dict(base_policy, targets_sha256=target_receipt['targets_sha256'],
                          target_schema=rk.TARGET_POLICY['schema'], target_layers=[17])
        '''),
        ('code', '''
        # Generate full-model answers and calculate generation-based teacher-forced NLL.
        references = run_generation(OUTPUT_ROOT / 'full_answers', rows, receipt, base, merged,
                                    target_dir, devices, batch_size=GENERATION_BATCH)
        generation_path = generation_nll(OUTPUT_ROOT / 'generation_targets', rows, source, receipt,
                                         base, merged, target_dir, devices, references=references, policy=nll_policy,
                                         options=dict(chunk_rows=CHUNK_ROWS, batch_sizes=BATCH_SIZES))
        generated_table = read_table(generation_path, expected_sha=read_json(generation_path.with_name('export.json'))['sha256'])
        source_tables = {'gt': gt_path, 'generation': generation_path}
        deltas = {'gt': gt_delta, 'generation': delta_matrix(generated_table['records'])}
        del generated_table
        '''),
        ('code', '''
        # Compare the oracles on all 34,138 QA at matched mean token budgets.
        import pandas as pd
        from IPython.display import display
        oracle_stats = {}
        budget_root = OUTPUT_ROOT / f'mean_k_{float(TARGET_MEAN_K)}'
        for name, delta in deltas.items():
            ks, stats = choose_oracle(delta, TARGET_MEAN_K)
            oracle_dir = budget_root / 'oracle' / name
            stats['qa_count'] = len(rows)
            atomic_json(oracle_dir / 'threshold_sweep.json', oracle_sweep(delta))
            atomic_jsonl(oracle_dir / 'budgets.jsonl',
                         (dict(sample_id=row['sample_id'], k=int(k)) for row, k in zip(rows, ks, strict=True)))
            if RUN_ORACLE:
                prediction_file = run_generation(oracle_dir, rows, receipt, base, merged, target_dir,
                                                 devices, batch_size=ORACLE_BATCH, ks=ks)
                metrics_file = oracle_dir / 'metrics.json'
                prediction_sha = digest(prediction_file)
                if metrics_file.is_file() and read_json(metrics_file)['prediction_sha256'] == prediction_sha:
                    scores = read_json(metrics_file)['scores']
                else:
                    scores = score_rows(read_jsonl(prediction_file), expected_count=len(rows))
                    atomic_json(metrics_file, dict(prediction_sha256=prediction_sha, scores=scores))
                stats.update(scores['metrics'])
            oracle_stats[name] = stats
        atomic_json(budget_root / 'oracle_summary.json', oracle_stats)
        display(pd.DataFrame.from_dict(oracle_stats, orient='index'))
        '''),
        ('code', '''
        # Train the two regression losses for each source and run the official test.
        from internvl_router_reg import runtime as regression
        from internvl_router.data import load_dataset
        from internvl_router.bundle import make_bundle
        from IPython.display import FileLink

        official = {}
        for name in ROUTER_SOURCES:
            output = budget_root / 'routers' / name
            run = regression.prepare(output, target_mean_k=TARGET_MEAN_K, router_nll=source_tables[name],
                split_reference=gt_path, tau=oracle_stats[name]['tau'], prompt_attention_input=PROMPT_ATTENTION_INPUT,
                projected_cache_input=str(receipt['path']), test_cache_input=TEST_CACHE_INPUT,
                accept_cache_difference=ACCEPT_CACHE_DIFFERENCE and not TEST_CACHE_INPUT,
                merged_model_input=str(merged), base_input=str(base), prepared_input=PREPARED_INPUT,
                bench_batch=BENCH_BATCH, source_identity=SOURCE_IDENTITY)
            split = load_dataset(output / 'prepared', verify=False)['arrays']['split']
            split_file = budget_root / 'split.json'
            if split_file.exists() and read_json(split_file) != split.tolist():
                raise ValueError('The two sources must use the identical QA split')
            atomic_json(split_file, split.tolist())
            print(name, {i: int((split == i).sum()) for i in (0, 1, 2)})
            print(regression.launch_train(run))
            regression.wait_train(run)
            regression.finalize_train(run)
            display(pd.DataFrame(regression.offline_report(run)))
            print(regression.launch_benchmark(run))
            regression.wait_benchmark(run)
            official[name] = regression.benchmark_report(run, per_k=False)
            atomic_json(budget_root / f'{name}_official_summary.json', official[name])
            display(FileLink(str(make_bundle(output))))

        metrics = ('BLEU-1','BLEU-2','BLEU-3','BLEU-4','METEOR','ROUGE-L','CIDEr')
        summary = []
        for name in source_tables:
            path = budget_root / f'{name}_official_summary.json'
            if path.is_file():
                summary.extend(dict(source=name, loss=row['configuration'], mean_k=row['mean_k'],
                                    **{key: row[key] for key in metrics}) for row in read_json(path))
        if summary:
            report = pd.DataFrame(summary)
            report.to_csv(budget_root / 'official_comparison.csv', index=False)
            display(report)
            display(FileLink(str(budget_root / 'official_comparison.csv')))
        '''),
    ]
    notebook['cells'] = []
    for index, (kind, contents) in enumerate(cells):
        contents = dedent(contents).strip() + '\n'
        cell = dict(cell_type=kind, id=f'reference-{index}', metadata={}, source=contents.splitlines(keepends=True))
        if kind == 'code':
            compile(contents, f'cell {index}', 'exec')
            cell.update(outputs=[], execution_count=None)
        notebook['cells'].append(cell)
    return notebook


if __name__ == '__main__':
    target = ROOT / 'notebooks/kaggle_router_gt_vs_generation_layer17.ipynb'
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
