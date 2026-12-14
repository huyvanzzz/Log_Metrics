"""Single-GPU runner, artifact/ZIP exporter, and interactive HeadAnalysisSession."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import zipfile

import numpy as np
from tqdm.auto import tqdm

from .config import (
    DEFAULT_CONFIG,
    EPS,
    NUM_HEADS,
    QUERIES,
    SPATIAL_ENTROPY_THRESHOLD,
    SPLITS,
    validate_config,
)
from .data import enrich_query_positions, select_analysis_splits
from .metrics import SplitAccumulator, rank_heads
from .plotting import export_sample_visuals, generate_all_summary_figures


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _json_safe(obj):
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def pack_samples_zip(samples_dir: Path, zip_path: Path) -> Path:
    """Package all exported per-sample folders (PNGs + metadata.json) into a standalone ZIP."""
    root = Path(samples_dir).resolve()
    out = Path(zip_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(root.rglob('*')):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(root).as_posix())
    return out


def _pack_zip(output_dir: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run_config.json', 'selected_splits.json', 'head_metrics.json', 'head_ranking.json', 'head_arrays.npz'):
            p = output_dir / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        fig_dir = output_dir / 'figures'
        if fig_dir.is_dir():
            for png in sorted(fig_dir.glob('*.png')):
                zf.write(png, arcname=f'figures/{png.name}')
    return zip_path


def execute_head_analysis(
    *,
    rows: Sequence[dict],
    splits: Dict[str, List[int]],
    targets_by_id: Dict[int, List[dict]],
    layer_ids: Sequence[int],
    output_dir: Path,
    model,
    reader,
    batch_size: int = 4,
    query_chunk_size: int = 16,
    eps: float = EPS,
    spatial_threshold: float = SPATIAL_ENTROPY_THRESHOLD,
    run_metadata: Optional[Dict[str, object]] = None,
    operations: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Run one prefill forward pass per unique sample across all splits, export JSON/NPZ/PNGs/ZIP."""
    if operations is None:
        from internvl_benchmark.adapter import fuse_and_compact
        from .collector import collect_per_head_attention

        ops = {'fuse': fuse_and_compact, 'collect': collect_per_head_attention}
    else:
        ops = dict(operations)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_list = [int(i) for i in layer_ids]
    num_layers = len(layer_list)

    split_sets = {name: set(splits[name]) for name in SPLITS}
    spatial_set = set(splits['spatial_entropy'])
    unique_ids = sorted(set().union(*split_sets.values()))
    row_by_id = {int(r['eval_id']): r for r in rows}

    accumulators = {
        'with_coords': SplitAccumulator(
            num_layers, NUM_HEADS, has_localization=True, track_spatial=True, eps=eps, spatial_threshold=spatial_threshold
        ),
        'without_coords': SplitAccumulator(
            num_layers, NUM_HEADS, has_localization=True, track_spatial=False, eps=eps, spatial_threshold=spatial_threshold
        ),
        'random_test': SplitAccumulator(
            num_layers, NUM_HEADS, has_localization=False, track_spatial=False, eps=eps, spatial_threshold=spatial_threshold
        ),
    }

    for start in tqdm(range(0, len(unique_ids), batch_size), desc='Per-head prefill', unit='batch'):
        batch_eids = unique_ids[start:start + batch_size]
        batch_rows = [row_by_id[eid] for eid in batch_eids]
        projected = [reader[r['feature_index']] for r in batch_rows]

        fused = ops['fuse'](model, batch_rows, projected)
        width = int(fused['attention_mask'].shape[1])

        image_positions = []
        prior_positions = []
        last_positions = []
        posterior_positions = []
        for row in batch_rows:
            length = len(row['input_ids'])
            offset = width - length
            image_positions.append([offset + int(p) for p in row['image_positions']])
            prior_positions.append([offset + int(row['prior_pos'])])
            last_positions.append([offset + int(row['last_pos'])])
            posterior_positions.append([offset + int(p) for p in row['posterior_positions']])

        attn_out = ops['collect'](
            model,
            fused,
            image_positions=image_positions,
            prior_positions=prior_positions,
            last_positions=last_positions,
            posterior_positions=posterior_positions,
            layer_ids=layer_list,
            query_chunk_size=query_chunk_size,
        )
        batch_np = {q: _to_numpy(attn_out[q]).astype(np.float32, copy=False) for q in QUERIES}

        for b_i, eid in enumerate(batch_eids):
            sample_raw = {q: batch_np[q][b_i] for q in QUERIES}
            targets = targets_by_id.get(eid)
            for sname in SPLITS:
                if eid in split_sets[sname]:
                    accumulators[sname].update(
                        sample_raw,
                        targets=targets if sname in ('with_coords', 'without_coords') else None,
                        compute_spatial=(sname == 'with_coords' and eid in spatial_set),
                    )

    splits_summary = {sname: accumulators[sname].finalize() for sname in SPLITS}
    ranking = {
        q: rank_heads(
            with_coords_summary=splits_summary['with_coords'],
            random_test_summary=splits_summary['random_test'],
            layer_ids=layer_list,
            query=q,
            top_k=12,
        )
        for q in ('P_last', 'P_mean')
    }

    json_payload = {
        'schema': 'internvl-head-analysis-v1',
        'layer_ids': layer_list,
        'num_heads': NUM_HEADS,
        'unique_samples_evaluated': len(unique_ids),
        'splits': {},
    }
    npz_arrays: Dict[str, np.ndarray] = {'layer_ids': np.asarray(layer_list, dtype=np.int32)}
    for sname in SPLITS:
        sdata = splits_summary[sname]
        json_split = {
            'count': int(sdata['count']),
            'reachable_count': int(sdata['reachable_count']),
            'spatial_sample_count': int(sdata['spatial_sample_count']),
        }
        for q in QUERIES:
            json_split[q] = {}
            for mkey, arr in sdata[q].items():
                npz_arrays[f'{sname}__{q}__{mkey}'] = np.asarray(arr)
                if mkey != 'mean_map':
                    json_split[q][mkey] = _json_safe(arr)
        json_payload['splits'][sname] = json_split

    run_cfg = dict(
        schema='internvl-head-analysis-v1',
        layer_ids=layer_list,
        batch_size=int(batch_size),
        query_chunk_size=int(query_chunk_size),
        eps=float(eps),
        spatial_threshold=float(spatial_threshold),
        split_counts={k: len(v) for k, v in splits.items()},
        unique_samples=len(unique_ids),
        metadata=run_metadata or {},
    )
    (out_dir / 'run_config.json').write_text(json.dumps(_json_safe(run_cfg), indent=2), encoding='utf-8')
    (out_dir / 'selected_splits.json').write_text(json.dumps(splits, indent=2), encoding='utf-8')
    (out_dir / 'head_metrics.json').write_text(json.dumps(json_payload, indent=2), encoding='utf-8')
    (out_dir / 'head_ranking.json').write_text(json.dumps(_json_safe(ranking), indent=2), encoding='utf-8')
    np.savez_compressed(out_dir / 'head_arrays.npz', **npz_arrays)

    fig_paths = generate_all_summary_figures(
        splits_summary=splits_summary,
        ranking=ranking,
        layer_ids=layer_list,
        output_dir=out_dir / 'figures',
    )
    zip_path = _pack_zip(out_dir, out_dir / 'head_analysis_results.zip')

    return {
        'output_dir': str(out_dir),
        'zip_path': str(zip_path),
        'figure_paths': [str(p) for p in fig_paths],
        'splits_summary': splits_summary,
        'ranking': ranking,
        'layer_ids': layer_list,
    }


class HeadAnalysisSession:
    """High-level Kaggle session: loads model/cache once, runs full analysis, and supports interactive sample inspection."""

    def __init__(
        self,
        *,
        output_dir: str,
        adapter_repo: str = '',
        adapter_revision: str = 'main',
        projected_cache_input: str = '',
        base_input: str = '',
        prepared_input: str = '',
        image_input: str = '',
        localization_dir: str = '',
        config: Optional[Dict[str, object]] = None,
    ):
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.cache import validate_analysis_cache
        from internvl_analysis.checkpoint import load_merged, prepare_model, resolve_adapter
        from internvl_analysis.inputs import prepare_test_inputs
        from internvl_analysis.runtime import find_cache
        from internvl_benchmark.adapter import build_adapter, load_llm
        from internvl_benchmark.artifacts import resolve_artifacts
        from internvl_benchmark.cache import open_cache
        from internvl_benchmark.store import identity, read_jsonl
        from internvl_priortr_vis.priortr import ImageResolver

        self.cfg = validate_config(config or dict(DEFAULT_CONFIG))
        self.adapter_repo = adapter_repo
        self.adapter_revision = adapter_revision
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        cache_dir = find_cache(projected_cache_input)
        artifacts = resolve_artifacts(self.output_dir / 'sources', checkpoint=base_input, prepared_input=prepared_input)
        cache_receipt = validate_analysis_cache(cache_dir, model_identity=artifacts['model_identity'])

        if adapter_repo:
            adapter = resolve_adapter(adapter_repo, adapter_revision)
            merged_root = self.output_dir.parent / 'shared_models' / identity(
                dict(base=artifacts['model_identity'], adapter=adapter['hashes'], commit=adapter['revision'])
            )
            merged = prepare_model(artifacts['model_dir'], adapter_repo, adapter_revision, merged_root, adapter_input=adapter['path'])
            self.model = load_merged(merged['native_dir'], self.device)
        else:
            self.model = build_adapter(load_llm(artifacts['model_dir'], self.device)).requires_grad_(False)

        self.reader = open_cache(cache_receipt)
        tokenizer = AutoTokenizer.from_pretrained(artifacts['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
        raw_rows = prepare_test_inputs(artifacts, cache_receipt)
        self.rows = enrich_query_positions(raw_rows, tokenizer)
        self.row_by_id = {int(r['eval_id']): r for r in self.rows}

        loc_root = Path(localization_dir) if localization_dir else (Path(__file__).resolve().parents[1] / 'data' / 'drivelm_attention_v1')
        self.wc_rows = read_jsonl(loc_root / 'localization_with_coordinates.jsonl')
        self.wo_rows = read_jsonl(loc_root / 'localization_without_coordinates.jsonl')
        self.targets_by_id: Dict[int, List[dict]] = {}
        for r in self.wc_rows + self.wo_rows:
            self.targets_by_id[int(r['eval_id'])] = list(r.get('targets') or [])

        self.splits = select_analysis_splits(
            self.rows,
            self.wc_rows,
            self.wo_rows,
            n_with_coords=self.cfg['n_with_coords'],
            n_without_coords=self.cfg['n_without_coords'],
            n_random_test=self.cfg['n_random_test'],
            n_spatial_entropy=self.cfg['n_spatial_entropy'],
            seed=self.cfg['seed'],
        )
        self.image_resolver = ImageResolver(image_input)
        self.last_result: Optional[Dict[str, object]] = None

    def run(self) -> Dict[str, object]:
        self.last_result = execute_head_analysis(
            rows=self.rows,
            splits=self.splits,
            targets_by_id=self.targets_by_id,
            layer_ids=self.cfg['layer_ids'],
            output_dir=self.output_dir,
            model=self.model,
            reader=self.reader,
            batch_size=self.cfg['batch_size'],
            query_chunk_size=self.cfg['query_chunk_size'],
            eps=self.cfg['eps'],
            spatial_threshold=self.cfg['spatial_threshold'],
            run_metadata={
                'adapter_repo': self.adapter_repo,
                'adapter_revision': self.adapter_revision,
                'seed': self.cfg['seed'],
            },
        )
        return self.last_result

    def inspect_sample(self, sample_index: int) -> Dict[str, object]:
        """Extract all-layer per-head attention [L, 16, 1536] and 6 RGB images for one sample_index."""
        from internvl_benchmark.adapter import fuse_and_compact
        from .collector import collect_per_head_attention

        row = self.row_by_id[int(sample_index)]
        projected = [self.reader[row['feature_index']]]
        fused = fuse_and_compact(self.model, [row], projected)
        width = int(fused['attention_mask'].shape[1])
        offset = width - len(row['input_ids'])

        attn_out = collect_per_head_attention(
            self.model,
            fused,
            image_positions=[[offset + int(p) for p in row['image_positions']]],
            prior_positions=[[offset + int(row['prior_pos'])]],
            last_positions=[[offset + int(row['last_pos'])]],
            posterior_positions=[[offset + int(p) for p in row['posterior_positions']]],
            layer_ids=self.cfg['layer_ids'],
            query_chunk_size=self.cfg['query_chunk_size'],
        )
        images = self.image_resolver.load_six_cameras(row['camera_paths'])
        return {
            'sample_index': int(sample_index),
            'sample_id': str(row['sample_id']),
            'question': row['question'],
            'answer': row.get('answer', ''),
            'images': images,
            'targets': self.targets_by_id.get(int(sample_index), []),
            'layer_ids': list(self.cfg['layer_ids']),
            'Q': _to_numpy(attn_out['Q'])[0],
            'P_last': _to_numpy(attn_out['P_last'])[0],
            'P_mean': _to_numpy(attn_out['P_mean'])[0],
        }

    def export_samples_pack(
        self,
        sample_indices: Sequence[int],
        *,
        ranking: Optional[Dict[str, object]] = None,
        inspect_layers: Sequence[int] = (15, 16, 17),
        query: str = 'P_last',
        top_k: int = 4,
        zip_name: str = 'head_analysis_samples.zip',
    ) -> Path:
        """Export 5 visual PNGs + metadata for each requested sample_index and zip into head_analysis_samples.zip."""
        rank_map = ranking if ranking is not None else (self.last_result['ranking'] if self.last_result else None)
        if rank_map is None:
            raise RuntimeError('Run session.run() first or pass ranking explicitly before export_samples_pack()')
        ranking_for_query = rank_map[query] if query in rank_map else rank_map
        samples_dir = self.output_dir / 'samples'
        samples_dir.mkdir(parents=True, exist_ok=True)
        for eid in tqdm(list(sample_indices), desc=f'Exporting {len(sample_indices)} visual samples', unit='sample'):
            sample_res = self.inspect_sample(int(eid))
            export_sample_visuals(
                sample_res,
                ranking_for_query,
                samples_dir,
                inspect_layers=inspect_layers,
                query=query,
                top_k=top_k,
            )
        return pack_samples_zip(samples_dir, self.output_dir / zip_name)
