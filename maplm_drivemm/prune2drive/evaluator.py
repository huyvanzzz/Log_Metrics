"""Evaluation runtime and mandatory trial logging for Prune2Drive on MAPLM v1.5."""
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Sequence

from filelock import FileLock
import numpy as np

from maplm_drivemm.prompt_study import MAX_NEW_TOKENS
from maplm_drivemm.prompt_study.scoring import match_answer

from . import (
    ALPHA,
    FASTV_K,
    TEST_K,
    NUM_VIEWS,
    PATCHES_PER_VIEW,
    PENALTY_WEIGHT,
    RETENTION_RATIO,
    REWARD_WEIGHT,
    TASK_ORDER,
    TOTAL_VISUAL_TOKENS,
)
from .entropy import EntropyCache, encode_with_entropy
from .fusion import budget_for_ratio, compute_objective, token_plan
from .sampling import QASample

MANDATORY_LOG_FIELDS = (
    'trial_id',
    'view_importance',
    'sum_view_importance',
    'accuracy',
    'task_accuracy',
    'penalty',
    'objective',
    'mean_retained_tokens',
    'actual_pruning_ratio',
    'layer_average_pruning_ratio',
    'cut_layer',
    'elapsed_time',
)


def prediction_row(sample: QASample, pred: str) -> dict:
    pred_idx, match_type, parsed = match_answer(pred, sample.options, sample.question_type)
    is_correct = pred_idx == sample.answer
    return {
        'eval_id': sample.eval_id,
        'sample_id': sample.sample_id,
        'frame_id': sample.frame_id,
        'scene_id': sample.scene_id,
        'question_type': sample.question_type,
        'prediction': pred,
        'predicted_index': pred_idx,
        'answer_index': sample.answer,
        'correct': bool(is_correct),
        'matching_type': match_type,
        'parsed_answer': parsed,
    }


def score_predictions(
    samples: Sequence[QASample],
    predictions: Sequence[str],
) -> tuple[float, dict[str, float], list[dict]]:
    """Compute overall QNS Accuracy in [0, 1] and per-task accuracy in [0, 1]."""
    if len(samples) != len(predictions):
        raise ValueError(f'Sample count ({len(samples)}) != prediction count ({len(predictions)})')
    if not samples:
        raise ValueError('Cannot score empty sample list')

    detailed = [prediction_row(sample, pred) for sample, pred in zip(samples, predictions)]
    total_by_task = Counter(row['question_type'] for row in detailed)
    correct_by_task = Counter(row['question_type'] for row in detailed if row['correct'])

    overall_accuracy = sum(correct_by_task.values()) / len(samples)
    task_accuracy = {
        task: (correct_by_task[task] / total_by_task[task]) if total_by_task[task] else 0.0
        for task in TASK_ORDER
    }
    return float(overall_accuracy), task_accuracy, detailed


def build_trial_record(
    *,
    trial_id: int | str,
    view_importance: Sequence[float] | None,
    accuracy: float,
    task_accuracy: dict[str, float],
    retained_counts_per_qa: Sequence[Sequence[int]],
    elapsed_time: float,
    total_visual_tokens: int = TOTAL_VISUAL_TOKENS,
    cut_layer: int = FASTV_K,
    depth: int = 32,
    penalty_weight: float = PENALTY_WEIGHT,
    reward_weight: float = REWARD_WEIGHT,
    extra: dict | None = None,
) -> dict:
    """Report visual pruning after the cut and averaged across decoder layers."""
    if not retained_counts_per_qa:
        raise ValueError('retained_counts_per_qa must be non-empty')
    totals = [sum(int(c) for c in counts) for counts in retained_counts_per_qa]
    mean_retained_tokens = float(np.mean(totals))
    actual_pruning_ratio = float(1.0 - mean_retained_tokens / float(total_visual_tokens))
    per_view_mean = np.mean(np.asarray(retained_counts_per_qa, dtype=np.float64), axis=0).tolist()

    if view_importance is None:
        weights = None
        sum_w = 0.0
        penalty = 0.0
        objective = reward_weight * float(accuracy)
    else:
        weights = [float(w) for w in view_importance]
        obj = compute_objective(
            accuracy,
            weights,
            reward_weight=reward_weight,
            penalty_weight=penalty_weight,
        )
        sum_w = obj['sum_view_importance']
        penalty = obj['penalty']
        objective = obj['objective']

    record = {
        'trial_id': trial_id,
        'view_importance': weights,
        'sum_view_importance': float(sum_w),
        'accuracy': float(accuracy),
        'task_accuracy': {task: float(task_accuracy.get(task, 0.0)) for task in TASK_ORDER},
        'penalty': float(penalty),
        'objective': float(objective),
        'mean_retained_tokens': mean_retained_tokens,
        'actual_pruning_ratio': actual_pruning_ratio,
        'layer_average_pruning_ratio': actual_pruning_ratio * (depth - cut_layer) / depth,
        'cut_layer': cut_layer,
        'decoder_layers': depth,
        'elapsed_time': float(elapsed_time),
        'per_view_mean_retained_tokens': [float(x) for x in per_view_mean],
        'num_samples': len(retained_counts_per_qa),
    }
    if extra:
        record.update(extra)
    return record


def append_trial_log(log_path: Path, record: dict) -> None:
    """Atomically append one trial record to trials.jsonl under a file lock."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = log_path.with_suffix(log_path.suffix + '.lock')
    with FileLock(str(lock_path)):
        with log_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')


def read_trial_logs(log_path: Path) -> list[dict]:
    log_path = Path(log_path)
    if not log_path.is_file():
        return []
    records = []
    with log_path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class FrameFeatureStore:
    """Simple frame-indexed FP16 feature store [N, 4, 729, 4096] in P1 IMAGE_ORDER."""

    def __init__(self, frame_ids: Sequence[str], features: np.ndarray):
        self.frame_ids = list(frame_ids)
        self.features = features
        self._index = {fid: i for i, fid in enumerate(self.frame_ids)}

    def get(self, frame_id: str) -> np.ndarray:
        if frame_id not in self._index:
            raise KeyError(f'Frame {frame_id} not found in feature store')
        return np.array(self.features[self._index[frame_id]], copy=True)

    @classmethod
    def load(cls, directory: Path) -> 'FrameFeatureStore':
        directory = Path(directory)
        manifest = json.loads((directory / 'features_manifest.json').read_text(encoding='utf-8'))
        arr = np.load(directory / 'features.npy', mmap_mode='r', allow_pickle=False)
        return cls(manifest['frame_ids'], arr)


class DriveMMPrune2DriveRunner:
    """Holds frozen DriveMM model (and optional VisionEncoder/caches) to evaluate trials efficiently."""

    def __init__(
        self,
        model,
        tokenizer,
        preprocess,
        *,
        vision_encoder=None,
        dataset_dir: Path | None = None,
        feature_store: FrameFeatureStore | None = None,
        maplm_feature_cache=None,
        maplm_frame_index: dict[str, tuple[int, list[int]]] | None = None,
        entropy_cache: EntropyCache | None = None,
        device: str = 'cuda:0',
        batch_size: int = 4,
        max_new_tokens: int = MAX_NEW_TOKENS,
        fastv_k: int = FASTV_K,
        use_entropy: bool = False,
        tfps_seed: int | None = None,
        alpha: float = ALPHA,
        retention_ratio: float = RETENTION_RATIO,
        penalty_weight: float = PENALTY_WEIGHT,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        self.vision_encoder = vision_encoder
        self.dataset_dir = dataset_dir
        self.feature_store = feature_store
        self.maplm_feature_cache = maplm_feature_cache
        self.maplm_frame_index = maplm_frame_index or {}
        self.entropy_cache = entropy_cache
        self.device = device
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.fastv_k = int(fastv_k)
        self.use_entropy = use_entropy
        self.tfps_seed = tfps_seed
        self.alpha = float(alpha)
        self.retention_ratio = float(retention_ratio)
        self.penalty_weight = float(penalty_weight)

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: Path | None,
        *,
        work_dir: Path | None = None,
        dataset_dir: Path | None = None,
        feature_store_dir: Path | None = None,
        entropy_cache_dir: Path | None = None,
        use_entropy: bool = False,
        tfps_seed: int | None = None,
        device: str = 'cuda:0',
        batch_size: int = 4,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> 'DriveMMPrune2DriveRunner':
        from drivemm_baseline.model import download_model, load_model, verify_model
        from drivemm_baseline.prompt import load_preprocess_llama3, prepare_tokenizer
        from drivemm_cache.encoder import VisionEncoder
        from drivemm_cache.sources import resolve_model_files

        directory = Path(model_dir) if model_dir is not None else (Path(work_dir or '.') / 'model')
        if model_dir is None:
            download_model(directory)
        verify_model(directory)

        feature_store = FrameFeatureStore.load(feature_store_dir) if feature_store_dir is not None else None
        entropy_cache = EntropyCache.load(entropy_cache_dir) if use_entropy and entropy_cache_dir else None
        need_vision = feature_store is None or (use_entropy and entropy_cache is None)
        vision_encoder = (
            VisionEncoder.from_files(resolve_model_files(directory), device=device)
            if need_vision
            else None
        )
        model = load_model(directory, device=device)
        tokenizer = prepare_tokenizer(directory)
        preprocess = load_preprocess_llama3()
        return cls(
            model,
            tokenizer,
            preprocess,
            vision_encoder=vision_encoder,
            dataset_dir=dataset_dir,
            feature_store=feature_store,
            entropy_cache=entropy_cache,
            use_entropy=use_entropy,
            tfps_seed=tfps_seed,
            device=device,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

    def _get_frame_features_and_entropy(self, sample: QASample, *, need_entropy: bool):
        import torch
        from drivemm_cache.images import load_frame
        from maplm_drivemm.data import resolve_file

        frame_id = sample.frame_id
        has_feat = self.feature_store is not None or frame_id in self.maplm_frame_index
        has_ent = (not need_entropy) or (self.entropy_cache is not None)

        if has_feat and has_ent:
            if self.feature_store is not None:
                feat_np = self.feature_store.get(frame_id)
            else:
                idx, reorder = self.maplm_frame_index[frame_id]
                feat_np = self.maplm_feature_cache.read(idx)[reorder]
            features = torch.from_numpy(feat_np).to(self.device)
            entropy_sum = self.entropy_cache.get(frame_id) if need_entropy else None
            return features, entropy_sum

        if self.vision_encoder is None:
            raise RuntimeError(
                f'Frame {frame_id} requires live VisionEncoder (missing feature or entropy cache)'
            )
        paths = {name: resolve_file(name, self.dataset_dir) for name in sample.images}
        images = load_frame(sample.images, paths)
        try:
            pixels = self.vision_encoder.preprocess(images)
            if need_entropy:
                features, entropy_sum = encode_with_entropy(self.vision_encoder, pixels)
            else:
                features = self.vision_encoder.encode(pixels)
                entropy_sum = None
        finally:
            for image in images:
                image.close()
        return features, entropy_sum

    def evaluate(
        self,
        samples: Sequence[QASample],
        *,
        trial_id: int | str,
        view_importance: Sequence[float] | None,
        stage: str = 'tpe',
        pruning_ratio: float = 0.9,
        save_predictions_path: Path | None = None,
        extra: dict | None = None,
    ) -> dict:
        """Evaluate all QASamples with either full-token baseline (view_importance=None) or Prune2Drive T-FPS."""
        from tqdm import tqdm
        from maplm_drivemm.mvpruner.prompt import tokenize
        from .engine import generate

        prune = view_importance is not None
        benchmark = stage == 'test'
        if benchmark and not prune:
            raise ValueError('Test requires view weights')
        cut = TEST_K if benchmark else self.fastv_k
        depth = len(self.model.model.layers)
        budget = budget_for_ratio(pruning_ratio, depth, cut) if benchmark else None
        need_entropy = prune and self.use_entropy
        generator = None
        if prune and self.tfps_seed is not None:
            import torch
            generator = torch.Generator(device=self.device).manual_seed(self.tfps_seed)

        def plan(entropy=None):
            return token_plan(view_importance, budget=budget, entropy=entropy,
                              alpha=self.alpha, retention_ratio=self.retention_ratio)

        counts_per_view = plan() if prune and not need_entropy else None
        by_frame: dict[str, list[tuple[int, QASample]]] = defaultdict(list)
        for pos, sample in enumerate(samples):
            by_frame[sample.frame_id].append((pos, sample))

        predictions: list[str | None] = [None] * len(samples)
        retained_counts: list[list[int] | None] = [None] * len(samples)

        start_time = time.perf_counter()
        stream = nullcontext()
        if save_predictions_path is not None:
            path = Path(save_predictions_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open('w', encoding='utf-8')
        with stream as handle, tqdm(total=len(samples), unit='qa', desc=f'{stage}[{trial_id}]') as progress:
            for _frame_id, items in by_frame.items():
                first_sample = items[0][1]
                features, entropy_sum = self._get_frame_features_and_entropy(first_sample, need_entropy=need_entropy)
                if need_entropy:
                    counts_per_view = plan(entropy_sum)

                for start in range(0, len(items), self.batch_size):
                    chunk = items[start:start + self.batch_size]
                    prompts = [tokenize(s.prompt, self.tokenizer, self.preprocess) for _, s in chunk]
                    outputs = generate(
                        self.model,
                        prompts,
                        features,
                        view_counts=counts_per_view,
                        fastv_k=cut,
                        generator=generator,
                        max_new_tokens=self.max_new_tokens,
                    )
                    for (pos, _sample), (tokens, _finished, counts) in zip(chunk, outputs, strict=True):
                        predictions[pos] = self.tokenizer.decode(tokens, skip_special_tokens=True)
                        if benchmark and sum(counts) != budget:
                            raise RuntimeError(f'Expected {budget} visual tokens, got {counts}')
                        retained_counts[pos] = counts
                    if handle is not None:
                        for pos, sample in chunk:
                            row = prediction_row(sample, predictions[pos])
                            counts = retained_counts[pos]
                            row.update(retained_tokens_per_view=counts, retained_tokens=sum(counts))
                            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                        handle.flush()
                    progress.update(len(chunk))
                del features

        elapsed = time.perf_counter() - start_time
        accuracy, task_accuracy, detailed = score_predictions(samples, predictions)
        record = build_trial_record(
            trial_id=trial_id,
            view_importance=view_importance,
            accuracy=accuracy,
            task_accuracy=task_accuracy,
            retained_counts_per_qa=retained_counts,
            elapsed_time=elapsed,
            penalty_weight=0.0 if benchmark else self.penalty_weight,
            cut_layer=cut if prune else 0,
            depth=depth,
            extra={
                'stage': stage, 'use_entropy': need_entropy, 'tfps_seed': self.tfps_seed,
                'token_budget': budget, 'target_pruning_ratio': pruning_ratio if benchmark else None,
                'normalized_view_importance': (
                    [w / sum(view_importance) for w in view_importance] if benchmark else None
                ),
                **(extra or {}),
            },
        )
        return record


def build_frame_and_entropy_cache(
    samples: Sequence[QASample],
    output_dir: Path,
    *,
    model_dir: Path | None = None,
    dataset_dir: Path | None = None,
    save_features: bool = True,
    save_entropy: bool = True,
    device: str = 'cuda:0',
) -> dict:
    """Precompute SigLIP layer-0 DBSCAN entropy (and optionally projected FP16 features) for unique frames."""
    from tqdm import tqdm
    from drivemm_baseline.model import download_model, verify_model
    from drivemm_cache.encoder import VisionEncoder
    from drivemm_cache.images import load_frame
    from drivemm_cache.sources import resolve_model_files
    from maplm_drivemm.data import resolve_file
    from maplm_drivemm.feature_cache import FEATURE_DTYPE, FEATURE_SHAPE

    if not save_features and not save_entropy:
        raise ValueError('Choose features, entropy or both for the cache')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unique_frames: list[QASample] = []
    seen = set()
    for sample in samples:
        if sample.frame_id not in seen:
            seen.add(sample.frame_id)
            unique_frames.append(sample)

    directory = Path(model_dir) if model_dir is not None else (output_dir / 'model')
    if model_dir is None:
        download_model(directory)
    verify_model(directory)
    vision = VisionEncoder.from_files(resolve_model_files(directory), device=device)

    entropies = np.zeros((len(unique_frames), NUM_VIEWS), dtype=np.float32) if save_entropy else None
    feat_memmap = None
    if save_features:
        feat_memmap = np.lib.format.open_memmap(
            output_dir / 'features.npy',
            mode='w+',
            dtype=FEATURE_DTYPE,
            shape=(len(unique_frames), *FEATURE_SHAPE),
        )

    try:
        for i, sample in enumerate(tqdm(unique_frames, desc='Caching visual inputs')):
            paths = {name: resolve_file(name, dataset_dir) for name in sample.images}
            images = load_frame(sample.images, paths)
            try:
                pixels = vision.preprocess(images)
                if save_entropy:
                    projected, entropy_sum = encode_with_entropy(vision, pixels)
                    entropies[i] = entropy_sum
                else:
                    projected = vision.encode(pixels)
                if feat_memmap is not None:
                    feat_memmap[i] = projected.cpu().numpy().astype(FEATURE_DTYPE, copy=False)
            finally:
                for image in images:
                    image.close()
        if feat_memmap is not None:
            feat_memmap.flush()
    finally:
        del feat_memmap

    frame_ids = [s.frame_id for s in unique_frames]
    if save_entropy:
        cache = EntropyCache(frame_ids, entropies, {'image_order': list(unique_frames[0].images)})
        cache.save(output_dir)
    if save_features:
        (output_dir / 'features_manifest.json').write_text(
            json.dumps({'frame_ids': frame_ids, 'shape': [len(frame_ids), *FEATURE_SHAPE]}, indent=2),
            encoding='utf-8',
        )
    return {'num_frames': len(frame_ids), 'output_dir': str(output_dir), 'saved_features': save_features, 'saved_entropy': save_entropy}
