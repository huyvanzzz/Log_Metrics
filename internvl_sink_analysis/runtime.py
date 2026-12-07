"""T4 x2 launcher, mode resolution, and ZIP export for Visual Attention Sink Fig. 3."""
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json
from .config import validate_options
from .sampling import stratified_subset
from .worker import finalize_and_plot


def resolve_mode(output, mode="auto"):
    if mode not in ("auto", "measure", "plot"):
        raise ValueError("RUN_MODE must be 'auto', 'measure', or 'plot'")
    root = Path(output)
    if mode == "auto":
        return "plot" if (root / "summary.json").exists() else "measure"
    if mode == "plot" and not list(root.glob("shard_*/done.json")):
        raise ValueError("Plot mode requires completed shard results")
    return mode


def prepare_and_launch(
    *,
    output,
    adapter_repo,
    adapter_revision,
    projected_cache_input="",
    base_input="",
    prepared_input="",
    merged_model_input="",
    sample_count=1000,
    calibration_count=128,
    tau=20.0,
    fallback_min_k=4,
    max_sink_ratio=0.15,
    batch_size=4,
):
    """Prepare LoRA merge, stratified subset, and launch 1-2 GPU workers."""
    import torch
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.checkpoint import prepare_model, resolve_adapter, verify_artifact
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.artifacts import resolve_artifacts
    from internvl_benchmark.store import identity

    opts = validate_options(
        sample_count=sample_count,
        calibration_count=calibration_count,
        tau=tau,
        fallback_min_k=fallback_min_k,
        max_sink_ratio=max_sink_ratio,
        batch_size=batch_size,
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)

    cache_dir = find_cache(projected_cache_input)
    artifacts = resolve_artifacts(root / "sources", checkpoint=base_input, prepared_input=prepared_input)
    cache_receipt = validate_analysis_cache(cache_dir, model_identity=artifacts["model_identity"])

    if merged_model_input:
        merged = verify_artifact(merged_model_input)
    else:
        adapter = resolve_adapter(adapter_repo, adapter_revision)
        merged_dir = root / "shared_models" / identity(
            dict(base=artifacts["model_identity"], adapter=adapter["hashes"], commit=adapter["revision"])
        )
        merged = prepare_model(
            artifacts["model_dir"],
            adapter_repo,
            adapter["revision"],
            merged_dir,
            adapter_input=adapter["path"],
        )

    all_rows = prepare_test_inputs(artifacts, cache_receipt)
    eval_rows = stratified_subset(all_rows, opts["sample_count"])
    cal_rows = stratified_subset(all_rows, opts["calibration_count"], seed=42)

    inputs_file = root / "inputs.jsonl"
    cal_file = root / "calibration_inputs.jsonl"
    atomic_jsonl(inputs_file, eval_rows)
    atomic_jsonl(cal_file, cal_rows)

    n_shards = max(1, min(2, torch.cuda.device_count())) if torch.cuda.is_available() else 1
    source_root = str(Path(__file__).resolve().parent.parent)
    worker_env = os.environ.copy()
    worker_env["PYTHONPATH"] = os.pathsep.join(
        [source_root] + ([worker_env["PYTHONPATH"]] if worker_env.get("PYTHONPATH") else [])
    )
    procs = []
    for shard in range(n_shards):
        req = dict(
            shard=shard,
            shards=n_shards,
            output=str(root),
            model_dir=str(merged["path"]),
            cache_receipt=cache_receipt,
            inputs_file=str(inputs_file),
            calibration_file=str(cal_file),
            **opts,
        )
        req_path = root / f"request_shard_{shard}.json"
        atomic_json(req_path, req)
        log_path = root / f"worker_shard_{shard}.log"
        log_f = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "internvl_sink_analysis.worker", "--request", str(req_path)],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=worker_env,
        )
        procs.append((shard, proc, log_f, log_path))

    while any(p.poll() is None for _, p, _, _ in procs):
        time.sleep(10.0)
    for shard, proc, log_f, log_path in procs:
        log_f.close()
        if proc.returncode != 0:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
            raise RuntimeError(f"Shard {shard} failed with exit code {proc.returncode}:\n{tail}")

    return finalize_and_plot(root, tau=opts["tau"])


def package_results_zip(output):
    """Create a lightweight ZIP with figures, summary.json, calibration.json, and predictions."""
    root = Path(output)
    zip_path = root / "visual_sink_fig3_results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ("summary.json", "calibration.json"):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        fig_dir = root / "figures"
        if fig_dir.is_dir():
            for f in sorted(fig_dir.iterdir()):
                if f.is_file():
                    zf.write(f, arcname=f"figures/{f.name}")
        for f in sorted(root.glob("shard_*/predictions_*.jsonl")):
            zf.write(f, arcname=f"{f.parent.name}/{f.name}")
    return zip_path
