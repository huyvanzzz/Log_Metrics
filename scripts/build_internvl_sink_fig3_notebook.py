"""Build the Kaggle T4 x2 notebook for Visual Attention Sink (arXiv:2503.03321 Fig. 3)."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def make_notebook():
    from scripts.build_internvl_analysis_notebooks import setup

    header = setup().replace(
        "OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')",
        "OUTPUT_ROOT = Path('/kaggle/working/internvl_sink_fig3_outputs')",
    )
    header = header.replace(
        "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')",
        "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_sink_analysis')",
    )
    header = header.replace(
        "SOURCE/'internvl_analysis/requirements.txt'",
        "SOURCE/'internvl_topk_benchmark/requirements.txt'",
    )
    header += (
        '\nimport shutil\n'
        'if shutil.which("java") is None:\n'
        '    subprocess.run(["apt-get", "update", "-qq"], check=True)\n'
        '    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n'
    )

    intro = """# InternVL2.5-2B (LoRA): Visual Attention Sink Analysis (arXiv:2503.03321 Fig. 3)

Reproduces the 4 sub-figures of **Figure 3** on **DriveLM** using the fine-tuned **InternVL2.5-2B** LoRA checkpoint on **Kaggle T4 x2**:
- **(a)** Scatter: Sink dimension activation (`max |h[D_sink]|`) vs. last-prompt-token attention weight (`τ = 20` with fallback/cap).
- **(b)** Performance: **BLEU-1..4 & CIDEr** when masking visual sink tokens per layer vs. matched-count random tokens vs. unmasked baseline.
- **(c)** Attention Contribution: Average `||α · V · W_O||₂` of sink tokens vs. random tokens across all 24 layers.
- **(d)** Visual Attention Maps: 6-camera spatial heatmaps with sink tokens (red boxes) vs. without sink tokens.

Edit `ADAPTER_REPO`, `ADAPTER_REVISION`, and `PROJECTED_CACHE_INPUT` in Cell 2, then **Run All** (`T4 x2` + `Internet`).
"""

    cell2 = """
        # 2. Configure checkpoint, cache, stratified sample count, and sink threshold
        ADAPTER_REPO = ''  # REQUIRED: HuggingFace LoRA adapter repo
        ADAPTER_REVISION = ''  # REQUIRED: 40-char commit SHA (or branch)
        PROJECTED_CACHE_INPUT = ''  # Optional: auto-discovered under /kaggle/input if empty
        MERGED_MODEL_INPUT = ''
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        RESUME_FROM = ''  # Optional: path to previous run's internvl_sink_fig3_outputs in /kaggle/input

        SAMPLE_COUNT = 1000  # Stratified subset of DriveLM test (set None for full 16,817)
        CALIBRATION_COUNT = 128
        TAU = 20.0
        FALLBACK_MIN_K = 4
        MAX_SINK_RATIO = 0.15
        BATCH_SIZE = 4
        MAX_WORKERS = 1  # 1 = sequential shards (low CPU RAM); 2 = parallel T4 x2
        RUN_MODE = 'auto'  # 'auto' | 'measure' | 'plot'
        OUTPUT = OUTPUT_ROOT

        if not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token:
                    os.environ['HF_TOKEN'] = token
                del token
            except Exception:
                pass

        from internvl_sink_analysis.runtime import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE)
        print(dict(mode=MODE, sample_count=SAMPLE_COUNT, tau=TAU, batch_size=BATCH_SIZE, output=str(OUTPUT)))
    """

    cell3 = """
        # 3. Run Calibration (D_sink), Metrics (3a/3c/3d), and 3x Generation (3b) on T4 x2
        from internvl_sink_analysis.runtime import prepare_and_launch
        from internvl_sink_analysis.worker import finalize_and_plot

        if MODE == 'measure':
            assert ADAPTER_REPO and ADAPTER_REVISION, 'Set ADAPTER_REPO and ADAPTER_REVISION in Cell 2'
            SUMMARY = prepare_and_launch(
                output=OUTPUT,
                adapter_repo=ADAPTER_REPO,
                adapter_revision=ADAPTER_REVISION,
                projected_cache_input=PROJECTED_CACHE_INPUT,
                base_input=BASE_INPUT,
                prepared_input=PREPARED_INPUT,
                merged_model_input=MERGED_MODEL_INPUT,
                resume_from=RESUME_FROM,
                sample_count=SAMPLE_COUNT,
                calibration_count=CALIBRATION_COUNT,
                tau=TAU,
                fallback_min_k=FALLBACK_MIN_K,
                max_sink_ratio=MAX_SINK_RATIO,
                batch_size=BATCH_SIZE,
                max_workers=MAX_WORKERS,
            )
        else:
            SUMMARY = finalize_and_plot(OUTPUT, tau=TAU)

        print('Metrics summary:', json.dumps(SUMMARY.get('metrics', {}), indent=2))
    """

    cell4 = """
        # 4. Preview generated Figure 3 panels and package downloadable ZIP
        from IPython.display import Image, display
        from internvl_sink_analysis.runtime import package_results_zip

        fig_dir = OUTPUT / 'figures'
        for png in sorted(fig_dir.glob('*.png')):
            print('Displaying:', png.name)
            display(Image(filename=str(png)))

        zip_path = package_results_zip(OUTPUT)
        print('Exported results ZIP:', zip_path)
    """

    cell5 = """
        # 5. Clickable download links for the results ZIP and individual figures
        from IPython.display import FileLink, display

        display(FileLink(str(zip_path.relative_to(Path.cwd())) if zip_path.is_relative_to(Path.cwd()) else str(zip_path)))
        for f in sorted(fig_dir.glob('*')):
            if f.suffix in ('.png', '.pdf'):
                rel = f.relative_to(Path.cwd()) if f.is_relative_to(Path.cwd()) else f
                display(FileLink(str(rel)))
    """

    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
    ]
    for code in (header, cell2, cell3, cell4, cell5):
        src = textwrap.dedent(code).strip()
        ast.parse(src)
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in src.splitlines()]})

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main():
    out = ROOT / "notebooks" / "kaggle_internvl_visual_sink_fig3.ipynb"
    out.write_text(json.dumps(make_notebook(), indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
