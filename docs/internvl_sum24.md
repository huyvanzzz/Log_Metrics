# Sum24 checks on Kaggle

Use `notebooks/kaggle_internvl_sum24_checks.ipynb`. Push the source branch before
running Cell 1, enable Internet and two GPUs, and attach the unpacked complete
prompt-attention measurement and compatible projected cache. Set their paths in
Cell 2. Model and LoRA provenance are discovered from the prompt measurement;
there are no separate adapter settings. Optional merged-model, base and prepared
inputs can avoid fetching those artifacts. A private artifact can use the Kaggle
secret `HF_TOKEN`.

Run all 12 code cells in order. Cell 3 reduces all 24 prompt-attention layers on
CPU, without loading GPU/cache payloads or contacting Hugging Face. It creates
the `prompt` artifact without remeasuring prompt attention. Probing does compute
new replay attention for generated content and exact object phrases.
Cells 4–6 prepare and run persistent GPU workers. GPU0 probes 1291 samples and
GPU1 probes 1290. Both finish probing before GPU0 starts the Sum24 Top-K benchmark
and GPU1 starts base. Each benchmark processes the full 16817-example test set
with the same LoRA and greedy natural-EOS decoding, capped at 512 tokens.
Probing caps greedy generation at 64 tokens and uses K32 top, bottom and three
random controls across ten conditions, plus exact-bbox Sum24 localization.

Default Top-K is 64 (valid range 1–1536), with batch 8 per GPU. The selected batch
is fixed: OOM stops the run. Select a batch appropriate for the available memory;
this workflow does not guarantee that any particular Kaggle GPU fits. Use a new
output directory when changing K or batch.

`auto` starts measurement or resumes partial work and switches to report when
numeric results are complete. `measure` starts measurement, `resume` continues
the saved run, and `report` uses completed results. Preserve the whole output
directory for resume, including journals and manifests. Interrupting Cell 6 does
not stop background workers; rerun it to reconnect. Cell 1 guards source updates
while workers are running.

Outputs live under `/kaggle/working/internvl_sum24_outputs`: `prompt`, `probing`,
`benchmark/top_k`, `benchmark/base`, and `figures`. Cells 7–12 finalize coverage,
score, plot and bundle results. For completed reports, run Cells 1–2 and 7–12;
external model, projected cache and source prompt inputs are unnecessary.
`IMAGE_INPUT` is optional for the localization montage. The last cell links the
ZIP, score summaries and reduced attention artifact. Keep the full output for
partial resume; a completed-result ZIP is not a replacement for active journals.

Regenerate the output-free notebook with
`python -m scripts.build_internvl_sum24_notebook`.
