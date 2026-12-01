# Final independent LoRA review

Scope: internvl_lora, notebook builder and generated workflows, source setup guard, and LoRA tests, against docs/superpowers/plans/2026-12-01-internvl-lora.md. Existing cleanup and old benchmark changes were excluded. Source was read only; only this review report was written. No GPU or live public-service execution was possible, and the unchanged full CPU suite was not rerun.

## Important: cross-session execution history and logs are not durable or exported

Evidence: internvl_lora/worker.py:70 and :90 append training/validation history only under config.output, which the Colab notebook sets to ephemeral /content/internvl_lora_outputs. worker.py:129 likewise writes the hardware/environment/native-preflight attempt only there. Checkpoint save serializes model/optimizer/scheduler/RNG/training state but none of those logs or execution attempt records. workflow.py:127 returns the new resumed GPU environment only to the notebook; unlike initial calibration, it does not persist that report. workflow.py:176 exports logs only from the current ephemeral output; :178 exports only run.json, initial calibration.json and training_complete.json from Drive, and never includes preflight-*.json.

Concrete failure: run epoch one in Colab session A, save a valid checkpoint, then resume and finish epoch two in a fresh session B (the expressly supported workflow). The resulting ZIP contains only session B optimizer/validation history. Session A losses and throughput, epoch-one validation record, and session A/B worker preflight attempts are absent; Drive initial calibration still describes session A even if B used a different GPU. If the user opens a fresh session solely to export a completed run, the ZIP can contain no training or validation logs at all. This misses the plan's execution provenance across GPU attempts and result ZIP logs requirements; the documentation currently claims GPU changes are recorded.

Suggested fix: persist uniquely identified execution attempts and logs to Drive at checkpoint/epoch boundaries (or append to durable per-attempt files with committed-step metadata); include all attempts in the ZIP. Persist resumed environment/backend validation and include native preflight records. Test a cold session by changing output directories while keeping one Drive run and verify both sessions' records survive/export.

## Other review conclusions

No additional Critical or Important defect established in the inspected happy path, committed sampler cursor, right-padded supervised forward, PEFT restore/evaluation loading, shared feature cache commits, or notebook approval/Run All flow. Pinned native _init_rope return behavior was treated as verified per review brief. Existing CPU tests provide useful coverage but cannot establish production fused kernels, full-corpus tokenizer success, actual GPU memory fit, or live Kaggle upload/download behavior. Those remain explicit runtime verification boundaries.

## Follow-up: resolved

Reviewed updated worker.execute_training and workflow.zip_training_results only. Each worker attempt now persists its environment, approved profile, source identity, resume source and latest native-preflight result on Drive. Training/validation logs are per-attempt local files; checkpoint/finalization sync creates immutable Drive delta segments with checksum completion markers. ZIP collects and verifies all completed segments across attempts, so cold-session history survives and is included. This addresses the Important finding above. No new Important issue established in this targeted re-review. The reported four targeted worker/workflow tests passed according to the implementing agent; this reviewer did not rerun them.
