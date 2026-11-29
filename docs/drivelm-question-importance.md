# DriveLM question-token importance

Run notebooks `01_drivelm_question_ablation_reference`, `02_drivelm_question_importance_evaluation`, and `03_drivelm_question_rater_downstream` in that order. Each notebook bundles the shared Python source and has a configuration cell at the top. On Kaggle, enable a GPU and Internet for the pinned checkpoint, annotations, and camera images. The notebooks use one device at a time. Set `IMAGE_ROOT` to the directory containing `nuscenes/samples` to use a local copy of the images.

| Stage | Settings to edit | Outputs |
|---|---|---|
| Reference | `SAMPLE_SIZE`, `SEED`, `STRATIFIED`, `ABLATIONS`, `ABLATION_BATCH_SIZE` | Cohort manifest, baseline and ablated answer loss, signed loss changes, exact question-token positions |
| Evaluation | `REFERENCE_INPUT`, `METHODS`, `LAYERS`, `TOP_PERCENTAGES`, `SHARED_SUPPORT`, bootstrap and plot settings | Per-token scores and ranks, per-question metrics, changes between evaluated layers, agreement between ablation mechanisms, summary CSV and figures |
| Downstream | `METHOD`, `SCORING_LAYER`, `SAMPLE_SIZE`, `PRUNE_LAYER`, text rater rule and visual keep budgets | Paired generated answers, picked visual tokens, quality and timing summaries on a frame-disjoint cohort |

Attach the completed artifact with **Add Input** in Kaggle. The notebook detects the stage under its working directory or under `/kaggle/input`. It accepts the extracted folder containing `manifest.json` and `results.json`, a dataset root containing that folder, or the exported ZIP. Set the exact path in the first configuration cell when several artifacts for the same stage are attached. Reuse an output name with identical settings to resume completed questions. Set a new output name after editing a stage's settings. Notebook 02 reuses notebook 01's cohort and reference losses. Notebook 03 requires an explicit method selection and sample size.

## Measurement details

- The question span is identified in the native six-camera chat prompt. Question punctuation and object coordinates stay in the span. Teacher forcing averages only the ground-truth answer token NLL. All 384 visual tokens remain available during reference and evaluation.
- Key masking blocks the selected token as an attention key throughout the decoder while retaining its position. Zero embedding replaces its input with zeros. Both share the same baseline. Gradient × Input and Integrated Gradients use the sign of the predicted loss change from removal. IG uses midpoint quadrature along the joint zero-to-input path for the question embeddings.
- TI-Final reads attention from the last prompt token. TI-Incoming averages over later question tokens and stores a null score for the last question token. Shared support uses the positions available to every configured method. Percentages use the original question token count with ceiling rounding, capped by eligible positions. NDCG uses linear gain with negative reference scores clipped to zero. Undefined metrics are reported with their valid question counts. Ties at the Top-K boundary use original token order.
- The downstream comparison uses mean attention over the selected question raters, matched against final-prompt visual attention at the same pruning layer and visual budgets. The unpruned answer is the third variant. Ground-truth-dependent scorers remain available for evaluation diagnostics. Downstream latency measures generation and, for selected raters, scoring on prepared features. A textual scorer uses a separate prefill when computing its scores.

## Extend the experiment

Add a named entry to notebook 02's `METHODS` to try a new temperature or attribution configuration. Entries can share a scorer and supply different `params`. To add a new scoring algorithm, register a function in `SCORERS` in `methods.py`. A scorer receives the question's `Scoring` context and returns one score per token or a mapping from one-based decoder layer to score vectors. Declare whether it requires the ground-truth answer. Use `None` for a token with undefined importance.

To add a reference intervention, register a function in `ABLATIONS` in `reference.py`. It receives the prepared example and a batch of token positions, and returns one answer loss per position. Then add the registered name to notebook 01's configuration.

After editing the Python modules, regenerate the three bundled notebooks with `python scripts/build_question_importance_notebooks.py`. For a local Python environment, install `smolvlm_attention/question_importance/requirements.txt` alongside CUDA-compatible PyTorch.
