# DriveLM question-token importance

Run notebooks `01_drivelm_question_ablation_reference`, `02_drivelm_question_importance_evaluation`, and `03_drivelm_question_rater_downstream` in that order. Each notebook bundles the shared Python source and has a configuration cell at the top. On Kaggle, enable a GPU and Internet for the pinned checkpoint, annotations, and camera images. The notebooks use one device at a time. Set `IMAGE_ROOT` to the directory containing `nuscenes/samples` to use a local copy of the images.

| Stage | Settings to edit | Outputs |
|---|---|---|
| Reference | `SAMPLE_SIZE`, `SEED`, `STRATIFIED`, `ABLATIONS`, `ABLATION_BATCH_SIZE` | Cohort manifest, baseline and ablated answer loss, signed loss changes, exact question-token positions |
| Evaluation | `REFERENCE_INPUT`, `METHODS`, `LAYERS`, `TOP_PERCENTAGES`, `SHARED_SUPPORT`, bootstrap and plot settings | Per-token scores and ranks, per-question metrics, changes between evaluated layers, agreement between ablation mechanisms, summary CSV and figures |
| Downstream | `SAMPLE_FRACTION`, optional `SAMPLE_SIZE`, `SCORING_LAYER`, `RATER_MASS_CUTOFF`, `VISUAL_KEEP_COUNTS`, `BASELINE_KEEP`, `RANDOM_SEED` | Paired generated answers, query positions, selected visual indices, and a quality and timing summary |

Attach the completed reference with **Add Input** in Kaggle for notebook 02. It accepts an extracted folder, a dataset root, or the exported ZIP. Set the exact path when several references are attached. For notebook 03, attach the Kaggle Model `z332k5/attention-mlp` (Other / default / version 1). By default, it draws 8,408 questions from the full DriveLM test split, stratified by question type. Reuse an output name with identical settings to resume completed questions. Set a new output name after editing a stage's settings.

## Measurement details

- The question span is identified in the native six-camera chat prompt. Question punctuation and object coordinates stay in the span. Teacher forcing averages only the ground-truth answer token NLL. All 384 visual tokens remain available during reference and evaluation.
- Key masking blocks the selected token as an attention key throughout the decoder while retaining its position. Zero embedding replaces its input with zeros. Both share the same baseline. Gradient × Input and Integrated Gradients use the sign of the predicted loss change from removal. IG uses midpoint quadrature along the joint zero-to-input path for the question embeddings.
- TI-Final reads attention from the last prompt token. TI-Incoming averages over later question tokens and stores a null score for the last question token. Shared support uses the positions available to every configured method. Percentages use the original question token count with ceiling rounding, capped by eligible positions. NDCG uses linear gain with negative reference scores clipped to zero. Undefined metrics are reported with their valid question counts. Ties at the Top-K boundary use original token order.
- The downstream main variants use TI-Final layer 20 to find the shortest ranked prefix reaching 84% of the total attention mass on the question tokens. The frozen after2 MLP averages visual probabilities across those raters and the final prompt query, then keeps either 16 or 32 visual tokens. The two baselines keep 32 using the MLP with the final prompt query or seeded uniform sampling without replacement. All variants prune after decoder block 3. TI-Final uses a separate unpruned prefill, which is included in the reported generation-plus-scoring latency.
- The final Notebook 03 cell enriches the summary with the existing PosPrune caption scores and Yes/No accuracy. Set `REPORT_INPUT` to the saved downstream folder or ZIP to compute these metrics from the stored answers. This mode runs without model weights. The shared caption scorer uses Java and `pycocoevalcap`.

## Extend the experiment

Add a named entry to notebook 02's `METHODS` to try a new temperature or attribution configuration. Entries can share a scorer and supply different `params`. To add a new scoring algorithm, register a function in `SCORERS` in `methods.py`. A scorer receives the question's `Scoring` context and returns one score per token or a mapping from one-based decoder layer to score vectors. Declare whether it requires the ground-truth answer. Use `None` for a token with undefined importance.

To add a reference intervention, register a function in `ABLATIONS` in `reference.py`. It receives the prepared example and a batch of token positions, and returns one answer loss per position. Then add the registered name to notebook 01's configuration.

After editing the Python modules, regenerate the three bundled notebooks with `python scripts/build_question_importance_notebooks.py`. For a local Python environment, install `smolvlm_attention/question_importance/requirements.txt` alongside CUDA-compatible PyTorch.
