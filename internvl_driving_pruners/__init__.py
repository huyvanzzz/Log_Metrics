"""Prune2Drive, MVPruner and MAP visual-token pruning for InternVL2.5-2B (LoRA).

New, self-contained package. It only imports shared helpers (model loading,
projected cache, prompt rendering, scoring) from internvl_benchmark and
internvl_analysis, and never modifies them.
"""
