"""Verified model/cache/prepared-test inputs and native question token mapping.

Reuses internvl_online_pruning.artifacts unchanged: it resolves the pinned merged LoRA model, the projected
cache and the 16,817 prepared questions, and every row it returns carries ``input_ids``, ``image_positions``
(1,536), ``query_position`` (the last prompt token) and ``question_positions``; no row carries a quota.
"""
from internvl_online_pruning.artifacts import (  # noqa: F401
    add_question_positions, assert_execution_receipt, assert_signatures, resolve_inputs, signature)
