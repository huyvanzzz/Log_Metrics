"""Rows of the labelled table as measurement inputs: the same native prompt as the official-test export, tokenized per batch."""
import numpy as np
from internvl_benchmark.cache import CAMERAS, frame_key
from .config import IMAGE_TOKEN_ID, VISUAL_TOKENS


def label_rows(records, cache_index, prompt_lengths):
    """One light row per table record, in table order. `prompt_lengths[question]` comes from the preparation's own tokenization
    (`internvl_router.prepare.question_rows`); the worker checks its tokenization against it."""
    rows = []
    for i, record in enumerate(records):
        paths = record['camera_paths']
        if record['index'] != i or set(paths) != set(CAMERAS):
            raise ValueError(f'Table row {i}: unexpected index or cameras')
        key = frame_key(paths)
        if key != record['frame_key']:
            raise ValueError(f'Table row {i}: frame key differs from the cache key')
        if key not in cache_index:
            raise ValueError(f'Table row {i}: its frame is not in the projected cache')
        rows.append(dict(sample_id=f'router-{i:05d}', eval_id=i, question=record['question'], answer=record['answer'], camera_paths=paths,
                         feature_key=key, feature_index=int(cache_index[key]), prompt_length=int(prompt_lengths[record['question']])))
    return rows


def tokenize_row(row, tokenizer, render):
    """The fields `internvl_analysis.inputs.tokenize_rows` adds for one row (same prompt, same checks), without its progress bar and
    its requirement that `eval_id` equal the position in one list. The test suite compares the two."""
    ids = list(map(int, tokenizer(render(row['question']), add_special_tokens=True, truncation=False)['input_ids']))
    positions = [j for j, value in enumerate(ids) if value == IMAGE_TOKEN_ID]
    if len(positions) != VISUAL_TOKENS or not ids or positions[-1] == len(ids) - 1:
        raise ValueError('Native image/query positions invalid')
    if row.get('prompt_length') is not None and row['prompt_length'] != len(ids):
        raise ValueError(f'{row["sample_id"]}: prompt length {len(ids)} differs from the preparation ({row["prompt_length"]})')
    return dict(row, row_index=row['eval_id'], input_ids=ids, image_positions=positions, prompt_length=len(ids), query_position=len(ids) - 1,
                query_id=ids[-1], query_token=tokenizer.decode(ids[-1:]), image_token_id=IMAGE_TOKEN_ID)


def load_tokenizer(model_dir):
    """The native tokenizer and prompt renderer of the merged model directory (special ids checked as the analysis does)."""
    from transformers import AutoTokenizer
    from internvl_benchmark.inputs import conversation_factory, render_prompt
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, use_fast=False, local_files_only=True)
    for token, value in (('<IMG_CONTEXT>', IMAGE_TOKEN_ID), ('<|im_end|>', 92542), ('</s>', 2)):
        if tokenizer.convert_tokens_to_ids(token) != value:
            raise ValueError('Native tokenizer special IDs changed')
    factory = conversation_factory(model_dir)
    return tokenizer, (lambda question: render_prompt(question, factory))


def verify_indices(count, total):
    """`count` evenly spread, distinct row positions of the `total` official-test rows."""
    if not 1 <= count <= total:
        raise ValueError('verify count must be between 1 and the number of test rows')
    return np.unique(np.linspace(0, total - 1, count).round().astype(np.int64)).tolist()
