"""Per-sample token positions for the pruning session, from a `drivelmm_o1.runner.Engine.encode` entry.

Prompt layout (drivelmm_o1/prompt.py): ... <img> <IMG_CONTEXT> x 1536 </img> \\n QUESTION <|im_end|> \\n <|im_start|>assistant \\n

  image_positions    : the 1,536 <IMG_CONTEXT> positions (view = index // 256, camera order of the cache)
  question_positions : the WHOLE question, from the token after the \\n that follows </img> up to (excluding) <|im_end|>,
                       for both MVPruner stages (user decision; replaces MVPruner's own span)
  query_position     : the last prompt token (the \\n after <|im_start|>assistant), FastV's query

Note on MVPruner's own span (drivelmm-o1/modeling/modeling_internvl_chat.py:38-44): it counts the stand-alone \\n token
(id 364) from the end of the prompt. Inside the questions most line breaks are merged into other tokens ('.\\n' id 756,
'▁\\n' id 848), so on the test split the original span differs from the whole question on 1,993 questions (types 2-5:
the option lines A..F without the question stem, median 73% of the question tokens) and equals it on the other 2,641
(type 8 and every non-MCQ question). Checked with the real tokenizer on 2026-12-23.
"""
NEWLINE_ID = 364


def positions(entry, eos_id, newline_id=NEWLINE_ID):
    ids, span = [int(t) for t in entry['ids']], entry['span']
    if span['length'] != len(ids):
        raise ValueError('span does not belong to these ids')
    start = span['text_start']
    if start >= len(ids) or ids[start] != newline_id:
        raise ValueError('expected a \\n token right after </img>')
    rest = [i for i in range(start + 1, len(ids)) if ids[i] == eos_id]
    if len(rest) != 1:
        raise ValueError(f'expected exactly one <|im_end|> after the question, found {len(rest)}')
    question = list(range(start + 1, rest[0]))
    if not question:
        raise ValueError('empty question span')
    if ids[-1] != newline_id or len(ids) - 1 <= rest[0]:
        raise ValueError('the prompt must end with the \\n after <|im_start|>assistant')
    return dict(image_positions=list(range(span['image_start'], span['image_end'])), question_positions=question,
                query_position=len(ids) - 1)
