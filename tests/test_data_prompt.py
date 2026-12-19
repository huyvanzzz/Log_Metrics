import collections

import pytest

from drivelmm_o1 import data, prompt


def test_split_is_the_mvpruner_release():
    samples = data.load_samples()
    assert len(samples) == 4634
    assert len({s['frame'] for s in samples}) == 539
    assert len({p for s in samples for p in s['images']}) == 3234
    assert sum(s['is_mcq'] for s in samples) == 2391
    assert collections.Counter(s['qtype'] for s in samples) == {1: 521, 2: 479, 3: 497, 4: 502, 5: 515, 6: 483, 7: 405, 8: 398, 9: 387, 10: 447}
    assert all(len(s['images']) == 6 for s in samples)


def test_hash_mismatch_is_refused(tmp_path):
    for name in (data.JSONL_NAME, data.META_NAME):
        (tmp_path / name).write_text('x', encoding='utf-8')
    with pytest.raises(ValueError, match='sha256'):
        data.load_samples(tmp_path)


def test_stratified_subset_covers_every_type():
    samples = data.load_samples()
    subset = data.stratified_subset(samples, 15)
    assert len(subset) == 150
    assert collections.Counter(s['qtype'] for s in subset) == {t: 15 for t in range(1, 11)}
    assert [s['id'] for s in subset] == [s['id'] for s in samples if s['id'] in {x['id'] for x in subset}]


def test_every_prompt_has_1536_image_tokens_and_the_span_after_img_end(tokenizer):
    samples = data.load_samples()
    for sample in samples:
        query, eos = prompt.build_query(prompt.build_question(sample))
        ids = tokenizer(query)['input_ids']
        span = prompt.spans(ids)
        assert span['image_end'] - span['image_start'] == 1536
        assert ids[span['text_start']] == 364                      # the '\n' right after </img>
        tail = tokenizer.decode(ids[span['text_start']:]).replace(' \n', '\n')   # sentencepiece decode inserts a space before '\n'
        assert tail.startswith('\n' + sample['question'].split('\n')[0][:20])
        assert tail.endswith('<|im_end|>\n<|im_start|>assistant\n')
    assert eos == '<|im_end|>'


def test_spans_rejects_broken_layouts():
    good = [1, 92544] + [92546] * 1536 + [92545, 364, 5]
    assert prompt.spans(good)['text_start'] == len(good) - 2
    with pytest.raises(ValueError):
        prompt.spans([1] + [92546] * 1535 + [92545, 5])
    with pytest.raises(ValueError):
        prompt.spans(good + [92545])
