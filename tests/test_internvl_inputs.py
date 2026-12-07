import json
from pathlib import Path

import pytest


def test_selection_and_quota_are_stable_and_capped():
    from internvl_benchmark.inputs import random_selection, answer_quota
    assert random_selection('test-3') == random_selection('test-3')
    assert random_selection('test-3') != random_selection('test-4')
    selected = random_selection('test-3')
    assert len(selected) == len(set(selected)) == 64
    assert selected == sorted(selected) and 0 <= selected[0] < selected[-1] < 1536
    tokenize = lambda text, **kw: {'input_ids': list(range(len(text)))}
    assert answer_quota(tokenize, 'hi') == 3
    assert answer_quota(tokenize, 'x' * 600) == 512
    with pytest.raises(ValueError, match='empty'):
        answer_quota(tokenize, '')


def test_prompt_expands_six_images_and_keeps_native_suffix():
    from internvl_benchmark.inputs import render_prompt
    class Conversation:
        roles = ('user', 'assistant')
        def __init__(self): self.messages = []
        def append_message(self, role, value): self.messages.append((role, value))
        def get_prompt(self): return 'system\n' + self.messages[0][1] + '\nassistant\n'
    prompt = render_prompt('what?', lambda: Conversation())
    assert prompt.count('<IMG_CONTEXT>') == 1536
    assert prompt.count('<img>') == prompt.count('</img>') == 6
    assert '<image>' not in prompt
    assert prompt.endswith('what?\nassistant\n')
    assert prompt.index('Front:') < prompt.index('Front-Left:') < prompt.index('Back:')


def test_prepare_preserves_rows_and_reuses_without_tokenization(tmp_path):
    from internvl_benchmark.inputs import prepare_inputs, read_inputs
    cameras = ['Front','Front-Left','Front-Right','Back','Back-Left','Back-Right']
    source = [dict(sample_id=f'test-{i}', eval_id=i, split='test',
                   question=f'q{i}', answer='red', camera_paths={c:f'data/{c}.jpg' for c in cameras}) for i in range(3)]
    path = tmp_path/'test.jsonl'
    path.write_text(''.join(json.dumps(x)+'\n' for x in source), encoding='utf-8')
    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return {'<IMG_CONTEXT>':92546,'<|im_end|>':92542,'</s>':2}[token]
        def __call__(self, text, **kwargs):
            if kwargs.get('add_special_tokens') is False: return {'input_ids':[4,5]}
            return {'input_ids':[1]+[92546]*1536+[9,10]}
    class Conv:
        roles = ('user','assistant')
        def append_message(self,*args): pass
        def get_prompt(self): return '<image>'*6
    target = tmp_path/'inputs.jsonl'
    info = prepare_inputs(path,tmp_path,target,expected_count=3,tokenizer=Tokenizer(),conversation_factory=Conv)
    rows = read_inputs(target)
    assert info['count'] == 3 and info['frame_count'] == 1
    assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in source]
    assert all(r['feature_index']==0 and r['quota']==3 for r in rows)
    assert rows[2]['question']==source[2]['question'] and rows[2]['answer']=='red'
    assert rows[0]['image_positions']==list(range(1,1537))
    class Forbidden:
        def __call__(self,*args,**kwargs): raise AssertionError('retokenized')
    assert prepare_inputs(path,tmp_path,target,expected_count=3,tokenizer=Forbidden(),conversation_factory=Conv)==info
    with target.open('a',encoding='utf-8') as stream: stream.write('{}\n')
    with pytest.raises(ValueError,match='checksum'):
        prepare_inputs(path,tmp_path,target,expected_count=3,tokenizer=Forbidden(),conversation_factory=Conv)


def test_store_rejects_nan_and_has_deterministic_identity(tmp_path):
    from internvl_benchmark.store import atomic_json, read_json, identity, digest
    target = tmp_path/'state.json'
    atomic_json(target, {'a':3})
    before = digest(target)
    with pytest.raises(ValueError): atomic_json(target, {'x':float('nan')})
    assert read_json(target)=={'a':3} and digest(target)==before
    assert identity({'b':1,'a':2})==identity({'a':2,'b':1})


@pytest.mark.parametrize('top_k', [1, 32, 64, 1536])
def test_selection_supports_editable_top_k(top_k):
    from internvl_benchmark.inputs import random_selection
    chosen = random_selection('editable', top_k=top_k)
    assert len(chosen) == len(set(chosen)) == top_k
    assert chosen == sorted(chosen)

@pytest.mark.parametrize('top_k', [True, False, 0, 1537, 3.5, '64'])
def test_selection_rejects_invalid_top_k(top_k):
    from internvl_benchmark.inputs import random_selection
    with pytest.raises(ValueError, match='top_k'):
        random_selection('editable', top_k=top_k)
