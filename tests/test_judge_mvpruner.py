"""The judge against MVPruner's own code: its evaluation_script.py functions (process_item, evaluate_steps, parse_score_json, summarize,
write_csv) are executed here with a fake OpenAI client and must produce the same requests, rows, summary and CSV as drivelmm_o1.judge on
all 4634 real questions of the run. Skipped when the MVPruner clone or the run is not on this machine."""
import ast
import csv
import hashlib
import io
import json
import os
import re
import time
import types
from pathlib import Path

import pytest

from drivelmm_o1 import judge, judge_prompt as protocol
from drivelmm_o1.data import DATA_DIR, load_samples

MVPRUNER = Path(os.environ.get('MVPRUNER_DIR', 'D:/AD/Repo_code/MVPruner')) / 'drivelmm-o1'
RUN = Path(os.environ.get('DRIVELMM_RUN', 'D:/Downloads/drivelmm_o1_runs/o1l4/full'))
needs_mvpruner = pytest.mark.skipif(not (MVPRUNER / 'evaluation' / 'evaluation_script.py').exists(), reason='MVPruner clone not found')
needs_run = pytest.mark.skipif(not (RUN / 'predictions.jsonl').exists(), reason='run predictions not found')


def _module(path, skip=()):
    """Execute every import, constant, class and function of a file except `skip` (no main(), no openai import)."""
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    body = [node for node in tree.body
            if not (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in skip)
            and not (isinstance(node, (ast.Import, ast.ImportFrom)) and any(a.name in ('openai', 'OpenAI', 'torch', 'torchvision', 'PIL', 'tqdm')
                                                                              or (getattr(node, 'module', '') or '').startswith(('openai', 'torch', 'PIL', 'tqdm', 'transformers'))
                                                                              for a in node.names))
            and not isinstance(node, ast.If)]
    namespace = {'__name__': 'mvpruner_eval'}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace, source


@pytest.fixture(scope='module')
def mv():
    namespace, source = _module(MVPRUNER / 'evaluation' / 'evaluation_script.py', skip=('main', 'build_client', 'parse_args'))
    return namespace, source


def inference_prompt():
    """The `prompt = (...)` string of MVPruner's inference.py main()."""
    source = (MVPRUNER / 'evaluation' / 'inference.py').read_text(encoding='utf-8')
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'prompt':
            return ast.literal_eval(node.value)
    raise AssertionError('prompt not found in inference.py')


def fake_scores(text):
    value = 1 + int(hashlib.sha256(text.encode()).hexdigest()[:4], 16) % 90 / 10
    scores = {key: round(value, 1) for key in protocol.METRIC_KEYS}
    scores['Commonsense'] = scores.pop('Commonsense Reasoning')  # what a reply following the original prompt would say
    return json.dumps(scores)


class FakeOpenAI:
    """client.chat.completions.create(**kwargs) records kwargs and answers fake_scores(user message)."""

    def __init__(self):
        self.calls = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = fake_scores(kwargs['messages'][1]['content'])
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))])


@needs_mvpruner
def test_generated_protocol_is_the_mvpruner_source(mv):
    namespace, source = mv
    raw = (MVPRUNER / 'evaluation' / 'evaluation_script.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == protocol.SOURCE_SHA256
    assert namespace['SYSTEM_PROMPT'] == protocol.SYSTEM_PROMPT and namespace['METRIC_KEYS'] == protocol.METRIC_KEYS
    assert namespace['RESPONSE_FORMAT'] == protocol.RESPONSE_FORMAT and namespace['MCQ_QUESTION_SUFFIXES'] == protocol.MCQ_QUESTION_SUFFIXES
    tree = ast.parse(source)
    theirs = {n.name: ast.get_source_segment(source, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    ours_source = Path(protocol.__file__).read_text(encoding='utf-8')
    for name in ('extract_final_answer', 'extract_options', 'parse_score_json', 'compute_mcq_score', 'summarize'):
        assert theirs[name] in ours_source, name
    # the request settings of evaluate_steps() and the defaults of parse_args()
    assert 'max_tokens=500' in theirs['evaluate_steps'] and 'temperature=0.0' in theirs['evaluate_steps']
    assert 'time.sleep(args.retry_sleep * (attempt + 1))' in theirs['evaluate_steps']
    assert '"--model", default="gpt-4o-mini"' in theirs['parse_args'] and '"--max-retries", type=int, default=3' in theirs['parse_args']
    assert '"--retry-sleep", type=float, default=2.0' in theirs['parse_args']
    assert (protocol.MODEL, protocol.MAX_TOKENS, protocol.TEMPERATURE, protocol.MAX_RETRIES, protocol.RETRY_SLEEP) == ('gpt-4o-mini', 500, 0.0, 3, 2.0)


@needs_mvpruner
def test_question_is_what_mvpruner_inference_writes():
    from drivelmm_o1.prompt import build_question
    prompt = inference_prompt()
    with open(MVPRUNER / 'DriveLMMo1_TEST.jsonl', encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    by_id = {s['id']: s for s in load_samples()}
    for row in rows:
        assert build_question(by_id[row['id']]) == prompt + '\n<image>\n' + row['conversations'][0]['value'].strip()


@needs_mvpruner
@needs_run
def test_every_request_row_summary_and_csv_match_mvpruner_on_the_real_run(mv, tmp_path):
    namespace, _ = mv
    samples = load_samples()
    answers = judge.read_predictions(RUN)
    with open(DATA_DIR / 'DriveLMMo1_TEST.json', encoding='utf-8') as handle:
        dataset = json.load(handle)
    prompt = inference_prompt()
    with open(MVPRUNER / 'DriveLMMo1_TEST.jsonl', encoding='utf-8') as handle:
        questions = {json.loads(line)['id']: json.loads(line)['conversations'][0]['value'].strip() for line in handle}
    # MVPruner's prediction file items, as inference.py writes them
    predictions = [{'question': prompt + '\n<image>\n' + questions[s['id']], 'answer': answers[s['id']], 'id': s['id']} for s in samples]
    valid_ids = {item['idx'] for item in dataset}
    data_dict = {item['idx']: {'image': item.get('image'), 'question': item['question'], 'final_answer': item['final_answer'],
                               'steps': item['steps']} for item in dataset}
    fake = FakeOpenAI()
    args = types.SimpleNamespace(model='gpt-4o-mini', max_retries=3, retry_sleep=2.0)
    theirs = [namespace['process_item'](fake, args, data_dict, valid_ids, item) for item in predictions]
    theirs = [row for row in theirs if row is not None]
    assert len(theirs) == 4634 and len(fake.calls) == 4634

    # our requests: the same bytes as what MVPruner hands to client.chat.completions.create()
    client = judge.Client('k', 'http://127.0.0.1:9/v1', 'gpt-4o-mini')
    requests = judge.build_requests([s['id'] for s in samples], samples, judge.references(), answers)
    for request, call in zip(requests, fake.calls):
        assert json.dumps(client.body(request.question, request.ground_truth, request.llm_response), sort_keys=True) == json.dumps(call, sort_keys=True)

    # our rows, summary and files from the same replies
    records = {}
    for request in requests:
        reply = dict(content=fake_scores(protocol.user_message(request.question, request.ground_truth, request.llm_response)),
                     finish_reason='stop', usage={}, model='gpt-4o-mini')
        records[request.id] = judge.judged_record(request, reply, 1, 'sync')
    ours = judge.eval_rows(requests, records)
    assert ours == theirs
    assert protocol.summarize(ours) == namespace['summarize'](theirs)
    a, b = tmp_path / 'ours.csv', tmp_path / 'theirs.csv'
    judge.write_csv(a, ours)
    namespace['write_csv'](b, theirs)
    assert a.read_bytes() == b.read_bytes()


@needs_mvpruner
def test_parse_and_drop_rules_match_mvpruner(mv):
    namespace, _ = mv
    full = {key: 5.0 for key in protocol.METRIC_KEYS}
    cases = [json.dumps(full), '```json\n' + json.dumps(full) + '\n```', json.dumps({**{k: 4 for k in protocol.METRIC_KEYS if k != 'Commonsense Reasoning'}, 'Commonsense': 3}),
             json.dumps({k: 5 for k in protocol.METRIC_KEYS[:-1]}), 'not json', '', 'Here: ' + json.dumps(full), json.dumps({**full, 'Overall Score': 'high'}),
             json.dumps({**full, 'extra': 1})]
    for content in cases:
        try:
            expected = ('ok', namespace['parse_score_json'](content))
        except Exception as error:
            expected = ('error', type(error).__name__)
        try:
            got = ('ok', protocol.parse_score_json(content))
        except Exception as error:
            got = ('error', type(error).__name__)
        assert got == expected, content


@needs_mvpruner
def test_retry_schedule_matches_mvpruner_evaluate_steps(mv, monkeypatch):
    """Three attempts with 2 s and 4 s pauses, then the question is dropped (process_item returns None)."""
    namespace, _ = mv
    slept = []
    namespace['time'] = types.SimpleNamespace(sleep=slept.append)

    class Failing:
        def __init__(self):
            self.n = 0
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            self.n += 1
            raise RuntimeError('boom')
    failing = Failing()
    args = types.SimpleNamespace(model='gpt-4o-mini', max_retries=3, retry_sleep=2.0)
    with pytest.raises(RuntimeError):
        namespace['evaluate_steps'](failing, args, 'q', 'gt', 'r')
    ours_slept, calls = [], []

    def send():
        calls.append(1)
        raise judge.ApiError('other', 200, 'boom')  # not an HTTP error the openai client retries by itself
    with pytest.raises(judge.ApiError):
        judge.evaluate_steps(send, sleep=ours_slept.append)
    assert failing.n == len(calls) == 3 and slept == ours_slept == [2.0, 4.0]
