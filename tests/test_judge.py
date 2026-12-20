"""The MVPruner-protocol judge, one request at a time, against a fake local server (no network): request body, openai-client retries inside
MVPruner's 3 attempts, dropped questions, resume, outputs in MVPruner's format, extras, secrecy of the key, the fixed samples, command line."""
import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from drivelmm_o1 import judge, judge_prompt as protocol, judge_select
from drivelmm_o1.data import load_samples
from drivelmm_o1.prompt import build_question

KEY = 'sk-SECRET-KEY-12345'


def scores_json(overall=7.0, **override):
    values = {key: 7.0 for key in protocol.METRIC_KEYS}
    values['Overall Score'] = overall
    values.update(override)
    return json.dumps(values)


def reply(content, status=200, headers=None, model='gpt-4o-mini-2024-07-18'):
    body = {'model': model, 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 2000, 'completion_tokens': 150}}
    return status, headers or {}, json.dumps(body)


def error(status, headers=None, message='nope'):
    return status, headers or {}, json.dumps({'error': {'message': message}})


class Server:
    """Answers from a script (list of (status, headers, body) or a function of the payload); the last entry repeats. Records every request."""

    def __init__(self, script):
        self.script, self.requests, self.auth = list(script), [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])).decode('utf-8'))
                outer.requests.append(payload)
                outer.auth.append(self.headers.get('Authorization'))
                entry = outer.script[min(len(outer.requests) - 1, len(outer.script) - 1)]
                status, headers, body = entry(payload) if callable(entry) else entry
                data = body.encode('utf-8')
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = HTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.httpd.server_port}/v1'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def fixtures(count=4):
    """Samples of types 1 (open) and 2 (MCQ), one open question with an empty reference, and a matching selection."""
    samples = []
    for i in range(count):
        qtype = 2 if i % 2 else 1
        final = '' if i == 2 and count >= 4 else (f'B) option {i}' if qtype == 2 else f'answer {i}')
        samples.append(dict(id=f'frame{i}_{qtype}', qtype=qtype, frame=f'frame{i}', question=f'Q{i}?', final_answer=final, is_mcq=qtype == 2))
    steps = {s['id']: (f'steps {i}' if s['final_answer'] else '') for i, s in enumerate(samples)}
    items = [dict(id=s['id'], qtype=s['qtype'], frame=s['frame'], weight=10 + i) for i, s in enumerate(samples) if s['final_answer']]
    selection = {'selection_sha256': 'abc', 'items': items, 'subset_10': [i['id'] for i in judge_select.subset_per_type(items)],
                 'coverage': {'per_type_mean_distance_to_nearest_chosen': {'1': {'pool': 50}, '2': {'pool': 40}}}}
    return samples, steps, selection


class Quiet(judge.Progress):
    def __init__(self):
        super().__init__()
        self.lines = []

    def show(self, text, final=False):
        self.lines.append(text)

    def note(self, text):
        self.lines.append(text)


@pytest.fixture
def setup(tmp_path):
    made = []

    def build(script, count=4, set_name='full', provider='openai', model='gpt-4o-mini', name=None):
        server = Server(script)
        made.append(server)
        samples, steps, selection = fixtures(count)
        run = tmp_path / 'run'
        run.mkdir(exist_ok=True)
        with open(run / 'predictions.jsonl', 'w', encoding='utf-8') as handle:
            for s in samples:
                answer = '**Reasoning Steps**: look.\n**Final Answer**: B) option' if s['is_mcq'] else f'answer to {s["question"]}'
                handle.write(json.dumps({'id': s['id'], 'answer': answer}) + '\n')
        clock = FakeClock()
        client = judge.Client(KEY, server.url, model, extra_body=judge.PROVIDERS[provider]['extra_body'])
        runner = judge.Judge(client, run, set_name, selection, samples, steps=steps, name=name, note='note', rpm=600.0, progress=Quiet(),
                             sleep=clock.sleep, monotonic=clock.monotonic, rng=lambda: 0.0)
        return server, runner, clock, run
    yield build
    for server in made:
        server.close()


def records(runner):
    return judge.read_judgments(runner.dir / 'judgments.jsonl')


def test_full_run_sends_mvpruner_requests_and_writes_mvpruner_files(setup):
    server, runner, clock, run = setup([reply(scores_json(6.5))])
    summary, extra = runner.run()
    assert len(server.requests) == 4 and set(server.auth) == {'Bearer ' + KEY}
    first = server.requests[0]
    sample = runner.samples[0]
    assert first == {'model': 'gpt-4o-mini', 'response_format': protocol.RESPONSE_FORMAT, 'max_tokens': 500, 'temperature': 0.0,
                     'messages': [{'role': 'system', 'content': protocol.SYSTEM_PROMPT},
                                  {'role': 'user', 'content': f'Question: {build_question(sample)}\nGround Truth: **Step-by-Step Reasoning**: steps 0'
                                                              f' **Final Answer**: answer 0\nLLM Response: answer to Q0?'}]}
    rows = json.loads((runner.dir / 'eval.json').read_text(encoding='utf-8'))
    assert [r['id'] for r in rows] == [s['id'] for s in runner.samples]
    assert list(rows[0]) == protocol.METRIC_KEYS + ['id', 'question', 'ground_truth', 'llm_response', 'mcq']
    assert json.loads((runner.dir / 'summary.json').read_text(encoding='utf-8')) == protocol.summarize(rows) == summary
    assert summary['normalized_percent']['Overall Score'] == 65.0 and summary['num_mcq'] == 2 and summary['mcq_accuracy'] == 1.0
    assert (runner.dir / 'eval.csv').read_text(encoding='utf-8').splitlines()[0].startswith('Faithfulness-Step,')
    assert extra['judged'] == 4 and extra['dropped'] == 0 and extra['empty_reference_judged'] == 1
    assert extra['judge_models_returned'] == ['gpt-4o-mini-2024-07-18']
    assert extra['usage']['estimated_cost_usd'] == pytest.approx(4 * (2000 * 0.15 + 150 * 0.60) / 1e6, abs=1e-4)
    for path in runner.dir.iterdir():
        assert KEY not in path.read_text(encoding='utf-8')


def test_openai_client_retries_inside_the_first_attempt(setup):
    """500, 500, then ok: the openai package retries twice itself (0.5 s, 1 s) and MVPruner sees one successful attempt."""
    server, runner, clock, run = setup([error(500), error(500), reply(scores_json())], count=1)
    runner.run()
    record = records(runner)['frame0_1']
    assert record['status'] == 'ok' and record['attempts'] == 1 and len(server.requests) == 3
    assert clock.sleeps == [0.5, 1.0]


def test_server_errors_exhaust_three_attempts_then_the_question_is_dropped(setup):
    server, runner, clock, run = setup([error(503)], count=1)
    summary, extra = runner.run()
    record = records(runner)['frame0_1']
    assert record['status'] == 'dropped' and record['reason'] == 'api' and record['attempts'] == 3
    assert len(server.requests) == 9  # 3 attempts x (1 + 2 retries of the client)
    assert [s for s in clock.sleeps if s >= 2] == [2.0, 4.0]
    assert summary == protocol.summarize([]) and extra['dropped_by_reason'] == {'api': 1, 'parse': 0}


def test_a_rejected_request_is_not_retried_by_the_client_but_by_mvpruner(setup):
    server, runner, clock, run = setup([error(400, message='bad')], count=1)
    runner.run()
    assert len(server.requests) == 3 and clock.sleeps == [2.0, 4.0]
    assert records(runner)['frame0_1']['reason'] == 'api'


def test_retry_after_is_honoured_as_the_openai_client_does(setup):
    server, runner, clock, run = setup([error(429, {'retry-after': '3'}), reply(scores_json())], count=1)
    runner.run()
    assert clock.sleeps == [3.0] and records(runner)['frame0_1']['status'] == 'ok'


def test_an_unreadable_reply_is_dropped_without_a_second_request(setup):
    server, runner, clock, run = setup([reply('not json at all'), reply(scores_json())], count=2)
    summary, extra = runner.run()
    first = records(runner)['frame0_1']
    assert first['status'] == 'dropped' and first['reason'] == 'parse' and first['raw'] == 'not json at all'
    assert len(server.requests) == 2 and summary['num_samples'] == 1
    missing_key = json.loads(scores_json())
    del missing_key['Relevance']
    with pytest.raises(ValueError):
        protocol.parse_score_json(json.dumps(missing_key))


def test_a_run_again_never_resends_judged_or_dropped_questions(setup):
    server, runner, clock, run = setup([reply('bad'), reply(scores_json())], count=3)
    calls = []
    original = runner.judge_one

    def interrupt_on_third(request):
        calls.append(request.id)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return original(request)
    runner.judge_one = interrupt_on_third
    with pytest.raises(judge.StopRun) as stop:
        runner.run()
    assert stop.value.code == 130 and len(records(runner)) == 2
    runner.judge_one = original
    runner.run()
    assert len(server.requests) == 3  # only the interrupted question was sent again
    assert records(runner)['frame0_1']['status'] == 'dropped'


def test_a_refused_key_stops_at_once_and_records_nothing(setup):
    server, runner, clock, run = setup([error(401, message='Incorrect API key provided: ' + KEY)], count=2)
    with pytest.raises(judge.StopRun) as stop:
        runner.run()
    assert stop.value.code == 3 and 'OPENAI_API_KEY' in stop.value.message and KEY not in stop.value.message
    assert len(server.requests) == 1 and not records(runner)


def test_five_questions_failing_in_a_row_stop_the_run(setup):
    server, runner, clock, run = setup([error(500)], count=6)
    with pytest.raises(judge.StopRun) as stop:
        runner.run()
    assert stop.value.code == 5 and len(records(runner)) == 5


def test_other_settings_in_the_same_folder_are_refused(setup):
    server, runner, clock, run = setup([reply(scores_json())], count=1)
    runner.run()
    other = judge.Judge(judge.Client(KEY, server.url, 'gpt-4o-mini', extra_body={'x': 1}), run, 'full', runner.selection, runner.samples,
                        steps=runner.steps, progress=Quiet())
    with pytest.raises(judge.StopRun) as stop:
        other.run()
    assert stop.value.code == 2 and 'extra_body' in stop.value.message


def test_nvidia_adds_only_the_thinking_switch(setup):
    server, runner, clock, run = setup([reply(scores_json())], count=1, provider='nvidia', model='nvidia/x')
    runner.run()
    body = server.requests[0]
    assert body.pop('chat_template_kwargs') == {'enable_thinking': False}
    assert set(body) == {'model', 'messages', 'response_format', 'max_tokens', 'temperature'}


def test_sets_folders_and_estimates(setup):
    server, runner, clock, run = setup([reply(scores_json(8.0))], count=6, set_name='100')
    assert runner.dir.name == '100_gpt-4o-mini'
    assert runner.ids == [i['id'] for i in runner.selection['items']]
    summary, extra = runner.run()
    estimate = extra['estimate_of_the_full_set_percent']
    assert estimate['by_type_share'] == pytest.approx(80.0) and estimate['bootstrap_95ci']['by_type_share'] == [pytest.approx(80.0)] * 2
    ten = judge.Judge(runner.client, run, '10', runner.selection, runner.samples, steps=runner.steps, name='again', progress=Quiet())
    assert ten.ids == runner.selection['subset_10'] and ten.dir.name == '10_gpt-4o-mini_again'
    assert judge.set_ids('full', runner.samples, runner.selection) == [s['id'] for s in runner.samples]


def test_dry_run_writes_the_batch_lines_and_sends_nothing(setup):
    server, runner, clock, run = setup([reply(scores_json())])
    path, count = runner.dry_run()
    lines = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    assert count == 4 and not server.requests
    assert lines[0]['url'] == '/v1/chat/completions' and lines[0]['body']['max_tokens'] == 500


def test_the_stored_samples_of_100_and_10():
    selection = judge_select.load_selection()
    samples = load_samples()
    by_id = {s['id']: s for s in samples}
    items = selection['items']
    assert len(items) == 100 and len({i['frame'] for i in items}) == 100
    assert Counter(i['qtype'] for i in items) == {1: 11, 2: 10, 3: 11, 4: 11, 5: 11, 6: 10, 7: 9, 8: 9, 9: 8, 10: 10}
    assert all(by_id[i['id']]['final_answer'].strip() for i in items) and len(selection['excluded_empty_reference']) == 41
    assert sum(i['weight'] for i in items) == selection['pool'] == 4593
    ten = selection['subset_10']
    assert len(ten) == 10 and {by_id[i]['qtype'] for i in ten} == set(range(1, 11)) and set(ten) <= {i['id'] for i in items}


def test_allocate_is_proportional_and_exact():
    assert judge_select.allocate({1: 50, 2: 30, 3: 20}, 10) == {1: 5, 2: 3, 3: 2}
    assert sum(judge_select.allocate({t: 400 + 13 * t for t in range(1, 11)}, 100).values()) == 100


def test_command_line_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('NVIDIA_API_KEY', raising=False)
    assert judge.main(['--run-dir', str(tmp_path)]) == 2
    assert '--set' in capsys.readouterr().err
    assert judge.main(['--run-dir', str(tmp_path), '--set', '10']) == 2
    assert 'OPENAI_API_KEY' in capsys.readouterr().err
    assert judge.main(['--provider', 'nvidia', '--batch', '--run-dir', str(tmp_path), '--set', '10']) == 2
    assert 'only available with --provider openai' in capsys.readouterr().err
    (tmp_path / 'predictions.jsonl').write_text(json.dumps({'id': load_samples()[0]['id'], 'answer': 'x'}) + '\n', encoding='utf-8')
    assert judge.main(['--run-dir', str(tmp_path), '--set', 'full', '--dry-run']) == 0
    assert '1 requests written' in capsys.readouterr().out
    assert judge.main(['--run-dir', str(tmp_path), '--set', 'full', '--status']) == 0
    assert '0 judged, 0 dropped, 1 to go, of 4634' in capsys.readouterr().out
