"""The Batch API path of the MVPruner-protocol judge against a fake local OpenAI (files, batches, chat): the same request bodies and results
as one-at-a-time judging, batches of --chunk sent one after another, MVPruner's 3 attempts per question, dropped questions, resume after
Ctrl-C, expired batches, rejected batches, status/cancel, the probe and the command line."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from drivelmm_o1 import judge, judge_batch, judge_prompt as protocol

from .test_judge import KEY, FakeClock, Quiet, fixtures


def scores_for(body):
    value = 1 + sum(map(ord, body['messages'][1]['content'])) % 90 / 10
    values = {key: round(value, 1) for key in protocol.METRIC_KEYS}
    return json.dumps(values)


def completion(body, content=None):
    return {'model': 'gpt-4o-mini-2024-07-18', 'usage': {'prompt_tokens': 2000, 'completion_tokens': 150},
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': scores_for(body) if content is None else content}, 'finish_reason': 'stop'}]}


class FakeOpenAI:
    """`behaviour(body, attempt)` -> 'ok' | 'error' | 'bad_json' | 'skip' (not reached) for a batch line; statuses: what GET answers in turn."""

    def __init__(self, behaviour=None, statuses=('validating', 'in_progress', 'completed'), final=None, fail_batch=None):
        self.behaviour = behaviour or (lambda body, attempt: 'ok')
        self.statuses, self.final, self.fail_batch = list(statuses), final, fail_batch
        self.files, self.batches, self.chat, self.cancelled, self.auth, self.seen = {}, {}, [], [], set(), {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body, raw=False):
                data = body if raw else json.dumps(body).encode('utf-8')
                self.send_response(status)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                outer.auth.add(self.headers.get('Authorization'))
                raw = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                if self.path == '/v1/chat/completions':
                    body = json.loads(raw.decode('utf-8'))
                    outer.chat.append(body)
                    self._send(200, completion(body))
                elif self.path == '/v1/files':
                    boundary = re.search(r'boundary=(\S+)', self.headers['Content-Type']).group(1).encode()
                    part = [p for p in raw.split(b'--' + boundary) if b'name="file"' in p][0]
                    file_id = f'file-{len(outer.files) + 1}'
                    outer.files[file_id] = part.split(b'\r\n\r\n', 1)[1].rsplit(b'\r\n', 1)[0]
                    self._send(200, {'id': file_id})
                elif self.path == '/v1/batches':
                    request = json.loads(raw.decode('utf-8'))
                    batch_id = f'batch_{len(outer.batches) + 1}'
                    outer.batches[batch_id] = {'input': request['input_file_id'], 'polls': 0}
                    self._send(200, {'id': batch_id, 'status': 'validating'})
                elif self.path.endswith('/cancel'):
                    outer.cancelled.append(self.path.split('/')[3])
                    self._send(200, {'status': 'cancelling'})

            def do_GET(self):
                outer.auth.add(self.headers.get('Authorization'))
                if self.path.startswith('/v1/batches/'):
                    self._send(200, outer.view(self.path.split('/')[3]))
                else:
                    self._send(200, outer.files[self.path.split('/')[3]], raw=True)

        self.httpd = HTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.httpd.server_port}/v1'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def lines_of(self, batch_id):
        return [json.loads(x) for x in self.files[self.batches[batch_id]['input']].decode('utf-8').split('\n') if x.strip()]

    def view(self, batch_id):
        batch = self.batches[batch_id]
        status = self.statuses[min(batch['polls'], len(self.statuses) - 1)]
        batch['polls'] += 1
        if self.fail_batch:
            return {'id': batch_id, 'status': 'failed', 'errors': {'data': [{'code': 'token_limit_exceeded', 'message': self.fail_batch}]}}
        if status != 'completed':
            return {'id': batch_id, 'status': status, 'request_counts': {'total': 3, 'completed': 0, 'failed': 0}}
        final = self.final or 'completed'
        if 'output' not in batch:
            out, err = [], []
            for line in reversed(self.lines_of(batch_id)):  # results come back in another order
                key = line['body']['messages'][1]['content']
                attempt = self.seen.get(key, 0) + 1
                self.seen[key] = attempt
                what = self.behaviour(line['body'], attempt)
                if what == 'skip':
                    continue
                if what == 'error':
                    err.append({'custom_id': line['custom_id'], 'response': {'status_code': 500, 'body': {'error': {'message': 'boom'}}}, 'error': None})
                else:
                    content = 'not json' if what == 'bad_json' else None
                    out.append({'custom_id': line['custom_id'], 'response': {'status_code': 200, 'body': completion(line['body'], content)}, 'error': None})
            batch['output'] = f'file-out-{batch_id}'
            self.files[batch['output']] = ''.join(json.dumps(x) + '\n' for x in out).encode('utf-8')
            if err:
                batch['error'] = f'file-err-{batch_id}'
                self.files[batch['error']] = ''.join(json.dumps(x) + '\n' for x in err).encode('utf-8')
        return {'id': batch_id, 'status': final, 'output_file_id': batch['output'], 'error_file_id': batch.get('error'),
                'request_counts': {'total': 3, 'completed': 3, 'failed': 0}}


@pytest.fixture
def setup(tmp_path):
    made = []

    def build(count=4, chunk=1000, **server_kw):
        server = FakeOpenAI(**server_kw)
        made.append(server)
        samples, steps, selection = fixtures(count)
        run = tmp_path / 'run'
        run.mkdir(exist_ok=True)
        with open(run / 'predictions.jsonl', 'w', encoding='utf-8') as handle:
            for s in samples:
                handle.write(json.dumps({'id': s['id'], 'answer': f'answer to {s["question"]}'}) + '\n')
        clock = FakeClock()
        client = judge.Client(KEY, server.url, 'gpt-4o-mini')

        def make(name):
            return judge.Judge(client, run, 'full', selection, samples, steps=steps, name=name, note='note', rpm=600.0, progress=Quiet(),
                               sleep=clock.sleep, monotonic=clock.monotonic, rng=lambda: 0.0)
        batch = judge_batch.BatchJudge(make('batch'), chunk=chunk, poll_seconds=1.0)
        return server, batch, make('sync'), clock, run
    yield build
    for server in made:
        server.close()


def records(runner):
    return judge.read_judgments(runner.dir / 'judgments.jsonl')


def test_batch_and_one_at_a_time_give_identical_requests_and_files(setup):
    server, batch, sync, clock, run = setup(count=4)
    sync_summary, _ = sync.run()
    batch_summary, extra = batch.run()
    assert batch_summary == sync_summary
    assert sorted(json.dumps(line['body'], sort_keys=True) for line in server.lines_of('batch_1')) == \
        sorted(json.dumps(body, sort_keys=True) for body in server.chat)
    for name in ('eval.json', 'eval.csv', 'summary.json'):
        assert (batch.judge.dir / name).read_bytes() == (sync.dir / name).read_bytes()
    assert {r['via'] for r in records(batch.judge).values()} == {'batch'}
    assert extra['usage']['estimated_cost_usd'] == pytest.approx(4 * (2000 * 0.15 + 150 * 0.60) / 2e6, abs=1e-4)


def test_batches_of_chunk_are_sent_one_after_another(setup):
    server, batch, sync, clock, run = setup(count=5, chunk=2)
    batch.run()
    assert [len(server.lines_of(b)) for b in sorted(server.batches)] == [2, 2, 1]
    assert len(records(batch.judge)) == 5


def test_a_failed_line_is_retried_up_to_three_attempts_and_an_unreadable_one_dropped(setup):
    def behaviour(body, attempt):
        text = body['messages'][1]['content']
        if 'answer to Q0?' in text:
            return 'error' if attempt == 1 else 'ok'  # fails once, then answers
        if 'answer to Q1?' in text:
            return 'error'  # always fails
        if 'answer to Q3?' in text:
            return 'bad_json'
        return 'ok'
    server, batch, sync, clock, run = setup(count=4, behaviour=behaviour)
    summary, extra = batch.run()
    got = records(batch.judge)
    assert got['frame0_1']['status'] == 'ok' and got['frame0_1']['attempts'] == 2
    assert got['frame1_2']['status'] == 'dropped' and got['frame1_2']['reason'] == 'api' and got['frame1_2']['attempts'] == 3
    assert got['frame3_2']['status'] == 'dropped' and got['frame3_2']['reason'] == 'parse'
    assert len(server.batches) == 3 and summary['num_samples'] == 2
    assert extra['dropped_by_reason'] == {'api': 1, 'parse': 1}
    batch.run()
    assert len(server.batches) == 3  # dropped questions are never sent again


def test_ctrl_c_while_waiting_then_the_same_command_collects_without_a_new_batch(setup):
    server, batch, sync, clock, run = setup(count=3, statuses=('validating', 'in_progress', 'in_progress', 'completed'))
    calls = []

    def interrupting(seconds):
        calls.append(seconds)
        if len(calls) == 2:
            raise KeyboardInterrupt
        clock.sleep(seconds)
    batch.sleep = interrupting
    with pytest.raises(judge.StopRun) as stop:
        batch.run()
    assert stop.value.code == 130 and len(server.batches) == 1 and not records(batch.judge)
    batch.sleep = clock.sleep
    summary, _ = batch.run()
    assert len(server.batches) == 1 and summary['num_samples'] == 3


def test_questions_an_expired_batch_did_not_reach_are_sent_again_without_counting(setup):
    def behaviour(body, attempt):
        return 'skip' if 'answer to Q1?' in body['messages'][1]['content'] and attempt == 1 else 'ok'
    server, batch, sync, clock, run = setup(count=3, behaviour=behaviour, final='expired')
    batch.run()
    got = records(batch.judge)
    assert len(server.batches) == 2 and got['frame1_2']['status'] == 'ok' and got['frame1_2']['attempts'] == 1


def test_a_rejected_batch_stops_with_the_reason(setup):
    server, batch, sync, clock, run = setup(count=2, fail_batch='Enqueued token limit reached for gpt-4o-mini')
    with pytest.raises(judge.StopRun) as stop:
        batch.run()
    assert stop.value.code == 2 and 'smaller --chunk' in stop.value.message and not records(batch.judge)


def test_status_and_cancel(setup, capsys):
    server, batch, sync, clock, run = setup(count=2, statuses=('in_progress',))
    calls = []

    def stop_soon(seconds):
        calls.append(seconds)
        if len(calls) == 2:
            raise KeyboardInterrupt
    batch.sleep = stop_soon
    with pytest.raises(judge.StopRun):
        batch.run()
    batch.show_status()
    assert 'batch_1' in capsys.readouterr().out
    batch.cancel()
    assert server.cancelled == ['batch_1'] and 'cancel requested' in capsys.readouterr().out


def test_probe_batch(setup):
    server, batch, sync, clock, run = setup(count=1)
    lines = []
    assert judge_batch.probe_batch(batch.client, out=lines.append, sleep=clock.sleep, monotonic=clock.monotonic, poll=1.0)
    assert lines[-1].startswith('OK') and len(server.lines_of('batch_1')) == 2
    server2, batch2, *_ = setup(count=1, fail_batch='unsupported')
    lines2 = []
    assert not judge_batch.probe_batch(batch2.client, out=lines2.append, sleep=clock.sleep, monotonic=clock.monotonic, poll=1.0)
    assert any('REJECTED' in line for line in lines2)


def test_command_line_batch_end_to_end(tmp_path, monkeypatch, capsys):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.judge_select import load_selection
    ten = load_selection()['subset_10']
    run = tmp_path / 'run'
    run.mkdir()
    with open(run / 'predictions.jsonl', 'w', encoding='utf-8') as handle:
        for sample in load_samples():
            if sample['id'] in ten:
                handle.write(json.dumps({'id': sample['id'], 'answer': f'**Final Answer**: something {sample["id"][-4:]}'}) + '\n')
    server = FakeOpenAI()
    try:
        monkeypatch.setenv('OPENAI_API_KEY', KEY)
        common = ['--run-dir', str(run), '--set', '10', '--base-url', server.url]
        assert judge.main(common + ['--batch', '--poll-seconds', '0.01']) == 0
        out = capsys.readouterr().out
        assert 'Overall Score:' in out and 'judged 10 of 10' in out
        assert judge.main(common + ['--out-name', 'sync', '--rpm', '600']) == 0
        a = json.loads((judge.judge_dir(run, '10', 'gpt-4o-mini') / 'summary.json').read_text(encoding='utf-8'))
        b = json.loads((judge.judge_dir(run, '10', 'gpt-4o-mini', 'sync') / 'summary.json').read_text(encoding='utf-8'))
        assert a == b and a['num_samples'] == 10
        assert judge.main(common + ['--batch-status']) == 0
    finally:
        server.close()
