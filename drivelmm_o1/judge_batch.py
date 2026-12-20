"""OpenAI Batch API path of the MVPruner-protocol judge: the same request bodies as one-at-a-time judging, sent as batches.

Batches of --chunk requests are sent one after another (so the queue limit of the account is not exceeded). The batch ids are kept in
<results>/judge/<run>/<set>_<model>/batch.json: Ctrl-C leaves a batch running at OpenAI and the same command collects it later.
Per question, as MVPruner: an API failure (an error line, a non-200 answer) counts as one attempt and the question goes into the next batch,
up to 3 attempts, then it is dropped; an unreadable reply is dropped at once. A question that a batch did not reach (expired, cancelled)
was never answered: it is sent again and does not count as an attempt.
"""
import functools
import json
import time

from . import judge_prompt as protocol
from .judge import (ApiError, StopRun, _clock, append_line, completion_reply, failed_record, judged_record, probe_body, read_judgments,
                    write_outputs)
from .files import write_json

FINAL_STATUSES = ('completed', 'failed', 'expired', 'cancelled')
TRANSIENT_POLL_ERRORS = 5


def guarded(method):
    """A refused key becomes StopRun(3); a rejected request StopRun(2)."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except ApiError as error:
            client = self.client
            if error.kind == 'auth':
                raise StopRun(3, f'the API refused the key (HTTP {error.status}): check {client.key_env} and that the key is active') from None
            if error.kind == 'bad_request':
                raise StopRun(2, f'the API rejected the request (HTTP {error.status}): {error.body[:300]}') from None
            raise
    return wrapper


def _line_error(line):
    response = line.get('response') or {}
    if line.get('error'):
        error = line['error']
        return f'{error.get("code")}: {error.get("message")}'
    if response.get('status_code') != 200:
        body = response.get('body') or {}
        message = (body.get('error') or {}).get('message') if isinstance(body, dict) else str(body)
        return f'HTTP {response.get("status_code")}: {message}'
    return None


class BatchJudge:
    def __init__(self, judge, chunk=1000, poll_seconds=30.0, sleep=None, monotonic=None):
        self.judge, self.client = judge, judge.client
        self.chunk, self.poll_seconds = chunk, poll_seconds
        self.sleep = sleep or judge.sleep
        self.monotonic = monotonic or judge.monotonic
        self.progress = judge.progress
        self.state_path = judge.dir / 'batch.json'

    # -- state
    def _state(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding='utf-8'))
        return {'batches': [], 'api_failures': {}}

    def _save(self, state):
        write_json(self.state_path, state)

    # -- one batch
    def _submit(self, state, requests):
        lines, mapping = [], {}
        for n, request in enumerate(requests):
            custom_id = f'q{len(state["batches"])}_{n}'
            mapping[custom_id] = request.id
            lines.append({'custom_id': custom_id, 'method': 'POST', 'url': '/v1/chat/completions',
                          'body': self.client.body(request.question, request.ground_truth, request.llm_response)})
        file_id = self.client.upload_batch_file(lines, name=f'{self.judge.dir.name}_{len(state["batches"])}.jsonl')
        batch = self.client.create_batch(file_id, metadata={'purpose': 'drivelmm-o1 judge (MVPruner protocol)', 'set': self.judge.set_name})
        entry = dict(id=batch['id'], file_id=file_id, created=time.strftime('%Y-%m-%d %H:%M:%S'), mapping=mapping, status=batch.get('status'),
                     finished=False)
        state['batches'].append(entry)
        self._save(state)
        self.progress.note(f'batch {entry["id"]} created with {len(lines)} requests ({entry["status"]})')
        return entry

    def _wait(self, state, entry):
        started, errors = self.monotonic(), 0
        while True:
            try:
                batch = self.client.get_batch(entry['id'])
                errors = 0
            except ApiError as error:
                if error.kind == 'auth':
                    raise
                errors += 1
                if errors >= TRANSIENT_POLL_ERRORS:
                    raise StopRun(5, f'could not read the batch status {errors} times ({error.kind} {error.status}); the batch keeps running '
                                     'at OpenAI: run the same command later') from None
                self.sleep(self.poll_seconds)
                continue
            entry['status'] = batch.get('status')
            counts = batch.get('request_counts') or {}
            self.progress.show(f'batch {entry["id"][-8:]} {entry["status"]} | completed {counts.get("completed", 0)}/{counts.get("total", "?")}'
                               f' failed {counts.get("failed", 0)} | {_clock(self.monotonic() - started)}', final=entry['status'] in FINAL_STATUSES)
            if entry['status'] in FINAL_STATUSES:
                self._save(state)
                return batch
            self.sleep(self.poll_seconds)

    def _collect(self, state, entry, batch, requests_by_id):
        """Write a record for every answered question; count API failures; leave questions the batch did not reach."""
        if batch.get('status') == 'failed':
            entry['finished'] = True
            self._save(state)
            errors = (batch.get('errors') or {}).get('data') or []
            text = '; '.join(f'{e.get("code")}: {e.get("message")}' for e in errors) or 'no reason given'
            hint = ' (the account\'s batch queue is full: use a smaller --chunk)' if 'token' in text.lower() or 'limit' in text.lower() else ''
            raise StopRun(2, f'OpenAI rejected batch {entry["id"]}: {text}{hint}. Nothing of it was judged; run again to resend.')
        lines = []
        for key in ('output_file_id', 'error_file_id'):
            if batch.get(key):
                lines.extend(self.client.file_lines(batch[key]))
        path = self.judge.dir / 'judgments.jsonl'
        done = read_judgments(path)
        failures = state.setdefault('api_failures', {})
        for line in lines:
            sample_id = entry['mapping'].get(line.get('custom_id'))
            if sample_id is None or sample_id in done:
                continue
            request = requests_by_id[sample_id]
            attempts = failures.get(sample_id, 0) + 1
            problem = _line_error(line)
            if problem is None:
                try:
                    reply = completion_reply(line['response']['body'])
                except ApiError as error:
                    problem = f'{error.kind} {error.status}: {error.body[:200]}'
                else:
                    record = judged_record(request, reply, attempts, 'batch')
                    append_line(path, record)
                    done[sample_id] = record
                    continue
            failures[sample_id] = attempts
            if attempts >= protocol.MAX_RETRIES:
                record = failed_record(request, ApiError('batch', None, problem), attempts, 'batch')
                append_line(path, record)
                done[sample_id] = record
        entry['finished'] = True
        entry['collected'] = len(lines)
        self._save(state)

    # -- commands
    @guarded
    def run(self):
        self.judge.open()
        requests = self.judge.requests()
        by_id = {r.id: r for r in requests}
        state = self._state()
        try:
            while True:
                for entry in state['batches']:
                    if not entry['finished']:
                        batch = self._wait(state, entry)
                        self._collect(state, entry, batch, by_id)
                done = read_judgments(self.judge.dir / 'judgments.jsonl')
                pending = [r for r in requests if r.id not in done]
                if not pending:
                    break
                self._submit(state, pending[:self.chunk])
        except KeyboardInterrupt:
            raise StopRun(130, 'interrupted: the batch keeps running at OpenAI; run the same command to collect it') from None
        return write_outputs(self.judge.dir, self.judge.set_name, requests, self.client.model, self.judge.selection, self.judge.samples,
                             self.judge.note)

    @guarded
    def show_status(self):
        state = self._state()
        if not state['batches']:
            print(f'no batch created yet in {self.judge.dir}')
        for entry in state['batches']:
            batch = self.client.get_batch(entry['id'])
            counts = batch.get('request_counts') or {}
            print(f'{entry["id"]} created {entry["created"]}: {batch.get("status")} | completed {counts.get("completed", 0)}/{counts.get("total", "?")}'
                  f' failed {counts.get("failed", 0)} | {"collected" if entry["finished"] else "not collected yet"}')

    @guarded
    def cancel(self):
        active = [e for e in self._state()['batches'] if not e['finished']]
        if not active:
            print('no running batch')
        for entry in active:
            answer = self.client.cancel_batch(entry['id'])
            print(f'cancel requested for {entry["id"]}: {answer.get("status")}; run the command again to collect what it finished')


class _Holder:
    def __init__(self, client):
        self.client = client


def probe_batch(client, max_wait=300.0, poll=10.0, out=print, sleep=time.sleep, monotonic=time.monotonic):
    """Two identical synthetic requests in a real batch: is the file accepted, can MVPruner's parser read the answers."""
    return _probe(_Holder(client), max_wait, poll, out, sleep, monotonic)


@guarded
def _probe(holder, max_wait, poll, out, sleep, monotonic):
    client = holder.client
    lines = [{'custom_id': f'probe{i}', 'method': 'POST', 'url': '/v1/chat/completions', 'body': probe_body(client)} for i in range(2)]
    file_id = client.upload_batch_file(lines, name='probe.jsonl')
    batch = client.create_batch(file_id, metadata={'purpose': 'drivelmm-o1 judge probe'})
    out(f'probe batch {batch["id"]} created ({batch.get("status")})')
    started = monotonic()
    while batch.get('status') not in FINAL_STATUSES:
        if monotonic() - started > max_wait:
            client.cancel_batch(batch['id'])
            out(f'not finished after {max_wait:.0f}s: cancelled (that is only slowness, the file was accepted)')
            return True
        sleep(poll)
        batch = client.get_batch(batch['id'])
    if batch['status'] == 'failed':
        errors = (batch.get('errors') or {}).get('data') or []
        out('REJECTED: ' + ('; '.join(f'{e.get("code")}: {e.get("message")}' for e in errors) or 'no reason given'))
        return False
    good = True
    results = []
    for key in ('output_file_id', 'error_file_id'):
        if batch.get(key):
            results.extend(client.file_lines(batch[key]))
    for line in sorted(results, key=lambda x: x.get('custom_id', '')):
        problem = _line_error(line)
        if problem:
            out(f'{line.get("custom_id")}: FAILED {problem}')
            good = False
            continue
        reply = completion_reply(line['response']['body'])
        try:
            overall = protocol.parse_score_json(reply['content'])['Overall Score']
            out(f'{line.get("custom_id")}: model {reply["model"]}, finish {reply["finish_reason"]}, Overall Score {overall}')
        except Exception as error:
            out(f'{line.get("custom_id")}: UNREADABLE (MVPruner would drop it): {type(error).__name__}: {error}')
            good = False
    out('OK: the batch file is accepted and its answers are readable' if good and results else 'probe finished with problems (see above)')
    return good and bool(results)
