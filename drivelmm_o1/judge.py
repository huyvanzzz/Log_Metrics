"""Judge a run exactly like MVPruner's DriveLMM-o1 evaluation (evaluation/evaluation_script.py), on the full test set or a fixed sample.

  set the key in the environment first (OPENAI_API_KEY, or NVIDIA_API_KEY for --provider nvidia); it is never printed or stored.
  python -m drivelmm_o1.judge --run-dir RUN --set 10|100|full                 # one request at a time, like MVPruner
  python -m drivelmm_o1.judge --run-dir RUN --set full --batch                # OpenAI Batch API: same requests, half price, <= 24 h
  python -m drivelmm_o1.judge --run-dir RUN --set full --batch-status | --batch-cancel
  python -m drivelmm_o1.judge --run-dir RUN --set full --status               # read-only progress
  python -m drivelmm_o1.judge --run-dir RUN --set full --dry-run              # write the requests to a file, send nothing
  python -m drivelmm_o1.judge --probe [--batch]                               # one synthetic request / a 2-request batch
  --out-name NAME keeps a second judging of the same set in its own folder.

Per question, as in MVPruner: question = the prompt the model saw (prompt + "\\n<image>\\n" + question), ground truth = reference steps +
final answer, response = the model's answer; the MVPruner system prompt, gpt-4o-mini, temperature 0, max_tokens 500, strict JSON schema.
An API failure is retried (the openai client's own 2 retries inside each of MVPruner's 3 attempts); an unreadable reply is not retried.
A question that still fails is dropped and is never sent again; the scores are the mean over the questions that were judged.
Output <repo>/results/judge/<run>/<set>_<model>[_<name>]/ (<run> = last two parts of RUN, e.g. o1l4_full; --results-dir changes the base; git-ignored): eval.json, eval.csv, summary.json (MVPruner's files and format), judgments.jsonl
(every attempt's outcome, raw reply, usage), extras.json (dropped questions, per type, cost, estimates for the samples), meta.json.
Exit codes: 0 done, 2 usage/setup, 3 bad key, 5 server keeps failing, 130 interrupted (run the same command to continue).
"""
import argparse
import csv
import email.utils
import hashlib
import json
import math
import os
import random
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import judge_prompt as protocol
from .data import DATA_DIR, META_NAME, load_samples
from .files import write_json
from .judge_select import DEFAULT_PATH, load_selection
from .prompt import build_question

SETS = ('10', '100', 'full')
THINKING_OFF = {'chat_template_kwargs': {'enable_thinking': False}}
PROVIDERS = {
    'openai': dict(base_url='https://api.openai.com/v1', key_env='OPENAI_API_KEY', model=protocol.MODEL, rpm=30.0, extra_body={},
                   batch=True, note='judge = gpt-4o-mini with the MVPruner protocol: comparable with MVPruner\'s DriveLMM-o1 numbers'),
    'nvidia': dict(base_url='https://integrate.api.nvidia.com/v1', key_env='NVIDIA_API_KEY', model='nvidia/nemotron-3.5-lightning-30b-a3b',
                   rpm=8.0, extra_body=THINKING_OFF, batch=False,
                   note='judge = NVIDIA Nemotron, not gpt-4o-mini: NOT comparable with MVPruner; compare configurations with each other only'),
}
# USD per 1M tokens (input, output), OpenAI pricing page 2026-12-20; the Batch API is half. Cached input is counted at full price (upper bound).
PRICES = {'gpt-4o-mini': (0.15, 0.60)}

# openai-python's own retry inside every client.chat.completions.create() (read in openai 3.74.1, _constants.py / _base_client.py;
# the same defaults in the 1.x line): 2 retries on 408/409/429/5xx/connection errors (not when x-should-retry is false or Retry-After
# exceeds 120 s), waiting Retry-After(-ms) when 0 < it <= 120 s, else min(0.5 * 2**n, 8) s minus up to 25 % jitter; timeout 600 s.
SDK_MAX_RETRIES, SDK_INITIAL_DELAY, SDK_MAX_DELAY, SDK_MAX_RETRY_AFTER, SDK_TIMEOUT = 2, 0.5, 8.0, 120.0, 600
SDK_VERSION_READ = '3.74.1'
STOP_AFTER_FAILED_IN_ROW = 5
HEADERS_OF_INTEREST = ('retry-after', 'retry-after-ms', 'x-should-retry', 'x-ratelimit-remaining-requests', 'x-ratelimit-remaining-tokens')


class StopRun(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class ApiError(Exception):
    """status None = no HTTP answer (connection, timeout); kind: rate, auth, bad_request, server, other."""

    def __init__(self, kind, status=None, body='', headers=None):
        super().__init__(f'{kind} {status}')
        self.kind, self.status, self.body, self.headers = kind, status, body, headers or {}


# ----------------------------------------------------------------------------------------------------------------- HTTP

class Client:
    """Stdlib client for an OpenAI-style API: sends the same JSON body as the openai package does."""

    def __init__(self, api_key, base_url, model, timeout=SDK_TIMEOUT, extra_body=None, key_env='OPENAI_API_KEY'):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme != 'https' and parsed.hostname not in ('localhost', '127.0.0.1'):
            raise ValueError('the API key is only sent over https (or to localhost)')
        self.api_key, self.base_url, self.model, self.timeout = api_key, base_url.rstrip('/'), model, timeout
        self.extra_body, self.key_env = dict(extra_body or {}), key_env

    def _clean(self, text):
        text = str(text)[:400]
        return text.replace(self.api_key, '***') if self.api_key else text

    def body(self, question, ground_truth, response):
        return protocol.request_body(self.model, question, ground_truth, response, self.extra_body)

    def _send(self, method, path, data=None, content_type=None, accept='application/json'):
        headers = {'Authorization': 'Bearer ' + self.api_key, 'Accept': accept}
        if content_type:
            headers['Content-Type'] = content_type
        request = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read(), {k.lower(): v for k, v in response.headers.items() if k.lower() in HEADERS_OF_INTEREST}
        except urllib.error.HTTPError as error:
            seen = {k.lower(): v for k, v in error.headers.items() if k.lower() in HEADERS_OF_INTEREST}
            text = self._clean(error.read().decode('utf-8', 'replace'))
            kind = ('rate' if error.code == 429 else 'auth' if error.code in (401, 403) else
                    'bad_request' if error.code in (400, 404, 422) else 'server' if error.code >= 500 else 'other')
            raise ApiError(kind, error.code, text, seen) from None
        except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError, OSError) as error:
            raise ApiError('server', None, self._clean(f'{type(error).__name__}: {error}')) from None

    def _json(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode('utf-8')
        raw, headers = self._send(method, path, data, 'application/json' if body is not None else None)
        try:
            return json.loads(raw.decode('utf-8')), headers
        except ValueError as error:
            raise ApiError('server', 200, self._clean(f'unreadable response: {error}')) from None

    def chat(self, body):
        """One HTTP request. Returns the reply dict (content, finish_reason, usage, model, latency); raises ApiError."""
        started = time.monotonic()
        answer, headers = self._json('POST', '/chat/completions', body)
        reply = completion_reply(answer, self._clean)
        reply['latency'] = time.monotonic() - started
        return reply

    # -- Batch API (OpenAI)
    def upload_batch_file(self, lines, name='judge_batch.jsonl'):
        data = ''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in lines).encode('utf-8')
        boundary = 'judgeboundary' + os.urandom(8).hex()
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: application/jsonl\r\n\r\n'
                ).encode('utf-8') + data + f'\r\n--{boundary}--\r\n'.encode('utf-8')
        raw, _ = self._send('POST', '/files', body, f'multipart/form-data; boundary={boundary}')
        try:
            return json.loads(raw.decode('utf-8'))['id']
        except (ValueError, KeyError) as error:
            raise ApiError('server', 200, self._clean(f'unexpected file upload answer: {error}')) from None

    def create_batch(self, file_id, metadata=None):
        return self._json('POST', '/batches', {'input_file_id': file_id, 'endpoint': '/v1/chat/completions', 'completion_window': '24h',
                                               'metadata': metadata or {}})[0]

    def get_batch(self, batch_id):
        return self._json('GET', f'/batches/{batch_id}')[0]

    def cancel_batch(self, batch_id):
        return self._json('POST', f'/batches/{batch_id}/cancel', {})[0]

    def file_lines(self, file_id):
        raw, _ = self._send('GET', f'/files/{file_id}/content', accept='*/*')
        lines = []
        for line in raw.decode('utf-8').split('\n'):
            if line.strip():
                try:
                    lines.append(json.loads(line))
                except ValueError:
                    continue
        return lines


def completion_reply(body, clean=str):
    """`response.choices[0].message.content` and friends; a missing content is '' (MVPruner's parse then fails on it, as on None)."""
    try:
        choice = body['choices'][0]
        message = choice['message']
    except (KeyError, IndexError, TypeError):
        raise ApiError('other', 200, clean(f'unexpected response shape: {str(body)[:200]}')) from None
    return dict(content=message.get('content') or '', finish_reason=choice.get('finish_reason'), usage=body.get('usage') or {},
                model=body.get('model'))


def _retry_after(headers):
    """Seconds from retry-after-ms / retry-after (number or HTTP date), as openai-python reads them; None when absent."""
    value = headers.get('retry-after-ms')
    if value is not None:
        try:
            return float(value) / 1000.0
        except ValueError:
            pass
    value = headers.get('retry-after')
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        try:
            return email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError):
            return None


def _sdk_retryable(error):
    if error.status is None:
        return True  # connection error or timeout
    if error.headers.get('x-should-retry') == 'false':
        return False
    after = _retry_after(error.headers)
    if after is not None and math.isfinite(after) and after > SDK_MAX_RETRY_AFTER:
        return False
    if error.headers.get('x-should-retry') == 'true':
        return True
    return error.status in (408, 409, 429) or error.status >= 500


def sdk_call(send, sleep=time.sleep, rng=random.random):
    """One client.chat.completions.create(): the request plus the openai package's own retries. Raises the last ApiError."""
    for retry in range(SDK_MAX_RETRIES + 1):
        try:
            return send()
        except ApiError as error:
            if retry == SDK_MAX_RETRIES or not _sdk_retryable(error):
                raise
            after = _retry_after(error.headers)
            if after is not None and math.isfinite(after) and 0 < after <= SDK_MAX_RETRY_AFTER:
                wait = after
            else:
                wait = min(SDK_INITIAL_DELAY * 2.0 ** retry, SDK_MAX_DELAY) * (1 - 0.25 * rng())
            sleep(max(0.0, wait))


def evaluate_steps(send, sleep=time.sleep, rng=random.random):
    """MVPruner evaluate_steps(): up to MAX_RETRIES attempts, sleeping RETRY_SLEEP * (attempt + 1) between them.
    Returns (reply, attempts); raises the last ApiError. A refused key (401/403) is raised at once: nothing can succeed."""
    last = None
    for attempt in range(protocol.MAX_RETRIES):
        try:
            return sdk_call(send, sleep, rng), attempt + 1
        except ApiError as error:
            if error.kind == 'auth':
                raise
            last = error
            if attempt + 1 < protocol.MAX_RETRIES:
                sleep(protocol.RETRY_SLEEP * (attempt + 1))
    raise last


# ----------------------------------------------------------------------------------------------------------------- data / storage

def model_slug(model):
    return re.sub(r'[^A-Za-z0-9._-]+', '__', model)


DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / 'results' / 'judge'   # inside this repo; results/ is git-ignored


def run_label(run_dir):
    """'.../o1l4/full' -> 'o1l4_full': names the run under the results folder."""
    path = Path(run_dir).resolve()
    return model_slug(f'{path.parent.name}_{path.name}' if path.parent.name else path.name)


def judge_dir(run_dir, set_name, model, name=None, results_dir=None):
    folder = f'{set_name}_{model_slug(model)}' + (f'_{model_slug(name)}' if name else '')
    return Path(results_dir or DEFAULT_RESULTS) / run_label(run_dir) / folder


def references():
    """id -> reference steps of DriveLMMo1_TEST.json (MVPruner data_dict[idx]['steps'])."""
    with open(DATA_DIR / META_NAME, 'r', encoding='utf-8') as handle:
        return {item['idx']: item['steps'] for item in json.load(handle)}


def set_ids(set_name, samples, selection):
    """Question ids of a set, in the order of the test file (= the order of MVPruner's prediction file)."""
    if set_name == 'full':
        return [s['id'] for s in samples]
    chosen = {i['id'] for i in selection['items']} if set_name == '100' else set(selection['subset_10'])
    return [s['id'] for s in samples if s['id'] in chosen]


def read_predictions(run_dir):
    answers = {}
    path = Path(run_dir) / 'predictions.jsonl'
    if not path.exists():
        raise StopRun(2, f'{path} not found: give --run-dir of a generation run')
    for line in path.read_text(encoding='utf-8').split('\n'):
        if line.strip():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a line still being written
            answers[record['id']] = record['answer']
    return answers


def read_judgments(path):
    """id -> record. A cut last line is ignored."""
    rows = {}
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding='utf-8').split('\n'):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                rows[row['id']] = row
    return rows


def append_line(path, record):
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def ids_sha256(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


class Request:
    """Everything MVPruner's process_item() builds for one question."""

    def __init__(self, sample, steps, answer):
        self.id, self.qtype = sample['id'], sample['qtype']
        self.question = build_question(sample)
        self.ground_truth = protocol.ground_truth(steps, sample['final_answer'])
        self.llm_response = answer
        self.mcq = protocol.compute_mcq_score(sample['id'], sample['final_answer'], answer)
        self.empty_reference = not sample['final_answer'].strip()


def build_requests(ids, samples, steps, answers):
    by_id = {s['id']: s for s in samples}
    return [Request(by_id[i], steps[i], answers[i]) for i in ids if i in answers]


def judged_record(request, reply, attempts, via):
    """ok record when MVPruner's parse_score_json accepts the reply, else a dropped one (an unreadable reply is not retried)."""
    record = dict(id=request.id, qtype=request.qtype, via=via, attempts=attempts, raw=reply['content'], finish_reason=reply['finish_reason'],
                  usage=reply['usage'], model=reply['model'], mcq=request.mcq)
    try:
        scores = protocol.parse_score_json(reply['content'])
    except Exception as error:  # what process_item() catches
        return dict(record, status='dropped', reason='parse', error=f'{type(error).__name__}: {str(error)[:200]}')
    return dict(record, status='ok', scores=scores)


def failed_record(request, error, attempts, via):
    return dict(id=request.id, qtype=request.qtype, via=via, attempts=attempts, status='dropped', reason='api',
                error=f'{error.kind} {error.status}: {error.body[:200]}', mcq=request.mcq)


# ----------------------------------------------------------------------------------------------------------------- outputs

def eval_rows(requests, records):
    """MVPruner's per-question rows (13 scores + id, question, ground_truth, llm_response, mcq) of the judged questions, in file order."""
    rows = []
    for request in requests:
        record = records.get(request.id)
        if record and record['status'] == 'ok':
            rows.append(dict(record['scores'], id=request.id, question=request.question, ground_truth=request.ground_truth,
                             llm_response=request.llm_response, mcq=request.mcq))
    return rows


def write_csv(path, rows):
    """MVPruner write_csv()."""
    if not rows:
        return
    fieldnames = protocol.METRIC_KEYS + ['id', 'question', 'ground_truth', 'llm_response', 'mcq']
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _dump(path, value):
    """json.dump(..., indent=4, ensure_ascii=False) as MVPruner writes, via a temporary file."""
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=4, ensure_ascii=False)
    os.replace(tmp, path)


def _overall_percent(rows):
    return sum(r['Overall Score'] for r in rows) / len(rows) * 10.0 if rows else None


def _stratified(rows_by_type, pool_counts, weighted):
    total = sum(pool_counts[t] for t in rows_by_type)
    value = 0.0
    for qtype, rows in rows_by_type.items():
        if weighted:
            within = sum(r['weight'] * r['Overall Score'] for r in rows) / sum(r['weight'] for r in rows)
        else:
            within = sum(r['Overall Score'] for r in rows) / len(rows)
        value += pool_counts[qtype] / total * within
    return value * 10.0


def extras(set_name, requests, records, rows, model, selection, samples, bootstrap=2000, seed=0):
    by_id = {r.id: r for r in requests}
    dropped = [r for r in records.values() if r['status'] == 'dropped' and r['id'] in by_id]
    ok = [r for r in records.values() if r['status'] == 'ok' and r['id'] in by_id]
    qtype = {r.id: r.qtype for r in requests}
    out = {'set': set_name, 'questions': len(requests), 'judged': len(rows), 'dropped': len(dropped),
           'dropped_by_reason': {k: sum(1 for r in dropped if r['reason'] == k) for k in ('api', 'parse')},
           'dropped_ids': sorted(r['id'] for r in dropped),
           'not_yet_judged': sum(1 for r in requests if r.id not in records),
           'overall_reasoning_percent': _overall_percent(rows),
           'overall_reasoning_percent_without_empty_reference': _overall_percent([row for row in rows if not by_id[row['id']].empty_reference]),
           'empty_reference_judged': sum(1 for row in rows if by_id[row['id']].empty_reference),
           'per_type_overall_percent': {}, 'judge_models_returned': sorted({r.get('model') or '?' for r in ok})}
    types = sorted({r.qtype for r in requests})
    for t in types:
        part = [row for row in rows if qtype[row['id']] == t]
        out['per_type_overall_percent'][str(t)] = {'n': len(part), 'overall_percent': _overall_percent(part)}
    tokens_in = sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in records.values() if r['id'] in by_id)
    tokens_out = sum((r.get('usage') or {}).get('completion_tokens', 0) for r in records.values() if r['id'] in by_id)
    out['usage'] = {'prompt_tokens': tokens_in, 'completion_tokens': tokens_out,
                    'batch_items': sum(1 for r in records.values() if r['id'] in by_id and r.get('via') == 'batch')}
    if model in PRICES:
        price_in, price_out = PRICES[model]
        out['usage']['estimated_cost_usd'] = round(sum(
            ((r.get('usage') or {}).get('prompt_tokens', 0) * price_in + (r.get('usage') or {}).get('completion_tokens', 0) * price_out)
            * (0.5 if r.get('via') == 'batch' else 1.0) for r in records.values() if r['id'] in by_id) / 1e6, 4)
    if set_name != 'full' and rows:
        pool_counts = {int(t): row['pool'] for t, row in selection['coverage']['per_type_mean_distance_to_nearest_chosen'].items()}
        weights = {i['id']: i['weight'] for i in selection['items']}
        by_type = {}
        for row in rows:
            by_type.setdefault(qtype[row['id']], []).append(dict(row, weight=weights[row['id']]))
        estimate = {'by_type_share': _stratified(by_type, pool_counts, False)}
        if set_name == '100':
            estimate['cluster_weighted'] = _stratified(by_type, pool_counts, True)
            rng = random.Random(seed)
            draws = {'by_type_share': [], 'cluster_weighted': []}
            for _ in range(bootstrap):
                resampled = {t: [rng.choice(v) for _ in v] for t, v in by_type.items()}
                draws['by_type_share'].append(_stratified(resampled, pool_counts, False))
                draws['cluster_weighted'].append(_stratified(resampled, pool_counts, True))
            estimate['bootstrap_95ci'] = {k: [sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1]] for k, v in draws.items()}
        else:
            estimate['bootstrap_95ci'] = None
            estimate['note'] = 'one question per type: no interval can be computed'
        out['estimate_of_the_full_set_percent'] = estimate
    return out


def write_outputs(directory, set_name, requests, model, selection, samples, note):
    """eval.json / eval.csv / summary.json exactly as MVPruner writes them, plus extras.json. Returns (summary, extras)."""
    records = read_judgments(directory / 'judgments.jsonl')
    rows = eval_rows(requests, records)
    _dump(directory / 'eval.json', rows)
    write_csv(directory / 'eval.csv', rows)
    summary = protocol.summarize(rows)
    _dump(directory / 'summary.json', summary)
    extra = dict(extras(set_name, requests, records, rows, model, selection, samples), note=note)
    write_json(directory / 'extras.json', extra)
    return summary, extra


def format_result(summary, extra):
    lines = [f'judged {extra["judged"]} of {extra["questions"]} (dropped {extra["dropped"]}: api {extra["dropped_by_reason"]["api"]}, '
             f'unreadable {extra["dropped_by_reason"]["parse"]}; not yet judged {extra["not_yet_judged"]})']
    if summary['num_samples']:
        # MVPruner's main() prints these
        if summary['mcq_accuracy'] is not None:
            lines.append(f'MCQ Accuracy: {summary["mcq_accuracy"]:.2%}')
        for key in ['Overall Score', 'Relevance', 'Risk Assessment Accuracy', 'Traffic Rule Adherence', 'Scene Awareness & Object Understanding',
                    'Missing Details']:
            lines.append(f'{key}: {summary["normalized_percent"][key]:.2f}%')
        estimate = extra.get('estimate_of_the_full_set_percent')
        if estimate:
            ci = estimate.get('bootstrap_95ci')
            lines.append(f'estimate for the full set: {estimate["by_type_share"]:.2f}%'
                         + (f' (95% CI {ci["by_type_share"][0]:.2f}-{ci["by_type_share"][1]:.2f})' if ci else ' (no interval: 1 per type)'))
        if 'estimated_cost_usd' in extra['usage']:
            lines.append(f'tokens {extra["usage"]["prompt_tokens"]} in / {extra["usage"]["completion_tokens"]} out, '
                         f'estimated cost {extra["usage"]["estimated_cost_usd"]} USD')
        lines.append('judge model(s) returned by the API: ' + ', '.join(extra['judge_models_returned']))
    lines.append(extra['note'])
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------------------------- progress

class Progress:
    """One self-updating line on a terminal; plain lines when output is redirected."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.tty = hasattr(self.stream, 'isatty') and self.stream.isatty()
        self.width = 0

    def show(self, text, final=False):
        if self.tty:
            self.stream.write('\r' + text.ljust(self.width))
            self.width = max(self.width, len(text))
            if final:
                self.stream.write('\n')
        else:
            self.stream.write(text + '\n')
        self.stream.flush()

    def note(self, text):
        if self.tty:
            self.stream.write('\r' + ' ' * self.width + '\r')
        self.stream.write(text + '\n')
        self.stream.flush()


def _clock(seconds):
    seconds = int(max(0, seconds))
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}' if seconds >= 3600 else f'{seconds // 60:02d}:{seconds % 60:02d}'


# ----------------------------------------------------------------------------------------------------------------- the run

class Judge:
    """One request at a time (MVPruner runs 4 threads; the order of the calls does not change any answer)."""

    def __init__(self, client, run_dir, set_name, selection, samples, steps=None, name=None, note=None, rpm=30.0, progress=None, results_dir=None,
                 sleep=time.sleep, monotonic=time.monotonic, rng=random.random):
        self.client, self.run_dir, self.set_name, self.selection, self.samples = client, Path(run_dir), set_name, selection, samples
        self.steps = steps if steps is not None else references()
        self.note = note
        self.interval = 60.0 / rpm
        self.progress = progress or Progress()
        self.sleep, self.monotonic, self.rng = sleep, monotonic, rng
        self.dir = judge_dir(run_dir, set_name, client.model, name, results_dir)
        self.ids = set_ids(set_name, samples, selection)
        self.last_request = None

    def requests(self):
        return build_requests(self.ids, self.samples, self.steps, read_predictions(self.run_dir))

    def meta(self):
        settings = {'protocol': 'MVPruner drivelmm-o1/evaluation/evaluation_script.py', 'source_commit': protocol.SOURCE_COMMIT,
                    'source_sha256': protocol.SOURCE_SHA256, 'system_prompt_sha256': protocol.SYSTEM_PROMPT_SHA256, 'model': self.client.model,
                    'max_tokens': protocol.MAX_TOKENS, 'temperature': protocol.TEMPERATURE, 'max_retries': protocol.MAX_RETRIES,
                    'set': self.set_name, 'ids_sha256': ids_sha256(self.ids), 'extra_body': self.client.extra_body}
        if self.set_name != 'full':
            settings['selection_sha256'] = self.selection['selection_sha256']
        return {'settings': settings, 'base_url': self.client.base_url, 'sdk_retry_emulated_from_openai': SDK_VERSION_READ}

    def open(self):
        """Create the folder and meta.json, or check that an existing folder was judged with the same settings."""
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = self.meta()
        path = self.dir / 'meta.json'
        if path.exists():
            stored = json.loads(path.read_text(encoding='utf-8'))
            differs = [k for k in meta['settings'] if stored['settings'].get(k) != meta['settings'][k]]
            if differs:
                raise StopRun(2, f'{path} was written with other settings ({differs}); use --out-name or remove that folder')
        else:
            write_json(path, meta)
        return meta

    def _send(self, body):
        def send():
            if self.last_request is not None:
                wait = self.last_request + self.interval - self.monotonic()
                if wait > 0:
                    self.sleep(wait)
            self.last_request = self.monotonic()
            try:
                return self.client.chat(body)
            finally:
                self.last_request = self.monotonic()
        return send

    def judge_one(self, request):
        body = self.client.body(request.question, request.ground_truth, request.llm_response)
        try:
            reply, attempts = evaluate_steps(self._send(body), self.sleep, self.rng)
        except ApiError as error:
            if error.kind == 'auth':
                raise StopRun(3, f'the API refused the key (HTTP {error.status}): check {self.client.key_env}') from None
            return failed_record(request, error, protocol.MAX_RETRIES, 'sync')
        return judged_record(request, reply, attempts, 'sync')

    def run(self):
        self.open()
        requests = self.requests()
        done = read_judgments(self.dir / 'judgments.jsonl')
        pending = [r for r in requests if r.id not in done]
        missing = len(self.ids) - len(requests)
        counts = dict(ok=sum(1 for r in done.values() if r['status'] == 'ok'), dropped=sum(1 for r in done.values() if r['status'] == 'dropped'))
        started, failed_in_row = self.monotonic(), 0
        try:
            for index, request in enumerate(pending):
                record = self.judge_one(request)
                append_line(self.dir / 'judgments.jsonl', record)
                counts[record['status']] += 1
                failed_in_row = failed_in_row + 1 if record.get('reason') == 'api' else 0
                if failed_in_row >= STOP_AFTER_FAILED_IN_ROW:
                    raise StopRun(5, f'{failed_in_row} questions in a row failed at the API ({record["error"][:120]}); they are dropped as '
                                     'MVPruner would; stopping so the rest is not lost: run the same command later')
                elapsed = self.monotonic() - started
                eta = elapsed / (index + 1) * (len(pending) - index - 1)
                self.progress.show(f'judge {counts["ok"] + counts["dropped"]}/{len(requests)} | ok {counts["ok"]} dropped {counts["dropped"]}'
                                   f' | ETA {_clock(eta)} | last {request.id[-12:]}')
        except KeyboardInterrupt:
            raise StopRun(130, 'interrupted: finished judgments are saved, run the same command to continue') from None
        self.progress.show(f'judge {counts["ok"] + counts["dropped"]}/{len(requests)} | ok {counts["ok"]} dropped {counts["dropped"]} | done', final=True)
        if missing:
            self.progress.note(f'{missing} questions of the set have no prediction yet')
        return write_outputs(self.dir, self.set_name, requests, self.client.model, self.selection, self.samples, self.note)

    def dry_run(self):
        """Write the request lines (batch format) of every question not judged yet; nothing is sent."""
        self.open()
        done = read_judgments(self.dir / 'judgments.jsonl')
        lines = [{'custom_id': r.id, 'method': 'POST', 'url': '/v1/chat/completions',
                  'body': self.client.body(r.question, r.ground_truth, r.llm_response)} for r in self.requests() if r.id not in done]
        path = self.dir / 'dry_run_requests.jsonl'
        with open(path, 'w', encoding='utf-8') as handle:
            for line in lines:
                handle.write(json.dumps(line, ensure_ascii=False) + '\n')
        return path, len(lines)


def status(judge):
    requests = judge.requests()
    records = read_judgments(judge.dir / 'judgments.jsonl')
    ok = sum(1 for r in requests if records.get(r.id, {}).get('status') == 'ok')
    dropped = sum(1 for r in requests if records.get(r.id, {}).get('status') == 'dropped')
    print(f'{judge.dir}: {ok} judged, {dropped} dropped, {len(requests) - ok - dropped} to go, of {len(judge.ids)} in the set '
          f'({len(judge.ids) - len(requests)} without prediction)')
    if ok:
        rows = eval_rows(requests, records)
        print(f'Overall Score so far: {_overall_percent(rows):.2f}% over {len(rows)}')


# ----------------------------------------------------------------------------------------------------------------- probe

PROBE_SAMPLE = dict(question='What should the ego vehicle do at the red traffic light?',
                    steps='1. The traffic light ahead is red. 2. A pedestrian is crossing. 3. The ego vehicle must stop.',
                    final_answer='The ego vehicle should stop and wait.',
                    response='**Reasoning Steps**:\n1. The light is red.\n2. Cars ahead are stopped.\n**Final Answer**: Stop and wait for green.')


def probe_body(client):
    return client.body(PROBE_SAMPLE['question'], protocol.ground_truth(PROBE_SAMPLE['steps'], PROBE_SAMPLE['final_answer']),
                       PROBE_SAMPLE['response'])


def probe(client, out=print, sleep=time.sleep):
    try:
        reply, attempts = evaluate_steps(lambda: client.chat(probe_body(client)), sleep)
    except ApiError as error:
        if error.kind == 'auth':
            raise StopRun(3, f'the API refused the key (HTTP {error.status}): check {client.key_env}') from None
        out(f'FAILED after {protocol.MAX_RETRIES} attempts: {error.kind} {error.status}: {error.body[:300]}')
        return False
    out(f'model returned {reply["model"]}, finish {reply["finish_reason"]}, attempts {attempts}, latency {reply["latency"]:.2f}s, usage {reply["usage"]}')
    try:
        scores = protocol.parse_score_json(reply['content'])
    except Exception as error:
        out(f'UNREADABLE (MVPruner would drop it): {type(error).__name__}: {error}; raw {reply["content"][:300]!r}')
        return False
    out(f'OK: parsed by MVPruner\'s parse_score_json, Overall Score {scores["Overall Score"]}')
    return True


# ----------------------------------------------------------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', help='folder with predictions.jsonl')
    parser.add_argument('--set', choices=SETS, help='10, 100 (fixed representative questions) or full (all 4634)')
    parser.add_argument('--provider', choices=sorted(PROVIDERS), default='openai')
    parser.add_argument('--model')
    parser.add_argument('--base-url')
    parser.add_argument('--key-env')
    parser.add_argument('--rpm', type=float, help='requests per minute for one-at-a-time judging (default: openai 30, nvidia 8)')
    parser.add_argument('--results-dir', help='where the judge files go (default: results/judge/<run> inside this repo, git-ignored)')
    parser.add_argument('--out-name', help='a second judging of the same set in its own folder')
    parser.add_argument('--selection', default=str(DEFAULT_PATH))
    parser.add_argument('--batch', action='store_true', help='OpenAI Batch API (same requests, half price, up to 24 h)')
    parser.add_argument('--batch-status', action='store_true')
    parser.add_argument('--batch-cancel', action='store_true')
    parser.add_argument('--chunk', type=int, default=1000, help='requests per batch (default 1000)')
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args(argv)
    preset = PROVIDERS[args.provider]
    model, base_url, key_env = args.model or preset['model'], args.base_url or preset['base_url'], args.key_env or preset['key_env']
    rpm = args.rpm if args.rpm is not None else preset['rpm']
    batch_mode = args.batch or args.batch_status or args.batch_cancel
    try:
        protocol.check_prompt()
        if batch_mode and not preset['batch']:
            raise StopRun(2, f'the Batch API is only available with --provider openai (not {args.provider})')
        if not 0 < rpm <= 600:
            raise StopRun(2, '--rpm must be between 0 and 600')
        if not 1 <= args.chunk <= 50000:
            raise StopRun(2, '--chunk must be between 1 and 50000')
        if not args.probe and (not args.run_dir or not args.set):
            raise StopRun(2, 'give --run-dir and --set 10|100|full (or --probe)')
        offline = args.status or args.dry_run
        key = os.environ.get(key_env, '').strip()
        if not key and not offline:
            raise StopRun(2, f'set the {key_env} environment variable first (PowerShell: $env:{key_env}="..."; cmd: set {key_env}=...)')
        try:
            client = Client(key or 'offline', base_url, model, extra_body=preset['extra_body'], key_env=key_env)
        except ValueError as error:
            raise StopRun(2, str(error)) from None
        if args.probe:
            if args.batch:
                from .judge_batch import probe_batch
                return 0 if probe_batch(client) else 2
            return 0 if probe(client) else 2
        selection = load_selection(args.selection)
        samples = load_samples()
        judge = Judge(client, args.run_dir, args.set, selection, samples, name=args.out_name, note=preset['note'], rpm=rpm,
                       results_dir=args.results_dir)
        if args.status:
            status(judge)
            return 0
        if args.dry_run:
            path, count = judge.dry_run()
            print(f'{count} requests written to {path} (nothing sent)')
            return 0
        if batch_mode:
            from .judge_batch import BatchJudge
            batch = BatchJudge(judge, chunk=args.chunk, poll_seconds=args.poll_seconds)
            if args.batch_status:
                batch.show_status()
                return 0
            if args.batch_cancel:
                batch.cancel()
                return 0
            summary, extra = batch.run()
        else:
            summary, extra = judge.run()
        print(format_result(summary, extra))
        print(f'files: {judge.dir}')
        return 0
    except StopRun as stop:
        print(f'\n{stop.message}', file=sys.stderr)
        return stop.code


if __name__ == '__main__':
    sys.exit(main())
