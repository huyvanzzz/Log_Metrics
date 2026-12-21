"""Run DriveLM's own challenge/evaluation.py (vendored, unmodified) on output.json + test_eval.json.

Real scoring: OPENAI_API_KEY set, gpt_stub=None; the official script calls gpt-3.5-turbo itself
(temperature 0.6, nondeterministic). gpt_stub='50' replaces only the GPT call by a constant reply and
runs the multiprocessing Pool in-process; it is for offline checks and is never an official score.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
import runpy
import sys
import types
from pathlib import Path

from .config import VENDOR_DIR, VENDOR_SHA256


def verify_vendor():
    for name, digest in VENDOR_SHA256.items():
        if hashlib.sha256((VENDOR_DIR / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Vendored DriveLM file changed: {name}')


class _InProcessPool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, data):
        return [fn(x) for x in data]


def _stub_module(reply):
    module = types.ModuleType('gpt_eval')

    class GPTEvaluation:
        def forward(self, data):
            return reply

    module.GPTEvaluation = GPTEvaluation
    return module


@contextlib.contextmanager
def _official_context(gpt_stub):
    saved = dict(cwd=os.getcwd(), argv=list(sys.argv), path=list(sys.path), pool=multiprocessing.Pool,
                 gpt=sys.modules.get('gpt_eval'))
    try:
        os.chdir(VENDOR_DIR)
        if gpt_stub is not None:
            multiprocessing.Pool = _InProcessPool
            sys.modules['gpt_eval'] = _stub_module(str(gpt_stub))
        else:
            if not os.environ.get('OPENAI_API_KEY'):
                raise RuntimeError('Set OPENAI_API_KEY for the official GPT score (or pass gpt_stub for an offline check)')
            sys.modules.pop('gpt_eval', None)
            sys.path.insert(0, str(VENDOR_DIR))
        yield
    finally:
        os.chdir(saved['cwd'])
        sys.argv[:] = saved['argv']
        sys.path[:] = saved['path']
        multiprocessing.Pool = saved['pool']
        if saved['gpt'] is None:
            sys.modules.pop('gpt_eval', None)
        else:
            sys.modules['gpt_eval'] = saved['gpt']


def run_official(output_json, test_eval_json, *, gpt_stub=None):
    verify_vendor()
    output_json, test_eval_json = Path(output_json).resolve(), Path(test_eval_json).resolve()
    log = io.StringIO()
    with _official_context(gpt_stub):
        sys.argv[:] = ['evaluation.py', '--root_path1', str(output_json), '--root_path2', str(test_eval_json)]
        with contextlib.redirect_stdout(log):
            g = runpy.run_path(str(VENDOR_DIR / 'evaluation.py'), run_name='__main__')
    ev = g['evaluation']
    out = g['output']
    return dict(accuracy=float(out['accuracy']), chatgpt=float(out['chatgpt']), match=float(out['match']),
                language={k: float(v) for k, v in out['language'].items()},
                language_score=float(g['scores'][1]), final_score=float(g['final_score']),
                counts=dict(accuracy=len(ev.accuracy['answer']), chatgpt=len(ev.GPT),
                            language=len(ev.language['answer']), match=len(ev.match['match']['answer'])),
                gpt='stub:' + str(gpt_stub) if gpt_stub is not None else 'openai:gpt-3.5-turbo',
                stdout=log.getvalue(),
                inputs=dict(output_json=hashlib.sha256(output_json.read_bytes()).hexdigest(),
                            test_eval_json=hashlib.sha256(test_eval_json.read_bytes()).hexdigest()))


def _evaluation_class():
    """Official evaluation_suit class; only its graph helpers are used (no evaluator objects created)."""
    sys.modules.setdefault('gpt_eval', _stub_module('0'))
    spec = importlib.util.spec_from_file_location('_drivelm_evaluation', VENDOR_DIR / 'evaluation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluation_suit


def counted_ids(test_eval, output_rows):
    """Ids that evaluation.py's loop forwards, per tag, using its own set_graph/eval_graph."""
    suit = _evaluation_class()
    ev = suit.__new__(suit)
    pred = {r['id']: r for r in output_rows}
    counted = {0: [], 1: [], 2: [], 3: []}
    for scene_id, scene in test_eval.items():
        for frame_id, frame in scene['key_frames'].items():
            qa_list = frame['QA']['perception'] + frame['QA']['prediction'] + frame['QA']['planning'] + frame['QA']['behavior']
            for i, qa in enumerate(qa_list):
                idx = scene_id + '_' + frame_id + '_' + str(i)
                if i == 0:
                    ev.set_graph(pred[idx]['answer'], qa['A'])
                elif not ev.eval_graph(qa['Q']):
                    continue
                for tag in counted:
                    if tag in qa['tag']:
                        counted[tag].append(idx)
    return counted


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Score output.json with the vendored official DriveLM evaluation.')
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--test-eval', required=True)
    parser.add_argument('--results', required=True, help='where to write results json')
    parser.add_argument('--gpt-stub', default=None, help='offline check only: constant GPT reply, e.g. 50')
    args = parser.parse_args(argv)
    result = run_official(args.output_json, args.test_eval, gpt_stub=args.gpt_stub)
    Path(args.results).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result['stdout'])
    print('GPT:', result['gpt'])


if __name__ == '__main__':
    main()
