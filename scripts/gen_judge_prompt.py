"""Generate drivelmm_o1/judge_prompt.py from MVPruner's evaluation_script.py (verbatim constants and pure functions)."""
import ast, hashlib, sys, pprint
src_path, out_path, commit = sys.argv[1], sys.argv[2], sys.argv[3]
raw = open(src_path, 'rb').read()
src = raw.decode('utf-8')
tree = ast.parse(src)
consts, funcs = {}, {}
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        consts[node.targets[0].id] = node
    if isinstance(node, ast.FunctionDef):
        funcs[node.name] = ast.get_source_segment(src, node)
prompt = ast.literal_eval(consts['SYSTEM_PROMPT'].value)
assert '"""' not in prompt and '\\' not in prompt
metric_keys = ast.literal_eval(consts['METRIC_KEYS'].value)
mcq = ast.literal_eval(consts['MCQ_QUESTION_SUFFIXES'].value)
rf_src = ast.get_source_segment(src, consts['RESPONSE_FORMAT'])
want = ['extract_final_answer', 'extract_options', 'parse_score_json', 'compute_mcq_score', 'summarize']
prompt_sha = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
file_sha = hashlib.sha256(raw).hexdigest()
out = []
out.append('"""The DriveLMM-o1 judge protocol of MVPruner, copied verbatim (generated, do not edit by hand).\n\n'
           f'Source: MVPruner drivelmm-o1/evaluation/evaluation_script.py, commit {commit}, file sha256 {file_sha}.\n'
           'SYSTEM_PROMPT, METRIC_KEYS, MCQ_QUESTION_SUFFIXES, RESPONSE_FORMAT and the functions extract_final_answer, extract_options,\n'
           'parse_score_json, compute_mcq_score and summarize are the source text of that file. The request settings (model, max_tokens,\n'
           'temperature, retries) and the strings built in process_item / evaluate_steps are reproduced below them.\n'
           'Regenerate: python scripts/gen_judge_prompt.py MVPRUNER/drivelmm-o1/evaluation/evaluation_script.py drivelmm_o1/judge_prompt.py 53ecc44; tests/test_judge_mvpruner.py checks everything against the MVPruner file when it is present."""')
out.append('import hashlib\nimport json\nimport re\n')
out.append(f"SOURCE_COMMIT = '{commit}'\nSOURCE_SHA256 = '{file_sha}'\nSYSTEM_PROMPT_SHA256 = '{prompt_sha}'\n")
out.append('METRIC_KEYS = ' + pprint.pformat(metric_keys, width=100) + '\n\nMCQ_QUESTION_SUFFIXES = ' + repr(mcq) + '\n')
out.append('SYSTEM_PROMPT = """' + prompt + '"""\n')
out.append(rf_src + '\n')
out.append("# evaluate_steps(): client.chat.completions.create(model=args.model, messages=..., response_format=RESPONSE_FORMAT, max_tokens=500,\n"
           "# temperature=0.0); args.model defaults to gpt-4o-mini; up to --max-retries 3 attempts, sleeping --retry-sleep 2.0 * (attempt + 1)\n"
           "MODEL = 'gpt-4o-mini'\nMAX_TOKENS = 500\nTEMPERATURE = 0.0\nMAX_RETRIES = 3\nRETRY_SLEEP = 2.0\nOVERALL = 'Overall Score'\n")
for name in want:
    out.append(funcs[name] + '\n')
out.append('''
# ---- the strings of process_item() / evaluate_steps(), unchanged

def ground_truth(steps, final_answer):
    return (
        "**Step-by-Step Reasoning**: "
        + steps
        + " **Final Answer**: "
        + final_answer
    )


def user_message(question, ground_truth_text, llm_response):
    return (
        f"Question: {question}\\n"
        f"Ground Truth: {ground_truth_text}\\n"
        f"LLM Response: {llm_response}"
    )


def messages(question, ground_truth_text, llm_response):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(question, ground_truth_text, llm_response)},
    ]


def request_body(model, question, ground_truth_text, llm_response, extra_body=None):
    """What client.chat.completions.create(...) of evaluate_steps() sends (plus a provider-only extra such as NVIDIA's thinking switch)."""
    body = {"model": model, "messages": messages(question, ground_truth_text, llm_response), "response_format": RESPONSE_FORMAT,
            "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE}
    body.update(extra_body or {})
    return body


def check_prompt():
    actual = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    if actual != SYSTEM_PROMPT_SHA256:
        raise RuntimeError(f"judge prompt changed: sha256 {actual} != {SYSTEM_PROMPT_SHA256}")
''')
text = '\n\n'.join(out)
open(out_path, 'w', encoding='utf-8', newline='\n').write(text)
print('prompt sha', prompt_sha, 'file sha', file_sha)
