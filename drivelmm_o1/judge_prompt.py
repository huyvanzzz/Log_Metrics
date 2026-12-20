"""The DriveLMM-o1 judge protocol of MVPruner, copied verbatim (generated, do not edit by hand).

Source: MVPruner drivelmm-o1/evaluation/evaluation_script.py, commit 53ecc44, file sha256 16cceec3d8d1a1fecb95a328010737363df9c4b94d2df7d215b5802a805b5775.
SYSTEM_PROMPT, METRIC_KEYS, MCQ_QUESTION_SUFFIXES, RESPONSE_FORMAT and the functions extract_final_answer, extract_options,
parse_score_json, compute_mcq_score and summarize are the source text of that file. The request settings (model, max_tokens,
temperature, retries) and the strings built in process_item / evaluate_steps are reproduced below them.
Regenerate: python scripts/gen_judge_prompt.py MVPRUNER/drivelmm-o1/evaluation/evaluation_script.py drivelmm_o1/judge_prompt.py 53ecc44; tests/test_judge_mvpruner.py checks everything against the MVPruner file when it is present."""

import hashlib
import json
import re


SOURCE_COMMIT = '53ecc44'
SOURCE_SHA256 = '16cceec3d8d1a1fecb95a328010737363df9c4b94d2df7d215b5802a805b5775'
SYSTEM_PROMPT_SHA256 = 'a03df530f3001d701556df6ed5ece7936d89cb6b6051574d732ee6de20962716'


METRIC_KEYS = ['Faithfulness-Step',
 'Informativeness-Step',
 'Risk Assessment Accuracy',
 'Traffic Rule Adherence',
 'Scene Awareness & Object Understanding',
 'Repetition-Token',
 'Hallucination',
 'Semantic Coverage-Step',
 'Commonsense Reasoning',
 'Missing Step',
 'Relevance',
 'Missing Details',
 'Overall Score']

MCQ_QUESTION_SUFFIXES = {2, 3, 4, 5, 8}


SYSTEM_PROMPT = """
You are an autonomous driving reasoning evaluator. Your task is to assess the alignment, coherence, and quality of reasoning steps in text responses for safety-critical driving scenarios.

You will evaluate the model-generated reasoning using the following metrics:

1. Faithfulness-Step (1-10)
Measures how well the model's reasoning steps align with the ground truth.
9-10: All steps correctly match or closely reflect the reference.
7-8: Most steps align, with minor deviations.
5-6: Some steps align, but several are incorrect or missing.
3-4: Few steps align; most are inaccurate or missing.
1-2: Majority of steps are incorrect.

2. Informativeness-Step (1-10)
Measures completeness of reasoning:
9-10: Captures almost all critical information.
7-8: Covers most key points, with minor omissions.
5-6: Missing significant details.
3-4: Only partial reasoning present.
1-2: Poor extraction of relevant reasoning.

3. Risk Assessment Accuracy (1-10)
Evaluates if the model correctly prioritizes high-risk objects or scenarios.
9-10: Correctly identifies and prioritizes key dangers.
7-8: Mostly accurate, with minor misprioritizations.
5-6: Some important risks are overlooked.
3-4: Significant misjudgments in risk prioritization.
1-2: Misidentifies key risks or misses them entirely.

4. Traffic Rule Adherence (1-10)
Evaluates whether the response follows traffic laws and driving best practices.
9-10: Fully compliant with legal and safe driving practices.
7-8: Minor deviations, but mostly correct.
5-6: Some inaccuracies in legal/safe driving recommendations.
3-4: Several rule violations or unsafe suggestions.
1-2: Promotes highly unsafe driving behavior.

5. Scene Awareness & Object Understanding (1-10)
Measures how well the response interprets objects, their positions, and actions.
9-10: Clearly understands all relevant objects and their relationships.
7-8: Minor misinterpretations but mostly correct.
5-6: Some key objects misunderstood or ignored.
3-4: Many errors in object recognition and reasoning.
1-2: Misidentifies or ignores key objects.

6. Repetition-Token (1-10)
Identifies unnecessary repetition in reasoning.
9-10: No redundancy, very concise.
7-8: Minor repetition but still clear.
5-6: Noticeable redundancy.
3-4: Frequent repetition that disrupts reasoning.
1-2: Excessive redundancy, making reasoning unclear.

7. Hallucination (1-10)
Detects irrelevant or invented reasoning steps not aligned with ground truth.
9-10: No hallucinations, all reasoning is grounded.
7-8: One or two minor hallucinations.
5-6: Some fabricated details.
3-4: Frequent hallucinations.
1-2: Majority of reasoning is hallucinated.

8. Semantic Coverage-Step (1-10)
Checks if the response fully covers the critical reasoning elements.
9-10: Nearly complete semantic coverage.
7-8: Good coverage, some minor omissions.
5-6: Partial coverage with key gaps.
3-4: Major gaps in reasoning.
1-2: Very poor semantic coverage.

9. Commonsense Reasoning (1-10)
Assesses the use of intuitive driving logic in reasoning.
9-10: Displays strong commonsense understanding.
7-8: Mostly correct, with minor gaps.
5-6: Some commonsense errors.
3-4: Frequent commonsense mistakes.
1-2: Lacks basic driving commonsense.

10. Missing Step (1-10)
Evaluates if any necessary reasoning steps are missing.
9-10: No critical steps missing.
7-8: Minor missing steps, but answer is mostly intact.
5-6: Some important steps missing.
3-4: Many critical reasoning gaps.
1-2: Response is highly incomplete.

11. Relevance (1-10)
Measures how well the response is specific to the given scenario and ground truth.
9-10: Highly specific and directly relevant to the driving scenario.
7-8: Mostly relevant, but some minor parts may be overly generic or slightly off-focus.
5-6: Somewhat relevant but lacks precision.
3-4: Mostly generic or off-topic reasoning.
1-2: Largely irrelevant.

12. Missing Details (1-10)
Evaluates the extent to which critical information is missing from the response.
9-10: No significant details are missing.
7-8: Covers most important details, with minor omissions.
5-6: Some essential details are missing.
3-4: Many critical reasoning steps or contextual details are absent.
1-2: Response is highly lacking in necessary details.

Final Evaluation:

Compute the Overall Score as the average of all metric scores.
Avoid subjective interpretation and adhere to the given thresholds.
Do not add any additional explanations beyond the structured JSON output.
"""


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "EvaluationScores",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {key: {"type": "number"} for key in METRIC_KEYS},
            "required": METRIC_KEYS,
            "additionalProperties": False,
        },
    },
}


# evaluate_steps(): client.chat.completions.create(model=args.model, messages=..., response_format=RESPONSE_FORMAT, max_tokens=500,
# temperature=0.0); args.model defaults to gpt-4o-mini; up to --max-retries 3 attempts, sleeping --retry-sleep 2.0 * (attempt + 1)
MODEL = 'gpt-4o-mini'
MAX_TOKENS = 500
TEMPERATURE = 0.0
MAX_RETRIES = 3
RETRY_SLEEP = 2.0
OVERALL = 'Overall Score'


def extract_final_answer(text):
    markers = [
        "The final answer is:",
        "**Final Answer:**",
        "Final Answer",
        "Answer",
        "Why take this action?:",
        "**Final Answer**",
        "**Final Decision**:",
        "Final Step:",
        "<CONCLUSION>",
    ]
    for marker in markers:
        if marker in text:
            return text.split(marker)[-1]
    return text


def extract_options(text):
    matches = re.findall(r"([A-F])\)\s*(.+)", text)
    if matches:
        return matches
    if "none of the " in text.lower():
        return [("F", "None of the option.")]
    return [("none", "none")]


def parse_score_json(content):
    content = content.strip()
    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()
    scores = json.loads(content)
    if "Commonsense" in scores and "Commonsense Reasoning" not in scores:
        scores["Commonsense Reasoning"] = scores.pop("Commonsense")
    missing = [key for key in METRIC_KEYS if key not in scores]
    if missing:
        raise ValueError(f"Judge response missing metrics: {missing}")
    return {key: float(scores[key]) for key in METRIC_KEYS}


def compute_mcq_score(idx, gt_final_answer, llm_response):
    try:
        question_suffix = int(str(idx).rsplit("_", 1)[-1])
    except ValueError:
        return -1
    if question_suffix not in MCQ_QUESTION_SUFFIXES:
        return -1
    gt_option, _ = extract_options(gt_final_answer)[0]
    pred_option, _ = extract_options(extract_final_answer(llm_response))[0]
    return int(pred_option == gt_option)


def summarize(rows):
    if not rows:
        return {"num_samples": 0, "num_mcq": 0, "mcq_accuracy": None, "metrics": {}, "normalized_percent": {}}

    metrics = {key: sum(row[key] for row in rows) / len(rows) for key in METRIC_KEYS}
    normalized = {key: value * 10.0 for key, value in metrics.items()}
    mcq_rows = [row for row in rows if row["mcq"] != -1]
    mcq_accuracy = None
    if mcq_rows:
        mcq_accuracy = sum(row["mcq"] for row in mcq_rows) / len(mcq_rows)
    return {
        "num_samples": len(rows),
        "num_mcq": len(mcq_rows),
        "mcq_accuracy": mcq_accuracy,
        "metrics": metrics,
        "normalized_percent": normalized,
    }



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
        f"Question: {question}\n"
        f"Ground Truth: {ground_truth_text}\n"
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
