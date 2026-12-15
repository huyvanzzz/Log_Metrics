"""Choose K from predicted degradation curves: argmax_k [(1 - d_hat_k) - lambda * cost_k] (numpy only).

cost_k is the real LLM prefill TFLOPs of the sample at budget K (it follows from the prompt length), so the small attention
term that grows with the sequence length is included without a separate rule."""
import math
import numpy as np
from internvl_router.config import K_VALUES, VISUAL_TOKENS
from internvl_router.flops import llm_prefill_flops, physical_tokens
from .config import LAMBDA_BOUNDS, LAMBDA_ITERATIONS, OUTPUTS

K_ARRAY = np.asarray(K_VALUES)


def router_flops(question_tokens, *, cells):
    """Router forward FLOPs with the seven-output head (same convention as internvl_router.flops.router_flops)."""
    from internvl_router.flops import router_flops as base
    return base(question_tokens, cells=cells, classes=OUTPUTS)


def cost_matrix(prompt_length):
    """[N,7] LLM prefill TFLOPs of every sample at every budget."""
    prompt = np.asarray(prompt_length, dtype=np.int64)[:, None]
    return llm_prefill_flops(physical_tokens(prompt, K_ARRAY[None, :])) / 1e12


def choose(d_hat, cost, lam):
    """Class index per row. np.argmax returns the first maximum, so exact ties go to the smaller K."""
    score = (1.0 - np.asarray(d_hat, dtype=np.float64)) - lam * np.asarray(cost, dtype=np.float64)
    return score.argmax(1).astype(np.int64)


def mean_k(classes):
    return float(K_ARRAY[np.asarray(classes)].mean())


def calibrate_lambda(d_hat, cost, target):
    """Bisection on log(lambda) so the mean K is as close as possible to `target` (needs predictions only, no labels).

    The mean K never increases with lambda, so the search brackets the target; K is discrete, so the closest reachable value is
    returned together with the value actually reached."""
    low, high = map(math.log, LAMBDA_BOUNDS)
    evaluated = []

    def probe(log_lam):
        classes = choose(d_hat, cost, math.exp(log_lam))
        value = mean_k(classes)
        evaluated.append((abs(value - target), math.exp(log_lam), value, classes))
        return value

    at_low, at_high = probe(low), probe(high)
    bracketed = at_low >= target >= at_high
    if bracketed:
        for _ in range(LAMBDA_ITERATIONS):
            mid = (low + high) / 2
            if probe(mid) > target:
                low = mid
            else:
                high = mid
    error, lam, value, classes = min(evaluated, key=lambda item: item[0])
    return dict(lam=lam, mean_k=value, target=float(target), classes=classes, reached=bool(error <= 1.0), bracketed=bool(bracketed))


def flops_summary(prompt_length, k, question_tokens, *, cells, with_router=True):
    """Per-sample mean FLOPs from the router onwards (router + pruned LLM prefill) and the unpruned LLM reference."""
    prompt_length = np.asarray(prompt_length)
    router = router_flops(question_tokens, cells=cells) if with_router else np.zeros(prompt_length.shape)
    llm = llm_prefill_flops(physical_tokens(prompt_length, k))
    base = llm_prefill_flops(physical_tokens(prompt_length, np.full(prompt_length.shape, VISUAL_TOKENS)))
    return dict(router=float(router.mean()), llm=float(llm.mean()), total=float((router + llm).mean()), base_llm=float(base.mean()),
                ratio_to_base=float((router + llm).mean() / base.mean()))
