"""User-facing configuration of the three methods and its validation."""
import copy

from .common import LLM_LAYERS, TOKENS_PER_VIEW

SCHEMA = 'internvl-driving-pruners-v1'
VIEWS = 6
GENERATION = dict(max_new_tokens=512, eos_token_id=92542, pad_token_id=2, greedy=True)

DEFAULT_CONFIGS = [
    dict(method='prune2drive', layer=1, tokens_per_view=64, ratios='uniform'),
    dict(method='mvpruner', stage1_layer=0, stage2_layer=12, total_tokens=153, relevance_norm='raw'),
    dict(method='map', tokens_per_view=64, mode='global', k0_ratio=0.5, predictor=''),
    dict(method='map', tokens_per_view=64, mode='per_view', k0_ratio=0.5, predictor=''),
]


def _layer(value, name):
    if type(value) is not int or not 0 <= value < LLM_LAYERS:
        raise ValueError(f'{name} must be an integer 0..{LLM_LAYERS - 1}')
    return value


def _keep(value):
    if type(value) is not int or not 1 <= value <= TOKENS_PER_VIEW:
        raise ValueError(f'tokens_per_view must be an integer 1..{TOKENS_PER_VIEW}')
    return value


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
        raise ValueError(f'{name} must be a number in (0, 1]')
    return float(value)


def normalize_config(config):
    """Validate one config dict and return a canonical copy (with a stable `name`)."""
    c = copy.deepcopy(dict(config))
    method = c.get('method')
    if method == 'full':
        c = dict(method='full')
        name = 'full'
    elif method == 'prune2drive':
        c['layer'] = _layer(c.get('layer', 1), 'layer')
        visual = VIEWS * TOKENS_PER_VIEW
        if c.get('total_tokens') is not None:
            # Paper convention ("Retain 72 tokens per image"): kept visual tokens from `layer` onward, all views.
            if 'tokens_per_view' in config:
                raise ValueError('give either total_tokens or tokens_per_view, not both')
            total = c['total_tokens']
            if type(total) is not int or not VIEWS <= total <= visual:
                raise ValueError(f'total_tokens must be an integer {VIEWS}..{visual}')
            c['budget'], size = total, f't{total:04d}'
        else:
            c['tokens_per_view'] = _keep(c.get('tokens_per_view', 64))
            c['budget'], size = c['tokens_per_view'] * VIEWS, f"k{c['tokens_per_view']:03d}"
        ratios = c.get('ratios', 'uniform')
        if ratios == 'uniform':
            ratios = [1.0] * VIEWS
        elif isinstance(ratios, str):
            if not ratios.startswith('tpe:'):
                raise ValueError("ratios must be 'uniform', 'tpe:<best.json path>' or 6 numbers")
        else:
            ratios = [float(r) for r in ratios]
            if len(ratios) != VIEWS or any(not r > 0 for r in ratios):
                raise ValueError('ratios must have 6 positive numbers')
        c['ratios'] = ratios
        tag = 'uniform' if ratios == [1.0] * VIEWS else 'tpe' if isinstance(ratios, str) else 'custom'
        name = f"prune2drive_l{c['layer']:02d}_{size}_{tag}"
    elif method == 'mvpruner':
        c['stage1_layer'] = _layer(c.get('stage1_layer', 0), 'stage1_layer')
        c['stage2_layer'] = _layer(c.get('stage2_layer', 12), 'stage2_layer')
        if c['stage1_layer'] >= c['stage2_layer']:
            raise ValueError('stage1_layer must be smaller than stage2_layer')
        from .mvpruner import average_tokens, budget_from_average
        visual = VIEWS * TOKENS_PER_VIEW
        c['relevance_norm'] = c.get('relevance_norm', 'raw')
        if c['relevance_norm'] not in ('minmax', 'raw'):
            raise ValueError("relevance_norm must be 'raw' (paper) or 'minmax'")
        stages = f"s{c['stage1_layer']:02d}-{c['stage2_layer']:02d}"
        if c.get('total_tokens') is not None:
            # Paper Sec. 4.1: budget = visual tokens averaged over all LLM layers, stage ratios r and r^2.
            if 'r1' in config or 'r2' in config:
                raise ValueError('give either total_tokens or r1/r2, not both')
            total = c['total_tokens']
            if type(total) is not int or not VIEWS <= total < visual:
                raise ValueError(f'total_tokens must be an integer {VIEWS}..{visual - 1}')
            c['k1_total'], c['k2_total'] = budget_from_average(total, c['stage1_layer'], c['stage2_layer'],
                                                               layers=LLM_LAYERS, visual=visual)
            name = f"mvpruner_t{total:04d}_{stages}_{c['relevance_norm']}"
        else:
            c['r1'] = _fraction(c.get('r1', 0.5), 'r1')
            c['r2'] = _fraction(c.get('r2', 0.5), 'r2')
            c['k1_total'] = int(round(c['r1'] * visual))
            c['k2_total'] = int(round(c['r2'] * c['k1_total']))
            name = f"mvpruner_{stages}_r1-{c['r1']:.3f}_r2-{c['r2']:.3f}_{c['relevance_norm']}"
        if not VIEWS <= c['k2_total'] <= c['k1_total']:
            raise ValueError(f"MVPruner budget needs {VIEWS} <= K2 <= K1 (got K1={c['k1_total']}, K2={c['k2_total']})")
        c['avg_visual_tokens'] = average_tokens(c['k1_total'], c['k2_total'], c['stage1_layer'], c['stage2_layer'],
                                                layers=LLM_LAYERS, visual=visual)
    elif method == 'map':
        c['mode'] = c.get('mode', 'global')
        if c['mode'] not in ('global', 'per_view'):
            raise ValueError("mode must be 'global' or 'per_view'")
        total = c.get('total_tokens')
        if total is not None:
            # Budget over all cameras together (e.g. 153 = 10% of 1536); global mode only.
            if c['mode'] != 'global':
                raise ValueError("total_tokens needs mode='global' (per_view uses tokens_per_view)")
            if 'tokens_per_view' in config:
                raise ValueError('give either total_tokens or tokens_per_view, not both')
            if type(total) is not int or not 1 <= total <= VIEWS * TOKENS_PER_VIEW:
                raise ValueError(f'total_tokens must be an integer 1..{VIEWS * TOKENS_PER_VIEW}')
            c.pop('tokens_per_view', None)
        else:
            c['tokens_per_view'] = _keep(c.get('tokens_per_view', 64))
        c['total_tokens'] = total
        k0 = c.get('k0_ratio', 0.5)
        if isinstance(k0, bool) or not isinstance(k0, (int, float)) or not 0 <= k0 <= 1:
            raise ValueError('k0_ratio must be in [0, 1]')
        c['k0_ratio'] = float(k0)
        c['predictor'] = str(c.get('predictor', ''))
        if total is None:
            name = f"map_{c['mode']}_k{c['tokens_per_view']:03d}_k0-{c['k0_ratio']:.2f}"
        else:  # k0_ratio == 1.0 keeps the top-K only (no diversity step)
            selection = 'topk' if c['k0_ratio'] == 1.0 else f"div-k0-{c['k0_ratio']:.2f}"
            name = f"map_global_t{total:04d}_{selection}"
    elif method == 'direct':
        # Direct (oracle) pruning before layer 0 from full-model attention computed offline; no predictor.
        c['score'] = c.get('score')
        if c['score'] not in ('sum24', 'qcts'):
            raise ValueError("direct score must be 'sum24' or 'qcts'")
        total = c.get('total_tokens')
        if type(total) is not int or not 1 <= total <= VIEWS * TOKENS_PER_VIEW:
            raise ValueError(f'total_tokens must be an integer 1..{VIEWS * TOKENS_PER_VIEW}')
        if c['score'] == 'sum24':
            c['query'] = c.get('query', 'last')
            if c['query'] not in ('last', 'mean', 'meanraw'):
                raise ValueError("sum24 query must be 'last' (prompt-attention export), 'mean' (question tokens, "
                                 "Eq. 1 renormalised per layer) or 'meanraw' (question tokens, not renormalised)")
            if c.get('k0') is not None:
                raise ValueError('k0 (diversity) applies to qcts only')
            c['k0'] = None
            name = f"direct_sum24-{c['query']}_t{total:04d}"
        else:
            # 'mean' = MAP Eq. 1 (head- then question-token-averaged); 'last' = last prompt token, as Sum24
            c['query'] = c.get('query', 'mean')
            if c['query'] not in ('mean', 'last'):
                raise ValueError("qcts query must be 'mean' (MAP Eq. 1) or 'last' (prompt-attention export)")
            k0 = c.get('k0')
            if k0 is not None and (type(k0) is not int or not 0 <= k0 < total):
                raise ValueError('k0 must be None (top-K) or an integer 0..total_tokens-1')
            c['k0'] = k0
            name = f"direct_qcts-{c['query']}_t{total:04d}_" + ('topk' if k0 is None else f'k0-{k0:04d}')
        c['source'] = f"{c['score']}-{c['query']}"
    elif method in ('hawk', 'hawk_ablation'):
        from .hawk import HEADS, SCOPES, ablation_name
        if c.get('scope') not in SCOPES:
            raise ValueError(f'{method} scope must be one of {SCOPES}')
        if method == 'hawk':
            total = c.get('total_tokens')
            if type(total) is not int or not 1 <= total <= VIEWS * TOKENS_PER_VIEW:
                raise ValueError(f'total_tokens must be an integer 1..{VIEWS * TOKENS_PER_VIEW}')
            if not isinstance(c.get('weights'), str) or not c['weights']:
                raise ValueError("hawk needs 'weights': path of weights/<scope>.json from the HAWK notebook")
            name = f"hawk_{c['scope']}_t{total:04d}"
        else:  # full model with one head blind to the visual tokens (offline head-weight measurement)
            if type(c.get('head')) is not int or not 0 <= c['head'] < HEADS:
                raise ValueError(f'head must be an integer 0..{HEADS - 1}')
            name = ablation_name(c['scope'], c['head'])
    elif method == 'prunesid':
        # Dyn version: total_tokens is the mean over the test questions, every frame has its own number (prunesid.py).
        total = c.get('total_tokens')
        if type(total) is not int or not VIEWS <= total <= VIEWS * TOKENS_PER_VIEW:
            raise ValueError(f'total_tokens must be an integer {VIEWS}..{VIEWS * TOKENS_PER_VIEW}')
        c['seed'] = c.get('seed', 0)
        if type(c['seed']) is not int:
            raise ValueError('seed must be an integer')
        c['dynamic'] = True
        name = f'prunesid_dyn_t{total:04d}'
    else:
        raise ValueError("method must be 'full', 'prune2drive', 'mvpruner', 'map', 'direct', 'hawk', 'hawk_ablation' "
                         "or 'prunesid'")
    c['name'] = str(config.get('name') or name)
    if not c['name'].replace('_', '').replace('-', '').replace('.', '').isalnum():
        raise ValueError('config name may only contain letters, digits, _, - and .')
    return c


def validate_configs(configs, batch_size):
    if not isinstance(configs, (list, tuple)) or not configs:
        raise ValueError('CONFIGS must be a non-empty list of dicts')
    result = [normalize_config(c) for c in configs]
    names = [c['name'] for c in result]
    if len(set(names)) != len(names):
        raise ValueError(f'Config names must be unique: {names}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return result


def assignments(names, ranks=2):
    """Round-robin configs over GPUs (keeps both GPUs busy for many configs)."""
    groups = [list(names[r::ranks]) for r in range(ranks)]
    return [g for g in groups if g]


def average_retention(visual_alive, total_visual):
    """Mean fraction of visual tokens alive over all LLM layers, averaged over rows."""
    layers = len(visual_alive)
    rows = len(visual_alive[0])
    return sum(visual_alive[l][r] for l in range(layers) for r in range(rows)) / (layers * rows * total_visual)
