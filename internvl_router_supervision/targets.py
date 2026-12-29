"""CPU target transforms and a shared, budget-feasible allocation policy."""
import heapq
import numpy as np

K = np.array([8, 16, 32, 64, 128, 256, 512])


def degradation(delta):
    return -np.expm1(-np.maximum(np.asarray(delta, dtype=np.float64), 0))


def isotonic(y):
    """Unweighted PAVA projection onto non-increasing curves (no sklearn dependency)."""
    out = np.empty_like(y, dtype=np.float64)
    for row, curve in enumerate(y):
        blocks = []
        for value in curve:
            blocks.append([float(value), 1])
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
                b, n = blocks.pop()
                a, m = blocks.pop()
                blocks.append([(a*m+b*n)/(m+n), m+n])
        out[row] = np.concatenate([np.repeat(a, n) for a, n in blocks])
    return out


def allocate(cost, budget):
    """Lagrange search + positive-gain repair. Feasible heuristic, NOT exact oracle.

    Accepts arbitrary row costs, including -log probabilities. Row constants cancel.
    Returns a valid dual lower bound on the discrete constrained objective.
    """
    cost = np.asarray(cost, np.float64)
    if cost.ndim != 2 or cost.shape[1] != 7 or not len(cost) or not np.isfinite(cost).all():
        raise ValueError('Expected nonempty finite [N,7] cost')
    if not 8 <= budget <= 512:
        raise ValueError('Budget outside [8,512]')
    limit = int(np.floor(len(cost)*budget))
    lo, hi = 0., 1.
    labels = cost.argmin(1)
    if K[labels].sum() > limit:
        while K[(cost + hi*K).argmin(1)].sum() > limit:
            hi *= 2
        for _ in range(64):
            mid = (lo+hi)/2
            trial = (cost+mid*K).argmin(1)
            if K[trial].sum() > limit:
                lo = mid
            else:
                hi, labels = mid, trial
    else:
        hi = 0.
    bound = float((cost+hi*K).min(1).sum() - hi*limit)
    left = limit-int(K[labels].sum())
    queue = []

    def enqueue(i):
        old = labels[i]
        for new in range(old+1, 7):
            tokens = int(K[new]-K[old])
            gain = cost[i, old]-cost[i, new]
            if tokens <= left and gain > 0:
                heapq.heappush(queue, (-gain/tokens, tokens, i, old, new))

    for i in range(len(labels)):
        enqueue(i)
    while queue:
        _, tokens, i, old, new = heapq.heappop(queue)
        if labels[i] == old and tokens <= left:
            labels[i] = new
            left -= tokens
            enqueue(i)
    objective = float(cost[np.arange(len(cost)), labels].sum())
    return labels, dict(mean_k=float(K[labels].mean()), unused_tokens=int(left),
                        objective=objective, dual_bound=bound, gap=objective-bound,
                        optimal=bool(objective-bound < 1e-7))


def oracle(cost, budget, seconds=120):
    """Exact MILP formulation; expose time-limit status/gap, never relabel heuristic as exact."""
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix
    n, m = cost.shape
    feasible, info = allocate(cost, budget)
    cols = np.arange(n*m)
    rows = np.repeat(np.arange(n), m)
    matrix = coo_matrix((np.r_[np.ones(n*m), np.tile(K, n)],
                         (np.r_[rows, np.full(n*m, n)], np.r_[cols, cols])), shape=(n+1,n*m)).tocsc()
    result = milp(np.asarray(cost).ravel(), integrality=np.ones(n*m), bounds=Bounds(0,1),
                  constraints=LinearConstraint(matrix, np.r_[np.ones(n), -np.inf],
                                               np.r_[np.ones(n), np.floor(n*budget)]),
                  options=dict(time_limit=float(seconds), mip_rel_gap=0.0))
    if result.x is not None:
        candidate = result.x.reshape(n,m).argmax(1)
        value = cost[np.arange(n), candidate].sum()
        if K[candidate].sum() <= np.floor(n*budget) and value <= info['objective']+1e-9:
            feasible = candidate
            info['objective'] = float(value)
    lower = getattr(result, 'mip_dual_bound', None)
    if lower is not None and np.isfinite(lower):
        info['dual_bound'] = max(info['dual_bound'], float(lower))
    info.update(gap=max(0., info['objective']-info['dual_bound']),
                optimal=bool(result.status == 0), solver_status=int(result.status), message=str(result.message))
    return feasible, info


def fit_stats(delta, train):
    x = delta[train].astype(np.float64)
    d = degradation(x)
    u = (d[:,:-1]-d[:,1:])/np.diff(K)
    return dict(mean=x.mean(0), std=np.maximum(x.std(0),1e-5),
                scale=max(float(np.median(np.abs(x))),1e-4),
                utility_scale=max(float(np.std(u)),1e-6),
                rank_temp=np.maximum(u.std(0),1e-6),
                rank_tie=np.maximum(u.std(0)*0.05,1e-8))


def power_fit(d):
    """Fit a*(K/8)^(-b), a in [0,1], b >= 0, to ORIGINAL curves in squared error."""
    from scipy.optimize import least_squares
    pars = []
    for curve in d:
        solution = least_squares(lambda p: p[0]*(K/8.)**(-p[1])-curve,
                                 [max(float(curve[0]),1e-5),0.5], bounds=([0,0],[1,20]))
        pars.append(solution.x)
    return np.asarray(pars, np.float32)


def targets(spec, delta, stats, quality=None):
    name = spec['method']
    d = degradation(delta)
    if name == 'T1a':
        return delta
    if name == 'T1b':
        return (delta-stats['mean'])/stats['std']
    if name == 'T1c':
        return np.sign(delta)*np.log1p(np.abs(delta)/stats['scale'])
    if name in ('T2a','T2b'):
        alpha = 1. if name == 'T2a' else spec['alpha']
        return (1-alpha)*d + alpha*isotonic(d)
    if name in ('T3a','T3b'):
        return (d[:,:-1]-d[:,1:])/np.diff(K)/stats['utility_scale']
    if name == 'T4a':
        okay = d <= spec['epsilon']
        return np.where(okay.any(1), okay.argmax(1),6)
    if name == 'T4c':
        c = d + spec['mu']*K
        z = -(c-c.min(1,keepdims=True))/spec['temperature']
        q = np.exp(z)
        return q/q.sum(1,keepdims=True)
    if name.startswith('T5'):
        if quality is None:
            raise ValueError('T5 requires measured answer quality, not NLL proxies')
        if name == 'T5a':
            return np.maximum(quality['full_score'][:,None]-quality['scores'],0)
        if name == 'T5b':
            return 1-quality['consistency']
        if name == 'T5c':
            return (~quality['correct']).astype(np.float32)
        q = np.maximum(quality['full_score'][:,None]-quality['scores'],0)
        return (1-spec['beta'])*d+spec['beta']*np.clip(q*stats['quality_scale'],0,1)
    return d
