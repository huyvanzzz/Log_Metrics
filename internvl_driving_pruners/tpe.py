"""Prune2Drive view-adaptive ratio search (paper Sec. 3.2 + Suppl. Table 8; official NNI TPE in
scripts/run_drive_nni.py + drive_nni.py, commit af5b0ec).

Settings agreed with the user (2026-12-24), each with its source:
* rows: the training split in file order, rows [500, 1000) (official drive_nni.py: data_all[500:1000]; the paper
  says "randomly sampled from the training set", and this file is already shuffled: 475 frames in these 500 rows);
* 100 TPE iterations, ratios in [0.01, 1], first trial all 0.9 (paper Table 8);
* tokens kept per view in a trial = int(256 * alpha_v * 0.1 * 6), NOT normalised, as the official code
  (llava_arch.py: fastv_r = fused * 0.1 * len(fused); kept = int(tokens * fastv_r)). So sum(alpha) sets the total
  and the penalty acts on it;
* score = 0.5 * language + 0.5 * ACC - penalty * sum(alpha), penalty = 0.05 (paper Eq. 2 + Table 8; the code
  uses 0.03). ACC = exact match on the yes/no rows only (drivevqa_eval `yes_no` template rule); every other row is
  scored by language. Deviation: the paper has no ACC; drive_nni.py counts single-letter answers, which this
  dataset does not have (0 of 341,381 train rows); the DriveLM evaluation scores yes/no rows by accuracy.
  language = eval_language_score: BLEU-1..4/4/3 + ROUGE-L/3 + CIDEr/10/3 (PTB tokenised).
* pruning before decoder layer 1 (official inference.py fastv_k=1; the released search script used 3).

The search keeps the raw alphas. The benchmark normalises them so the kept tokens equal its fixed budget
(153 / 76), the same way for every budget (official: change the hard-coded 0.1). One search serves all budgets.
Trials run strictly one after another in a single worker (official trial_concurrency = 1).
"""
from pathlib import Path

from internvl_benchmark.store import atomic_json, read_json, read_jsonl

STUDY = 'prune2drive'


def _storage(root):
    import optuna
    path = Path(root) / 'tpe_journal.log'
    journal = optuna.storages.journal
    # Open-file lock: portable (the default symlink lock needs extra rights on Windows).
    backend = journal.JournalFileBackend(str(path), lock_obj=journal.JournalFileOpenLock(str(path)))
    return optuna.storages.JournalStorage(backend)


def _study(root, seed, rank=0):
    import optuna
    # One worker, one trial at a time (official run_drive_nni.py: trial_concurrency = 1).
    sampler = optuna.samplers.TPESampler(seed=seed + rank)
    return optuna.create_study(study_name=STUDY, storage=_storage(root), direction='maximize', sampler=sampler,
                               load_if_exists=True)


def finished_trials(root):
    import optuna
    if not (Path(root) / 'tpe_journal.log').exists():
        return 0
    study = optuna.load_study(study_name=STUDY, storage=_storage(root))
    return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)


def mark_stale_running(root):
    """After a crash/kernel restart no worker is alive: RUNNING trials can never finish."""
    import optuna
    if not (Path(root) / 'tpe_journal.log').exists():
        return 0
    storage = _storage(root)
    study = optuna.load_study(study_name=STUDY, storage=storage)
    stale = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
    for t in stale:
        storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    return len(stale)


def enqueue_initial(root):
    """Paper Table 8 'initial pruning ratio': the first trial uses `initial_ratio` for every view (uniform)."""
    exp = read_json(Path(root) / 'run.json')['experiment']
    study = _study(root, exp['seed'])
    if not study.trials:
        study.enqueue_trial({f'view_{i + 1}': exp['initial_ratio'] for i in range(6)})


SEARCH_RULE = 'int(256*alpha*0.1*6)'


def search_counts(ratios, tokens_per_view=256):
    """Kept tokens per view during the search: int(tokens * alpha_v * 0.1 * views), not normalised, as the official
    llava_arch.py (fastv_r = fused * 0.1 * len(fused); kept = int(tokens * fastv_r)). At least 1."""
    views = len(ratios)
    return [max(1, min(tokens_per_view, int(tokens_per_view * float(a) * 0.1 * views))) for a in ratios]


def is_choice(text):
    """Official accuracy rows (single-letter answers); kept for reference, not used for DriveLM."""
    t = text.strip()
    return len(t) == 1 and t.isalpha()


def language_score(predictions, references):
    """Official eval_language_score weights on PTB-tokenised text."""
    if not predictions:
        return 0.0
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    tok = PTBTokenizer()
    gts = tok.tokenize({i: [{'caption': r}] for i, r in enumerate(references)})
    res = tok.tokenize({i: [{'caption': p}] for i, p in enumerate(predictions)})
    bleu, _ = Bleu(4).compute_score(gts, res)
    rouge, _ = Rouge().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)
    return sum(b / 4.0 / 3.0 for b in bleu) + rouge / 3.0 + cider / 10.0 / 3.0


def score(rows, ratios=(), penalty=0.0):
    """rows: dicts with prediction, reference and acc_type (truthy = ACC row).
    score = 0.5*language + 0.5*ACC - penalty*sum(ratios); language only if there are no ACC rows."""
    acc = [r for r in rows if r.get('acc_type')]
    text = [r for r in rows if not r.get('acc_type')]
    accuracy = sum(r['prediction'] == r['reference'] for r in acc) / len(acc) if acc else None
    language = language_score([r['prediction'] for r in text], [r['reference'] for r in text])
    reward = 0.5 * language + 0.5 * accuracy if accuracy is not None else language
    cost = float(penalty) * float(sum(ratios))
    return dict(score=reward - cost, reward=reward, penalty=cost, language=language, accuracy=accuracy,
                n_acc=len(acc), n_language=len(text))


def run(root, model, tokenizer, cache, rank, *, update, check):
    """Worker loop: keep running trials until the study has `trials` completed trials."""
    import optuna
    from .bench import run_batch
    from .prune2drive import make_plan, view_counts
    root = Path(root)
    run_info = read_json(root / 'run.json')['experiment']
    rows = read_jsonl(root / 'inputs.jsonl')
    target, batch_size = run_info['trials'], run_info['batch_size']
    study = _study(root, run_info['seed'], rank)
    low, high = run_info['search_space']

    def objective(trial):
        ratios = [trial.suggest_float(f'view_{i + 1}', low, high) for i in range(6)]
        if run_info.get('search_rule') == SEARCH_RULE:  # not normalised; penalty on sum(alpha)
            counts = search_counts(ratios)
        else:  # older runs: ratios normalised to a fixed budget
            counts = view_counts(ratios, run_info['budget'])
        plan = make_plan(run_info['layer'], counts)
        outputs = []
        for start in range(0, len(rows), batch_size):
            check()
            batch = rows[start:start + batch_size]
            result, _ = run_batch(model, tokenizer, batch, [cache[r['feature_index']] for r in batch], plan)
            outputs.extend(dict(prediction=x['prediction'], reference=r['answer'], acc_type=r.get('acc_type'))
                           for x, r in zip(result, batch))
            update(stage=f'trial {trial.number}', detail=f'{start + len(batch)}/{len(rows)} samples')
        value = score(outputs, ratios, run_info.get('penalty', 0.0))
        trial.set_user_attr('counts', counts)
        for key in ('reward', 'penalty', 'language', 'accuracy', 'n_acc', 'n_language'):
            trial.set_user_attr(key, value[key])
        return value['score']

    while True:
        done = finished_trials(root)
        update(stage='tpe', processed=done, total=target)
        if done >= target:
            break
        study.optimize(objective, n_trials=1, catch=())


def write_best(root):
    """Summarise the study; writes best.json consumable by benchmark configs ('tpe:<path>')."""
    import optuna
    root = Path(root)
    exp = read_json(root / 'run.json')['experiment']
    study = optuna.load_study(study_name=STUDY, storage=_storage(root))
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise ValueError('No completed TPE trials')
    best = max(complete, key=lambda t: t.value)
    ratios = [best.params[f'view_{i + 1}'] for i in range(6)]
    uniform = next((t for t in complete if len({round(v, 12) for v in t.params.values()}) == 1), None)
    if exp.get('search_rule') == SEARCH_RULE:
        schema = 'prune2drive-tpe-best-v2'
        extra = dict(search_rule=exp['search_rule'], penalty=exp['penalty'], rows=exp['rows'], sum_ratios=sum(ratios),
                     search_tokens=sum(best.user_attrs['counts']), reward=best.user_attrs.get('reward'),
                     note='raw ratios; the benchmark normalises them to its fixed budget')
    else:
        schema, extra = 'prune2drive-tpe-best-v1', {}
    value = dict(schema=schema, layer=exp['layer'], budget=exp.get('budget'), split=exp['split'], **extra,
                 search_space=exp['search_space'], ratios=ratios, counts=best.user_attrs['counts'],
                 uniform_score=uniform.value if uniform else None,
                 score=best.value, trial=best.number, completed_trials=len(complete),
                 language=best.user_attrs.get('language'), accuracy=best.user_attrs.get('accuracy'),
                 cameras=['Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right'])
    atomic_json(root / 'best.json', value)
    trials = [dict(number=t.number, score=t.value, counts=t.user_attrs.get('counts'), **t.params,
                   reward=t.user_attrs.get('reward'), penalty=t.user_attrs.get('penalty'),
                   language=t.user_attrs.get('language'), accuracy=t.user_attrs.get('accuracy')) for t in complete]
    atomic_json(root / 'trials.json', trials)
    return value
