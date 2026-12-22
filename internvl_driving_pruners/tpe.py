"""Prune2Drive view-adaptive ratio search (paper Sec. 3.2 + Suppl. Table 8; official NNI TPE in
scripts/run_drive_nni.py + drive_nni.py, commit af5b0ec).

Paper Table 8 (agreed with the user): 500 rows sampled from the training split, 100 TPE iterations, ratios in
[0.01, 1], initial ratio 0.9. Ratios are normalised so the kept tokens equal the fixed budget (153 / 76), so the
penalty term -lambda*sum(ratios) cannot change the token count and is dropped. The first trial is all
`initial_ratio`, i.e. the uniform split, so the search can only end at or above uniform on its own rows.
Pruning happens before decoder layer 1 in the search and at inference (official inference.py: fastv_k=1; the
released search script used 3, a mismatch we do not copy).

Trials run strictly one after another in a single worker (official trial_concurrency = 1); the notebook runs the
two budgets at the same time, one per GPU.

Reward (official drive_nni.py weights): 0.5*language + 0.5*accuracy.
  language = eval_language_score: BLEU-1..4/4/3 + ROUGE-L/3 + CIDEr/10/3 (PTB tokenised) on the rows that are
             not accuracy rows (the official code also splits the two groups);
  accuracy = exact match prediction == reference on the rows with a drivevqa_eval closed-vocabulary `acc_type`
             (the official accuracy counts single-letter multiple-choice answers, which this DriveLM split lacks).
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


def score(rows):
    """rows: dicts with prediction, reference and acc_type. Returns dict(score, language, accuracy, n_acc, ...)."""
    acc = [r for r in rows if r.get('acc_type')]
    text = [r for r in rows if not r.get('acc_type')]
    accuracy = sum(r['prediction'] == r['reference'] for r in acc) / len(acc) if acc else None
    language = language_score([r['prediction'] for r in text], [r['reference'] for r in text])
    value = 0.5 * language + 0.5 * accuracy if accuracy is not None else language
    return dict(score=value, language=language, accuracy=accuracy, n_acc=len(acc), n_language=len(text))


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
        value = score(outputs)
        trial.set_user_attr('counts', counts)
        for key in ('language', 'accuracy', 'n_acc', 'n_language'):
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
    value = dict(schema='prune2drive-tpe-best-v1', layer=exp['layer'], budget=exp['budget'], split=exp['split'],
                 search_space=exp['search_space'], ratios=ratios, counts=best.user_attrs['counts'],
                 uniform_score=uniform.value if uniform else None,
                 score=best.value, trial=best.number, completed_trials=len(complete),
                 language=best.user_attrs.get('language'), accuracy=best.user_attrs.get('accuracy'),
                 cameras=['Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right'])
    atomic_json(root / 'best.json', value)
    trials = [dict(number=t.number, score=t.value, counts=t.user_attrs.get('counts'), **t.params,
                   language=t.user_attrs.get('language'), accuracy=t.user_attrs.get('accuracy')) for t in complete]
    atomic_json(root / 'trials.json', trials)
    return value
