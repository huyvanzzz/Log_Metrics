"""Prune2Drive view-adaptive ratio search (official: NNI TPE, scripts/run_drive_nni.py + drive_nni.py).

Official setup: search space view_i ~ uniform[0.1, 1.0] for 6 views, TPE, maximize
score = 0.5*language + 0.5*accuracy - 0.03*sum(ratios), 500 samples, up to 1000 trials.
Ours (agreed with the user): Optuna TPE with the same search space and weights,
ratios normalised so the total kept tokens equal the chosen budget (so the efficiency
term is constant and omitted), 100 trials x 500 validation samples by default.
language = official eval_language_score: BLEU-1..4/4/3 + ROUGE-L/3 + CIDEr/10/3 (PTB tokenised).
accuracy  = exact match on rows whose reference is a single letter (multiple choice).
CHOICE: rows are split into accuracy/language by the *reference* (official code splits
predictions and references independently, which can misalign the lists).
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
    sampler = optuna.samplers.TPESampler(seed=seed + rank, constant_liar=True)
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


def is_choice(text):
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
    """rows: dicts with prediction/reference. Returns dict(score, language, accuracy, n_choice)."""
    choice = [r for r in rows if is_choice(r['reference'])]
    text = [r for r in rows if not is_choice(r['reference'])]
    accuracy = sum(r['prediction'].strip() == r['reference'].strip() for r in choice) / len(choice) if choice else None
    language = language_score([r['prediction'] for r in text], [r['reference'] for r in text])
    value = 0.5 * language + 0.5 * accuracy if accuracy is not None else language
    return dict(score=value, language=language, accuracy=accuracy, n_choice=len(choice), n_language=len(text))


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
            outputs.extend(dict(prediction=x['prediction'], reference=r['answer']) for x, r in zip(result, batch))
            update(stage=f'trial {trial.number}', detail=f'{start + len(batch)}/{len(rows)} samples')
        value = score(outputs)
        trial.set_user_attr('counts', counts)
        for key in ('language', 'accuracy', 'n_choice', 'n_language'):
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
    value = dict(schema='prune2drive-tpe-best-v1', layer=exp['layer'], budget=exp['budget'],
                 tokens_per_view=exp['tokens_per_view'], ratios=ratios, counts=best.user_attrs['counts'],
                 score=best.value, trial=best.number, completed_trials=len(complete),
                 language=best.user_attrs.get('language'), accuracy=best.user_attrs.get('accuracy'),
                 cameras=['Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right'])
    atomic_json(root / 'best.json', value)
    trials = [dict(number=t.number, score=t.value, counts=t.user_attrs.get('counts'), **t.params,
                   language=t.user_attrs.get('language'), accuracy=t.user_attrs.get('accuracy')) for t in complete]
    atomic_json(root / 'trials.json', trials)
    return value
