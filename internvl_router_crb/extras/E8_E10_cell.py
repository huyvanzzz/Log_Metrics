# E8–E10 · Paste as ONE cell after E0 and E1 finish. E2–E7 are optional.
E10_ALPHA = 1.0  # Soft-BCE + alpha * SmoothL1 on six adjacent probability drops


def install_advanced_extension(source, train, root):
    import hashlib
    import importlib
    import json
    import shutil
    from internvl_benchmark.store import digest

    base = source/'internvl_router_crb'
    old = ('E0', 'E1')
    required = [root/'inputs_meta.json', root/'E0/offline_val.npz']
    for v in old:
        required.extend(root/v/f for f in ('offline.json', 'offline_test.npz', 'model.json'))
    required.extend(root/v/'checkpoints/best.pt' for v in old)
    for path in [*required, train/'pooled.npy', train/'manifest.json', train/'version.json']:
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Run the original preparation and training cells first.')
    manifest = digest(train/'manifest.json')
    for v in old:
        meta = json.loads((root/v/'model.json').read_text())
        if meta['dataset'] != manifest or meta['inputs_meta'] != digest(root/'inputs_meta.json'):
            raise ValueError(f'{v} belongs to a different training dataset')

    # Keep the running notebook's original package, checkpoints and official routing intact.
    def adapt(module, *changes):
        code = (base/(module+'.py')).read_text(encoding='utf8')
        for before, after in changes:
            if code.count(before) != 1:
                raise RuntimeError(f'Unexpected CRB version in {module}: {before}')
            code = code.replace(before, after)
        return code

    files = {'__init__': """from internvl_router_crb import BUDGET, EPOCHS
VARIANTS = ('E0', 'E1', 'E8', 'E9', 'E10')
RESIDUAL = VARIANTS[2:]
"""}
    files['model'] = """import torch
from torch import nn
from internvl_router.model import Block
from internvl_router_crb.model import ResidualRouter, make_model as original_model


class AdvancedRouter(ResidualRouter):
    def __init__(self, variant, max_question):
        super().__init__(max_question, frozen=True)
        self.camera = nn.Embedding(6, 256)
        self.spatial = nn.Embedding(16, 256)
        for emb in (self.camera, self.spatial):
            nn.init.normal_(emb.weight, std=0.02)
        self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        self.blocks = nn.ModuleList(Block(256, 4, 512, 0.1) for _ in range(2 if variant == 'E9' else 0))
        self.gate = nn.Linear(512, 7) if variant == 'E8' else None

    def components(self, visual, question, mask):
        if visual.shape[1:] != (6, 16, 2048):
            raise ValueError('Expected [B,6,16,2048] MP4 features')
        with torch.no_grad():
            cls = self.text.encoder(question, mask)
            prior = self.text.head(cls)
        h = self.projection(visual.float())
        h = (h + self.camera.weight[None,:,None,:] + self.spatial.weight[None,None,:,:]).flatten(1, 2)
        if self.blocks:
            valid = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
            for block in self.blocks:
                h = block(h, valid)
        cross = self.attention(cls[:,None,:], h, h, need_weights=False)[0][:,0]
        correction = self.residual(cross)
        if self.gate is not None:
            gate = self.gate(torch.cat([cls, cross], dim=-1)).sigmoid()
            correction = gate * correction
        return prior, correction


def make_model(variant, max_question):
    if variant in ('E8', 'E9', 'E10'):
        return AdvancedRouter(variant, max_question)
    return original_model(variant, max_question)
"""
    # Keep the pinned loop's optimizer, batch RNG, checkpoints and resume logic.
    import inspect
    import math
    import internvl_router_reg.training as pinned
    if not math.isfinite(E10_ALPHA) or E10_ALPHA <= 0:
        raise ValueError('E10_ALPHA must be positive and finite')
    files['objective'] = f'ALPHA = {float(E10_ALPHA)!r}\n' + """import torch.nn.functional as F


def marginal_loss(logits, targets):
    pred = logits.sigmoid()
    return F.smooth_l1_loss(pred[:, :-1] - pred[:, 1:],
                            targets[:, :-1] - targets[:, 1:], beta=1.0)
"""
    loop = inspect.getsource(pinned)
    for before, after in [
        ('from .losses import loss_fn', 'from internvl_router_reg.losses import loss_fn\nfrom .objective import ALPHA, marginal_loss'),
        ('    criterion = loss_fn(loss_name)', "    criterion = loss_fn('soft_bce')"),
        ('        for step in range(steps):', '        marginal_sum = 0.0\n        for step in range(steps):'),
        ('            loss = criterion(logits, train_targets[index].to(logits.device))', """            targets = train_targets[index].to(logits.device)
            bce = criterion(logits, targets)
            loss = bce
            if loss_name == 'soft_bce_marginal':
                marginal = marginal_loss(logits, targets)
                loss = bce + ALPHA * marginal
                marginal_sum += marginal.detach().item() * len(index)"""),
        ('total + value * len(index)', 'total + bce.detach().item() * len(index)'),
        ('        history.append(row)', """        if loss_name == 'soft_bce_marginal':
            row['train_marginal'] = marginal_sum / seen
            row['train_objective'] = row['train_loss'] + ALPHA * row['train_marginal']
        history.append(row)""")]:
        if loop.count(before) != 1:
            raise RuntimeError(f'Unexpected training loop: {before}')
        loop = loop.replace(before, after)
    files['loop'] = loop
    files['metrics'] = adapt('metrics',
        ("variant in ('E2', 'E3')", "variant not in ('E0', 'E1')"),
        ('    return (2 * projections', """    extra = 0
    if variant in ('E8', 'E9', 'E10'):
        extra = 2*(2+2*96)*256**2 + 4*96*256
    if variant == 'E9':
        extra += 2 * (8*96*256**2 + 4*96**2*256 + 4*96*256*512)
    if variant == 'E8':
        extra += 2*512*7
    return (extra + 2 * projections"""))
    files['training'] = adapt('training',
        ('from .data import MAX_Q', 'from internvl_router_crb.data import MAX_Q'),
        ('from internvl_router_reg.training import train', 'from .loop import train\nfrom .objective import ALPHA'),
        ("state['loss'] != 'soft_bce'", "state['loss'] != meta.get('objective', 'soft_bce')"),
        ("loss_name='soft_bce'", "loss_name=meta['objective']"),
        ("if variant == 'E3':\n        for key", "if variant in RESIDUAL:\n        for key"),
        ("if variant == 'E3':\n                ref", "if variant in RESIDUAL:\n                ref"),
        ("    fingerprint = identity(meta)", """    meta['extension'] = digest(output/'extension.json')
    meta['objective'] = 'soft_bce_marginal' if variant == 'E10' else 'soft_bce'
    meta['alpha'] = ALPHA if variant == 'E10' else 0.
    fingerprint = identity(meta)"""))
    files['runner'] = adapt('runner',
        ('def waves(mode, variants, work, output, source):', 'def waves(mode, variants, work, output, source, slot):'),
        ('size = min(torch.cuda.device_count(), 2)', 'size = 1'),
        ('for gpu, name in enumerate(variants[start:start+size]):', 'for name in variants[start:start+size]:\n                gpu = slot'),
        ('            while any(p.poll()', '''            last = {}
            while any(p.poll()'''),
        ('                time.sleep(5)', '''                for variant in jobs:
                    count = len(list((output/variant).glob('val_*.json')))
                    if count != last.get(variant):
                        last[variant] = count
                        print(f'{variant}: {count}/10 epochs validated', flush=True)
                time.sleep(5)'''))
    files['diagnostics'] = adapt('diagnostics',
        ("model = load_best(output, 'E1', device)",
         "models = {v: load_best(output, v, device) for v in VARIANTS[1:]}"),
        ('Only E1 needs a fresh joint forward.', 'Recompute attention for question-dependent routers.'),
        ("if name == 'E1':", "if name in models:"),
        ('predict_logits(model, shuffled', 'predict_logits(models[name], shuffled'))
    colors = ['#2964ae','#7955b8','#018974','#c44128','#e48b16']
    files['report'] = adapt('report',
        ("dict(zip(('E0','E1','E2','E3'), ('#2964ae','#7955b8','#018974','#aa3666')))",
         f'dict(zip(variants, {colors!r}))'))
    files['plots'] = adapt('plots',
        ('group.sensitivity, .23,', "group.set_index('variant').loc[list(VARIANTS[1:]), 'sensitivity'], .23,"),
        ('group.sensitivity_std.fillna(0)', "group.set_index('variant').loc[list(VARIANTS[1:]), 'sensitivity_std'].fillna(0)"),
        ("['#2964ae', '#7955b8', '#018974', '#aa3666']", repr(colors)),
        ('range(3), VARIANTS', 'range(4), VARIANTS'),
        ('2, 7, figsize=(18, 6)', '3, 7, figsize=(18, 9)'),
        ('hist, panels = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)',
         'hist, panels = plt.subplots(1, 3, figsize=(17, 4), constrained_layout=True)\n    panels = panels.ravel()'))
    signature = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    package = 'crb_advanced_'+signature[:12]
    folder = source/package
    folder.mkdir(exist_ok=True)
    for name, code in files.items():
        compile(code, name, 'exec')
        (folder/(name+'.py')).write_text(code, encoding='utf8')
    importlib.invalidate_caches()
    out = root/'attention_e8_e10'
    if E10_ALPHA != 1.0:
        out = root/f'attention_e8_e10_alpha_{E10_ALPHA:g}_run'
    out.mkdir(exist_ok=True)
    receipt = out/'extension.json'
    identity = dict(code=signature, alpha=E10_ALPHA, checkpoints={v:digest(root/v/'model.json') for v in old})
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise RuntimeError('Existing attention results use different code or checkpoints. Select a fresh output folder.')
    receipt.write_text(json.dumps(identity, sort_keys=True))
    # Copy only the two baselines needed by the reports and interventions.
    for path in required:
        dest = out/path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    return package, out


def run_advanced_extension(source, train, root):
    import gc
    import importlib
    import torch
    from IPython.display import display, FileLink, Image
    package, out = install_advanced_extension(source, train, root)
    runner = importlib.import_module(package+'.runner')
    print('Results:', out, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    from concurrent.futures import ThreadPoolExecutor

    def worker(slot, names):
        for done in runner.waves('train', names, train, out, source, slot):
            print('Completed', done, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('Enable GPU in Kaggle settings.')
    queues = [('E8', 'E10'), ('E9',)] if torch.cuda.device_count() >= 2 else [('E8', 'E9', 'E10')]
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        jobs = [pool.submit(worker, slot, names) for slot, names in enumerate(queues)]
        for job in jobs:
            job.result()
    show_advanced_results(package, train, out, display, Image)
    gc.collect()
    torch.cuda.empty_cache()
    display(FileLink(str(runner.bundle(out, 'train'))))


def show_advanced_results(package, train, out, display, Image, device='cuda:0'):
    import importlib
    import pandas as pd
    variants = importlib.import_module(package).VARIANTS
    summary = importlib.import_module(package+'.report').plot(out, variants)
    import numpy as np
    from internvl_router.labels import degradation
    from internvl_router.data import load_dataset
    from internvl_router.config import K_VALUES
    a = load_dataset(train)['arrays']
    test = np.flatnonzero(a['split'] == 2)
    truth = degradation(a['delta'][test])
    metrics = []
    for v in variants:
        with np.load(out/v/'offline_test.npz') as pack:
            np.testing.assert_array_equal(pack['rows'], test)
            error = abs(np.diff(pack['d_hat'], axis=1) - np.diff(truth, axis=1))
        metrics.append(dict(variant=v, marginal_mae=error.mean(),
                            **{f'mae_{k}_{2*k}':error[:,i].mean() for i,k in enumerate(K_VALUES[:-1])}))
    frame = pd.DataFrame(summary)
    comparison = frame[frame.split == 'test'].merge(pd.DataFrame(metrics), on='variant')
    for v in ('E0','E1'):
        for metric in ('soft_bce','mae','marginal_mae','deg_pct','cvar95_pct'):
            comparison[f'{metric}_gain_vs_{v}'] = comparison.loc[comparison.variant == v,metric].item()-comparison[metric]
    comparison.to_csv(out/'test_comparison.csv', index=False)
    display(frame)
    print('Internal test · positive gains indicate lower errors or lower degradation')
    display(comparison[['variant','marginal_mae']+[c for c in comparison if '_gain_vs_' in c]])
    for name in ('curves', 'pareto'):
        display(Image(filename=str(out/(name+'.png'))))
    print('Internal test · paired visual shuffles and corrections', flush=True)
    tables = importlib.import_module(package+'.diagnostics').analyze(train, out, device=device)
    for name in ('interventions','coverage','shuffle_summary','correction'):
        display(tables[name])
    for name in ('comparison','budgets','contributions','errors','residuals'):
        display(Image(filename=str(out/(name+'.png'))))


run_advanced_extension(SOURCE, TRAIN, OUTPUT_ROOT)
