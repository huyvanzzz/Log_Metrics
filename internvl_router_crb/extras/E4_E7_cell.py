# E4–E7 · Paste this entire cell after training E0–E3 in the same Kaggle session.
def install_attention_extension(source, train, root):
    import hashlib
    import importlib
    import json
    import shutil
    from internvl_benchmark.store import digest

    base = source/'internvl_router_crb'
    old = ('E0', 'E1', 'E2', 'E3')
    required = [train/'pooled.npy', train/'manifest.json', root/'inputs_meta.json']
    for v in old:
        required.extend(root/v/f for f in ('offline.json', 'offline_test.npz', 'model.json'))
    required.extend(root/v/'checkpoints/best.pt' for v in old[:2])
    for path in required:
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
VARIANTS = tuple('E'+str(i) for i in range(8))
RESIDUAL = VARIANTS[2:]
"""}
    files['model'] = """import torch
from torch import nn
from internvl_router.model import Block
from internvl_router_crb.model import ResidualRouter, make_model as original_model


class AttentionRouter(ResidualRouter):
    def __init__(self, variant, max_question):
        super().__init__(max_question, frozen=variant in ('E4', 'E6'))
        self.camera = nn.Embedding(6, 256)
        self.spatial = nn.Embedding(16, 256)
        for emb in (self.camera, self.spatial):
            nn.init.normal_(emb.weight, std=0.02)
        self.cross = variant in ('E6', 'E7')
        if self.cross:
            self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        else:
            self.blocks = nn.ModuleList(Block(256, 4, 512, 0.1) for _ in range(2))

    def components(self, visual, question, mask):
        if visual.shape[1:] != (6, 16, 2048):
            raise ValueError('Expected [B,6,16,2048] MP4 features')
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            cls = self.text.encoder(question, mask)
            prior = self.text.head(cls)
        h = self.projection(visual.float())
        h = (h + self.camera.weight[None,:,None,:] + self.spatial.weight[None,None,:,:]).flatten(1, 2)
        if self.cross:
            # A single text CLS query, 96 visual keys/values, no text skip connection.
            pooled = self.attention(cls[:,None,:], h, h, need_weights=False)[0][:,0]
        else:
            valid = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
            for block in self.blocks:
                h = block(h, valid)
            pooled = h.mean(1)
        return prior, self.residual(pooled)


def make_model(variant, max_question):
    if variant in ('E4', 'E5', 'E6', 'E7'):
        return AttentionRouter(variant, max_question)
    return original_model(variant, max_question)
"""
    files['metrics'] = adapt('metrics',
        ("variant in ('E2', 'E3')", "variant not in ('E0', 'E1')"),
        ('    return (2 * projections', """    extra = 0
    if variant in ('E4', 'E5'):
        extra = 2 * (8*96*256**2 + 4*96**2*256 + 4*96*256*512)
    elif variant in ('E6', 'E7'):
        extra = 2*(2+2*96)*256**2 + 4*96*256
    return (extra + 2 * projections"""))
    files['training'] = adapt('training',
        ('from .data import MAX_Q', 'from internvl_router_crb.data import MAX_Q'),
        ("if variant == 'E3':\n        for key", "if variant in ('E3','E4','E6'):\n        for key"),
        ("if variant == 'E3':\n                ref", "if variant in ('E3','E4','E6'):\n                ref"),
        ("    fingerprint = identity(meta)", """    meta['extension'] = digest(output/'extension.json')
    fingerprint = identity(meta)"""))
    files['runner'] = adapt('runner',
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
         "models = {v: load_best(output, v, device) for v in ('E1','E6','E7')}"),
        ('Only E1 needs a fresh joint forward.', 'Recompute attention for question-dependent routers.'),
        ("if name == 'E1':", "if name in models:"),
        ('predict_logits(model, shuffled', 'predict_logits(models[name], shuffled'))
    colors = ['#2964ae','#7955b8','#018974','#aa3666','#e48b16','#43743a','#c44128','#536580']
    files['report'] = adapt('report',
        ("dict(zip(('E0','E1','E2','E3'), ('#2964ae','#7955b8','#018974','#aa3666')))",
         f'dict(zip(variants, {colors!r}))'))
    files['plots'] = adapt('plots',
        ("['#2964ae', '#7955b8', '#018974', '#aa3666']", repr(colors)),
        ('range(3), VARIANTS', 'range(7), VARIANTS'),
        ('2, 7, figsize=(18, 6)', '6, 7, figsize=(18, 16)'),
        ('hist, panels = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)',
         'hist, panels = plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True)\n    panels = panels.ravel()'))
    signature = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    package = 'crb_attention_'+signature[:12]
    folder = source/package
    folder.mkdir(exist_ok=True)
    for name, code in files.items():
        compile(code, name, 'exec')
        (folder/(name+'.py')).write_text(code, encoding='utf8')
    importlib.invalidate_caches()
    out = root/'attention_e4_e7'
    out.mkdir(exist_ok=True)
    receipt = out/'extension.json'
    identity = dict(code=signature, checkpoints={v:digest(root/v/'model.json') for v in old})
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise RuntimeError('Existing attention results use different code or checkpoints. Select a fresh output folder.')
    receipt.write_text(json.dumps(identity, sort_keys=True))
    # Local copies let the comparison code read all eight runs from one folder.
    for path in required:
        if path.is_relative_to(root):
            dest = out/path.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    shutil.copyfile(root/'E0/offline_val.npz', out/'E0/offline_val.npz')
    return package, out


def run_attention_extension(source, train, root):
    import gc
    import importlib
    import torch
    import pandas as pd
    from IPython.display import display, Image, FileLink
    package, out = install_attention_extension(source, train, root)
    runner = importlib.import_module(package+'.runner')
    variants = importlib.import_module(package).VARIANTS
    print('Results:', out, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    for pair in (('E4','E5'), ('E6','E7')):
        for done in runner.waves('train', pair, train, out, source):
            print('Completed', done, flush=True)
    summary = importlib.import_module(package+'.report').plot(out, variants)
    display(pd.DataFrame(summary))
    for name in ('curves', 'pareto'):
        display(Image(filename=str(out/(name+'.png'))))
    print('Internal test · paired visual shuffles and corrections', flush=True)
    tables = importlib.import_module(package+'.diagnostics').analyze(train, out)
    for name in ('interventions','coverage','shuffle_summary','correction'):
        display(tables[name])
    for name in ('comparison','budgets','contributions','errors','residuals'):
        display(Image(filename=str(out/(name+'.png'))))
    gc.collect()
    torch.cuda.empty_cache()
    display(FileLink(str(runner.bundle(out, 'train'))))


run_attention_extension(SOURCE, TRAIN, OUTPUT_ROOT)
