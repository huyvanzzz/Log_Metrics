"""Build continuous reference importance by one-token interventions."""

import torch

from .data import Stage, load_test, select


def mask_key(runtime, example, positions):
    size, width = len(positions), example.ids.shape[1]
    mask = example.ids.new_ones(size, width)
    mask.scatter_(1, positions[:, None], 0)
    return runtime.loss(example, example.embeddings.expand(size, -1, -1), key_mask=mask)


def zero_embedding(runtime, example, positions):
    size = len(positions)
    embeddings = example.embeddings.expand(size, -1, -1).clone()
    embeddings[torch.arange(size, device=positions.device), positions] = 0
    return runtime.loss(example, embeddings)


ABLATIONS = {'key_mask': mask_key, 'zero_embedding': zero_embedding}


@torch.no_grad()
def measure(runtime, example, mechanisms, batch_size):
    baseline = runtime.loss(example).item()
    ablations = {}
    for name in mechanisms:
        losses = torch.cat([ABLATIONS[name](runtime, example, positions)
                            for positions in example.question.split(batch_size)])
        ablations[name] = dict(losses=losses.tolist(), scores=(losses - baseline).tolist())
    return dict(tokens=example.tokens, baseline_loss=baseline, ablations=ablations)


def build_reference(runtime, prepared, output, *, sample_size, seed=42, stratified=True,
                    mechanisms=('key_mask', 'zero_embedding'), batch_size=4):
    mechanisms = list(mechanisms)
    if (not mechanisms or len(set(mechanisms)) != len(mechanisms) or set(mechanisms) - ABLATIONS.keys()
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError('Choose distinct registered ablations and a positive batch size.')
    rows = select(load_test(prepared), sample_size, seed, stratified=stratified)
    stage = Stage(output, dict(stage='reference', runtime=runtime.identity, execution=runtime.execution,
                              seed=seed, stratified=stratified,
                              mechanisms=mechanisms, batch_size=batch_size), rows)
    return stage.compute(lambda row: measure(runtime, runtime.prepare(row, with_answer=True), mechanisms, batch_size))
