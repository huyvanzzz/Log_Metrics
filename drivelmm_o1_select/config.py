"""The fixed configurations. All keep original positions and use the generation policy of the pruning baselines.

family 'scores': the visual tokens are chosen offline from the attention of the full model and removed before layer 0
                 (DIVERSITY_CONFIGS: partly or only from the image features; PRE_CONFIGS: T-FPS on the image features;
                 REPLAY_CONFIGS: the tokens another run kept; BASELINE_CONFIGS: HAWK and PruneSID;
                 AGILE_CONFIGS: near-duplicates of better tokens skipped; LAYER_CONFIGS: the same on another layer).
family 'tfps'  : Prune2Drive; layer 0 sees every token, T-FPS per camera on the hidden states entering layer 1.
"""
from drivelmm_o1_prune.config import DTYPE, GENERATION, LAYERS, NUM_VIEWS, VISUAL

BATCH_SIZE = 8
TOKENS_PER_VIEW = VISUAL // NUM_VIEWS
REFERENCE_QUESTION = 'What is shown in these images?'
SEED = 0
# Per-camera retention ratios in the DriveLMM-o1 modeling file the Prune2Drive author attached to
# github.com/MinhaoXiong/Prune2Drive issue #3 (commented line `FASTV_R = [...]`), camera order FL, F, FR, BR, B, BL.
AUTHOR_RATIOS = (0.06, 0.22, 0.10, 0.06, 0.10, 0.04)


def view_counts(total, ratios=AUTHOR_RATIOS, tokens_per_view=TOKENS_PER_VIEW):
    """`total` tokens split in proportion to `ratios` (largest remainder; ties to the earlier camera)."""
    exact = [total * r / sum(ratios) for r in ratios]
    counts = [int(e) for e in exact]
    for view in sorted(range(len(ratios)), key=lambda v: -(exact[v] - counts[v]))[:total - sum(counts)]:
        counts[view] += 1
    if not all(1 <= c <= tokens_per_view for c in counts):
        raise ValueError(f'per-view counts {counts} are outside 1..{tokens_per_view}')
    return counts


def _scores(name, score):
    return dict(name=name, family='scores', score=score, keep=76, before=0)


def _tfps(keep):
    return dict(name=f'prune2drive_{keep}', family='tfps', keep=keep, before=1, views=view_counts(keep),
                ratios=list(AUTHOR_RATIOS), seed=SEED)


CONFIGS = (_scores('sum32_76', 'sum32'), _scores('qcts_76', 'qcts'), _tfps(153), _tfps(76))
# QCTS / Sum32 on the attention averaged over the question tokens (question_mean.py) instead of the last prompt token. `query`
# is set only here: run.json of the finished runs above stores their dict as it is.
MEAN_CONFIGS = (dict(_scores('qcts_mean_q_76', 'qcts'), query='mean_q'), dict(_scores('qcts_mean_qa_76', 'qcts'), query='mean_qa'),
                dict(_scores('sum32_mean_qa_76', 'sum32'), query='mean_qa'),
                dict(_scores('sum32_mean_q_76', 'sum32'), query='mean_q'))
# `target` tokens of qcts_mean_q_76 (0: none) filled up to 76 with diverse ones (diversity.py; `diversity`: unit-length or raw features).
DIVERSITY_CONFIGS = (dict(_scores('qcts_mean_q_57_div19', 'qcts'), query='mean_q', target=57, diversity='unit'),
                     dict(_scores('div_76', 'diversity'), target=0, diversity='unit'),
                     dict(_scores('div_raw_76', 'diversity'), target=0, diversity='raw'))
# Prune2Drive with the papers' budget: "90% pruned" is the average over the LLM layers (MVPruner Sec. 4, Prune2Drive issue #2), and
# layer 0 sees all 1536 tokens. 109 / 30 kept tokens average 153.6 / 77.1 per layer, as mvpruner_153 / mvpruner_76 (153.5 / 77);
# prune2drive_153 / _76 above keep 153 / 76 AFTER the cut (average 196.2 / 121.6).
AVERAGE_CONFIGS = (_tfps(109), _tfps(30))
# prune2drive_76 moved before the LLM: same rule, per-camera counts and first tokens, on the projected image features.
PRE_CONFIGS = (dict(_scores('tfps_pre_76', 'tfps'), views=view_counts(76), ratios=list(AUTHOR_RATIOS), seed=SEED),)
# Exactly the tokens the finished run `source` kept after layer 0, cut before the LLM instead: separates the choice of the tokens from
# their pass through layer 0. Analysis only (choosing them needs layer 0). The token file is in drivelmm_o1_select/data/.
REPLAY_CONFIGS = (dict(_scores('prune2drive_76_pre', 'replay'), source='prune2drive_76'),)
# HAWK (hawk.py, head weights measured by hawk_weights.py) and PruneSID with a budget per image (prunesid.py). `dynamic`: `keep` is the mean
# over the questions of the split, the number of tokens differs between frames.
BASELINE_CONFIGS = tuple(dict(_scores(f'hawk_{keep}', 'hawk'), keep=keep) for keep in (153, 76)) + tuple(
    dict(_scores(f'prunesid_dyn_{keep}', 'prunesid'), keep=keep, dynamic=True, seed=SEED) for keep in (153, 76))
# HAWK with the head weights of `hawk-measure --blind-layers all` (the image hidden from the head in every layer, not only layer 0).
# Everything else, the scores of layer 0 included, is as in hawk_153 / hawk_76.
HAWK_ALL_CONFIGS = tuple(dict(_scores(f'hawk_all_{keep}', 'hawk'), keep=keep, blind_layers='all') for keep in (153, 76))
# AgilePruner's rule (agile.py) on the scores of qcts_mean_q_76: a kept token removes the later ones closer than
# min(rank * slope * factor, cap). `variant` is the factor: 1, erank of the frame / mean, the same stretched, exp(entropy) of the scores / mean.
# cap 0.55: largest one (step 0.05) at which 95% of the questions still find 76 tokens with factor 1 (agile_report.py on the whole split).
AGILE_CONFIGS = tuple(dict(_scores(name, 'qcts'), query='mean_q', variant=variant, slope=0.01, cap=0.55) for name, variant in (
    ('agile_76', 'same'), ('agile_erank_76', 'erank'), ('agile_stretch_76', 'erank_stretch'), ('agile_exph_76', 'exp_entropy')))
# agile_76 on the attention of another layer than the one QCTS takes: per question the layer with the lowest entropy among `layers` (both ends
# included; `top`: entropy of only the largest values), or `layer` for every question (19: the one the first rule takes most often).
LAYER_CONFIGS = tuple(dict(_scores(name, score), query='mean_q', **choice, variant='same', slope=0.01, cap=0.55) for name, score, choice in (
    ('agile_minent_76', 'minent', dict(layers=[12, 24])), ('agile_layer19_76', 'layer', dict(layer=19)),
    ('agile_minent500_76', 'minent', dict(layers=[12, 24], top=500))))
ALL_CONFIGS = CONFIGS + MEAN_CONFIGS + DIVERSITY_CONFIGS + AVERAGE_CONFIGS + PRE_CONFIGS + REPLAY_CONFIGS + BASELINE_CONFIGS + HAWK_ALL_CONFIGS + AGILE_CONFIGS + LAYER_CONFIGS


def method_config(name):
    for value in ALL_CONFIGS:
        if value['name'] == name:
            return value
    raise ValueError(f'Unknown configuration {name!r}; choose from {[c["name"] for c in ALL_CONFIGS]}')
