"""The fixed configurations. All keep original positions and use the generation policy of the pruning baselines.

family 'scores': the visual tokens are chosen offline from the attention of the full model and removed before layer 0
                 (DIVERSITY_CONFIGS: partly or only from the image features).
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
ALL_CONFIGS = CONFIGS + MEAN_CONFIGS + DIVERSITY_CONFIGS


def method_config(name):
    for value in ALL_CONFIGS:
        if value['name'] == name:
            return value
    raise ValueError(f'Unknown configuration {name!r}; choose from {[c["name"] for c in ALL_CONFIGS]}')
