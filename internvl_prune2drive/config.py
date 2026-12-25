"""Fixed settings of the Prune2Drive latency configuration."""
from internvl_benchmark.cache import CAMERAS

NAME = 'prune2drive_153'
KEEP = 153                    # visual tokens in total from CUT_LAYER on
CUT_LAYER = 1                 # layer 0 sees every token (official inference.py, fastv_k = 1)
TOKENS_PER_VIEW = 256
# Per-camera retention ratios used for DriveLMM-o1 8B (drivelmm_o1_select/config.py, branch drivelmm-o1; from the
# modeling file the Prune2Drive author attached to github.com/MinhaoXiong/Prune2Drive issue #3).
RATIOS = {'Front': 0.22, 'Front-Left': 0.06, 'Front-Right': 0.10, 'Back': 0.10, 'Back-Left': 0.04, 'Back-Right': 0.06}


def view_counts(keep=KEEP):
    """`keep` tokens split in proportion to RATIOS (largest remainder), in the camera order of the cache."""
    ratios = [RATIOS[camera] for camera in CAMERAS]
    exact = [keep * r / sum(ratios) for r in ratios]
    counts = [int(e) for e in exact]
    for view in sorted(range(len(ratios)), key=lambda v: counts[v] - exact[v])[:keep - sum(counts)]:
        counts[view] += 1
    return counts
