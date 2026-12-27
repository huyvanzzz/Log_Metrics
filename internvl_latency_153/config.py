"""The three configurations of one latency job (InternVL2.5-2B, 24 layers, 1,536 visual tokens).

prune2drive_153    layer 0: 1536, layers 1-23: 153     210.6 tokens per layer on average
prune2drive_93     layer 0: 1536, layers 1-23: 93      153.1; the same average budget as MVPruner
mvpruner_l16_153   layers 0-15: 200, layers 16-23: 60  153.3; the settings of internvl_mvpruner_l16
"""
from internvl_mvpruner_l16.config import method_config
from internvl_prune2drive.config import NAME as PRUNE2DRIVE_153

KEEP_93 = 93
PRUNE2DRIVE_93 = f'prune2drive_{KEEP_93}'
MVPRUNER = method_config('mvpruner_l16_153')
NAMES = (PRUNE2DRIVE_153, PRUNE2DRIVE_93, MVPRUNER['name'])
