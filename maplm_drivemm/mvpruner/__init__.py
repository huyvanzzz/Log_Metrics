"""Two-stage MVPruner for the four-view MAPLM DriveMM runner."""

from math import sqrt


# DriveMM preset for 90%. For 95% solve (r + r**2) / 2 = 0.05.
STAGE_KEEP = {'mvpruner_90': 0.169, 'mvpruner_95': (sqrt(1.4) - 1) / 2}
SECOND_STAGE = 16  # zero-based, score the queries at layer 15
VIEWS = 4
PATCHES = 729
