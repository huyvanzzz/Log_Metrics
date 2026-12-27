"""Standalone RTX 4090 jobs. Each key names an independent allocation."""

# use_tpe, benchmark percentages
PRUNE2DRIVE_JOBS = {
    'no-tpe-90-95': (False, (90, 95)),
    'tpe-90': (True, (90,)),
    'tpe-95': (True, (95,)),
}
