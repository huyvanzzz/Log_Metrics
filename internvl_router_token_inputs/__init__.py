"""Matched E3--E8 input compression experiments; counts are global across six cameras."""
VARIANTS = {
    'E3_random64': ('random',64),
    'E4_pool96': ('pool',96),
    'E4_pool64': ('pool',64),
    'E5_top64': ('importance',64),
    'E6_top32': ('importance',32),
    'E7_top128': ('importance',128),
    'E8_top9': ('importance',9),
}
