"""python -m internvl_latency_153: the internvl_efficiency harness with the three configurations registered.

Same options as `python -m internvl_efficiency`; without --configs the three are measured, one after the other.
"""
import sys

from internvl_efficiency import runner

from .config import NAMES
from .session import register_adapters


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    register_adapters()
    if not any(a == '--configs' or a.startswith('--configs=') for a in argv):
        argv += ['--configs', *NAMES]
    runner.main(argv)


if __name__ == '__main__':
    main()
