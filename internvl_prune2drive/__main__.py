"""python -m internvl_prune2drive: the internvl_efficiency harness with Prune2Drive registered.

Same options as `python -m internvl_efficiency`; without --configs only prune2drive_153 is measured.
"""
import sys

from internvl_efficiency import runner

from .config import NAME
from .session import register_adapters


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    register_adapters()
    if not any(a == '--configs' or a.startswith('--configs=') for a in argv):
        argv += ['--configs', NAME]
    runner.main(argv)


if __name__ == '__main__':
    main()
