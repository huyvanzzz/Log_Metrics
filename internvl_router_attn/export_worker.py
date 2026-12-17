"""Entry point of the export stage (one process per GPU)."""
from .worker import main

if __name__ == '__main__':
    main('export')
