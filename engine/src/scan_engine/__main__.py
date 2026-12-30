import sys

from scan_engine.cli import main

if __name__ == "__main__":  # job processes re-import this module, so the guard is required
    sys.exit(main())
