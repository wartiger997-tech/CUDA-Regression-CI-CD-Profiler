"""Allow ``python -m gpu_profiler``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())