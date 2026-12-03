#!/usr/bin/env python3
"""Generate a real ``torch.profiler`` Chrome trace from a small model.

Examples
--------
    python examples/generate_trace.py --output trace.json
    python examples/generate_trace.py --output trace.json --device cuda --steps 20

The trace can be analyzed with::

    gpu-prof analyze trace.json
    gpu-prof check --baseline base.json --candidate trace.json
"""

from __future__ import annotations

import argparse
import sys

from gpu_profiler.sample import generate_torch_trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    try:
        path = generate_torch_trace(
            args.output,
            steps=args.steps,
            device=args.device,
            batch_size=args.batch_size,
            hidden=args.hidden,
            num_workers=args.workers,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())