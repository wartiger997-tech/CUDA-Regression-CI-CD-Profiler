#!/usr/bin/env python3
"""Generate a minimal CycloneDX-like SBOM JSON from installed distributions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "sbom.json"


def main() -> int:
    components = []
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if not name:
            continue
        components.append(
            {
                "type": "library",
                "name": name,
                "version": dist.version,
                "purl": f"pkg:pypi/{name.lower()}@{dist.version}",
            }
        )
    payload = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tools": [{"vendor": "gpu-ci-profiler", "name": "generate_sbom"}],
        },
        "components": sorted(components, key=lambda item: item["name"].lower()),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(components)} components)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())