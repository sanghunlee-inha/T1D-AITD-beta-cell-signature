#!/usr/bin/env python
from __future__ import annotations
import importlib.metadata as md
import json, platform, sys
from pathlib import Path

packages = [
    "numpy","pandas","scipy","statsmodels","scikit-learn","matplotlib",
    "anndata","scanpy","scvi-tools","PyYAML"
]
out = {
    "python": sys.version,
    "python_version_short": platform.python_version(),
    "platform": platform.platform(),
    "packages": {}
}
for p in packages:
    try:
        out["packages"][p] = md.version(p)
    except md.PackageNotFoundError:
        out["packages"][p] = None

Path("results").mkdir(exist_ok=True)
Path("results/environment_versions.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
