#!/usr/bin/env python
from __future__ import annotations
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
steps = [
    [sys.executable, str(ROOT/"scripts"/"00_capture_environment.py")],
    [sys.executable, str(ROOT/"scripts"/"01_t1d_random_effects_meta.py")],
    [sys.executable, str(ROOT/"scripts"/"99_audit_expected_results.py")],
]
for cmd in steps:
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
print("\nCORE REPRODUCIBILITY PIPELINE COMPLETE")
