"""Recompute every number, test every statement and redraw every figure. One CPU, about three minutes."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name in (
    "predictions",
    "compute_numbers",
    "check_claims",
    "fig1",
    "fig2",
    "fig3",
    "fig4",
    "fig5",
    "extended_data_figures",
):
    print(f"== {name}", flush=True)
    log = subprocess.run(
        [sys.executable, "-X", "utf8", str(HERE / f"{name}.py")], cwd=HERE, capture_output=True, encoding="utf-8"
    )
    if log.returncode or name in ("predictions", "check_claims"):
        print(log.stdout[-6000:], log.stderr[-3000:])
    if log.returncode:
        sys.exit(f"{name} failed")
print("numbers and tables: five_fields/output/   figures: five_fields/output/figures/")
