"""Folders used by the scripts; everything is relative to the repository."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "output"
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "software" / "sitecast" / "src"))  # works without installing the package
