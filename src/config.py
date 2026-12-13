"""Paths used by every script. Override with environment variables if your layout differs."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("RAINBOW_ROOT", Path(__file__).resolve().parents[1]))
RAW = Path(os.environ.get("RAINBOW_RAW", ROOT / "data" / "raw"))
DERIVED = Path(os.environ.get("RAINBOW_DERIVED", ROOT / "data" / "derived"))
FIGURES = Path(os.environ.get("RAINBOW_FIGURES", ROOT / "output" / "figures"))

# Files released with Xu et al., Nat. Commun. 16, 7841 (2025), doi:10.1038/s41467-025-63209-4
SUPP_DATA = RAW / "41467_2025_63209_MOESM4_ESM.xlsx"      # Supplementary Data 1: spectra and recipes of all wells
SOURCE_DATA = RAW / "41467_2025_63209_MOESM7_ESM.xlsx"    # Source Data of the figures
TWIN_TABLE = RAW / "Digital_twin_training.csv"            # from the authors' code archive: "digital twin training/"

for _p in (DERIVED, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
DERIVED_DIR = str(DERIVED)
C = DERIVED_DIR
