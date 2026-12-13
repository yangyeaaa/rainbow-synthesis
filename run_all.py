"""Run the analysis and draw the figures, in order.

    python run_all.py                 # pipeline stages 01-16, then all figures
    python run_all.py --from 08       # start at a later stage
    python run_all.py --figures-only  # only redraw the figures from data/derived

The BoTorch refit (pipeline/botorch/botorch_surrogate.py) needs its own environment and is not run here;
see README.md. Stage 17 and panel a of Fig. 7 use its output.
"""
import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from config import DERIVED, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="start", default="01")
ap.add_argument("--figures-only", action="store_true")
args = ap.parse_args()

missing = [p.name for p in (SUPP_DATA, SOURCE_DATA, TWIN_TABLE) if not p.exists()]
if missing and not args.figures_only:
    sys.exit("Missing input files in data/raw: " + ", ".join(missing) + " (see data/raw/README.md)")

def run(script, cwd):
    t0 = time.time(); print(f"--> {script.relative_to(ROOT)}", flush=True)
    r = subprocess.run([sys.executable, str(script)], cwd=cwd)
    print(f"    {'ok' if r.returncode == 0 else 'FAILED'} in {time.time() - t0:.0f} s", flush=True)
    if r.returncode:
        sys.exit(r.returncode)

if not args.figures_only:
    for s in sorted((ROOT / "pipeline").glob("[0-9][0-9]_*.py")):
        if s.name[:2] < args.start:
            continue
        if s.name.startswith("17_") and not (DERIVED / "rainbow_botorch_anchor.csv").exists():
            print("--> skipping 17_botorch_summary.py: run pipeline/botorch/botorch_surrogate.py first"); continue
        run(s, DERIVED)
for s in sorted((ROOT / "figures").glob("fig*.py")):
    if s.name == "fig7_splits.py" and not (DERIVED / "rainbow_botorch_anchor.csv").exists():
        print("--> skipping fig7_splits.py: run pipeline/botorch/botorch_surrogate.py first"); continue
    run(s, FIGURES)
print("done; tables in", DERIVED, "| figures in", FIGURES)
