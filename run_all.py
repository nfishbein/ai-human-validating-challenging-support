"""
run_all.py: reproduce every result in the paper with one command.

    python run_all.py

Runs the numbered scripts in code/ (00_clean.py, 01_..., ...) in order, each
as its own process. Stops at the first script that fails and prints its error
output. Warnings from scripts that succeed, and notices about results that
need the full data file, are printed under the script's name.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"

# Helper modules (utils.py, figure_style.py) have no number and are not run.
scripts = sorted(p for p in CODE.glob("*.py") if re.match(r"^\d{2}_.+\.py$", p.name))
if not scripts:
    sys.exit(f"No numbered scripts found in {CODE}")

print(f"Running {len(scripts)} scripts with {sys.executable}\n")
t_start = time.time()
for script in scripts:
    t0 = time.time()
    # -B: do not write __pycache__ folders.
    proc = subprocess.run([sys.executable, "-B", str(script)], cwd=ROOT,
                          capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(f"  FAILED  {script.name}  ({elapsed:.1f} s)\n")
        print("----- error output -----")
        print(proc.stderr.strip() or proc.stdout.strip())
        print("------------------------")
        sys.exit(f"\nStopped: code/{script.name} failed (exit code {proc.returncode}). "
                 "Scripts after it were not run.")
    print(f"  ok      {script.name:<55} {elapsed:6.1f} s")
    # Notices printed when only the public data file is present.
    for line in proc.stdout.splitlines():
        if line.startswith("[public data]"):
            print(f"          {line}")
    if proc.stderr.strip():
        print("          warnings:")
        for line in proc.stderr.strip().splitlines():
            print(f"            {line}")

total = time.time() - t_start
print(f"\nAll {len(scripts)} scripts finished in {total:.0f} s ({total / 60:.1f} min).")
print("Analysis dataset:                 data/derived/analysis_dataset.csv")
print("Results (CSV and text summaries): output/")
print("Figures:                          output/figures/")
