"""
sim_run_all.py — Reproduce every result and figure used in the revised manuscript.

Usage (from this folder):
    python sim_run_all.py

Order: streak panel, arc check, convergence diagnostic, brightness sweep,
angular-rate sweep, prior sweep, and finally the publication figures
(make_final_figures.py, the *_final.pdf files used in the paper). Scripts run
sequentially so timing results are not contaminated by concurrent load.
"""

import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCRIPTS = [
    ("sim_streak_visualization", "main"),
    ("sim_arc_check", "main"),
    ("sim_convergence_diagnostic", "run"),
    ("sim_brightness_sweep", "run_sweep"),
    ("sim_angular_velocity_sweep", "run_sweep"),
    ("sim_prior_sweep", "run_sweep"),
    ("make_final_figures", "main"),
]


def main():
    total = time.perf_counter()
    for module_name, entry in SCRIPTS:
        print(f"\n{'-' * 65}\nRunning {module_name}.py\n{'-' * 65}")
        t0 = time.perf_counter()
        getattr(importlib.import_module(module_name), entry)()
        print(f"{module_name} finished in {time.perf_counter() - t0:.1f}s")
    print(f"\nAll done in {(time.perf_counter() - total) / 60:.1f} min")


if __name__ == "__main__":
    main()
