"""
sim_convergence_diagnostic.py — Two-phase convergence trace of the forward method.

Uses one representative trial at B = 1.0 and records the Phase 1 Chamfer
distance and the Phase 2 (observation-only) fine-tracking loss at every
function evaluation.

Outputs
-------
figures/fig_convergence_combined.pdf / .png
results/convergence_summary.txt
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc  # noqa: E402

BRIGHTNESS = 1.0
DROPOUT_SEED = 42
TRUE_PARAMS = np.array([0.8, -0.5, 1.1, 0.03, -0.02, 0.015])  # [r_z, r_y, r_x, w_x, w_y, w_z]

_PAPER_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FIG_DIR = os.path.join(_PAPER_DIR, "manuscript", "figures")
OUT_DIR = os.path.join(_PAPER_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def run():
    sc.apply_paper_style()
    catalog = sc.make_catalog()
    img, _ = sc.make_observation(catalog, TRUE_PARAMS, BRIGHTNESS, DROPOUT_SEED)
    trace = {"phase1": [], "phase2": []}
    est, secs, info = sc.run_forward(catalog, img, sc.prior_from_truth(TRUE_PARAMS), trace=trace)
    rot = sc.rotation_mse_deg2(est, TRUE_PARAMS)
    omg = sc.omega_mse_rads2(est, TRUE_PARAMS)
    p1, p2 = trace["phase1"], trace["phase2"]

    summary = (
        f"Phase 1: {len(p1)} evaluations, Chamfer {p1[0]:.3f} px -> {min(p1):.3f} px\n"
        f"Phase 2: {len(p2)} evaluations, normalized loss {p2[0]:.3e} -> {min(p2):.3e}, "
        f"matched streaks = {info.get('matched_streaks')}\n"
        f"Final rotation MSE = {rot:.3e} deg^2, angular velocity MSE = {omg:.3e} (rad/s)^2, "
        f"time = {secs:.2f} s\n")
    print(summary)
    with open(os.path.join(OUT_DIR, "convergence_summary.txt"), "w") as f:
        f.write(summary)

    best1 = np.minimum.accumulate(p1)
    best2 = np.minimum.accumulate(p2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Forward Method: Two-Phase Convergence", fontsize=12)
    ax1.plot(np.arange(1, len(p1) + 1), best1, color="#4472C4", linewidth=1.2)
    ax1.set_xlabel("Function Evaluations")
    ax1.set_ylabel("Best Symmetric Chamfer Distance (pixels)")
    ax1.set_title("Phase 1: Global Geometric Matching")
    ax1.set_yscale("log")
    ax2.plot(np.arange(1, len(p2) + 1), best2, color="#ED7D31", linewidth=1.2)
    ax2.set_xlabel("Function Evaluations")
    ax2.set_ylabel("Best Fine-Tracking Loss (normalized)")
    ax2.set_title("Phase 2: Fine Tracking (Observed Pixels Only)")
    ax2.set_yscale("log")
    fig.text(0.5, 0.01, f"Final rotation MSE = {rot:.2e} deg$^2$, angular velocity MSE = "
             f"{omg:.2e} (rad/s)$^2$", ha="center", fontsize=9, color="gray")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_convergence_combined.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    run()
