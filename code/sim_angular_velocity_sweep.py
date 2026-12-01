"""
sim_angular_velocity_sweep.py — Accuracy vs. angular-rate magnitude at fixed B = 0.10.

Outputs
-------
results/omega_sweep_raw.csv
results/omega_summary.txt
figures/fig_mse_vs_omega.pdf
figures/fig_time_vs_omega.pdf
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc  # noqa: E402

TRIAL_SEED = 2005
DROPOUT_SEED = 42
BRIGHTNESS = 0.10
N_TRIALS = 30
OMEGA_MAGNITUDES = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
ALGOS = ("forward", "centroid")

_PAPER_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(_PAPER_DIR, "results")
FIG_DIR = os.path.join(_PAPER_DIR, "manuscript", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PRIOR_ROT_MSE = sc.rotation_mse_deg2(sc.INIT_PERTURBATION, np.zeros(6))


def run_sweep():
    sc.apply_paper_style()
    catalog = sc.make_catalog()
    rng = np.random.default_rng(TRIAL_SEED)
    rows = []
    for mag in OMEGA_MAGNITUDES:
        print(f"\n=== |w| = {mag:.2f} rad/s ({N_TRIALS} trials) ===")
        trials = []
        for _ in range(N_TRIALS):
            rot = rng.uniform(-1.5, 1.5, 3)
            direction = rng.standard_normal(3)
            trials.append(np.concatenate([rot, mag * direction / np.linalg.norm(direction)]))
        for i, truth in enumerate(trials):
            out = sc.run_trial(catalog, truth, BRIGHTNESS, DROPOUT_SEED + i)
            for algo in ALGOS:
                r = out[algo]
                rows.append({"omega_mag": mag, "trial": i, "algo": algo,
                             "rot_mse": r["rot_mse"], "omg_mse": r["omg_mse"],
                             "time_s": r["time_s"], "success": int(r["success"]),
                             "n_lit_px": out["n_lit_px"],
                             "converged": int(r.get("phase1_converged", 1) and r.get("phase2_converged", 1)),
                             "rot_mse_mid": r["rot_mse_mid"]})
            sys.stdout.write(f"\r  trial {i + 1:3d}/{N_TRIALS}")
            sys.stdout.flush()

    path = os.path.join(OUT_DIR, "omega_sweep_raw.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved: {path}")
    stats = summarize(rows)
    generate_plots(stats)


def summarize(rows):
    stats, lines = [], [f"Angular-rate sweep (B = {BRIGHTNESS}), medians over successful trials",
                        "=" * 72]
    for mag in OMEGA_MAGNITUDES:
        level = [r for r in rows if r["omega_mag"] == mag]
        entry = {"mag": mag, "lit_px": float(np.mean([r["n_lit_px"] for r in level if r["algo"] == "forward"]))}
        lines.append(f"\n|w| = {mag:.2f} rad/s: mean lit pixels = {entry['lit_px']:.1f}")
        for algo in ALGOS:
            rs = [r for r in level if r["algo"] == algo]
            ok = [r for r in rs if r["success"]]
            rot = [r["rot_mse"] for r in ok]
            omg = [r["omg_mse"] for r in ok]
            entry[algo] = {
                "fails": len(rs) - len(ok), "n": len(rs),
                "rot_med": float(np.median(rot)) if rot else float("nan"),
                "omg_med": float(np.median(omg)) if omg else float("nan"),
                "time_mean": float(np.mean([r["time_s"] for r in rs])),
                "not_converged": sum(1 for r in ok if not r["converged"]),
            }
            a = entry[algo]
            lines.append(f"  {algo:8s} rot med={a['rot_med']:.3e}  omg med={a['omg_med']:.3e}  "
                         f"time mean={a['time_mean']:.4f}s  fails={a['fails']}/{a['n']}  "
                         f"not-converged={a['not_converged']}")
        stats.append(entry)
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(OUT_DIR, "omega_summary.txt"), "w") as f:
        f.write(text)
    return stats


GEO_COLOR, CEN_COLOR = "#4472C4", "#ED7D31"


def generate_plots(stats):
    x = np.array(OMEGA_MAGNITUDES)
    fwd = [s["forward"]["rot_med"] for s in stats]
    cen = [s["centroid"]["rot_med"] if s["centroid"]["fails"] <= N_TRIALS / 2 else np.nan
           for s in stats]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(x, fwd, "o-", color=GEO_COLOR, label="Forward (Geometric)", markersize=6)
    ax.semilogy(x, cen, "s--", color=CEN_COLOR, label="Backward (Centroid)", markersize=6)
    ax.axhline(PRIOR_ROT_MSE, color="gray", linestyle=":", linewidth=1.2, label="Prior (initial guess)")
    notes = [f"{s['centroid']['fails']}/{N_TRIALS} at $|\\boldsymbol{{\\omega}}|={s['mag']:.2f}$"
             for s in stats if s["centroid"]["fails"] > N_TRIALS / 2]
    if notes:
        ax.text(0.30, 0.36, "Centroid failures (not plotted):\n" + "\n".join(notes),
                transform=ax.transAxes, va="top", ha="left", color="red", fontsize=7)
    ax.set_xlabel(r"Angular Rate Magnitude $|\boldsymbol{\omega}|$ (rad/s)")
    ax.set_ylabel(r"Median Rotation MSE (deg$^2$)")
    ax.set_title(f"Rotation Accuracy vs. Angular Rate  ($B = {BRIGHTNESS}$)")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "fig_mse_vs_omega.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(x, [s["forward"]["time_mean"] for s in stats], "o-", color=GEO_COLOR,
            label="Forward (Geometric)", markersize=6)
    ax.plot(x, [s["centroid"]["time_mean"] for s in stats], "s--", color=CEN_COLOR,
            label="Backward (Centroid)", markersize=6)
    ax.set_yscale("log")
    ax.set_xlabel(r"Angular Rate Magnitude $|\boldsymbol{\omega}|$ (rad/s)")
    ax.set_ylabel("Mean Computation Time (s)")
    ax.set_title(f"Computation Time vs. Angular Rate  ($B = {BRIGHTNESS}$)")
    ax.legend(fontsize=9)
    fig.savefig(os.path.join(FIG_DIR, "fig_time_vs_omega.pdf"))
    plt.close(fig)
    print(f"Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    run_sweep()
