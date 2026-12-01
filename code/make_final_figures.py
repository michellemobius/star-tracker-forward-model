"""
make_final_figures.py — Publication versions of Figs. 1-5 (files ending in _final).

Re-plots from the saved results and the fixed seeds; no Monte Carlo sweep is rerun
and the original figure files are left untouched. Changes from the originals:
no embedded titles or footer text (captions carry that information), legends
moved clear of the data, failure labels kept inside the axes, and linear
vertical axes for the narrow-range convergence traces.

Inputs : results/brightness_sweep_raw.csv, results/omega_sweep_raw.csv
Outputs: manuscript/figures/fig_*_final.pdf
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_angular_velocity_sweep as ow  # noqa: E402
import sim_brightness_sweep as bw  # noqa: E402
import sim_convergence_diagnostic as cd  # noqa: E402
import sim_core as sc  # noqa: E402
import sim_streak_visualization as sv  # noqa: E402

FIG_DIR = bw.FIG_DIR
GEO_COLOR, CEN_COLOR, CEN_HATCH = bw.GEO_COLOR, bw.CEN_COLOR, bw.CEN_HATCH
PRIOR_LABEL = "Prior estimate"


def _read_csv(name):
    with open(os.path.join(bw.OUT_DIR, name), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "algo":
                r[k] = float(v)
    return rows


def streak_panel():
    catalog = sc.make_catalog()
    omegas = [sv.OMEGA_MODERATE, sv.OMEGA_HIGH]
    row_labels = [f"{name}\n$|\\boldsymbol{{\\omega}}| \\approx {np.linalg.norm(w):.2f}$ rad/s"
                  for name, w in zip(("Moderate slew", "High slew"), omegas)]
    lo = int(sc.CX - sv.CROP / 2)
    fig = plt.figure(figsize=(10, 6.7))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.08, wspace=0.05,
                           left=0.10, right=0.98, top=0.95, bottom=0.02)
    for row, (omega, row_label) in enumerate(zip(omegas, row_labels)):
        theta = np.concatenate([sv.ATTITUDE, omega])
        for col, (b, col_label) in enumerate(zip(sv.BRIGHTNESS_LEVELS, sv.BRIGHTNESS_LABELS)):
            img, _ = sc.make_observation(catalog, theta, b, sv.DROPOUT_SEED + row)
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img[lo:lo + sv.CROP, lo:lo + sv.CROP], cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(col_label, fontsize=10, pad=4)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=9, labelpad=6)
    fig.savefig(os.path.join(FIG_DIR, "fig_streak_panel_final.pdf"))
    plt.close(fig)


def convergence():
    catalog = sc.make_catalog()
    img, _ = sc.make_observation(catalog, cd.TRUE_PARAMS, cd.BRIGHTNESS, cd.DROPOUT_SEED)
    trace = {"phase1": [], "phase2": []}
    est, _, _ = sc.run_forward(catalog, img, sc.prior_from_truth(cd.TRUE_PARAMS), trace=trace)
    p1, p2 = trace["phase1"], trace["phase2"]
    print(f"Convergence trial: Phase 1 {len(p1)} evals {p1[0]:.3f}->{min(p1):.3f} px; "
          f"Phase 2 {len(p2)} evals {p2[0]:.3f}->{min(p2):.3f}; "
          f"rot MSE {sc.rotation_mse_deg2(est, cd.TRUE_PARAMS):.3e} deg^2, "
          f"omg MSE {sc.omega_mse_rads2(est, cd.TRUE_PARAMS):.3e} (rad/s)^2")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(np.arange(1, len(p1) + 1), np.minimum.accumulate(p1), color=GEO_COLOR, linewidth=1.2)
    ax1.set_xlabel("Function Evaluations")
    ax1.set_ylabel("Chamfer Distance (px)")
    ax1.set_title("Phase 1: Global Geometric Matching", fontsize=11)
    ax2.plot(np.arange(1, len(p2) + 1), np.minimum.accumulate(p2), color=CEN_COLOR, linewidth=1.2)
    ax2.set_xlabel("Function Evaluations")
    ax2.set_ylabel("Fine-Tracking Loss")
    ax2.set_title("Phase 2: Fine Tracking", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_convergence_combined_final.pdf"))
    plt.close(fig)


def _boxplot_pair(ax, stats, key, prior, ylabel):
    n = len(stats)
    pos_fwd = [3 * i + 1 for i in range(n)]
    pos_cen = [3 * i + 2 for i in range(n)]
    style = dict(medianprops=dict(color="black", linewidth=1.5),
                 whiskerprops=dict(linewidth=1.0), capprops=dict(linewidth=1.0),
                 flierprops=dict(marker="x", markersize=4, linestyle="none"))
    ax.boxplot([s["forward"][key] for s in stats], positions=pos_fwd, widths=0.7,
               patch_artist=True, boxprops=dict(facecolor=GEO_COLOR, alpha=0.85), **style)
    for i, s in enumerate(stats):
        if s["centroid"][key]:
            ax.boxplot([s["centroid"][key]], positions=[pos_cen[i]], widths=0.7, patch_artist=True,
                       boxprops=dict(facecolor=CEN_COLOR, hatch=CEN_HATCH, alpha=0.85), **style)
    ax.axhline(prior, color="gray", linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 30)
    for i, s in enumerate(stats):
        fails = s["centroid"]["fails"]
        if fails:
            ax.text(pos_cen[i], ymax * 20, f"{int(fails)}/{s['centroid']['n']}\nfail",
                    ha="center", va="top", color="red", fontsize=7)
    ax.set_xlim(0, 3 * n + 0.2)
    ax.set_xticks([(a + b) / 2 for a, b in zip(pos_fwd, pos_cen)])
    ax.set_xticklabels(bw.BRIGHTNESS_LABELS)
    ax.set_xlabel("Brightness Factor $B$")
    ax.set_ylabel(ylabel)
    ax.legend(handles=[
        mpatches.Patch(facecolor=GEO_COLOR, edgecolor="black", label="Forward (Geometric)"),
        mpatches.Patch(facecolor=CEN_COLOR, hatch=CEN_HATCH, edgecolor="black", label="Backward (Centroid)"),
        plt.Line2D([], [], color="gray", linestyle=":", label=PRIOR_LABEL),
    ], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)


def brightness_boxplots():
    stats = bw.summarize(_read_csv("brightness_sweep_raw.csv"))
    for key, prior, ylabel, name in (
        ("rot", bw.PRIOR_ROT_MSE, r"Rotation MSE (deg$^2$)", "fig_rot_mse_vs_brightness_final.pdf"),
        ("omg", bw.PRIOR_OMG_MSE, r"Angular Velocity MSE (rad$^2$/s$^2$)", "fig_omg_mse_vs_brightness_final.pdf"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        _boxplot_pair(ax, stats, key, prior, ylabel)
        fig.savefig(os.path.join(FIG_DIR, name))
        plt.close(fig)


def omega_sweep():
    stats = ow.summarize(_read_csv("omega_sweep_raw.csv"))
    x = np.array(ow.OMEGA_MAGNITUDES)
    fwd = [s["forward"]["rot_med"] for s in stats]
    cen = [s["centroid"]["rot_med"] if s["centroid"]["fails"] <= ow.N_TRIALS / 2 else np.nan
           for s in stats]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(x, fwd, "o-", color=GEO_COLOR, label="Forward (Geometric)", markersize=6)
    ax.semilogy(x, cen, "s--", color=CEN_COLOR, label="Backward (Centroid)", markersize=6)
    ax.axhline(ow.PRIOR_ROT_MSE, color="gray", linestyle=":", linewidth=1.2, label=PRIOR_LABEL)
    notes = [f"{int(s['centroid']['fails'])}/{ow.N_TRIALS} at $|\\boldsymbol{{\\omega}}|={s['mag']:.2f}$"
             for s in stats if s["centroid"]["fails"] > ow.N_TRIALS / 2]
    if notes:
        ax.text(0.30, 0.36, "Centroid failures (not plotted):\n" + "\n".join(notes),
                transform=ax.transAxes, va="top", ha="left", color="red", fontsize=7)
    ax.set_xlabel(r"Angular Rate Magnitude $|\boldsymbol{\omega}|$ (rad/s)")
    ax.set_ylabel(r"Median Rotation MSE (deg$^2$)")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "fig_mse_vs_omega_final.pdf"))
    plt.close(fig)


def main():
    sc.apply_paper_style()
    streak_panel()
    convergence()
    brightness_boxplots()
    omega_sweep()
    print(f"Final figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
