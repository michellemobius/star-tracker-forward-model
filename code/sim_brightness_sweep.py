"""
sim_brightness_sweep.py — Main Monte Carlo experiment for the revised AIAA paper.

Sweeps brightness factor B across six levels (1.0 -> 0.02) with 50 randomized
trials each. Both estimators receive the same binary image and the same prior.

Outputs
-------
results/brightness_sweep_raw.csv   — one row per trial and algorithm
results/brightness_summary.txt     — medians, means, failures, comparison to prior
results/paper_table.tex            — LaTeX table used in the manuscript
figures/fig_rot_mse_vs_brightness.pdf
figures/fig_omg_mse_vs_brightness.pdf
figures/fig_time_vs_brightness.pdf
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc  # noqa: E402

TRIAL_SEED = 2005
DROPOUT_SEED = 42
N_TRIALS = 50
BRIGHTNESS_LEVELS = [1.0, 0.5, 0.2, 0.10, 0.05, 0.02]
BRIGHTNESS_LABELS = ["100%", "50%", "20%", "10%", "5%", "2%"]
ALGOS = ("forward", "centroid")

_PAPER_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(_PAPER_DIR, "results")
FIG_DIR = os.path.join(_PAPER_DIR, "manuscript", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PRIOR_ROT_MSE = sc.rotation_mse_deg2(sc.INIT_PERTURBATION, np.zeros(6))
PRIOR_OMG_MSE = sc.omega_mse_rads2(sc.INIT_PERTURBATION, np.zeros(6))


def make_trials(n=N_TRIALS, seed=TRIAL_SEED):
    rng = np.random.default_rng(seed)
    return [np.concatenate([rng.uniform(-1.5, 1.5, 3), rng.uniform(-0.05, 0.05, 3)])
            for _ in range(n)]


def run_sweep():
    sc.apply_paper_style()
    catalog = sc.make_catalog()
    trials = make_trials()
    rows = []
    for b, label in zip(BRIGHTNESS_LEVELS, BRIGHTNESS_LABELS):
        print(f"\n=== Brightness {label} ({N_TRIALS} trials) ===")
        for i, truth in enumerate(trials):
            out = sc.run_trial(catalog, truth, b, DROPOUT_SEED + i)
            for algo in ALGOS:
                r = out[algo]
                rows.append({
                    "brightness": b, "trial": i, "algo": algo,
                    "rot_mse": r["rot_mse"], "omg_mse": r["omg_mse"],
                    "time_s": r["time_s"], "success": int(r["success"]),
                    "n_lit_px": out["n_lit_px"], "n_ideal_px": out["n_ideal_px"],
                    "phase2": int(r.get("phase2", 0)),
                    "phase1_converged": int(r.get("phase1_converged", 1)),
                    "phase2_converged": int(r.get("phase2_converged", 1)),
                    "rot_mse_mid": r["rot_mse_mid"],
                    "angle_deg": r["angle_deg"], "angle_mid_deg": r["angle_mid_deg"],
                })
            sys.stdout.write(f"\r  trial {i + 1:3d}/{N_TRIALS}")
            sys.stdout.flush()

    path = os.path.join(OUT_DIR, "brightness_sweep_raw.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRaw CSV saved: {path}")

    stats = summarize(rows)
    write_summary(stats)
    generate_plots(stats)
    generate_latex_table(stats)
    generate_extra_table(stats)


def summarize(rows):
    stats = []
    for b in BRIGHTNESS_LEVELS:
        entry = {"b": b}
        level = [r for r in rows if r["brightness"] == b]
        entry["lit_px"] = float(np.mean([r["n_lit_px"] for r in level if r["algo"] == "forward"]))
        for algo in ALGOS:
            rs = [r for r in level if r["algo"] == algo]
            ok = [r for r in rs if r["success"]]
            rot = [r["rot_mse"] for r in ok]
            omg = [r["omg_mse"] for r in ok]
            med = lambda key: float(np.median([r[key] for r in ok])) if ok else float("nan")
            entry[algo] = {
                "rot": rot, "omg": omg, "time": [r["time_s"] for r in rs],
                "fails": len(rs) - len(ok), "n": len(rs),
                "rot_med": float(np.median(rot)) if rot else float("nan"),
                "omg_med": float(np.median(omg)) if omg else float("nan"),
                "rot_mean": float(np.mean(rot)) if rot else float("nan"),
                "rot_p90": float(np.percentile(rot, 90)) if rot else float("nan"),
                "rot_mid_med": med("rot_mse_mid"),
                "angle_med": med("angle_deg"),
                "angle_mid_med": med("angle_mid_deg"),
                "time_mean": float(np.mean([r["time_s"] for r in rs])),
                "worse_rot": sum(v > PRIOR_ROT_MSE for v in rot),
                "worse_omg": sum(v > PRIOR_OMG_MSE for v in omg),
                "no_phase2": sum(1 for r in ok if algo == "forward" and not r["phase2"]),
                "p1_not_conv": sum(1 for r in ok if algo == "forward" and not r["phase1_converged"]),
                "p2_not_conv": sum(1 for r in ok if algo == "forward" and r["phase2"]
                                   and not r["phase2_converged"]),
            }
        stats.append(entry)
    return stats


def write_summary(stats):
    lines = ["Brightness Sweep - Monte Carlo Summary (medians over successful trials)",
             "=" * 72,
             f"Prior (initial guess) error: rot MSE={PRIOR_ROT_MSE:.3e} deg^2, "
             f"omg MSE={PRIOR_OMG_MSE:.3e} (rad/s)^2"]
    for s, label in zip(stats, BRIGHTNESS_LABELS):
        lines.append(f"\nBrightness {label}: mean lit pixels = {s['lit_px']:.1f}")
        for algo in ALGOS:
            a = s[algo]
            lines.append(
                f"  {algo:8s} rot med={a['rot_med']:.3e}  omg med={a['omg_med']:.3e}  "
                f"time mean={a['time_mean']:.4f}s  fails={a['fails']}/{a['n']}  "
                f"rot>prior={a['worse_rot']}  omg>prior={a['worse_omg']}\n"
                f"           rot mean={a['rot_mean']:.3e}  rot p90={a['rot_p90']:.3e}  "
                f"rot mid med={a['rot_mid_med']:.3e}  angle med={a['angle_med']:.4f} deg  "
                f"angle mid med={a['angle_mid_med']:.4f} deg"
                + (f"\n           phase1-only={a['no_phase2']}  phase1-not-converged={a['p1_not_conv']}  "
                   f"phase2-not-converged={a['p2_not_conv']}" if algo == "forward" else ""))
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(OUT_DIR, "brightness_summary.txt"), "w") as f:
        f.write(text)


GEO_COLOR, CEN_COLOR, CEN_HATCH = "#4472C4", "#ED7D31", "///"


def _boxplot_pair(ax, stats, key, prior, ylabel, title):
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
    for i, s in enumerate(stats):
        fails = s["centroid"]["fails"]
        if fails:
            ax.text(pos_cen[i], ymax / 3, f"{fails}/{s['centroid']['n']}\nfail",
                    ha="center", va="top", color="red", fontsize=7)
    ax.set_xticks([(a + b) / 2 for a, b in zip(pos_fwd, pos_cen)])
    ax.set_xticklabels(BRIGHTNESS_LABELS)
    ax.set_xlabel("Brightness Factor $B$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(handles=[
        mpatches.Patch(facecolor=GEO_COLOR, edgecolor="black", label="Forward (Geometric)"),
        mpatches.Patch(facecolor=CEN_COLOR, hatch=CEN_HATCH, edgecolor="black", label="Backward (Centroid)"),
        plt.Line2D([], [], color="gray", linestyle=":", label="Prior (initial guess)"),
    ], loc="lower left", fontsize=8)


def generate_plots(stats):
    for key, prior, ylabel, title, name in (
        ("rot", PRIOR_ROT_MSE, r"Rotation MSE (deg$^2$)",
         "Rotation Accuracy vs. Sensor Brightness", "fig_rot_mse_vs_brightness.pdf"),
        ("omg", PRIOR_OMG_MSE, r"Angular Velocity MSE (rad/s)$^2$",
         "Angular Velocity Accuracy vs. Sensor Brightness", "fig_omg_mse_vs_brightness.pdf"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        _boxplot_pair(ax, stats, key, prior, ylabel, title)
        fig.savefig(os.path.join(FIG_DIR, name))
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(stats))
    w = 0.35
    ax.bar(x - w / 2, [s["forward"]["time_mean"] for s in stats], w,
           label="Forward (Geometric)", color=GEO_COLOR, edgecolor="black")
    ax.bar(x + w / 2, [s["centroid"]["time_mean"] for s in stats], w,
           label="Backward (Centroid)", color=CEN_COLOR, hatch=CEN_HATCH, edgecolor="black")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(BRIGHTNESS_LABELS)
    ax.set_xlabel("Brightness Factor $B$")
    ax.set_ylabel("Mean Computation Time (s)")
    ax.set_title("Computation Time vs. Sensor Brightness")
    ax.legend(fontsize=9)
    fig.savefig(os.path.join(FIG_DIR, "fig_time_vs_brightness.pdf"))
    plt.close(fig)
    print(f"Figures saved to {FIG_DIR}")


def _sci(v):
    if np.isnan(v):
        return "---"
    mant, exp = f"{v:.2e}".split("e")
    return f"${mant}{{\\times}}10^{{{int(exp)}}}$"


def generate_latex_table(stats):
    rows = []
    for s, label in zip(stats, BRIGHTNESS_LABELS):
        f, c = s["forward"], s["centroid"]
        label_tex = label.replace("%", r"\%")
        rows.append(
            f"  {label_tex:6s} & {_sci(f['rot_med'])} & {_sci(f['omg_med'])} & {f['time_mean']:.2f} "
            f"& {_sci(c['rot_med'])} & {_sci(c['omg_med'])} & {c['time_mean']:.3f} "
            f"& {c['fails']}/{c['n']} \\\\")
    body = "\n".join(rows)
    table = (
        "\\begin{tabular}{c|ccc|cccc}\n\\hline\n"
        " & \\multicolumn{3}{c|}{Forward (Geometric)} & \\multicolumn{4}{c}{Backward (Centroid)} \\\\\n"
        "$B$ & $\\tilde{\\epsilon}_R$ (deg$^2$) & $\\tilde{\\epsilon}_{\\omega}$ (rad/s)$^2$ & $\\bar{t}$ (s)\n"
        "    & $\\tilde{\\epsilon}_R$ (deg$^2$) & $\\tilde{\\epsilon}_{\\omega}$ (rad/s)$^2$ & $\\bar{t}$ (s) & Failures \\\\\n"
        "\\hline\n" + body + "\n\\hline\n\\end{tabular}\n")
    path = os.path.join(OUT_DIR, "paper_table.tex")
    with open(path, "w") as fh:
        fh.write(table)
    print(f"LaTeX table saved: {path}")


def generate_extra_table(stats):
    """Tail statistics and mid-exposure attitude error for both methods."""
    rows = []
    for s, label in zip(stats, BRIGHTNESS_LABELS):
        cells = [label.replace("%", r"\%")]
        for algo in ALGOS:
            a = s[algo]
            angle = "---" if np.isnan(a["angle_mid_med"]) else f"{a['angle_mid_med']:.3f}"
            cells += [_sci(a["rot_mean"]), _sci(a["rot_p90"]), _sci(a["rot_mid_med"]), angle]
        rows.append("  " + " & ".join(cells) + r" \\")
    table = (
        "\\begin{tabular}{c|cccc|cccc}\n\\hline\n"
        " & \\multicolumn{4}{c|}{Forward (Geometric)} & \\multicolumn{4}{c}{Backward (Centroid)} \\\\\n"
        "$B$ & mean $\\epsilon_R$ & 90th pct.\\ $\\epsilon_R$ & $\\tilde{\\epsilon}_{R,\\rm mid}$ & $\\tilde{\\phi}_{\\rm mid}$ (deg)\n"
        "    & mean $\\epsilon_R$ & 90th pct.\\ $\\epsilon_R$ & $\\tilde{\\epsilon}_{R,\\rm mid}$ & $\\tilde{\\phi}_{\\rm mid}$ (deg) \\\\\n"
        "\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")
    path = os.path.join(OUT_DIR, "paper_table_extra.tex")
    with open(path, "w") as fh:
        fh.write(table)
    print(f"LaTeX table saved: {path}")


if __name__ == "__main__":
    run_sweep()
