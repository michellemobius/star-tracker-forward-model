"""
sim_prior_sweep.py — Sensitivity to the accuracy of the prior at fixed B = 0.10.

The main sweeps use one fixed prior perturbation. Here each trial draws a random
prior error: Gaussian Euler-angle errors with standard deviation sigma (deg) per
axis and Gaussian angular-velocity errors of 0.005 rad/s per axis. Both
estimators receive the same image and the same prior.

Outputs
-------
results/prior_sweep_raw.csv
results/prior_sweep_summary.txt
results/paper_table_prior.tex
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc  # noqa: E402
import sim_brightness_sweep as bw  # noqa: E402

BRIGHTNESS = 0.10
SIGMAS_DEG = [0.2, 1.0, 2.0]
OMEGA_SIGMA = 0.005
PRIOR_SEED = 2026
ALGOS = ("forward", "centroid")


def run_sweep():
    catalog = sc.make_catalog()
    trials = bw.make_trials()
    rows = []
    for j, sigma in enumerate(SIGMAS_DEG):
        rng = np.random.default_rng(PRIOR_SEED + j)
        print(f"\n=== prior sigma = {sigma} deg ({len(trials)} trials) ===")
        for i, truth in enumerate(trials):
            pert = np.concatenate([rng.normal(0.0, sigma, 3), rng.normal(0.0, OMEGA_SIGMA, 3)])
            prior = truth + pert
            out = sc.run_trial(catalog, truth, BRIGHTNESS, bw.DROPOUT_SEED + i, prior=prior)
            for algo in ALGOS:
                r = out[algo]
                rows.append({"sigma_deg": sigma, "trial": i, "algo": algo,
                             "prior_rot_mse": sc.rotation_mse_deg2(prior, truth),
                             "prior_omg_mse": sc.omega_mse_rads2(prior, truth),
                             "rot_mse": r["rot_mse"], "omg_mse": r["omg_mse"],
                             "rot_mse_mid": r["rot_mse_mid"], "success": int(r["success"]),
                             "time_s": r["time_s"]})
            sys.stdout.write(f"\r  trial {i + 1:3d}/{len(trials)}")
            sys.stdout.flush()

    path = os.path.join(bw.OUT_DIR, "prior_sweep_raw.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved: {path}")
    summarize(rows)


def summarize(rows):
    lines = [f"Prior-accuracy sweep (B = {BRIGHTNESS}), medians over trials that returned an estimate",
             "=" * 72]
    table_rows = []
    for sigma in SIGMAS_DEG:
        level = [r for r in rows if r["sigma_deg"] == sigma]
        prior_med = float(np.median([r["prior_rot_mse"] for r in level if r["algo"] == "forward"]))
        cells = [f"{sigma:.1f}", bw._sci(prior_med)]
        lines.append(f"\nsigma = {sigma} deg: prior median rot MSE = {prior_med:.3e}")
        for algo in ALGOS:
            rs = [r for r in level if r["algo"] == algo]
            ok = [r for r in rs if r["success"]]
            med = float(np.median([r["rot_mse"] for r in ok])) if ok else float("nan")
            worse = sum(r["rot_mse"] > r["prior_rot_mse"] for r in ok)
            fails = len(rs) - len(ok)
            lines.append(f"  {algo:8s} rot med={med:.3e}  fails={fails}/{len(rs)}  "
                         f"rot worse than its prior={worse}/{len(ok)}")
            cells += [bw._sci(med), f"{fails}/{len(rs)}", f"{worse}"]
        table_rows.append("  " + " & ".join(cells) + r" \\")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(bw.OUT_DIR, "prior_sweep_summary.txt"), "w") as f:
        f.write(text)
    table = (
        "\\begin{tabular}{cc|ccc|ccc}\n\\hline\n"
        " & & \\multicolumn{3}{c|}{Forward (Geometric)} & \\multicolumn{3}{c}{Backward (Centroid)} \\\\\n"
        "$\\sigma$ (deg) & Prior $\\tilde{\\epsilon}_R$ & $\\tilde{\\epsilon}_R$ & Failures & Worse than prior"
        " & $\\tilde{\\epsilon}_R$ & Failures & Worse than prior \\\\\n"
        "\\hline\n" + "\n".join(table_rows) + "\n\\hline\n\\end{tabular}\n")
    path = os.path.join(bw.OUT_DIR, "paper_table_prior.tex")
    with open(path, "w") as fh:
        fh.write(table)
    print(f"LaTeX table saved: {path}")


if __name__ == "__main__":
    run_sweep()
