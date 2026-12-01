"""
sim_arc_check.py — Approximation and diagnostic checks quoted in the manuscript.

1. Straight-line streak approximation: maximum perpendicular deviation (px) of
   the exact projected trajectory from its chord, over every star in every
   trial of both sweeps.
2. Centroid-method streak shortening: median ratio of measured to true streak
   length (unclipped streaks longer than 5 px, all 50 brightness-sweep trials,
   association through the shared prior).
3. Centroid-method error vs. rate at full brightness (10 trials per rate).

Output: results/arc_check.txt
"""

import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc  # noqa: E402
import sim_angular_velocity_sweep as ow  # noqa: E402
import sim_brightness_sweep as bw  # noqa: E402


def streak_length_ratio(catalog, trials, brightness):
    """Median measured/true length of the centroid method's merged streaks.

    Regions are associated with stars through the shared prior, as in
    run_centroid; streaks that leave the sensor are excluded so that edge
    clipping does not count as shortening.
    """
    ratios = []
    for i, theta in enumerate(trials):
        img, _ = sc.make_observation(catalog, theta, brightness, bw.DROPOUT_SEED + i)
        prior = sc.prior_from_truth(theta)
        s = sc.project(catalog @ sc.attitude_matrix(theta, sc.T_START).T)
        e = sc.project(catalog @ sc.attitude_matrix(theta, sc.T_END).T)
        inside = np.all((s >= 0) & (s < sc.WIDTH) & (e >= 0) & (e < sc.HEIGHT), axis=1)
        tree = cKDTree(sc.project(catalog @ sc.attitude_matrix(prior, sc.T_MID).T))
        groups = {}
        for centroid, pts in sc.extract_streaks(img):
            dist, k = tree.query(centroid)
            if dist < sc.CENTROID_GATE_PX:
                groups.setdefault(k, []).append(pts)
        for k, g in groups.items():
            true_len = np.linalg.norm(e[k] - s[k])
            if inside[k] and true_len > 5:
                ratios.append(sc._farthest_pair(np.vstack(g))[2] / true_len)
    return float(np.median(ratios))


def centroid_full_brightness(catalog, mag, n=10, seed=1):
    rng = np.random.default_rng(seed)
    errs = []
    for i in range(n):
        d = rng.standard_normal(3)
        theta = np.concatenate([rng.uniform(-1.5, 1.5, 3), mag * d / np.linalg.norm(d)])
        img, _ = sc.make_observation(catalog, theta, 1.0, bw.DROPOUT_SEED + i)
        est, _, _ = sc.run_centroid(catalog, img, sc.prior_from_truth(theta))
        errs.append(sc.rotation_mse_deg2(est, theta))
    return float(np.median(errs))


def max_chord_deviation(catalog, theta, n_steps=41):
    ts = np.linspace(sc.T_START, sc.T_END, n_steps)
    traj = np.stack([sc.project(catalog @ sc.attitude_matrix(theta, t).T) for t in ts])
    a, b = traj[0], traj[-1]
    d = b - a
    length = np.linalg.norm(d, axis=1)
    inside = np.all((traj >= 0) & (traj < [sc.WIDTH, sc.HEIGHT]), axis=(0, 2)) & (length > 1e-9)
    u = d[inside] / length[inside, None]
    rel = traj[:, inside] - a[inside]
    perp = np.abs(rel[..., 0] * u[:, 1] - rel[..., 1] * u[:, 0])
    return float(perp.max()) if perp.size else 0.0


def main():
    catalog = sc.make_catalog()
    bright = max(max_chord_deviation(catalog, t) for t in bw.make_trials())
    rng = np.random.default_rng(ow.TRIAL_SEED)
    omega_max = {}
    for mag in ow.OMEGA_MAGNITUDES:
        devs = []
        for _ in range(ow.N_TRIALS):
            rot = rng.uniform(-1.5, 1.5, 3)
            direction = rng.standard_normal(3)
            devs.append(max_chord_deviation(catalog, np.concatenate([rot, mag * direction / np.linalg.norm(direction)])))
        omega_max[mag] = max(devs)
    lines = [f"Brightness sweep: sampled max arc-to-chord deviation = {bright:.4f} px"]
    lines += [f"Omega sweep |w|={m:.2f} rad/s: sampled max deviation = {v:.4f} px" for m, v in omega_max.items()]
    all_trials = bw.make_trials()
    for b in (1.0, 0.5):
        lines.append(f"Centroid measured/true streak length, B={b}: median = "
                     f"{streak_length_ratio(catalog, all_trials, b):.3f}")
    for mag in (0.05, 0.10, 0.20):
        lines.append(f"Centroid median rotation MSE at B=1.0, |w|={mag:.2f}: "
                     f"{centroid_full_brightness(catalog, mag):.2e} deg^2")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(bw.OUT_DIR, "arc_check.txt"), "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
