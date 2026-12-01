"""
sim_streak_visualization.py — Sensor image panel figure for the revised paper.

2 x 3 panel of the binary images both estimators receive, at three brightness
levels (B = 1.0 / 0.10 / 0.02) and two angular-rate magnitudes. Each panel shows
a 400 x 400-pixel crop at the image centre so that individual pixels are visible.

Outputs
-------
figures/fig_streak_panel.pdf / .png
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc  # noqa: E402

ATTITUDE = [0.5, -0.3, 0.8]
OMEGA_MODERATE = [0.02, 0.02, 0.01]   # |w| = 0.03 rad/s
OMEGA_HIGH = [0.12, 0.08, 0.06]       # |w| = 0.16 rad/s
BRIGHTNESS_LEVELS = [1.0, 0.10, 0.02]
BRIGHTNESS_LABELS = ["$B = 1.0$ (full brightness)", "$B = 0.10$ (10%)", "$B = 0.02$ (2%)"]
CROP = 400
DROPOUT_SEED = 42

_PAPER_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FIG_DIR = os.path.join(_PAPER_DIR, "manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    sc.apply_paper_style()
    catalog = sc.make_catalog()
    omegas = [OMEGA_MODERATE, OMEGA_HIGH]
    row_labels = [f"{name}\n$|\\boldsymbol{{\\omega}}| \\approx {np.linalg.norm(w):.2f}$ rad/s"
                  for name, w in zip(("Moderate slew", "High slew"), omegas)]
    lo = int(sc.CX - CROP / 2)
    fig = plt.figure(figsize=(10, 7))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.08, wspace=0.05,
                           left=0.10, right=0.98, top=0.93, bottom=0.02)
    for row, (omega, row_label) in enumerate(zip(omegas, row_labels)):
        theta = np.concatenate([ATTITUDE, omega])
        for col, (b, col_label) in enumerate(zip(BRIGHTNESS_LEVELS, BRIGHTNESS_LABELS)):
            img, _ = sc.make_observation(catalog, theta, b, DROPOUT_SEED + row)
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img[lo:lo + CROP, lo:lo + CROP], cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(col_label, fontsize=10, pad=4)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=9, labelpad=6)
    fig.suptitle("Synthetic Focal-Plane Images Under Varying Brightness (Pixel Dropout, "
                 f"central {CROP}$\\times${CROP} px)", fontsize=11, y=0.98)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_streak_panel.{ext}"))
    plt.close(fig)
    print(f"Saved streak panel to {FIG_DIR}")


if __name__ == "__main__":
    main()
