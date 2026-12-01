"""
sim_core.py — Self-contained simulator and estimators for the revised AIAA paper.

Conventions
-----------
* Attitude matrix A maps inertial vectors into the camera/body frame: v_b = A v_i.
* A0 = Rz(r_z) Ry(r_y) Rx(r_x) (intrinsic ZYX Euler angles, degrees); the
  parameter vector is theta = (r_z, r_y, r_x, w_x, w_y, w_z).
* Constant body-frame angular velocity w (rad/s): A(t) = exp(-S(w) t) A0, so a
  body-frame star vector obeys s_dot = S(s) w (S(a) b = a x b).
* Pinhole camera, focal length F pixels, optical axis at the image centre.
  Pixel (i, j) covers [i, i+1) x [j, j+1); its centre is (i + 0.5, j + 0.5).

Fairness
--------
Both estimators receive the same binary image and the same prior estimate
(true parameters + INIT_PERTURBATION). Neither estimator sees the truth.
"""

import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

WIDTH = HEIGHT = 1000
FOCAL = 250.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
N_STARS = 50
CATALOG_SEED = 2005
T_START, T_END = 0.0, 0.5

PARAM_SCALE = np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05])
INIT_PERTURBATION = np.array([0.2, -0.2, 0.2, 0.005, -0.005, 0.002])
SAMPLES_PER_STREAK = 50
PHASE1_OPTIONS = {"maxiter": 200, "ftol": 1e-4, "gtol": 1e-3, "eps": 1e-3}
PHASE2_OPTIONS = {"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8, "eps": 1e-5}
PHASE2_GATE_PX = 2.0
PIXEL_QUANT_VAR = 1.0 / 12.0
ENDPOINT_TOL_PX = 0.5 * np.sqrt(2.0)
CENTROID_GATE_PX = 15.0
CENTROID_MIN_EXTENT_PX = 2.0
MIN_STREAKS = 3


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def make_catalog(seed=CATALOG_SEED, n_stars=N_STARS):
    """Inertial unit vectors whose identity-attitude projections are uniform over the frame."""
    rng = np.random.default_rng(seed)
    pix = rng.uniform(0.0, [WIDTH, HEIGHT], size=(n_stars, 2))
    v = np.column_stack([pix[:, 0] - CX, pix[:, 1] - CY, np.full(n_stars, FOCAL)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def attitude_matrix(theta, t):
    a0 = R.from_euler("ZYX", theta[:3], degrees=True).as_matrix()
    return R.from_rotvec(-np.asarray(theta[3:], float) * (t - T_START)).as_matrix() @ a0


def euler_from_matrix(a):
    return R.from_matrix(a).as_euler("ZYX", degrees=True)


def project(v_body):
    z = np.maximum(v_body[:, 2], 1e-9)
    return np.column_stack([FOCAL * v_body[:, 0] / z + CX, FOCAL * v_body[:, 1] / z + CY])


def pixel_to_unit(p):
    v = np.column_stack([p[:, 0] - CX, p[:, 1] - CY, np.full(len(p), FOCAL)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def clip_segments(p0, p1):
    """Liang-Barsky clipping of segments to the sensor [0, W) x [0, H)."""
    d = p1 - p0
    t0, t1 = np.zeros(len(p0)), np.ones(len(p0))
    ok = np.ones(len(p0), bool)
    w, h = WIDTH - 1e-9, HEIGHT - 1e-9
    for p, q in ((-d[:, 0], p0[:, 0]), (d[:, 0], w - p0[:, 0]),
                 (-d[:, 1], p0[:, 1]), (d[:, 1], h - p0[:, 1])):
        par = np.abs(p) < 1e-12
        ok &= ~(par & (q < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(par, 0.0, q / np.where(par, 1.0, p))
        t0 = np.where((p < 0) & ~par, np.maximum(t0, r), t0)
        t1 = np.where((p > 0) & ~par, np.minimum(t1, r), t1)
    ok &= t0 <= t1
    return p0 + t0[:, None] * d, p0 + t1[:, None] * d, ok


def streak_endpoints(catalog, theta):
    """Clipped streak endpoints (pixels) at t_start/t_end and an in-frame mask."""
    starts = project(catalog @ attitude_matrix(theta, T_START).T)
    ends = project(catalog @ attitude_matrix(theta, T_END).T)
    return clip_segments(starts, ends)


# ---------------------------------------------------------------------------
# Sensor image
# ---------------------------------------------------------------------------

def ideal_streak_pixels(catalog, theta):
    """Sorted unique (x, y) indices of every pixel crossed by the exact projected trajectory."""
    starts = project(catalog @ attitude_matrix(theta, T_START).T)
    ends = project(catalog @ attitude_matrix(theta, T_END).T)
    chord = np.max(np.linalg.norm(ends - starts, axis=1))
    ts = np.linspace(T_START, T_END, int(np.ceil(chord / 0.02)) + 2)
    a0 = R.from_euler("ZYX", theta[:3], degrees=True).as_matrix()
    rots = R.from_rotvec(-np.outer(ts - T_START, np.asarray(theta[3:], float))).as_matrix() @ a0
    v_body = np.einsum("tij,kj->tki", rots, catalog).reshape(-1, 3)
    cells = np.floor(project(v_body)).astype(int)
    inside = (cells[:, 0] >= 0) & (cells[:, 0] < WIDTH) & (cells[:, 1] >= 0) & (cells[:, 1] < HEIGHT)
    return np.unique(cells[inside], axis=0)


def make_observation(catalog, theta, brightness, dropout_seed):
    """Binary image after independent per-pixel survival with probability B.

    One uniform draw per ideal pixel is reused across brightness levels (common
    random numbers), so lower-B images are subsets of higher-B images.
    """
    cells = ideal_streak_pixels(catalog, theta)
    u = np.random.default_rng(dropout_seed).random(len(cells))
    lit = cells[u < brightness]
    img = np.zeros((HEIGHT, WIDTH), np.uint8)
    img[lit[:, 1], lit[:, 0]] = 255
    return img, len(cells)


def image_points(img):
    ys, xs = np.nonzero(img)
    return np.column_stack([xs, ys]).astype(float) + 0.5


# ---------------------------------------------------------------------------
# Forward method
# ---------------------------------------------------------------------------

def chamfer_distance(theta, catalog, obs_tree):
    s, e, ok = streak_endpoints(catalog, theta)
    if not ok.any():
        return 1e6
    alpha = np.linspace(0.0, 1.0, SAMPLES_PER_STREAK)[:, None, None]
    sim = (s[ok][None] * (1 - alpha) + e[ok][None] * alpha).reshape(-1, 2)
    q_to_p = np.mean(obs_tree.query(sim)[0])
    p_to_q = np.mean(cKDTree(sim).query(obs_tree.data)[0])
    return q_to_p + p_to_q


def match_pixels_to_streaks(catalog, theta, points, gate=PHASE2_GATE_PX):
    """Assign observed pixel centres to the nearest streak predicted at theta."""
    s, e, ok = streak_endpoints(catalog, theta)
    if not ok.any():
        return None
    stars = np.flatnonzero(ok)
    s, e = s[ok], e[ok]
    d = e - s
    l2 = np.maximum(np.sum(d * d, axis=1), 1e-12)
    rel = points[:, None, :] - s[None]
    u = np.sum(rel * d[None], axis=-1) / l2[None]
    nearest = s[None] + np.clip(u, 0.0, 1.0)[..., None] * d[None]
    dist = np.linalg.norm(points[:, None, :] - nearest, axis=-1)
    k = np.argmin(dist, axis=1)
    keep = dist[np.arange(len(points)), k] < gate

    star_ids, counts, lo, hi, members, labels, lengths = [], [], [], [], [], [], []
    for j in np.unique(k[keep]):
        m = keep & (k == j)
        pts, uj = points[m], u[m, j]
        star_ids.append(stars[j])
        counts.append(len(pts))
        lo.append(pts[np.argmin(uj)])
        hi.append(pts[np.argmax(uj)])
        members.append(pts)
        labels.append(np.full(len(pts), len(star_ids) - 1))
        lengths.append(np.sqrt(l2[j]))
    if not star_ids:
        return None
    n = np.array(counts, float)
    length = np.array(lengths)
    # Along-track variance of an extreme survivor among n uniform samples, plus
    # pixel quantization; fixed at the association estimate.
    extreme_var = n * length ** 2 / ((n + 1.0) ** 2 * (n + 2.0))
    return {
        "stars": np.array(star_ids), "n": n,
        "lo": np.array(lo), "hi": np.array(hi),
        "points": np.vstack(members), "label": np.concatenate(labels),
        "endpoint_weight": 1.0 / (extreme_var + PIXEL_QUANT_VAR),
    }


def fine_tracking_loss(theta, catalog, match):
    """Observation-only Phase 2 loss.

    Pixel term: every associated pixel contributes its perpendicular distance to
    the predicted streak line, plus a hinge if it lies beyond either predicted
    endpoint. Endpoint term (streaks with n >= 2 associated pixels only): the
    along-track positions of the extreme pixels are compared with their expected
    positions under independent pixel dropout. If a clipped streak crosses m
    pixels and n survive, the first survivor sits on average (m - n)/(n + 1)
    pixel steps inside the true endpoint. Each residual is weighted by its
    expected variance. Neither term uses the true parameters.
    """
    s, e, ok = streak_endpoints(catalog, theta)
    s, e, ok = s[match["stars"]], e[match["stars"]], ok[match["stars"]]
    if not ok.all():
        return 1e6
    d = e - s
    length = np.linalg.norm(d, axis=1)
    u = np.where(length[:, None] > 1e-9, d / np.maximum(length, 1e-12)[:, None], [1.0, 0.0])
    step_density = np.abs(u[:, 0]) + np.abs(u[:, 1])
    m = 1.0 + length * step_density
    n = match["n"]
    gap = (m - n) / ((n + 1.0) * step_density)
    multi = n >= 2
    along_lo = np.sum((match["lo"] - s - gap[:, None] * u) * u, axis=1)
    along_hi = np.sum((match["hi"] - e + gap[:, None] * u) * u, axis=1)
    endpoint = np.sum(match["endpoint_weight"][multi] * (along_lo[multi] ** 2 + along_hi[multi] ** 2))

    lab = match["label"]
    rel = match["points"] - s[lab]
    perp = rel[:, 0] * u[lab, 1] - rel[:, 1] * u[lab, 0]
    along = np.sum(rel * u[lab], axis=1)
    overhang = (np.maximum(0.0, -along - ENDPOINT_TOL_PX)
                + np.maximum(0.0, along - length[lab] - ENDPOINT_TOL_PX))
    pixel = np.sum(perp ** 2 + overhang ** 2) / PIXEL_QUANT_VAR
    return (endpoint + pixel) / (len(lab) + 2 * np.count_nonzero(multi))


def run_forward(catalog, img, prior, trace=None):
    """Two-phase forward estimator. Returns (theta_hat or None, seconds, info)."""
    t0 = time.perf_counter()
    points = image_points(img)
    if len(points) == 0:
        return None, time.perf_counter() - t0, {"phase2": False}
    tree = cKDTree(points)

    def f1(q):
        val = chamfer_distance(q * PARAM_SCALE, catalog, tree)
        if trace is not None:
            trace["phase1"].append(val)
        return val

    res1 = minimize(f1, np.asarray(prior) / PARAM_SCALE, method="L-BFGS-B", options=PHASE1_OPTIONS)
    theta1 = res1.x * PARAM_SCALE
    info = {"phase1_loss": res1.fun, "phase1_nfev": res1.nfev, "phase2": False,
            "phase1_converged": bool(res1.success), "phase2_converged": True}

    match = match_pixels_to_streaks(catalog, theta1, points)
    if match is None or len(match["stars"]) < MIN_STREAKS:
        return theta1, time.perf_counter() - t0, info

    def f2(q):
        val = fine_tracking_loss(q * PARAM_SCALE, catalog, match)
        if trace is not None:
            trace["phase2"].append(val)
        return val

    res2 = minimize(f2, res1.x, method="L-BFGS-B", options=PHASE2_OPTIONS)
    info.update(phase2=True, phase2_loss=res2.fun, phase2_nfev=res2.nfev,
                matched_streaks=len(match["stars"]), phase2_converged=bool(res2.success))
    return res2.x * PARAM_SCALE, time.perf_counter() - t0, info


# ---------------------------------------------------------------------------
# Backward (centroid kinematic) method
# ---------------------------------------------------------------------------

def _farthest_pair(pts):
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)
    dist = np.linalg.norm(hull[:, None] - hull[None], axis=-1)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return hull[i], hull[j], dist[i, j]


def extract_streaks(img):
    """Lit pixels and centroid of each connected region after 5x5 closing."""
    closed = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(closed, connectivity=8)
    ys, xs = np.nonzero(img)
    lab = labels[ys, xs]
    pts_all = np.column_stack([xs, ys]).astype(float) + 0.5
    found = []
    for region in np.unique(lab):
        pts = pts_all[lab == region]
        if len(pts) < 2:
            continue
        if _farthest_pair(pts)[2] > CENTROID_MIN_EXTENT_PX:
            found.append((pts.mean(axis=0), pts))
    return found


def run_centroid(catalog, img, prior):
    """Centroid kinematic estimator. Returns (theta_hat or None, seconds, info)."""
    t0 = time.perf_counter()
    t_exp = T_END - T_START
    t_mid = T_START + t_exp / 2.0
    found = extract_streaks(img)

    # Star identification against positions predicted from the shared prior;
    # regions assigned to the same star are merged into one streak.
    predicted = project(catalog @ attitude_matrix(prior, t_mid).T)
    tree = cKDTree(predicted)
    groups = {}
    for centroid, pts in found:
        dist, idx = tree.query(centroid)
        if dist < CENTROID_GATE_PX:
            groups.setdefault(int(idx), []).append(pts)
    if len(groups) < MIN_STREAKS:
        return None, time.perf_counter() - t0, {"streaks": len(groups)}

    idx = np.array(sorted(groups))
    merged = [np.vstack(groups[k]) for k in idx]
    v_body = pixel_to_unit(np.array([pts.mean(axis=0) for pts in merged]))
    w_mat = v_body.T @ catalog[idx]
    u, _, vt = np.linalg.svd(w_mat)
    a_mid = u @ np.diag([1.0, 1.0, np.linalg.det(u) * np.linalg.det(vt)]) @ vt

    omega_prior = np.asarray(prior[3:], float)
    rows, rhs = [], []
    for s_c, pts in zip(v_body, merged):
        p1, p2, _ = _farthest_pair(pts)
        s1, s2 = pixel_to_unit(np.array([p1, p2]))
        delta = s2 - s1
        s_mat = skew(s_c)
        if np.dot(delta, s_mat @ omega_prior) < 0:  # endpoint order from the prior
            delta = -delta
        rows.append(s_mat)
        rhs.append(delta / t_exp)
    omega = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]

    a0 = R.from_rotvec(omega * (t_mid - T_START)).as_matrix() @ a_mid
    theta = np.concatenate([euler_from_matrix(a0), omega])
    return theta, time.perf_counter() - t0, {"streaks": len(groups)}


# ---------------------------------------------------------------------------
# Trials and metrics
# ---------------------------------------------------------------------------

T_MID = (T_START + T_END) / 2.0


def prior_from_truth(truth):
    return np.asarray(truth, float) + INIT_PERTURBATION


def rotation_mse_deg2(est, truth):
    return float(np.mean((np.asarray(est[:3]) - np.asarray(truth[:3])) ** 2))


def omega_mse_rads2(est, truth):
    return float(np.mean((np.asarray(est[3:]) - np.asarray(truth[3:])) ** 2))


def rotation_mse_mid_deg2(est, truth):
    """Euler-angle MSE of the attitude at mid-exposure."""
    return float(np.mean((euler_from_matrix(attitude_matrix(est, T_MID))
                          - euler_from_matrix(attitude_matrix(truth, T_MID))) ** 2))


def rotation_angle_deg(est, truth, t):
    """Total (geodesic) rotation angle between estimated and true attitude at time t."""
    delta = attitude_matrix(est, t) @ attitude_matrix(truth, t).T
    return float(np.degrees(np.linalg.norm(R.from_matrix(delta).as_rotvec())))


def run_trial(catalog, truth, brightness, dropout_seed, prior=None):
    img, n_ideal = make_observation(catalog, truth, brightness, dropout_seed)
    prior = prior_from_truth(truth) if prior is None else np.asarray(prior, float)
    out = {"n_ideal_px": n_ideal, "n_lit_px": int(np.count_nonzero(img))}
    nan = float("nan")
    for name, fn in (("forward", run_forward), ("centroid", run_centroid)):
        est, secs, info = fn(catalog, img, prior)
        ok = est is not None
        out[name] = {
            "success": ok,
            "rot_mse": rotation_mse_deg2(est, truth) if ok else nan,
            "omg_mse": omega_mse_rads2(est, truth) if ok else nan,
            "rot_mse_mid": rotation_mse_mid_deg2(est, truth) if ok else nan,
            "angle_deg": rotation_angle_deg(est, truth, T_START) if ok else nan,
            "angle_mid_deg": rotation_angle_deg(est, truth, T_MID) if ok else nan,
            "time_s": secs,
            **{k: v for k, v in info.items() if np.isscalar(v)},
        }
    return out


def apply_paper_style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif", "font.size": 11, "axes.titlesize": 12,
        "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "lines.linewidth": 1.5, "axes.grid": True,
        "grid.linestyle": "--", "grid.alpha": 0.4, "figure.dpi": 150,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
