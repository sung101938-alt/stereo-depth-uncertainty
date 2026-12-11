"""
MS2 Real-Road Daytime vs. Nighttime OpenCV StereoSGBM Evaluation & Fig. 3 Generator.
- Evaluates 200 uniformly sampled frames each from MS2 sequences:
    Day  : _2021-08-13-16-08-46
    Night: _2021-08-13-21-58-13
- Reproduces Table 3 (Valid%, RelErr>15%, D1%, Inlier σ_x, Inlier/All MAE, 1.4826*MAD)
- Compares empirical failure rate against Gaussian disparity noise prediction
- Saves Fig. 3: fig3_ms2_day_night.png (300 DPI)
"""

import os
import glob
from math import erf, sqrt
import cv2
import numpy as np
import matplotlib.pyplot as plt

MS2_ROOT = "./MS2dataset"
SEQ_DAY = "_2021-08-13-16-08-46"
SEQ_NIGHT = "_2021-08-13-21-58-13"

MAX_FRAMES = 200
MIN_VALID_DISP = 1.0
REL_FAIL_THRESH = 0.15
D1_THRESH_PX = 3.0
D1_THRESH_REL = 0.05
BINS = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60, 80], dtype=np.float64)

_erf_vec = np.vectorize(erf)


def norm_cdf(z):
    return 0.5 * (1.0 + _erf_vec(z / sqrt(2.0)))


def gaussian_rel_fail_pct(D_arr, fB, sigma_x, tau=0.15):
    """Predicted P(|D_hat - D|/D > tau) [%] under N(0, sigma_x^2) disparity noise."""
    x = fB / D_arr
    z_hi = (tau / (1.0 - tau)) * x / sigma_x
    z_lo = -(tau / (1.0 + tau)) * x / sigma_x
    return 100.0 * ((1.0 - norm_cdf(z_hi)) + norm_cdf(z_lo))


def load_ms2_rgb_calib(seq_sync_dir):
    """Extract RGB focal length f [px] and baseline B [m] (converts mm -> m)."""
    calib = np.load(os.path.join(seq_sync_dir, "calib.npy"), allow_pickle=True).item()
    f = float(np.array(calib["K_rgbL"], dtype=np.float64)[0, 0])
    B_raw = float(np.linalg.norm(np.array(calib["T_rgbR"], dtype=np.float64).ravel()))
    B = B_raw / 1000.0 if B_raw > 10.0 else B_raw
    return f, B


def create_sgbm():
    block_size = 5
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=block_size,
        P1=8 * block_size ** 2,
        P2=32 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def evaluate_sequence(ms2_root, seq_name, max_frames=200):
    sync_dir = os.path.join(ms2_root, "sync_data", seq_name)
    depth_dir = os.path.join(ms2_root, "proj_depth", seq_name, "rgb", "depth_filtered")
    left_dir = os.path.join(sync_dir, "rgb", "img_left")
    right_dir = os.path.join(sync_dir, "rgb", "img_right")

    f, B = load_ms2_rgb_calib(sync_dir)
    depth_files = sorted(glob.glob(os.path.join(depth_dir, "*.png")))
    if not depth_files:
        raise FileNotFoundError(f"depth_filtered files not found in: {depth_dir}")

    if len(depth_files) > max_frames:
        indices = np.linspace(0, len(depth_files) - 1, max_frames, dtype=int)
        depth_files = [depth_files[i] for i in indices]

    sgbm = create_sgbm()
    n_bins = len(BINS) - 1

    bin_err_all = [[] for _ in range(n_bins)]
    bin_err_inl = [[] for _ in range(n_bins)]
    bin_dx_inl = [[] for _ in range(n_bins)]
    all_valid_dx = []

    bin_gt_cnt = np.zeros(n_bins, dtype=np.int64)
    bin_valid_cnt = np.zeros(n_bins, dtype=np.int64)
    bin_rel_fail = np.zeros(n_bins, dtype=np.int64)
    bin_d1_cnt = np.zeros(n_bins, dtype=np.int64)

    for dpath in depth_files:
        fname = os.path.basename(dpath)
        imgL = cv2.imread(os.path.join(left_dir, fname), cv2.IMREAD_GRAYSCALE)
        imgR = cv2.imread(os.path.join(right_dir, fname), cv2.IMREAD_GRAYSCALE)
        raw_d = cv2.imread(dpath, cv2.IMREAD_UNCHANGED)
        if imgL is None or imgR is None or raw_d is None:
            continue

        D_gt = raw_d.astype(np.float64) / 256.0
        gt_mask = (D_gt >= BINS[0]) & (D_gt < BINS[-1])
        gt_disp = np.where(gt_mask, (f * B) / np.maximum(D_gt, 1e-6), 0.0)

        est_disp = sgbm.compute(imgL, imgR).astype(np.float64) / 16.0
        est_mask = gt_mask & (est_disp >= MIN_VALID_DISP)
        D_est = np.where(est_mask, (f * B) / np.maximum(est_disp, 1e-6), 0.0)

        if np.any(est_mask):
            all_valid_dx.append((est_disp[est_mask] - gt_disp[est_mask]).astype(np.float32))

        disp_abs = np.abs(est_disp - gt_disp)
        is_d1 = (disp_abs > D1_THRESH_PX) & ((disp_abs / np.maximum(gt_disp, 1e-6)) > D1_THRESH_REL)
        is_rf = (np.abs(D_est - D_gt) / np.maximum(D_gt, 1e-6)) > REL_FAIL_THRESH

        for b in range(n_bins):
            d_lo, d_hi = BINS[b], BINS[b + 1]
            in_gt = gt_mask & (D_gt >= d_lo) & (D_gt < d_hi)
            in_val = est_mask & (D_gt >= d_lo) & (D_gt < d_hi)

            bin_gt_cnt[b] += np.sum(in_gt)
            n_val = np.sum(in_val)
            bin_valid_cnt[b] += n_val
            if n_val == 0:
                continue

            err_raw = D_est[in_val] - D_gt[in_val]
            inl_m = ~is_d1[in_val]

            bin_d1_cnt[b] += np.sum(is_d1[in_val])
            bin_rel_fail[b] += np.sum(is_rf[in_val])
            bin_err_all[b].append(err_raw.astype(np.float32))
            if np.any(inl_m):
                bin_err_inl[b].append(err_raw[inl_m].astype(np.float32))
                bin_dx_inl[b].append((est_disp[in_val] - gt_disp[in_val])[inl_m].astype(np.float32))

    res = {
        "f": f, "B": B, "fB": f * B,
        "valid_rate": [], "rel_fail": [], "d1_rate": [],
        "sx_bin": [], "mae_inl": [], "mae_all": [], "std_inl": [],
    }

    print(f"\n=== MS2 SGBM Eval: {seq_name} (N={len(depth_files)}, f={f:.2f} px, B={B:.4f} m) ===")
    print(f"{'Bin [m]':>9} | {'Valid%':>6} | {'Rel>15%':>7} | {'D1%':>6} | {'Inl σ_x':>7} | {'Inl MAE':>7} | {'All MAE':>7} | {'Inl Std':>7}")
    print("-" * 78)

    for b in range(n_bins):
        ea = np.concatenate(bin_err_all[b])
        ei = np.concatenate(bin_err_inl[b])
        dx = np.concatenate(bin_dx_inl[b])

        vr = 100.0 * bin_valid_cnt[b] / max(bin_gt_cnt[b], 1)
        rf = 100.0 * bin_rel_fail[b] / max(bin_valid_cnt[b], 1)
        d1 = 100.0 * bin_d1_cnt[b] / max(bin_valid_cnt[b], 1)
        sx = float(np.std(dx))
        mi = float(np.mean(np.abs(ei)))
        ma = float(np.mean(np.abs(ea)))
        si = float(np.std(ei))

        res["valid_rate"].append(vr)
        res["rel_fail"].append(rf)
        res["d1_rate"].append(d1)
        res["sx_bin"].append(sx)
        res["mae_inl"].append(mi)
        res["mae_all"].append(ma)
        res["std_inl"].append(si)

        print(f"{BINS[b]:3.0f}-{BINS[b+1]:<4.0f} | {vr:6.1f} | {rf:7.2f} | {d1:6.2f} | {sx:7.3f} | {mi:7.3f} | {ma:7.3f} | {si:7.3f}")

    all_inl_dx = np.concatenate([np.concatenate(x) for x in bin_dx_inl if x])
    all_val_dx = np.concatenate(all_valid_dx)
    med_err = float(np.median(all_val_dx))
    mad_sigma = float(1.4826 * np.median(np.abs(all_val_dx - med_err)))

    res["sigma_x"] = float(np.std(all_inl_dx))
    res["med_err"] = med_err
    res["mad_sigma"] = mad_sigma
    res["tot_valid"] = 100.0 * bin_valid_cnt.sum() / max(bin_gt_cnt.sum(), 1)
    res["tot_rf"] = 100.0 * bin_rel_fail.sum() / max(bin_valid_cnt.sum(), 1)
    res["tot_d1"] = 100.0 * bin_d1_cnt.sum() / max(bin_valid_cnt.sum(), 1)

    print(
        f"--> Valid: {res['tot_valid']:.2f}% | RelErr>15%: {res['tot_rf']:.2f}% | D1: {res['tot_d1']:.2f}% | "
        f"Inl σ_x: {res['sigma_x']:.3f} px | All-valid median: {med_err:+.3f} px | 1.4826*MAD: {mad_sigma:.3f} px"
    )
    return res


def generate_fig3(res_day, res_night, out_path="fig3_ms2_day_night.png"):
    plt.rcParams["mathtext.fontset"] = "stix"
    centers = 0.5 * (BINS[:-1] + BINS[1:])
    D_lin = np.linspace(5.0, 40.0, 120)
    D_nonlin = np.linspace(40.0, 75.0, 120)
    D_full = np.linspace(5.0, 75.0, 200)

    th_mae_lin = np.sqrt(2.0 / np.pi) * (D_lin ** 2) / res_day["fB"] * res_day["sigma_x"]
    th_mae_nonlin = np.sqrt(2.0 / np.pi) * (D_nonlin ** 2) / res_day["fB"] * res_day["sigma_x"]
    gauss_fail_day = gaussian_rel_fail_pct(D_full, res_day["fB"], res_day["sigma_x"], REL_FAIL_THRESH)

    print(f"\n=== Gaussian Predicted Failure Rate (Day σ_x={res_day['sigma_x']:.3f} px) ===")
    for c, rf_d, rf_n in zip(centers, res_day["rel_fail"], res_night["rel_fail"]):
        gp = float(gaussian_rel_fail_pct(np.array([c]), res_day["fB"], res_day["sigma_x"], REL_FAIL_THRESH)[0])
        print(f"  D={c:4.1f} m | Gauss Pred={gp:5.1f}% | Day Emp={rf_d:5.2f}% | Night Emp={rf_n:5.2f}%")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.05), dpi=300)

    ax1 = axes[0]
    ax1.axvspan(40, 76, color="#edf2f7", alpha=0.85, label=r"Nonlinear regime ($\sigma_x/x > 0.2$)")
    ax1.plot(D_lin, th_mae_lin, "k--", linewidth=1.8,
             label=rf"1st-order MAE (Day $\sigma_x$={res_day['sigma_x']:.2f} px)")
    ax1.plot(D_nonlin, th_mae_nonlin, "k:", linewidth=1.3, alpha=0.7)
    ax1.plot(centers, res_day["mae_inl"], "o-", color="#1b9e77", linewidth=2.0, markersize=5, label="Day — Inlier MAE")
    ax1.plot(centers, res_day["mae_all"], "s--", color="#386cb0", linewidth=1.8, markersize=5, label="Day — All-Pixel MAE")
    ax1.plot(centers, res_night["mae_all"], "^-", color="#d95f02", linewidth=2.1, markersize=5.8, label="Night — All-Pixel MAE")
    ax1.set_title("(a) MS2 SGBM Depth MAE: Day vs. Night", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Ground-Truth Distance D [m]", fontsize=10)
    ax1.set_ylabel("Mean Absolute Depth Error [m]", fontsize=10)
    ax1.set_xlim(4, 76)
    ax1.set_ylim(0, 26)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=7.9, loc="upper left")

    ax2 = axes[1]
    w = 1.9
    ax2.bar(centers - w / 2, res_day["rel_fail"], width=w, color="#1b9e77", alpha=0.85,
            label=f"Day Emp. RelErr > 15% (avg {res_day['tot_rf']:.1f}%)")
    ax2.bar(centers + w / 2, res_night["rel_fail"], width=w, color="#d95f02", alpha=0.85,
            label=f"Night Emp. RelErr > 15% (avg {res_night['tot_rf']:.1f}%)")
    ax2.plot(D_full, gauss_fail_day, "k--", linewidth=2.0,
             label=rf"Gaussian Model Pred. ($\sigma_x$={res_day['sigma_x']:.2f} px)")
    ax2.annotate("Non-Gaussian\noutliers", xy=(11, 20), xytext=(15, 58),
                 arrowprops=dict(arrowstyle="->", color="#2d3748", lw=1.2),
                 fontsize=8.2, fontweight="bold", color="#2d3748")
    ax2.set_title(r"(b) Depth Failure Rate ($|\Delta D|/D > 15\%$): Empirical vs. Gaussian", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Ground-Truth Distance D [m]", fontsize=10)
    ax2.set_ylabel("Relative Depth Failure Rate [%]", fontsize=10)
    ax2.set_ylim(0, 82)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    res_day = evaluate_sequence(MS2_ROOT, SEQ_DAY, MAX_FRAMES)
    res_night = evaluate_sequence(MS2_ROOT, SEQ_NIGHT, MAX_FRAMES)
    generate_fig3(res_day, res_night)
