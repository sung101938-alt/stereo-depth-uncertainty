"""
SGBM Outlier-Filtering Strength vs. Coverage Tradeoff (Table 5)
& Maximum Allowable Speed / Required Optics Calculations (Table 6, Sec. 4.3).
- Evaluates 4 OpenCV StereoSGBM filtering levels (No-Filter, Baseline, Strict, VeryStrict)
  on 200 uniformly sampled frames each from MS2 Day & Night sequences.
- Computes maximum stereo-only speed v_max for 5% and 10% relative depth error at stopping distance
  (tau = 0.1 s, a = 7 m/s^2) and required optics fB_req for 30, 60, 100 km/h.
"""

import os
import glob
import cv2
import numpy as np

MS2_ROOT = "./MS2dataset"
SEQS = [
    ("Day",   "_2021-08-13-16-08-46"),
    ("Night", "_2021-08-13-21-58-13"),
]

MAX_FRAMES = 200
MIN_VALID_DISP = 1.0
REL_FAIL_THRESH = 0.15
D1_PX, D1_REL = 3.0, 0.05

CONFIGS = [
    ("No-Filter (LR=off, uniq=0, spk=0)",    dict(disp12MaxDiff=-1, uniquenessRatio=0,  speckleWindowSize=0,   speckleRange=0)),
    ("Baseline  (LR=1,   uniq=10, spk=100)", dict(disp12MaxDiff=1,  uniquenessRatio=10, speckleWindowSize=100, speckleRange=32)),
    ("Strict    (LR=1,   uniq=20, spk=100)", dict(disp12MaxDiff=1,  uniquenessRatio=20, speckleWindowSize=100, speckleRange=32)),
    ("VeryStrict(LR=0,   uniq=25, spk=100)", dict(disp12MaxDiff=0,  uniquenessRatio=25, speckleWindowSize=100, speckleRange=32)),
]


def v_max_kmh(D_max, tau=0.1, a=7.0):
    """Solve v*tau + v^2/(2*a) = D_max and return speed in km/h."""
    v_ms = -a * tau + np.sqrt((a * tau) ** 2 + 2.0 * a * D_max)
    return float(v_ms * 3.6)


def print_vmax_and_required_optics(fB_ms2=764.5139 * 0.2991842, sx_day=1.264, sx_ngt=1.379):
    tau, a = 0.1, 7.0
    print("=== Max Allowable Speed under Stopping-Distance Relative Depth Error (tau=0.1 s, a=7 m/s^2) ===")
    for name, fB, sx in [
        ("Ideal (fB=300, σ_x=0.25 px)",       300.0,  0.250),
        ("MS2 Day SGBM (228.7, 1.264 px)",    fB_ms2, sx_day),
        ("MS2 Night SGBM (228.7, 1.379 px)",  fB_ms2, sx_ngt),
    ]:
        d5, d10 = 0.05 * fB / sx, 0.10 * fB / sx
        print(f"  {name:34s} | 5%: D_max={d5:5.1f} m -> {v_max_kmh(d5, tau, a):5.1f} km/h | "
              f"10%: D_max={d10:5.1f} m -> {v_max_kmh(d10, tau, a):5.1f} km/h")

    print("\n=== Stopping Distance & Required Optics fB_req for 5% Error (Table 6, Day SGBM σ_x=1.264 px) ===")
    for v_kmh in [30, 60, 100]:
        v = v_kmh / 3.6
        d_stop = v * tau + v ** 2 / (2.0 * a)
        sig_id = (d_stop ** 2) / 300.0 * 0.25
        sig_ms2 = (d_stop ** 2) / fB_ms2 * sx_day
        fB_req = d_stop * sx_day / 0.05
        print(f"  {v_kmh:3d} km/h | d_stop={d_stop:5.2f} m | Ideal σ_D={sig_id:4.2f} m ({100*sig_id/d_stop:4.1f}%) "
              f"| MS2 σ_D={sig_ms2:5.2f} m ({100*sig_ms2/d_stop:4.1f}%) "
              f"| fB_req={fB_req:6.0f} px*m ({fB_req/fB_ms2:.2f}x MS2)")


def load_calib(sync_dir):
    c = np.load(os.path.join(sync_dir, "calib.npy"), allow_pickle=True).item()
    f = float(np.array(c["K_rgbL"], dtype=np.float64)[0, 0])
    B_raw = float(np.linalg.norm(np.array(c["T_rgbR"], dtype=np.float64).ravel()))
    return f, (B_raw / 1000.0 if B_raw > 10.0 else B_raw)


def make_sgbm(cfg):
    bs = 5
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=128, blockSize=bs,
        P1=8 * bs ** 2, P2=32 * bs ** 2,
        disp12MaxDiff=cfg["disp12MaxDiff"],
        uniquenessRatio=cfg["uniquenessRatio"],
        speckleWindowSize=cfg["speckleWindowSize"],
        speckleRange=cfg["speckleRange"],
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def eval_filter_sweep(label, seq_name):
    sync_dir = os.path.join(MS2_ROOT, "sync_data", seq_name)
    depth_dir = os.path.join(MS2_ROOT, "proj_depth", seq_name, "rgb", "depth_filtered")
    left_dir = os.path.join(sync_dir, "rgb", "img_left")
    right_dir = os.path.join(sync_dir, "rgb", "img_right")

    f, B = load_calib(sync_dir)
    fB = f * B

    files = sorted(glob.glob(os.path.join(depth_dir, "*.png")))
    indices = np.linspace(0, len(files) - 1, min(MAX_FRAMES, len(files)), dtype=int)
    files = [files[i] for i in indices]

    matchers = [(name, make_sgbm(cfg)) for name, cfg in CONFIGS]
    stats = {
        name: dict(gt_all=0, val_all=0, rf_all=0, d1_all=0,
                   gt_near=0, val_near=0, rf_near=0, mae_near_sum=0.0, dx_inl_list=[])
        for name, _ in matchers
    }

    for dpath in files:
        fn = os.path.basename(dpath)
        imL = cv2.imread(os.path.join(left_dir, fn), cv2.IMREAD_GRAYSCALE)
        imR = cv2.imread(os.path.join(right_dir, fn), cv2.IMREAD_GRAYSCALE)
        raw_d = cv2.imread(dpath, cv2.IMREAD_UNCHANGED)
        if imL is None or imR is None or raw_d is None:
            continue

        D_gt = raw_d.astype(np.float64) / 256.0
        gt_all_m = (D_gt >= 5.0) & (D_gt < 80.0)
        gt_near_m = (D_gt >= 5.0) & (D_gt < 15.0)
        gt_disp = np.where(gt_all_m, fB / np.maximum(D_gt, 1e-6), 0.0)
        n_gt_all, n_gt_near = int(gt_all_m.sum()), int(gt_near_m.sum())

        for name, sgbm in matchers:
            st = stats[name]
            st["gt_all"] += n_gt_all
            st["gt_near"] += n_gt_near

            est_disp = sgbm.compute(imL, imR).astype(np.float64) / 16.0
            val_all_m = gt_all_m & (est_disp >= MIN_VALID_DISP)
            val_near_m = gt_near_m & (est_disp >= MIN_VALID_DISP)

            if np.any(val_all_m):
                D_est_a, D_gt_a = fB / est_disp[val_all_m], D_gt[val_all_m]
                dx_a = est_disp[val_all_m] - gt_disp[val_all_m]
                abs_dx_a = np.abs(dx_a)
                d1_a = (abs_dx_a > D1_PX) & ((abs_dx_a / gt_disp[val_all_m]) > D1_REL)
                rf_a = (np.abs(D_est_a - D_gt_a) / D_gt_a) > REL_FAIL_THRESH
                st["val_all"] += int(val_all_m.sum())
                st["d1_all"] += int(d1_a.sum())
                st["rf_all"] += int(rf_a.sum())
                if np.any(~d1_a):
                    st["dx_inl_list"].append(dx_a[~d1_a].astype(np.float32))

            if np.any(val_near_m):
                D_est_n, D_gt_n = fB / est_disp[val_near_m], D_gt[val_near_m]
                rf_n = (np.abs(D_est_n - D_gt_n) / D_gt_n) > REL_FAIL_THRESH
                st["val_near"] += int(val_near_m.sum())
                st["rf_near"] += int(rf_n.sum())
                st["mae_near_sum"] += float(np.sum(np.abs(D_est_n - D_gt_n)))

    print(f"\n=== [{label}] {seq_name} Filter Sweep (N={len(files)} frames) ===")
    print(f"{'Setting':<38} | {'All Val%':>8} {'All>15%':>7} {'All D1%':>7} {'Inl σ_x':>7} | {'5-15 Val%':>9} {'5-15>15%':>8} {'5-15 MAE':>8}")
    print("-" * 105)
    for name, _ in matchers:
        st = stats[name]
        v_a = 100.0 * st["val_all"] / max(st["gt_all"], 1)
        rf_a = 100.0 * st["rf_all"] / max(st["val_all"], 1)
        d1_a = 100.0 * st["d1_all"] / max(st["val_all"], 1)
        sx = float(np.std(np.concatenate(st["dx_inl_list"]))) if st["dx_inl_list"] else np.nan
        v_n = 100.0 * st["val_near"] / max(st["gt_near"], 1)
        rf_n = 100.0 * st["rf_near"] / max(st["val_near"], 1)
        mae_n = st["mae_near_sum"] / max(st["val_near"], 1)
        print(f"{name:<38} | {v_a:8.2f} {rf_a:7.2f} {d1_a:7.2f} {sx:7.3f} | {v_n:9.2f} {rf_n:8.2f} {mae_n:8.3f}")


def main():
    print_vmax_and_required_optics()
    if not os.path.isdir(MS2_ROOT):
        print(f"\n[Skip MS2 filter sweep] Dataset not found at: {MS2_ROOT}")
        return
    for lbl, seq in SEQS:
        eval_filter_sweep(lbl, seq)


if __name__ == "__main__":
    main()
