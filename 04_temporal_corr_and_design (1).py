"""
Temporal Correlation Analysis on Consecutive MS2 Frames & Design Guideline Calculations.
- Reads rgb/img_left_timestamp.txt to verify actual MS2 frame interval (~9.9 Hz mean, 133.3 ms median)
- Computes 100-frame consecutive inlier disparity median time series (10-20 m, 20-30 m):
    * Time mean (fixed bias)
    * Demeaned frame-level std (common component across pixels)
    * Lag 1..10 autocorrelation rho(k)
    * 2-frame diff factor sqrt(2*(1 - rho1))
    * Time-aligned AR(1) Monte Carlo crossover D_c (Table 4):
        1) Single-pixel conservative worst-case (sigma_x = 1.264 / 1.379 px)
        2) Object-average common component (sigma_common = 0.424 / 0.210 px)
        Both at 30 Hz (time-scaled rho1^(1/3)) and actual 9.9 Hz (N=10)
- Computes speed-dependent stopping distances & Eq. (2) depth errors (Table 6)
- Computes range-accuracy crossover D_{c,R} and Eq. (6) parameter sensitivities (Sec. 4.1-4.3)
"""

import os
import glob
import cv2
import numpy as np

MS2_ROOT = "./MS2dataset"
SEQS = [
    ("Day",   "_2021-08-13-16-08-46", 1.264),
    ("Night", "_2021-08-13-21-58-13", 1.379),
]
START_IDX = 500
N_CONT = 100
DIST_BINS = [(10.0, 20.0), (20.0, 30.0)]
MIN_VALID_DISP = 1.0
D1_PX, D1_REL = 3.0, 0.05


def load_ms2_calib(sync_dir):
    c = np.load(os.path.join(sync_dir, "calib.npy"), allow_pickle=True).item()
    f = float(np.array(c["K_rgbL"], dtype=np.float64)[0, 0])
    B_raw = float(np.linalg.norm(np.array(c["T_rgbR"], dtype=np.float64).ravel()))
    return f, (B_raw / 1000.0 if B_raw > 10.0 else B_raw)


def parse_timestamps_sec(ts_path):
    vals = []
    with open(ts_path, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                vals.append(float(parts[-1]))
            except ValueError:
                continue
    arr = np.array(vals, dtype=np.float64)
    if len(arr) >= 2:
        med = np.median(np.diff(arr))
        if med > 1e6:
            arr *= 1e-9
        elif med > 1e3:
            arr *= 1e-6
        elif med > 10.0:
            arr *= 1e-3
    return arr


def create_sgbm():
    bs = 5
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=128, blockSize=bs,
        P1=8 * bs**2, P2=32 * bs**2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def autocorr_lags(series, max_lag=10):
    x = np.asarray(series, dtype=np.float64)
    x = x - np.mean(x)
    denom = np.sum(x ** 2)
    return np.zeros(max_lag) if denom <= 1e-12 else np.array([np.sum(x[:-k] * x[k:]) / denom for k in range(1, max_lag + 1)])


def ar1_mc_crossover(fB, sigma_x, rho_step, fps, T_win=1.0, n_trials=50000, seed=42):
    """AR(1) Monte Carlo linear-fit slope std ratio & crossover distance D_c."""
    N = max(3, int(round(fps * T_win)))
    dt = 1.0 / fps
    t = np.arange(N, dtype=np.float64) * dt
    t_c = t - t.mean()
    denom = np.sum(t_c ** 2)
    fit_factor = np.sqrt(denom)

    rng = np.random.default_rng(seed)
    eps = np.empty((n_trials, N), dtype=np.float64)
    eps[:, 0] = rng.normal(0.0, 1.0, size=n_trials)
    innov = np.sqrt(max(1.0 - rho_step ** 2, 0.0))
    for k in range(1, N):
        eps[:, k] = rho_step * eps[:, k - 1] + innov * rng.normal(0.0, 1.0, size=n_trials)

    slopes = ((eps - eps.mean(axis=1, keepdims=True)) @ t_c) / denom
    ratio_slope = slopes.std(ddof=1) / (1.0 / fit_factor)
    dc_iid = np.sqrt(0.1 * fB * fit_factor / sigma_x)
    dc_ar1 = dc_iid / np.sqrt(ratio_slope)
    return N, ratio_slope, dc_iid, dc_ar1


def print_design_guidelines(fB_ms2=228.73, sx_ms2=1.264):
    print("\n=== Stopping Distance & Depth Uncertainty (Table 6: tau=0.1 s, a=7 m/s^2) ===")
    tau, a = 0.1, 7.0
    for v_kmh in [30, 60, 100]:
        v = v_kmh / 3.6
        d_stop = v * tau + v**2 / (2.0 * a)
        sig_ideal = (d_stop**2) / 300.0 * 0.25
        sig_sgbm = (d_stop**2) / fB_ms2 * sx_ms2
        print(f"  {v_kmh:3d} km/h | d_stop={d_stop:5.2f} m | Ideal σ_D={sig_ideal:4.2f} m ({100*sig_ideal/d_stop:4.1f}%) "
              f"| MS2 SGBM σ_D={sig_sgbm:5.2f} m ({100*sig_sgbm/d_stop:4.1f}%)")

    print("\n=== Range-Accuracy Crossover D_{c,R} = sqrt(delta_R * fB / sigma_x) ===")
    for name, dR in [("LRR/MRR (0.1 m)", 0.1), ("SRR (0.02 m)", 0.02)]:
        print(f"  {name:15s}: Ideal={np.sqrt(dR*300/0.25):.2f} m | MS2 Day Inl={np.sqrt(dR*fB_ms2/sx_ms2):.2f} m")

    print("\n=== Eq. (6) Parameter Sensitivity of D_c (2x improvement, base: 30 Hz, T=1.0 s) ===")
    def _dc_eq6(fB_v, sx_v, fps_v, T_v, M_v=1):
        N_v = int(round(fps_v * T_v))
        ff_v = (1.0 / fps_v) * np.sqrt(N_v * (N_v**2 - 1) / 12.0)
        return np.sqrt(0.1 * fB_v * ff_v / (sx_v / np.sqrt(M_v)))

    dc_base = _dc_eq6(300.0, 0.25, 30.0, 1.0, 1)
    sens_cases = [
        ("Optics product fB (2x)",          _dc_eq6(600.0, 0.25,  30.0, 1.0, 1), 2.0**0.5),
        ("Disparity noise sigma_x (0.5x)",  _dc_eq6(300.0, 0.125, 30.0, 1.0, 1), 2.0**0.5),
        ("Frame rate (60 Hz, T=1 s fixed)", _dc_eq6(300.0, 0.25,  60.0, 1.0, 1), 2.0**0.25),
        ("Independent pixels M (2x)",       _dc_eq6(300.0, 0.25,  30.0, 1.0, 2), 2.0**0.25),
        ("Window length T (2.0 s, 30 Hz)",  _dc_eq6(300.0, 0.25,  30.0, 2.0, 1), 2.0**0.75),
    ]
    for label, dc_val, asymp in sens_cases:
        print(f"  {label:33s}: {dc_val/dc_base:.2f}x (exact {dc_val/dc_base:.4f}x, asymp {asymp:.4f}x)")


def main():
    print_design_guidelines()
    if not os.path.isdir(MS2_ROOT):
        print(f"\n[Skip MS2 temporal eval] Dataset not found at: {MS2_ROOT}")
        return

    sgbm = create_sgbm()
    for label, seq_name, sx_ref in SEQS:
        sync_dir = os.path.join(MS2_ROOT, "sync_data", seq_name)
        depth_dir = os.path.join(MS2_ROOT, "proj_depth", seq_name, "rgb", "depth_filtered")
        left_dir = os.path.join(sync_dir, "rgb", "img_left")
        right_dir = os.path.join(sync_dir, "rgb", "img_right")
        ts_path = os.path.join(sync_dir, "rgb", "img_left_timestamp.txt")

        f, B = load_ms2_calib(sync_dir)
        fB = f * B
        ts = parse_timestamps_sec(ts_path)
        dts = np.diff(ts)
        dts = dts[(dts > 0) & (dts < 1.0)]
        mean_fps = 1.0 / float(np.mean(dts))
        med_dt = float(np.median(dts))

        depth_files = sorted(glob.glob(os.path.join(depth_dir, "*.png")))
        sub_files = depth_files[START_IDX:START_IDX + N_CONT]
        series_map = {b: [] for b in DIST_BINS}

        for dpath in sub_files:
            fn = os.path.basename(dpath)
            imL = cv2.imread(os.path.join(left_dir, fn), cv2.IMREAD_GRAYSCALE)
            imR = cv2.imread(os.path.join(right_dir, fn), cv2.IMREAD_GRAYSCALE)
            raw_d = cv2.imread(dpath, cv2.IMREAD_UNCHANGED)
            if imL is None or imR is None or raw_d is None:
                continue
            D_gt = raw_d.astype(np.float64) / 256.0
            est_disp = sgbm.compute(imL, imR).astype(np.float64) / 16.0
            for d_lo, d_hi in DIST_BINS:
                m = (D_gt >= d_lo) & (D_gt < d_hi) & (est_disp >= MIN_VALID_DISP)
                if not np.any(m):
                    continue
                gt_disp = fB / D_gt[m]
                dx = est_disp[m] - gt_disp
                abs_dx = np.abs(dx)
                inl = ~((abs_dx > D1_PX) & ((abs_dx / gt_disp) > D1_REL))
                if np.any(inl):
                    series_map[(d_lo, d_hi)].append(float(np.median(dx[inl])))

        print(f"\n=== Temporal Correlation [{label}] {seq_name} (mean FPS={mean_fps:.2f} Hz, med dt={med_dt*1000:.1f} ms) ===")
        for b in DIST_BINS:
            s = np.array(series_map[b], dtype=np.float64)
            fstd = float(np.std(s, ddof=1))
            rhos = autocorr_lags(s, 10)
            rho1 = float(rhos[0])
            print(f"  [{b[0]:.0f}-{b[1]:.0f} m] mean={np.mean(s):+.4f} px | frame_std={fstd:.4f} px | "
                  f"rho1={rho1:+.3f}, rho5={rhos[4]:+.3f}, rho10={rhos[9]:+.3f} | diff_factor={np.sqrt(2*(1-rho1)):.3f}")
            if b == (10.0, 20.0):
                rho_30hz = rho1 ** (mean_fps / 30.0)
                for mode_lbl, sx_use in [("Single-pixel worst-case", sx_ref), ("Object-avg common std", fstd)]:
                    for tag, fps_v, rho_use in [
                        ("30 Hz (time-scaled rho)", 30.0, rho_30hz),
                        (f"{mean_fps:.1f} Hz (actual mean)", mean_fps, rho1),
                    ]:
                        N_w, r_s, dc_i, dc_a = ar1_mc_crossover(fB, sx_use, rho_use, fps_v)
                        print(f"    [{mode_lbl:23s}] {tag:24s} (N={N_w:2d}, rho={rho_use:.3f}): "
                              f"ratio={r_s:.3f} | D_c: iid={dc_i:.2f} -> AR(1)={dc_a:.2f} m")


if __name__ == "__main__":
    main()
