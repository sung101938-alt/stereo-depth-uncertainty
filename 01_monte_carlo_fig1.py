"""
Monte Carlo Verification of Stereo Depth Uncertainty Propagation & Fig. 1 Generator.
- Reproduces Table 2 (10^6 single-frame depth trials, 2x10^5 30-frame velocity trials)
- Reproduces Table 4 (Radar velocity crossover distances D_c)
- Saves Fig. 1: fig1_uncertainty.png (300 DPI)
"""

import numpy as np
import matplotlib.pyplot as plt


def run_monte_carlo():
    f, B_ref, sigma_x = 1000.0, 0.30, 0.25
    dt, N_fit = 1.0 / 30.0, 30
    fit_factor = dt * np.sqrt(N_fit * (N_fit**2 - 1) / 12.0)
    t_win = np.arange(N_fit) * dt
    t_c = t_win - t_win.mean()
    denom_fit = np.sum(t_c ** 2)

    rng = np.random.default_rng(42)

    print("=== Monte Carlo Verification (fB=300 px*m, sigma_x=0.25 px, 30 Hz) ===")
    for D_true in [10.0, 100.0]:
        x_true = f * B_ref / D_true
        bias_th = D_true * (sigma_x / x_true) ** 2
        std_th = (D_true ** 2) / (f * B_ref) * sigma_x
        v_diff_th = np.sqrt(2.0) * std_th / dt
        v_fit_th = std_th / fit_factor
        d_lo = f * B_ref / (x_true + sigma_x)
        d_hi = f * B_ref / (x_true - sigma_x)

        # 1,000,000 single-frame samples for depth bias & std
        n_depth = 1_000_000
        eps_d = rng.normal(0.0, sigma_x, size=n_depth)
        D_d = f * B_ref / np.clip(x_true + eps_d, 1e-3, None)
        bias_mc = D_d.mean() - D_true
        std_mc = D_d.std(ddof=1)
        bias_se = std_mc / np.sqrt(n_depth)
        std_se = std_mc / np.sqrt(2 * n_depth)

        # 200,000 30-frame windows for velocity std
        n_vel, batch = 200_000, 50_000
        v_diff_sum = v_diff_sq = 0.0
        v_fit_sum = v_fit_sq = 0.0
        for _ in range(n_vel // batch):
            eps_w = rng.normal(0.0, sigma_x, size=(batch, N_fit))
            D_w = f * B_ref / np.clip(x_true + eps_w, 1e-3, None)
            vd = (D_w[:, 1] - D_w[:, 0]) / dt
            vf = ((D_w - D_w.mean(axis=1, keepdims=True)) @ t_c) / denom_fit
            v_diff_sum += vd.sum()
            v_diff_sq += (vd ** 2).sum()
            v_fit_sum += vf.sum()
            v_fit_sq += (vf ** 2).sum()

        v_diff_mc = np.sqrt((v_diff_sq - (v_diff_sum ** 2) / n_vel) / (n_vel - 1))
        v_fit_mc = np.sqrt((v_fit_sq - (v_fit_sum ** 2) / n_vel) / (n_vel - 1))
        v_fit_se = v_fit_mc / np.sqrt(2 * n_vel)

        print(f"\n[D = {D_true:.0f} m, x = {x_true:.1f} px]")
        print(f"  Depth Bias  : Theory = +{bias_th:.4f} m | MC = +{bias_mc:.4f} ± {bias_se:.4f} m ({100*(bias_mc/bias_th - 1):+.2f}%)")
        print(f"  Depth Std   : Theory =  {std_th:.4f} m | MC =  {std_mc:.4f} ± {std_se:.4f} m ({100*(std_mc/std_th - 1):+.2f}%)")
        print(f"  Exact ±1σ_x : [{d_lo:.2f}, {d_hi:.2f}] m")
        print(f"  v_diff Std  : Theory =  {v_diff_th:.3f} m/s | MC =  {v_diff_mc:.3f} m/s ({100*(v_diff_mc/v_diff_th - 1):+.2f}%)")
        print(f"  v_fit  Std  : Theory =  {v_fit_th:.4f} m/s | MC =  {v_fit_mc:.4f} ± {v_fit_se:.4f} m/s ({100*(v_fit_mc/v_fit_th - 1):+.2f}%)")

    # Crossover Distance Table (Table 4)
    fB_ms2 = 764.5139 * 0.2991842
    fit_factor_05 = dt * np.sqrt(15 * (15**2 - 1) / 12.0)

    print("\n=== Radar Crossover Distances D_c (delta_v = 0.1 m/s) ===")
    cases = [
        ("Ideal subpixel (fB=300, σ_x=0.25 px, 1.0 s)", 300.0, 0.250, fit_factor),
        ("Same optics + Day SGBM inlier (fB=300, 1.264 px)", 300.0, 1.264, fit_factor),
        ("MS2 Day SGBM inlier (fB=228.7, 1.264 px, 1.0 s)", fB_ms2, 1.264, fit_factor),
        ("MS2 Night SGBM inlier (fB=228.7, 1.379 px, 1.0 s)", fB_ms2, 1.379, fit_factor),
        ("MS2 Day SGBM inlier (fB=228.7, 1.264 px, 0.5 s)", fB_ms2, 1.264, fit_factor_05),
        ("MS2 Day all-valid MAD (fB=228.7, 1.576 px, 1.0 s)", fB_ms2, 1.576, fit_factor),
        ("MS2 Night all-valid MAD (fB=228.7, 2.147 px, 1.0 s)", fB_ms2, 2.147, fit_factor),
    ]
    for label, fB_val, sx_val, ff in cases:
        dc = np.sqrt(0.1 * fB_val * ff / sx_val)
        print(f"  {label:<52s}: {dc:.2f} m")


def generate_fig1(out_path="fig1_uncertainty.png"):
    plt.rcParams["mathtext.fontset"] = "stix"
    f = 1000.0
    dt, N_fit = 1.0 / 30.0, 30
    fit_factor = dt * np.sqrt(N_fit * (N_fit**2 - 1) / 12.0)
    D_grid = np.linspace(4.0, 100.0, 250)
    fB_ms2 = 764.5139 * 0.2991842
    sigma_x_sgbm = 1.264

    Dc_ideal = np.sqrt(0.1 * 300.0 * fit_factor / 0.25)
    Dc_sgbm_ms2 = np.sqrt(0.1 * fB_ms2 * fit_factor / sigma_x_sgbm)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    ax1 = axes[0]
    for B_v, ls, col in [(0.12, "--", "#d95f02"), (0.30, "-", "#1b9e77"), (0.50, "-.", "#7570b3")]:
        ax1.plot(D_grid, (D_grid**2) / (f * B_v) * 0.25, linestyle=ls, color=col, linewidth=2.0,
                 label=f"Linear approx. (B = {B_v:.2f} m)")
    x_g = f * 0.30 / D_grid
    ax1.fill_between(
        D_grid,
        D_grid - f * 0.30 / (x_g + 0.25),
        f * 0.30 / (x_g - 0.25) - D_grid,
        color="#1b9e77", alpha=0.18, label=r"Exact $\pm 1\sigma_x$ asymmetry (B = 0.30 m)"
    )
    ax1.set_title(r"(a) Stereo Depth Uncertainty ($\sigma_x = 0.25$ px)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("True Distance D [m]", fontsize=10)
    ax1.set_ylabel("Depth Error / Std. Dev. [m]", fontsize=10)
    ax1.set_ylim(0, 22)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.3, loc="upper left")

    ax2 = axes[1]
    ax2.semilogy(D_grid, np.sqrt(2.0) * ((D_grid**2) / 300.0 * 0.25) / dt, "--", color="#e7298a", lw=1.8,
                 label=r"2-frame diff. (ideal $\sigma_x$=0.25 px)")
    ax2.semilogy(D_grid, ((D_grid**2) / 300.0 * 0.25) / fit_factor, "-", color="#1f78b4", lw=2.1,
                 label=r"1-s fit (ideal $fB$=300, $\sigma_x$=0.25 px)")
    ax2.semilogy(D_grid, ((D_grid**2) / 300.0 * sigma_x_sgbm) / fit_factor, ":", color="#7570b3", lw=1.9,
                 label=r"1-s fit ($fB$=300, SGBM $\sigma_x$=1.26 px)")
    ax2.semilogy(D_grid, ((D_grid**2) / fB_ms2 * sigma_x_sgbm) / fit_factor, "-", color="#d95f02", lw=2.1,
                 label=r"1-s fit (MS2 $fB$=228.7, $\sigma_x$=1.26 px)")
    ax2.axhline(0.1, color="#33a02c", ls="-.", lw=2.0, label="77 GHz Radar Radial Doppler (0.1 m/s)")

    ax2.axvline(Dc_ideal, color="#1f78b4", ls=":", lw=1.2)
    ax2.axvline(Dc_sgbm_ms2, color="#d95f02", ls=":", lw=1.2)
    ax2.annotate(f"Ideal: {Dc_ideal:.1f} m", xy=(Dc_ideal, 0.1), xytext=(24, 0.030),
                 arrowprops=dict(arrowstyle="->", color="#1f78b4", lw=1.1),
                 fontsize=8.5, color="#1f78b4", fontweight="bold")
    ax2.annotate(f"MS2 SGBM: {Dc_sgbm_ms2:.1f} m", xy=(Dc_sgbm_ms2, 0.1), xytext=(24, 0.013),
                 arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.1),
                 fontsize=8.5, color="#d95f02", fontweight="bold")

    ax2.set_title(r"(b) Velocity Noise & Crossover Shift ($D_c \propto \sqrt{fB/\sigma_x}$)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("True Distance D [m]", fontsize=10)
    ax2.set_ylabel("Velocity Std. Dev. [m/s] (log scale)", fontsize=10)
    ax2.set_ylim(8e-3, 1e3)
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    ax2.legend(fontsize=7.6, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    run_monte_carlo()
    generate_fig1()
