"""
Automotive Stereo 3D Perception & Latency Compensation Pipeline Diagram (Fig. 2).
- Saves Fig. 2: fig2_pipeline.png (300 DPI)
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def generate_fig2(out_path="fig2_pipeline.png"):
    plt.rcParams["mathtext.fontset"] = "stix"
    fig, ax = plt.subplots(figsize=(7.6, 3.65), dpi=300)
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, bg, ed, ls="-", ts=8.8, bs=7.9):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=bg, edgecolor=ed, linewidth=1.4, linestyle=ls
        ))
        cx = x + w / 2.0
        if lines:
            ax.text(cx, y + h - 0.13, title, ha="center", va="top",
                    fontsize=ts, fontweight="bold", color="#1a202c")
            ax.text(cx, y + (h - 0.24) / 2.0, "\n".join(lines), ha="center", va="center",
                    fontsize=bs, color="#2d3748", linespacing=1.28)
        else:
            ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color="#1a202c")

    def draw_arrow(p1, p2, color="#2d3748", ls="-", style="->", lw=1.3):
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(
            arrowstyle=style, color=color, lw=lw, linestyle=ls,
            shrinkA=1.5, shrinkB=1.5, mutation_scale=10
        ))

    ax.text(3.80, 3.48, "Automotive Stereo 3D Perception & Latency Compensation Pipeline",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#111111")

    for sx, st in [
        (0.78, "1. Sensing"),
        (2.72, "2. Depth & Hazards"),
        (4.78, "3. Tracking & Fusion"),
        (6.72, "4. Prediction & Control"),
    ]:
        ax.text(sx, 3.19, st, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#4a5568")

    # Stage 1
    draw_box(0.12, 1.38, 1.32, 1.62, "Stereo RGB", [
        "Rectified (30 Hz)",
        "Calibration [5]",
        r"$D = fB / x$",
    ], "#e8f6f1", "#1b9e77", ts=8.8, bs=8.0)

    # Stage 2
    draw_box(1.78, 2.06, 1.86, 0.94, "3D Depth (Sec. 3.1)", [
        "SGBM [7] / Zero-Shot [9]",
        "Pinhole Back-Projection",
    ], "#eaf2fa", "#386cb0", ts=8.6, bs=7.9)

    draw_box(1.78, 0.94, 1.86, 0.94, "Small Hazard (Sec. 3.3)", [
        "Lost & Found [12]",
        "YOLOE 2D [13]",
    ], "#eaf2fa", "#386cb0", ts=8.6, bs=7.9)

    # Stage 3
    draw_box(3.96, 1.72, 1.66, 1.28, "3D Kalman & Fusion", [
        r"State $[p_k, v_k]$ [3, 10]",
        "Near: Stereo Tracking",
        "Far / Night: + Radar",
    ], "#f1eff8", "#7570b3", ts=8.6, bs=7.8)

    draw_box(3.96, 0.80, 1.66, 0.72, "77 GHz Radar [1, 4]", [
        r"Radial $\delta v = 0.1$ m/s",
    ], "#fef0e6", "#d95f02", ls="--", ts=8.4, bs=7.8)

    # Stage 4
    draw_box(5.94, 1.96, 1.54, 1.04, "Latency Comp.", [
        r"$\hat{p}_k = p_k + \tau_{\mathrm{total}} v_k$",
        "100 ms → 2.78 m",
    ], "#e8f6f1", "#1b9e77", ts=8.6, bs=7.9)

    draw_box(5.94, 0.94, 1.54, 0.82, "Planning & Control", [
        "AEB / ACC /",
        "Avoidance",
    ], "#f2f4f7", "#4a5568", ts=8.6, bs=7.9)

    # Bottom Zero-Copy IPC Bus
    draw_box(0.12, 0.14, 7.36, 0.44,
             r"Zero-Copy IPC ($\tau_{\mathrm{comm}}$ Reduction): ROS 2 Agnocast [11] (Avg -16%, Worst -25%)",
             [], "#f2f4f7", "#4a5568", ts=8.3)

    # Arrows
    draw_arrow((1.44, 2.45), (1.78, 2.53))
    draw_arrow((1.44, 1.72), (1.78, 1.41))
    draw_arrow((3.64, 2.53), (3.96, 2.53))
    draw_arrow((3.64, 1.41), (3.96, 2.10))
    draw_arrow((4.79, 1.52), (4.79, 1.72), color="#d95f02", ls="--", lw=1.4)
    draw_arrow((5.62, 2.46), (5.94, 2.46))
    draw_arrow((6.71, 1.96), (6.71, 1.76))

    for bx, bt in [(0.78, 1.38), (2.71, 0.94), (4.79, 0.80), (6.71, 0.94)]:
        draw_arrow((bx, 0.58), (bx, bt), color="#718096", ls=":", style="<->", lw=1.1)

    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    generate_fig2()
