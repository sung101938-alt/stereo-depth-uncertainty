"""
Automotive Stereo 3D Perception & Radar Fusion Pipeline Diagram (Fig. 2).
- Synchronized with References [1]-[10]
- Saves Fig. 2: fig2_pipeline.png (300 DPI)
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def generate_fig2(out_path="fig2_pipeline.png"):
    plt.rcParams["mathtext.fontset"] = "stix"
    fig, ax = plt.subplots(figsize=(7.6, 3.25), dpi=300)
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 3.25)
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

    ax.text(3.80, 3.06, "Automotive Stereo 3D Perception & Radar Fusion Pipeline",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#111111")

    for sx, st in [
        (0.78, "1. Sensing"),
        (2.72, "2. Depth & Hazards"),
        (4.78, "3. Tracking & Fusion"),
        (6.72, "4. Prediction & Control"),
    ]:
        ax.text(sx, 2.77, st, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#4a5568")

    draw_box(0.12, 0.72, 1.32, 1.82, "Stereo RGB", [
        "Rectified Pair",
        "Calibration [5]",
        r"$D = fB / x$",
    ], "#e8f6f1", "#1b9e77", ts=8.8, bs=8.0)

    draw_box(1.78, 1.56, 1.86, 0.98, "3D Depth (Sec. 3.1)", [
        "OpenCV SGBM [7]",
        "Outlier Filtering (Table 5)",
        "Pinhole Back-Projection",
    ], "#eaf2fa", "#386cb0", ts=8.6, bs=7.7)

    draw_box(1.78, 0.44, 1.86, 0.88, "Small Hazard (Sec. 3.3)", [
        "Ground Plane Geometry",
        "Lost & Found [10]",
    ], "#eaf2fa", "#386cb0", ts=8.6, bs=7.8)

    draw_box(3.96, 1.32, 1.66, 1.22, "3D Kalman & Fusion", [
        r"State $[p_k, v_k]$ [3, 9]",
        "Near: Stereo + SRR",
        "Far / Night: + LRR",
    ], "#f1eff8", "#7570b3", ts=8.6, bs=7.8)

    draw_box(3.96, 0.36, 1.66, 0.72, "77 GHz Radar [1, 4]", [
        r"Radial $\delta v = 0.1$ m/s",
    ], "#fef0e6", "#d95f02", ls="--", ts=8.4, bs=7.8)

    draw_box(5.94, 1.50, 1.54, 1.04, "Latency Comp.", [
        r"$\hat{p}_k = p_k + \tau_{\mathrm{total}} v_k$",
        "100 ms → 2.78 m",
    ], "#e8f6f1", "#1b9e77", ts=8.6, bs=7.9)

    draw_box(5.94, 0.44, 1.54, 0.82, "Planning & Control", [
        "AEB / ACC /",
        "Avoidance",
    ], "#f2f4f7", "#4a5568", ts=8.6, bs=7.9)

    draw_arrow((1.44, 2.02), (1.78, 2.05))
    draw_arrow((1.44, 1.15), (1.78, 0.88))
    draw_arrow((3.64, 2.05), (3.96, 2.05))
    draw_arrow((3.64, 0.88), (3.96, 1.65))
    draw_arrow((4.79, 1.08), (4.79, 1.32), color="#d95f02", ls="--", lw=1.4)
    draw_arrow((5.62, 2.00), (5.94, 2.00))
    draw_arrow((6.71, 1.50), (6.71, 1.26))

    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    generate_fig2()
