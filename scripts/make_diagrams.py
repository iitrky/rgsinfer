"""System-model diagrams (Figs. 1-3) drawn with matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
INK, EDGE, CLOUD, ABS, GREY = "#1f2937", "#2563eb", "#7c3aed", "#b45309", "#6b7280"


def box(ax, x, y, w, h, text, color, fill="#ffffff", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, color=INK, text=None, off=(0, 0.12), ls="-", fs=7.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.2, ls=ls))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="center",
                fontsize=fs, color=color)


# ---------------- Fig. 1: architecture ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.2, 0.3), 7.0, 5.4, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#eff6ff", ec=EDGE, lw=1, ls="--"))
ax.text(0.4, 5.45, "Edge device", color=EDGE, fontweight="bold")
ax.add_patch(FancyBboxPatch((8.6, 2.2), 3.2, 3.5, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#f5f3ff", ec=CLOUD, lw=1, ls="--"))
ax.text(8.8, 5.45, "Cloud server", color=CLOUD, fontweight="bold")
box(ax, 0.5, 2.6, 1.3, 1.0, "Sensor /\ncamera x", GREY)
box(ax, 2.2, 3.9, 1.9, 1.0, "Edge model f_e\n(small)", EDGE)
box(ax, 2.2, 1.4, 1.9, 1.6, "Cue extractor\nQ(x), U(x), D(x)", EDGE)
box(ax, 4.5, 1.4, 2.4, 1.6, "Dual-head\nreliability\nR_e(x), R_c(x)", EDGE)
box(ax, 4.5, 3.9, 2.4, 1.0, "Router  s(x) → θ_s\n(certified, Alg. 1)", INK, bold=False)
box(ax, 9.0, 3.4, 2.4, 1.2, "Cloud model f_c\n(large ensemble)", CLOUD)
box(ax, 8.6, 0.3, 3.2, 1.4, "Safe default\n(human / hold action)", ABS, fill="#fffbeb")
arrow(ax, (1.8, 3.1), (2.2, 4.3)); arrow(ax, (1.8, 3.1), (2.2, 2.2))
arrow(ax, (3.15, 3.9), (3.15, 3.0), text="p_e, φ(x)", off=(0.55, 0))
arrow(ax, (4.1, 2.2), (4.5, 2.2)); arrow(ax, (5.7, 3.0), (5.7, 3.9))
arrow(ax, (4.1, 4.4), (4.5, 4.4))
arrow(ax, (6.9, 4.6), (9.0, 4.2), CLOUD, "uplink (C / A1)", off=(0, 0.25))
arrow(ax, (9.0, 3.7), (6.9, 4.1), CLOUD, "p_c", off=(0, -0.25))
arrow(ax, (6.9, 4.0), (8.6, 1.2), ABS, "A0 / A1", off=(0.35, 0.1))
ax.text(5.7, 5.25, "E: answer on device", ha="center", fontsize=7.5, color=EDGE)
fig.tight_layout(); fig.savefig("figures/fig1_architecture.png", dpi=220); plt.close(fig)

# ---------------- Fig. 2: decision view ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 13); ax.set_ylim(0, 5.6); ax.axis("off")
W = 2.2
box(ax, 0.1, 2.2, 1.9, 1.1, "input x\nstratum g = s(x)", INK, fs=7.8)
box(ax, 2.6, 2.2, W, 1.1, "R_e(x) ≥ λ_e(g) ?", EDGE, fs=7.8)
box(ax, 5.4, 2.2, W, 1.1, "R_c(x) ≥ λ_c(g) ?\n(before uplink)", CLOUD, fs=7.8)
box(ax, 8.2, 2.2, W, 1.1, "m_c(x) ≥ λ_p(g) ?\n(after uplink)", CLOUD, fs=7.8)
box(ax, 2.6, 4.2, W, 0.9, "E: emit ŷ_e", EDGE, fill="#eff6ff", fs=7.8)
box(ax, 11.0, 2.2, 1.9, 1.1, "C: emit ŷ_c", CLOUD, fill="#f5f3ff", fs=7.8)
box(ax, 5.4, 0.2, W, 0.9, "A0: abstain\n(no uplink)", ABS, fill="#fffbeb", fs=7.8)
box(ax, 8.2, 0.2, W, 0.9, "A1: abstain\n(after uplink)", ABS, fill="#fffbeb", fs=7.8)
arrow(ax, (2.0, 2.75), (2.6, 2.75))
arrow(ax, (3.7, 3.3), (3.7, 4.2), EDGE, "yes", off=(0.3, 0))
arrow(ax, (4.8, 2.75), (5.4, 2.75), INK, "no", off=(0, 0.18))
arrow(ax, (7.6, 2.75), (8.2, 2.75), INK, "yes", off=(0, 0.18))
arrow(ax, (10.4, 2.75), (11.0, 2.75), INK, "yes", off=(0, 0.18))
arrow(ax, (6.5, 2.2), (6.5, 1.1), ABS, "no", off=(0.3, 0))
arrow(ax, (9.3, 2.2), (9.3, 1.1), ABS, "no", off=(0.3, 0))
ax.text(5.4, 4.75, "θ_g = (λ_e(g), λ_c(g), λ_p(g)) certified per stratum (Alg. 1):", fontsize=7.8, color=INK)
ax.text(5.4, 4.3, "Pr[ r(θ_g ; P_g) ≤ α ] ≥ 1 − δ/G", fontsize=7.8, color=INK)
fig.tight_layout(); fig.savefig("figures/fig2_decision.png", dpi=220); plt.close(fig)

# ---------------- Fig. 3: timing / energy view ----------------
fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 4); ax.axis("off")
rows = [("E", [(0, 6, EDGE, "t_e"), (6, 0.4, GREY, "")]),
        ("A0", [(0, 6, EDGE, "t_e"), (6, 0.4, GREY, "")]),
        ("C / A1", [(0, 6, EDGE, "t_e"), (6, 0.4, GREY, ""), (6.4, 4.0, "#0891b2", "8b/B"),
                    (10.4, 40, "#94a3b8", "t_rtt (log-normal, median 40 ms)"), (50.4, 15, CLOUD, "t_c")])]
for i, (lab, segs) in enumerate(rows):
    y = 3.0 - i * 1.1
    ax.text(-1, y + 0.3, lab, ha="right", va="center", fontsize=8.5, fontweight="bold")
    for x0, w, c, t in segs:
        ax.add_patch(plt.Rectangle((x0, y), w, 0.6, fc=c, ec="white", alpha=0.85))
        if t:
            ax.text(x0 + w / 2, y + 0.3, t, ha="center", va="center", fontsize=7.2, color="white")
ax.text(6.4, 3.75, "t_r (cues + heads)", fontsize=7, color=GREY)
ax.plot([0, 70], [0.35, 0.35], color=INK, lw=0.8)
for t in range(0, 71, 10):
    ax.plot([t, t], [0.3, 0.4], color=INK, lw=0.8); ax.text(t, 0.05, f"{t}", ha="center", fontsize=7)
ax.text(72, 0.25, "ms (median link)", fontsize=7)
ax.text(75, 1.95, "device energy:\nP_e t_e  +  P_tx·8b/B\n+  P_w (t_rtt + t_c)", fontsize=7.5, va="center")
fig.tight_layout(); fig.savefig("figures/fig3_timing.png", dpi=220); plt.close(fig)
print("ok")
