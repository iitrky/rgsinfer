"""Result figures (Figs. 4-7) drawn from results/summary.json with plain matplotlib.
Call make_all(summary, outdir) after setting any rcParams style you want; returns {filename: figure}."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TB = {"fmnist": "Fashion-MNIST-C", "digits": "Digits-C", "har": "SynHAR-C"}
OURS = "RG-SInfer (ours, G=3)"
COL = {OURS: "#1d4ed8", "w/o stratification (G=1)": "#d97706", "Global LTT 3-way (MSP)": "#7c3aed",
       "SGR cloud-selective": "#0f766e", "MSP cascade (0.9)": "#b91c1c", "Cloud only": "#525252",
       "LTT 2-way cascade (CALM-style)": "#a3a3a3", "Learned router (0.5)": "#db2777", "APS conformal cascade": "#a8a29e"}
LAB = {OURS: "RG-SInfer, stratified (G = 3)", "w/o stratification (G=1)": "Reliability router, global (G = 1)",
       "Global LTT 3-way (MSP)": "Global LTT 3-way, softmax", "SGR cloud-selective": "SGR, cloud-selective",
       "MSP cascade (0.9)": "Softmax cascade (no certificate)", "Cloud only": "Cloud only",
       "LTT 2-way cascade (CALM-style)": "LTT 2-way cascade (CALM-style)",
       "Learned router (0.5)": "Learned router (no certificate)", "APS conformal cascade": "APS conformal cascade"}
SC = ["M0", "S_severe", "S_unseen"]
SCL = ["In-\ndistribution", "Severity\nshift", "Unseen\ncorruptions"]


def fig_violation(S):
    tbs = S["testbeds"]; delta = S["delta"]
    meths = ["MSP cascade (0.9)", "LTT 2-way cascade (CALM-style)", "SGR cloud-selective",
             "Global LTT 3-way (MSP)", "w/o stratification (G=1)", OURS]
    fig, axs = plt.subplots(1, len(tbs), figsize=(7.2, 2.7), sharey=True)
    w = 0.13
    for ax, tb in zip(axs, tbs):
        for j, m in enumerate(meths):
            v = [100 * S[tb]["MAIN"][sc][m]["viol"] for sc in SC]
            x = np.arange(3) + (j - (len(meths) - 1) / 2) * w
            ax.bar(x, v, w, color=COL[m], label=LAB[m], zorder=2)
            for xi, vi in zip(x, v):            # visible stub for zero-valued bars
                if vi < 0.5:
                    ax.plot([xi - w / 2.6, xi + w / 2.6], [0.6, 0.6], color=COL[m], lw=1.6, zorder=3)
        ax.axhline(100 * delta, color="black", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(SCL)
        ax.set_title(TB[tb]); ax.set_ylim(0, 104)
    axs[0].set_ylabel("Trials with risk > α (%)")
    h, l = axs[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="black", ls="--", lw=0.8)); l.append(f"Allowed frequency δ = {100 * delta:.0f}%")
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.tight_layout()
    return fig


def fig_risk_coverage(S):
    tbs = S["testbeds"]; alphas = ["0.02", "0.05", "0.1", "0.15", "0.2"]
    meths = [OURS, "w/o stratification (G=1)", "Global LTT 3-way (MSP)", "SGR cloud-selective"]
    fig, axs = plt.subplots(2, len(tbs), figsize=(7.2, 4.6))
    for col, tb in enumerate(tbs):
        for row, key in enumerate(["sweep", "sweep_sev"]):
            ax = axs[row, col]
            for a in [0.02, 0.05, 0.10, 0.15, 0.20]:
                ax.axhline(100 * a, color="#e5e5e5", lw=0.7, zorder=0)
            for m in meths:
                d = S[key][tb][m]
                cov = [100 * d[a]["coverage"] for a in alphas]; rk = [100 * d[a]["risk"] for a in alphas]
                ax.plot(cov, rk, "o-", color=COL[m], label=LAB[m], ms=3, lw=1.3 if m == OURS else 1.0,
                        zorder=3 if m == OURS else 2)
            ax.set_xlim(-3, 103); ax.margins(y=0.06)
            ax.set_title(f"{TB[tb]}, {'in-distribution' if row == 0 else 'severity shift'}")
            if row == 1:
                ax.set_xlabel("Coverage (%)")
            if col == 0:
                ax.set_ylabel("Test selective risk (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.09), frameon=False)
    fig.tight_layout()
    return fig


def fig_latency_coverage(S):
    tbs = S["testbeds"]; delta = S["delta"]
    meths = ["Cloud only", "MSP cascade (0.9)", "Learned router (0.5)", "LTT 2-way cascade (CALM-style)",
             "SGR cloud-selective", "APS conformal cascade", "Global LTT 3-way (MSP)", "w/o stratification (G=1)", OURS]
    fig, axs = plt.subplots(1, len(tbs), figsize=(7.2, 2.8), sharey=True)
    for ax, tb in zip(axs, tbs):
        d = S[tb]["MAIN"]["M0"]
        for m in meths:
            ok = d[m]["viol"] <= delta + 1e-9
            ax.scatter(d[m]["lat"], 100 * d[m]["cov"], s=30, zorder=3,
                       facecolor=COL[m] if ok else "none", edgecolor=COL[m], linewidth=1.3,
                       marker="o" if ok else "X", label=LAB[m])
        ax.set_xlabel("Mean latency (ms)"); ax.set_title(TB[tb]); ax.margins(0.08)
    axs[0].set_ylabel("Coverage (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2), frameon=False)
    fig.tight_layout()
    return fig


def fig_rtt(S):
    tbs = S["testbeds"]; xs = [10, 20, 40, 80, 160]
    meths = ["Cloud only", "MSP cascade (0.9)", "Global LTT 3-way (MSP)", OURS]
    fig, axs = plt.subplots(1, len(tbs), figsize=(7.2, 2.5), sharey=True)
    for ax, tb in zip(axs, tbs):
        for m in meths:
            ys = [S["rtt"][tb][m][str(x)] for x in xs]
            ax.plot(xs, ys, "o-", color=COL[m], label=LAB[m], ms=3, lw=1.3 if m == OURS else 1.0)
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
        ax.minorticks_off(); ax.set_xlabel("Median round-trip time (ms)"); ax.set_title(TB[tb]); ax.margins(0.06)
    axs[0].set_ylabel("Mean latency (ms)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.tight_layout()
    return fig


def make_all(S):
    return {"fig4_latency_coverage.png": fig_latency_coverage(S), "fig5_risk_coverage.png": fig_risk_coverage(S),
            "fig6_violation.png": fig_violation(S), "fig7_rtt.png": fig_rtt(S)}


if __name__ == "__main__":
    S = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/summary.json"))
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    for name, fig in make_all(S).items():
        fig.savefig(os.path.join(out, name)); plt.close(fig)
