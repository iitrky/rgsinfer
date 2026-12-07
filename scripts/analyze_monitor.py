"""Summaries and figure for the streaming shift-monitor experiment.
Usage: python scripts/analyze_monitor.py raw_monitor.pkl out_dir"""
import sys, os, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2] if len(sys.argv) > 2 else "."
N1 = 1000
TBS = ["fmnist", "digits", "har"]; TBN = {"fmnist": "Fashion-MNIST-C", "digits": "Digits-C", "har": "SynHAR-C"}
SC = ["M0", "S_severe", "S_clean", "S_unseen"]
SCN = {"M0": "No shift", "S_severe": "Severity shift", "S_clean": "Clean-only shift", "S_unseen": "Unseen corruptions"}
S = {}
for tb in TBS:
    for sc in SC:
        rr = [r for r in rows if r["testbed"] == tb and r["scen"] == sc]
        d = dict(n=len(rr))
        for mon in ["mondrian", "pooled"]:
            at = np.array([r[mon]["alarm_t"] if r[mon]["alarm_t"] is not None else -1 for r in rr])
            d[mon + "_alarm"] = float((at > 0).mean())
            d[mon + "_false_pre"] = float(((at > 0) & (at <= N1)).mean())
            dl = at[at > N1] - N1
            d[mon + "_delay_med"] = float(np.median(dl)) if len(dl) else None
            d[mon + "_delay_q"] = [float(np.percentile(dl, 25)), float(np.percentile(dl, 75))] if len(dl) else None
            d[mon + "_post_err1k"] = float(np.mean([r[mon]["post"]["err_per_1k"] for r in rr]))
            d[mon + "_post_cov"] = float(np.mean([r[mon]["post"]["cov"] for r in rr]))
            d[mon + "_pre_cov"] = float(np.mean([r[mon]["pre"]["cov"] for r in rr]))
        d["none_post_err1k"] = float(np.mean([r["none_post"]["err_per_1k"] for r in rr]))
        d["none_post_cov"] = float(np.mean([r["none_post"]["cov"] for r in rr]))
        d["none_post_risk"] = float(np.mean([r["none_post"]["risk"] for r in rr]))
        d["none_post_viol"] = float(np.mean([r["none_post"]["viol"] for r in rr]))
        S[f"{tb}/{sc}"] = d
json.dump(S, open(os.path.join(out, "summary_monitor.json"), "w"), indent=1)
for k, d in S.items():
    print(k, "n", d["n"], "| alarm M/P %.2f/%.2f" % (d["mondrian_alarm"], d["pooled_alarm"]),
          "| falsepre M/P %.2f/%.2f" % (d["mondrian_false_pre"], d["pooled_false_pre"]),
          "| delay M", d["mondrian_delay_med"], d["mondrian_delay_q"], "P", d["pooled_delay_med"],
          "| err/1k none %.1f M %.1f P %.1f" % (d["none_post_err1k"], d["mondrian_post_err1k"], d["pooled_post_err1k"]),
          "| cov none %.3f M %.3f P %.3f" % (d["none_post_cov"], d["mondrian_post_cov"], d["pooled_post_cov"]),
          "| risk none %.3f viol %.2f" % (d["none_post_risk"], d["none_post_viol"]))


def make_figure(S):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w = 0.12; x = np.arange(len(SC))
    cols = {"fmnist": "#1d4ed8", "digits": "#0f766e", "har": "#b45309"}
    ax = axs[0]
    for j, tb in enumerate(TBS):
        ax.bar(x + (2 * j - 2.5) * w, [100 * S[f"{tb}/{sc}"]["pooled_alarm"] for sc in SC], w, color=cols[tb], alpha=0.35,
               label=f"{TBN[tb]}, pooled")
        ax.bar(x + (2 * j - 1.5) * w, [100 * S[f"{tb}/{sc}"]["mondrian_alarm"] for sc in SC], w, color=cols[tb],
               label=f"{TBN[tb]}, per stratum")
    ax.axhline(1.0, color="black", ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["No\nshift", "Severity\nshift", "Clean-only\nshift", "Unseen\ncorruptions"])
    ax.set_ylabel("Streams with an alarm (%)"); ax.set_title("Alarms: benign shifts vs harmful shift"); ax.set_ylim(0, 104)
    ax = axs[1]
    for j, tb in enumerate(TBS):
        d = S[f"{tb}/S_unseen"]
        ax.bar(j - 0.25, d["none_post_err1k"], 0.25, color="#a3a3a3", label="No monitor" if j == 0 else None)
        ax.bar(j, d["pooled_post_err1k"], 0.25, color="#93c5fd", label="Pooled monitor" if j == 0 else None)
        ax.bar(j + 0.25, d["mondrian_post_err1k"], 0.25, color="#1e3a8a", label="Per-stratum monitor" if j == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([TBN[t] for t in TBS])
    ax.set_ylabel("Wrong automatic answers\nper 1,000 inputs after shift"); ax.set_title("Harm under unseen corruptions")
    h, l = axs[0].get_legend_handles_labels()
    h2, l2 = axs[1].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color="black", ls="--", lw=0.8)] + h2,
               l + ["Allowed false-alarm level δ_m = 1%"] + l2, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.30), frameon=False)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    fig = make_figure(S); fig.savefig(os.path.join(out, "fig8_monitor.png")); plt.close(fig)
