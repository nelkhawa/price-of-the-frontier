"""
Step 6. Figures.  All read out/*.json and out/*.csv; nothing is typed in.

Colour code, fixed for the whole paper: data black; full model blue; the model with
distortions at the US level (the wage channel alone) orange; the model with
productivity at the US level (distortions alone) green.  Okabe-Ito colours (colour-blind safe).

  fig1_facts.pdf        (a) website adoption against GDP per worker by firm size, 162 economies;
                        (b) the size gradient (probit index by size group) in each income quartile
  fig2_distortions.pdf  Bento-Restuccia elasticity against GDP per worker (their Figure 5 for this sample)
  fig3_test.pdf         (a) data against model by income quartile and the US (all firms);
                        (b) the same by firm size for the poorest quartile and the US (untargeted)
  fig4_countries.pdf    model against data, one point per economy, 45-degree line
  fig5_sensitivity.pdf  the headline shares against sigma_eps and the share of the cost in local labour
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")
FIG = os.path.join(HERE, "..", "paper", "fig")
os.makedirs(FIG, exist_ok=True)
BLACK, BLUE, ORANGE, GREEN, GREY = "#000000", "#0072B2", "#E69F00", "#009E73", "#8a8a8a"
QN = ["poorest quartile", "second quartile", "third quartile", "richest quartile"]
QSHORT = ["Poorest\nquartile", "Second", "Third", "Richest\nquartile", "United\nStates"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def fig1():
    d = pd.read_csv(os.path.join(DATA, "sample.csv"))
    F = json.load(open(os.path.join(OUT, "facts.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6))
    x = np.log(d.gdp_pw_usd)
    for g, c, lab in [("small", BLUE, "5-19 workers"), ("medium", ORANGE, "20-99 workers"), ("large", GREEN, "100+ workers")]:
        a.scatter(d.gdp_pw_usd, d[g], s=9, color=c, alpha=0.55, linewidths=0, label=lab)
        p = np.clip(d[g] / 100, 0.003, 0.997)
        bb = np.polyfit(x, norm.ppf(p), 1)
        xx = np.linspace(x.min(), x.max(), 100)
        a.plot(np.exp(xx), 100 * norm.cdf(np.polyval(bb, xx)), color=c, lw=1.6)
    us = d[d.iso3 == "USA"].iloc[0]
    a.scatter([us.gdp_pw_usd] * 3, [us.small, us.medium, us.large], s=28, facecolors="none", edgecolors=BLACK, lw=0.9, zorder=5)
    a.annotate("US", (us.gdp_pw_usd, us.small), xytext=(-14, -12), textcoords="offset points", fontsize=8)
    a.set_xscale("log"); a.set_xlim(500, 400000); a.set_ylim(0, 100)
    a.set_xticks([1000, 10000, 100000]); a.set_xticklabels(["1,000", "10,000", "100,000"])
    a.set_xlabel("GDP per worker, US$ (log scale)"); a.set_ylabel("Firms with a website (%)")
    a.set_title("(a) Website adoption rises with income\nat every firm size", loc="left", fontsize=9)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, frameon=False, columnspacing=1.2, handletextpad=0.3)
    # (b) size gradient by quartile
    d["q"] = pd.qcut(d.gdp_pw_usd, 4, labels=QN)
    ln_n = np.log([10, 45, 250])
    cols = [BLUE, ORANGE, GREEN, "#CC79A7"]
    for q, c in zip(QN, cols):
        s = d[d.q == q]
        y = [norm.ppf(np.clip(s[g] / 100, 0.003, 0.997)).mean() for g in ["small", "medium", "large"]]
        b.plot(ln_n, y, marker="o", ms=4, color=c, lw=1.6, label=q.capitalize())
    yus = [norm.ppf(us[g] / 100) for g in ["small", "medium", "large"]]
    b.plot(ln_n, yus, marker="o", ms=4, color=BLACK, lw=1.6, label="United States")
    b.set_xticks(ln_n); b.set_xticklabels(["5-19", "20-99", "100+"]); b.set_xlabel("Firm size (workers)")
    b.set_ylabel(r"Probit index of website adoption, $\Phi^{-1}(p)$")
    sl = F["fact2_size_slope_FE"]["slope"]
    b.set_title("(b) Larger firms adopt more,\nmost steeply in poor economies", loc="left", fontsize=9)
    lo, hi = b.get_ylim(); b.set_ylim(lo, hi + 0.45 * (hi - lo))
    b.legend(fontsize=7.5, loc="upper left", ncol=3, frameon=False, columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(); fig.subplots_adjust(wspace=0.42); save(fig, "fig1_facts")


def fig2():
    d = pd.read_csv(os.path.join(DATA, "sample.csv")).dropna(subset=["rho"])
    F = json.load(open(os.path.join(OUT, "facts.json")))
    fig, a = plt.subplots(figsize=(4.6, 3.1))
    o = d[d.iso3 != "USA"]; us = d[d.iso3 == "USA"].iloc[0]
    a.scatter(o.gdp_pw_usd, o.rho, s=12, color=BLUE, alpha=0.7, linewidths=0)
    a.scatter([us.gdp_pw_usd], [us.rho], s=30, color=BLACK, zorder=5)
    a.annotate("US (0.09, Hsieh and Klenow 2014)", (us.gdp_pw_usd, us.rho), xytext=(-150, 8), textcoords="offset points", fontsize=7.5)
    for iso in ["ESP", "IRQ", "IND", "CHN", "ETH", "IRL"]:
        off = {"ETH": (3, -10), "IND": (3, 5), "CHN": (4, -12)}.get(iso, (3, 2))
        r = o[o.iso3 == iso].iloc[0]; a.annotate(iso, (r.gdp_pw_usd, r.rho), xytext=off, textcoords="offset points", fontsize=7, color="#444")
    reg = F["fact3_rho_on_lny_excl_US"]
    xx = np.linspace(np.log(o.gdp_pw_usd.min()), np.log(o.gdp_pw_usd.max()), 50)
    m = o.rho.mean() + reg["slope"] * (xx - np.log(o.gdp_pw_usd).mean())
    a.plot(np.exp(xx), m, color=BLUE, lw=1.2, ls="--")
    a.text(0.02, 0.06, f"Slope on log GDP per worker, excluding the US: {reg['slope']:.3f} (se {reg['se']:.3f})",
           transform=a.transAxes, fontsize=7.5, color="#444")
    a.set_xscale("log"); a.set_xticks([1000, 10000, 100000]); a.set_xticklabels(["1,000", "10,000", "100,000"])
    a.set_ylim(0, 0.8); a.set_xlabel("GDP per worker, US$ (log scale)")
    a.set_ylabel("Elasticity of distortions with respect to productivity, " + r"$\rho_i$")
    fig.tight_layout(); save(fig, "fig2_distortions")


def fig3():
    R = json.load(open(os.path.join(OUT, "results.json")))["main"]
    Q = pd.DataFrame(R["quartiles"]).set_index("q").loc[QN]
    us_d, us_m = R["US_data"], R["US_model"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    xs = np.arange(5)
    for col, c, lab, ls in [("data", BLACK, "Data", "-"), ("full", BLUE, "Model: own productivity and distortions", "-"),
                            ("prod", ORANGE, "Model: own productivity, US distortions", "--"),
                            ("dist", GREEN, "Model: US productivity, own distortions", ":")]:
        y = list(Q[f"{col}_all5"]) + [us_d["all5"] if col == "data" else us_m["all5"]]
        a.plot(xs, y, marker="o", ms=4, color=c, lw=1.7, ls=ls, label=lab)
    a.set_xticks(xs); a.set_xticklabels(QSHORT, fontsize=7.5); a.set_ylim(0, 100)
    a.set_xlabel("Quartile of GDP per worker"); a.set_ylabel("Firms with a website (%)"); a.set_title("(a) By income quartile; all firms with 5+ workers", loc="left", fontsize=9)
    a.legend(fontsize=6.8, loc="lower right")
    # (b) by size group: poorest quartile and US, data vs full model (untargeted)
    groups = ["small", "medium", "large"]; xg = np.arange(3); w = 0.2
    for i, (col, c, lab) in enumerate([("data", BLACK, "Data"), ("full", BLUE, "Model"), ("prod", ORANGE, "Model, US distortions")]):
        yp = [Q.loc[QN[0], f"{col}_{g}"] for g in groups]
        b.bar(xg + (i - 1) * w, yp, width=w - 0.02, color=c, label=lab)
    yus = [us_d[g] for g in groups]
    b.plot(xg, yus, marker="s", ms=4, color=BLACK, lw=0, label="US, data")
    b.plot(xg, [us_m[g] for g in groups], marker="s", ms=4, mfc="none", color=BLUE, lw=0, label="US, model")
    b.set_xticks(xg); b.set_xticklabels(["5-19", "20-99", "100+"]); b.set_xlabel("Firm size (workers)"); b.set_ylabel("Firms with a website (%)"); b.set_ylim(0, 128); b.set_yticks([0, 20, 40, 60, 80, 100])
    b.set_title("(b) Poorest quartile by firm size (not targeted)", loc="left", fontsize=9)
    b.legend(fontsize=6.5, loc="upper left", ncol=3, frameon=False)
    fig.tight_layout(); save(fig, "fig3_test")


def fig4():
    C = pd.read_csv(os.path.join(OUT, "countries.csv"))
    R = json.load(open(os.path.join(OUT, "results.json")))["main"]
    fig, a = plt.subplots(figsize=(4.6, 3.6))
    a.plot([0, 100], [0, 100], color=GREY, lw=0.8)
    a.scatter(C.data_all5, C.full_all5, s=14, color=BLUE, alpha=0.75, linewidths=0)
    for iso in ["CHN", "IND", "TJK", "TUR", "MLI", "COD", "KAZ", "PRY", "GTM", "IRL", "ESP", "MDG", "KEN", "BGD", "UZB", "MOZ"]:
        r = C[C.iso3 == iso]
        off = {"BGD": (3, -9), "IND": (3, 3), "GTM": (-22, -2), "PRY": (4, -9), "CHN": (3, -9), "KAZ": (3, 3), "MDG": (-26, 3), "UZB": (3, 3), "MOZ": (4, -9), "TJK": (-22, -9), "IND": (3, 3), "TUR": (3, -9)}.get(iso, (3, 2))
        if len(r): a.annotate(iso, (r.data_all5.iloc[0], r.full_all5.iloc[0]), xytext=off, textcoords="offset points", fontsize=7, color="#444")
    a.scatter([R["US_data"]["all5"]], [R["US_model"]["all5"]], s=30, color=BLACK, zorder=5); a.annotate("US (targeted)", (R["US_data"]["all5"], R["US_model"]["all5"]), xytext=(-58, 5), textcoords="offset points", fontsize=7.5)
    a.set_xlim(0, 100); a.set_ylim(0, 100); a.set_xlabel("Data: firms with a website (%)"); a.set_ylabel(r"Model ($\pi_i = 1$): firms with a website (%)")
    f = R["fit"]
    a.text(0.98, 0.03, f"{f['N']} economies. Correlation {f['corr']:.2f}; MAE {f['mean_abs_error']:.1f} points.\nAbove the line the model predicts more than the data\n(residual $\\pi_i$ above the US value of 1).",
           transform=a.transAxes, fontsize=7, color="#444", va="bottom", ha="right")
    fig.tight_layout(); save(fig, "fig4_countries")


def fig5():
    S = pd.read_csv(os.path.join(OUT, "sensitivity.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    s = S[S.case.str.contains("sigma_eps|benchmark") & (S.labour_cost_share == 0) & (S.B == S.B.iloc[0])].sort_values("sigma_eps")
    for col, c, lab in [("full_share_poorest_to_US", BLUE, "Full model"), ("prod_share_poorest_to_US", ORANGE, "US distortions"), ("dist_experiment_share_to_US", GREEN, "Experiment: US distortions\nin every economy")]:
        a.plot(s.sigma_eps, 100 * s[col], marker="o", ms=4, color=c, lw=1.6, label=lab)
    a.set_xlabel(r"$\sigma_\varepsilon$ (cost dispersion; benchmark from Fact 2)"); a.set_ylabel("Share of the poorest quartile's\ngap to the US (%)")
    a.set_title("(a) Dispersion of adoption costs", loc="left", fontsize=9); a.legend(fontsize=7); a.set_ylim(0, 110)
    l = S[S.case.str.contains("local labour|benchmark")].sort_values("labour_cost_share")
    for col, c, lab in [("full_share_poorest_to_US", BLUE, "Full model"), ("prod_share_poorest_to_US", ORANGE, "US distortions")]:
        b.plot(100 * l.labour_cost_share, 100 * l[col], marker="o", ms=4, color=c, lw=1.6, label=lab)
    b.set_xlabel("Share of the adoption cost paid in local labour (%)"); b.set_ylabel("Share of the poorest quartile's\ngap to the US (%)"); b.set_title("(b) What the cost is made of", loc="left", fontsize=9)
    b.set_ylim(0, 110); b.legend(fontsize=7)
    fig.tight_layout(); save(fig, "fig5_sensitivity")


if __name__ == "__main__":
    fig1(); fig2()
    if os.path.exists(os.path.join(OUT, "results.json")):
        fig3(); fig4()
    if os.path.exists(os.path.join(OUT, "sensitivity.csv")):
        fig5()
    print("figures written to", FIG)
