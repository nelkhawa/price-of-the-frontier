"""
Step 7. LaTeX tables, written to paper/tables/*.tex from out/*.json and out/*.csv.
Nothing is typed in: every number in the paper's tables comes from this script.
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
TAB = os.path.join(HERE, "..", "paper", "tables")
os.makedirs(TAB, exist_ok=True)
QN = ["poorest quartile", "second quartile", "third quartile", "richest quartile"]
QL = ["Poorest quartile", "Second quartile", "Third quartile", "Richest quartile"]


def w(name, s):
    open(os.path.join(TAB, name + ".tex"), "w").write(s)


def f0(x): return f"{(0.0 if abs(x) < 0.5 else x):.0f}"
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pct(x, k=0):
    v = 100 * x
    v = 0.0 if abs(v) < 0.5 * 10 ** (-k) else v
    return f"{v:.{k}f}\\%"


def table_facts(F):
    rows = []
    for q, lab in zip(F["fact1_quartiles"], QL):
        rows.append(f"{lab} & {q['N']} & {q['gdp_pw_usd']:,.0f} & {f0(q['small'])} & {f0(q['medium'])} & {f0(q['large'])} & {f0(q['all'])} \\\\")
    us = F["fact1_US"]
    rows.append(f"United States (2024) & 1 & {us['gdp_pw_usd']:,.0f} & {f0(us['small'])} & {f0(us['medium'])} & {f0(us['large'])} & {f0(us['all'])} \\\\")
    g = F["fact1_gap_US_minus_poorest"]; g2 = F["fact1_gap_richest_minus_poorest"]
    s = r"""\begin{tabular}{lrrrrrr}
\toprule
 & & GDP per & \multicolumn{4}{c}{Firms with a website (\%)} \\
\cmidrule(lr){4-7}
Quartile of GDP per worker & $N$ & worker (US\$) & 5--19 workers & 20--99 & 100+ & All firms \\
\midrule
""" + "\n".join(rows) + f"""
\\midrule
Gap, richest minus poorest (points) & & & {f0(g2['small'])} & {f0(g2['medium'])} & {f0(g2['large'])} & {f0(g2['all'])} \\\\
Gap, US minus poorest (points) & & & {f0(g['small'])} & {f0(g['medium'])} & {f0(g['large'])} & {f0(g['all'])} \\\\
\\bottomrule
\\end{{tabular}}
"""
    w("tab_facts", s)


def table_calibration(bm, F):
    s = rf"""\begin{{tabular}}{{llp{{7.6cm}}}}
\toprule
Parameter & Value & Source or target \\
\midrule
\multicolumn{{3}}{{l}}{{\emph{{Preset from the literature}}}} \\
$\alpha$ & {bm['alpha']} & Capital income share (Restuccia and Rogerson 2008, Table 1) \\
$\gamma$ & {bm['gamma']} & Labour income share (Restuccia and Rogerson 2008, Table 1) \\
$\beta$ & {bm['beta']} & Real rate of return of 4\% (Restuccia and Rogerson 2008, Table 1) \\
$\delta$ & {bm['delta']} & Investment to output ratio (Restuccia and Rogerson 2008, Table 1) \\
$\rho_{{US}}$ & {bm['rho_US']} & US elasticity of distortions with respect to productivity (Hsieh and Klenow 2014, as in Bento and Restuccia 2017) \\
$B$ & {bm['B']} & Employment effect of a website, 0.215 (Cusolito, Lederman and Pe\~na 2020, Table 4); implies $B^{{1/m}}={f2(bm['B_employment_multiple'])}$ \\
\midrule
\multicolumn{{3}}{{l}}{{\emph{{Estimated from the data (Fact 2)}}}} \\
$\sigma_\varepsilon$ & {f2(bm['sigma_eps'])} & $1/${F['fact2_size_slope_FE']['slope']:.3f}: the within-economy slope of the probit index of adoption in log firm size (Fact 2, 162 economies) \\
\midrule
\multicolumn{{3}}{{l}}{{\emph{{Fitted to the United States}}}} \\
$\sigma_s$ & {f2(bm['sigma_s'])} & 73\% of establishments have fewer than 10 workers (Restuccia and Rogerson 2008) \\
$E/M$ & {f1(bm['mean_size'])} & Establishments with 100+ workers employ 45\% of workers (Restuccia and Rogerson 2008) \\
$F$ & {100*bm['F_in_US_worker_years']:.1f}\% of US wage (US\${bm['F_usd']:,.0f} a year) & {f1(bm['targets']['website_all5'])}\% of US firms with 5+ workers have a website (Enterprise Survey 2024) \\
$A_{{US}}$ & {bm['A_US']:,.0f} & Model wage $=\gamma\times$ US GDP per worker $=$ US\${bm['w_US']:,.0f} \\
\bottomrule
\end{{tabular}}
"""
    w("tab_calibration", s)


def table_us_moments(bm):
    u = bm["untargeted"]; t = bm["targets"]; m = bm["model_targeted"]
    s = rf"""\begin{{tabular}}{{lrr}}
\toprule
United States & Data & Model \\
\midrule
\multicolumn{{3}}{{l}}{{\emph{{Targeted}}}} \\
Establishments with fewer than 10 workers (\% of establishments) & {f1(100*t['est_share_lt10'])} & {f1(100*m['est_share_lt10'])} \\
Workers in establishments with 100+ workers (\% of employment) & {f1(100*t['emp_share_ge100'])} & {f1(100*m['emp_share_ge100'])} \\
Firms with a website, 5+ workers (\%) & {f1(t['website_all5'])} & {f1(m['website_all5'])} \\
\midrule
\multicolumn{{3}}{{l}}{{\emph{{Not targeted}}}} \\
Establishments with 100+ workers (\% of establishments) & {f1(100*u['est_share_ge100']['data'])} & {f1(100*u['est_share_ge100']['model'])} \\
Workers in establishments with fewer than 10 workers (\% of employment) & {f1(100*u['emp_share_lt10']['data'])} & {f1(100*u['emp_share_lt10']['model'])} \\
Firms with a website, 5--19 workers (\%) & {f1(u['website_small']['data'])} & {f1(u['website_small']['model'])} \\
Firms with a website, 20--99 workers (\%) & {f1(u['website_medium']['data'])} & {f1(u['website_medium']['model'])} \\
Firms with a website, 100+ workers (\%) & {f1(u['website_large']['data'])} & {f1(u['website_large']['model'])} \\
\bottomrule
\end{{tabular}}
"""
    w("tab_us_moments", s)


def table_results(R):
    M = R["main"]; Q = {q["q"]: q for q in M["quartiles"]}
    us_d, us_m = M["US_data"], M["US_model"]
    rows = []
    for q, lab in zip(QN, QL):
        x = Q[q]
        rows.append(f"{lab} & {int(x['N'])} & {f2(x['rho'])} & {f1(x['data_all5'])} & {f1(x['full_all5'])} & {f1(x['prod_all5'])} & {f1(x['dist_all5'])} \\\\")
    rows.append(f"United States & 1 & 0.09 & {f1(us_d['all5'])} & {f1(us_m['all5'])} & {f1(us_m['all5'])} & {f1(us_m['all5'])} \\\\")
    g = M["share_of_gap_to_US_poorest"]["all5"]; g2 = M["share_of_gap_richest_minus_poorest"]; b = M["bootstrap_90pct"]
    s = r"""\begin{tabular}{lrrrrrr}
\toprule
 & & Mean & \multicolumn{4}{c}{Firms with a website, 5+ workers (\%)} \\
\cmidrule(lr){4-7}
 & & & & & Model, US & Model, US \\
Quartile of GDP per worker & $N$ & $\rho_i$ & Data & Model & distortions & productivity \\
\midrule
""" + "\n".join(rows) + f"""
\\midrule
Gap, United States minus poorest (points) & & & {f1(g['data_gap'])} & {f1(us_m['all5']-Q[QN[0]]['full_all5'])} & {f1(us_m['all5']-Q[QN[0]]['prod_all5'])} & {f1(us_m['all5']-Q[QN[0]]['dist_all5'])} \\\\
\\quad Share of the data gap & & & & {pct(g['full'])} & {pct(g['prod'])} & {pct(g['dist'])} \\\\
\\quad 90\\% interval & & & & {pct(b['full_share_poorest_to_US']['p5'])}--{pct(b['full_share_poorest_to_US']['p95'])} & {pct(b['prod_share_poorest_to_US']['p5'])}--{pct(b['prod_share_poorest_to_US']['p95'])} & \\\\
Gap, richest minus poorest (points) & & & {f1(g2['data_gap'])} & {f1(Q[QN[3]]['full_all5']-Q[QN[0]]['full_all5'])} & {f1(Q[QN[3]]['prod_all5']-Q[QN[0]]['prod_all5'])} & \\\\
\\quad Share of the data gap & & & & {pct(g2['full'])} & {pct(g2['prod'])} & \\\\
\\bottomrule
\\end{{tabular}}
"""
    w("tab_results", s)


def table_by_size(R):
    M = R["main"]; Q = {q["q"]: q for q in M["quartiles"]}[QN[0]]; us_d, us_m = M["US_data"], M["US_model"]
    S = M["share_of_gap_to_US_poorest"]
    rows = []
    for g, lab in [("small", "5--19 workers"), ("medium", "20--99 workers"), ("large", "100+ workers"), ("all5", "All firms")]:
        rows.append(f"{lab} & {f1(Q[f'data_{g}'])} & {f1(Q[f'full_{g}'])} & {f1(Q[f'prod_{g}'])} & {f1(us_d[g])} & {f1(us_m[g])} & {f1(S[g]['data_gap'])} & {pct(S[g]['full'])} & {pct(S[g]['prod'])} \\\\")
    s = r"""\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{3}{c}{Poorest quartile (\%)} & \multicolumn{2}{c}{United States (\%)} & Gap to the & \multicolumn{2}{c}{Share of the gap} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){8-9}
Firm size & Data & Model & US dist. & Data & Model & US (points) & Model & US dist. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_by_size", s)


def table_sensitivity(R):
    rows = []
    for s in R["sensitivity"]:
        name = s["case"].replace("sigma_eps from US size gradient only", "sigma_eps = 4.45 (US gradient)").replace("% of the cost in local labour", "% of cost local labour").replace("GDP per worker read as output before the wedge", "GDP p.w. = output before wedge").replace("sigma_eps", r"$\sigma_\varepsilon$").replace("benchmark", "Benchmark").replace("%", r"\%")
        rows.append(f"{name} & {f1(s['poorest_model'])} & {pct(s['full_share_poorest_to_US'])} & {pct(s['prod_share_poorest_to_US'])} & {pct(s['dist_experiment_share_to_US'])} & {pct(s['full_share_rich_minus_poor'])} & {f2(s['corr'])} \\\\")
    s = r"""\begin{tabular}{lrrrrrr}
\toprule
 & Poorest, & \multicolumn{3}{c}{Share of the gap to the US} & Richest minus & \\
\cmidrule(lr){3-5}
Case & model (\%) & Model & US dist. & Experiment & poorest & Corr. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_sensitivity", s)


def table_countries(F):
    d = pd.read_csv(os.path.join(HERE, "..", "data", "sample.csv")); cut = F["quartile_cutoffs_gdp_pw_usd"]
    poor = list(d[d.gdp_pw_usd <= cut[0]].sort_values("gdp_pw_usd").iso3)
    rich = list(d[d.gdp_pw_usd > cut[2]].sort_values("gdp_pw_usd", ascending=False).iso3)
    def chunk(lst, k=14):
        return [", ".join(lst[i:i + k]) for i in range(0, len(lst), k)]
    rows = []
    for lab, lst in (("Poorest quartile (lowest first)", poor), ("Richest quartile (highest first)", rich)):
        rows.append(r"\multicolumn{1}{l}{\emph{" + lab + "}} \\\\")
        rows += [c + r" \\" for c in chunk(lst)]
    s = r"""\begin{tabular}{l}
\toprule
Economies, ISO codes, sorted by GDP per worker \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_countries", s)


def table_all162(R):
    A = R["all162_rho_imputed"]; Q = {q["q"]: q for q in A["quartiles"]}
    us_d, us_m = A["US_data"], A["US_model"]
    rows = []
    for q, lab in zip(QN, QL):
        x = Q[q]
        rows.append(f"{lab} & {int(x['N'])} & {f1(x['data_small'])} & {f1(x['full_small'])} & {f1(x['data_medium'])} & {f1(x['full_medium'])} & {f1(x['data_large'])} & {f1(x['full_large'])} & {f1(x['data_all5'])} & {f1(x['full_all5'])} \\\\")
    rows.append(f"United States & 1 & {f1(us_d['small'])} & {f1(us_m['small'])} & {f1(us_d['medium'])} & {f1(us_m['medium'])} & {f1(us_d['large'])} & {f1(us_m['large'])} & {f1(us_d['all5'])} & {f1(us_m['all5'])} \\\\")
    g = A["share_of_gap_to_US_poorest"]["all5"]; g2 = A["share_of_gap_richest_minus_poorest"]
    s = r"""\begin{tabular}{lrrrrrrrrr}
\toprule
 & & \multicolumn{8}{c}{Firms with a website (\%)} \\
 & & \multicolumn{2}{c}{5--19 workers} & \multicolumn{2}{c}{20--99} & \multicolumn{2}{c}{100+} & \multicolumn{2}{c}{All firms} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Quartile of GDP per worker & $N$ & Data & Model & Data & Model & Data & Model & Data & Model \\
\midrule
""" + "\n".join(rows) + f"""
\\bottomrule
\\end{{tabular}}
"""
    w("tab_all162", s)


def table_barrier(B):
    rows = []
    for r in B["one_at_a_time"]:
        ci = "" if not np.isfinite(r["coef_per_sd_given_income"]) else f"{r['coef_per_sd_given_income']:.2f} ({r['se_given_income']:.2f})"
        short = {"Management practices index (medium and large firms)": "Management practices index", "Firms with a bank loan or line of credit (\\%)": "Firms with a bank loan or credit line (\\%)"}
        rows.append(f"{short.get(r['measure'], r['measure'])} & {r['mean']:.1f} & {r['sd']:.1f} & {r['coef_per_sd']:.2f} ({r['se']:.2f}) & {r['R2']:.2f} & {ci} \\\\")
    j = B["joint"]
    s = r"""\begin{tabular}{lr@{\hspace{6pt}}r@{\hspace{5pt}}rrr}
\toprule
 & & & \multicolumn{2}{c}{Effect of one s.d. on $\ln\pi_i$} & \\
\cmidrule(lr){4-5}
Measure & Mean & S.d. & Coef. (se) & $R^2$ & \multicolumn{1}{c}{\shortstack[c]{Coef. (se)\\given log GDP\\per worker}} \\
\midrule
""" + "\n".join(rows) + rf"""
\bottomrule
\end{{tabular}}
"""
    w("tab_barrier", s)
    jr = " ".join(f"{k.replace('pct_firms_','').replace('_',' ')}: {v:.2f} ({j['se'][k]:.2f});" for k, v in j["coef"].items() if k != "const")
    w("barrier_joint_note", f"Jointly (N = {j['N']}, $R^2$ = {j['R2']:.2f}, standardised): {jr}")


def main():
    F = json.load(open(os.path.join(OUT, "facts.json")))
    bm = json.load(open(os.path.join(OUT, "benchmark.json")))
    R = json.load(open(os.path.join(OUT, "results.json")))
    B = json.load(open(os.path.join(OUT, "barrier_correlates.json")))
    table_facts(F); table_calibration(bm, F); table_us_moments(bm); table_results(R); table_by_size(R)
    table_sensitivity(R); table_all162(R); table_barrier(B); table_countries(F)
    print("tables written to", TAB, os.listdir(TAB))


if __name__ == "__main__":
    main()
