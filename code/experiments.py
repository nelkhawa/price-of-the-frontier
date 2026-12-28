"""
Step 4. The test and the experiments.  (Section 6 of the paper.)

Design (Chen 2020, Table 6; Restuccia-Rogerson 2008; Ayerst 2025, eq. 12): every parameter
comes from the US benchmark (out/benchmark.json).  Each economy i then gets two measured
inputs and nothing else:
    A_i     productivity, set so that the model wage equals gamma x GDP per worker (US$)
    rho_i   the Bento-Restuccia (2017) elasticity of distortions
with the barrier at the US level, pi_i = 1.  The model's predicted website use is compared
with the data.  Three predictions are reported for each economy:
    full            A_i and rho_i
    productivity    A_i with rho at the US value          (the wage channel alone)
    distortions     A_US with rho_i                        (the distortions channel alone)
and the barrier pi_i that would make the model match the data exactly is solved for last.

Outputs
    out/countries.csv            one row per economy with the data, the three predictions and pi_i
    out/results.json             quartile tables, shares of the gap, experiments, sensitivity
    out/sensitivity.csv          the headline numbers under alternative parameter values
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Economy, GAMMA
from calibrate import calibrate, solve_A, B as B_DEFAULT

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")
QN = ["poorest quartile", "second quartile", "third quartile", "richest quartile"]
GROUPS = ["small", "medium", "large", "all5"]


class Model:
    """The calibrated model: predictions for an economy given its wage and distortions."""

    def __init__(self, bm, labour_cost_share=0.0):
        self.bm, self.lcs = bm, labour_cost_share
        self.kw = dict(labour_cost_share=labour_cost_share, w_ref=bm["w_US"])

    def economy(self, A, rho, pi=1.0):
        b = self.bm
        return Economy(A, rho, b["F_usd"], b["sigma_eps"], b["B"], b["sigma_s"], b["mean_size"], pi, **self.kw).solve()

    def A_for(self, w, rho, pi=1.0):
        b = self.bm
        return solve_A(w, rho, b["F_usd"], b["sigma_eps"], b["sigma_s"], b["mean_size"], pi, **self.kw)

    def predict(self, w, rho):
        """Adoption by size group under the three experiments (percent)."""
        b = self.bm
        A = self.A_for(w, rho)
        out = {"A": A, "A_rel_US": A / b["A_US"]}
        econ = {}
        for tag, (AA, rr) in {"full": (A, rho), "prod": (A, b["rho_US"]), "dist": (b["A_US"], rho)}.items():
            e = self.economy(AA, rr)
            econ[tag] = e
            g = e.adoption_by_group()
            out.update({f"{tag}_{k}": g[k] for k in GROUPS})
            out[f"{tag}_w"] = e.w
            out[f"{tag}_emp_share_ge100"] = e.size_moments()["emp_share_ge100"]
            out.update({f"{tag}_{k}": v for k, v in e.group_moments().items()})
            out.update({f"{tag}_pre_{g}": v for g, v in e.adoption_by_pre_group().items()})
            out.update({f"{tag}_p_at_{n}": e.p_at_size(n) for n in (10, 45, 145, 250)})
            out[f"{tag}_net_rev_share"] = e.net_revenue_share()
            out[f"{tag}_rho_measured"] = e.measured_rho()      # elasticity measured on post-adoption productivity
        # The US-distortions experiment followed firm by firm (same productivity grid in both solves):
        # the 5+ population changes, because the firms that distortions subsidise shrink below five.
        ef, ep = econ["full"], econ["prod"]
        in5 = ef.n >= 5
        out["exp_fixed_set_adoption_own"] = 100.0 * ef.p[in5].mean()
        out["exp_fixed_set_adoption_US_dist"] = 100.0 * ep.p[in5].mean()
        out["exp_share_of_5plus_leaving"] = 100.0 * (ep.n[in5] < 5).mean()
        grp = lambda n: np.digitize(n, [5, 20, 100])
        out["exp_share_of_5plus_moving_up"] = 100.0 * (grp(ep.n[in5]) > grp(ef.n[in5])).mean()
        shrink = in5 & (ep.n < ef.n)
        grow = in5 & (ep.n >= ef.n)
        out["exp_shrink_share"] = 100.0 * shrink.sum() / in5.sum()
        out["exp_shrink_adoption_own"], out["exp_shrink_adoption_US_dist"] = 100.0 * ef.p[shrink].mean(), 100.0 * ep.p[shrink].mean()
        out["exp_grow_adoption_own"], out["exp_grow_adoption_US_dist"] = 100.0 * ef.p[grow].mean(), 100.0 * ep.p[grow].mean()
        # adopters per 100 establishments (all sizes) among 5+ firms, and adoption across all establishments
        out["exp_adopters_5plus_per100_own"] = 100.0 * (ef.p * in5).mean()
        out["exp_adopters_5plus_per100_US_dist"] = 100.0 * (ep.p * (ep.n >= 5)).mean()
        out["exp_adoption_all_own"], out["exp_adoption_all_US_dist"] = 100.0 * ef.p.mean(), 100.0 * ep.p.mean()
        # firms that stay at 5+ workers in both solves: by pre-adoption size, and by observed size
        # (each grid point split into its adopter and non-adopter version, as in Economy._population)
        stay = in5 & (ep.n >= 5)
        out["exp_stay5_adoption_own"], out["exp_stay5_adoption_US_dist"] = 100.0 * ef.p[stay].mean(), 100.0 * ep.p[stay].mean()
        so, su = np.concatenate([ef.n, ef.Bm * ef.n]), np.concatenate([ep.n, ep.Bm * ep.n])
        wo, wu = np.concatenate([1 - ef.p, ef.p]), np.concatenate([1 - ep.p, ep.p])
        ad = np.concatenate([np.zeros_like(ef.p), np.ones_like(ef.p)])
        st = (so >= 5) & (su >= 5)
        out["exp_stay5obs_adoption_own"] = 100.0 * (wo * ad)[st].sum() / wo[st].sum()
        out["exp_stay5obs_adoption_US_dist"] = 100.0 * (wu * ad)[st].sum() / wu[st].sum()
        return out

    def barrier(self, w, rho, adopt_data):
        """pi_i such that the model matches the economy's website use (A re-solved at each pi)."""
        def gap(lnpi):
            pi = np.exp(lnpi)
            A = self.A_for(w, rho, pi)
            return self.economy(A, rho, pi).adoption_rate(5) - adopt_data
        try:
            return float(np.exp(brentq(gap, -12, 15, xtol=1e-8)))
        except ValueError:
            return np.nan


def run_countries(model, sample, rho_col="rho"):
    rows = []
    for r in sample.itertuples():
        rho = getattr(r, rho_col)
        if not np.isfinite(rho):
            continue
        w = GAMMA * r.gdp_pw_usd
        p = model.predict(w, rho)
        p.update(dict(iso3=r.iso3, year=r.year, gdp_pw_usd=r.gdp_pw_usd, w=w, rho=rho,
                      data_small=r.small, data_medium=r.medium, data_large=r.large, data_all5=r.all))
        p["pi"] = model.barrier(w, rho, r.all)
        rows.append(p)
    return pd.DataFrame(rows)


def summarise(C, cutoffs, us_row):
    """Quartile means (quartiles by the full-sample GDP-per-worker cutoffs), gaps and shares."""
    C = C[C.iso3 != "USA"].copy()
    C["q"] = pd.cut(C.gdp_pw_usd, [-np.inf] + list(cutoffs) + [np.inf], labels=QN)
    cols = [f"{t}_{g}" for t in ["full", "prod", "dist"] for g in GROUPS] + [f"data_{g}" for g in GROUPS] + ["rho", "pi"]
    Q = C.groupby("q", observed=False)[cols].mean()
    Q["N"] = C.groupby("q", observed=False).size()
    Q["gdp_pw_usd_median"] = C.groupby("q", observed=False).gdp_pw_usd.median()
    us = {g: float(us_row[f"data_{g}"]) for g in GROUPS}
    us_model = {g: float(us_row[f"full_{g}"]) for g in GROUPS}
    res = {"quartiles": Q.reset_index().to_dict("records"), "US_data": us, "US_model": us_model}
    # gaps of the poorest quartile to the US, data and model, by size group
    gaps = {}
    for g in GROUPS:
        data_gap = us[g] - Q.loc[QN[0], f"data_{g}"]
        gaps[g] = dict(data_gap=data_gap,
                       full=(us_model[g] - Q.loc[QN[0], f"full_{g}"]) / data_gap,
                       prod=(us_model[g] - Q.loc[QN[0], f"prod_{g}"]) / data_gap,
                       dist=(us_model[g] - Q.loc[QN[0], f"dist_{g}"]) / data_gap)
    res["share_of_gap_to_US_poorest"] = gaps
    # the same for each quartile (all firms)
    res["share_of_gap_to_US_by_quartile"] = {
        q: dict(data_gap=us["all5"] - Q.loc[q, "data_all5"],
                full=(us_model["all5"] - Q.loc[q, "full_all5"]) / (us["all5"] - Q.loc[q, "data_all5"]),
                prod=(us_model["all5"] - Q.loc[q, "prod_all5"]) / (us["all5"] - Q.loc[q, "data_all5"]))
        for q in QN}
    # richest-minus-poorest quartile gap within the sample
    dg = Q.loc[QN[3], "data_all5"] - Q.loc[QN[0], "data_all5"]
    res["share_of_gap_richest_minus_poorest"] = dict(
        data_gap=dg, full=(Q.loc[QN[3], "full_all5"] - Q.loc[QN[0], "full_all5"]) / dg,
        prod=(Q.loc[QN[3], "prod_all5"] - Q.loc[QN[0], "prod_all5"]) / dg)
    # Experiment: US-level distortions in the poorest quartile, everything else unchanged
    lvl, cf = Q.loc[QN[0], "full_all5"], Q.loc[QN[0], "prod_all5"]
    res["experiment_US_distortions_poorest"] = dict(
        model_level=lvl, with_US_distortions=cf, change_pp=cf - lvl,
        share_of_gap_to_US=(cf - lvl) / (us["all5"] - Q.loc[QN[0], "data_all5"]),
        share_of_gap_richest_minus_poorest=(cf - lvl) / dg)
    # Decompose the change, economy by economy, into adoption within size groups (at the
    # original group shares) and the shift of establishments across groups (composition).
    P = C[C.q == QN[0]]
    within = sum(P[f"full_share_{g}"] / 100 * (P[f"prod_{g}"] - P[f"full_{g}"]) for g in GROUPS[:3])
    compo = sum((P[f"prod_share_{g}"] - P[f"full_share_{g}"]) / 100 * P[f"prod_{g}"] for g in GROUPS[:3])
    res["experiment_US_distortions_poorest"].update(
        within_group_pp=float(within.mean()), composition_pp=float(compo.mean()),
        group_shares_own={g: float(P[f"full_share_{g}"].mean()) for g in GROUPS[:3]},
        group_shares_US_distortions={g: float(P[f"prod_share_{g}"].mean()) for g in GROUPS[:3]},
        mean_size_large_own=float(P["full_meansize_large"].mean()),
        mean_size_large_US=float(us_row["full_meansize_large"]),
        p_at_size_own={n: float(P[f"full_p_at_{n}"].mean()) for n in (10, 45, 145, 250)},
        p_at_size_US_distortions={n: float(P[f"prod_p_at_{n}"].mean()) for n in (10, 45, 145, 250)})
    res["experiment_US_distortions_poorest"].update(
        fixed_set_adoption_own=float(P["exp_fixed_set_adoption_own"].mean()),
        fixed_set_adoption_US_dist=float(P["exp_fixed_set_adoption_US_dist"].mean()),
        share_of_5plus_leaving=float(P["exp_share_of_5plus_leaving"].mean()),
        share_of_5plus_moving_up=float(P["exp_share_of_5plus_moving_up"].mean()),
        shrink_share=float(P["exp_shrink_share"].mean()),
        shrink_adoption=(float(P["exp_shrink_adoption_own"].mean()), float(P["exp_shrink_adoption_US_dist"].mean())),
        grow_adoption=(float(P["exp_grow_adoption_own"].mean()), float(P["exp_grow_adoption_US_dist"].mean())),
        adopters_5plus_per100=(float(P["exp_adopters_5plus_per100_own"].mean()), float(P["exp_adopters_5plus_per100_US_dist"].mean())),
        adoption_all_establishments=(float(P["exp_adoption_all_own"].mean()), float(P["exp_adoption_all_US_dist"].mean())),
        stayers_pre_adoption=(float(P["exp_stay5_adoption_own"].mean()), float(P["exp_stay5_adoption_US_dist"].mean())),
        stayers_observed_size=(float(P["exp_stay5obs_adoption_own"].mean()), float(P["exp_stay5obs_adoption_US_dist"].mean())))
    # Adoption by size group when establishments are grouped by their pre-adoption size
    # Measured against true elasticity: the slope of -ln(1-tau) on log productivity after adoption
    ratio = P["full_rho_measured"] / P["rho"]
    res["rho_measured_over_true"] = dict(poorest_mean=float(ratio.mean()), poorest_min=float(ratio.min()),
                                         poorest_max=float(ratio.max()),
                                         all84_mean=float((C["full_rho_measured"] / C["rho"]).mean()),
                                         US=float(us_row["full_rho_measured"] / us_row["rho"]))
    res["pre_adoption_grouping"] = dict(
        poorest={g: float(P[f"full_pre_{g}"].mean()) for g in GROUPS},
        US={g: float(us_row[f"full_pre_{g}"]) for g in GROUPS},
        net_revenue_share_poorest=float(P["full_net_rev_share"].mean()),
        net_revenue_share_US=float(us_row["full_net_rev_share"]))
    # Experiment: barrier at the US level in the poorest quartile = the full model's prediction
    res["experiment_US_barrier_poorest"] = dict(
        data_level=Q.loc[QN[0], "data_all5"], with_US_barrier=lvl, change_pp=lvl - Q.loc[QN[0], "data_all5"],
        share_of_gap_to_US=(lvl - Q.loc[QN[0], "data_all5"]) / (us["all5"] - Q.loc[QN[0], "data_all5"]))
    # fit across economies
    res["fit"] = dict(corr=float(np.corrcoef(C.data_all5, C.full_all5)[0, 1]),
                      mean_abs_error=float(np.mean(np.abs(C.data_all5 - C.full_all5))),
                      mean_error=float(np.mean(C.full_all5 - C.data_all5)),
                      slope_data_on_lny=float(np.polyfit(np.log(C.gdp_pw_usd), C.data_all5, 1)[0]),
                      slope_model_on_lny=float(np.polyfit(np.log(C.gdp_pw_usd), C.full_all5, 1)[0]),
                      by_group={g: dict(corr=float(np.corrcoef(C[f"data_{g}"], C[f"full_{g}"])[0, 1]),
                                        mae=float(np.mean(np.abs(C[f"data_{g}"] - C[f"full_{g}"])))) for g in GROUPS[:3]},
                      N=int(len(C)))
    return res, C


def bootstrap(C, cutoffs, us_row, n=2000, seed=1):
    """Resample economies (predictions held fixed) for a 90% interval on the headline shares."""
    rng = np.random.default_rng(seed)
    C = C[C.iso3 != "USA"].reset_index(drop=True)
    keys = ["full_share_poorest_to_US", "prod_share_poorest_to_US", "dist_exp_share_to_US", "full_share_rich_minus_poor"]
    draws = {k: [] for k in keys}
    for _ in range(n):
        S = C.iloc[rng.integers(0, len(C), len(C))]
        r, _ = summarise(S, cutoffs, us_row)
        draws["full_share_poorest_to_US"].append(r["share_of_gap_to_US_poorest"]["all5"]["full"])
        draws["prod_share_poorest_to_US"].append(r["share_of_gap_to_US_poorest"]["all5"]["prod"])
        draws["dist_exp_share_to_US"].append(r["experiment_US_distortions_poorest"]["share_of_gap_to_US"])
        draws["full_share_rich_minus_poor"].append(r["share_of_gap_richest_minus_poorest"]["full"])
    return {k: dict(p5=float(np.nanpercentile(v, 5)), p95=float(np.nanpercentile(v, 95))) for k, v in draws.items()}


def headline(res):
    e = res["experiment_US_distortions_poorest"]
    return dict(full_share_poorest_to_US=res["share_of_gap_to_US_poorest"]["all5"]["full"],
                prod_share_poorest_to_US=res["share_of_gap_to_US_poorest"]["all5"]["prod"],
                dist_share_poorest_to_US=res["share_of_gap_to_US_poorest"]["all5"]["dist"],
                full_share_rich_minus_poor=res["share_of_gap_richest_minus_poorest"]["full"],
                poorest_model=e["model_level"], poorest_with_US_distortions=e["with_US_distortions"],
                dist_experiment_share_to_US=e["share_of_gap_to_US"],
                dist_experiment_share_rich_minus_poor=e["share_of_gap_richest_minus_poorest"],
                corr=res["fit"]["corr"], mae=res["fit"]["mean_abs_error"])


def main():
    sample = pd.read_csv(os.path.join(DATA, "sample.csv"))
    facts = json.load(open(os.path.join(OUT, "facts.json")))
    bm = json.load(open(os.path.join(OUT, "benchmark.json")))
    cutoffs = facts["quartile_cutoffs_gdp_pw_usd"]
    model = Model(bm)

    # ---- main run: economies with a measured rho ---------------------------------------------
    C = run_countries(model, sample)
    us_row = C[C.iso3 == "USA"].iloc[0]
    res, Cq = summarise(C, cutoffs, us_row)
    Cq.to_csv(os.path.join(OUT, "countries.csv"), index=False)
    res["bootstrap_90pct"] = bootstrap(C, cutoffs, us_row)
    R = {"main": res}

    # ---- all 162 economies, rho imputed where missing (mean of the measured values) -----------
    rho_mean = float(C[C.iso3 != "USA"].rho.mean())
    sample["rho_filled"] = sample.rho.fillna(rho_mean)
    sample["rho_imputed"] = sample.rho.isna()
    C2 = run_countries(model, sample, "rho_filled")
    C2 = C2.merge(sample[["iso3", "rho_imputed"]], on="iso3")
    res2, C2q = summarise(C2, cutoffs, C2[C2.iso3 == "USA"].iloc[0])
    res2["rho_imputed_value"] = rho_mean
    res2["n_imputed"] = int(C2q.rho_imputed.sum())
    C2q.to_csv(os.path.join(OUT, "countries_all162.csv"), index=False)
    R["all162_rho_imputed"] = res2

    # ---- sensitivity: recalibrate the benchmark and rerun ---------------------------------------
    sens = []
    base = headline(res); base.update(dict(case="benchmark", sigma_eps=bm["sigma_eps"], B=bm["B"], labour_cost_share=0.0)); sens.append(base)
    cases = [("sigma_eps = 2.5", dict(sigma_eps=2.5)), ("sigma_eps = 3.5", dict(sigma_eps=3.5)),
             ("sigma_eps from US size gradient only", dict(sigma_eps=1.0 / facts["fact2_US_slope"])),
             ("B = 1.01", dict(B=1.01)), ("B = 1.06", dict(B=1.06)),
             ("25% of the cost in local labour", dict(labour_cost_share=0.25)),
             ("50% of the cost in local labour", dict(labour_cost_share=0.5)),
             ("75% of the cost in local labour", dict(labour_cost_share=0.75)),
             ("90% of the cost in local labour", dict(labour_cost_share=0.9)),
             ("100% of the cost in local labour", dict(labour_cost_share=1.0)),
             ("GDP per worker read as output before the wedge", dict(match="output"))]
    import calibrate as cal
    for name, ch in cases:
        cal.B = ch.get("B", B_DEFAULT)
        cal.MATCH = ch.get("match", "wage")
        bmx = calibrate(ch.get("sigma_eps", bm["sigma_eps"]), sample, verbose=False)
        mx = Model(bmx, labour_cost_share=ch.get("labour_cost_share", 0.0))
        Cx = run_countries(mx, sample)
        rx, _ = summarise(Cx, cutoffs, Cx[Cx.iso3 == "USA"].iloc[0])
        h = headline(rx); h.update(dict(case=name, sigma_eps=bmx["sigma_eps"], B=bmx["B"], F_usd=bmx["F_usd"],
                                      labour_cost_share=ch.get("labour_cost_share", 0.0)))
        if "match" in ch:  # how much A_i moves relative to the benchmark reading of GDP per worker
            ratio = Cx.set_index("iso3").A / C.set_index("iso3").A
            poorest = C[C.gdp_pw_usd < cutoffs[0]].iso3
            h.update(A_ratio_poorest=float(ratio.loc[poorest].mean()), A_ratio_US=float(bmx["A_US"] / bm["A_US"]))
        sens.append(h); print(name, {k: round(v, 3) for k, v in h.items() if isinstance(v, float)})
    cal.B = B_DEFAULT
    cal.MATCH = "wage"
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)
    R["sensitivity"] = sens
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "quartiles"}, indent=1, default=float))


if __name__ == "__main__":
    main()
