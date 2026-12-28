"""
Step 2. The facts.  (Section 3 of the paper.)

Reads data/sample.csv and writes out/facts.json with
  Fact 1  website use rises with GDP per worker, for small, medium and large firms alike
          (quartile table; regression of the probit index of adoption on log GDP per worker)
  Fact 2  within an economy, larger firms adopt more, and the size gradient is about the same
          at every income level (probit index on log employment with economy fixed effects;
          the slope by income quartile)
  Fact 3  measured distortions: the Bento-Restuccia elasticity is 0.09 in the US and about
          0.5 everywhere else, and falls only slightly with income

The probit index of a share p is Phi^{-1}(p): in the model the adoption probability of a
firm with n workers is Phi([ln w + ln n - ln c]/sigma_eps), so the probit index is linear in
ln n with slope 1/sigma_eps.  That is why Fact 2 is the calibration target for sigma_eps.
Group employment is set at 10, 45 and 250 workers for the 5-19, 20-99 and 100+ groups
(about the geometric means of the first two; the third is open-ended).
"""
import json, os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)
GROUP_EMPLOYMENT = {"small": 10, "medium": 45, "large": 250}
QUARTILE_NAMES = ["poorest quartile", "second quartile", "third quartile", "richest quartile"]


def probit_index(p_percent):
    p = np.clip(p_percent / 100.0, 0.003, 0.997)
    return norm.ppf(p)


def main():
    d = pd.read_csv(os.path.join(DATA, "sample.csv"))
    d["lny"] = np.log(d.gdp_pw_usd)
    d["q"] = pd.qcut(d.gdp_pw_usd, 4, labels=QUARTILE_NAMES)
    us = d[d.iso3 == "USA"].iloc[0]
    F = {"N": int(len(d)), "years": [int(d.year.min()), int(d.year.max())],
         "quartile_cutoffs_gdp_pw_usd": [float(x) for x in d.gdp_pw_usd.quantile([0.25, 0.5, 0.75])]}

    # ---- Fact 1 -----------------------------------------------------------------------------
    Q = d.groupby("q", observed=True).agg(N=("iso3", "size"), gdp_pw_usd=("gdp_pw_usd", "median"),
                                          small=("small", "mean"), medium=("medium", "mean"),
                                          large=("large", "mean"), all=("all", "mean"))
    F["fact1_quartiles"] = Q.reset_index().to_dict("records")
    F["fact1_US"] = {k: float(us[k]) for k in ["small", "medium", "large", "all", "gdp_pw_usd"]}
    F["fact1_gap_richest_minus_poorest"] = (Q.loc["richest quartile"] - Q.loc["poorest quartile"])[["small", "medium", "large", "all"]].to_dict()
    F["fact1_gap_US_minus_poorest"] = {k: float(us[k] - Q.loc["poorest quartile", k]) for k in ["small", "medium", "large", "all"]}
    d["pi_all"] = probit_index(d["all"])
    m = smf.ols("pi_all ~ lny", d).fit(cov_type="HC1")
    F["fact1_probit_on_lny"] = dict(slope=m.params["lny"], se=m.bse["lny"], R2=m.rsquared, N=int(m.nobs))
    d2 = d.dropna(subset=["gdp_pw_ppp"]).assign(lnppp=lambda x: np.log(x.gdp_pw_ppp))
    m = smf.ols("pi_all ~ lnppp", d2).fit(cov_type="HC1")
    F["fact1_probit_on_lnppp"] = dict(slope=m.params["lnppp"], se=m.bse["lnppp"], R2=m.rsquared, N=int(m.nobs))

    # ---- Fact 2 -----------------------------------------------------------------------------
    L = pd.concat([pd.DataFrame(dict(iso3=d.iso3, q=d.q, group=g, ln_n=np.log(n), lny=d.lny,
                                     pi=probit_index(d[g]))) for g, n in GROUP_EMPLOYMENT.items()])
    m = smf.ols("pi ~ ln_n + C(iso3)", L).fit(cov_type="cluster", cov_kwds={"groups": L.iso3})
    F["fact2_size_slope_FE"] = dict(slope=m.params["ln_n"], se=m.bse["ln_n"], N_cells=int(m.nobs))
    by_q = {}
    for q in QUARTILE_NAMES:
        mq = smf.ols("pi ~ ln_n + C(iso3)", L[L.q == q]).fit(cov_type="cluster", cov_kwds={"groups": L[L.q == q].iso3})
        by_q[q] = dict(slope=mq.params["ln_n"], se=mq.bse["ln_n"])
    F["fact2_size_slope_by_quartile"] = by_q
    mi = smf.ols("pi ~ ln_n + ln_n:lny + C(iso3)", L).fit(cov_type="cluster", cov_kwds={"groups": L.iso3})
    F["fact2_interaction_with_income"] = dict(coef=mi.params["ln_n:lny"], se=mi.bse["ln_n:lny"])
    # robustness of the size slope to where the open-ended 100+ group is placed
    alt = {}
    for top in (150, 500):
        ge = dict(GROUP_EMPLOYMENT, large=top)
        La = pd.concat([pd.DataFrame(dict(iso3=d.iso3, ln_n=np.log(n), pi=probit_index(d[g]))) for g, n in ge.items()])
        ma = smf.ols("pi ~ ln_n + C(iso3)", La).fit(cov_type="cluster", cov_kwds={"groups": La.iso3})
        alt[str(top)] = dict(slope=ma.params["ln_n"], se=ma.bse["ln_n"], sigma_eps=1 / ma.params["ln_n"])
    F["fact2_size_slope_top_group_alternatives"] = alt
    # the same slope in the US alone (two points per group pair; reported for comparison)
    F["fact2_US_slope"] = float(np.polyfit([np.log(n) for n in GROUP_EMPLOYMENT.values()],
                                           [probit_index(us[g]) for g in GROUP_EMPLOYMENT], 1)[0])
    # pooled regression with income: equal coefficients on ln n and ln y is what the model implies
    mp = smf.ols("pi ~ ln_n + lny", L).fit(cov_type="cluster", cov_kwds={"groups": L.iso3})
    F["fact2_pooled_size_and_income"] = dict(b_size=mp.params["ln_n"], se_size=mp.bse["ln_n"],
                                             b_income=mp.params["lny"], se_income=mp.bse["lny"],
                                             p_equal=float(mp.t_test("ln_n - lny = 0").pvalue), N_cells=int(mp.nobs))

    # ---- Fact 3 -----------------------------------------------------------------------------
    r = d.dropna(subset=["rho"])
    F["fact3_N_with_rho"] = int(len(r))
    F["fact3_rho_US"] = float(us.rho)
    others = r[r.iso3 != "USA"]
    F["fact3_rho_others"] = dict(mean=others.rho.mean(), median=others.rho.median(), min=others.rho.min(),
                                 max=others.rho.max(), min_iso=others.loc[others.rho.idxmin(), "iso3"],
                                 max_iso=others.loc[others.rho.idxmax(), "iso3"])
    F["fact3_rho_by_quartile"] = others.groupby("q", observed=True).rho.agg(["mean", "count"]).to_dict("index")
    m = smf.ols("rho ~ lny", others).fit(cov_type="HC1")
    F["fact3_rho_on_lny_excl_US"] = dict(slope=m.params["lny"], se=m.bse["lny"], R2=m.rsquared, N=int(m.nobs))
    m = smf.ols("rho ~ lny", r).fit(cov_type="HC1")
    F["fact3_rho_on_lny_incl_US"] = dict(slope=m.params["lny"], se=m.bse["lny"], R2=m.rsquared, N=int(m.nobs))
    m = smf.ols("pi_all ~ rho + lny", r).fit(cov_type="HC1")
    F["fact3_adoption_on_rho_given_income"] = dict(coef_rho=m.params["rho"], se=m.bse["rho"], N=int(m.nobs))
    # Bento and Restuccia (2017, fn. 56) regress log GDP per capita on the elasticity, US included (-3.02, se 0.80)
    rr = r.assign(lngdppc=np.log(r.gdppc_usd))
    for tag, dd in [("incl_US", rr), ("excl_US", rr[rr.iso3 != "USA"])]:
        for yv in ["lngdppc", "lny"]:
            m = smf.ols(f"{yv} ~ rho", dd).fit(cov_type="HC1")
            F[f"fact3_{yv}_on_rho_{tag}"] = dict(slope=m.params["rho"], se=m.bse["rho"], R2=m.rsquared, N=int(m.nobs))

    with open(os.path.join(OUT, "facts.json"), "w") as f:
        json.dump(F, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in F.items() if k != "fact1_quartiles"}, indent=1, default=float))
    print(Q.round(1))


if __name__ == "__main__":
    main()
