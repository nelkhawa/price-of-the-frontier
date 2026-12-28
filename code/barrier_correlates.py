"""
Step 5. What the country barrier moves with.  (Section 6.6 of the paper.)

pi_i is the multiple of the US adoption cost that makes the model match economy i's website
use exactly, given its productivity A_i and distortions rho_i (out/countries.csv).  ln pi_i is
therefore the part of each economy's adoption that the test leaves unexplained.  This script
regresses ln pi_i on one country measure at a time (all from the same Enterprise Survey), with
and without log GDP per worker, and jointly.  These are correlations: the measures come from
the same surveys as adoption and can be consequences of adoption as much as causes.

Output: out/barrier_correlates.json, out/barrier_correlates.csv
"""
import json, os
import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")
MEASURES = {
    "pct_firms_formal_training": "Firms offering formal training (\\%)",
    "manager_experience_years": "Top manager's experience (years)",
    "management_practices_index": "Management practices index (medium and large firms)",
    "pct_firms_bank_loan": "Firms with a bank loan or line of credit (\\%)",
    "pct_firms_exporting_direct": "Firms exporting directly, 10\\%+ of sales (\\%)",
    "pct_firms_foreign_inputs": "Firms using foreign inputs (\\%)",
}


def main():
    C = pd.read_csv(os.path.join(OUT, "countries.csv"))
    S = pd.read_csv(os.path.join(DATA, "sample.csv"))
    d = C.merge(S[["iso3"] + list(MEASURES)], on="iso3")
    d = d[(d.iso3 != "USA") & np.isfinite(d.pi)].copy()
    d["ln_pi"] = np.log(d.pi)
    d["lny"] = np.log(d.gdp_pw_usd)
    rows, R = [], {}
    for col, label in MEASURES.items():
        x = d.dropna(subset=[col])
        z = (x[col] - x[col].mean()) / x[col].std()           # one standard deviation
        m1 = sm.OLS(x.ln_pi, sm.add_constant(z)).fit(cov_type="HC1")
        m2 = sm.OLS(x.ln_pi, sm.add_constant(pd.DataFrame({"z": z, "lny": x.lny}))).fit(cov_type="HC1")
        raw = sm.OLS(x.ln_pi, sm.add_constant(x[col])).fit(cov_type="HC1")
        rows.append(dict(measure=label, N=int(m1.nobs), sd=float(x[col].std()), mean=float(x[col].mean()),
                         coef_per_sd=float(m1.params.iloc[1]), se=float(m1.bse.iloc[1]), R2=float(m1.rsquared),
                         coef_per_sd_given_income=float(m2.params["z"]), se_given_income=float(m2.bse["z"]),
                         coef_per_unit=float(raw.params.iloc[1]), se_per_unit=float(raw.bse.iloc[1])))
    m = sm.OLS(d.ln_pi, sm.add_constant(d.lny)).fit(cov_type="HC1")
    rows.append(dict(measure="Log GDP per worker", N=int(m.nobs), sd=float(d.lny.std()), mean=float(d.lny.mean()),
                     coef_per_sd=float(m.params.iloc[1] * d.lny.std()), se=float(m.bse.iloc[1] * d.lny.std()),
                     R2=float(m.rsquared), coef_per_sd_given_income=np.nan, se_given_income=np.nan,
                     coef_per_unit=float(m.params.iloc[1]), se_per_unit=float(m.bse.iloc[1])))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "barrier_correlates.csv"), index=False)
    # joint regression (standardised); the management practices index is left out because it is
    # measured only for medium and large firms, unlike the other five
    joint_cols = ["pct_firms_formal_training", "pct_firms_bank_loan", "pct_firms_exporting_direct",
                  "pct_firms_foreign_inputs", "manager_experience_years"]
    x = d.dropna(subset=joint_cols)
    Z = (x[joint_cols] - x[joint_cols].mean()) / x[joint_cols].std()
    Z["lny"] = x.lny
    mj = sm.OLS(x.ln_pi, sm.add_constant(Z)).fit(cov_type="HC1")
    R["joint"] = dict(N=int(mj.nobs), R2=float(mj.rsquared),
                      coef={k: float(v) for k, v in mj.params.items()}, se={k: float(v) for k, v in mj.bse.items()})
    R["pi_distribution"] = dict(median=float(d.pi.median()), p25=float(d.pi.quantile(.25)), p75=float(d.pi.quantile(.75)),
                                share_below_1=float((d.pi < 1).mean()), N=int(len(d)),
                                by_quartile=d.groupby("q", observed=False).pi.median().to_dict())
    R["one_at_a_time"] = rows
    json.dump(R, open(os.path.join(OUT, "barrier_correlates.json"), "w"), indent=1, default=float)
    print(T.round(3).to_string()); print(json.dumps(R["joint"], indent=1)); print(R["pi_distribution"])


if __name__ == "__main__":
    main()
