"""
Step 3. Calibrate the benchmark economy, the United States.  (Section 5 of the paper.)

Preset from the literature
  alpha, gamma, beta, delta   Restuccia and Rogerson (2008), Table 1
  rho_US = 0.09               US productivity elasticity of distortions, Hsieh and Klenow (2014),
                              as used by Bento and Restuccia (2017, p. 296) and Ayerst (2025)
  B = 1.03                    adopters employ about a fifth more workers: B^(1/m) = 1.22
                              (Cusolito, Lederman and Pena 2020, Table 4, col. 4: 0.215 log points)
  sigma_eps = 1 / (Fact 2)    the within-economy probit slope of adoption in log firm size is
                              1/sigma_eps in the model; Fact 2 estimates that slope at 0.337

Fitted to US data (four targets, four parameters)
  sigma_s, mean_size          73% of establishments have fewer than 10 workers and establishments
                              with 100+ workers employ 45% of workers (RR 2008, p. 714)
  F                           89.6% of US firms with 5+ workers have a website (Enterprise Survey 2024)
  A_US                        the model wage equals gamma x US GDP per worker (wE = gamma Y in the model)

Output: out/benchmark.json (parameters, targets, targeted and untargeted US moments).
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Economy, ALPHA, GAMMA, BETA, DELTA, M_SPAN

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")

RHO_US = 0.09
B = 1.03
# What GDP per worker is read as when A is solved: "wage" (benchmark) sets the model wage equal
# to gamma x GDP per worker, i.e. GDP = revenue net of the wedge; "output" sets gamma x Y/E equal
# to it, i.e. GDP = output before the wedge (a sensitivity case).
MATCH = "wage"
TARGET_EST_LT10, TARGET_EMP_GE100 = 0.73, 0.45           # RR 2008, p. 714
CHECK_EST_GE100, CHECK_EMP_LT10 = 0.026, 0.146            # RR 2008, p. 714, not targeted


def us_wage(sample):
    us = sample[sample.iso3 == "USA"].iloc[0]
    return GAMMA * us.gdp_pw_usd, us


def solve_A(w_target, rho, F, sigma_eps, sigma_s, mean_size, pi=1.0, **kw):
    """Productivity A such that the model wage equals w_target."""
    def gap(lnA):
        e = Economy(np.exp(lnA), rho, F, sigma_eps, B, sigma_s, mean_size, pi, **kw).solve()
        model_w = e.w if MATCH == "wage" else GAMMA * e.output_per_worker()
        return np.log(model_w) - np.log(w_target)
    return np.exp(brentq(gap, -30, 30, xtol=1e-10))


def solve_F(w_target, adopt_target, sigma_eps, sigma_s, mean_size):
    """Cost F such that the US model matches website use among firms with 5+ workers."""
    def gap(lnF):
        F = np.exp(lnF)
        A = solve_A(w_target, RHO_US, F, sigma_eps, sigma_s, mean_size)
        return Economy(A, RHO_US, F, sigma_eps, B, sigma_s, mean_size).solve().adoption_rate(5) - adopt_target
    return np.exp(brentq(gap, -5, 25, xtol=1e-8))


def calibrate(sigma_eps, sample, verbose=True):
    w_us, us = us_wage(sample)

    def size_residuals(x):
        sigma_s, mean_size = np.exp(x)
        F = solve_F(w_us, us["all"], sigma_eps, sigma_s, mean_size)
        A = solve_A(w_us, RHO_US, F, sigma_eps, sigma_s, mean_size)
        mom = Economy(A, RHO_US, F, sigma_eps, B, sigma_s, mean_size).solve().size_moments()
        return [np.log(mom["est_share_lt10"] / TARGET_EST_LT10), np.log(mom["emp_share_ge100"] / TARGET_EMP_GE100)]

    fit = least_squares(size_residuals, [np.log(0.3), np.log(16.0)],
                        bounds=([np.log(0.1), np.log(3.0)], [np.log(1.5), np.log(60.0)]),
                        diff_step=[2e-3, 2e-3], xtol=1e-8, ftol=1e-10)
    sigma_s, mean_size = np.exp(fit.x)
    F = solve_F(w_us, us["all"], sigma_eps, sigma_s, mean_size)
    A_us = solve_A(w_us, RHO_US, F, sigma_eps, sigma_s, mean_size)
    e = Economy(A_us, RHO_US, F, sigma_eps, B, sigma_s, mean_size).solve()
    mom, adopt = e.size_moments(), e.adoption_by_group()
    bm = dict(alpha=ALPHA, gamma=GAMMA, beta=BETA, delta=DELTA, m=M_SPAN, rho_US=RHO_US, B=B,
              B_employment_multiple=B ** (1 / M_SPAN), sigma_eps=sigma_eps, sigma_s=sigma_s, mean_size=mean_size,
              F_usd=F, F_in_US_worker_years=F / w_us, w_US=w_us, gdp_pw_usd_US=float(us.gdp_pw_usd), A_US=A_us,
              targets=dict(est_share_lt10=TARGET_EST_LT10, emp_share_ge100=TARGET_EMP_GE100,
                           website_all5=float(us["all"]), w_US=w_us),
              model_targeted=dict(est_share_lt10=mom["est_share_lt10"], emp_share_ge100=mom["emp_share_ge100"],
                                  website_all5=adopt["all5"], w=e.w),
              untargeted=dict(est_share_ge100=dict(data=CHECK_EST_GE100, model=mom["est_share_ge100"]),
                              emp_share_lt10=dict(data=CHECK_EMP_LT10, model=mom["emp_share_lt10"]),
                              website_small=dict(data=float(us.small), model=adopt["small"]),
                              website_medium=dict(data=float(us.medium), model=adopt["medium"]),
                              website_large=dict(data=float(us.large), model=adopt["large"]),
                              est_share_ge5=mom["est_share_ge5"], mean_size_ge5=mom["mean_size_ge5"]),
              size_fit_log_residuals=list(fit.fun))
    if verbose:
        print(json.dumps(bm, indent=1, default=float))
    return bm


if __name__ == "__main__":
    sample = pd.read_csv(os.path.join(DATA, "sample.csv"))
    facts = json.load(open(os.path.join(OUT, "facts.json")))
    sigma_eps = 1.0 / facts["fact2_size_slope_FE"]["slope"]
    bm = calibrate(sigma_eps, sample)
    json.dump(bm, open(os.path.join(OUT, "benchmark.json"), "w"), indent=1, default=float)
