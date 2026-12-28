"""
The model.  (Section 4 of the paper.)

One period of the steady state of a Restuccia-Rogerson (2008) economy with
heterogeneous establishments, to which two things are added:

  1. a revenue wedge that rises with productivity,  1 - tau(s) = s^(-rho)
     (the "correlated distortions" of Restuccia-Rogerson 2008; the power form
     is Bento-Restuccia 2017, p. 279, and Ayerst 2025, eq. 8);
  2. a binary technology-adoption choice at a fixed cost (Chen 2020): a firm
     that pays  pi * F * exp(eps)  units of goods raises its productivity from
     A*s to B*A*s.  eps ~ N(0, sigma_eps^2) is an idiosyncratic cost draw
     (Chen 2020, Appendix C.5 uses the same log-normal heterogeneity).
     F is the world cost of the technology, pi > 0 a country-specific
     barrier that multiplies it (Parente-Prescott 1994; Ayerst 2025).

Establishment technology:  y = A s k^alpha n^gamma,  alpha + gamma < 1.
Capital is rented at  r = 1/beta - 1 + delta  (steady state of the growth model).
A mass M of establishments hires a fixed labour supply E; the wage w clears
the labour market.  There is no entry margin: M and E are parameters.

Static profit of an establishment with productivity s that keeps the share
(1-tau(s)) of its revenue:

    Pi(s)  = max_{k,n} (1-tau(s)) A s k^alpha n^gamma - r k - w n
           = m * R(s),            m = 1 - alpha - gamma,
    R(s)   = [ (1-tau(s)) A s (alpha/r)^alpha (gamma/w)^gamma ]^(1/m)   (after-wedge revenue)
    n(s)   = gamma R(s) / w,      k(s) = alpha R(s) / r.

Adoption multiplies A s by B, hence R, n, k and Pi by B^(1/m).  A firm adopts iff

    (B^(1/m) - 1) Pi(s)  >=  pi F exp(eps)
    <=>  ln w + ln n(s)  >=  ln c + eps,     c = gamma pi F / (m (B^(1/m) - 1)),

so the adoption probability of a firm with n workers is
    p(n) = Phi( (ln w + ln n - ln c) / sigma_eps ).

Units: n in workers, w and F in US dollars per year.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

# Restuccia and Rogerson (2008), Table 1, p. 714
ALPHA, GAMMA, BETA, DELTA = 0.283, 0.567, 0.96, 0.08
M_SPAN = 1.0 - ALPHA - GAMMA          # 0.15: the share of revenue that is profit
R_RENTAL = 1.0 / BETA - 1.0 + DELTA   # steady-state rental rate of capital

# Enterprise Survey size groups: small 5-19, medium 20-99, large 100+ workers
SIZE_GROUPS = {"small": (5, 20), "medium": (20, 100), "large": (100, np.inf), "all5": (5, np.inf)}


def lognormal_grid(sigma_s, n_points=6000):
    """Equally weighted quantile grid of s ~ lognormal(0, sigma_s^2)."""
    q = (np.arange(n_points) + 0.5) / n_points
    return np.exp(sigma_s * norm.ppf(q))


class Economy:
    """One economy. Solve with .solve(); then read .w, .n, .p and the moments."""

    def __init__(self, A, rho, F, sigma_eps, B, sigma_s, mean_size, pi=1.0,
                 labour_cost_share=0.0, w_ref=None, n_points=6000):
        """
        A           aggregate productivity
        rho         elasticity of the revenue wedge to productivity, 1-tau(s) = s^-rho
        F           adoption cost in the benchmark economy (US dollars per year)
        sigma_eps   dispersion of the log cost draw
        B           productivity multiple of an adopter
        sigma_s     dispersion of log establishment productivity
        mean_size   workers per establishment, E/M  (M is normalised to 1)
        pi          country barrier multiplying the cost (1 in the benchmark)
        labour_cost_share   share of the cost that is a fixed number of LOCAL workers rather
                    than goods at world prices; 0 = Chen (2020), the paper's benchmark.
                    If > 0, that part of the cost scales with w / w_ref.
        """
        self.A, self.rho, self.F, self.sigma_eps, self.B = A, rho, F, sigma_eps, B
        self.sigma_s, self.mean_size, self.pi = sigma_s, mean_size, pi
        self.labour_cost_share, self.w_ref = labour_cost_share, w_ref
        self.s = lognormal_grid(sigma_s, n_points)
        self.Bm = B ** (1.0 / M_SPAN)       # employment and revenue multiple of an adopter
        self.M, self.E = 1.0, mean_size

    # ---- establishments at a given wage -------------------------------------------------
    def cost(self, w):
        """Adoption cost faced by a firm in this economy, in dollars."""
        if self.labour_cost_share == 0.0:
            return self.pi * self.F
        return self.pi * self.F * ((1 - self.labour_cost_share) + self.labour_cost_share * w / self.w_ref)

    def firms(self, w):
        s = self.s
        keep = s ** (-self.rho)                                   # 1 - tau(s)
        R = (keep * self.A * s * (ALPHA / R_RENTAL) ** ALPHA * (GAMMA / w) ** GAMMA) ** (1.0 / M_SPAN)
        n = GAMMA * R / w
        gain = (self.Bm - 1.0) * M_SPAN * R                        # (B^(1/m)-1) * profit
        p = norm.cdf((np.log(gain) - np.log(self.cost(w))) / self.sigma_eps)
        return dict(n=n, R=R, p=p, keep=keep)

    def excess_labour_demand(self, w):
        f = self.firms(w)
        demand = self.M * np.mean(f["n"] * (1.0 + f["p"] * (self.Bm - 1.0)))
        return demand - self.E

    def solve(self):
        g = lambda lw: self.excess_labour_demand(np.exp(lw))
        lo, hi = -5.0, 20.0
        while g(lo) < 0: lo -= 5.0
        while g(hi) > 0: hi += 5.0
        self.w = np.exp(brentq(g, lo, hi, xtol=1e-12, maxiter=500))
        f = self.firms(self.w)
        self.n, self.p, self.R = f["n"], f["p"], f["R"]
        return self

    # ---- moments ----------------------------------------------------------------------
    def _population(self):
        """Each grid point splits into a non-adopter (size n, weight 1-p) and an adopter
        (size Bm*n, weight p)."""
        sizes = np.concatenate([self.n, self.Bm * self.n])
        weights = np.concatenate([1.0 - self.p, self.p]) / len(self.s)
        adopter = np.concatenate([np.zeros_like(self.p), np.ones_like(self.p)])
        return sizes, weights, adopter

    def adoption_rate(self, lo=5, hi=np.inf):
        """Share of establishments with lo <= workers < hi that adopt (in percent)."""
        sizes, weights, adopter = self._population()
        m = (sizes >= lo) & (sizes < hi)
        return 100.0 * (weights[m] * adopter[m]).sum() / max(weights[m].sum(), 1e-300)

    def adoption_by_group(self):
        return {g: self.adoption_rate(lo, hi) for g, (lo, hi) in SIZE_GROUPS.items()}

    def group_moments(self):
        """Share of 5+ establishments in each size group, and mean workers per establishment in it."""
        sizes, weights, _ = self._population()
        out = {}
        tot = weights[sizes >= 5].sum()
        for g, (lo, hi) in SIZE_GROUPS.items():
            m = (sizes >= lo) & (sizes < hi)
            out[f"share_{g}"] = 100.0 * weights[m].sum() / tot
            out[f"meansize_{g}"] = (weights[m] * sizes[m]).sum() / max(weights[m].sum(), 1e-300)
        return out

    def p_at_size(self, n):
        """Adoption probability of an establishment with n workers before adoption (percent):
        the adoption rule with gain = (Bm - 1) m w n / gamma."""
        gain = (self.Bm - 1.0) * M_SPAN * self.w * n / GAMMA
        return 100.0 * norm.cdf((np.log(gain) - np.log(self.cost(self.w))) / self.sigma_eps)

    def adoption_by_pre_group(self):
        """Adoption rate by size group when establishments are grouped by their size BEFORE
        adoption, n(s), rather than by observed size (adopters are Bm times larger)."""
        out = {}
        for g, (lo, hi) in SIZE_GROUPS.items():
            m = (self.n >= lo) & (self.n < hi)
            out[g] = 100.0 * self.p[m].mean() if m.any() else np.nan
        return out

    def measured_rho(self):
        """The elasticity of distortions an observer would measure on productivity AFTER
        adoption, as Bento and Restuccia (2017) measure it on data: the slope of -ln(1-tau)
        on log measured productivity, A s B^(adopt), across establishments. The true
        elasticity is rho; adoption raises an adopter's measured productivity by ln B."""
        ln_s = np.log(self.s)
        x = np.concatenate([ln_s, ln_s + np.log(self.B)])
        y = np.concatenate([self.rho * ln_s, self.rho * ln_s])
        _, weights, _ = self._population()
        xm, ym = (weights * x).sum() / weights.sum(), (weights * y).sum() / weights.sum()
        return float((weights * (x - xm) * (y - ym)).sum() / (weights * (x - xm) ** 2).sum())

    def net_revenue_share(self):
        """Revenue net of the wedge over output before the wedge (the wage bill is gamma times
        net revenue, so this is the gap between the two readings of GDP per worker)."""
        f = self.firms(self.w)
        tot = 1.0 + f["p"] * (self.Bm - 1.0)
        return float((f["R"] * tot).sum() / (f["R"] / f["keep"] * tot).sum())

    def output_per_worker(self):
        """Output before the wedge per worker, Y/E. The wage bill is gamma times revenue net of the
        wedge, so w = gamma * (net revenue per worker); Y/E exceeds that by 1/(average keep)."""
        f = self.firms(self.w)
        y = f["R"] / f["keep"] * (1.0 + f["p"] * (self.Bm - 1.0))
        return self.M * np.mean(y) / self.E

    def size_moments(self):
        """Establishment and employment shares used in the calibration (RR 2008, p. 713)."""
        sizes, weights, _ = self._population()
        emp = weights * sizes
        return dict(est_share_lt10=weights[sizes < 10].sum() / weights.sum(),
                    emp_share_ge100=emp[sizes >= 100].sum() / emp.sum(),
                    est_share_ge100=weights[sizes >= 100].sum() / weights.sum(),
                    emp_share_lt10=emp[sizes < 10].sum() / emp.sum(),
                    est_share_ge5=weights[sizes >= 5].sum() / weights.sum(),
                    mean_size_ge5=emp[sizes >= 5].sum() / weights[sizes >= 5].sum())
