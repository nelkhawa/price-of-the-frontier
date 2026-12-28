"""
Step 1. Build the sample from the raw downloads.  (Section 3 of the paper.)

Output: data/sample.csv, one row per economy, with
  iso3, year            economy and the year of its latest Enterprise Survey (2019 or later)
  small, medium, large  % of firms with a website, by size group (5-19, 20-99, 100+ workers)
  all                   % of firms with a website, all firms with 5+ workers
  gdp_pw_usd            GDP per worker in the survey year, current US$
                        = GDP (current US$) / [labour force x (1 - unemployment rate)]
  gdp_pw_ppp            GDP per person employed, constant 2021 PPP $ (WDI), for comparison
  gdppc_usd             GDP per capita, current US$
  rho                   Bento-Restuccia (2017) elasticity of distortions with respect to productivity
                        (missing for economies not in their sample)
  plus the country-level firm measures from the same survey year (Section 6).

Rule for the sample: the latest survey of each economy in 2019-2026 that reports
website use for all three size groups.  Earlier surveys are dropped because website
use trends up over time, so mixing years would mix the gap with the trend.
WDI values are taken in the survey year, or the nearest earlier year if missing.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RAW = os.path.join(DATA, "raw")
MIN_YEAR = 2019
SIZE_CODES = {"WB_ES_SIZE_3": "small", "WB_ES_SIZE_2": "medium", "WB_ES_SIZE_1": "large", "_T": "all"}


def es_total(name, value_name):
    """Country x year values of an Enterprise Survey indicator for all firms."""
    d = pd.read_csv(os.path.join(RAW, f"es_{name}.csv"))
    d = d[(d.COMP_BREAKDOWN_1 == "_T") & (d.COMP_BREAKDOWN_2 == "_T") & (d.COMP_BREAKDOWN_3 == "_T")]
    return d.rename(columns={"REF_AREA": "iso3", "TIME_PERIOD": "year", "OBS_VALUE": value_name})[
        ["iso3", "year", value_name]]


def wdi(ind):
    d = pd.read_csv(os.path.join(RAW, f"wdi_{ind}.csv"))
    d["year"] = d.year.astype(int)
    return d.dropna(subset=["value"])


def wdi_at(d, iso3, year):
    """Value in the survey year, else the nearest earlier year."""
    s = d[(d.iso3 == iso3) & (d.year <= year)].sort_values("year")
    return s.value.iloc[-1] if len(s) else np.nan


def main():
    # --- website use by size group ---------------------------------------------------------
    w = pd.read_csv(os.path.join(RAW, "es_website.csv"))
    w = w[(w.COMP_BREAKDOWN_1 == "_T") & (w.COMP_BREAKDOWN_3 == "_T") & w.COMP_BREAKDOWN_2.isin(SIZE_CODES)]
    w = w.pivot_table(index=["REF_AREA", "TIME_PERIOD"], columns="COMP_BREAKDOWN_2", values="OBS_VALUE").reset_index()
    w = w.rename(columns=SIZE_CODES).rename(columns={"REF_AREA": "iso3", "TIME_PERIOD": "year"})
    w["year"] = w.year.astype(int)
    w.to_csv(os.path.join(DATA, "website_all_rounds.csv"), index=False)      # every round, for the record
    d = (w[w.year >= MIN_YEAR].dropna(subset=["small", "medium", "large", "all"])
         .sort_values("year").groupby("iso3").tail(1).copy())

    # --- income per worker -------------------------------------------------------------------
    gdp, lf, ue = wdi("NY.GDP.MKTP.CD"), wdi("SL.TLF.TOTL.IN"), wdi("SL.UEM.TOTL.ZS")
    ppp, pc = wdi("SL.GDP.PCAP.EM.KD"), wdi("NY.GDP.PCAP.CD")
    rows = []
    for iso3, year in zip(d.iso3, d.year):
        g, l, u = wdi_at(gdp, iso3, year), wdi_at(lf, iso3, year), wdi_at(ue, iso3, year)
        rows.append(dict(iso3=iso3, gdp_pw_usd=g / (l * (1 - u / 100)) if np.isfinite(g * l * u) else np.nan,
                         gdp_pw_ppp=wdi_at(ppp, iso3, year), gdppc_usd=wdi_at(pc, iso3, year)))
    d = d.merge(pd.DataFrame(rows), on="iso3").dropna(subset=["gdp_pw_usd"])

    # --- distortions (Bento and Restuccia 2017) ---------------------------------------------------
    br = pd.read_csv(os.path.join(DATA, "bento_restuccia_2017", "br2017_data.csv"))[["iso3", "elas"]]
    d = d.merge(br.rename(columns={"elas": "rho"}), on="iso3", how="left")

    # --- country-level firm measures from the same survey ------------------------------------
    for name in ["pct_firms_formal_training", "manager_experience_years", "management_practices_index",
                 "pct_firms_exporting_direct", "pct_firms_foreign_inputs", "pct_firms_bank_loan"]:
        e = es_total(name, name)
        e["year"] = e.year.astype(int)
        d = d.merge(e, on=["iso3", "year"], how="left")

    d = d.sort_values("gdp_pw_usd").reset_index(drop=True)
    d.to_csv(os.path.join(DATA, "sample.csv"), index=False)
    print(f"{len(d)} economies, surveys {d.year.min()}-{d.year.max()}, {d.rho.notna().sum()} with a Bento-Restuccia elasticity")
    print(d[d.iso3 == "USA"].T)


if __name__ == "__main__":
    main()
