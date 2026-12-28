"""
Step 0. Download the public inputs.

Everything this paper uses, except the Bento and Restuccia (2017) replication
data, comes from two public APIs:

  * World Bank Data360 (dataset WB_ES, the Enterprise Surveys country indicators)
      - WB_ES_T_T5  "Percent of firms having their own website", total and by firm size
        (COMP_BREAKDOWN_2: WB_ES_SIZE_3 = small 5-19, WB_ES_SIZE_2 = medium 20-99,
         WB_ES_SIZE_1 = large 100+; checked against enterprisesurveys.org, Kenya 2018)
      - a few country-level firm measures used in Section 6 (training, credit, exporting, ...)
  * World Bank WDI (api.worldbank.org/v2)
      - NY.GDP.MKTP.CD   GDP, current US$
      - SL.TLF.TOTL.IN   labour force, total
      - SL.UEM.TOTL.ZS   unemployment, % of labour force (ILO modelled)
      - NY.GDP.PCAP.CD   GDP per capita, current US$
      - SL.GDP.PCAP.EM.KD  GDP per person employed, constant 2021 PPP $

The raw downloads are written to data/raw/ as CSV, with the download date in
data/raw/DOWNLOAD_LOG.txt. Step 1 (build_sample.py) turns them into the sample.
Run:  python3 download_data.py
"""
import csv, datetime, json, os, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
os.makedirs(RAW, exist_ok=True)

D360 = "https://data360api.worldbank.org/data360/data"
WDI = "https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&per_page=20000&date=2000:2026&page={page}"

ES_INDICATORS = {
    "WB_ES_T_T5": "website",
    # country-level firm measures (all firms, same surveys) used as correlates of the barrier.
    # Codes checked against the Enterprise Surveys "Indicator Description" document
    # (enterprisesurveys.org/content/dam/enterprisesurveys/documents/methodology/Indicator-Description.pdf):
    #   BREADY_WK1  percent of firms offering formal training
    #   WK8         top manager's years of experience in the sector
    #   MGMT1       management practices index (medium and large firms)
    #   TR16        percent of firms exporting directly at least 10% of sales
    #   TR21        percent of firms using material inputs and/or supplies of foreign origin
    #   FIN14       percent of firms with a bank loan or line of credit
    "WB_ES_T_BREADY_WK1": "pct_firms_formal_training",
    "WB_ES_T_WK8": "manager_experience_years",
    "WB_ES_T_MGMT1": "management_practices_index",
    "WB_ES_T_TR16": "pct_firms_exporting_direct",
    "WB_ES_T_TR21": "pct_firms_foreign_inputs",
    "WB_ES_T_FIN14": "pct_firms_bank_loan",
}
WDI_INDICATORS = ["NY.GDP.MKTP.CD", "SL.TLF.TOTL.IN", "SL.UEM.TOTL.ZS", "NY.GDP.PCAP.CD",
                  "SL.GDP.PCAP.EM.KD"]


def get(url, params=None, tries=5):
    for t in range(tries):
        try:
            r = requests.get(url, params=params, timeout=180)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa
            print("  retry", t + 1, e, file=sys.stderr)
            time.sleep(3 * (t + 1))
    raise RuntimeError("download failed: " + url)


def download_es(indicator, name):
    rows, skip = [], 0
    while True:
        j = get(D360, dict(DATABASE_ID="WB_ES", INDICATOR=indicator, skip=skip))
        rows += j["value"]
        skip += len(j["value"])
        if not j["value"] or skip >= j["count"]:
            break
    keep = ["REF_AREA", "INDICATOR", "COMP_BREAKDOWN_1", "COMP_BREAKDOWN_2", "COMP_BREAKDOWN_3",
            "TIME_PERIOD", "OBS_VALUE"]
    path = os.path.join(RAW, f"es_{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(keep)
        for r in rows:
            w.writerow([r.get(k) for k in keep])
    print(f"{indicator:22s} -> {path}  ({len(rows)} rows)")
    return len(rows)


def download_wdi(ind):
    rows, page = [], 1
    while True:
        j = get(WDI.format(ind=ind, page=page))
        meta, data = j[0], j[1]
        rows += [(d["countryiso3code"], d["date"], d["value"]) for d in data if d["countryiso3code"]]
        if page >= meta["pages"]:
            break
        page += 1
    path = os.path.join(RAW, f"wdi_{ind}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["iso3", "year", "value"]); w.writerows(rows)
    print(f"{ind:22s} -> {path}  ({len(rows)} rows)")
    return len(rows)


if __name__ == "__main__":
    log = {"date": datetime.date.today().isoformat(), "rows": {}}
    for ind, name in ES_INDICATORS.items():
        log["rows"][ind] = download_es(ind, name)
    for ind in WDI_INDICATORS:
        log["rows"][ind] = download_wdi(ind)
    with open(os.path.join(RAW, "DOWNLOAD_LOG.txt"), "w") as f:
        f.write(json.dumps(log, indent=1))
    print("done")
