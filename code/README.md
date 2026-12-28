# Replication code for "The Price of the Frontier"

Nour Elkhawass, ECO2120, University of Toronto, December 2026.

Everything in the paper is produced by nine short Python scripts, run in order by
`run_all.py`. No step needs a login. Inputs are the public World Bank APIs and one
file copied from the Bento and Restuccia (2017) replication package (see
`../data/bento_restuccia_2017/README.md`).

## How to run

```bash
pip install -r requirements.txt
python3 run_all.py              # downloads the data again, then runs everything (about 25 minutes)
python3 run_all.py --no-download  # uses the data already in ../data/raw (about 22 minutes)
```

Step 4 (`experiments.py`) takes about 20 minutes because it recalibrates the model nine
times and runs a 2,000-draw bootstrap. Every other step takes under a minute.

## What each script does

| Step | Script | Reads | Writes |
|---|---|---|---|
| 0 | `download_data.py` | Data360 API (Enterprise Surveys) and WDI API | `data/raw/*.csv`, `data/raw/DOWNLOAD_LOG.txt` |
| 1 | `build_sample.py` | `data/raw/`, `data/bento_restuccia_2017/br2017_data.csv` | `data/sample.csv` (162 economies), `data/website_all_rounds.csv` |
| 2 | `facts.py` | `data/sample.csv` | `out/facts.json` (Facts 1 to 3, Table 1, probit regressions) |
| 3 | `calibrate.py` | `data/sample.csv`, `out/facts.json` | `out/benchmark.json` (US calibration, Tables 2 and 3) |
| 4 | `experiments.py` | the above | `out/countries.csv`, `out/countries_all162.csv`, `out/results.json`, `out/sensitivity.csv` (Tables 4, 5, 6, 8) |
| 5 | `barrier_correlates.py` | `out/countries.csv`, `data/sample.csv` | `out/barrier_correlates.json`, `.csv` (Table 7) |
| 6 | `figures.py` | `out/` | `paper/fig/fig1_facts` to `fig5_sensitivity` (.pdf and .png) |
| 7 | `tables.py` | `out/` | `paper/tables/*.tex` |
| 8 | `paper_numbers.py` | `out/` | `out/numbers.md`, every number quoted in the paper, in one place |

`model.py` holds the model itself (class `Economy`). Its docstring derives the adoption rule
used in the paper. It is imported by steps 3 and 4 and is not run on its own.

## Where a number in the paper comes from

Open `out/numbers.md`. It lists every number in the paper with the file it is read from.
Table files in `paper/tables/` are generated and should not be edited by hand.

## Data

- Website use by firm size: World Bank Enterprise Surveys indicator `WB_ES_T_T5`
  (percent of firms having their own website), pulled from the Data360 API
  (`data360api.worldbank.org`, dataset `WB_ES`), with the size breakdown
  `WB_ES_SIZE_3` (5 to 19 workers), `WB_ES_SIZE_2` (20 to 99), `WB_ES_SIZE_1` (100 or more).
  The six firm-level correlates in Table 7 come from the same dataset
  (`BREADY_WK1`, `WK8`, `MGMT1`, `FIN14`, `TR16`, `TR21`; definitions in the
  Enterprise Surveys Indicator Description document, noted in `download_data.py`).
- GDP per worker: WDI `NY.GDP.MKTP.CD` divided by `SL.TLF.TOTL.IN` times one minus
  `SL.UEM.TOTL.ZS` (all from `api.worldbank.org`).
- Distortion elasticities: Bento and Restuccia (2017), openICPSR 116406, column `elas`.
- The series were first accessed in November 2026, the access date cited in the paper. The files in
  `data/raw/` were downloaded on 25 and 26 December 2026 for this replication folder;
  `data/raw/DOWNLOAD_LOG.txt` records the calls.
  If the World Bank revises a series, re-running step 0 can move the third decimal of some numbers.

## Compiling the paper

```bash
cd ../paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

`main.tex` inputs `sections/*.tex`, `tables/*.tex` and `fig/*.pdf`. Only standard packages
are used (geometry, setspace, amsmath, graphicx, booktabs, caption, subcaption, natbib, hyperref).
