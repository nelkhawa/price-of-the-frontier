# The Price of the Frontier: Why Firms in Poor Countries Adopt Less Digital Technology

Nour Elkhawass, University of Toronto, December 2026. [Read the paper (PDF)](paper/main.pdf).

This paper asks how much of the digital technology adoption gap between rich and poor countries can be explained by differences in aggregate productivity, and how much more by size-dependent distortions. Using website ownership as a measure of adoption across 162 economies, it documents that adoption rises at similar rates with firm size within economies and with income across economies. It then develops a model of heterogeneous firms in which the gains from adoption are proportional to a firm's wage bill, while the fixed cost of adoption is set at a common world price. Varying only aggregate productivity and distortions across economies, the calibrated model accounts for 85% of the observed adoption gap between the poorest quartile of economies and the United States. The wage channel alone accounts for 73% of the gap, and distortions alone for 5%.

## How to reproduce

Python 3.10 or later:

```bash
pip install -r code/requirements.txt
python code/run_all.py                 # downloads the public data again, then runs everything (about 25 minutes)
python code/run_all.py --no-download   # uses the data already in data/raw (about 22 minutes)
```

This builds `data/sample.csv`, writes the results to a new `out/` folder, and regenerates the paper's figures and tables. `out/numbers.md` lists the numbers quoted in the paper and the file each comes from. The World Bank revises its series, so a fresh download can change some results slightly. See [`code/README.md`](code/README.md) for what each script does.

To compile the paper (needs the `chicago` BibTeX style, included in full TeX Live):

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Contents

| Folder | Contents |
|---|---|
| `code/` | Python scripts, run in order by `run_all.py` |
| `data/` | Country-level aggregates only |
| `paper/` | LaTeX source, tables, figures, bibliography and PDF |

## Data

**Firm-level survey data are not redistributed here, and are not needed to run the code.** The repository contains only country-level aggregates, some broken down by firm size or sector:

- World Bank Enterprise Surveys indicators, from the World Bank Data360 API
- World Development Indicators, from the World Bank API
- The country-level file from the replication package of Bento and Restuccia (2017), [openICPSR 116406](https://doi.org/10.3886/E116406V1)

To request the underlying firm-level data, go to the source:

- **World Bank Enterprise Surveys:** register at [login.enterprisesurveys.org](https://login.enterprisesurveys.org)
- **Firm-level Adoption of Technology (FAT) surveys**, cited in the paper but not used in the code: search for "Firm Adoption of Technology" in the [World Bank Microdata Library](https://microdata.worldbank.org/)

## Licence

[MIT](LICENSE), for the code and original material in this repository. Third-party data in `data/` remain under the terms of their original providers.
