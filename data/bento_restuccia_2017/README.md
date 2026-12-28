# Bento and Restuccia (2017) replication data

`br2017_data.csv` is the country file from the replication package of
Bento, P. and D. Restuccia (2017), "Misallocation, Establishment Size, and
Productivity", American Economic Journal: Macroeconomics 9(3), 267-303,
openICPSR project 116406 (https://doi.org/10.3886/E116406V1).

Columns used in this paper:
- `iso3`      ISO3 country code
- `elas`      the productivity elasticity of distortions (their gamma, this paper's rho),
              estimated from World Bank Enterprise Survey microdata by regressing the log
              distortion on log establishment productivity (BR 2017, Section III and
              footnotes 50-54); 93 countries. The US value 0.09 is taken from
              Hsieh and Klenow (2014), as BR 2017 state on p. 296.
- `gdp_cap`   GDP per capita used in their Figures 5-6 (63 countries have both `elas` and `gdp_cap`)
- `emp`       average establishment size in manufacturing (their Figure 6)

The file is included unchanged so that the paper can be replicated without
registering at openICPSR. It is the only input that is not re-downloaded by
`code/download_data.py`.
