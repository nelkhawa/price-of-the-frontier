"""
Run everything, in order.   python3 run_all.py [--no-download]

  0 download_data.py      public inputs from Data360 and WDI       -> data/raw/
  1 build_sample.py       the 162-economy sample                     -> data/sample.csv
  2 facts.py              Facts 1-3                                  -> out/facts.json
  3 calibrate.py          US benchmark                               -> out/benchmark.json
  4 experiments.py        test, experiments, sensitivity, bootstrap  -> out/countries*.csv, results.json, sensitivity.csv
  5 barrier_correlates.py what the barrier moves with                -> out/barrier_correlates.*
  6 figures.py            paper/fig/*.pdf
  7 tables.py             paper/tables/*.tex
Needs Python 3 with numpy, pandas, scipy, statsmodels, matplotlib, requests (requirements.txt).
Step 4 takes about 20 minutes (nine calibrations and a 2,000-draw bootstrap); the rest under a minute.
"""
import subprocess, sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
steps = ["download_data.py", "build_sample.py", "facts.py", "calibrate.py", "experiments.py",
         "barrier_correlates.py", "figures.py", "tables.py", "paper_numbers.py"]
if "--no-download" in sys.argv:
    steps = steps[1:]
for s in steps:
    t = time.time(); print(f"=== {s}", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, s)], check=True)
    print(f"=== {s} done in {time.time()-t:.0f}s", flush=True)
