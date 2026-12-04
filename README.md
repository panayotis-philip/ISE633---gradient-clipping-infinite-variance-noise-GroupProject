# Reliability of Gradient Clipping under Infinite-Variance Noise

This ISE 633 project asks whether capping stochastic gradient norms reduces
large optimization errors under heavy-tailed noise. We compare last-iterate SGD,
averaged SGD, and averaged SGD with fixed or increasing clipping on a synthetic
quadratic and on hourly Bike Sharing ridge regression. The infinite-variance
settings add independent Student t noise with 1.5 degrees of freedom to the
sampled gradients.

We measure the 95th-percentile training gap and failures above a preset tolerance.
Both clipping rules reduced large training gaps under infinite variance. Fixed
clipping gave the lowest p95 on the quadratic, and increasing clipping gave the
lowest p95 and median peak-hour prediction error among the SGD methods on Bike
Sharing. The figures used in the report are in [`plots/`](plots/).

## Run the experiments

Run these commands from the repository root. The original runs used Python 3.9.6.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Synthetic quadratic

Run the pilot and threshold sweep before the final comparison. The final script
reads the threshold sweep summary to select the clipping caps.

```sh
.venv/bin/python experiment.py
.venv/bin/python experiment.py --thresholds 1 5 20 --seed 1633
.venv/bin/python final_synthetic.py
```

### Bike Sharing

Download the UCI Bike Sharing archive, then run the injected gradient-noise
benchmark and the separate training-label overcount experiment.

```sh
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip' -o data/bike-sharing.zip
.venv/bin/python bike_infinite_variance.py
.venv/bin/python bike_sharing.py
```

The scripts write new results under `results/`. Use `--out` with a fresh
directory for reruns of the final synthetic or Bike Sharing experiments.

