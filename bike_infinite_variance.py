"""Compare gradient clipping on clean Bike Sharing ridge with infinite-variance noise."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import binomtest, f

from bike_sharing import (
    CLIP_QUANTILE, PEAK_QUANTILE, RIDGE, STEP_MULTIPLIERS,
    clean_ridge_setup, fit_sgd, load_design, prediction_errors,
)
from experiment import COLORS, METHODS, ROOT, sample_noise, write_csv

import matplotlib.pyplot as plt

TUNING_RUNS = 100
EVALUATION_RUNS = 250
TUNING_SEED = 6633
EVALUATION_SEED = 7633
DEGREES_OF_FREEDOM = 1.5
FAILURE_FRACTION = 0.05


def objective_gaps(weights, reference, hessian):
    difference = weights - reference
    return np.einsum("...d,de,...e->...", difference, hessian, difference) / 2


def run_noisy_sgd(design, labels, penalty, protocol, size, seed, step_sizes):
    index_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
    steps = protocol["gradient_evaluations"]
    order = np.random.default_rng(index_seed).integers(
        len(labels), size=(steps, size), dtype=np.int32
    )
    rng = np.random.default_rng(noise_seed)
    noise_draws = (
        sample_noise(rng, size, design.shape[1], protocol["noise"]) for _ in range(steps)
    )
    return fit_sgd(
        design, np.broadcast_to(labels, (size, len(labels))), order, penalty, step_sizes,
        protocol["initial_threshold"], protocol["decay_scale"], noise_draws=noise_draws
    )


def tune(design, labels, penalty, hessian, reference, protocol):
    rows = []
    for step in protocol["step_grid"]:
        weights, _ = run_noisy_sgd(
            design, labels, penalty, protocol, TUNING_RUNS, TUNING_SEED, (step,) * 3
        )
        gaps = objective_gaps(weights[1:], reference, hessian)
        median, p95 = np.quantile(gaps, [.5, .95], axis=-1, method="higher")
        for method, typical, tail in zip(METHODS[1:], median, p95):
            rows.append(dict(method=method, initial_step_size=step,
                             median_gap=float(typical), p95_gap=float(tail)))
    selected = {}
    for method in METHODS[1:]:
        winner = min((row for row in rows if row["method"] == method),
                     key=lambda row: (row["p95_gap"], row["median_gap"], row["initial_step_size"]))
        selected[method] = winner["initial_step_size"]
    selected[METHODS[0]] = selected[METHODS[1]]
    return selected, rows


def evaluate(output, protocol, weights, clipping, reference, hessian, test_design, test_counts,
             preprocessing):
    gaps = objective_gaps(weights, reference, hessian)
    errors = prediction_errors(weights, test_design, test_counts, preprocessing)
    peak = test_counts >= protocol["peak_cutoff"]
    overall_rmse = np.sqrt(np.mean(errors**2, axis=-1))
    peak_rmse = np.sqrt(np.mean(errors[..., peak]**2, axis=-1))
    failed = gaps > protocol["failure_tolerance"]
    raw_rows, summary = [], []
    for index, method in enumerate(METHODS):
        for run, gap in enumerate(gaps[index]):
            raw_rows.append(dict(
                method=method, run=run, seed=protocol["evaluation_seed"], gap=float(gap),
                failed=bool(failed[index, run]), test_rmse=float(overall_rmse[index, run]),
                peak_rmse=float(peak_rmse[index, run]), clipping_fraction=float(clipping[index, run]),
            ))
        count = int(failed[index].sum())
        runs = gaps.shape[1]
        interval = binomtest(count, runs).proportion_ci(confidence_level=.95, method="exact")
        median, p95 = np.quantile(gaps[index], [.5, .95], method="higher")
        summary.append(dict(
            method=method, runs=runs, median_gap=float(median), p95_gap=float(p95),
            failures=count, failure_rate=count / runs, failure_ci_low=interval.low,
            failure_ci_high=interval.high, median_test_rmse=float(np.median(overall_rmse[index])),
            median_peak_rmse=float(np.median(peak_rmse[index])),
            mean_clipping_fraction=float(clipping[index].mean()),
        ))
    ref_error = prediction_errors(reference[None, None], test_design, test_counts, preprocessing)[0, 0]
    benchmark = dict(test_rmse=float(np.sqrt(np.mean(ref_error**2))),
                     peak_rmse=float(np.sqrt(np.mean(ref_error[peak]**2))),
                     peak_test_hours=int(peak.sum()))
    write_csv(output / "runs.csv", raw_rows)
    write_csv(output / "summary.csv", summary)
    np.savez_compressed(output / "models.npz", weights=weights, exact_ridge=reference)
    (output / "exact_ridge.json").write_text(json.dumps(benchmark, indent=2) + "\n")
    return summary


def plot_tail(output):
    protocol = json.loads((output / "protocol.json").read_text())
    with (output / "runs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    all_gaps = [float(row["gap"]) for row in rows]
    lower, upper = .85 * min(all_gaps), 1.08 * max(all_gaps)
    labels = ("SGD, last iterate", "Averaged SGD", "Fixed clipping", "Increasing clipping")
    figure, axis = plt.subplots(figsize=(8.4, 3.2), layout="constrained")
    for method, label, color, style in zip(METHODS, labels, COLORS, (":", "--", "-", "-.")):
        gaps, counts = np.unique(
            [float(row["gap"]) for row in rows if row["method"] == method], return_counts=True
        )
        tail = 1 - np.cumsum(counts) / counts.sum()
        axis.step(np.r_[lower, gaps, upper], np.r_[1, tail, 0], where="post",
                  label=label, color=color, linestyle=style, linewidth=2)
    axis.axvline(protocol["failure_tolerance"], color="#666666", linestyle=":",
                 label="Failure tolerance")
    axis.axhline(.05, color="#999999", linestyle="--", linewidth=.9)
    axis.set_xscale("log")
    axis.set_xlabel("Final training gap to exact ridge")
    axis.set_ylabel("Empirical fraction above gap")
    axis.set_ylim(-.015, 1.035)
    axis.grid(axis="y", color="#e1e1e1")
    axis.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    figure.savefig(output / "gap_tail.png", dpi=240)
    plt.close(figure)


def run(output, data_path):
    design, counts, _, train_size, test_start, preprocessing = load_design(data_path)
    train = design[:train_size]
    labels, penalty, hessian, reference, clean_norms = clean_ridge_setup(
        train, counts[:train_size], preprocessing
    )
    steps = 2 * train_size
    median_clean_norm = float(np.median(clean_norms))
    t_median = np.sqrt(f.ppf(.5, design.shape[1], DEGREES_OF_FREEDOM))
    initial_gap = float(objective_gaps(np.zeros_like(reference), reference, hessian))
    max_smoothness = float(np.max(np.sum(train**2, axis=1)) + RIDGE)
    protocol = dict(
        data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        training_rows=train_size, validation_rows=test_start-train_size,
        test_rows=len(counts)-test_start, ridge_penalty=RIDGE, preprocessing=preprocessing,
        noise=dict(df=DEGREES_OF_FREEDOM, scale=float(median_clean_norm / t_median)),
        noise_normalization="Median noise norm equals the median clean sample-gradient norm at exact ridge",
        median_clean_gradient_norm=median_clean_norm,
        tuning_seed=TUNING_SEED, evaluation_seed=EVALUATION_SEED,
        tuning_runs=TUNING_RUNS, evaluation_runs=EVALUATION_RUNS, gradient_evaluations=steps,
        step_rule="eta0 / sqrt(1 + t / decay_scale)", decay_scale=steps / 20,
        step_grid=[factor / max_smoothness for factor in STEP_MULTIPLIERS],
        step_selection="Lowest tuning p95 training gap, then median, then smaller step size",
        initial_threshold=float(np.quantile(clean_norms, CLIP_QUANTILE, method="higher")),
        threshold_rule="Fixed C0 or increasing C0 * sqrt(1 + t / decay_scale)",
        pairing="Independent sample-index and noise streams, shared across methods and tuning candidates",
        averaging="Uniform average of pre-update iterates, unprojected updates",
        initial_gap=initial_gap, failure_tolerance=FAILURE_FRACTION * initial_gap,
        failure_definition="Failure to remove 95% of the initial objective gap",
        peak_cutoff=int(np.quantile(counts[:train_size], PEAK_QUANTILE, method="higher")),
        python=platform.python_version(), numpy=np.__version__,
    )
    print("Tuning step sizes on fresh paired optimization runs.", flush=True)
    selected, scores = tune(train, labels, penalty, hessian, reference, protocol)
    protocol["selected_initial_steps"] = selected
    write_csv(output / "tuning.csv", scores)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    print("Settings frozen. Evaluating 250 fresh paired runs.", flush=True)
    weights, clipping = run_noisy_sgd(
        train, labels, penalty, protocol, EVALUATION_RUNS, EVALUATION_SEED,
        [selected[method] for method in METHODS[1:]]
    )
    return evaluate(output, protocol, weights, clipping, reference, hessian,
                    design[test_start:], counts[test_start:], preprocessing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "bike-sharing.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "bike_infinite_variance")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    output = args.out.resolve()
    if args.plot_only:
        plot_tail(output)
        return
    if output.exists():
        parser.error("the destination already exists. Use --out with a new directory for a rerun")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bike-noise-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        summary = run(staged, args.data)
        plot_tail(staged)
        staged.rename(output)
    for row in summary:
        print(f"{row['method']:29} p95={row['p95_gap']:.5g} "
              f"failures={row['failures']}/{row['runs']} peak RMSE={row['median_peak_rmse']:.2f}")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
