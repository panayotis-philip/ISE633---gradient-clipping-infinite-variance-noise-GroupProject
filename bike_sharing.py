"""Compare clipped SGD on clean and overcounted UCI Bike Sharing labels."""

import argparse
import csv
import hashlib
import json
import platform
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from experiment import COLORS, METHODS, ROOT, clip_rows, write_csv

import matplotlib.pyplot as plt

DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip"
VALIDATION_START = "2012-05-01"
TEST_START = "2012-09-01"
RIDGE = 0.001
CORRUPTION_FRACTION = 0.05
CORRUPTION_SCALE = 5
PEAK_QUANTILE = 0.90
CLIP_QUANTILE = 0.90
STEP_MULTIPLIERS = (0.25, 0.5, 1.0)
TUNING_SEEDS = tuple(range(4633, 4636))
EVALUATION_SEEDS = tuple(range(5633, 5643))
CONDITIONS = ("Clean", "5% overcounted")
OUTPUTS = (*METHODS, "Exact ridge")


def load_design(path):
    with ZipFile(path) as archive:
        with TextIOWrapper(archive.open("hour.csv"), encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: (row["dteday"], int(row["hr"])))
    hours = np.array([int(row["hr"]) for row in rows])
    dates = np.array([row["dteday"] for row in rows], dtype="datetime64[h]")
    timestamp = dates + hours.astype("timedelta64[h]")
    if len(np.unique(timestamp)) != len(rows):
        raise ValueError("Expected one record per observed date and hour")
    train_size = int(np.searchsorted(timestamp, np.datetime64(VALIDATION_START)))
    validation_stop = int(np.searchsorted(timestamp, np.datetime64(TEST_START)))
    if not 0 < train_size < validation_stop < len(rows):
        raise ValueError("The dataset must cover all three chronological splits")

    # Explicit predictors exclude both components of the total rental count.
    numerical_names = ("yr", "temp", "hum", "windspeed")
    numerical = np.array([[float(row[name]) for name in numerical_names] for row in rows])
    center = numerical[:train_size].mean(axis=0)
    scale = numerical[:train_size].std(axis=0)
    scale[scale == 0] = 1
    columns = [np.ones((len(rows), 1)), (numerical - center) / scale]
    feature_names = ["intercept", *numerical_names]
    working_day = np.array([int(row["workingday"]) for row in rows])
    categorical = {
        "hour_by_workingday": 24 * working_day + hours,
        "month": np.array([int(row["mnth"]) for row in rows]),
        "weather": np.array([int(row["weathersit"]) for row in rows]),
    }
    for name, column in categorical.items():
        levels = np.unique(column[:train_size])
        columns.append(column[:, None] == levels)
        feature_names.extend(f"{name}={level}" for level in levels)

    counts = np.array([int(row["cnt"]) for row in rows], dtype=float)
    preprocessing = dict(feature_names=feature_names, standardized_features=numerical_names,
                         feature_center=center.tolist(), feature_scale=scale.tolist(),
                         count_center=float(counts[:train_size].mean()),
                         count_scale=float(counts[:train_size].std()))
    design = np.concatenate(columns, axis=1)
    return design, counts, timestamp, train_size, validation_stop, preprocessing


def make_training_batch(counts, steps, seeds, offset, preprocessing):
    corrupt_count = round(CORRUPTION_FRACTION * len(counts))
    orders, masks = [], []
    for seed in seeds:
        mask_seed, order_seed = np.random.SeedSequence(seed).spawn(2)
        mask = np.random.default_rng(mask_seed).choice(len(counts), corrupt_count, replace=False)
        masks.append(np.sort(mask))
        orders.append(np.random.default_rng(order_seed).integers(len(counts), size=steps))
    masks = np.stack(masks)
    clean = np.broadcast_to(counts, (len(seeds), len(counts)))
    overcounted = clean.copy()
    overcounted[np.arange(len(seeds))[:, None], masks] += offset
    observed = (np.stack((clean, overcounted)) - preprocessing["count_center"])
    return observed / preprocessing["count_scale"], np.stack(orders, axis=1), masks


def exact_ridge(design, labels, hessian):
    rhs = np.einsum("nd,rn->dr", design, labels) / len(design)
    solution = np.linalg.solve(hessian, rhs)
    gradient = np.einsum("de,er->dr", hessian, solution) - rhs
    if not np.allclose(gradient, 0, rtol=0, atol=1e-10):
        raise RuntimeError("The ridge reference failed the normal-equation check")
    return solution.T


def clean_ridge_setup(design, counts, preprocessing):
    labels = (counts - preprocessing["count_center"]) / preprocessing["count_scale"]
    penalty = np.full(design.shape[1], RIDGE)
    penalty[0] = 0
    hessian = np.einsum("nd,ne->de", design, design) / len(design) + np.diag(penalty)
    reference = exact_ridge(design, labels[None], hessian)[0]
    residual = np.einsum("nd,d->n", design, reference) - labels
    gradients = residual[:, None] * design + penalty * reference
    return labels, penalty, hessian, reference, np.linalg.norm(gradients, axis=1)


def fit_sgd(design, labels, order, penalty, step_sizes, threshold, decay_scale, *, noise_draws=None):
    runs = labels.shape[0]
    points = np.zeros((3, runs, design.shape[1]))
    sums = np.zeros_like(points)
    clip_counts = np.zeros((4, runs), dtype=int)
    reshaped_steps = np.array(step_sizes)[:, None, None]
    growth = np.sqrt(1 + np.arange(len(order)) / decay_scale)
    run_ids = np.arange(runs)
    for indices, growth_at_step in zip(order, growth):
        samples = design[indices]
        residual = np.einsum("mrd,rd->mr", points, samples) - labels[run_ids, indices]
        gradient = residual[..., None] * samples + penalty * points
        if noise_draws is not None:
            gradient += next(noise_draws)
        gradient[1], fixed_flags = clip_rows(gradient[1], threshold)
        gradient[2], growing_flags = clip_rows(gradient[2], threshold * growth_at_step)
        clip_counts[2] += fixed_flags
        clip_counts[3] += growing_flags
        sums += points
        points -= (reshaped_steps / growth_at_step) * gradient
    outputs = np.concatenate((points[:1], sums / len(order)))
    if not np.isfinite(outputs).all():
        raise RuntimeError("An SGD output became nonfinite")
    return outputs, clip_counts / len(order)


def prediction_errors(coefficients, design, counts, preprocessing):
    prediction = np.einsum("mrd,nd->mrn", coefficients, design)
    return (prediction * preprocessing["count_scale"]
            + preprocessing["count_center"] - counts)


def select_steps(design, observed, order, validation_design, validation_counts,
                 penalty, preprocessing, protocol):
    selections, tuning_rows = {}, []
    for condition, labels in zip(CONDITIONS, observed):
        scores = []
        for step in protocol["step_grid"]:
            coefficients, _ = fit_sgd(
                design, labels, order, penalty, (step,) * 3,
                protocol["initial_threshold"], protocol["decay_scale"]
            )
            residual = prediction_errors(coefficients[1:], validation_design,
                                         validation_counts, preprocessing)
            mean_rmse = np.sqrt(np.mean(residual**2, axis=-1)).mean(axis=1)
            for method, rmse in zip(METHODS[1:], mean_rmse):
                scores.append(dict(training=condition, method=method,
                                   initial_step_size=step, mean_validation_rmse=float(rmse)))
        selections[condition] = {
            method: min((row for row in scores if row["method"] == method),
                        key=lambda row: (row["mean_validation_rmse"],
                                         row["initial_step_size"]))["initial_step_size"]
            for method in METHODS[1:]
        }
        tuning_rows.extend(scores)
    return selections, tuning_rows


def evaluate(train_design, observed, order, test_design, test_counts, penalty,
             hessian, protocol):
    peak = test_counts >= protocol["peak_cutoff"]
    if not peak.any():
        raise ValueError("No test hours meet the peak cutoff")
    raw_rows, models = [], []
    for condition, labels in zip(CONDITIONS, observed):
        selected = protocol["selected_initial_steps"][condition]
        coefficients, clip_fractions = fit_sgd(
            train_design, labels, order, penalty, [selected[method] for method in METHODS[1:]],
            protocol["initial_threshold"], protocol["decay_scale"]
        )
        reference = exact_ridge(train_design, labels, hessian)
        coefficients = np.concatenate((coefficients, reference[None]))
        models.append(coefficients)
        residual = prediction_errors(coefficients, test_design, test_counts, protocol["preprocessing"])
        peak_residual = residual[..., peak]
        delta = coefficients - reference
        objective_gap = np.einsum("mrd,de,mre->mr", delta, hessian, delta) / 2
        rmse = np.sqrt(np.mean(residual**2, axis=-1))
        peak_rmse = np.sqrt(np.mean(peak_residual**2, axis=-1))
        for method_index, method in enumerate(OUTPUTS):
            for run, seed in enumerate(protocol["evaluation_seeds"]):
                raw_rows.append(dict(
                    training=condition, method=method, seed=seed,
                    test_rmse=float(rmse[method_index, run]),
                    peak_rmse=float(peak_rmse[method_index, run]),
                    peak_bias=float(peak_residual[method_index, run].mean()),
                    objective_gap=float(objective_gap[method_index, run]),
                    clipping_fraction=float(clip_fractions[method_index, run])
                    if method_index < len(METHODS) else None,
                ))
    return raw_rows, np.stack(models), int(peak.sum())


def summarize(raw_rows):
    summary = []
    for condition in CONDITIONS:
        for method in OUTPUTS:
            rows = [row for row in raw_rows if row["training"] == condition and row["method"] == method]
            summary.append(dict(
                training=condition, method=method, runs=len(rows),
                mean_test_rmse=float(np.mean([row["test_rmse"] for row in rows])),
                mean_peak_rmse=float(np.mean([row["peak_rmse"] for row in rows])),
                mean_peak_bias=float(np.mean([row["peak_bias"] for row in rows])),
                mean_objective_gap=float(np.mean([row["objective_gap"] for row in rows])),
                mean_clipping_fraction=float(np.mean([row["clipping_fraction"] for row in rows]))
                if method in METHODS else None,
            ))
    return summary


def corruption_records(stage, seeds, masks, timestamp, train_counts, offset):
    return [dict(stage=stage, seed=seed, train_row=int(index), timestamp=str(timestamp[index]),
                 original_count=int(train_counts[index]),
                 overcounted_label=int(train_counts[index]) + offset)
            for seed, mask in zip(seeds, masks) for index in mask]


def run_study(data_path, output):
    design, counts, timestamp, train_size, validation_stop, preprocessing = load_design(data_path)
    train_design, train_counts = design[:train_size], counts[:train_size]
    steps = 2 * train_size
    offset = round(CORRUPTION_SCALE * preprocessing["count_scale"])
    _, penalty, hessian, _, clean_gradient_norms = clean_ridge_setup(
        train_design, train_counts, preprocessing
    )
    max_sample_smoothness = float(np.max(np.sum(train_design**2, axis=1)) + RIDGE)
    protocol = dict(
        data_url=DATA_URL, data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        python=platform.python_version(), numpy=np.__version__,
        splits=[
            dict(start=str(timestamp[start]), end=str(timestamp[stop - 1]), rows=stop - start)
            for start, stop in ((0, train_size), (train_size, validation_stop),
                                (validation_stop, len(counts)))
        ],
        split_order=("train", "validation", "test"),
        preprocessing=preprocessing, ridge_penalty=RIDGE, regularize_intercept=False,
        conditions=CONDITIONS, outputs=OUTPUTS,
        corruption_fraction=CORRUPTION_FRACTION, corrupted_rows=round(train_size * CORRUPTION_FRACTION),
        overcount_training_sd=CORRUPTION_SCALE, overcount_rentals=offset,
        peak_quantile=PEAK_QUANTILE,
        peak_cutoff=int(np.quantile(train_counts, PEAK_QUANTILE, method="higher")),
        clip_quantile=CLIP_QUANTILE,
        initial_threshold=float(np.quantile(clean_gradient_norms, CLIP_QUANTILE, method="higher")),
        threshold_rule="Fixed C0 or increasing C0 * sqrt(1 + t / decay_scale)",
        step_rule="eta0 / sqrt(1 + t / decay_scale)",
        step_grid=[factor / max_sample_smoothness for factor in STEP_MULTIPLIERS],
        decay_scale=steps / 20, gradient_evaluations=steps,
        tuning_seeds=TUNING_SEEDS, evaluation_seeds=EVALUATION_SEEDS,
        step_selection="Lowest mean validation RMSE per update rule and condition, then smaller eta0",
        pairing="Identical uniform sample orders across update rules and conditions within each seed",
    )
    observed, order, tune_masks = make_training_batch(
        train_counts, steps, TUNING_SEEDS, offset, preprocessing
    )
    validation = slice(train_size, validation_stop)
    selected, tuning_rows = select_steps(train_design, observed, order, design[validation],
                                         counts[validation], penalty, preprocessing, protocol)
    protocol["selected_initial_steps"] = selected
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    write_csv(output / "tuning.csv", tuning_rows)
    print("Validation complete. Evaluating frozen settings on the clean test split.", flush=True)

    observed, order, test_masks = make_training_batch(
        train_counts, steps, EVALUATION_SEEDS, offset, preprocessing
    )
    raw_rows, weights, peak_hours = evaluate(
        train_design, observed, order, design[validation_stop:], counts[validation_stop:],
        penalty, hessian, protocol
    )
    summary = summarize(raw_rows)
    write_csv(output / "runs.csv", raw_rows)
    write_csv(output / "summary.csv", summary)
    records = corruption_records("tuning", TUNING_SEEDS, tune_masks, timestamp, train_counts, offset)
    records.extend(corruption_records("evaluation", EVALUATION_SEEDS, test_masks,
                                      timestamp, train_counts, offset))
    write_csv(output / "corruption_masks.csv", records)
    np.savez_compressed(output / "models.npz", weights=weights, peak_test_hours=peak_hours)
    print(f"Test hours at or above {protocol['peak_cutoff']} rentals: {peak_hours}")
    return summary


def plot_test_rmse(output, protocol, runs):
    methods = ("SGD, last iterate", "Averaged SGD", "Fixed clipping + avg.",
               "Increasing clipping + avg.", "Exact ridge")
    positions = np.arange(len(methods))
    metrics = (("test_rmse", f"All test hours ({protocol['splits'][2]['rows']:,})"),
               ("peak_rmse", f"Peak test hours (≥{protocol['peak_cutoff']} rentals)"))
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), sharey=True, layout="constrained")
    for axis, (metric, title) in zip(axes, metrics):
        for index, (condition, color, marker) in enumerate(
            zip(protocol["conditions"], ("#2563eb", "#b45309"), ("o", "s"))
        ):
            scores = np.array([
                [float(runs[condition, method, seed][metric])
                 for seed in protocol["evaluation_seeds"]]
                for method in protocol["outputs"]
            ])
            heights = positions + (-0.15, 0.15)[index]
            axis.scatter(scores.ravel(), np.repeat(heights, scores.shape[1]),
                         s=19, color=color, marker=marker, alpha=.25, linewidth=0)
            axis.scatter(scores.mean(axis=1), heights, s=62, color=color, marker=marker,
                         edgecolor="white", linewidth=.75, label=f"{condition} training labels")
        axis.set_title(title)
        axis.set_xlabel("Test RMSE (rentals per hour)")
        axis.grid(axis="x", color="#e0e0e0", linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(positions, methods)
    axes[0].set_ylim(len(methods) - .55, -.45)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Test error across paired runs", fontweight="semibold")
    figure.savefig(output / "test_rmse.png", dpi=240)
    plt.close(figure)


def plot_error_by_demand(output, protocol, training_counts, test_counts, errors):
    limits = np.quantile(training_counts, [.25, .5, .75, .975], method="higher")
    edges = np.unique(np.r_[limits, protocol["peak_cutoff"]]).astype(int)
    bins = np.searchsorted(edges, test_counts, side="right")
    labels = [f"<{edges[0]}", *(f"{lo}–{hi-1}" for lo, hi in zip(edges, edges[1:])),
              f"≥{edges[-1]}"]
    positions = np.arange(len(labels))
    first_peak_bin = int(np.searchsorted(edges, protocol["peak_cutoff"])) + 1
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.85), sharey=True, layout="constrained")
    method_labels = ("Averaged SGD", "Fixed clipping + avg.", "Increasing clipping + avg.")
    for axis, condition_errors, condition in zip(axes, errors, protocol["conditions"]):
        means = np.full((len(method_labels), len(labels)), np.nan)
        for index in positions:
            mask = bins == index
            if mask.any():
                means[:, index] = condition_errors[:, :, mask].mean(axis=(1, 2))
        for values, method, color, marker in zip(means, method_labels, COLORS[1:], ("o", "s", "^")):
            axis.plot(positions, values, color=color, marker=marker, linewidth=1.8, label=method)
        axis.axvspan(first_peak_bin - .5, len(labels) - .5, color="#eaf0f5", zorder=0,
                     label="Peak hours")
        axis.axhline(0, linestyle="--", color="#666666", linewidth=1)
        axis.set_title(f"{condition} training labels")
        axis.set_xticks(positions, labels)
        axis.set_xlabel("Observed rentals per test hour")
        axis.set_xlim(-.4, len(labels) - .5)
        axis.grid(axis="y", color="#e0e0e0", linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean prediction minus observed count\n(rentals per hour)")
    handles, legend = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend, loc="outside lower center", ncols=4, frameon=False)
    figure.savefig(output / "error_by_demand.png", dpi=240)
    plt.close(figure)


def plot_results(output, data_path):
    protocol = json.loads((output / "protocol.json").read_text())
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != protocol["data_sha256"]:
        raise ValueError("The dataset must match the archive used for these results")
    with (output / "runs.csv").open(newline="") as stream:
        runs = {(row["training"], row["method"], int(row["seed"])): row
                for row in csv.DictReader(stream)}

    design, counts, _, train_size, test_start, preprocessing = load_design(data_path)
    with np.load(output / "models.npz") as saved:
        errors = [prediction_errors(weights[1:4], design[test_start:], counts[test_start:],
                                    preprocessing)
                  for weights in saved["weights"]]
    with TemporaryDirectory(prefix=".plots-", dir=output) as temp:
        staged = Path(temp)
        plot_test_rmse(staged, protocol, runs)
        plot_error_by_demand(staged, protocol, counts[:train_size], counts[test_start:], errors)
        for image in staged.glob("*.png"):
            image.replace(output / image.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "bike-sharing.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "bike_sharing")
    parser.add_argument("--plot-only", action="store_true", help="Rebuild plots from saved results")
    args = parser.parse_args()
    output = args.out.resolve()
    if args.plot_only:
        plot_results(output, args.data)
        print(f"Saved Bike Sharing plots to {output}")
        return
    if output.exists():
        parser.error("the destination already exists. Use --out with a new directory for a rerun")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bike-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        summary = run_study(args.data, staged)
        plot_results(staged, args.data)
        staged.rename(output)
    for row in summary:
        print(f"{row['training']:15} {row['method']:30} "
              f"test RMSE={row['mean_test_rmse']:.2f}, peak RMSE={row['mean_peak_rmse']:.2f}")
    print(f"Saved Bike Sharing results to {output}")


if __name__ == "__main__":
    main()
