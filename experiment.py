"""Small paired comparison of SGD, averaging, and gradient clipping."""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import chi2, f as f_distribution

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ("SGD (last iterate)", "Averaged SGD",
           "Fixed clipping + averaging", "Changing clipping + averaging")
COLORS = ("#64748b", "#2563eb", "#d97706", "#059669")


def clip_rows(gradients, threshold):
    norms = np.linalg.norm(gradients, axis=1)
    scales = np.divide(threshold, norms, out=np.ones_like(norms), where=norms > 0)
    return gradients * np.minimum(1.0, scales)[:, None], norms > threshold


def objective(points, diagonal):
    with np.errstate(over="ignore", invalid="ignore"):
        values = 0.5 * np.sum(diagonal * points**2, axis=-1)
    return np.where(np.isfinite(values), values, np.inf)


def basic_checks():
    clipped, flags = clip_rows(np.array([[0., 0.], [3., 4.], [.3, .4]]), 1.0)
    assert np.allclose(clipped, [[0, 0], [.6, .8], [.3, .4]])
    assert flags.tolist() == [False, True, False]
    diagonal, point = np.array([1., .25]), np.array([.4, -1.2])
    numerical = np.empty_like(point)
    for index in range(point.size):
        shift = np.zeros_like(point)
        shift[index] = 1e-6
        numerical[index] = (objective(point + shift, diagonal)
                            - objective(point - shift, diagonal)) / 2e-6
    assert np.allclose(numerical, diagonal * point, atol=1e-8)
    initial = objective(point, diagonal)
    for _ in range(20):
        point -= .25 * diagonal * point
    assert objective(point, diagonal) < initial


def noise_settings(dimension):
    # Raw t squared norm is F(d, nu); Gaussian squared norm is chi-square(d)/d.
    median_gaussian = np.sqrt(chi2.ppf(.5, dimension) / dimension)
    median_heavy = np.sqrt(f_distribution.ppf(.5, dimension, 1.5))
    return [
        dict(name="Gaussian", df=None, scale=1., normalization="E||noise||^2 = 1"),
        dict(name="Student t (nu=3)", df=3., scale=float(np.sqrt(1 / 3)),
             normalization="E||noise||^2 = 1"),
        dict(name="Student t (nu=1.5)", df=1.5,
             scale=float(median_gaussian / median_heavy),
             normalization="Median norm matched to Gaussian; infinite variance",
             finite_moment_example=1.25),
    ]


def sample_noise(rng, runs, dimension, setting):
    noise = rng.standard_normal((runs, dimension)) / np.sqrt(dimension)
    if setting["df"] is not None:
        df = setting["df"]
        noise /= np.sqrt(rng.chisquare(df, size=(runs, 1)) / df)
    return setting["scale"] * noise


def run_case(args, diagonal, setting, seed, *, step_sizes=None, thresholds=None):
    if step_sizes is None:
        step_sizes = (args.step_size,) * 3
    if thresholds is None:
        thresholds = (args.clip,) * 2
    sgd_step, fixed_step, changing_step = step_sizes
    fixed_threshold, changing_threshold = thresholds
    rng = np.random.default_rng(seed)
    points = np.ones((3, args.runs, args.dim))
    sums = np.zeros_like(points)
    counts = np.zeros((3, args.runs), dtype=np.int64)
    checkpoints = np.unique(np.geomspace(1, args.steps, min(60, args.steps)).astype(int))
    checkpoint_set, history = set(checkpoints.tolist()), []
    started = time.perf_counter()
    for iteration in range(args.steps):
        growth = np.sqrt(1 + iteration / args.decay_scale)
        noise = sample_noise(rng, args.runs, args.dim, setting)
        sums += points  # Average x_0 through x_(k-1) after k oracle calls.
        with np.errstate(over="ignore", invalid="ignore"):
            gradients = points * diagonal + noise[None, :, :]
            fixed, fixed_flags = clip_rows(gradients[1], fixed_threshold)
            changing, changing_flags = clip_rows(gradients[2], changing_threshold * growth)
            points[0] -= (sgd_step / growth) * gradients[0]
            points[1] -= (fixed_step / growth) * fixed
            points[2] -= (changing_step / growth) * changing
        counts[1] += fixed_flags
        counts[2] += changing_flags
        calls = iteration + 1
        if calls in checkpoint_set:
            averages = sums / calls
            outputs = np.stack([points[0], averages[0], averages[1], averages[2]])
            history.append(objective(outputs, diagonal))
    return dict(setting=setting, seed=seed, checkpoints=checkpoints,
                history=np.stack(history),
                clip_fractions=np.stack([counts[0], counts[0], counts[1], counts[2]]) / args.steps,
                elapsed_seconds=time.perf_counter() - started)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_results(args, cases):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_rows, summary_rows = [], []
    for case in cases:
        for index, method in enumerate(METHODS):
            errors = case["history"][-1, index]
            for run_index, value in enumerate(errors):
                raw_rows.append(dict(noise=case["setting"]["name"], method=method,
                                     batch_seed=case["seed"], run_index=run_index,
                                     gradient_evaluations=args.steps,
                                     objective_error=float(value), finite=bool(np.isfinite(value))))
            median, p95 = np.quantile(errors, [.5, .95], method="higher")
            summary_rows.append(dict(noise=case["setting"]["name"], method=method,
                                     runs=args.runs, gradient_evaluations=args.steps,
                                     median_error=float(median), p95_error=float(p95),
                                     mean_error=float(np.mean(errors)),
                                     nonfinite_runs=int(np.count_nonzero(~np.isfinite(errors))),
                                     mean_clip_fraction=float(np.mean(case["clip_fractions"][index]))))
    for filename, rows in [("runs.csv", raw_rows), ("summary.csv", summary_rows)]:
        write_csv(output / filename, rows)
    np.savez_compressed(output / "trajectories.npz", checkpoints=cases[0]["checkpoints"],
                        **{f"case_{i}": case["history"] for i, case in enumerate(cases)})
    config = dict(
        status="Untuned pilot; empirical results, no claimed theorem",
        parameters={key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()},
        objective="0.5 * x.T H x; H diagonal from 0.1 to 1; x*=0; x0=ones",
        step_size="eta0 / sqrt(1 + t / decay_scale)",
        changing_threshold="clip * sqrt(1 + t / decay_scale)",
        averaging="uniform average of x0 through x_(k-1) after k calls",
        pairing="identical noise per iteration/run across update methods",
        quantiles="empirical quantile using numpy method='higher'",
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__),
        cases=[dict(case["setting"], seed=case["seed"],
                    experiment_wall_seconds=case["elapsed_seconds"]) for case in cases],
    )
    (output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    return summary_rows


def plot_results(output):
    # Rebuild plots from saved data without rerunning optimization.
    config = json.loads((output / "config.json").read_text())
    with np.load(output / "trajectories.npz") as trajectories:
        figure, axes = plt.subplots(1, 3, figsize=(14, 4.7), sharey=True)
        for index, (axis, setting) in enumerate(zip(axes, config["cases"])):
            history = trajectories[f"case_{index}"]
            for method_index, (method, color) in enumerate(zip(METHODS, COLORS)):
                low, median, high = np.quantile(history[:, method_index, :], [.1, .5, .9],
                                                 axis=1, method="higher")
                axis.loglog(trajectories["checkpoints"], median, label=method,
                            color=color, linewidth=1.8)
                axis.fill_between(trajectories["checkpoints"], low, high, color=color, alpha=.09)
            axis.set_title(setting["name"])
            axis.set_xlabel("Gradient evaluations per run")
            axis.grid(True, which="major", alpha=.2)
        axes[0].set_ylabel("Objective gap")
        figure.suptitle(f"Untuned pilot: {config['parameters']['runs']} runs per noise setting\n"
                        "Median curves; shaded bands show 10th-90th percentiles", fontsize=13)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10)
        figure.tight_layout(rect=(0, .09, 1, .88))
        figure.savefig(output / "convergence.png", dpi=180)
        plt.close(figure)


def plot_sensitivity(output):
    config = json.loads((output / "sensitivity_config.json").read_text())
    with (output / "sensitivity_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    thresholds = config["thresholds"]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for column, noise in enumerate(config["noise_settings"]):
        noise_rows = [row for row in rows if row["noise"] == noise]
        for axis, metric in zip(axes[:, column], ["median_error", "p95_error"]):
            baseline = next(row for row in noise_rows if row["method"] == METHODS[1])
            axis.axhline(float(baseline[metric]), color=COLORS[1], linestyle="--",
                         label=METHODS[1], linewidth=1.6)
            for method_index, marker in [(2, "o"), (3, "s")]:
                values = [next(float(row[metric]) for row in noise_rows
                               if row["method"] == METHODS[method_index]
                               and float(row["initial_threshold"]) == threshold)
                          for threshold in thresholds]
                axis.plot(thresholds, values, marker=marker,
                          color=COLORS[method_index], label=METHODS[method_index],
                          linewidth=1.8, markersize=5)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xticks(thresholds, [f"{value:g}" for value in thresholds])
            axis.grid(True, which="major", alpha=.2)
        axes[0, column].set_title(noise)
        axes[1, column].set_xlabel(r"Initial clipping threshold $\lambda_0$")
    axes[0, 0].set_ylabel("Median objective gap")
    axes[1, 0].set_ylabel("95th-percentile objective gap")
    figure.suptitle(
        f"Threshold sensitivity: {config['runs']} paired tuning runs per setting\n"
        f"{config['steps']:,} gradients per run; shared step sizes; preliminary tail estimates",
        fontsize=12,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3,
                  frameon=False, fontsize=10)
    figure.tight_layout(rect=(0, .06, 1, .93))
    figure.savefig(output / "sensitivity.png", dpi=180)
    plt.close(figure)


def run_sensitivity(args):
    diagonal = np.geomspace(.1, 1., args.dim)
    settings = noise_settings(args.dim)
    rows, reference = [], None
    for threshold in args.thresholds:
        child = argparse.Namespace(**vars(args))
        child.clip, child.thresholds = threshold, None
        child.out = args.out / f"clip_{threshold:g}"
        cases = [run_case(child, diagonal, setting, args.seed + index)
                 for index, setting in enumerate(settings)]
        baselines = [case["history"][:, :2, :] for case in cases]
        if reference is None:
            reference = baselines
        else:
            if not all(np.array_equal(a, b) for a, b in zip(reference, baselines)):
                raise RuntimeError("Unclipped baselines changed across thresholds")
        for row in save_results(child, cases):
            rows.append(dict(initial_threshold=threshold, **row))
    output = args.out.resolve()
    write_csv(output / "sensitivity_summary.csv", rows)
    config = dict(
        status="Exploratory threshold sensitivity; selection data, not final evaluation",
        thresholds=args.thresholds, runs=args.runs, steps=args.steps, dim=args.dim,
        step_size=args.step_size, decay_scale=args.decay_scale, seed=args.seed,
        noise_settings=[setting["name"] for setting in settings],
        pairing="Same noise seeds and draws across all thresholds and methods",
        pairing_check="Unclipped trajectories identical across thresholds",
        baseline_note="Repeated baseline rows are references, not independent extra runs",
        primary_comparison="Final median and 95th-percentile objective gaps",
        quantiles="numpy method='higher'; no tail-confidence claim from 100 runs",
        normalization="Same problem and noise normalization as the original pilot",
    )
    (output / "sensitivity_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n"
    )
    plot_sensitivity(output)
    print("Numerical and cross-threshold pairing checks passed.")
    print(f"{'Noise':24} {'Threshold':>9} {'Method':30} {'Median':>11} {'95th pct.':>11} {'Clipped':>9}")
    for row in rows:
        if row["method"] == METHODS[0]:
            continue
        if row["method"] == METHODS[1] and row["initial_threshold"] != args.thresholds[0]:
            continue
        print(f"{row['noise']:24} {row['initial_threshold']:9g} {row['method']:30} "
              f"{row['median_error']:11.4g} {row['p95_error']:11.4g} "
              f"{row['mean_clip_fraction']:8.2%}")
    print(f"Saved sensitivity results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--seed", type=int, default=633)
    parser.add_argument("--step-size", type=float, default=.25)
    parser.add_argument("--clip", type=float, default=5.)
    parser.add_argument("--thresholds", type=float, nargs="+",
                        help="Run a paired sensitivity check at these thresholds")
    parser.add_argument("--decay-scale", type=float, default=100.)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "results" / (
            "threshold_sensitivity" if args.thresholds is not None else "pilot"
        )
    if args.plot_only:
        output = args.out.resolve()
        if (output / "sensitivity_config.json").is_file():
            plot_sensitivity(output)
        else:
            plot_results(output)
        return
    if min(args.runs, args.steps, args.dim) < 1:
        parser.error("runs, steps, and dim must be positive")
    if not all(np.isfinite(value) and value > 0 for value in
               [args.step_size, args.clip, args.decay_scale]):
        parser.error("step-size, clip, and decay-scale must be positive and finite")
    if args.step_size > .5:
        parser.error("use step-size <= 0.5 for this L=1 pilot")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.thresholds is not None:
        if len(set(args.thresholds)) != len(args.thresholds):
            parser.error("thresholds must be distinct")
        if not all(np.isfinite(value) and value > 0 for value in args.thresholds):
            parser.error("thresholds must be positive and finite")
        args.thresholds = sorted(args.thresholds)
    basic_checks()
    if args.thresholds is not None:
        run_sensitivity(args)
        return
    diagonal = np.geomspace(.1, 1., args.dim)
    cases = [run_case(args, diagonal, setting, args.seed + index)
             for index, setting in enumerate(noise_settings(args.dim))]
    summary = save_results(args, cases)
    plot_results(args.out.resolve())
    print("Basic numerical checks passed. Pilot complete.")
    print(f"{'Noise':24} {'Method':30} {'Median':>11} {'95th pct.':>11} {'Nonfinite':>10}")
    for row in summary:
        print(f"{row['noise']:24} {row['method']:30} {row['median_error']:11.4g} "
              f"{row['p95_error']:11.4g} {row['nonfinite_runs']:10}")
    print(f"Saved results to {args.out.resolve()}")


if __name__ == "__main__":
    main()
