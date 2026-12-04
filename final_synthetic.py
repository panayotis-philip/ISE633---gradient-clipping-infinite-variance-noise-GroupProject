"""Tune step sizes and evaluate the frozen settings on fresh paired runs."""

import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.stats import binomtest

from experiment import COLORS, METHODS, ROOT, basic_checks, noise_settings, run_case, write_csv

import matplotlib
import matplotlib.pyplot as plt

PROBLEM = dict(dim=20, steps=2000, decay_scale=100.)
STEP_SIZES = (0.03125, 0.0625, 0.125, 0.25, 0.5)
TUNING_RUNS = 100
EVALUATION_RUNS = 500
FAILURE_TOLERANCE = 0.01
CONFIDENCE_LEVEL = 0.95
THRESHOLD_SOURCE = Path("results/threshold_sensitivity/sensitivity_summary.csv")


def freeze_protocol(output):
    sweep_csv = (ROOT / THRESHOLD_SOURCE).read_bytes()
    sweep = list(csv.DictReader(io.StringIO(sweep_csv.decode("utf-8"), newline="")))

    args = argparse.Namespace(runs=TUNING_RUNS, **PROBLEM)
    diagonal = np.geomspace(.1, 1., args.dim)
    case_plans, tuning_rows = [], []
    for index, setting in enumerate(noise_settings(args.dim)):
        noise = setting["name"]
        tuning_seed, evaluation_seed = 2633 + index, 3633 + index
        thresholds = {}
        for method in METHODS[2:]:
            rows = [row for row in sweep if row["noise"] == noise and row["method"] == method]
            winner = min(rows, key=lambda row: (float(row["p95_error"]),
                                                float(row["initial_threshold"])))
            thresholds[method] = float(winner["initial_threshold"])

        scores = []
        for step_size in STEP_SIZES:
            case = run_case(args, diagonal, setting, tuning_seed,
                            step_sizes=(step_size,) * 3,
                            thresholds=tuple(thresholds.values()))
            medians, p95s = np.quantile(case["history"][-1, 1:], [.5, .95],
                                       axis=1, method="higher")
            for method, median, p95 in zip(METHODS[1:], medians, p95s):
                scores.append(dict(noise=noise, method=method, seed=tuning_seed,
                                   initial_step_size=step_size,
                                   initial_threshold=thresholds.get(method),
                                   median_error=float(median), p95_error=float(p95)))
        chosen = {}
        for method in METHODS[1:]:
            winner = min((row for row in scores if row["method"] == method),
                         key=lambda row: (row["p95_error"], row["median_error"],
                                          row["initial_step_size"]))
            chosen[method] = dict(initial_step_size=winner["initial_step_size"],
                                  initial_threshold=winner["initial_threshold"])
        chosen[METHODS[0]] = chosen[METHODS[1]].copy()
        case_plans.append(dict(setting=setting, tuning_seed=tuning_seed,
                               evaluation_seed=evaluation_seed, methods=chosen))
        tuning_rows.extend(scores)

    protocol = dict(
        problem=PROBLEM,
        objective="0.5 * x.T H x with H diagonal, geomspace(0.1, 1, dim), x*=0 and x0=ones",
        updates="Unprojected, eta_t = eta0 / sqrt(1 + t / decay_scale)",
        thresholds="Fixed C0 or increasing C0 * sqrt(1 + t / decay_scale)",
        averaging="Uniform average of x0 through x_(k-1) after k gradient calls",
        pairing="Same noise draws per run and iteration across methods and tuning candidates",
        last_iterate="Last iterate of the trajectory selected for averaged SGD",
        tuning_runs=TUNING_RUNS,
        evaluation_runs=EVALUATION_RUNS,
        initial_step_size_grid=STEP_SIZES,
        threshold_source=str(THRESHOLD_SOURCE),
        threshold_source_sha256=hashlib.sha256(sweep_csv).hexdigest(),
        threshold_selection="Lowest p95 in the prior sweep per noise and clip rule, then smaller C0",
        step_selection="Lowest tuning p95 per noise and update rule, then median, then smaller eta0",
        quantiles="numpy quantile with method='higher'",
        failure_tolerance=FAILURE_TOLERANCE,
        failure_event="Final objective gap strictly above the tolerance or nonfinite",
        failure_confidence_level=CONFIDENCE_LEVEL,
        failure_interval="Two-sided exact binomial (Clopper-Pearson), marginal per noise and output",
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__),
        cases=case_plans,
    )
    write_csv(output / "tuning.csv", tuning_rows)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")


def evaluate(output, protocol):
    args = argparse.Namespace(runs=protocol["evaluation_runs"], **protocol["problem"])
    diagonal = np.geomspace(.1, 1., args.dim)
    tolerance = protocol["failure_tolerance"]
    raw_rows, summary, histories = [], [], {}
    for index, plan in enumerate(protocol["cases"]):
        settings = plan["methods"]
        case = run_case(args, diagonal, plan["setting"], plan["evaluation_seed"],
                        step_sizes=tuple(settings[method]["initial_step_size"] for method in METHODS[1:]),
                        thresholds=tuple(settings[method]["initial_threshold"] for method in METHODS[2:]))
        histories[f"case_{index}"] = case["history"]
        for method_index, method in enumerate(METHODS):
            errors = case["history"][-1, method_index]
            clip_fractions = case["clip_fractions"][method_index]
            finite = np.isfinite(errors)
            failed = (errors > tolerance) | ~finite
            metadata = dict(noise=plan["setting"]["name"], method=method,
                            seed=case["seed"], gradient_evaluations=args.steps,
                            **settings[method])
            for run, error in enumerate(errors):
                raw_rows.append(dict(**metadata, run_index=run, objective_error=float(error),
                                     failed=bool(failed[run]), finite=bool(finite[run]),
                                     clip_fraction=float(clip_fractions[run])))
            failures = int(failed.sum())
            interval = binomtest(failures, args.runs).proportion_ci(
                confidence_level=protocol["failure_confidence_level"], method="exact"
            )
            median, p95 = np.quantile(errors, [.5, .95], method="higher")
            summary.append(dict(**metadata, runs=args.runs, median_error=float(median),
                                p95_error=float(p95), failure_tolerance=tolerance,
                                failures=failures, failure_rate=failures / args.runs,
                                failure_ci_low=interval.low, failure_ci_high=interval.high,
                                nonfinite_runs=int((~finite).sum()),
                                mean_clip_fraction=float(clip_fractions.mean())))
    write_csv(output / "runs.csv", raw_rows)
    write_csv(output / "summary.csv", summary)
    np.savez_compressed(output / "trajectories.npz", checkpoints=case["checkpoints"], **histories)
    return summary


def plot_convergence(output, protocol):
    labels = ("SGD, last iterate", "Averaged SGD", "Fixed clipping", "Increasing clipping")
    line_styles = (":", "--", "-", "-.")
    tolerance = protocol["failure_tolerance"]
    with np.load(output / "trajectories.npz") as trajectories:
        figure, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
        for index, (axis, plan) in enumerate(zip(axes, protocol["cases"])):
            p95 = np.quantile(trajectories[f"case_{index}"], .95, axis=-1, method="higher")
            for method, (label, color, line_style) in enumerate(zip(labels, COLORS, line_styles)):
                axis.loglog(trajectories["checkpoints"], p95[:, method],
                            color=color, linestyle=line_style, linewidth=1.9, label=label)
            axis.axhline(tolerance, color="#555555", linewidth=1, alpha=.7,
                         label=f"Tolerance ({tolerance:g})")
            axis.set_title(plan["setting"]["name"].replace("nu=", "ν="))
            axis.grid(True, which="major", color="#dddddd", linewidth=.7)
        axes[0].set_ylabel("95th-percentile objective gap")
        figure.supxlabel("Gradient evaluations per run", y=.14)
        handles, legend = axes[0].get_legend_handles_labels()
        figure.legend(handles, legend, loc="lower center", ncol=5, frameon=False)
        figure.tight_layout(rect=(0, .16, 1, 1))
        figure.savefig(output / "convergence.png", dpi=240)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "final_synthetic")
    parser.add_argument("--plot-only", action="store_true", help="Rebuild the figure from saved runs")
    args = parser.parse_args()
    output = args.out.resolve()
    if args.plot_only:
        protocol = json.loads((output / "protocol.json").read_text())
        plot_convergence(output, protocol)
        return
    if output.exists():
        parser.error("the destination already exists. Use --out with a new directory for a rerun")

    basic_checks()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".synthetic-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        freeze_protocol(staged)
        protocol = json.loads((staged / "protocol.json").read_text())
        print("Settings frozen. Evaluating on fresh draws.", flush=True)
        summary = evaluate(staged, protocol)
        plot_convergence(staged, protocol)
        staged.rename(output)

    for row in summary:
        print(f"{row['noise']:22} {row['method']:30} "
              f"p95={row['p95_error']:.4g}, failures={row['failures']}/{row['runs']}")
    print(f"Saved final evaluation to {output}")


if __name__ == "__main__":
    main()
