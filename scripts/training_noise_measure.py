"""Estimate the noise of training from identical branches and correct the earlier comparisons.

The strength of a branch on n shared deals is a common mean plus the luck of its training plus the
luck of the evaluation. The variance of the ten strengths contains both; the evaluation part is
known from the spread over the deals and is subtracted. The earlier comparisons had one seed per
branch, so their variance grows by twice the training variance. No network is run.

Usage:
    python scripts/training_noise_measure.py
"""

from pathlib import Path

import numpy as np

from trionfo.evaluation import Z_95, mean_confidence_interval

RUNS = Path(__file__).resolve().parents[1] / "runs"


def training_sd(diffs: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Estimate the standard deviation of a branch's strength due to its training alone.

    The interval treats the strengths as normal, so their sample variance over the true one is a
    chi-square with k - 1 degrees of freedom, divided by k - 1. A negative estimate of the
    training variance, possible by chance, counts as 0.

    Args:
        diffs: Points per hand of each branch on the shared deals, shape (n deals, k branches).
        rng: Generator for the simulated chi-square quantiles.

    Returns:
        The estimate, the ends of its 95% interval, and the standard deviation that the
        evaluation alone would give to the strengths.
    """
    n, k = diffs.shape
    strengths = diffs.mean(axis=0)
    # Deals shared by all branches cancel; what is left is how each branch plays each deal.
    residual = diffs - strengths - diffs.mean(axis=1, keepdims=True) + diffs.mean()
    evaluation = np.sum(residual**2) / ((n - 1) * (k - 1)) / n
    total = strengths.var(ddof=1)
    low_q, high_q = np.quantile(rng.chisquare(k - 1, 1_000_000), [0.025, 0.975])
    variances = np.array([total, total * (k - 1) / high_q, total * (k - 1) / low_q]) - evaluation
    estimate, low, high = np.sqrt(np.maximum(variances, 0))
    return float(estimate), float(low), float(high), float(np.sqrt(evaluation))


def main() -> None:
    """Print the noise of training and the earlier comparisons with the corrected intervals."""
    data = np.load(RUNS / "training_noise_eval.npz")
    for seed in data:
        mean, half_width = mean_confidence_interval(data[seed])
        print(f"seed {seed:>3s}  {mean:+.3f} ± {half_width:.3f} against the heuristic")
    diffs = np.column_stack([data[seed] for seed in data])
    estimate, low, high, evaluation = training_sd(diffs, np.random.default_rng(0))
    print(f"spread of the strengths      {diffs.mean(axis=0).std(ddof=1):.4f}")
    print(f"expected from evaluation     {evaluation:.4f}")
    print(f"training, standard deviation {estimate:.4f}, 95% interval {low:.4f} to {high:.4f}")

    rounded = np.load(RUNS / "rounded_eval.npz")
    trump = np.load(RUNS / "trump_branch_eval.npz")
    response = np.load(RUNS / "best_response_eval.npz")
    earlier = {
        "whole points - thirds, direct": rounded["points vs thirds"],
        "whole points - thirds, paired": rounded["points vs heuristic"]
        - rounded["thirds vs heuristic"],
        "second share - control, second": trump["second_second"] - trump["control_second"],
        "second share - control, rule": trump["second_rule"] - trump["control_rule"],
        "exploiter - control, 100k": response["exploiter_100000"]
        - response["exploiter_control_50000"],
    }
    print("\ncomparison                       mean     old   corrected   with the upper end")
    for name, x in earlier.items():
        mean, half_width = mean_confidence_interval(x[~np.isnan(x)])
        new, worst = (np.hypot(half_width, Z_95 * np.sqrt(2) * sd) for sd in (estimate, high))
        print(f"{name:31s} {mean:+.3f}  ±{half_width:.3f}   ±{new:.3f}      ±{worst:.3f}")


if __name__ == "__main__":
    main()
