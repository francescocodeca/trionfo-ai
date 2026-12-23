"""Paired comparison of two runs of llm_eval.py on the same deals, at no cost.

Each side may be split over several files, such as a run and the deals played again after a
failure; a deal played twice counts once, with the value of the last file. Only the deals played
on both sides enter the comparison.

Usage:
    python scripts/llm_compare.py --before runs/llm_eval/heuristic_deals_200.json \
        runs/llm_eval/heuristic_ids_60-159.json \
        --after runs/llm_eval/lessons_1_heuristic_deals_200.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trionfo.evaluation import mean_confidence_interval


def read_side(paths: list[Path]) -> tuple[dict[int, float], tuple[str, int]]:
    """Read the differences of one side of the comparison.

    Args:
        paths: Files of llm_eval.py against the same opponent.

    Returns:
        The LLM's points minus the opponent's for each deal played, by deal id; and the opponent
        with the deal seed, which must be the same on both sides.

    Raises:
        ValueError: If the files have different opponents, deal seeds or lessons.
    """
    diffs, setups = {}, set()
    for path in paths:
        record = json.loads(path.read_text())
        # The first runs did not save the ids, the opponent (the agent) or the lessons (none).
        ids = record.get("deal_ids", range(len(record["differences"])))
        lessons = tuple(record.get("lessons", ()))
        setups.add((record.get("opponent", "agent"), record["deal_seed"], lessons))
        diffs |= {i: d for i, d in zip(ids, record["differences"], strict=True) if d == d}
    if len(setups) != 1:
        raise ValueError(f"files of different runs: {[path.name for path in paths]}")
    opponent, seed, _ = setups.pop()
    return diffs, (opponent, seed)


def main() -> None:
    """Print the mean of each side and of the paired difference."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    (before, setup), (after, other_setup) = read_side(args.before), read_side(args.after)
    if setup != other_setup:
        parser.error(f"different opponent or deals: {setup} and {other_setup}")
    ids = sorted(before.keys() & after.keys())
    b, a = (np.array([side[i] for i in ids]) for side in (before, after))
    print(f"{len(ids)} deals played on both sides, against the {setup[0]}")
    for label, x in (("before", b), ("after", a), ("after - before", a - b)):
        mean, half_width = mean_confidence_interval(x)
        print(f"{label:<15} {mean:+.2f} ± {half_width:.2f} points per deal")


if __name__ == "__main__":
    main()
