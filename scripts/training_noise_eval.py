"""Play the identical branches against the heuristic on the same deals, and save the differences.

The deals are the 10,000 of the earlier branch experiments (generator seeded with 0, fixed rule
for trump), so the branch of seed 5 can be checked against its old evaluation. The deals are cut
into chunks played by separate processes. The analysis is in training_noise_measure.py.

Usage:
    python scripts/training_noise_eval.py
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from training_noise_train import CHECKPOINTS, WORKERS, load_model

from trionfo.agents import HeuristicAgent, QAgent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.evaluation import duplicate_deal

DEAL_SEED = 0
AGENT_SEED = 2
CHUNK = 500
# Checkpoint of each seed; 5 and 6 are the controls trained in notebooks 07 and 11.
BRANCHES = {5: "trump_branch_control.pt", 6: "exploiter_control_25000.pt"} | {
    seed: f"noise_branch_{seed}.pt" for seed in range(101, 109)
}


def play_chunk(job: tuple[int, int], n_deals: int) -> np.ndarray:
    """Play one branch against the heuristic on some consecutive deals.

    Args:
        job: Seed of the branch and index of the first deal.
        n_deals: Total number of deals; the chunk stops there.

    Returns:
        The branch's points minus the heuristic's for each deal, averaged over the two plays.
    """
    torch.set_num_threads(1)
    seed, first = job
    rng = np.random.default_rng(DEAL_SEED)
    hands = [deal(rng) for _ in range(min(first + CHUNK, n_deals))][first:]
    model = load_model(CHECKPOINTS / BRANCHES[seed])
    net = QAgent(model, 0.0, np.random.default_rng(AGENT_SEED), keep_rows=False)
    rule = HeuristicAgent()
    return np.array(
        [
            duplicate_deal(h, (first + i) % NUM_PLAYERS, (net, net), (rule, rule))
            for i, h in enumerate(hands)
        ]
    )


def main() -> None:
    """Evaluate every branch and save one array of differences per seed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deals", type=int, default=10_000)
    parser.add_argument(
        "--out", type=Path, default=CHECKPOINTS.parent / "runs" / "training_noise_eval.npz"
    )
    args = parser.parse_args()
    starts = range(0, args.deals, CHUNK)
    jobs = [(seed, first) for seed in BRANCHES for first in starts]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(partial(play_chunk, n_deals=args.deals), jobs))
    n = len(starts)
    diffs = {str(s): np.concatenate(parts[k * n : (k + 1) * n]) for k, s in enumerate(BRANCHES)}
    np.savez(args.out, **diffs)
    for seed, d in diffs.items():
        print(f"seed {seed:>3s}  {d.mean():+.3f} points per hand")


if __name__ == "__main__":
    main()
