"""Train identical branches that differ only in their seed, to measure the noise of training.

Each branch continues self-play from the reference network with the settings of the earlier branch
experiments (25,000 hands, 8 per step). The seed changes the deals, the exploration and the ties,
nothing else, so differences in strength between the branches are noise of the training. Seeds 5
and 6 were already trained in notebooks 07 and 11. Branches already saved are skipped.

Usage:
    python scripts/training_noise_train.py --seeds 101 102 103 104 105 106 107 108
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from trionfo.encoding import PAIR_SIZE
from trionfo.selfplay import train
from trionfo.torch_q import HiddenNet, TorchQ

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
REFERENCE = CHECKPOINTS / "long_with_chi_200000.pt"
WIDTH = 512
LR = 0.001
EPSILON = 0.1
HANDS_PER_BATCH = 8
WORKERS = 8


def load_model(path: Path) -> TorchQ:
    """Load a card network with its Adam state, ready to continue training.

    Args:
        path: Checkpoint file, a dict with the "net" and "optimizer" state dicts.

    Returns:
        The model on the CPU.
    """
    net = HiddenNet(PAIR_SIZE, WIDTH)
    model = TorchQ(net, torch.optim.Adam(net.parameters(), lr=LR))
    checkpoint = torch.load(path, map_location="cpu")
    model.net.load_state_dict(checkpoint["net"])
    model.optimizer.load_state_dict(checkpoint["optimizer"])
    return model


def train_branch(seed: int, hands: int, out_dir: Path) -> tuple[np.ndarray, float]:
    """Train one branch from the reference network and save its weights and Adam state.

    Args:
        seed: Seed of the generator for the deals, the exploration and the ties.
        hands: Hands of self-play.
        out_dir: Folder of the checkpoint, written as ``noise_branch_<seed>.pt``.

    Returns:
        The loss of each step and the seconds taken.
    """
    torch.set_num_threads(1)  # the branches already fill the cores
    model = load_model(REFERENCE)
    start = time.perf_counter()
    losses = train(
        model, hands // HANDS_PER_BATCH, HANDS_PER_BATCH, LR, EPSILON, np.random.default_rng(seed)
    )
    torch.save(
        {"net": model.net.state_dict(), "optimizer": model.optimizer.state_dict()},
        out_dir / f"noise_branch_{seed}.pt",
    )
    return losses, time.perf_counter() - start


def main() -> None:
    """Train the missing branches in parallel, one process each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--hands", type=int, default=25_000, help="hands per branch")
    parser.add_argument("--dir", type=Path, default=CHECKPOINTS)
    args = parser.parse_args()
    missing = [s for s in args.seeds if not (args.dir / f"noise_branch_{s}.pt").exists()]
    run = partial(train_branch, hands=args.hands, out_dir=args.dir)
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(run, seed): seed for seed in missing}
        for future in as_completed(futures):
            losses, seconds = future.result()
            last = losses[-1000 // HANDS_PER_BATCH :].mean()
            print(f"seed {futures[future]}  {seconds:.0f} s  loss, last 1000 hands {last:.4f}")


if __name__ == "__main__":
    main()
