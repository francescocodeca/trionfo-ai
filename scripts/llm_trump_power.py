"""Would 300 played hands show that the model's trump mistake costs points? A free check.

Before paying for the model to play its two trump choices, the card network plays them, on many
deals of the other cards. One experience is then simulated many times: each hand keeps one deal
drawn at random, as if it had been played once with each choice. The group to look at was fixed
before the data: hands where the model prefers a suit shorter than its second choice, without a
cricca, whose 3 points make it another decision. The signal is visible if at least 80% of the
simulated experiences show a negative difference whose 95% interval excludes zero. The network
plays better than the model, so this is an optimistic answer. No model is called.

Usage:
    python scripts/llm_trump_power.py --redeals 40
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from llm_eval import CARD_NET, CARD_WIDTH, ROOT, load
from llm_learn import read_hands
from llm_trump_choices import TRUMP_SEED
from llm_trump_lessons import NUM_HANDS, seen_hand

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS, deal_around, suit
from trionfo.encoding import PAIR_SIZE
from trionfo.evaluation import mean_confidence_interval
from trionfo.game import THIRDS_PER_POINT, chooser_margin
from trionfo.llm import TwoTrumpsHand
from trionfo.play import play_hand

WORKERS = 5
SIMULATIONS = 10_000
MIN_POWER = 0.8


def choice_differences(ids: list[int], seen: list[TwoTrumpsHand], redeals: int) -> np.ndarray:
    """Play the two choices of some hands with the network, on the same deals.

    Args:
        ids: Ids of the hands, which give the chooser's seat and the seed of the redeals.
        seen: The hands with the model's two choices.
        redeals: Number of deals of the other cards for each hand.

    Returns:
        Array of shape (hands, redeals): the chooser's margin with the first choice minus the
        margin with the second, in points.
    """
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)  # not used: the network always plays its best card
    net = QAgent(load(CARD_NET, PAIR_SIZE, CARD_WIDTH), 0.0, rng, keep_rows=False)
    out = np.zeros((len(ids), redeals))
    for row, (i, h) in enumerate(zip(ids, seen, strict=True)):
        chooser = i % NUM_PLAYERS
        redeal_rng = np.random.default_rng([TRUMP_SEED, i, 3])
        for r in range(redeals):
            hands = deal_around(h.hand, chooser, redeal_rng)
            first, second = (
                chooser_margin(play_hand(hands, chooser, [net] * NUM_PLAYERS, trump=choice))
                for choice in h.choices
            )
            out[row, r] = (first - second) / THIRDS_PER_POINT
    return out


def simulated_power(diffs: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Simulate experiences with one deal per hand and count those that show the mistake.

    Args:
        diffs: Differences of the hands of the group, shape (hands, redeals).
        rng: Generator for the deal drawn for each hand.

    Returns:
        The share of experiences with a negative mean difference, and the share where its 95%
        interval is also all below zero.
    """
    n, redeals = diffs.shape
    drawn = diffs[np.arange(n), rng.integers(redeals, size=(SIMULATIONS, n))]
    mean = drawn.mean(axis=1)
    half_width = 1.96 * drawn.std(axis=1, ddof=1) / np.sqrt(n)
    return float(np.mean(mean < 0)), float(np.mean(mean + half_width < 0))


def main() -> None:
    """Play the two choices if they are not saved yet, then simulate the experience."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--redeals", type=int, required=True, help="deals per hand")
    parser.add_argument("--dir", type=Path, default=ROOT / "runs" / "llm_trump")
    args = parser.parse_args()
    rows, _ = read_hands(ROOT / "runs" / "llm_trump" / "choices.jsonl")
    seen = [seen_hand(rows[i]) for i in range(NUM_HANDS)]
    path = args.dir / f"power_{args.redeals}.npy"
    if not path.exists():
        parts = [list(range(k, NUM_HANDS, WORKERS)) for k in range(WORKERS)]
        diffs = np.zeros((NUM_HANDS, args.redeals))
        with ProcessPoolExecutor(WORKERS) as pool:
            hands = [[seen[i] for i in ids] for ids in parts]
            results = pool.map(choice_differences, parts, hands, [args.redeals] * WORKERS)
            for ids, part in zip(parts, results, strict=True):
                diffs[ids] = part
        np.save(path, diffs)
    diffs = np.load(path)

    length = np.array([[sum(suit(c) == s for c in h.hand) for s, _ in h.choices] for h in seen])
    cricca = np.array([any(declared for _, declared in h.choices) for h in seen])
    shorter, longer = length[:, 0] < length[:, 1], length[:, 0] > length[:, 1]
    groups = {
        "shorter first, no cricca": shorter & ~cricca,  # the one of the criterion
        "shorter first, all": shorter,
        "same length, no cricca": ~shorter & ~longer & ~cricca,
        "longer first, no cricca": longer & ~cricca,
        "all hands": np.ones(NUM_HANDS, dtype=bool),
    }
    print("first choice - second choice, points per hand")
    for label, group in groups.items():
        mean, half_width = mean_confidence_interval(diffs[group].mean(axis=1))
        sd = diffs[group].std(ddof=1)
        negative, clear = simulated_power(diffs[group], np.random.default_rng(0))
        print(
            f"{label:<26} {group.sum():3d} hands  {mean:+.2f} ± {half_width:.2f}, one deal sd "
            f"{sd:.1f}; negative in {negative:.0%} of experiences, clearly in {clear:.0%}"
        )
        if label == "shorter first, no cricca":
            power = clear
    print(f"signal visible (at least {MIN_POWER:.0%}): {'yes' if power >= MIN_POWER else 'no'}")


if __name__ == "__main__":
    main()
