"""Evaluation of agents against each other over many hands."""

from collections.abc import Callable

import numpy as np

from trionfo.agents import Agent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.game import hand_points
from trionfo.play import play_hand

# Two-sided 95% quantile of the standard normal distribution.
Z_95 = 1.96


def duplicate_differences(
    agent_a: Agent,
    agent_b: Agent,
    n_deals: int,
    rng: np.random.Generator,
    trump_rule: Callable[[tuple[int, ...]], tuple[int, bool] | None] | None = None,
) -> np.ndarray:
    """Play each deal twice with the teams swapped and return the point difference per deal.

    Agent A plays seats 0 and 2 and agent B seats 1 and 3, then the same cards are played again
    with A in seats 1 and 3. The luck of the cards mostly cancels between the two plays, so the
    differences vary less than over single hands. The chooser rotates over the deals.

    Args:
        agent_a: Agent playing both seats of the first team.
        agent_b: Agent playing both seats of the second team.
        n_deals: Number of deals; each is played twice.
        rng: Random generator for the deals.
        trump_rule: Function of the chooser's hand giving the (trump, cricca) pair imposed in
            both plays, or None to skip the deal; if not given, the chooser's agent decides.

    Returns:
        Array of length ``n_deals``: for each deal, A's points minus B's points, averaged over
        the two plays; NaN for a skipped deal, so that runs with the same seed stay aligned.
    """
    diffs = np.empty(n_deals)
    for i in range(n_deals):
        hands = deal(rng)
        chooser = i % NUM_PLAYERS
        trump = None
        if trump_rule is not None:
            trump = trump_rule(tuple(hands[chooser]))
            if trump is None:
                diffs[i] = np.nan
                continue
        first = hand_points(play_hand(hands, chooser, [agent_a, agent_b] * 2, trump))
        second = hand_points(play_hand(hands, chooser, [agent_b, agent_a] * 2, trump))
        diffs[i] = ((first[0] - first[1]) + (second[1] - second[0])) / 2
    return diffs


def mean_confidence_interval(x: np.ndarray, z: float = Z_95) -> tuple[float, float]:
    """Return the sample mean and the half-width of its normal confidence interval.

    The interval is mean ± z * s / sqrt(n), with s the sample standard deviation. It relies on the
    central limit theorem, so the samples must be independent and n large (hundreds or more).

    Args:
        x: Independent samples, such as the differences per deal.
        z: Quantile of the standard normal; 1.96 gives a 95% interval.

    Returns:
        The mean and the half-width of the interval.

    Raises:
        ValueError: If there are fewer than two samples.
    """
    if len(x) < 2:
        raise ValueError(f"need at least two samples, got {len(x)}")
    return float(np.mean(x)), float(z * np.std(x, ddof=1) / np.sqrt(len(x)))
