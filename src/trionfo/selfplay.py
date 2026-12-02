"""Self-play loop that trains a value model on the returns of the hands it plays."""

from collections.abc import Sequence

import numpy as np

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.encoding import TOTAL_THIRDS
from trionfo.game import team_thirds
from trionfo.linear import LinearQ
from trionfo.play import play_hand


def play_batch(
    agents: Sequence[QAgent], n_hands: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Play a batch of hands and pair every card played with the return of its team.

    The return of a seat is the thirds taken by its team divided by TOTAL_THIRDS, the same for
    all its decisions in the hand. The chooser rotates over the hands. The agents' ``chosen``
    lists are emptied after each hand.

    Args:
        agents: One QAgent per seat, distinct objects sharing the same model.
        n_hands: Number of hands to play.
        rng: Random generator for the deals.

    Returns:
        The rows of the cards played, shape (40 * n_hands, PAIR_SIZE), and their returns,
        shape (40 * n_hands,), both float32.

    Raises:
        ValueError: If the same agent object plays more than one seat.
    """
    if len({id(agent) for agent in agents}) != NUM_PLAYERS:
        raise ValueError("each seat needs its own QAgent, or its rows get mixed up")
    rows, returns = [], []
    for i in range(n_hands):
        state = play_hand(deal(rng), i % NUM_PLAYERS, agents)
        thirds = team_thirds(state)
        for seat, agent in enumerate(agents):
            rows.extend(agent.chosen)
            returns.extend([thirds[seat % 2] / TOTAL_THIRDS] * len(agent.chosen))
            agent.chosen.clear()
    return np.stack(rows), np.array(returns, dtype=np.float32)


def train(
    model: LinearQ,
    n_batches: int,
    hands_per_batch: int,
    lr: float,
    epsilon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Train a value model by self-play, one gradient step per batch of hands.

    Four QAgents share the model, so each batch is played with the weights updated by the
    previous one.

    Args:
        model: Value model, updated in place.
        n_batches: Number of batches, hence of gradient steps.
        hands_per_batch: Hands played for each step.
        lr: Step size of the gradient step.
        epsilon: Exploration probability of the agents during training.
        rng: Random generator for the deals, exploration and ties.

    Returns:
        The loss of each batch, measured before its step, shape (n_batches,).
    """
    agents = [QAgent(model, epsilon, rng) for _ in range(NUM_PLAYERS)]
    losses = np.empty(n_batches)
    for k in range(n_batches):
        x, g = play_batch(agents, hands_per_batch, rng)
        losses[k] = model.update(x, g, lr)
    return losses
