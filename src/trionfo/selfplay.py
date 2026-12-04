"""Self-play loop that trains a value model on the returns of the hands it plays."""

from collections.abc import Sequence

import numpy as np

from trionfo.agents import QAgent, ValueModel
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.encoding import TOTAL_THIRDS, TRUMP_CHOICE_SIZE
from trionfo.game import chooser_margin, team_thirds
from trionfo.play import play_hand


def play_batch(
    agents: Sequence[QAgent], n_hands: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Play a batch of hands and pair every decision with its return.

    The return of a card is the thirds taken by its team divided by TOTAL_THIRDS, the same for
    all the cards of a seat in the hand. The return of a trump choice made with a trump model is
    the chooser_margin of the hand divided by TOTAL_THIRDS; choices of the fixed rule give no
    row. The chooser rotates over the hands. The agents' ``chosen`` lists are emptied and their
    ``trump_row`` reset after each hand.

    Args:
        agents: One QAgent per seat, distinct objects sharing the same models.
        n_hands: Number of hands to play.
        rng: Random generator for the deals.

    Returns:
        The rows of the cards played, shape (40 * n_hands, PAIR_SIZE), and their returns,
        shape (40 * n_hands,); the rows of the trump choices, shape (k, TRUMP_CHOICE_SIZE), and
        their returns, shape (k,), with k = n_hands with a trump model and 0 without. All
        float32.

    Raises:
        ValueError: If the same agent object plays more than one seat.
    """
    if len({id(agent) for agent in agents}) != NUM_PLAYERS:
        raise ValueError("each seat needs its own QAgent, or its rows get mixed up")
    rows, returns, trump_rows, trump_returns = [], [], [], []
    for i in range(n_hands):
        state = play_hand(deal(rng), i % NUM_PLAYERS, agents)
        thirds = team_thirds(state)
        for seat, agent in enumerate(agents):
            rows.extend(agent.chosen)
            returns.extend([thirds[seat % 2] / TOTAL_THIRDS] * len(agent.chosen))
            agent.chosen.clear()
        chooser = agents[state.chooser]
        if chooser.trump_row is not None:
            trump_rows.append(chooser.trump_row)
            trump_returns.append(chooser_margin(state) / TOTAL_THIRDS)
            chooser.trump_row = None
    return (
        np.stack(rows),
        np.array(returns, dtype=np.float32),
        np.array(trump_rows, dtype=np.float32).reshape(-1, TRUMP_CHOICE_SIZE),
        np.array(trump_returns, dtype=np.float32),
    )


def train(
    model: ValueModel,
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
        x, g, _, _ = play_batch(agents, hands_per_batch, rng)
        losses[k] = model.update(x, g, lr)
    return losses
