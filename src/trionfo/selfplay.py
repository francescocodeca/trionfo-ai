"""Self-play: play hands, collect their decisions with the returns, and train value models."""

import copy
from collections.abc import Sequence

import numpy as np

from trionfo.agents import QAgent, ValueModel, fixed_trump_choice, ranked_trump_suits
from trionfo.cards import NUM_PLAYERS, deal, deal_around
from trionfo.encoding import TOTAL_THIRDS, TRUMP_CHOICE_SIZE, encode_trump_choice
from trionfo.game import (
    THIRDS_PER_POINT,
    chooser_margin,
    cricca_suits,
    legal_trump_choices,
    new_hand,
    team_thirds,
)
from trionfo.play import play_hand

# Card points of a hand once both teams round down: always 11, as 35 thirds leave 2 over.
POINTS_PER_HAND = TOTAL_THIRDS // THIRDS_PER_POINT


def play_batch(
    agents: Sequence[QAgent],
    n_hands: int,
    rng: np.random.Generator,
    rounded: bool = False,
    second_share: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Play a batch of hands and pair every decision with its return.

    The return of a card is the thirds taken by its team divided by TOTAL_THIRDS, or with
    ``rounded`` the whole points of its team (thirds rounded down, without the cricca) divided by
    POINTS_PER_HAND; the same for all the cards of a seat in the hand. The return of a trump
    choice made with a trump model is the chooser_margin of the hand divided by TOTAL_THIRDS;
    choices of the fixed rule and imposed trumps give no row. The chooser rotates over the hands.
    The agents' ``chosen`` lists are emptied and their ``trump_row`` reset after each hand.

    With ``second_share`` above 0, each hand without a cricca is played with probability
    second_share with the fixed rule's second choice imposed (the suit at place 1 of
    ranked_trump_suits, no cricca), so that the card model also learns hands with that trump.
    With 0 no extra random number is drawn, and the hands are the same as before.

    Args:
        agents: One QAgent per seat, distinct objects sharing the same models.
        n_hands: Number of hands to play.
        rng: Random generator for the deals and for imposing the second choice.
        rounded: Whether the returns of the cards are in whole points instead of thirds.
        second_share: Probability in [0, 1] of imposing the second choice on a hand without a
            cricca.

    Returns:
        The rows of the cards played by the agents that keep rows, shape (10 * n_hands * kept
        seats, PAIR_SIZE), and their returns, shape (10 * n_hands * kept seats,); the rows of
        the trump choices, shape (k, TRUMP_CHOICE_SIZE), and their returns, shape (k,), with k
        the hands whose trump the trump model chose (0 without a trump model). All float32.

    Raises:
        ValueError: If the same agent object plays more than one seat.
    """
    if len({id(agent) for agent in agents}) != NUM_PLAYERS:
        raise ValueError("each seat needs its own QAgent, or its rows get mixed up")
    rows, returns, trump_rows, trump_returns = [], [], [], []
    for i in range(n_hands):
        hands, chooser = deal(rng), i % NUM_PLAYERS
        hand = tuple(hands[chooser])
        trump = None
        if second_share and rng.random() < second_share and not cricca_suits(hand):
            trump = ranked_trump_suits(hand)[1], False
        state = play_hand(hands, chooser, agents, trump)
        if rounded:
            value = [t // THIRDS_PER_POINT / POINTS_PER_HAND for t in team_thirds(state)]
        else:
            value = [t / TOTAL_THIRDS for t in team_thirds(state)]
        for seat, agent in enumerate(agents):
            rows.extend(agent.chosen)
            returns.extend([value[seat % 2]] * len(agent.chosen))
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


def play_all_trumps(
    hands: list[list[int]], chooser: int, agents: Sequence[QAgent]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play one deal once for each legal trump choice of the chooser.

    Playing every choice on the same deal makes their margins differ only by the choice and by
    the agents' play, not by the luck of the cards dealt to the other seats. The agents only
    play cards: their own trump choice is never asked.

    Args:
        hands: Cards dealt to each seat, as returned by ``deal``.
        chooser: Seat that chooses trump and leads the first trick.
        agents: One QAgent per seat, normally with epsilon 0 and keep_rows False.

    Returns:
        For each legal choice, in the order of ``legal_trump_choices``: its encode_trump_choice
        row, shape (k, TRUMP_CHOICE_SIZE); the chooser_margin of the hand divided by
        TOTAL_THIRDS, shape (k,), float32; whether it is the fixed rule's choice, shape (k,),
        bool, with exactly one True.
    """
    start = new_hand(hands, chooser)
    hand = start.hands[chooser]
    legal = legal_trump_choices(start)
    fixed = fixed_trump_choice(hand)
    rows, margins = [], []
    for trump, cricca in legal:
        state = play_hand(hands, chooser, agents, trump=(trump, cricca))
        rows.append(encode_trump_choice(hand, trump, cricca))
        margins.append(chooser_margin(state) / TOTAL_THIRDS)
    return (
        np.stack(rows),
        np.array(margins, dtype=np.float32),
        np.array([choice == fixed for choice in legal]),
    )


def redeal_margins(
    hand: Sequence[int],
    chooser: int,
    agents: Sequence[QAgent],
    n_redeals: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play one chooser's hand with every legal trump choice over many deals of the other cards.

    Each redeal keeps the chooser's hand and deals the other cards at random, as the chooser sees
    them before any card is played; every choice is played on the same redeal, so the columns of
    a row differ only by the choice. The mean of a column estimates the expected margin of that
    choice given the chooser's hand alone.

    Args:
        hand: The chooser's cards.
        chooser: Seat that chooses trump and leads the first trick.
        agents: One QAgent per seat, normally with epsilon 0 and keep_rows False.
        n_redeals: Number of redeals of the other cards.
        rng: Random generator for the redeals.

    Returns:
        For each legal choice, in the order of ``legal_trump_choices``: its encode_trump_choice
        row, shape (k, TRUMP_CHOICE_SIZE); the margins of play_all_trumps on each redeal,
        shape (n_redeals, k), float32; whether it is the fixed rule's choice, shape (k,), bool.

    Raises:
        ValueError: If n_redeals is less than 1.
    """
    if n_redeals < 1:
        raise ValueError(f"need at least one redeal, got {n_redeals}")
    margins = []
    for _ in range(n_redeals):
        rows, g, is_fixed = play_all_trumps(deal_around(hand, chooser, rng), chooser, agents)
        margins.append(g)
    return rows, np.stack(margins), is_fixed


def trump_dataset(
    agents: Sequence[QAgent], n_deals: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Play deals with every legal trump choice and collect them as a dataset for the trump head.

    The chooser rotates over the deals, as in play_batch.

    Args:
        agents: One QAgent per seat, normally with epsilon 0 and keep_rows False.
        n_deals: Number of deals to play.
        rng: Random generator for the deals and the agents' ties.

    Returns:
        The rows of play_all_trumps for all deals, shape (k, TRUMP_CHOICE_SIZE), float32; their
        margins, shape (k,), float32; the index of the deal of each row in 0..n_deals - 1,
        shape (k,), int; whether each row is the fixed rule's choice, shape (k,), bool.
    """
    rows, margins, deals, fixed = [], [], [], []
    for i in range(n_deals):
        x, g, is_fixed = play_all_trumps(deal(rng), i % NUM_PLAYERS, agents)
        rows.append(x)
        margins.append(g)
        deals.append(np.full(len(g), i))
        fixed.append(is_fixed)
    return (
        np.concatenate(rows),
        np.concatenate(margins),
        np.concatenate(deals),
        np.concatenate(fixed),
    )


def fit(
    model: ValueModel,
    train_data: tuple[np.ndarray, np.ndarray],
    val_data: tuple[np.ndarray, np.ndarray],
    lr: float,
    n_epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[ValueModel, np.ndarray]:
    """Train a value model on a fixed dataset by epochs, keeping the epoch best on validation.

    Each epoch shuffles the training rows and takes one gradient step per batch, then measures
    the mean squared error on both sets. A copy of the model is kept whenever the validation
    error is the lowest so far, starting from the untrained model (early stopping).

    Args:
        model: Value model, updated in place.
        train_data: Training rows and their returns, shapes (n, size) and (n,), float32.
        val_data: Validation rows and their returns, shapes (m, size) and (m,), float32.
        lr: Step size of each gradient step.
        n_epochs: Number of passes over the training rows.
        batch_size: Rows per gradient step; the last batch of an epoch may be smaller.
        rng: Random generator for the shuffling.

    Returns:
        A copy of the model at the epoch with the lowest validation error, or of the untrained
        model if no epoch improved on it; and the mean squared error of each epoch on the
        training and validation rows, shape (n_epochs, 2).
    """
    x_train, g_train = train_data
    x_val, g_val = val_data
    best, best_val = copy.deepcopy(model), np.mean((model.predict(x_val) - g_val) ** 2)
    history = np.empty((n_epochs, 2))
    for epoch in range(n_epochs):
        order = rng.permutation(len(g_train))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            model.update(x_train[batch], g_train[batch], lr)
        history[epoch] = [np.mean((model.predict(x) - g) ** 2) for x, g in (train_data, val_data)]
        if history[epoch, 1] < best_val:
            best, best_val = copy.deepcopy(model), history[epoch, 1]
    return best, history


def train(
    model: ValueModel,
    n_batches: int,
    hands_per_batch: int,
    lr: float,
    epsilon: float,
    rng: np.random.Generator,
    rounded: bool = False,
    second_share: float = 0.0,
    opponent: ValueModel | None = None,
) -> np.ndarray:
    """Train a value model by self-play, one gradient step per batch of hands.

    Four QAgents share the model, so each batch is played with the weights updated by the
    previous one. With an opponent, seats 1 and 3 are played by it instead, frozen: greedy
    (epsilon 0), never updated and without rows, so the model learns only from seats 0 and 2
    (an approximate best response to the opponent).

    Args:
        model: Value model, updated in place.
        n_batches: Number of batches, hence of gradient steps.
        hands_per_batch: Hands played for each step.
        lr: Step size of the gradient step.
        epsilon: Exploration probability of the agents during training.
        rng: Random generator for the deals, exploration and ties.
        rounded: Whether the returns of the cards are in whole points instead of thirds, as in
            play_batch.
        second_share: Probability of imposing the fixed rule's second choice of trump on a hand
            without a cricca, as in play_batch.
        opponent: Frozen value model of seats 1 and 3; None for self-play. Must not be the
            model itself.

    Returns:
        The loss of each batch, measured before its step, shape (n_batches,).

    Raises:
        ValueError: If the opponent is the model itself, which would then learn.
    """
    if opponent is model:
        raise ValueError("the opponent must be a separate frozen copy of the model")
    agents = [QAgent(model, epsilon, rng) for _ in range(NUM_PLAYERS)]
    if opponent is not None:
        agents[1] = QAgent(opponent, 0.0, rng, keep_rows=False)
        agents[3] = QAgent(opponent, 0.0, rng, keep_rows=False)
    losses = np.empty(n_batches)
    for k in range(n_batches):
        x, g, _, _ = play_batch(agents, hands_per_batch, rng, rounded, second_share)
        losses[k] = model.update(x, g, lr)
    return losses
