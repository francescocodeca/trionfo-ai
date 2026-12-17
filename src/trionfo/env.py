"""PettingZoo AEC environment for one hand of Trionfo, built on the engine's functions."""

import numpy as np

from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, NUM_SUITS
from trionfo.game import (
    HandState,
    Observation,
    can_cancel,
    legal_plays,
    legal_trump_choices,
)

# Raw observation: own hand, trump, relative chooser, cricca, then for every card the relative
# seat that played it and the trick it was played in.
OBSERVATION_SIZE = NUM_CARDS + NUM_SUITS + NUM_PLAYERS + 1 + NUM_CARDS * (NUM_PLAYERS + HAND_SIZE)


# Actions: cards 0..39, then trump choices (suit, cricca) at NUM_CARDS + 2 * suit + cricca, then
# cancelling the hand.
CANCEL_ACTION = NUM_CARDS + 2 * NUM_SUITS
NUM_ACTIONS = CANCEL_ACTION + 1


def trump_action(trump: int, cricca: bool) -> int:
    """Return the action index of a trump choice.

    Args:
        trump: Trump suit in 0..3.
        cricca: Whether the cricca is declared.

    Returns:
        The index in NUM_CARDS..CANCEL_ACTION - 1.
    """
    return NUM_CARDS + 2 * trump + int(cricca)


def action_mask(state: HandState) -> np.ndarray:
    """Return which actions are legal for the seat that must act.

    Before trump is chosen the chooser acts: it may name any legal trump choice, which also means
    playing the hand, or cancel the hand when can_cancel allows it. After that, the seat to move
    may play its legal cards.

    Args:
        state: State of a hand that is neither finished nor cancelled.

    Returns:
        An int8 array of length NUM_ACTIONS with 1 for each legal action, 0 elsewhere.
    """
    mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
    if state.trump is None:
        mask[[trump_action(trump, cricca) for trump, cricca in legal_trump_choices(state)]] = 1
        mask[CANCEL_ACTION] = can_cancel(state)
    else:
        mask[legal_plays(state)] = 1
    return mask


def encode_observation(obs: Observation) -> np.ndarray:
    """Return the raw observation vector of a player, with no derived quantity.

    Blocks in order: own hand (40); trump suit (4, all 0 before it is chosen); relative seat of
    the chooser (4); cricca declared (1); relative seat that played each card (4 blocks of 40);
    trick in which each card was played (10 blocks of 40). Suits keep their usual order. The
    vector loses nothing of the observation: the order of the cards in a trick follows from the
    seats and the leader, and each leader from the rules.

    Args:
        obs: What the player can see of the hand.

    Returns:
        An int8 array of length OBSERVATION_SIZE with entries 0 or 1.
    """
    v = np.zeros(OBSERVATION_SIZE, dtype=np.int8)
    v[list(obs.hand)] = 1
    if obs.trump is not None:
        v[NUM_CARDS + obs.trump] = 1
    v[NUM_CARDS + NUM_SUITS + obs.chooser] = 1
    v[NUM_CARDS + NUM_SUITS + NUM_PLAYERS] = int(obs.cricca)
    seat_start = NUM_CARDS + NUM_SUITS + NUM_PLAYERS + 1
    trick_start = seat_start + NUM_PLAYERS * NUM_CARDS
    tricks = [*obs.past_tricks, (obs.leader, obs.trick)]
    for t, (leader, cards) in enumerate(tricks):
        for i, card in enumerate(cards):
            v[seat_start + NUM_CARDS * ((leader + i) % NUM_PLAYERS) + card] = 1
            v[trick_start + NUM_CARDS * t + card] = 1
    return v
