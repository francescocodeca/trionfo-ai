"""Numeric encoding of a player's observation and actions for the value model."""

from collections.abc import Iterable

import numpy as np

from trionfo.cards import (
    CARD_POINTS,
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_STRENGTHS,
    NUM_SUITS,
    strength,
    suit,
)
from trionfo.game import LAST_TRICK_THIRDS, Observation
from trionfo.knowledge import (
    current_winner,
    is_master,
    points_taken,
    possible_cards,
    suit_count_bounds,
    trick_is_safe,
    unseen_counts,
)

# Thirds of a point in a whole hand: card points plus the last-trick bonus (35).
TOTAL_THIRDS = NUM_SUITS * sum(CARD_POINTS) + LAST_TRICK_THIRDS
# Length of the state vector returned by encode_state.
STATE_SIZE = 520


def relative_suit(s: int, trump: int) -> int:
    """Return the position of a suit when suits are reordered with trump first.

    Args:
        s: Suit in 0..3.
        trump: Trump suit in 0..3.

    Returns:
        0 for trump; the other suits keep their usual order in 1..3.
    """
    return 0 if s == trump else s + (s < trump)


def relative_card(card: int, trump: int) -> int:
    """Return the index of a card when suits are reordered with trump first.

    The other three suits keep their usual order after trump, and strength is unchanged.

    Args:
        card: Card in 0..39.
        trump: Trump suit in 0..3.

    Returns:
        The card's index in 0..39 in the reordered deck.
    """
    return NUM_STRENGTHS * relative_suit(suit(card), trump) + strength(card)


def cards_vector(cards: Iterable[int], trump: int) -> np.ndarray:
    """Return the indicator vector of a set of cards, with suits reordered trump first.

    Args:
        cards: Cards in 0..39, in any order.
        trump: Trump suit in 0..3.

    Returns:
        A float32 array of length 40 with 1 at the reordered index of each card, 0 elsewhere.
    """
    v = np.zeros(NUM_CARDS, dtype=np.float32)
    v[[relative_card(c, trump) for c in cards]] = 1.0
    return v


def encode_state(obs: Observation) -> np.ndarray:
    """Return the state vector of what the player to move sees, with suits reordered trump first.

    Blocks in order, card blocks of 40 and suit blocks of 4 both trump first; seats relative to
    the observer (0 me, 1 next, 2 partner, 3 previous):
    own hand (40); cards played in completed tricks by seats 0..3 (160); cards on the current
    trick by seats 1..3 (120); cards seats 1..3 may hold (120); fewest and most cards of each
    suit for seats 1..3, divided by 10 (24); unseen cards per suit, divided by 10 (4); own master
    cards (40); seat winning the current trick, one-hot (4); current trick safe (1); seat that
    chose trump, one-hot (4); cricca declared (1); thirds taken by us and by them, divided by
    35 (2).

    Args:
        obs: What the player to move can see of the hand, with trump chosen.

    Returns:
        A float32 array of length STATE_SIZE with values in [0, 1].
    """
    trump = obs.trump
    order = sorted(range(NUM_SUITS), key=lambda s: relative_suit(s, trump))
    played = [[] for _ in range(NUM_PLAYERS)]
    for leader, cards in obs.past_tricks:
        for i, c in enumerate(cards):
            played[(leader + i) % NUM_PLAYERS].append(c)
    on_trick = [[] for _ in range(NUM_PLAYERS)]
    for i, c in enumerate(obs.trick):
        on_trick[(obs.leader + i) % NUM_PLAYERS].append(c)
    possible = possible_cards(obs)
    low, high = suit_count_bounds(obs)
    unseen = unseen_counts(obs)
    winner = np.zeros(NUM_PLAYERS, dtype=np.float32)
    if obs.trick:
        winner[current_winner(obs)[0]] = 1.0
    chooser = np.zeros(NUM_PLAYERS, dtype=np.float32)
    chooser[obs.chooser] = 1.0
    others = range(1, NUM_PLAYERS)
    blocks = [
        cards_vector(obs.hand, trump),
        *(cards_vector(played[p], trump) for p in range(NUM_PLAYERS)),
        *(cards_vector(on_trick[p], trump) for p in others),
        *(cards_vector(possible[p], trump) for p in others),
        np.array([low[p][s] for p in others for s in order]) / NUM_STRENGTHS,
        np.array([high[p][s] for p in others for s in order]) / NUM_STRENGTHS,
        np.array([unseen[s] for s in order]) / NUM_STRENGTHS,
        cards_vector([c for c in obs.hand if is_master(c, obs)], trump),
        winner,
        np.array([trick_is_safe(obs)]),
        chooser,
        np.array([obs.cricca]),
        np.array(points_taken(obs)) / TOTAL_THIRDS,
    ]
    return np.concatenate(blocks, dtype=np.float32)


def encode_action(card: int, trump: int) -> np.ndarray:
    """Return the one-hot vector of a card to play, with suits reordered trump first.

    Args:
        card: Card in 0..39.
        trump: Trump suit in 0..3.

    Returns:
        A float32 array of length 40 with a single 1 at the card's reordered index.
    """
    return cards_vector((card,), trump)
