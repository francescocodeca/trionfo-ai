"""Card encoding for Trionfo.

A card is an integer c in 0..39 with c = 10 * suit + strength. Strength follows the trick-taking
order within a suit (0 is the 4, 9 is the 3), so a higher strength always wins within a suit.
Points are counted in thirds of a point, as integers, to keep scoring exact.
"""

from collections.abc import Sequence

import numpy as np

NUM_SUITS = 4
NUM_STRENGTHS = 10
NUM_CARDS = NUM_SUITS * NUM_STRENGTHS
NUM_PLAYERS = 4
HAND_SIZE = NUM_CARDS // NUM_PLAYERS

SUIT_NAMES = ("denari", "coppe", "spade", "bastoni")
RANK_NAMES = ("4", "5", "6", "7", "Fante", "Cavallo", "Re", "Asso", "2", "3")

# Points of each strength, in thirds of a point: Asso 3; 2, 3 and face cards 1; 4-7 zero.
CARD_POINTS = (0, 0, 0, 0, 1, 1, 1, 3, 1, 1)


def suit(card: int) -> int:
    """Return the suit of a card.

    Args:
        card: Card index in 0..39.

    Returns:
        Suit index in 0..3 (denari, coppe, spade, bastoni).
    """
    return card // NUM_STRENGTHS


def strength(card: int) -> int:
    """Return the trick-taking strength of a card within its suit.

    Args:
        card: Card index in 0..39.

    Returns:
        Strength in 0..9, where 0 is the 4 and 9 is the 3.
    """
    return card % NUM_STRENGTHS


def card_name(card: int) -> str:
    """Return the Italian name of a card, for display.

    Args:
        card: Card index in 0..39.

    Returns:
        Name such as "Cavallo di spade" or "3 di bastoni".
    """
    return f"{RANK_NAMES[strength(card)]} di {SUIT_NAMES[suit(card)]}"


def deal(rng: np.random.Generator) -> list[list[int]]:
    """Shuffle the deck and deal all cards, HAND_SIZE to each player.

    Args:
        rng: Random generator; the same seed gives the same deal.

    Returns:
        One sorted list of cards per player, indexed by seat 0..3.
    """
    deck = rng.permutation(NUM_CARDS).tolist()
    return [sorted(deck[seat * HAND_SIZE : (seat + 1) * HAND_SIZE]) for seat in range(NUM_PLAYERS)]


def deal_around(hand: Sequence[int], seat: int, rng: np.random.Generator) -> list[list[int]]:
    """Keep one seat's hand and deal the other cards at random to the other seats.

    Every split of the remaining cards is equally likely, which is what the holder of ``hand``
    knows about the others' cards before any card is played.

    Args:
        hand: The HAND_SIZE distinct cards of the seat that keeps its hand.
        seat: Seat that keeps ``hand``, in 0..3.
        rng: Random generator; the same seed gives the same deal.

    Returns:
        One sorted list of cards per player, indexed by seat 0..3, with ``hand`` at ``seat``.

    Raises:
        ValueError: If ``hand`` is not HAND_SIZE distinct cards in 0..39.
    """
    if len(set(hand)) != HAND_SIZE or not set(hand) <= set(range(NUM_CARDS)):
        raise ValueError(f"need {HAND_SIZE} distinct cards in 0..{NUM_CARDS - 1}, got {hand}")
    rest = rng.permutation(np.setdiff1d(np.arange(NUM_CARDS), hand)).tolist()
    hands = []
    for s in range(NUM_PLAYERS):
        if s == seat:
            hands.append(sorted(hand))
        else:
            hands.append(sorted(rest[:HAND_SIZE]))
            rest = rest[HAND_SIZE:]
    return hands


def card_from_names(rank: str, suit_name: str) -> int:
    """Return the card with the given Italian rank and suit names; inverse of ``card_name``.

    Args:
        rank: Rank name, one of ``RANK_NAMES`` (e.g. "Asso", "3").
        suit_name: Suit name, one of ``SUIT_NAMES`` (e.g. "spade").

    Returns:
        Card index in 0..39.

    Raises:
        ValueError: If a name is not a valid rank or suit.
    """
    return NUM_STRENGTHS * SUIT_NAMES.index(suit_name) + RANK_NAMES.index(rank)
