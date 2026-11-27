"""Numeric encoding of a player's observation and actions for the value model."""

from collections.abc import Iterable

import numpy as np

from trionfo.cards import NUM_CARDS, NUM_STRENGTHS, strength, suit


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
