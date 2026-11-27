"""Numeric encoding of a player's observation and actions for the value model."""

from trionfo.cards import NUM_STRENGTHS, strength, suit


def relative_card(card: int, trump: int) -> int:
    """Return the index of a card when suits are reordered with trump first.

    The other three suits keep their usual order after trump, and strength is unchanged.

    Args:
        card: Card in 0..39.
        trump: Trump suit in 0..3.

    Returns:
        The card's index in 0..39 in the reordered deck.
    """
    s = suit(card)
    relative_suit = 0 if s == trump else s + (s < trump)
    return NUM_STRENGTHS * relative_suit + strength(card)
