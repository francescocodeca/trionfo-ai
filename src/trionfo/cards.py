"""Card encoding for Trionfo.

A card is an integer c in 0..39 with c = 10 * suit + strength. Strength follows the trick-taking
order within a suit (0 is the 4, 9 is the 3), so a higher strength always wins within a suit.
Points are counted in thirds of a point, as integers, to keep scoring exact.
"""

NUM_SUITS = 4
NUM_STRENGTHS = 10
NUM_CARDS = NUM_SUITS * NUM_STRENGTHS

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
