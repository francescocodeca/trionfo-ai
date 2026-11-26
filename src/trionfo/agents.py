"""Fixed policies used as reference opponents and as defaults for decisions not yet learned."""

from trionfo.cards import NUM_SUITS, strength, suit
from trionfo.game import cricca_suits


def fixed_trump_choice(hand: tuple[int, ...]) -> tuple[int, bool]:
    """Return the trump choice of the fixed rule, which sees only the chooser's own cards.

    With a cricca the chooser always declares it. Among the candidate suits (those with a cricca,
    or all four without one) it prefers more cards, then a higher sum of strengths, then the lower
    suit index. It never cancels the hand.

    Args:
        hand: Cards held by the chooser.

    Returns:
        The (trump, cricca) pair, one of the legal trump choices for this hand.
    """

    def preference(s: int) -> tuple[int, int, int]:
        cards = [c for c in hand if suit(c) == s]
        return len(cards), sum(strength(c) for c in cards), -s

    cricche = cricca_suits(hand)
    if cricche:
        return max(cricche, key=preference), True
    return max(range(NUM_SUITS), key=preference), False
