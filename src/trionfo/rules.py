"""Rules of a single trick: which cards may be played and who wins."""

from trionfo.cards import strength, suit


def legal_cards(hand: list[int], trick: list[int]) -> list[int]:
    """Return the cards of a hand that may be played on the current trick.

    A player must follow the suit of the first card of the trick if possible; otherwise any card
    may be played, trump included (trumping is not compulsory).

    Args:
        hand: Cards held by the player, sorted.
        trick: Cards already played on this trick, in play order; empty if the player leads.

    Returns:
        The playable cards, sorted. Never empty if the hand is not empty.
    """
    if not trick:
        return list(hand)
    lead_suit = suit(trick[0])
    following = [card for card in hand if suit(card) == lead_suit]
    return following if following else list(hand)


def trick_winner(trick: list[int], trump: int) -> int:
    """Return the position in the trick of the card that wins it.

    The highest trump wins; if no trump was played, the highest card of the lead suit wins.
    Works on partial tricks too, giving the card that is winning so far.

    Args:
        trick: Cards played on this trick, in play order; at least one card.
        trump: Trump suit of the hand, in 0..3.

    Returns:
        Index in ``trick`` of the winning card (0 is the card that opened the trick).
    """
    lead_suit = suit(trick[0])

    def rank(position: int) -> tuple[bool, bool, int]:
        card = trick[position]
        return (suit(card) == trump, suit(card) == lead_suit, strength(card))

    return max(range(len(trick)), key=rank)
