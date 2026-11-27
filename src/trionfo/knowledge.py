"""What a player can deduce with certainty from its own observation."""

from trionfo.cards import NUM_STRENGTHS, strength, suit
from trionfo.game import Observation


def seen_cards(obs: Observation) -> set[int]:
    """Return the cards the observer knows are in no other player's hand.

    Args:
        obs: What the observer can see of the hand.

    Returns:
        The observer's own cards and every card played so far, in past tricks and in the
        current one.
    """
    seen = set(obs.hand) | set(obs.trick)
    for _, cards in obs.past_tricks:
        seen.update(cards)
    return seen


def is_master(card: int, obs: Observation) -> bool:
    """Return whether no other player can hold a higher card of the same suit.

    A master card cannot be beaten within its suit; only a trump can take it, if its suit is not
    trump. The card may be in the observer's hand or already on the current trick.

    Args:
        card: Card index in 0..39.
        obs: What the observer can see of the hand.

    Returns:
        True if every higher card of the suit is in the observer's hand or already played.
    """
    seen = seen_cards(obs)
    base = NUM_STRENGTHS * suit(card)
    return all(base + f in seen for f in range(strength(card) + 1, NUM_STRENGTHS))
