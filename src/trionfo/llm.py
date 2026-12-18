"""Text rendering of a player's observation, for a language-model agent."""

from collections.abc import Sequence

from trionfo.cards import NUM_PLAYERS, SUIT_NAMES, card_name
from trionfo.game import Observation
from trionfo.rules import trick_winner

SEAT_NAMES = ("You", "Next opponent", "Partner", "Previous opponent")


def observation_text(obs: Observation, legal: Sequence[int]) -> str:
    """Describe in English what a player sees, for a language model choosing a card.

    Uses only the observation, so no other player's cards can appear. Seats are named relative to
    the observer, in play order: "Next opponent" plays right after "You".

    Args:
        obs: The player's observation, after trump has been chosen.
        legal: Cards the player may play now.

    Returns:
        Lines with trump and chooser, the completed tricks with each winner marked by ``*``, the
        current trick, the player's hand and the legal cards.

    Raises:
        ValueError: If trump has not been chosen yet.
    """
    if obs.trump is None:
        raise ValueError("observation_text needs an observation after trump is chosen")
    cricca = "cricca declared" if obs.cricca else "no cricca"
    chooser = SEAT_NAMES[obs.chooser]
    lines = [f"Trump: {SUIT_NAMES[obs.trump]}. Chosen by: {chooser} ({cricca}).", ""]
    if obs.past_tricks:
        lines.append("Completed tricks (in play order, winner marked with *):")
        for number, (leader, cards) in enumerate(obs.past_tricks, start=1):
            winner = trick_winner(list(cards), obs.trump)
            plays = [
                f"{SEAT_NAMES[(leader + k) % NUM_PLAYERS]}: {card_name(card)}"
                + ("*" if k == winner else "")
                for k, card in enumerate(cards)
            ]
            lines.append(f"{number}. " + " | ".join(plays))
    else:
        lines.append("Completed tricks: none.")
    lines.append("")
    if obs.trick:
        lines.append("Current trick (in play order):")
        for k, card in enumerate(obs.trick):
            lines.append(f"- {SEAT_NAMES[(obs.leader + k) % NUM_PLAYERS]}: {card_name(card)}")
    else:
        lines.append("Current trick: you lead.")
    lines.append("")
    lines.append("Your hand: " + ", ".join(card_name(card) for card in obs.hand))
    lines.append("Legal cards: " + ", ".join(card_name(card) for card in legal))
    return "\n".join(lines)
