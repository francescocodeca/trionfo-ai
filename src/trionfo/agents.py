"""Agent interface and fixed policies: reference opponents and defaults for unlearned decisions."""

from typing import Protocol

import numpy as np

from trionfo.cards import NUM_SUITS, strength, suit
from trionfo.game import Observation, cricca_suits


class Agent(Protocol):
    """Interface of a player: one decision for trump and one for each card.

    An agent keeps no memory of the hand in progress: each decision depends only on what it
    receives, and the observation already holds the whole history of play. It may keep state
    across hands, such as a random generator or a network.
    """

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the chooser.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        ...

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return the card to play.

        Args:
            obs: What the seat to move can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        ...


class RandomAgent:
    """Agent that picks uniformly at random among the legal actions, in both phases.

    It is the weakest reference opponent: any agent that has learned something must beat it.

    Attributes:
        rng: Random generator used for every decision; it advances across hands.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        """Initialize the agent.

        Args:
            rng: Random generator, created by the caller with ``np.random.default_rng(seed)``.
        """
        self.rng = rng

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return a legal trump choice picked uniformly at random.

        Args:
            hand: Cards held by the chooser; not used.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        return legal[self.rng.integers(len(legal))]

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return a legal card picked uniformly at random.

        Args:
            obs: What the seat to move can see of the hand; not used.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        return legal[self.rng.integers(len(legal))]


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
