"""Table where people and agents play a hand together, one action at a time."""

from collections.abc import Sequence

from trionfo.agents import Agent
from trionfo.cards import HAND_SIZE
from trionfo.game import (
    can_cancel,
    cancel,
    choose_trump,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)


class Table:
    """A hand in progress that waits for the actions of people, unlike play_hand.

    The table never waits by itself: the caller reads turn, then either passes the action of a
    person or calls step_agent. People and agents go through the same methods, so every action is
    checked in one place; an action that is refused leaves the hand as it was.

    Attributes:
        agents: Agent of each absolute seat, or None where a person sits.
        state: Complete state of the hand. It holds every player's cards: never send it to a page.
    """

    def __init__(
        self, hands: list[list[int]], chooser: int, agents: Sequence[Agent | None]
    ) -> None:
        """Start a hand, before trump is chosen.

        Args:
            hands: Cards dealt to each seat, as returned by ``deal``.
            chooser: Seat that chooses trump and leads the first trick.
            agents: Agent of each absolute seat, or None where a person sits.
        """
        self.agents = list(agents)
        self.state = new_hand(hands, chooser)

    def turn(self) -> int | None:
        """Return the seat that must act now.

        Returns:
            The chooser before trump is chosen, then the seat that must play a card, or None when
            the hand is over.
        """
        if self.state.cancelled or len(self.state.past_tricks) == HAND_SIZE:
            return None
        return self.state.chooser if self.state.trump is None else to_move(self.state)

    def cancel(self, seat: int) -> None:
        """Cancel the hand.

        Args:
            seat: Seat that asks for it.

        Raises:
            ValueError: If it is not the seat's turn to choose trump, or its cards are worth too
                much.
        """
        self._check_turn(seat, choosing=True)
        if not can_cancel(self.state):
            raise ValueError("This hand cannot be cancelled")
        self.state = cancel(self.state)

    def choose_trump(self, seat: int, trump: int, cricca: bool) -> None:
        """Choose trump.

        Args:
            seat: Seat that chooses.
            trump: Trump suit in 0..3.
            cricca: Whether the seat declares a cricca in that suit.

        Raises:
            ValueError: If it is not the seat's turn to choose trump, or the choice is not legal.
        """
        self._check_turn(seat, choosing=True)
        if (trump, cricca) not in legal_trump_choices(self.state):
            raise ValueError(f"Illegal trump choice {(trump, cricca)}")
        self.state = choose_trump(self.state, trump, cricca)

    def play_card(self, seat: int, card: int) -> None:
        """Play a card.

        Args:
            seat: Seat that plays.
            card: Card to play.

        Raises:
            ValueError: If it is not the seat's turn to play a card, or the card is not legal.
        """
        self._check_turn(seat, choosing=False)
        if card not in legal_plays(self.state):
            raise ValueError(f"Illegal card {card}")
        self.state = play(self.state, card)

    def step_agent(self) -> bool:
        """Let the agent whose turn it is take one action, seeing only what its seat can see.

        Returns:
            True if an agent acted; False if a person must act or the hand is over.
        """
        seat = self.turn()
        agent = None if seat is None else self.agents[seat]
        if agent is None:
            return False
        if self.state.trump is not None:
            self.play_card(
                seat, agent.play_card(observation(self.state, seat), legal_plays(self.state))
            )
        elif can_cancel(self.state) and agent.cancel_hand(self.state.hands[seat]):
            self.cancel(seat)
        else:
            legal = legal_trump_choices(self.state)
            self.choose_trump(seat, *agent.choose_trump(self.state.hands[seat], legal))
        return True

    def _check_turn(self, seat: int, choosing: bool) -> None:
        """Check that a seat may act now.

        Args:
            seat: Seat that wants to act.
            choosing: True for choosing trump or cancelling, False for playing a card.

        Raises:
            ValueError: If another seat must act, the hand is over, or it is the wrong phase.
        """
        if seat != self.turn():
            raise ValueError(f"It is not the turn of seat {seat}")
        if choosing != (self.state.trump is None):
            raise ValueError("Trump is already chosen" if choosing else "Trump is not chosen yet")
