"""Table where people and agents play a hand together, one action at a time."""

import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from trionfo.agents import Agent
from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, deal
from trionfo.game import (
    can_cancel,
    cancel,
    choose_trump,
    first_chooser,
    hand_points,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)

# Points that end a match, counted only when a hand is over.
WINNING_SCORE = 41


class Table:
    """A match whose hand in progress waits for the actions of people, unlike play_hand.

    The table never waits by itself: the caller reads turn, then either passes the action of a
    person or calls step_agent. People and agents go through the same methods, so every action is
    checked in one place; an action that is refused leaves the hand as it was.

    Attributes:
        agents: Agent of each absolute seat, or None where a person sits.
        state: Complete state of the hand. It holds every player's cards: never send it to a page.
        past_score: Points of each team in the match, without the hand in progress.
        rng: Random generator that deals the hands after the first.
    """

    def __init__(
        self,
        hands: list[list[int]],
        chooser: int,
        agents: Sequence[Agent | None],
        rng: np.random.Generator | None = None,
    ) -> None:
        """Start a match with its first hand, before trump is chosen.

        Args:
            hands: Cards dealt to each seat, as returned by ``deal``.
            chooser: Seat that chooses trump and leads the first trick.
            agents: Agent of each absolute seat, or None where a person sits.
            rng: Random generator that deals the next hands; None for one without a fixed seed.
        """
        self.agents = list(agents)
        self.state = new_hand(hands, chooser)
        self.past_score = (0, 0)
        self.rng = np.random.default_rng() if rng is None else rng

    def score(self) -> tuple[int, int]:
        """Return the points of the match.

        Returns:
            Points of team 0 (seats 0 and 2) and of team 1 (seats 1 and 3); the hand in progress
            counts only when it is over.
        """
        if self.turn() is not None:
            return self.past_score
        points = hand_points(self.state)
        return self.past_score[0] + points[0], self.past_score[1] + points[1]

    def match_over(self) -> bool:
        """Return whether the match has a winner.

        Returns:
            True if the hand is over, a team has at least WINNING_SCORE points and the teams are
            not level; the team with more points wins. Level teams play another hand.
        """
        score = self.score()
        return self.turn() is None and max(score) >= WINNING_SCORE and score[0] != score[1]

    def next_hand(self) -> None:
        """Deal the next hand of the match, or the first of a new match if this one is over.

        Within a match the next player in play order chooses trump, also after a cancelled hand;
        in the first hand of a match it is the holder of the 4 of denari.

        Raises:
            ValueError: If the hand in progress is not over.
        """
        if self.turn() is not None:
            raise ValueError("The hand is not over")
        hands = deal(self.rng)
        if self.match_over():
            self.past_score = (0, 0)
            chooser = first_chooser(hands)
        else:
            self.past_score = self.score()
            chooser = (self.state.chooser + 1) % NUM_PLAYERS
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

    def move(self) -> int:
        """Return how many decisions have been taken: 0 before trump, then 1 plus the cards played.

        Returns:
            The number of the next decision, which grows by one with each action.
        """
        if self.state.trump is None:
            return 0
        return 1 + NUM_CARDS - sum(len(hand) for hand in self.state.hands)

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


def player_view(table: Table, seat: int) -> dict[str, Any]:
    """Return everything the page of one player may know, ready to be sent as JSON.

    The other players' cards never enter the view, nor anything that depends on them: only the
    chooser is told whether the hand can be cancelled, since that says its cards are poor. As at a
    real table, only the last completed trick can be looked at again.

    Args:
        table: Table with the hand in progress.
        seat: Absolute seat of the player.

    Returns:
        A dictionary where seats are relative to the player, as in Observation, with keys: move,
        to send back with an action; hand; turn (None when the hand is over); chooser; trump;
        cricca; leader and trick, for the current trick; last_trick, as (leader, cards) or None;
        cards_left, by relative seat; legal_cards, trump_choices and can_cancel, empty or False
        unless the player must take that decision now; cancelled; points of the player's team and
        of the other, or None before the end; score of the match, in the same order; match_over.
    """
    state = table.state
    obs = observation(state, seat)
    turn = table.turn()
    choosing = turn == seat and state.trump is None
    playing = turn == seat and state.trump is not None
    points = hand_points(state) if turn is None else None
    score = table.score()
    return {
        "move": table.move(),
        "hand": obs.hand,
        "turn": None if turn is None else (turn - seat) % NUM_PLAYERS,
        "chooser": obs.chooser,
        "trump": obs.trump,
        "cricca": obs.cricca,
        "leader": obs.leader,
        "trick": obs.trick,
        "last_trick": obs.past_tricks[-1] if obs.past_tricks else None,
        "cards_left": [len(state.hands[(seat + r) % NUM_PLAYERS]) for r in range(NUM_PLAYERS)],
        "legal_cards": legal_plays(state) if playing else [],
        "trump_choices": legal_trump_choices(state) if choosing else [],
        "can_cancel": choosing and can_cancel(state),
        "cancelled": state.cancelled,
        "points": None if points is None else (points[seat % 2], points[1 - seat % 2]),
        "score": (score[seat % 2], score[1 - seat % 2]),
        "match_over": table.match_over(),
    }


def apply_message(table: Table, seat: int, text: str) -> None:
    """Take the action written in a message from the page of one player.

    The message is a JSON object: {"type": "card", "card": 12}, or {"type": "trump", "trump": 1,
    "cricca": false}, or {"type": "cancel"}, or {"type": "next"} for the next hand. It always has
    the "move" of the view it answers: without it, the second of two quick clicks could be taken
    as the player's next card. The message comes from outside, so nothing in it is trusted; the
    seat is not read from it but given by the server, which knows whose connection it is.

    Args:
        table: Table with the hand in progress.
        seat: Absolute seat of the player who sent the message.
        text: The message as received.

    Raises:
        ValueError: If the message is not one of those above, or the action is not allowed
            now; the hand is left as it was.
    """
    message = json.loads(text)
    if not isinstance(message, dict):
        raise ValueError("Unknown message")
    if message.get("move") != table.move():
        raise ValueError("The message is out of date")
    # type(...) is int, because True == 1 and 12.0 == 12 would pass the checks of legality.
    match message:
        case {"type": "card", "card": card} if type(card) is int:
            table.play_card(seat, card)
        case {"type": "trump", "trump": trump, "cricca": bool(cricca)} if type(trump) is int:
            table.choose_trump(seat, trump, cricca)
        case {"type": "cancel"}:
            table.cancel(seat)
        case {"type": "next"}:
            table.next_hand()
        case _:
            raise ValueError("Unknown message")
