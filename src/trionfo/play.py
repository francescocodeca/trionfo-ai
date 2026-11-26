"""Loop that plays hands between agents, asking each seat for its decisions."""

from collections.abc import Sequence

from trionfo.agents import Agent
from trionfo.cards import NUM_CARDS
from trionfo.game import (
    HandState,
    choose_trump,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)


def play_hand(hands: list[list[int]], chooser: int, agents: Sequence[Agent]) -> HandState:
    """Play a whole hand, asking the agent of each seat for its decisions.

    Each agent sees only its own cards: the chooser gets its hand for the trump choice, and the
    seat to move gets its observation for each card. Every action is checked against the legal
    ones, since the engine functions assume legal actions.

    Args:
        hands: Cards dealt to each seat, as returned by ``deal``.
        chooser: Seat that chooses trump and leads the first trick.
        agents: One agent per absolute seat; the same object may play several seats.

    Returns:
        The final state, with all ten tricks played; it holds the whole history of the hand.

    Raises:
        ValueError: If an agent returns an action that is not legal.
    """
    state = new_hand(hands, chooser)
    legal = legal_trump_choices(state)
    choice = agents[chooser].choose_trump(state.hands[chooser], legal)
    if choice not in legal:
        raise ValueError(f"Seat {chooser} chose illegal trump {choice}; legal: {legal}")
    state = choose_trump(state, *choice)
    for _ in range(NUM_CARDS):
        seat = to_move(state)
        legal = legal_plays(state)
        card = agents[seat].play_card(observation(state, seat), legal)
        if card not in legal:
            raise ValueError(f"Seat {seat} played illegal card {card}; legal: {legal}")
        state = play(state, card)
    return state
