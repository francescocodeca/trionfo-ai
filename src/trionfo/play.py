"""Loop that plays hands between agents, asking each seat for its decisions."""

from collections.abc import Sequence

from trionfo.agents import Agent
from trionfo.cards import NUM_CARDS
from trionfo.game import (
    HandState,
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


def play_hand(
    hands: list[list[int]],
    chooser: int,
    agents: Sequence[Agent],
    trump: tuple[int, bool] | None = None,
) -> HandState:
    """Play a whole hand, asking the agent of each seat for its decisions.

    Each agent sees only its own cards: the chooser gets its hand for the decision to cancel and
    for the trump choice, and the seat to move gets its observation for each card. The chooser is
    asked whether to cancel only when can_cancel allows it; a cancelled hand ends at once. Every
    action is checked against the legal ones, since the engine functions assume legal actions. A
    given ``trump`` replaces the chooser's decisions, to replay a deal with each trump choice:
    the hand is then never cancelled.

    Args:
        hands: Cards dealt to each seat, as returned by ``deal``.
        chooser: Seat that chooses trump and leads the first trick.
        agents: One agent per absolute seat; the same object may play several seats.
        trump: The (trump, cricca) pair to play, or None to ask the chooser's agent.

    Returns:
        The final state, with all ten tricks played, or the cancelled state; it holds the whole
        history of the hand.

    Raises:
        ValueError: If an agent returns an action, or ``trump`` is a choice, that is not legal.
    """
    state = new_hand(hands, chooser)
    if trump is None and can_cancel(state) and agents[chooser].cancel_hand(state.hands[chooser]):
        return cancel(state)
    legal = legal_trump_choices(state)
    choice = agents[chooser].choose_trump(state.hands[chooser], legal) if trump is None else trump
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
