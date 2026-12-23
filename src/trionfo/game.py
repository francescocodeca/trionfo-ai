"""Engine of a single hand: immutable state and pure functions that advance it."""

from dataclasses import dataclass, replace

import numpy as np

from trionfo.cards import (
    CARD_POINTS,
    NUM_PLAYERS,
    NUM_STRENGTHS,
    NUM_SUITS,
    card_from_names,
    deal,
    strength,
)
from trionfo.rules import legal_cards, trick_winner

# Card whose holder chooses trump in the first hand of a game: the 4 of denari.
FIRST_CHOOSER_CARD = card_from_names("4", "denari")

# Strengths of the cards that form a cricca in one suit: Asso, 2 and 3.
CRICCA_STRENGTHS = (7, 8, 9)
# Strength of the Ace, which the chooser must lead at the first trick after declaring a cricca.
ACE_STRENGTH = 7
# Bonus for winning the last trick, in thirds of a point (one whole point).
LAST_TRICK_THIRDS = 3
# Thirds in one point: each team rounds its thirds down to whole points at the end of a hand.
THIRDS_PER_POINT = 3
# Bonus for a declared cricca, in whole points, to the chooser's team.
CRICCA_POINTS = 3
# Most thirds of card points a chooser's ten cards may be worth for the hand to be cancellable.
CANCEL_MAX_THIRDS = 4


@dataclass(frozen=True)
class HandState:
    """Complete state of a hand, including every player's cards. Only the engine sees it.

    Seats are absolute, 0..3, numbered in play order; seats 0, 2 and 1, 3 are partners.
    Fields that can be derived from others (player to move, trick winners, points) are not stored.

    Attributes:
        hands: Cards still held by each seat, as sorted tuples, indexed by seat.
        chooser: Seat that chooses trump and leads the first trick.
        trump: Trump suit in 0..3, or None before it is chosen.
        cricca: Whether the chooser declared a cricca (Ace, 2 and 3 of the trump suit).
        leader: Seat that led the current trick.
        trick: Cards played on the current trick, in play order.
        past_tricks: Completed tricks, in order, each as (leader, cards in play order).
        cancelled: Whether the chooser cancelled the hand; then no trump is chosen and no card
            is played.
    """

    hands: tuple[tuple[int, ...], ...]
    chooser: int
    trump: int | None
    cricca: bool
    leader: int
    trick: tuple[int, ...]
    past_tricks: tuple[tuple[int, tuple[int, ...]], ...]
    cancelled: bool


@dataclass(frozen=True)
class Observation:
    """What one player can see of a hand: no other player's cards, seats relative to the observer.

    Relative seats are 0 for the observer, 1 for the next player in play order, 2 for the partner
    and 3 for the previous player; absolute seat a has relative seat (a - observer) mod 4.

    Attributes:
        hand: Cards still held by the observer, sorted.
        chooser: Relative seat that chose trump.
        trump: Trump suit in 0..3, or None before it is chosen.
        cricca: Whether the chooser declared a cricca.
        leader: Relative seat that led the current trick.
        trick: Cards played on the current trick, in play order.
        past_tricks: Completed tricks, in order, each as (relative leader, cards in play order).
    """

    hand: tuple[int, ...]
    chooser: int
    trump: int | None
    cricca: bool
    leader: int
    trick: tuple[int, ...]
    past_tricks: tuple[tuple[int, tuple[int, ...]], ...]


def first_chooser(hands: list[list[int]]) -> int:
    """Return the seat that chooses trump in the first hand of a game: the holder of 4 of denari.

    Args:
        hands: Cards dealt to each seat, as returned by ``deal``.

    Returns:
        Seat in 0..3 holding FIRST_CHOOSER_CARD.
    """
    return next(seat for seat, hand in enumerate(hands) if FIRST_CHOOSER_CARD in hand)


def new_hand(hands: list[list[int]], chooser: int) -> HandState:
    """Return the state at the start of a hand, before trump is chosen.

    Args:
        hands: Cards dealt to each seat, as returned by ``deal``.
        chooser: Seat that chooses trump and leads the first trick.

    Returns:
        The initial state: no trump, no cricca, no card played, not cancelled, ``chooser`` to
        lead.
    """
    return HandState(
        hands=tuple(tuple(sorted(hand)) for hand in hands),
        chooser=chooser,
        trump=None,
        cricca=False,
        leader=chooser,
        trick=(),
        past_tricks=(),
        cancelled=False,
    )


def cricca_suits(hand: tuple[int, ...]) -> list[int]:
    """Return the suits in which a hand holds a cricca (Asso, 2 and 3 of the same suit).

    Args:
        hand: Cards held by the player.

    Returns:
        The suits with a cricca, in increasing order; empty if there is none.
    """
    held = set(hand)
    return [
        s for s in range(NUM_SUITS) if all(NUM_STRENGTHS * s + f in held for f in CRICCA_STRENGTHS)
    ]


def legal_trump_choices(state: HandState) -> list[tuple[int, bool]]:
    """Return the trump choices available to the chooser at the start of a hand.

    Any suit may be named without declaring; a cricca may be declared only in a suit where the
    chooser holds one, and that suit becomes trump. Cancelling the hand is a separate decision,
    taken before this one (see can_cancel).

    Args:
        state: State at the start of the hand, before trump is chosen.

    Returns:
        The legal (trump, cricca) pairs, sorted; 4, 5 or 6 of them.
    """
    choices = [(s, False) for s in range(NUM_SUITS)]
    choices += [(s, True) for s in cricca_suits(state.hands[state.chooser])]
    return sorted(choices)


def can_cancel(state: HandState) -> bool:
    """Return whether the chooser may cancel the hand instead of choosing trump.

    Only the card points of the chooser's ten cards count: at most CANCEL_MAX_THIRDS thirds.
    Cancelling is optional and is decided before trump is chosen.

    Args:
        state: State at the start of the hand, before trump is chosen.

    Returns:
        True if the chooser's cards are worth at most CANCEL_MAX_THIRDS thirds of a point.
    """
    hand = state.hands[state.chooser]
    return sum(CARD_POINTS[strength(c)] for c in hand) <= CANCEL_MAX_THIRDS


def cancellable_deal(rng: np.random.Generator, chooser: int) -> list[list[int]]:
    """Deal until the chooser gets a hand it may cancel, and return the whole deal.

    Deals that do not qualify are thrown away, so every deal with a cancellable hand is equally
    likely, as at a real table when such a hand comes up. About one deal in 15 qualifies.

    Args:
        rng: Random generator; the same seed gives the same deal.
        chooser: Seat that chooses trump, in 0..3.

    Returns:
        One sorted list of cards per player, indexed by seat 0..3, with the chooser's ten cards
        worth at most CANCEL_MAX_THIRDS thirds of a point.
    """
    while True:
        hands = deal(rng)
        if can_cancel(new_hand(hands, chooser)):
            return hands


def cancel(state: HandState) -> HandState:
    """Return the state after the chooser cancels the hand.

    The cancellation is assumed legal; legality is defined by can_cancel. A cancelled hand ends
    at once: no trump, no card played, no points to either team.

    Args:
        state: State at the start of the hand, before trump is chosen.

    Returns:
        The new state, equal to ``state`` except that it is cancelled.
    """
    return replace(state, cancelled=True)


def choose_trump(state: HandState, trump: int, cricca: bool) -> HandState:
    """Return the state after the chooser names trump and possibly declares a cricca.

    The choice is assumed legal; legality is defined by the function of legal choices.

    Args:
        state: State at the start of the hand, before trump is chosen.
        trump: Trump suit in 0..3.
        cricca: Whether the chooser declares a cricca in the trump suit.

    Returns:
        The new state, with trump set and the chooser still to lead the first trick.
    """
    return replace(state, trump=trump, cricca=cricca)


def to_move(state: HandState) -> int:
    """Return the seat that must play the next card.

    Play follows seat order from the leader of the current trick, so with k cards already on the
    trick the seat to move is (leader + k) mod 4.

    Args:
        state: State after trump has been chosen, with the hand not over.

    Returns:
        Seat in 0..3.
    """
    return (state.leader + len(state.trick)) % NUM_PLAYERS


def observation(state: HandState, seat: int) -> Observation:
    """Return what a seat can see of the hand.

    Args:
        state: Complete state of the hand.
        seat: Absolute seat of the observer, in 0..3.

    Returns:
        The observer's view: its own cards only, every seat relative to the observer.
    """

    def relative(other: int) -> int:
        return (other - seat) % NUM_PLAYERS

    return Observation(
        hand=state.hands[seat],
        chooser=relative(state.chooser),
        trump=state.trump,
        cricca=state.cricca,
        leader=relative(state.leader),
        trick=state.trick,
        past_tricks=tuple((relative(leader), cards) for leader, cards in state.past_tricks),
    )


def play(state: HandState, card: int) -> HandState:
    """Return the state after the seat to move plays a card.

    The card is assumed legal; legality is defined by the function of legal cards. When the card
    completes a trick, the trick is stored with its leader and its winner leads the next one.

    Args:
        state: State after trump has been chosen, with the hand not over.
        card: Card played by the seat to move, held in its hand.

    Returns:
        The new state, with the card moved from the hand to the trick or the trick completed.
    """
    seat = to_move(state)
    hand = tuple(c for c in state.hands[seat] if c != card)
    hands = state.hands[:seat] + (hand,) + state.hands[seat + 1 :]
    trick = state.trick + (card,)
    if len(trick) < NUM_PLAYERS:
        return replace(state, hands=hands, trick=trick)
    winner = (state.leader + trick_winner(list(trick), state.trump)) % NUM_PLAYERS
    return replace(
        state,
        hands=hands,
        leader=winner,
        trick=(),
        past_tricks=state.past_tricks + ((state.leader, trick),),
    )


def legal_plays(state: HandState) -> list[int]:
    """Return the cards the seat to move may play.

    The seat must follow the lead suit if possible. After a declared cricca, the chooser must lead
    the first trick with the Ace of trump.

    Args:
        state: State after trump has been chosen, with the hand not over.

    Returns:
        The playable cards, sorted; never empty.
    """
    if state.cricca and not state.past_tricks and not state.trick:
        return [NUM_STRENGTHS * state.trump + ACE_STRENGTH]
    return legal_cards(list(state.hands[to_move(state)]), list(state.trick))


def team_thirds(state: HandState) -> tuple[int, int]:
    """Return the thirds of a point taken by each team in a finished hand.

    Each trick's card points go to the team of its winner; the winner of the last trick also gets
    LAST_TRICK_THIRDS. The two values add up to 35; a cancelled hand gives no thirds to either.

    Args:
        state: State at the end of the hand, with all ten tricks played, or a cancelled hand.

    Returns:
        Thirds of team 0 (seats 0 and 2) and of team 1 (seats 1 and 3).
    """
    if state.cancelled:
        return 0, 0
    thirds = [0, 0]
    for leader, cards in state.past_tricks:
        winner = (leader + trick_winner(list(cards), state.trump)) % NUM_PLAYERS
        thirds[winner % 2] += sum(CARD_POINTS[strength(c)] for c in cards)
    thirds[winner % 2] += LAST_TRICK_THIRDS
    return thirds[0], thirds[1]


def hand_points(state: HandState) -> tuple[int, int]:
    """Return the points scored by each team in a finished hand.

    Each team rounds its thirds down to whole points; a declared cricca adds CRICCA_POINTS to the
    chooser's team. The two values add up to 11, or 14 with a cricca, or 0 for a cancelled hand.

    Args:
        state: State at the end of the hand, with all ten tricks played, or a cancelled hand.

    Returns:
        Points of team 0 (seats 0 and 2) and of team 1 (seats 1 and 3).
    """
    points = [thirds // THIRDS_PER_POINT for thirds in team_thirds(state)]
    if state.cricca:
        points[state.chooser % 2] += CRICCA_POINTS
    return points[0], points[1]


def chooser_margin(state: HandState) -> int:
    """Return how many thirds of a point the chooser's team scored more than the other team.

    Card points and the last trick count as in team_thirds; a declared cricca adds
    CRICCA_POINTS * THIRDS_PER_POINT thirds to the chooser's team. A cancelled hand has margin 0.

    Args:
        state: State at the end of the hand, with all ten tricks played, or a cancelled hand.

    Returns:
        The margin in thirds, from -35 to 35 + CRICCA_POINTS * THIRDS_PER_POINT.
    """
    thirds = team_thirds(state)
    team = state.chooser % 2
    margin = thirds[team] - thirds[1 - team]
    if state.cricca:
        margin += CRICCA_POINTS * THIRDS_PER_POINT
    return margin
