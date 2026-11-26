"""Engine of a single hand: immutable state and pure functions that advance it."""

from dataclasses import dataclass, replace

from trionfo.cards import NUM_PLAYERS, NUM_STRENGTHS, NUM_SUITS

# Strengths of the cards that form a cricca in one suit: Asso, 2 and 3.
CRICCA_STRENGTHS = (7, 8, 9)


@dataclass(frozen=True)
class HandState:
    """Complete state of a hand, including every player's cards. Only the engine sees it.

    Seats are absolute, 0..3, in clockwise play order; seats 0, 2 and 1, 3 are partners.
    Fields that can be derived from others (player to move, trick winners, points) are not stored.

    Attributes:
        hands: Cards still held by each seat, as sorted tuples, indexed by seat.
        chooser: Seat that chooses trump and leads the first trick.
        trump: Trump suit in 0..3, or None before it is chosen.
        cricca: Whether the chooser declared a cricca (Ace, 2 and 3 of the trump suit).
        leader: Seat that led the current trick.
        trick: Cards played on the current trick, in play order.
        past_tricks: Completed tricks, in order, each as (leader, cards in play order).
    """

    hands: tuple[tuple[int, ...], ...]
    chooser: int
    trump: int | None
    cricca: bool
    leader: int
    trick: tuple[int, ...]
    past_tricks: tuple[tuple[int, tuple[int, ...]], ...]


def new_hand(hands: list[list[int]], chooser: int) -> HandState:
    """Return the state at the start of a hand, before trump is chosen.

    Args:
        hands: Cards dealt to each seat, as returned by ``deal``.
        chooser: Seat that chooses trump and leads the first trick.

    Returns:
        The initial state: no trump, no cricca, no card played, ``chooser`` to lead.
    """
    return HandState(
        hands=tuple(tuple(sorted(hand)) for hand in hands),
        chooser=chooser,
        trump=None,
        cricca=False,
        leader=chooser,
        trick=(),
        past_tricks=(),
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

    Play is clockwise from the leader of the current trick, so with k cards already on the trick
    the seat to move is (leader + k) mod 4.

    Args:
        state: State after trump has been chosen, with the hand not over.

    Returns:
        Seat in 0..3.
    """
    return (state.leader + len(state.trick)) % NUM_PLAYERS
