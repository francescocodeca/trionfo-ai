"""Engine of a single hand: immutable state and pure functions that advance it."""

from dataclasses import dataclass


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
