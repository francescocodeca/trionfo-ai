"""What a player can deduce with certainty from its own observation."""

from itertools import combinations

from trionfo.cards import (
    CARD_POINTS,
    HAND_SIZE,
    NUM_PLAYERS,
    NUM_STRENGTHS,
    NUM_SUITS,
    strength,
    suit,
)
from trionfo.game import CRICCA_STRENGTHS, LAST_TRICK_THIRDS, Observation
from trionfo.rules import trick_winner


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


def known_voids(obs: Observation) -> list[set[int]]:
    """Return the suits each seat has shown it no longer holds.

    A seat that does not follow the lead suit has no card of that suit left, since following is
    compulsory. The deduction is certain but not complete: a seat may be void without having
    shown it yet.

    Args:
        obs: What the observer can see of the hand.

    Returns:
        One set of suits per relative seat (0 the observer, 1 next, 2 partner, 3 previous).
    """
    voids = [set() for _ in range(NUM_PLAYERS)]
    for leader, cards in (*obs.past_tricks, (obs.leader, obs.trick)):
        if not cards:
            continue
        led = suit(cards[0])
        for i, c in enumerate(cards[1:], start=1):
            if suit(c) != led:
                voids[(leader + i) % NUM_PLAYERS].add(led)
    return voids


def known_cards(obs: Observation) -> list[set[int]]:
    """Return the cards the observer knows to be in each seat's hand.

    A declared cricca shows that the chooser held the Ace, 2 and 3 of trump, so those not played
    yet are still in the chooser's hand. The deduction is certain but not complete.

    Args:
        obs: What the observer can see of the hand, with trump chosen.

    Returns:
        One set of cards per relative seat (0 the observer, 1 next, 2 partner, 3 previous); the
        observer's own set is always empty, since its hand is given separately.
    """
    known = [set() for _ in range(NUM_PLAYERS)]
    if obs.cricca:
        seen = seen_cards(obs)
        for f in CRICCA_STRENGTHS:
            c = NUM_STRENGTHS * obs.trump + f
            if c not in seen:
                known[obs.chooser].add(c)
    return known


def unseen_counts(obs: Observation) -> list[int]:
    """Return how many cards of each suit the observer has not seen yet.

    Those cards are in the other players' hands, in some unknown split.

    Args:
        obs: What the observer can see of the hand.

    Returns:
        One count per suit, each in 0..10.
    """
    counts = [NUM_STRENGTHS] * NUM_SUITS
    for c in seen_cards(obs):
        counts[suit(c)] -= 1
    return counts


def current_winner(obs: Observation) -> tuple[int, int]:
    """Return who is winning the current trick so far, and with which card.

    Args:
        obs: What the observer can see of the hand, with trump chosen and at least one card on
            the current trick.

    Returns:
        The relative seat winning the trick so far and the card it played.
    """
    position = trick_winner(list(obs.trick), obs.trump)
    return (obs.leader + position) % NUM_PLAYERS, obs.trick[position]


def points_taken(obs: Observation) -> tuple[int, int]:
    """Return the thirds of a point taken so far by the observer's team and by the other team.

    Only completed tricks count; the last-trick bonus is added once all ten tricks are complete.

    Args:
        obs: What the observer can see of the hand, with trump chosen.

    Returns:
        Thirds of the observer's team (relative seats 0 and 2) and of the other team.
    """
    thirds = [0, 0]
    for leader, cards in obs.past_tricks:
        winner = (leader + trick_winner(list(cards), obs.trump)) % NUM_PLAYERS
        thirds[winner % 2] += sum(CARD_POINTS[strength(c)] for c in cards)
    if len(obs.past_tricks) == HAND_SIZE:
        thirds[winner % 2] += LAST_TRICK_THIRDS
    return thirds[0], thirds[1]


def _max_flow(supply: list[int], capacity: list[int], allowed: list[set[int]]) -> int:
    """Return how many unseen cards can be placed in the other hands at most.

    Max flow from suits to seats, computed as the minimum cut over every set of suits kept on
    the source side.

    Args:
        supply: Number of cards to place for each suit.
        capacity: Number of free places in each relative seat's hand.
        allowed: For each suit, the seats that may still hold cards of it.

    Returns:
        The largest number of cards that can be placed; it equals sum(supply) exactly when some
        split of the cards respects every constraint.
    """
    suits = range(len(supply))
    best = sum(supply)
    for k in range(1, len(supply) + 1):
        for source_side in combinations(suits, k):
            reached = set().union(*(allowed[s] for s in source_side))
            cut = sum(supply[s] for s in suits if s not in source_side)
            cut += sum(capacity[p] for p in reached)
            best = min(best, cut)
    return best
