"""What a player can deduce with certainty from its own observation."""

from collections.abc import Iterable
from functools import lru_cache
from itertools import combinations

from trionfo.cards import (
    CARD_POINTS,
    HAND_SIZE,
    NUM_CARDS,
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

    Max flow from suits to seats, computed as the minimum cut over every set of seats kept on
    the source side: with those seats fixed, the cheapest cut keeps there every suit whose
    allowed seats are all among them.

    Args:
        supply: Number of cards to place for each suit.
        capacity: Number of free places in each relative seat's hand.
        allowed: For each suit, the seats that may still hold cards of it.

    Returns:
        The largest number of cards that can be placed; it equals sum(supply) exactly when some
        split of the cards respects every constraint.
    """
    seats = set().union(*allowed)
    best = sum(supply)
    for k in range(len(seats) + 1):
        for source_side in map(set, combinations(seats, k)):
            cut = sum(capacity[p] for p in source_side)
            cut += sum(n for n, a in zip(supply, allowed, strict=True) if not a <= source_side)
            best = min(best, cut)
    return best


@lru_cache(maxsize=8)
def suit_count_bounds(
    obs: Observation,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Return the fewest and the most cards of each suit that each seat can hold.

    The unseen cards not known to be in a hand are split among the other seats, respecting the
    known voids and the number of cards each seat holds. The bounds are exact: every value between
    them is reached by some split consistent with the observation.

    The results of the last few observations are cached, since encoding one decision needs them
    several times; they are tuples, so no caller can alter the cached values.

    Args:
        obs: What the observer can see of the hand, with trump chosen.

    Returns:
        Lower and upper bounds, each with one tuple of four suit counts per relative seat (0 the
        observer, 1 next, 2 partner, 3 previous); for the observer both are its own counts.
    """
    voids = known_voids(obs)
    known = known_cards(obs)
    others = range(1, NUM_PLAYERS)
    played = [0] * NUM_PLAYERS
    for leader, cards in (*obs.past_tricks, (obs.leader, obs.trick)):
        for i in range(len(cards)):
            played[(leader + i) % NUM_PLAYERS] += 1
    capacity = [0] + [HAND_SIZE - played[p] - len(known[p]) for p in others]
    supply = unseen_counts(obs)
    for c in set().union(*known):
        supply[suit(c)] -= 1
    allowed = [{p for p in others if s not in voids[p]} for s in range(NUM_SUITS)]
    total = sum(supply)
    low = [[0] * NUM_SUITS for _ in range(NUM_PLAYERS)]
    high = [[0] * NUM_SUITS for _ in range(NUM_PLAYERS)]
    for s in range(NUM_SUITS):
        low[0][s] = high[0][s] = sum(suit(c) == s for c in obs.hand)
        for p in allowed[s]:
            closed = [a - {p} if t == s else a for t, a in enumerate(allowed)]
            only_s = [a if t == s else a - {p} for t, a in enumerate(allowed)]
            low[p][s] = total - _max_flow(supply, capacity, closed)
            high[p][s] = capacity[p] - (total - _max_flow(supply, capacity, only_s))
        for p in others:
            fixed = sum(suit(c) == s for c in known[p])
            low[p][s] += fixed
            high[p][s] += fixed
    return tuple(map(tuple, low)), tuple(map(tuple, high))


def possible_cards(obs: Observation) -> list[set[int]]:
    """Return the cards each seat may hold in some split consistent with the observation.

    Unseen cards of a suit that are not known to be in a hand are interchangeable, so a seat may
    hold any of them exactly when it may hold at least one beyond its known cards of that suit.

    Args:
        obs: What the observer can see of the hand, with trump chosen.

    Returns:
        One set of cards per relative seat (0 the observer, 1 next, 2 partner, 3 previous); the
        observer's set is its own hand.
    """
    known = known_cards(obs)
    _, high = suit_count_bounds(obs)
    free = set(range(NUM_CARDS)) - seen_cards(obs) - set().union(*known)
    possible = [set(obs.hand)]
    for p in range(1, NUM_PLAYERS):
        fixed = [sum(suit(c) == s for c in known[p]) for s in range(NUM_SUITS)]
        possible.append(known[p] | {c for c in free if high[p][suit(c)] > fixed[suit(c)]})
    return possible


def can_beat(
    trick: tuple[int, ...],
    trump: int,
    seats: Iterable[int],
    possible: list[set[int]],
    low: list[list[int]],
) -> bool:
    """Return whether one of the given seats might beat the card winning a trick.

    A seat can play a card of the led suit, or a trump if it may be void in the led suit.

    Args:
        trick: Cards on the trick, in play order, at least one.
        trump: Trump suit in 0..3.
        seats: Relative seats still to play, each checked on its own.
        possible: Cards each relative seat may hold, from possible_cards.
        low: Fewest cards of each suit each relative seat holds, from suit_count_bounds.

    Returns:
        True if some seat may hold a playable card that would win the trick.
    """
    led = suit(trick[0])
    for p in seats:
        for c in possible[p]:
            playable = suit(c) == led or (suit(c) == trump and low[p][led] == 0)
            if playable and trick_winner([*trick, c], trump) == len(trick):
                return True
    return False


def trick_is_safe(obs: Observation) -> bool:
    """Return whether the card winning the current trick is sure to win it.

    The players after the observer cannot beat it in any split consistent with the observation:
    none may hold a higher card of the led suit, nor a high enough trump while possibly void in
    the led suit. The observer's own card is left out, since it is the choice being made.

    Args:
        obs: What the observer can see of the hand, with trump chosen.

    Returns:
        False when the observer leads; True when the observer plays last.
    """
    if not obs.trick:
        return False
    low, _ = suit_count_bounds(obs)
    later = range(1, NUM_PLAYERS - len(obs.trick))
    return not can_beat(obs.trick, obs.trump, later, possible_cards(obs), low)
