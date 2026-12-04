"""Numeric encoding of a player's observation and actions for the value model."""

from collections.abc import Iterable, Sequence

import numpy as np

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
from trionfo.game import LAST_TRICK_THIRDS, Observation
from trionfo.knowledge import (
    can_beat,
    current_winner,
    is_master,
    points_taken,
    possible_cards,
    seen_cards,
    suit_count_bounds,
    trick_is_safe,
    unseen_counts,
)
from trionfo.rules import trick_winner

# Thirds of a point in a whole hand: card points plus the last-trick bonus (35).
TOTAL_THIRDS = NUM_SUITS * sum(CARD_POINTS) + LAST_TRICK_THIRDS
# Length of the state vector returned by encode_state.
STATE_SIZE = 520
# Most thirds a single trick can hold: four Aces plus the last-trick bonus (15).
MAX_TRICK_THIRDS = NUM_PLAYERS * max(CARD_POINTS) + LAST_TRICK_THIRDS
# Number of columns returned by action_features.
NUM_ACTION_FEATURES = 13
# Length of a state-action row returned by encode_pairs: state, card one-hot, action features.
PAIR_SIZE = STATE_SIZE + NUM_CARDS + NUM_ACTION_FEATURES
# Length of the vector returned by encode_trump_choice: the hand (40) and the cricca flag (1).
TRUMP_CHOICE_SIZE = NUM_CARDS + 1


def relative_suit(s: int, trump: int) -> int:
    """Return the position of a suit when suits are reordered with trump first.

    Args:
        s: Suit in 0..3.
        trump: Trump suit in 0..3.

    Returns:
        0 for trump; the other suits keep their usual order in 1..3.
    """
    return 0 if s == trump else s + (s < trump)


def relative_card(card: int, trump: int) -> int:
    """Return the index of a card when suits are reordered with trump first.

    The other three suits keep their usual order after trump, and strength is unchanged.

    Args:
        card: Card in 0..39.
        trump: Trump suit in 0..3.

    Returns:
        The card's index in 0..39 in the reordered deck.
    """
    return NUM_STRENGTHS * relative_suit(suit(card), trump) + strength(card)


def cards_vector(cards: Iterable[int], trump: int) -> np.ndarray:
    """Return the indicator vector of a set of cards, with suits reordered trump first.

    Args:
        cards: Cards in 0..39, in any order.
        trump: Trump suit in 0..3.

    Returns:
        A float32 array of length 40 with 1 at the reordered index of each card, 0 elsewhere.
    """
    v = np.zeros(NUM_CARDS, dtype=np.float32)
    v[[relative_card(c, trump) for c in cards]] = 1.0
    return v


def encode_state(obs: Observation) -> np.ndarray:
    """Return the state vector of what the player to move sees, with suits reordered trump first.

    Blocks in order, card blocks of 40 and suit blocks of 4 both trump first; seats relative to
    the observer (0 me, 1 next, 2 partner, 3 previous):
    own hand (40); cards played in completed tricks by seats 0..3 (160); cards on the current
    trick by seats 1..3 (120); cards seats 1..3 may hold (120); fewest and most cards of each
    suit for seats 1..3, divided by 10 (24); unseen cards per suit, divided by 10 (4); own master
    cards (40); seat winning the current trick, one-hot (4); current trick safe (1); seat that
    chose trump, one-hot (4); cricca declared (1); thirds taken by us and by them, divided by
    35 (2).

    Args:
        obs: What the player to move can see of the hand, with trump chosen.

    Returns:
        A float32 array of length STATE_SIZE with values in [0, 1].
    """
    trump = obs.trump
    order = sorted(range(NUM_SUITS), key=lambda s: relative_suit(s, trump))
    played = [[] for _ in range(NUM_PLAYERS)]
    for leader, cards in obs.past_tricks:
        for i, c in enumerate(cards):
            played[(leader + i) % NUM_PLAYERS].append(c)
    on_trick = [[] for _ in range(NUM_PLAYERS)]
    for i, c in enumerate(obs.trick):
        on_trick[(obs.leader + i) % NUM_PLAYERS].append(c)
    possible = possible_cards(obs)
    low, high = suit_count_bounds(obs)
    unseen = unseen_counts(obs)
    winner = np.zeros(NUM_PLAYERS, dtype=np.float32)
    if obs.trick:
        winner[current_winner(obs)[0]] = 1.0
    chooser = np.zeros(NUM_PLAYERS, dtype=np.float32)
    chooser[obs.chooser] = 1.0
    others = range(1, NUM_PLAYERS)
    blocks = [
        cards_vector(obs.hand, trump),
        *(cards_vector(played[p], trump) for p in range(NUM_PLAYERS)),
        *(cards_vector(on_trick[p], trump) for p in others),
        *(cards_vector(possible[p], trump) for p in others),
        np.array([low[p][s] for p in others for s in order]) / NUM_STRENGTHS,
        np.array([high[p][s] for p in others for s in order]) / NUM_STRENGTHS,
        np.array([unseen[s] for s in order]) / NUM_STRENGTHS,
        cards_vector([c for c in obs.hand if is_master(c, obs)], trump),
        winner,
        np.array([trick_is_safe(obs)]),
        chooser,
        np.array([obs.cricca]),
        np.array(points_taken(obs)) / TOTAL_THIRDS,
    ]
    return np.concatenate(blocks, dtype=np.float32)


def encode_action(card: int, trump: int) -> np.ndarray:
    """Return the one-hot vector of a card to play, with suits reordered trump first.

    Args:
        card: Card in 0..39.
        trump: Trump suit in 0..3.

    Returns:
        A float32 array of length 40 with a single 1 at the card's reordered index.
    """
    return cards_vector((card,), trump)


def action_features(obs: Observation, cards: Sequence[int]) -> np.ndarray:
    """Return features that depend on both the state and the card to play, one row per card.

    Columns, all in [0, 1]: (0) the card would win the trick now; (1) the trick would be won by
    our team and no opponent still to play could beat it; (2) it beats the partner, who was
    winning; (3) it cuts with trump; (4, 5) thirds on the trick with the card, plus the
    last-trick bonus, divided by MAX_TRICK_THIRDS, times column 0 and times column 1; (6) it is
    trump; (7) its thirds, divided by 3; (8) it is a master card; (9) stronger cards of its
    suit not seen yet, divided by 10; (10) own cards of its suit left after it, divided by 10;
    (11, 12) leading a suit in which an opponent, or the partner, holds no card.

    Args:
        obs: What the player to move can see of the hand, with trump chosen.
        cards: Cards in the player's hand to compute the features for, usually the legal ones.

    Returns:
        A float32 array of shape (len(cards), NUM_ACTION_FEATURES).
    """
    trump, trick = obs.trump, obs.trick
    possible = possible_cards(obs)
    low, high = suit_count_bounds(obs)
    seen = seen_cards(obs)
    opponents = [p for p in range(1, NUM_PLAYERS - len(trick)) if p % 2 == 1]
    partner_wins = bool(trick) and current_winner(obs)[0] == 2
    led = suit(trick[0]) if trick else None
    on_table = sum(CARD_POINTS[strength(c)] for c in trick)
    if len(obs.past_tricks) == HAND_SIZE - 1:
        on_table += LAST_TRICK_THIRDS
    rows = []
    for a in cards:
        s, f = suit(a), strength(a)
        played = (*trick, a)
        position = trick_winner(list(played), trump)
        wins = position == len(trick)
        ours = (obs.leader + position) % NUM_PLAYERS % 2 == 0
        safe = ours and not can_beat(played, trump, opponents, possible, low)
        stake = (on_table + CARD_POINTS[f]) / MAX_TRICK_THIRDS
        stronger = sum(NUM_STRENGTHS * s + g not in seen for g in range(f + 1, NUM_STRENGTHS))
        left = sum(suit(c) == s for c in obs.hand) - 1
        rows.append(
            [
                wins,
                safe,
                partner_wins and wins,
                bool(trick) and s == trump and led != trump,
                stake * wins,
                stake * safe,
                s == trump,
                CARD_POINTS[f] / 3,
                is_master(a, obs),
                stronger / NUM_STRENGTHS,
                left / NUM_STRENGTHS,
                not trick and (high[1][s] == 0 or high[3][s] == 0),
                not trick and high[2][s] == 0,
            ]
        )
    return np.array(rows, dtype=np.float32).reshape(len(cards), NUM_ACTION_FEATURES)


def encode_pairs(obs: Observation, cards: Sequence[int]) -> np.ndarray:
    """Return the input rows of the value model, one per card: state, card and their features.

    Args:
        obs: What the player to move can see of the hand, with trump chosen.
        cards: Cards in the player's hand to encode, usually the legal ones.

    Returns:
        A float32 array of shape (len(cards), PAIR_SIZE); each row joins encode_state(obs),
        encode_action(card, obs.trump) and the card's row of action_features.
    """
    n = len(cards)
    state = np.broadcast_to(encode_state(obs), (n, STATE_SIZE))
    actions = np.array([encode_action(c, obs.trump) for c in cards]).reshape(n, NUM_CARDS)
    return np.concatenate([state, actions, action_features(obs, cards)], axis=1)


def encode_trump_choice(hand: Sequence[int], trump: int, cricca: bool) -> np.ndarray:
    """Return the vector of a trump choice, with the hand in a canonical suit order.

    Trump comes first; the other three suits follow from the longest to the shortest, ties broken
    by their strengths compared from the highest down. Hands that differ only by a permutation of
    the non-trump suits get the same vector.

    Args:
        hand: The chooser's cards in 0..39, in any order.
        trump: Candidate trump suit in 0..3.
        cricca: Whether the cricca is declared with this choice.

    Returns:
        A float32 array of length TRUMP_CHOICE_SIZE: the cards in four blocks of 10 strengths,
        then 1 if the cricca is declared, 0 otherwise.
    """
    strengths = [
        sorted((strength(c) for c in hand if suit(c) == s), reverse=True) for s in range(NUM_SUITS)
    ]
    side = sorted(
        (s for s in range(NUM_SUITS) if s != trump),
        key=lambda s: (len(strengths[s]), strengths[s]),
        reverse=True,
    )
    v = np.zeros(TRUMP_CHOICE_SIZE, dtype=np.float32)
    for block, s in enumerate([trump, *side]):
        v[[NUM_STRENGTHS * block + k for k in strengths[s]]] = 1.0
    v[-1] = float(cricca)
    return v
