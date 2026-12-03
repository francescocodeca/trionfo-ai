"""Tests for the deductions a player can make from its own observation."""

from itertools import combinations, product

import numpy as np
import pytest

from trionfo.cards import (
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_STRENGTHS,
    NUM_SUITS,
    RANK_NAMES,
    deal,
    strength,
    suit,
)
from trionfo.cards import card_from_names as card
from trionfo.game import (
    CRICCA_STRENGTHS,
    Observation,
    choose_trump,
    cricca_suits,
    legal_plays,
    new_hand,
    observation,
    play,
    team_thirds,
    to_move,
)
from trionfo.knowledge import (
    _max_flow,
    current_winner,
    is_master,
    known_cards,
    known_voids,
    points_taken,
    possible_cards,
    seen_cards,
    suit_count_bounds,
    trick_is_safe,
    unseen_counts,
)
from trionfo.rules import legal_cards, trick_winner


def make_obs(hand, trick=(), past_tricks=(), leader=0, chooser=0, cricca=False):
    return Observation(
        hand=tuple(sorted(hand)),
        chooser=chooser,
        trump=3,
        cricca=cricca,
        leader=leader,
        trick=tuple(trick),
        past_tricks=tuple(past_tricks),
    )


def test_seen_cards_joins_hand_current_trick_and_past_tricks():
    hand = [card("4", "denari"), card("Re", "coppe")]
    trick = [card("3", "spade")]
    past = [(1, (card("5", "bastoni"), card("6", "bastoni"), card("7", "bastoni"), 0))]
    obs = make_obs(hand, trick, past)
    assert seen_cards(obs) == set(hand) | set(trick) | set(past[0][1])


@pytest.mark.parametrize("s", range(NUM_SUITS))
def test_is_master_the_three_is_always_master(s):
    three = 10 * s + 9
    assert is_master(three, make_obs([three]))


def test_is_master_ace_is_not_master_at_the_start():
    ace = card("Asso", "coppe")
    assert not is_master(ace, make_obs([ace]))


def test_is_master_ace_is_master_with_two_and_three_in_hand():
    hand = [card("Asso", "coppe"), card("2", "coppe"), card("3", "coppe")]
    assert is_master(card("Asso", "coppe"), make_obs(hand))


def test_is_master_ace_is_master_with_higher_cards_played():
    ace = card("Asso", "coppe")
    past = [(2, (card("3", "coppe"), card("4", "coppe"), card("5", "coppe"), card("6", "coppe")))]
    assert not is_master(ace, make_obs([ace], past_tricks=past))
    trick = [card("2", "coppe")]
    assert is_master(ace, make_obs([ace], trick, past))


def test_is_master_card_on_the_trick_counts_cards_in_my_hand():
    king = card("Re", "spade")
    hand = [card("Asso", "spade"), card("2", "spade"), card("3", "spade")]
    assert is_master(king, make_obs(hand, trick=[king]))
    assert not is_master(king, make_obs(hand[1:], trick=[king]))


def test_is_master_ignores_cards_of_other_suits():
    ace = card("Asso", "denari")
    hand = [ace, card("2", "coppe"), card("3", "spade"), card("3", "bastoni")]
    assert not is_master(ace, make_obs(hand))


@pytest.mark.parametrize("seed", range(20))
def test_is_master_matches_the_complete_state(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), seed % NUM_SUITS, False)
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        obs = observation(state, seat)
        others = [c for other in range(NUM_PLAYERS) if other != seat for c in state.hands[other]]
        for c in obs.hand + obs.trick:
            truth = not any(suit(x) == suit(c) and strength(x) > strength(c) for x in others)
            assert is_master(c, obs) == truth
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


def test_known_voids_is_empty_before_any_card():
    assert known_voids(make_obs([card("4", "denari")])) == [set(), set(), set(), set()]


def test_known_voids_marks_who_did_not_follow_in_a_past_trick():
    cards = (card("4", "coppe"), card("Re", "coppe"), card("5", "spade"), card("3", "coppe"))
    obs = make_obs([], past_tricks=[(1, cards)])
    assert known_voids(obs) == [set(), set(), set(), {1}]


def test_known_voids_uses_the_current_trick_and_never_marks_the_leader():
    trick = [card("Asso", "denari"), card("6", "bastoni")]
    obs = make_obs([], trick=trick, leader=2)
    assert known_voids(obs) == [set(), set(), set(), {0}]


def test_known_voids_marks_a_trump_lead_not_followed():
    cards = (card("4", "bastoni"), card("5", "bastoni"), card("7", "coppe"), card("Asso", "spade"))
    obs = make_obs([], past_tricks=[(0, cards)])
    assert known_voids(obs) == [set(), set(), {3}, {3}]


@pytest.mark.parametrize("seed", range(20))
def test_known_voids_are_true_in_the_complete_state(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), seed % NUM_SUITS, False)
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        for rel, suits in enumerate(known_voids(observation(state, seat))):
            hand = state.hands[(seat + rel) % NUM_PLAYERS]
            assert not any(suit(c) in suits for c in hand)
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


def test_unseen_counts_at_the_start_count_the_other_players_cards():
    hand = [card("4", "denari"), card("3", "denari"), card("Re", "coppe")]
    assert unseen_counts(make_obs(hand)) == [8, 9, 10, 10]


def test_unseen_counts_subtract_cards_played_in_every_trick():
    hand = [card("Asso", "spade")]
    trick = [card("2", "spade")]
    cards = (card("4", "spade"), card("5", "spade"), card("6", "coppe"), card("7", "bastoni"))
    obs = make_obs(hand, trick, [(0, cards)])
    assert unseen_counts(obs) == [10, 9, 6, 9]


@pytest.mark.parametrize("seed", range(20))
def test_unseen_counts_match_the_complete_state(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), seed % NUM_SUITS, False)
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        others = [c for other in range(NUM_PLAYERS) if other != seat for c in state.hands[other]]
        truth = [sum(suit(c) == s for c in others) for s in range(NUM_SUITS)]
        assert unseen_counts(observation(state, seat)) == truth
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


@pytest.mark.parametrize(
    ("leader", "trick", "expected"),
    [
        (2, [("Re", "coppe")], (2, ("Re", "coppe"))),
        (1, [("Re", "coppe"), ("3", "coppe")], (2, ("3", "coppe"))),
        (3, [("4", "denari"), ("Asso", "spade")], (3, ("4", "denari"))),
        (1, [("3", "denari"), ("4", "bastoni"), ("Asso", "denari")], (2, ("4", "bastoni"))),
    ],
)
def test_current_winner_gives_relative_seat_and_card(leader, trick, expected):
    obs = make_obs([], trick=[card(*c) for c in trick], leader=leader)
    assert current_winner(obs) == (expected[0], card(*expected[1]))


@pytest.mark.parametrize("seed", range(20))
def test_current_winner_agrees_with_the_engine_when_the_last_card_does_not_win(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), seed % NUM_SUITS, False)
    while not all(hand == () for hand in state.hands):
        if len(state.trick) == NUM_PLAYERS - 1:
            seat = to_move(state)
            winner, _ = current_winner(observation(state, seat))
            for c in legal_plays(state):
                next_leader = play(state, c).leader
                if next_leader != seat:
                    assert (next_leader - seat) % NUM_PLAYERS == winner
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


@pytest.mark.parametrize(
    ("past", "expected"),
    [
        # No completed trick yet.
        ([], (0, 0)),
        # Seat 1 leads denari, the 3 of trump wins it for seat 3: Asso 3 + Re 1 + 3 1 = 5.
        ([(1, (("Asso", "denari"), ("Re", "denari"), ("3", "bastoni"), ("4", "denari")))], (0, 5)),
        # Then seat 3 leads coppe and the 2 of coppe wins it for seat 0: Fante 1 + 2 1 = 2.
        (
            [
                (1, (("Asso", "denari"), ("Re", "denari"), ("3", "bastoni"), ("4", "denari"))),
                (3, (("Fante", "coppe"), ("2", "coppe"), ("5", "coppe"), ("6", "spade"))),
            ],
            (2, 5),
        ),
    ],
)
def test_points_taken_gives_card_thirds_to_the_winners_team(past, expected):
    past_tricks = [(leader, tuple(card(*c) for c in cards)) for leader, cards in past]
    assert points_taken(make_obs([], past_tricks=past_tricks)) == expected


@pytest.mark.parametrize("seed", range(20))
def test_points_taken_at_the_end_match_the_engine_for_every_seat(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), seed % NUM_SUITS, False)
    while not all(hand == () for hand in state.hands):
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])
    thirds = team_thirds(state)
    for seat in range(NUM_PLAYERS):
        mine, theirs = points_taken(observation(state, seat))
        assert (mine, theirs) == (thirds[seat % 2], thirds[1 - seat % 2])


ACE, TWO, THREE = card("Asso", "bastoni"), card("2", "bastoni"), card("3", "bastoni")
FIRST_TRICK = (1, (ACE, card("4", "bastoni"), card("5", "bastoni"), card("6", "bastoni")))


@pytest.mark.parametrize(
    ("trick", "chooser", "cricca", "expected"),
    [
        # Seat 1 declared and led the Ace: its 2 and 3 of trump are still in its hand.
        ([], 1, True, [set(), {TWO, THREE}, set(), set()]),
        # Seat 1 has now led the 3 of trump too: only the 2 is left.
        ([THREE], 1, True, [set(), {TWO}, set(), set()]),
        # Same cards, no cricca declared: nothing is known.
        ([], 1, False, [set(), set(), set(), set()]),
    ],
)
def test_known_cards_places_the_cricca_cards_not_played_yet(trick, chooser, cricca, expected):
    obs = make_obs(
        [], trick=trick, past_tricks=[FIRST_TRICK], leader=1, chooser=chooser, cricca=cricca
    )
    assert known_cards(obs) == expected


def test_known_cards_is_empty_when_the_observer_declared_the_cricca():
    assert known_cards(make_obs([ACE, TWO, THREE], cricca=True)) == [set()] * NUM_PLAYERS


@pytest.mark.parametrize("seed", range(20))
def test_known_cards_match_the_complete_state_after_a_cricca(seed):
    rng = np.random.default_rng(seed)
    chooser = seed % NUM_PLAYERS
    hands = deal(rng)
    while not cricca_suits(tuple(hands[chooser])):
        hands = deal(rng)
    trump = cricca_suits(tuple(hands[chooser]))[0]
    cricca_cards = {NUM_STRENGTHS * trump + f for f in CRICCA_STRENGTHS}
    state = choose_trump(new_hand(hands, chooser), trump, True)
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        known = known_cards(observation(state, seat))
        for rel in range(NUM_PLAYERS):
            other = (seat + rel) % NUM_PLAYERS
            in_hand = cricca_cards & set(state.hands[other])
            assert known[rel] == (in_hand if other == chooser and rel != 0 else set())
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


ALL_SEATS = {1, 2, 3}


@pytest.mark.parametrize(
    ("supply", "capacity", "allowed", "expected"),
    [
        # Nothing to place.
        ([0, 0, 0, 0], [0, 1, 1, 1], [ALL_SEATS] * 4, 0),
        # No voids and enough room: every card finds a place.
        ([2, 1, 0, 0], [0, 1, 1, 1], [ALL_SEATS] * 4, 3),
        # 1 coppa and 3 spade, seat 1 void in coppe: the coppa goes to seat 2, all 4 fit.
        ([0, 1, 3, 0], [0, 2, 2, 0], [ALL_SEATS, {2, 3}, ALL_SEATS, ALL_SEATS], 4),
        # Same, but coppe closed to seat 2 too: the coppa only fits in seat 3, which is full.
        ([0, 1, 3, 0], [0, 2, 2, 0], [ALL_SEATS, {3}, ALL_SEATS, ALL_SEATS], 3),
        # Three denari that only seat 1 may hold, with one free place.
        ([3, 0, 0, 0], [0, 1, 1, 1], [{1}, ALL_SEATS, ALL_SEATS, ALL_SEATS], 1),
        # Two suits that only seat 1 may hold: room is 2 in total but 1 for them.
        ([1, 1, 0, 0], [0, 1, 1, 0], [{1}, {1}, ALL_SEATS, ALL_SEATS], 1),
    ],
)
def test_max_flow_places_as_many_cards_as_the_constraints_allow(
    supply, capacity, allowed, expected
):
    assert _max_flow(supply, capacity, allowed) == expected


def test_suit_count_bounds_at_the_start_with_ten_denari_in_hand():
    low, high = suit_count_bounds(make_obs([card(r, "denari") for r in RANK_NAMES]))
    assert low == ((10, 0, 0, 0),) + ((0, 0, 0, 0),) * 3
    assert high == ((10, 0, 0, 0),) + ((0, 10, 10, 10),) * 3


def brute_force_bounds(supply, capacity, allowed):
    """Return min and max of each (seat, suit) count over every split, by enumeration."""
    seats = range(1, NUM_PLAYERS)
    rows = [
        [
            x
            for x in product(*(range(capacity[p] + 1) if p in a else [0] for p in seats))
            if sum(x) == n
        ]
        for n, a in zip(supply, allowed, strict=True)
    ]
    splits = [
        t
        for t in product(*rows)
        if all(sum(row[i] for row in t) == capacity[p] for i, p in enumerate(seats))
    ]
    low = [[min(t[s][i] for t in splits) for s in range(NUM_SUITS)] for i in range(len(seats))]
    high = [[max(t[s][i] for t in splits) for s in range(NUM_SUITS)] for i in range(len(seats))]
    return [[0] * NUM_SUITS, *low], [[0] * NUM_SUITS, *high]


@pytest.mark.parametrize("seed", range(20))
def test_suit_count_bounds_hold_the_truth_and_match_enumeration(seed):
    rng = np.random.default_rng(seed)
    hands = deal(rng)
    chooser = seed % NUM_PLAYERS
    cricca = cricca_suits(tuple(hands[chooser]))
    trump = cricca[0] if cricca else seed % NUM_SUITS
    state = choose_trump(new_hand(hands, chooser), trump, bool(cricca))
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        obs = observation(state, seat)
        low, high = suit_count_bounds(obs)
        for rel in range(NUM_PLAYERS):
            held = state.hands[(seat + rel) % NUM_PLAYERS]
            for s in range(NUM_SUITS):
                assert low[rel][s] <= sum(suit(c) == s for c in held) <= high[rel][s]
        if len(obs.past_tricks) >= 5:
            known = known_cards(obs)
            voids = known_voids(obs)
            supply = unseen_counts(obs)
            for c in set().union(*known):
                supply[suit(c)] -= 1
            others = range(1, NUM_PLAYERS)
            capacity = [0] + [
                len(state.hands[(seat + p) % NUM_PLAYERS]) - len(known[p]) for p in others
            ]
            allowed = [{p for p in others if s not in voids[p]} for s in range(NUM_SUITS)]
            free_low, free_high = brute_force_bounds(supply, capacity, allowed)
            for rel in range(1, NUM_PLAYERS):
                for s in range(NUM_SUITS):
                    fixed = sum(suit(c) == s for c in known[rel])
                    assert low[rel][s] == free_low[rel][s] + fixed
                    assert high[rel][s] == free_high[rel][s] + fixed
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


def test_possible_cards_at_the_start_are_all_the_cards_i_do_not_hold():
    hand = [card(r, "denari") for r in RANK_NAMES]
    possible = possible_cards(make_obs(hand))
    assert possible[0] == set(hand)
    assert possible[1:] == [set(range(10, 40))] * 3


def test_possible_cards_keep_the_cricca_cards_with_the_chooser():
    hand = [card(r, "denari") for r in RANK_NAMES[:9]]
    obs = make_obs(hand, past_tricks=[FIRST_TRICK], leader=1, chooser=1, cricca=True)
    possible = possible_cards(obs)
    assert {TWO, THREE} <= possible[1]
    assert not {TWO, THREE} & (possible[2] | possible[3])


@pytest.mark.parametrize("seed", range(20))
def test_possible_cards_contain_the_true_hands_and_no_known_void(seed):
    rng = np.random.default_rng(seed)
    hands = deal(rng)
    chooser = seed % NUM_PLAYERS
    cricca = cricca_suits(tuple(hands[chooser]))
    trump = cricca[0] if cricca else seed % NUM_SUITS
    state = choose_trump(new_hand(hands, chooser), trump, bool(cricca))
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        obs = observation(state, seat)
        possible = possible_cards(obs)
        voids = known_voids(obs)
        for rel in range(NUM_PLAYERS):
            assert set(state.hands[(seat + rel) % NUM_PLAYERS]) <= possible[rel]
            assert not any(suit(c) in voids[rel] for c in possible[rel])
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


@pytest.mark.parametrize(
    ("trick", "expected"),
    [
        # I lead: no card is winning yet.
        ([], False),
        # Partner leads the 3 of trump: nothing can beat it.
        ([("3", "bastoni"), ("4", "bastoni")], True),
        # Partner leads the 3 of coppe: seat 1 may be void in coppe and cut.
        ([("3", "coppe"), ("4", "coppe")], False),
        # Partner leads the Asso of coppe: the 2 and 3 of coppe are unseen.
        ([("Asso", "coppe"), ("4", "coppe")], False),
        # I play last: whatever wins now wins the trick.
        ([("4", "coppe"), ("5", "coppe"), ("Re", "spade")], True),
    ],
)
def test_trick_is_safe_at_the_first_trick(trick, expected):
    hand = [card(r, "denari") for r in RANK_NAMES]
    leader = (NUM_PLAYERS - len(trick)) % NUM_PLAYERS
    obs = make_obs(hand, trick=[card(*c) for c in trick], leader=leader)
    assert trick_is_safe(obs) == expected


def brute_force_safe(obs, sizes):
    """Return whether no player after the observer can beat the trick in any split."""
    known = known_cards(obs)
    voids = known_voids(obs)
    free = set(range(NUM_CARDS)) - seen_cards(obs) - set().union(*known)
    n1, n2, _ = (sizes[p] - len(known[p]) for p in range(1, NUM_PLAYERS))
    for first in combinations(sorted(free), n1):
        rest = sorted(free - set(first))
        for second in combinations(rest, n2):
            third = set(rest) - set(second)
            hands = [set(), known[1] | set(first), known[2] | set(second), known[3] | third]
            if any(suit(c) in voids[p] for p in range(NUM_PLAYERS) for c in hands[p]):
                continue
            for p in range(1, NUM_PLAYERS - len(obs.trick)):
                for c in legal_cards(sorted(hands[p]), list(obs.trick)):
                    if trick_winner([*obs.trick, c], obs.trump) == len(obs.trick):
                        return False
    return True


@pytest.mark.parametrize("seed", range(20))
def test_trick_is_safe_holds_in_the_true_hands_and_matches_enumeration(seed):
    rng = np.random.default_rng(seed)
    hands = deal(rng)
    chooser = seed % NUM_PLAYERS
    cricca = cricca_suits(tuple(hands[chooser]))
    trump = cricca[0] if cricca else seed % NUM_SUITS
    state = choose_trump(new_hand(hands, chooser), trump, bool(cricca))
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        obs = observation(state, seat)
        safe = trick_is_safe(obs)
        if safe:
            for p in range(1, NUM_PLAYERS - len(obs.trick)):
                held = list(state.hands[(seat + p) % NUM_PLAYERS])
                for c in legal_cards(held, list(obs.trick)):
                    assert trick_winner([*obs.trick, c], obs.trump) != len(obs.trick)
        if obs.trick and len(obs.past_tricks) >= 6:
            sizes = [len(state.hands[(seat + p) % NUM_PLAYERS]) for p in range(NUM_PLAYERS)]
            assert safe == brute_force_safe(obs, sizes)
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])
