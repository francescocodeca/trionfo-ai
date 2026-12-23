"""Tests for the engine of a single hand."""

from dataclasses import replace

import numpy as np
import pytest

from trionfo.cards import NUM_CARDS, NUM_SUITS, SUIT_NAMES, deal
from trionfo.cards import card_from_names as card
from trionfo.game import (
    can_cancel,
    cancel,
    cancellable_deal,
    choose_trump,
    chooser_margin,
    cricca_suits,
    first_chooser,
    hand_points,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    team_thirds,
    to_move,
)
from trionfo.rules import legal_cards


@pytest.mark.parametrize("seat", range(4))
def test_first_chooser_is_the_holder_of_the_4_of_denari(seat):
    hands = [
        [card("3", "denari")],
        [card("Re", "coppe")],
        [card("4", "spade")],
        [card("Asso", "bastoni")],
    ]
    hands[seat].append(card("4", "denari"))
    assert first_chooser(hands) == seat


@pytest.mark.parametrize("seed", range(20))
def test_first_chooser_on_dealt_hands(seed):
    hands = deal(np.random.default_rng(seed))
    assert card("4", "denari") in hands[first_chooser(hands)]


@pytest.mark.parametrize("chooser", range(4))
def test_new_hand_starts_empty_with_chooser_to_lead(chooser):
    state = new_hand(deal(np.random.default_rng(0)), chooser)
    assert state.chooser == chooser
    assert state.leader == chooser
    assert state.trump is None
    assert state.cricca is False
    assert state.cancelled is False
    assert state.trick == ()
    assert state.past_tricks == ()


@pytest.mark.parametrize("seed", range(20))
def test_new_hand_keeps_the_deal_as_sorted_tuples(seed):
    hands = deal(np.random.default_rng(seed))
    state = new_hand(hands, 0)
    assert state.hands == tuple(tuple(hand) for hand in hands)
    assert all(hand == tuple(sorted(hand)) for hand in state.hands)
    assert sorted(c for hand in state.hands for c in hand) == list(range(NUM_CARDS))


def test_new_hand_sorts_unsorted_hands():
    state = new_hand([[5, 1, 3], [9, 0], [2], [8, 4]], 0)
    assert state.hands == ((1, 3, 5), (0, 9), (2,), (4, 8))


def cricca(suit_name):
    return [card("Asso", suit_name), card("2", suit_name), card("3", suit_name)]


@pytest.mark.parametrize(
    ("hand", "expected"),
    [
        ([], []),
        (cricca("spade"), [2]),
        (cricca("spade") + [card("4", "denari"), card("Re", "coppe")], [2]),
        (cricca("bastoni") + cricca("denari"), [0, 3]),
        ([card("Asso", "coppe"), card("2", "coppe"), card("Re", "coppe")], []),
        ([card("Asso", "coppe"), card("2", "coppe"), card("3", "spade")], []),
    ],
)
def test_cricca_suits_examples(hand, expected):
    assert cricca_suits(tuple(sorted(hand))) == expected


@pytest.mark.parametrize("seed", range(20))
def test_cricca_suits_on_dealt_hands(seed):
    for hand in deal(np.random.default_rng(seed)):
        found = cricca_suits(tuple(hand))
        for s in range(NUM_SUITS):
            has_all_three = set(cricca(SUIT_NAMES[s])) <= set(hand)
            assert (s in found) == has_all_three


@pytest.mark.parametrize(
    ("chooser", "expected_declarations"),
    [(0, [(2, True)]), (1, [(0, True), (1, True)]), (2, [])],
)
def test_legal_trump_choices_declare_only_the_chooser_cricche(chooser, expected_declarations):
    hands = [
        cricca("spade") + [card("4", "denari")],
        cricca("denari") + cricca("coppe"),
        [card("Asso", "bastoni"), card("2", "bastoni"), card("Re", "bastoni")],
        [card("3", "bastoni"), card("5", "coppe")],
    ]
    choices = legal_trump_choices(new_hand(hands, chooser))
    expected = [(s, False) for s in range(NUM_SUITS)] + expected_declarations
    assert choices == sorted(expected)


@pytest.mark.parametrize("seed", range(20))
def test_legal_trump_choices_on_dealt_hands(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % 4)
    choices = legal_trump_choices(state)
    assert choices == sorted(set(choices))
    assert [s for s, declared in choices if not declared] == list(range(NUM_SUITS))
    declared_suits = [s for s, declared in choices if declared]
    assert declared_suits == cricca_suits(state.hands[state.chooser])


@pytest.mark.parametrize(
    ("chooser_cards", "expected"),
    [
        ([], True),
        ([card("Asso", "denari"), card("Fante", "coppe")], True),
        ([card("Asso", "denari"), card("Fante", "coppe"), card("3", "spade")], False),
        ([card(r, "bastoni") for r in ("3", "2", "Re", "Cavallo")], True),
        ([card(r, "bastoni") for r in ("3", "2", "Re", "Cavallo", "Fante")], False),
    ],
)
def test_can_cancel_counts_only_card_points_of_the_chooser(chooser_cards, expected):
    others = [card("Asso", s) for s in ("coppe", "spade", "bastoni")]
    hands = [chooser_cards, others, [], []]
    assert can_cancel(new_hand(hands, 0)) is expected
    assert can_cancel(new_hand(hands, 1)) is False


@pytest.mark.parametrize("seed", range(20))
def test_cancellable_deal_is_the_first_deal_the_chooser_may_cancel(seed):
    chooser = seed % 4
    hands = cancellable_deal(np.random.default_rng(seed), chooser)
    assert sorted(c for hand in hands for c in hand) == list(range(NUM_CARDS))
    rng = np.random.default_rng(seed)
    deals = [deal(rng)]
    while not can_cancel(new_hand(deals[-1], chooser)):
        deals.append(deal(rng))
    assert hands == deals[-1]


@pytest.mark.parametrize("chooser", range(4))
def test_cancel_sets_only_cancelled(chooser):
    before = new_hand(deal(np.random.default_rng(0)), chooser)
    after = cancel(before)
    assert after.cancelled is True
    assert replace(after, cancelled=False) == before


@pytest.mark.parametrize("seed", range(20))
def test_cancelled_hand_scores_nothing(seed):
    state = cancel(new_hand(deal(np.random.default_rng(seed)), seed % 4))
    assert team_thirds(state) == (0, 0)
    assert hand_points(state) == (0, 0)
    assert chooser_margin(state) == 0


@pytest.mark.parametrize("trump", range(NUM_SUITS))
@pytest.mark.parametrize("declared", [False, True])
def test_choose_trump_sets_only_trump_and_cricca(trump, declared):
    before = new_hand(deal(np.random.default_rng(0)), 1)
    after = choose_trump(before, trump, declared)
    assert after.trump == trump
    assert after.cricca is declared
    assert (after.hands, after.chooser, after.leader) == (before.hands, 1, 1)
    assert (after.trick, after.past_tricks) == ((), ())
    assert before.trump is None
    assert before.cricca is False


@pytest.mark.parametrize(
    ("leader", "expected_order"),
    [(0, [0, 1, 2, 3]), (1, [1, 2, 3, 0]), (2, [2, 3, 0, 1]), (3, [3, 0, 1, 2])],
)
def test_to_move_follows_seat_order_from_leader(leader, expected_order):
    state = choose_trump(new_hand(deal(np.random.default_rng(0)), leader), 0, False)
    order = [to_move(replace(state, trick=tuple(range(k)))) for k in range(4)]
    assert order == expected_order


def small_hand():
    hands = [
        [card("7", "spade"), card("Fante", "denari")],
        [card("3", "coppe"), card("4", "spade")],
        [card("Re", "coppe"), card("5", "bastoni")],
        [card("4", "coppe"), card("Asso", "denari")],
    ]
    return choose_trump(new_hand(hands, 1), SUIT_NAMES.index("spade"), False)


def test_play_moves_the_card_from_hand_to_trick():
    before = small_hand()
    after = play(before, card("3", "coppe"))
    assert after.trick == (card("3", "coppe"),)
    assert after.hands[1] == (card("4", "spade"),)
    assert after.hands[0] == before.hands[0]
    assert after.hands[2:] == before.hands[2:]
    assert (after.leader, after.past_tricks) == (1, ())
    assert before.trick == ()
    assert before.hands[1] == (card("3", "coppe"), card("4", "spade"))


def test_play_completes_tricks_and_the_winner_leads():
    first = (card("3", "coppe"), card("Re", "coppe"), card("4", "coppe"), card("7", "spade"))
    second = (
        card("Fante", "denari"),
        card("4", "spade"),
        card("5", "bastoni"),
        card("Asso", "denari"),
    )
    state = small_hand()
    for c in first:
        state = play(state, c)
    assert (state.leader, state.trick) == (0, ())
    assert state.past_tricks == ((1, first),)
    for c in second:
        state = play(state, c)
    assert (state.leader, state.trick) == (1, ())
    assert state.past_tricks == ((1, first), (0, second))
    assert state.hands == ((), (), (), ())


@pytest.mark.parametrize("seed", range(20))
def test_play_full_random_hands_keep_every_card_once(seed):
    rng = np.random.default_rng(seed)
    chooser, trump = seed % 4, (seed // 4) % NUM_SUITS
    state = choose_trump(new_hand(deal(rng), chooser), trump, False)
    for _ in range(NUM_CARDS):
        hand = state.hands[to_move(state)]
        state = play(state, int(rng.choice(legal_cards(list(hand), list(state.trick)))))
        played = [c for _, trick in state.past_tricks for c in trick]
        cards = [c for hand in state.hands for c in hand] + list(state.trick) + played
        assert sorted(cards) == list(range(NUM_CARDS))
    assert state.hands == ((), (), (), ())
    assert state.trick == ()
    assert len(state.past_tricks) == 10
    assert state.past_tricks[0][0] == chooser


def cricca_hand(declared):
    hands = [
        cricca("coppe") + [card("4", "denari")],
        [card("5", "coppe"), card("Re", "spade"), card("6", "bastoni"), card("7", "denari")],
        [
            card("Fante", "spade"),
            card("Cavallo", "bastoni"),
            card("5", "denari"),
            card("6", "denari"),
        ],
        [card("4", "coppe"), card("4", "spade"), card("4", "bastoni"), card("Re", "denari")],
    ]
    return choose_trump(new_hand(hands, 0), SUIT_NAMES.index("coppe"), declared)


@pytest.mark.parametrize(
    ("declared", "expected_lead"),
    [
        (True, [card("Asso", "coppe")]),
        (
            False,
            [card("4", "denari"), card("Asso", "coppe"), card("2", "coppe"), card("3", "coppe")],
        ),
    ],
)
def test_legal_plays_cricca_forces_the_ace_only_at_the_first_lead(declared, expected_lead):
    state = cricca_hand(declared)
    assert legal_plays(state) == expected_lead
    state = play(state, card("Asso", "coppe"))
    assert legal_plays(state) == [card("5", "coppe")]
    state = play(state, card("5", "coppe"))
    assert legal_plays(state) == list(state.hands[2])
    state = play(state, card("Fante", "spade"))
    assert legal_plays(state) == [card("4", "coppe")]
    state = play(state, card("4", "coppe"))
    assert state.leader == 0
    assert legal_plays(state) == [card("4", "denari"), card("2", "coppe"), card("3", "coppe")]


def test_team_thirds_gives_tricks_and_last_trick_to_the_winners():
    state = small_hand()
    for c in [
        card("3", "coppe"),
        card("Re", "coppe"),
        card("4", "coppe"),
        card("7", "spade"),
        card("Fante", "denari"),
        card("4", "spade"),
        card("5", "bastoni"),
        card("Asso", "denari"),
    ]:
        state = play(state, c)
    assert team_thirds(state) == (2, 7)


def random_finished_hand(seed):
    rng = np.random.default_rng(seed)
    chooser, trump = seed % 4, (seed // 4) % NUM_SUITS
    state = choose_trump(new_hand(deal(rng), chooser), trump, False)
    for _ in range(NUM_CARDS):
        state = play(state, int(rng.choice(legal_plays(state))))
    return state


@pytest.mark.parametrize("seed", range(20))
def test_team_thirds_add_up_to_35_in_full_hands(seed):
    first, second = team_thirds(random_finished_hand(seed))
    assert first + second == 35


@pytest.mark.parametrize(("declared", "expected"), [(False, (2, 1)), (True, (5, 1))])
def test_hand_points_round_down_and_add_the_cricca(declared, expected):
    state = cricca_hand(declared)
    for c in [
        card("Asso", "coppe"),
        card("5", "coppe"),
        card("Fante", "spade"),
        card("4", "coppe"),
        card("3", "coppe"),
        card("Re", "spade"),
        card("Cavallo", "bastoni"),
        card("4", "spade"),
        card("2", "coppe"),
        card("6", "bastoni"),
        card("5", "denari"),
        card("4", "bastoni"),
        card("4", "denari"),
        card("7", "denari"),
        card("6", "denari"),
        card("Re", "denari"),
    ]:
        assert c in legal_plays(state)
        state = play(state, c)
    assert team_thirds(state) == (8, 4)
    assert hand_points(state) == expected


@pytest.mark.parametrize("seed", range(20))
def test_hand_points_add_up_to_11_without_cricca(seed):
    first, second = hand_points(random_finished_hand(seed))
    assert first + second == 11


@pytest.mark.parametrize("seed", range(20))
def test_observation_ignores_the_cards_of_the_other_seats(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), (seed // 4) % NUM_SUITS, False)
    for _ in range(seed):
        state = play(state, int(rng.choice(legal_plays(state))))
    seat = seed % 4
    others = [s for s in range(4) if s != seat]
    pool = [int(c) for c in rng.permutation([c for s in others for c in state.hands[s]])]
    hands = list(state.hands)
    for s in others:
        size = len(hands[s])
        hands[s], pool = tuple(sorted(pool[:size])), pool[size:]
    swapped = replace(state, hands=tuple(hands))
    assert swapped.hands != state.hands
    assert observation(swapped, seat) == observation(state, seat)


@pytest.mark.parametrize(
    ("seat", "chooser", "leader", "first_leader", "hand"),
    [
        (0, 1, 0, 1, ()),
        (1, 0, 3, 0, (card("4", "spade"),)),
        (2, 3, 2, 3, (card("5", "bastoni"),)),
        (3, 2, 1, 2, (card("Asso", "denari"),)),
    ],
)
def test_observation_uses_seats_relative_to_the_observer(seat, chooser, leader, first_leader, hand):
    first = (card("3", "coppe"), card("Re", "coppe"), card("4", "coppe"), card("7", "spade"))
    state = small_hand()
    for c in first + (card("Fante", "denari"),):
        state = play(state, c)
    obs = observation(state, seat)
    assert (obs.chooser, obs.leader, obs.hand) == (chooser, leader, hand)
    assert obs.past_tricks == ((first_leader, first),)
    assert obs.trick == (card("Fante", "denari"),)
    assert (obs.trump, obs.cricca) == (SUIT_NAMES.index("spade"), False)


@pytest.mark.parametrize("seed", range(20))
def test_chooser_margin_is_the_lead_of_the_chooser_team(seed):
    state = random_finished_hand(seed)
    thirds = team_thirds(state)
    team = state.chooser % 2
    assert chooser_margin(state) == thirds[team] - thirds[1 - team]
    assert chooser_margin(state) == 2 * thirds[team] - 35


@pytest.mark.parametrize("seed", range(8))
def test_chooser_margin_adds_9_thirds_for_a_declared_cricca(seed):
    state = random_finished_hand(seed)
    assert chooser_margin(replace(state, cricca=True)) == chooser_margin(state) + 9
