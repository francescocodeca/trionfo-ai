"""Tests for the engine of a single hand."""

from dataclasses import replace

import numpy as np
import pytest

from trionfo.cards import NUM_CARDS, NUM_SUITS, SUIT_NAMES, deal
from trionfo.cards import card_from_names as card
from trionfo.game import choose_trump, cricca_suits, new_hand, to_move


@pytest.mark.parametrize("chooser", range(4))
def test_new_hand_starts_empty_with_chooser_to_lead(chooser):
    state = new_hand(deal(np.random.default_rng(0)), chooser)
    assert state.chooser == chooser
    assert state.leader == chooser
    assert state.trump is None
    assert state.cricca is False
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
def test_to_move_goes_clockwise_from_leader(leader, expected_order):
    state = choose_trump(new_hand(deal(np.random.default_rng(0)), leader), 0, False)
    order = [to_move(replace(state, trick=tuple(range(k)))) for k in range(4)]
    assert order == expected_order
