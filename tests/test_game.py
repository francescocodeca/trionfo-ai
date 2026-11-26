"""Tests for the engine of a single hand."""

import numpy as np
import pytest

from trionfo.cards import NUM_CARDS, deal
from trionfo.game import new_hand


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
    assert sorted(card for hand in state.hands for card in hand) == list(range(NUM_CARDS))


def test_new_hand_sorts_unsorted_hands():
    state = new_hand([[5, 1, 3], [9, 0], [2], [8, 4]], 0)
    assert state.hands == ((1, 3, 5), (0, 9), (2,), (4, 8))
