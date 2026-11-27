"""Tests for the numeric encoding of observations and actions."""

import numpy as np
import pytest

from trionfo.cards import NUM_CARDS, NUM_STRENGTHS, NUM_SUITS
from trionfo.cards import card_from_names as card
from trionfo.encoding import cards_vector, relative_card, relative_suit


@pytest.mark.parametrize("trump", range(NUM_SUITS))
def test_relative_card_is_a_permutation_with_trump_first(trump):
    assert sorted(relative_card(c, trump) for c in range(NUM_CARDS)) == list(range(NUM_CARDS))
    for f in range(NUM_STRENGTHS):
        assert relative_card(NUM_STRENGTHS * trump + f, trump) == f


def test_relative_card_with_trump_denari_changes_nothing():
    assert [relative_card(c, 0) for c in range(NUM_CARDS)] == list(range(NUM_CARDS))


@pytest.mark.parametrize(
    ("rank", "suit_name", "expected"),
    [
        # Trump spade: spade first, then denari, coppe, bastoni.
        ("3", "spade", 9),
        ("4", "denari", 10),
        ("Re", "coppe", 26),
        ("Asso", "bastoni", 37),
    ],
)
def test_relative_card_with_trump_spade(rank, suit_name, expected):
    assert relative_card(card(rank, suit_name), 2) == expected


def test_cards_vector_puts_ones_at_the_reordered_indices():
    v = cards_vector([card("3", "spade"), card("4", "denari")], 2)
    assert v.shape == (NUM_CARDS,)
    assert v.dtype == np.float32
    assert np.flatnonzero(v).tolist() == [9, 10]


def test_cards_vector_of_no_cards_is_all_zeros():
    assert not cards_vector((), 1).any()


@pytest.mark.parametrize("trump", range(NUM_SUITS))
def test_cards_vector_of_the_whole_deck_is_all_ones(trump):
    assert cards_vector(set(range(NUM_CARDS)), trump).all()


@pytest.mark.parametrize(
    ("trump", "expected"),
    [
        # Position of denari, coppe, spade, bastoni for each trump.
        (0, [0, 1, 2, 3]),
        (1, [1, 0, 2, 3]),
        (2, [1, 2, 0, 3]),
        (3, [1, 2, 3, 0]),
    ],
)
def test_relative_suit_puts_trump_first_and_keeps_the_other_order(trump, expected):
    assert [relative_suit(s, trump) for s in range(NUM_SUITS)] == expected
