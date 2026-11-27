"""Tests for the numeric encoding of observations and actions."""

import pytest

from trionfo.cards import NUM_CARDS, NUM_STRENGTHS, NUM_SUITS
from trionfo.cards import card_from_names as card
from trionfo.encoding import relative_card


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
