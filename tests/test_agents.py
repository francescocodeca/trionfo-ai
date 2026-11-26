"""Tests for the fixed policies."""

import numpy as np
import pytest

from trionfo.agents import fixed_trump_choice
from trionfo.cards import card_from_names as card
from trionfo.cards import deal
from trionfo.game import cricca_suits, legal_trump_choices, new_hand


def cards(ranks, suit_name):
    return [card(rank, suit_name) for rank in ranks]


@pytest.mark.parametrize(
    ("hand", "expected"),
    [
        (
            cards(["Fante", "Cavallo", "Re"], "coppe") + cards(["4", "5", "6", "7"], "spade"),
            (2, False),
        ),
        (cards(["Fante", "Cavallo", "Re"], "coppe") + cards(["4", "5", "6"], "spade"), (1, False)),
        (cards(["3", "4"], "coppe") + cards(["Asso", "4"], "spade"), (1, False)),
        (cards(["Re"], "bastoni") + cards(["Re"], "coppe"), (1, False)),
        (
            cards(["Asso", "2", "3"], "denari") + cards(["4", "5", "6", "7", "Fante"], "spade"),
            (0, True),
        ),
        (
            cards(["Asso", "2", "3"], "bastoni")
            + cards(["Asso", "2", "3"], "coppe")
            + cards(["4", "5", "6", "7"], "spade"),
            (1, True),
        ),
        (
            cards(["Asso", "2", "3"], "coppe")
            + cards(["4", "Asso", "2", "3"], "bastoni")
            + cards(["5", "6", "7"], "spade"),
            (3, True),
        ),
    ],
)
def test_fixed_trump_choice_examples(hand, expected):
    assert fixed_trump_choice(tuple(sorted(hand))) == expected


@pytest.mark.parametrize("seed", range(20))
def test_fixed_trump_choice_is_legal_and_declares_every_cricca(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % 4)
    hand = state.hands[state.chooser]
    trump, declared = fixed_trump_choice(hand)
    assert (trump, declared) in legal_trump_choices(state)
    assert declared == bool(cricca_suits(hand))
