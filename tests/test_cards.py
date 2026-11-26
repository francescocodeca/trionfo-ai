"""Tests for the card encoding."""

import pytest

from trionfo.cards import CARD_POINTS, NUM_CARDS, RANK_NAMES, card_name, strength, suit


def test_encoding_round_trip():
    for card in range(NUM_CARDS):
        assert 10 * suit(card) + strength(card) == card


@pytest.mark.parametrize(
    ("card", "expected_suit", "expected_strength"),
    [
        (0, 0, 0),  # 4 di denari: opens the first hand
        (27, 2, 7),  # Asso di spade
        (39, 3, 9),  # 3 di bastoni: strongest card of the last suit
    ],
)
def test_known_cards(card, expected_suit, expected_strength):
    assert suit(card) == expected_suit
    assert strength(card) == expected_strength


def test_card_names_are_distinct():
    names = {card_name(card) for card in range(NUM_CARDS)}
    assert len(names) == NUM_CARDS


@pytest.mark.parametrize(
    ("card", "expected_name"),
    [
        (0, "4 di denari"),
        (25, "Cavallo di spade"),
        (39, "3 di bastoni"),
    ],
)
def test_known_card_names(card, expected_name):
    assert card_name(card) == expected_name


def test_card_points_follow_rules():
    points_by_rank = dict(zip(RANK_NAMES, CARD_POINTS, strict=True))
    assert points_by_rank == {
        "4": 0,
        "5": 0,
        "6": 0,
        "7": 0,
        "Fante": 1,
        "Cavallo": 1,
        "Re": 1,
        "Asso": 3,
        "2": 1,
        "3": 1,
    }


def test_deck_points_total():
    assert sum(CARD_POINTS[strength(card)] for card in range(NUM_CARDS)) == 32
