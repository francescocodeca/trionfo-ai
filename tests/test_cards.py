"""Tests for the card encoding."""

import numpy as np
import pytest

from trionfo.cards import (
    CARD_POINTS,
    HAND_SIZE,
    NUM_CARDS,
    NUM_PLAYERS,
    RANK_NAMES,
    card_from_names,
    card_name,
    deal,
    strength,
    suit,
)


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


@pytest.mark.parametrize("seed", range(20))
def test_deal_gives_every_card_once(seed):
    hands = deal(np.random.default_rng(seed))
    assert len(hands) == NUM_PLAYERS
    for hand in hands:
        assert len(hand) == HAND_SIZE
        assert hand == sorted(hand)
        assert all(type(card) is int for card in hand)
    assert sorted(card for hand in hands for card in hand) == list(range(NUM_CARDS))


def test_deal_is_reproducible():
    assert deal(np.random.default_rng(0)) == deal(np.random.default_rng(0))
    assert deal(np.random.default_rng(0)) != deal(np.random.default_rng(1))


def test_card_from_names_inverts_card_name():
    for card in range(NUM_CARDS):
        rank, suit_name = card_name(card).split(" di ")
        assert card_from_names(rank, suit_name) == card


@pytest.mark.parametrize(("rank", "suit_name"), [("Regina", "spade"), ("Asso", "cuori")])
def test_card_from_names_rejects_unknown_names(rank, suit_name):
    with pytest.raises(ValueError):
        card_from_names(rank, suit_name)
