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
    deal_around,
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


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("seat", range(NUM_PLAYERS))
def test_deal_around_keeps_the_hand_and_gives_every_card_once(seed, seat):
    hand = deal(np.random.default_rng(seed))[0]
    hands = deal_around(hand[::-1], seat, np.random.default_rng(seed))
    assert hands[seat] == hand
    for cards in hands:
        assert len(cards) == HAND_SIZE
        assert cards == sorted(cards)
        assert all(type(card) is int for card in cards)
    assert sorted(card for cards in hands for card in cards) == list(range(NUM_CARDS))


def test_deal_around_is_reproducible_and_ignores_the_order_of_the_hand():
    hand = deal(np.random.default_rng(0))[1]
    same = deal_around(hand, 1, np.random.default_rng(0))
    assert deal_around(hand[::-1], 1, np.random.default_rng(0)) == same
    assert deal_around(hand, 1, np.random.default_rng(1)) != same


def test_deal_around_sends_each_other_card_to_each_other_seat_a_third_of_the_time():
    hand = deal(np.random.default_rng(0))[2]
    rng = np.random.default_rng(1)
    counts = np.zeros((NUM_CARDS, NUM_PLAYERS))
    for _ in range(3000):
        for seat, cards in enumerate(deal_around(hand, 2, rng)):
            counts[cards, seat] += 1
    others = [card for card in range(NUM_CARDS) if card not in hand]
    assert np.all(counts[hand, 2] == 3000)
    assert np.allclose(counts[others][:, [0, 1, 3]] / 3000, 1 / 3, atol=0.05)


@pytest.mark.parametrize(
    "hand", [list(range(9)), [0] + list(range(9)), list(range(31, 41)), list(range(11))]
)
def test_deal_around_rejects_a_hand_that_is_not_ten_distinct_cards(hand):
    with pytest.raises(ValueError, match="distinct cards"):
        deal_around(hand, 0, np.random.default_rng(0))


def test_card_from_names_inverts_card_name():
    for card in range(NUM_CARDS):
        rank, suit_name = card_name(card).split(" di ")
        assert card_from_names(rank, suit_name) == card


@pytest.mark.parametrize(("rank", "suit_name"), [("Regina", "spade"), ("Asso", "cuori")])
def test_card_from_names_rejects_unknown_names(rank, suit_name):
    with pytest.raises(ValueError):
        card_from_names(rank, suit_name)
