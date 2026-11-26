"""Tests for the rules of a single trick."""

import numpy as np
import pytest

from trionfo.cards import NUM_CARDS, NUM_SUITS, RANK_NAMES, SUIT_NAMES, deal, strength, suit
from trionfo.rules import legal_cards, trick_winner


def card(rank: str, suit_name: str) -> int:
    """Build a card from its Italian rank and suit names, for readable tests."""
    return 10 * SUIT_NAMES.index(suit_name) + RANK_NAMES.index(rank)


HAND = sorted(
    [
        card("4", "denari"),
        card("Asso", "denari"),
        card("3", "coppe"),
        card("Re", "spade"),
        card("7", "spade"),
    ]
)


def test_leader_may_play_any_card():
    assert legal_cards(HAND, []) == HAND


def test_must_follow_lead_suit():
    trick = [card("Cavallo", "denari")]
    assert legal_cards(HAND, trick) == [card("4", "denari"), card("Asso", "denari")]


def test_lead_suit_is_set_by_first_card():
    trick = [card("2", "coppe"), card("Asso", "spade"), card("3", "denari")]
    assert legal_cards(HAND, trick) == [card("3", "coppe")]


def test_without_lead_suit_any_card_is_legal():
    trick = [card("Fante", "bastoni")]
    assert legal_cards(HAND, trick) == HAND


def test_result_is_a_copy():
    hand = list(HAND)
    legal_cards(hand, []).pop()
    assert hand == HAND


@pytest.mark.parametrize("seed", range(20))
def test_legal_cards_on_dealt_hands(seed):
    hands = deal(np.random.default_rng(seed))
    lead = hands[1][0]
    for hand in (hands[0], hands[2], hands[3]):
        legal = legal_cards(hand, [lead])
        assert legal
        assert set(legal) <= set(hand)
        if any(suit(c) == suit(lead) for c in hand):
            assert all(suit(c) == suit(lead) for c in legal)
        else:
            assert legal == hand


COPPE = SUIT_NAMES.index("coppe")


@pytest.mark.parametrize(
    ("trick", "expected"),
    [
        # No trump: highest card of the lead suit wins.
        ([card("Re", "denari"), card("3", "denari"), card("Asso", "denari")], 1),
        # A strong card of another suit (not trump) never wins.
        ([card("4", "denari"), card("3", "spade"), card("Asso", "bastoni")], 0),
        # The lowest trump beats the highest card of the lead suit.
        ([card("3", "denari"), card("4", "coppe"), card("2", "denari")], 1),
        # With several trumps, the highest trump wins.
        ([card("Asso", "denari"), card("4", "coppe"), card("2", "coppe"), card("Re", "coppe")], 2),
        # Trump led: ordinary comparison within the trump suit.
        ([card("5", "coppe"), card("3", "denari"), card("6", "coppe"), card("4", "coppe")], 2),
        # Partial trick: the card winning so far.
        ([card("Fante", "spade")], 0),
    ],
)
def test_trick_winner(trick, expected):
    assert trick_winner(trick, COPPE) == expected


@pytest.mark.parametrize("seed", range(20))
def test_trick_winner_on_random_tricks(seed):
    trick = np.random.default_rng(seed).permutation(NUM_CARDS)[:4].tolist()
    for trump in range(NUM_SUITS):
        winner = trick[trick_winner(trick, trump)]
        trump_played = any(suit(c) == trump for c in trick)
        assert suit(winner) == (trump if trump_played else suit(trick[0]))
        assert all(strength(c) <= strength(winner) for c in trick if suit(c) == suit(winner))
