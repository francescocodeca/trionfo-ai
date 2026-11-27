"""Tests for the deductions a player can make from its own observation."""

import numpy as np
import pytest

from trionfo.cards import NUM_PLAYERS, NUM_SUITS, deal, strength, suit
from trionfo.cards import card_from_names as card
from trionfo.game import (
    Observation,
    choose_trump,
    legal_plays,
    new_hand,
    observation,
    play,
    to_move,
)
from trionfo.knowledge import is_master, seen_cards


def make_obs(hand, trick=(), past_tricks=()):
    return Observation(
        hand=tuple(sorted(hand)),
        chooser=0,
        trump=3,
        cricca=False,
        leader=0,
        trick=tuple(trick),
        past_tricks=tuple(past_tricks),
    )


def test_seen_cards_joins_hand_current_trick_and_past_tricks():
    hand = [card("4", "denari"), card("Re", "coppe")]
    trick = [card("3", "spade")]
    past = [(1, (card("5", "bastoni"), card("6", "bastoni"), card("7", "bastoni"), 0))]
    obs = make_obs(hand, trick, past)
    assert seen_cards(obs) == set(hand) | set(trick) | set(past[0][1])


@pytest.mark.parametrize("s", range(NUM_SUITS))
def test_is_master_the_three_is_always_master(s):
    three = 10 * s + 9
    assert is_master(three, make_obs([three]))


def test_is_master_ace_is_not_master_at_the_start():
    ace = card("Asso", "coppe")
    assert not is_master(ace, make_obs([ace]))


def test_is_master_ace_is_master_with_two_and_three_in_hand():
    hand = [card("Asso", "coppe"), card("2", "coppe"), card("3", "coppe")]
    assert is_master(card("Asso", "coppe"), make_obs(hand))


def test_is_master_ace_is_master_with_higher_cards_played():
    ace = card("Asso", "coppe")
    past = [(2, (card("3", "coppe"), card("4", "coppe"), card("5", "coppe"), card("6", "coppe")))]
    assert not is_master(ace, make_obs([ace], past_tricks=past))
    trick = [card("2", "coppe")]
    assert is_master(ace, make_obs([ace], trick, past))


def test_is_master_card_on_the_trick_counts_cards_in_my_hand():
    king = card("Re", "spade")
    hand = [card("Asso", "spade"), card("2", "spade"), card("3", "spade")]
    assert is_master(king, make_obs(hand, trick=[king]))
    assert not is_master(king, make_obs(hand[1:], trick=[king]))


def test_is_master_ignores_cards_of_other_suits():
    ace = card("Asso", "denari")
    hand = [ace, card("2", "coppe"), card("3", "spade"), card("3", "bastoni")]
    assert not is_master(ace, make_obs(hand))


@pytest.mark.parametrize("seed", range(20))
def test_is_master_matches_the_complete_state(seed):
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), seed % 4), seed % NUM_SUITS, False)
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        obs = observation(state, seat)
        others = [c for other in range(NUM_PLAYERS) if other != seat for c in state.hands[other]]
        for c in obs.hand + obs.trick:
            truth = not any(suit(x) == suit(c) and strength(x) > strength(c) for x in others)
            assert is_master(c, obs) == truth
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])
