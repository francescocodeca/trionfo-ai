"""Tests for the PettingZoo environment and its raw observation."""

import numpy as np
import pytest

from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, NUM_SUITS, deal
from trionfo.env import OBSERVATION_SIZE, encode_observation
from trionfo.game import (
    choose_trump,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
)

SEAT_START = NUM_CARDS + NUM_SUITS + NUM_PLAYERS + 1
TRICK_START = SEAT_START + NUM_PLAYERS * NUM_CARDS


def random_hand_states(seed):
    # Every state of one hand with a random trump and random legal cards, trump chosen first.
    rng = np.random.default_rng(seed)
    state = new_hand(deal(rng), seed % NUM_PLAYERS)
    states = [state]
    legal = legal_trump_choices(state)
    state = choose_trump(state, *legal[rng.integers(len(legal))])
    while legal := legal_plays(state):
        states.append(state)
        state = play(state, legal[rng.integers(len(legal))])
    return states + [state]


def test_observation_size():
    assert OBSERVATION_SIZE == 609


@pytest.mark.parametrize("seed", range(20))
def test_encode_observation_before_trump_shows_only_the_hand_and_the_chooser(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % NUM_PLAYERS)
    for seat in range(NUM_PLAYERS):
        v = encode_observation(observation(state, seat))
        assert v.dtype == np.int8 and v.shape == (OBSERVATION_SIZE,)
        assert np.flatnonzero(v[:NUM_CARDS]).tolist() == sorted(state.hands[seat])
        assert not v[NUM_CARDS : NUM_CARDS + NUM_SUITS].any()
        chooser = (state.chooser - seat) % NUM_PLAYERS
        assert np.flatnonzero(v[NUM_CARDS + NUM_SUITS : SEAT_START - 1]).tolist() == [chooser]
        assert not v[SEAT_START - 1 :].any()


def test_encode_observation_places_a_card_by_relative_seat_and_trick():
    state = new_hand(deal(np.random.default_rng(0)), 1)
    trump, cricca = legal_trump_choices(state)[0]
    state = choose_trump(state, trump, cricca)
    card = legal_plays(state)[0]
    state = play(state, card)
    v = encode_observation(observation(state, 0))
    # Seat 1 led: it is the next player (relative seat 1) for seat 0; trick index 0.
    assert np.flatnonzero(v[SEAT_START:TRICK_START]).tolist() == [NUM_CARDS * 1 + card]
    assert np.flatnonzero(v[TRICK_START:]).tolist() == [card]
    assert np.flatnonzero(v[NUM_CARDS : NUM_CARDS + NUM_SUITS]).tolist() == [trump]


@pytest.mark.parametrize("seed", range(50))
def test_encode_observation_counts_every_played_card_once_per_block(seed):
    for state in random_hand_states(seed):
        played = NUM_CARDS - sum(len(hand) for hand in state.hands)
        for seat in range(NUM_PLAYERS):
            v = encode_observation(observation(state, seat))
            assert v[SEAT_START:TRICK_START].sum() == played
            assert v[TRICK_START:].sum() == played
            per_trick = v[TRICK_START:].reshape(HAND_SIZE, NUM_CARDS).sum(axis=1)
            assert all(per_trick[: played // NUM_PLAYERS] == NUM_PLAYERS)


def test_encode_observation_gives_different_vectors_to_different_observations():
    seen = {}
    for seed in range(100):
        for state in random_hand_states(seed):
            for seat in range(NUM_PLAYERS):
                obs = observation(state, seat)
                assert seen.setdefault(encode_observation(obs).tobytes(), obs) == obs
    assert len(seen) > 10_000
