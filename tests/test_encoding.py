"""Tests for the numeric encoding of observations and actions."""

import numpy as np
import pytest

from trionfo.cards import NUM_CARDS, NUM_PLAYERS, NUM_STRENGTHS, NUM_SUITS, deal
from trionfo.cards import card_from_names as card
from trionfo.encoding import (
    STATE_SIZE,
    cards_vector,
    encode_action,
    encode_state,
    relative_card,
    relative_suit,
)
from trionfo.game import (
    Observation,
    choose_trump,
    legal_plays,
    new_hand,
    observation,
    play,
    to_move,
)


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


@pytest.mark.parametrize("seed", range(20))
def test_encode_state_card_blocks_match_the_complete_state(seed):
    rng = np.random.default_rng(seed)
    trump = seed % NUM_SUITS
    state = choose_trump(new_hand(deal(rng), seed % NUM_PLAYERS), trump, False)
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        v = encode_state(observation(state, seat))
        assert v.shape == (STATE_SIZE,)
        assert v.dtype == np.float32
        assert ((v >= 0) & (v <= 1)).all()
        # Rows: own hand, played by seats 0..3, current trick by seats 1..3, possible for 1..3.
        rows = v[: 11 * NUM_CARDS].reshape(11, NUM_CARDS)
        held = [
            {relative_card(c, trump) for c in state.hands[(seat + p) % NUM_PLAYERS]}
            for p in range(NUM_PLAYERS)
        ]
        assert set(np.flatnonzero(rows[0])) == held[0]
        seen = rows[:8].sum(axis=0)
        assert seen.max() <= 1
        assert set(np.flatnonzero(seen)) == set(range(NUM_CARDS)) - set().union(*held[1:])
        played = [set() for _ in range(NUM_PLAYERS)]
        for leader, cards in state.past_tricks:
            for i, c in enumerate(cards):
                played[(leader + i - seat) % NUM_PLAYERS].add(relative_card(c, trump))
        for p in range(NUM_PLAYERS):
            assert set(np.flatnonzero(rows[1 + p])) == played[p]
        on_trick = len(state.trick)
        expected = [p >= NUM_PLAYERS - on_trick for p in range(1, NUM_PLAYERS)]
        assert rows[5:8].sum(axis=1).tolist() == expected
        for p in range(1, NUM_PLAYERS):
            assert held[p] <= set(np.flatnonzero(rows[7 + p]))
        legal = legal_plays(state)
        state = play(state, legal[rng.integers(len(legal))])


def test_encode_state_final_cells_after_a_declared_cricca():
    # Trump bastoni, declared by seat 3 (previous), who led the Ace and now leads the 3.
    # Seat 1 did not follow bastoni on the first trick. Suit order: bastoni, denari, coppe, spade.
    b = "bastoni"
    hand = [card("Re", b), card("Cavallo", b), card("3", "denari"), card("2", "denari")]
    hand += [card("Asso", "coppe"), card("3", "coppe")]
    hand += [card("4", "spade"), card("5", "spade"), card("Fante", "spade")]
    first = (card("Asso", b), card("4", b), card("7", "coppe"), card("5", b))
    obs = Observation(
        hand=tuple(sorted(hand)),
        chooser=3,
        trump=3,
        cricca=True,
        leader=3,
        trick=(card("3", b),),
        past_tricks=((3, first),),
    )
    v = encode_state(obs)
    # Only seat 3 may hold the 2 of bastoni (reordered index 8): it is a cricca card.
    assert v[8 * NUM_CARDS : 11 * NUM_CARDS].reshape(3, NUM_CARDS)[:, 8].tolist() == [0, 0, 1]
    tail = v[11 * NUM_CARDS :]
    counts = np.round(tail[:28] * NUM_STRENGTHS).astype(int)
    # Seat 1 is void in bastoni; seat 3 holds the 2, so at least one bastoni and 7 others at most.
    assert counts[:12].tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    assert counts[12:24].tolist() == [0, 8, 7, 7, 3, 8, 7, 7, 4, 7, 7, 7]
    assert counts[24:].tolist() == [4, 8, 7, 7]
    # Masters: 2 and 3 of denari, 3 of coppe; not the Re of bastoni, since the 2 is still out.
    assert np.flatnonzero(tail[28:68]).tolist() == [18, 19, 29]
    assert tail[68:72].tolist() == [0, 0, 0, 1]
    assert tail[72] == 1
    assert tail[73:77].tolist() == [0, 0, 0, 1]
    assert tail[77] == 1
    assert tail[78:].tolist() == pytest.approx([0, 3 / 35])


@pytest.mark.parametrize("trump", range(NUM_SUITS))
def test_encode_action_is_one_hot_at_the_reordered_index(trump):
    for c in range(NUM_CARDS):
        v = encode_action(c, trump)
        assert v.shape == (NUM_CARDS,)
        assert v.dtype == np.float32
        assert np.flatnonzero(v).tolist() == [relative_card(c, trump)]
