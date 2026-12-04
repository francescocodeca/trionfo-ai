"""Tests for the numeric encoding of observations and actions."""

import itertools

import numpy as np
import pytest

from trionfo.cards import (
    HAND_SIZE,
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_STRENGTHS,
    NUM_SUITS,
    deal,
    strength,
    suit,
)
from trionfo.cards import card_from_names as card
from trionfo.encoding import (
    NUM_ACTION_FEATURES,
    PAIR_SIZE,
    STATE_SIZE,
    TRUMP_CHOICE_SIZE,
    action_features,
    cards_vector,
    encode_action,
    encode_pairs,
    encode_state,
    encode_trump_choice,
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
from trionfo.rules import trick_winner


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


def test_action_features_last_to_play_with_the_partner_winning():
    # Trump bastoni, first trick led by seat 1; the partner wins with the Re of coppe.
    b = "bastoni"
    hand = [card("Asso", "coppe"), card("6", "coppe"), card("3", b), card("2", b), card("4", b)]
    hand += [card("3", "denari"), card("4", "denari"), card("5", "denari")]
    hand += [card("4", "spade"), card("5", "spade")]
    trick = (card("4", "coppe"), card("Re", "coppe"), card("5", "coppe"))
    obs = Observation(tuple(sorted(hand)), 1, 3, False, 1, trick, ())
    x = action_features(obs, [card("Asso", "coppe"), card("6", "coppe")])
    expected = [
        # The Ace takes the trick from the partner: safe, since nobody plays after it.
        [1, 1, 1, 0, 4 / 15, 4 / 15, 0, 1, 0, 0.2, 0.1, 0, 0],
        # The 6 leaves the Re winning: the trick is still ours and safe.
        [0, 1, 0, 0, 0, 1 / 15, 0, 0, 0, 0.5, 0.1, 0, 0],
    ]
    np.testing.assert_allclose(x, expected, atol=1e-6)


def test_action_features_second_to_play_void_in_the_led_suit():
    # Trump bastoni, seat 3 leads the Asso of denari; I have no denari.
    b = "bastoni"
    hand = [card("3", b), card("4", b), card("Re", "coppe"), card("5", "coppe")]
    hand += [card("6", "coppe"), card("4", "spade"), card("5", "spade"), card("6", "spade")]
    hand += [card("7", "spade"), card("Fante", "spade")]
    obs = Observation(tuple(sorted(hand)), 3, 3, False, 3, (card("Asso", "denari"),), ())
    x = action_features(obs, [card("3", b), card("4", b), card("Re", "coppe")])
    expected = [
        # Cutting with the 3 of trump: nobody can beat it.
        [1, 1, 0, 1, 4 / 15, 4 / 15, 1, 1 / 3, 1, 0, 0.1, 0, 0],
        # Cutting with the 4: seat 1, still to play, may overcut.
        [1, 0, 0, 1, 3 / 15, 0, 1, 0, 0, 0.8, 0.1, 0, 0],
        # Discarding the Re: the trick stays with seat 3.
        [0, 0, 0, 0, 0, 0, 0, 1 / 3, 0, 0.3, 0.2, 0, 0],
    ]
    np.testing.assert_allclose(x, expected, atol=1e-6)


def test_action_features_leading_after_two_shown_voids():
    # Trump bastoni; I won two tricks: seat 1 showed no coppe, the partner no spade.
    b = "bastoni"
    hand = [card("3", b), card("2", b), card("Asso", "coppe"), card("6", "coppe")]
    hand += [card("Asso", "spade"), card("6", "spade"), card("3", "denari"), card("6", "denari")]
    first = (card("3", "coppe"), card("4", "denari"), card("4", "coppe"), card("5", "coppe"))
    second = (card("3", "spade"), card("4", "spade"), card("5", "denari"), card("5", "spade"))
    obs = Observation(tuple(sorted(hand)), 0, 3, False, 0, (), ((0, first), (0, second)))
    x = action_features(obs, [card("3", b), card("Asso", "coppe"), card("Asso", "spade")])
    expected = [
        # The 3 of trump cannot be beaten.
        [1, 1, 0, 0, 1 / 15, 1 / 15, 1, 1 / 3, 1, 0, 0.1, 0, 0],
        # Coppe: seat 1 may cut, and the 2 of coppe is still out.
        [1, 0, 0, 0, 3 / 15, 0, 0, 1, 0, 0.1, 0.1, 1, 0],
        # Spade: the partner holds none.
        [1, 0, 0, 0, 3 / 15, 0, 0, 1, 0, 0.1, 0.1, 0, 1],
    ]
    np.testing.assert_allclose(x, expected, atol=1e-6)


def test_action_features_safe_when_only_the_partner_could_beat_my_card():
    # Trump bastoni; I won two tricks of bastoni, on which seats 3 and then 1 showed none.
    b = "bastoni"
    hand = [card("2", b), card("Cavallo", b), card("Asso", "coppe"), card("4", "coppe")]
    hand += [card("4", "spade"), card("5", "spade"), card("7", "denari"), card("Re", "denari")]
    first = (card("7", b), card("4", b), card("5", b), card("4", "denari"))
    second = (card("Fante", b), card("5", "denari"), card("6", b), card("6", "denari"))
    obs = Observation(tuple(sorted(hand)), 0, 3, False, 0, (), ((0, first), (0, second)))
    x = action_features(obs, [card("2", b)])
    # Only the partner may still hold the 3 of bastoni, so the trick is ours anyway.
    np.testing.assert_allclose(x, [[1, 1, 0, 0, 1 / 15, 1 / 15, 1, 1 / 3, 0, 0.1, 0.1, 1, 0]])


def test_action_features_of_no_cards_has_the_right_shape():
    obs = Observation((card("4", "denari"),), 0, 0, False, 0, (), ())
    assert action_features(obs, []).shape == (0, NUM_ACTION_FEATURES)


@pytest.mark.parametrize("seed", range(20))
def test_action_features_safe_tricks_are_won_by_our_team(seed):
    rng = np.random.default_rng(seed)
    trump = seed % NUM_SUITS
    state = choose_trump(new_hand(deal(rng), seed % NUM_PLAYERS), trump, False)
    sure = []
    while not all(hand == () for hand in state.hands):
        seat = to_move(state)
        legal = legal_plays(state)
        obs = observation(state, seat)
        x = action_features(obs, legal)
        assert x.shape == (len(legal), NUM_ACTION_FEATURES)
        assert x.dtype == np.float32
        assert ((x >= 0) & (x <= 1)).all()
        if len(obs.past_tricks) == HAND_SIZE - 1:
            # The last-trick bonus alone is 3 of the 15 thirds.
            assert (x[:, 4] >= x[:, 0] * 3 / 15 - 1e-6).all()
        i = rng.integers(len(legal))
        if x[i, 1]:
            sure.append(seat)
        state = play(state, legal[i])
        if not state.trick:
            leader, cards = state.past_tricks[-1]
            winner = (leader + trick_winner(list(cards), trump)) % NUM_PLAYERS
            assert all((winner - s) % 2 == 0 for s in sure)
            sure = []


@pytest.mark.parametrize("seed", range(5))
def test_encode_pairs_joins_state_card_and_features(seed):
    rng = np.random.default_rng(seed)
    trump = seed % NUM_SUITS
    state = choose_trump(new_hand(deal(rng), seed % NUM_PLAYERS), trump, False)
    while not all(hand == () for hand in state.hands):
        legal = legal_plays(state)
        obs = observation(state, to_move(state))
        x = encode_pairs(obs, legal)
        assert x.shape == (len(legal), PAIR_SIZE)
        assert x.dtype == np.float32
        for row, c in zip(x, legal, strict=True):
            np.testing.assert_array_equal(row[:STATE_SIZE], encode_state(obs))
            np.testing.assert_array_equal(
                row[STATE_SIZE : STATE_SIZE + NUM_CARDS], encode_action(c, trump)
            )
        np.testing.assert_array_equal(x[:, STATE_SIZE + NUM_CARDS :], action_features(obs, legal))
        state = play(state, legal[rng.integers(len(legal))])


def test_encode_pairs_of_no_cards_has_the_right_shape():
    obs = Observation((card("4", "denari"),), 0, 0, False, 0, (), ())
    assert encode_pairs(obs, []).shape == (0, PAIR_SIZE)


def test_encode_trump_choice_orders_side_suits_by_length_then_strength():
    hand = [
        card("3", "spade"),
        card("2", "spade"),
        card("Re", "spade"),
        card("7", "coppe"),
        card("5", "coppe"),
        card("Asso", "denari"),
        card("Cavallo", "denari"),
        card("Fante", "bastoni"),
        card("6", "bastoni"),
        card("4", "bastoni"),
    ]
    # Spade (trump), then bastoni (3 cards), then denari before coppe (Asso beats 7).
    blocks = [("spade", "3", "2", "Re"), ("bastoni", "Fante", "6", "4")]
    blocks += [("denari", "Asso", "Cavallo"), ("coppe", "7", "5")]
    expected = np.zeros(TRUMP_CHOICE_SIZE, dtype=np.float32)
    for block, (suit_name, *ranks) in enumerate(blocks):
        for rank in ranks:
            expected[NUM_STRENGTHS * block + strength(card(rank, suit_name))] = 1.0
    spade = suit(card("3", "spade"))
    np.testing.assert_array_equal(encode_trump_choice(hand, spade, False), expected)
    expected[-1] = 1.0
    np.testing.assert_array_equal(encode_trump_choice(hand, spade, True), expected)


@pytest.mark.parametrize("seed", range(20))
def test_encode_trump_choice_ignores_permutations_of_the_side_suits(seed):
    hand = deal(np.random.default_rng(seed))[0]
    for trump in range(NUM_SUITS):
        v = encode_trump_choice(hand, trump, False)
        assert v.sum() == HAND_SIZE
        assert v[:NUM_STRENGTHS].sum() == sum(suit(c) == trump for c in hand)
        side = [s for s in range(NUM_SUITS) if s != trump]
        for perm in itertools.permutations(side):
            to = dict(zip(side, perm, strict=True)) | {trump: trump}
            moved = [NUM_STRENGTHS * to[suit(c)] + strength(c) for c in hand]
            np.testing.assert_array_equal(encode_trump_choice(moved, trump, False), v)
