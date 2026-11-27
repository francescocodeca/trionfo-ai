"""Tests for the agents and the fixed policies."""

from collections import Counter

import numpy as np
import pytest

from trionfo.agents import RandomAgent, fixed_trump_choice, heuristic_lead
from trionfo.cards import card_from_names as card
from trionfo.cards import deal
from trionfo.game import (
    Observation,
    choose_trump,
    cricca_suits,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)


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


@pytest.mark.parametrize(
    ("method", "legal"),
    [
        ("choose_trump", [(0, False), (1, False), (1, True), (2, False), (3, False)]),
        ("play_card", [3, 17, 25]),
    ],
)
def test_random_agent_picks_every_legal_action_uniformly(method, legal):
    agent = RandomAgent(np.random.default_rng(0))
    draws = [getattr(agent, method)(None, legal) for _ in range(6000)]
    assert all(type(draw) is type(legal[0]) for draw in draws)
    counts = Counter(draws)
    assert set(counts) == set(legal)
    for action in legal:
        assert counts[action] / len(draws) == pytest.approx(1 / len(legal), abs=0.02)


def lead_obs(hand, past_tricks=()):
    return Observation(
        hand=tuple(sorted(hand)),
        chooser=0,
        trump=3,
        cricca=False,
        leader=0,
        trick=(),
        past_tricks=tuple(past_tricks),
    )


SPADE_TRICK_WITH_THE_3 = (2, tuple(cards(["3", "4", "5", "6"], "spade")))


@pytest.mark.parametrize(
    ("hand", "past_tricks", "expected"),
    [
        # Rule 1: master Ace outside trump, here after the 3 has gone and with the 2 in hand.
        (
            cards(["Asso", "2"], "spade") + cards(["4"], "coppe"),
            [SPADE_TRICK_WITH_THE_3],
            card("Asso", "spade"),
        ),
        # Rule 1: the cricca makes the Ace master, and it comes before the 3 of rule 2.
        (cards(["Asso", "2", "3"], "coppe") + cards(["4"], "denari"), [], card("Asso", "coppe")),
        # An Ace that is not master is not led: rule 3 voids coppe instead.
        (cards(["Asso"], "spade") + cards(["4"], "coppe"), [], card("4", "coppe")),
        # A master Ace of trump is not led: rule 4 leads the cheapest card outside trump.
        (
            cards(["Asso", "2", "3"], "bastoni") + cards(["5", "Re"], "denari"),
            [],
            card("5", "denari"),
        ),
        # Rule 2: with the 3 and the 2, lead the 3.
        (cards(["2", "3"], "coppe") + cards(["4"], "spade"), [], card("3", "coppe")),
        # Rule 3: the shortest suit without points, even if another suit has a lower card.
        (
            cards(["7"], "spade") + cards(["5", "6"], "coppe") + cards(["4", "Re"], "denari"),
            [],
            card("7", "spade"),
        ),
        # Rule 4: cheapest card outside trump, a Fante before a Re and before the Ace.
        (
            cards(["Re", "Asso"], "coppe")
            + cards(["Fante", "Cavallo"], "spade")
            + cards(["4"], "bastoni"),
            [],
            card("Fante", "spade"),
        ),
        # Rule 4: an Ace outside trump before a trump.
        (cards(["Asso"], "coppe") + cards(["4"], "bastoni"), [], card("Asso", "coppe")),
        # Rule 4: only trumps left, the lowest.
        (cards(["4", "Re"], "bastoni"), [], card("4", "bastoni")),
    ],
)
def test_heuristic_lead_examples(hand, past_tricks, expected):
    assert heuristic_lead(lead_obs(hand, past_tricks), sorted(hand)) == expected


def test_heuristic_lead_plays_the_only_legal_card_after_a_cricca():
    hand = cards(["Asso", "2", "3"], "bastoni") + cards(["4"], "coppe")
    assert heuristic_lead(lead_obs(hand), [card("Asso", "bastoni")]) == card("Asso", "bastoni")


@pytest.mark.parametrize("seed", range(20))
def test_heuristic_lead_is_always_legal(seed):
    rng = np.random.default_rng(seed)
    state = new_hand(deal(rng), seed % 4)
    state = choose_trump(state, *fixed_trump_choice(state.hands[state.chooser]))
    while not all(hand == () for hand in state.hands):
        legal = legal_plays(state)
        if not state.trick:
            assert heuristic_lead(observation(state, to_move(state)), legal) in legal
        state = play(state, legal[rng.integers(len(legal))])
