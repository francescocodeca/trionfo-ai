"""Tests for the table where people and agents play together."""

import json
from dataclasses import replace

import numpy as np
import pytest

from trionfo.agents import CancelRuleAgent, FixedTrumpAgent, HeuristicAgent, RandomAgent
from trionfo.cards import NUM_CARDS, NUM_PLAYERS, deal
from trionfo.game import can_cancel, cancellable_deal, hand_points, legal_plays, new_hand
from trionfo.play import play_hand
from trionfo.table import Table, player_view


def test_table_of_agents_plays_the_same_hand_as_play_hand():
    rng = np.random.default_rng(0)
    agents = [CancelRuleAgent(HeuristicAgent())] * NUM_PLAYERS
    cancelled = 0
    for i in range(40):
        chooser = i % NUM_PLAYERS
        hands = cancellable_deal(rng, chooser) if i < 20 else deal(rng)
        table = Table(hands, chooser, agents)
        while table.step_agent():
            pass
        assert table.turn() is None
        assert table.state == play_hand(hands, chooser, agents)
        cancelled += table.state.cancelled
    assert 0 < cancelled < 40


@pytest.mark.parametrize("people", [{0}, {0, 2}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3}])
def test_table_waits_for_people_and_only_for_them(people):
    rng = np.random.default_rng(1)
    agent = FixedTrumpAgent(RandomAgent(rng))
    table = Table(deal(rng), 0, [None if s in people else agent for s in range(NUM_PLAYERS)])
    table.choose_trump(0, 1, False)
    cards_by_people = 0
    while (seat := table.turn()) is not None:
        before = table.state
        acted = table.step_agent()
        assert acted == (seat not in people)
        if not acted:
            assert table.state == before
            table.play_card(seat, legal_plays(table.state)[0])
            cards_by_people += 1
    assert cards_by_people == len(people) * NUM_CARDS // NUM_PLAYERS


def test_table_refuses_wrong_actions_and_keeps_the_hand():
    rng = np.random.default_rng(2)
    hands = deal(rng)
    assert not can_cancel(new_hand(hands, 0))
    table = Table(hands, 0, [None] * NUM_PLAYERS)

    def refuses(message, action, *args):
        before = table.state
        with pytest.raises(ValueError, match=message):
            action(*args)
        assert table.state == before

    refuses("not the turn", table.choose_trump, 1, 0, False)
    refuses("not chosen yet", table.play_card, 0, hands[0][0])
    refuses("cannot be cancelled", table.cancel, 0)
    refuses("Illegal trump", table.choose_trump, 0, 4, False)
    table.choose_trump(0, 0, False)
    refuses("already chosen", table.choose_trump, 0, 1, False)
    refuses("already chosen", table.cancel, 0)
    refuses("not the turn", table.play_card, 1, hands[1][0])
    refuses("Illegal card", table.play_card, 0, hands[1][0])


def test_person_can_cancel_a_poor_hand_and_the_hand_ends():
    table = Table(cancellable_deal(np.random.default_rng(3), 2), 2, [None] * NUM_PLAYERS)
    table.cancel(2)
    assert table.state.cancelled
    assert table.turn() is None
    with pytest.raises(ValueError, match="not the turn"):
        table.play_card(2, 0)


def shuffle_hidden_cards(table, seat, rng):
    """Return a copy of the table with the cards of the other three seats dealt again."""
    others = [s for s in range(NUM_PLAYERS) if s != seat]
    hidden = rng.permutation([c for s in others for c in table.state.hands[s]]).tolist()
    hands = list(table.state.hands)
    for s in others:
        hands[s] = tuple(sorted(hidden[: len(hands[s])]))
        hidden = hidden[len(hands[s]) :]
    copy = Table([[]] * NUM_PLAYERS, 0, table.agents)
    copy.state = replace(table.state, hands=tuple(hands))
    return copy


def test_view_does_not_depend_on_the_cards_of_the_others():
    rng = np.random.default_rng(4)
    for i in range(20):
        chooser = i % NUM_PLAYERS
        # Cancellable hands, since being allowed to cancel would reveal the chooser's cards.
        hands = cancellable_deal(rng, chooser) if i < 10 else deal(rng)
        table = Table(hands, chooser, [FixedTrumpAgent(RandomAgent(rng))] * NUM_PLAYERS)
        while True:
            for seat in range(NUM_PLAYERS):
                view = player_view(table, seat)
                assert player_view(shuffle_hidden_cards(table, seat, rng), seat) == view
                json.dumps(view)
            if not table.step_agent():
                break


def test_view_shows_the_decision_only_to_the_player_who_must_take_it():
    table = Table(cancellable_deal(np.random.default_rng(5), 1), 1, [None] * NUM_PLAYERS)
    views = [player_view(table, seat) for seat in range(NUM_PLAYERS)]
    assert [v["turn"] for v in views] == [1, 0, 3, 2]
    assert [v["can_cancel"] for v in views] == [False, True, False, False]
    assert [len(v["trump_choices"]) for v in views] == [0, 4, 0, 0]
    table.choose_trump(1, 0, False)
    views = [player_view(table, seat) for seat in range(NUM_PLAYERS)]
    assert [len(v["legal_cards"]) for v in views] == [0, 10, 0, 0]
    assert not any(v["can_cancel"] or v["trump_choices"] for v in views)


def test_view_shows_the_last_trick_and_the_points_of_each_side():
    rng = np.random.default_rng(6)
    table = Table(deal(rng), 0, [FixedTrumpAgent(RandomAgent(rng))] * NUM_PLAYERS)
    for _ in range(1 + NUM_PLAYERS):
        table.step_agent()
    first_trick = table.state.past_tricks[0][1]
    assert player_view(table, 0)["last_trick"] == (0, first_trick)
    assert player_view(table, 3)["last_trick"] == (1, first_trick)
    assert player_view(table, 0)["points"] is None
    while table.step_agent():
        pass
    ours, theirs = hand_points(table.state)
    assert ours != theirs
    assert [player_view(table, s)["points"] for s in range(4)] == [
        (ours, theirs),
        (theirs, ours),
    ] * 2
