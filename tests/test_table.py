"""Tests for the table where people and agents play together."""

import numpy as np
import pytest

from trionfo.agents import CancelRuleAgent, FixedTrumpAgent, HeuristicAgent, RandomAgent
from trionfo.cards import NUM_CARDS, NUM_PLAYERS, deal
from trionfo.game import can_cancel, cancellable_deal, legal_plays, new_hand
from trionfo.play import play_hand
from trionfo.table import Table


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
