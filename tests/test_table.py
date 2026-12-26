"""Tests for the table where people and agents play together."""

import json
from dataclasses import replace

import numpy as np
import pytest

from trionfo.agents import CancelRuleAgent, FixedTrumpAgent, HeuristicAgent, RandomAgent
from trionfo.cards import NUM_CARDS, NUM_PLAYERS, deal
from trionfo.game import (
    can_cancel,
    cancellable_deal,
    first_chooser,
    hand_points,
    legal_plays,
    new_hand,
)
from trionfo.play import play_hand
from trionfo.table import Table, apply_message, player_view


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


def test_messages_take_the_same_actions_as_the_methods():
    table = Table(deal(np.random.default_rng(7)), 0, [None] * NUM_PLAYERS)
    apply_message(table, 0, '{"move": 0, "type": "trump", "trump": 2, "cricca": false}')
    assert (table.state.trump, table.state.cricca) == (2, False)
    card = legal_plays(table.state)[0]
    apply_message(table, 0, json.dumps({"move": 1, "type": "card", "card": card}))
    assert table.state.trick == (card,)

    poor = Table(cancellable_deal(np.random.default_rng(7), 0), 0, [None] * NUM_PLAYERS)
    apply_message(poor, 0, '{"move": 0, "type": "cancel"}')
    assert poor.state.cancelled


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "3",
        "[]",
        "{}",
        '{"move": 0, "type": "other"}',
        '{"move": 0, "type": "card"}',
        '{"move": 0, "type": "card", "card": "0"}',
        '{"move": 0, "type": "card", "card": null}',
        '{"move": 0, "type": "card", "card": [0]}',
        '{"move": 0, "type": "trump", "trump": 1}',
        '{"move": 0, "type": "trump", "trump": true, "cricca": false}',
        '{"move": 0, "type": "trump", "trump": 1.0, "cricca": false}',
        '{"move": 0, "type": "trump", "trump": 1, "cricca": 0}',
        '{"move": 0, "type": "trump", "trump": 9, "cricca": false}',
    ],
)
def test_bad_messages_are_refused_and_keep_the_hand(text):
    table = Table(deal(np.random.default_rng(8)), 0, [None] * NUM_PLAYERS)
    before = table.state
    with pytest.raises(ValueError) as error:
        apply_message(table, 0, text)
    assert ("out of date" in str(error.value)) == (text == "{}")
    assert table.state == before


def test_card_written_as_a_decimal_is_refused():
    table = Table(deal(np.random.default_rng(9)), 0, [None] * NUM_PLAYERS)
    table.choose_trump(0, 0, False)
    before = table.state
    card = legal_plays(table.state)[0]
    with pytest.raises(ValueError, match="Unknown message"):
        apply_message(table, 0, json.dumps({"move": 1, "type": "card", "card": float(card)}))
    assert table.state == before


def test_a_second_quick_click_is_not_taken_as_the_next_card():
    table = Table(deal(np.random.default_rng(10)), 0, [None] * NUM_PLAYERS)
    table.choose_trump(0, 0, False)
    clicks = [
        json.dumps({"move": table.move(), "type": "card", "card": card})
        for card in legal_plays(table.state)[-2:]
    ]
    apply_message(table, 0, clicks[1])
    while table.turn() != 0:
        table.play_card(table.turn(), legal_plays(table.state)[0])
    before = table.state
    with pytest.raises(ValueError, match="out of date"):
        apply_message(table, 0, clicks[0])
    assert table.state == before


def test_move_grows_by_one_with_each_action():
    rng = np.random.default_rng(11)
    table = Table(deal(rng), 0, [FixedTrumpAgent(RandomAgent(rng))] * NUM_PLAYERS)
    moves = [table.move()]
    while table.step_agent():
        moves.append(table.move())
    assert moves == list(range(NUM_CARDS + 2))


def test_hands_follow_each_other_until_a_team_wins_the_match():
    rng = np.random.default_rng(12)
    agents = [CancelRuleAgent(HeuristicAgent())] * NUM_PLAYERS
    table = Table(deal(rng), 0, agents, rng)
    matches = cancelled = 0
    total = [0, 0]
    while matches < 20:
        with pytest.raises(ValueError, match="not over"):
            table.next_hand()
        while table.step_agent():
            assert table.score() == tuple(total) or table.turn() is None
        cancelled += table.state.cancelled
        total = [a + b for a, b in zip(total, hand_points(table.state), strict=True)]
        assert table.score() == tuple(total)
        assert table.match_over() == (max(total) >= 41 and total[0] != total[1])
        over, chooser = table.match_over(), table.state.chooser
        table.next_hand()
        if over:
            matches += 1
            total = [0, 0]
            assert table.state.chooser == first_chooser([list(h) for h in table.state.hands])
        else:
            assert table.state.chooser == (chooser + 1) % NUM_PLAYERS
        assert table.score() == tuple(total)
    assert cancelled > 0


@pytest.mark.parametrize(
    ("score", "over"), [((40, 30), False), ((41, 30), True), ((41, 41), False), ((41, 45), True)]
)
def test_match_ends_at_41_unless_the_teams_are_level(score, over):
    table = Table(cancellable_deal(np.random.default_rng(13), 0), 0, [None] * NUM_PLAYERS)
    table.past_score = score
    assert not table.match_over()
    table.cancel(0)  # A cancelled hand adds no points.
    assert table.match_over() == over
    assert [player_view(table, s)["score"] for s in (0, 1)] == [score, score[::-1]]


def test_any_player_can_ask_for_the_next_hand_once():
    table = Table(cancellable_deal(np.random.default_rng(14), 0), 0, [None] * NUM_PLAYERS)
    next_hand = '{"move": 0, "type": "next"}'
    with pytest.raises(ValueError, match="not over"):
        apply_message(table, 3, next_hand)
    table.cancel(0)
    apply_message(table, 3, next_hand)
    assert (table.state.chooser, table.turn()) == (1, 1)
    with pytest.raises(ValueError, match="not over"):
        apply_message(table, 2, next_hand)
