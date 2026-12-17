"""Tests for the loop that plays hands between agents."""

import numpy as np
import pytest

from trionfo.agents import FixedTrumpAgent, RandomAgent
from trionfo.cards import HAND_SIZE, NUM_CARDS, deal
from trionfo.cards import card_from_names as card
from trionfo.game import Observation, can_cancel, hand_points, new_hand, team_thirds
from trionfo.play import play_hand


@pytest.mark.parametrize("seed", range(50))
def test_play_hand_random_agents_play_every_card_once(seed):
    rng = np.random.default_rng(seed)
    state = play_hand(deal(rng), seed % 4, [RandomAgent(rng)] * 4)
    assert all(hand == () for hand in state.hands)
    assert len(state.past_tricks) == HAND_SIZE
    assert sorted(c for _, cards in state.past_tricks for c in cards) == list(range(NUM_CARDS))
    assert sum(hand_points(state)) == (14 if state.cricca else 11)


def test_play_hand_declared_cricca_leads_the_ace_and_adds_three_points():
    rng = np.random.default_rng(2)
    state = play_hand(deal(rng), 2, [FixedTrumpAgent(RandomAgent(rng))] * 4)
    assert (state.trump, state.cricca) == (1, True)
    assert state.past_tricks[0][0] == 2
    assert state.past_tricks[0][1][0] == card("Asso", "coppe")
    thirds = team_thirds(state)
    assert hand_points(state) == (thirds[0] // 3 + 3, thirds[1] // 3)
    assert sum(hand_points(state)) == 14


class IllegalTrumpAgent(RandomAgent):
    def choose_trump(self, hand, legal):
        return 0, True


class IllegalCardAgent(RandomAgent):
    def play_card(self, obs, legal):
        return next(c for c in range(NUM_CARDS) if c not in legal)


@pytest.mark.parametrize(
    ("agent_class", "message"),
    [(IllegalTrumpAgent, "illegal trump"), (IllegalCardAgent, "illegal card")],
)
def test_play_hand_rejects_illegal_actions(agent_class, message):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=message):
        play_hand(deal(rng), 0, [agent_class(rng)] * 4)


class SpyAgent(RandomAgent):
    def __init__(self, rng):
        super().__init__(rng)
        self.received = []

    def choose_trump(self, hand, legal):
        self.received.append(hand)
        return super().choose_trump(hand, legal)

    def play_card(self, obs, legal):
        self.received.append(obs)
        return super().play_card(obs, legal)


@pytest.mark.parametrize("seed", range(20))
def test_play_hand_agents_see_only_their_own_cards(seed):
    rng = np.random.default_rng(seed)
    hands = deal(rng)
    chooser = seed % 4
    spies = [SpyAgent(rng) for _ in range(4)]
    play_hand(hands, chooser, spies)
    for seat, spy in enumerate(spies):
        observations = spy.received
        if seat == chooser:
            assert observations[0] == tuple(hands[seat])
            observations = observations[1:]
        assert all(isinstance(obs, Observation) for obs in observations)
        assert [len(obs.hand) for obs in observations] == list(range(HAND_SIZE, 0, -1))
        assert all(set(obs.hand) <= set(hands[seat]) for obs in observations)


@pytest.mark.parametrize("trump", range(4))
def test_play_hand_given_trump_replaces_the_choosers_decision(trump):
    rng = np.random.default_rng(0)
    state = play_hand(deal(rng), 0, [IllegalTrumpAgent(rng)] * 4, trump=(trump, False))
    assert (state.trump, state.cricca) == (trump, False)
    assert len(state.past_tricks) == HAND_SIZE


def test_play_hand_rejects_an_illegal_given_trump():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="illegal trump"):
        play_hand(deal(rng), 0, [RandomAgent(rng)] * 4, trump=(0, True))


class CancellingAgent(RandomAgent):
    def __init__(self, rng):
        super().__init__(rng)
        self.asked = []

    def cancel_hand(self, hand):
        self.asked.append(hand)
        return True


def worthless_deal(chooser):
    worthless = [10 * s + f for s in range(4) for f in range(4)]
    rest = [c for c in range(NUM_CARDS) if c not in worthless[:10]]
    others = [rest[i : i + 10] for i in range(0, 30, 10)]
    return others[:chooser] + [worthless[:10]] + others[chooser:]


@pytest.mark.parametrize("chooser", range(4))
def test_play_hand_ends_a_hand_the_chooser_cancels(chooser):
    hands = worthless_deal(chooser)
    agent = CancellingAgent(np.random.default_rng(0))
    state = play_hand(hands, chooser, [agent] * 4)
    assert agent.asked == [tuple(hands[chooser])]
    assert state.cancelled is True
    assert state.trump is None
    assert state.past_tricks == ()
    assert hand_points(state) == (0, 0)


def test_play_hand_with_a_given_trump_never_asks_to_cancel():
    hands = worthless_deal(0)
    agent = CancellingAgent(np.random.default_rng(0))
    state = play_hand(hands, 0, [agent] * 4, trump=(0, False))
    assert agent.asked == []
    assert state.cancelled is False
    assert len(state.past_tricks) == HAND_SIZE


@pytest.mark.parametrize("seed", range(40))
def test_play_hand_asks_to_cancel_only_when_legal(seed):
    rng = np.random.default_rng(seed)
    hands, chooser = deal(rng), seed % 4
    agent = CancellingAgent(rng)
    state = play_hand(hands, chooser, [agent] * 4)
    cancellable = can_cancel(new_hand(hands, chooser))
    assert agent.asked == ([tuple(sorted(hands[chooser]))] if cancellable else [])
    assert state.cancelled is cancellable
    assert len(state.past_tricks) == (0 if cancellable else HAND_SIZE)
