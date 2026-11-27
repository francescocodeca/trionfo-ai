"""Tests for the evaluation of agents against each other."""

import numpy as np

from trionfo.agents import HeuristicAgent, RandomAgent, fixed_trump_choice
from trionfo.evaluation import duplicate_differences


class LowestCardAgent:
    def choose_trump(self, hand, legal):
        return fixed_trump_choice(hand)

    def play_card(self, obs, legal):
        return legal[0]


def test_duplicate_differences_of_a_deterministic_agent_against_itself_are_zero():
    agent = HeuristicAgent()
    diffs = duplicate_differences(agent, agent, 100, np.random.default_rng(0))
    assert diffs.shape == (100,)
    assert np.all(diffs == 0)


def test_duplicate_differences_change_sign_when_the_agents_swap():
    a, b = HeuristicAgent(), LowestCardAgent()
    ab = duplicate_differences(a, b, 100, np.random.default_rng(0))
    ba = duplicate_differences(b, a, 100, np.random.default_rng(0))
    assert np.array_equal(ab, -ba)
    assert np.any(ab != 0)


def test_duplicate_differences_are_half_points_within_the_hand_total():
    agents = RandomAgent(np.random.default_rng(1)), RandomAgent(np.random.default_rng(2))
    diffs = duplicate_differences(*agents, 500, np.random.default_rng(0))
    assert np.all(diffs * 2 == np.round(diffs * 2))
    assert np.all(np.abs(diffs) <= 14)


def test_duplicate_differences_are_reproducible_with_the_same_seeds():
    def run():
        agents = RandomAgent(np.random.default_rng(1)), RandomAgent(np.random.default_rng(2))
        return duplicate_differences(*agents, 50, np.random.default_rng(0))

    assert np.array_equal(run(), run())
