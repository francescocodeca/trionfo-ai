"""Tests for the evaluation of agents against each other."""

import numpy as np
import pytest

from trionfo.agents import HeuristicAgent, RandomAgent, fixed_trump_choice
from trionfo.evaluation import duplicate_differences, mean_confidence_interval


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


def test_mean_confidence_interval_known_values():
    mean, half_width = mean_confidence_interval(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert mean == 3.0
    assert half_width == pytest.approx(1.96 * np.sqrt(2.5) / np.sqrt(5))
    assert isinstance(mean, float) and isinstance(half_width, float)


def test_mean_confidence_interval_is_zero_wide_for_constant_samples():
    assert mean_confidence_interval(np.zeros(10)) == (0.0, 0.0)


def test_mean_confidence_interval_rejects_fewer_than_two_samples():
    with pytest.raises(ValueError, match="at least two"):
        mean_confidence_interval(np.array([1.0]))


def test_mean_confidence_interval_covers_the_true_mean_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(1000):
        mean, half_width = mean_confidence_interval(rng.normal(2.0, 3.0, size=200))
        hits += abs(mean - 2.0) <= half_width
    assert hits / 1000 == pytest.approx(0.95, abs=0.025)
