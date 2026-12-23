"""Tests for the evaluation of agents against each other."""

import threading
import time

import numpy as np
import pytest

from trionfo.agents import HeuristicAgent, RandomAgent, fixed_trump_choice, ranked_trump_suits
from trionfo.cards import deal
from trionfo.evaluation import (
    duplicate_deal,
    duplicate_differences,
    mean_confidence_interval,
    parallel_duplicate_differences,
    team_duplicate_differences,
)
from trionfo.game import cricca_suits


class LowestCardAgent:
    def cancel_hand(self, hand):
        return False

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


class TrumpRecorder(HeuristicAgent):
    def __init__(self):
        self.trumps = set()

    def play_card(self, obs, legal):
        self.trumps.add(obs.trump)
        return super().play_card(obs, legal)


def second_suit(hand):
    return None if cricca_suits(hand) else (ranked_trump_suits(hand)[1], False)


def test_duplicate_differences_with_the_fixed_rule_imposed_match_the_agents_choice():
    a, b = HeuristicAgent(), LowestCardAgent()
    chosen = duplicate_differences(a, b, 200, np.random.default_rng(0))
    imposed = duplicate_differences(a, b, 200, np.random.default_rng(0), fixed_trump_choice)
    assert np.array_equal(chosen, imposed)


@pytest.mark.parametrize("seed", range(40))
def test_duplicate_differences_play_the_imposed_trump_and_skip_none(seed):
    hand = tuple(deal(np.random.default_rng(seed))[0])
    recorder = TrumpRecorder()
    diffs = duplicate_differences(
        recorder, LowestCardAgent(), 1, np.random.default_rng(seed), second_suit
    )
    if cricca_suits(hand):
        assert np.isnan(diffs[0]) and not recorder.trumps
    else:
        assert recorder.trumps == {ranked_trump_suits(hand)[1]}


def test_duplicate_differences_skip_every_deal_without_playing():
    recorder = TrumpRecorder()
    diffs = duplicate_differences(
        recorder, HeuristicAgent(), 10, np.random.default_rng(0), lambda hand: None
    )
    assert np.all(np.isnan(diffs)) and not recorder.trumps


class SeatRecorder(HeuristicAgent):
    def __init__(self):
        self.seats = []

    def play_card(self, obs, legal):
        self.seats.append(-obs.chooser % 4)
        return super().play_card(obs, legal)


def test_team_duplicate_differences_keep_each_agent_in_its_place_in_the_team():
    a0, b0, a1, b1 = (SeatRecorder() for _ in range(4))
    team_duplicate_differences((a0, a1), (b0, b1), 1, np.random.default_rng(0))
    assert [list(dict.fromkeys(agent.seats)) for agent in (a0, b0, a1, b1)] == [
        [0, 1],
        [1, 0],
        [2, 3],
        [3, 2],
    ]


def test_team_duplicate_differences_of_mixed_teams_change_sign_when_the_teams_swap():
    mixed, other = (HeuristicAgent(), LowestCardAgent()), (LowestCardAgent(), LowestCardAgent())
    ab = team_duplicate_differences(mixed, other, 100, np.random.default_rng(0))
    ba = team_duplicate_differences(other, mixed, 100, np.random.default_rng(0))
    assert np.array_equal(ab, -ba)
    assert np.any(ab != 0)


def random_teams(i):
    a = RandomAgent(np.random.default_rng([1, i]))
    b = RandomAgent(np.random.default_rng([2, i]))
    return (a, a), (b, b)


class FailingAgent(HeuristicAgent):
    def play_card(self, obs, legal):
        raise RuntimeError("network down")


def teams_failing_on_tens(i):
    a = FailingAgent() if i % 10 == 0 else HeuristicAgent()
    return (a, a), (LowestCardAgent(), LowestCardAgent())


def test_parallel_duplicate_differences_match_a_sequential_loop_over_the_same_deals():
    diffs, errors = parallel_duplicate_differences(random_teams, range(60), seed=3, n_workers=4)
    expected = []
    for i in range(60):
        team_a, team_b = random_teams(i)
        hands = deal(np.random.default_rng([3, i]))
        expected.append(duplicate_deal(hands, i % 4, team_a, team_b))
    assert errors == {}
    assert np.array_equal(diffs, np.array(expected))


def test_parallel_duplicate_differences_give_the_same_value_to_a_deal_played_alone():
    full, _ = parallel_duplicate_differences(random_teams, range(60), seed=3, n_workers=4)
    subset, _ = parallel_duplicate_differences(random_teams, [42, 5, 17], seed=3, n_workers=4)
    assert np.array_equal(subset, full[[42, 5, 17]])


def test_parallel_duplicate_differences_record_failed_deals_and_play_the_others():
    diffs, errors = parallel_duplicate_differences(
        teams_failing_on_tens, range(40), seed=3, n_workers=4
    )
    assert sorted(errors) == [0, 10, 20, 30]
    assert all("network down" in message for message in errors.values())
    failed = np.arange(40) % 10 == 0
    assert np.all(np.isnan(diffs[failed])) and not np.any(np.isnan(diffs[~failed]))


def test_parallel_duplicate_differences_build_new_agents_for_every_deal():
    built = []

    def teams(i):
        built.append(i)
        return random_teams(i)

    parallel_duplicate_differences(teams, range(20), seed=3, n_workers=4)
    assert sorted(built) == list(range(20))


def test_parallel_duplicate_differences_print_progress_only_when_asked(capsys):
    parallel_duplicate_differences(random_teams, range(10), seed=3, n_workers=4)
    assert capsys.readouterr().out == ""
    parallel_duplicate_differences(random_teams, range(10), seed=3, n_workers=4, progress=5)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(",")[0] for line in lines] == ["5/10 deals", "10/10 deals"]


def test_parallel_duplicate_differences_report_every_deal_with_its_result():
    reported = {}
    diffs, errors = parallel_duplicate_differences(
        teams_failing_on_tens,
        range(40),
        seed=3,
        n_workers=4,
        on_done=lambda i, diff, error: reported.update({i: (diff, error)}),
    )
    assert sorted(reported) == list(range(40))
    assert np.array_equal([reported[i][0] for i in range(40)], diffs, equal_nan=True)
    assert {i: error for i, (_, error) in reported.items() if error is not None} == errors


def test_parallel_duplicate_differences_report_a_deal_while_others_are_still_playing():
    first_reported = threading.Event()

    def teams(i):
        if i == 1 and not first_reported.wait(timeout=10):
            raise RuntimeError("deal 0 was not reported in time")
        return random_teams(i)

    _, errors = parallel_duplicate_differences(
        teams, [0, 1], seed=3, n_workers=2, on_done=lambda i, diff, error: first_reported.set()
    )
    assert errors == {}


def test_parallel_duplicate_differences_interrupted_report_the_started_deals_only():
    started, reported, interrupted = [], [], []

    def slow_teams(i):
        started.append(i)
        time.sleep(0.05)
        return random_teams(i)

    def interrupt_once(i, diff, error):
        if not interrupted:
            interrupted.append(i)
            raise KeyboardInterrupt
        reported.append(i)

    with pytest.raises(KeyboardInterrupt):
        parallel_duplicate_differences(
            slow_teams, range(40), seed=3, n_workers=2, on_done=interrupt_once
        )
    assert len(started) < 40
    assert sorted(reported) == sorted(started)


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
