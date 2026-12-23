"""Evaluation of agents against each other over many hands."""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

import numpy as np

from trionfo.agents import Agent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.game import hand_points
from trionfo.play import play_hand

# Two-sided 95% quantile of the standard normal distribution.
Z_95 = 1.96

# The agents of a deal: (team A, team B), each as (first seat, seat across the table).
Teams = tuple[tuple[Agent, Agent], tuple[Agent, Agent]]


def duplicate_deal(
    hands: list[list[int]],
    chooser: int,
    team_a: tuple[Agent, Agent],
    team_b: tuple[Agent, Agent],
    trump: tuple[int, bool] | None = None,
) -> float:
    """Play one deal twice with the teams swapped and return team A's mean point difference.

    The first agent of each team plays the team's first seat (0 or 1) and the second agent the
    seat across the table (2 or 3); each keeps its place in the team when the teams swap seats.

    Args:
        hands: The four hands of the deal, by seat.
        chooser: Seat that chooses trump in both plays.
        team_a: The two agents of the first team, in seats 0 and 2 in the first play.
        team_b: The two agents of the second team, in seats 1 and 3 in the first play.
        trump: The (trump, cricca) pair imposed in both plays, or None to let the chooser's
            agent decide.

    Returns:
        Team A's points minus team B's points, averaged over the two plays.
    """
    a_first = [team_a[0], team_b[0], team_a[1], team_b[1]]
    b_first = [team_b[0], team_a[0], team_b[1], team_a[1]]
    first = hand_points(play_hand(hands, chooser, a_first, trump))
    second = hand_points(play_hand(hands, chooser, b_first, trump))
    return ((first[0] - first[1]) + (second[1] - second[0])) / 2


def team_duplicate_differences(
    team_a: tuple[Agent, Agent],
    team_b: tuple[Agent, Agent],
    n_deals: int,
    rng: np.random.Generator,
    trump_rule: Callable[[tuple[int, ...]], tuple[int, bool] | None] | None = None,
) -> np.ndarray:
    """Play each deal twice with the teams swapped and return the point difference per deal.

    The first agent of each team plays the team's first seat (0 or 1) and the second agent the
    seat across the table (2 or 3); each keeps its place in the team when the teams swap seats.
    The chooser rotates over the deals, so both members of a team choose trump equally often.

    Args:
        team_a: The two agents of the first team, in seats 0 and 2 in the first play.
        team_b: The two agents of the second team, in seats 1 and 3 in the first play.
        n_deals: Number of deals; each is played twice.
        rng: Random generator for the deals.
        trump_rule: Function of the chooser's hand giving the (trump, cricca) pair imposed in
            both plays, or None to skip the deal; if not given, the chooser's agent decides.

    Returns:
        Array of length ``n_deals``: for each deal, team A's points minus team B's points,
        averaged over the two plays; NaN for a skipped deal, so that runs with the same seed
        stay aligned.
    """
    diffs = np.empty(n_deals)
    for i in range(n_deals):
        hands = deal(rng)
        chooser = i % NUM_PLAYERS
        trump = None
        if trump_rule is not None:
            trump = trump_rule(tuple(hands[chooser]))
            if trump is None:
                diffs[i] = np.nan
                continue
        diffs[i] = duplicate_deal(hands, chooser, team_a, team_b, trump)
    return diffs


def duplicate_differences(
    agent_a: Agent,
    agent_b: Agent,
    n_deals: int,
    rng: np.random.Generator,
    trump_rule: Callable[[tuple[int, ...]], tuple[int, bool] | None] | None = None,
) -> np.ndarray:
    """Play each deal twice with the teams swapped and return the point difference per deal.

    Agent A plays seats 0 and 2 and agent B seats 1 and 3, then the same cards are played again
    with A in seats 1 and 3. The luck of the cards mostly cancels between the two plays, so the
    differences vary less than over single hands. The chooser rotates over the deals.

    Args:
        agent_a: Agent playing both seats of the first team.
        agent_b: Agent playing both seats of the second team.
        n_deals: Number of deals; each is played twice.
        rng: Random generator for the deals.
        trump_rule: Function of the chooser's hand giving the (trump, cricca) pair imposed in
            both plays, or None to skip the deal; if not given, the chooser's agent decides.

    Returns:
        Array of length ``n_deals``: for each deal, A's points minus B's points, averaged over
        the two plays; NaN for a skipped deal, so that runs with the same seed stay aligned.
    """
    return team_duplicate_differences(
        (agent_a, agent_a), (agent_b, agent_b), n_deals, rng, trump_rule
    )


def parallel_duplicate_differences(
    make_teams: Callable[[int], Teams],
    deal_ids: Sequence[int],
    seed: int,
    n_workers: int = 16,
    progress: int = 0,
    on_done: Callable[[int, float, str | None], None] | None = None,
) -> tuple[np.ndarray, dict[int, str]]:
    """Play duplicate deals on parallel threads and return the differences in the given order.

    Deal ``i`` comes from its own generator, ``np.random.default_rng([seed, i])``, and is chosen
    by seat ``i % 4``, so its cards and chooser do not depend on which thread plays it or when:
    a failed deal can be played again alone and gives the same cards. Every deal gets new agents
    from ``make_teams``, so no agent is shared between threads. Threads help when the agents wait
    on the network (an LLM); for agents that only compute they bring nothing.

    If the run is interrupted (Ctrl-C), the deals not yet started are dropped, those in progress
    are finished and reported to ``on_done``, and the interruption is raised again.

    Args:
        make_teams: Function of the deal id returning new (team A, team B) agents for that deal.
        deal_ids: Ids of the deals to play, such as range(200).
        seed: Seed shared by all the deals.
        n_workers: Number of threads.
        progress: Print a line every this many finished deals; 0 prints nothing.
        on_done: Called as soon as each deal finishes with its id, its difference (NaN if it
            failed) and its error (None if it was played), for example to save it. Always called
            from the calling thread, one deal at a time, so it needs no lock.

    Returns:
        Array aligned with ``deal_ids``: for each deal, team A's points minus team B's points,
        averaged over the two plays, NaN if the deal failed; and the error of each failed deal,
        by deal id.
    """
    diffs = np.full(len(deal_ids), np.nan)
    errors: dict[int, str] = {}

    def play(i: int) -> float:
        hands = deal(np.random.default_rng([seed, i]))
        team_a, team_b = make_teams(i)
        return duplicate_deal(hands, i % NUM_PLAYERS, team_a, team_b)

    futures: dict[Future[float], int] = {}
    reported: set[int] = set()

    def report(future: Future[float]) -> None:
        k = futures[future]
        try:
            diffs[k] = future.result()
        except Exception as exc:  # one failed deal must not stop the others
            errors[deal_ids[k]] = repr(exc)
        if on_done is not None:
            on_done(deal_ids[k], float(diffs[k]), errors.get(deal_ids[k]))
        reported.add(k)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures.update({pool.submit(play, i): k for k, i in enumerate(deal_ids)})
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                report(future)
                if progress and done % progress == 0:
                    elapsed = time.perf_counter() - start
                    print(
                        f"{done}/{len(deal_ids)} deals, {len(errors)} failed, {elapsed:.0f} s",
                        flush=True,
                    )
        except BaseException:  # KeyboardInterrupt is not an Exception
            # cancel() drops a deal still in the queue and returns False for a started one.
            started = [f for f, k in futures.items() if k not in reported and not f.cancel()]
            if progress:
                print(f"stopping: waiting for {len(started)} deals in progress", flush=True)
            for future in as_completed(started):
                report(future)
            raise
    return diffs, errors


def mean_confidence_interval(x: np.ndarray, z: float = Z_95) -> tuple[float, float]:
    """Return the sample mean and the half-width of its normal confidence interval.

    The interval is mean ± z * s / sqrt(n), with s the sample standard deviation. It relies on the
    central limit theorem, so the samples must be independent and n large (hundreds or more).

    Args:
        x: Independent samples, such as the differences per deal.
        z: Quantile of the standard normal; 1.96 gives a 95% interval.

    Returns:
        The mean and the half-width of the interval.

    Raises:
        ValueError: If there are fewer than two samples.
    """
    if len(x) < 2:
        raise ValueError(f"need at least two samples, got {len(x)}")
    return float(np.mean(x)), float(z * np.std(x, ddof=1) / np.sqrt(len(x)))
