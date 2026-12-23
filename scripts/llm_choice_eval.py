"""Value of a language model's trump and cancel decisions, read from saved redeal tables.

No card is played here: each chooser's hand was already played with every legal trump (or, for
the hands that may be cancelled, with the fixed rule's trump) over 100 deals of the other cards,
by the card network in all four seats. The model answers the question on each hand, and the mean
margin of its answer is compared, hand by hand, with the fixed rule, the trump head and the best
answer in hindsight. Each answer is saved as soon as it arrives, with the log of its model calls,
as one line of a .jsonl file; the whole run is saved at the end as one .json file. Needs the
``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_choice_eval.py --hands 20
    python scripts/llm_choice_eval.py --hands 80 --start 915 --only cancel
"""

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from openai import OpenAI

from trionfo.agents import fixed_cancel, fixed_trump_choice, model_cancel
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.encoding import TRUMP_CHOICE_SIZE, encode_trump_choice
from trionfo.evaluation import mean_confidence_interval
from trionfo.game import THIRDS_PER_POINT, legal_trump_choices, new_hand
from trionfo.llm import LLMAgent
from trionfo.torch_q import HiddenNet, TorchQ

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DEVICE = torch.device("cpu")
HEAD, HEAD_WIDTH = "cancel_head", 16
MODEL, EFFORT = "gpt-6-luna", "low"
# Seconds before a call is dropped and retried; the client's default is 600, a real call
# takes about 10 at most.
CALL_TIMEOUT = 60
# USD per token: input, cached input, output (reasoning included), checked on 17/12/2026.
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6
# Saved tables: notebook 10 (trump, hands from seed 0) and notebook 13 (cancel, seed 2).
TRUMP_TABLE, TRUMP_HAND_SEED = "trump_redeal.npz", 0
CANCEL_TABLE = "cancel_redeal_eval_seed2.npz"
# The trump table holds margins in thirds divided by 35; the cancel table in thirds.
TRUMP_TO_POINTS = 35 / THIRDS_PER_POINT
# Called with each finished question: its index, its agent, the answer and the error (or None).
OnDone = Callable[[int, LLMAgent, Any, str | None], None]


def load_head() -> TorchQ:
    """Load the trump head from the checkpoints folder.

    Returns:
        The head wrapped as a value model, for predictions only.
    """
    net = HiddenNet(TRUMP_CHOICE_SIZE, HEAD_WIDTH).to(DEVICE)
    path = ROOT / "checkpoints" / f"{HEAD}.pt"
    net.load_state_dict(torch.load(path, map_location=DEVICE)["net"])
    return TorchQ(net, torch.optim.Adam(net.parameters()))


def trump_hands(n: int) -> list[tuple[tuple[int, ...], list[tuple[int, bool]]]]:
    """Regenerate the first hands of the trump table, as notebook 10 dealt them.

    Args:
        n: Number of hands, counted from the first.

    Returns:
        For each hand, the chooser's cards and the legal trump choices, in the order of the
        table's rows.
    """
    rng = np.random.default_rng(TRUMP_HAND_SEED)
    hands = []
    for i in range(n):
        cards = deal(rng)
        chooser = i % NUM_PLAYERS
        hands.append((tuple(cards[chooser]), legal_trump_choices(new_hand(cards, chooser))))
    return hands


def save_answer(
    path: Path, table: str, start: int, k: int, agent: LLMAgent, answer: Any, error: str | None
) -> None:
    """Append one answer to the .jsonl file of the run.

    Args:
        path: The file, created if missing.
        table: "trump" or "cancel".
        start: Index in the table of the first hand of the run.
        k: Index of the question in the run.
        agent: The agent that answered, with its call log.
        answer: The (trump, cricca) pair or the cancel decision; None if the question failed.
        error: The error of a failed question, or None.
    """
    line = {
        "table": table,
        "hand": start + k,
        "answer": answer,
        "error": error,
        "fallbacks": agent.fallbacks,
        "calls": agent.calls,
    }
    with path.open("a") as file:
        file.write(json.dumps(line) + "\n")


def ask_all(
    questions: list[Callable[[LLMAgent], Any]], workers: int, on_done: OnDone
) -> tuple[list[Any], list[LLMAgent], dict[int, str]]:
    """Ask the model every question on parallel threads, each with a new agent and client.

    If the run is interrupted (Ctrl-C), the questions not yet asked are dropped; the few in
    progress are lost.

    Args:
        questions: Functions of an LLMAgent returning its answer to one question.
        workers: Number of threads.
        on_done: Called from the calling thread as soon as each question finishes.

    Returns:
        The answers in the order of the questions (None for a failed one), the agents with
        their call logs, and the error of each failed question by index.
    """
    agents = [
        LLMAgent(
            None,
            OpenAI(timeout=CALL_TIMEOUT, max_retries=5),
            MODEL,
            EFFORT,
            np.random.default_rng(k),
        )
        for k in range(len(questions))
    ]
    answers: list[Any] = [None] * len(questions)
    errors: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(q, agents[k]): k for k, q in enumerate(questions)}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                k = futures[future]
                try:
                    answers[k] = future.result()
                except Exception as exc:  # one failed question must not stop the others
                    errors[k] = repr(exc)
                on_done(k, agents[k], answers[k], errors.get(k))
                if done % max(1, len(questions) // 10) == 0:
                    print(f"  {done}/{len(questions)} answered, {len(errors)} failed", flush=True)
        except BaseException:  # KeyboardInterrupt is not an Exception
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return answers, agents, errors


def show(label: str, x: np.ndarray) -> None:
    """Print the mean of paired differences with its 95% interval.

    Args:
        label: What the differences compare.
        x: One difference per hand, in points.
    """
    mean, half_width = mean_confidence_interval(x)
    print(f"  {label:<28} {mean:+.3f} ± {half_width:.3f}")


def evaluate_trump(
    start: int, n: int, workers: int, head: TorchQ, on_done: OnDone
) -> dict[str, Any]:
    """Ask the model the trump question on hands of the trump table and compare.

    Args:
        start: Index of the first hand.
        n: Number of hands.
        workers: Number of threads.
        head: The trump head.
        on_done: Called with each finished question, to save it.

    Returns:
        The record to save: choices, values and call logs.
    """
    table = np.load(RUNS / TRUMP_TABLE)
    hands = trump_hands(start + n)[start:]
    questions = [
        lambda agent, hand=hand, legal=legal: agent.choose_trump(hand, legal)
        for hand, legal in hands
    ]
    answers, agents, errors = ask_all(questions, workers, on_done)
    rows = np.split(np.arange(len(table["hand"])), np.flatnonzero(np.diff(table["hand"])) + 1)
    values: dict[str, list[float]] = {"llm": [], "rule": [], "head": [], "best": []}
    picks: dict[str, list[int]] = {"llm": [], "rule": [], "head": []}
    for (hand, legal), answer, idx in zip(hands, answers, rows[start:], strict=False):
        if answer is None:
            continue
        mean = table["g"][idx].mean(axis=1) * TRUMP_TO_POINTS
        x = np.stack([encode_trump_choice(hand, t, c) for t, c in legal])
        assert np.array_equal(x, table["x"][idx])
        chosen = {
            "llm": legal.index(answer),
            "rule": legal.index(fixed_trump_choice(hand)),
            "head": int(np.argmax(head.predict(x))),
        }
        for name, k in chosen.items():
            values[name].append(float(mean[k]))
            picks[name].append(k)
        values["best"].append(float(mean.max()))
    v = {name: np.array(x) for name, x in values.items()}
    print(f"trump: {len(v['llm'])} hands, {len(errors)} failed")
    show("LLM - rule", v["llm"] - v["rule"])
    show("LLM - head", v["llm"] - v["head"])
    show("head - rule", v["head"] - v["rule"])
    show("best in hindsight - rule", v["best"] - v["rule"])
    same = np.mean(np.array(picks["llm"]) == np.array(picks["rule"]))
    print(f"  LLM picks the rule's choice in {same:.1%} of the hands")
    return {
        "picks": picks,
        "values": values,
        "errors": {str(k): e for k, e in errors.items()},
        "fallbacks": sum(a.fallbacks for a in agents),
        "calls": [a.calls for a in agents],
    }


def evaluate_cancel(
    start: int, n: int, workers: int, head: TorchQ, on_done: OnDone
) -> dict[str, Any]:
    """Ask the model the cancel question on hands of the cancel table and compare.

    Args:
        start: Index of the first hand.
        n: Number of hands.
        workers: Number of threads.
        head: The trump head.
        on_done: Called with each finished question, to save it.

    Returns:
        The record to save: decisions, values and call logs.
    """
    table = np.load(RUNS / CANCEL_TABLE)
    hands = [tuple(int(c) for c in hand) for hand in table["hand"][start : start + n]]
    questions = [lambda agent, hand=hand: agent.cancel_hand(hand) for hand in hands]
    answers, agents, errors = ask_all(questions, workers, on_done)
    play_value = table["margin"][start : start + n].mean(axis=1) / THIRDS_PER_POINT
    done = [k for k, a in enumerate(answers) if a is not None]
    cancels = {
        "llm": np.array([answers[k] for k in done]),
        "rule": np.array([fixed_cancel(hands[k]) for k in done]),
        "head": np.array([model_cancel(head, hands[k]) for k in done]),
        "never": np.zeros(len(done), dtype=bool),
    }
    play = play_value[done]
    v = {name: np.where(c, 0.0, play) for name, c in cancels.items()}
    v["best"] = np.maximum(play, 0.0)
    print(f"cancel: {len(done)} hands, {len(errors)} failed")
    show("LLM - rule", v["llm"] - v["rule"])
    show("LLM - head", v["llm"] - v["head"])
    show("LLM - never cancel", v["llm"] - v["never"])
    show("best in hindsight - rule", v["best"] - v["rule"])
    rates = ", ".join(f"{name} {c.mean():.0%}" for name, c in cancels.items() if name != "never")
    print(f"  cancel rate: {rates}")
    return {
        "cancels": {name: c.tolist() for name, c in cancels.items()},
        "play_value": play.tolist(),
        "errors": {str(k): e for k, e in errors.items()},
        "fallbacks": sum(a.fallbacks for a in agents),
        "calls": [a.calls for a in agents],
    }


def cost(calls: list[dict[str, Any]]) -> float:
    """Return the price in USD of logged model calls.

    Args:
        calls: Records of ``LLMAgent.calls``.

    Returns:
        The cost of their input and output tokens.
    """
    return sum(
        (c["input_tokens"] - c["cached_tokens"]) * PRICE_IN
        + c["cached_tokens"] * PRICE_CACHED
        + c["output_tokens"] * PRICE_OUT
        for c in calls
    )


def main() -> None:
    """Run both evaluations, print a summary and save the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, required=True, help="hands per table, up to 1000")
    parser.add_argument("--start", type=int, default=0, help="index of the first hand")
    parser.add_argument("--only", choices=["trump", "cancel"], help="run one table only")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    parser.add_argument("--out", type=Path, default=RUNS / "llm_choice")
    args = parser.parse_args()
    run = f"hands_{args.hands}"
    if args.start or args.only:
        run = f"hands_{args.start}-{args.start + args.hands - 1}_{args.only or 'both'}"
    args.out.mkdir(parents=True, exist_ok=True)
    path, answers_path = args.out / f"{run}.json", args.out / f"{run}.jsonl"
    for old in (path, answers_path):
        if old.exists():
            parser.error(f"{old} already exists: move it or choose another --out")

    head = load_head()
    record: dict[str, Any] = {
        "model": MODEL,
        "effort": EFFORT,
        "start": args.start,
        "hands": args.hands,
    }
    for name, evaluate in (("trump", evaluate_trump), ("cancel", evaluate_cancel)):
        if args.only not in (None, name):
            continue
        start = time.perf_counter()
        save = partial(save_answer, answers_path, name, args.start)
        result = evaluate(args.start, args.hands, args.workers, head, save)
        calls = [c for agent_calls in result["calls"] for c in agent_calls]
        result["seconds"] = time.perf_counter() - start
        result["cost_usd"] = cost(calls)
        print(
            f"  {len(calls)} calls, {result['cost_usd']:.4f} USD, {result['seconds']:.0f} s, "
            f"random fallbacks {result['fallbacks']}"
        )
        record[name] = result

    path.write_text(json.dumps(record, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
