"""Lessons on cancelling, written on one half of the hands and used on the other half.

Reads the hands of llm_cancel_learn.py, which were all played, and splits them at random into two
halves. The model writes its lessons from one half, then answers again, with those lessons,
whether it would cancel each hand of the other half; then the halves are swapped. So no hand is
decided with lessons that saw its result. With ``--source rules`` it is the control: the same
steps, but the lessons are written without any hand. Lessons are saved before they are used and
never written again, so that nobody can pick the best looking; decisions are saved one by one and
the same command asks only the missing ones. Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_cancel_lessons.py --source hands --lists 1
    python scripts/llm_cancel_lessons.py --source rules --lists 1
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from llm_cancel_learn import CANCEL_SEED
from llm_eval import CALL_TIMEOUT, EFFORT, MODEL, ROOT, call_cost
from llm_learn import REVIEW_EFFORT, REVIEW_TIMEOUT, read_hands
from openai import OpenAI

from trionfo.cards import NUM_PLAYERS
from trionfo.game import THIRDS_PER_POINT, cancellable_deal
from trionfo.llm import CancellableHand, LLMAgent

SPLIT_SEED = 0


def split_halves(ids: list[int]) -> tuple[list[int], list[int]]:
    """Split the hands at random into two halves, always the same for the same hands.

    Args:
        ids: The hand ids. Even and odd ids would not do: the chooser's seat is ``id % 4``.

    Returns:
        The sorted ids of each half.
    """
    order = np.random.default_rng(SPLIT_SEED).permutation(ids).tolist()
    middle = len(order) // 2
    return sorted(order[:middle]), sorted(order[middle:])


def played_hand(row: dict[str, Any]) -> CancellableHand:
    """Rebuild what the model may read of one saved hand.

    Args:
        row: One line of the file of llm_cancel_learn.py.

    Returns:
        The chooser's ten cards, dealt again from the seed, with the answer and the result.
    """
    i = row["hand_id"]
    chooser = i % NUM_PLAYERS
    hand = cancellable_deal(np.random.default_rng([CANCEL_SEED, i]), chooser)[chooser]
    margin = round(row["margin"] * THIRDS_PER_POINT)
    return CancellableHand(tuple(hand), row["would_cancel"], row["state"]["trump"], margin)


def main() -> None:
    """Write the lessons if they are not saved yet, then ask the missing decisions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=["hands", "rules"], required=True)
    parser.add_argument("--lists", type=int, required=True, help="lists of lessons per half")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    parser.add_argument("--dir", type=Path, default=ROOT / "runs" / "llm_cancel")
    args = parser.parse_args()
    rows, _ = read_hands(args.dir / "hands.jsonl")
    hands = {i: played_hand(rows[i]) for i in sorted(rows)}
    halves = split_halves(list(hands))
    lessons_path = args.dir / f"lessons_{args.source}.jsonl"
    decisions_path = args.dir / f"decisions_{args.source}.jsonl"
    lock = threading.Lock()

    def save(path: Path, row: dict[str, Any]) -> None:
        with lock, path.open("a") as file:
            file.write(json.dumps(row) + "\n")

    def read(path: Path) -> list[dict[str, Any]]:
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def write_lessons(key: tuple[int, int]) -> None:
        half, number = key
        # Written for the hands of ``half``, so read from the other one.
        source_ids = list(halves[1 - half]) if args.source == "hands" else []
        client = OpenAI(timeout=REVIEW_TIMEOUT, max_retries=5)
        agent = LLMAgent(None, client, MODEL, REVIEW_EFFORT, np.random.default_rng(0))
        lessons, error = None, None
        try:
            lessons = agent.write_cancel_lessons([hands[i] for i in source_ids])
        except Exception as exc:  # the other lists are still good
            error = repr(exc)
        row = {"half": half, "list": number, "read_ids": source_ids, "lessons": lessons}
        save(lessons_path, row | {"error": error, "calls": agent.calls})

    def decide(key: tuple[int, int, int]) -> None:
        half, number, i = key
        client = OpenAI(timeout=CALL_TIMEOUT, max_retries=5)
        rng = np.random.default_rng([CANCEL_SEED, i, 2, number])
        lessons = written[half, number]["lessons"]
        agent = LLMAgent(None, client, MODEL, EFFORT, rng, cancel_lessons=lessons)
        cancel, error = None, None
        try:
            cancel = bool(agent.cancel_hand(hands[i].hand))
        except Exception as exc:  # one failed question must not stop the others
            error = repr(exc)
        row = {"half": half, "list": number, "hand_id": i, "cancel": cancel, "error": error}
        save(decisions_path, row | {"fallbacks": agent.fallbacks, "calls": agent.calls})

    keys = [(half, number) for half in (0, 1) for number in range(args.lists)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        saved = {(r["half"], r["list"]) for r in read(lessons_path) if r["error"] is None}
        list(pool.map(write_lessons, [key for key in keys if key not in saved]))
        written = {(r["half"], r["list"]): r for r in read(lessons_path) if r["error"] is None}
        for half, number in keys:
            if (half, number) not in written:
                parser.error(f"list {number} of half {half} failed: run the same command again")
            print(f"\n--- list {number}, used on half {half}")
            for k, lesson in enumerate(written[half, number]["lessons"], start=1):
                print(f"{k}. {lesson}")

        wanted = [(half, number, i) for half, number in keys for i in halves[half]]
        done = {
            (r["half"], r["list"], r["hand_id"]) for r in read(decisions_path) if r["error"] is None
        }
        missing = [key for key in wanted if key not in done]
        print(f"\n{len(wanted) - len(missing)} decisions saved, {len(missing)} to ask", flush=True)
        list(pool.map(decide, missing))

    decisions = read(decisions_path)
    answers = {
        (r["half"], r["list"], r["hand_id"]): r["cancel"] for r in decisions if r["error"] is None
    }
    cost = sum(call_cost(c) for r in read(lessons_path) + decisions for c in r["calls"])
    print(f"{cost:.4f} USD, random fallbacks {sum(r['fallbacks'] for r in decisions)}")
    if failed := [key for key in wanted if key not in answers]:
        parser.error(f"{len(failed)} decisions failed: run the same command again")
    for half, number in keys:
        old = [hands[i].would_cancel for i in halves[half]]
        new = [answers[half, number, i] for i in halves[half]]
        changed = np.mean([a != b for a, b in zip(old, new, strict=True)])
        print(
            f"half {half}, list {number}: cancelled {np.mean(old):.0%} before, "
            f"{np.mean(new):.0%} with the lessons, {changed:.0%} of the answers changed"
        )


if __name__ == "__main__":
    main()
