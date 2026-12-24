"""Lessons on choosing trump, written by the model from its own choices without any result.

Reads the hands of llm_trump_choices.py and asks the model, several times independently, to write
lessons from all of them. It is the control of the experience on trump: the model sees many hands
and its two choices, but not how they went. Each list is saved as it arrives and never written
again, so that nobody can pick the best looking; the same command writes only the missing lists.
Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_trump_lessons.py --lists 5
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from llm_eval import MODEL, ROOT, call_cost
from llm_learn import REVIEW_EFFORT, REVIEW_TIMEOUT, read_hands
from openai import OpenAI

from trionfo.llm import LLMAgent, TwoTrumpsHand

NUM_HANDS = 300


def seen_hand(row: dict[str, Any]) -> TwoTrumpsHand:
    """Rebuild what the model may read of one saved hand, without results.

    Args:
        row: One line of the file of llm_trump_choices.py.

    Returns:
        The chooser's ten cards with the model's two choices.
    """
    first, second = (tuple(choice) for choice in row["choices"])
    return TwoTrumpsHand(tuple(row["hand"]), (first, second))


def read_lessons(path: Path) -> tuple[dict[int, list[str]], float]:
    """Read the lists of lessons saved so far and what every line of the file cost.

    Args:
        path: The .jsonl file of the lessons; it may not exist yet.

    Returns:
        The lessons of each list by its number, and the cost in USD of all the calls, failed
        lists included.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    lists = {row["list"]: row["lessons"] for row in rows if row["error"] is None}
    return lists, sum(call_cost(call) for row in rows for call in row["calls"])


def main() -> None:
    """Write the missing lists of lessons, then print them all with their cost."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lists", type=int, required=True, help="write lists 0 to LISTS - 1")
    parser.add_argument("--workers", type=int, default=5, help="parallel threads")
    parser.add_argument("--dir", type=Path, default=ROOT / "runs" / "llm_trump")
    args = parser.parse_args()
    rows, _ = read_hands(args.dir / "choices.jsonl")
    if missing_hands := [i for i in range(NUM_HANDS) if i not in rows]:
        parser.error(f"{len(missing_hands)} hands are missing: run llm_trump_choices.py first")
    seen = [seen_hand(rows[i]) for i in range(NUM_HANDS)]
    path = args.dir / "lessons_control.jsonl"
    lock = threading.Lock()

    def write_and_save(number: int) -> None:
        client = OpenAI(timeout=REVIEW_TIMEOUT, max_retries=5)
        agent = LLMAgent(None, client, MODEL, REVIEW_EFFORT, np.random.default_rng(0))
        lessons, error = None, None
        try:
            lessons = agent.write_trump_lessons(seen)
        except Exception as exc:  # the other lists are still good
            error = repr(exc)
        row = {"list": number, "lessons": lessons, "error": error, "calls": agent.calls}
        with lock, path.open("a") as file:
            file.write(json.dumps(row) + "\n")

    start = time.perf_counter()
    saved, _ = read_lessons(path)
    missing = [number for number in range(args.lists) if number not in saved]
    print(f"{args.lists - len(missing)} lists already saved, {len(missing)} to write", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(write_and_save, missing))

    saved, cost = read_lessons(path)
    for number in sorted(saved):
        print(f"\n--- list {number}")
        for k, lesson in enumerate(saved[number], start=1):
            print(f"{k}. {lesson}")
    print(f"\n{time.perf_counter() - start:.0f} s, {cost:.4f} USD in the file")
    if failed := [number for number in range(args.lists) if number not in saved]:
        parser.error(f"lists {failed} failed: run the same command again")


if __name__ == "__main__":
    main()
