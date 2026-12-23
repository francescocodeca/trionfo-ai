"""Second step of the review: the model turns the mistakes of all the hands into lessons.

Reads the mistakes of llm_find_mistakes.py, all of them, right or wrong: nobody filters them for
the model. The request is repeated to see how much the lessons change from one reply to the
next; the first reply that succeeds is the one to use, fixed in advance so as not to pick the
best looking. Its file can be given to ``llm_learn.py --lessons``. Needs the ``llm`` extra and
OPENAI_API_KEY.

Usage:
    python scripts/llm_lessons_from_mistakes.py --hands runs/llm_learn/hands_0-19.jsonl \
        --mistakes runs/llm_learn/hands_0-19_mistakes_choices.jsonl \
        --out runs/llm_learn/lessons_1.json
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from llm_eval import MODEL, call_cost
from llm_learn import REVIEW_EFFORT, REVIEW_TIMEOUT, read_hands, state_from_json
from openai import OpenAI

from trionfo.llm import LLMAgent, Mistake


def main() -> None:
    """Ask for the lessons, print every reply and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=Path, required=True, help=".jsonl file of llm_learn.py")
    parser.add_argument("--mistakes", type=Path, required=True, help="llm_find_mistakes.py file")
    parser.add_argument("--lessons", type=Path, help=".json file of the previous lessons")
    parser.add_argument("--repeats", type=int, default=5, help="number of replies")
    parser.add_argument("--out", type=Path, required=True, help=".json file to write")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists: move it or choose another --out")
    previous = json.loads(args.lessons.read_text())["lessons"] if args.lessons else []
    played, _ = read_hands(args.hands)
    rows = [json.loads(line) for line in args.mistakes.read_text().splitlines()]
    found = {row["hand_id"]: row["mistakes"] for row in rows if row["error"] is None}
    if missing := sorted(set(played) - set(found)):
        parser.error(f"hands {missing} are not reviewed yet: run llm_find_mistakes.py again")
    reviews = [
        (state_from_json(played[i]["state"]), [Mistake(**m) for m in found[i]])
        for i in sorted(played)
    ]

    def ask(_: int) -> dict[str, Any]:
        client = OpenAI(timeout=REVIEW_TIMEOUT, max_retries=5)
        # The generator is only for cards and trump, which are not asked here.
        rng = np.random.default_rng(0)
        agent = LLMAgent(None, client, MODEL, REVIEW_EFFORT, rng, lessons=previous)
        lessons, error = None, None
        try:
            lessons = agent.write_lessons_from_mistakes(reviews)
        except Exception as exc:  # the other replies are still good
            error = repr(exc)
        return {"lessons": lessons, "error": error, "calls": agent.calls}

    with ThreadPoolExecutor(max_workers=args.repeats) as pool:
        replies = list(pool.map(ask, range(args.repeats)))
    good = [reply["lessons"] for reply in replies if reply["lessons"]]
    cost = sum(call_cost(call) for reply in replies for call in reply["calls"])
    record = {
        "model": MODEL,
        "review_effort": REVIEW_EFFORT,
        "hands": args.hands.name,
        "mistakes": args.mistakes.name,
        "previous_lessons": previous,
        "lessons": good[0] if good else None,
        "cost_usd": cost,
        "replies": replies,
    }
    args.out.write_text(json.dumps(record, indent=1))
    print(f"{sum(len(m) for _, m in reviews)} mistakes in {len(reviews)} hands, {cost:.4f} USD")
    for number, reply in enumerate(replies, start=1):
        print(f"\n--- reply {number}" + (f" failed: {reply['error']}" if reply["error"] else ""))
        for k, lesson in enumerate(reply["lessons"] or [], start=1):
            print(f"{k}. {lesson}")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
