"""Control of the lessons: the same request repeated with the hands and without any hand.

If the lessons written after reading the hands say the same as those written from the rules
alone, the hands taught nothing. Each reply is one independent call, because the model answers
differently every time. Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_review_control.py --hands runs/llm_learn/hands_0-19.jsonl --repeats 5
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

from trionfo.game import HandState
from trionfo.llm import LLMAgent


def ask(states: list[HandState]) -> dict[str, Any]:
    """Ask a new agent, with no lessons yet, to write them.

    Args:
        states: Finished hands to read; empty for the control.

    Returns:
        The lessons (None if the request failed), the error and the logged calls.
    """
    client = OpenAI(timeout=REVIEW_TIMEOUT, max_retries=5)
    # The generator is only for cards and trump, which are not asked here.
    agent = LLMAgent(None, client, MODEL, REVIEW_EFFORT, np.random.default_rng(0))
    lessons, error = None, None
    try:
        lessons = agent.write_lessons(states)
    except Exception as exc:  # the other replies are still good
        error = repr(exc)
    return {"lessons": lessons, "error": error, "calls": agent.calls}


def main() -> None:
    """Ask for the lessons with and without hands, save the replies and print them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=Path, required=True, help=".jsonl file of llm_learn.py")
    parser.add_argument("--repeats", type=int, default=5, help="replies of each kind")
    args = parser.parse_args()
    path = args.hands.with_name(f"{args.hands.stem}_control.json")
    if path.exists():
        parser.error(f"{path} already exists: move it first")
    played, _ = read_hands(args.hands)
    states = [state_from_json(played[i]["state"]) for i in sorted(played)]
    if not states:
        parser.error(f"no finished hands in {args.hands}")

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {
            "with_hands": [pool.submit(ask, states) for _ in range(args.repeats)],
            "rules_only": [pool.submit(ask, []) for _ in range(args.repeats)],
        }
    replies = {kind: [future.result() for future in group] for kind, group in futures.items()}
    path.write_text(json.dumps({"model": MODEL, "effort": REVIEW_EFFORT, **replies}, indent=1))
    for kind, group in replies.items():
        cost = sum(call_cost(call) for reply in group for call in reply["calls"])
        print(f"\n##### {kind}: {len(states) if kind == 'with_hands' else 0} hands, {cost:.4f} USD")
        for number, reply in enumerate(group, start=1):
            print(f"--- reply {number}" + (f" failed: {reply['error']}" if reply["error"] else ""))
            for k, lesson in enumerate(reply["lessons"] or [], start=1):
                print(f"{k}. {lesson}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
