"""First step of the review: the model reads each finished hand alone and lists its mistakes.

Every mistake is checked against the hand (the card was played, the other one was legal). Hands
already reviewed are skipped, so after a failure the same command asks only for the missing ones.
Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_find_mistakes.py --hands runs/llm_learn/hands_0-19.jsonl
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from llm_eval import MODEL, call_cost
from llm_learn import REVIEW_EFFORT, REVIEW_TIMEOUT, read_hands, state_from_json
from openai import OpenAI

from trionfo.cards import card_name
from trionfo.game import HandState
from trionfo.llm import TABLE_SEATS, LLMAgent


def review(hand_id: int, state: HandState) -> dict[str, Any]:
    """Ask a new agent for the mistakes of one hand.

    Args:
        hand_id: Id of the hand.
        state: The finished hand.

    Returns:
        The record to save: hand id, mistakes (None if the request failed), error and calls.
    """
    client = OpenAI(timeout=REVIEW_TIMEOUT, max_retries=5)
    # The generator is only for cards and trump, which are not asked here.
    agent = LLMAgent(None, client, MODEL, REVIEW_EFFORT, np.random.default_rng(0))
    mistakes, error = None, None
    try:
        mistakes = [asdict(mistake) for mistake in agent.find_mistakes(state)]
    except Exception as exc:  # the other hands are still good
        error = repr(exc)
    return {"hand_id": hand_id, "mistakes": mistakes, "error": error, "calls": agent.calls}


def main() -> None:
    """Review the hands not reviewed yet, saving and printing each one as it arrives."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=Path, required=True, help=".jsonl file of llm_learn.py")
    parser.add_argument("--out", type=Path, help=".jsonl file; by default next to the hands")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    args = parser.parse_args()
    path = args.out or args.hands.with_name(f"{args.hands.stem}_mistakes.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {row["hand_id"] for row in rows if row["error"] is None}
    played, _ = read_hands(args.hands)
    missing = [i for i in sorted(played) if i not in done]
    print(f"{len(done)} hands already reviewed, {len(missing)} to review", flush=True)
    cost, failed = 0.0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(review, i, state_from_json(played[i]["state"])) for i in missing]
        for future in as_completed(futures):
            row = future.result()
            with path.open("a") as file:
                file.write(json.dumps(row) + "\n")
            cost += sum(call_cost(call) for call in row["calls"])
            if row["error"]:
                failed.append(row["hand_id"])
            for m in row["mistakes"] or []:
                print(
                    f"hand {row['hand_id']}, trick {m['trick']}, {TABLE_SEATS[m['seat']]}: "
                    f"{card_name(m['played'])} -> {card_name(m['better'])}. {m['reason']}",
                    flush=True,
                )
    print(f"{len(missing)} hands, {cost:.4f} USD, failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
