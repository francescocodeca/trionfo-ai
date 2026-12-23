"""One round of learning in the prompt: a language model plays hands, then writes lessons.

The model plays the cards in all four seats, each seeing only its own observation; the trump head
chooses trump and no hand is cancelled. Each hand is saved as soon as it finishes, as one line of
a .jsonl file. When all the hands are played, the model reads them face up and writes its lessons,
saved in a .json file that the next round can start from. If some hands fail or the run is
stopped, the same command plays only the missing ones. The deals come from a seed never used to
measure the model (llm_eval.py). Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_learn.py --hands 20
    python scripts/llm_learn.py --hands 50 --start 20 --lessons runs/llm_learn/hands_0-19.json
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from llm_eval import (
    CALL_TIMEOUT,
    CARD_NET,
    CARD_WIDTH,
    DEAL_SEED,
    EFFORT,
    HEAD,
    HEAD_WIDTH,
    MODEL,
    ROOT,
    call_cost,
    load,
)
from openai import OpenAI

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.encoding import PAIR_SIZE, TRUMP_CHOICE_SIZE
from trionfo.game import HandState
from trionfo.llm import LLMAgent
from trionfo.play import play_hand

LEARN_SEED = 2030
assert LEARN_SEED != DEAL_SEED
# One long call reads all the hands, so it may think longer than a call for a card.
REVIEW_EFFORT, REVIEW_TIMEOUT = "medium", 600


def state_from_json(data: dict[str, Any]) -> HandState:
    """Rebuild a hand saved with ``dataclasses.asdict``, turning the lists back into tuples.

    Args:
        data: The fields of the state, as read from JSON.

    Returns:
        The same state that was saved.
    """
    return HandState(
        **data
        | {
            "hands": tuple(tuple(hand) for hand in data["hands"]),
            "trick": tuple(data["trick"]),
            "past_tricks": tuple((leader, tuple(cards)) for leader, cards in data["past_tricks"]),
        }
    )


def read_hands(path: Path) -> tuple[dict[int, dict[str, Any]], float]:
    """Read the hands played so far and what every line of the file cost.

    Args:
        path: The .jsonl file of the round; it may not exist yet.

    Returns:
        The record of each hand played to the end, by hand id, and the cost in USD of all the
        calls, failed hands included.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    played = {row["hand_id"]: row for row in rows if row["error"] is None}
    return played, sum(call_cost(call) for row in rows for call in row["calls"])


def main() -> None:
    """Play the missing hands, then ask for the lessons and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, required=True, help="number of hands")
    parser.add_argument("--start", type=int, default=0, help="id of the first hand")
    parser.add_argument("--lessons", type=Path, help=".json file of the previous round")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "llm_learn")
    args = parser.parse_args()
    lessons = json.loads(args.lessons.read_text())["lessons"] if args.lessons else []
    ids = range(args.start, args.start + args.hands)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"hands_{ids[0]}-{ids[-1]}.json"
    hands_path = path.with_suffix(".jsonl")
    if path.exists():
        parser.error(f"{path} already exists: move it or choose another --out")
    played, _ = read_hands(hands_path)
    if any(row["lessons"] != lessons for row in played.values()):
        parser.error(f"{hands_path} was played with other lessons")

    card, head = load(CARD_NET, PAIR_SIZE, CARD_WIDTH), load(HEAD, TRUMP_CHOICE_SIZE, HEAD_WIDTH)
    lock = threading.Lock()

    def llm_agent(i: int, effort: str, timeout: float) -> LLMAgent:
        rng = np.random.default_rng([LEARN_SEED, i, 1])
        # Only its choice of trump is used; it never cancels.
        chooser = QAgent(card, 0.0, rng, trump_model=head, trump_epsilon=0.0, keep_rows=False)
        client = OpenAI(timeout=timeout, max_retries=5)
        return LLMAgent(chooser, client, MODEL, effort, rng, lessons=lessons)

    def play_and_save(i: int) -> str | None:
        llm = llm_agent(i, EFFORT, CALL_TIMEOUT)
        state, error = None, None
        try:
            hands = deal(np.random.default_rng([LEARN_SEED, i]))
            state = asdict(play_hand(hands, i % NUM_PLAYERS, [llm] * NUM_PLAYERS))
        except Exception as exc:  # one failed hand must not stop the others
            error = repr(exc)
        row = {
            "hand_id": i,
            "lessons": lessons,
            "state": state,
            "error": error,
            "fallbacks": llm.fallbacks,
            "calls": llm.calls,
        }
        # Saved by the thread that played it, so a hand in progress at Ctrl-C is saved too.
        with lock, hands_path.open("a") as file:
            file.write(json.dumps(row) + "\n")
        return error

    start = time.perf_counter()
    missing = [i for i in ids if i not in played]
    print(f"{len(played)} hands already played, {len(missing)} to play", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(play_and_save, i) for i in missing]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                error = future.result()
                seconds = time.perf_counter() - start
                status = f", failed: {error}" if error else ""
                print(f"{done}/{len(missing)} hands, {seconds:.0f} s{status}", flush=True)
        except BaseException:  # KeyboardInterrupt is not an Exception
            pool.shutdown(wait=False, cancel_futures=True)
            print("stopping: waiting for the hands in progress", flush=True)
            raise

    played, cost = read_hands(hands_path)
    failed = [i for i in ids if i not in played]
    fallbacks = sum(row["fallbacks"] for row in played.values())
    print(f"{len(played)} hands, {cost:.4f} USD, random fallbacks {fallbacks}")
    if failed:
        print(f"hands {failed} failed: run the same command again, no lessons written yet")
        return

    reviewer = llm_agent(args.start, REVIEW_EFFORT, REVIEW_TIMEOUT)
    new_lessons, error = None, None
    try:
        new_lessons = reviewer.write_lessons([state_from_json(played[i]["state"]) for i in ids])
    except Exception as exc:  # the hands are already saved
        error = repr(exc)
    review_cost = sum(call_cost(call) for call in reviewer.calls)
    print(f"review: {len(reviewer.calls)} calls, {review_cost:.4f} USD")
    if new_lessons is None:
        print(f"no lessons written: {error}; run the same command again to repeat the review")
        for call in reviewer.calls:
            print(f"--- refused reply\n{call['reply']}")
        return
    record = {
        "model": MODEL,
        "effort": EFFORT,
        "review_effort": REVIEW_EFFORT,
        "learn_seed": LEARN_SEED,
        "hand_ids": list(ids),
        "previous_lessons": lessons,
        "lessons": new_lessons,
        "cost_usd": cost + review_cost,
        "review_calls": reviewer.calls,
    }
    path.write_text(json.dumps(record, indent=1))
    print("\n".join(f"{k}. {lesson}" for k, lesson in enumerate(new_lessons, start=1)))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
