"""The two best trump choices of a language model on new hands, to write lessons on trump from.

For each deal the model sees only the chooser's ten cards and names its two best choices, without
any lesson; no card is played. Each answer is saved as soon as it arrives, as one line of a
.jsonl file; the same command with a larger --hands asks only the missing ones. The deals come
from a seed never used before, so they are not the hands of the saved table that measures the
lessons. Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_trump_choices.py --hands 16
    python scripts/llm_trump_choices.py --hands 300
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from llm_cancel_learn import CANCEL_SEED
from llm_eval import CALL_TIMEOUT, DEAL_SEED, EFFORT, MODEL, ROOT
from llm_learn import LEARN_SEED, read_hands
from openai import OpenAI

from trionfo.agents import fixed_trump_choice
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.game import legal_trump_choices, new_hand
from trionfo.llm import LLMAgent

TRUMP_SEED = 2032
# The saved trump table that measures the lessons was dealt from seed 0 (notebook 10).
assert TRUMP_SEED not in (DEAL_SEED, LEARN_SEED, CANCEL_SEED, 0)


def trump_deal(i: int) -> tuple[list[list[int]], int]:
    """Deal one of the hands of this experiment, always the same for the same id.

    Args:
        i: The hand id.

    Returns:
        The cards of the four players and the seat of the chooser.
    """
    return deal(np.random.default_rng([TRUMP_SEED, i])), i % NUM_PLAYERS


def main() -> None:
    """Ask the missing hands, then print the cost and how often the first choice is the rule's."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, required=True, help="ask hands 0 to HANDS - 1")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "llm_trump" / "choices.jsonl")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def ask_and_save(i: int) -> None:
        hands, chooser = trump_deal(i)
        client = OpenAI(timeout=CALL_TIMEOUT, max_retries=5)
        agent = LLMAgent(None, client, MODEL, EFFORT, np.random.default_rng([TRUMP_SEED, i, 1]))
        choices, error = None, None
        try:
            legal = legal_trump_choices(new_hand(hands, chooser))
            choices = agent.best_two_trumps(tuple(hands[chooser]), legal)
        except Exception as exc:  # one failed question must not stop the others
            error = repr(exc)
        row = {"hand_id": i, "hand": hands[chooser], "choices": choices, "error": error}
        row |= {"fallbacks": agent.fallbacks, "calls": agent.calls}
        with lock, args.out.open("a") as file:
            file.write(json.dumps(row) + "\n")

    start = time.perf_counter()
    asked, _ = read_hands(args.out)
    missing = [i for i in range(args.hands) if i not in asked]
    print(f"{args.hands - len(missing)} hands already asked, {len(missing)} to ask", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(ask_and_save, missing))

    asked, cost = read_hands(args.out)
    rows = [asked[i] for i in range(args.hands) if i in asked]
    fallbacks = sum(row["fallbacks"] for row in rows)
    print(f"{len(rows)} hands, {time.perf_counter() - start:.0f} s, {cost:.4f} USD in the file")
    print(f"random fallbacks {fallbacks}")
    if len(rows) < args.hands:
        parser.error("some questions failed: run the same command again")
    rule = [fixed_trump_choice(tuple(row["hand"])) for row in rows]
    for k, label in enumerate(("first", "second")):
        same = np.mean([tuple(r["choices"][k]) == x for r, x in zip(rows, rule, strict=True)])
        print(f"the {label} choice is the rule's in {same:.0%} of the hands")


if __name__ == "__main__":
    main()
