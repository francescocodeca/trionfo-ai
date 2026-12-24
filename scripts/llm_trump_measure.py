"""Value of the trump choices made with the lessons, read from the saved redeal table.

The model chooses trump on the hands of the table of notebook 10, once with each list of lessons.
No card is played: every legal trump of those hands was already played by the card network over
100 deals of the other cards. The value of the lessons is the mean over the lists, hand by hand,
so it judges the way they were written and not a lucky list. It is compared with the fixed rule
and with the model's own choices without lessons, saved by llm_choice_eval.py. Each choice is
saved as soon as it arrives; the same command asks only the missing ones. Needs the ``llm`` extra
and OPENAI_API_KEY.

Usage:
    python scripts/llm_trump_measure.py --hands 20
    python scripts/llm_trump_measure.py --hands 1000
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from llm_choice_eval import RUNS, TRUMP_TABLE, TRUMP_TO_POINTS, show, trump_hands
from llm_eval import CALL_TIMEOUT, EFFORT, MODEL, call_cost
from llm_trump_choices import TRUMP_SEED
from llm_trump_lessons import read_lessons
from openai import OpenAI

from trionfo.agents import fixed_trump_choice
from trionfo.cards import suit
from trionfo.encoding import encode_trump_choice
from trionfo.llm import LLMAgent

NUM_LISTS = 5
# Fixed before the data: below this gap from the rule, in points, trump is closed.
MAX_GAP = 0.05


def table_values(hands: list[tuple[tuple[int, ...], list[tuple[int, bool]]]]) -> list[np.ndarray]:
    """Read the mean margin of every legal choice of the first hands of the table.

    Args:
        hands: The hands from ``trump_hands``, from the first of the table.

    Returns:
        For each hand, the mean margin in points of each legal choice, in the same order.
    """
    table = np.load(RUNS / TRUMP_TABLE)
    rows = np.split(np.arange(len(table["hand"])), np.flatnonzero(np.diff(table["hand"])) + 1)
    values = []
    for (hand, legal), idx in zip(hands, rows, strict=False):
        x = np.stack([encode_trump_choice(hand, t, c) for t, c in legal])
        assert np.array_equal(x, table["x"][idx])  # the hands dealt again are those of the table
        values.append(table["g"][idx].mean(axis=1) * TRUMP_TO_POINTS)
    return values


def main() -> None:
    """Ask the missing choices, then print the gap from the rule and the effect of the lessons."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, required=True, help="hands of the table, up to 1000")
    parser.add_argument("--workers", type=int, default=40, help="parallel threads")
    parser.add_argument("--dir", type=Path, default=RUNS / "llm_trump")
    args = parser.parse_args()
    lessons, _ = read_lessons(args.dir / "lessons_control.jsonl")
    if any(number not in lessons for number in range(NUM_LISTS)):
        parser.error("some lists are missing: run llm_trump_lessons.py first")
    before = json.loads((RUNS / "llm_choice" / "hands_1000.json").read_text())["trump"]
    assert len(before["picks"]["llm"]) == 1000  # none failed, so position k is hand k
    hands = trump_hands(args.hands)
    values = table_values(hands)
    path = args.dir / "decisions_control.jsonl"
    client = OpenAI(timeout=CALL_TIMEOUT, max_retries=5)
    lock = threading.Lock()

    def read() -> list[dict[str, Any]]:
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def choose_and_save(key: tuple[int, int]) -> None:
        i, number = key
        hand, legal = hands[i]
        rng = np.random.default_rng([TRUMP_SEED, i, 2, number])
        agent = LLMAgent(None, client, MODEL, EFFORT, rng, trump_lessons=lessons[number])
        choice, error = None, None
        try:
            choice = agent.choose_trump(hand, legal)
        except Exception as exc:  # one failed question must not stop the others
            error = repr(exc)
        row = {"hand_id": i, "list": number, "choice": choice, "error": error}
        row |= {"fallbacks": agent.fallbacks, "calls": agent.calls}
        with lock, path.open("a") as file:
            file.write(json.dumps(row) + "\n")

    start = time.perf_counter()
    wanted = [(i, number) for i in range(args.hands) for number in range(NUM_LISTS)]
    done = {(r["hand_id"], r["list"]) for r in read() if r["error"] is None}
    missing = [key for key in wanted if key not in done]
    print(f"{len(wanted) - len(missing)} choices saved, {len(missing)} to ask", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k, _ in enumerate(pool.map(choose_and_save, missing), start=1):
            if k % 500 == 0:
                print(f"  {k}/{len(missing)}, {time.perf_counter() - start:.0f} s", flush=True)

    rows = read()
    cost = sum(call_cost(call) for r in rows for call in r["calls"])
    choices = {(r["hand_id"], r["list"]): tuple(r["choice"]) for r in rows if r["error"] is None}
    print(f"{time.perf_counter() - start:.0f} s, {cost:.4f} USD in the file")
    print(f"random fallbacks {sum(r['fallbacks'] for r in rows)}")
    if failed := [key for key in wanted if key not in choices]:
        parser.error(f"{len(failed)} choices failed: run the same command again")

    picks = np.array(
        [
            [legal.index(choices[i, j]) for j in range(NUM_LISTS)]
            for i, (_, legal) in enumerate(hands)
        ]
    )
    rule = np.array([legal.index(fixed_trump_choice(hand)) for hand, legal in hands])
    old = np.array(before["picks"]["llm"][: args.hands])
    with_lessons = np.array([v[p] for v, p in zip(values, picks, strict=True)])
    by_rule = np.array([v[k] for v, k in zip(values, rule, strict=True)])
    without = np.array([v[k] for v, k in zip(values, old, strict=True)])

    def shorter(k: int, i: int) -> bool:
        hand, legal = hands[i]
        length = [sum(suit(c) == legal[pick][0] for c in hand) for pick in (k, rule[i])]
        return length[0] < length[1]

    print(f"\n{args.hands} hands, points per hand (mean over {NUM_LISTS} lists)")
    gap = by_rule - with_lessons.mean(axis=1)
    show("rule - no lessons", by_rule - without)
    show("rule - lessons (the gap)", gap)
    show("lessons - no lessons", with_lessons.mean(axis=1) - without)
    for j in range(NUM_LISTS):
        show(f"rule - lessons, list {j}", by_rule - with_lessons[:, j])
    new_shorter = np.mean([shorter(k, i) for i, ks in enumerate(picks) for k in ks])
    old_shorter = np.mean([shorter(k, i) for i, k in enumerate(old)])
    print(f"not the rule's choice: {np.mean(old != rule):.1%} before, ", end="")
    print(f"{np.mean(picks != rule[:, None]):.1%} with the lessons")
    print(f"shorter suit than the rule's: {old_shorter:.1%} before, {new_shorter:.1%} with them")
    print(f"gap below {MAX_GAP}: {'yes' if gap.mean() < MAX_GAP else 'no'}")


if __name__ == "__main__":
    main()
