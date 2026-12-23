"""Experience on cancelling: a language model plays every hand it could have cancelled.

A cancelled hand never shows how it would have gone, so here no hand is cancelled. For each deal
whose chooser may cancel, the model is first asked whether it would, seeing only the chooser's
ten cards; the answer is saved and the hand is played anyway, with the model in all four seats
and trump chosen by the trump head. The result is the chooser's margin, to be compared with the 0
of a cancelled hand. Each hand is saved as soon as it finishes, as one line of a .jsonl file; the
same command with a larger --hands plays only the missing ones. The deals come from a seed never
used to measure the model. Needs the ``llm`` extra and OPENAI_API_KEY.

Usage:
    python scripts/llm_cancel_learn.py --hands 3 --lessons runs/llm_learn/lessons_rules_only.json
    python scripts/llm_cancel_learn.py --hands 100 --lessons runs/llm_learn/lessons_rules_only.json
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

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
    load,
)
from llm_learn import LEARN_SEED, read_hands
from openai import OpenAI

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS
from trionfo.encoding import PAIR_SIZE, TRUMP_CHOICE_SIZE
from trionfo.evaluation import mean_confidence_interval
from trionfo.game import THIRDS_PER_POINT, cancellable_deal, chooser_margin
from trionfo.llm import LLMAgent
from trionfo.play import play_hand

CANCEL_SEED = 2031
# The saved cancel table that measures the model was dealt from seed 2 (notebook 13).
assert CANCEL_SEED not in (DEAL_SEED, LEARN_SEED, 2)


def show(label: str, margins: list[float]) -> None:
    """Print the mean margin of a group of hands, with its 95% interval from two hands on.

    Args:
        label: What the hands have in common.
        margins: The chooser's margin in each hand, in points.
    """
    text = f"{label:<31} {len(margins):4d} hands"
    if len(margins) >= 2:
        mean, half_width = mean_confidence_interval(np.array(margins))
        text += f"  {mean:+.2f} ± {half_width:.2f} points"
    print(text)


def main() -> None:
    """Play the missing hands, then print the mean margin by the model's answer."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=int, required=True, help="play hands 0 to HANDS - 1")
    parser.add_argument("--lessons", type=Path, required=True, help="lessons to play the cards")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "llm_cancel" / "hands.jsonl")
    args = parser.parse_args()
    lessons = json.loads(args.lessons.read_text())["lessons"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    played, _ = read_hands(args.out)
    if any(row["lessons"] != lessons for row in played.values()):
        parser.error(f"{args.out} was played with other lessons")

    card, head = load(CARD_NET, PAIR_SIZE, CARD_WIDTH), load(HEAD, TRUMP_CHOICE_SIZE, HEAD_WIDTH)
    lock = threading.Lock()

    def play_and_save(i: int) -> str | None:
        rng = np.random.default_rng([CANCEL_SEED, i, 1])
        client = OpenAI(timeout=CALL_TIMEOUT, max_retries=5)
        # Asked before the hand is played; its answer changes nothing in the play.
        asked = LLMAgent(None, client, MODEL, EFFORT, rng)
        # Chooses trump for the player below and never cancels.
        chooser_agent = QAgent(card, 0.0, rng, trump_model=head, trump_epsilon=0.0, keep_rows=False)
        player = LLMAgent(chooser_agent, client, MODEL, EFFORT, rng, lessons=lessons)
        chooser = i % NUM_PLAYERS
        would_cancel, state, margin, error = None, None, None, None
        try:
            hands = cancellable_deal(np.random.default_rng([CANCEL_SEED, i]), chooser)
            would_cancel = bool(asked.cancel_hand(tuple(hands[chooser])))
            final = play_hand(hands, chooser, [player] * NUM_PLAYERS)
            state, margin = asdict(final), chooser_margin(final) / THIRDS_PER_POINT
        except Exception as exc:  # one failed hand must not stop the others
            error = repr(exc)
        row = {
            "hand_id": i,
            "lessons": lessons,
            "would_cancel": would_cancel,
            "margin": margin,
            "state": state,
            "error": error,
            "fallbacks": asked.fallbacks + player.fallbacks,
            "calls": asked.calls + player.calls,
        }
        # Saved by the thread that played it, so a hand in progress at Ctrl-C is saved too.
        with lock, args.out.open("a") as file:
            file.write(json.dumps(row) + "\n")
        return error

    start = time.perf_counter()
    missing = [i for i in range(args.hands) if i not in played]
    print(f"{args.hands - len(missing)} hands already played, {len(missing)} to play", flush=True)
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

    played, cost = read_hands(args.out)
    rows = [played[i] for i in range(args.hands) if i in played]
    fallbacks = sum(row["fallbacks"] for row in rows)
    print(f"{len(rows)} hands, {cost:.4f} USD in the whole file, random fallbacks {fallbacks}")
    if len(rows) < args.hands:
        print("some hands failed: run the same command again")
    show("all, always played", [row["margin"] for row in rows])
    show("the model would have cancelled", [r["margin"] for r in rows if r["would_cancel"]])
    show("the model would have played", [r["margin"] for r in rows if not r["would_cancel"]])


if __name__ == "__main__":
    main()
