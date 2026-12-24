"""Measure the lessons on cancelling on the hands the model played, corrected for luck.

For each hand, a set of lessons gains the change it makes to the decision (play 1, cancel 0,
averaged over its lists) times the points of the hand. The points are corrected for the luck of
the deal: the card network plays the same deal and, on average, other deals with the same cards
for the chooser; part of the difference is removed. The correction has mean zero whatever the
chooser holds, so it favors no decision. Its coefficient was fixed before the lessons were
written. No call to the model: the decisions come from llm_cancel_lessons.py.

Usage:
    python scripts/llm_cancel_measure.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from llm_cancel_learn import CANCEL_SEED
from llm_cancel_lessons import played_hand
from llm_eval import CARD_NET, CARD_WIDTH, HEAD, HEAD_WIDTH, ROOT, load
from llm_learn import read_hands

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS, deal_around
from trionfo.encoding import PAIR_SIZE, TRUMP_CHOICE_SIZE
from trionfo.evaluation import mean_confidence_interval
from trionfo.game import THIRDS_PER_POINT, cancellable_deal, chooser_margin
from trionfo.play import play_hand

DIR = ROOT / "runs" / "llm_cancel"
REDEAL_SEED, REDEALS = 7, 30
LUCK_COEFFICIENT = 0.52
WORKERS = 4


def deal_luck(ids: list[int]) -> dict[int, float]:
    """Return how much better than usual each deal went for the chooser, played by the network.

    Args:
        ids: Hand ids of llm_cancel_learn.py.

    Returns:
        By hand id, the chooser's margin on the deal minus the mean margin over REDEALS deals
        with the same ten cards for the chooser, in points.
    """
    torch.set_num_threads(1)
    card, head = load(CARD_NET, PAIR_SIZE, CARD_WIDTH), load(HEAD, TRUMP_CHOICE_SIZE, HEAD_WIDTH)
    rng = np.random.default_rng(0)  # not used: the network always plays its best card
    net = QAgent(card, 0.0, rng, trump_model=head, trump_epsilon=0.0, keep_rows=False)
    luck = {}
    for i in ids:
        chooser = i % NUM_PLAYERS
        hands = cancellable_deal(np.random.default_rng([CANCEL_SEED, i]), chooser)
        redeal_rng = np.random.default_rng([REDEAL_SEED, i])
        redeals = [deal_around(hands[chooser], chooser, redeal_rng) for _ in range(REDEALS)]
        real, *others = [
            chooser_margin(play_hand(deal, chooser, [net] * NUM_PLAYERS)) / THIRDS_PER_POINT
            for deal in [hands, *redeals]
        ]
        luck[i] = real - float(np.mean(others))
    return luck


def play_shares(path: Path, ids: list[int]) -> np.ndarray:
    """Read the decisions taken with one set of lessons.

    Args:
        path: The decisions file of llm_cancel_lessons.py.
        ids: Hand ids, in the order of the result.

    Returns:
        Array of shape (lists, hands), 1 where the hand is played and 0 where it is cancelled.

    Raises:
        KeyError: If a decision is missing.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cancel = {(r["list"], r["hand_id"]): r["cancel"] for r in rows if r["error"] is None}
    lists = sorted({number for number, _ in cancel})
    return np.array([[1.0 - cancel[number, i] for i in ids] for number in lists])


def main() -> None:
    """Compare the decisions with the lessons, with the control and without lessons."""
    rows, _ = read_hands(DIR / "hands.jsonl")
    ids = sorted(rows)
    luck_path = DIR / "deal_luck.json"
    if not luck_path.exists():
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(deal_luck, [ids[k::WORKERS] for k in range(WORKERS)]))
        luck_path.write_text(json.dumps({i: x for part in parts for i, x in part.items()}))
    luck = json.loads(luck_path.read_text())
    hands = [played_hand(rows[i]) for i in ids]
    raw = np.array([h.margin / THIRDS_PER_POINT for h in hands])
    points = raw - LUCK_COEFFICIENT * np.array([luck[str(i)] for i in ids])
    print(f"{len(ids)} hands, sd {raw.std(ddof=1):.2f} raw, {points.std(ddof=1):.2f} corrected")

    none = np.array([1.0 - h.would_cancel for h in hands])
    shares = {
        name: play_shares(DIR / f"decisions_{name}.jsonl", ids) for name in ("hands", "rules")
    }
    from_hands, from_rules = shares["hands"].mean(axis=0), shares["rules"].mean(axis=0)

    def show(label: str, change: np.ndarray) -> None:
        mean, half = mean_confidence_interval(change * points)
        raw_mean, raw_half = mean_confidence_interval(change * raw)
        print(f"{label:<28} {mean:+.3f} ± {half:.3f}   raw {raw_mean:+.3f} ± {raw_half:.3f}")

    show("no lessons - always cancel", none)
    show("lessons from hands - none", from_hands - none)
    show("lessons from rules - none", from_rules - none)
    show("from hands - from rules", from_hands - from_rules)
    for name, table in shares.items():
        for number, played in enumerate(table):
            show(f"  {name}, list {number} - none", played - none)


if __name__ == "__main__":
    main()
