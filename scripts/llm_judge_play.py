"""Judge every card of two logged runs of llm_eval.py with the card network, at no cost.

The points of a deal are noisy; the single choices are thousands. For each card the model chose,
the loss is the network's value of the best legal card minus that of the card played. The two
runs are compared deal by deal, then on the situations the first lessons describe. The network is
only the judge, and it is not perfect: a loss is an estimate.

Usage:
    python scripts/llm_judge_play.py --before runs/llm_eval/heuristic_deals_200.json \
        runs/llm_eval/heuristic_ids_60-159.json \
        --after runs/llm_eval/lessons_1_heuristic_deals_200.json
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from llm_eval import CARD_NET, CARD_WIDTH, load

from trionfo.cards import CARD_POINTS, NUM_PLAYERS, SUIT_NAMES, strength, suit
from trionfo.encoding import PAIR_SIZE, encode_pairs
from trionfo.evaluation import mean_confidence_interval
from trionfo.game import THIRDS_PER_POINT, Observation
from trionfo.knowledge import current_winner, known_voids
from trionfo.llm import CARD_BY_NAME, CARD_PATTERN, SEAT_NAMES, observation_text
from trionfo.rules import trick_winner

TO_POINTS = 35 / THIRDS_PER_POINT


def cards_in(text: str) -> list[int]:
    """Return the cards named in a text, in order.

    Args:
        text: Any part of a prompt.

    Returns:
        The cards.
    """
    return [CARD_BY_NAME[match.group(0).lower()] for match in CARD_PATTERN.finditer(text)]


def read_observation(prompt: str) -> tuple[Observation, list[int]]:
    """Rebuild the observation and the legal cards from the text sent to the model.

    Args:
        prompt: The text of ``move_prompt``.

    Returns:
        The observation and the legal cards.

    Raises:
        ValueError: If writing the result again does not give the same text.
    """
    text = prompt.split("\n\nCertain facts:")[0]
    first = re.match(r"Trump: (\w+)\. Chosen by: ([^(]+) \((.*)\)\.", text)
    lines = text.splitlines()
    past = []
    for line in lines:
        if re.match(r"\d+\. ", line):
            leader = SEAT_NAMES.index(re.match(r"\d+\. ([^:]+):", line).group(1))
            past.append((leader, tuple(cards_in(line))))
    trick = [line[2:] for line in lines if line.startswith("- ")]
    hand = next(line for line in lines if line.startswith("Your hand: "))
    legal = next(line for line in lines if line.startswith("Legal cards: "))
    obs = Observation(
        hand=tuple(cards_in(hand)),
        chooser=SEAT_NAMES.index(first.group(2)),
        trump=SUIT_NAMES.index(first.group(1)),
        cricca=first.group(3) == "cricca declared",
        leader=SEAT_NAMES.index(trick[0].split(":")[0]) if trick else 0,
        trick=tuple(cards_in(" ".join(trick))),
        past_tricks=tuple(past),
    )
    if observation_text(obs, cards_in(legal)) != text:
        raise ValueError(f"observation not rebuilt exactly:\n{text}")
    return obs, cards_in(legal)


def follows_lessons(obs: Observation, legal: list[int], card: int) -> dict[str, bool]:
    """Say which lessons apply to a choice, in cases that need no guess, and if it follows them.

    Args:
        obs: What the player saw.
        legal: The legal cards.
        card: The card played.

    Returns:
        For each situation that applies and leaves a real choice, whether the card follows it.
    """
    points = {c: CARD_POINTS[strength(c)] for c in legal}
    result = {}
    if not obs.trick:
        voids = known_voids(obs)
        risky = [
            c
            for c in legal
            if points[c]
            and suit(c) != obs.trump
            and any(suit(c) in voids[seat] and obs.trump not in voids[seat] for seat in (1, 3))
        ]
        if risky and len(risky) < len(legal):
            result["5. no valuable lead into a ruff"] = card not in risky
        return result
    winner, _ = current_winner(obs)
    me = len(obs.trick)
    wins = [c for c in legal if trick_winner([*obs.trick, c], obs.trump) == me]
    last = me == NUM_PLAYERS - 1
    if winner != 2 and not wins and me >= 2 and len(set(points.values())) > 1:
        result["1. fewest points on a lost trick"] = points[card] == min(points.values())
    if last and winner == 2 and len(set(points.values())) > 1:
        result["3. most points on a won trick"] = points[card] == max(points.values())
    if last and winner != 2 and wins and len(wins) < len(legal):
        if sum(CARD_POINTS[strength(c)] for c in obs.trick) >= THIRDS_PER_POINT:
            result["2. takes a trick worth a point or more"] = card in wins
    return result


def main() -> None:
    """Print the loss per choice and how often each lesson is followed, on both sides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    net = load(CARD_NET, PAIR_SIZE, CARD_WIDTH)
    losses, followed, by_prompt = [], [], []
    for paths in (args.before, args.after):
        per_deal, rates, same = defaultdict(list), defaultdict(list), defaultdict(list)
        for path in paths:
            record = json.loads(path.read_text())
            ids = record.get("deal_ids", range(len(record["differences"])))
            played = [i for i, d in zip(ids, record["differences"], strict=True) if d == d]
            for i in played:
                for call in record["calls"].get(str(i), []):
                    if call["kind"] != "card" or call["read"] is None:
                        continue
                    prompt = call["messages"][0]["content"]
                    obs, legal = read_observation(prompt)
                    q = net.predict(encode_pairs(obs, legal)) * TO_POINTS
                    loss = float(q.max() - q[legal.index(call["read"])])
                    per_deal[i].append(loss)
                    same[i, prompt].append(loss)
                    for name, ok in follows_lessons(obs, legal, call["read"]).items():
                        rates[name].append((ok, loss))
        losses.append(per_deal)
        followed.append(rates)
        by_prompt.append(same)

    before, after = losses
    for label, side in (("before", before), ("after", after)):
        x = np.concatenate([np.array(v) for v in side.values()])
        print(
            f"{label:<7} {len(x)} choices, loss {x.mean():.3f} points per choice, "
            f"{np.mean(x > 0.5):.1%} above half a point"
        )
    ids = sorted(before.keys() & after.keys())
    total = np.array([sum(after[i]) - sum(before[i]) for i in ids])
    mean, half_width = mean_confidence_interval(total)
    print(f"after - before, sum of the losses per deal: {mean:+.3f} ± {half_width:.3f} points")
    shared = by_prompt[0].keys() & by_prompt[1].keys()
    x = np.array([np.mean(by_prompt[1][k]) - np.mean(by_prompt[0][k]) for k in shared])
    mean, half_width = mean_confidence_interval(x)
    print(f"same situation on both sides ({len(x)}): {mean:+.4f} ± {half_width:.4f} per choice")
    print("\nlesson followed (cases), loss per case       before                 after")
    for name in sorted(followed[0].keys() | followed[1].keys()):
        cells = []
        for rates in followed:
            ok = np.array([o for o, _ in rates[name]])
            loss = np.mean([value for _, value in rates[name]])
            cells.append(f"{ok.mean():6.1%} ({len(ok):4d}) {loss:.3f}")
        print(f"{name:<42} {cells[0]}  {cells[1]}")


if __name__ == "__main__":
    main()
