"""Check the mistakes the model found against the project's card network, at no cost.

The network is only the judge: the model never sees its values. For each line of the first
replies of llm_find_mistakes.py that is true and legal, the better card is compared with the
card played and with the average of the other legal cards. If the model can tell its mistakes,
its cards must beat both.

Usage:
    python scripts/llm_judge_mistakes.py --hands runs/llm_learn/hands_0-19.jsonl \
        --mistakes runs/llm_learn/hands_0-19_mistakes.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np
from llm_eval import CARD_NET, CARD_WIDTH, load
from llm_learn import read_hands, state_from_json

from trionfo.cards import card_name
from trionfo.encoding import PAIR_SIZE, encode_pairs
from trionfo.evaluation import mean_confidence_interval
from trionfo.game import THIRDS_PER_POINT, legal_plays, observation, to_move
from trionfo.llm import TABLE_SEATS, parse_mistakes, states_to_move

# The network predicts the team's thirds divided by 35.
TO_POINTS = 35 / THIRDS_PER_POINT


def main() -> None:
    """Print each true and legal mistake with its value, then the averages."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hands", type=Path, required=True, help=".jsonl file of llm_learn.py")
    parser.add_argument("--mistakes", type=Path, required=True, help="llm_find_mistakes.py file")
    args = parser.parse_args()
    net = load(CARD_NET, PAIR_SIZE, CARD_WIDTH)
    played, _ = read_hands(args.hands)
    first_replies = {}
    for line in args.mistakes.read_text().splitlines():
        row = json.loads(line)
        if row["calls"]:
            first_replies.setdefault(row["hand_id"], row["calls"][0]["reply"])
    over_played, over_others, refused = [], [], 0
    for i, reply in sorted(first_replies.items()):
        state = state_from_json(played[i]["state"])
        turns = {(len(s.past_tricks) + 1, to_move(s)): s for s in states_to_move(state)}
        for line in filter(str.strip, reply.splitlines()):
            try:
                mistakes = parse_mistakes(line, state)
            except ValueError as error:
                refused += 1
                print(f"hand {i}: refused, {error}")
                continue
            for m in mistakes:
                turn = turns[m.trick, m.seat]
                legal = legal_plays(turn)
                q = net.predict(encode_pairs(observation(turn, m.seat), legal)) * TO_POINTS
                better, chosen = q[legal.index(m.better)], q[legal.index(m.played)]
                over_played.append(better - chosen)
                over_others.append(better - np.delete(q, legal.index(m.played)).mean())
                print(
                    f"hand {i}, trick {m.trick}, {TABLE_SEATS[m.seat]}: {card_name(m.played)} -> "
                    f"{card_name(m.better)} {over_played[-1]:+.2f}. {m.reason}"
                )
    print(f"\n{len(first_replies)} hands, {len(over_played)} true and legal, {refused} refused")
    for label, x in (("card played", over_played), ("average other card", over_others)):
        mean, half_width = mean_confidence_interval(np.array(x))
        print(f"better card - {label}: {mean:+.3f} ± {half_width:.3f} points")


if __name__ == "__main__":
    main()
