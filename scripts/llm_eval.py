"""Duplicate evaluation of a language model playing the cards against the project's agent.

Both teams cancel with the trump head, and the model's team also chooses trump with it, so the
teams differ only in the card play. Against the heuristic opponent, that team chooses trump with
the fixed rule, which the head matches in nearly every hand (+0.004 ± 0.014 points, session 26).
With ``--alone`` the model also cancels and chooses trump by itself; the opponent is the same.
The deals are played on parallel threads, each with new agents and its own OpenAI client. Each
deal is saved as soon as it finishes, with the log of its model calls, as one line of a .jsonl
file; the whole run is saved at the end as one .json file. Needs the ``llm`` extra and
OPENAI_API_KEY.

Usage:
    python scripts/llm_eval.py --deals 4
    python scripts/llm_eval.py --ids 175 176 177
    python scripts/llm_eval.py --deals 200 --opponent heuristic
    python scripts/llm_eval.py --deals 200 --opponent heuristic --lessons lessons_1.json
    python scripts/llm_eval.py --deals 150 --opponent heuristic --lessons lessons_1.json \
        --alone --cancel-lessons cancel_lessons_0.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from openai import OpenAI

from trionfo.agents import Agent, CancelModelAgent, HeuristicAgent, QAgent
from trionfo.encoding import PAIR_SIZE, TRUMP_CHOICE_SIZE
from trionfo.evaluation import Teams, mean_confidence_interval, parallel_duplicate_differences
from trionfo.llm import LLMAgent
from trionfo.torch_q import HiddenNet, TorchQ

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
DEVICE = torch.device("cpu")
CARD_NET, CARD_WIDTH = "long_with_chi_200000", 512
HEAD, HEAD_WIDTH = "cancel_head", 16
MODEL, EFFORT = "gpt-6-luna", "low"
# Seconds before a call is dropped and retried; the client's default is 600, a real call
# takes about 10 at most.
CALL_TIMEOUT = 60
# USD per token: input, cached input, output (reasoning included), checked on 17/12/2026.
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6
DEAL_SEED = 2029
AGENT_SEED = 1


def load(name: str, size: int, width: int) -> TorchQ:
    """Load a trained network from the checkpoints folder.

    Args:
        name: Checkpoint file name without the .pt extension.
        size: Input size of the network.
        width: Number of hidden neurons.

    Returns:
        The network wrapped as a value model, for predictions only.
    """
    net = HiddenNet(size, width).to(DEVICE)
    net.load_state_dict(torch.load(CHECKPOINTS / f"{name}.pt", map_location=DEVICE)["net"])
    return TorchQ(net, torch.optim.Adam(net.parameters()))


def call_cost(call: dict) -> float:
    """Return the price in USD of one logged model call.

    Args:
        call: One record of ``LLMAgent.calls``.

    Returns:
        The cost of its input and output tokens.
    """
    fresh = call["input_tokens"] - call["cached_tokens"]
    return (
        fresh * PRICE_IN + call["cached_tokens"] * PRICE_CACHED + call["output_tokens"] * PRICE_OUT
    )


def main() -> None:
    """Play the deals, print a summary and save the differences and the call logs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--deals", type=int, help="play deals 0 to DEALS - 1")
    which.add_argument(
        "--ids", type=int, nargs="+", help="play only these deals, such as failed ones"
    )
    parser.add_argument("--opponent", choices=["agent", "heuristic"], default="agent")
    parser.add_argument("--lessons", type=Path, help=".json file with the lessons to play with")
    parser.add_argument("--alone", action="store_true", help="the model cancels and chooses trump")
    parser.add_argument("--cancel-lessons", type=Path, help=".json file, only with --alone")
    parser.add_argument("--workers", type=int, default=16, help="parallel threads")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "llm_eval")
    args = parser.parse_args()
    if args.cancel_lessons and not args.alone:
        parser.error("--cancel-lessons needs --alone: otherwise the head decides")
    deal_ids = list(range(args.deals)) if args.ids is None else args.ids
    name = f"deals_{args.deals}" if args.ids is None else f"ids_{deal_ids[0]}-{deal_ids[-1]}"
    if args.opponent == "heuristic":
        name = f"heuristic_{name}"
    lessons = json.loads(args.lessons.read_text())["lessons"] if args.lessons else []
    if args.lessons:
        name = f"{args.lessons.stem}_{name}"
    cancel_lessons: list[str] = []
    if args.cancel_lessons:
        cancel_lessons = json.loads(args.cancel_lessons.read_text())["lessons"]
    if args.alone:
        name = f"alone_{name}"
    args.out.mkdir(parents=True, exist_ok=True)
    path, deals_path = args.out / f"{name}.json", args.out / f"{name}.jsonl"
    for old in (path, deals_path):
        if old.exists():
            parser.error(f"{old} already exists: move it or choose another --out")

    card, head = load(CARD_NET, PAIR_SIZE, CARD_WIDTH), load(HEAD, TRUMP_CHOICE_SIZE, HEAD_WIDTH)
    llm_agents: dict[int, LLMAgent] = {}

    def project_agent(i: int) -> CancelModelAgent:
        rng = np.random.default_rng([AGENT_SEED, i])
        agent = QAgent(card, 0.0, rng, trump_model=head, trump_epsilon=0.0, keep_rows=False)
        return CancelModelAgent(agent, head)

    def make_teams(i: int) -> Teams:
        llm = LLMAgent(
            None if args.alone else project_agent(i),
            OpenAI(timeout=CALL_TIMEOUT, max_retries=5),
            MODEL,
            EFFORT,
            np.random.default_rng(i),
            lessons=lessons,
            cancel_lessons=cancel_lessons,
        )
        llm_agents[i] = llm
        opponent: Agent = (
            project_agent(i)
            if args.opponent == "agent"
            else CancelModelAgent(HeuristicAgent(), head)
        )
        return (llm, llm), (opponent, opponent)

    def save_deal(i: int, diff: float, error: str | None) -> None:
        llm = llm_agents.get(i)  # missing if the agents could not be built
        line = {
            "deal_id": i,
            "difference": diff if error is None else None,
            "error": error,
            "fallbacks": llm.fallbacks if llm else 0,
            "calls": llm.calls if llm else [],
        }
        with deals_path.open("a") as file:
            file.write(json.dumps(line) + "\n")

    start = time.perf_counter()
    diffs, errors = parallel_duplicate_differences(
        make_teams,
        deal_ids,
        DEAL_SEED,
        args.workers,
        progress=max(1, len(deal_ids) // 20),
        on_done=save_deal,
    )
    seconds = time.perf_counter() - start

    calls = [call for agent in llm_agents.values() for call in agent.calls]
    cost = sum(call_cost(call) for call in calls)
    played = diffs[~np.isnan(diffs)]
    print(f"{len(played)} deals played, {len(errors)} failed, {seconds:.0f} s")
    if len(played) >= 2:
        mean, half_width = mean_confidence_interval(played)
        print(f"LLM - {args.opponent}: {mean:+.2f} ± {half_width:.2f} points per deal")
    print(
        f"{len(calls)} calls, {cost:.4f} USD; per deal {len(calls) / len(deal_ids):.1f} calls, "
        f"{cost / len(deal_ids):.5f} USD; random fallbacks "
        f"{sum(agent.fallbacks for agent in llm_agents.values())}"
    )
    print(f"median call {np.median([call['seconds'] for call in calls]):.1f} s")

    record = {
        "model": MODEL,
        "effort": EFFORT,
        "card_net": CARD_NET,
        "head": HEAD,
        "opponent": args.opponent,
        "lessons": lessons,
        "alone": args.alone,
        "cancel_lessons": cancel_lessons,
        "deal_seed": DEAL_SEED,
        "deal_ids": deal_ids,
        "workers": args.workers,
        "seconds": seconds,
        "cost_usd": cost,
        "differences": diffs.tolist(),  # aligned with deal_ids
        "errors": {str(i): message for i, message in errors.items()},
        "fallbacks": {str(i): agent.fallbacks for i, agent in llm_agents.items()},
        "calls": {str(i): agent.calls for i, agent in llm_agents.items()},
    }
    path.write_text(json.dumps(record, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
