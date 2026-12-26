"""Play Trionfo in the browser, with the trained agent at the seats without a person.

It needs the weights written by export_weights.py. With --host 0.0.0.0 the devices on the same
network can connect too.

Usage:
    python scripts/play_server.py
"""

import argparse
from pathlib import Path

import numpy as np
import uvicorn

from trionfo.agents import Agent, CancelModelAgent, QAgent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.game import first_chooser
from trionfo.numpy_q import load_numpy_q
from trionfo.server import Lobby, create_app
from trionfo.table import Table

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
# Longest message accepted, in bytes: an action takes less than 100.
MAX_MESSAGE = 1024


def trained_agent() -> Agent:
    """Load the final agent of the README: card network, and head for trump and cancelling.

    Returns:
        The agent, which never explores and keeps no data for training.
    """
    head = load_numpy_q(CHECKPOINTS / "cancel_head.npz")
    cards = load_numpy_q(CHECKPOINTS / "long_with_chi_200000.npz")
    rng = np.random.default_rng()
    player = QAgent(cards, epsilon=0.0, rng=rng, keep_rows=False, trump_model=head)
    return CancelModelAgent(player, head)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    agent = trained_agent()
    rng = np.random.default_rng()

    def make_table(people: set[int]) -> Table:
        """Deal the first hand; the holder of the 4 of denari chooses trump."""
        hands = deal(rng)
        seats = [None if seat in people else agent for seat in range(NUM_PLAYERS)]
        return Table(hands, first_chooser(hands), seats, rng)

    address = "ADDRESS-OF-THIS-COMPUTER" if args.host == "0.0.0.0" else args.host
    print(f"Open http://{address}:{args.port}", flush=True)
    uvicorn.run(
        create_app(Lobby(make_table)),
        host=args.host,
        port=args.port,
        ws_max_size=MAX_MESSAGE,
        log_level="warning",
    )
