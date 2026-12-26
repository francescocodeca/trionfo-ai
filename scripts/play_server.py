"""Play one hand of Trionfo in the browser with the trained agent at the empty seats.

It needs the weights written by export_weights.py. Each person opens the address printed for its
seat; with --host 0.0.0.0 the devices on the same network can connect too.

Usage:
    python scripts/play_server.py --people 0 2
"""

import argparse
from pathlib import Path

import numpy as np
import uvicorn

from trionfo.agents import Agent, CancelModelAgent, QAgent
from trionfo.cards import NUM_PLAYERS, deal
from trionfo.game import first_chooser
from trionfo.numpy_q import load_numpy_q
from trionfo.server import Room, create_app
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
    parser.add_argument("--people", type=int, nargs="+", default=[0], choices=range(NUM_PLAYERS))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    agent = trained_agent()
    hands = deal(np.random.default_rng())
    seats = [None if seat in args.people else agent for seat in range(NUM_PLAYERS)]
    app = create_app(Room(Table(hands, first_chooser(hands), seats)))
    address = "ADDRESS-OF-THIS-COMPUTER" if args.host == "0.0.0.0" else args.host
    for seat in sorted(set(args.people)):
        print(f"Seat {seat}: http://{address}:{args.port}/?seat={seat}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, ws_max_size=MAX_MESSAGE, log_level="warning")
