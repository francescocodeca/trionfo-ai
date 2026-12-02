"""Tests for the self-play loop."""

import numpy as np
import pytest

from trionfo.agents import QAgent
from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, deal
from trionfo.encoding import PAIR_SIZE, TOTAL_THIRDS
from trionfo.game import team_thirds
from trionfo.linear import LinearQ
from trionfo.play import play_hand
from trionfo.selfplay import play_batch


def seat_agents(rng):
    model = LinearQ(PAIR_SIZE)
    return [QAgent(model, 0.1, rng) for _ in range(NUM_PLAYERS)]


@pytest.mark.parametrize("seed", range(3))
def test_play_batch_pairs_each_row_with_the_return_of_its_team(seed):
    n_hands = 3
    rng = np.random.default_rng(seed)
    agents = seat_agents(rng)
    x, g = play_batch(agents, n_hands, rng)
    assert x.shape == (NUM_CARDS * n_hands, PAIR_SIZE)
    assert x.dtype == g.dtype == np.float32
    assert all(agent.chosen == [] for agent in agents)
    # Replay the same hands from the same seed and check the block of each seat.
    rng = np.random.default_rng(seed)
    agents = seat_agents(rng)
    for i in range(n_hands):
        state = play_hand(deal(rng), i % NUM_PLAYERS, agents)
        thirds = team_thirds(state)
        for seat, agent in enumerate(agents):
            block = slice(i * NUM_CARDS + seat * HAND_SIZE, i * NUM_CARDS + (seat + 1) * HAND_SIZE)
            np.testing.assert_array_equal(x[block], agent.chosen)
            assert np.all(g[block] == np.float32(thirds[seat % 2] / TOTAL_THIRDS))
            agent.chosen.clear()


def test_play_batch_rejects_one_agent_on_several_seats():
    rng = np.random.default_rng(0)
    agent = QAgent(LinearQ(PAIR_SIZE), 0.1, rng)
    with pytest.raises(ValueError, match="its own QAgent"):
        play_batch([agent] * NUM_PLAYERS, 1, rng)
