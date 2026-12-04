"""Tests for the self-play loop."""

import numpy as np
import pytest

from trionfo.agents import QAgent
from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, deal
from trionfo.encoding import PAIR_SIZE, TOTAL_THIRDS, TRUMP_CHOICE_SIZE
from trionfo.game import chooser_margin, team_thirds
from trionfo.linear import LinearQ
from trionfo.play import play_hand
from trionfo.selfplay import play_batch, train


def seat_agents(rng, model=None):
    model = LinearQ(PAIR_SIZE) if model is None else model
    return [QAgent(model, 0.1, rng) for _ in range(NUM_PLAYERS)]


@pytest.mark.parametrize("seed", range(3))
def test_play_batch_pairs_each_row_with_the_return_of_its_team(seed):
    n_hands = 3
    rng = np.random.default_rng(seed)
    agents = seat_agents(rng)
    x, g, _, _ = play_batch(agents, n_hands, rng)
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


@pytest.mark.parametrize("seed", range(2))
def test_train_matches_batches_played_with_the_updated_model(seed):
    n_batches, hands_per_batch, lr = 3, 2, 0.02
    model = LinearQ(PAIR_SIZE)
    losses = train(model, n_batches, hands_per_batch, lr, 0.1, np.random.default_rng(seed))
    assert losses.shape == (n_batches,)
    # Same steps written out: each batch is played with the weights left by the previous one.
    rng = np.random.default_rng(seed)
    expected = LinearQ(PAIR_SIZE)
    agents = seat_agents(rng, expected)
    for k in range(n_batches):
        x, g, _, _ = play_batch(agents, hands_per_batch, rng)
        assert losses[k] == pytest.approx(expected.update(x, g, lr))
    np.testing.assert_array_equal(model.w, expected.w)
    assert model.b == expected.b


def test_train_with_zero_step_leaves_the_model_unchanged():
    model = LinearQ(PAIR_SIZE)
    losses = train(model, 2, 2, 0.0, 0.1, np.random.default_rng(0))
    assert not model.w.any() and model.b == 0.0
    # With Q = 0 the loss is mean(G^2) / 2, and G is in [0, 1].
    assert np.all((losses > 0) & (losses <= 0.5))


def trump_agents(rng):
    card_model, trump_model = LinearQ(PAIR_SIZE), LinearQ(TRUMP_CHOICE_SIZE)
    return [
        QAgent(card_model, 0.1, rng, trump_model=trump_model, trump_epsilon=0.5)
        for _ in range(NUM_PLAYERS)
    ]


@pytest.mark.parametrize("seed", range(3))
def test_play_batch_pairs_each_trump_choice_with_the_chooser_margin(seed):
    n_hands = 5
    rng = np.random.default_rng(seed)
    agents = trump_agents(rng)
    _, _, x, g = play_batch(agents, n_hands, rng)
    assert x.shape == (n_hands, TRUMP_CHOICE_SIZE)
    assert x.dtype == g.dtype == np.float32
    assert all(agent.trump_row is None for agent in agents)
    # Replay the same hands from the same seed and check each chooser's row and margin.
    rng = np.random.default_rng(seed)
    agents = trump_agents(rng)
    for i in range(n_hands):
        state = play_hand(deal(rng), i % NUM_PLAYERS, agents)
        np.testing.assert_array_equal(x[i], agents[i % NUM_PLAYERS].trump_row)
        assert g[i] == np.float32(chooser_margin(state) / TOTAL_THIRDS)
        for agent in agents:
            agent.chosen.clear()
            agent.trump_row = None


def test_play_batch_without_trump_model_gives_no_trump_rows():
    rng = np.random.default_rng(0)
    _, _, x, g = play_batch(seat_agents(rng), 2, rng)
    assert x.shape == (0, TRUMP_CHOICE_SIZE)
    assert g.shape == (0,)
