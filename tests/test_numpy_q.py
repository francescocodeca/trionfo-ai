"""Tests for the numpy version of the trained network."""

import numpy as np
import pytest
import torch

from trionfo.agents import RandomAgent
from trionfo.cards import NUM_CARDS, NUM_PLAYERS, deal
from trionfo.encoding import PAIR_SIZE, STATE_SIZE, encode_pairs
from trionfo.game import (
    choose_trump,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)
from trionfo.numpy_q import NumpyQ, load_numpy_q
from trionfo.torch_q import HiddenNet, TorchQ


# The second size drops the action features, so the last columns must be ignored.
@pytest.mark.parametrize("input_size", [PAIR_SIZE, STATE_SIZE + NUM_CARDS])
def test_numpy_q_matches_pytorch_on_real_decisions(input_size):
    torch.manual_seed(0)
    net = HiddenNet(input_size, 64)
    torch_q = TorchQ(net, torch.optim.Adam(net.parameters()))
    numpy_q = NumpyQ(*(p.detach().numpy() for p in net.state_dict().values()))
    rng = np.random.default_rng(0)
    agent = RandomAgent(rng)
    for chooser in range(NUM_PLAYERS):
        state = new_hand(deal(rng), chooser)
        trump = agent.choose_trump(state.hands[chooser], legal_trump_choices(state))
        state = choose_trump(state, *trump)
        for _ in range(NUM_CARDS):
            legal = legal_plays(state)
            x = encode_pairs(observation(state, to_move(state)), legal)
            q = numpy_q.predict(x)
            assert q.shape == (len(legal),)
            np.testing.assert_allclose(q, torch_q.predict(x), atol=1e-5)
            state = play(state, legal[rng.integers(len(legal))])


def test_saved_weights_give_the_same_values_after_loading(tmp_path):
    torch.manual_seed(0)
    net = HiddenNet(5, 8)
    weights = {name: p.numpy() for name, p in net.state_dict().items()}
    np.savez(tmp_path / "net.npz", **weights)
    loaded = load_numpy_q(tmp_path / "net.npz")
    x = np.random.default_rng(0).random((10, 5), dtype=np.float32)
    np.testing.assert_array_equal(loaded.predict(x), NumpyQ(*weights.values()).predict(x))
