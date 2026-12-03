"""Tests for the PyTorch value models."""

import numpy as np
import pytest
from torch import nn

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS
from trionfo.encoding import PAIR_SIZE
from trionfo.linear import LinearQ
from trionfo.selfplay import play_batch
from trionfo.torch_q import TorchQ


def test_linear_net_takes_the_same_steps_as_linear_q():
    rng = np.random.default_rng(0)
    numpy_q = LinearQ(PAIR_SIZE)
    net = nn.Linear(PAIR_SIZE, 1)
    nn.init.zeros_(net.weight)
    nn.init.zeros_(net.bias)
    torch_q = TorchQ(net)
    agents = [QAgent(numpy_q, 0.1, rng) for _ in range(NUM_PLAYERS)]
    # Different step sizes catch an lr set only once; several steps catch gradients summed
    # over batches.
    for lr in [0.05, 0.02, 0.1, 0.05]:
        x, g = play_batch(agents, 2, rng)
        np.testing.assert_allclose(torch_q.predict(x), numpy_q.predict(x), atol=1e-6)
        assert torch_q.update(x, g, lr) == pytest.approx(numpy_q.update(x, g, lr), rel=1e-5)
        np.testing.assert_allclose(net.weight.detach().numpy()[0], numpy_q.w, atol=1e-6)
        assert net.bias.item() == pytest.approx(numpy_q.b, abs=1e-6)
