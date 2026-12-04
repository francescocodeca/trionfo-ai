"""Tests for the PyTorch value models."""

import numpy as np
import pytest
import torch
from torch import nn

from trionfo.agents import QAgent
from trionfo.cards import NUM_PLAYERS
from trionfo.encoding import PAIR_SIZE
from trionfo.linear import LinearQ
from trionfo.selfplay import play_batch
from trionfo.torch_q import HiddenNet, TorchQ


def test_linear_net_takes_the_same_steps_as_linear_q():
    rng = np.random.default_rng(0)
    numpy_q = LinearQ(PAIR_SIZE)
    net = nn.Linear(PAIR_SIZE, 1)
    nn.init.zeros_(net.weight)
    nn.init.zeros_(net.bias)
    torch_q = TorchQ(net, torch.optim.SGD(net.parameters()))
    agents = [QAgent(numpy_q, 0.1, rng) for _ in range(NUM_PLAYERS)]
    # Different step sizes catch an lr set only once; several steps catch gradients summed
    # over batches.
    for lr in [0.05, 0.02, 0.1, 0.05]:
        x, g, _, _ = play_batch(agents, 2, rng)
        np.testing.assert_allclose(torch_q.predict(x), numpy_q.predict(x), atol=1e-6)
        assert torch_q.update(x, g, lr) == pytest.approx(numpy_q.update(x, g, lr), rel=1e-5)
        np.testing.assert_allclose(net.weight.detach().numpy()[0], numpy_q.w, atol=1e-6)
        assert net.bias.item() == pytest.approx(numpy_q.b, abs=1e-6)


def test_hidden_net_ignores_columns_after_input_size():
    torch.manual_seed(0)
    net = HiddenNet(5, 8)
    x = torch.rand(10, 7)
    changed_after = x.clone()
    changed_after[:, 5:] += 1.0
    changed_inside = x.clone()
    changed_inside[:, 4] += 1.0
    assert net(x).shape == (10, 1)
    assert torch.equal(net(changed_after), net(x))
    assert not torch.equal(net(changed_inside), net(x))


def test_hidden_net_learns_an_and_that_a_linear_model_cannot():
    torch.manual_seed(0)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 8, dtype=np.float32)
    g = x[:, 0] * x[:, 1]
    net = HiddenNet(2, 16)
    hidden_q = TorchQ(net, torch.optim.Adam(net.parameters()))
    linear_q = LinearQ(2)
    for _ in range(300):
        hidden_loss = hidden_q.update(x, g, 0.01)
        linear_loss = linear_q.update(x, g, 0.5)
    # The best linear fit misses every case by 1/4, so its loss cannot go below 1/32.
    assert linear_loss > 0.03
    assert hidden_loss < 1e-3
