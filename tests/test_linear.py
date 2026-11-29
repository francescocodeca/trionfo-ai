"""Tests for the linear value model."""

import numpy as np

from trionfo.linear import LinearQ


def batch_loss(x, g, w, b):
    return 0.5 * np.mean((x @ w + b - g) ** 2)


def test_update_steps_along_the_numerical_gradient():
    rng = np.random.default_rng(0)
    x = rng.random((20, 6))
    g = rng.random(20)
    q = LinearQ(6)
    q.w[:] = rng.normal(size=6)
    q.b = 0.3
    w0, b0 = q.w.astype(np.float64), q.b
    eps = 1e-6
    numerical = [
        (batch_loss(x, g, w0 + eps * e, b0) - batch_loss(x, g, w0 - eps * e, b0)) / (2 * eps)
        for e in np.eye(6)
    ]
    numerical_b = (batch_loss(x, g, w0, b0 + eps) - batch_loss(x, g, w0, b0 - eps)) / (2 * eps)
    loss = q.update(x, g, 1.0)
    # With step size 1 the change of each parameter is minus its gradient.
    np.testing.assert_allclose(w0 - q.w, numerical, atol=1e-5)
    assert abs((b0 - q.b) - numerical_b) < 1e-6
    assert abs(loss - batch_loss(x, g, w0, b0)) < 1e-12


def test_update_recovers_known_linear_weights():
    rng = np.random.default_rng(1)
    x = (rng.random((2000, 30)) < 0.3).astype(np.float32)
    w_true = rng.normal(size=30).astype(np.float32)
    g = x @ w_true + 0.5
    q = LinearQ(30)
    losses = [q.update(x, g, 0.1) for _ in range(3000)]
    assert losses[-1] < 1e-8 < losses[0]
    np.testing.assert_allclose(q.w, w_true, atol=1e-4)
    assert abs(q.b - 0.5) < 1e-4
