"""Trained value network in plain numpy, to play without installing PyTorch."""

from pathlib import Path

import numpy as np

WEIGHT_NAMES = ("hidden.weight", "hidden.bias", "out.weight", "out.bias")


class NumpyQ:
    """Forward pass of a trained HiddenNet: Q(x) = out . relu(hidden x + b) + c.

    It only predicts: training stays in TorchQ, so there is no update method.

    Attributes:
        hidden_weight: Weights of the hidden layer, shape (width, input_size).
        hidden_bias: Biases of the hidden layer, shape (width,).
        out_weight: Weights of the output, shape (width,).
        out_bias: Bias of the output, shape (1,).
    """

    def __init__(
        self,
        hidden_weight: np.ndarray,
        hidden_bias: np.ndarray,
        out_weight: np.ndarray,
        out_bias: np.ndarray,
    ) -> None:
        """Store the weights, in the shapes PyTorch saves them.

        Args:
            hidden_weight: Shape (width, input_size).
            hidden_bias: Shape (width,).
            out_weight: Shape (1, width).
            out_bias: Shape (1,).
        """
        self.hidden_weight = hidden_weight
        self.hidden_bias = hidden_bias
        self.out_weight = out_weight[0]
        self.out_bias = out_bias

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the estimated return of each row.

        Args:
            x: Input rows, shape (n, size) with size >= input_size; as in HiddenNet, the columns
                after input_size are ignored.

        Returns:
            An array of shape (n,).
        """
        x = x[:, : self.hidden_weight.shape[1]]
        hidden = np.maximum(0, x @ self.hidden_weight.T + self.hidden_bias)
        return hidden @ self.out_weight + self.out_bias


def load_numpy_q(path: Path) -> NumpyQ:
    """Load a network exported by scripts/export_weights.py.

    Args:
        path: A .npz file with one array for each of WEIGHT_NAMES.

    Returns:
        The network, ready to predict.

    Raises:
        KeyError: If one of the arrays is missing.
    """
    with np.load(path) as weights:
        return NumpyQ(*(weights[name] for name in WEIGHT_NAMES))
