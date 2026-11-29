"""Linear value model trained with hand-written gradient steps, as a baseline for PyTorch."""

import numpy as np


class LinearQ:
    """Linear estimate of the return of a state-action pair: Q(x) = w . x + b.

    Attributes:
        w: Weights, one per input column, float32.
        b: Bias.
    """

    def __init__(self, size: int) -> None:
        """Start from zero weights and zero bias.

        Args:
            size: Number of input columns, PAIR_SIZE for encode_pairs rows.
        """
        self.w = np.zeros(size, dtype=np.float32)
        self.b = 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the estimated return of each row.

        Args:
            x: Input rows, shape (n, size).

        Returns:
            An array of shape (n,).
        """
        return x @ self.w + self.b

    def update(self, x: np.ndarray, g: np.ndarray, lr: float) -> float:
        """Take one gradient step on the mean squared error over a batch.

        The loss is mean((Q - G)^2) / 2, whose gradient is X^T (Q - G) / n for w and the mean of
        Q - G for b.

        Args:
            x: Input rows, shape (n, size).
            g: Observed returns, shape (n,).
            lr: Step size.

        Returns:
            The loss on the batch before the step.
        """
        error = self.predict(x) - g
        self.w -= lr * (x.T @ error) / len(g)
        self.b -= lr * float(error.mean())
        return 0.5 * float(np.mean(error**2))
