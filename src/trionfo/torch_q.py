"""Value models in PyTorch, with the same interface as LinearQ."""

import numpy as np
import torch
from torch import nn


class TorchQ:
    """Value model wrapping a PyTorch network that maps an input row to its estimated return.

    Attributes:
        net: Network from rows of shape (n, size) to outputs of shape (n, 1).
        device: Device holding the network's parameters; inputs are moved there.
        optimizer: Plain gradient descent on the network's parameters.
    """

    def __init__(self, net: nn.Module) -> None:
        """Wrap a network and set up gradient descent on its parameters.

        Args:
            net: Network already on its device, e.g. nn.Linear(PAIR_SIZE, 1).
        """
        self.net = net
        self.device = next(net.parameters()).device
        self.optimizer = torch.optim.SGD(net.parameters())

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the estimated return of each row, without tracking gradients.

        Args:
            x: Input rows, shape (n, size), float32.

        Returns:
            An array of shape (n,).
        """
        with torch.no_grad():
            q = self.net(torch.from_numpy(x).to(self.device))
        return q.squeeze(1).cpu().numpy()

    def update(self, x: np.ndarray, g: np.ndarray, lr: float) -> float:
        """Take one gradient step on the mean squared error over a batch.

        The loss is mean((Q - G)^2) / 2, as in LinearQ; autograd computes its gradient.

        Args:
            x: Input rows, shape (n, size), float32.
            g: Observed returns, shape (n,), float32.
            lr: Step size.

        Returns:
            The loss on the batch before the step.
        """
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        q = self.net(torch.from_numpy(x).to(self.device)).squeeze(1)
        loss = 0.5 * torch.mean((q - torch.from_numpy(g).to(self.device)) ** 2)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
