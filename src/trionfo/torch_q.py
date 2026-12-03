"""Value models in PyTorch, with the same interface as LinearQ."""

import numpy as np
import torch
from torch import nn


class TorchQ:
    """Value model wrapping a PyTorch network that maps an input row to its estimated return.

    Attributes:
        net: Network from rows of shape (n, size) to outputs of shape (n, 1).
        device: Device holding the network's parameters; inputs are moved there.
        optimizer: Optimizer of the network's parameters; update sets its step size.
    """

    def __init__(self, net: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        """Wrap a network and the optimizer of its parameters.

        Args:
            net: Network already on its device, e.g. nn.Linear(PAIR_SIZE, 1).
            optimizer: Optimizer built on net.parameters(), e.g. torch.optim.Adam.
        """
        self.net = net
        self.device = next(net.parameters()).device
        self.optimizer = optimizer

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


class HiddenNet(nn.Module):
    """Network with one hidden ReLU layer, reading only the first input_size columns of a row.

    Attributes:
        input_size: Number of leading columns used; the rest are ignored.
        hidden: Linear map from the used columns to the hidden layer.
        out: Linear map from the hidden layer to the estimated return.
    """

    def __init__(self, input_size: int, width: int) -> None:
        """Build the layers with PyTorch's default random initialization.

        Args:
            input_size: PAIR_SIZE to use the action features, STATE_SIZE + NUM_CARDS to drop
                them.
            width: Number of hidden units.
        """
        super().__init__()
        self.input_size = input_size
        self.hidden = nn.Linear(input_size, width)
        self.out = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the estimated return of each row.

        Args:
            x: Input rows, shape (n, size) with size >= input_size.

        Returns:
            A tensor of shape (n, 1).
        """
        return self.out(torch.relu(self.hidden(x[:, : self.input_size])))
