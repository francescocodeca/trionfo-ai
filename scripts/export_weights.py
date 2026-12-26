"""Export the two networks of the final agent from PyTorch checkpoints to numpy files.

Only the weights are kept, without the state of the optimizer. The files are read by load_numpy_q,
which does not need PyTorch.

Usage:
    python scripts/export_weights.py
"""

from pathlib import Path

import numpy as np
import torch

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
# Card network and head for trump and cancelling, as in the README.
NETWORKS = ("long_with_chi_200000", "cancel_head")


def export_weights(source: Path, target: Path) -> None:
    """Write the weights of a checkpoint to a .npz file, one array per parameter.

    Args:
        source: Checkpoint whose "net" entry is the state_dict of a HiddenNet.
        target: File to write.
    """
    net = torch.load(source, map_location="cpu", weights_only=True)["net"]
    np.savez(target, **{name: p.numpy() for name, p in net.items()})


if __name__ == "__main__":
    for name in NETWORKS:
        target = CHECKPOINTS / f"{name}.npz"
        export_weights(CHECKPOINTS / f"{name}.pt", target)
        print(f"{target.name}: {target.stat().st_size / 1e6:.2f} MB")
