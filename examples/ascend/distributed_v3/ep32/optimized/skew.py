"""Route each pair of sources to six experts on the next node."""

import torch

from mapped import LOCAL, WORLD, K, N


def skewed_ids(rank):
    peer = (rank // 2 * 2 + 8) % WORLD
    return (peer * LOCAL + torch.arange(K)).repeat(N, 1)
