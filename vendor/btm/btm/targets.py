"""Target distributions mu_1 used in the paper's low-dimensional experiments."""
import math
import torch

# Five weighted atoms of Figs. 2, 3, 7, 8 (deliberately unequal weights).
ATOMS_2D = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.7, 0.7]])
WEIGHTS = torch.tensor([0.30, 0.30, 0.15, 0.15, 0.10])


def pad(x, d):
    """Zero-pad points (n, k) into R^d (adds codimension d - k)."""
    return torch.nn.functional.pad(x, (0, d - x.shape[-1]))


class Atoms:
    """mu_1 = sum_j p_j delta_{a_j}, atoms given in R^k and zero-padded to R^d."""

    def __init__(self, atoms=ATOMS_2D, weights=WEIGHTS, d=2):
        self.atoms = pad(atoms.float(), d)
        self.weights = weights.float() / weights.sum()
        self.d = d

    def to(self, device):
        self.atoms, self.weights = self.atoms.to(device), self.weights.to(device)
        return self

    def sample(self, n, generator=None):
        idx = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        return self.atoms[idx]


def spiral(n, d=2, noise=0.03, device="cpu"):
    """2D spiral (Swiss roll) normalised to [-1, 1]^2 plus small noise, zero-padded to R^d."""
    u = torch.rand(n, device=device)
    t = 0.5 * math.pi + 4.0 * math.pi * u
    x = torch.stack([t * torch.cos(t), t * torch.sin(t)], dim=1) / (4.5 * math.pi)
    x = x + noise * torch.randn_like(x)
    return pad(x, d)

