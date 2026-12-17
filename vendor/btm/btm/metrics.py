"""Evaluation metrics for atomic targets."""
import torch


def assign(x, atoms):
    return torch.cdist(x, atoms).argmin(-1)


def basin_masses(x, atoms):
    """Fraction of samples whose nearest atom is a_j."""
    idx = assign(x, atoms)
    return torch.bincount(idx, minlength=atoms.shape[0]).float() / x.shape[0]


def mass_mae(x, atoms, weights):
    return (basin_masses(x, atoms) - weights.to(x.device)).abs().mean().item()


def per_atom_distance(x, atoms):
    """Mean distance of samples to their assigned atom, per atom."""
    idx = assign(x, atoms)
    d = (x - atoms[idx]).norm(dim=-1)
    return torch.stack([d[idx == j].mean() if (idx == j).any() else torch.tensor(float("nan"), device=x.device)
                        for j in range(atoms.shape[0])])
