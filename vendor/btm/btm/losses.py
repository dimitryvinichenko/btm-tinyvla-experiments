r"""Training objectives.

* `btm_drift_loss`  — autonomous flow matching, eq. (5) / Algorithm 1: same FM loss, no time input.
* `eqm_loss`        — original Equilibrium-Matching loss, eq. (22) (biased for kappa > 0).
* `flow_map_loss`   — direct map learning with stop-gradient, eq. (21) / Algorithm 2.
* `drifting_loss`   — kernel mean-shift baseline of Deng et al. (2026), used in Fig. 6.
"""
import torch
from .interpolants import interpolate


def _sample_s(x0):
    return torch.rand(x0.shape[0], 1, device=x0.device)


def btm_drift_loss(b, x0, x1, schedule):
    s = _sample_s(x0)
    I, dI = interpolate(schedule, x0, x1, s)
    return ((b(I) - dI) ** 2).sum(-1).mean()


def eqm_loss(b, x0, x1, kappa):
    s = _sample_s(x0)
    I = (1 - s) * x0 + s * x1
    target = (1 - s) ** kappa * (x1 - x0)
    return ((b(I) - target) ** 2).sum(-1).mean()


def flow_map_loss(T, x0, x1, schedule, lam=1.0):
    r"""|T(I_s) - sg[T(I_s) + dI_s . grad T(I_s)]|^2 + lam |T(x1) - x1|^2.

    The stop-gradient target is one explicit-Euler step of the flow-map equation
    d/dt X_t = b . grad X_t (eq. 20), with b replaced by its regression sample dI_s.
    """
    s = _sample_s(x0)
    I, dI = interpolate(schedule, x0, x1, s)
    out = T(I)
    with torch.no_grad():
        _, jvp = torch.func.jvp(T, (I,), (dI,))
        target = out + jvp
    transport = ((out - target) ** 2).sum(-1).mean()
    boundary = ((T(x1) - x1) ** 2).sum(-1).mean()
    return transport + lam * boundary


def _kernel_logits(x, y, kind, h):
    if kind == "gaussian":
        return -torch.cdist(x, y) ** 2 / (2 * h ** 2)
    if kind == "cosine":
        xn = torch.nn.functional.normalize(x, dim=-1)
        yn = torch.nn.functional.normalize(y, dim=-1)
        return xn @ yn.T / h
    raise ValueError(kind)


def drifting_loss(G, eps, y, kind="gaussian", h=1.0):
    r"""One-step generator x = G(eps) trained towards sg[x + V(x)] with the kernel drift
    V = E_K[data] - E_K[generated] (attraction to data, repulsion from own samples, eq. 73).
    Ratios of kernel sums are estimated on the minibatch."""
    x = G(eps)
    with torch.no_grad():
        lp = _kernel_logits(x, y, kind, h)
        ln = _kernel_logits(x, x, kind, h)
        ln.fill_diagonal_(-float("inf"))
        V = torch.softmax(lp, -1) @ y - torch.softmax(ln, -1) @ x
        target = x + V
    return ((x - target) ** 2).sum(-1).mean()
