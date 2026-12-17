r"""Exact (population) autonomous fields for a Gaussian base and an atomic target.

For mu_0 = N(0, I_d), mu_1 = sum_j p_j delta_{a_j} and a straight interpolant
I_s = alpha_s x0 + (1 - alpha_s) a_j, the density of I_s restricted to atom j is
p_j alpha^{-d} phi((x - (1 - alpha) a_j) / alpha) and dI_s/ds = (dalpha/alpha) (x - a_j).
Changing variables s -> alpha (paper eqs. 49-50) gives

    j(x)  = - sum_j p_j (x - a_j) int_0^1 alpha^{-d-1} phi(...) dalpha            (schedule-free!)
    nu(x) =   sum_j p_j          int_0^1 alpha^{-d}   phi(...) / |dalpha/ds| dalpha
    b(x)  = j(x) / nu(x).

The current j -- hence the streamlines, the basins and the map T -- depends only on the
straight-line geometry; the schedule only sets the speed (Remark 2 of the paper).

The Equilibrium-Matching minimiser of eq. (22), with I_s = (1-s) x0 + s x1 and target
c_s (x1 - x0), c_s = (1 - s)^kappa, is obtained the same way:

    b_EqM(x) = sum_j p_j (a_j - x) int alpha^{kappa-d-1} phi dalpha / sum_j p_j int alpha^{-d} phi dalpha.

For kappa > 0 the per-atom weights inside the integral are distorted, which is the
source of the mass-allocation bias.

Integrals are computed with the trapezoidal rule on a log-spaced alpha grid in log-space.
"""
import math
import torch

_LOG2PI = math.log(2 * math.pi)


def _log_alpha_grid(n=512, amin=1e-6, device="cpu", dtype=torch.float64):
    tau = torch.linspace(math.log(amin), 0.0, n, device=device, dtype=dtype)
    w = torch.full_like(tau, (tau[1] - tau[0]).item())
    w[0] *= 0.5
    w[-1] *= 0.5
    return tau, torch.log(w)


def _log_kernel(x, atoms, tau):
    """log[ alpha^{-d} phi_d((x - (1 - alpha) a) / alpha) ] for every (point, atom, alpha). Shape (n, J, K)."""
    d = x.shape[-1]
    alpha = torch.exp(tau)  # (K,)
    diff = x[:, None, None, :] - (1 - alpha)[None, None, :, None] * atoms[None, :, None, :]  # (n,J,K,d)
    sq = (diff ** 2).sum(-1)
    return -d * tau - sq / (2 * alpha ** 2) - 0.5 * d * _LOG2PI


def atom_field(x, atoms, weights, kind="btm", a=1.0, kappa=0.0, n_quad=512, chunk=4096):
    r"""Population autonomous field at points x (n, d).

    kind = "btm": FM-consistent field for alpha_s = (1-s)^a  (Proposition 1);
    kind = "eqm": minimiser of the Equilibrium-Matching loss (22) with c_s = (1-s)^kappa.
    """
    dev, dt = x.device, torch.float64
    xs = x.to(dt)
    A = atoms.to(dev, dt)
    logp = torch.log(weights.to(dev, dt))
    tau, logw = _log_alpha_grid(n_quad, device=dev, dtype=dt)
    out = []
    for i in range(0, xs.shape[0], chunk):
        xc = xs[i:i + chunk]
        lk = _log_kernel(xc, A, tau) + logw + logp[None, :, None]  # (n,J,K) includes dtau weights
        # j-integral: int alpha^{-d-1} phi dalpha = int alpha^{-d} phi dtau (lk already has alpha^{-d})
        if kind == "eqm":
            num_log = torch.logsumexp(lk + kappa * tau, dim=-1)              # alpha^{kappa}
            den_log = torch.logsumexp(lk + tau, dim=-1)                      # dalpha = alpha dtau
        else:
            num_log = torch.logsumexp(lk, dim=-1)
            # |dalpha/ds| = a alpha^{(a-1)/a}  ->  nu integrand alpha^{-d} phi * alpha / (a alpha^{1-1/a}) dtau
            den_log = torch.logsumexp(lk + tau / a - math.log(a), dim=-1)
        den = torch.logsumexp(den_log, dim=-1, keepdim=True)                 # (n,1)
        coef = torch.exp(num_log - den)                                      # (n,J)
        b = (coef[:, :, None] * (A[None] - xc[:, None, :])).sum(1)
        out.append(b)
    return torch.cat(out).to(x.dtype)


# ---------------------------------------------------------------- Coulomb (nu = 1)
def _omega(d):
    return 2 * math.pi ** (d / 2) / math.gamma(d / 2)


def coulomb_gaussian_part(x):
    r"""Field of the Gaussian source: (1/omega_d) x/|x|^d * P(|Z| < |x|) (Gauss's law)."""
    from scipy.special import gammainc
    d = x.shape[-1]
    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-10)
    enclosed = torch.as_tensor(gammainc(d / 2, (r.double().cpu().numpy() ** 2) / 2), device=x.device, dtype=x.dtype)
    return x / r ** d * enclosed / _omega(d)


def coulomb_point_part(x, y, w=None):
    r"""(1/omega_d) sum_m w_m (x - y_m)/|x - y_m|^d  for target points/atoms y (M, d)."""
    d = x.shape[-1]
    diff = x[:, None, :] - y[None, :, :]
    dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-10)
    k = diff / dist ** d
    w = torch.full((y.shape[0],), 1.0 / y.shape[0], device=x.device, dtype=x.dtype) if w is None else w.to(x)
    return (k * w[None, :, None]).sum(1) / _omega(d)


def coulomb_field(x, y, w=None):
    r"""Canonical Coulomb field of eq. (14): b = grad(phi), Delta phi = mu_0 - mu_1 (mu_0 = N(0, I))."""
    return coulomb_gaussian_part(x) - coulomb_point_part(x, y, w)
