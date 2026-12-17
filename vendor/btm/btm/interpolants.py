r"""Straight interpolants I_s = alpha_s x0 + (1 - alpha_s) x1 (Assumption 2) and the EqM path.

Every schedule returns (alpha_s, dalpha_s) so that  dI_s/ds = dalpha_s * (x0 - x1).
"""
import torch


class Power:
    r"""alpha_s = (1 - s)^a.  a = 1: linear (|b| ~ 1 at the data);  a > 1: self-stopping (b -> 0 on the data)."""

    def __init__(self, a=1.0):
        self.a = float(a)

    def __call__(self, s):
        return (1 - s) ** self.a, -self.a * (1 - s) ** (self.a - 1)

    def __repr__(self):
        return f"Power(a={self.a})"


class Piecewise:
    r"""Self-stopping interpolant of Appendix G (eq. 72): linear up to s_c, quadratic afterwards (C^1)."""

    def __init__(self, sc=0.8):
        self.sc = float(sc)

    def __call__(self, s):
        sc = self.sc
        lin = s <= sc
        alpha = torch.where(lin, 1 - 2 * s / (1 + sc), (1 - s) ** 2 / (1 - sc ** 2))
        dalpha = torch.where(lin, torch.full_like(s, -2 / (1 + sc)), -2 * (1 - s) / (1 - sc ** 2))
        return alpha, dalpha

    def __repr__(self):
        return f"Piecewise(sc={self.sc})"


def interpolate(schedule, x0, x1, s):
    """Return I_s and its velocity dI_s/ds for a straight interpolant."""
    alpha, dalpha = schedule(s)
    return alpha * x0 + (1 - alpha) * x1, dalpha * (x0 - x1)
