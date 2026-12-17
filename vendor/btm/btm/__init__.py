"""Beckmann Transport Models (BTM): autonomous flows and one-step maps.

Minimal reference implementation accompanying
"Beckmann Transport Models: From Autonomous Flows to One-Step Maps" (NeurIPS 2026).
"""
from . import interpolants, targets, exact, models, losses, sampling, metrics  # noqa: F401

__version__ = "0.1.0"
