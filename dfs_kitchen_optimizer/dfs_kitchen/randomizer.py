"""Boom mode — Stokastic-style projection randomization for GPP leverage.

Each lineup in boom mode resamples every player's projected score from a
truncated normal between their floor and ceiling, with std-dev scaled from
the floor-to-ceiling spread. This produces lineups that are strong under
the *upside* distribution rather than only the mean — exactly what wins big
tournaments.
"""
from __future__ import annotations

import numpy as np

from .models import Player


def boom_sample(player: Player, rng: np.random.Generator) -> float:
    """Return a single resampled projection for a player.

    Uses ~N(proj, sigma) with sigma = (ceiling - floor) / 4 (so the floor
    and ceiling are roughly 2 sigma from the mean), clipped to the player's
    own [floor, ceiling] band.
    """
    mean = player.proj
    floor = player.floor if player.floor < mean else mean * 0.4
    ceiling = player.ceiling if player.ceiling > mean else mean * 1.8
    sigma = max((ceiling - floor) / 4.0, 0.5)
    sample = rng.normal(loc=mean, scale=sigma)
    return float(np.clip(sample, floor, ceiling))


def sample_projections(
    players, rng: np.random.Generator, mode: str = "mean"
) -> dict:
    """Return {player_id: projection} according to the chosen mode.

    mode == "mean": deterministic, just use proj.
    mode == "boom": each player is independently resampled.
    """
    if mode == "boom":
        return {p.pid: boom_sample(p, rng) for p in players}
    return {p.pid: p.proj for p in players}
