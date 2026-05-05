"""Player + slate loader for The DFS Kitchen optimizer.

A "slate" is the list of all DK-eligible players for a given contest. The
projections CSV is the single source of truth — see README for column spec.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Set
import math

import pandas as pd


VALID_POSITIONS = {"P", "C", "1B", "2B", "3B", "SS", "OF"}


@dataclass
class Player:
    name: str
    pid: str
    positions: Set[str]
    team: str
    opp: str
    salary: int
    proj: float
    ceiling: float
    floor: float
    own: float = 0.0
    lock: bool = False
    exclude: bool = False
    min_exp: float = 0.0
    max_exp: float = 1.0

    @property
    def is_pitcher(self) -> bool:
        return "P" in self.positions

    @property
    def is_hitter(self) -> bool:
        return not self.is_pitcher

    @property
    def value(self) -> float:
        """Projection per $1000 of salary — handy for pool inspection."""
        return (self.proj / self.salary) * 1000 if self.salary else 0.0

    def __repr__(self) -> str:
        pos = "/".join(sorted(self.positions))
        return f"<{self.name} ({pos}) {self.team} ${self.salary} {self.proj:.1f}>"


def _safe_float(val, default: float) -> float:
    try:
        f = float(val)
        if math.isnan(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _safe_int(val, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _parse_positions(raw) -> Set[str]:
    """Parse DK position strings like '1B/OF' or '2B/SS/OF' into a set."""
    if raw is None:
        return set()
    parts = [p.strip().upper() for p in str(raw).replace(",", "/").split("/")]
    positions = {p for p in parts if p in VALID_POSITIONS}
    if not positions:
        raise ValueError(f"No valid DK positions found in '{raw}'")
    return positions


def load_slate(csv_path: str) -> List[Player]:
    """Load and validate a projections CSV. Returns a list of Player objects.

    Required columns: Name, ID, Position, Team, Opponent, Salary, Projection
    Optional columns: Ceiling, Floor, Ownership, Lock, Exclude, MinExp, MaxExp
    """
    df = pd.read_csv(csv_path)

    required = ["Name", "ID", "Position", "Team", "Opponent", "Salary", "Projection"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Projections CSV is missing required columns: {missing}")

    players: List[Player] = []
    for _, row in df.iterrows():
        proj = _safe_float(row["Projection"], 0.0)
        ceiling = _safe_float(row.get("Ceiling"), proj * 1.8)
        floor = _safe_float(row.get("Floor"), proj * 0.4)
        # If ceiling/floor came in inverted or zero, sanitise
        if ceiling < proj:
            ceiling = proj * 1.8
        if floor > proj:
            floor = proj * 0.4
        own = _safe_float(row.get("Ownership"), 0.0)
        max_exp = _safe_float(row.get("MaxExp"), 1.0)
        min_exp = _safe_float(row.get("MinExp"), 0.0)
        # Clamp exposure to [0,1]
        max_exp = max(0.0, min(1.0, max_exp))
        min_exp = max(0.0, min(1.0, min_exp))
        if min_exp > max_exp:
            min_exp = max_exp

        players.append(
            Player(
                name=str(row["Name"]).strip(),
                pid=str(row["ID"]).strip(),
                positions=_parse_positions(row["Position"]),
                team=str(row["Team"]).strip().upper(),
                opp=str(row["Opponent"]).strip().upper(),
                salary=_safe_int(row["Salary"]),
                proj=proj,
                ceiling=ceiling,
                floor=floor,
                own=own,
                lock=bool(_safe_int(row.get("Lock"), 0)),
                exclude=bool(_safe_int(row.get("Exclude"), 0)),
                min_exp=min_exp,
                max_exp=max_exp,
            )
        )
    return players
