"""MLBOptimizer — The DFS Kitchen's lineup-generation engine.

This is a Mixed Integer Program built on PuLP/CBC. One MIP is solved per
lineup; diversity is enforced by adding a "no-good" overlap cut for every
previously generated lineup. Exposure constraints (min/max %) are enforced
by per-iteration forced-in / forced-out filtering plus carryover bookkeeping.

DK MLB Classic ruleset enforced:
    - 2 P, 1 C, 1 1B, 1 2B, 1 3B, 1 SS, 3 OF (10 players total)
    - $50,000 salary cap
    - Players from at least 2 different games
    - At most 5 hitters from any single team
    - No hitter facing a rostered pitcher (correlation rule)

Stokastic-style controls:
    - Primary stack size + allowed-team filter
    - Secondary stack size + allowed-team filter (must differ from primary)
    - Player locks / excludes
    - Min / max exposure across the lineup set
    - Group rules: at-most / at-least N from a custom group
    - Diversity: minimum unique players between any two lineups
    - Boom mode: resample projections each lineup for tournament leverage
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math

import numpy as np

try:
    import pulp  # type: ignore
    _PULP_AVAILABLE = True
except ImportError:  # pragma: no cover
    pulp = None  # type: ignore
    _PULP_AVAILABLE = False

from .models import Player
from .randomizer import sample_projections
from . import fallback_solver


DK_ROSTER: Dict[str, int] = {
    "P": 2, "C": 1, "1B": 1, "2B": 1, "3B": 1, "SS": 1, "OF": 3,
}
ROSTER_SIZE = sum(DK_ROSTER.values())  # 10
SALARY_CAP = 50_000
MAX_HITTERS_PER_TEAM = 5
MIN_GAMES_REPRESENTED = 2


@dataclass
class GroupRule:
    """At-least / at-most N players from a custom group of player IDs.

    Example: {"player_ids": ["12345", "67890", "11111"], "min": 0, "max": 1}
        -> at most 1 of these three players in any lineup
    """
    player_ids: Sequence[str]
    min_count: int = 0
    max_count: int = ROSTER_SIZE


@dataclass
class OptimizerConfig:
    """All knobs for The DFS Kitchen's optimizer in one place."""
    # Stacking
    primary_stack_size: int = 5
    secondary_stack_size: int = 3
    allowed_primary_teams: Optional[Set[str]] = None  # None = any
    allowed_secondary_teams: Optional[Set[str]] = None  # None = any

    # Multi-lineup generation
    num_lineups: int = 20
    min_uniques: int = 1  # min different players between any two lineups

    # Tournament leverage
    boom_mode: bool = False
    random_seed: Optional[int] = None

    # Group rules (apply to every lineup)
    group_rules: List[GroupRule] = field(default_factory=list)

    # Solver
    solver_msg: bool = False
    time_limit_sec: Optional[int] = 30
    # When True, prefer the pure-Python fallback solver even if PuLP is
    # available. Mostly useful for testing.
    force_fallback: bool = False


class MLBOptimizer:
    def __init__(self, players: List[Player], config: Optional[OptimizerConfig] = None):
        self.config = config or OptimizerConfig()
        self.players: List[Player] = [p for p in players if not p.exclude]
        self._validate_pool()

        # Bookkeeping
        self.lineups: List[List[Player]] = []
        self.lineup_projections: List[float] = []
        self.exposure_count: Dict[str, int] = {p.pid: 0 for p in self.players}

        # Index helpers
        self._pid_to_player: Dict[str, Player] = {p.pid: p for p in self.players}
        self.teams: List[str] = sorted({p.team for p in self.players})
        self.hitter_teams: List[str] = sorted(
            {p.team for p in self.players if p.is_hitter}
        )
        # Frozenset of teams per game
        self.games: List[frozenset] = sorted(
            {frozenset({p.team, p.opp}) for p in self.players},
            key=lambda f: "_".join(sorted(f)),
        )

        # RNG for boom mode
        self._rng = np.random.default_rng(self.config.random_seed)

    # ----------------------------- public API -----------------------------

    def generate(self, num_lineups: Optional[int] = None) -> List[List[Player]]:
        """Generate up to N lineups. Returns the full set."""
        N = num_lineups if num_lineups is not None else self.config.num_lineups
        for i in range(N):
            lineup, lineup_proj = self._solve_one(i, N)
            if lineup is None:
                print(
                    f"[DFS Kitchen] No feasible lineup at index {i + 1}; "
                    f"stopping early with {len(self.lineups)} lineup(s)."
                )
                break
            self.lineups.append(lineup)
            self.lineup_projections.append(lineup_proj)
            for p in lineup:
                self.exposure_count[p.pid] += 1
        return self.lineups

    def exposures(self) -> Dict[str, float]:
        """Return {player_id: exposure_fraction} after generation."""
        n = len(self.lineups)
        if n == 0:
            return {}
        return {pid: count / n for pid, count in self.exposure_count.items() if count}

    # ----------------------------- internals ------------------------------

    def _validate_pool(self) -> None:
        if not self.players:
            raise ValueError("Player pool is empty after applying excludes.")
        # Need enough players at every position to fill a lineup
        for pos, need in DK_ROSTER.items():
            elig = [p for p in self.players if pos in p.positions]
            if len(elig) < need:
                raise ValueError(
                    f"Only {len(elig)} player(s) eligible for {pos}, need {need}."
                )
        # Locks must be roster-feasible
        locked = [p for p in self.players if p.lock]
        if len(locked) > ROSTER_SIZE:
            raise ValueError(f"{len(locked)} locks exceed roster size {ROSTER_SIZE}.")
        if sum(p.salary for p in locked) > SALARY_CAP:
            raise ValueError("Locked players already exceed salary cap.")

    def _exposure_filters(self, idx: int, total: int) -> Tuple[Set[str], Set[str]]:
        """Decide who must be in / out of THIS lineup based on exposure targets.

        - If a player has hit their max-exposure cap, force them OUT.
        - If a player still needs N more lineups to hit min-exposure and only
          N lineups remain, force them IN.
        """
        forced_in: Set[str] = set()
        forced_out: Set[str] = set()
        remaining = total - idx  # lineups left including this one

        for p in self.players:
            cur = self.exposure_count[p.pid]
            max_count = int(math.floor(p.max_exp * total))
            min_count = int(math.ceil(p.min_exp * total))

            if cur >= max_count and p.max_exp < 1.0:
                forced_out.add(p.pid)
            need = min_count - cur
            if need > 0 and need >= remaining:
                forced_in.add(p.pid)
        return forced_in, forced_out

    def _solve_one(
        self, idx: int, total: int
    ) -> Tuple[Optional[List[Player]], float]:
        cfg = self.config
        proj = sample_projections(
            self.players,
            self._rng,
            mode="boom" if cfg.boom_mode else "mean",
        )

        forced_in, forced_out = self._exposure_filters(idx, total)

        if cfg.force_fallback or not _PULP_AVAILABLE:
            return self._solve_one_fallback(idx, proj, forced_in, forced_out)

        model = pulp.LpProblem(f"DFSKitchen_lineup_{idx}", pulp.LpMaximize)

        # ---- Decision variables: y[p, pos] for each eligible (player, slot)
        y: Dict[Tuple[str, str], pulp.LpVariable] = {}
        for p in self.players:
            for pos in p.positions:
                y[(p.pid, pos)] = pulp.LpVariable(
                    f"y_{p.pid}_{pos}", cat="Binary"
                )

        def x(p: Player) -> pulp.LpAffineExpression:
            """1 if player p is in lineup, summed over their slot assignments."""
            return pulp.lpSum(y[(p.pid, pos)] for pos in p.positions)

        # ---- Objective: maximize sampled projection
        model += pulp.lpSum(proj[p.pid] * x(p) for p in self.players)

        # ---- Each player at most once
        for p in self.players:
            model += x(p) <= 1, f"oneslot_{p.pid}"

        # ---- Position fills
        for pos, need in DK_ROSTER.items():
            elig = [p for p in self.players if pos in p.positions]
            model += (
                pulp.lpSum(y[(p.pid, pos)] for p in elig) == need,
                f"need_{pos}",
            )

        # ---- Roster size
        model += pulp.lpSum(x(p) for p in self.players) == ROSTER_SIZE, "roster_size"

        # ---- Salary cap
        model += (
            pulp.lpSum(p.salary * x(p) for p in self.players) <= SALARY_CAP,
            "salary_cap",
        )

        # ---- No hitter vs own pitcher (correlation rule)
        pitchers = [p for p in self.players if p.is_pitcher]
        hitters = [p for p in self.players if p.is_hitter]
        for pi in pitchers:
            for h in hitters:
                if h.team == pi.opp:
                    model += (
                        x(pi) + x(h) <= 1,
                        f"corr_{pi.pid}_{h.pid}",
                    )

        # ---- Max hitters per team
        for team in self.hitter_teams:
            team_hitters = [h for h in hitters if h.team == team]
            if team_hitters:
                model += (
                    pulp.lpSum(x(h) for h in team_hitters) <= MAX_HITTERS_PER_TEAM,
                    f"maxhit_{team}",
                )

        # ---- Players from at least N games
        game_active: Dict[str, pulp.LpVariable] = {}
        for game in self.games:
            tag = "_".join(sorted(game))
            g = pulp.LpVariable(f"game_{tag}", cat="Binary")
            game_active[tag] = g
            game_players = [p for p in self.players if p.team in game]
            # g can only be 1 if some player from the game is selected
            model += (
                g <= pulp.lpSum(x(p) for p in game_players),
                f"gameact_{tag}",
            )
        model += (
            pulp.lpSum(game_active.values()) >= MIN_GAMES_REPRESENTED,
            "min_games",
        )

        # ---- Stacking
        s_prim = self._add_primary_stack(model, hitters, x)
        self._add_secondary_stack(model, hitters, x, s_prim)

        # ---- Locks (player-level)
        for p in self.players:
            if p.lock:
                model += x(p) == 1, f"lock_{p.pid}"

        # ---- Exposure-driven forces
        for pid in forced_in:
            model += x(self._pid_to_player[pid]) == 1, f"expin_{pid}"
        for pid in forced_out:
            model += x(self._pid_to_player[pid]) == 0, f"expout_{pid}"

        # ---- Group rules
        for i, rule in enumerate(cfg.group_rules):
            members = [
                self._pid_to_player[pid]
                for pid in rule.player_ids
                if pid in self._pid_to_player
            ]
            if not members:
                continue
            grp_sum = pulp.lpSum(x(p) for p in members)
            model += grp_sum >= rule.min_count, f"grpmin_{i}"
            model += grp_sum <= rule.max_count, f"grpmax_{i}"

        # ---- Diversity vs prior lineups
        for li, prior in enumerate(self.lineups):
            prior_pids = {pp.pid for pp in prior}
            overlap = pulp.lpSum(
                x(p) for p in self.players if p.pid in prior_pids
            )
            model += (
                overlap <= ROSTER_SIZE - cfg.min_uniques,
                f"diverse_{li}",
            )

        # ---- Solve
        solver_kwargs = {"msg": 1 if cfg.solver_msg else 0}
        if cfg.time_limit_sec:
            solver_kwargs["timeLimit"] = cfg.time_limit_sec
        solver = pulp.PULP_CBC_CMD(**solver_kwargs)
        status = model.solve(solver)

        if pulp.LpStatus[status] != "Optimal":
            return None, 0.0

        lineup: List[Player] = []
        total_proj = 0.0
        for p in self.players:
            if pulp.value(x(p)) > 0.5:
                lineup.append(p)
                total_proj += proj[p.pid]
        return lineup, total_proj

    # ---- pure-Python fallback path ----

    def _solve_one_fallback(
        self,
        idx: int,
        proj: Dict[str, float],
        forced_in: Set[str],
        forced_out: Set[str],
    ) -> Tuple[Optional[List[Player]], float]:
        cfg = self.config
        locks = [p for p in self.players if p.lock]
        lineup = fallback_solver.solve_fallback(
            players=self.players,
            proj_map=proj,
            primary_size=cfg.primary_stack_size,
            secondary_size=cfg.secondary_stack_size,
            allowed_primary=cfg.allowed_primary_teams,
            allowed_secondary=cfg.allowed_secondary_teams,
            locks=locks,
            forced_in=forced_in,
            forced_out=forced_out,
            prior_lineups=self.lineups,
            min_uniques=cfg.min_uniques,
            rng=self._rng,
        )
        if lineup is None:
            return None, 0.0
        total_proj = sum(proj[p.pid] for p in lineup)
        return lineup, total_proj

    # ---- stacking helpers ----

    def _add_primary_stack(
        self,
        model: pulp.LpProblem,
        hitters: List[Player],
        x_fn,
    ) -> Dict[str, pulp.LpVariable]:
        cfg = self.config
        if cfg.primary_stack_size <= 0:
            return {}
        candidates = (
            cfg.allowed_primary_teams
            if cfg.allowed_primary_teams
            else self.hitter_teams
        )
        s_prim: Dict[str, pulp.LpVariable] = {}
        for team in candidates:
            team_hitters = [h for h in hitters if h.team == team]
            if len(team_hitters) < cfg.primary_stack_size:
                continue
            v = pulp.LpVariable(f"sprim_{team}", cat="Binary")
            s_prim[team] = v
            model += (
                pulp.lpSum(x_fn(h) for h in team_hitters)
                >= cfg.primary_stack_size * v,
                f"sprim_count_{team}",
            )
        if not s_prim:
            raise ValueError(
                "No team has enough hitters to form the requested primary stack."
            )
        model += pulp.lpSum(s_prim.values()) == 1, "one_primary_stack"
        return s_prim

    def _add_secondary_stack(
        self,
        model: pulp.LpProblem,
        hitters: List[Player],
        x_fn,
        s_prim: Dict[str, pulp.LpVariable],
    ) -> Dict[str, pulp.LpVariable]:
        cfg = self.config
        if cfg.secondary_stack_size <= 0:
            return {}
        candidates = (
            cfg.allowed_secondary_teams
            if cfg.allowed_secondary_teams
            else self.hitter_teams
        )
        s_sec: Dict[str, pulp.LpVariable] = {}
        for team in candidates:
            team_hitters = [h for h in hitters if h.team == team]
            if len(team_hitters) < cfg.secondary_stack_size:
                continue
            v = pulp.LpVariable(f"ssec_{team}", cat="Binary")
            s_sec[team] = v
            model += (
                pulp.lpSum(x_fn(h) for h in team_hitters)
                >= cfg.secondary_stack_size * v,
                f"ssec_count_{team}",
            )
            # Secondary cannot equal primary
            if team in s_prim:
                model += (
                    s_prim[team] + v <= 1,
                    f"sec_neq_prim_{team}",
                )
        if not s_sec:
            return {}
        model += pulp.lpSum(s_sec.values()) >= 1, "one_secondary_stack"
        return s_sec
