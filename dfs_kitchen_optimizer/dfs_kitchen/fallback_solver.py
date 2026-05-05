"""Pure-Python fallback solver for environments without PuLP.

This is a structured combinatorial searcher: it explores stack-team
configurations and pitcher pairings, then enumerates hitter combinations
that satisfy DK position requirements. It produces fully DK-legal MLB
lineups with no external solver dependency.

The PuLP/CBC MIP in optimizer.py is the production path. This exists so:
  1. Subscribers without a working PuLP install can still generate
     lineups (slower, but correct).
  2. The smoke tests can validate the full constraint stack with no
     MIP solver in the test environment.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .models import Player


DK_ROSTER: Dict[str, int] = {
    "P": 2, "C": 1, "1B": 1, "2B": 1, "3B": 1, "SS": 1, "OF": 3,
}
ROSTER_SIZE = sum(DK_ROSTER.values())
SALARY_CAP = 50_000
MAX_HITTERS_PER_TEAM = 5
MIN_GAMES_REPRESENTED = 2


# ---------------------------------------------------------------------------
# Slot assignment (bipartite matching via backtracking)
# ---------------------------------------------------------------------------

def _build_slot_list() -> List[str]:
    slots: List[str] = []
    for pos, cnt in DK_ROSTER.items():
        slots.extend([pos] * cnt)
    return slots


_SLOTS = _build_slot_list()


def _can_assign_to_slots(selected: Sequence[Player]) -> bool:
    if len(selected) != ROSTER_SIZE:
        return False
    assignment: List[Optional[int]] = [None] * len(_SLOTS)

    def backtrack(pi: int) -> bool:
        if pi == len(selected):
            return True
        player = selected[pi]
        for si, pos in enumerate(_SLOTS):
            if assignment[si] is None and pos in player.positions:
                assignment[si] = pi
                if backtrack(pi + 1):
                    return True
                assignment[si] = None
        return False

    return backtrack(0)


def _can_fill_hitter_slots(hitters: Sequence[Player]) -> bool:
    """Check whether 8 hitters can fill C/1B/2B/3B/SS/3OF."""
    if len(hitters) != 8:
        return False
    hitter_slots = ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]
    assignment: List[Optional[int]] = [None] * len(hitter_slots)

    def backtrack(pi: int) -> bool:
        if pi == len(hitters):
            return True
        player = hitters[pi]
        for si, pos in enumerate(hitter_slots):
            if assignment[si] is None and pos in player.positions:
                assignment[si] = pi
                if backtrack(pi + 1):
                    return True
                assignment[si] = None
        return False

    return backtrack(0)


# ---------------------------------------------------------------------------
# Validity checks
# ---------------------------------------------------------------------------

def _legal(selected: Sequence[Player]) -> bool:
    if len(selected) != ROSTER_SIZE:
        return False
    if sum(p.salary for p in selected) > SALARY_CAP:
        return False
    pitcher_opps = {p.opp for p in selected if p.is_pitcher}
    for h in selected:
        if h.is_hitter and h.team in pitcher_opps:
            return False
    team_hitters: Dict[str, int] = {}
    for h in selected:
        if h.is_hitter:
            team_hitters[h.team] = team_hitters.get(h.team, 0) + 1
    if any(c > MAX_HITTERS_PER_TEAM for c in team_hitters.values()):
        return False
    games = {frozenset({p.team, p.opp}) for p in selected}
    if len(games) < MIN_GAMES_REPRESENTED:
        return False
    return _can_assign_to_slots(selected)


def _team_hitter_groups(hitters: Sequence[Player]) -> Dict[str, List[Player]]:
    groups: Dict[str, List[Player]] = {}
    for h in hitters:
        groups.setdefault(h.team, []).append(h)
    for v in groups.values():
        v.sort(key=lambda p: p.proj, reverse=True)
    return groups


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def solve_fallback(
    players: Sequence[Player],
    proj_map: Dict[str, float],
    primary_size: int,
    secondary_size: int,
    allowed_primary: Optional[Set[str]],
    allowed_secondary: Optional[Set[str]],
    locks: Sequence[Player],
    forced_in: Set[str],
    forced_out: Set[str],
    prior_lineups: Sequence[Sequence[Player]],
    min_uniques: int,
    rng: np.random.Generator,
    max_attempts: int = 200,
) -> Optional[List[Player]]:
    """Search for a DK-legal lineup that maximizes projection."""
    pool = [p for p in players if p.pid not in forced_out]
    pitchers = [p for p in pool if p.is_pitcher]
    hitters = [p for p in pool if p.is_hitter]
    hitter_groups = _team_hitter_groups(hitters)

    must_include: Set[str] = {p.pid for p in locks} | forced_in

    primary_teams = [
        t for t, ps in hitter_groups.items()
        if len(ps) >= primary_size
        and (allowed_primary is None or t in allowed_primary)
    ]
    secondary_teams_all = [
        t for t, ps in hitter_groups.items()
        if (secondary_size <= 0 or len(ps) >= secondary_size)
        and (allowed_secondary is None or t in allowed_secondary)
    ]
    if not primary_teams:
        return None

    # Sort teams by total projection descending — we'll explore high-upside
    # stacks first.
    primary_teams.sort(
        key=lambda t: sum(proj_map[p.pid] for p in hitter_groups[t]),
        reverse=True,
    )
    secondary_teams_all.sort(
        key=lambda t: sum(proj_map[p.pid] for p in hitter_groups[t]),
        reverse=True,
    )

    best_lineup: Optional[List[Player]] = None
    best_score = -1.0

    # Limit how many of each we try for tractability
    PRIMARY_TEAM_LIMIT = 6
    SECONDARY_TEAM_LIMIT = 6
    PRIMARY_POOL_LIMIT = 8   # consider top-N hitters per stack
    SECONDARY_POOL_LIMIT = 8
    PITCHER_PAIR_LIMIT = 8
    PRIMARY_COMBO_LIMIT = 60
    SECONDARY_COMBO_LIMIT = 60

    for primary_team in primary_teams[:PRIMARY_TEAM_LIMIT]:
        primary_pool = hitter_groups[primary_team][:PRIMARY_POOL_LIMIT]
        if len(primary_pool) < primary_size:
            continue

        secondary_options = [
            t for t in secondary_teams_all if t != primary_team
        ]
        if secondary_size > 0 and not secondary_options:
            continue

        # Enumerate primary stack combinations sorted by projection-sum desc
        primary_combos = list(combinations(primary_pool, primary_size))
        primary_combos.sort(
            key=lambda combo: sum(proj_map[p.pid] for p in combo),
            reverse=True,
        )
        primary_combos = primary_combos[:PRIMARY_COMBO_LIMIT]

        sec_team_iter = (
            secondary_options[:SECONDARY_TEAM_LIMIT]
            if secondary_size > 0 else [None]
        )

        for secondary_team in sec_team_iter:
            if secondary_size > 0:
                secondary_pool = hitter_groups[secondary_team][:SECONDARY_POOL_LIMIT]
                if len(secondary_pool) < secondary_size:
                    continue
                secondary_combos = list(combinations(secondary_pool, secondary_size))
                secondary_combos.sort(
                    key=lambda combo: sum(proj_map[p.pid] for p in combo),
                    reverse=True,
                )
                secondary_combos = secondary_combos[:SECONDARY_COMBO_LIMIT]
            else:
                secondary_combos = [tuple()]

            forbidden_pitcher_opps = {primary_team}
            if secondary_team:
                forbidden_pitcher_opps.add(secondary_team)
            eligible_pitchers = [
                p for p in pitchers if p.opp not in forbidden_pitcher_opps
            ]
            if len(eligible_pitchers) < 2:
                continue
            pitcher_pairs = list(combinations(eligible_pitchers, 2))
            pitcher_pairs.sort(
                key=lambda pp: proj_map[pp[0].pid] + proj_map[pp[1].pid],
                reverse=True,
            )
            pitcher_pairs = pitcher_pairs[:PITCHER_PAIR_LIMIT]

            for primary_combo in primary_combos:
                for secondary_combo in secondary_combos:
                    # Quick diversity check on hitters so we don't double-pick
                    overlap_pids = {p.pid for p in primary_combo} & {
                        p.pid for p in secondary_combo
                    }
                    if overlap_pids:
                        continue
                    hitters_picked = list(primary_combo) + list(secondary_combo)

                    for pitcher_pair in pitcher_pairs:
                        candidate = list(pitcher_pair) + hitters_picked
                        # Total roster filled by stacks + pitchers?
                        filled = len(candidate)
                        slots_remaining = ROSTER_SIZE - filled
                        if slots_remaining < 0:
                            continue
                        if slots_remaining == 0:
                            score = _evaluate(
                                candidate,
                                proj_map,
                                must_include,
                                prior_lineups,
                                min_uniques,
                            )
                            if score is None:
                                continue
                            if score > best_score:
                                best_score = score
                                best_lineup = list(candidate)
                            continue

                        # Need to fill `slots_remaining` more players.
                        # Eligible pool: not already picked, not pitchers
                        # opposing rostered pitchers, not from stack teams
                        # if those teams are already at MAX_HITTERS_PER_TEAM.
                        rostered_pitcher_opps = {
                            p.opp for p in pitcher_pair
                        }
                        used_pids = {p.pid for p in candidate}
                        team_count: Dict[str, int] = {}
                        for h in hitters_picked:
                            team_count[h.team] = team_count.get(h.team, 0) + 1

                        extra_pool = [
                            p for p in hitters
                            if p.pid not in used_pids
                            and p.team not in rostered_pitcher_opps
                            and team_count.get(p.team, 0) < MAX_HITTERS_PER_TEAM
                        ]
                        # Sort by projection desc
                        extra_pool.sort(
                            key=lambda p: proj_map[p.pid], reverse=True
                        )
                        salary_so_far = sum(p.salary for p in candidate)
                        budget = SALARY_CAP - salary_so_far
                        if budget < slots_remaining * 2000:
                            continue

                        completion = _fill_remaining(
                            base=candidate,
                            extra_pool=extra_pool,
                            need=slots_remaining,
                            budget=budget,
                            proj_map=proj_map,
                        )
                        if completion is None:
                            continue
                        score = _evaluate(
                            completion,
                            proj_map,
                            must_include,
                            prior_lineups,
                            min_uniques,
                        )
                        if score is None:
                            continue
                        if score > best_score:
                            best_score = score
                            best_lineup = list(completion)

    return best_lineup


def _evaluate(
    candidate: Sequence[Player],
    proj_map: Dict[str, float],
    must_include: Set[str],
    prior_lineups: Sequence[Sequence[Player]],
    min_uniques: int,
) -> Optional[float]:
    if not _legal(candidate):
        return None
    pid_set = {p.pid for p in candidate}
    if not must_include.issubset(pid_set):
        return None
    for prior in prior_lineups:
        prior_set = {pp.pid for pp in prior}
        overlap = len(pid_set & prior_set)
        if ROSTER_SIZE - overlap < min_uniques:
            return None
    return sum(proj_map[p.pid] for p in candidate)


def _fill_remaining(
    base: Sequence[Player],
    extra_pool: Sequence[Player],
    need: int,
    budget: int,
    proj_map: Dict[str, float],
) -> Optional[List[Player]]:
    """Pick `need` players from extra_pool to extend `base` legally."""
    # Try the top combinations greedily, but allow some backtracking.
    # Limit the search space by considering the top 16 candidates.
    candidates = list(extra_pool[:16])
    if len(candidates) < need:
        return None

    # Find a hitter combination that adds up to ≤ budget AND makes the
    # 8-hitter set positionally feasible.
    base_hitters = [p for p in base if p.is_hitter]
    base_pids = {p.pid for p in base}

    best: Optional[List[Player]] = None
    best_score: float = -1.0

    for combo in combinations(candidates, need):
        salary = sum(p.salary for p in combo)
        if salary > budget:
            continue
        full = list(base) + list(combo)
        # Quick check on hitter slot fillability
        full_hitters = [p for p in full if p.is_hitter]
        if not _can_fill_hitter_slots(full_hitters):
            continue
        if not _legal(full):
            continue
        score = sum(proj_map[p.pid] for p in full)
        if score > best_score:
            best_score = score
            best = full
    return best
