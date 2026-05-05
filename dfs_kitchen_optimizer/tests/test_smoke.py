"""End-to-end smoke test for The DFS Kitchen MLB Optimizer.

Runs the optimizer against the bundled sample slate and verifies that
every generated lineup is DK-legal under all enforced constraints.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dfs_kitchen import (  # noqa: E402
    MLBOptimizer,
    OptimizerConfig,
    load_slate,
    write_dk_csv,
    lineups_summary,
)
from dfs_kitchen.optimizer import (  # noqa: E402
    DK_ROSTER,
    SALARY_CAP,
    MAX_HITTERS_PER_TEAM,
    MIN_GAMES_REPRESENTED,
    ROSTER_SIZE,
)


def assert_lineup_legal(lineup, idx):
    # Roster size
    assert len(lineup) == ROSTER_SIZE, f"L{idx}: expected {ROSTER_SIZE}, got {len(lineup)}"

    # Salary cap
    salary = sum(p.salary for p in lineup)
    assert salary <= SALARY_CAP, f"L{idx}: salary ${salary} exceeds cap"

    # Position fills are achievable (greedy slot fill must succeed)
    from dfs_kitchen.exporter import _assign_to_dk_slots

    ordered = _assign_to_dk_slots(lineup)
    assert len(ordered) == ROSTER_SIZE, f"L{idx}: slot assignment short"

    # No hitter vs own pitcher
    pitcher_opps = {p.opp for p in lineup if p.is_pitcher}
    bad = [h for h in lineup if h.is_hitter and h.team in pitcher_opps]
    assert not bad, f"L{idx}: hitter(s) facing own pitcher: {[h.name for h in bad]}"

    # Max hitters per team
    counts = Counter(h.team for h in lineup if h.is_hitter)
    overstacks = {t: c for t, c in counts.items() if c > MAX_HITTERS_PER_TEAM}
    assert not overstacks, f"L{idx}: too many hitters per team: {overstacks}"

    # At least N games
    games = {frozenset({p.team, p.opp}) for p in lineup}
    assert len(games) >= MIN_GAMES_REPRESENTED, f"L{idx}: only {len(games)} game(s)"


def assert_diversity(lineups, min_uniques):
    for i in range(len(lineups)):
        for j in range(i + 1, len(lineups)):
            a = {p.pid for p in lineups[i]}
            b = {p.pid for p in lineups[j]}
            overlap = len(a & b)
            uniques = ROSTER_SIZE - overlap
            assert uniques >= min_uniques, (
                f"Lineups {i + 1} and {j + 1} share {overlap} players "
                f"(need at least {min_uniques} uniques)."
            )


def assert_stacks(lineups, primary, secondary):
    for i, lu in enumerate(lineups, start=1):
        counts = Counter(h.team for h in lu if h.is_hitter)
        if not counts:
            continue
        most = counts.most_common()
        assert most[0][1] >= primary, (
            f"L{i}: primary stack {most[0][1]} < required {primary} ({dict(counts)})"
        )
        if secondary > 0 and len(most) >= 2:
            assert most[1][1] >= secondary, (
                f"L{i}: secondary stack {most[1][1]} < required {secondary} ({dict(counts)})"
            )


def main():
    slate_path = ROOT / "data" / "sample_projections.csv"
    out_path = ROOT / "output" / "smoke_dk_upload.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[smoke] loading slate ...")
    players = load_slate(str(slate_path))
    print(f"[smoke] loaded {len(players)} players")

    cfg = OptimizerConfig(
        num_lineups=10,
        min_uniques=3,
        primary_stack_size=5,
        secondary_stack_size=3,
        boom_mode=False,
        random_seed=42,
        time_limit_sec=15,
    )

    print("[smoke] generating lineups (cash-mode, mean projections) ...")
    opt = MLBOptimizer(players, cfg)
    lineups = opt.generate()
    assert lineups, "no lineups generated"
    print(f"[smoke] generated {len(lineups)} lineups")

    for i, lu in enumerate(lineups, start=1):
        assert_lineup_legal(lu, i)
    assert_diversity(lineups, cfg.min_uniques)
    assert_stacks(lineups, cfg.primary_stack_size, cfg.secondary_stack_size)
    print("[smoke] all lineup-legality assertions PASSED")

    write_dk_csv(lineups, str(out_path))
    print(f"[smoke] wrote DK upload CSV -> {out_path}")

    # ------ second pass: boom mode + tighter stacks ------
    print()
    print("[smoke] generating boom-mode lineups (GPP) ...")
    cfg2 = OptimizerConfig(
        num_lineups=10,
        min_uniques=3,
        primary_stack_size=5,
        secondary_stack_size=3,
        boom_mode=True,
        random_seed=99,
        time_limit_sec=15,
    )
    opt2 = MLBOptimizer(players, cfg2)
    lineups2 = opt2.generate()
    for i, lu in enumerate(lineups2, start=1):
        assert_lineup_legal(lu, i)
    assert_diversity(lineups2, cfg2.min_uniques)
    assert_stacks(lineups2, cfg2.primary_stack_size, cfg2.secondary_stack_size)
    print(f"[smoke] boom-mode generated {len(lineups2)} legal lineups")

    print()
    print("=" * 72)
    print("[smoke] SUMMARY OF CASH-MODE LINEUPS")
    print("=" * 72)
    print(lineups_summary(lineups, opt.lineup_projections))

    print()
    print("=" * 72)
    print("[smoke] SUMMARY OF BOOM-MODE LINEUPS")
    print("=" * 72)
    print(lineups_summary(lineups2, opt2.lineup_projections))

    print()
    print("[smoke] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
