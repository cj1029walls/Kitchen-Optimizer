"""The DFS Kitchen — MLB Optimizer CLI.

Usage:
    python run_optimizer.py --projections data/sample_projections.csv \
        --num-lineups 20 --primary-stack-size 5 --secondary-stack-size 3 \
        --min-uniques 3 --output output/dk_upload.csv

Pass --boom to enable Stokastic-style projection randomization.
Use --primary-teams LAD,NYY to restrict which teams may anchor the primary stack.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make the package importable when running from this directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dfs_kitchen import (  # noqa: E402
    MLBOptimizer,
    OptimizerConfig,
    load_slate,
    write_dk_csv,
    lineups_summary,
)


def _csv_set(s: str):
    if not s:
        return None
    return {token.strip().upper() for token in s.split(",") if token.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description="The DFS Kitchen MLB Optimizer")
    parser.add_argument(
        "--projections", required=True, help="Path to projections CSV"
    )
    parser.add_argument(
        "--output",
        default="output/dk_upload.csv",
        help="Path to write the DraftKings mass-upload CSV",
    )
    parser.add_argument("--num-lineups", type=int, default=20)
    parser.add_argument("--min-uniques", type=int, default=1)
    parser.add_argument("--primary-stack-size", type=int, default=5)
    parser.add_argument("--secondary-stack-size", type=int, default=3)
    parser.add_argument(
        "--primary-teams",
        default="",
        help="Comma-separated team codes allowed as primary stack (default: any)",
    )
    parser.add_argument(
        "--secondary-teams",
        default="",
        help="Comma-separated team codes allowed as secondary stack (default: any)",
    )
    parser.add_argument(
        "--boom",
        action="store_true",
        help="Enable boom mode — resample projections each lineup",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--time-limit", type=int, default=30)
    parser.add_argument(
        "--verbose-solver", action="store_true", help="Show CBC solver output"
    )
    args = parser.parse_args()

    print("=" * 72)
    print("THE DFS KITCHEN — MLB OPTIMIZER")
    print("=" * 72)
    print(f"  projections:      {args.projections}")
    print(f"  num lineups:      {args.num_lineups}")
    print(f"  primary stack:    {args.primary_stack_size}")
    print(f"  secondary stack:  {args.secondary_stack_size}")
    print(f"  min uniques:      {args.min_uniques}")
    print(f"  boom mode:        {args.boom}")
    print("-" * 72)

    players = load_slate(args.projections)
    print(f"  pool size:        {len(players)} player(s)")

    config = OptimizerConfig(
        num_lineups=args.num_lineups,
        min_uniques=args.min_uniques,
        primary_stack_size=args.primary_stack_size,
        secondary_stack_size=args.secondary_stack_size,
        allowed_primary_teams=_csv_set(args.primary_teams),
        allowed_secondary_teams=_csv_set(args.secondary_teams),
        boom_mode=args.boom,
        random_seed=args.seed,
        time_limit_sec=args.time_limit,
        solver_msg=args.verbose_solver,
    )

    optimizer = MLBOptimizer(players, config)
    lineups = optimizer.generate()

    print("-" * 72)
    print(lineups_summary(lineups, optimizer.lineup_projections))
    print("-" * 72)

    if lineups:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        write_dk_csv(lineups, args.output)
        print(f"  WROTE {len(lineups)} lineup(s) -> {args.output}")
    else:
        print("  No lineups to write.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
