"""DraftKings mass-upload CSV writer + lineup summary helpers.

DK MLB Classic mass-upload columns (in this exact order):
    P, P, C, 1B, 2B, 3B, SS, OF, OF, OF

Each cell is filled with the DraftKings player ID. (DK accepts plain IDs;
many tools also write "Player Name (ID)" — both work, but raw IDs are the
documented format.)
"""
from __future__ import annotations

import csv
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from .models import Player

DK_COLUMN_ORDER: List[str] = ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]


def _assign_to_dk_slots(lineup: Sequence[Player]) -> List[Player]:
    """Greedy assignment of the 10 selected players to the 10 DK slots.

    The optimizer's MIP already proved the lineup is slot-feasible; here we
    just need to map players → slots in DK's required column order. We use
    a "fewest-options-first" greedy: assign the player with the fewest
    eligible remaining slots first, which mirrors the standard fix-up used
    by DK lineup tooling.
    """
    remaining_slots: List[str] = list(DK_COLUMN_ORDER)
    assignment: List[Tuple[Player, int]] = []  # (player, slot_index)
    pool = list(lineup)

    while pool and remaining_slots:
        # For each player, list of (player, slot_index) candidates
        best_player = None
        best_player_options: List[int] = []
        for player in pool:
            options = [
                i for i, s in enumerate(remaining_slots) if s in player.positions
            ]
            if not options:
                continue
            if best_player is None or len(options) < len(best_player_options):
                best_player = player
                best_player_options = options

        if best_player is None:
            raise RuntimeError("Lineup contains a player with no eligible DK slot.")

        slot_index = best_player_options[0]
        assignment.append((best_player, slot_index))
        pool.remove(best_player)
        remaining_slots[slot_index] = "__USED__"

    if pool:
        raise RuntimeError(
            f"Could not assign all lineup players to slots; leftover: {pool}"
        )

    # Order assignments by their absolute slot index in DK_COLUMN_ORDER
    assignment.sort(key=lambda pair: pair[1])
    return [p for p, _ in assignment]


def write_dk_csv(
    lineups: Sequence[Sequence[Player]], path: str, include_header: bool = True
) -> None:
    """Write all generated lineups in DraftKings mass-upload format."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        if include_header:
            writer.writerow(DK_COLUMN_ORDER)
        for lineup in lineups:
            ordered = _assign_to_dk_slots(lineup)
            writer.writerow([p.pid for p in ordered])


def lineups_summary(
    lineups: Sequence[Sequence[Player]], projections: Sequence[float] = ()
) -> str:
    """Return a human-readable summary string for stdout / logs."""
    if not lineups:
        return "No lineups generated."

    out = []
    for i, lineup in enumerate(lineups, start=1):
        salary = sum(p.salary for p in lineup)
        proj = projections[i - 1] if i - 1 < len(projections) else sum(p.proj for p in lineup)
        # Largest hitter stack
        hitter_teams = Counter(p.team for p in lineup if p.is_hitter)
        primary_team, primary_count = hitter_teams.most_common(1)[0] if hitter_teams else ("-", 0)
        secondary_team, secondary_count = (
            hitter_teams.most_common(2)[1] if len(hitter_teams) >= 2 else ("-", 0)
        )
        ordered = _assign_to_dk_slots(lineup)
        names = ", ".join(p.name for p in ordered)
        out.append(
            f"#{i:>3} | ${salary:>5} | proj {proj:6.2f} | "
            f"stack {primary_team}({primary_count})+{secondary_team}({secondary_count}) | {names}"
        )

    # Exposure tally
    exp_counter: Counter = Counter()
    for lu in lineups:
        for p in lu:
            exp_counter[p.name] += 1
    n = len(lineups)
    top = exp_counter.most_common(10)
    out.append("")
    out.append("Top 10 exposures:")
    for name, c in top:
        out.append(f"  {name:<25} {c:>3}/{n}  ({100 * c / n:5.1f}%)")
    return "\n".join(out)
