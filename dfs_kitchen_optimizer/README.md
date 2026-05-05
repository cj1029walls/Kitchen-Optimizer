# The DFS Kitchen — MLB Optimizer (DraftKings)

A subscriber-grade DFS optimizer for DraftKings MLB Classic contests. Built from scratch
with a Stokastic-style feature set: projections-driven lineup building, primary +
secondary team stacks, hitter-vs-pitcher correlation rules, multi-lineup generation
with diversity, player locks/excludes, min/max exposure controls, group rules, and a
boom-mode randomness engine for GPP leverage.

The engine is a Mixed Integer Program built on `PuLP` (CBC solver). Inputs are CSV
projections; outputs are DraftKings mass-upload CSVs ready for entry.

## Project layout

```
dfs_kitchen_optimizer/
  dfs_kitchen/             # core package
    models.py              # Player dataclass + slate loader
    optimizer.py           # MLBOptimizer (the brain)
    stacking.py            # primary + secondary stack helpers
    randomizer.py          # boom / ceiling mode
    exporter.py            # DraftKings mass-upload CSV writer
  data/
    projections_template.csv   # blank input template
    sample_projections.csv     # demo slate for smoke testing
  output/                  # generated DK upload CSVs land here
  run_optimizer.py         # CLI entrypoint
  tests/test_smoke.py      # validates roster legality + constraints
  requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python run_optimizer.py \
    --projections data/sample_projections.csv \
    --num-lineups 20 \
    --primary-stack-size 5 \
    --secondary-stack-size 3 \
    --min-uniques 3 \
    --output output/dk_upload.csv
```

## Input CSV columns

| Column     | Required | Notes                                                   |
|------------|----------|---------------------------------------------------------|
| Name       | yes      | Player name as it appears on DK                         |
| ID         | yes      | DraftKings player ID (used for mass upload)             |
| Position   | yes      | DK position(s), e.g. `SS`, `OF`, `1B/3B`                |
| Team       | yes      | 3-letter team code, e.g. `LAD`                          |
| Opponent   | yes      | 3-letter opp code, e.g. `SF`                            |
| Salary     | yes      | DK salary                                               |
| Projection | yes      | Mean projected DK points                                |
| Ceiling    | no       | 90th-percentile outcome (used in boom mode)             |
| Floor      | no       | 10th-percentile outcome (used in boom mode)             |
| Ownership  | no       | Projected ownership % (informational, leverage-ready)   |
| Lock       | no       | `1` to force into every lineup                          |
| Exclude    | no       | `1` to remove from the pool                             |
| MinExp     | no       | Min exposure across lineups (0.0 - 1.0)                 |
| MaxExp     | no       | Max exposure across lineups (0.0 - 1.0)                 |

## DK MLB Classic roster rules enforced

- 2 P, 1 C, 1 1B, 1 2B, 1 3B, 1 SS, 3 OF (10 players)
- $50,000 salary cap
- Players must come from at least 2 different games
- No more than 5 hitters from any single team
- Hitters cannot face one of the rostered pitchers (correlation rule)

## Solvers

The engine prefers PuLP + CBC (a true MIP solver, provably optimal). If PuLP
isn't installed, it transparently falls back to a pure-Python combinatorial
searcher in `dfs_kitchen/fallback_solver.py` — slower and not provably optimal,
but produces fully DK-legal lineups with no external dependencies.

## Roadmap

- v1.0 (this build): core engine, stacking, exposures, boom mode, DK export
- v1.1: Streamlit web UI for subscribers (no install, browser-based)
- v1.2: late-swap optimizer for live slates
- v1.3: showdown / captain mode
