"""The DFS Kitchen — MLB Optimizer for DraftKings.

Public API:
    from dfs_kitchen import MLBOptimizer, Player, load_slate, write_dk_csv
"""

from .models import Player, load_slate
from .optimizer import MLBOptimizer, OptimizerConfig
from .exporter import write_dk_csv, lineups_summary

__all__ = [
    "Player",
    "load_slate",
    "MLBOptimizer",
    "OptimizerConfig",
    "write_dk_csv",
    "lineups_summary",
]

__version__ = "1.0.0"
