"""Tools for viewing and analysing IBL data downloaded from DANDI."""

from .analysis import bin_spikes, event_aligned_counts, psth, psychometric, raster
from .bwm import TRIAL_EVENTS, Session, SpikeBatch, list_sessions, read_table, region_spans
from .paths import bwm_root, dandi_root

__all__ = [
    "TRIAL_EVENTS",
    "Session",
    "SpikeBatch",
    "bin_spikes",
    "bwm_root",
    "dandi_root",
    "event_aligned_counts",
    "list_sessions",
    "main",
    "psth",
    "psychometric",
    "raster",
    "read_table",
    "region_spans",
]


def main() -> None:
    """Print the BWM sessions found on disk with unit and trial counts."""
    sessions = list_sessions()
    if sessions.empty:
        print(f"No sessions found under {bwm_root()} (set IBL_DANDI_ROOT to change).")
        return
    print(f"Brain Wide Map sessions in {bwm_root()}:\n")
    print(f"{'subject':<15} {'lab':<28} {'probes':>6} {'units':>6} {'good':>5} {'trials':>6}")
    for row in sessions.itertuples():
        with Session(row.path) as s:
            u = s.units
            print(
                f"{row.subject:<15} {row.lab:<28} {u.probe_name.nunique():>6} "
                f"{len(u):>6} {int(u.good.sum()):>5} {len(s.trials):>6}"
            )
