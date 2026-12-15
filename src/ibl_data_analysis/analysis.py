"""Small, dependency-light analysis helpers for BWM sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psychometric(trials: pd.DataFrame, by: str | None = "probability_left") -> pd.DataFrame:
    """Fraction of rightward choices at each signed contrast, optionally split by a column.

    Trials without a choice ("none") are dropped. Returns columns
    ``[by], signed_contrast, n, p_right, sem``.
    """
    t = trials[trials.choice != "none"].assign(right=lambda d: d.choice == "right")
    keys = [by, "signed_contrast"] if by else ["signed_contrast"]
    g = t.groupby(keys, observed=True).right.agg(n="size", p_right="mean").reset_index()
    g["sem"] = np.sqrt(g.p_right * (1 - g.p_right) / g.n)
    return g


def event_aligned_counts(
    spike_times: np.ndarray,
    event_times: np.ndarray,
    window: tuple[float, float] = (-0.5, 1.0),
    bin_size: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Spike counts in bins around each event.

    ``spike_times`` must be sorted. Events that are NaN give rows of NaN.
    Returns ``(bin_centers, counts)`` with ``counts`` shaped ``(n_events, n_bins)``.
    """
    edges = np.arange(window[0], window[1] + bin_size / 2, bin_size)
    events = np.asarray(event_times, dtype=float)
    valid = np.isfinite(events)
    # searchsorted on every (event + edge) gives cumulative counts; their differences are bin counts
    idx = np.searchsorted(spike_times, events[valid, None] + edges[None, :])
    counts = np.full((len(events), len(edges) - 1), np.nan)
    counts[valid] = np.diff(idx, axis=1)
    return edges[:-1] + bin_size / 2, counts


def psth(
    spike_times: np.ndarray,
    event_times: np.ndarray,
    window: tuple[float, float] = (-0.5, 1.0),
    bin_size: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean firing rate (Hz) around events, with its standard error. Returns (t, mean, sem)."""
    t, counts = event_aligned_counts(spike_times, event_times, window, bin_size)
    rates = counts[np.isfinite(counts[:, 0])] / bin_size
    if len(rates) == 0:
        nan = np.full_like(t, np.nan)
        return t, nan, nan
    sem = rates.std(axis=0, ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else np.zeros_like(t)
    return t, rates.mean(axis=0), sem


def raster(
    spike_times: np.ndarray,
    event_times: np.ndarray,
    window: tuple[float, float] = (-0.5, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Spike times relative to each event, for raster plots.

    Returns ``(rel_times, row)`` where ``row`` is the position of the event in ``event_times``.
    """
    events = np.asarray(event_times, dtype=float)
    lo = np.searchsorted(spike_times, events + window[0])
    hi = np.searchsorted(spike_times, events + window[1])
    rel, rows = [], []
    for i, (a, b, e) in enumerate(zip(lo, hi, events)):
        if np.isfinite(e) and b > a:
            rel.append(spike_times[a:b] - e)
            rows.append(np.full(b - a, i))
    if not rel:
        return np.empty(0), np.empty(0, dtype=int)
    return np.concatenate(rel), np.concatenate(rows)


def bin_spikes(
    times: np.ndarray,
    units: np.ndarray,
    n_units: int,
    t_start: float,
    t_stop: float,
    bin_size: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Population spike-count matrix ``(n_units, n_bins)`` from flattened spikes.

    ``units`` holds a 0..n_units-1 row label per spike (remap first if needed).
    Returns ``(bin_starts, counts)``.
    """
    edges = np.arange(t_start, t_stop + bin_size / 2, bin_size)
    counts, _, _ = np.histogram2d(units, times, bins=[np.arange(n_units + 1) - 0.5, edges])
    return edges[:-1], counts
