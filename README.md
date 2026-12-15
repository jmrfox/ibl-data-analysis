# ibl-data-analysis

Viewing and analysing International Brain Laboratory (IBL) data downloaded from DANDI, starting with
the Brain Wide Map processed sessions (dandiset **000409**). Plots use
[fastplotlib](https://github.com/fastplotlib/fastplotlib) (GPU-rendered, fast with millions of points)
inside [marimo](https://marimo.io) notebooks (reactive: moving a control re-runs only the cells that
depend on it).

## Setup

```powershell
uv sync
```

The data is expected under `F:\Data\DANDI\000409\sub-*\*.nwb` (see `F:\Data\DANDI\README.md` for what
each file contains). To use another location, set `IBL_DANDI_ROOT` to the folder that contains `000409`.

## Use

List the sessions on disk, with unit and trial counts:

```powershell
uv run ibl-data-analysis
```

Open the interactive explorer (session summary, psychometric curves, spikes along the probe, single
units aligned to task events):

```powershell
uv run marimo edit notebooks/bwm_explorer.py
```

Or as a read-only app with the code hidden:

```powershell
uv run marimo run notebooks/bwm_explorer.py
```

From Python:

```python
from ibl_data_analysis import Session, psychometric, psth

with Session.from_subject("KS046") as s:
    s.trials          # one row per trial, plus choice / signed_contrast / correct / reaction_time
    s.units           # one row per unit, with good flag and brain region (Allen, Beryl, Cosmos)
    s.electrodes      # all channels with regions and bregma coordinates
    s.spike_times(12) # one unit's spike times
    s.spikes(t_start=600, t_stop=630)  # all spikes in a window, with amplitudes and depths
    s.wheel()         # 1 kHz wheel position and velocity
    psychometric(s.trials)
```

## Layout

| Path | What it is |
|---|---|
| `src/ibl_data_analysis/bwm.py` | `Session` loader for 000409 NWB files (reads HDF5 directly; opening is instant) |
| `src/ibl_data_analysis/analysis.py` | Psychometric curves, event-aligned spike counts, PSTHs, rasters, binning |
| `notebooks/bwm_explorer.py` | marimo + fastplotlib explorer |
| `tests/` | Checks against the local data (skipped if the data drive is missing) |

## Notes on the data

- **Choice direction.** A clockwise wheel turn is rewarded for left-side stimuli in all 13 sessions,
  so `choice == "left"` means clockwise. `signed_contrast` is negative for left stimuli.
- **Good units.** `units.good` is `ibl_quality_score == 1`, the Brain Wide Map single-unit standard.
- **Memory.** Spike arrays are compressed in large chunks, so the loader reads each one whole on first
  use (about 1 second and roughly 260 MB per array for a 30-million-spike session) instead of unit by
  unit, which took minutes.
- `Session.open_pynwb()` gives the full pynwb object when you need something not wrapped here
  (pose estimation, pupil, passive-protocol tables). It takes about 10 seconds to open.
