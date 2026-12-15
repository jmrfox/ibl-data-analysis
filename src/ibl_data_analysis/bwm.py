"""Load IBL Brain Wide Map sessions (DANDI 000409) from local NWB files.

Reads the HDF5 file directly with h5py instead of building the full pynwb object tree.
That makes opening a session instant and keeps large arrays (tens of millions of spikes,
1 kHz wheel traces) on disk until they are asked for. Use :meth:`Session.open_pynwb` when
you need the complete pynwb ``NWBFile``.

Conventions added on top of the NWB columns
-------------------------------------------
* ``choice`` is ``"left"``, ``"right"`` or ``"none"``. A clockwise wheel turn is rewarded
  for left-side stimuli in every session of this dataset, so clockwise means "chose left".
* ``signed_contrast`` is in percent, negative for left stimuli and positive for right ones
  (the usual IBL plotting convention).
* Unit regions come from the electrode with the largest waveform (``max_electrode``), looked
  up in ``general/localization/ElectrodesIBLBregma``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

import h5py
import numpy as np
import pandas as pd

from .paths import bwm_root

_FILENAME_RE = re.compile(r"sub-(?P<subject>.+?)_ses-(?P<eid>[0-9a-f-]{36})_desc-processed")

# Lab of each subject on the drive (from the subject naming scheme), for readable labels.
_LAB_BY_PREFIX = {
    "NYU": "NYU (Angelaki)",
    "CSHL": "CSHL (Churchland)",
    "CSH-ZAD": "CSH (Zador)",
    "MFD": "MFD (Dan)",
    "UCLA": "UCLA (Churchland)",
    "KS": "KS (Svoboda)",
    "DY": "DY (Dan)",
    "PL": "PL (Pouget)",
    "ZFM": "ZFM (Mainen)",
    "ZM": "ZM (Mainen)",
    "SWC": "SWC (Hofer / Mrsic-Flogel)",
    "ibl-witten": "Witten (Princeton)",
    "NR": "NR (Steinmetz)",
}

# Trial event columns, in task order.
TRIAL_EVENTS = [
    "start_time",
    "gabor_stimulus_onset_time",
    "auditory_cue_time",
    "wheel_movement_onset_time",
    "choice_registration_time",
    "feedback_time",
    "gabor_stimulus_offset_time",
    "stop_time",
]


def _lab_for(subject: str) -> str:
    for prefix in sorted(_LAB_BY_PREFIX, key=len, reverse=True):
        if subject.startswith(prefix):
            return _LAB_BY_PREFIX[prefix]
    return "unknown"


def list_sessions(root: str | Path | None = None) -> pd.DataFrame:
    """Table of the processed BWM session files found under ``root`` (default: 000409 folder)."""
    root = Path(root) if root is not None else bwm_root()
    rows = []
    for path in sorted(root.glob("sub-*/*desc-processed_behavior+ecephys.nwb")):
        m = _FILENAME_RE.search(path.name)
        if not m:
            continue
        rows.append(
            {
                "subject": m["subject"],
                "lab": _lab_for(m["subject"]),
                "eid": m["eid"],
                "size_gb": round(path.stat().st_size / 1e9, 2),
                "path": path,
            }
        )
    return pd.DataFrame(rows, columns=["subject", "lab", "eid", "size_gb", "path"])


def _decode(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind in ("O", "S"):
        return np.array([v.decode() if isinstance(v, bytes) else v for v in values], dtype=object)
    return values


def read_table(group: h5py.Group, skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read the 1-D, non-ragged columns of an NWB DynamicTable into a DataFrame.

    Ragged columns (those with a ``<name>_index`` companion), multi-dimensional columns
    (e.g. ``waveform_mean``) and object references are left out.
    """
    names = list(group.attrs.get("colnames", []))
    names = [n.decode() if isinstance(n, bytes) else n for n in names]
    if not names:
        names = [k for k in group if k != "id"]
    data = {}
    for name in names:
        if name in skip or name not in group or f"{name}_index" in group:
            continue
        ds = group[name]
        if not isinstance(ds, h5py.Dataset) or ds.ndim != 1 or ds.dtype.kind == "O" and _is_ref(ds):
            continue
        data[name] = _decode(ds[:])
    df = pd.DataFrame(data)
    if "id" in group:
        df.insert(0, "id", group["id"][:])
    return df


def _is_ref(ds: h5py.Dataset) -> bool:
    return h5py.check_dtype(ref=ds.dtype) is not None


def region_spans(electrodes: pd.DataFrame, level: str = "beryl") -> pd.DataFrame:
    """Contiguous stretches of a probe that sit in one brain region.

    A region the probe passes through twice gives two rows. Depths are ``rel_y`` (um from
    the tip). Returns columns ``probe_name, region, start_um, stop_um, mid_um, n_channels``.
    """
    rows = []
    for probe, el in electrodes.groupby("probe_name"):
        # two channels share each depth on a Neuropixels 1.0 probe; take one label per depth
        by_depth = el.groupby("rel_y")[level].first().sort_index()
        depths, labels = by_depth.index.to_numpy(), by_depth.to_numpy()
        run_starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
        run_stops = np.r_[run_starts[1:], len(labels)]
        for a, b in zip(run_starts, run_stops):
            rows.append(
                {
                    "probe_name": probe,
                    "region": labels[a],
                    "start_um": depths[a],
                    "stop_um": depths[b - 1],
                    "mid_um": (depths[a] + depths[b - 1]) / 2,
                    "n_channels": int((el.rel_y.between(depths[a], depths[b - 1])).sum()),
                }
            )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class SpikeBatch:
    """Spikes from several units, flattened and sorted by time."""

    times: np.ndarray  # seconds
    units: np.ndarray  # row index into Session.units
    amplitudes_uV: np.ndarray
    depths_um: np.ndarray  # distance from probe tip


class Session:
    """One processed Brain Wide Map session.

    Use as a context manager, or call :meth:`close` when done::

        with Session.from_subject("KS046") as s:
            s.trials.head()
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = h5py.File(self.path, "r")
        m = _FILENAME_RE.search(self.path.name)
        self.subject = m["subject"] if m else self._str("general/subject/subject_id")
        self.eid = m["eid"] if m else ""

    @classmethod
    def from_subject(cls, subject: str, root: str | Path | None = None) -> Session:
        sessions = list_sessions(root)
        match = sessions[sessions.subject == subject]
        if match.empty:
            raise KeyError(
                f"No session for subject {subject!r}. Have: {', '.join(sessions.subject)}"
            )
        return cls(match.path.iloc[0])

    # ----------------------------------------------------------------- housekeeping
    def close(self) -> None:
        if self._f:
            self._f.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Session({self.subject}, {self.eid[:8]}, {self.n_units} units, {len(self.trials)} trials)"

    @property
    def h5(self) -> h5py.File:
        """The raw open HDF5 file, for anything not wrapped here."""
        return self._f

    def open_pynwb(self):
        """Open the same file with pynwb (slow: ~10 s). Caller should close the returned io."""
        from pynwb import NWBHDF5IO

        io = NWBHDF5IO(str(self.path), "r", load_namespaces=True)
        return io, io.read()

    def _str(self, key: str) -> str:
        if key not in self._f:
            return ""
        v = self._f[key][()]
        return v.decode() if isinstance(v, bytes) else str(v)

    # ----------------------------------------------------------------- metadata
    @cached_property
    def metadata(self) -> dict:
        return {
            "subject": self.subject,
            "eid": self.eid,
            "lab": self._str("general/lab"),
            "institution": self._str("general/institution"),
            "session_start": pd.Timestamp(self._str("session_start_time")),
            "sex": self._str("general/subject/sex"),
            "date_of_birth": self._str("general/subject/date_of_birth"),
            "probes": sorted(self.units.probe_name.unique()),
        }

    @cached_property
    def epochs(self) -> pd.DataFrame:
        """Task and passive epoch boundaries (seconds)."""
        return read_table(self._f["intervals/epochs"])

    # ----------------------------------------------------------------- behaviour
    @cached_property
    def trials(self) -> pd.DataFrame:
        """One row per trial, plus derived ``choice``, ``signed_contrast``, ``correct``,
        ``reaction_time`` (stim onset to first movement) and ``response_time``
        (stim onset to choice registration)."""
        t = read_table(self._f["intervals/trials"])
        side = t.gabor_stimulus_side.astype(str)
        wheel = t.mouse_wheel_choice.astype(str)
        t["choice"] = np.select(
            [wheel == "clockwise", wheel == "counter_clockwise"], ["left", "right"], "none"
        )
        # "+ 0.0" turns -0.0 (left-side 0% trials) into 0.0 so it prints and groups cleanly
        t["signed_contrast"] = np.where(side == "left", -1, 1) * t.gabor_stimulus_contrast + 0.0
        t["correct"] = t.is_mouse_rewarded.astype(bool)
        t["reaction_time"] = t.wheel_movement_onset_time - t.gabor_stimulus_onset_time
        t["response_time"] = t.choice_registration_time - t.gabor_stimulus_onset_time
        return t

    def wheel(self, smoothed: bool = True) -> pd.DataFrame:
        """Wheel position (radians). Smoothed: 1 kHz with velocity; raw: irregular samples."""
        g = self._f["processing/wheel"]
        if smoothed:
            pos = g["WheelPositionSmoothed"]
            t0 = float(pos["starting_time"][()])
            rate = float(pos["starting_time"].attrs["rate"])
            data = pos["data"][:]
            return pd.DataFrame(
                {
                    "time": t0 + np.arange(len(data)) / rate,
                    "position": data,
                    "velocity": g["WheelVelocitySmoothed/data"][:],
                }
            )
        raw = g["WheelPosition"]
        return pd.DataFrame({"time": raw["timestamps"][:], "position": raw["data"][:]})

    @cached_property
    def wheel_movements(self) -> pd.DataFrame:
        return read_table(self._f["processing/wheel/WheelMovementIntervals"])

    @cached_property
    def lick_times(self) -> np.ndarray:
        return self._f["processing/lick_times/EventsLickTimes/timestamps"][:]

    @property
    def has_video(self) -> bool:
        """Whether pose, pupil and motion-energy signals are present (missing in 2 sessions)."""
        return "pose_estimation" in self._f["processing"]

    # ----------------------------------------------------------------- probes & units
    @cached_property
    def electrodes(self) -> pd.DataFrame:
        """All channels of all probes, with brain regions and bregma-relative coordinates (um)."""
        el = read_table(self._f["general/extracellular_ephys/electrodes"], skip=("group",))
        loc = read_table(self._f["general/localization/ElectrodesIBLBregma"])
        loc = loc.set_index("localized_entity")[
            ["brain_region", "beryl_location", "cosmos_location", "x", "y", "z"]
        ].rename(columns={"x": "ap_um", "y": "ml_um", "z": "dv_um"})
        el = el.drop(columns=[c for c in ("x", "y", "z") if c in el]).join(loc)
        return el.rename(columns={"beryl_location": "beryl", "cosmos_location": "cosmos"})

    @cached_property
    def units(self) -> pd.DataFrame:
        """One row per sorted unit (row position = unit index used everywhere in this class).

        Adds ``good`` (``ibl_quality_score == 1``, the BWM single-unit standard), ``region``
        (full Allen acronym), ``beryl``, ``cosmos`` and ``depth_um`` (distance from probe tip).
        """
        u = read_table(self._f["units"], skip=("electrodes",))
        el = self.electrodes
        idx = u.max_electrode.to_numpy()
        u["region"] = el.brain_region.to_numpy()[idx]
        u["beryl"] = el.beryl.to_numpy()[idx]
        u["cosmos"] = el.cosmos.to_numpy()[idx]
        u["depth_um"] = u.distance_from_probe_tip_um
        u["good"] = np.isclose(u.ibl_quality_score, 1.0)
        return u

    @property
    def n_units(self) -> int:
        return len(self._f["units/id"])

    # Spike arrays are stored flat (all of unit 0, then unit 1, ...) and gzip-compressed in
    # 1.25M-value chunks. Reading unit by unit decompresses the same chunks again and again
    # (minutes per session); reading a whole array takes ~1 s. So each array is read once,
    # on first use, and kept in memory (~260 MB per array for a 30M-spike session).
    @cached_property
    def _spike_bounds(self) -> np.ndarray:
        idx = self._f["units/spike_times_index"][:].astype(np.int64)
        return np.concatenate([[0], idx])

    @cached_property
    def _all_spike_times(self) -> np.ndarray:
        return self._f["units/spike_times"][:]

    @cached_property
    def _all_spike_amplitudes(self) -> np.ndarray:
        return self._f["units/spike_amplitudes_uV"][:]

    @cached_property
    def _all_spike_depths(self) -> np.ndarray:
        return self._f["units/spike_distances_from_probe_tip_um"][:]

    def spike_times(self, unit: int) -> np.ndarray:
        """Sorted spike times (s) of one unit, by row index into :attr:`units`."""
        b = self._spike_bounds
        return self._all_spike_times[b[unit] : b[unit + 1]]

    def waveform(self, unit: int) -> np.ndarray:
        """Mean waveform, (128 channels x 40 samples) around the unit's peak channel."""
        return self._f["units/waveform_mean"][unit]

    def spikes(
        self,
        units: np.ndarray | list[int] | None = None,
        t_start: float = -np.inf,
        t_stop: float = np.inf,
    ) -> SpikeBatch:
        """Spikes of the given units (default: all) within ``[t_start, t_stop)``, time-sorted."""
        t_all = self._all_spike_times
        idx = np.flatnonzero((t_all >= t_start) & (t_all < t_stop))
        unit_of = np.searchsorted(self._spike_bounds, idx, side="right") - 1
        if units is not None:
            keep = np.isin(unit_of, np.asarray(units, dtype=int))
            idx, unit_of = idx[keep], unit_of[keep]
        order = np.argsort(t_all[idx], kind="stable")
        idx, unit_of = idx[order], unit_of[order]
        return SpikeBatch(
            t_all[idx], unit_of, self._all_spike_amplitudes[idx], self._all_spike_depths[idx]
        )
