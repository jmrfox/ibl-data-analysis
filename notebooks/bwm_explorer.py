import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="IBL Brain Wide Map explorer")


@app.cell
def _():
    # Inside marimo, fastplotlib draws to an anywidget canvas that marimo displays directly.
    import warnings

    import fastplotlib as fpl
    import marimo as mo
    import numpy as np
    import pandas as pd

    from ibl_data_analysis import Session, list_sessions, psth, psychometric, raster, region_spans

    warnings.filterwarnings("ignore", message="casting float64 array to float32")
    # On import, fastplotlib prints a GPU table and rendercanvas shows an ipywidgets log
    # panel that marimo can't display ("Jupyter widgets are not supported"). Hide both.
    mo.output.clear()
    return Session, fpl, list_sessions, mo, np, pd, psth, psychometric, raster, region_spans


@app.cell
def _(mo):
    mo.md("""
    # IBL Brain Wide Map explorer (DANDI 000409)

    Pick a session, then look at the mouse's behaviour, the spikes recorded along each probe,
    and single units aligned to task events. All plots are fastplotlib canvases:
    **scroll to zoom, drag to pan, right-click for options.**
    """)
    return


@app.cell
def _(list_sessions, mo):
    sessions = list_sessions()
    session_picker = mo.ui.dropdown(
        options={f"{r.subject}  ·  {r.lab}": str(r.path) for r in sessions.itertuples()},
        value=f"{sessions.subject.iloc[0]}  ·  {sessions.lab.iloc[0]}",
        label="Session",
    )
    session_picker
    return (session_picker,)


@app.cell
def _(Session, mo, session_picker):
    session = Session(session_picker.value)
    _meta, _units, _trials = session.metadata, session.units, session.trials
    _good = _units[_units.good]
    _regions = ", ".join(
        f"{name} ({n})"
        for name, n in _good.beryl.value_counts().items()
        if name not in ("root", "void")
    )
    mo.md(f"""
    **{_meta["subject"]}** · {_meta["institution"]} · {_meta["session_start"]:%Y-%m-%d} ·
    sex {_meta["sex"]} · probes: {", ".join(_meta["probes"])}

    | Trials | Correct | Units | Good units | Video signals |
    |---|---|---|---|---|
    | {len(_trials)} | {_trials.correct.mean():.0%} | {len(_units)} | {len(_good)} | {"yes" if session.has_video else "no"} |

    **Good units by region (Beryl):** {_regions or "none"}
    """)
    return (session,)


@app.cell
def _(mo):
    mo.md("""
    ## Behaviour
    Left: percent of rightward choices at each contrast (negative = stimulus on the left), one curve
    per block prior. Right: each trial's choice (up = right, down = left; green = rewarded, red =
    error) with the block prior as a line (up = right-biased block).
    """)
    return


@app.cell
def _(fpl, np, psychometric, session):
    _block_colors = {0.2: "#ff8c1a", 0.5: "#9a9a9a", 0.8: "#2f7fd6"}
    fig_behaviour = fpl.Figure(
        shape=(1, 2), size=(1100, 340), names=[["% rightward choices", "Trial history"]]
    )
    _psy = psychometric(session.trials)
    _ax = fig_behaviour[0, 0]
    for _pleft, _grp in _psy.groupby("probability_left"):
        _xy = np.column_stack([_grp.signed_contrast, 100 * _grp.p_right])
        _c = _block_colors.get(round(_pleft, 1), "w")
        _ax.add_line(_xy, colors=_c, thickness=2)
        _ax.add_scatter(_xy, colors=_c, sizes=8)
    _ax.axes.x.label.set_text("signed contrast (%)")

    _t = session.trials
    _hist = fig_behaviour[0, 1]
    _trial_no = np.arange(len(_t))
    _prior = np.column_stack([_trial_no, 1 - 2 * _t.probability_left.to_numpy()])
    _hist.add_line(_prior, colors="#bbbbbb", thickness=2)
    _made = (_t.choice != "none").to_numpy()
    _y = np.where(_t.choice == "right", 1.0, -1.0)
    _y = _y + np.random.default_rng(0).uniform(-0.15, 0.15, len(_y))  # jitter so dots don't stack
    _colors = np.where(_t.correct.to_numpy()[:, None], [[0.2, 0.8, 0.3, 1]], [[0.9, 0.25, 0.25, 1]])
    _hist.add_scatter(
        np.column_stack([_trial_no, _y])[_made], colors=_colors[_made], sizes=4, edge_width=0
    )
    _hist.axes.x.label.set_text("trial")
    for _sp in fig_behaviour:
        _sp.camera.maintain_aspect = False
    fig_behaviour.show()
    return


@app.cell
def _(mo, session):
    mo.md("## Units")
    _units = session.units
    good_only = mo.ui.checkbox(value=True, label="Good units only (IBL quality score = 1)")
    probe_picker = mo.ui.dropdown(
        options=["All probes", *sorted(_units.probe_name.unique())],
        value="All probes",
        label="Probe",
    )
    _cosmos = sorted(r for r in _units.cosmos.unique() if r not in ("root", "void"))
    region_picker = mo.ui.multiselect(options=_cosmos, label="Brain divisions (Cosmos)")
    mo.hstack([good_only, probe_picker, region_picker], justify="start", gap=2)
    return good_only, probe_picker, region_picker


@app.cell
def _(good_only, mo, probe_picker, region_picker, session):
    _u = session.units
    _mask = _u.firing_rate >= 0
    if good_only.value:
        _mask &= _u.good
    if probe_picker.value != "All probes":
        _mask &= _u.probe_name == probe_picker.value
    if region_picker.value:
        _mask &= _u.cosmos.isin(region_picker.value)
    selected_units = _u[_mask]
    unit_table = mo.ui.table(
        selected_units[
            [
                "probe_name",
                "region",
                "beryl",
                "cosmos",
                "depth_um",
                "firing_rate",
                "spike_count",
                "ibl_quality_score",
            ]
        ]
        .round(2)
        .rename_axis("unit"),
        selection="single",
        page_size=8,
        label=f"{len(selected_units)} units. Select a row to see that unit below.",
    )
    unit_table
    return selected_units, unit_table


@app.cell
def _(mo, session):
    mo.md("""
    ## Spikes along the probe
    Every spike of the units listed above in a time window: x is time, y is the spike's distance
    from the probe tip (each extra probe is shifted up by 4 mm), colour is amplitude.
    Vertical lines: stimulus onsets (white) and feedback (green = reward, red = error).
    """)
    _end = float(session.epochs.stop_time.max())
    window_start = mo.ui.slider(
        start=0,
        stop=int(_end),
        step=5,
        value=min(600, int(_end) - 60),
        label="Window start (s)",
        full_width=True,
        debounce=True,
        show_value=True,
    )
    window_len = mo.ui.dropdown(options=["10", "30", "60", "120"], value="30", label="Length (s)")
    mo.hstack([window_start, window_len], widths=[4, 1])
    return window_len, window_start


@app.cell
def _(fpl, session):
    # created once per session; the next cell swaps its contents when controls change
    fig_drift = fpl.Figure(size=(1100, 520), names=[["Spikes by depth along the probe"]])
    fig_drift[0, 0].camera.maintain_aspect = False
    fig_drift.show()
    return (fig_drift,)


@app.cell
def _(fig_drift, np, region_spans, selected_units, session, window_len, window_start):
    _PROBE_OFFSET_UM = 4000
    _t0 = float(window_start.value)
    _t1 = _t0 + float(window_len.value)
    _probes = sorted(session.units.probe_name.unique())
    _probe_index = {p: i for i, p in enumerate(_probes)}
    _unit_offset = session.units.probe_name.map(_probe_index).to_numpy() * _PROBE_OFFSET_UM

    _sp = fig_drift[0, 0]
    _sp.clear()
    _batch = session.spikes(selected_units.index.to_numpy(), _t0, _t1)
    if len(_batch.times):
        _y = _batch.depths_um + _unit_offset[_batch.units]
        _sp.add_scatter(
            np.column_stack([_batch.times, _y]),
            cmap="magma",
            cmap_transform=np.log10(np.clip(_batch.amplitudes_uV, 10, None)),
            sizes=2,
            edge_width=0,
            mode="simple",
        )

    # trial events in the window, drawn as one line with NaN gaps between segments
    def _vlines(times, y_max):
        times = times[(times >= _t0) & (times < _t1)]
        xy = np.full((len(times) * 3, 2), np.nan)
        xy[0::3, 0] = xy[1::3, 0] = times
        xy[0::3, 1], xy[1::3, 1] = 0, y_max
        return xy

    _ymax = _PROBE_OFFSET_UM * len(_probes)
    _tr = session.trials
    _stim = _vlines(_tr.gabor_stimulus_onset_time.to_numpy(), _ymax)
    _rew = _vlines(_tr.feedback_time[_tr.correct].to_numpy(), _ymax)
    _err = _vlines(_tr.feedback_time[~_tr.correct].to_numpy(), _ymax)
    for _xy, _c in ((_stim, "#ffffff80"), (_rew, "#33cc55c0"), (_err, "#ee4444c0")):
        if len(_xy):
            _sp.add_line(_xy, colors=_c, thickness=1)

    # Beryl region labels along each probe, at the left edge of the window
    for _span in region_spans(session.electrodes).itertuples():
        if _span.region in ("root", "void"):
            continue
        _sp.add_text(
            _span.region,
            font_size=12,
            face_color="#9fd3ff",
            anchor="middle-right",
            offset=(_t0, _span.mid_um + _probe_index[_span.probe_name] * _PROBE_OFFSET_UM, 0),
        )

    _sp.axes.x.label.set_text("time (s)")
    _sp.axes.y.label.set_text("depth from tip (µm)")
    _sp.auto_scale(maintain_aspect=False)
    return


@app.cell
def _(mo):
    mo.md("## One unit, aligned to a task event")
    event_picker = mo.ui.dropdown(
        options={
            "Stimulus onset": "gabor_stimulus_onset_time",
            "First wheel movement": "wheel_movement_onset_time",
            "Feedback": "feedback_time",
        },
        value="Stimulus onset",
        label="Align to",
    )
    split_picker = mo.ui.dropdown(
        options={
            "Stimulus side": "gabor_stimulus_side",
            "Choice": "choice",
            "Outcome": "correct",
            "Block": "block_type",
        },
        value="Stimulus side",
        label="Split trials by",
    )
    window_picker = mo.ui.range_slider(
        start=-1.0, stop=2.0, step=0.1, value=[-0.5, 1.0], label="Window (s)", show_value=True
    )
    mo.hstack([event_picker, split_picker, window_picker], justify="start", gap=2)
    return event_picker, split_picker, window_picker


@app.cell
def _(fpl, session):
    fig_unit = fpl.Figure(
        shape=(2, 1),
        size=(1100, 620),
        names=[["Raster (one row per trial)"], ["Mean rate (Hz)"]],
    )
    for _s in fig_unit:
        _s.camera.maintain_aspect = False
    fig_unit.show()
    return (fig_unit,)


@app.cell
def _(
    event_picker,
    fig_unit,
    mo,
    np,
    pd,
    psth,
    raster,
    selected_units,
    session,
    split_picker,
    unit_table,
    window_picker,
):
    _palette = ["#2f7fd6", "#ff8c1a", "#33cc55", "#ee4444", "#b07cff"]
    _picked = unit_table.value
    if isinstance(_picked, pd.DataFrame) and len(_picked):
        _unit = int(_picked.index[0])
    elif len(selected_units):
        _unit = int(selected_units.index[0])
    else:
        _unit = None

    _raster_ax, _psth_ax = fig_unit[0, 0], fig_unit[1, 0]
    _raster_ax.clear()
    _psth_ax.clear()
    _legend = []
    _rate_max = 1.0
    if _unit is not None:
        _st = session.spike_times(_unit)
        _tr = session.trials
        _ev = _tr[event_picker.value].to_numpy()
        _win = tuple(window_picker.value)
        _cond = _tr[split_picker.value].astype(str).to_numpy()
        _row0 = 0
        for _k, _level in enumerate(sorted(set(_cond))):
            _c = _palette[_k % len(_palette)]
            _ev_level = _ev[_cond == _level]
            _ev_level = _ev_level[np.isfinite(_ev_level)]
            _rel, _rows = raster(_st, _ev_level, _win)
            if len(_rel):
                _raster_ax.add_scatter(
                    np.column_stack([_rel, _rows + _row0]),
                    colors=_c,
                    sizes=2,
                    edge_width=0,
                    mode="simple",
                )
            _row0 += len(_ev_level)
            _t, _m, _e = psth(_st, _ev_level, _win, bin_size=0.02)
            if np.isfinite(_m).any():
                _rate_max = max(_rate_max, float(np.nanmax(_m + _e)))
                _psth_ax.add_line(np.column_stack([_t, _m]), colors=_c, thickness=2.5)
                _psth_ax.add_line(np.column_stack([_t, _m + _e]), colors=_c, thickness=1, alpha=0.4)
                _psth_ax.add_line(np.column_stack([_t, _m - _e]), colors=_c, thickness=1, alpha=0.4)
            _legend.append(f"<span style='color:{_c}'>■</span> {_level} ({len(_ev_level)} trials)")
        for _ax, _top in ((_raster_ax, _row0), (_psth_ax, _rate_max)):
            _ax.add_line(
                np.array([[0, 0], [0, _top]], dtype=float), colors="#ffffff60", thickness=1
            )
            _ax.auto_scale(maintain_aspect=False)
        _psth_ax.axes.x.label.set_text("time from event (s)")

    if _unit is None:
        _info = "No units match the filters above."
    else:
        _r = session.units.loc[_unit]
        _info = (
            f"**Unit {_unit}** · {_r.probe_name} · {_r.region} ({_r.cosmos}) · "
            f"{_r.depth_um:.0f} µm from tip · {_r.firing_rate:.1f} Hz · quality {_r.ibl_quality_score:.2f}"
            f"<br>{' &nbsp; '.join(_legend)}"
        )
    mo.md(_info)
    return


if __name__ == "__main__":
    app.run()
