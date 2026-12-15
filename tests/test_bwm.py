"""Checks against the local 000409 files. Skipped when the data drive isn't available."""

import numpy as np
import pytest

from ibl_data_analysis import (
    Session,
    event_aligned_counts,
    list_sessions,
    psth,
    psychometric,
    raster,
    region_spans,
)

SESSIONS = list_sessions()
pytestmark = pytest.mark.skipif(SESSIONS.empty, reason="BWM data not found (set IBL_DANDI_ROOT)")


@pytest.fixture(scope="module")
def session():
    # CSHL053: one probe, an expert mouse with a clear block effect
    with Session.from_subject("CSHL053") as s:
        yield s


def test_all_sessions_found():
    assert len(SESSIONS) == 13


def test_trials_derived_columns(session):
    t = session.trials
    assert set(t.choice.unique()) <= {"left", "right", "none"}
    # rewarded trials: the choice side equals the stimulus side
    rewarded = t[t.correct & (t.choice != "none")]
    assert (rewarded.choice == rewarded.gabor_stimulus_side).all()
    assert not (np.signbit(t.signed_contrast) & (t.signed_contrast == 0)).any()  # no -0.0


def test_block_prior_shifts_choices(session):
    p = psychometric(session.trials).pivot(
        index="signed_contrast", columns="probability_left", values="p_right"
    )
    # more rightward choices at 0% contrast in right-biased blocks (P(left) = 0.2)
    assert p.loc[0.0, 0.2] > p.loc[0.0, 0.8]


def test_units_have_regions(session):
    u = session.units
    assert len(u) == session.n_units
    assert u.good.sum() > 0
    assert u.beryl.notna().all() and u.cosmos.notna().all()


def test_spikes_window_matches_single_unit(session):
    unit = int(session.units.index[session.units.good][0])
    t0, t1 = 500.0, 560.0
    batch = session.spikes([unit], t0, t1)
    st = session.spike_times(unit)
    expected = st[(st >= t0) & (st < t1)]
    np.testing.assert_array_equal(batch.times, expected)
    assert np.all(np.diff(batch.times) >= 0)
    assert len(batch.amplitudes_uV) == len(batch.depths_um) == len(batch.times)


def test_region_spans_cover_probe(session):
    spans = region_spans(session.electrodes)
    assert spans.n_channels.sum() == len(session.electrodes)


def test_peri_event_helpers():
    spikes = np.array([0.1, 0.2, 1.05, 1.1, 2.4])
    events = np.array([1.0, np.nan, 2.0])
    t, counts = event_aligned_counts(spikes, events, window=(-0.5, 0.5), bin_size=0.5)
    np.testing.assert_allclose(t, [-0.25, 0.25])
    np.testing.assert_array_equal(counts[0], [0, 2])
    assert np.isnan(counts[1]).all()
    np.testing.assert_array_equal(counts[2], [0, 1])

    rel, rows = raster(spikes, events, window=(-0.5, 0.5))
    np.testing.assert_allclose(rel, [0.05, 0.1, 0.4])
    assert list(rows) == [0, 0, 2]

    _, mean, _ = psth(spikes, events, window=(-0.5, 0.5), bin_size=0.5)
    np.testing.assert_allclose(mean, [0, 3])  # (2 + 1) spikes / 2 events / 0.5 s
