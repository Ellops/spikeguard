from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reference import ema_ref, rolling_rms_ref, zscore_ref

import spikeguard as sg

# Sensor-like samples: mostly ordinary values, with gaps and the odd huge spike.
samples = st.lists(
    st.one_of(
        st.floats(-1e3, 1e3),
        st.floats(-1e3, 1e3),
        st.floats(-1e3, 1e3),
        st.floats(-1e7, 1e7),
        st.sampled_from([math.nan, math.inf, -math.inf]),
    ),
    max_size=400,
)
alphas = st.floats(1e-3, 1.0, exclude_min=False)


def close(a, b) -> None:
    np.testing.assert_allclose(np.asarray(a), np.asarray(b, dtype=float), rtol=1e-9, atol=1e-9, equal_nan=True)


# --- agreement with the plain-Python reference -------------------------------


@given(samples, alphas)
def test_ema_matches_reference(xs, alpha):
    close(sg.ema(xs, alpha), ema_ref(xs, alpha))


@given(samples, st.integers(1, 50), st.data())
def test_rolling_rms_matches_reference(xs, window, data):
    min_periods = data.draw(st.integers(1, window))
    close(sg.rolling_rms(xs, window, min_periods), rolling_rms_ref(xs, window, min_periods))


@given(
    samples,
    st.floats(0.5, 6.0),
    st.integers(2, 40),
    st.booleans(),
    st.one_of(st.none(), st.integers(1, 10)),
)
@settings(max_examples=300)
def test_zscore_matches_reference_exactly(xs, threshold, warmup, learn, relearn):
    kw = dict(threshold=threshold, warmup=warmup, learn_anomalies=learn, relearn_after=relearn)
    z, flags = sg.zscore(xs, **kw)
    z_ref, flags_ref = zscore_ref(xs, **kw)
    # Same operations in the same order: the scores agree to the last bit.
    np.testing.assert_array_equal(z, np.asarray(z_ref, dtype=float))
    np.testing.assert_array_equal(flags, np.asarray(flags_ref, dtype=bool))


# --- streaming in chunks gives the same answer as one big call ---------------


@given(samples, st.lists(st.integers(0, 400), max_size=6))
def test_chunked_streaming_equals_batch(xs, cuts):
    x = np.asarray(xs, dtype=float)
    bounds = sorted({0, len(x), *[c for c in cuts if c <= len(x)]})
    chunks = [x[a:b] for a, b in zip(bounds, bounds[1:])]

    e, r, d = sg.Ema(0.3), sg.RollingRms(7, 3), sg.ZScoreDetector(warmup=5)
    ema_out = np.concatenate([e.update_many(c) for c in chunks] or [np.empty(0)])
    rms_out = np.concatenate([r.update_many(c) for c in chunks] or [np.empty(0)])
    zs, fs = zip(*[d.update_many(c) for c in chunks]) if chunks else ((np.empty(0),), (np.empty(0, bool),))

    close(ema_out, sg.ema(x, 0.3))
    close(rms_out, sg.rolling_rms(x, 7, 3))
    z_batch, f_batch = sg.zscore(x, warmup=5)
    np.testing.assert_array_equal(np.concatenate(zs), z_batch)
    np.testing.assert_array_equal(np.concatenate(fs), f_batch)


def test_scalar_updates_equal_batch():
    x = np.random.default_rng(0).normal(size=500)
    d = sg.ZScoreDetector(warmup=10)
    pairs = [d.update(v) for v in x]
    z, f = sg.zscore(x, warmup=10)
    np.testing.assert_array_equal([p[0] for p in pairs], z)
    np.testing.assert_array_equal([p[1] for p in pairs], f)
    e = sg.Ema(0.1)
    close([e.update(v) for v in x], sg.ema(x, 0.1))


# --- behavior that matters on real sensor data -------------------------------


def test_a_big_fault_does_not_hide_the_next_spike():
    x = np.random.default_rng(11).normal(0, 0.1, 400)
    x[100] += 1e4
    x[200] += 3.0
    _, robust = sg.zscore(x)
    _, learning = sg.zscore(x, learn_anomalies=True)
    assert 100 in np.flatnonzero(robust) and 200 in np.flatnonzero(robust)
    assert 200 not in np.flatnonzero(learning)


def test_relearns_after_a_level_shift():
    x = np.random.default_rng(3).normal(0, 0.1, 300)
    x[100:] += 10.0
    _, never = sg.zscore(x)
    assert never[100:].all()
    _, relearn = sg.zscore(x, relearn_after=5)
    assert np.flatnonzero(relearn).tolist()[-5:] == [100, 101, 102, 103, 104]
    assert not relearn[105:].any()


# --- inputs, outputs and errors ------------------------------------------------


def test_accepts_lists_ints_and_strided_arrays():
    close(sg.ema([1, 2, 3], 1.0), [1, 2, 3])
    close(sg.ema(np.arange(10)[::2], 1.0), [0, 2, 4, 6, 8])
    close(sg.rolling_rms(np.array([3, 4], dtype=np.float32), 2), [3, math.sqrt(12.5)])


def test_outputs_are_fresh_arrays_and_inputs_are_untouched():
    x = np.array([1.0, math.nan, 3.0])
    before = x.copy()
    y = sg.ema(x, 0.5)
    z, f = sg.zscore(x)
    assert y.dtype == np.float64 and z.dtype == np.float64 and f.dtype == np.bool_
    assert y is not x
    np.testing.assert_array_equal(x, before)


def test_empty_input():
    assert sg.ema([], 0.5).shape == (0,)
    z, f = sg.zscore(np.empty(0))
    assert z.shape == f.shape == (0,)


@pytest.mark.parametrize(
    "call",
    [
        lambda: sg.ema([1.0], 0.0),
        lambda: sg.Ema(1.5),
        lambda: sg.rolling_rms([1.0], 0),
        lambda: sg.RollingRms(4, 5),
        lambda: sg.zscore([1.0], threshold=-1),
        lambda: sg.ZScoreDetector(warmup=1),
        lambda: sg.ZScoreDetector(relearn_after=0),
        lambda: sg.ZScoreDetector(min_std=-1.0),
        lambda: sg.ema(np.zeros((2, 2)), 0.5),
    ],
)
def test_bad_arguments_raise_value_error(call):
    with pytest.raises(ValueError):
        call()


def test_state_and_reprs():
    d = sg.ZScoreDetector(threshold=4.0, relearn_after=3)
    assert repr(d) == "ZScoreDetector(threshold=4.0, warmup=30, learn_anomalies=False, relearn_after=3, count=0)"
    for v in [1.0, 2.0, 3.0]:
        d.update(v)
    assert d.count == 3 and d.mean == 2.0 and d.std == 1.0
    d.reset()
    assert d.count == 0 and math.isnan(d.mean)
    e = sg.Ema(0.25)
    assert repr(e) == "Ema(alpha=0.25, value=None)" and e.value is None
    r = sg.RollingRms(16)
    r.update_many([1.0, 2.0])
    assert len(r) == 2 and r.window == 16
