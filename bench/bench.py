"""Speed and detection-quality benchmark for spikeguard.

    python bench/bench.py            # 1,000,000 samples
    python bench/bench.py --n 200000

Every comparison is checked for equal output before it is timed. Pure Python
baselines are O(1)-per-sample loops, not naive ones. Prints Markdown tables.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from collections import deque

import numpy as np

import spikeguard as sg

try:
    import pandas as pd
except ImportError:  # pandas is optional
    pd = None

ALPHA, WINDOW, THRESHOLD, WARMUP = 0.1, 64, 3.5, 30


# --- pure Python baselines -----------------------------------------------------


def py_ema(xs, alpha):
    out, y = [], None
    for x in xs:
        y = x if y is None else alpha * x + (1.0 - alpha) * y
        out.append(y)
    return out


def py_rolling_rms(xs, window):
    buf, total, out = deque(), 0.0, []
    for x in xs:
        sq = x * x
        buf.append(sq)
        total += sq
        if len(buf) > window:
            total -= buf.popleft()
        out.append(math.sqrt(max(total, 0.0) / len(buf)))
    return out


def py_zscore(xs, threshold, warmup):
    n, mean, m2 = 0, 0.0, 0.0
    flags = []
    for x in xs:
        anomaly = False
        if n >= warmup:
            std = max(math.sqrt(m2 / (n - 1)), 1e-9)
            anomaly = abs(x - mean) / std > threshold
        if not anomaly:
            n += 1
            d = x - mean
            mean += d / n
            m2 += d * (x - mean)
        flags.append(anomaly)
    return flags


# --- NumPy / pandas equivalents ------------------------------------------------


def np_rolling_rms(x, window):
    c = np.cumsum(np.square(x))
    sums = c.copy()
    sums[window:] -= c[:-window]
    counts = np.minimum(np.arange(1, len(x) + 1), window)
    return np.sqrt(np.maximum(sums, 0.0) / counts)


def pd_ema(x, alpha):
    return pd.Series(x).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def pd_rolling_rms(x, window):
    return np.sqrt(pd.Series(np.square(x)).rolling(window, min_periods=1).mean().to_numpy())


def pd_expanding_z(x):
    s = pd.Series(x)
    return ((s - s.expanding().mean().shift()) / s.expanding().std().shift()).to_numpy()


# --- helpers -----------------------------------------------------------------


def best_of(fn, repeat):
    best = math.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def table(title, rows, base):
    print(f"\n### {title}\n")
    print("| Implementation | Time (ms) | vs pure Python |")
    print("| :--- | ---: | ---: |")
    for name, ms in rows:
        print(f"| {name} | {ms:,.1f} | {base / ms:,.0f}x |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    t = np.arange(args.n)
    x = np.sin(t / 500.0) + rng.normal(0, 0.1, args.n)
    spikes = rng.choice(args.n, size=args.n // 5000, replace=False)
    x[spikes] += rng.choice([-1, 1], size=spikes.size) * rng.uniform(1, 5, spikes.size)
    xs = x.tolist()

    print(f"{args.n:,} float64 samples, {cpu_name()}, Python {platform.python_version()}, "
          f"NumPy {np.__version__}" + (f", pandas {pd.__version__}" if pd else "") +
          f", spikeguard {sg.__version__}")

    # EMA
    ref = sg.ema(x, ALPHA)
    np.testing.assert_allclose(py_ema(xs[:10000], ALPHA), ref[:10000], rtol=1e-12)
    rows = [("spikeguard.ema", best_of(lambda: sg.ema(x, ALPHA), 7))]
    if pd:
        np.testing.assert_allclose(pd_ema(x, ALPHA), ref, rtol=1e-9, atol=1e-12)
        rows.append(("pandas ewm(adjust=False)", best_of(lambda: pd_ema(x, ALPHA), 7)))
    base = best_of(lambda: py_ema(xs, ALPHA), 3)
    table(f"Exponential moving average (alpha={ALPHA})", rows + [("pure Python loop", base)], base)

    # Rolling RMS
    ref = sg.rolling_rms(x, WINDOW)
    np.testing.assert_allclose(py_rolling_rms(xs[:10000], WINDOW), ref[:10000], rtol=1e-9)
    rows = [("spikeguard.rolling_rms", best_of(lambda: sg.rolling_rms(x, WINDOW), 7))]
    np_out = np_rolling_rms(x, WINDOW)
    np_err = float(np.max(np.abs(np_out - ref) / np.maximum(ref, 1e-12)))
    rows.append(("NumPy cumsum trick", best_of(lambda: np_rolling_rms(x, WINDOW), 7)))
    if pd:
        np.testing.assert_allclose(pd_rolling_rms(x, WINDOW), ref, rtol=1e-6)
        rows.append(("pandas rolling().mean()", best_of(lambda: pd_rolling_rms(x, WINDOW), 7)))
    base = best_of(lambda: py_rolling_rms(xs, WINDOW), 3)
    table(f"Sliding RMS (window={WINDOW})", rows + [("pure Python loop", base)], base)
    print(f"\nNumPy cumsum trick: largest relative error vs spikeguard = {np_err:.1e}")

    # Robust z-score
    _, flags = sg.zscore(x, threshold=THRESHOLD, warmup=WARMUP)
    assert py_zscore(xs[:20000], THRESHOLD, WARMUP) == flags[:20000].tolist()
    rows = [("spikeguard.zscore", best_of(lambda: sg.zscore(x, threshold=THRESHOLD, warmup=WARMUP), 7))]
    base = best_of(lambda: py_zscore(xs, THRESHOLD, WARMUP), 3)
    table(f"Spike detector that ignores spikes (threshold={THRESHOLD})",
          rows + [("pure Python loop", base)], base)
    print("\nNumPy and pandas have no equivalent: whether a sample joins the baseline depends on "
          "every earlier decision, so it cannot be vectorized.")
    if pd:
        ms = best_of(lambda: pd_expanding_z(x), 7)
        print(f"For scale, pandas' expanding z-score (which learns from spikes) takes {ms:,.1f} ms.")

    quality()


FAULT_AT = 2_000


def fault_scenario():
    """Unit noise, one sensor fault, then 50 real spikes. Returns (signal, spike indices)."""
    rng = np.random.default_rng(7)
    n = 20_000
    x = rng.normal(0, 1.0, n)
    x[FAULT_AT] += 1e5  # a sensor fault, e.g. a bad read
    real = np.sort(rng.choice(np.arange(2_100, n, 50), size=50, replace=False))
    x[real] += 6.0  # 6-sigma spikes we want to catch
    return x, real


def quality():
    """Synthetic fault scenario: one sensor fault, then 50 real spikes."""
    x, real = fault_scenario()
    n = len(x)

    def score(flags):
        found = set(np.flatnonzero(flags)) - {FAULT_AT}
        return len(found & set(real)), len(found - set(real))

    rows = [
        ("spikeguard.zscore (default)", score(sg.zscore(x, threshold=THRESHOLD)[1])),
        ("spikeguard.zscore(learn_anomalies=True)",
         score(sg.zscore(x, threshold=THRESHOLD, learn_anomalies=True)[1])),
    ]
    if pd:
        z = pd_expanding_z(x)
        rows.append(("pandas expanding z-score", score(np.abs(np.nan_to_num(z)) > THRESHOLD)))

    print("\n### Detection after a sensor fault (synthetic)\n")
    print(f"{n:,} samples of unit noise; one 1e5 fault at sample 2,000; then 50 spikes of +6 sigma.\n")
    print("| Detector | Real spikes caught (of 50) | False alarms |")
    print("| :--- | ---: | ---: |")
    for name, (hit, false) in rows:
        print(f"| {name} | {hit} | {false} |")


if __name__ == "__main__":
    main()
