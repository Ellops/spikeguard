"""Plain-Python reference versions of the spikeguard filters, written for
clarity rather than speed. The tests check the Rust code against these."""

from __future__ import annotations

import math
from collections.abc import Iterable


def ema_ref(xs: Iterable[float], alpha: float) -> list[float]:
    out: list[float] = []
    y: float | None = None
    for x in xs:
        if not math.isfinite(x):
            out.append(math.nan)
            continue
        y = x if y is None else alpha * x + (1.0 - alpha) * y
        out.append(y)
    return out


def rolling_rms_ref(xs: Iterable[float], window: int, min_periods: int = 1) -> list[float]:
    squares: list[float] = []
    out: list[float] = []
    for x in xs:
        if not math.isfinite(x):
            out.append(math.nan)
            continue
        squares.append(x * x)
        if len(squares) > window:
            squares.pop(0)
        if len(squares) < min_periods:
            out.append(math.nan)
        else:
            out.append(math.sqrt(math.fsum(squares) / len(squares)))
    return out


def zscore_ref(
    xs: Iterable[float],
    *,
    threshold: float = 3.5,
    warmup: int = 30,
    learn_anomalies: bool = False,
    relearn_after: int | None = None,
    min_std: float = 1e-9,
) -> tuple[list[float], list[bool]]:
    n, mean, m2, streak = 0, 0.0, 0.0, 0
    zs: list[float] = []
    flags: list[bool] = []

    def learn(x: float) -> None:
        nonlocal n, mean, m2
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)

    for x in xs:
        if not math.isfinite(x):
            zs.append(math.nan)
            flags.append(False)
            continue
        z, anomaly = math.nan, False
        if n >= warmup:
            std = max(math.sqrt(m2 / (n - 1)), min_std)
            d = x - mean
            if std > 0.0:
                z = d / std
            elif d == 0.0:
                z = 0.0
            else:
                z = math.copysign(math.inf, d)
            anomaly = abs(z) > threshold
        if anomaly:
            streak += 1
            if relearn_after is not None and streak >= relearn_after:
                n, mean, m2, streak = 0, 0.0, 0.0, 0
                learn(x)
            elif learn_anomalies:
                learn(x)
        else:
            streak = 0
            learn(x)
        zs.append(z)
        flags.append(anomaly)
    return zs, flags
