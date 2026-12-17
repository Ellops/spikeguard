"""Fast streaming smoothing, sliding RMS and spike detection for sensor data.

The work is done in Rust. Array functions accept any 1-D array-like, release
the GIL while they run, and treat NaN or infinite samples as gaps: NaN out,
filter state unchanged.
"""

from spikeguard._native import (
    Ema,
    RollingRms,
    ZScoreDetector,
    __version__,
    ema,
    rolling_rms,
    zscore,
)

__all__ = [
    "Ema",
    "RollingRms",
    "ZScoreDetector",
    "__version__",
    "ema",
    "rolling_rms",
    "zscore",
]
