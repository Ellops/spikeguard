from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt

__version__: str

ArrayLike = npt.ArrayLike
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

def ema(x: ArrayLike, alpha: float) -> FloatArray:
    """Exponential moving average, seeded with the first finite sample.

    NaN or infinite samples are gaps: NaN out, state unchanged.
    """

def rolling_rms(x: ArrayLike, window: int, min_periods: int = 1) -> FloatArray:
    """Sliding RMS over ``window`` samples; NaN until ``min_periods`` samples and for gaps."""

def zscore(
    x: ArrayLike,
    *,
    threshold: float = 3.5,
    warmup: int = 30,
    learn_anomalies: bool = False,
    relearn_after: Optional[int] = None,
    min_std: float = 1e-9,
) -> Tuple[FloatArray, BoolArray]:
    """Score each sample against a running baseline; returns ``(z, anomaly)``.

    By default spikes are kept out of the baseline, so one fault cannot hide the
    next spike. ``relearn_after=n`` restarts the baseline after ``n`` spikes in a
    row, for signals that move to a new level.
    """

class Ema:
    def __init__(self, alpha: float) -> None: ...
    def update(self, x: float) -> float: ...
    def update_many(self, x: ArrayLike) -> FloatArray: ...
    def reset(self) -> None: ...
    @property
    def value(self) -> Optional[float]: ...
    @property
    def alpha(self) -> float: ...

class RollingRms:
    def __init__(self, window: int, min_periods: int = 1) -> None: ...
    def update(self, x: float) -> float: ...
    def update_many(self, x: ArrayLike) -> FloatArray: ...
    def reset(self) -> None: ...
    def __len__(self) -> int: ...
    @property
    def window(self) -> int: ...

class ZScoreDetector:
    def __init__(
        self,
        *,
        threshold: float = 3.5,
        warmup: int = 30,
        learn_anomalies: bool = False,
        relearn_after: Optional[int] = None,
        min_std: float = 1e-9,
    ) -> None: ...
    def update(self, x: float) -> Tuple[float, bool]: ...
    def update_many(self, x: ArrayLike) -> Tuple[FloatArray, BoolArray]: ...
    def reset(self) -> None: ...
    @property
    def count(self) -> int: ...
    @property
    def mean(self) -> float: ...
    @property
    def std(self) -> float: ...
    @property
    def threshold(self) -> float: ...
