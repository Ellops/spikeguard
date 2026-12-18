# spikeguard

[![CI](https://github.com/Ellops/spikeguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Ellops/spikeguard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/spikeguard)](https://pypi.org/project/spikeguard/)
[![crates.io](https://img.shields.io/crates/v/spikeguard)](https://crates.io/crates/spikeguard)
[![docs.rs](https://img.shields.io/docsrs/spikeguard)](https://docs.rs/spikeguard)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Fast streaming smoothing, sliding RMS and spike detection for sensor data, written in Rust, for Python and for microcontrollers.

![After one sensor fault, the usual expanding z-score flatlines and misses all 50 spikes; spikeguard.zscore catches 49 of them](https://raw.githubusercontent.com/Ellops/spikeguard/main/docs/fault-detection.png)

```python
import spikeguard as sg

z, spikes = sg.zscore(vibration)          # flag spikes against a running baseline
smooth = sg.ema(temperature, alpha=0.1)   # exponential moving average
level = sg.rolling_rms(current, window=64)
```

- **A detector that one fault can't blind.** Spikes are kept out of the baseline, so a single bad reading doesn't inflate the spread and hide the spikes after it. On the synthetic fault in the chart above, the usual expanding z-score catches 0 of 50 spikes; spikeguard catches 49.
- **Fast.** 32x to 55x faster than plain Python loops, and 3x to 5x faster than the matching NumPy and pandas code, on 1 million samples.
- **Streaming or batch.** Feed one sample, a chunk, or a whole array; chunked results equal the batch result exactly (tested).
- **Gaps handled.** NaN or infinite samples come out as NaN and leave the filter state unchanged.
- **Same code on the device.** The Rust core is `no_std`, so the detector you test in Python can run on an ESP32 or STM32.

## Install

```bash
pip install spikeguard
```

Wheels use the stable ABI: one wheel per platform covers Python 3.9 and newer. NumPy is the only dependency.

## Use

### Whole arrays

```python
import numpy as np
import spikeguard as sg

x = np.loadtxt("vibration.csv")

smooth = sg.ema(x, alpha=0.1)
rms = sg.rolling_rms(x, window=64)            # min_periods=1 by default
z, anomaly = sg.zscore(x, threshold=3.5)      # z is NaN during the first 30 samples
print(np.flatnonzero(anomaly))
```

Any 1-D array-like works: lists, integer arrays, float32, strided views. The GIL is released while Rust computes.

### Live streams

```python
det = sg.ZScoreDetector(threshold=4.0, relearn_after=20)
for reading in sensor:
    z, anomaly = det.update(reading)
    if anomaly:
        alert(reading, z)

# or chunk by chunk
z, anomaly = det.update_many(next_chunk)
```

`Ema`, `RollingRms` and `ZScoreDetector` keep their state between calls and have `reset()`.

### The detector's settings

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `threshold` | `3.5` | A sample is a spike when its absolute z-score is above this. |
| `warmup` | `30` | Samples collected before scoring starts. |
| `learn_anomalies` | `False` | `True` lets spikes into the baseline, like a plain running z-score. |
| `relearn_after` | `None` | After this many spikes in a row, assume the signal moved to a new level: restart the baseline and warm up again. |
| `min_std` | `1e-9` | Floor for the spread, so a flat signal doesn't divide by zero. |

Each sample is scored against the baseline built from the samples before it (Welford mean and sample standard deviation), and only then added to it.

## Benchmarks

Best of 7 runs on 1,000,000 float64 samples, on an AMD Ryzen 3 3200G with Python 3.12.10, NumPy 2.5.5 and pandas 3.1.2. Every comparison is checked for equal output before it is timed, and the pure Python baselines are O(1) loops, not naive ones. Run `python bench/bench.py` to measure your own machine; the full output is in [`bench/results.md`](bench/results.md).

| Task | spikeguard | NumPy / pandas | Pure Python |
| :--- | ---: | ---: | ---: |
| EMA (alpha 0.1) | **3.8 ms** | 20.0 ms (pandas `ewm`) | 118.6 ms |
| Sliding RMS (window 64) | **10.9 ms** | 32.2 ms (NumPy cumsum) | 486.5 ms |
| Spike detector that ignores spikes | **11.2 ms** | no equivalent | 616.3 ms |

NumPy and pandas can't express the spike detector: whether a sample joins the baseline depends on every earlier decision, so it can't be vectorized. That's where a compiled loop pays off most.

### Detection after a sensor fault

20,000 samples of unit noise, one 1e5 fault at sample 2,000, then 50 spikes of +6 sigma (synthetic, from `bench/bench.py`):

| Detector | Real spikes caught (of 50) | False alarms |
| :--- | ---: | ---: |
| `spikeguard.zscore` (default) | **49** | 9 |
| `spikeguard.zscore(learn_anomalies=True)` | 0 | 0 |
| pandas expanding z-score | 0 | 0 |

The fault inflates a learning baseline so much that nothing after it looks unusual. The 9 false alarms in about 18,000 samples match what a 3.5-sigma threshold gives on pure noise (about 8 expected). The chart at the top shows this run; `python bench/plot_fault.py` redraws it.

## Rust and embedded

```bash
cargo add spikeguard
```

The core is the [`spikeguard`](https://crates.io/crates/spikeguard) crate ([API docs](https://docs.rs/spikeguard)): no dependencies, `#![forbid(unsafe_code)]`, O(1) per sample, no allocation after construction. Build it for a microcontroller with `default-features = false, features = ["libm"]` (needs `alloc` for the RMS window).

```rust
use spikeguard::{ZScoreConfig, ZScoreDetector};

let mut det = ZScoreDetector::new(ZScoreConfig { relearn_after: Some(20), ..Default::default() })?;
if det.update(reading).anomaly {
    // raise an alarm
}
```

The sliding RMS uses compensated summation, so a huge sample leaving the window doesn't wipe out the precision of the small ones.

## Development

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate elsewhere
pip install maturin numpy pytest hypothesis pandas
maturin develop --release
pytest                       # property tests against a plain-Python reference
cargo test -p spikeguard     # Rust unit tests
python bench/bench.py
```

## License

MIT
