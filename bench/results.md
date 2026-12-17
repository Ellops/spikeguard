1,000,000 float64 samples, AMD Ryzen 3 3200G with Radeon Vega Graphics, Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, spikeguard 0.1.0

### Exponential moving average (alpha=0.1)

| Implementation | Time (ms) | vs pure Python |
| :--- | ---: | ---: |
| spikeguard.ema | 3.8 | 32x |
| pandas ewm(adjust=False) | 20.0 | 6x |
| pure Python loop | 118.6 | 1x |

### Sliding RMS (window=64)

| Implementation | Time (ms) | vs pure Python |
| :--- | ---: | ---: |
| spikeguard.rolling_rms | 10.9 | 44x |
| NumPy cumsum trick | 32.2 | 15x |
| pandas rolling().mean() | 41.4 | 12x |
| pure Python loop | 486.5 | 1x |

NumPy cumsum trick: largest relative error vs spikeguard = 4.3e-10

### Spike detector that ignores spikes (threshold=3.5)

| Implementation | Time (ms) | vs pure Python |
| :--- | ---: | ---: |
| spikeguard.zscore | 11.2 | 55x |
| pure Python loop | 616.3 | 1x |

NumPy and pandas have no equivalent: whether a sample joins the baseline depends on every earlier decision, so it cannot be vectorized.
For scale, pandas' expanding z-score (which learns from spikes) takes 60.2 ms.

### Detection after a sensor fault (synthetic)

20,000 samples of unit noise; one 1e5 fault at sample 2,000; then 50 spikes of +6 sigma.

| Detector | Real spikes caught (of 50) | False alarms |
| :--- | ---: | ---: |
| spikeguard.zscore (default) | 49 | 9 |
| spikeguard.zscore(learn_anomalies=True) | 0 | 0 |
| pandas expanding z-score | 0 | 0 |
