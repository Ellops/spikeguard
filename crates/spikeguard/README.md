# spikeguard

Streaming filters for sensor data: an exponential moving average, a sliding RMS, and a z-score spike detector whose baseline does not learn from the spikes it flags, so one fault can't hide the next spike.

- O(1) per sample, no allocation after construction
- No dependencies, `#![forbid(unsafe_code)]`
- `no_std` + `alloc`: use `default-features = false, features = ["libm"]` on microcontrollers
- NaN or infinite samples are gaps: NaN out, state unchanged

```rust
use spikeguard::{Ema, RollingRms, ZScoreConfig, ZScoreDetector};

let samples = [0.98, 1.02, 1.01, 0.99, 7.5, 1.0];
let mut smooth = Ema::new(0.1).unwrap();
let mut level = RollingRms::new(64, 1).unwrap();
let mut det = ZScoreDetector::new(ZScoreConfig { relearn_after: Some(20), ..Default::default() }).unwrap();

for &x in &samples {
    let y = smooth.update(x);
    let rms = level.update(x);
    let score = det.update(x);
    if score.anomaly {
        // score.z is the signed z-score against the baseline before this sample
    }
}
```

Python bindings with benchmarks: [github.com/Ellops/spikeguard](https://github.com/Ellops/spikeguard).

License: MIT
