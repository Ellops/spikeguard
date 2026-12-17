use crate::{Error, sqrt};

/// Settings for [`ZScoreDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZScoreConfig {
    /// A sample is a spike when `|z| > threshold`. Default `3.5`.
    pub threshold: f64,
    /// Samples needed before scoring starts; at least 2. Default `30`, enough
    /// for a steady spread estimate.
    pub warmup: usize,
    /// When `false` (the default), spikes are left out of the baseline, so a
    /// large fault cannot inflate the spread and hide the next one.
    pub learn_anomalies: bool,
    /// After this many spikes in a row, assume the signal moved to a new level:
    /// restart the baseline from that sample and warm up again.
    /// `None` (the default) never restarts.
    pub relearn_after: Option<u32>,
    /// Floor for the standard deviation, so a flat baseline does not divide by
    /// zero. Default `1e-9`.
    pub min_std: f64,
}

impl Default for ZScoreConfig {
    fn default() -> Self {
        Self {
            threshold: 3.5,
            warmup: 30,
            learn_anomalies: false,
            relearn_after: None,
            min_std: 1e-9,
        }
    }
}

impl ZScoreConfig {
    fn validate(&self) -> Result<(), Error> {
        if !(self.threshold.is_finite() && self.threshold > 0.0) {
            return Err(Error::Threshold);
        }
        if self.warmup < 2 {
            return Err(Error::Warmup);
        }
        if !(self.min_std.is_finite() && self.min_std >= 0.0) {
            return Err(Error::MinStd);
        }
        if self.relearn_after == Some(0) {
            return Err(Error::RelearnAfter);
        }
        Ok(())
    }
}

/// The result of scoring one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    /// Signed z-score against the baseline before this sample; NaN during
    /// warm-up and for gaps.
    pub z: f64,
    /// True when `|z|` is above the threshold.
    pub anomaly: bool,
}

/// Online z-score spike detector with a Welford mean and sample variance.
///
/// Each sample is scored against the baseline built from the samples before
/// it; only then is the baseline updated.
#[derive(Debug, Clone, PartialEq)]
pub struct ZScoreDetector {
    cfg: ZScoreConfig,
    count: u64,
    mean: f64,
    m2: f64,
    streak: u32,
}

impl ZScoreDetector {
    /// Creates a detector, checking the settings.
    pub fn new(cfg: ZScoreConfig) -> Result<Self, Error> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            count: 0,
            mean: 0.0,
            m2: 0.0,
            streak: 0,
        })
    }

    /// Scores one sample, then learns from it unless it is a spike.
    #[inline]
    pub fn update(&mut self, x: f64) -> Score {
        if !x.is_finite() {
            return Score {
                z: f64::NAN,
                anomaly: false,
            };
        }
        let mut z = f64::NAN;
        let mut anomaly = false;
        if self.count >= self.cfg.warmup as u64 {
            let std = sqrt(self.m2 / (self.count - 1) as f64).max(self.cfg.min_std);
            let d = x - self.mean;
            z = if std > 0.0 {
                d / std
            } else if d == 0.0 {
                0.0
            } else {
                d.signum() * f64::INFINITY
            };
            anomaly = z.abs() > self.cfg.threshold;
        }

        if anomaly {
            self.streak += 1;
            if self.cfg.relearn_after.is_some_and(|n| self.streak >= n) {
                self.reset();
                self.learn(x);
            } else if self.cfg.learn_anomalies {
                self.learn(x);
            }
        } else {
            self.streak = 0;
            self.learn(x);
        }
        Score { z, anomaly }
    }

    #[inline]
    fn learn(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (x - self.mean);
    }

    /// Samples in the baseline.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Baseline mean, or NaN when empty.
    pub fn mean(&self) -> f64 {
        if self.count == 0 { f64::NAN } else { self.mean }
    }

    /// Baseline sample standard deviation, or NaN with fewer than 2 samples.
    pub fn std(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            sqrt(self.m2 / (self.count - 1) as f64)
        }
    }

    /// The settings.
    pub fn config(&self) -> &ZScoreConfig {
        &self.cfg
    }

    /// Forgets the baseline.
    pub fn reset(&mut self) {
        self.count = 0;
        self.mean = 0.0;
        self.m2 = 0.0;
        self.streak = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.2
            })
            .collect()
    }

    fn flags(cfg: ZScoreConfig, xs: &[f64]) -> Vec<usize> {
        let mut d = ZScoreDetector::new(cfg).unwrap();
        xs.iter()
            .enumerate()
            .filter_map(|(i, &x)| d.update(x).anomaly.then_some(i))
            .collect()
    }

    #[test]
    fn rejects_bad_config() {
        let ok = ZScoreConfig::default();
        let bad = [
            (
                ZScoreConfig {
                    threshold: 0.0,
                    ..ok
                },
                Error::Threshold,
            ),
            (
                ZScoreConfig {
                    threshold: f64::NAN,
                    ..ok
                },
                Error::Threshold,
            ),
            (ZScoreConfig { warmup: 1, ..ok }, Error::Warmup),
            (
                ZScoreConfig {
                    min_std: -1.0,
                    ..ok
                },
                Error::MinStd,
            ),
            (
                ZScoreConfig {
                    relearn_after: Some(0),
                    ..ok
                },
                Error::RelearnAfter,
            ),
        ];
        for (cfg, err) in bad {
            assert_eq!(ZScoreDetector::new(cfg), Err(err));
        }
    }

    #[test]
    fn quiet_during_warmup() {
        let cfg = ZScoreConfig {
            warmup: 8,
            ..Default::default()
        };
        let mut d = ZScoreDetector::new(cfg).unwrap();
        for x in [0.0, 100.0, -100.0, 5.0, 0.0, 0.0, 0.0, 0.0] {
            let s = d.update(x);
            assert!(s.z.is_nan() && !s.anomaly);
        }
        assert!(!d.update(1.0).z.is_nan());
    }

    #[test]
    fn finds_spikes_in_noise() {
        let mut xs = noise(500, 7);
        for i in [100, 250, 400] {
            xs[i] += 5.0;
        }
        assert_eq!(flags(ZScoreConfig::default(), &xs), [100, 250, 400]);
    }

    #[test]
    fn a_big_fault_does_not_hide_the_next_spike() {
        let mut xs = noise(400, 11);
        xs[100] += 1e4; // sensor fault
        xs[200] += 3.0; // real spike, small next to the fault
        let robust = flags(ZScoreConfig::default(), &xs);
        assert_eq!(robust, [100, 200]);
        let learning = flags(
            ZScoreConfig {
                learn_anomalies: true,
                ..Default::default()
            },
            &xs,
        );
        assert_eq!(
            learning,
            [100],
            "a learning baseline is blinded by the fault"
        );
    }

    #[test]
    fn relearns_after_a_level_shift() {
        let mut xs = noise(300, 3);
        for x in &mut xs[100..] {
            *x += 10.0;
        }
        let never = flags(ZScoreConfig::default(), &xs);
        assert_eq!(
            never.len(),
            200,
            "without relearning every shifted sample is flagged"
        );
        let cfg = ZScoreConfig {
            relearn_after: Some(5),
            ..Default::default()
        };
        assert_eq!(flags(cfg, &xs), [100, 101, 102, 103, 104]);
    }

    #[test]
    fn baseline_matches_two_pass_stats() {
        let xs = noise(1000, 5);
        let mut d = ZScoreDetector::new(ZScoreConfig::default()).unwrap();
        for &x in &xs {
            d.update(x);
        }
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
        assert_eq!(d.count(), 1000);
        assert!((d.mean() - mean).abs() < 1e-12);
        assert!((d.std() - sqrt(var)).abs() < 1e-12);
    }

    #[test]
    fn gaps_and_flat_baselines() {
        let cfg = ZScoreConfig {
            warmup: 2,
            min_std: 0.0,
            ..Default::default()
        };
        let mut d = ZScoreDetector::new(cfg).unwrap();
        d.update(1.0);
        let gap = d.update(f64::NAN);
        assert!(gap.z.is_nan() && !gap.anomaly);
        d.update(1.0);
        assert_eq!(
            d.update(1.0),
            Score {
                z: 0.0,
                anomaly: false
            }
        );
        let s = d.update(1.5);
        assert!(s.z.is_infinite() && s.anomaly);
    }
}
