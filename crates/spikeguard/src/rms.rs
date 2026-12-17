use alloc::vec;
use alloc::vec::Vec;

use crate::{Error, sqrt};

/// Root mean square over the last `window` finite samples.
///
/// Each update is O(1). The running sum of squares uses compensated
/// (Neumaier) summation, so a huge sample leaving the window does not wipe
/// out the precision of the small ones, and it is recomputed once per full
/// window so rounding error cannot build up.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingRms {
    squares: Vec<f64>,
    pos: usize,
    filled: usize,
    sum_sq: f64,
    comp: f64,
    min_periods: usize,
}

impl RollingRms {
    /// Creates a sliding RMS over `window` samples. Until `min_periods`
    /// samples have arrived, [`update`](Self::update) returns NaN; after that
    /// it returns the RMS of the samples so far, up to `window` of them.
    pub fn new(window: usize, min_periods: usize) -> Result<Self, Error> {
        if window == 0 {
            return Err(Error::Window);
        }
        if min_periods == 0 || min_periods > window {
            return Err(Error::MinPeriods);
        }
        Ok(Self {
            squares: vec![0.0; window],
            pos: 0,
            filled: 0,
            sum_sq: 0.0,
            comp: 0.0,
            min_periods,
        })
    }

    /// Feeds one sample and returns the current RMS, or NaN for a gap or
    /// while fewer than `min_periods` samples have arrived.
    #[inline]
    pub fn update(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return f64::NAN;
        }
        let window = self.squares.len();
        let sq = x * x;
        if self.filled < window {
            self.filled += 1;
        } else {
            self.add(-self.squares[self.pos]);
        }
        self.squares[self.pos] = sq;
        self.add(sq);
        self.pos += 1;
        if self.pos == window {
            self.pos = 0;
            // A fresh sum once per lap keeps the running total honest.
            self.sum_sq = 0.0;
            self.comp = 0.0;
            for i in 0..window {
                self.add(self.squares[i]);
            }
        }
        if self.filled < self.min_periods {
            return f64::NAN;
        }
        sqrt((self.sum_sq + self.comp).max(0.0) / self.filled as f64)
    }

    /// Neumaier compensated addition into `sum_sq`.
    #[inline]
    fn add(&mut self, v: f64) {
        let t = self.sum_sq + v;
        if self.sum_sq.abs() >= v.abs() {
            self.comp += (self.sum_sq - t) + v;
        } else {
            self.comp += (v - t) + self.sum_sq;
        }
        self.sum_sq = t;
    }

    /// The window length.
    pub fn window(&self) -> usize {
        self.squares.len()
    }

    /// How many samples are in the window now.
    pub fn len(&self) -> usize {
        self.filled
    }

    /// True before the first finite sample.
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// Forgets all samples.
    pub fn reset(&mut self) {
        self.squares.fill(0.0);
        self.pos = 0;
        self.filled = 0;
        self.sum_sq = 0.0;
        self.comp = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(xs: &[f64], window: usize, i: usize) -> f64 {
        let start = (i + 1).saturating_sub(window);
        let w = &xs[start..=i];
        sqrt(w.iter().map(|x| x * x).sum::<f64>() / w.len() as f64)
    }

    #[test]
    fn rejects_bad_sizes() {
        assert_eq!(RollingRms::new(0, 1), Err(Error::Window));
        assert_eq!(RollingRms::new(4, 0), Err(Error::MinPeriods));
        assert_eq!(RollingRms::new(4, 5), Err(Error::MinPeriods));
    }

    #[test]
    fn matches_naive_over_many_laps() {
        // Deterministic pseudo-random input, including large swings.
        let mut s: u64 = 0x2545_F491_4F6C_DD1D;
        let xs: Vec<f64> = (0..5000)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                if i % 997 == 0 { u * 1e6 } else { u }
            })
            .collect();
        for window in [1, 2, 7, 16, 64] {
            let mut r = RollingRms::new(window, 1).unwrap();
            for (i, &x) in xs.iter().enumerate() {
                let got = r.update(x);
                let want = naive(&xs, window, i);
                let tol = 1e-9 * want.max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "window {window} i {i}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn min_periods_and_gaps() {
        let mut r = RollingRms::new(3, 2).unwrap();
        assert!(r.update(3.0).is_nan());
        assert!(r.update(f64::NAN).is_nan());
        assert_eq!(r.len(), 1);
        let v = r.update(4.0);
        assert!((v - sqrt(12.5)).abs() < 1e-12);
    }

    #[test]
    fn reset_forgets() {
        let mut r = RollingRms::new(2, 1).unwrap();
        r.update(10.0);
        r.reset();
        assert!(r.is_empty());
        assert_eq!(r.update(3.0), 3.0);
    }
}
