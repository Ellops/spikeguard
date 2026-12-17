use alloc::vec;
use alloc::vec::Vec;

use crate::{Error, sqrt};

/// Root mean square over the last `window` finite samples.
///
/// Each update is O(1): the sum of squares is kept running, and recomputed
/// exactly once per full window so rounding error cannot build up.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingRms {
    squares: Vec<f64>,
    pos: usize,
    filled: usize,
    sum_sq: f64,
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
            self.sum_sq -= self.squares[self.pos];
        }
        self.squares[self.pos] = sq;
        self.sum_sq += sq;
        self.pos += 1;
        if self.pos == window {
            self.pos = 0;
            // Exact recompute once per lap keeps the running sum honest.
            self.sum_sq = self.squares.iter().sum();
        }
        if self.filled < self.min_periods {
            return f64::NAN;
        }
        sqrt(self.sum_sq.max(0.0) / self.filled as f64)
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_sizes() {
        assert_eq!(RollingRms::new(0, 1), Err(Error::Window));
        assert_eq!(RollingRms::new(4, 0), Err(Error::MinPeriods));
        assert_eq!(RollingRms::new(4, 5), Err(Error::MinPeriods));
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
