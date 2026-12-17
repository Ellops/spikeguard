use crate::Error;

/// Exponential moving average: `y = alpha * x + (1 - alpha) * y_prev`,
/// seeded with the first finite sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Ema {
    alpha: f64,
    value: Option<f64>,
}

impl Ema {
    /// Creates an EMA with smoothing factor `alpha` in `(0, 1]`. Larger values
    /// follow the input more closely; `1.0` passes it through unchanged.
    pub fn new(alpha: f64) -> Result<Self, Error> {
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err(Error::Alpha);
        }
        Ok(Self { alpha, value: None })
    }

    /// Feeds one sample and returns the smoothed value, or NaN for a gap.
    #[inline]
    pub fn update(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return f64::NAN;
        }
        let y = match self.value {
            None => x,
            Some(prev) => self.alpha * x + (1.0 - self.alpha) * prev,
        };
        self.value = Some(y);
        y
    }

    /// The current smoothed value, or `None` before the first finite sample.
    pub fn value(&self) -> Option<f64> {
        self.value
    }

    /// The smoothing factor.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Forgets all samples.
    pub fn reset(&mut self) {
        self.value = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_alpha() {
        for a in [0.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            assert_eq!(Ema::new(a), Err(Error::Alpha), "alpha {a}");
        }
        assert!(Ema::new(1.0).is_ok());
    }

    #[test]
    fn seeds_then_smooths() {
        let mut e = Ema::new(0.5).unwrap();
        assert_eq!(e.update(10.0), 10.0);
        assert_eq!(e.update(20.0), 15.0);
        assert_eq!(e.update(15.0), 15.0);
    }

    #[test]
    fn gaps_leave_state_alone() {
        let mut e = Ema::new(0.5).unwrap();
        assert!(e.update(f64::NAN).is_nan());
        assert_eq!(e.value(), None);
        e.update(4.0);
        assert!(e.update(f64::INFINITY).is_nan());
        assert_eq!(e.update(8.0), 6.0);
    }

    #[test]
    fn alpha_one_is_identity() {
        let mut e = Ema::new(1.0).unwrap();
        for x in [3.0, -2.0, 7.5] {
            assert_eq!(e.update(x), x);
        }
    }
}
