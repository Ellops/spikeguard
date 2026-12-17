use core::fmt;

/// A filter was built with a parameter outside its valid range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The EMA smoothing factor must be in `(0, 1]`.
    Alpha,
    /// The RMS window must hold at least one sample.
    Window,
    /// `min_periods` must be in `1..=window`.
    MinPeriods,
    /// The z-score threshold must be finite and greater than zero.
    Threshold,
    /// The detector needs at least two warm-up samples to estimate a spread.
    Warmup,
    /// `min_std` must be finite and not negative.
    MinStd,
    /// `relearn_after`, when set, must be at least one.
    RelearnAfter,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Alpha => "alpha must be in (0, 1]",
            Error::Window => "window must be at least 1",
            Error::MinPeriods => "min_periods must be between 1 and window",
            Error::Threshold => "threshold must be finite and greater than 0",
            Error::Warmup => "warmup must be at least 2",
            Error::MinStd => "min_std must be finite and not negative",
            Error::RelearnAfter => "relearn_after must be at least 1",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}
