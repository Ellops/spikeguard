//! Streaming filters for sensor data: an exponential moving average, a sliding
//! RMS, and a z-score spike detector whose baseline does not learn from the
//! spikes it flags.
//!
//! Every filter takes one sample at a time in O(1) and allocates nothing after
//! construction, so the same code runs in a Python extension, on a server, or
//! on a microcontroller (`no_std` + `alloc`, with the `libm` feature).
//!
//! **Gaps.** A sample that is NaN or infinite is treated as a gap: the filter
//! returns NaN for it and its state does not change.
//!
//! ```
//! use spikeguard::{ZScoreConfig, ZScoreDetector};
//!
//! let cfg = ZScoreConfig { warmup: 8, ..Default::default() };
//! let mut det = ZScoreDetector::new(cfg).unwrap();
//! let flags: Vec<bool> = [1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0, 1.02, 9.0, 1.01]
//!     .iter()
//!     .map(|&x| det.update(x).anomaly)
//!     .collect();
//! assert_eq!(flags.iter().filter(|&&f| f).count(), 1); // only the 9.0
//! ```
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("spikeguard needs either the `std` feature or the `libm` feature for sqrt");

mod ema;
mod error;
mod rms;
mod zscore;

pub use ema::Ema;
pub use error::Error;
pub use rms::RollingRms;
pub use zscore::{Score, ZScoreConfig, ZScoreDetector};

// Compile and run the README's example as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctest;

#[inline]
pub(crate) fn sqrt(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::sqrt(x)
    }
}
