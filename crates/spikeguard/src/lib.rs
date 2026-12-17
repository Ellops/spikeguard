//! Streaming filters for sensor data.
//!
//! Every filter takes one sample at a time in O(1) and allocates nothing after
//! construction, so the same code runs in a Python extension, on a server, or
//! on a microcontroller (`no_std` + `alloc`, with the `libm` feature).
//!
//! **Gaps.** A sample that is NaN or infinite is treated as a gap: the filter
//! returns NaN for it and its state does not change.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("spikeguard needs either the `std` feature or the `libm` feature for sqrt");

mod ema;
mod error;
mod rms;

pub use ema::Ema;
pub use error::Error;
pub use rms::RollingRms;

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
