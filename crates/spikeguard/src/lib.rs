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

mod ema;
mod error;

pub use ema::Ema;
pub use error::Error;
