//! Python bindings for the `spikeguard` crate.
//!
//! Array functions take any 1-D array-like, convert it to contiguous float64
//! only when needed, and release the GIL while they compute.

use numpy::{PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `(z, anomaly)` arrays returned by the z-score functions.
type ScoreArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>);

fn value_error(e: spikeguard::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Borrows `obj` as a contiguous 1-D float64 array, converting it with
/// `numpy.ascontiguousarray` when it is anything else.
fn as_f64<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray1<'py, f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, f64>>()
        && a.is_contiguous()
    {
        return Ok(a);
    }
    let np = obj.py().import("numpy")?;
    let arr = np.getattr("ascontiguousarray")?.call1((obj, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "expected a 1-D array, got {ndim}-D"
        )));
    }
    arr.extract::<PyReadonlyArray1<'py, f64>>()
}

fn zscore_config(
    threshold: f64,
    warmup: usize,
    learn_anomalies: bool,
    relearn_after: Option<u32>,
    min_std: f64,
) -> spikeguard::ZScoreConfig {
    spikeguard::ZScoreConfig {
        threshold,
        warmup,
        learn_anomalies,
        relearn_after,
        min_std,
    }
}

fn run_zscore(det: &mut spikeguard::ZScoreDetector, xs: &[f64]) -> (Vec<f64>, Vec<bool>) {
    let mut z = Vec::with_capacity(xs.len());
    let mut flags = Vec::with_capacity(xs.len());
    for &x in xs {
        let s = det.update(x);
        z.push(s.z);
        flags.push(s.anomaly);
    }
    (z, flags)
}

/// Exponential moving average of `x`, seeded with the first finite sample.
/// NaN or infinite samples are gaps: NaN out, state unchanged.
#[pyfunction]
fn ema<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mut f = spikeguard::Ema::new(alpha).map_err(value_error)?;
    let x = as_f64(x)?;
    let xs = x.as_slice()?;
    let out: Vec<f64> = py.detach(|| xs.iter().map(|&v| f.update(v)).collect());
    Ok(PyArray1::from_vec(py, out))
}

/// Sliding RMS of `x` over `window` samples. Outputs NaN until
/// `min_periods` samples (default 1) have arrived, and for gaps.
#[pyfunction]
#[pyo3(signature = (x, window, min_periods=1))]
fn rolling_rms<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    window: usize,
    min_periods: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mut f = spikeguard::RollingRms::new(window, min_periods).map_err(value_error)?;
    let x = as_f64(x)?;
    let xs = x.as_slice()?;
    let out: Vec<f64> = py.detach(|| xs.iter().map(|&v| f.update(v)).collect());
    Ok(PyArray1::from_vec(py, out))
}

/// Scores every sample of `x` against a running baseline and returns
/// `(z, anomaly)` arrays. By default spikes are kept out of the baseline.
#[pyfunction]
#[pyo3(signature = (x, *, threshold=3.5, warmup=30, learn_anomalies=false, relearn_after=None, min_std=1e-9))]
#[allow(clippy::too_many_arguments)]
fn zscore<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    threshold: f64,
    warmup: usize,
    learn_anomalies: bool,
    relearn_after: Option<u32>,
    min_std: f64,
) -> PyResult<ScoreArrays<'py>> {
    let cfg = zscore_config(threshold, warmup, learn_anomalies, relearn_after, min_std);
    let mut det = spikeguard::ZScoreDetector::new(cfg).map_err(value_error)?;
    let x = as_f64(x)?;
    let xs = x.as_slice()?;
    let (z, flags) = py.detach(|| run_zscore(&mut det, xs));
    Ok((PyArray1::from_vec(py, z), PyArray1::from_vec(py, flags)))
}

/// Streaming exponential moving average.
#[pyclass(name = "Ema", module = "spikeguard")]
struct PyEma(spikeguard::Ema);

#[pymethods]
impl PyEma {
    #[new]
    fn new(alpha: f64) -> PyResult<Self> {
        Ok(Self(spikeguard::Ema::new(alpha).map_err(value_error)?))
    }

    /// Feeds one sample; returns the smoothed value (NaN for a gap).
    fn update(&mut self, x: f64) -> f64 {
        self.0.update(x)
    }

    /// Feeds an array of samples; returns the smoothed values.
    fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = as_f64(x)?;
        let xs = x.as_slice()?;
        let f = &mut self.0;
        let out: Vec<f64> = py.detach(|| xs.iter().map(|&v| f.update(v)).collect());
        Ok(PyArray1::from_vec(py, out))
    }

    /// The current smoothed value, or None before the first finite sample.
    #[getter]
    fn value(&self) -> Option<f64> {
        self.0.value()
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.0.alpha()
    }

    /// Forgets all samples.
    fn reset(&mut self) {
        self.0.reset();
    }

    fn __repr__(&self) -> String {
        format!(
            "Ema(alpha={:?}, value={})",
            self.0.alpha(),
            self.0
                .value()
                .map_or_else(|| "None".to_string(), |v| format!("{v:?}"))
        )
    }
}

/// Streaming sliding RMS.
#[pyclass(name = "RollingRms", module = "spikeguard")]
struct PyRollingRms(spikeguard::RollingRms);

#[pymethods]
impl PyRollingRms {
    #[new]
    #[pyo3(signature = (window, min_periods=1))]
    fn new(window: usize, min_periods: usize) -> PyResult<Self> {
        Ok(Self(
            spikeguard::RollingRms::new(window, min_periods).map_err(value_error)?,
        ))
    }

    /// Feeds one sample; returns the current RMS (NaN for a gap or while
    /// fewer than min_periods samples have arrived).
    fn update(&mut self, x: f64) -> f64 {
        self.0.update(x)
    }

    /// Feeds an array of samples; returns the RMS after each one.
    fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = as_f64(x)?;
        let xs = x.as_slice()?;
        let f = &mut self.0;
        let out: Vec<f64> = py.detach(|| xs.iter().map(|&v| f.update(v)).collect());
        Ok(PyArray1::from_vec(py, out))
    }

    #[getter]
    fn window(&self) -> usize {
        self.0.window()
    }

    /// Samples currently in the window.
    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// Forgets all samples.
    fn reset(&mut self) {
        self.0.reset();
    }

    fn __repr__(&self) -> String {
        format!(
            "RollingRms(window={}, filled={})",
            self.0.window(),
            self.0.len()
        )
    }
}

/// Streaming z-score spike detector.
#[pyclass(name = "ZScoreDetector", module = "spikeguard")]
struct PyZScoreDetector(spikeguard::ZScoreDetector);

#[pymethods]
impl PyZScoreDetector {
    #[new]
    #[pyo3(signature = (*, threshold=3.5, warmup=30, learn_anomalies=false, relearn_after=None, min_std=1e-9))]
    fn new(
        threshold: f64,
        warmup: usize,
        learn_anomalies: bool,
        relearn_after: Option<u32>,
        min_std: f64,
    ) -> PyResult<Self> {
        let cfg = zscore_config(threshold, warmup, learn_anomalies, relearn_after, min_std);
        Ok(Self(
            spikeguard::ZScoreDetector::new(cfg).map_err(value_error)?,
        ))
    }

    /// Scores one sample, then learns from it unless it is a spike.
    /// Returns `(z, anomaly)`; z is NaN during warm-up and for gaps.
    fn update(&mut self, x: f64) -> (f64, bool) {
        let s = self.0.update(x);
        (s.z, s.anomaly)
    }

    /// Scores an array of samples; returns `(z, anomaly)` arrays.
    fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<ScoreArrays<'py>> {
        let x = as_f64(x)?;
        let xs = x.as_slice()?;
        let det = &mut self.0;
        let (z, flags) = py.detach(|| run_zscore(det, xs));
        Ok((PyArray1::from_vec(py, z), PyArray1::from_vec(py, flags)))
    }

    /// Samples in the baseline.
    #[getter]
    fn count(&self) -> u64 {
        self.0.count()
    }

    /// Baseline mean (NaN when empty).
    #[getter]
    fn mean(&self) -> f64 {
        self.0.mean()
    }

    /// Baseline sample standard deviation (NaN with fewer than 2 samples).
    #[getter]
    fn std(&self) -> f64 {
        self.0.std()
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.0.config().threshold
    }

    /// Forgets the baseline.
    fn reset(&mut self) {
        self.0.reset();
    }

    fn __repr__(&self) -> String {
        let c = self.0.config();
        format!(
            "ZScoreDetector(threshold={:?}, warmup={}, learn_anomalies={}, relearn_after={}, count={})",
            c.threshold,
            c.warmup,
            if c.learn_anomalies { "True" } else { "False" },
            c.relearn_after
                .map_or_else(|| "None".to_string(), |n| n.to_string()),
            self.0.count()
        )
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(ema, m)?)?;
    m.add_function(wrap_pyfunction!(rolling_rms, m)?)?;
    m.add_function(wrap_pyfunction!(zscore, m)?)?;
    m.add_class::<PyEma>()?;
    m.add_class::<PyRollingRms>()?;
    m.add_class::<PyZScoreDetector>()?;
    Ok(())
}
