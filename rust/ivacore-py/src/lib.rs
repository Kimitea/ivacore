//! Python bindings: the module ivacore._core. Argument checks that depend on Python types live
//! here; everything else is in ivacore-core. The GIL is released while computing.
use core::{Dims, C32, C64};
use ivacore_core as core;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn err(e: core::Error) -> PyErr {
    PyValueError::new_err(e.0)
}

fn model(name: &str) -> PyResult<core::Model> {
    match name {
        "tvg" => Ok(core::Model::Tvg),
        "laplace" => Ok(core::Model::Laplace),
        _ => Err(PyValueError::new_err("model must be 'tvg' or 'laplace'")),
    }
}

fn method(name: &str) -> PyResult<core::Method> {
    name.parse().map_err(|_| PyValueError::new_err(format!("unknown method {name:?}")))
}

/// Contents of an array in row-major order, whatever its memory layout is.
fn flat<T: Element + Copy, D: numpy::ndarray::Dimension>(
    a: &numpy::PyReadonlyArray<'_, T, D>,
) -> Vec<T> {
    a.as_array().iter().copied().collect()
}

fn dims<T: Element>(x: &PyReadonlyArray3<'_, T>) -> Dims {
    let s = x.shape();
    Dims { freqs: s[0], channels: s[1], frames: s[2] }
}

/// (W, X) checked for matching shapes.
fn pair<T: Element + Copy>(
    w: &PyReadonlyArray3<'_, T>,
    x: &PyReadonlyArray3<'_, T>,
) -> PyResult<(Vec<T>, Vec<T>, Dims)> {
    let d = dims(x);
    if w.shape() != [d.freqs, d.channels, d.channels] || d.is_empty() {
        return Err(PyValueError::new_err("W and X shapes do not match"));
    }
    Ok((flat(w), flat(x), d))
}

fn array3<'py, T: Element>(
    py: Python<'py>,
    v: Vec<T>,
    shape: [usize; 3],
) -> PyResult<Bound<'py, PyArray3<T>>> {
    v.into_pyarray(py).reshape(shape)
}

fn array2<'py>(
    py: Python<'py>,
    v: Vec<f64>,
    channels: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = v.len() / channels;
    PyArray1::from_vec(py, v).reshape([n, channels])
}

type Filters<'py> = Bound<'py, PyArray3<C32>>;

#[pyfunction]
fn identity<'py>(py: Python<'py>, freqs: usize, m: usize) -> PyResult<Filters<'py>> {
    array3(py, core::identity(freqs, m), [freqs, m, m])
}

#[pyfunction]
#[pyo3(signature = (w, x, model="tvg", skip_silent=true, return_factor=false, normalized=true))]
fn sweep<'py>(
    py: Python<'py>,
    w: PyReadonlyArray3<'py, C32>,
    x: PyReadonlyArray3<'py, C32>,
    model: &str,
    skip_silent: bool,
    return_factor: bool,
    normalized: bool,
) -> PyResult<Py<PyAny>> {
    let kind = self::model(model)?;
    let (mut w, x, d) = pair(&w, &x)?;
    let factor = py.detach(|| core::sweep(&mut w, &x, d, kind, skip_silent, normalized));
    let w = array3(py, w, [d.freqs, d.channels, d.channels])?;
    Ok(if return_factor {
        (w, PyArray1::from_vec(py, factor)).into_pyobject(py)?.into_any().unbind()
    } else {
        w.into_any().unbind()
    })
}

#[pyfunction]
#[pyo3(signature = (w, x, edges, widths, skip_silent=true, normalized=true))]
fn sweep_band<'py>(
    py: Python<'py>,
    w: PyReadonlyArray3<'py, C32>,
    x: PyReadonlyArray3<'py, C32>,
    edges: Vec<usize>,
    widths: Vec<usize>,
    skip_silent: bool,
    normalized: bool,
) -> PyResult<Filters<'py>> {
    let (mut w, x, d) = pair(&w, &x)?;
    let mut next = 0;
    let contiguous = edges.len() == widths.len()
        && edges.iter().zip(&widths).all(|(&e, &n)| {
            let ok = e == next && n > 0;
            next = e + n;
            ok
        });
    if !contiguous || next != d.freqs {
        return Err(PyValueError::new_err("edges and widths must cover the bins in order"));
    }
    py.detach(|| core::sweep_band(&mut w, &x, d, &edges, skip_silent, normalized));
    array3(py, w, [d.freqs, d.channels, d.channels])
}

#[pyfunction]
#[pyo3(signature = (x, w0=None, n_iter=6, th_w=4, th_d=2, normalized=true))]
fn subband_split<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, C32>,
    w0: Option<PyReadonlyArray3<'py, C32>>,
    n_iter: usize,
    th_w: usize,
    th_d: usize,
    normalized: bool,
) -> PyResult<Filters<'py>> {
    let d = dims(&x);
    if d.is_empty() || th_w == 0 || th_d == 0 {
        return Err(PyValueError::new_err("empty X or zero subband parameter"));
    }
    let (mut w, x) = match w0 {
        Some(w0) => {
            let (w, x, _) = pair(&w0, &x)?;
            (w, x)
        }
        None => (core::identity(d.freqs, d.channels), flat(&x)),
    };
    py.detach(|| core::subband_split(&mut w, &x, d, n_iter, th_w, th_d, normalized));
    array3(py, w, [d.freqs, d.channels, d.channels])
}

#[pyfunction]
#[pyo3(signature = (w, x, levels=vec![16, 64, 256], n_iter=3, normalized=true))]
fn band_refine<'py>(
    py: Python<'py>,
    w: PyReadonlyArray3<'py, C32>,
    x: PyReadonlyArray3<'py, C32>,
    levels: Vec<usize>,
    n_iter: usize,
    normalized: bool,
) -> PyResult<Filters<'py>> {
    let (mut w, x, d) = pair(&w, &x)?;
    if levels.contains(&0) {
        return Err(PyValueError::new_err("band counts must be positive"));
    }
    py.detach(|| core::band_refine(&mut w, &x, d, &levels, n_iter, normalized));
    array3(py, w, [d.freqs, d.channels, d.channels])
}

#[pyfunction]
#[pyo3(signature = (x, w0=None, n_iter=100, model="laplace", normalized=true))]
fn auxiva_ip<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, C32>,
    w0: Option<PyReadonlyArray3<'py, C32>>,
    n_iter: usize,
    model: &str,
    normalized: bool,
) -> PyResult<Filters<'py>> {
    let kind = self::model(model)?;
    let d = dims(&x);
    if d.is_empty() {
        return Err(PyValueError::new_err("empty X"));
    }
    let w0 = match w0 {
        Some(w0) => pair(&w0, &x)?.0,
        None => core::identity(d.freqs, d.channels),
    };
    let wide = |v: &C32| C64::new(v.re as f64, v.im as f64);
    let x: Vec<C64> = flat(&x).iter().map(wide).collect();
    let mut w: Vec<C64> = w0.iter().map(wide).collect();
    py.detach(|| core::auxiva_ip(&mut w, &x, d, n_iter, kind, normalized));
    let w = w.iter().map(|v| C32::new(v.re as f32, v.im as f32)).collect();
    array3(py, w, [d.freqs, d.channels, d.channels])
}

#[pyfunction]
#[pyo3(signature = (x, method="ss-band-tvg", w0=None, n_iter=None, normalize=true, n_src=None))]
fn estimate<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, C64>,
    method: &str,
    w0: Option<PyReadonlyArray3<'py, C32>>,
    n_iter: Option<usize>,
    normalize: bool,
    n_src: Option<usize>,
) -> PyResult<Filters<'py>> {
    let method = self::method(method)?;
    let options = core::EstimateOptions { method, n_iter, normalize, sources: n_src };
    let d = dims(&x);
    let w0 = w0.map(|w| flat(&w));
    let x = flat(&x);
    let w = py.detach(|| core::estimate(&x, d, w0.as_deref(), options)).map_err(err)?;
    array3(py, w, [d.freqs, n_src.unwrap_or(d.channels), d.channels])
}

#[pyfunction]
fn estimate_noise<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, C64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, usize, f64)> {
    let d = dims(&x);
    let x = flat(&x);
    let e = py.detach(|| core::estimate_noise(&x, d)).map_err(err)?;
    Ok((PyArray1::from_vec(py, e.sigma2), e.snr_db, e.tone_bins, e.tone_fraction))
}

#[pyfunction]
fn select_outputs<'py>(
    py: Python<'py>,
    w: PyReadonlyArray3<'py, C32>,
    x: PyReadonlyArray3<'py, C64>,
    keep: usize,
) -> PyResult<Filters<'py>> {
    let d = dims(&x);
    let n = w.shape()[1];
    if d.is_empty() || w.shape() != [d.freqs, n, d.channels] {
        return Err(PyValueError::new_err("W and X shapes do not match"));
    }
    if keep < 1 || keep > n {
        return Err(PyValueError::new_err("keep must be between 1 and the number of outputs"));
    }
    let (w, x) = (flat(&w), flat(&x));
    let out = py.detach(|| core::select_outputs(&w, &x, d, keep));
    array3(py, out, [d.freqs, keep, d.channels])
}

#[pyfunction]
#[pyo3(signature = (w, x, per_output=false))]
fn project_back<'py>(
    py: Python<'py>,
    w: PyReadonlyArray3<'py, C32>,
    x: PyReadonlyArray3<'py, C64>,
    per_output: bool,
) -> PyResult<Bound<'py, PyArray3<C64>>> {
    let d = dims(&x);
    let n = w.shape()[1];
    if d.is_empty() || n == 0 || w.shape() != [d.freqs, n, d.channels] {
        return Err(PyValueError::new_err("W and X shapes do not match"));
    }
    let (w, x) = (flat(&w), flat(&x));
    let y = py.detach(|| core::project_back(&w, &x, d, per_output));
    array3(py, y, [d.freqs, n, d.frames])
}

fn config(nfft: usize, hop: usize) -> PyResult<core::StftConfig> {
    core::StftConfig::new(nfft, hop).map_err(err)
}

#[pyfunction]
fn stft<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    nfft: usize,
    hop: usize,
) -> PyResult<Bound<'py, PyArray3<C64>>> {
    let cfg = config(nfft, hop)?;
    let channels = x.shape()[1];
    if channels == 0 {
        return Err(PyValueError::new_err("x must have shape (samples, channels)"));
    }
    let x = flat(&x);
    let (spec, d) = py.detach(|| core::Stft::new(cfg).forward(&x, channels));
    array3(py, spec, [d.freqs, d.channels, d.frames])
}

#[pyfunction]
fn istft<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, C64>,
    nfft: usize,
    hop: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cfg = config(nfft, hop)?;
    let d = dims(&x);
    if d.freqs != cfg.freqs() || d.channels == 0 || d.frames == 0 {
        return Err(PyValueError::new_err("X does not match the STFT configuration"));
    }
    let x = flat(&x);
    let y = py.detach(|| core::Stft::new(cfg).inverse(&x, d));
    let n = y.len() / d.channels;
    PyArray1::from_vec(py, y).reshape([n, d.channels])
}

#[pyclass]
// (separator, input channels, output sources)
struct OnlineSeparator(core::OnlineSeparator, usize, usize);

#[pymethods]
impl OnlineSeparator {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        method: &str,
        nfft: usize,
        hop: usize,
        start_frames: usize,
        update_frames: usize,
        buffer_frames: usize,
        lookahead: bool,
        passthrough: bool,
        normalize: bool,
        channels: usize,
        sources: usize,
    ) -> PyResult<Self> {
        if sources < 2 || sources > channels {
            return Err(PyValueError::new_err("n_src must be between 2 and channels"));
        }
        if channels < 2 {
            return Err(PyValueError::new_err("channels must be at least 2"));
        }
        if start_frames == 0 || update_frames == 0 || buffer_frames == 0 {
            return Err(PyValueError::new_err("frame counts must be positive"));
        }
        Ok(Self(
            core::OnlineSeparator::new(core::OnlineConfig {
                method: self::method(method)?,
                stft: config(nfft, hop)?,
                start_frames,
                update_frames,
                buffer_frames,
                mode: if lookahead { core::Mode::Lookahead } else { core::Mode::Causal },
                startup: if passthrough {
                    core::Startup::Passthrough
                } else {
                    core::Startup::Delayed
                },
                normalize,
                channels,
                sources,
            }),
            channels,
            sources,
        ))
    }

    fn process<'py>(
        &mut self,
        py: Python<'py>,
        chunk: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if chunk.shape()[1] != self.1 {
            return Err(PyValueError::new_err("chunk has the wrong number of channels"));
        }
        let chunk = flat(&chunk);
        let out = py.detach(|| self.0.process(&chunk)).map_err(err)?;
        array2(py, out, self.2)
    }

    fn flush<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let out = py.detach(|| self.0.flush()).map_err(err)?;
        array2(py, out, self.2)
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    macro_rules! add {
        ($($f:ident),*) => { $( m.add_function(wrap_pyfunction!($f, m)?)?; )* };
    }
    add!(
        identity,
        sweep,
        sweep_band,
        subband_split,
        band_refine,
        auxiva_ip,
        estimate,
        estimate_noise,
        select_outputs,
        project_back,
        stft,
        istft
    );
    m.add_class::<OnlineSeparator>()
}
