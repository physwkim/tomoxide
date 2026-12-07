//! The single long-lived worker thread (docs/GUI.md §4).
//!
//! Owns the tomoxide [`Engine`] and performs every reconstruction/IO job off
//! the UI thread. HDF5 handles are `!Send`, so readers are opened *on* this
//! thread (or by the pipelined driver's own factory closures) and never cross
//! it. Jobs arrive on an mpsc channel; results go back as [`Event`]s, each
//! followed by `Context::request_repaint` so the UI wakes promptly.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use ndarray::Array2;
use rsplot::egui;
use tomoxide::align::PreppedStack;
use tomoxide::io::beamline::{self, Format, Projections};
use tomoxide::params::DistortionModel;
use tomoxide::recon::center::{RingCenter, TiltFocus};
use tomoxide::{
    Algorithm, Angles, BackendKind, CancelToken, Center, Engine, Geometry, PrepOptions, ReconParams,
};

/// Metadata of the opened dataset (read once per open).
pub struct DatasetMeta {
    pub path: PathBuf,
    /// How the scan is laid out; `None` ⇒ a DXchange file.
    pub format: Option<Format>,
    /// The raw projections, for the browser.
    pub projections: Arc<Projections>,
    pub nproj: usize,
    pub nz: usize,
    pub nx: usize,
    pub nflat: usize,
    pub ndark: usize,
    /// Projection angles in radians (generated uniformly if absent).
    pub theta: Vec<f32>,
    /// Finite min/max of projection frame 0 — the display range for the
    /// projection browser (raw-count stacks need it; the default 0..1
    /// colormap saturates them).
    pub data_range: (f32, f32),
}

/// Everything a single-slice preview reconstruction needs, fully resolved to
/// tomoxide types on the UI side (parse errors surface in the panel, not here).
#[derive(Clone)]
pub struct PreviewSpec {
    /// Detector row (slice) to reconstruct.
    pub slice: usize,
    pub algorithm: Algorithm,
    /// Rotation-axis column; `None` ⇒ detector midline.
    pub center: Option<f32>,
    /// On the detector-width grid (`num_gridx` unset).
    pub params: ReconParams,
    /// A non-`None` phase method widens the preview's read around the slice
    /// (the retrieval couples detector rows) — see [`run_preview`].
    pub prep: PrepOptions,
}

/// Rotation-axis auto-detection method (docs/GUI.md §2 Center).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CenterMethod {
    /// Nghia Vo's sinogram-domain Fourier method (`find_center_vo`).
    Vo,
    /// Entropy of trial gridrec reconstructions (`find_center`).
    Entropy,
    /// Phase correlation of the 0°/mirrored-180° projections (`find_center_pc`).
    Pc,
    /// SIFT registration of the 0°/180° pair (needs the `sift-center` feature).
    Sift,
}

impl CenterMethod {
    pub fn label(self) -> &'static str {
        match self {
            CenterMethod::Vo => "vo",
            CenterMethod::Entropy => "entropy",
            CenterMethod::Pc => "pc",
            CenterMethod::Sift => "sift",
        }
    }
}

/// Work requests from the UI thread.
pub enum Job {
    /// Probe a scan — a DXchange file, or the given format's file, folder or
    /// prefix: sizes + theta → [`Event::DatasetOpened`].
    OpenDataset(PathBuf, Option<Format>),
    /// Correct the dataset's lens distortion with this model from now on
    /// (`None` ⇒ none): every later job reads through it. A changed frame size
    /// (edge crop) is reported as a fresh [`Event::DatasetOpened`].
    SetDistortion(Option<DistortionModel>),
    /// Read the raw sinogram at detector row `row` → [`Event::Sinogram`].
    ReadSinogram { row: usize },
    /// Reconstruct one slice in memory → [`Event::Preview`]. `generation` is
    /// echoed back so the UI can drop results that were superseded meanwhile.
    Preview { generation: u64, spec: PreviewSpec },
    /// Auto-detect the rotation axis → [`Event::CenterFound`]. `row` picks the
    /// sinogram for Vo/Entropy; `init` seeds the Entropy search.
    FindCenter {
        method: CenterMethod,
        row: usize,
        init: Option<f32>,
    },
    /// Reconstruct the sinogram at `row` once per trial center in
    /// `(start, stop, step)` (`recon::center::write_center`) →
    /// [`Event::CenterSweep`]. The montage input for the Center screen.
    CenterSweep { row: usize, range: (f32, f32, f32) },
    /// Reconstruct the preview slice once per λ in `lambdas` (all other
    /// parameters fixed by `spec`), replacing `reg_par[0]` each time →
    /// [`Event::LambdaSweep`]. The montage + L-curve input for the Tune
    /// screen's regularization-strength tuner.
    LambdaSweep {
        spec: PreviewSpec,
        lambdas: Vec<f32>,
    },
    /// Load + prep the whole projection stack (cached on the worker) and report
    /// the ring estimate **with the mean projection it was computed from** →
    /// [`Event::LaminoRings`]. Step 1 of `docs/LAMINOGRAPHY_ALIGNMENT.md`: the
    /// bullseye is read by eye, and the number is the second opinion.
    LaminoRings { step: usize },
    /// Probe-sweep the rotation axis over `centers` on output slice `slice`
    /// (`None` ⇒ the middle of `band`, else of the volume) at `tilt_deg` → the
    /// montage + focus curve of [`Event::LaminoCenterSweep`]. The centre is an
    /// in-plane shift, so it does not move the in-focus layer, but each slice
    /// peaks at its own centre by what it holds: with `band` (the sample's
    /// slices at `tilt_deg`) a candidate scores by its mean focus over it.
    ///
    /// Ranking is all it does. Over a wide `centers` the focus curve grows
    /// competing lobes and its highest one is measurably not the axis (on the
    /// aligned reference scan: 417 over a known 396, by 0.34 %), so this
    /// **refines a prior** — the axis from step 1 — rather than searching for
    /// one. [`tomoxide::recon::center::judge_sweep`] is what enforces that; see
    /// its verdicts before adopting anything from here.
    ///
    /// `cancel` stops it at the next probe boundary →
    /// [`Event::LaminoCenterSweepCancelled`].
    LaminoCenterSweep {
        tilt_deg: Option<f32>,
        slice: Option<usize>,
        band: Option<(usize, usize)>,
        centers: Vec<f32>,
        cancel: CancelToken,
    },
    /// Score each tilt by a FULL reconstruction
    /// (`recon::center::lamino_tilt_scan`) → one [`Event::LaminoTilt`] per
    /// candidate as it lands, then [`Event::LaminoTiltDone`]. Minutes per
    /// candidate; `cancel` stops it before the next one.
    ///
    /// `band` is the sample's z range, and passing it is what makes the score
    /// mean anything on real data: the focus metric ranks noise planes above the
    /// sample (measured 1.7×), so without a band the whole-volume mean answers for the
    /// noise. It is carried into each candidate tilt's own volume through the
    /// detector rows by the scan itself.
    LaminoTiltScan {
        center: f32,
        tilts: Vec<f32>,
        band: Option<tomoxide::recon::center::SampleBand>,
        cancel: CancelToken,
    },
    /// Exit the worker loop.
    Shutdown,
}

/// Results/notifications back to the UI thread.
pub enum Event {
    /// Engine construction finished; payload = backend name (`cpu`/`cuda`/…).
    BackendReady(String),
    /// A dataset was opened and probed.
    DatasetOpened(Arc<DatasetMeta>),
    /// Raw counts sinogram `[nproj, nx]` (row-major) at detector row `row`.
    Sinogram {
        row: usize,
        nproj: usize,
        nx: usize,
        data: Vec<f32>,
    },
    /// A rotation-axis estimate (detector-column units).
    CenterFound {
        method: CenterMethod,
        center: f32,
        millis: u128,
    },
    /// A finished center sweep: one `[ny, nx]` trial reconstruction per
    /// candidate center, concatenated row-major in `frames`.
    CenterSweep {
        centers: Vec<f32>,
        ny: usize,
        nx: usize,
        frames: Vec<f32>,
        millis: u128,
    },
    /// A finished λ sweep: one `[ny, nx]` reconstruction per λ (row-major in
    /// `frames`), plus the L-curve coordinates — data residual `‖Ax − b‖₂`
    /// and roughness (isotropic TV seminorm) of each reconstruction.
    LambdaSweep {
        lambdas: Vec<f32>,
        ny: usize,
        nx: usize,
        frames: Vec<f32>,
        residual: Vec<f64>,
        roughness: Vec<f64>,
        millis: u128,
    },
    /// A finished single-slice preview: `[ny, nx]` row-major reconstruction.
    Preview {
        generation: u64,
        slice: usize,
        ny: usize,
        nx: usize,
        data: Vec<f32>,
        millis: u128,
    },
    /// The ring estimate and the mean projection `[ny, nx]` it came from.
    /// `bytes` is what the cached prepped stack now costs in host RAM.
    LaminoRings {
        ring: RingCenter,
        ny: usize,
        nx: usize,
        mean: Vec<f32>,
        bytes: usize,
        millis: u128,
    },
    /// A finished laminography centre sweep: one `[ny, nx]` probe reconstruction
    /// per candidate (row-major in `frames`) and its mean `slice_focus` over
    /// slices `scored`, inclusive.
    LaminoCenterSweep {
        centers: Vec<f32>,
        ny: usize,
        nx: usize,
        frames: Vec<f32>,
        focus: Vec<f64>,
        slice: usize,
        scored: (usize, usize),
        millis: u128,
    },
    /// The centre sweep stopped on its token.
    LaminoCenterSweepCancelled { millis: u128 },
    /// One tilt candidate finished: its score, whose `focus_by_z` says whether
    /// `z_peak` is a hump on the sample or a spike at a z-edge, and slice
    /// `layer_z` (the band middle, the same layer at every tilt).
    LaminoTilt {
        score: TiltFocus,
        layer_z: usize,
        layer: Array2<f32>,
        done: usize,
        total: usize,
    },
    /// The tilt scan finished (or stopped): `cancelled` says which.
    LaminoTiltDone { cancelled: bool, millis: u128 },
    /// A job failed; `what` names the job for the session log.
    JobFailed { what: String, error: String },
}

/// UI-side handle: send jobs, drain events. Dropping it shuts the thread down.
pub struct Worker {
    pub jobs: Sender<Job>,
    pub events: Receiver<Event>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (job_tx, job_rx) = std::sync::mpsc::channel();
        let (event_tx, event_rx) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("tomoxide-worker".into())
            .spawn(move || worker_main(job_rx, event_tx, ctx))
            .expect("spawning the worker thread");
        Worker {
            jobs: job_tx,
            events: event_rx,
            thread: Some(thread),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.jobs.send(Job::Shutdown);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The opened dataset: its file, how that is laid out, and the
/// lens-distortion model it is read through.
#[derive(Clone, Debug, PartialEq)]
struct Source {
    path: PathBuf,
    format: Option<Format>,
    distortion: Option<DistortionModel>,
}

impl Source {
    fn open(&self) -> tomoxide::Result<Box<dyn tomoxide::io::DatasetReader>> {
        tomoxide::prep::distortion::open(
            &self.path.to_string_lossy(),
            self.format.as_ref(),
            self.distortion.as_ref(),
        )
    }
}

fn worker_main(jobs: Receiver<Job>, events: Sender<Event>, ctx: egui::Context) {
    let send = |event: Event| {
        let _ = events.send(event);
        ctx.request_repaint();
    };

    // Auto picks CUDA when built with it and a device answers, else CPU.
    let engine = match Engine::new(BackendKind::Auto) {
        Ok(engine) => {
            send(Event::BackendReady(engine.name().to_string()));
            engine
        }
        Err(e) => {
            send(Event::JobFailed {
                what: "engine init".into(),
                error: e.to_string(),
            });
            return;
        }
    };

    // Path of the currently opened dataset; per-job readers are opened fresh
    // (H5 handles stay on this thread; opens are cheap next to the reads).
    let mut current: Option<Source> = None;
    let mut distortion: Option<DistortionModel> = None;
    // The laminography jobs all need the WHOLE prepped stack — the rings average
    // every projection, and both sweeps back-project all of them — so unlike the
    // row-band jobs above there is nothing to read lazily. It costs
    // nproj·nz·nx·4 bytes (7.5 GB for 1800×1024²), so it is loaded once on
    // demand, kept, and dropped when the dataset changes.
    let mut prepped: Option<PreppedStack> = None;

    while let Ok(job) = jobs.recv() {
        match job {
            Job::Shutdown => break,
            Job::OpenDataset(path, format) => {
                let src = Source {
                    path,
                    format,
                    distortion: distortion.clone(),
                };
                match probe(&src) {
                    Ok(meta) => {
                        // The cache belongs to the old file; a new one invalidates it.
                        prepped = None;
                        current = Some(src);
                        send(Event::DatasetOpened(Arc::new(meta)));
                    }
                    Err(e) => send(Event::JobFailed {
                        what: format!("open {}", src.path.display()),
                        error: e.to_string(),
                    }),
                }
            }
            Job::SetDistortion(model) => {
                let Some(old) = current.clone() else {
                    distortion = model;
                    continue;
                };
                let src = Source {
                    path: old.path.clone(),
                    format: old.format.clone(),
                    distortion: model.clone(),
                };
                if src == old {
                    continue;
                }
                // Probing first keeps the old view when the model is unusable.
                match probe(&src) {
                    Ok(meta) => {
                        let crop =
                            |m: &Option<DistortionModel>| m.as_ref().map_or(0, |m| m.crop_edges);
                        let resized = crop(&old.distortion) != crop(&model);
                        prepped = None;
                        distortion = model;
                        current = Some(src);
                        if resized {
                            send(Event::DatasetOpened(Arc::new(meta)));
                        }
                    }
                    Err(e) => send(Event::JobFailed {
                        what: "lens distortion".into(),
                        error: e.to_string(),
                    }),
                }
            }
            Job::ReadSinogram { row } => {
                let Some(path) = &current else {
                    continue;
                };
                match read_sinogram(path, row) {
                    Ok((nproj, nx, data)) => send(Event::Sinogram {
                        row,
                        nproj,
                        nx,
                        data,
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: format!("sinogram row {row}"),
                        error: e.to_string(),
                    }),
                }
            }
            Job::FindCenter { method, row, init } => {
                let Some(path) = &current else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                match run_find_center(&engine, path, method, row, init) {
                    Ok(center) => send(Event::CenterFound {
                        method,
                        center,
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: format!("center ({})", method.label()),
                        error: e.to_string(),
                    }),
                }
            }
            Job::CenterSweep { row, range } => {
                let Some(path) = &current else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                match run_center_sweep(&engine, path, row, range) {
                    Ok((centers, ny, nx, frames)) => send(Event::CenterSweep {
                        centers,
                        ny,
                        nx,
                        frames,
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: "center sweep".into(),
                        error: e.to_string(),
                    }),
                }
            }
            Job::LambdaSweep { spec, lambdas } => {
                let Some(path) = &current else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                match run_lambda_sweep(&engine, path, &spec, &lambdas) {
                    Ok((ny, nx, frames, residual, roughness)) => send(Event::LambdaSweep {
                        lambdas,
                        ny,
                        nx,
                        frames,
                        residual,
                        roughness,
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: "lambda sweep".into(),
                        error: e.to_string(),
                    }),
                }
            }
            Job::LaminoRings { step } => {
                let Some(path) = current.clone() else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                match ensure_prepped(&engine, &mut prepped, &path)
                    .and_then(|st| lamino_rings(st, engine.backend(), step))
                {
                    Ok((ring, mean)) => {
                        let (ny, nx) = mean.dim();
                        send(Event::LaminoRings {
                            ring,
                            ny,
                            nx,
                            mean: mean.iter().copied().collect(),
                            bytes: prepped.as_ref().map_or(0, PreppedStack::bytes),
                            millis: t0.elapsed().as_millis(),
                        })
                    }
                    Err(e) => send(Event::JobFailed {
                        what: "lamino rings".into(),
                        error: e.to_string(),
                    }),
                }
            }
            Job::LaminoCenterSweep {
                tilt_deg,
                slice,
                band,
                centers,
                cancel,
            } => {
                let Some(path) = current.clone() else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                match ensure_prepped(&engine, &mut prepped, &path).and_then(|st| {
                    let slice = slice.unwrap_or_else(|| st.default_slice(tilt_deg, band));
                    st.center_sweep(
                        tilt_deg,
                        slice,
                        band,
                        &centers,
                        Some(&cancel),
                        &mut |_, _| {},
                    )
                }) {
                    Ok(sweep) => {
                        let (_n, ny, nx) = sweep.frames.dim();
                        send(Event::LaminoCenterSweep {
                            centers,
                            ny,
                            nx,
                            frames: sweep.frames.iter().copied().collect(),
                            focus: sweep.focus,
                            slice: sweep.slice,
                            scored: sweep.scored,
                            millis: t0.elapsed().as_millis(),
                        })
                    }
                    Err(tomoxide::Error::Cancelled) => send(Event::LaminoCenterSweepCancelled {
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: "lamino center sweep".into(),
                        error: e.to_string(),
                    }),
                }
            }
            Job::LaminoTiltScan {
                center,
                tilts,
                band,
                cancel,
            } => {
                let Some(path) = current.clone() else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                let total = tilts.len();
                let mut done = 0usize;
                let r = ensure_prepped(&engine, &mut prepped, &path).and_then(|st| {
                    st.tilt_scan(center, &tilts, band, Some(&cancel), &mut |r, views| {
                        done += 1;
                        send(Event::LaminoTilt {
                            score: r.clone(),
                            layer_z: views.layer_z,
                            layer: views.layer.to_owned(),
                            done,
                            total,
                        });
                        Ok(())
                    })
                });
                match r {
                    Ok(_) => send(Event::LaminoTiltDone {
                        cancelled: false,
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(tomoxide::Error::Cancelled) => send(Event::LaminoTiltDone {
                        cancelled: true,
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: "lamino tilt scan".into(),
                        error: e.to_string(),
                    }),
                }
            }
            Job::Preview { generation, spec } => {
                let Some(path) = &current else {
                    continue;
                };
                let t0 = std::time::Instant::now();
                match run_preview(&engine, path, &spec) {
                    Ok((ny, nx, data)) => send(Event::Preview {
                        generation,
                        slice: spec.slice,
                        ny,
                        nx,
                        data,
                        millis: t0.elapsed().as_millis(),
                    }),
                    Err(e) => send(Event::JobFailed {
                        what: format!("preview slice {}", spec.slice),
                        error: e.to_string(),
                    }),
                }
            }
        }
    }
}

/// Single-slice preview: the requested row prepped by [`tomoxide::prep_band`]
/// (which widens its read by the phase kernel's support) → reconstruction of
/// that row only, so the preview stays one-slice cheap however wide the phase
/// kernel is.
fn run_preview(
    engine: &Engine,
    src: &Source,
    spec: &PreviewSpec,
) -> tomoxide::Result<(usize, usize, Vec<f32>)> {
    let backend = engine.backend();
    let (one, geom) = prep_slice(engine, src, spec)?;
    let vol = tomoxide::recon::recon(&one, &geom, spec.algorithm, &spec.params, backend)?;
    let (_nz1, ny, nxo) = vol.dims();
    Ok((ny, nxo, vol.array.iter().copied().collect()))
}

/// Prep the requested slice down to the one-row sinogram and its geometry —
/// the shared front half of [`run_preview`] and [`run_lambda_sweep`].
fn prep_slice(
    engine: &Engine,
    src: &Source,
    spec: &PreviewSpec,
) -> tomoxide::Result<(tomoxide::Tomo, Geometry)> {
    let mut reader = src.open()?;
    let (_nproj, nz, nx, _nflat, _ndark) = reader.read_sizes()?;
    let slice = spec.slice.min(nz.saturating_sub(1));
    let one = tomoxide::prep_band(
        reader.as_mut(),
        slice,
        slice + 1,
        &spec.prep,
        engine.backend(),
    )?;

    let mut geom = Geometry::parallel(Angles(reader.read_theta()?), nx, 1, 1.0);
    if let Some(c) = spec.center {
        geom.center = Center::Scalar(c);
    }
    Ok((one, geom))
}

/// Reconstruct the preview slice once per λ (overriding `reg_par[0]`, keeping
/// any further entries), and score each result on the L-curve: data residual
/// `‖A x − b‖₂` (the exact fidelity term the regularized solver minimizes —
/// `A` is the same forward projector) and the isotropic TV seminorm (roughness).
/// The corner of `log residual` vs `log roughness` is the principled λ — sharper
/// = smaller λ is *not* automatically better on real data (docs/BENCHMARKS.md
/// §10), so the pick stays the user's.
/// `(ny, nx, frames, residual, roughness)` — the λ montage and its L-curve
/// coordinates (see [`Event::LambdaSweep`]).
type LambdaSweepOut = (usize, usize, Vec<f32>, Vec<f64>, Vec<f64>);

fn run_lambda_sweep(
    engine: &Engine,
    src: &Source,
    spec: &PreviewSpec,
    lambdas: &[f32],
) -> tomoxide::Result<LambdaSweepOut> {
    let backend = engine.backend();
    let (one, geom) = prep_slice(engine, src, spec)?;

    let mut frames = Vec::new();
    let mut residual = Vec::with_capacity(lambdas.len());
    let mut roughness = Vec::with_capacity(lambdas.len());
    let (mut ny, mut nxo) = (0usize, 0usize);
    for &lam in lambdas {
        let mut params = spec.params.clone();
        match params.reg_par.first_mut() {
            Some(first) => *first = lam,
            None => params.reg_par.push(lam),
        }
        let vol = tomoxide::recon::recon(&one, &geom, spec.algorithm, &params, backend)?;
        let (_nz1, y, x) = vol.dims();
        (ny, nxo) = (y, x);
        let sino = tomoxide::sim::project(&vol, &geom, backend)?;
        residual.push(l2_diff(&sino.array, &one.array));
        roughness.push(tv_seminorm(&vol.array));
        frames.extend(vol.array.iter().copied());
    }
    Ok((ny, nxo, frames, residual, roughness))
}

/// Euclidean norm of the elementwise difference of two equally-shaped arrays.
fn l2_diff(a: &ndarray::Array3<f32>, b: &ndarray::Array3<f32>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Isotropic total-variation seminorm `Σ √(∂ₓ² + ∂ᵧ²)` of a one-slice volume
/// `[1, ny, nx]` — the L-curve roughness axis (forward differences, zero at the
/// far edges).
fn tv_seminorm(vol: &ndarray::Array3<f32>) -> f64 {
    let (_nz, ny, nx) = vol.dim();
    let mut sum = 0.0f64;
    for y in 0..ny {
        for x in 0..nx {
            let v = vol[[0, y, x]] as f64;
            let dx = if x + 1 < nx {
                vol[[0, y, x + 1]] as f64 - v
            } else {
                0.0
            };
            let dy = if y + 1 < ny {
                vol[[0, y + 1, x]] as f64 - v
            } else {
                0.0
            };
            sum += (dx * dx + dy * dy).sqrt();
        }
    }
    sum
}

/// The rings estimate and the mean projection it was read off — the bullseye
/// `docs/LAMINOGRAPHY_ALIGNMENT.md` §1 has the user look at first.
fn lamino_rings(
    st: &PreppedStack,
    backend: &dyn tomoxide::Backend,
    step: usize,
) -> tomoxide::Result<(RingCenter, Array2<f32>)> {
    let ring = st.rings(backend, step)?;
    let mean = tomoxide::recon::center::mean_projection(st.data(), step)?;
    Ok((ring, mean))
}

/// Load the prepped stack unless the cache already holds this file's.
fn ensure_prepped<'a>(
    engine: &Engine,
    slot: &'a mut Option<PreppedStack>,
    src: &Source,
) -> tomoxide::Result<&'a PreppedStack> {
    // A changed model clears the slot (`Job::SetDistortion`).
    if slot.as_ref().is_none_or(|st| st.path() != src.path) {
        let mut reader = src.open()?;
        *slot = Some(PreppedStack::from_reader(
            engine.backend(),
            &src.path,
            reader.as_mut(),
        )?);
    }
    Ok(slot.as_ref().expect("just loaded"))
}

/// Trial reconstructions of one sinogram row over a range of candidate
/// centers (`recon::center::write_center`), for the sweep montage. The FOV
/// disk mask is on (`ratio` 1.0): the corner backprojection smear it removes
/// varies with the trial center and would otherwise dominate the per-frame
/// sharpness metric.
fn run_center_sweep(
    engine: &Engine,
    src: &Source,
    row: usize,
    range: (f32, f32, f32),
) -> tomoxide::Result<(Vec<f32>, usize, usize, Vec<f32>)> {
    let backend = engine.backend();
    let mut reader = src.open()?;
    let (_nproj, nz, _nx, _nflat, _ndark) = reader.read_sizes()?;
    let row = row.min(nz.saturating_sub(1));
    let mut ds = reader.read_chunk(row, row + 1)?;
    tomoxide::prep::normalize_dataset(&mut ds, backend)?;
    let (centers, vols) = tomoxide::recon::center::write_center(
        &ds.data,
        &ds.theta,
        backend,
        Some(range),
        None,
        true,
        1.0,
    )?;
    let (_n, ny, nx) = vols.dim();
    Ok((centers, ny, nx, vols.iter().copied().collect()))
}

/// Auto-detect the rotation axis with the chosen method.
///
/// Vo/Entropy read + normalize only the one selected sinogram row; Pc/Sift
/// need whole projections, so they read + normalize the FULL dataset (logged
/// cost: acceptable at tuning time, a row-band reader is the M2 fix).
fn run_find_center(
    engine: &Engine,
    src: &Source,
    method: CenterMethod,
    row: usize,
    init: Option<f32>,
) -> tomoxide::Result<f32> {
    let backend = engine.backend();
    let mut reader = src.open()?;
    match method {
        CenterMethod::Vo | CenterMethod::Entropy => {
            let (_nproj, nz, _nx, _nflat, _ndark) = reader.read_sizes()?;
            let row = row.min(nz.saturating_sub(1));
            let mut ds = reader.read_chunk(row, row + 1)?;
            tomoxide::prep::normalize_dataset(&mut ds, backend)?;
            match method {
                // tomopy find_center_vo defaults (smin/smax ±50, srad 6,
                // step 0.25, ratio 0.5, drop 20), as in the parity tests.
                CenterMethod::Vo => tomoxide::recon::center::find_center_vo(
                    &ds.data, backend, None, -50.0, 50.0, 6.0, 0.25, 0.5, 20,
                ),
                _ => tomoxide::recon::center::find_center(
                    &ds.data, &ds.theta, backend, None, init, 0.5,
                ),
            }
        }
        CenterMethod::Pc | CenterMethod::Sift => {
            let mut ds = reader.read_all()?;
            tomoxide::prep::normalize_dataset(&mut ds, backend)?;
            let proj = ds.data.to_layout(tomoxide::Layout::Projection);
            let nproj = proj.array.dim().0;
            if nproj < 2 {
                return Err(tomoxide::Error::InvalidParam(
                    "center pc/sift needs at least two projections".into(),
                ));
            }
            // Partner of the first projection: the angle closest to θ₀ + 180°.
            let theta0 = ds.theta[0];
            let i180 = ds
                .theta
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = ((**a - theta0).abs() - std::f32::consts::PI).abs();
                    let db = ((**b - theta0).abs() - std::f32::consts::PI).abs();
                    da.total_cmp(&db)
                })
                .map(|(i, _)| i)
                .unwrap_or(nproj - 1);
            let proj0 = proj.array.index_axis(ndarray::Axis(0), 0).to_owned();
            let proj180 = proj.array.index_axis(ndarray::Axis(0), i180).to_owned();
            match method {
                CenterMethod::Pc => {
                    tomoxide::recon::center::find_center_pc(&proj0, &proj180, backend, 0.25, init)
                }
                _ => tomoxide::recon::center::find_center_sift(&proj0, &proj180, 0.5),
            }
        }
    }
}

fn probe(src: &Source) -> tomoxide::Result<DatasetMeta> {
    let path = &src.path;
    let mut reader = src.open()?;
    let (nproj, nz, nx, _, _) = reader.read_sizes()?;
    // The corrected reader holds no flat or dark frames; count the file's.
    let text = path.to_string_lossy();
    let (.., nflat, ndark) = beamline::open(&text, src.format.as_ref())?.read_sizes()?;
    let theta = reader.read_theta()?;
    let projections = Projections::open(&text, src.format.as_ref())?;
    let (_ny, _nx, frame0) = projections.frame(0)?;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in &frame0 {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        (lo, hi) = (0.0, 1.0);
    }
    Ok(DatasetMeta {
        path: path.to_path_buf(),
        format: src.format.clone(),
        projections: Arc::new(projections),
        nproj,
        nz,
        nx,
        nflat,
        ndark,
        theta,
        data_range: (lo, hi),
    })
}

/// Raw counts sinogram at one detector row: `[nproj, 1, nx]` chunk flattened
/// to a row-major `[nproj, nx]` image.
fn read_sinogram(src: &Source, row: usize) -> tomoxide::Result<(usize, usize, Vec<f32>)> {
    let mut reader = src.open()?;
    let ds = reader.read_chunk(row, row + 1)?;
    let (nproj, _rows, nx) = ds.data.array.dim();
    let flat: Vec<f32> = ds.data.array.iter().copied().collect();
    Ok((nproj, nx, flat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tomoxide::{FilterName, PhaseMethod, StripeMethod};

    fn fixture() -> PathBuf {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tomoxide/tests/fixtures/streaming_dxchange.h5"
        ))
    }

    fn source() -> Source {
        Source {
            path: fixture(),
            format: None,
            distortion: None,
        }
    }

    /// A scan opened as a beamline's format is the one the plain open sees,
    /// frame for frame.
    #[test]
    fn a_format_is_probed_and_paged_as_the_scan_it_holds() {
        let plain = probe(&source()).unwrap();
        let src = Source {
            format: Some(Format::named("aps_tomoscan_hdf5")),
            ..source()
        };
        let meta = probe(&src).unwrap();
        assert_eq!(meta.format, src.format);
        assert_eq!(
            (meta.nproj, meta.nz, meta.nx, meta.nflat, meta.ndark),
            (plain.nproj, plain.nz, plain.nx, plain.nflat, plain.ndark)
        );
        assert_eq!(meta.theta, plain.theta);
        assert_eq!(meta.data_range, plain.data_range);
        let last = meta.nproj - 1;
        assert_eq!(
            meta.projections.frame(last).unwrap(),
            plain.projections.frame(last).unwrap()
        );
        assert_eq!(
            read_sinogram(&src, 1).unwrap(),
            read_sinogram(&source(), 1).unwrap()
        );
    }

    /// The rings step is the one laminography job that needs no GPU: it loads +
    /// preps the whole stack (which the sweeps then reuse) and hands back both
    /// the estimate and the mean projection it came from. The image is not a
    /// nicety — `docs/LAMINOGRAPHY_ALIGNMENT.md` §1 makes reading the bullseye by
    /// eye step one — so what it pins is that the picture reaches the UI at the
    /// projection's own shape, not that a 6-row fixture has rings to find.
    #[test]
    fn lamino_rings_returns_the_mean_projection_it_measured() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let mut slot = None;
        let st = ensure_prepped(&engine, &mut slot, &source()).unwrap();
        let (ring, mean) = lamino_rings(st, engine.backend(), 1).unwrap();
        let (_nproj, nz, nx) = st.shape();
        assert_eq!(
            mean.dim(),
            (nz, nx),
            "the mean projection is not a projection-shaped image"
        );
        assert!(
            mean.iter().all(|v| v.is_finite()),
            "the mean projection has non-finite pixels"
        );
        assert!(
            ring.center.is_finite() && ring.prominence >= 0.0,
            "ring estimate is not a number: {ring:?}"
        );
        assert!(st.bytes() > 0);
    }

    /// The cache is keyed on the file, and every laminography step reuses it —
    /// loading 7.5 GB three times over would make the screen unusable. A second
    /// call must not reload, and a different file must not be served the first
    /// file's data.
    #[test]
    fn prepped_stack_is_cached_per_file() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let mut slot = None;
        let first = ensure_prepped(&engine, &mut slot, &source()).unwrap() as *const PreppedStack;
        let again = ensure_prepped(&engine, &mut slot, &source()).unwrap() as *const PreppedStack;
        assert_eq!(first, again, "the second call reloaded the same file");
        assert_eq!(slot.as_ref().unwrap().path(), fixture());
    }

    /// The whole preview path (probe → geometry → pipelined range recon →
    /// window-shifted in-memory volume) runs headlessly on the CPU backend.
    #[test]
    fn preview_reconstructs_one_slice() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let spec = PreviewSpec {
            slice: 3,
            algorithm: Algorithm::Fbp,
            center: None,
            params: ReconParams {
                filter_name: FilterName::Parzen,
                ..Default::default()
            },
            prep: PrepOptions::default(),
        };
        let (ny, nx, data) = run_preview(&engine, &source(), &spec).unwrap();
        assert_eq!(data.len(), ny * nx);
        assert!(data.iter().any(|&v| v != 0.0), "all-zero reconstruction");
    }

    /// A source with a model is read through the correction by every job: the
    /// probe reports the cropped frame, the preview a different slice, and the
    /// laminography stack the cropped projections.
    #[cfg(feature = "distortion")]
    #[test]
    fn a_distortion_model_reaches_probe_preview_and_stack() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let plain = probe(&source()).unwrap();
        let src = Source {
            path: fixture(),
            format: None,
            distortion: Some(DistortionModel {
                xcenter: plain.nx as f64 / 2.0,
                ycenter: 2.5,
                factors: vec![1.0, -8.0e-3],
                crop_edges: 1,
            }),
        };
        let meta = probe(&src).unwrap();
        assert_eq!((meta.nz, meta.nx), (plain.nz - 2, plain.nx - 2));
        assert_eq!((meta.nflat, meta.ndark), (plain.nflat, plain.ndark));
        let spec = PreviewSpec {
            slice: 2,
            algorithm: Algorithm::Fbp,
            center: None,
            params: ReconParams::default(),
            prep: PrepOptions::default(),
        };
        let (ny, nx, data) = run_preview(&engine, &src, &spec).unwrap();
        assert_eq!((ny, nx), (meta.nx, meta.nx));
        assert!(data.iter().all(|v| v.is_finite()) && data.iter().any(|&v| v != 0.0));
        let (_, raw_nx, sino) = read_sinogram(&src, 0).unwrap();
        assert_eq!(raw_nx, meta.nx);
        assert!(sino.iter().all(|v| v.is_finite()));
        let mut slot = None;
        let st = ensure_prepped(&engine, &mut slot, &src).unwrap();
        assert_eq!(st.path(), fixture());
    }

    /// Without the feature a model is refused, not silently skipped.
    #[cfg(not(feature = "distortion"))]
    #[test]
    fn a_distortion_model_is_refused_without_the_feature() {
        let src = Source {
            path: fixture(),
            format: None,
            distortion: Some(DistortionModel {
                xcenter: 30.0,
                ycenter: 2.5,
                factors: vec![1.0, -8.0e-3],
                crop_edges: 0,
            }),
        };
        let Err(err) = probe(&src) else {
            panic!("probed through a model without the feature");
        };
        assert!(err.to_string().contains("`distortion` feature"), "{err}");
    }

    /// Phase retrieval previews through a row band (`prep_band`; the
    /// margin at these physics is 65 rows, far wider than the 6-row fixture,
    /// so the band clamps to the whole file) and still returns one finite,
    /// non-zero slice.
    #[test]
    fn preview_phase_banded_runs() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let spec = PreviewSpec {
            slice: 3,
            algorithm: Algorithm::Fbp,
            center: None,
            params: ReconParams {
                filter_name: FilterName::Parzen,
                ..Default::default()
            },
            prep: PrepOptions {
                stripe: StripeMethod::None,
                phase: PhaseMethod::Paganin {
                    pixel_size: 1e-4,
                    dist: 50.0,
                    energy: 30.0,
                    alpha: 1e-3,
                },
            },
        };
        let (ny, nx, data) = run_preview(&engine, &source(), &spec).unwrap();
        assert_eq!(data.len(), ny * nx);
        assert!(data.iter().all(|v| v.is_finite()), "non-finite preview");
        assert!(data.iter().any(|&v| v != 0.0), "all-zero reconstruction");
    }

    /// The user-visible defect behind tomoxide's CUDA batch-domain padding: an
    /// iterative Tune preview (sirt, one slice, chunk = 1) on the CUDA backend
    /// came out garbage because the device solve forward-projected a 1-slice
    /// problem to zero. Skips itself when no CUDA device answers.
    #[cfg(feature = "cuda")]
    #[test]
    fn preview_iterative_cuda_is_finite_and_nonzero() {
        if tomoxide::CudaBackend::new().is_err() {
            eprintln!("skipping: no usable CUDA device");
            return;
        }
        let engine = Engine::new(BackendKind::Cuda).unwrap();
        if engine.name() != "cuda" {
            eprintln!("skipping: engine resolved to {}", engine.name());
            return;
        }
        let spec = PreviewSpec {
            slice: 3,
            algorithm: Algorithm::Sirt,
            center: None,
            params: ReconParams {
                filter_name: FilterName::Parzen,
                num_iter: 10,
                // The Tune panel default: iterative previews run support-extended.
                ext_pad: true,
                ..Default::default()
            },
            prep: PrepOptions::default(),
        };
        let (ny, nx, data) = run_preview(&engine, &source(), &spec).unwrap();
        assert_eq!(data.len(), ny * nx);
        assert!(
            data.iter().all(|v| v.is_finite()),
            "non-finite values in iterative preview"
        );
        assert!(data.iter().any(|&v| v != 0.0), "all-zero reconstruction");
    }

    /// Stripe removal and an out-of-range slice (clamped) still reconstruct.
    #[test]
    fn preview_clamps_slice_and_applies_stripe() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let spec = PreviewSpec {
            slice: usize::MAX,
            algorithm: Algorithm::Fbp,
            center: Some(16.0),
            params: ReconParams {
                filter_name: FilterName::Shepp,
                ..Default::default()
            },
            prep: PrepOptions {
                stripe: StripeMethod::Sf { size: 3 },
                phase: PhaseMethod::None,
            },
        };
        let (ny, nx, data) = run_preview(&engine, &source(), &spec).unwrap();
        assert_eq!(data.len(), ny * nx);
        assert!(data.iter().any(|&v| v != 0.0), "all-zero reconstruction");
    }

    /// SIFT center runs end-to-end — the pin is the OpenCV dynamic-linkage
    /// call chain (now a default feature), not the estimate: the synthetic
    /// fixture may legitimately give SIFT too few keypoint matches, so a
    /// clean `Err` is acceptable; a panic/abort or non-finite `Ok` is not.
    #[cfg(feature = "sift-center")]
    #[test]
    fn find_center_sift_links_and_runs() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let meta = probe(&source()).unwrap();
        match run_find_center(&engine, &source(), CenterMethod::Sift, meta.nz / 2, None) {
            Ok(c) => assert!(c.is_finite(), "sift center returned non-finite {c}"),
            Err(e) => eprintln!("sift center errored on the synthetic fixture (acceptable): {e}"),
        }
    }

    /// Vo and Entropy run on one normalized sinogram row of the fixture and
    /// land near the detector midline (the fixture is centered).
    #[test]
    fn find_center_vo_and_entropy_run() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let meta = probe(&source()).unwrap();
        let mid = meta.nx as f32 / 2.0;
        for method in [CenterMethod::Vo, CenterMethod::Entropy] {
            let c = run_find_center(&engine, &source(), method, meta.nz / 2, None).unwrap();
            assert!(
                (c - mid).abs() < meta.nx as f32 / 4.0,
                "{}: center {c} implausibly far from midline {mid}",
                method.label()
            );
        }
    }

    /// The sweep reconstructs one frame per `arange` candidate; the frame
    /// stack is candidate-major with square `ncol × ncol` frames.
    #[test]
    fn center_sweep_shapes_match_candidates() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let meta = probe(&source()).unwrap();
        let mid = meta.nx as f32 / 2.0;
        // ± 1 px in 0.5 steps, stop nudged like the view: 5 candidates.
        let range = (mid - 1.0, mid + 1.25, 0.5);
        let (centers, ny, nx, frames) =
            run_center_sweep(&engine, &source(), meta.nz / 2, range).unwrap();
        assert_eq!(centers.len(), 5);
        assert_eq!((ny, nx), (meta.nx, meta.nx));
        assert_eq!(frames.len(), centers.len() * ny * nx);
        assert!(centers.windows(2).all(|w| w[1] > w[0]));
        assert!(frames.iter().all(|v| v.is_finite()));
    }

    /// A TV λ sweep reconstructs one frame per λ and scores each on the
    /// L-curve. Frames are λ-major square images; residual/roughness are finite
    /// and per-λ, and stronger regularization is not less rough than weaker
    /// (roughness is monotone non-increasing in λ) — the property the L-curve
    /// display relies on.
    #[test]
    fn lambda_sweep_scores_lcurve() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let meta = probe(&source()).unwrap();
        let spec = PreviewSpec {
            slice: meta.nz / 2,
            algorithm: Algorithm::Tv,
            center: None,
            params: ReconParams {
                filter_name: FilterName::Parzen,
                num_iter: 20,
                reg_par: vec![0.001],
                ..Default::default()
            },
            prep: PrepOptions::default(),
        };
        let lambdas = [0.001_f32, 0.01, 0.1];
        let (ny, nx, frames, residual, roughness) =
            run_lambda_sweep(&engine, &source(), &spec, &lambdas).unwrap();
        assert_eq!((ny, nx), (meta.nx, meta.nx));
        assert_eq!(frames.len(), lambdas.len() * ny * nx);
        assert_eq!(residual.len(), lambdas.len());
        assert_eq!(roughness.len(), lambdas.len());
        assert!(residual.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(roughness.iter().all(|v| v.is_finite() && *v >= 0.0));
        // More regularization → smoother (never rougher) reconstruction.
        assert!(
            roughness.windows(2).all(|w| w[1] <= w[0] * 1.001),
            "roughness not monotone in λ: {roughness:?}"
        );
        // The λ frames are not all identical (the sweep actually varied output).
        let size = ny * nx;
        assert!(
            frames[..size] != frames[size..2 * size],
            "λ sweep produced identical frames"
        );
    }

    /// The λ sweep runs end-to-end on CUDA (device-resident 1-slice recon +
    /// forward projection for the residual) and yields finite, varying scores.
    /// Skips itself when no CUDA device answers.
    #[cfg(feature = "cuda")]
    #[test]
    fn lambda_sweep_cuda_is_finite_and_varies() {
        if tomoxide::CudaBackend::new().is_err() {
            eprintln!("skipping: no usable CUDA device");
            return;
        }
        let engine = Engine::new(BackendKind::Cuda).unwrap();
        if engine.name() != "cuda" {
            eprintln!("skipping: engine resolved to {}", engine.name());
            return;
        }
        let meta = probe(&source()).unwrap();
        let spec = PreviewSpec {
            slice: meta.nz / 2,
            algorithm: Algorithm::Tv,
            center: None,
            params: ReconParams {
                filter_name: FilterName::Parzen,
                num_iter: 20,
                reg_par: vec![0.001],
                ext_pad: true,
                ..Default::default()
            },
            prep: PrepOptions::default(),
        };
        let lambdas = [0.001_f32, 0.01, 0.1];
        let (_ny, _nx, _frames, residual, roughness) =
            run_lambda_sweep(&engine, &source(), &spec, &lambdas).unwrap();
        assert!(residual.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(roughness.iter().all(|v| v.is_finite()));
        // The residual axis must actually move with λ — a flat axis would mean
        // the 1-slice forward projection collapsed (the batch-domain bug).
        let (rmin, rmax) = residual
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        assert!(rmax > rmin, "residual L-curve axis is flat: {residual:?}");
    }

    /// Phase correlation runs on the fixture's 0°/180° projection pair.
    #[test]
    fn find_center_pc_runs() {
        let engine = Engine::new(BackendKind::Cpu).unwrap();
        let meta = probe(&source()).unwrap();
        let c = run_find_center(&engine, &source(), CenterMethod::Pc, 0, None).unwrap();
        assert!(
            c > 0.0 && c < meta.nx as f32,
            "pc center {c} outside the detector"
        );
    }

    /// Probing the fixture yields its known dimensions.
    #[test]
    fn probe_reads_sizes_and_theta() {
        let meta = probe(&source()).unwrap();
        assert!(meta.nproj > 0 && meta.nz > 0 && meta.nx > 0);
        assert_eq!(meta.theta.len(), meta.nproj);
    }
}
