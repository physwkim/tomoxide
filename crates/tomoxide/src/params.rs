//! Algorithm selectors and parameter structs (the union of tomopy + tomocupy).

use crate::error::{Error, Result};

/// Which backend to run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BackendKind {
    /// Probe CUDA → wgpu → CPU and pick the first available.
    #[default]
    Auto,
    /// Force the CPU backend.
    Cpu,
    /// Force the CUDA backend (requires the `cuda` feature + an NVIDIA device).
    Cuda,
    /// Force the portable wgpu backend (requires the `gpu-wgpu` feature).
    Wgpu,
}

/// A reconstruction algorithm. Analytic methods are one-pass; the rest are
/// iterative. See `docs/PORTING.md` for the upstream of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    // --- analytic / direct ---
    /// Filtered back-projection (tomopy `fbp.c`).
    Fbp,
    /// Fourier-grid reconstruction (tomopy `gridrec.c`).
    Gridrec,
    /// USFFT Fourier-based (tomocupy `fourierrec`).
    Fourierrec,
    /// Log-polar (tomocupy `lprec`).
    Lprec,
    /// Direct line integration (tomocupy `linerec`).
    Linerec,
    // --- iterative ---
    /// Algebraic reconstruction technique.
    Art,
    /// Block ART.
    Bart,
    /// Simultaneous iterative reconstruction technique.
    Sirt,
    /// Maximum-likelihood expectation-maximization.
    Mlem,
    /// Ordered-subset EM.
    Osem,
    /// Ordered-subset penalized ML, hybrid prior.
    OspmlHybrid,
    /// Ordered-subset penalized ML, quadratic prior.
    OspmlQuad,
    /// Penalized ML, hybrid prior.
    PmlHybrid,
    /// Penalized ML, quadratic prior.
    PmlQuad,
    /// Total-variation regularized.
    Tv,
    /// Gradient-descent regularized.
    Grad,
    /// Tikhonov regularized.
    Tikh,
    /// Conjugate-gradient least squares (standard CGLS; behaviour matches ASTRA
    /// `CglsAlgorithm`, independent implementation — see [`crate::recon`]).
    Cgls,
    /// Vector (multi-axis) reconstruction.
    Vector,
}

impl Algorithm {
    /// `true` for the one-pass analytic methods (filter + backproject).
    pub fn is_analytic(self) -> bool {
        matches!(
            self,
            Algorithm::Fbp
                | Algorithm::Gridrec
                | Algorithm::Fourierrec
                | Algorithm::Lprec
                | Algorithm::Linerec
        )
    }
}

impl std::str::FromStr for Algorithm {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "fbp" => Algorithm::Fbp,
            "gridrec" => Algorithm::Gridrec,
            "fourierrec" => Algorithm::Fourierrec,
            "lprec" => Algorithm::Lprec,
            "linerec" => Algorithm::Linerec,
            "art" => Algorithm::Art,
            "bart" => Algorithm::Bart,
            "sirt" => Algorithm::Sirt,
            "mlem" => Algorithm::Mlem,
            "osem" => Algorithm::Osem,
            "ospml_hybrid" => Algorithm::OspmlHybrid,
            "ospml_quad" => Algorithm::OspmlQuad,
            "pml_hybrid" => Algorithm::PmlHybrid,
            "pml_quad" => Algorithm::PmlQuad,
            "tv" => Algorithm::Tv,
            "grad" => Algorithm::Grad,
            "tikh" => Algorithm::Tikh,
            "cgls" => Algorithm::Cgls,
            "vector" => Algorithm::Vector,
            other => return Err(Error::InvalidParam(format!("unknown algorithm '{other}'"))),
        })
    }
}

/// FBP/gridrec apodization filter. Same named set in tomopy and tomocupy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FilterName {
    /// No filtering.
    None,
    /// Pure ramp (Ram-Lak).
    Ramp,
    /// Shepp-Logan.
    Shepp,
    /// Cosine.
    Cosine,
    /// Cosine squared.
    Cosine2,
    /// Hamming.
    Hamming,
    /// Hann.
    Hann,
    /// Parzen. The default, matching tomocupy's default FBP filter.
    #[default]
    Parzen,
}

impl std::str::FromStr for FilterName {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "none" => FilterName::None,
            "ramp" => FilterName::Ramp,
            "shepp" => FilterName::Shepp,
            "cosine" => FilterName::Cosine,
            "cosine2" => FilterName::Cosine2,
            "hamming" => FilterName::Hamming,
            "hann" => FilterName::Hann,
            "parzen" => FilterName::Parzen,
            other => return Err(Error::InvalidParam(format!("unknown filter '{other}'"))),
        })
    }
}

/// Parameters for one `recon` call. Unused fields stay at their defaults; each
/// [`Algorithm`] reads only the ones it needs (mirrors tomopy's per-algorithm
/// `allowed_recon_kwargs`).
#[derive(Clone, Debug)]
pub struct ReconParams {
    /// Reconstruction grid width (`ngridx`); defaults to the detector width.
    pub num_gridx: Option<usize>,
    /// Reconstruction grid height (`ngridy`); defaults to the detector width.
    pub num_gridy: Option<usize>,
    /// Number of iterations (iterative methods).
    pub num_iter: usize,
    /// Apodization filter (analytic methods).
    pub filter_name: FilterName,
    /// Optional raw filter parameters (`filter_par`).
    pub filter_par: Vec<f32>,
    /// Regularization parameters (`reg_par`).
    pub reg_par: Vec<f32>,
    /// Data-fidelity regularization (`reg_data`, Tikhonov).
    pub reg_data: Vec<f32>,
    /// Number of ordered-subset blocks (`num_block`).
    pub num_block: usize,
    /// Per-block angle indices (`ind_block`).
    pub ind_block: Vec<i32>,
    /// Reconstruction precision (tomocupy `--dtype`). `F32` everywhere by
    /// default; `F16` selects the half-precision GPU analytic path (CUDA only,
    /// power-of-two padded width). Ignored by backends/algorithms that do not
    /// implement it.
    pub dtype: crate::dtype::Dtype,
    /// Laminography reconstruction height (number of output z-slices). `None`
    /// uses tomocupy's auto height `ceil(nz / cos(lamino_angle) / 2) * 2`. Only
    /// consumed when the geometry's beam is [`crate::geometry::Beam::Laminography`];
    /// every method resolves it through [`ReconParams::volume_height`].
    pub lamino_rh: Option<usize>,
    /// Optional warm-start volume (`[rh, n, n]`, `rh` from
    /// [`ReconParams::volume_height`]): the initial iterate for an
    /// iterative method, replacing its built-in default (SIRT/GRAD/TIKH/TV → 0,
    /// the EM methods MLEM/OSEM/PML/OSPML → tomopy's 1e-6). Enables algorithm
    /// chaining — e.g. FBP → SIRT, or OSEM → MLEM — where one method's output
    /// seeds the next.
    /// Honoured by every iterative method except the row-action pair (ART/BART),
    /// which reject a non-`None` init rather than silently ignoring it; analytic
    /// methods ignore it. Consumed on both the host and the CUDA device-resident
    /// path.
    pub init: Option<crate::data::Volume<f32>>,
    /// Lateral support extension for truncated projections (iterative methods).
    /// Real samples often overhang the field of view, so the projections do not
    /// end at zero; an iterative forward model that assumes the object fits in
    /// the detector-width disk then dumps the inconsistency into a huge FOV-edge
    /// ring and background offset that swamp the (otherwise intact) interior.
    /// With `ext_pad` the sinogram columns are edge-replicate extended by
    /// `ncols/4` per side, the solve runs on the correspondingly wider grid, and
    /// the central `n × n` region is returned — the out-of-view mass gets
    /// support to land in, the same boundary treatment the analytic methods
    /// apply in their filter step. Costs ~2.25× per iteration; off by default
    /// so consistent (in-view) data and tomopy-parity semantics are unchanged.
    /// Ignored by analytic methods.
    pub ext_pad: bool,
}

impl Default for ReconParams {
    fn default() -> Self {
        ReconParams {
            num_gridx: None,
            num_gridy: None,
            num_iter: 1,
            // Default to parzen, matching tomocupy's default FBP filter.
            filter_name: FilterName::Parzen,
            filter_par: Vec::new(),
            reg_par: Vec::new(),
            reg_data: Vec::new(),
            num_block: 0,
            ind_block: Vec::new(),
            dtype: crate::dtype::Dtype::F32,
            lamino_rh: None,
            init: None,
            ext_pad: false,
        }
    }
}

impl ReconParams {
    /// Output z-slices of a laminography reconstruction of `nz` detector rows
    /// at `tilt_deg`: `lamino_rh`, else tomocupy's auto height
    /// [`crate::cuda::lamino_recon_height`].
    pub fn lamino_height(&self, nz: usize, tilt_deg: f32) -> usize {
        self.lamino_rh
            .unwrap_or_else(|| crate::cuda::lamino_recon_height(nz, tilt_deg))
    }

    /// Output z-slices for `nz` detector rows under `beam`: `nz` unless the beam
    /// is tilted, then [`Self::lamino_height`]. Analytic and iterative methods
    /// both size their volume by it, so one method's output seeds another.
    pub fn volume_height(&self, nz: usize, beam: crate::geometry::Beam) -> usize {
        match beam {
            crate::geometry::Beam::Laminography { phi } => {
                self.lamino_height(nz, crate::geometry::lamino_tilt_deg(phi))
            }
            _ => nz,
        }
    }
}

/// Stripe-removal method (combines tomopy and tomocupy options).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum StripeMethod {
    /// No stripe removal.
    #[default]
    None,
    /// Fourier-Wavelet (tomopy `remove_stripe_fw`; tomocupy `fw`).
    Fw {
        /// Damping factor.
        sigma: f32,
        /// Decomposition level (`None` = auto).
        level: Option<usize>,
    },
    /// Titarenko (tomopy `remove_stripe_ti`; tomocupy `ti`).
    Ti {
        /// Number of blocks (`nblock`); `0` corrects the whole sinogram at once
        /// (tomopy default).
        nblock: usize,
        /// Damping factor `beta` (tomopy's `alpha`, default `1.5`).
        beta: f32,
    },
    /// Smoothing filter (tomopy `remove_stripe_sf`).
    Sf {
        /// Median window size.
        size: usize,
    },
    /// Vo all-stripe (tomocupy `vo-all`).
    VoAll {
        /// Signal-to-noise ratio.
        snr: f32,
        /// Large-stripe window size.
        la_size: usize,
        /// Small-stripe window size.
        sm_size: usize,
    },
    /// Vo sorting-based stripe removal (tomopy `remove_stripe_based_sorting`,
    /// Vo 2018 algorithm 3) — good for partial stripes.
    VoSort {
        /// Median window size (`None` = tomopy default `max(5, 0.01·ncol)`, or
        /// `21` for `ncol > 2000`).
        size: Option<usize>,
        /// Median-window dimensionality: `1` → `(size, 1)`, `2` → `(size, size)`.
        dim: u8,
    },
    /// Vo filtering-based stripe removal (tomopy `remove_stripe_based_filtering`,
    /// Vo 2018 algorithm 2) — separates a low-pass component via a Gaussian
    /// Fourier filter along the projection axis, sorting-corrects it, and adds
    /// back the high-pass residual.
    VoFilter {
        /// Gaussian-window sigma separating the low-/high-pass components
        /// (tomopy default `3`; recommended `3`–`10`).
        sigma: f32,
        /// Median window size for the inner sort (`None` = tomopy default
        /// `max(5, 0.01·ncol)`, or `21` for `ncol > 2000`).
        size: Option<usize>,
        /// Median-window dimensionality: `1` → `(size, 1)`, `2` → `(size, size)`.
        dim: u8,
    },
    /// Vo large-stripe removal (tomopy `remove_large_stripe`, Vo 2018
    /// algorithm 5) — detects wide stripe columns and replaces them with the
    /// rank-smoothed column profile.
    VoLarge {
        /// Signal-to-noise ratio for stripe detection (tomopy default `3`;
        /// greater is less sensitive).
        snr: f32,
        /// Median window size (tomopy default `51`).
        size: usize,
        /// Fraction of extreme pixels dropped before estimating the per-column
        /// intensity factor (tomopy default `0.1`, clamped to `[0, 0.8]`).
        drop_ratio: f32,
        /// Normalize each column by its intensity factor before correcting.
        norm: bool,
    },
    /// Vo dead-stripe removal (tomopy `remove_dead_stripe`, Vo 2018
    /// algorithm 6) — detects unresponsive/fluctuating columns and fills them by
    /// per-row linear interpolation across the good columns.
    VoDead {
        /// Signal-to-noise ratio for stripe detection (tomopy default `3`;
        /// greater is less sensitive).
        snr: f32,
        /// Median window size (tomopy default `51`).
        size: usize,
        /// Run the residual large-stripe pass after filling (tomopy default
        /// `True`); `false` fills the dead columns only.
        norm: bool,
    },
    /// Vo fitting-based stripe removal (tomopy `remove_stripe_based_fitting`,
    /// Vo 2018 algorithm 1) — fits a polynomial along the projection axis and
    /// divides out a Gaussian-smoothed low-pass of that fit, suppressing
    /// low-pass stripes.
    VoFit {
        /// Savitzky–Golay polynomial fit order along the projection axis
        /// (tomopy default `3`; recommended `1`–`5`).
        order: usize,
        /// Sigmas `(sigma_x, sigma_y)` of the 2-D Gaussian smoothing window in
        /// the detector-column and projection directions (tomopy default
        /// `(5, 20)`).
        sigma: (f32, f32),
    },
}

/// Radial lens distortion of the detector as discorpy's backward model: the
/// source of an undistorted pixel at radius `r` from the centre lies at
/// `r · Σ factors[i]·rⁱ`. The numbers are those of a discorpy coefficient
/// file, in pixels of the uncropped detector.
#[derive(Clone, Debug, PartialEq)]
pub struct DistortionModel {
    /// Centre of distortion, column.
    pub xcenter: f64,
    /// Centre of distortion, row.
    pub ycenter: f64,
    /// Polynomial coefficients of the backward model.
    pub factors: Vec<f64>,
    /// Pixels dropped from every side of the corrected projection (Savu's
    /// `crop_edges`), where the correction has no source data.
    pub crop_edges: usize,
}

/// Phase-retrieval method.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum PhaseMethod {
    /// No phase retrieval.
    #[default]
    None,
    /// Paganin single-material retrieval (tomopy + tomocupy).
    Paganin {
        /// Detector pixel size (cm).
        pixel_size: f32,
        /// Sample-to-detector propagation distance (cm).
        dist: f32,
        /// X-ray energy (keV).
        energy: f32,
        /// Regularization parameter.
        alpha: f32,
    },
    /// Generalized Paganin (tomocupy `Gpaganin`, Paganin et al. 2020). Uses a
    /// `cos`-based reciprocal grid and a `delta/beta` (`db`) + characteristic
    /// length (`w`) filter instead of Paganin's `alpha` regularization.
    GPaganin {
        /// Detector pixel size (cm).
        pixel_size: f32,
        /// Sample-to-detector propagation distance (cm).
        dist: f32,
        /// X-ray energy (keV).
        energy: f32,
        /// Material `delta/beta` ratio.
        db: f32,
        /// Characteristic transverse length scale `W` (cm).
        w: f32,
    },
    /// Farago single-step retrieval (tomocupy `farago`, Farago 2024). Same
    /// padded Fourier machinery as Paganin but with the filter
    /// `1/(cos θ + db·sin θ)`, `θ = π·λ·dist·(ix² + iy²)` over the squared
    /// reciprocal grid.
    Farago {
        /// Detector pixel size (cm).
        pixel_size: f32,
        /// Sample-to-detector propagation distance (cm).
        dist: f32,
        /// X-ray energy (keV).
        energy: f32,
        /// Material `delta/beta` ratio.
        db: f32,
    },
}
