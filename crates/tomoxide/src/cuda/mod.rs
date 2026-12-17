//! # tomoxide-cuda
//!
//! The CUDA backend. It re-uses tomocupy's battle-tested `.cu` kernels through
//! a thin C-ABI shim (see `ffi` and `cuda/shim.cpp`) rather than rewriting
//! them. Compiled only when the **`cuda` feature** is enabled and an NVIDIA
//! toolkit is present; otherwise [`CudaBackend::new`] reports the backend as
//! unavailable so the rest of the workspace still builds and runs (on CPU).
//!
//! ## M4 scope
//! GPU capabilities wired through the shim: the FBP **filter** (`cfunc_filter`,
//! cuFFT), parallel-beam **back-projection** (`cfunc_linerec`), **Fourier**
//! reconstruction (`cfunc_fourierrec`, via the `FourierReconstruct` capability),
//! and **elementwise** dark/flat + minus-log. The `AnalyticReconstruct`
//! capability fuses the analytic chain into a **device-resident** path:
//! `recon(Fbp/Linerec/Fourierrec, &CudaBackend)` uploads the sinogram once,
//! runs pad → filter → crop → back-projection (or pack → fourierrec → unpack)
//! all on the device, and downloads the volume once — no per-stage host copies.
//! A cuFFT-backed [`Fft`](crate::backend::Fft) capability additionally
//! composes every Fft-based method onto CUDA through the backend-agnostic code:
//! `gridrec`, `lprec`, and Paganin/GPaganin/Farago phase all run on the GPU.
//! Still CPU-only: stripe removal (`remove_stripe` takes no backend).
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

#[cfg(feature = "cuda")]
pub mod ffi;

use crate::backend::{Backend, DeviceKind};
use crate::dtype::Dtype;
#[cfg(not(feature = "cuda"))]
use crate::error::Error;
use crate::error::Result;

/// Handle to the CUDA backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaBackend;

impl CudaBackend {
    /// Initialise the CUDA backend.
    ///
    /// Without the `cuda` feature this always returns
    /// [`crate::Error::BackendUnavailable`]. With the feature it probes for a device
    /// via the shim and fails if none is present.
    pub fn new() -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::BackendUnavailable(
                "compiled without the `cuda` feature".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let count = unsafe { ffi::tomoxide_cuda_device_count() };
            if count <= 0 {
                return Err(crate::error::Error::BackendUnavailable(
                    "no CUDA device found".into(),
                ));
            }
            Ok(CudaBackend)
        }
    }
}

/// Pre-averaged flat/dark correction to **fuse** into the laminography
/// fourierrec stage-1 upload, instead of a standalone full-stack GPU round-trip
/// (`normalize_dataset` uploads the whole projection stack, runs darkflat +
/// minus-log, downloads it, then the recon re-uploads it chunk by chunk — three
/// wasted full-stack PCIe copies). When [`crate::reconstruct_lamino_streaming`]
/// can defer normalization to the recon (Fourierrec, no host-domain phase/stripe
/// prep between), it hands the recon a `LamNorm` and the recon applies the
/// correction to each projection chunk it already uploads for stage 1.
///
/// `darkflat` carries the operands `crate::prep::normalize::darkflat_frames`
/// produces, or `None` when the dataset had no flat/dark (already-normalized
/// input); minus-log is always applied, matching `normalize_dataset`.
pub struct LamNorm {
    darkflat: Option<crate::prep::normalize::DarkFlat>,
}

impl LamNorm {
    /// Build the fused correction from a dataset's flat/dark frames, matching
    /// `normalize_dataset` (darkflat when both are present, minus-log always).
    pub fn from_dataset(ds: &crate::data::Dataset<f32>) -> Result<Self> {
        let darkflat = match (&ds.flat, &ds.dark) {
            (Some(flat), Some(dark)) => Some(crate::prep::normalize::darkflat_frames(flat, dark)?),
            _ => None,
        };
        Ok(Self { darkflat })
    }
}

/// Name of the active CUDA device (e.g. `"NVIDIA RTX 5000 Ada Generation"`),
/// or `None` without the `cuda` feature or when the query fails. Used to key the
/// chunk-tuning cache so a chunk tuned on one GPU is not reused on another model.
/// CUDA device indices a CUDA reconstruction will use, in order: those of this
/// thread's [`DeviceScope`], else `TOMOXIDE_CUDA_DEVICES` (comma-separated
/// indices) when set and non-empty, else all visible devices; an empty/invalid
/// override falls back to `[0]`. Inside one device's part of a split job it is
/// that device alone. Returns `[]` without the `cuda` feature. The multi-GPU
/// `recon` orchestrator fans one z-shard process per returned index.
pub fn selected_devices() -> Vec<i32> {
    #[cfg(not(feature = "cuda"))]
    {
        Vec::new()
    }
    #[cfg(feature = "cuda")]
    {
        cuda_impl::selected_devices()
    }
}

/// This thread's CUDA work on `devices`, in that order, until dropped: what
/// [`selected_devices`] returns here, and in every thread tomoxide starts for
/// the work, in place of `TOMOXIDE_CUDA_DEVICES`. The thread's current device
/// is the first meanwhile. Scopes nest; dropping one restores the one before
/// it and the device that was current. A process runs work on different GPUs
/// at once by entering a scope per thread, where a process-wide setting could
/// not change while it runs.
pub struct DeviceScope {
    #[cfg(feature = "cuda")]
    _restore: cuda_impl::Restore,
    // Thread-local: dropped on the thread that entered it.
    _thread: std::marker::PhantomData<*const ()>,
}

impl DeviceScope {
    /// Enter a scope of `devices`: CUDA device indices as this process counts
    /// them, at least one, each visible. Refused without the `cuda` feature.
    pub fn enter(devices: &[i32]) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = devices;
            Err(Error::BackendUnavailable(
                "compiled without the `cuda` feature".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            Ok(DeviceScope {
                _restore: cuda_impl::enter(devices)?,
                _thread: std::marker::PhantomData,
            })
        }
    }
}

/// The devices of the calling thread, to carry into a thread it starts for
/// CUDA work: [`Carried::enter`] there runs that thread on them too.
pub(crate) struct Carried(Vec<i32>);

pub(crate) fn carry() -> Carried {
    Carried(selected_devices())
}

impl Carried {
    pub(crate) fn enter(&self) -> Result<DeviceScope> {
        DeviceScope::enter(&self.0)
    }
}

/// One device's part of a job split by [`device_parts`]: units `start ..
/// start + len` on device `dev`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DevicePart {
    pub(crate) dev: i32,
    pub(crate) start: usize,
    pub(crate) len: usize,
}

/// The least work, in voxel-angle updates (output voxels × projection angles),
/// worth a device of its own when a job's parts share nothing but their input
/// (slices of a stack, rows of a band). Where splitting stopped gaining on two
/// RTX 5090s already running: a band focus gradient at 64² px × 3600 angles
/// took 14.2 → 14.0 ms over 10 rows and 15.9 → 14.7 ms over 30.
pub(crate) const MIN_PART_WORK: usize = 1 << 28;

/// [`MIN_PART_WORK`] for laminography fourierrec, whose second device repeats
/// stage 1 and exchanges `p11` through the host. Two running RTX 5090s took
/// 0.40 → 0.42 s at 274×256² px × 1800 angles, 0.69 → 0.61 s at 3600.
pub(crate) const MIN_LAMINO_FOURIER_PART_WORK: usize = 1 << 34;

/// How every multi-device job is divided: `0..units`, a job of `work`
/// voxel-angle updates spread evenly over its units, in contiguous near-equal
/// parts, one per device of `devices` in order, over as many devices as each
/// get at least `min_work`. Each part is a whole number of `granule` units,
/// but the last.
fn split_parts(
    devices: &[i32],
    units: usize,
    granule: usize,
    work: usize,
    min_work: usize,
) -> Vec<DevicePart> {
    let granule = granule.max(1);
    let groups = units.div_ceil(granule);
    let k = devices.len().min(groups).min(work / min_work.max(1)).max(1);
    let (base, rem) = (groups / k, groups % k);
    let mut start = 0;
    (0..k)
        .map(|i| {
            let len = ((base + usize::from(i < rem)) * granule).min(units - start);
            let part = DevicePart {
                dev: devices.get(i).copied().unwrap_or(0),
                start,
                len,
            };
            start += len;
            part
        })
        .collect()
}

/// [`split_parts`] over [`selected_devices`].
pub(crate) fn device_parts(
    units: usize,
    granule: usize,
    work: usize,
    min_work: usize,
) -> Vec<DevicePart> {
    split_parts(&selected_devices(), units, granule, work, min_work)
}

/// Run `f` on every part at once, each on its part's device: the first part
/// on the calling thread, the others on threads of their own. While it runs,
/// [`selected_devices`] is that device alone, so nothing it calls splits
/// again. The first part to fail cancels `stop`, which the others should
/// check. The results come back in part order, or the first part's error
/// that is not the cancellation it caused.
pub(crate) fn on_parts<T: Send>(
    parts: &[DevicePart],
    stop: &crate::pipeline::CancelToken,
    f: impl Fn(DevicePart) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let run = |p: DevicePart| {
        let r = f(p);
        if r.is_err() {
            stop.cancel();
        }
        r
    };
    #[cfg(not(feature = "cuda"))]
    let results: Vec<Result<T>> = parts.iter().map(|&p| run(p)).collect();
    #[cfg(feature = "cuda")]
    let results = cuda_impl::on_parts(parts, run);
    let mut out = Vec::with_capacity(results.len());
    let mut cancelled = None;
    for r in results {
        match r {
            Ok(v) => out.push(v),
            Err(crate::error::Error::Cancelled) => cancelled = Some(crate::error::Error::Cancelled),
            Err(e) => return Err(e),
        }
    }
    cancelled.map_or(Ok(out), Err)
}

/// [`on_parts`] for parts that each write `unit` floats per unit of theirs
/// into `out`, in part order, in place: `f` gets the part and its stretch.
pub(crate) fn on_parts_into(
    parts: &[DevicePart],
    unit: usize,
    out: &mut [f32],
    stop: &crate::pipeline::CancelToken,
    f: impl Fn(DevicePart, &mut [f32]) -> Result<()> + Sync,
) -> Result<()> {
    let mut rest = out;
    let mut stretches = Vec::with_capacity(parts.len());
    for p in parts {
        let (stretch, tail) = std::mem::take(&mut rest).split_at_mut(p.len * unit);
        stretches.push(std::sync::Mutex::new(stretch));
        rest = tail;
    }
    on_parts(parts, stop, |p| {
        let i = parts.iter().position(|q| q.start == p.start).unwrap_or(0);
        let mut stretch = stretches[i]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(p, &mut stretch)
    })
    .map(drop)
}

#[cfg(all(test, feature = "cuda"))]
mod multi_device_tests;

/// Every selected device's context up, so what a test measures after it
/// leaves out CUDA's first touch of a device: seconds under a loaded suite.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn bring_up_devices() {
    for dev in selected_devices() {
        let (mut free, mut total) = (0, 0);
        assert_eq!(unsafe { ffi::tomoxide_cuda_set_device(dev) }, 0);
        assert_eq!(
            unsafe { ffi::tomoxide_cuda_mem_info(&mut free, &mut total) },
            0
        );
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    fn lens(parts: &[DevicePart]) -> Vec<(i32, usize, usize)> {
        parts.iter().map(|p| (p.dev, p.start, p.len)).collect()
    }

    // A job of exactly the threshold per device spreads over both; one unit
    // of work short of it per device stays on the first.
    #[test]
    fn a_device_takes_a_part_from_the_threshold_on() {
        let both = split_parts(&[3, 5], 10, 1, 2 * MIN_PART_WORK, MIN_PART_WORK);
        assert_eq!(lens(&both), [(3, 0, 5), (5, 5, 5)]);
        let one = split_parts(&[3, 5], 10, 1, 2 * MIN_PART_WORK - 1, MIN_PART_WORK);
        assert_eq!(lens(&one), [(3, 0, 10)]);
        // Three devices' worth of work over two devices: one part each.
        let two = split_parts(&[3, 5], 10, 1, 3 * MIN_PART_WORK, MIN_PART_WORK);
        assert_eq!(lens(&two), [(3, 0, 5), (5, 5, 5)]);
    }

    #[test]
    fn parts_are_whole_granules_but_the_last() {
        let p = split_parts(&[0, 1, 2], 11, 2, usize::MAX, 1);
        assert_eq!(lens(&p), [(0, 0, 4), (1, 4, 4), (2, 8, 3)]);
        // Fewer granules than devices: one part each.
        let p = split_parts(&[0, 1, 2], 3, 2, usize::MAX, 1);
        assert_eq!(lens(&p), [(0, 0, 2), (1, 2, 1)]);
    }

    #[test]
    fn no_device_or_no_work_is_one_part() {
        assert_eq!(lens(&split_parts(&[], 7, 1, usize::MAX, 1)), [(0, 0, 7)]);
        assert_eq!(
            lens(&split_parts(&[0, 1], 0, 1, usize::MAX, 1)),
            [(0, 0, 0)]
        );
        assert_eq!(lens(&split_parts(&[0, 1], 9, 1, 0, 1)), [(0, 0, 9)]);
    }
}

/// Laminography output height `rh` for a detector-row count `nz` and tilt
/// `lamino_angle_deg`: tomocupy's `ceil(nz / cos(angle) / 2) * 2` (even by
/// construction). Pure geometry — no device needed — so a streaming caller can
/// `reserve` the output before the first tile arrives. `params.lamino_rh`
/// overrides it.
pub fn lamino_recon_height(nz: usize, lamino_angle_deg: f32) -> usize {
    let c = (lamino_angle_deg * std::f32::consts::PI / 180.0).cos();
    (((nz as f32 / c) / 2.0).ceil() as usize) * 2
}

/// Whether CUDA's analytic laminography reconstruction — the one that streams
/// the `rh` volume tile by tile — takes `algorithm`. The iterative methods
/// reconstruct laminography through the device-resident solvers instead.
pub fn lamino_streams(algorithm: crate::Algorithm) -> bool {
    use crate::Algorithm::{Fbp, Fourierrec, Linerec};
    matches!(algorithm, Fbp | Linerec | Fourierrec)
}

/// Reconstruct the single output slice `sz` at every tilt in `tilts_deg`, in one
/// pass over the filtered projection stack. Returns `[tilts_deg.len(), n, n]`,
/// one candidate image per tilt, in the row order given.
///
/// `cfunc_linerec`'s `backprojection_try_lamino` indexes `phi` per output slot,
/// so `N` tilts cost one launch over one filtered stack, where sweeping tilts
/// through [`crate::recon::recon`] costs `N` filter passes and `N` whole
/// `[rh, n, n]` volumes — for the 1024² pouch scans, ~1400 slices of work per
/// tilt discarded.
///
/// **That saving is only real when you already know which slice you want, and a
/// tilt search on an unknown sample does not.** The in-focus layer moves in z
/// with the tilt (measured on the pouch scans: `z_peak` walked 800 → 1120 as the
/// tilt went 40° → 58°), so scoring a fixed `sz` across tilts scores a different
/// plane at every candidate. The tilt response is broad — ~2 % per degree — and
/// the plane error swamps it: on the aligned pouch scan a fixed-slice focus
/// sweep returned an interior wrong answer or railed depending only on which
/// slice it was pointed at. `docs/LAMINOGRAPHY_ALIGNMENT.md` §2 is the reason:
/// score over the *whole* z range, which needs every (tilt, z) pair —
/// exactly the work this primitive skips, so it buys nothing there.
///
/// Use it where the plane is known and fixed: refining a tilt after a
/// full-volume scan has located `z_peak`, or on a sample whose layer is known.
/// The rotation centre is an in-plane shift and does not move `z_peak`, so a
/// fixed `sz` does rank centre candidates — but only **on the sample's own
/// slice, near the answer**. On the aligned reference scan probed at the sample
/// plane (the `--focus_z` band midpoint), the curve resolves the known axis to
/// 1.0 px over ±8 px; probed at an empty plane the response is ~100× weaker and
/// the sweep rails. So [`center_probe_sweep`] refines a prior on a slice the
/// sample occupies; it does not find one, and `tomoxide align` uses it that way.
///
/// The images carry the same orientation and dθ scale as `Algorithm::Linerec`
/// laminography, so a slice here is the slice that reconstruction produces at
/// that tilt, and a focus metric ranks the real thing.
///
/// `sino` must already be prepped (flat/dark, minus-log, stripe removal), like
/// every other analytic CUDA entry point. The rotation center comes from
/// `geom.center`; `geom.beam` is ignored, since `tilts_deg` supplies the tilt.
/// `sz` is a volume z: the same slice index a full reconstruction at that tilt
/// produces, in any algorithm — every path centres z on the recon height's
/// midpoint (`tests/cuda_lamino_z_convention.rs` pins this). `cancel`, if
/// given, is checked before the filtering, before the back-projection and
/// between angle chunks. Errors without the `cuda` feature.
pub fn lamino_tilt_probe(
    sino: &crate::data::Tomo<f32>,
    geom: &crate::geometry::Geometry,
    params: &crate::params::ReconParams,
    tilts_deg: &[f32],
    sz: i32,
    cancel: Option<&crate::pipeline::CancelToken>,
) -> Result<ndarray::Array3<f32>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (sino, geom, params, tilts_deg, sz, cancel);
        Err(Error::Backend("cuda feature not enabled".into()))
    }
    #[cfg(feature = "cuda")]
    {
        cuda_impl::lamino_tilt_probe(sino, geom, params, tilts_deg, sz, cancel)
    }
}

/// Rotation-centre probe — the centre-axis twin of [`lamino_tilt_probe`]:
/// reconstruct output slice `sz` once per candidate in `centers`, in **one**
/// launch, returning `[centers.len(), n, n]`. `geom.beam` supplies the tilt
/// (`Beam::Parallel` ⇒ untilted), so this serves parallel-beam and laminography
/// alike, and `geom.center` is the *nominal* centre that goes into the filter.
///
/// **A probe slice equals the reconstruction at that centre only on the integer
/// lattice.** The filter runs once, at the nominal centre, and each candidate is
/// realised as a shift of the back-projection sampling coordinate — that is what
/// buys N candidates for one filtering, and it is how tomocupy's `try_center`
/// works. A full reconstruction instead moves its centre with a Fourier linear
/// phase. The two coincide exactly when `nominal − candidate` is a whole number
/// of detector columns, and not otherwise. Measured against `Algorithm::Fbp`
/// inside the reconstruction disk (128², shepp2d, 180 angles):
///
/// | `nominal − candidate` | max &#124;probe − recon&#124; / peak |
/// |---|---|
/// | integer (any nominal, fractional included) | `2e-7 … 9e-7` — round-off |
/// | half-integer | `1.6e-2` |
///
/// So a sharpness ranking over a sub-pixel grid does **not** return the sharpest
/// centre: the fractional candidates carry ~1.6 % of extra smoothing that the
/// integer ones do not, and the argmax is pulled onto the integer lattice. Use
/// [`center_probe_sweep`], which keeps every candidate on its own lattice by
/// construction; reach for this function directly only for an integer sweep.
///
/// Outside the reconstruction disk the two differ by ~12 % of peak at any shift,
/// integer or not — the shift moves where the sampling leaves the detector, so
/// the field boundary is not the same set of voxels. Score inside the disk.
///
/// `cancel` is checked as in [`lamino_tilt_probe`].
pub fn center_probe(
    sino: &crate::data::Tomo<f32>,
    geom: &crate::geometry::Geometry,
    params: &crate::params::ReconParams,
    centers: &[f32],
    sz: i32,
    cancel: Option<&crate::pipeline::CancelToken>,
) -> Result<ndarray::Array3<f32>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (sino, geom, params, centers, sz, cancel);
        Err(Error::Backend("cuda feature not enabled".into()))
    }
    #[cfg(feature = "cuda")]
    {
        cuda_impl::center_probe(sino, geom, params, centers, sz, cancel)
    }
}

/// The detector frames a laminography reconstruction at rotation centre
/// `center` and tilt `tilt_deg` reads `band` from: the line integrals of
/// volume slices `z0 .. z0 + nb` of a volume `depth` slices deep, onto a
/// `rows × n` detector at each angle of `theta` (radians). `band` is
/// `[nb, n, n]`; returns `[theta.len(), rows, n]`.
///
/// Column `center` is where voxel column `n/2` lands and volume z is centred
/// on `depth/2`, as in every reconstruction here, so a band read off a
/// reconstruction reprojects onto the frames it was reconstructed from:
/// reprojection matching compares the two. Linear in `band`. One
/// [`LaminoReprojector`] call; hold a reprojector to project the same band
/// at several angle chunks. CUDA-only.
pub fn lamino_reproject(
    band: ndarray::ArrayView3<'_, f32>,
    z0: usize,
    depth: usize,
    theta: &[f32],
    tilt_deg: f32,
    center: f32,
    rows: usize,
) -> Result<ndarray::Array3<f32>> {
    LaminoReprojector::new(band, z0, depth, tilt_deg, center, rows)?.project(theta)
}

/// The median of `v` `[z, y, x]` over the `size³` cube about each voxel, the
/// volume folded at its ends as scipy's `reflect`: scipy's
/// `median_filter(v, size)`. With `mask` (same shape) only its non-zero voxels
/// are counted, an even count giving the mean of the two middles, and a voxel
/// off the mask comes out NaN. `size` is odd, 1 to 9; `v` is finite where it
/// is counted. On the first of [`selected_devices`]. CUDA-only.
pub fn median3d(
    v: ndarray::ArrayView3<'_, f32>,
    mask: Option<ndarray::ArrayView3<'_, u8>>,
    size: usize,
) -> Result<ndarray::Array3<f32>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (v, mask, size);
        Err(Error::Backend("cuda feature not enabled".into()))
    }
    #[cfg(feature = "cuda")]
    {
        cuda_impl::median3d(v, mask, size)
    }
}

/// A band held on the device for [`lamino_reproject`] at any number of angle
/// chunks, uploaded once. One [`project`](Self::project) takes at most 6144
/// angles and fewer than 2^31 elements on either side, the bounds of the
/// kernel's former per-angle shared cache and `int` indexing (now conservative);
/// split `theta` to stay inside. CUDA-only.
pub struct LaminoReprojector {
    #[cfg(feature = "cuda")]
    inner: cuda_impl::LaminoReprojector,
}

impl LaminoReprojector {
    /// Upload `band` (`[nb, n, n]`, slices `z0 .. z0 + nb` of a volume `depth`
    /// slices deep) for frames of `rows` rows at `tilt_deg` and `center`.
    pub fn new(
        band: ndarray::ArrayView3<'_, f32>,
        z0: usize,
        depth: usize,
        tilt_deg: f32,
        center: f32,
        rows: usize,
    ) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (band, z0, depth, tilt_deg, center, rows);
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                inner: cuda_impl::LaminoReprojector::new(band, z0, depth, tilt_deg, center, rows)?,
            })
        }
    }

    /// The band's frames at each angle of `theta` (radians), `[theta.len(),
    /// rows, n]`.
    pub fn project(&self, theta: &[f32]) -> Result<ndarray::Array3<f32>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = theta;
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            self.inner.project(theta)
        }
    }

    /// For each frame `t` of `frames` (`[theta.len(), rows, n]`, at angle
    /// `theta[t]`): the band's frame at that angle ([`project`](Self::project))
    /// dotted with frame `t`'s derivative along the detector columns, and along
    /// the rows, each filtered with `filter` as a lamino reconstruction filters
    /// its frames. `[theta.len(), 2]`, columns first; derivatives as numpy's
    /// `gradient`.
    ///
    /// With the band a score's derivative over a reconstruction's band, this is
    /// the score's derivative over each frame's shift through a
    /// back-projection reconstruction (unit gain): that reconstruction moves
    /// by the back-projected filtered frame derivative, and back-projection at
    /// one angle is the transpose of `project`'s. Nothing per angle is
    /// projected or returned, so this costs far less than `project`.
    pub fn shift_gradient(
        &self,
        theta: &[f32],
        frames: ndarray::ArrayView3<'_, f32>,
        filter: crate::params::FilterName,
    ) -> Result<ndarray::Array2<f64>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (theta, frames, filter);
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            self.inner.shift_gradient(theta, frames, filter)
        }
    }
}

/// A projection stack held on the device to score one band of its linerec
/// reconstruction, laminography or parallel beam, for per-frame shifts and a
/// rotation centre, and to differentiate that score. A frame moves as
/// [`PreppedStack::moved`](crate::align::PreppedStack::moved) moves it (no
/// roll); each band slice scores as
/// [`slice_focus`](crate::recon::center::slice_focus). Only the shifts and the
/// centre go to the device per call, and only the scores and derivatives come
/// back, or the band itself from [`band`](Self::band). CUDA-only.
pub struct LaminoBandFocus {
    #[cfg(feature = "cuda")]
    inner: cuda_impl::LaminoBandFocus,
}

/// Where a [`LaminoBandFocus`] keeps its frames between evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandFrames {
    /// On the device, which must hold the whole stack.
    Device,
    /// In host memory; an evaluation uploads them an angle chunk at a time.
    Host,
    /// On the device if the stack takes at most half the free memory the
    /// band leaves, the rest left to the angle chunks; else in host memory.
    Auto,
}

/// [`LaminoBandFocus::gradient`]'s result.
#[derive(Debug, Clone)]
pub struct BandFocusGradient {
    /// Each band slice's focus, as [`LaminoBandFocus::profile`].
    pub profile: Vec<f64>,
    /// The profile's mean differentiated by each frame's shift, `[nproj, 2]`,
    /// `dx` first.
    pub shift: ndarray::Array2<f64>,
    /// The profile's mean differentiated by the centre.
    pub center: f64,
}

impl LaminoBandFocus {
    /// Hold `proj` (`[nproj, rows, n]` `−log` frames at angles `theta`,
    /// radians) in `frames` to score slices `z.0 ..= z.1` of its
    /// reconstruction at `tilt_deg` (`None` = parallel beam), filtered with
    /// `filter`.
    pub fn new(
        proj: ndarray::ArrayView3<'_, f32>,
        theta: &[f32],
        filter: crate::params::FilterName,
        tilt_deg: Option<f32>,
        z: (usize, usize),
        frames: BandFrames,
    ) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (proj, theta, filter, tilt_deg, z, frames);
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                inner: cuda_impl::LaminoBandFocus::new(proj, theta, filter, tilt_deg, z, frames)?,
            })
        }
    }

    /// Each band slice's focus with frame `t` moved by `(dy[t], dx[t])` and the
    /// rotation axis at detector column `center`.
    pub fn profile(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<Vec<f64>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dy, dx, center);
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            self.inner.profile(dy, dx, center)
        }
    }

    /// The band [`profile`](Self::profile) scores, `[z.1 − z.0 + 1, n, n]`:
    /// the reconstruction's slices `z.0 ..= z.1` of the frames so moved.
    pub fn band(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<ndarray::Array3<f32>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dy, dx, center);
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            self.inner.band(dy, dx, center)
        }
    }

    /// [`profile`](Self::profile) and its mean's derivatives by every shift
    /// and the centre: the transpose of each step the score takes, so exact
    /// for this discretisation rather than a difference quotient.
    pub fn gradient(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<BandFocusGradient> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dy, dx, center);
            Err(Error::Backend("cuda feature not enabled".into()))
        }
        #[cfg(feature = "cuda")]
        {
            self.inner.gradient(dy, dx, center)
        }
    }
}

/// Reconstruct slice `sz` at every candidate in `centers` — each one **exactly**
/// equal to the corresponding full reconstruction, at any candidate spacing.
/// Returns `[centers.len(), n, n]` in the order given. `geom.center` is ignored
/// (each candidate supplies its own); `geom.beam` supplies the tilt.
///
/// This is [`center_probe`] with its integer-lattice restriction made structural
/// instead of documented. A probe is exact only where `nominal − candidate` is a
/// whole number, so rather than sweeping one nominal and letting fractional
/// candidates come back smoothed, this groups the candidates by fractional part
/// and issues **one probe per distinct fraction**, each anchored on a nominal of
/// that fraction. Every candidate is then an integer shift from its own anchor,
/// so no candidate is ever the smoothed one — there is no ranking bias to correct
/// for afterwards, because the biased slices are never produced.
///
/// Cost is one filtering + one launch per distinct fractional part, independent
/// of how many candidates share it: an integer sweep of any width costs one, a
/// quarter-pixel grid costs four. (Candidates on no common lattice — irrational
/// spacings — degenerate to one probe each: still exact, just not amortised.)
///
/// `cancel` is checked within each probe as in [`center_probe`], so also
/// between them.
pub fn center_probe_sweep(
    sino: &crate::data::Tomo<f32>,
    geom: &crate::geometry::Geometry,
    params: &crate::params::ReconParams,
    centers: &[f32],
    sz: i32,
    cancel: Option<&crate::pipeline::CancelToken>,
) -> Result<ndarray::Array3<f32>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (sino, geom, params, centers, sz, cancel);
        Err(Error::Backend("cuda feature not enabled".into()))
    }
    #[cfg(feature = "cuda")]
    {
        cuda_impl::center_probe_sweep(sino, geom, params, centers, sz, cancel)
    }
}

/// Per-tile sink for [`reconstruct_lamino_streaming`]: called as `(rh0, tile)`
/// where `tile` is the `[tlen, n, n]` output volume at rows `[rh0, rh0 + tlen)`
/// (`tlen = tile.dims().0`). Invoked on a single thread in ascending row order,
/// so a `VolumeWriter` sink never crosses threads.
pub type LaminoTileFn<'a> = dyn FnMut(usize, &crate::data::Volume<f32>) -> Result<()> + 'a;

/// Reconstruct a laminography volume on CUDA, streaming the output rh-tiles to
/// `on_tile(rh0, tile)` instead of returning the whole `[rh, n, n]` volume — so
/// an output larger than host RAM never has to be assembled. Returns
/// `(rh, n, n)`. `on_tile` is called on a single thread in ascending row order,
/// so the caller's writer never crosses threads. Errors without the `cuda`
/// feature. The sinogram must already be prepped (flat/dark, minus-log, stripe
/// removal) — [`crate::reconstruct_lamino_streaming`] runs that prep first,
/// **unless** it passes `norm`: for the Fourierrec path with no host-domain prep
/// it defers flat/dark + minus-log into the recon's stage-1 upload (see
/// [`LamNorm`]), so `sino` is then the raw (un-normalized) projection stack.
/// `norm` is honoured only by the Fourierrec path; Fbp/Linerec always require a
/// pre-normalized `sino` (`norm = None`). `cancel` is checked between the
/// chunks of every stage, so Fourierrec stops before its first tile too.
pub fn reconstruct_lamino_streaming(
    sino: &crate::data::Tomo<f32>,
    geom: &crate::geometry::Geometry,
    algorithm: crate::params::Algorithm,
    params: &crate::params::ReconParams,
    norm: Option<&LamNorm>,
    cancel: Option<&crate::pipeline::CancelToken>,
    on_tile: &mut LaminoTileFn,
) -> Result<(usize, usize, usize)> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (sino, geom, algorithm, params, norm, cancel, on_tile);
        Err(Error::Backend("cuda feature not enabled".into()))
    }
    #[cfg(feature = "cuda")]
    {
        cuda_impl::reconstruct_lamino_streaming(
            sino, geom, algorithm, params, norm, cancel, on_tile,
        )
    }
}

pub fn device_name() -> Option<String> {
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
    #[cfg(feature = "cuda")]
    {
        let mut buf = [0u8; 256];
        let rc = unsafe {
            ffi::tomoxide_cuda_device_name(buf.as_mut_ptr() as *mut std::os::raw::c_char, buf.len())
        };
        if rc != 0 {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        if name.is_empty() {
            None
        } else {
            Some(name)
        }
    }
}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn device(&self) -> DeviceKind {
        DeviceKind::Cuda
    }
    fn supports(&self, dt: Dtype) -> bool {
        // tomocupy compiles f32 and f16 (`*fp16`) kernel variants.
        matches!(dt, Dtype::F32 | Dtype::F16)
    }

    /// FBP filter on the GPU (`cfunc_filter`, cuFFT), applying the shared ramp
    /// definition so the filtered sinogram matches the CPU path.
    #[cfg(feature = "cuda")]
    fn fbp_filter(&self) -> Option<&dyn crate::backend::FbpFilter> {
        Some(self)
    }

    /// Parallel-beam back-projection on the GPU (`cfunc_linerec`).
    #[cfg(feature = "cuda")]
    fn backprojector(&self) -> Option<&dyn crate::backend::FilteredBackproject> {
        Some(self)
    }

    /// Parallel-beam forward projection on the GPU — the discrete adjoint of
    /// `backprojector` (`cfunc_linerec`), which unlocks the iterative suite
    /// (SIRT/MLEM/OSEM/OSPML/PML/GRAD/TIKH/TV) on CUDA via the generic solvers.
    #[cfg(feature = "cuda")]
    fn projector(&self) -> Option<&dyn crate::backend::ForwardProject> {
        Some(self)
    }

    /// Row-action (ART/BART) projection rows. These solvers are sequential
    /// Kaczmarz updates with no GPU kernel in this design, and the rows are
    /// geometry-only, so CUDA reuses the shared host geometry — `recon(Art|Bart,
    /// …, cuda)` runs the same computation, and yields the same result, as the
    /// CPU backend.
    #[cfg(feature = "cuda")]
    fn ray_projector(&self) -> Option<&dyn crate::backend::RayProject> {
        Some(self)
    }

    /// Device-resident iterative reconstruction — keeps the volume/sinogram on
    /// the GPU across all iterations (currently SIRT; others return `None` and
    /// fall back to the generic host solver).
    #[cfg(feature = "cuda")]
    fn iterative_reconstruct(&self) -> Option<&dyn crate::backend::IterativeReconstruct> {
        Some(self)
    }

    /// Fourier-gridding reconstruction on the GPU (`cfunc_fourierrec`).
    #[cfg(feature = "cuda")]
    fn fourier_reconstruct(&self) -> Option<&dyn crate::backend::FourierReconstruct> {
        Some(self)
    }

    /// Fused on-device analytic reconstruction (filter → back-projection /
    /// fourierrec without per-stage host copies).
    #[cfg(feature = "cuda")]
    fn analytic_reconstruct(&self) -> Option<&dyn crate::backend::AnalyticReconstruct> {
        Some(self)
    }

    /// Device-resident log-polar reconstruction (`cuda/lprec.cu`): the
    /// gather/scatter + spline prefilter run on the GPU instead of the host.
    #[cfg(feature = "cuda")]
    fn lprec_reconstruct(&self) -> Option<&dyn crate::backend::LpRecReconstruct> {
        Some(self)
    }

    /// Dark/flat correction + minus-log on the GPU.
    #[cfg(feature = "cuda")]
    fn elementwise(&self) -> Option<&dyn crate::backend::Elementwise> {
        Some(self)
    }

    /// Batched C2C FFT (cuFFT). Implementing this composes every Fft-based
    /// method (gridrec, lprec, Paganin/GPaganin/Farago phase, Fourier-wavelet
    /// stripe) onto CUDA through the backend-agnostic code.
    #[cfg(feature = "cuda")]
    fn fft(&self) -> Option<&dyn crate::backend::Fft> {
        Some(self)
    }

    /// Pinned (`cudaHostAlloc`) staging buffer so the streaming reader can read a
    /// chunk's projections straight into page-locked memory and the H2D is a
    /// direct DMA — no driver staging copy competing with the reader for host
    /// bandwidth. Falls back to a `Vec` if pinning fails.
    #[cfg(feature = "cuda")]
    fn alloc_host_buffer(&self, len: usize) -> Box<dyn crate::backend::HostBuffer> {
        // The reader thread allocates it, and pinning opens a context on the
        // thread's device.
        match cuda_impl::use_selected_device().and_then(|()| cuda_impl::PinnedHostBuffer::new(len))
        {
            Ok(b) => Box::new(b),
            Err(_) => Box::new(crate::backend::VecHostBuffer::new(len)),
        }
    }

    /// CUDA has the device-resident raw path
    /// ([`reconstruct_chunk_raw`](crate::backend::StreamingAnalytic::reconstruct_chunk_raw)),
    /// so the pipeline reads chunks straight into the pinned staging buffer above.
    #[cfg(feature = "cuda")]
    fn wants_raw_chunks(&self) -> bool {
        true
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::{ffi, BandFrames, CudaBackend};
    use crate::backend::{
        make_fbp_filter, parallel_ray_rows, Elementwise, FbpFilter, FilteredBackproject,
        ForwardProject, FourierReconstruct, IterativeReconstruct, LpRecReconstruct, RayProject,
        RayRow, StreamingAnalytic,
    };
    use crate::data::{Frames, Layout, Tomo, Volume};
    use crate::error::{Error, Result};
    use crate::geometry::{lamino_phi, lamino_tilt_deg, Angles, Beam, Center, Geometry};
    use crate::params::{FilterName, StripeMethod};
    use crate::pipeline::{check_cancel, CancelToken};
    use crate::prep::alignment::{periodic, shift_period};
    use crate::prep::normalize::{darkflat_frames, DarkFlat};
    use ndarray::{s, Array3, ArrayView3, ArrayViewMut2, Axis};
    use rayon::prelude::*;
    use rayon::{ThreadPool, ThreadPoolBuilder};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::os::raw::c_void;
    use std::sync::{Arc, Mutex, OnceLock};

    /// RAII wrapper over a `cudaMalloc` allocation (freed on drop).
    struct DevBuf {
        ptr: *mut c_void,
        bytes: usize,
    }

    /// Run the darkflat kernel on `nproj` projections at `data`, the first of
    /// which is projection `p0` of the scan the `[nproj_scan]` weights in
    /// `drift = (slope, weight)` describe.
    ///
    /// # Safety
    /// Every pointer is a live device buffer of the size the kernel reads.
    #[allow(clippy::too_many_arguments)]
    unsafe fn darkflat_dev(
        data: *mut c_void,
        dark: &DevBuf,
        denom: &DevBuf,
        drift: Option<&(DevBuf, DevBuf)>,
        p0: usize,
        nproj: usize,
        nz: usize,
        nx: usize,
        stream: *mut c_void,
    ) -> i32 {
        let (slope, weight) = match drift {
            Some((slope, weight)) => (
                slope.ptr as *const c_void,
                (weight.ptr as *const f32).add(p0) as *const c_void,
            ),
            None => (std::ptr::null(), std::ptr::null()),
        };
        ffi::tomoxide_darkflat(
            data, dark.ptr, denom.ptr, slope, weight, nproj, nz, nx, stream,
        )
    }

    /// [`angle_weights`](crate::geometry::angle_weights) of a whole scan's
    /// angles on the current device, for `tomoxide_filter_apply`'s `wang`;
    /// nothing for evenly spaced angles.
    struct DevAngleWeights(Option<DevBuf>);

    impl DevAngleWeights {
        fn upload(theta: &[f32], beam: Beam) -> Result<Self> {
            crate::geometry::angle_weights(theta, beam)
                .map(|w| DevBuf::from_host_f32(&w))
                .transpose()
                .map(Self)
        }

        /// The weights from projection `p0` on; null for even angles.
        fn from(&self, p0: usize) -> *const f32 {
            match &self.0 {
                // SAFETY: p0 < the scan's projection count, the buffer's length.
                Some(b) => unsafe { (b.ptr as *const f32).add(p0) },
                None => std::ptr::null(),
            }
        }
    }

    /// Device copy of the [`DarkFlat`] operands.
    struct DevDarkFlat {
        dark: DevBuf,
        denom: DevBuf,
        drift: Option<(DevBuf, DevBuf)>,
    }

    impl DevDarkFlat {
        fn upload(ops: &DarkFlat) -> Result<Self> {
            let plane = |a: &ndarray::Array2<f32>| -> Result<DevBuf> {
                DevBuf::from_host_f32(a.as_slice().expect("contiguous darkflat plane"))
            };
            Ok(Self {
                dark: plane(&ops.dark)?,
                denom: plane(&ops.denom)?,
                drift: match &ops.drift {
                    Some((slope, weight)) => Some((plane(slope)?, DevBuf::from_host_f32(weight)?)),
                    None => None,
                },
            })
        }

        /// See [`darkflat_dev`].
        unsafe fn apply(
            &self,
            data: *mut c_void,
            p0: usize,
            nproj: usize,
            nz: usize,
            nx: usize,
            stream: *mut c_void,
        ) -> i32 {
            darkflat_dev(
                data,
                &self.dark,
                &self.denom,
                self.drift.as_ref(),
                p0,
                nproj,
                nz,
                nx,
                stream,
            )
        }
    }

    impl DevBuf {
        fn new(bytes: usize) -> Result<Self> {
            let ptr = unsafe { ffi::tomoxide_cuda_malloc(bytes) };
            if ptr.is_null() {
                return Err(Error::Backend(format!("cudaMalloc({bytes}) failed")));
            }
            Ok(DevBuf { ptr, bytes })
        }

        fn from_host_f32(data: &[f32]) -> Result<Self> {
            let bytes = std::mem::size_of_val(data);
            let buf = DevBuf::new(bytes)?;
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaMemcpy H2D failed ({rc})")));
            }
            Ok(buf)
        }

        /// Upload host f64 `data` into a fresh device buffer (FW wavelet path is
        /// f64; also used for the per-level damping vectors).
        fn from_host_f64(data: &[f64]) -> Result<Self> {
            let bytes = std::mem::size_of_val(data);
            let buf = DevBuf::new(bytes)?;
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaMemcpy H2D (f64) failed ({rc})"
                )));
            }
            Ok(buf)
        }

        /// Upload host i32 `data` into a fresh device buffer (lprec target index
        /// sets: `lpids`/`wids`/`cids`).
        fn from_host_i32(data: &[i32]) -> Result<Self> {
            let bytes = std::mem::size_of_val(data);
            let buf = DevBuf::new(bytes)?;
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaMemcpy H2D (i32) failed ({rc})"
                )));
            }
            Ok(buf)
        }

        fn zeroed(bytes: usize) -> Result<Self> {
            let buf = DevBuf::new(bytes)?;
            let rc = unsafe { ffi::tomoxide_cuda_memset(buf.ptr, 0, bytes) };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaMemset failed ({rc})")));
            }
            Ok(buf)
        }

        fn to_host_f32(&self, out: &mut [f32]) -> Result<()> {
            let bytes = std::mem::size_of_val(out);
            debug_assert!(bytes <= self.bytes);
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaMemcpy D2H failed ({rc})")));
            }
            Ok(())
        }

        /// Upload `data` (host f32) as half-precision: each element is rounded to
        /// `f16` so the device buffer holds 2 bytes/element. Used for the f16
        /// analytic path (sinogram and filter weights).
        fn from_host_f16(data: &[f32]) -> Result<Self> {
            // The f32→f16 round of a full sinogram/volume is tens-to-hundreds of
            // millions of scalars; single-threaded it dominated the f16 path's
            // overhead. par_iter().collect() keeps element order.
            let h: Vec<half::f16> = data.par_iter().map(|&x| half::f16::from_f32(x)).collect();
            let bytes = std::mem::size_of_val(h.as_slice());
            let buf = DevBuf::new(bytes)?;
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_h2d(buf.ptr, h.as_ptr() as *const c_void, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaMemcpy H2D (f16) failed ({rc})"
                )));
            }
            Ok(buf)
        }

        /// Download `count` f64 elements into a fresh Vec.
        fn to_host_f64(&self, count: usize) -> Result<Vec<f64>> {
            let mut out = vec![0.0f64; count];
            let bytes = std::mem::size_of_val(out.as_slice());
            debug_assert!(bytes <= self.bytes);
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaMemcpy D2H (f64) failed ({rc})"
                )));
            }
            Ok(out)
        }

        /// Upload host f32 `data` into this **already-allocated** buffer (no
        /// realloc). Used by the streaming reconstructor, which reuses one buffer
        /// across chunks. `data` must fit (`len*4 ≤ self.bytes`).
        fn copy_from_host_f32(&self, data: &[f32]) -> Result<()> {
            let bytes = std::mem::size_of_val(data);
            debug_assert!(bytes <= self.bytes);
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_h2d(self.ptr, data.as_ptr() as *const c_void, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaMemcpy H2D failed ({rc})")));
            }
            Ok(())
        }

        /// Upload host f32 `data` rounded to `f16` into this already-allocated
        /// buffer (no realloc). f16 streaming counterpart of
        /// [`copy_from_host_f32`]; `len*2 ≤ self.bytes`.
        fn copy_from_host_f16(&self, data: &[f32]) -> Result<()> {
            let h: Vec<half::f16> = data.par_iter().map(|&x| half::f16::from_f32(x)).collect();
            let bytes = std::mem::size_of_val(h.as_slice());
            debug_assert!(bytes <= self.bytes);
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_h2d(self.ptr, h.as_ptr() as *const c_void, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaMemcpy H2D (f16) failed ({rc})"
                )));
            }
            Ok(())
        }

        /// Download `count` half-precision elements and widen them back to f32.
        fn to_host_f16_as_f32(&self, count: usize) -> Result<Vec<f32>> {
            let mut h = vec![half::f16::from_f32(0.0); count];
            let bytes = std::mem::size_of_val(h.as_slice());
            debug_assert!(bytes <= self.bytes);
            let rc = unsafe {
                ffi::tomoxide_cuda_memcpy_d2h(h.as_mut_ptr() as *mut c_void, self.ptr, bytes)
            };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaMemcpy D2H (f16) failed ({rc})"
                )));
            }
            // Widen f16→f32 in parallel (see from_host_f16); order preserved.
            Ok(h.par_iter().map(|x| x.to_f32()).collect())
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            unsafe { ffi::tomoxide_cuda_free(self.ptr) };
        }
    }

    thread_local! {
        /// Per-thread reusable device scratch for the composed FFT path, keyed by
        /// exact byte size. `Fft::for_each_slice` runs the per-slice loop on
        /// device-pinned worker threads, and each thread issues many same-shaped
        /// `fft_1d`/`fft_2d` calls, so a `cudaMalloc`/`cudaFree` per call serialized
        /// on the driver and dominated the per-slice cost. Thread-local ⇒ no
        /// locking and each buffer lives on the device its worker is pinned to;
        /// keyed by size ⇒ a constant-shape loop reuses one allocation for all
        /// slices. Buffers are freed when the worker thread exits (process end).
        static FFT_SCRATCH: RefCell<HashMap<usize, DevBuf>> = RefCell::new(HashMap::new());
    }

    /// Run `f` with a thread-local device scratch buffer of exactly `bytes`,
    /// allocating it once per (thread, size) and reusing it thereafter. Replaces
    /// the per-call `DevBuf::from_host_f32` allocate-free in the FFT wrappers.
    fn with_fft_scratch<R>(bytes: usize, f: impl FnOnce(&DevBuf) -> Result<R>) -> Result<R> {
        use std::collections::hash_map::Entry;
        FFT_SCRATCH.with(|cell| {
            let mut map = cell.borrow_mut();
            let buf = match map.entry(bytes) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => e.insert(DevBuf::new(bytes)?),
            };
            f(buf)
        })
    }

    /// An owned CUDA stream. Work issued on it runs in order but overlaps work on
    /// other streams; the async pipeline uses one per double-buffer slot so a
    /// chunk's compute can run while another slot's H2D/D2H copies are in flight.
    struct Stream {
        ptr: *mut c_void,
    }

    impl Stream {
        fn new() -> Result<Self> {
            let ptr = unsafe { ffi::tomoxide_cuda_stream_create() };
            if ptr.is_null() {
                return Err(Error::Backend("cudaStreamCreate failed".into()));
            }
            Ok(Stream { ptr })
        }

        /// Block the calling thread until every operation on this stream finishes.
        fn sync(&self) -> Result<()> {
            let rc = unsafe { ffi::tomoxide_cuda_stream_sync(self.ptr) };
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cudaStreamSynchronize failed ({rc})"
                )));
            }
            Ok(())
        }

        /// Defer all work subsequently enqueued on this stream until `e` fires
        /// (device-side; the host is not blocked). Used to make a copy stream wait
        /// for a compute-stream event before reusing/reading a double buffer.
        fn wait_event(&self, e: &Event) -> Result<()> {
            let rc = unsafe { ffi::tomoxide_cuda_stream_wait_event(self.ptr, e.ptr) };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaStreamWaitEvent failed ({rc})")));
            }
            Ok(())
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            unsafe { ffi::tomoxide_cuda_stream_destroy(self.ptr) };
        }
    }

    /// A CUDA event used only for cross-stream ordering (timing disabled). Record
    /// it on one stream, `Stream::wait_event` it on another.
    struct Event {
        ptr: *mut c_void,
    }

    impl Event {
        fn new() -> Result<Self> {
            let ptr = unsafe { ffi::tomoxide_cuda_event_create() };
            if ptr.is_null() {
                return Err(Error::Backend("cudaEventCreate failed".into()));
            }
            Ok(Event { ptr })
        }

        /// Record on the **compute** (per-thread) stream — the one the FFTs and the
        /// `null`-stream kernels run on (this build uses `--default-stream
        /// per-thread`, so a null stream handle *is* `cudaStreamPerThread`).
        fn record_compute(&self) -> Result<()> {
            let rc = unsafe { ffi::tomoxide_cuda_event_record(self.ptr, std::ptr::null_mut()) };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaEventRecord failed ({rc})")));
            }
            Ok(())
        }

        /// Record on the copy `stream`.
        fn record_on(&self, stream: &Stream) -> Result<()> {
            let rc = unsafe { ffi::tomoxide_cuda_event_record(self.ptr, stream.ptr) };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaEventRecord failed ({rc})")));
            }
            Ok(())
        }

        /// Defer subsequent **compute** (per-thread) work until this event fires.
        fn wait_compute(&self) -> Result<()> {
            let rc =
                unsafe { ffi::tomoxide_cuda_stream_wait_event(std::ptr::null_mut(), self.ptr) };
            if rc != 0 {
                return Err(Error::Backend(format!("cudaStreamWaitEvent failed ({rc})")));
            }
            Ok(())
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            unsafe { ffi::tomoxide_cuda_event_destroy(self.ptr) };
        }
    }

    /// An owned `cfunc_*` handle, freed on drop so a launch error returned with
    /// `?` between its creation and its last use does not leak it.
    struct Handle {
        ptr: *mut c_void,
        free: unsafe extern "C" fn(*mut c_void),
    }

    impl Handle {
        /// Take `ptr` from a `tomoxide_*_new`; null (allocation failed) is an error.
        fn new(
            ptr: *mut c_void,
            free: unsafe extern "C" fn(*mut c_void),
            what: &str,
        ) -> Result<Self> {
            if ptr.is_null() {
                return Err(Error::Backend(format!("{what} allocation failed")));
            }
            Ok(Handle { ptr, free })
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe { (self.free)(self.ptr) };
        }
    }

    /// A page-locked (pinned) host buffer of `f32`. Async H2D/D2H copies only
    /// overlap kernel execution when their host side is pinned — pageable memory
    /// forces the driver into a synchronous staged copy, defeating the pipeline.
    struct PinnedBuf<T = f32> {
        ptr: *mut c_void,
        len: usize, // elements
        _marker: std::marker::PhantomData<T>,
    }

    impl<T: Copy> PinnedBuf<T> {
        fn new(len: usize) -> Result<Self> {
            let bytes = len * std::mem::size_of::<T>();
            // Test/debug hook: refuse a buffer above this many bytes, as a
            // Windows host refuses one beyond its pinned share.
            let refused = std::env::var("TOMOXIDE_CUDA_MAX_PINNED_BYTES")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .is_some_and(|cap| bytes > cap);
            let ptr = if refused {
                std::ptr::null_mut()
            } else {
                unsafe { ffi::tomoxide_cuda_host_alloc(bytes) }
            };
            if ptr.is_null() {
                return Err(Error::Backend(format!("cudaHostAlloc({len} elems) failed")));
            }
            Ok(PinnedBuf {
                ptr,
                len,
                _marker: std::marker::PhantomData,
            })
        }

        fn as_mut_slice(&mut self) -> &mut [T] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) }
        }

        fn as_slice(&self) -> &[T] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) }
        }
    }

    impl<T> Drop for PinnedBuf<T> {
        fn drop(&mut self) {
            unsafe { ffi::tomoxide_cuda_host_free(self.ptr) };
        }
    }

    /// Elements in each slab of a [`PinnedStage`] (64 MiB of `f32`).
    const PINNED_STAGE_ELEMS: usize = 16 << 20;

    /// Moves pageable host data to or from the device through two pinned slabs
    /// of at most [`PINNED_STAGE_ELEMS`], the host filling or emptying one while
    /// the other's DMA runs. The pinned footprint is fixed rather than sized to a
    /// stack, a volume or a device chunk: Windows pins only a share of RAM, so a
    /// buffer that large fails there with RAM to spare.
    struct PinnedStage {
        slab: [PinnedBuf<f32>; 2],
        // Recorded after each slab's latest DMA; synced before the host refills it.
        dma: [Event; 2],
    }

    impl PinnedStage {
        /// Slabs for transfers of up to `len` elements.
        fn new(len: usize) -> Result<Self> {
            let elems = len.clamp(1, PINNED_STAGE_ELEMS);
            Ok(PinnedStage {
                slab: [PinnedBuf::new(elems)?, PinnedBuf::new(elems)?],
                dma: [Event::new()?, Event::new()?],
            })
        }

        /// Enqueue `src` → device `dst` on `stream`, returning once every piece
        /// is staged; work that reads `dst` orders after `stream`.
        fn upload(&mut self, dst: *mut c_void, src: &[f32], stream: &Stream) -> Result<()> {
            let piece = self.slab[0].len;
            for (k, part) in src.chunks(piece).enumerate() {
                let s = k % 2;
                ck(
                    unsafe { ffi::tomoxide_cuda_event_sync(self.dma[s].ptr) },
                    "stage_h2d_sync",
                )?;
                par_copy(&mut self.slab[s].as_mut_slice()[..part.len()], part);
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy_h2d_async(
                            (dst as *mut f32).add(k * piece) as *mut c_void,
                            self.slab[s].ptr,
                            std::mem::size_of_val(part),
                            stream.ptr,
                        )
                    },
                    "stage_h2d",
                )?;
                self.dma[s].record_on(stream)?;
            }
            Ok(())
        }

        /// Copy device `src` → `dst` after the work already on `stream`,
        /// returning once `dst` holds it.
        fn download(&self, dst: &mut [f32], src: *const c_void, stream: &Stream) -> Result<()> {
            let (piece, total) = (self.slab[0].len, dst.len());
            let issue = |k: usize| -> Result<()> {
                let s = k % 2;
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy_d2h_async(
                            self.slab[s].ptr,
                            (src as *const f32).add(k * piece) as *const c_void,
                            piece.min(total - k * piece) * std::mem::size_of::<f32>(),
                            stream.ptr,
                        )
                    },
                    "stage_d2h",
                )?;
                self.dma[s].record_on(stream)
            };
            issue(0)?;
            // Piece k+1's DMA runs while the host empties piece k.
            for (k, out) in dst.chunks_mut(piece).enumerate() {
                if (k + 1) * piece < total {
                    issue(k + 1)?;
                }
                let s = k % 2;
                ck(
                    unsafe { ffi::tomoxide_cuda_event_sync(self.dma[s].ptr) },
                    "stage_d2h_sync",
                )?;
                let n = out.len();
                par_copy(out, &self.slab[s].as_slice()[..n]);
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod pinned_stage_tests {
        use super::*;

        // 2.5 slabs per transfer: pieces alternate slabs, the last one is short,
        // and the second upload refills slabs the first one's DMA still owns.
        #[test]
        fn pieces_round_trip_through_two_slabs() {
            let _b = CudaBackend::new().expect("cuda backend");
            ck(unsafe { ffi::tomoxide_cuda_set_device(0) }, "set_device").unwrap();
            let (slab, len) = (1000usize, 2500usize);
            let mut stage = PinnedStage {
                slab: [PinnedBuf::new(slab).unwrap(), PinnedBuf::new(slab).unwrap()],
                dma: [Event::new().unwrap(), Event::new().unwrap()],
            };
            let a: Vec<f32> = (0..len).map(|i| i as f32).collect();
            let b: Vec<f32> = (0..len).map(|i| -(i as f32) - 0.5).collect();
            let bytes = len * std::mem::size_of::<f32>();
            let dev = [DevBuf::new(bytes).unwrap(), DevBuf::new(bytes).unwrap()];
            let stream = Stream::new().unwrap();
            stage.upload(dev[0].ptr, &a, &stream).unwrap();
            stage.upload(dev[1].ptr, &b, &stream).unwrap();
            let (mut ra, mut rb) = (vec![0.0f32; len], vec![0.0f32; len]);
            stage.download(&mut ra, dev[0].ptr, &stream).unwrap();
            stage.download(&mut rb, dev[1].ptr, &stream).unwrap();
            assert_eq!(ra, a);
            assert_eq!(rb, b);
        }
    }

    /// A pinned (`cudaHostAlloc`) [`HostBuffer`] of `f32` for the streaming
    /// reader to fill via `read_slice_into`, so a chunk's H2D is a direct DMA. The
    /// page-locked bytes are plain host memory — safe to fill on the reader thread
    /// and upload/free on the compute thread — so it is `Send` (the raw pointer in
    /// `PinnedBuf` only blocks the auto-derive).
    pub(super) struct PinnedHostBuffer(PinnedBuf<f32>);

    impl PinnedHostBuffer {
        /// Allocate `len` pinned `f32`. Errors propagate so the caller can fall
        /// back to a plain `Vec` buffer.
        pub(super) fn new(len: usize) -> Result<Self> {
            Ok(PinnedHostBuffer(PinnedBuf::<f32>::new(len)?))
        }
    }

    // SAFETY: the wrapped pointer addresses page-locked host memory with no
    // thread affinity; `cudaHostAlloc`/`cudaFreeHost` and plain loads/stores are
    // valid from any thread, and the buffer is moved (not shared) across the
    // reader→compute channel.
    unsafe impl Send for PinnedHostBuffer {}

    impl crate::backend::HostBuffer for PinnedHostBuffer {
        fn as_mut_slice(&mut self) -> &mut [f32] {
            self.0.as_mut_slice()
        }
        fn as_slice(&self) -> &[f32] {
            self.0.as_slice()
        }
    }

    impl FilteredBackproject for CudaBackend {
        /// Parallel-beam voxel-driven back-projection via the vendored
        /// `cfunc_linerec` kernel (phi = π/2, gain 1), about `geom.center` (the
        /// analytic dispatcher hands a filtered sinogram centred at `ncols/2`,
        /// the iterative solvers the caller's centre). Output is
        /// `[nz, n, n]` in the **CPU/tomopy convention**: the kernel's tomocupy
        /// y-flip has been unified to the CPU handedness (Phase 1/2 cross-backend
        /// unification), so CUDA back-projection matches the CPU back-projector
        /// directly (see `tests/cuda_cpu_convention_parity.rs` and
        /// `docs/ARCHITECTURE.md §4.1`). Like every `FilteredBackproject`, this is
        /// the *pure* adjoint `Wᵀ` (no angular-quadrature gain): the analytic
        /// dispatcher applies the FBP `π/nproj` dθ weight itself, and the iterative
        /// solvers consume `Wᵀ` directly.
        fn backproject(
            &self,
            sino: &Tomo<f32>,
            geom: &Geometry,
            out: &mut Volume<f32>,
        ) -> Result<()> {
            use_selected_device()?;
            let pg = pair_geom(geom)?;
            let s = sino.as_layout(Layout::Sinogram); // [nz, nproj, ncols], no copy if already
            let nz = s.n_rows();
            let nproj = s.n_angles();
            let ncols = s.n_cols();
            let (oz, ny, nx) = out.dims();
            if ny != ncols || nx != ncols {
                return Err(Error::InvalidParam(format!(
                    "cuda back-projection needs a square grid = detector width {ncols}; got {ny}x{nx}"
                )));
            }
            let theta = &geom.angles.0;
            if theta.len() != nproj {
                return Err(Error::ShapeMismatch {
                    expected: format!("{nproj} angles"),
                    found: theta.len().to_string(),
                });
            }
            // Laminography: back-project the `[nz, nproj, n]` sinogram into the
            // `[rh, n, n]` volume (rh = output height) with the tilted geometry
            // (sz = 0, ncz = rh). Pure adjoint `Wᵀ` — the exact transpose of the
            // tilted forward projector, so {A, Aᵀ} is a true adjoint pair.
            if matches!(geom.beam, Beam::Laminography { .. }) {
                let rh = oz;
                let sino_std = s.array.as_standard_layout();
                let sino_slice = sino_std
                    .as_slice()
                    .expect("as_standard_layout is C-contiguous");
                let g = DevBuf::from_host_f32(sino_slice)?;
                let theta_d = DevBuf::from_host_f32(theta)?;
                let f = DevBuf::zeroed(rh * ncols * ncols * std::mem::size_of::<f32>())?;
                let handle = Handle::new(
                    unsafe { ffi::tomoxide_linerec_new(nproj, nz, ncols, nproj, rh) },
                    ffi::tomoxide_linerec_free,
                    "cfunc_linerec",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_linerec_backproject(
                            handle.ptr,
                            f.ptr,
                            g.ptr,
                            theta_d.ptr as *const f32,
                            pg.phi,
                            pg.axis,
                            1.0,       // pure adjoint Wᵀ
                            0,         // sz
                            rh as i32, // volume z centred on the full recon height
                            std::ptr::null_mut(),
                        )
                    },
                    "linerec backproject",
                )?;
                let rc = unsafe { ffi::tomoxide_cuda_sync() };
                drop(handle);
                if rc != 0 {
                    return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
                }
                let mut host = vec![0.0f32; rh * ncols * ncols];
                f.to_host_f32(&mut host)?;
                out.array = Array3::from_shape_vec((rh, ncols, ncols), host)
                    .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?;
                return Ok(());
            }
            if oz != nz {
                return Err(Error::ShapeMismatch {
                    expected: format!("{nz} sinogram rows"),
                    found: oz.to_string(),
                });
            }
            // Materialize a C-contiguous host buffer for the flat D2H upload:
            // the analytic path hands a contiguous `sino.clone()` (borrowed, no
            // copy), but the iterative solvers hand strided sub-sinograms
            // (`select(Axis(1), …)` over an angle subset, e.g. OSEM) — copy those.
            let sino_std = s.array.as_standard_layout();
            let sino_slice = sino_std
                .as_slice()
                .expect("as_standard_layout is C-contiguous");

            // Device buffers: filtered sinogram, theta, output volume.
            let g = DevBuf::from_host_f32(sino_slice)?;
            let theta_d = DevBuf::from_host_f32(theta)?;
            let f = DevBuf::zeroed(nz * ncols * ncols * std::mem::size_of::<f32>())?;

            // cfunc_linerec(nproj, nz, n, ncproj=nproj, ncz=nz): whole stack at once.
            let handle = Handle::new(
                unsafe { ffi::tomoxide_linerec_new(nproj, nz, ncols, nproj, nz) },
                ffi::tomoxide_linerec_free,
                "cfunc_linerec",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_linerec_backproject(
                        handle.ptr,
                        f.ptr,
                        g.ptr,
                        theta_d.ptr as *const f32,
                        pg.phi, // π/2 (parallel beam)
                        pg.axis,
                        1.0, // pure adjoint Wᵀ — no angular-quadrature gain
                        0,
                        nz as i32, // parallel beam: rh == nz
                        std::ptr::null_mut(),
                    )
                },
                "linerec backproject",
            )?;
            let rc = unsafe { ffi::tomoxide_cuda_sync() };
            drop(handle);
            if rc != 0 {
                return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
            }

            let mut host = vec![0.0f32; nz * ncols * ncols];
            f.to_host_f32(&mut host)?;
            out.array = Array3::from_shape_vec((nz, ncols, ncols), host)
                .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?;
            Ok(())
        }
    }

    impl ForwardProject for CudaBackend {
        /// Parallel-beam forward projection (`forwardprojection_ker`), the exact
        /// discrete transpose of [`FilteredBackproject::backproject`]
        /// (`cfunc_linerec`, phi = π/2, gain 1): same handedness, centre, and
        /// both unweighted, so the two form a true `{A, Aᵀ}` pair — matching the
        /// CPU projector pair — which is what the generic iterative solvers
        /// (SIRT/MLEM/OSEM/OSPML/PML/GRAD/TIKH/TV) require. `A` is the plain
        /// line-integral Radon transform (unit pixel spacing), so a converged
        /// solve of `A x = p` yields the physical μ. Like the back-projector, it
        /// projects about `geom.center` (`pair_geom`) and assumes the detector
        /// width equals the grid `n`. Output is `[nz, nproj, n]` in
        /// `Sinogram` layout.
        fn project(&self, vol: &Volume<f32>, geom: &Geometry, out: &mut Tomo<f32>) -> Result<()> {
            use_selected_device()?;
            let pg = pair_geom(geom)?;
            let (rh, ny, nx) = vol.dims(); // volume z-extent (== detector rows for parallel)
            if ny != nx {
                return Err(Error::InvalidParam(format!(
                    "cuda forward projection needs a square grid; got {ny}x{nx}"
                )));
            }
            let n = nx;
            let nproj = geom.angles.0.len();
            let ncols = geom.detector.width;
            if ncols != n {
                return Err(Error::InvalidParam(format!(
                    "cuda forward projection needs detector width = grid {n}; got {ncols}"
                )));
            }
            // Detector rows: for the parallel beam this equals the volume height;
            // for laminography the tilted axis makes `rh != nz`, so the detector
            // row count comes from the geometry.
            let nz = geom.detector.height;
            let theta = &geom.angles.0;
            if theta.len() != nproj {
                return Err(Error::ShapeMismatch {
                    expected: format!("{nproj} angles"),
                    found: theta.len().to_string(),
                });
            }
            // Laminography: forward-project the whole `[rh, n, n]` volume into the
            // `[nz, nproj, n]` sinogram with the tilted geometry (sz = 0, ncz = rh).
            // The exact transpose of the `cfunc_linerec` back-projector used by the
            // analytic/iterative lamino paths, so {A, Aᵀ} is a true adjoint pair.
            if let Beam::Laminography { .. } = geom.beam {
                let vol_std = vol.array.as_standard_layout();
                let vol_slice = vol_std
                    .as_slice()
                    .expect("as_standard_layout is C-contiguous");
                let f = DevBuf::from_host_f32(vol_slice)?;
                let theta_d = DevBuf::from_host_f32(theta)?;
                let g = DevBuf::zeroed(nz * nproj * n * std::mem::size_of::<f32>())?;
                let scratch = fwd_scratch(pg.phi, n, rh)?;
                let (sp, sb) = scratch_raw(&scratch);
                ck(
                    unsafe {
                        ffi::tomoxide_forwardproject(
                            g.ptr,
                            f.ptr,
                            theta_d.ptr as *const f32,
                            pg.phi,
                            pg.axis,
                            0,
                            rh as i32,
                            nz as i32,
                            n as i32,
                            rh as i32, // volume z centred on the full recon height
                            nproj as i32,
                            sp,
                            sb,
                            std::ptr::null_mut(),
                        )
                    },
                    "forwardproject",
                )?;
                let rc = unsafe { ffi::tomoxide_cuda_sync() };
                if rc != 0 {
                    return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
                }
                let mut host = vec![0.0f32; nz * nproj * n];
                g.to_host_f32(&mut host)?;
                let array = Array3::from_shape_vec((nz, nproj, n), host)
                    .map_err(|e| Error::InvalidParam(format!("cuda sinogram shape: {e}")))?;
                *out = Tomo::new(array, Layout::Sinogram);
                return Ok(());
            }
            let nz = rh; // parallel beam: volume height == detector rows
                         // Materialize a C-contiguous host buffer for the flat D2H upload
                         // (borrowed when already contiguous, copied otherwise), so the
                         // iterative solvers may hand any array layout — symmetric with the
                         // back-projector's sinogram handling.
            let vol_std = vol.array.as_standard_layout();
            let vol_slice = vol_std
                .as_slice()
                .expect("as_standard_layout is C-contiguous");

            // Device buffers: input volume, theta, zeroed output sinogram (the
            // kernel accumulates into it), the gather's scratch.
            let f = DevBuf::from_host_f32(vol_slice)?;
            let theta_d = DevBuf::from_host_f32(theta)?;
            let g = DevBuf::zeroed(nz * nproj * n * std::mem::size_of::<f32>())?;
            let scratch = fwd_scratch(pg.phi, n, nz)?;
            let (sp, sb) = scratch_raw(&scratch);

            ck(
                unsafe {
                    ffi::tomoxide_forwardproject(
                        g.ptr,
                        f.ptr,
                        theta_d.ptr as *const f32,
                        pg.phi, // π/2 (parallel beam)
                        pg.axis,
                        0,
                        nz as i32,
                        nz as i32,
                        n as i32,
                        nz as i32, // parallel beam: rh == nz
                        nproj as i32,
                        sp,
                        sb,
                        std::ptr::null_mut(),
                    )
                },
                "forwardproject",
            )?;
            let rc = unsafe { ffi::tomoxide_cuda_sync() };
            if rc != 0 {
                return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
            }

            let mut host = vec![0.0f32; nz * nproj * n];
            g.to_host_f32(&mut host)?;
            let array = Array3::from_shape_vec((nz, nproj, n), host)
                .map_err(|e| Error::InvalidParam(format!("cuda sinogram shape: {e}")))?;
            *out = Tomo::new(array, Layout::Sinogram);
            Ok(())
        }
    }

    impl RayProject for CudaBackend {
        /// Row-action (ART/BART) rows. The row-action solvers are sequential
        /// Kaczmarz updates (no GPU kernel in this design) and the rows are
        /// geometry-only, so CUDA reuses the shared host geometry
        /// `parallel_ray_rows` — byte-identical to the CPU backend's rows.
        fn ray_rows(&self, geom: &Geometry, n: usize) -> Result<Vec<Vec<RayRow>>> {
            parallel_ray_rows(geom, n)
        }
    }

    /// What the `{A, Aᵀ}` kernel pair reads of a geometry: the tilt `phi`
    /// (`π/2` for a parallel beam) and `axis`, the detector column voxel column
    /// `n/2` lands on — `geom.center`, as the CPU projector pair reads it.
    /// Threaded into [`DevPair`] and the host
    /// projectors so both directions always share it.
    #[cfg(feature = "cuda")]
    #[derive(Clone, Copy)]
    struct PairGeom {
        phi: f32,
        axis: f32,
    }

    /// [`PairGeom`] of `geom`. The kernels take one centre for every row, so a
    /// `Center::PerRow` with differing values is refused rather than read at
    /// row 0.
    #[cfg(feature = "cuda")]
    fn pair_geom(geom: &Geometry) -> Result<PairGeom> {
        let phi = match geom.beam {
            Beam::Parallel => std::f32::consts::FRAC_PI_2,
            Beam::Laminography { phi } => phi,
            Beam::Cone { .. } => {
                return Err(Error::InvalidParam(
                    "the cuda projector pair supports parallel beam and laminography only".into(),
                ));
            }
        };
        let axis = match &geom.center {
            Center::Scalar(c) => *c,
            Center::PerRow(v) => {
                let first = *v
                    .first()
                    .ok_or_else(|| Error::InvalidParam("empty PerRow centre".into()))?;
                if v.iter().any(|c| *c != first) {
                    return Err(Error::InvalidParam(
                        "the cuda projector pair takes one rotation centre; \
                         geom.center is Center::PerRow with differing values"
                            .into(),
                    ));
                }
                first
            }
        };
        Ok(PairGeom { phi, axis })
    }

    /// Device scratch `tomoxide_forwardproject` uses for this geometry (the
    /// parallel-beam gather's transposed volume chunk), sized by the kernel's
    /// own `tomoxide_forwardproject_scratch_bytes`; `None` when it needs none.
    #[cfg(feature = "cuda")]
    fn fwd_scratch(phi: f32, n: usize, ncz: usize) -> Result<Option<DevBuf>> {
        let bytes =
            unsafe { ffi::tomoxide_forwardproject_scratch_bytes(phi, n as i32, ncz as i32) };
        if bytes == 0 {
            return Ok(None);
        }
        DevBuf::new(bytes).map(Some)
    }

    /// `(ptr, bytes)` of a [`fwd_scratch`] buffer for the FFI call.
    #[cfg(feature = "cuda")]
    fn scratch_raw(scratch: &Option<DevBuf>) -> (*mut c_void, usize) {
        scratch
            .as_ref()
            .map_or((std::ptr::null_mut(), 0), |b| (b.ptr, b.bytes))
    }

    /// The device-resident solvers' projector pair for one geometry: `A` from
    /// the volume `[rh, n, n]` to the sinogram `[nz, nproj, n]`, and its exact
    /// adjoint `Aᵀ` at gain 1 (the angular-quadrature weight belongs to the
    /// analytic FBP paths only). Both directions take the one `rh`, so the
    /// volume z each centres on `rh/2` cannot disagree. It owns the gather's
    /// scratch, allocated with the solver's other buffers so nothing is
    /// allocated inside the iterations.
    #[cfg(feature = "cuda")]
    struct DevPair {
        pg: PairGeom,
        nz: usize,
        rh: usize,
        n: usize,
        scratch: Option<DevBuf>,
    }

    #[cfg(feature = "cuda")]
    impl DevPair {
        /// `nz` detector rows, `rh` volume slices
        /// ([`crate::params::ReconParams::volume_height`]), grid `n` = detector
        /// width.
        fn new(pg: PairGeom, nz: usize, rh: usize, n: usize) -> Result<Self> {
            Ok(DevPair {
                pg,
                nz,
                rh,
                n,
                scratch: fwd_scratch(pg.phi, n, rh)?,
            })
        }

        /// A `cfunc_linerec` handle for [`Self::adjoint`] over `nproj` angles.
        fn handle(&self, nproj: usize) -> Result<Handle> {
            Handle::new(
                unsafe { ffi::tomoxide_linerec_new(nproj, self.nz, self.n, nproj, self.rh) },
                ffi::tomoxide_linerec_free,
                "cfunc_linerec",
            )
        }

        /// Download the device volume `f` as `[rh, n, n]`.
        fn download(&self, f: &DevBuf) -> Result<Volume<f32>> {
            let mut host = vec![0.0f32; self.rh * self.n * self.n];
            f.to_host_f32(&mut host)?;
            let array = Array3::from_shape_vec((self.rh, self.n, self.n), host)
                .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?;
            Ok(Volume::new(array))
        }

        /// On-device `g = A f`: zero `g` (the kernel accumulates) then launch.
        ///
        /// # Safety
        /// `g`/`f`/`theta` must be valid device pointers sized for
        /// `[nz,nproj,n]` / `[rh,n,n]` / `[nproj]`.
        unsafe fn forward(
            &self,
            g: *mut c_void,
            f: *const c_void,
            theta: *const f32,
            nproj: usize,
        ) -> Result<()> {
            let (nz, rh, n, pg) = (self.nz, self.rh, self.n, self.pg);
            let null = std::ptr::null_mut::<c_void>();
            let sbytes = nz * nproj * n * std::mem::size_of::<f32>();
            let (sp, sb) = scratch_raw(&self.scratch);
            ck(
                ffi::tomoxide_cuda_memset_async(g, 0, sbytes, null),
                "memset",
            )?;
            ck(
                ffi::tomoxide_forwardproject(
                    g,
                    f,
                    theta,
                    pg.phi,
                    pg.axis,
                    0, // sz: whole volume, no offset
                    rh as i32,
                    nz as i32,
                    n as i32,
                    rh as i32,
                    nproj as i32,
                    sp,
                    sb,
                    null,
                ),
                "forwardproject",
            )
        }

        /// On-device `f = Aᵀ g` through `handle` (from [`Self::handle`] for
        /// `g`'s angles): zero `f` (the kernel accumulates) then launch.
        ///
        /// # Safety
        /// `f`/`g`/`theta` must be valid device pointers sized for
        /// `[rh,n,n]` / `[nz,nproj,n]` / `[nproj]`.
        unsafe fn adjoint(
            &self,
            handle: &Handle,
            f: *mut c_void,
            g: *const c_void,
            theta: *const f32,
        ) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let vbytes = self.rh * self.n * self.n * std::mem::size_of::<f32>();
            ck(
                ffi::tomoxide_cuda_memset_async(f, 0, vbytes, null),
                "memset",
            )?;
            ck(
                ffi::tomoxide_linerec_backproject(
                    handle.ptr,
                    f,
                    g,
                    theta,
                    self.pg.phi,
                    self.pg.axis,
                    1.0,
                    0,
                    self.rh as i32,
                    null,
                ),
                "linerec backproject",
            )
        }
    }

    /// Device-resident SIRT: upload `b`/θ/ones once, precompute the ray-length
    /// `R = 1/A(1)` and sensitivity `C = 1/Aᵀ(1)` weights on-device, then run every
    /// iteration `x ← x + C ∘ Aᵀ(R ∘ (b − A x))` entirely on the GPU, and download
    /// `x` once. Reuses the same `A`/`Aᵀ` kernels (and one back-projection handle)
    /// as the generic path, so the result matches the host SIRT to the atomic-add
    /// ordering floor.
    /// Initial device iterate for a device-resident solver: the warm-start `init`
    /// host volume (physical domain) scaled by `inv_scale` — `1.0` for the
    /// physical-domain solvers (SIRT/EM/OSPML), `1/r` for the r-scaled ones
    /// (GRAD/TIKH/TV) — else a constant-`default` volume. Single upload; mirrors
    /// the host [`crate::recon::init_volume`] seeding.
    #[cfg(feature = "cuda")]
    fn seed_buf(init: Option<&[f32]>, default: f32, len: usize, inv_scale: f32) -> Result<DevBuf> {
        let host: Vec<f32> = match init {
            Some(h) => h.iter().map(|v| v * inv_scale).collect(),
            None => vec![default; len],
        };
        DevBuf::from_host_f32(&host)
    }

    #[cfg(feature = "cuda")]
    fn sirt_device(
        sino: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        num_iter: usize,
        init: Option<&[f32]>,
    ) -> Result<Volume<f32>> {
        let (rh, n) = (pair.rh, pair.n);
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, nproj, ncols) = (s.n_rows(), s.n_angles(), s.n_cols());
        let sino_std = s.array.as_standard_layout();
        let sino_slice = sino_std
            .as_slice()
            .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;
        let theta = &geom.angles.0;

        let (nvol, nsino) = (rh * n * n, nz * nproj * ncols);
        let (vbytes, sbytes) = (
            nvol * std::mem::size_of::<f32>(),
            nsino * std::mem::size_of::<f32>(),
        );
        let null = std::ptr::null_mut::<c_void>();

        let theta_d = DevBuf::from_host_f32(theta)?;
        let tp = theta_d.ptr as *const f32;
        let b_d = DevBuf::from_host_f32(sino_slice)?;
        let vol_d = seed_buf(init, 0.0, nvol, 1.0)?; // x (init 0 or warm-start)
        let ax_d = DevBuf::zeroed(sbytes)?; // A x, reused as the weighted residual
        let corr_d = DevBuf::zeroed(vbytes)?; // Aᵀ(…)
        let rw_d = DevBuf::zeroed(sbytes)?; // R = 1/A(1)
        let cw_d = DevBuf::zeroed(vbytes)?; // C = 1/Aᵀ(1)

        let handle = pair.handle(nproj)?;

        // All ops on the per-thread default stream (null) → FIFO-ordered, so one
        // sync before the download suffices.
        unsafe {
            // The ones of A(1) / Aᵀ(1) ride in cw_d / ax_d before those hold C
            // and A x: no extra volume or sinogram on the device.
            cw_d.copy_from_host_f32(&vec![1.0f32; nvol])?;
            pair.forward(ax_d.ptr, cw_d.ptr, tp, nproj)?; // A(1)
            ck(
                ffi::tomoxide_iter_recip_thresh(rw_d.ptr, ax_d.ptr, 1e-6, nsino, null),
                "iter_recip_thresh",
            )?; // R
            ax_d.copy_from_host_f32(&vec![1.0f32; nsino])?;
            pair.adjoint(&handle, corr_d.ptr, ax_d.ptr, tp)?; // Aᵀ(1)
            ck(
                ffi::tomoxide_iter_recip_thresh(cw_d.ptr, corr_d.ptr, 1e-6, nvol, null),
                "iter_recip_thresh",
            )?; // C
            for _ in 0..num_iter.max(1) {
                pair.forward(ax_d.ptr, vol_d.ptr, tp, nproj)?; // ax = A x
                ck(
                    ffi::tomoxide_iter_residual(ax_d.ptr, b_d.ptr, rw_d.ptr, nsino, null),
                    "iter_residual",
                )?; // (b−Ax)∘R
                pair.adjoint(&handle, corr_d.ptr, ax_d.ptr, tp)?; // corr = Aᵀ(…)
                ck(
                    ffi::tomoxide_iter_update(vol_d.ptr, cw_d.ptr, corr_d.ptr, nvol, null),
                    "iter_update",
                )?;
                // x += C∘corr
            }
        }

        let rc = unsafe { ffi::tomoxide_cuda_sync() };
        drop(handle);
        if rc != 0 {
            return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
        }
        pair.download(&vol_d)
    }

    /// Multi-GPU angle-split SIRT for laminography — the same `A`/`Aᵀ` tilted
    /// projector pair as [`sirt_device`], but the projection angles are sharded
    /// across GPUs so the full-angle sinogram working set never has to fit one
    /// device. Each GPU `g` holds the **whole** volume `x` (`[rh, n, n]`) plus
    /// only its angle chunk of the sinogram (`bₘ`, ray weights `Rₘ`, forward
    /// scratch), which is why a tilted volume too large for a single 32 GB card
    /// (the sinogram is 3 full copies of `nz·nproj·ncols`) fits when the angles
    /// divide across 4.
    ///
    /// SIRT is `x ← x + C ∘ Aᵀ(R ∘ (b − A x))`. Sharded:
    /// * `A x` and `R ∘ (b − A x)` are per-ray, so each GPU computes its angle
    ///   chunk independently — no communication.
    /// * `Aᵀ(…)` is a sum over angles, so each GPU produces a **partial** volume
    ///   `Aᵀₘ(…)`; the full correction is `Σₘ Aᵀₘ`, an all-reduce of the
    ///   `[rh, n, n]` volume across GPUs each iteration (host tree-sum under the
    ///   barrier; the reduced volume is the only per-iteration cross-GPU
    ///   traffic).
    /// * `C = 1/Aᵀ(1)` is the same angle-sum sensitivity, reduced **once** before
    ///   the loop; `R = 1/A(1)` is per-ray and stays local.
    ///
    /// Every GPU applies the identical (globally reduced) update to its identical
    /// volume copy, so all copies stay bit-identical across iterations and only
    /// GPU 0's copy is downloaded. Bit-parity with `sirt_device` holds to the
    /// atomic-add floor plus the angle-partition sum reassociation (the partial
    /// backprojections sum in a different order than one device's single pass).
    #[cfg(feature = "cuda")]
    fn sirt_multigpu_lamino(
        sino: &Tomo<f32>,
        geom: &Geometry,
        n: usize,
        rh: usize,
        num_iter: usize,
        init: Option<&[f32]>,
        devices: &[i32],
    ) -> Result<Volume<f32>> {
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, nproj, ncols) = (s.n_rows(), s.n_angles(), s.n_cols());
        let pg = pair_geom(geom)?;
        let theta = &geom.angles.0;
        let nvol = rh * n * n;
        let vbytes = nvol * std::mem::size_of::<f32>();
        let sino_std = s.array.as_standard_layout();
        let sino_slice = sino_std
            .as_slice()
            .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;

        // Contiguous angle chunks, one per device (drop empty chunks when
        // nproj < devices so `g` is the real worker count).
        let bounds: Vec<(usize, usize, i32)> = devices
            .iter()
            .enumerate()
            .map(|(i, &dev)| {
                (
                    i * nproj / devices.len(),
                    (i + 1) * nproj / devices.len(),
                    dev,
                )
            })
            .filter(|&(a0, a1, _)| a1 > a0)
            .collect();
        let g = bounds.len();

        // Zero seed (or warm-start), broadcast identically to every GPU.
        let init_owned: Vec<f32>;
        let init_slice: &[f32] = match init {
            Some(v) => v,
            None => {
                init_owned = vec![0.0f32; nvol];
                &init_owned
            }
        };

        // Cross-GPU all-reduce scratch: one volume slot per worker (written by its
        // owner) and one shared `summed` volume. Worker 0 alone sums the slots
        // into `summed` between two barriers — the other workers wait, then read
        // `summed` concurrently. Summing on one worker (rayon-parallel over the
        // volume) is g× less arithmetic than every worker re-summing, and avoids
        // the host-memory-bandwidth thrash of g concurrent full-volume sweeps.
        let partials: Vec<std::sync::RwLock<Vec<f32>>> = (0..g)
            .map(|_| std::sync::RwLock::new(vec![0.0f32; nvol]))
            .collect();
        let summed: std::sync::RwLock<Vec<f32>> = std::sync::RwLock::new(vec![0.0f32; nvol]);
        let barrier = std::sync::Barrier::new(g);
        let result: Mutex<Option<Vec<f32>>> = Mutex::new(None);

        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = bounds
                .iter()
                .copied()
                .enumerate()
                .map(|(gi, (a0, a1, dev))| {
                    let partials = &partials;
                    let summed = &summed;
                    let barrier = &barrier;
                    let result = &result;
                    scope.spawn(move || -> Result<()> {
                        let _scope = super::DeviceScope::enter(&[dev])?;
                        let len = a1 - a0;
                        let nsub = nz * len * ncols;
                        let sbytes = nsub * std::mem::size_of::<f32>();
                        let null = std::ptr::null_mut::<c_void>();

                        // All-reduce Σₘ of a `[rh,n,n]` partial across workers:
                        // each writes its slot, then worker 0 alone sums the slots
                        // into `summed` (rayon over the volume) while the others
                        // wait; on return every worker reads `summed`. Two barriers
                        // bracket worker 0's exclusive write.
                        let allreduce = |hc: Vec<f32>| {
                            *partials[gi].write().unwrap() = hc;
                            barrier.wait();
                            if gi == 0 {
                                let mut acc = vec![0.0f32; nvol];
                                for slot in partials.iter() {
                                    let p = slot.read().unwrap();
                                    acc.par_iter_mut()
                                        .zip(p.par_iter())
                                        .for_each(|(a, &b)| *a += b);
                                }
                                *summed.write().unwrap() = acc;
                            }
                            barrier.wait();
                        };

                        // This worker's angle chunk: contiguous θ and sinogram
                        // (gather the [z, a0..a1, :] band out of [nz, nproj, ncols]).
                        let theta_g: Vec<f32> = theta[a0..a1].to_vec();
                        let mut bslice = vec![0.0f32; nsub];
                        for z in 0..nz {
                            let src = &sino_slice
                                [z * nproj * ncols + a0 * ncols..z * nproj * ncols + a1 * ncols];
                            bslice[z * len * ncols..(z + 1) * len * ncols].copy_from_slice(src);
                        }

                        let theta_d = DevBuf::from_host_f32(&theta_g)?;
                        let tp = theta_d.ptr as *const f32;
                        let b_d = DevBuf::from_host_f32(&bslice)?;
                        let vol_d = DevBuf::from_host_f32(init_slice)?; // full volume copy
                        let ax_d = DevBuf::zeroed(sbytes)?; // A x / weighted residual
                        let rw_d = DevBuf::zeroed(sbytes)?; // R = 1/A(1) (local)
                        let corr_d = DevBuf::zeroed(vbytes)?; // Aᵀ(…) partial, then global
                        let cw_d = DevBuf::zeroed(vbytes)?; // C = 1/Aᵀ(1) (global)
                        let pair = DevPair::new(pg, nz, rh, n)?;
                        let handle = pair.handle(len)?;

                        // Ray weights R = 1/A(1) — local (each ray is on one GPU).
                        // The ones ride in cw_d / ax_d before those hold C and
                        // A x, as in sirt_device.
                        cw_d.copy_from_host_f32(&vec![1.0f32; nvol])?;
                        unsafe {
                            pair.forward(ax_d.ptr, cw_d.ptr, tp, len)?;
                            ck(
                                ffi::tomoxide_iter_recip_thresh(
                                    rw_d.ptr, ax_d.ptr, 1e-6, nsub, null,
                                ),
                                "iter_recip_thresh",
                            )?;
                        }
                        // Partial sensitivity Aᵀₘ(1) → corr_d, then all-reduce → C.
                        ax_d.copy_from_host_f32(&vec![1.0f32; nsub])?;
                        unsafe {
                            pair.adjoint(&handle, corr_d.ptr, ax_d.ptr, tp)?;
                            if ffi::tomoxide_cuda_sync() != 0 {
                                return Err(Error::Backend("cuda sync failed".into()));
                            }
                        }
                        {
                            let mut hc = vec![0.0f32; nvol];
                            corr_d.to_host_f32(&mut hc)?;
                            allreduce(hc); // Σₘ Aᵀₘ(1) → summed
                        }
                        let cwh: Vec<f32> = summed
                            .read()
                            .unwrap()
                            .par_iter()
                            .map(|&v| if v.abs() > 1e-6 { 1.0 / v } else { 0.0 })
                            .collect();
                        cw_d.copy_from_host_f32(&cwh)?;

                        // SIRT iterations, volume resident, correction all-reduced.
                        for _ in 0..num_iter.max(1) {
                            unsafe {
                                pair.forward(ax_d.ptr, vol_d.ptr, tp, len)?; // A x
                                ck(
                                    ffi::tomoxide_iter_residual(
                                        ax_d.ptr, b_d.ptr, rw_d.ptr, nsub, null,
                                    ),
                                    "iter_residual",
                                )?; // (b−Ax)∘R
                                pair.adjoint(&handle, corr_d.ptr, ax_d.ptr, tp)?; // Aᵀₘ(…)
                                if ffi::tomoxide_cuda_sync() != 0 {
                                    return Err(Error::Backend("cuda sync failed".into()));
                                }
                            }
                            {
                                let mut hc = vec![0.0f32; nvol];
                                corr_d.to_host_f32(&mut hc)?;
                                allreduce(hc); // Σₘ Aᵀₘ(…) → summed
                            }
                            corr_d.copy_from_host_f32(&summed.read().unwrap())?; // global correction back on device
                            unsafe {
                                ck(
                                    ffi::tomoxide_iter_update(
                                        vol_d.ptr, cw_d.ptr, corr_d.ptr, nvol, null,
                                    ),
                                    "iter_update",
                                )?; // x += C∘corr
                                if ffi::tomoxide_cuda_sync() != 0 {
                                    return Err(Error::Backend("cuda sync failed".into()));
                                }
                            }
                        }

                        // Every copy is identical; only GPU 0 downloads.
                        if gi == 0 {
                            let mut host = vec![0.0f32; nvol];
                            vol_d.to_host_f32(&mut host)?;
                            *result.lock().unwrap() = Some(host);
                        }
                        drop(handle);
                        Ok(())
                    })
                })
                .collect();
            for h in handles {
                h.join()
                    .unwrap_or_else(|_| Err(Error::Backend("cuda SIRT worker panicked".into())))?;
            }
            Ok(())
        })?;

        let host = result
            .into_inner()
            .unwrap()
            .ok_or_else(|| Error::Backend("multi-GPU SIRT produced no volume".into()))?;
        let array = Array3::from_shape_vec((rh, n, n), host)
            .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?;
        Ok(Volume::new(array))
    }

    /// One ordered subset held device-resident: its angles (θ), gathered
    /// measured sinogram `bₛ`, iteration-invariant sensitivity `Aₛᵀ(1)`, a reused
    /// `cfunc_linerec` handle, and a scratch `Aₛ x` buffer. `len` = subset angles.
    #[cfg(feature = "cuda")]
    struct DevSubset {
        theta_d: DevBuf,
        b_d: DevBuf,
        sens_d: DevBuf,
        ax_d: DevBuf,
        handle: Handle,
        len: usize,
    }

    /// Build every ordered subset device-resident: for each subset gather its θ
    /// and measured sinogram `bₛ` (uploaded once), precompute the sensitivity
    /// `Aₛᵀ(1)` on-device, and create a reused `cfunc_linerec` handle (freed by
    /// its [`Handle`]). Shared by [`em_device`] and [`ospml_device`].
    #[cfg(feature = "cuda")]
    fn build_dev_subsets(
        s: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        subsets_idx: Vec<Vec<usize>>,
    ) -> Result<Vec<DevSubset>> {
        let (nz, ncols) = (s.n_rows(), s.n_cols());
        let vbytes = pair.rh * pair.n * pair.n * std::mem::size_of::<f32>();
        let mut subs: Vec<DevSubset> = Vec::with_capacity(subsets_idx.len());
        for idx in subsets_idx {
            let len = idx.len();
            let theta_sub: Vec<f32> = idx.iter().map(|&p| geom.angles.0[p]).collect();
            let theta_d = DevBuf::from_host_f32(&theta_sub)?;
            let sub_b = s.array.select(ndarray::Axis(1), &idx); // [nz, len, ncols], strided
            let sub_b_std = sub_b.as_standard_layout();
            let b_d =
                DevBuf::from_host_f32(sub_b_std.as_slice().ok_or_else(|| {
                    Error::InvalidParam("non-contiguous subset sinogram".into())
                })?)?;
            let sbytes = nz * len * ncols * std::mem::size_of::<f32>();
            let handle = pair.handle(len)?;
            let ones_s = DevBuf::from_host_f32(&vec![1.0f32; nz * len * ncols])?;
            let sens_d = DevBuf::zeroed(vbytes)?;
            unsafe { pair.adjoint(&handle, sens_d.ptr, ones_s.ptr, theta_d.ptr as *const f32)? };
            subs.push(DevSubset {
                theta_d,
                b_d,
                sens_d,
                ax_d: DevBuf::zeroed(sbytes)?,
                handle,
                len,
            });
        }
        Ok(subs)
    }

    /// Device-resident MLEM / OSEM. Uploads each ordered subset's θ / `bₛ` once and
    /// precomputes `Aₛᵀ(1)` on-device, then runs every subset update
    /// `x ← x ∘ Aₛᵀ(bₛ ⊘ Aₛ x) ⊘ Aₛᵀ(1)` on the GPU, downloading `x` once. MLEM is
    /// the single-subset case (all angles, identity order) — the caller passes the
    /// subset partition ([`crate::recon::ordered_subsets`], shared with the host
    /// solver so the two agree). Reuses the same `A`/`Aᵀ` kernels as the generic
    /// path ⇒ matches the host EM output to the atomic-add floor.
    #[cfg(feature = "cuda")]
    fn em_device(
        sino: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        num_iter: usize,
        subsets_idx: Vec<Vec<usize>>,
        init: Option<&[f32]>,
    ) -> Result<Volume<f32>> {
        let (rh, n) = (pair.rh, pair.n);
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, ncols) = (s.n_rows(), s.n_cols());
        let nvol = rh * n * n;
        let vbytes = nvol * std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();

        let subs = build_dev_subsets(&s, geom, pair, subsets_idx)?;
        let vol_d = seed_buf(init, crate::recon::EM_INIT, nvol, 1.0)?; // positive init (or warm-start)
        let corr_d = DevBuf::zeroed(vbytes)?;
        unsafe {
            for _ in 0..num_iter.max(1) {
                for sub in &subs {
                    let tp = sub.theta_d.ptr as *const f32;
                    let nsub = nz * sub.len * ncols;
                    pair.forward(sub.ax_d.ptr, vol_d.ptr, tp, sub.len)?; // Aₛ x
                    ck(
                        ffi::tomoxide_iter_em_ratio(sub.ax_d.ptr, sub.b_d.ptr, nsub, null),
                        "iter_em_ratio",
                    )?; // bₛ ⊘ Aₛ x
                    pair.adjoint(&sub.handle, corr_d.ptr, sub.ax_d.ptr, tp)?; // Aₛᵀ(…)
                    ck(
                        ffi::tomoxide_iter_em_update(
                            vol_d.ptr,
                            corr_d.ptr,
                            sub.sens_d.ptr,
                            nvol,
                            null,
                        ),
                        "iter_em_update",
                    )?;
                    // x ∘ corr ⊘ sens
                }
            }
        }

        let rc = unsafe { ffi::tomoxide_cuda_sync() };
        if rc != 0 {
            return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
        }
        pair.download(&vol_d) // subset handles freed when `subs` drops after this
    }

    /// Device-resident OSPML / PML (quadratic or hybrid prior). OSEM's subset EM
    /// correction `Aₛᵀ(bₛ ⊘ Aₛ x)` on-device, followed by the De Pierro penalized
    /// pixel update (`iter_pml_update`, an 8-neighbour quadratic solved per pixel
    /// against the pre-update snapshot `old`). PML is the single-subset case; the
    /// hybrid prior passes `delta = Some(edge threshold)`, the quadratic `None`.
    /// `reg` is `reg_par[0]` (0 ⇒ reduces to OSEM). Mirrors the host `ospml`.
    #[cfg(feature = "cuda")]
    fn ospml_device(
        sino: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        num_iter: usize,
        // Penalty config: strength `reg_par[0]` and the hybrid edge threshold
        // (`Some` ⇒ hybrid prior, `None` ⇒ quadratic).
        prior: (f32, Option<f32>),
        subsets_idx: Vec<Vec<usize>>,
        init: Option<&[f32]>,
    ) -> Result<Volume<f32>> {
        let (rh, n) = (pair.rh, pair.n);
        let (reg, delta) = prior;
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, ncols) = (s.n_rows(), s.n_cols());
        let nvol = rh * n * n;
        let vbytes = nvol * std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let (has_delta, delta_v) = match delta {
            Some(d) => (1i32, d),
            None => (0i32, 0.0f32),
        };

        let subs = build_dev_subsets(&s, geom, pair, subsets_idx)?;
        let vol_d = seed_buf(init, crate::recon::EM_INIT, nvol, 1.0)?; // positive init (or warm-start)
        let old_d = DevBuf::zeroed(vbytes)?; // pre-update snapshot for the stencil
        let corr_d = DevBuf::zeroed(vbytes)?;
        unsafe {
            for _ in 0..num_iter.max(1) {
                for sub in &subs {
                    let tp = sub.theta_d.ptr as *const f32;
                    let nsub = nz * sub.len * ncols;
                    pair.forward(sub.ax_d.ptr, vol_d.ptr, tp, sub.len)?; // Aₛ x
                    ck(
                        ffi::tomoxide_iter_em_ratio(sub.ax_d.ptr, sub.b_d.ptr, nsub, null),
                        "iter_em_ratio",
                    )?; // bₛ ⊘ Aₛ x
                    pair.adjoint(&sub.handle, corr_d.ptr, sub.ax_d.ptr, tp)?; // Aₛᵀ(…)
                    ck(
                        ffi::tomoxide_cuda_memcpy_d2d_async(old_d.ptr, vol_d.ptr, vbytes, null),
                        "memcpy_d2d_async",
                    )?; // snapshot
                    ck(
                        ffi::tomoxide_iter_pml_update(
                            vol_d.ptr,
                            old_d.ptr,
                            corr_d.ptr,
                            sub.sens_d.ptr,
                            reg,
                            delta_v,
                            has_delta,
                            n,
                            rh,
                            null,
                        ),
                        "iter_pml_update",
                    )?;
                }
            }
        }

        let rc = unsafe { ffi::tomoxide_cuda_sync() };
        if rc != 0 {
            return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
        }
        pair.download(&vol_d)
    }

    /// Device-resident least-squares gradient descent (`grad`) and its Tikhonov
    /// variant (`tikh`). The iterate lives on the GPU in the r-scaled domain
    /// (init 0); each iteration computes `grad = 2r·Rᵀ(r·R x − b)` (+ the
    /// Tikhonov term `2·reg1·(x − prior)` when `tikh` is `Some`), a per-slice step
    /// `λ` (fixed if `reg_par[0] ≥ 0`, else Barzilai–Borwein via on-device
    /// reductions), and `x ← x − λ g`, then unscales by `r`. `recon0`/`grad0`
    /// (previous iterate/gradient, needed for BB) are kept device-resident and
    /// refreshed with D2D copies. Mirrors the host `gradient_descent` op-for-op.
    #[cfg(feature = "cuda")]
    fn grad_device(
        sino: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        num_iter: usize,
        reg_par: &[f32],
        tikh: Option<(f32, Vec<f32>)>,
        init: Option<&[f32]>,
    ) -> Result<Volume<f32>> {
        let n = pair.n;
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, nproj, ncols) = (s.n_rows(), s.n_angles(), s.n_cols());
        let sino_std = s.array.as_standard_layout();
        let sino_slice = sino_std
            .as_slice()
            .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;
        let theta = &geom.angles.0;

        let (nvol, nsino) = (nz * n * n, nz * nproj * ncols);
        let (vbytes, sbytes) = (
            nvol * std::mem::size_of::<f32>(),
            nsino * std::mem::size_of::<f32>(),
        );
        let zbytes = nz * std::mem::size_of::<f32>();
        let slice_len = n * n;
        let null = std::ptr::null_mut::<c_void>();

        let r = 1.0 / ((ncols * nproj) as f32 / 2.0).sqrt();
        let coef = 2.0 * r; // grad = 2r·Rᵀ(r·R x − b), {R, Rᵀ} the unweighted pair
        let fixed_step = reg_par.first().copied().unwrap_or(1.0);
        let two_reg1 = tikh.as_ref().map(|(r1, _)| 2.0 * r1).unwrap_or(0.0);

        let theta_d = DevBuf::from_host_f32(theta)?;
        let tp = theta_d.ptr as *const f32;
        let b_d = DevBuf::from_host_f32(sino_slice)?;
        let vol_d = seed_buf(init, 0.0, nvol, 1.0 / r)?; // x, r-scaled (init 0 or warm-start/r)
        let recon0_d = DevBuf::zeroed(vbytes)?; // previous x (BB)
        let grad0_d = DevBuf::zeroed(vbytes)?; // previous grad (BB)
        let grad_d = DevBuf::zeroed(vbytes)?;
        let ax_d = DevBuf::zeroed(sbytes)?;
        let bpv_d = DevBuf::zeroed(vbytes)?;
        let lambda_d = DevBuf::zeroed(zbytes)?;
        let num_d = DevBuf::zeroed(zbytes)?;
        let den_d = DevBuf::zeroed(zbytes)?;
        let prior_d = match &tikh {
            Some((_, p)) => Some(DevBuf::from_host_f32(p)?),
            None => None,
        };

        let handle = pair.handle(nproj)?;

        unsafe {
            for it in 0..num_iter.max(1) {
                pair.forward(ax_d.ptr, vol_d.ptr, tp, nproj)?; // ax = R x
                ck(
                    ffi::tomoxide_iter_grad_prox(ax_d.ptr, b_d.ptr, r, nsino, null),
                    "iter_grad_prox",
                )?; // r·R x − b
                pair.adjoint(&handle, bpv_d.ptr, ax_d.ptr, tp)?; // Rᵀ(…)
                ck(
                    ffi::tomoxide_iter_grad_assemble(grad_d.ptr, bpv_d.ptr, coef, nvol, null),
                    "iter_grad_assemble",
                )?; // 2r·Rᵀ
                if let Some(pd) = &prior_d {
                    ck(
                        ffi::tomoxide_iter_grad_tikh(
                            grad_d.ptr, vol_d.ptr, pd.ptr, two_reg1, nvol, null,
                        ),
                        "iter_grad_tikh",
                    )?;
                }
                // Step size from the previous iterate/gradient, then save them.
                ck(
                    ffi::tomoxide_iter_bb_reduce(
                        num_d.ptr,
                        den_d.ptr,
                        vol_d.ptr,
                        recon0_d.ptr,
                        grad_d.ptr,
                        grad0_d.ptr,
                        slice_len,
                        nz,
                        null,
                    ),
                    "iter_bb_reduce",
                )?;
                ck(
                    ffi::tomoxide_iter_bb_lambda(
                        lambda_d.ptr,
                        num_d.ptr,
                        den_d.ptr,
                        fixed_step,
                        i32::from(it == 0),
                        nz,
                        null,
                    ),
                    "iter_bb_lambda",
                )?;
                ck(
                    ffi::tomoxide_cuda_memcpy_d2d_async(recon0_d.ptr, vol_d.ptr, vbytes, null),
                    "memcpy_d2d_async",
                )?;
                ck(
                    ffi::tomoxide_cuda_memcpy_d2d_async(grad0_d.ptr, grad_d.ptr, vbytes, null),
                    "memcpy_d2d_async",
                )?;
                ck(
                    ffi::tomoxide_iter_axpy_neg_slice(
                        vol_d.ptr,
                        grad_d.ptr,
                        lambda_d.ptr,
                        slice_len,
                        nvol,
                        null,
                    ),
                    "iter_axpy_neg_slice",
                )?; // x ← x − λ g
            }
            ck(
                ffi::tomoxide_iter_scale_inplace(vol_d.ptr, r, nvol, null),
                "iter_scale_inplace",
            )?; // back to physical domain
        }

        let rc = unsafe { ffi::tomoxide_cuda_sync() };
        drop(handle);
        if rc != 0 {
            return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
        }
        pair.download(&vol_d)
    }

    /// Device-resident Conjugate-Gradient Least Squares (`cgls`). The iterate
    /// `x`, the sinogram residual `r`, the search direction `p`, the gradient
    /// `z = Aᵀr`, and the scratch `w = Ap` all stay on the GPU across every
    /// iteration — one upload (b, θ, optional seed), one download (x). Mirrors
    /// the host [`crate::recon::cgls`] op-for-op with per-slice scalars
    /// (`gamma`/`wdot`/`alpha`/`beta` are device `[nz]`): each z-slice is an
    /// independent 2-D problem, so no dot product couples slices.
    ///
    /// The `x += alpha·p` and `r −= alpha·w` updates reuse the per-slice
    /// `iter_axpy_neg_slice` kernel (x with `−alpha`, r with `+alpha`); CGLS is
    /// self-scaling, so no r-domain rescaling is applied (unlike grad/tv).
    #[cfg(feature = "cuda")]
    fn cgls_device(
        sino: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        num_iter: usize,
        init: Option<&[f32]>,
    ) -> Result<Volume<f32>> {
        let n = pair.n;
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, nproj, ncols) = (s.n_rows(), s.n_angles(), s.n_cols());
        let sino_std = s.array.as_standard_layout();
        let sino_slice = sino_std
            .as_slice()
            .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;
        let theta = &geom.angles.0;

        let (nvol, nsino) = (nz * n * n, nz * nproj * ncols);
        let sz = std::mem::size_of::<f32>();
        let (vbytes, sbytes, zbytes) = (nvol * sz, nsino * sz, nz * sz);
        let vslice = n * n; // volume slice length
        let sslice = nproj * ncols; // sinogram slice length
        let null = std::ptr::null_mut::<c_void>();

        let theta_d = DevBuf::from_host_f32(theta)?;
        let tp = theta_d.ptr as *const f32;
        let b_d = DevBuf::from_host_f32(sino_slice)?;
        let ones_s = DevBuf::from_host_f32(&vec![1.0f32; nsino])?; // r = (b − A x0)·1

        let vol_d = seed_buf(init, 0.0, nvol, 1.0)?; // x = x0 (0 or warm-start)
        let r_d = DevBuf::zeroed(sbytes)?; // residual b − A x (sinogram)
        let w_d = DevBuf::zeroed(sbytes)?; // A p (sinogram)
        let z_d = DevBuf::zeroed(vbytes)?; // Aᵀ r (volume)
        let p_d = DevBuf::zeroed(vbytes)?; // search direction (volume)
        let gamma_d = DevBuf::zeroed(zbytes)?; // ⟨z,z⟩, advanced each iter
        let gnew_d = DevBuf::zeroed(zbytes)?; // new ⟨z,z⟩
        let wdot_d = DevBuf::zeroed(zbytes)?; // ⟨w,w⟩
        let alpha_d = DevBuf::zeroed(zbytes)?;
        let neg_alpha_d = DevBuf::zeroed(zbytes)?;
        let beta_d = DevBuf::zeroed(zbytes)?;

        let handle = pair.handle(nproj)?;

        unsafe {
            // Init: r = b − A x0 ; z = Aᵀ r ; p = z ; gamma = ⟨z,z⟩ per slice.
            pair.forward(r_d.ptr, vol_d.ptr, tp, nproj)?; // r = A x0
            ck(
                ffi::tomoxide_iter_residual(r_d.ptr, b_d.ptr, ones_s.ptr, nsino, null),
                "iter_residual",
            )?; // r = b − A x0
            pair.adjoint(&handle, z_d.ptr, r_d.ptr, tp)?; // z = Aᵀ r
            ck(
                ffi::tomoxide_cuda_memcpy_d2d_async(p_d.ptr, z_d.ptr, vbytes, null),
                "memcpy_d2d_async",
            )?; // p = z
            ck(
                ffi::tomoxide_iter_slice_dot(gamma_d.ptr, z_d.ptr, z_d.ptr, vslice, nz, null),
                "iter_slice_dot",
            )?;

            for _ in 0..num_iter.max(1) {
                pair.forward(w_d.ptr, p_d.ptr, tp, nproj)?; // w = A p
                ck(
                    ffi::tomoxide_iter_slice_dot(wdot_d.ptr, w_d.ptr, w_d.ptr, sslice, nz, null),
                    "iter_slice_dot",
                )?;
                ck(
                    ffi::tomoxide_iter_cgls_alpha(
                        alpha_d.ptr,
                        neg_alpha_d.ptr,
                        gamma_d.ptr,
                        wdot_d.ptr,
                        nz,
                        null,
                    ),
                    "iter_cgls_alpha",
                )?;
                // x += alpha·p  (x −= (−alpha)·p) ;  r −= alpha·w.
                ck(
                    ffi::tomoxide_iter_axpy_neg_slice(
                        vol_d.ptr,
                        p_d.ptr,
                        neg_alpha_d.ptr,
                        vslice,
                        nvol,
                        null,
                    ),
                    "iter_axpy_neg_slice",
                )?;
                ck(
                    ffi::tomoxide_iter_axpy_neg_slice(
                        r_d.ptr,
                        w_d.ptr,
                        alpha_d.ptr,
                        sslice,
                        nsino,
                        null,
                    ),
                    "iter_axpy_neg_slice",
                )?;
                pair.adjoint(&handle, z_d.ptr, r_d.ptr, tp)?; // z = Aᵀ r
                ck(
                    ffi::tomoxide_iter_slice_dot(gnew_d.ptr, z_d.ptr, z_d.ptr, vslice, nz, null),
                    "iter_slice_dot",
                )?;
                ck(
                    ffi::tomoxide_iter_cgls_beta(beta_d.ptr, gamma_d.ptr, gnew_d.ptr, nz, null),
                    "iter_cgls_beta",
                )?;
                ck(
                    ffi::tomoxide_iter_xpby_slice(p_d.ptr, z_d.ptr, beta_d.ptr, vslice, nvol, null),
                    "iter_xpby_slice",
                )?;
                // p = z + beta·p
            }
        }

        let rc = unsafe { ffi::tomoxide_cuda_sync() };
        drop(handle);
        if rc != 0 {
            return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
        }
        pair.download(&vol_d)
    }

    /// Device-resident total variation (`tv`, Chambolle–Pock primal–dual). The
    /// r-scaled iterate (`x`, extrapolated primal `xbar`), the TV dual fields
    /// (`p0x`/`p0y`), and the data dual (`pd`) all stay on the GPU across
    /// iterations. Each iteration: forward `R xbar`, the data dual proximal, the
    /// back-projection `Rᵀ(pd)`, the TV dual ascent + λ-ball projection, and the
    /// primal step with over-relaxation — then unscale by r. Mirrors the host
    /// `tv` op-for-op (same fixed step `C = 0.35`).
    #[cfg(feature = "cuda")]
    fn tv_device(
        sino: &Tomo<f32>,
        geom: &Geometry,
        pair: &DevPair,
        num_iter: usize,
        lambda: f32,
        init: Option<&[f32]>,
    ) -> Result<Volume<f32>> {
        let (rh, n) = (pair.rh, pair.n);
        const C: f32 = 0.35; // tomopy's fixed primal–dual step
        let s = sino.as_layout(Layout::Sinogram);
        let (nz, nproj, ncols) = (s.n_rows(), s.n_angles(), s.n_cols());
        let sino_std = s.array.as_standard_layout();
        let sino_slice = sino_std
            .as_slice()
            .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;
        let theta = &geom.angles.0;

        let (nvol, nsino) = (rh * n * n, nz * nproj * ncols);
        let (vbytes, sbytes) = (
            nvol * std::mem::size_of::<f32>(),
            nsino * std::mem::size_of::<f32>(),
        );
        let null = std::ptr::null_mut::<c_void>();
        let r = 1.0 / ((ncols * nproj) as f32 / 2.0).sqrt();

        let theta_d = DevBuf::from_host_f32(theta)?;
        let tp = theta_d.ptr as *const f32;
        let b_d = DevBuf::from_host_f32(sino_slice)?;
        // Both the extrapolated and the primal iterate start from the seed / r
        // (r-scaled domain); a `None` init is the plain zero start.
        let xbar_d = seed_buf(init, 0.0, nvol, 1.0 / r)?; // extrapolated primal (recon)
        let x_d = seed_buf(init, 0.0, nvol, 1.0 / r)?; // primal iterate
        let p0x_d = DevBuf::zeroed(vbytes)?; // TV dual, x-gradient
        let p0y_d = DevBuf::zeroed(vbytes)?; // TV dual, y-gradient
        let pd_d = DevBuf::zeroed(sbytes)?; // data dual (persists across iters)
        let ax_d = DevBuf::zeroed(sbytes)?;
        let bpv_d = DevBuf::zeroed(vbytes)?;

        let handle = pair.handle(nproj)?;

        unsafe {
            for _ in 0..num_iter.max(1) {
                pair.forward(ax_d.ptr, xbar_d.ptr, tp, nproj)?; // R x̄
                ck(
                    ffi::tomoxide_iter_tv_datadual(pd_d.ptr, ax_d.ptr, b_d.ptr, C, r, nsino, null),
                    "iter_tv_datadual",
                )?;
                pair.adjoint(&handle, bpv_d.ptr, pd_d.ptr, tp)?; // Rᵀ(pd)
                ck(
                    ffi::tomoxide_iter_tv_dual(
                        p0x_d.ptr, p0y_d.ptr, xbar_d.ptr, C, lambda, n, rh, null,
                    ),
                    "iter_tv_dual",
                )?;
                ck(
                    ffi::tomoxide_iter_tv_primal(
                        x_d.ptr, xbar_d.ptr, bpv_d.ptr, p0x_d.ptr, p0y_d.ptr, C, r, n, rh, null,
                    ),
                    "iter_tv_primal",
                )?;
            }
            ck(
                ffi::tomoxide_iter_scale_inplace(xbar_d.ptr, r, nvol, null),
                "iter_scale_inplace",
            )?; // back to physical domain
        }

        let rc = unsafe { ffi::tomoxide_cuda_sync() };
        drop(handle);
        if rc != 0 {
            return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
        }
        pair.download(&xbar_d)
    }

    impl IterativeReconstruct for CudaBackend {
        /// Device-resident iterative reconstruction — the volume/sinogram stay on
        /// the GPU across all iterations (no per-iteration host↔device transfer).
        /// Implemented for SIRT (`sirt_device`), MLEM/OSEM (`em_device`),
        /// OSPML/PML (`ospml_device`), GRAD/TIKH (`grad_device`), and TV
        /// (`tv_device`); every other algorithm returns `Ok(None)` → generic
        /// host fallback (ART/BART are dispatched earlier, by ray projector).
        /// Serves parallel beam and laminography (`pair_geom` threads the tilt
        /// into the projector pair; the volume is
        /// [`crate::params::ReconParams::volume_height`] slices tall); falls back for
        /// the tilt-invalid per-slice solvers (CGLS/GRAD/TIKH on laminography) or
        /// a non-square grid (the kernels assume detector width = grid `n`).
        /// Reuses the same `A`/`Aᵀ` kernels as
        /// the generic solvers, so results match the host to the atomic-add floor
        /// (since the orientation/scale unification the CUDA projectors share the
        /// CPU handedness — no volume-space y-flip; the projector pair is the
        /// unweighted `{Wᵀ, W}`, so every solver converges to the physical μ).
        fn solve(
            &self,
            sino: &Tomo<f32>,
            geom: &Geometry,
            algorithm: crate::params::Algorithm,
            params: &crate::params::ReconParams,
        ) -> Result<Option<Volume<f32>>> {
            use crate::params::Algorithm;
            // The device-resident path serves both parallel beam and
            // laminography (the tilt is threaded into `DevPair` via `pair_geom`,
            // and the volume is `rh` slices tall). For a tilted axis the
            // per-slice-step solvers (CGLS/GRAD/TIKH) are invalid — their scalar
            // step assumes parallel-beam slice-separability — so return `None`
            // and let the generic host path raise the explicit rejection.
            match geom.beam {
                Beam::Parallel => {}
                Beam::Laminography { .. } => {
                    if matches!(
                        algorithm,
                        Algorithm::Cgls | Algorithm::Grad | Algorithm::Tikh
                    ) {
                        return Ok(None);
                    }
                }
                // Cone beam has no device-resident projector here — defer to the
                // generic host path (preserves the prior non-parallel fallback).
                Beam::Cone { .. } => return Ok(None),
            }
            let s = sino.as_layout(Layout::Sinogram);
            let (nz, nproj, ncols) = (s.n_rows(), s.n_angles(), s.n_cols());
            let n = params.num_gridx.unwrap_or(ncols);
            if n != ncols || geom.angles.0.len() != nproj {
                return Ok(None); // square-grid + matching θ only
            }
            let it = params.num_iter;
            let rh = params.volume_height(nz, geom.beam);
            // Warm-start seed (physical domain, `[rh, n, n]`), uploaded once by
            // each device solver; the r-scaled solvers rescale it themselves.
            let init_host: Option<Vec<f32>> = match &params.init {
                Some(v) => {
                    if v.dims() != (rh, n, n) {
                        return Err(Error::ShapeMismatch {
                            expected: format!("init volume [{rh}, {n}, {n}]"),
                            found: format!("{:?}", v.dims()),
                        });
                    }
                    let std = v.array.as_standard_layout();
                    Some(
                        std.as_slice()
                            .ok_or_else(|| Error::InvalidParam("non-contiguous init".into()))?
                            .to_vec(),
                    )
                }
                None => None,
            };
            // Multi-GPU angle-split for laminography SIRT: the full-angle working
            // set (measured sinogram + ray weights + forward scratch = 3 full
            // `nz·nproj·ncols` copies) overflows a single 32 GB GPU for large
            // tilted volumes. Shard the angles across the selected GPUs, keeping
            // the whole volume resident on each and all-reducing the correction
            // volume per iteration. A single selected GPU (or a small problem that
            // fits) falls through to `sirt_device` below.
            if matches!(geom.beam, Beam::Laminography { .. })
                && algorithm == Algorithm::Sirt
                && nz > 1
            {
                let devices = selected_devices();
                if devices.len() > 1 {
                    return sirt_multigpu_lamino(
                        sino,
                        geom,
                        n,
                        rh,
                        it,
                        init_host.as_deref(),
                        &devices,
                    )
                    .map(Some);
                }
            }
            let init = init_host.as_deref();
            // The solvers below run on the calling thread's device.
            use_selected_device()?;
            // One projector pair at the volume height for every solver; the
            // per-slice CGLS/GRAD/TIKH only get here for parallel beam (rh == nz).
            let pair = &DevPair::new(pair_geom(geom)?, nz, rh, n)?;
            match algorithm {
                Algorithm::Sirt => sirt_device(sino, geom, pair, it, init).map(Some),
                Algorithm::Mlem => {
                    em_device(sino, geom, pair, it, vec![(0..nproj).collect()], init).map(Some)
                }
                Algorithm::Osem => {
                    let subsets = crate::recon::ordered_subsets(nproj, params);
                    em_device(sino, geom, pair, it, subsets, init).map(Some)
                }
                // pml_* are ospml_* with a single block; the hybrid prior uses
                // reg_par[1] as the edge threshold (absent ⇒ quadratic prior).
                Algorithm::OspmlQuad
                | Algorithm::PmlQuad
                | Algorithm::OspmlHybrid
                | Algorithm::PmlHybrid => {
                    let reg = params.reg_par.first().copied().unwrap_or(0.0);
                    let (block_count, delta) = match algorithm {
                        Algorithm::OspmlQuad => (params.num_block, None),
                        Algorithm::PmlQuad => (1, None),
                        Algorithm::OspmlHybrid => {
                            (params.num_block, params.reg_par.get(1).copied())
                        }
                        _ => (1, params.reg_par.get(1).copied()), // PmlHybrid
                    };
                    let block_params = crate::params::ReconParams {
                        num_block: block_count,
                        ..params.clone()
                    };
                    let subsets = crate::recon::ordered_subsets(nproj, &block_params);
                    ospml_device(sino, geom, pair, it, (reg, delta), subsets, init).map(Some)
                }
                Algorithm::Grad => {
                    grad_device(sino, geom, pair, it, &params.reg_par, None, init).map(Some)
                }
                Algorithm::Tikh => {
                    // Tikhonov prior: reg_data ([nz,n,n] flat) or zeros. Wrong-sized
                    // reg_data ⇒ fall back so the host raises the shape error.
                    let reg1 = params.reg_par.get(1).copied().unwrap_or(0.0);
                    let prior = if params.reg_data.is_empty() {
                        vec![0.0f32; nz * n * n]
                    } else if params.reg_data.len() == nz * n * n {
                        params.reg_data.clone()
                    } else {
                        return Ok(None);
                    };
                    grad_device(
                        sino,
                        geom,
                        pair,
                        it,
                        &params.reg_par,
                        Some((reg1, prior)),
                        init,
                    )
                    .map(Some)
                }
                Algorithm::Tv => {
                    let lambda = params.reg_par.first().copied().unwrap_or(1.0);
                    tv_device(sino, geom, pair, it, lambda, init).map(Some)
                }
                Algorithm::Cgls => cgls_device(sino, geom, pair, it, init).map(Some),
                _ => Ok(None),
            }
        }
    }

    /// Complex FBP weight `w[z, k] = ramp[k]·exp(-2πi·k·δ_z/pad)/pad`, for
    /// `k in 0..ne/2+1`, `δ_z = ncols/2 − center(z)` (half spectrum ⇒ `f_k = k ≥
    /// 0`), interleaved re/im — folds the ramp, signed-frequency centre-shift
    /// phase, and the `1/pad` cuFFT-inverse normalization.
    ///
    /// The filter gain is `1/pad` (CPU/tomopy convention). It was tomocupy's
    /// `½/pad`: that extra `½` halved the CUDA analytic amplitude to match tomocupy
    /// (tomoxide's CUDA output measured exactly 2.000× tomopy, hidden by the scale-
    /// invariant Pearson parity), but the cross-backend convention unification
    /// (Phase 2) targets CPU/tomopy — whose filter carries no such ½ — so it was
    /// dropped. The gain lives only here, so this single site sets the filter scale
    /// for every CUDA analytic method (fbp/linerec/fourierrec f32 + f16, one-shot +
    /// streaming). fbp/linerec additionally need the `π/nproj` dθ weight the
    /// analytic call sites pass to `cfunc_linerec` (was tomocupy's baked-in
    /// `4/nproj`) to reach CPU scale; fourierrec
    /// additionally normalizes its unnormalized cuFFT inverse by `(2n)²`. The
    /// laminography path also reads this filter but is a *different algorithm* from
    /// CPU USFFT lamino and is excluded from the unification (its cuda/cpu scale +
    /// sign difference is documented, not unified).
    fn build_filter_w(
        filter: &[f32],
        geom: &Geometry,
        nz: usize,
        ncols: usize,
        pad: usize,
    ) -> Vec<f32> {
        let nfreq = pad / 2 + 1;
        let half = ncols as f32 / 2.0;
        // Filter gain `1/pad` (was tomocupy's `0.5/pad`). The extra ½ halved the
        // CUDA analytic amplitude to match tomocupy; the cross-backend convention
        // unification (Phase 2) targets CPU/tomopy instead, whose filter carries no
        // such ½ — so drop it. This alone brings lprec to cpu scale (k ½→1); fbp/
        // linerec additionally need the π/nproj dθ weight passed at the analytic
        // back-projection call sites (was tomocupy's baked-in 4/nproj).
        let inv_pad = 1.0f32 / pad as f32;
        let mut w = vec![0.0f32; nz * nfreq * 2];
        for z in 0..nz {
            let delta = half - geom.center.at(z);
            for (k, &fk) in filter[..nfreq].iter().enumerate() {
                let ang = -std::f32::consts::TAU * k as f32 * delta / pad as f32;
                let idx = z * nfreq + k;
                w[2 * idx] = fk * ang.cos() * inv_pad;
                w[2 * idx + 1] = fk * ang.sin() * inv_pad;
            }
        }
        w
    }

    fn ck(rc: i32, what: &str) -> Result<()> {
        if rc != 0 {
            return Err(Error::Backend(format!("cuda {what} failed ({rc})")));
        }
        Ok(())
    }

    /// Make the first selected device the calling thread's. The single-device
    /// entry points call it first: a thread that never set one is on CUDA's
    /// device 0, whatever `TOMOXIDE_CUDA_DEVICES` names.
    pub(super) fn use_selected_device() -> Result<()> {
        ck(
            unsafe { ffi::tomoxide_cuda_set_device(*selected_devices().first().unwrap_or(&0)) },
            "set_device",
        )
    }

    /// Pad → cuFFT filter → crop → `cfunc_linerec` back-projection for one
    /// z-chunk, entirely on the **current** device. Every device buffer is local
    /// to the calling thread, so this is safe to run on many devices at once (one
    /// thread per GPU, each having called `cudaSetDevice`). Writes the chunk's
    /// volume `[nz, n, n]` to `out`. `w` is the filter weight slice for *these*
    /// z rows.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fbp_chunk(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let sino_dev = DevBuf::from_host_f32(raw)?;
        let w_dev = DevBuf::from_host_f32(w)?;
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let gpad = DevBuf::zeroed(nz * nproj * pad * fsz)?;
        let wang = DevAngleWeights::upload(theta, Beam::Parallel)?;
        ck(
            unsafe {
                ffi::tomoxide_pad(
                    sino_dev.ptr,
                    gpad.ptr,
                    nz,
                    nproj,
                    ncols,
                    pad,
                    pad_side,
                    null,
                )
            },
            "pad",
        )?;
        let fh = Handle::new(
            unsafe { ffi::tomoxide_filter_new(nproj, nz, pad) },
            ffi::tomoxide_filter_free,
            "cfunc_filter",
        )?;
        ck(
            unsafe { ffi::tomoxide_filter_apply(fh.ptr, gpad.ptr, w_dev.ptr, wang.from(0), null) },
            "filter_apply",
        )?;
        drop(fh);
        let gf = DevBuf::zeroed(nz * nproj * ncols * fsz)?;
        ck(
            unsafe { ffi::tomoxide_crop(gpad.ptr, gf.ptr, nz, nproj, ncols, pad, pad_side, null) },
            "crop",
        )?;
        let f = DevBuf::zeroed(nz * n * n * fsz)?;
        let h = Handle::new(
            unsafe { ffi::tomoxide_linerec_new(nproj, nz, n, nproj, nz) },
            ffi::tomoxide_linerec_free,
            "cfunc_linerec",
        )?;
        unsafe {
            ck(
                ffi::tomoxide_linerec_backproject(
                    h.ptr,
                    f.ptr,
                    gf.ptr,
                    theta_dev.ptr as *const f32,
                    std::f32::consts::FRAC_PI_2,
                    (n / 2) as f32, // centred sinogram: axis = n/2
                    std::f32::consts::PI / nproj as f32, // FBP angular quadrature dθ
                    0,
                    nz as i32, // parallel beam: rh == nz
                    null,
                ),
                "linerec_backproject",
            )?;
        }
        drop(h);
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        f.to_host_f32(out)
    }

    /// Laminography back-projection (`cfunc_linerec` with a tilted rotation axis)
    /// for one output-z chunk, entirely on the **current** device. Mirrors
    /// [`analytic_fbp_chunk`]'s pad → cuFFT filter → crop, but the back-projection
    /// (a) feeds the scalar tilt `phi = π/2 + lamino_angle` instead of `π/2`,
    /// (b) reconstructs `rh` output slices (not the `nz` detector rows — every
    /// output voxel samples a detector row that depends on `(x,y,z)` once the axis
    /// is tilted, so a parallel-beam per-slice mapping no longer holds), and
    /// (c) passes the chunk's global z-start `sz` so the kernel's volume z
    /// `tz + sz` — centred on `rh/2`, the full recon height's midpoint, matching
    /// the Fourier (USFFT) laminography convention — lands on the right detector
    /// plane (row centre `nz/2`). `rh` is therefore the FULL reconstruction
    /// height: this function reconstructs all of it in one launch (`sz` = 0 from
    /// its only caller); partial-height streaming goes through
    /// [`lamino_backproject_shard`], which takes the shard extent and the full
    /// height separately. The full projection stack (`nz` rows) is filtered once
    /// and back-projected into every output slice. Writes the chunk volume `[rh, n, n]` to `out` in the CPU/tomopy
    /// handedness — no y-flip — at the `π/nproj` dθ gain the caller passes, the same
    /// orientation and quadrature weight as every other analytic path here
    /// (`backprojection_ker` lost tomocupy's `(n−1−ty)` write and baked-in `4/nproj`
    /// in the Phase 1/2 unification). What laminography *is* excluded from is the
    /// cross-backend **scale** unification: this kernel and the CPU `recon::lamino`
    /// USFFT algorithm are different reconstructions with different filter
    /// frameworks, so their amplitudes are not comparable (see
    /// `docs/ARCHITECTURE.md` §4.1). Each lamino path is validated against its own
    /// reference (CUDA vs tomocupy, CPU vs wgpu).
    #[allow(clippy::too_many_arguments)]
    fn analytic_lamino_chunk(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        phi: f32,
        rh: usize,
        sz: i32,
        out: &mut [f32],
    ) -> Result<()> {
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let sino_dev = DevBuf::from_host_f32(raw)?;
        let w_dev = DevBuf::from_host_f32(w)?;
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let gpad = DevBuf::zeroed(nz * nproj * pad * fsz)?;
        let wang = DevAngleWeights::upload(theta, Beam::Laminography { phi })?;
        ck(
            unsafe {
                ffi::tomoxide_pad(
                    sino_dev.ptr,
                    gpad.ptr,
                    nz,
                    nproj,
                    ncols,
                    pad,
                    pad_side,
                    null,
                )
            },
            "pad",
        )?;
        let fh = Handle::new(
            unsafe { ffi::tomoxide_filter_new(nproj, nz, pad) },
            ffi::tomoxide_filter_free,
            "cfunc_filter",
        )?;
        ck(
            unsafe { ffi::tomoxide_filter_apply(fh.ptr, gpad.ptr, w_dev.ptr, wang.from(0), null) },
            "filter_apply",
        )?;
        drop(fh);
        let gf = DevBuf::zeroed(nz * nproj * ncols * fsz)?;
        ck(
            unsafe { ffi::tomoxide_crop(gpad.ptr, gf.ptr, nz, nproj, ncols, pad, pad_side, null) },
            "crop",
        )?;
        // Output is `rh` slices, not `nz`; ncz = rh, ncproj = nproj (whole stack).
        let f = DevBuf::zeroed(rh * n * n * fsz)?;
        let h = Handle::new(
            unsafe { ffi::tomoxide_linerec_new(nproj, nz, n, nproj, rh) },
            ffi::tomoxide_linerec_free,
            "cfunc_linerec",
        )?;
        unsafe {
            ck(
                ffi::tomoxide_linerec_backproject(
                    h.ptr,
                    f.ptr,
                    gf.ptr,
                    theta_dev.ptr as *const f32,
                    phi,
                    (n / 2) as f32, // centred sinogram: axis = n/2
                    std::f32::consts::PI / nproj as f32, // analytic angular quadrature dθ
                    sz,
                    rh as i32, // volume z centred on the full recon height
                    null,
                ),
                "linerec_backproject",
            )?;
        }
        drop(h);
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        f.to_host_f32(out)
    }

    /// One slice `sz` back-projected at every tilt in `phi`, in a single launch.
    ///
    /// Same pad → cuFFT filter → crop as [`analytic_lamino_chunk`] — so the
    /// candidate images are the reconstruction, not an approximation of it — but
    /// the back-projection uses `cfunc_linerec`'s `backprojection_try_lamino`,
    /// whose `phi` is indexed per output slot. The handle's `ncz` is therefore
    /// the tilt count and the result is `[ntilt, n, n]`: one image per tilt from
    /// one pass over the filtered stack, where sweeping tilts through
    /// [`analytic_lamino_chunk`] reconstructs a whole `rh`-slice volume per tilt
    /// and throws all but one slice away.
    /// Which axis a probe sweeps, and the per-candidate parameter that sweeps it.
    ///
    /// The two try kernels differ only here: one indexes a back-projection shift
    /// per output slot, the other a tilt. Everything around them — filtering,
    /// angle chunking, accumulation — is identical, so it lives once in
    /// [`try_probe_chunk`] rather than in two copies that can drift apart.
    /// Each variant also carries the reconstruction height(s) `rh` the probed
    /// slice `sz` is centred on (`sz` is a volume z, `tz + sz` centred on `rh/2`
    /// like every reconstruction — see `kernels_linerec.cuh`): one scalar for the
    /// centre sweep (the geometry, and thus the height, is fixed), one per slot
    /// for the tilt sweep (the height depends on the tilt).
    enum TrySweep<'a> {
        /// Centre candidates as back-projection shifts; `phi` fixed for all.
        Center { sh: &'a [f32], phi: f32, rh: i32 },
        /// Tilt candidates as per-slot `phi`; the centre rides in the filter.
        Tilt { phi: &'a [f32], rh: &'a [i32] },
    }

    impl TrySweep<'_> {
        /// Number of candidates = the handle's `ncz` = the output's slot count.
        fn len(&self) -> usize {
            match self {
                TrySweep::Center { sh, .. } => sh.len(),
                TrySweep::Tilt { phi, .. } => phi.len(),
            }
        }

        fn host(&self) -> &[f32] {
            match self {
                TrySweep::Center { sh, .. } => sh,
                TrySweep::Tilt { phi, .. } => phi,
            }
        }
    }

    /// One slice `sz`, reconstructed at every candidate at once: `[ncand, n, n]`.
    ///
    /// Filtering goes through [`lamino_filter_to_host`] — the same owner the
    /// streaming reconstruction uses — so the padded stack is never materialised
    /// whole on the device. That is not a nicety: at 1800×1024×1024 with a 4096
    /// pad it is a single 30 GB `cudaMalloc`, and the probe existed to be cheap.
    /// The try kernels accumulate (`f[...] += ...`) and take the loop bound and
    /// data stride (`ncproj`) separately from the quadrature scale (`π/nproj`),
    /// so summing angle chunks into one zeroed output is exact, not approximate:
    /// each chunk contributes its own angles at the global `dθ` weight.
    #[allow(clippy::too_many_arguments)]
    fn try_probe_chunk(
        raw: ArrayView3<'_, f32>,
        w: &[f32],
        theta: &[f32],
        beam: Beam,
        sweep: TrySweep<'_>,
        n: usize,
        pad: usize,
        pad_side: usize,
        sz: i32,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>> {
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let ncand = sweep.len();
        let (nz, nproj, ncols) = raw.dim();
        let free = device_free_bytes();
        let (host_gf, angle_chunks) = lamino_filter_to_host(
            raw,
            &DevAngleWeights::upload(theta, beam)?,
            w,
            pad,
            pad_side,
            free,
            cancel,
        )?;
        let ncproj_max = angle_chunks.iter().map(|&(_, l)| l).max().unwrap_or(0);

        let theta_dev = DevBuf::from_host_f32(theta)?;
        let cand_dev = DevBuf::from_host_f32(sweep.host())?;
        // Per-slot recon heights for the tilt sweep (the kernel reads rh[tz]);
        // the centre sweep's single height travels as a plain scalar argument.
        let rh_dev = match &sweep {
            TrySweep::Tilt { rh, .. } => Some(DevBuf::from_host_i32(rh)?),
            TrySweep::Center { .. } => None,
        };
        let gf_dev = DevBuf::new(nz * ncproj_max.max(1) * ncols * fsz)?;
        // ncz = ncand: the kernel's output index selects the CANDIDATE, not a z
        // row. Zeroed once; every angle chunk accumulates into it.
        let f_dev = DevBuf::zeroed(ncand * n * n * fsz)?;

        for (c, &(a0, alen)) in angle_chunks.iter().enumerate() {
            check_cancel(cancel)?;
            gf_dev.copy_from_host_f32(&host_gf[c])?;
            let theta_ptr = unsafe { (theta_dev.ptr as *const f32).add(a0) };
            // `nproj` global (fixes the π/nproj quadrature scale), `alen` local
            // (the kernel's angle loop bound and its `data` stride).
            let h = Handle::new(
                unsafe { ffi::tomoxide_linerec_new(nproj, nz, n, alen, ncand) },
                ffi::tomoxide_linerec_free,
                "cfunc_linerec",
            )?;
            match sweep {
                TrySweep::Center { phi, rh, .. } => unsafe {
                    ck(
                        ffi::tomoxide_linerec_backproject_try(
                            h.ptr,
                            f_dev.ptr,
                            gf_dev.ptr,
                            theta_ptr,
                            cand_dev.ptr as *const f32,
                            phi,
                            sz,
                            rh,
                            null,
                        ),
                        "linerec_backproject_try",
                    )?;
                },
                TrySweep::Tilt { .. } => unsafe {
                    ck(
                        ffi::tomoxide_linerec_backproject_try_lamino(
                            h.ptr,
                            f_dev.ptr,
                            gf_dev.ptr,
                            theta_ptr,
                            cand_dev.ptr as *const f32,
                            sz,
                            rh_dev
                                .as_ref()
                                .expect("Tilt sweep uploads its per-slot rh")
                                .ptr as *const i32,
                            null,
                        ),
                        "linerec_backproject_try_lamino",
                    )?;
                },
            }
            drop(h);
        }
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        let mut host = vec![0.0f32; ncand * n * n];
        f_dev.to_host_f32(&mut host)?;
        Ok(host)
    }

    /// See [`super::center_probe`].
    pub(super) fn center_probe(
        sino: &Tomo<f32>,
        geom: &Geometry,
        params: &crate::params::ReconParams,
        centers: &[f32],
        sz: i32,
        cancel: Option<&CancelToken>,
    ) -> Result<Array3<f32>> {
        use crate::backend::make_fbp_filter;

        if centers.is_empty() {
            return Err(Error::InvalidParam("center_probe needs ≥1 centre".into()));
        }
        let raw = sinogram_view(sino);
        let (nz, nproj, ncols) = raw.dim();
        let n = params.num_gridx.unwrap_or(ncols);
        if n != ncols {
            return Err(Error::InvalidParam(format!(
                "cuda center_probe needs a square grid = detector width {ncols}; got {n}"
            )));
        }
        let theta = &geom.angles.0;
        if theta.len() != nproj {
            return Err(Error::ShapeMismatch {
                expected: format!("{nproj} angles"),
                found: theta.len().to_string(),
            });
        }
        // The candidates are realised as shifts *away from the centre the filter
        // used*, so that nominal must be one number. `Center::PerRow` gives the
        // filter a different phase per detector row and leaves no single nominal
        // to sweep around — reject it rather than silently probe around row 0.
        let nominal = match &geom.center {
            Center::Scalar(c) => *c,
            Center::PerRow(v) => {
                let first = *v
                    .first()
                    .ok_or_else(|| Error::InvalidParam("empty PerRow centre".into()))?;
                if v.iter().any(|c| *c != first) {
                    return Err(Error::InvalidParam(
                        "center_probe needs one nominal centre to sweep around; \
                         geom.center is Center::PerRow with differing values"
                            .into(),
                    ));
                }
                first
            }
        };

        let filter = make_fbp_filter(params.filter_name, ncols)?;
        let pad = filter.len();
        let pad_side = pad / 2 - ncols / 2;
        let w = build_filter_w(&filter, geom, nz, ncols, pad);
        let phi = match geom.beam {
            Beam::Laminography { phi } => phi,
            _ => std::f32::consts::FRAC_PI_2,
        };
        // Recon height the probed slice `sz` is centred on — the same height the
        // full reconstruction at this geometry would use, so `sz` means the same
        // volume z the reconstruction's slice index means.
        let rh = params.volume_height(nz, geom.beam) as i32;
        // The filter put `nominal` at ncols/2, so the point `c` now sits at
        // ncols/2 + (c − nominal); the kernel samples at `n/2 − sh`, so reaching
        // it needs sh = nominal − c. (Same mapping as tomocupy's
        // `save_centers = centeri − shift_array`, re-derived against tomoxide's
        // own filter phase rather than inherited.)
        let sh: Vec<f32> = centers.iter().map(|c| nominal - c).collect();

        let devices = selected_devices();
        ck(
            unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
            "set_device",
        )?;
        let out = try_probe_chunk(
            raw,
            &w,
            theta,
            geom.beam,
            TrySweep::Center { sh: &sh, phi, rh },
            n,
            pad,
            pad_side,
            sz,
            cancel,
        )?;
        Array3::from_shape_vec((centers.len(), n, n), out)
            .map_err(|e| Error::InvalidParam(format!("cuda center-probe shape: {e}")))
    }

    /// See [`super::median3d`].
    pub(super) fn median3d(
        v: ndarray::ArrayView3<'_, f32>,
        mask: Option<ndarray::ArrayView3<'_, u8>>,
        size: usize,
    ) -> Result<Array3<f32>> {
        let (nz, ny, nx) = v.dim();
        if size.is_multiple_of(2) || size > 9 {
            return Err(Error::InvalidParam(format!(
                "median3d size {size}, not odd and at most 9"
            )));
        }
        if mask.is_some_and(|m| m.dim() != v.dim()) {
            return Err(Error::InvalidParam(
                "median3d mask and volume differ in shape".into(),
            ));
        }
        let count = nz * ny * nx;
        if count == 0 || count > i32::MAX as usize {
            return Err(Error::InvalidParam(format!(
                "median3d volume of {count} voxels"
            )));
        }
        let dev = *selected_devices().first().unwrap_or(&0);
        ck(unsafe { ffi::tomoxide_cuda_set_device(dev) }, "set_device")?;
        let v = v.as_standard_layout();
        let v_dev = DevBuf::from_host_f32(v.as_slice().expect("standard layout"))?;
        let m_dev = match mask {
            None => None,
            Some(m) => {
                let m = m.as_standard_layout();
                let buf = DevBuf::new(count)?;
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy_h2d(buf.ptr, m.as_ptr() as *const c_void, count)
                    },
                    "median3d mask upload",
                )?;
                Some(buf)
            }
        };
        let out_dev = DevBuf::new(count * std::mem::size_of::<f32>())?;
        ck(
            unsafe {
                ffi::tomoxide_median3d(
                    v_dev.ptr,
                    m_dev
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.ptr as *const c_void),
                    out_dev.ptr,
                    nz as i32,
                    ny as i32,
                    nx as i32,
                    (size / 2) as i32,
                    std::ptr::null_mut(),
                )
            },
            "median3d",
        )?;
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "median3d sync")?;
        let mut out = vec![0.0f32; count];
        out_dev.to_host_f32(&mut out)?;
        Array3::from_shape_vec((nz, ny, nx), out)
            .map_err(|e| Error::InvalidParam(format!("median3d shape: {e}")))
    }

    /// See [`super::LaminoReprojector`].
    pub(super) struct LaminoReprojector {
        band: DevBuf,
        dev: i32,
        z0: usize,
        nb: usize,
        n: usize,
        depth: usize,
        phi: f32,
        center: f32,
        rows: usize,
    }

    // The band is device memory of the runtime's primary context, valid on any
    // host thread; `project` only reads it and selects its device itself.
    unsafe impl Send for LaminoReprojector {}
    unsafe impl Sync for LaminoReprojector {}

    impl LaminoReprojector {
        pub(super) fn new(
            band: ArrayView3<'_, f32>,
            z0: usize,
            depth: usize,
            tilt_deg: f32,
            center: f32,
            rows: usize,
        ) -> Result<Self> {
            let (nb, ny, n) = band.dim();
            if nb == 0 || n == 0 || ny != n {
                return Err(Error::InvalidParam(format!(
                    "lamino reprojection needs a square band [nb, n, n]; got {nb}x{ny}x{n}"
                )));
            }
            if z0 + nb > depth {
                return Err(Error::InvalidParam(format!(
                    "lamino reprojection: band {z0}..{} exceeds depth {depth}",
                    z0 + nb
                )));
            }
            if nb * n * n > i32::MAX as usize {
                return Err(Error::InvalidParam(format!(
                    "lamino reprojection: a {nb}x{n}x{n} band exceeds the kernel's int indexing"
                )));
            }
            let dev = *selected_devices().first().unwrap_or(&0);
            ck(unsafe { ffi::tomoxide_cuda_set_device(dev) }, "set_device")?;
            let band = band.as_standard_layout();
            Ok(Self {
                band: DevBuf::from_host_f32(band.as_slice().expect("standard layout"))?,
                dev,
                z0,
                nb,
                n,
                depth,
                phi: lamino_phi(tilt_deg),
                center,
                rows,
            })
        }

        pub(super) fn project(&self, theta: &[f32]) -> Result<Array3<f32>> {
            let (n, rows, nproj) = (self.n, self.rows, theta.len());
            // Conservative since the forward kernel caches cos/sin FWD_TC angles at
            // a time and indexes 64-bit; these were its 48 KiB-cache and int bounds.
            if nproj == 0 || nproj > 6144 || rows * nproj * n > i32::MAX as usize {
                return Err(Error::InvalidParam(format!(
                    "lamino reprojection takes 1..=6144 angles of {rows}x{n} under 2^31 \
                     elements per call; got {nproj}, split theta"
                )));
            }
            ck(
                unsafe { ffi::tomoxide_cuda_set_device(self.dev) },
                "set_device",
            )?;
            let theta_d = DevBuf::from_host_f32(theta)?;
            let g = DevBuf::zeroed(rows * nproj * n * std::mem::size_of::<f32>())?;
            let scratch = fwd_scratch(self.phi, n, self.nb)?;
            let (sp, sb) = scratch_raw(&scratch);
            unsafe {
                ck(
                    ffi::tomoxide_forwardproject(
                        g.ptr,
                        self.band.ptr,
                        theta_d.ptr as *const f32,
                        self.phi,
                        self.center,
                        self.z0 as i32,
                        self.nb as i32,
                        rows as i32,
                        n as i32,
                        self.depth as i32,
                        nproj as i32,
                        sp,
                        sb,
                        std::ptr::null_mut(),
                    ),
                    "forwardproject",
                )?;
            }
            let rc = unsafe { ffi::tomoxide_cuda_sync() };
            if rc != 0 {
                return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
            }
            let mut host = vec![0.0f32; rows * nproj * n];
            g.to_host_f32(&mut host)?;
            let sino = Array3::from_shape_vec((rows, nproj, n), host)
                .map_err(|e| Error::InvalidParam(format!("cuda reprojection shape: {e}")))?;
            Ok(sino
                .permuted_axes([1, 0, 2])
                .as_standard_layout()
                .into_owned())
        }

        pub(super) fn shift_gradient(
            &self,
            theta: &[f32],
            frames: ArrayView3<'_, f32>,
            filter: FilterName,
        ) -> Result<ndarray::Array2<f64>> {
            let (n, rows, nproj) = (self.n, self.rows, theta.len());
            if frames.dim() != (nproj, rows, n) || nproj == 0 || n < 2 {
                return Err(Error::InvalidParam(format!(
                    "lamino shift gradient needs frames [{nproj} angles, {rows}, {n}] (n ≥ 2, \
                     angles ≥ 1); got {:?}",
                    frames.dim()
                )));
            }
            ck(
                unsafe { ffi::tomoxide_cuda_set_device(self.dev) },
                "set_device",
            )?;
            let null = std::ptr::null_mut::<c_void>();
            let (fsz, csz) = (std::mem::size_of::<f32>(), 2 * std::mem::size_of::<f32>());
            let (filt, pad) = crate::recon::lamino::projection_filter(filter, n)?;
            let ne = filt.len();
            let filt_dev = DevBuf::from_host_f32(&filt)?;
            let theta_dev = DevBuf::from_host_f32(theta)?;
            let out = DevBuf::zeroed(2 * nproj * std::mem::size_of::<f64>())?;
            // A frame, its two derivatives, and their padded spectra, per angle.
            let per = rows * n * fsz + 2 * rows * n * fsz + 2 * rows * ne * csz;
            let tc_max = (device_free_bytes() / 100 * 30 / per).clamp(1, nproj);
            let m = DevBuf::new(tc_max * rows * n * fsz)?;
            let d = DevBuf::new(2 * tc_max * rows * n * fsz)?;
            let buf = DevBuf::new(2 * tc_max * rows * ne * csz)?;
            for (t0, tc) in chunk_ranges(nproj, tc_max) {
                let chunk = frames.slice(s![t0..t0 + tc, .., ..]);
                let chunk = chunk.as_standard_layout();
                let host = chunk.as_slice().expect("standard layout");
                let rc = unsafe {
                    ffi::tomoxide_cuda_memcpy_h2d(
                        m.ptr,
                        host.as_ptr() as *const c_void,
                        std::mem::size_of_val(host),
                    )
                };
                if rc != 0 {
                    return Err(Error::Backend(format!("cudaMemcpy H2D failed ({rc})")));
                }
                let nlines = (2 * tc * rows) as i64;
                unsafe {
                    ck(
                        ffi::tomoxide_frame_derivatives(
                            m.ptr,
                            d.ptr,
                            tc as i64,
                            rows as i32,
                            n as i32,
                            null,
                        ),
                        "frame_derivatives",
                    )?;
                    // The reconstruction's own filter, unshifted: the dot
                    // below puts column `center` where the band's axis is.
                    ck(
                        ffi::tomoxide_lam_ramp_pad(
                            d.ptr, buf.ptr, nlines, n as i32, ne as i32, pad as i32, null,
                        ),
                        "lam_ramp_pad",
                    )?;
                    ck(
                        ffi::tomoxide_fft_1d_async(buf.ptr, ne, nlines as usize, 0),
                        "lam_ramp_fft",
                    )?;
                    ck(
                        ffi::tomoxide_lam_ramp_mul(
                            buf.ptr,
                            filt_dev.ptr as *const f32,
                            std::ptr::null(),
                            1,
                            nlines,
                            ne as i32,
                            0.0,
                            null,
                        ),
                        "lam_ramp_mul",
                    )?;
                    ck(
                        ffi::tomoxide_fft_1d_async(buf.ptr, ne, nlines as usize, 1),
                        "lam_ramp_ifft",
                    )?;
                    ck(
                        ffi::tomoxide_lam_ramp_crop(
                            buf.ptr, d.ptr, nlines, n as i32, ne as i32, pad as i32, null,
                        ),
                        "lam_ramp_crop",
                    )?;
                    ck(
                        ffi::tomoxide_framedot(
                            (out.ptr as *mut f64).add(2 * t0) as *mut c_void,
                            self.band.ptr,
                            d.ptr,
                            (d.ptr as *const f32).add(tc * rows * n) as *const c_void,
                            (theta_dev.ptr as *const f32).add(t0),
                            self.phi,
                            self.center,
                            self.z0 as i32,
                            self.nb as i32,
                            rows as i32,
                            n as i32,
                            self.depth as i32,
                            tc as i32,
                            null,
                        ),
                        "framedot",
                    )?;
                }
            }
            let rc = unsafe { ffi::tomoxide_cuda_sync() };
            if rc != 0 {
                return Err(Error::Backend(format!("cuda kernel sync failed ({rc})")));
            }
            ndarray::Array2::from_shape_vec((nproj, 2), out.to_host_f64(2 * nproj)?)
                .map_err(|e| Error::InvalidParam(format!("cuda shift gradient shape: {e}")))
        }
    }

    /// See [`super::LaminoBandFocus`]: its band's slices, split over devices
    /// by the device rule, one [`BandPart`] each.
    pub(super) struct LaminoBandFocus {
        parts: Vec<(super::DevicePart, Mutex<BandPart>)>,
    }

    /// The slices `z0 .. z0 + nb` of a [`LaminoBandFocus`] band of `mean_of`
    /// slices, on device `dev`.
    struct BandPart {
        dev: i32,
        nproj: usize,
        rows: usize,
        n: usize,
        z0: usize,
        nb: usize,
        mean_of: usize,
        depth: usize,
        phi: f32,
        filter: Vec<f32>,
        pad: usize,
        /// Pixels the focus disk keeps in a slice.
        cnt: usize,
        /// The period `[h, w]` each frame is extended to for its shift.
        period: (usize, usize),
        /// Each frame's `exp(−p)` as one period, `[nproj, h, w]`.
        held: Held,
        theta: DevBuf,
        wang: DevAngleWeights,
        mask: DevBuf,
        /// This evaluation's `dy` then `dx`.
        shift: DevBuf,
        /// The filter at this evaluation's centre, and its derivative by it.
        w: DevBuf,
        wc: DevBuf,
        vol: DevBuf,
        /// The band score's derivative by `vol`.
        resid: DevBuf,
        /// Each slice's Σ|∇|² and Σ|∇|, `[nb, 2]` f64.
        prof: DevBuf,
        /// The band score's derivatives by those sums, `[nb, 2]` f32.
        coef: DevBuf,
        dots: DevBuf,
        /// One angle chunk's moved frames and their shift derivatives, `[rows,
        /// len, n]`, and the padded frames the filter works in.
        m: DevBuf,
        dmx: DevBuf,
        dmy: DevBuf,
        gpad: DevBuf,
        /// One angle chunk's spectrum and its shifted copy, `[len, h, w/2 + 1]`
        /// complex, and the shifted frames and a shift derivative of them,
        /// `[len, h, w]`.
        spec: DevBuf,
        work: DevBuf,
        moved: DevBuf,
        dmoved: DevBuf,
        chunks: Vec<(usize, usize)>,
        /// The filter, back-projection and mover handles for each chunk length.
        handles: Vec<(usize, Handle, Handle, Handle)>,
    }

    /// Host memory for a stack's periodic frames: page-locked where the driver
    /// grants that much, pageable otherwise.
    enum HostFrames {
        Pinned(PinnedBuf<f32>),
        Pageable(Vec<f32>),
    }

    impl HostFrames {
        fn new(len: usize) -> Self {
            match PinnedBuf::new(len) {
                Ok(b) => HostFrames::Pinned(b),
                Err(_) => HostFrames::Pageable(vec![0.0f32; len]),
            }
        }

        fn as_slice(&self) -> &[f32] {
            match self {
                HostFrames::Pinned(b) => b.as_slice(),
                HostFrames::Pageable(v) => v,
            }
        }

        fn as_mut_slice(&mut self) -> &mut [f32] {
            match self {
                HostFrames::Pinned(b) => b.as_mut_slice(),
                HostFrames::Pageable(v) => v,
            }
        }
    }

    // Page-locked or owned host memory, valid on any thread; frames are only
    // read once filled.
    unsafe impl Send for HostFrames {}
    unsafe impl Sync for HostFrames {}

    /// A stack's periodic frames where [`BandFrames`] keeps them.
    enum Held {
        Device(DevBuf),
        /// `all` is shared by every part that holds its frames on the host;
        /// `chunk` holds the angle chunk being moved.
        Host {
            all: Arc<HostFrames>,
            chunk: DevBuf,
        },
    }

    // Device memory and handles of the runtime's primary context, valid on any
    // host thread; every evaluation selects its device and takes `&mut self`.
    unsafe impl Send for BandPart {}

    impl LaminoBandFocus {
        pub(super) fn new(
            proj: ArrayView3<'_, f32>,
            theta: &[f32],
            filter: FilterName,
            tilt_deg: Option<f32>,
            z: (usize, usize),
            frames: BandFrames,
        ) -> Result<Self> {
            let (nproj, rows, n) = proj.dim();
            if nproj == 0 || theta.len() != nproj || rows < 2 || n < 3 {
                return Err(Error::InvalidParam(format!(
                    "band focus needs frames [nproj ≥ 1, rows ≥ 2, n ≥ 3] and an angle each; \
                     got {nproj}x{rows}x{n} and {} angles",
                    theta.len()
                )));
            }
            // A tilt rounds the depth up to even, so tilt 0 is not parallel
            // beam's: an odd row count would score every slice one row off.
            let depth = match tilt_deg {
                Some(d) => super::lamino_recon_height(rows, d),
                None => rows,
            };
            let (z0, z1) = z;
            if z0 > z1 || z1 >= depth {
                return Err(Error::InvalidParam(format!(
                    "band focus: slices {z0}..={z1} are not inside depth {depth}"
                )));
            }
            let nb = z1 - z0 + 1;
            let parts = super::device_parts(nb, 1, nb * n * n * nproj, super::MIN_PART_WORK);
            // The first part to hold its frames on the host makes the copy the
            // others share.
            let host = Mutex::new(None);
            let made = super::on_parts(&parts, &CancelToken::new(), |p| {
                BandPart::new(
                    proj,
                    theta,
                    filter,
                    tilt_deg,
                    (z0 + p.start, p.len, nb),
                    depth,
                    (frames, &host),
                )
            })?;
            Ok(LaminoBandFocus {
                parts: parts
                    .into_iter()
                    .zip(made.into_iter().map(Mutex::new))
                    .collect(),
            })
        }

        /// `f` on every part at once, each on its device; results in part order.
        fn each<T: Send>(&self, f: impl Fn(&mut BandPart) -> Result<T> + Sync) -> Result<Vec<T>> {
            let parts: Vec<super::DevicePart> = self.parts.iter().map(|(p, _)| *p).collect();
            super::on_parts(&parts, &CancelToken::new(), |p| {
                let (_, part) = self
                    .parts
                    .iter()
                    .find(|(q, _)| q.start == p.start)
                    .expect("a part of this band");
                f(&mut part
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner))
            })
        }

        pub(super) fn profile(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<Vec<f64>> {
            Ok(self.each(|b| b.profile(dy, dx, center))?.concat())
        }

        pub(super) fn band(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<Array3<f32>> {
            let parts = self.each(|b| b.band(dy, dx, center))?;
            let views: Vec<_> = parts.iter().map(Array3::view).collect();
            ndarray::concatenate(Axis(0), &views)
                .map_err(|e| Error::InvalidParam(format!("cuda band focus shape: {e}")))
        }

        /// The parts' gradients summed in part order, so a given split always
        /// adds them up the same way.
        pub(super) fn gradient(
            &mut self,
            dy: &[f32],
            dx: &[f32],
            center: f32,
        ) -> Result<super::BandFocusGradient> {
            let mut parts = self.each(|b| b.gradient(dy, dx, center))?.into_iter();
            let mut sum = parts
                .next()
                .ok_or_else(|| Error::Backend("band focus has no parts".into()))?;
            for g in parts {
                sum.profile.extend(g.profile);
                sum.shift += &g.shift;
                sum.center += g.center;
            }
            Ok(sum)
        }
    }

    impl BandPart {
        /// Slices `z0 .. z0 + nb` of a band of `mean_of` slices of the `depth`
        /// slices deep reconstruction, on the current thread's device; the
        /// arguments [`LaminoBandFocus::new`] checked.
        fn new(
            proj: ArrayView3<'_, f32>,
            theta: &[f32],
            filter: FilterName,
            tilt_deg: Option<f32>,
            (z0, nb, mean_of): (usize, usize, usize),
            depth: usize,
            (frames, host): (BandFrames, &Mutex<Option<Arc<HostFrames>>>),
        ) -> Result<Self> {
            let (nproj, rows, n) = proj.dim();
            if nb * n * n > I32_INDEX_LIMIT {
                return Err(Error::InvalidParam(format!(
                    "band focus: a {nb}x{n}x{n} band exceeds the kernels' int indexing"
                )));
            }
            let dev = *selected_devices().first().unwrap_or(&0);
            ck(unsafe { ffi::tomoxide_cuda_set_device(dev) }, "set_device")?;
            let fsz = std::mem::size_of::<f32>();
            let (h, w) = (shift_period(rows), shift_period(n));
            // Frames `b0 ..`, each `exp(−p)` as one period, into `out`.
            let fill = |b0: usize, out: &mut [f32]| {
                out.par_chunks_mut(h * w).enumerate().for_each_init(
                    || vec![0.0f32; rows * n],
                    |frame, (k, out)| {
                        let p = proj.index_axis(Axis(0), b0 + k);
                        for (t, &v) in frame.iter_mut().zip(p.iter()) {
                            *t = (-v).exp();
                        }
                        periodic(frame, rows, n, out, w);
                    },
                );
            };
            let held_bytes = nproj * h * w * fsz;
            let device = match frames {
                BandFrames::Device => true,
                BandFrames::Host => false,
                // Net of the band's volume and residual below.
                BandFrames::Auto => {
                    held_bytes <= device_free_bytes().saturating_sub(2 * nb * n * n * fsz) / 2
                }
            };
            // The device's copy first: the angle chunks below take what it leaves.
            let (on_device, on_host) = match device {
                true => {
                    let held = DevBuf::new(held_bytes)?;
                    // A batch of frames at a time, so the host never holds the
                    // stack's periodic frames.
                    const BATCH: usize = 64;
                    let mut host = vec![0.0f32; BATCH.min(nproj) * h * w];
                    for b0 in (0..nproj).step_by(BATCH) {
                        let host = &mut host[..BATCH.min(nproj - b0) * h * w];
                        fill(b0, host);
                        ck(
                            unsafe {
                                ffi::tomoxide_cuda_memcpy_h2d(
                                    (held.ptr as *mut f32).add(b0 * h * w) as *mut c_void,
                                    host.as_ptr() as *const c_void,
                                    std::mem::size_of_val(host),
                                )
                            },
                            "frame upload",
                        )?;
                    }
                    (Some(held), None)
                }
                false => {
                    let mut host = host
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let all = host.get_or_insert_with(|| {
                        let mut all = HostFrames::new(nproj * h * w);
                        fill(0, all.as_mut_slice());
                        Arc::new(all)
                    });
                    (None, Some(Arc::clone(all)))
                }
            };
            // slice_focus's disk, in its own f32 arithmetic.
            let c = n as f32 / 2.0;
            let r2 = (0.46 * n as f32).powi(2);
            let inner = 1..n - 1;
            let mask: Vec<u8> = (0..n * n)
                .map(|p| {
                    let (y, x) = (p / n, p % n);
                    u8::from(
                        inner.contains(&y)
                            && inner.contains(&x)
                            && (x as f32 - c).powi(2) + (y as f32 - c).powi(2) < r2,
                    )
                })
                .collect();
            let cnt = mask.iter().filter(|&&k| k != 0).count();
            let mask_dev = DevBuf::new(n * n)?;
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_h2d(
                        mask_dev.ptr,
                        mask.as_ptr() as *const c_void,
                        n * n,
                    )
                },
                "mask upload",
            )?;
            let filter = make_fbp_filter(filter, n)?;
            let pad = filter.len();
            let nfreq = pad / 2 + 1;
            let dsz = std::mem::size_of::<f64>();
            let vol = DevBuf::new(nb * n * n * fsz)?;
            let resid = DevBuf::new(nb * n * n * fsz)?;
            let prof = DevBuf::new(2 * nb * dsz)?;
            let coef = DevBuf::new(2 * nb * fsz)?;
            let dots = DevBuf::new(3 * nproj * dsz)?;
            let shift = DevBuf::new(2 * nproj * fsz)?;
            let w_dev = DevBuf::new(rows * nfreq * 2 * fsz)?;
            let wc = DevBuf::new(rows * nfreq * 2 * fsz)?;
            let theta_dev = DevBuf::from_host_f32(theta)?;
            // Per angle: a frame, its two shift derivatives and its padded copy,
            // for each of the (at most two) filter handles its spectrum and a
            // cuFFT work area taken as large again; the periodic frame's
            // spectrum, its shifted copy and two real frames, for each of the
            // (at most two) movers' two plans a work area taken as large as
            // one spectrum; and the periodic frame a host stack uploads.
            let hspec = h * (w / 2 + 1) * 2;
            let per = (3 * rows * n + rows * pad) * fsz
                + 2 * 2 * rows * nfreq * 2 * fsz
                + (2 * hspec + 2 * h * w) * fsz
                + 2 * 2 * hspec * fsz
                + on_host.as_ref().map_or(0, |_| h * w * fsz);
            let by_mem = device_free_bytes() / 10 * 8 / per;
            let by_idx = I32_INDEX_LIMIT / 100 * 88 / (rows * pad);
            // backprojection_ker caches every angle's cos/sin in 48 KiB of shared memory.
            let alen = by_mem.min(by_idx).min(nproj).min(6144);
            if alen == 0 {
                return Err(Error::Backend(format!(
                    "band focus: no room on the device for one {rows}x{n} frame"
                )));
            }
            let chunks = even_z_chunks(nproj, nproj.div_ceil(alen));
            let alen = chunks.iter().map(|&(_, len)| len).max().unwrap_or(1);
            let m = DevBuf::new(rows * alen * n * fsz)?;
            let dmx = DevBuf::new(rows * alen * n * fsz)?;
            let dmy = DevBuf::new(rows * alen * n * fsz)?;
            let gpad = DevBuf::new(rows * alen * pad * fsz)?;
            let spec = DevBuf::new(alen * hspec * fsz)?;
            let work = DevBuf::new(alen * hspec * fsz)?;
            let moved = DevBuf::new(alen * h * w * fsz)?;
            let dmoved = DevBuf::new(alen * h * w * fsz)?;
            let held = match (on_device, on_host) {
                (Some(all), _) => Held::Device(all),
                (None, Some(all)) => Held::Host {
                    all,
                    chunk: DevBuf::new(alen * h * w * fsz)?,
                },
                (None, None) => unreachable!("frames are held on the device or the host"),
            };
            let mut handles: Vec<(usize, Handle, Handle, Handle)> = Vec::new();
            for &(_, len) in &chunks {
                if handles.iter().any(|(l, ..)| *l == len) {
                    continue;
                }
                handles.push((
                    len,
                    Handle::new(
                        unsafe { ffi::tomoxide_filter_new(len, rows, pad) },
                        ffi::tomoxide_filter_free,
                        "cfunc_filter",
                    )?,
                    Handle::new(
                        unsafe { ffi::tomoxide_linerec_new(nproj, rows, n, len, nb) },
                        ffi::tomoxide_linerec_free,
                        "cfunc_linerec",
                    )?,
                    Handle::new(
                        unsafe { ffi::tomoxide_bf_mover_new(len as i32, h as i32, w as i32) },
                        ffi::tomoxide_bf_mover_free,
                        "band focus mover",
                    )?,
                ));
            }
            Ok(Self {
                dev,
                nproj,
                rows,
                n,
                z0,
                nb,
                mean_of,
                depth,
                phi: tilt_deg.map_or(std::f32::consts::FRAC_PI_2, lamino_phi),
                filter,
                pad,
                cnt,
                period: (h, w),
                held,
                theta: theta_dev,
                wang: DevAngleWeights::upload(
                    theta,
                    tilt_deg.map_or(Beam::Parallel, Beam::laminography),
                )?,
                mask: mask_dev,
                shift,
                w: w_dev,
                wc,
                vol,
                resid,
                prof,
                coef,
                dots,
                m,
                dmx,
                dmy,
                gpad,
                spec,
                work,
                moved,
                dmoved,
                chunks,
                handles,
            })
        }

        fn profile(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<Vec<f64>> {
            self.reconstruct(dy, dx, center)?;
            self.focus()
        }

        fn band(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<Array3<f32>> {
            self.reconstruct(dy, dx, center)?;
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
            let mut host = vec![0.0f32; self.nb * self.n * self.n];
            self.vol.to_host_f32(&mut host)?;
            Array3::from_shape_vec((self.nb, self.n, self.n), host)
                .map_err(|e| Error::InvalidParam(format!("cuda band focus shape: {e}")))
        }

        fn gradient(
            &mut self,
            dy: &[f32],
            dx: &[f32],
            center: f32,
        ) -> Result<super::BandFocusGradient> {
            self.reconstruct(dy, dx, center)?;
            let sums = self.sums()?;
            let profile = self.profile_of(&sums);
            // The score is the whole band's profile's mean.
            let k = 1.0 / self.mean_of as f64;
            let coef: Vec<f32> = sums
                .iter()
                .flat_map(|&[s2, s1]| {
                    crate::recon::center::focus_of_sums_grad(s2, s1, self.cnt)
                        .map(|d| (k * d) as f32)
                })
                .collect();
            self.coef.copy_from_host_f32(&coef)?;
            let null = std::ptr::null_mut::<c_void>();
            let (nb, n) = (self.nb as i32, self.n as i32);
            unsafe {
                ck(
                    ffi::tomoxide_bf_focus_grad(
                        self.resid.ptr,
                        self.vol.ptr,
                        self.mask.ptr,
                        self.coef.ptr,
                        nb,
                        n,
                        null,
                    ),
                    "bf_focus_grad",
                )?;
                ck(
                    ffi::tomoxide_cuda_memset(self.dots.ptr, 0, self.dots.bytes),
                    "memset",
                )?;
            }
            for &(a0, len) in &self.chunks {
                let (fh, ..) = self.handles(len);
                self.move_chunk(a0, len, true)?;
                self.filter_frames(self.dmx.ptr, self.w.ptr, a0, len, fh)?;
                self.filter_frames(self.dmy.ptr, self.w.ptr, a0, len, fh)?;
                self.filter_frames(self.m.ptr, self.wc.ptr, a0, len, fh)?;
                unsafe {
                    ck(
                        ffi::tomoxide_bf_framedot3(
                            (self.dots.ptr as *mut f64).add(3 * a0) as *mut c_void,
                            self.resid.ptr,
                            self.dmx.ptr,
                            self.dmy.ptr,
                            self.m.ptr,
                            (self.theta.ptr as *const f32).add(a0),
                            self.phi,
                            (self.n / 2) as f32,
                            self.z0 as i32,
                            nb,
                            self.rows as i32,
                            n,
                            self.depth as i32,
                            len as i32,
                            null,
                        ),
                        "bf_framedot3",
                    )?;
                }
            }
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
            let dots = self.dots.to_host_f64(3 * self.nproj)?;
            let gain = self.gain() as f64;
            Ok(super::BandFocusGradient {
                profile,
                shift: ndarray::Array2::from_shape_fn((self.nproj, 2), |(t, k)| {
                    gain * dots[3 * t + k]
                }),
                center: gain * dots.as_chunks::<3>().0.iter().map(|d| d[2]).sum::<f64>(),
            })
        }

        /// The back-projection's angular quadrature weight.
        fn gain(&self) -> f32 {
            std::f32::consts::PI / self.nproj as f32
        }

        /// The filter, back-projection and mover handles for a chunk of `len`
        /// angles.
        fn handles(&self, len: usize) -> (&Handle, &Handle, &Handle) {
            let (_, fh, bh, mh) = self
                .handles
                .iter()
                .find(|(l, ..)| *l == len)
                .expect("a handle per chunk length");
            (fh, bh, mh)
        }

        /// Upload this evaluation's shifts and filters and back-project the band
        /// into `vol`.
        fn reconstruct(&mut self, dy: &[f32], dx: &[f32], center: f32) -> Result<()> {
            let nproj = self.nproj;
            if dy.len() != nproj || dx.len() != nproj {
                return Err(Error::InvalidParam(format!(
                    "band focus takes {nproj} dy and dx; got {} and {}",
                    dy.len(),
                    dx.len()
                )));
            }
            ck(
                unsafe { ffi::tomoxide_cuda_set_device(self.dev) },
                "set_device",
            )?;
            let geom = Geometry {
                center: Center::Scalar(center),
                ..Geometry::parallel(Angles(Vec::new()), self.n, self.rows, 1.0)
            };
            let w = build_filter_w(&self.filter, &geom, self.rows, self.n, self.pad);
            // The centre enters only through the phase −2π·k·(n/2 − center)/pad.
            let nfreq = self.pad / 2 + 1;
            let mut wc = vec![0.0f32; w.len()];
            let pairs = wc
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(w.as_chunks::<2>().0);
            for (i, (d, s)) in pairs.enumerate() {
                let sk = std::f32::consts::TAU * (i % nfreq) as f32 / self.pad as f32;
                d[0] = -sk * s[1];
                d[1] = sk * s[0];
            }
            self.w.copy_from_host_f32(&w)?;
            self.wc.copy_from_host_f32(&wc)?;
            self.shift.copy_from_host_f32(&[dy, dx].concat())?;
            ck(
                unsafe { ffi::tomoxide_cuda_memset(self.vol.ptr, 0, self.vol.bytes) },
                "memset",
            )?;
            let null = std::ptr::null_mut::<c_void>();
            for &(a0, len) in &self.chunks {
                let (fh, bh, _) = self.handles(len);
                self.move_chunk(a0, len, false)?;
                self.filter_frames(self.m.ptr, self.w.ptr, a0, len, fh)?;
                unsafe {
                    ck(
                        ffi::tomoxide_linerec_backproject(
                            bh.ptr,
                            self.vol.ptr,
                            self.m.ptr,
                            (self.theta.ptr as *const f32).add(a0),
                            self.phi,
                            (self.n / 2) as f32,
                            self.gain(),
                            self.z0 as i32,
                            self.depth as i32,
                            null,
                        ),
                        "linerec_backproject",
                    )?;
                }
            }
            Ok(())
        }

        /// slice_focus of each slice of `vol`.
        fn focus(&self) -> Result<Vec<f64>> {
            Ok(self.profile_of(&self.sums()?))
        }

        /// slice_focus of each slice from its [`sums`](Self::sums).
        fn profile_of(&self, sums: &[[f64; 2]]) -> Vec<f64> {
            sums.iter()
                .map(|&[s2, s1]| crate::recon::center::focus_of_sums(s2, s1, self.cnt))
                .collect()
        }

        /// Each slice of `vol`'s Σ|∇|² and Σ|∇| over the focus disk.
        fn sums(&self) -> Result<Vec<[f64; 2]>> {
            unsafe {
                ck(
                    ffi::tomoxide_cuda_memset(self.prof.ptr, 0, self.prof.bytes),
                    "memset",
                )?;
                ck(
                    ffi::tomoxide_bf_focus(
                        self.prof.ptr,
                        self.vol.ptr,
                        self.mask.ptr,
                        self.nb as i32,
                        self.n as i32,
                        std::ptr::null_mut(),
                    ),
                    "bf_focus",
                )?;
                ck(ffi::tomoxide_cuda_sync(), "sync")?;
            }
            let prof = self.prof.to_host_f64(2 * self.nb)?;
            Ok(prof.as_chunks::<2>().0.to_vec())
        }

        /// Frames `a0 .. a0 + len` moved by this evaluation's shifts into `m`,
        /// with their shift derivatives into `dmx`/`dmy` when `grad`.
        fn move_chunk(&self, a0: usize, len: usize, grad: bool) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let (dmx, dmy) = if grad {
                (self.dmx.ptr, self.dmy.ptr)
            } else {
                (null, null)
            };
            let (dy, hw) = (self.shift.ptr as *const f32, self.period.0 * self.period.1);
            let frames = match &self.held {
                Held::Device(all) => unsafe {
                    (all.ptr as *const f32).add(a0 * hw) as *const c_void
                },
                Held::Host { all, chunk } => {
                    let src = &all.as_slice()[a0 * hw..(a0 + len) * hw];
                    ck(
                        unsafe {
                            ffi::tomoxide_cuda_memcpy_h2d(
                                chunk.ptr,
                                src.as_ptr() as *const c_void,
                                std::mem::size_of_val(src),
                            )
                        },
                        "frame chunk upload",
                    )?;
                    chunk.ptr as *const c_void
                }
            };
            let (.., mover) = self.handles(len);
            ck(
                unsafe {
                    ffi::tomoxide_bf_move(
                        mover.ptr,
                        self.m.ptr,
                        dmx,
                        dmy,
                        frames,
                        dy.add(a0),
                        dy.add(self.nproj + a0),
                        self.rows as i32,
                        self.n as i32,
                        self.spec.ptr,
                        self.work.ptr,
                        self.moved.ptr,
                        self.dmoved.ptr,
                        null,
                    )
                },
                "bf_move",
            )
        }

        /// `buf` (`[rows, len, n]`, the frames from `a0`) filtered in place
        /// with `w` as the reconstruction filters its frames.
        fn filter_frames(
            &self,
            buf: *mut c_void,
            w: *const c_void,
            a0: usize,
            len: usize,
            fh: &Handle,
        ) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let (rows, n, pad) = (self.rows, self.n, self.pad);
            let pad_side = pad / 2 - n / 2;
            unsafe {
                ck(
                    ffi::tomoxide_pad(buf, self.gpad.ptr, rows, len, n, pad, pad_side, null),
                    "pad",
                )?;
                ck(
                    ffi::tomoxide_filter_apply(fh.ptr, self.gpad.ptr, w, self.wang.from(a0), null),
                    "filter_apply",
                )?;
                ck(
                    ffi::tomoxide_crop(self.gpad.ptr, buf, rows, len, n, pad, pad_side, null),
                    "crop",
                )
            }
        }
    }

    /// See [`super::center_probe_sweep`].
    pub(super) fn center_probe_sweep(
        sino: &Tomo<f32>,
        geom: &Geometry,
        params: &crate::params::ReconParams,
        centers: &[f32],
        sz: i32,
        cancel: Option<&CancelToken>,
    ) -> Result<Array3<f32>> {
        if centers.is_empty() {
            return Err(Error::InvalidParam(
                "center_probe_sweep needs ≥1 centre".into(),
            ));
        }
        // Group by fractional part: two candidates can share one probe exactly
        // when they differ by a whole number of columns. The key quantises the
        // fraction so float noise in a generated grid (`c0 + k*step`) does not
        // split a lattice into singletons; anything coarser than this tolerance
        // is a genuinely different lattice and gets its own probe.
        const FRAC_TOL: f32 = 1e-4;
        let key_of = |c: f32| -> i64 {
            let frac = c - c.floor();
            let k = (frac / FRAC_TOL).round() as i64;
            // frac ≈ 1 and frac ≈ 0 are the same lattice.
            let m = (1.0 / FRAC_TOL) as i64;
            if k == m {
                0
            } else {
                k
            }
        };

        let mut groups: Vec<(i64, Vec<usize>)> = Vec::new();
        for (i, &c) in centers.iter().enumerate() {
            let k = key_of(c);
            match groups.iter_mut().find(|(gk, _)| *gk == k) {
                Some((_, idx)) => idx.push(i),
                None => groups.push((k, vec![i])),
            }
        }

        let n_out = params.num_gridx.unwrap_or(sino.n_cols());
        let mut out = Array3::<f32>::zeros((centers.len(), n_out, n_out));
        for (_, idx) in &groups {
            // Anchor on a member of the group: every other member is then an
            // exact integer shift away from it, which is the whole point.
            let nominal = centers[idx[0]];
            let g = Geometry {
                angles: geom.angles.clone(),
                center: Center::Scalar(nominal),
                beam: geom.beam,
                detector: geom.detector,
            };
            let cands: Vec<f32> = idx.iter().map(|&i| centers[i]).collect();
            let probe = center_probe(sino, &g, params, &cands, sz, cancel)?;
            for (j, &i) in idx.iter().enumerate() {
                out.index_axis_mut(Axis(0), i)
                    .assign(&probe.index_axis(Axis(0), j));
            }
        }
        Ok(out)
    }

    /// See [`super::lamino_tilt_probe`].
    pub(super) fn lamino_tilt_probe(
        sino: &Tomo<f32>,
        geom: &Geometry,
        params: &crate::params::ReconParams,
        tilts_deg: &[f32],
        sz: i32,
        cancel: Option<&CancelToken>,
    ) -> Result<Array3<f32>> {
        use crate::backend::make_fbp_filter;

        if tilts_deg.is_empty() {
            return Err(Error::InvalidParam(
                "lamino_tilt_probe needs ≥1 tilt".into(),
            ));
        }
        let raw = sinogram_view(sino);
        let (nz, nproj, ncols) = raw.dim();
        let n = params.num_gridx.unwrap_or(ncols);
        if n != ncols {
            return Err(Error::InvalidParam(format!(
                "cuda lamino_tilt_probe needs a square grid = detector width {ncols}; got {n}"
            )));
        }
        let theta = &geom.angles.0;
        if theta.len() != nproj {
            return Err(Error::ShapeMismatch {
                expected: format!("{nproj} angles"),
                found: theta.len().to_string(),
            });
        }

        // The rotation center rides in the filter (as every analytic CUDA path
        // does), so it comes from `geom`; only the tilt is swept here, and
        // `geom.beam` is ignored because these tilts replace it.
        let filter = make_fbp_filter(params.filter_name, ncols)?;
        let pad = filter.len();
        let pad_side = pad / 2 - ncols / 2;
        let w = build_filter_w(&filter, geom, nz, ncols, pad);
        let phi: Vec<f32> = tilts_deg.iter().map(|&d| lamino_phi(d)).collect();
        // Per-tilt recon height: each candidate's slice `sz` is centred on the
        // height the full reconstruction at THAT tilt would use, so one volume z
        // means the same thing across the sweep and against the reconstruction.
        let rh: Vec<i32> = tilts_deg
            .iter()
            .map(|&d| params.lamino_height(nz, d) as i32)
            .collect();

        let devices = selected_devices();
        ck(
            unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
            "set_device",
        )?;
        let out = try_probe_chunk(
            raw,
            &w,
            theta,
            Beam::laminography(tilts_deg[0]),
            TrySweep::Tilt { phi: &phi, rh: &rh },
            n,
            pad,
            pad_side,
            sz,
            cancel,
        )?;
        Array3::from_shape_vec((phi.len(), n, n), out)
            .map_err(|e| Error::InvalidParam(format!("cuda tilt-probe shape: {e}")))
    }

    /// Largest projection-angle chunk (`ncproj`) for streamed laminography on the
    /// current device. Unlike parallel-beam FBP — which chunks the *output* z axis
    /// because each detector row maps to one output slice — laminography's tilt
    /// couples every detector row into every output voxel, so the back-projection
    /// of any output slab needs the **whole** `nz` filtered stack. The stack is
    /// instead split along projection angles: `backprojection_ker` accumulates
    /// (`f[...] += …`), so summing per-angle-chunk back-projections reproduces the
    /// full sum. This is tomocupy's laminography strategy (`backproj_functions.py`,
    /// "note ncproj,nz!"): filter with `(ncproj, nz)`, loop angle chunks inside the
    /// output-tile loop.
    ///
    /// Bounded by (a) `nz·n·ncproj < 2³¹`, the 32-bit range `backprojection_ker`
    /// indexed the filtered stack in before it moved to 64-bit indices (now
    /// conservative); and (b) memory — the resident filtered angle chunk
    /// `nz·ncproj·ncols`, kept to ≲40 % of the budget so the output tile and the
    /// per-chunk filter scratch also fit. Always ≥ 1, ≤ `nproj`.
    fn lamino_ncproj(
        nz: usize,
        ncols: usize,
        n: usize,
        nproj: usize,
        pad: usize,
        free_bytes: usize,
    ) -> usize {
        let fsz = std::mem::size_of::<f32>();
        // (a) index: the kernel column stride is `n`; the analytic lamino path has
        //     ncols == n, but take the larger for a conservative bound.
        let stride = n.max(ncols);
        let by_idx = (I32_INDEX_LIMIT / 100 * 88) / (nz * stride).max(1);
        // (b) memory: resident filtered angle chunk `nz·ncproj·ncols` ≤ 40% budget.
        let per_ncproj = nz * ncols * fsz;
        let by_mem = (free_bytes / 100 * 40) / per_ncproj.max(1);
        // Filter must fit at ≥1 detector row per sub-chunk: 2·ncproj·pad ≤ 80% free.
        let by_filter = (free_bytes / 100 * 80) / (2 * pad * fsz).max(1);
        by_idx.min(by_mem).min(by_filter).min(nproj).max(1)
    }

    /// Largest output rh-tile (`ncz`) for streamed laminography, given the resident
    /// filtered angle chunk already claims `nz·ncproj·ncols·4` bytes. Bounded by
    /// (a) `ncz·n·n < 2³¹`, the 32-bit range `backprojection_ker` indexed the output
    /// tile in before it moved to 64-bit indices (now conservative), and (b) the
    /// memory left after the angle chunk. Always ≥ 1, ≤ `rh`.
    fn lamino_ncz(n: usize, nz: usize, ncols: usize, ncproj: usize, free_bytes: usize) -> usize {
        let fsz = std::mem::size_of::<f32>();
        let by_idx = (I32_INDEX_LIMIT / 100 * 88) / (n * n).max(1);
        let gf_bytes = nz * ncproj * ncols * fsz;
        let left = free_bytes.saturating_sub(gf_bytes);
        let by_mem = (left / 100 * 80) / (n * n * fsz).max(1);
        by_idx.min(by_mem).max(1)
    }

    /// Streamed (out-of-core) laminography FBP/Linerec on the current device.
    /// Mirrors tomocupy's laminography chunking: filter once into a host-resident
    /// filtered stack (nz-sub-chunked so the padded scratch stays within VRAM and
    /// under the 32-bit index ceiling), laid out per projection-angle chunk; then a
    /// nested loop — output rh-tiles (outer) × angle chunks (inner) — uploads each
    /// filtered angle chunk and **accumulates** its back-projection into the tile
    /// via the `sz` output-row offset, downloading each finished tile.
    ///
    /// When the whole stack fits one chunk in both memory and the 32-bit index,
    /// delegates to [`analytic_lamino_chunk`] (byte-identical to the un-streamed
    /// path). When chunked, the result is *not* bit-identical: the nz-sub-chunked
    /// cuFFT filter picks its algorithm by batch size, and the angle-chunked
    /// back-projection sums partial results in a different float order — both agree
    /// with the single-shot path to the f32 rounding floor.
    #[allow(clippy::too_many_arguments)]
    fn analytic_lamino_stream(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        phi: f32,
        rh: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let fsz = std::mem::size_of::<f32>();
        let free = device_free_bytes();

        // Fast path: whole stack indexes < 2³¹ (filter pad stride; the filtered
        // stack and output bounds are conservative since `backprojection_ker`
        // indexes 64-bit) AND fits one chunk in memory → single shot,
        // byte-identical to the un-streamed reconstruction.
        let idx_cap = I32_INDEX_LIMIT / 100 * 88;
        let stride = n.max(ncols);
        let idx_ok = nz.saturating_mul(nproj).saturating_mul(pad) < idx_cap
            && nz.saturating_mul(nproj).saturating_mul(stride) < idx_cap
            && rh.saturating_mul(n).saturating_mul(n) < idx_cap;
        // Single-shot peak: sino + gpad + filter internal (≈ padded again) + gf +
        // output volume, all coexisting until the function returns.
        let single_shot = (2 * nz * nproj * ncols + 2 * nz * nproj * pad + rh * n * n) * fsz;
        if idx_ok && single_shot <= free / 100 * 85 {
            return analytic_lamino_chunk(
                raw, w, theta, nz, nproj, ncols, n, pad, pad_side, phi, rh, 0, out,
            );
        }

        // ---- Out-of-core path: filter once to host, back-project the full rh ----
        let view = ArrayView3::from_shape((nz, nproj, ncols), raw)
            .map_err(|e| Error::InvalidParam(format!("cuda lamino sinogram shape: {e}")))?;
        let (host_gf, angle_chunks) = lamino_filter_to_host(
            view,
            &DevAngleWeights::upload(theta, Beam::Laminography { phi })?,
            w,
            pad,
            pad_side,
            free,
            None,
        )?;
        lamino_backproject_shard(
            &host_gf,
            &angle_chunks,
            theta,
            nz,
            nproj,
            ncols,
            n,
            phi,
            0,
            rh,
            rh,
            free,
            out,
        )
    }

    /// Host-resident filtered laminography stack, angle-major: `.0[c]` holds
    /// angle chunk `c` as `[nz, alen, ncols]` (the layout `backprojection_ker`
    /// reads), `.1[c] = (a0, alen)`. Produced by [`lamino_filter_to_host`] and
    /// consumed read-only by [`lamino_backproject_shard`] (shared across GPUs).
    type LaminoHostStack = (Vec<Vec<f32>>, Vec<(usize, usize)>);

    /// `sino` as `[nz, nproj, ncols]` whichever layout it is stored in, without
    /// copying: a whole-stack transpose here is seconds of work no token can stop.
    fn sinogram_view(sino: &Tomo<f32>) -> ArrayView3<'_, f32> {
        match sino.layout {
            Layout::Sinogram => sino.array.view(),
            Layout::Projection => sino.array.view().permuted_axes([1, 0, 2]),
        }
    }

    /// Filter the whole projection stack into host memory, angle-major, for
    /// streamed laminography. Returns `(host_gf, angle_chunks)` where
    /// `host_gf[c]` is the filtered projections of angle chunk `c` as
    /// `[nz, alen, ncols]` contiguous (the exact layout `backprojection_ker`
    /// reads) and `angle_chunks[c] = (a0, alen)`. Filtering is nz-sub-chunked so
    /// the padded scratch stays within VRAM and under the 32-bit index ceiling.
    /// `raw` is `[nz, nproj, ncols]` in any strides; each tile gathers its own
    /// rows, so `cancel` is honoured per tile, not after the whole stack.
    /// Runs on the **current** device; the host result is device-independent, so
    /// a multi-GPU driver filters once here and shares it read-only across the
    /// per-device back-projection shards. `wang` holds the scan's angle weights
    /// on that device.
    fn lamino_filter_to_host(
        raw: ArrayView3<'_, f32>,
        wang: &DevAngleWeights,
        w: &[f32],
        pad: usize,
        pad_side: usize,
        free: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<LaminoHostStack> {
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let (nz, nproj, ncols) = raw.dim();
        if wang.0.as_ref().is_some_and(|b| b.bytes != nproj * fsz) {
            return Err(Error::ShapeMismatch {
                expected: format!("{nproj} angle weights"),
                found: (wang.0.as_ref().map_or(0, |b| b.bytes) / fsz).to_string(),
            });
        }
        let nfreq2 = (pad / 2 + 1) * 2; // floats per z row of `w`
                                        // Angle chunks: fixed count, even split ≤ ncproj so each stays under the
                                        // index/memory bound.
        let ncproj = lamino_ncproj(nz, ncols, ncols, nproj, pad, free);
        let ntchunk = nproj.div_ceil(ncproj);
        let angle_chunks = even_z_chunks(nproj, ntchunk);

        let mut host_gf: Vec<Vec<f32>> = Vec::with_capacity(angle_chunks.len());
        for &(a0, alen) in &angle_chunks {
            let mut gf_host = vec![0.0f32; nz * alen * ncols];
            let ztile = filter_tile_z(alen, pad, free).min(nz.max(1));
            let zk = nz.div_ceil(ztile.max(1));
            for &(z0, zlen) in &even_z_chunks(nz, zk.max(1)) {
                check_cancel(cancel)?;
                // Gather raw[z0:z0+zlen, a0:a0+alen, :] into a contiguous stage.
                let mut stage = Vec::with_capacity(zlen * alen * ncols);
                for row in raw.slice(s![z0..z0 + zlen, a0..a0 + alen, ..]).rows() {
                    match row.as_slice() {
                        Some(r) => stage.extend_from_slice(r),
                        None => stage.extend(row.iter().copied()),
                    }
                }
                let sino_dev = DevBuf::from_host_f32(&stage)?;
                let gpad = DevBuf::zeroed(zlen * alen * pad * fsz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_pad(
                            sino_dev.ptr,
                            gpad.ptr,
                            zlen,
                            alen,
                            ncols,
                            pad,
                            pad_side,
                            null,
                        )
                    },
                    "pad",
                )?;
                // `w` is [nz, nfreq2], angle-independent (mulw indexes it by
                // frequency and detector row only) → slice by z, reuse per chunk.
                let w_dev = DevBuf::from_host_f32(&w[z0 * nfreq2..(z0 + zlen) * nfreq2])?;
                let fh = Handle::new(
                    unsafe { ffi::tomoxide_filter_new(alen, zlen, pad) },
                    ffi::tomoxide_filter_free,
                    "cfunc_filter",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_filter_apply(fh.ptr, gpad.ptr, w_dev.ptr, wang.from(a0), null)
                    },
                    "filter_apply",
                )?;
                drop(fh);
                let gf_dev = DevBuf::zeroed(zlen * alen * ncols * fsz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_crop(
                            gpad.ptr, gf_dev.ptr, zlen, alen, ncols, pad, pad_side, null,
                        )
                    },
                    "crop",
                )?;
                ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
                gf_dev.to_host_f32(&mut gf_host[z0 * alen * ncols..(z0 + zlen) * alen * ncols])?;
            }
            host_gf.push(gf_host);
        }
        Ok((host_gf, angle_chunks))
    }

    #[cfg(test)]
    mod lam_filter_cancel_tests {
        use super::*;

        // The token is read before the first tile's gather and upload, so a
        // fired one returns without touching the device.
        #[test]
        fn a_fired_token_stops_the_filter_before_its_first_tile() {
            let (nz, nproj, ncols, pad) = (4usize, 6usize, 8usize, 32usize);
            let raw = Array3::<f32>::zeros((nz, nproj, ncols));
            let w = vec![0.0f32; nz * (pad / 2 + 1) * 2];
            let token = CancelToken::new();
            token.cancel();
            let r = lamino_filter_to_host(
                raw.view(),
                &DevAngleWeights(None),
                &w,
                pad,
                12,
                1 << 30,
                Some(&token),
            );
            assert!(matches!(r, Err(Error::Cancelled)));
        }
    }

    /// Back-project the global output rows `[rh0, rh0+rh_len)` from an
    /// already-filtered host stack (`host_gf`/`angle_chunks` from
    /// [`lamino_filter_to_host`]) on the **current** device, into `out`
    /// `[rh_len, n, n]`. The shard is internally rh-tiled (bounded by memory and
    /// the `ncz·n·n < 2³¹` index ceiling); each tile is zeroed once and every
    /// angle chunk **accumulates** into it via the kernel's `+=`, with the global
    /// row offset `sz = rh0 + tile_local_start` so the shard lands on the correct
    /// output rows. This is the shardable unit: a multi-GPU driver runs one shard
    /// per device over disjoint rh ranges reading the shared `host_gf`.
    /// `rh_total` is the FULL reconstruction height the global rows are centred
    /// on (every shard passes the same value; a shard's own extent is `rh_len`).
    #[allow(clippy::too_many_arguments)]
    fn lamino_backproject_shard(
        host_gf: &[Vec<f32>],
        angle_chunks: &[(usize, usize)],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        phi: f32,
        rh0: usize,
        rh_len: usize,
        rh_total: usize,
        free: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let ncproj_max = angle_chunks.iter().map(|&(_, l)| l).max().unwrap_or(0);
        let ncz = lamino_ncz(n, nz, ncols, ncproj_max, free);
        let nrchunk = rh_len.div_ceil(ncz.max(1));
        let rh_tiles = even_z_chunks(rh_len, nrchunk.max(1));

        let theta_dev = DevBuf::from_host_f32(theta)?;
        let ncz_max = rh_tiles.iter().map(|&(_, l)| l).max().unwrap_or(0);
        let gf_dev = DevBuf::new(nz * ncproj_max.max(1) * ncols * fsz)?;
        let f_dev = DevBuf::new(ncz_max.max(1) * n * n * fsz)?;
        let gain = std::f32::consts::PI / nproj as f32; // analytic angular quadrature dθ

        for &(t_local, tlen) in &rh_tiles {
            // Zero the tile once; each angle chunk accumulates into it.
            ck(
                unsafe { ffi::tomoxide_cuda_memset(f_dev.ptr, 0, tlen * n * n * fsz) },
                "memset f",
            )?;
            let sz = (rh0 + t_local) as i32;
            for (c, &(a0, alen)) in angle_chunks.iter().enumerate() {
                gf_dev.copy_from_host_f32(&host_gf[c])?;
                let theta_ptr = unsafe { (theta_dev.ptr as *const f32).add(a0) };
                let h = Handle::new(
                    unsafe { ffi::tomoxide_linerec_new(nproj, nz, n, alen, tlen) },
                    ffi::tomoxide_linerec_free,
                    "cfunc_linerec",
                )?;
                unsafe {
                    ck(
                        ffi::tomoxide_linerec_backproject(
                            h.ptr,
                            f_dev.ptr,
                            gf_dev.ptr,
                            theta_ptr,
                            phi,
                            (n / 2) as f32, // centred sinogram: axis = n/2
                            gain,
                            sz,
                            rh_total as i32, // global rows centred on the full height
                            null,
                        ),
                        "linerec_backproject",
                    )?;
                }
                drop(h);
            }
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
            f_dev.to_host_f32(&mut out[t_local * n * n..(t_local + tlen) * n * n])?;
        }
        Ok(())
    }

    /// Half-precision (`Dtype::F16`) FBP/Linerec on the **current** device, whole
    /// stack in one chunk. Mirrors [`analytic_fbp_chunk`] but the sinogram, filter
    /// weights, padded/filtered buffers and volume are `f16` (2 bytes/element) and
    /// the filter runs a half-precision cuFFT — so the padded width `pad` MUST be a
    /// power of two (enforced by the caller). theta stays f32. The result is the
    /// f32-widened volume; because the half cuFFT and the half back-projection
    /// accumulate in 16-bit, it matches the f32 path only by correlation, not
    /// bit-exactly (tomocupy `--dtype float16`).
    #[allow(clippy::too_many_arguments)]
    fn analytic_fbp_chunk_f16(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
    ) -> Result<Vec<f32>> {
        let hsz = std::mem::size_of::<half::f16>();
        let null = std::ptr::null_mut::<c_void>();
        let sino_dev = DevBuf::from_host_f16(raw)?;
        let w_dev = DevBuf::from_host_f16(w)?;
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let wang = DevAngleWeights::upload(theta, Beam::Parallel)?;
        let gpad = DevBuf::zeroed(nz * nproj * pad * hsz)?;
        ck(
            unsafe {
                ffi::tomoxide_pad_fp16(
                    sino_dev.ptr,
                    gpad.ptr,
                    nz,
                    nproj,
                    ncols,
                    pad,
                    pad_side,
                    null,
                )
            },
            "pad_fp16",
        )?;
        let fh = Handle::new(
            unsafe { ffi::tomoxide_filter_fp16_new(nproj, nz, pad) },
            ffi::tomoxide_filter_fp16_free,
            "cfunc_filter (f16)",
        )?;
        ck(
            unsafe {
                ffi::tomoxide_filter_fp16_apply(fh.ptr, gpad.ptr, w_dev.ptr, wang.from(0), null)
            },
            "filter_fp16_apply",
        )?;
        drop(fh);
        let gf = DevBuf::zeroed(nz * nproj * ncols * hsz)?;
        ck(
            unsafe {
                ffi::tomoxide_crop_fp16(gpad.ptr, gf.ptr, nz, nproj, ncols, pad, pad_side, null)
            },
            "crop_fp16",
        )?;
        let f = DevBuf::zeroed(nz * n * n * hsz)?;
        let h = Handle::new(
            unsafe { ffi::tomoxide_linerec_fp16_new(nproj, nz, n, nproj, nz) },
            ffi::tomoxide_linerec_fp16_free,
            "cfunc_linerec (f16)",
        )?;
        unsafe {
            ck(
                ffi::tomoxide_linerec_fp16_backproject(
                    h.ptr,
                    f.ptr,
                    gf.ptr,
                    theta_dev.ptr as *const f32,
                    std::f32::consts::FRAC_PI_2,
                    (n / 2) as f32, // centred sinogram: axis = n/2
                    std::f32::consts::PI / nproj as f32, // FBP angular quadrature dθ
                    0,
                    nz as i32, // parallel beam: rh == nz
                    null,
                ),
                "linerec_fp16_backproject",
            )?;
        }
        drop(h);
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        f.to_host_f16_as_f32(nz * n * n)
    }

    /// Handle-reusing fused FBP/Linerec reconstructor for streaming
    /// ([`StreamingAnalytic`]). The cuFFT filter plan (`filt`), the back-projection
    /// handle (`lrec`; for f16 this owns the layered texture array), the device
    /// buffers and the uploaded `theta` live for the whole stream, so an N-chunk
    /// job pays that setup **once** instead of the per-chunk new/free that
    /// [`analytic_fbp_chunk`]/[`analytic_fbp_chunk_f16`] do. Buffers and handles are
    /// sized to `max_nz` (the first/largest chunk); a smaller trailing chunk reuses
    /// them zero-padded to `max_nz` so the cuFFT batch stays fixed. Holds raw device
    /// pointers and is created/driven on a single compute thread — `!Send`/`!Sync`
    /// by construction (matches the per-thread-device contract of the chunk fns).
    struct CudaFbpStream {
        f16: bool,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        max_nz: usize,
        filter: Vec<f32>, // ramp kernel (length `pad`), built once
        sino: DevBuf,
        gpad: DevBuf,
        gf: DevBuf,
        f: DevBuf,
        w: DevBuf,
        theta: DevBuf,
        wang: DevAngleWeights,
        // Device-resident raw path (`reconstruct_chunk_raw`): the raw projection
        // chunk lands here as f32 `[nproj, nz, ncols]`, is dark/flat-corrected and
        // minus-logged in place, then transposed into `sino`. Always f32 (the
        // darkflat/minuslog kernels are f32); the f16 cast happens at the
        // transpose step. `dark2d`/`denom` hold the host-averaged `[nz, ncols]`
        // correction frames (matching `CudaBackend::darkflat`); `drift` holds the
        // `[nz, ncols]` slope and `[nproj]` weights of a flat taken before and
        // after the scan, allocated on the first chunk that has one.
        proj: DevBuf,
        dark2d: DevBuf,
        denom: DevBuf,
        drift: Option<(DevBuf, DevBuf)>,
        // f16 only: device-side f32 staging so the host uploads/downloads f32 and
        // the f32↔f16 cast runs on the GPU (`f2h_ker`/`h2f_ker`), instead of the
        // host rayon convert. `sino_f32` receives the H2D'd f32 sinogram (cast →
        // `sino`); `f_f32` receives the GPU-cast f32 volume (← `f`) before D2H. None
        // on the f32 path, which needs no cast. Mirrors tomocupy's GPU-side astype.
        sino_f32: Option<DevBuf>,
        f_f32: Option<DevBuf>,
        // On-device stripe scratch (`tomoxide_stripe_ti`): `max_nz * 7 * ncols`
        // f64, allocated lazily on the first device-stripe chunk. None until a
        // chunk actually requests a GPU-ported stripe method.
        ti_scratch: Option<DevBuf>,
        // Vo all-stripe scratch (`vo_on_device`): all the per-chunk working
        // buffers, sized to `max_nz` and reused across chunks. Allocated lazily
        // on the first VoAll chunk (a stream not using VoAll never pays the
        // ~5.5 GB it holds at large dims). See [`VoScratch`] for the buffer
        // roles and the lifetime-disjoint aliasing that keeps the set small.
        vo_scratch: Option<VoScratch>,
        filt: *mut c_void,
        lrec: *mut c_void,
        // Fourierrec device-resident path (f32 and f16). When `fourier` is set the
        // back-projection tail of `finish_recon` is pack → `cfunc_fourierrec` →
        // unpack instead of `cfunc_linerec`, reusing the same raw-path normalize/
        // transpose/stripe machinery and the shared `filt` handle. `gc` holds the
        // packed complex sinogram `[max_nz/2, nproj, ncols]` and `fc` the complex
        // reconstruction `[max_nz/2, n, n]` (f16- or f32-wide per `f16`); `frec` is
        // the `cfunc_fourierrec` handle (built for `max_nz/2` pairs, f16 or f32
        // variant). All three are unused (None/null) on the FBP/Linerec path, which
        // keeps `lrec`.
        fourier: bool,
        gc: Option<DevBuf>,
        fc: Option<DevBuf>,
        frec: *mut c_void,
        // Log-polar device-resident path (f32 only). When `lprec` is set the
        // back-projection tail of `finish_recon` runs the [`LpRecDev`] runtime
        // (spline prefilter → per-span gather/FFT/scatter) on the filtered `gf`
        // instead of `cfunc_linerec`/`cfunc_fourierrec`, reusing the same raw-path
        // normalize/transpose/stripe machinery and the shared `filt` handle. The
        // grids are built once and held here (reused across chunks); `flc` is the
        // `[max_nz, nrho, ntheta]` complex work buffer. Both unused (None) on the
        // FBP/Linerec/Fourierrec paths. lprec/fourier/linerec are mutually exclusive.
        lprec: Option<LpRecDev>,
        flc: Option<DevBuf>,
        // Recycled host volume buffers handed back by the writer thread (see
        // `give_reuse_buffer` / `download_volume`). The pinned `out_pinned` is
        // reused across chunks, so the D2H'd volume must be copied into an owned
        // `Send` buffer for the writer. Allocating that buffer fresh each chunk
        // pays ~190 ms of page-faults on a 536 MB `[8, n, n]` chunk; reusing a
        // warm buffer from the writer drops the copy to ~34 ms. Symmetric to the
        // reader's pinned input pool. Empty until the writer returns the first
        // spent volume (the first few chunks still allocate fresh).
        reuse_pool: Vec<Vec<f32>>,
        // Pinned `[max_nz, n, n]` f32 host staging for the volume download. A D2H
        // into pageable memory is driver-staged at ~⅓ the PCIe rate and is
        // synchronous; downloading into this page-locked buffer (then moving it
        // into the writer's owned `Volume`) runs the copy at full bandwidth and
        // avoids the per-chunk `vec![0.0; …]` zero-then-overwrite. Reused across
        // chunks. See [`download_volume`].
        out_pinned: PinnedBuf,
    }

    /// Persistent device scratch for the Vo all-stripe pass, sized to the
    /// handle's fixed `max_nz` batch and reused across chunks (a smaller chunk
    /// uses the `nz`-prefix). Allocating once and reusing removes ~24 per-chunk
    /// `cudaMalloc`/`cudaFree` pairs — the large frees synchronise the device, so
    /// this is wall-clock, not just bookkeeping.
    ///
    /// The large `[max_nz,nproj,ncols]` buffers dominate the footprint, so roles
    /// with disjoint lifetimes share one buffer. The sharing is intra-function
    /// only (each function writes solely its own buffers); the one cross-function
    /// reuse is `big_a`, which `vo_rs_large` reads as its read-only input `s` and
    /// never writes, so the caller can reuse it afterwards. Large f32 roles:
    ///   big_a:     rs_dead `smooth` → `work` (input to rs_large) → rs_sort `sortedv`
    ///   big_b:     rs_sort `smoothed`
    ///   rl_out:    rs_large normalised `out` (returned as `dead_out`)
    ///   rl_sort:   rs_large `sinosort` → `sortdummy`
    ///   rl_smooth: rs_large `sinosmooth`
    /// Large i32: `perm` (rs_sort) and `perm2` (rs_large) kept separate. The
    /// `[max_nz,ncols]`/`[max_nz]` buffers are ~0.5 MB each, so each small role
    /// gets its own buffer (no aliasing); `detsort`/`detraw` are shared by the
    /// two `vo_detect_mask` calls, which never overlap.
    struct VoScratch {
        big_a: DevBuf,
        big_b: DevBuf,
        rl_out: DevBuf,
        rl_sort: DevBuf,
        rl_smooth: DevBuf,
        perm: DevBuf,
        perm2: DevBuf,
        listdiff: DevBuf,
        listdiffbck: DevBuf,
        listfact: DevBuf,
        mask_dead: DevBuf,
        lf64: DevBuf,
        lf32: DevBuf,
        mask_large: DevBuf,
        detsort: DevBuf,
        detraw: DevBuf,
        goodx: DevBuf,
        goodcount: DevBuf,
    }

    impl VoScratch {
        fn new(max_nz: usize, nproj: usize, ncols: usize) -> Result<Self> {
            let (f32sz, f64sz, i32sz) = (
                std::mem::size_of::<f32>(),
                std::mem::size_of::<f64>(),
                std::mem::size_of::<i32>(),
            );
            let vol = max_nz * nproj * ncols;
            let cols = max_nz * ncols;
            Ok(VoScratch {
                big_a: DevBuf::new(vol * f32sz)?,
                big_b: DevBuf::new(vol * f32sz)?,
                rl_out: DevBuf::new(vol * f32sz)?,
                rl_sort: DevBuf::new(vol * f32sz)?,
                rl_smooth: DevBuf::new(vol * f32sz)?,
                perm: DevBuf::new(vol * i32sz)?,
                perm2: DevBuf::new(vol * i32sz)?,
                listdiff: DevBuf::new(cols * f32sz)?,
                listdiffbck: DevBuf::new(cols * f32sz)?,
                listfact: DevBuf::new(cols * f32sz)?,
                mask_dead: DevBuf::new(cols * f32sz)?,
                lf64: DevBuf::new(cols * f64sz)?,
                lf32: DevBuf::new(cols * f32sz)?,
                mask_large: DevBuf::new(cols * f32sz)?,
                detsort: DevBuf::new(cols * f32sz)?,
                detraw: DevBuf::new(cols * f32sz)?,
                goodx: DevBuf::new(cols * i32sz)?,
                goodcount: DevBuf::new(max_nz * i32sz)?,
            })
        }
    }

    impl CudaFbpStream {
        /// Allocate the persistent buffers and `cfunc_filter`/`cfunc_linerec`
        /// handles for a `max_nz`-slice chunk. `filter` is the ramp kernel
        /// (`make_fbp_filter`), `theta` the chunk-invariant angles. The current
        /// device must already be selected (the caller binds it).
        #[allow(clippy::too_many_arguments)]
        fn new(
            filter: Vec<f32>,
            theta: &[f32],
            ncols: usize,
            n: usize,
            max_nz: usize,
            f16: bool,
            fourier: bool,
            lprec: Option<LpRecDev>,
        ) -> Result<Self> {
            let nproj = theta.len();
            let pad = filter.len();
            let pad_side = pad / 2 - ncols / 2;
            let esz = if f16 {
                std::mem::size_of::<half::f16>()
            } else {
                std::mem::size_of::<f32>()
            };
            let nfreq2 = (pad / 2 + 1) * 2;
            let sino = DevBuf::zeroed(max_nz * nproj * ncols * esz)?;
            let gpad = DevBuf::zeroed(max_nz * nproj * pad * esz)?;
            let gf = DevBuf::zeroed(max_nz * nproj * ncols * esz)?;
            let f = DevBuf::zeroed(max_nz * n * n * esz)?;
            let w = DevBuf::zeroed(max_nz * nfreq2 * esz)?;
            let theta_dev = DevBuf::from_host_f32(theta)?;
            // Raw-path staging (always f32): the projection chunk plus the small
            // per-chunk dark/denominator frames.
            let fsz_proj = std::mem::size_of::<f32>();
            let proj = DevBuf::zeroed(max_nz * nproj * ncols * fsz_proj)?;
            let dark2d = DevBuf::zeroed(max_nz * ncols * fsz_proj)?;
            let denom = DevBuf::zeroed(max_nz * ncols * fsz_proj)?;
            // f16: device f32 staging for the GPU-side cast (see field docs).
            let fsz = std::mem::size_of::<f32>();
            let (sino_f32, f_f32) = if f16 {
                (
                    Some(DevBuf::zeroed(max_nz * nproj * ncols * fsz)?),
                    Some(DevBuf::zeroed(max_nz * n * n * fsz)?),
                )
            } else {
                (None, None)
            };
            // The FBP filter handle is shared by both back-projection tails. The
            // tail handle is `cfunc_linerec` (FBP/Linerec) or `cfunc_fourierrec`
            // (Fourierrec, f16 or f32 — built for `max_nz/2` packed pairs). The
            // Fourierrec packed/complex scratch (`gc`/`fc`) is allocated only on
            // that path.
            let filt = unsafe {
                if f16 {
                    ffi::tomoxide_filter_fp16_new(nproj, max_nz, pad)
                } else {
                    ffi::tomoxide_filter_new(nproj, max_nz, pad)
                }
            };
            // lprec uses only the shared `filt` handle plus the uploaded grids; it
            // builds no back-projection tail handle. Its `[max_nz, nrho, ntheta]`
            // complex work buffer is allocated here and reused across chunks.
            let flc = match &lprec {
                Some(lp) => Some(DevBuf::zeroed(lp.flc_bytes(max_nz))?),
                None => None,
            };
            // Pinned host staging for the per-chunk volume D2H (see field docs).
            let out_pinned = PinnedBuf::<f32>::new(max_nz * n * n)?;
            let (lrec, frec, gc, fc) = if lprec.is_some() {
                (std::ptr::null_mut(), std::ptr::null_mut(), None, None)
            } else if fourier {
                // Packed/complex scratch sized to the element width (f16 or f32) and
                // the matching `max_nz/2`-pair handle. The f16 tail mirrors
                // `analytic_fourierrec_f16`.
                let gc = DevBuf::zeroed(max_nz * nproj * ncols * esz)?;
                let fc = DevBuf::zeroed(max_nz * n * n * esz)?;
                let frec = unsafe {
                    if f16 {
                        ffi::tomoxide_fourierrec_fp16_new(
                            nproj,
                            max_nz / 2,
                            n,
                            theta_dev.ptr as *const f32,
                        )
                    } else {
                        ffi::tomoxide_fourierrec_new(
                            nproj,
                            max_nz / 2,
                            n,
                            theta_dev.ptr as *const f32,
                        )
                    }
                };
                (std::ptr::null_mut(), frec, Some(gc), Some(fc))
            } else {
                let lrec = unsafe {
                    if f16 {
                        ffi::tomoxide_linerec_fp16_new(nproj, max_nz, n, nproj, max_nz)
                    } else {
                        ffi::tomoxide_linerec_new(nproj, max_nz, n, nproj, max_nz)
                    }
                };
                (lrec, std::ptr::null_mut(), None, None)
            };
            // lprec has no tail handle, so only `filt` must be non-null there.
            let tail = if fourier { frec } else { lrec };
            if filt.is_null() || (lprec.is_none() && tail.is_null()) {
                // Free whichever allocation succeeded so a partial failure leaks
                // nothing (the Drop guard only runs on a fully-built value).
                unsafe {
                    if !filt.is_null() {
                        if f16 {
                            ffi::tomoxide_filter_fp16_free(filt)
                        } else {
                            ffi::tomoxide_filter_free(filt)
                        }
                    }
                    if !lrec.is_null() {
                        if f16 {
                            ffi::tomoxide_linerec_fp16_free(lrec)
                        } else {
                            ffi::tomoxide_linerec_free(lrec)
                        }
                    }
                    if !frec.is_null() {
                        if f16 {
                            ffi::tomoxide_fourierrec_fp16_free(frec)
                        } else {
                            ffi::tomoxide_fourierrec_free(frec)
                        }
                    }
                }
                return Err(Error::Backend(
                    "cuda streaming reconstructor: cfunc handle allocation failed".into(),
                ));
            }
            Ok(Self {
                f16,
                nproj,
                ncols,
                n,
                pad,
                pad_side,
                max_nz,
                filter,
                sino,
                gpad,
                gf,
                f,
                w,
                theta: theta_dev,
                wang: DevAngleWeights::upload(theta, Beam::Parallel)?,
                proj,
                dark2d,
                denom,
                drift: None,
                sino_f32,
                f_f32,
                ti_scratch: None,
                vo_scratch: None,
                filt,
                lrec,
                fourier,
                gc,
                fc,
                frec,
                lprec,
                flc,
                out_pinned,
                reuse_pool: Vec::new(),
            })
        }
    }

    impl Drop for CudaFbpStream {
        fn drop(&mut self) {
            unsafe {
                if self.f16 {
                    ffi::tomoxide_filter_fp16_free(self.filt);
                } else {
                    ffi::tomoxide_filter_free(self.filt);
                }
                if self.lprec.is_some() {
                    // lprec builds no tail handle (only the shared `filt`); the
                    // grids/flc are freed by their own DevBuf/LpRecDev drops.
                } else if self.fourier {
                    if self.f16 {
                        ffi::tomoxide_fourierrec_fp16_free(self.frec);
                    } else {
                        ffi::tomoxide_fourierrec_free(self.frec);
                    }
                } else if self.f16 {
                    ffi::tomoxide_linerec_fp16_free(self.lrec);
                } else {
                    ffi::tomoxide_linerec_free(self.lrec);
                }
            }
        }
    }

    impl StreamingAnalytic for CudaFbpStream {
        fn reconstruct_chunk(&mut self, sino: &Tomo<f32>, geom: &Geometry) -> Result<Volume<f32>> {
            let s = sino.as_layout(Layout::Sinogram); // [nz, nproj, ncols]
            let (nz, nproj, ncols) = s.array.dim();
            if nproj != self.nproj || ncols != self.ncols {
                return Err(Error::ShapeMismatch {
                    expected: format!("nproj={} ncols={}", self.nproj, self.ncols),
                    found: format!("nproj={nproj} ncols={ncols}"),
                });
            }
            if nz > self.max_nz {
                return Err(Error::InvalidParam(format!(
                    "streaming reconstruct_chunk: nz={nz} exceeds max_nz={}",
                    self.max_nz
                )));
            }
            let std = s.array.as_standard_layout();
            let raw = std
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;
            let null = std::ptr::null_mut::<c_void>();
            let partial = nz < self.max_nz;
            // Zero the unused tail of a partial trailing chunk so the always-`max_nz`
            // kernels see zeros there (→ zero output we drop); full chunks overwrite
            // the whole `sino` so they skip the memset. (`w`'s tail is zeroed in
            // `finish_recon`.)
            if partial {
                ck(
                    unsafe { ffi::tomoxide_cuda_memset(self.sino.ptr, 0, self.sino.bytes) },
                    "memset sino",
                )?;
            }
            if self.f16 {
                // Upload f32 and cast f32→f16 on the GPU (no host rayon convert).
                // For a partial chunk only the valid `nz` rows are uploaded+cast;
                // the memset above already zeroed `sino`'s tail.
                let sino_f32 = self.sino_f32.as_ref().expect("f16 path has sino_f32");
                sino_f32.copy_from_host_f32(raw)?;
                ck(
                    unsafe {
                        ffi::tomoxide_cast_f32_to_f16(
                            sino_f32.ptr,
                            self.sino.ptr,
                            nz * nproj * ncols,
                            null,
                        )
                    },
                    "cast f32->f16 sino",
                )?;
            } else {
                self.sino.copy_from_host_f32(raw)?;
            }
            self.finish_recon(nz, geom)
        }

        fn reconstruct_chunk_raw(
            &mut self,
            data: &[f32],
            dims: (usize, usize, usize),
            flat: Option<&Frames<f32>>,
            dark: Option<&Frames<f32>>,
            geom: &Geometry,
            stripe: StripeMethod,
        ) -> Result<Option<Volume<f32>>> {
            // `data` is the caller's contiguous, C-order projection-layout chunk
            // `[nproj, nz, ncols]` (read straight into a pinned staging buffer);
            // no layout check is needed — the streaming pipeline only ever feeds
            // projection-order chunks here.
            //
            // Defer the whole chunk to the host when the requested stripe method
            // has no on-device port — checked before any GPU work so we don't
            // normalize on the device only to have the host redo it.
            if !gpu_supports_stripe(stripe) {
                return Ok(None);
            }
            let (nproj, nz, ncols) = dims;
            if nproj != self.nproj || ncols != self.ncols {
                return Err(Error::ShapeMismatch {
                    expected: format!("nproj={} ncols={}", self.nproj, self.ncols),
                    found: format!("nproj={nproj} ncols={ncols}"),
                });
            }
            if nz > self.max_nz {
                return Err(Error::InvalidParam(format!(
                    "streaming reconstruct_chunk_raw: nz={nz} exceeds max_nz={}",
                    self.max_nz
                )));
            }
            if data.len() != nproj * nz * ncols {
                return Err(Error::ShapeMismatch {
                    expected: format!("{} elems ([{nproj}, {nz}, {ncols}])", nproj * nz * ncols),
                    found: format!("{} elems", data.len()),
                });
            }
            let null = std::ptr::null_mut::<c_void>();
            // One H2D: the raw projection chunk as the contiguous [nproj, nz, ncols]
            // prefix of the max-sized f32 `proj` buffer. When `data` is pinned
            // (the streaming reader's staging buffer) this is a direct DMA with no
            // driver staging copy.
            self.proj.copy_from_host_f32(data)?;
            // Dark/flat correction on the device, mirroring `CudaBackend::darkflat`
            // (the same host-averaged operands, device broadcast) so the output
            // is bit-identical to the host normalize path. Skipped when flat/dark
            // are absent (already-normalized input).
            if let (Some(flat), Some(dark)) = (flat, dark) {
                let ops = darkflat_frames(flat, dark)?;
                ops.check(nproj, nz, ncols)?;
                self.dark2d
                    .copy_from_host_f32(ops.dark.as_slice().expect("contiguous dark2d"))?;
                self.denom
                    .copy_from_host_f32(ops.denom.as_slice().expect("contiguous denom"))?;
                if let Some((slope, weight)) = &ops.drift {
                    if self.drift.is_none() {
                        let fsz = std::mem::size_of::<f32>();
                        self.drift = Some((
                            DevBuf::new(self.max_nz * ncols * fsz)?,
                            DevBuf::new(nproj * fsz)?,
                        ));
                    }
                    let (d_slope, d_weight) = self.drift.as_ref().expect("allocated above");
                    d_slope.copy_from_host_f32(slope.as_slice().expect("contiguous slope"))?;
                    d_weight.copy_from_host_f32(weight)?;
                }
                // A chunk without a drifting flat must not reuse an earlier one's.
                let drift = self.drift.as_ref().filter(|_| ops.drift.is_some());
                ck(
                    unsafe {
                        darkflat_dev(
                            self.proj.ptr,
                            &self.dark2d,
                            &self.denom,
                            drift,
                            0,
                            nproj,
                            nz,
                            ncols,
                            null,
                        )
                    },
                    "darkflat",
                )?;
            }
            // minus-log over the valid [nproj, nz, ncols] prefix.
            ck(
                unsafe { ffi::tomoxide_minuslog(self.proj.ptr, nproj * nz * ncols, null) },
                "minuslog",
            )?;
            // Transpose projection → sinogram on the device. The transpose writes
            // only the `nz` valid rows of the sinogram, so zero the tail first on a
            // partial chunk (as `reconstruct_chunk` does). Both paths transpose
            // into an f32 buffer (`sino` for f32, the `sino_f32` staging buffer for
            // f16) so on-device stripe removal runs on f32; the f16 cast follows.
            let partial = nz < self.max_nz;
            if partial {
                ck(
                    unsafe { ffi::tomoxide_cuda_memset(self.sino.ptr, 0, self.sino.bytes) },
                    "memset sino",
                )?;
            }
            let f32_target = if self.f16 {
                self.sino_f32.as_ref().expect("f16 path has sino_f32").ptr
            } else {
                self.sino.ptr
            };
            ck(
                unsafe {
                    ffi::tomoxide_transpose(self.proj.ptr, f32_target, nproj, nz, ncols, null)
                },
                "transpose",
            )?;
            // On-device stripe removal on the f32 sinogram (no-op for
            // `StripeMethod::None`). `gpu_supports_stripe` was checked above, so a
            // `false` here is a logic error rather than a silent host fallback.
            let handled = self.stripe_on_device(f32_target, nz, stripe)?;
            debug_assert!(handled, "gpu_supports_stripe accepted an unhandled method");
            if self.f16 {
                ck(
                    unsafe {
                        ffi::tomoxide_cast_f32_to_f16(
                            f32_target,
                            self.sino.ptr,
                            nz * nproj * ncols,
                            null,
                        )
                    },
                    "cast f32->f16 sino",
                )?;
            }
            Ok(Some(self.finish_recon(nz, geom)?))
        }

        fn give_reuse_buffer(&mut self, buf: Vec<f32>) {
            // The number of volume buffers in circulation is bounded by the
            // pipeline's channel depths, so the pool stays small; cap it anyway so
            // a buffer can never accumulate without limit.
            if self.reuse_pool.len() < 4 {
                self.reuse_pool.push(buf);
            }
        }
    }

    /// Whether the device-resident path can run `stripe` on the GPU. `None` is a
    /// no-op (always handled). Methods without a GPU port make the caller defer
    /// the whole chunk to the host. Kept in sync with [`CudaFbpStream::stripe_on_device`].
    fn gpu_supports_stripe(stripe: StripeMethod) -> bool {
        match stripe {
            StripeMethod::None | StripeMethod::Ti { nblock: 0, .. } | StripeMethod::Fw { .. } => {
                true
            }
            // Vo all-stripe: the on-device median filters keep their window in a
            // fixed 256-element thread-local buffer, so larger windows fall back
            // to the host route.
            StripeMethod::VoAll {
                la_size, sm_size, ..
            } => la_size <= 256 && sm_size <= 256,
            _ => false,
        }
    }

    /// Münch damping vector `D = ifftshift(damp)` (matches `stripe::damp_vector`),
    /// computed in f32 like tomopy and returned as f64 for the device multiply.
    fn fw_damp_vector(my: usize, sigma: f32) -> Vec<f64> {
        let two_sig2 = 2.0f32 * sigma * sigma;
        let damp: Vec<f32> = (0..my)
            .map(|k| {
                let y_hat = ((-(my as i64) + 2 * k as i64) as f32 + 1.0) / 2.0;
                1.0f32 - (-(y_hat * y_hat) / two_sig2).exp()
            })
            .collect();
        let half = my / 2;
        (0..my).map(|i| damp[(i + half) % my] as f64).collect()
    }

    impl CudaFbpStream {
        /// Apply on-device stripe removal to the f32 sinogram at `ptr` (the valid
        /// `[nz, nproj, ncols]` prefix), in place. Returns `Ok(true)` when the
        /// method was handled on the device, `Ok(false)` when it has no GPU port
        /// (kept consistent with [`gpu_supports_stripe`]).
        fn stripe_on_device(
            &mut self,
            ptr: *mut c_void,
            nz: usize,
            stripe: StripeMethod,
        ) -> Result<bool> {
            let null = std::ptr::null_mut::<c_void>();
            match stripe {
                StripeMethod::None => Ok(true),
                // Titarenko, whole-sinogram (nblock=0). nblock>0 uses `_ringb`,
                // which is not ported — leave it to the host.
                StripeMethod::Ti { nblock: 0, beta } => {
                    if self.ti_scratch.is_none() {
                        let bytes = self.max_nz * 7 * self.ncols * std::mem::size_of::<f64>();
                        self.ti_scratch = Some(DevBuf::zeroed(bytes)?);
                    }
                    let scratch = self.ti_scratch.as_ref().expect("ti_scratch allocated");
                    ck(
                        unsafe {
                            ffi::tomoxide_stripe_ti(
                                ptr,
                                nz,
                                self.nproj,
                                self.ncols,
                                beta,
                                scratch.ptr,
                                null,
                            )
                        },
                        "stripe_ti",
                    )?;
                    Ok(true)
                }
                // Fourier-Wavelet. Multi-level db5 DWT/IDWT with per-column FFT
                // damping of the vertical band; orchestrated below.
                StripeMethod::Fw { sigma, level } => {
                    self.fw_on_device(ptr, nz, sigma, level)?;
                    Ok(true)
                }
                // Vo all-stripe (rs_dead → rs_sort). Window sizes are gated to
                // <= 256 by `gpu_supports_stripe`.
                StripeMethod::VoAll {
                    snr,
                    la_size,
                    sm_size,
                } => {
                    if self.vo_scratch.is_none() {
                        self.vo_scratch =
                            Some(VoScratch::new(self.max_nz, self.nproj, self.ncols)?);
                    }
                    let sc = self.vo_scratch.as_ref().expect("vo_scratch allocated");
                    self.vo_on_device(ptr, nz, snr, la_size, sm_size, sc)?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        }

        /// Multi-level Fourier-Wavelet stripe removal on the device f32 sinogram
        /// `ptr [nz, nproj, ncol]`, mirroring `stripe::fw_slice` /
        /// `remove_stripe_fw` for all `nz` slices at once: db5 DWT/IDWT in f64
        /// (each band rounded to f32 like tomopy's `pywt` float32 pass) with the
        /// vertical-detail band damped column-wise via the f32 cuFFT shim. Held
        /// to correlation parity with the CPU golden, not bit-exactness.
        ///
        /// Per-call device buffers are allocated fresh (the band shapes depend on
        /// the chunk's `nz` through `level`); reuse/caching is a later
        /// optimization, not a correctness concern.
        fn fw_on_device(
            &self,
            ptr: *mut c_void,
            nz: usize,
            sigma: f32,
            level: Option<usize>,
        ) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let (nproj, ncol) = (self.nproj, self.ncols);
            if nproj == 0 || nz == 0 || ncol == 0 {
                return Ok(());
            }
            // Auto-level matches the CPU golden: ceil(log2(max(nproj, nz, ncol))),
            // where the chunk's `nz` plays tomopy's `nrows`.
            let level = level.unwrap_or_else(|| {
                let size = nproj.max(nz).max(ncol);
                (size as f64).log2().ceil() as usize
            });
            if level == 0 {
                return Ok(());
            }
            let nx = nproj + nproj / 8; // pad=True
            let xshift = (nx - nproj) / 2;
            let f64sz = std::mem::size_of::<f64>();

            // approx = pad(sino) → f64 [nz, nx, ncol].
            let mut approx = DevBuf::new(nz * nx * ncol * f64sz)?;
            ck(
                unsafe { ffi::tomoxide_fw_pad(ptr, approx.ptr, nz, nproj, ncol, nx, xshift, null) },
                "fw_pad",
            )?;

            // Per-level detail bands (kept for the inverse pass) and their shapes.
            let mut chs: Vec<DevBuf> = Vec::with_capacity(level);
            let mut cvs: Vec<DevBuf> = Vec::with_capacity(level);
            let mut cds: Vec<DevBuf> = Vec::with_capacity(level);
            let mut dims: Vec<(usize, usize)> = Vec::with_capacity(level);

            // Reusable interleaved-complex scratch for the damping FFT, sized for
            // the largest band (level 0); smaller levels use a contiguous prefix.
            let or0 = (nx + 9) / 2;
            let oc0 = (ncol + 9) / 2;
            let cplx = DevBuf::new(nz * or0 * oc0 * 2 * std::mem::size_of::<f32>())?;

            // Forward: `level`-deep db5 decomposition (rows pass then cols pass),
            // each band rounded to f32, vertical band damped.
            let (mut r, mut c) = (nx, ncol);
            for _ in 0..level {
                let or = (r + 9) / 2;
                let oc = (c + 9) / 2;
                // Rows pass (last axis): approx[nz,r,c] → cols_a, cols_d [nz,r,oc].
                let cols_a = DevBuf::new(nz * r * oc * f64sz)?;
                let cols_d = DevBuf::new(nz * r * oc * f64sz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_dwt_rows(
                            approx.ptr, cols_a.ptr, cols_d.ptr, nz, r, c, null,
                        )
                    },
                    "fw_dwt_rows",
                )?;
                // Cols pass (middle axis): cols_a → ca,ch; cols_d → cv,cd [nz,or,oc].
                let ca = DevBuf::new(nz * or * oc * f64sz)?;
                let ch = DevBuf::new(nz * or * oc * f64sz)?;
                let cv = DevBuf::new(nz * or * oc * f64sz)?;
                let cd = DevBuf::new(nz * or * oc * f64sz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_dwt_cols(cols_a.ptr, ca.ptr, ch.ptr, nz, r, oc, null)
                    },
                    "fw_dwt_cols(approx)",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_dwt_cols(cols_d.ptr, cv.ptr, cd.ptr, nz, r, oc, null)
                    },
                    "fw_dwt_cols(detail)",
                )?;
                // Round every band to f32 (tomopy band quantization).
                let n_band = nz * or * oc;
                ck(
                    unsafe { ffi::tomoxide_fw_round(ca.ptr, n_band, null) },
                    "fw_round(ca)",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fw_round(ch.ptr, n_band, null) },
                    "fw_round(ch)",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fw_round(cv.ptr, n_band, null) },
                    "fw_round(cv)",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fw_round(cd.ptr, n_band, null) },
                    "fw_round(cd)",
                )?;
                // Damp the vertical-detail band cv along axis 0 (my=or, mx=oc):
                // real(ifft(fft(col) · D)), D = ifftshift(damp).
                let d = DevBuf::from_host_f64(&fw_damp_vector(or, sigma))?;
                ck(
                    unsafe { ffi::tomoxide_fw_damp_gather(cv.ptr, cplx.ptr, nz, or, oc, null) },
                    "fw_damp_gather",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fft_1d(cplx.ptr, or, nz * oc, 0) },
                    "fw_damp_fft_fwd",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fw_damp_apply(cplx.ptr, d.ptr, nz, or, oc, null) },
                    "fw_damp_apply",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fft_1d(cplx.ptr, or, nz * oc, 1) },
                    "fw_damp_fft_inv",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fw_damp_scatter(cplx.ptr, cv.ptr, nz, or, oc, null) },
                    "fw_damp_scatter",
                )?;

                chs.push(ch);
                cvs.push(cv);
                cds.push(cd);
                dims.push((or, oc));
                approx = ca; // running approximation for the next level
                r = or;
                c = oc;
            }

            // Inverse: crop the running approximation to each level's band shape,
            // then idwt2 (cols pass then rows pass) with the damped details.
            let mut sli = approx;
            let (mut sr, mut sc) = (r, c);
            for n in (0..level).rev() {
                let (or, oc) = dims[n];
                let cropped = DevBuf::new(nz * or * oc * f64sz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_crop(sli.ptr, cropped.ptr, nz, sr, sc, or, oc, null)
                    },
                    "fw_crop",
                )?;
                // idwt2 cols pass (middle axis): combine (ca,ch) and (cv,cd).
                let rr = 2 * or + 2 - 10;
                let cols_a = DevBuf::new(nz * rr * oc * f64sz)?;
                let cols_d = DevBuf::new(nz * rr * oc * f64sz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_idwt_cols(
                            cropped.ptr,
                            chs[n].ptr,
                            cols_a.ptr,
                            nz,
                            or,
                            oc,
                            null,
                        )
                    },
                    "fw_idwt_cols(approx)",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_idwt_cols(
                            cvs[n].ptr, cds[n].ptr, cols_d.ptr, nz, or, oc, null,
                        )
                    },
                    "fw_idwt_cols(detail)",
                )?;
                // idwt2 rows pass (last axis): combine the two column results.
                let rc_ = 2 * oc + 2 - 10;
                let out = DevBuf::new(nz * rr * rc_ * f64sz)?;
                ck(
                    unsafe {
                        ffi::tomoxide_fw_idwt_rows(
                            cols_a.ptr, cols_d.ptr, out.ptr, nz, rr, oc, null,
                        )
                    },
                    "fw_idwt_rows",
                )?;
                sli = out;
                sr = rr;
                sc = rc_;
            }

            // Crop back to the sinogram region → write f32 into `ptr` in place.
            ck(
                unsafe {
                    ffi::tomoxide_fw_final(sli.ptr, ptr, nz, nproj, ncol, sr, sc, xshift, null)
                },
                "fw_final",
            )?;
            Ok(())
        }

        /// `_detect_stripe` + `binary_dilation` for a per-column `listfact`
        /// `[nz, nc]`, writing the dilated mask. `border_zero` protects the two
        /// outer columns each side (the `_rs_dead` rule); `_rs_large` passes
        /// `false`.
        fn vo_detect_mask(
            &self,
            listfact: &DevBuf,
            mask: &DevBuf,
            nz: usize,
            snr: f32,
            border_zero: bool,
            sc: &VoScratch,
        ) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let nc = self.ncols;
            let (sorted, rawmask) = (&sc.detsort, &sc.detraw);
            ck(
                unsafe { ffi::tomoxide_vo_slicesort(listfact.ptr, sorted.ptr, nz, nc, 0, null) },
                "vo_slicesort",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_vo_detect_rawmask(
                        listfact.ptr,
                        sorted.ptr,
                        rawmask.ptr,
                        nz,
                        nc,
                        snr,
                        null,
                    )
                },
                "vo_detect_rawmask",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_vo_dilate(
                        rawmask.ptr,
                        mask.ptr,
                        nz,
                        nc,
                        if border_zero { 1 } else { 0 },
                        null,
                    )
                },
                "vo_dilate",
            )?;
            Ok(())
        }

        /// `_rs_large` (Vo algorithm 5) on `s [nz,nrow,nc]` with `norm=true`:
        /// replace detected large-stripe columns with the rank-smoothed profile,
        /// normalising by the per-column intensity factor first. Writes the result
        /// into `sc.rl_out` (the caller's `dead_out`). `s` may alias `sc.big_a`;
        /// it is only read (never written) here, so the caller may reuse it after.
        fn vo_rs_large(
            &self,
            s: &DevBuf,
            nz: usize,
            snr: f32,
            size: usize,
            drop_ratio: f32,
            sc: &VoScratch,
        ) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let (nrow, nc) = (self.nproj, self.ncols);
            let dr = drop_ratio.clamp(0.0, 0.8) as f64;
            let ndrop = (0.5 * dr * nrow as f64) as usize;

            // sinosort = sort each column ascending (perm unused here).
            let sinosort = &sc.rl_sort;
            ck(
                unsafe {
                    ffi::tomoxide_vo_colsort(s.ptr, sinosort.ptr, null, nz, nrow, nc, 1, null)
                },
                "vo_colsort(sinosort)",
            )?;
            // sinosmooth = per-row median along columns.
            let sinosmooth = &sc.rl_smooth;
            ck(
                unsafe {
                    ffi::tomoxide_vo_median_axis1(
                        sinosort.ptr,
                        sinosmooth.ptr,
                        nz,
                        nrow,
                        nc,
                        size,
                        null,
                    )
                },
                "vo_median(sinosmooth)",
            )?;
            // Per-column intensity factor (f64 for normalise, f32 for detect).
            ck(
                unsafe {
                    ffi::tomoxide_vo_rs_large_listfact(
                        sinosort.ptr,
                        sinosmooth.ptr,
                        sc.lf64.ptr,
                        sc.lf32.ptr,
                        nz,
                        nrow,
                        nc,
                        ndrop,
                        null,
                    )
                },
                "vo_rs_large_listfact",
            )?;
            // Mask (no border protection in _rs_large). `sinosort`/`rl_sort` is
            // now free; it is reused as `sortdummy` below.
            self.vo_detect_mask(&sc.lf32, &sc.mask_large, nz, snr, false, sc)?;
            // Normalised result, written straight into `rl_out`. colsort reads it
            // (without modifying it) for the permutation, then scatter_masked
            // overwrites only the masked columns in place — no seeding copy.
            let out = &sc.rl_out;
            ck(
                unsafe {
                    ffi::tomoxide_vo_normalize(s.ptr, sc.lf64.ptr, out.ptr, nz, nrow, nc, null)
                },
                "vo_normalize",
            )?;
            // Sort the normalised copy for its permutation (sorted values unused,
            // dumped into `rl_sort` which `sinosort` has finished with).
            ck(
                unsafe {
                    ffi::tomoxide_vo_colsort(
                        out.ptr,
                        sc.rl_sort.ptr,
                        sc.perm2.ptr,
                        nz,
                        nrow,
                        nc,
                        1,
                        null,
                    )
                },
                "vo_colsort(out)",
            )?;
            // Overwrite masked columns of `out` with the smoothed profile.
            ck(
                unsafe {
                    ffi::tomoxide_vo_scatter_masked(
                        sc.perm2.ptr,
                        sinosmooth.ptr,
                        sc.mask_large.ptr,
                        out.ptr,
                        nz,
                        nrow,
                        nc,
                        null,
                    )
                },
                "vo_scatter_masked",
            )?;
            Ok(())
        }

        /// Vo all-stripe removal on the device f32 sinogram `ptr [nz,nproj,ncol]`,
        /// in place: `_rs_dead` (uniform-smooth → per-column L1 diff → median →
        /// detect+dilate → border-protect → bilinear dead-column fill →
        /// `_rs_large`) followed by `_rs_sort` (column sort → cross-column median
        /// → unsort). Mirrors `stripe::remove_all_stripe` for all `nz` at once;
        /// correlation parity with the CPU golden.
        fn vo_on_device(
            &self,
            ptr: *mut c_void,
            nz: usize,
            snr: f32,
            la_size: usize,
            sm_size: usize,
            sc: &VoScratch,
        ) -> Result<()> {
            let null = std::ptr::null_mut::<c_void>();
            let (nrow, nc) = (self.nproj, self.ncols);
            // Matches the CPU guard in `remove_all_stripe`.
            if nrow < 2 || nz == 0 || nc < 4 || la_size == 0 || sm_size == 0 {
                return Ok(());
            }

            // ---- _rs_dead ----
            // sinosmooth = uniform_filter1d along the projection axis (size 10).
            let smooth = &sc.big_a;
            ck(
                unsafe { ffi::tomoxide_vo_uniform_axis0(ptr, smooth.ptr, nz, nrow, nc, 10, null) },
                "vo_uniform_axis0",
            )?;
            // listdiff[z,c] = sum_r |sino - smooth|.
            ck(
                unsafe {
                    ffi::tomoxide_vo_absdiff_colsum(
                        ptr,
                        smooth.ptr,
                        sc.listdiff.ptr,
                        nz,
                        nrow,
                        nc,
                        null,
                    )
                },
                "vo_absdiff_colsum",
            )?;
            // `smooth`/`big_a` is now free; it is reused as `work` then `sortedv`.
            // listdiffbck = 1-D median of listdiff over columns (window la_size).
            ck(
                unsafe {
                    ffi::tomoxide_vo_median_axis1(
                        sc.listdiff.ptr,
                        sc.listdiffbck.ptr,
                        nz,
                        1,
                        nc,
                        la_size,
                        null,
                    )
                },
                "vo_median(listdiffbck)",
            )?;
            // listfact = listdiff / listdiffbck.
            let cols = nz * nc;
            ck(
                unsafe {
                    ffi::tomoxide_vo_ratio(
                        sc.listdiff.ptr,
                        sc.listdiffbck.ptr,
                        sc.listfact.ptr,
                        cols,
                        null,
                    )
                },
                "vo_ratio(listfact)",
            )?;
            // Dead-column mask with border protection.
            self.vo_detect_mask(&sc.listfact, &sc.mask_dead, nz, snr, true, sc)?;
            // Good-column lists, then bilinear fill of the dead columns.
            ck(
                unsafe {
                    ffi::tomoxide_vo_build_goodx(
                        sc.mask_dead.ptr,
                        sc.goodx.ptr,
                        sc.goodcount.ptr,
                        nz,
                        nc,
                        null,
                    )
                },
                "vo_build_goodx",
            )?;
            // `work` (reusing `big_a`) is written in full by interp_fill (good
            // columns copied from `ptr`, dead columns interpolated) — no seed copy.
            let work = &sc.big_a;
            ck(
                unsafe {
                    ffi::tomoxide_vo_interp_fill(
                        ptr,
                        work.ptr,
                        sc.mask_dead.ptr,
                        sc.goodx.ptr,
                        sc.goodcount.ptr,
                        nz,
                        nrow,
                        nc,
                        null,
                    )
                },
                "vo_interp_fill",
            )?;
            // Residual large-stripe pass (VoAll always runs it, norm=True). Reads
            // `work` only; result lands in `sc.rl_out`.
            self.vo_rs_large(work, nz, snr, la_size, 0.1, sc)?;
            let dead_out = &sc.rl_out;

            // ---- _rs_sort (dim=1) ----
            // Sort each column ascending, keeping the permutation. `work`/`big_a`
            // is free now (rs_large only read it), so reuse it for `sortedv`.
            let sortedv = &sc.big_a;
            ck(
                unsafe {
                    ffi::tomoxide_vo_colsort(
                        dead_out.ptr,
                        sortedv.ptr,
                        sc.perm.ptr,
                        nz,
                        nrow,
                        nc,
                        1,
                        null,
                    )
                },
                "vo_colsort(rs_sort)",
            )?;
            // Smooth the sorted profiles across columns (window sm_size).
            let smoothed = &sc.big_b;
            ck(
                unsafe {
                    ffi::tomoxide_vo_median_axis1(
                        sortedv.ptr,
                        smoothed.ptr,
                        nz,
                        nrow,
                        nc,
                        sm_size,
                        null,
                    )
                },
                "vo_median(rs_sort)",
            )?;
            // Unsort back into the original projection order, in place into `ptr`.
            ck(
                unsafe {
                    ffi::tomoxide_vo_unsort_scatter(
                        sc.perm.ptr,
                        smoothed.ptr,
                        ptr,
                        nz,
                        nrow,
                        nc,
                        null,
                    )
                },
                "vo_unsort_scatter",
            )?;
            Ok(())
        }
    }

    /// Download an `[nz, n, n]` f32 volume from `src` through the handle's pinned
    /// staging buffer and move it into an owned [`Volume`] for the writer thread.
    ///
    /// The destination being page-locked is what matters: a D2H into pageable
    /// host memory is driver-staged at ~⅓ the PCIe rate (and is synchronous, so
    /// it cannot overlap kernels), whereas the pinned copy runs at full
    /// bandwidth. The volume must then move into an owned `Send` buffer so the
    /// pinned staging can be reused by the next chunk. A fresh allocation for
    /// that buffer pays ~190 ms of first-touch page-faults on a 536 MB chunk, so
    /// `pool` supplies a warm buffer recycled from the writer (see
    /// `give_reuse_buffer`); the copy into it is ~34 ms. The pool is empty for
    /// the first few chunks (nothing returned yet), which fall back to a fresh
    /// allocation.
    fn download_volume(
        src: &DevBuf,
        pin: &mut PinnedBuf<f32>,
        pool: &mut Vec<Vec<f32>>,
        nz: usize,
        n: usize,
    ) -> Result<Volume<f32>> {
        let count = nz * n * n;
        src.to_host_f32(&mut pin.as_mut_slice()[..count])?;
        // Reuse a warm buffer from the writer if one is available, else allocate.
        let mut host = pool.pop().unwrap_or_default();
        host.resize(count, 0.0);
        host.copy_from_slice(&pin.as_slice()[..count]);
        Ok(Volume::new(
            Array3::from_shape_vec((nz, n, n), host).expect("nz*n*n volume length matches shape"),
        ))
    }

    impl CudaFbpStream {
        /// Shared back half of both streaming entry points. `self.sino` already
        /// holds the chunk's sinogram for the valid `nz` rows (f16-cast when
        /// `self.f16`; the tail zeroed by the caller when `nz < max_nz`). Builds
        /// and uploads the per-chunk filter weights, then runs pad → cuFFT filter
        /// → crop → back-project at the handle's fixed `max_nz` batch and downloads
        /// the `[nz, n, n]` volume.
        fn finish_recon(&mut self, nz: usize, geom: &Geometry) -> Result<Volume<f32>> {
            let (nproj, ncols) = (self.nproj, self.ncols);
            let w_host = build_filter_w(&self.filter, geom, nz, ncols, self.pad);
            let null = std::ptr::null_mut::<c_void>();
            let partial = nz < self.max_nz;
            // `w` is the only buffer `finish_recon` fills partially; zero its tail on
            // a partial chunk so the fixed-batch cuFFT sees zeros there.
            if partial {
                ck(
                    unsafe { ffi::tomoxide_cuda_memset(self.w.ptr, 0, self.w.bytes) },
                    "memset w",
                )?;
            }
            if self.f16 {
                self.w.copy_from_host_f16(&w_host)?;
            } else {
                self.w.copy_from_host_f32(&w_host)?;
            }
            // pad → cuFFT filter → crop → back-project, all at the handle's `max_nz`
            // batch. `cfunc_linerec` accumulates into `f`, so zero it each chunk.
            let m = self.max_nz;
            let (pad, ps, n) = (self.pad, self.pad_side, self.n);
            if self.f16 {
                ck(
                    unsafe {
                        ffi::tomoxide_pad_fp16(
                            self.sino.ptr,
                            self.gpad.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "pad_fp16",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_filter_fp16_apply(
                            self.filt,
                            self.gpad.ptr,
                            self.w.ptr,
                            self.wang.from(0),
                            null,
                        )
                    },
                    "filter_fp16_apply",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_crop_fp16(
                            self.gpad.ptr,
                            self.gf.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "crop_fp16",
                )?;
                if self.fourier {
                    // f16 Fourierrec tail: pack pairs → `cfunc_fourierrec` (f16) →
                    // unpack, mirroring the f32 fourier branch and
                    // `analytic_fourierrec_f16` at the handle's `max_nz/2`-pair batch.
                    let gc = self.gc.as_ref().expect("fourier path has gc");
                    let fc = self.fc.as_ref().expect("fourier path has fc");
                    ck(
                        unsafe {
                            ffi::tomoxide_pack_pairs_fp16(
                                self.gf.ptr,
                                gc.ptr,
                                m,
                                nproj,
                                ncols,
                                null,
                            )
                        },
                        "pack_fp16",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_fourierrec_fp16_backproject(
                                self.frec, fc.ptr, gc.ptr, null,
                            )
                        },
                        "fourierrec_fp16_backproject",
                    )?;
                    ck(
                        unsafe { ffi::tomoxide_unpack_pairs_fp16(fc.ptr, self.f.ptr, m, n, null) },
                        "unpack_fp16",
                    )?;
                } else {
                    ck(
                        unsafe { ffi::tomoxide_cuda_memset(self.f.ptr, 0, self.f.bytes) },
                        "memset f f16",
                    )?;
                    unsafe {
                        ck(
                            ffi::tomoxide_linerec_fp16_backproject(
                                self.lrec,
                                self.f.ptr,
                                self.gf.ptr,
                                self.theta.ptr as *const f32,
                                std::f32::consts::FRAC_PI_2,
                                (self.n / 2) as f32, // centred sinogram: axis = n/2
                                std::f32::consts::PI / nproj as f32, // FBP dθ weight
                                0,
                                self.max_nz as i32, // parallel: rh == the handle's nz
                                null,
                            ),
                            "linerec_fp16_backproject",
                        )?;
                    }
                }
                // Cast the f16 volume to f32 on the GPU, then D2H f32 (no host widen).
                let f_f32 = self.f_f32.as_ref().expect("f16 path has f_f32");
                ck(
                    unsafe {
                        ffi::tomoxide_cast_f16_to_f32(self.f.ptr, f_f32.ptr, nz * n * n, null)
                    },
                    "cast f16->f32 vol",
                )?;
                ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
                download_volume(f_f32, &mut self.out_pinned, &mut self.reuse_pool, nz, n)
            } else if self.lprec.is_some() {
                // Device-resident log-polar (f32): same pad → filter → crop as the
                // FBP tail produces the filtered sinogram in `gf`; the held
                // `LpRecDev` runtime (grids built once, reused across chunks) then
                // does spline prefilter → per-span gather/FFT/scatter into `f`.
                ck(
                    unsafe {
                        ffi::tomoxide_pad(
                            self.sino.ptr,
                            self.gpad.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "pad",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_filter_apply(
                            self.filt,
                            self.gpad.ptr,
                            self.w.ptr,
                            self.wang.from(0),
                            null,
                        )
                    },
                    "filter_apply",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_crop(
                            self.gpad.ptr,
                            self.gf.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "crop",
                )?;
                // The scatter accumulates over spans, so zero the output first.
                ck(
                    unsafe { ffi::tomoxide_cuda_memset(self.f.ptr, 0, self.f.bytes) },
                    "memset f",
                )?;
                let lp = self.lprec.as_ref().expect("lprec path has grids");
                let flc = self.flc.as_ref().expect("lprec path has flc");
                lp.run(self.gf.ptr, flc.ptr, self.f.ptr, nz, nproj, n)?;
                ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
                download_volume(&self.f, &mut self.out_pinned, &mut self.reuse_pool, nz, n)
            } else if self.fourier {
                // Device-resident Fourierrec (f32): same pad → filter → crop as the
                // FBP tail, then pack pairs → `cfunc_fourierrec` → unpack, mirroring
                // `analytic_fourierrec` but at the handle's fixed `max_nz` batch
                // (the `max_nz/2`-pair handle reuses the cuFFT plans across chunks).
                let gc = self.gc.as_ref().expect("fourier path has gc");
                let fc = self.fc.as_ref().expect("fourier path has fc");
                ck(
                    unsafe {
                        ffi::tomoxide_pad(
                            self.sino.ptr,
                            self.gpad.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "pad",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_filter_apply(
                            self.filt,
                            self.gpad.ptr,
                            self.w.ptr,
                            self.wang.from(0),
                            null,
                        )
                    },
                    "filter_apply",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_crop(
                            self.gpad.ptr,
                            self.gf.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "crop",
                )?;
                ck(
                    unsafe { ffi::tomoxide_pack_pairs(self.gf.ptr, gc.ptr, m, nproj, ncols, null) },
                    "pack",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_fourierrec_backproject(self.frec, fc.ptr, gc.ptr, null)
                    },
                    "fourierrec_backproject",
                )?;
                ck(
                    unsafe { ffi::tomoxide_unpack_pairs(fc.ptr, self.f.ptr, m, n, null) },
                    "unpack",
                )?;
                ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
                download_volume(&self.f, &mut self.out_pinned, &mut self.reuse_pool, nz, n)
            } else {
                ck(
                    unsafe {
                        ffi::tomoxide_pad(
                            self.sino.ptr,
                            self.gpad.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "pad",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_filter_apply(
                            self.filt,
                            self.gpad.ptr,
                            self.w.ptr,
                            self.wang.from(0),
                            null,
                        )
                    },
                    "filter_apply",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_crop(
                            self.gpad.ptr,
                            self.gf.ptr,
                            m,
                            nproj,
                            ncols,
                            pad,
                            ps,
                            null,
                        )
                    },
                    "crop",
                )?;
                ck(
                    unsafe { ffi::tomoxide_cuda_memset(self.f.ptr, 0, self.f.bytes) },
                    "memset f",
                )?;
                unsafe {
                    ck(
                        ffi::tomoxide_linerec_backproject(
                            self.lrec,
                            self.f.ptr,
                            self.gf.ptr,
                            self.theta.ptr as *const f32,
                            std::f32::consts::FRAC_PI_2,
                            (self.n / 2) as f32, // centred sinogram: axis = n/2
                            std::f32::consts::PI / nproj as f32, // FBP dθ weight
                            0,
                            self.max_nz as i32, // parallel: rh == the handle's nz
                            null,
                        ),
                        "linerec_backproject",
                    )?;
                }
                ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
                download_volume(&self.f, &mut self.out_pinned, &mut self.reuse_pool, nz, n)
            }
        }
    }

    /// State for one double-buffer slot of the async FBP pipeline: its own stream,
    /// device buffers sized to the largest chunk, pinned host staging for the
    /// sino-in / filter-weight / volume-out copies, and the per-chunk `cfunc_*`
    /// handles plus the chunk index currently in flight (released on drain).
    struct FbpSlot {
        stream: Stream,
        sino: DevBuf,
        gpad: DevBuf,
        gf: DevBuf,
        f: DevBuf,
        w: DevBuf,
        pin_in: PinnedBuf,
        pin_w: PinnedBuf,
        pin_out: PinnedBuf,
        inflight: Option<usize>,
        filt: Option<Handle>,
        lrec: Option<Handle>,
    }

    /// Asynchronous, double-buffered Fbp/Linerec back-projection over `chunks`
    /// (each `(z0, len)`, `len ≥ 2`), implementing the tomocupy JSR 2023 (Fig. 1)
    /// overlap: while chunk *k* computes on the GPU, chunk *k+1* is being uploaded
    /// (H2D) and chunk *k−1* downloaded (D2H). Two slots (`k % 2`) ping-pong; each
    /// slot's whole `H2D → pad → filter → crop → linerec → D2H` sequence runs on
    /// its own stream (ordering the data dependency), and the two streams plus
    /// pinned host staging let the copy engines and the SMs run concurrently.
    /// Numerically equivalent to [`analytic_fbp_chunk`] per chunk, so the result
    /// matches the sequential tiled path to the single-precision FFT floor.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fbp_pipeline(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        chunks: &[(usize, usize)],
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let fsz = std::mem::size_of::<f32>();
        let nfreq2 = (pad / 2 + 1) * 2;
        let maxlen = chunks.iter().map(|&(_, l)| l).max().unwrap_or(0);
        if maxlen == 0 {
            return Ok(());
        }
        // theta is read-only and shared by both streams — upload once.
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let wang = DevAngleWeights::upload(theta, Beam::Parallel)?;

        let mut slots: Vec<FbpSlot> = Vec::with_capacity(2);
        for _ in 0..2 {
            slots.push(FbpSlot {
                stream: Stream::new()?,
                sino: DevBuf::new(maxlen * nproj * ncols * fsz)?,
                gpad: DevBuf::new(maxlen * nproj * pad * fsz)?,
                gf: DevBuf::new(maxlen * nproj * ncols * fsz)?,
                f: DevBuf::new(maxlen * n * n * fsz)?,
                w: DevBuf::new(maxlen * nfreq2 * fsz)?,
                pin_in: PinnedBuf::new(maxlen * nproj * ncols)?,
                pin_w: PinnedBuf::new(maxlen * nfreq2)?,
                pin_out: PinnedBuf::new(maxlen * n * n)?,
                inflight: None,
                filt: None,
                lrec: None,
            });
        }

        for k in 0..chunks.len() {
            let s = k % 2;
            // Drain the chunk that previously held this slot (k−2): wait for its
            // stream, free its handles, copy its downloaded volume out — then the
            // buffers are free to reuse.
            if let Some(ci) = slots[s].inflight.take() {
                drain_fbp_slot(&mut slots[s], ci, chunks, n, out)?;
            }

            let (z0, len) = chunks[k];
            let st = slots[s].stream.ptr;
            // Stage host inputs into this slot's pinned buffers (host→host).
            slots[s].pin_in.as_mut_slice()[..len * nproj * ncols]
                .copy_from_slice(&raw[z0 * nproj * ncols..(z0 + len) * nproj * ncols]);
            slots[s].pin_w.as_mut_slice()[..len * nfreq2]
                .copy_from_slice(&w[z0 * nfreq2..(z0 + len) * nfreq2]);

            // Async H2D, then the kernel chain, then async D2H — all ordered on the
            // slot's stream (intra-chunk dependency); cross-chunk overlap comes from
            // the other slot running on its own stream.
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_h2d_async(
                        slots[s].sino.ptr,
                        slots[s].pin_in.ptr,
                        len * nproj * ncols * fsz,
                        st,
                    )
                },
                "h2d sino",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_h2d_async(
                        slots[s].w.ptr,
                        slots[s].pin_w.ptr,
                        len * nfreq2 * fsz,
                        st,
                    )
                },
                "h2d w",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_pad(
                        slots[s].sino.ptr,
                        slots[s].gpad.ptr,
                        len,
                        nproj,
                        ncols,
                        pad,
                        pad_side,
                        st,
                    )
                },
                "pad",
            )?;
            let filt = slots[s]
                .filt
                .insert(Handle::new(
                    unsafe { ffi::tomoxide_filter_new(nproj, len, pad) },
                    ffi::tomoxide_filter_free,
                    "cfunc_filter",
                )?)
                .ptr;
            ck(
                unsafe {
                    ffi::tomoxide_filter_apply(
                        filt,
                        slots[s].gpad.ptr,
                        slots[s].w.ptr,
                        wang.from(0),
                        st,
                    )
                },
                "filter_apply",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_crop(
                        slots[s].gpad.ptr,
                        slots[s].gf.ptr,
                        len,
                        nproj,
                        ncols,
                        pad,
                        pad_side,
                        st,
                    )
                },
                "crop",
            )?;
            // linerec accumulates into `f`, so zero it first (on the stream).
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memset_async(slots[s].f.ptr, 0, len * n * n * fsz, st)
                },
                "memset f",
            )?;
            let lrec = slots[s]
                .lrec
                .insert(Handle::new(
                    unsafe { ffi::tomoxide_linerec_new(nproj, len, n, nproj, len) },
                    ffi::tomoxide_linerec_free,
                    "cfunc_linerec",
                )?)
                .ptr;
            unsafe {
                ck(
                    ffi::tomoxide_linerec_backproject(
                        lrec,
                        slots[s].f.ptr,
                        slots[s].gf.ptr,
                        theta_dev.ptr as *const f32,
                        std::f32::consts::FRAC_PI_2,
                        (n / 2) as f32, // centred sinogram: axis = n/2
                        std::f32::consts::PI / nproj as f32, // FBP dθ weight
                        0,
                        len as i32, // parallel: rh == the chunk's nz
                        st,
                    ),
                    "linerec_backproject",
                )?;
            }
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_d2h_async(
                        slots[s].pin_out.ptr,
                        slots[s].f.ptr,
                        len * n * n * fsz,
                        st,
                    )
                },
                "d2h vol",
            )?;
            slots[s].inflight = Some(k);
        }

        // Drain the last (≤2) in-flight chunks.
        for slot in &mut slots {
            if let Some(ci) = slot.inflight.take() {
                drain_fbp_slot(slot, ci, chunks, n, out)?;
            }
        }
        Ok(())
    }

    /// Finish the chunk in flight on `slot`: wait for its stream, free its
    /// per-chunk `cfunc_*` handles, and copy its downloaded volume from pinned
    /// host memory into `out` at the chunk's z-range.
    fn drain_fbp_slot(
        slot: &mut FbpSlot,
        ci: usize,
        chunks: &[(usize, usize)],
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        slot.stream.sync()?;
        slot.filt = None;
        slot.lrec = None;
        let (z0, len) = chunks[ci];
        out[z0 * n * n..(z0 + len) * n * n]
            .copy_from_slice(&slot.pin_out.as_slice()[..len * n * n]);
        Ok(())
    }

    /// Memory-safe driver for the fused Fbp/Linerec path: split the z-stack into
    /// tiles sized by [`fbp_tile_z`] (free device memory + the 32-bit index
    /// ceiling) and run [`analytic_fbp_chunk`] on each, writing its rows of `out`.
    /// When the whole stack already fits in one tile this is a single chunk call
    /// (numerically identical to the un-streamed path). When it tiles, the cuFFT
    /// filter batch becomes the tile size, so — like the multi-GPU split — the
    /// result shifts at the single-precision FFT floor (~1e-7) and, since the
    /// tile size tracks free device memory, is not bit-reproducible across hosts
    /// with different free memory. The current device must already be selected.
    /// Writes the volume `[nz, n, n]` to `out`.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fbp_stream(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        out: &mut [f32],
    ) -> Result<()> {
        // Whole stack fits in one tile at the full memory budget → no tiling and
        // no pipeline; one chunk, byte-identical to the un-streamed path.
        let tile_full = fbp_tile_z(nproj, ncols, n, pad, device_free_bytes(), false).min(nz.max(1));
        if tile_full >= nz {
            return analytic_fbp_chunk(raw, w, theta, nz, nproj, ncols, n, pad, pad_side, out);
        }
        // Tiling is needed. Size chunks so TWO are resident (half the memory
        // budget) and run them through the async H2D∥compute∥D2H pipeline.
        let tile = fbp_tile_z(nproj, ncols, n, pad, device_free_bytes() / 2, false).min(nz.max(1));
        let chunks = even_z_chunks(nz, nz.div_ceil(tile));
        analytic_fbp_pipeline(raw, w, theta, &chunks, nproj, ncols, n, pad, pad_side, out)
    }

    /// f16 counterpart of [`FbpSlot`]: half device + pinned buffers. `theta` is
    /// shared (uploaded once) and stays f32, so it is not a slot field.
    struct FbpSlotF16 {
        stream: Stream,
        sino: DevBuf,
        gpad: DevBuf,
        gf: DevBuf,
        f: DevBuf,
        w: DevBuf,
        pin_in: PinnedBuf<half::f16>,
        pin_w: PinnedBuf<half::f16>,
        pin_out: PinnedBuf<half::f16>,
        inflight: Option<usize>,
        filt: Option<Handle>,
        lrec: Option<Handle>,
    }

    /// Half-precision counterpart of [`analytic_fbp_pipeline`]. Same double-
    /// buffered H2D∥compute∥D2H overlap, but device/pinned buffers are `f16` and
    /// the per-chunk host staging *converts* (f32→f16 into the pinned input, and
    /// f16→f32 out of the pinned output on drain). Those conversions — the single
    /// largest host cost of the f16 path — run on CPU worker threads while a
    /// previous chunk's kernels run on the GPU, so together with the halved
    /// transfers they are hidden behind compute. Numerically equal per chunk to
    /// [`analytic_fbp_chunk_f16`] (correlation vs f32, not bit-exact).
    #[allow(clippy::too_many_arguments)]
    fn analytic_fbp_pipeline_f16(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        chunks: &[(usize, usize)],
        nz_total: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
    ) -> Result<Vec<f32>> {
        let hsz = std::mem::size_of::<half::f16>();
        let nfreq2 = (pad / 2 + 1) * 2;
        let maxlen = chunks.iter().map(|&(_, l)| l).max().unwrap_or(0);
        if maxlen == 0 {
            return Ok(Vec::new());
        }
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let wang = DevAngleWeights::upload(theta, Beam::Parallel)?;

        let mut slots: Vec<FbpSlotF16> = Vec::with_capacity(2);
        for _ in 0..2 {
            slots.push(FbpSlotF16 {
                stream: Stream::new()?,
                sino: DevBuf::new(maxlen * nproj * ncols * hsz)?,
                gpad: DevBuf::new(maxlen * nproj * pad * hsz)?,
                gf: DevBuf::new(maxlen * nproj * ncols * hsz)?,
                f: DevBuf::new(maxlen * n * n * hsz)?,
                w: DevBuf::new(maxlen * nfreq2 * hsz)?,
                pin_in: PinnedBuf::new(maxlen * nproj * ncols)?,
                pin_w: PinnedBuf::new(maxlen * nfreq2)?,
                pin_out: PinnedBuf::new(maxlen * n * n)?,
                inflight: None,
                filt: None,
                lrec: None,
            });
        }

        let mut out = vec![0.0f32; nz_total * n * n];

        for k in 0..chunks.len() {
            let s = k % 2;
            if let Some(ci) = slots[s].inflight.take() {
                drain_fbp_slot_f16(&mut slots[s], ci, chunks, n, &mut out)?;
            }

            let (z0, len) = chunks[k];
            let st = slots[s].stream.ptr;
            // Stage host inputs into pinned buffers, converting f32→f16 in
            // parallel. This runs while the other slot's chunk computes on the GPU.
            {
                let src = &raw[z0 * nproj * ncols..(z0 + len) * nproj * ncols];
                slots[s].pin_in.as_mut_slice()[..len * nproj * ncols]
                    .par_iter_mut()
                    .zip(src.par_iter())
                    .for_each(|(d, &x)| *d = half::f16::from_f32(x));
                let srcw = &w[z0 * nfreq2..(z0 + len) * nfreq2];
                slots[s].pin_w.as_mut_slice()[..len * nfreq2]
                    .par_iter_mut()
                    .zip(srcw.par_iter())
                    .for_each(|(d, &x)| *d = half::f16::from_f32(x));
            }

            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_h2d_async(
                        slots[s].sino.ptr,
                        slots[s].pin_in.ptr,
                        len * nproj * ncols * hsz,
                        st,
                    )
                },
                "h2d sino f16",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_h2d_async(
                        slots[s].w.ptr,
                        slots[s].pin_w.ptr,
                        len * nfreq2 * hsz,
                        st,
                    )
                },
                "h2d w f16",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_pad_fp16(
                        slots[s].sino.ptr,
                        slots[s].gpad.ptr,
                        len,
                        nproj,
                        ncols,
                        pad,
                        pad_side,
                        st,
                    )
                },
                "pad_fp16",
            )?;
            let filt = slots[s]
                .filt
                .insert(Handle::new(
                    unsafe { ffi::tomoxide_filter_fp16_new(nproj, len, pad) },
                    ffi::tomoxide_filter_fp16_free,
                    "cfunc_filter (f16)",
                )?)
                .ptr;
            ck(
                unsafe {
                    ffi::tomoxide_filter_fp16_apply(
                        filt,
                        slots[s].gpad.ptr,
                        slots[s].w.ptr,
                        wang.from(0),
                        st,
                    )
                },
                "filter_fp16_apply",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_crop_fp16(
                        slots[s].gpad.ptr,
                        slots[s].gf.ptr,
                        len,
                        nproj,
                        ncols,
                        pad,
                        pad_side,
                        st,
                    )
                },
                "crop_fp16",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memset_async(slots[s].f.ptr, 0, len * n * n * hsz, st)
                },
                "memset f f16",
            )?;
            let lrec = slots[s]
                .lrec
                .insert(Handle::new(
                    unsafe { ffi::tomoxide_linerec_fp16_new(nproj, len, n, nproj, len) },
                    ffi::tomoxide_linerec_fp16_free,
                    "cfunc_linerec (f16)",
                )?)
                .ptr;
            unsafe {
                ck(
                    ffi::tomoxide_linerec_fp16_backproject(
                        lrec,
                        slots[s].f.ptr,
                        slots[s].gf.ptr,
                        theta_dev.ptr as *const f32,
                        std::f32::consts::FRAC_PI_2,
                        (n / 2) as f32, // centred sinogram: axis = n/2
                        std::f32::consts::PI / nproj as f32, // FBP dθ weight
                        0,
                        len as i32, // parallel: rh == the chunk's nz
                        st,
                    ),
                    "linerec_fp16_backproject",
                )?;
            }
            ck(
                unsafe {
                    ffi::tomoxide_cuda_memcpy_d2h_async(
                        slots[s].pin_out.ptr,
                        slots[s].f.ptr,
                        len * n * n * hsz,
                        st,
                    )
                },
                "d2h vol f16",
            )?;
            slots[s].inflight = Some(k);
        }

        for slot in &mut slots {
            if let Some(ci) = slot.inflight.take() {
                drain_fbp_slot_f16(slot, ci, chunks, n, &mut out)?;
            }
        }
        Ok(out)
    }

    /// f16 counterpart of [`drain_fbp_slot`]: wait for the slot's stream, free its
    /// per-chunk handles, then widen its downloaded f16 volume into `out` (the
    /// f16→f32 round runs in parallel and overlaps later chunks' GPU work).
    fn drain_fbp_slot_f16(
        slot: &mut FbpSlotF16,
        ci: usize,
        chunks: &[(usize, usize)],
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        slot.stream.sync()?;
        slot.filt = None;
        slot.lrec = None;
        let (z0, len) = chunks[ci];
        out[z0 * n * n..(z0 + len) * n * n]
            .par_iter_mut()
            .zip(slot.pin_out.as_slice()[..len * n * n].par_iter())
            .for_each(|(d, &h)| *d = h.to_f32());
        Ok(())
    }

    /// f16 driver for the fused Fbp/Linerec path, mirroring [`analytic_fbp_stream`]:
    /// when the whole stack fits one tile, a single [`analytic_fbp_chunk_f16`] —
    /// the fastest path, since the GPU back-projection (memory-bandwidth bound, so
    /// already ~2× faster in half) dominates and forcing tiles would only add
    /// per-tile cuFFT-plan and pinned-allocation overhead. Only when the stack is
    /// genuinely out-of-core does it tile and run the async pipeline, which there
    /// lets f16 process a z-stack 2× larger than f32 would before tiling. The
    /// current device must be selected.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fbp_stream_f16(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
    ) -> Result<Vec<f32>> {
        // f16 elements are half the bytes of the f32 sizing `fbp_tile_z` assumes,
        // so double the budget handed to it; its 32-bit index ceiling is
        // element-count based and dtype-independent.
        let budget = device_free_bytes().saturating_mul(2);
        let tile_full = fbp_tile_z(nproj, ncols, n, pad, budget, true).min(nz.max(1));
        if tile_full >= nz {
            return analytic_fbp_chunk_f16(raw, w, theta, nz, nproj, ncols, n, pad, pad_side);
        }
        let tile = fbp_tile_z(nproj, ncols, n, pad, budget / 2, true).min(nz.max(1));
        let chunks = even_z_chunks(nz, nz.div_ceil(tile));
        analytic_fbp_pipeline_f16(raw, w, theta, &chunks, nz, nproj, ncols, n, pad, pad_side)
    }

    /// Pad → cuFFT filter → crop → pack pairs → `cfunc_fourierrec` → unpack for
    /// the whole stack on the **current** device, writing the volume `[nz, n, n]`
    /// to `out`.
    ///
    /// Single-device only, by design. tomocupy's `gather`/`wrap` kernels scatter
    /// onto the oversampled grid with `atomicAdd` (overlapping Gaussian stencils),
    /// so float accumulation order — hence the low bits of the output — is
    /// **run-to-run nondeterministic** (~1e-7 relative, single-precision floor;
    /// the result is correlation-verified against the CPU `fourierrec`, not
    /// bit-exact). Because the output is already nondeterministic and the complex
    /// slice-pairing `(s, s+nz/2)` spans the whole z-axis, a multi-GPU split would
    /// add complexity without a verifiable benefit, so it is deliberately not
    /// done. Determinizing the gather would need a pull-based rewrite (no inverse
    /// index ⇒ O(n³·nproj) per grid point) that would also break parity with the
    /// vendored kernel; out of scope for this port.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fourierrec(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let sino_dev = DevBuf::from_host_f32(raw)?;
        let w_dev = DevBuf::from_host_f32(w)?;
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let wang = DevAngleWeights::upload(theta, Beam::Parallel)?;
        let gpad = DevBuf::zeroed(nz * nproj * pad * fsz)?;
        ck(
            unsafe {
                ffi::tomoxide_pad(
                    sino_dev.ptr,
                    gpad.ptr,
                    nz,
                    nproj,
                    ncols,
                    pad,
                    pad_side,
                    null,
                )
            },
            "pad",
        )?;
        let fh = Handle::new(
            unsafe { ffi::tomoxide_filter_new(nproj, nz, pad) },
            ffi::tomoxide_filter_free,
            "cfunc_filter",
        )?;
        ck(
            unsafe { ffi::tomoxide_filter_apply(fh.ptr, gpad.ptr, w_dev.ptr, wang.from(0), null) },
            "filter_apply",
        )?;
        drop(fh);
        let gf = DevBuf::zeroed(nz * nproj * ncols * fsz)?;
        ck(
            unsafe { ffi::tomoxide_crop(gpad.ptr, gf.ptr, nz, nproj, ncols, pad, pad_side, null) },
            "crop",
        )?;
        let gc = DevBuf::zeroed(nz * nproj * ncols * fsz)?; // complex [nz/2,nproj,ncols]
        ck(
            unsafe { ffi::tomoxide_pack_pairs(gf.ptr, gc.ptr, nz, nproj, ncols, null) },
            "pack",
        )?;
        let fc = DevBuf::zeroed(nz * n * n * fsz)?; // complex [nz/2,n,n]
        let h = Handle::new(
            unsafe { ffi::tomoxide_fourierrec_new(nproj, nz / 2, n, theta_dev.ptr as *const f32) },
            ffi::tomoxide_fourierrec_free,
            "cfunc_fourierrec",
        )?;
        ck(
            unsafe { ffi::tomoxide_fourierrec_backproject(h.ptr, fc.ptr, gc.ptr, null) },
            "fourierrec_backproject",
        )?;
        drop(h);
        let vol_dev = DevBuf::zeroed(nz * n * n * fsz)?;
        ck(
            unsafe { ffi::tomoxide_unpack_pairs(fc.ptr, vol_dev.ptr, nz, n, null) },
            "unpack",
        )?;
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        vol_dev.to_host_f32(out)
    }

    /// Gaussian-USFFT half-width `m` and shape `mu` (tomocupy `EPS = 1e-3`),
    /// identical to `recon::lamino::usfft_params` so the GPU grids match the CPU
    /// golden exactly.
    fn lam_usfft_params(n: usize) -> (usize, f32) {
        let nf = n as f64;
        let neg_log_eps = -(1e-3_f64).ln();
        let mu = neg_log_eps / (2.0 * nf * nf);
        let inside = mu * neg_log_eps + (mu * nf) * (mu * nf) / 4.0;
        let m = (2.0 * nf / std::f64::consts::PI * inside.sqrt()).ceil() as usize;
        (m, mu as f32)
    }

    /// Device-resident Fourier/USFFT laminography (tomocupy `LamFourierRec`) — a
    /// full-complex GPU mirror of the CPU golden [`crate::recon::lamino::lamino`].
    /// The gridding + modulation stages run as the `tomoxide_lam_*` kernels and
    /// the FFTs reuse the device-resident `tomoxide_fft_1d/2d`, so the whole
    /// pipeline stays on the GPU. `proj` is `[nproj, deth, detw]` (projection
    /// layout, `detw == n`); returns the volume `[rh, n, n]`.
    ///
    /// Whole-volume (no streaming / no R2C-half), like the CPU port: the
    /// oversampled `(x,y)` grid `fdee2 [deth, gy, gx]` dominates VRAM, so this is
    /// bounded to grids that fit one device (≈ ≤512³ on a 16 GB card). Chunking to
    /// production scale (tomocupy's deth/ntheta/n1 streaming) is a follow-up.
    #[allow(clippy::too_many_arguments)]
    /// Streaming (chunked) Fourier/USFFT laminography, mirroring tomocupy's
    /// `BackprojLamFourierParallel` memory model: the full spectra (`p22`, `p11`)
    /// and output (`p00`) live in **host** RAM, and only chunk-sized slabs of the
    /// oversampled USFFT grids are ever resident on the GPU. This bounds peak VRAM
    /// to a fraction of a single grid (the whole-volume `fdee2` alone is ~30 GB at
    /// 1024², which no 32 GB card can hold). Each stage chunks along its own
    /// independent axis:
    ///   - stage 1 (ramp + centered 2-D FFT): over projections (`ntheta`),
    ///   - stage 2 (usfft2d_adj): over depth-frequency slices (`deth`/`nky`),
    ///   - stage 3 (usfft1d_adj): over the y-frequency rows (`n1`).
    ///
    /// `center` is applied in the ramp as tomocupy's `fbp_filter_center` linear
    /// phase (`shift = detw/2 - center`); `center == detw/2` ⇒ `shift == 0` and the
    /// result is bit-identical to the earlier whole-volume path (the golden anchor).
    ///
    /// This host-resident path bounds peak VRAM to a fraction of one grid but pays
    /// full-volume PCIe (`p22`/`p11`/`p00` shuttle host↔device between stages),
    /// leaving the GPU idle during transfers. When the spectra fit in VRAM,
    /// [`analytic_lamino_fourierrec_device`] keeps them resident and is preferred;
    /// the dispatcher [`analytic_lamino_fourierrec`] chooses between them.
    ///
    /// Fixed per-call parameters common to the three lamino-fourierrec entry
    /// points (everything but the projection data and the optional fused
    /// normalization): the tilt `phi`, the square grid `n`, the recon height
    /// `rh`, the rotation `center`, and the FBP apodisation `filter`.
    #[derive(Clone, Copy)]
    struct LamFourierParams {
        phi: f32,
        n: usize,
        rh: usize,
        center: f32,
        filter: FilterName,
    }

    fn analytic_lamino_fourierrec_host(
        proj: &[f32],
        theta: &[f32],
        p: LamFourierParams,
        norm: Option<&super::LamNorm>,
        cancel: Option<&CancelToken>,
        on_tile: &mut super::LaminoTileFn,
    ) -> Result<()> {
        let LamFourierParams {
            phi,
            n,
            rh,
            center,
            filter,
        } = p;
        let csz = 2 * std::mem::size_of::<f32>(); // bytes per complex
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();

        let nproj = theta.len();
        let detw = n;
        let deth = proj.len() / (nproj * n);
        if proj.len() != nproj * deth * detw {
            return Err(Error::InvalidParam(
                "lamino fourierrec: proj shape != [nproj, nz, n]".into(),
            ));
        }
        // usfft2d in-plane params (n0 = detw = n, n1 = n) and usfft1d depth params.
        let (n0, n1) = (detw, n);
        let (m0, mu0) = lam_usfft_params(n0);
        let (m1, mu1) = lam_usfft_params(n1);
        let (m2, mu2) = lam_usfft_params(rh);
        let gx = 2 * n0 + 2 * m0;
        let gy = 2 * n1 + 2 * m1;
        let ng = 2 * rh + 2 * m2;
        let (filt, pad) = crate::recon::lamino::projection_filter(filter, detw)?;
        let ne = filt.len();
        let shift = detw as f32 / 2.0 - center; // rotation-center linear phase

        let theta_dev = DevBuf::from_host_f32(theta)?;
        // FBP filter weights (ramp × apodisation window), uploaded once and
        // reused across every theta-chunk's stage-1 ramp multiply.
        let filt_dev = DevBuf::from_host_f32(&filt)?;
        let wang = DevAngleWeights::upload(theta, Beam::Laminography { phi })?;

        // Per-chunk device footprint bounds the chunk count to ≤30% of free VRAM.
        // The conveyor double-buffers each stage's streamed input and output slab
        // (a copy stream uploads chunk ci+1 / drains chunk ci-1 while ci computes),
        // so those two slabs are counted twice; the compute scratch is single.
        let budget = (device_free_bytes() / 100 * 30).max(1);
        // stage 1: 2×dev_in (real) + rbuf + 2×dev_out (complex).
        let per_theta = 2 * deth * detw * fsz + deth * ne * csz + 2 * deth * detw * csz;
        let nthetac = (budget / per_theta.max(1)).clamp(1, nproj);
        // stage 2: 2×g_dev + xs/ys + fdee2 + win + 2×f11.
        let per_ky = gy * gx * csz
            + (2 * n1) * (2 * n0) * csz
            + 2 * n1 * n0 * csz
            + 2 * nproj * detw * csz
            + 2 * nproj * detw * fsz;
        let dethc = (budget / per_ky.max(1)).clamp(1, deth);
        // stage 3: 2×g_dev + fdee1 + lines + 2×f00.
        let per_ty = ng * n0 * csz + n0 * (2 * rh) * csz + 2 * deth * n0 * csz + 2 * rh * n0 * fsz;
        let n1c = (budget / per_ty.max(1)).clamp(1, n1);

        // Host-resident spectra / output (complex stored as interleaved f32 pairs).
        let mut p22 = vec![0.0f32; nproj * deth * detw * 2]; // [nproj, deth, detw]
        let mut p11 = vec![0.0f32; n1 * deth * n0 * 2]; // [n1, deth, n0]
        let mut p00 = vec![0.0f32; n1 * rh * n0]; // [n1, rh, n0] real

        // Per-stage chunk plans (each axis is independent; last chunk may be short).
        let chunks1 = chunk_ranges(nproj, nthetac);
        let chunks2 = chunk_ranges(deth, dethc);
        let chunks3 = chunk_ranges(n1, n1c);

        // --- stage 1: ramp_filter_center + centered 2-D FFT, chunked over ntheta ---
        // prep uploads a contiguous [tc, deth, detw] projection slab; compute runs the
        // ramp+2-D FFT in place; finalize stores the [tc, deth, detw] p22 slab. The
        // conveyor overlaps the next upload / previous download with this compute.
        {
            let rbuf = DevBuf::new(nthetac * deth * ne * csz)?;
            // Fused flat/dark + minus-log frames, uploaded once (broadcast over
            // every theta-chunk). `Some(_)` ⟹ normalize each raw chunk in stage 1.
            let fused = lam_upload_norm(norm, nproj, deth, detw)?;
            run_lam_conveyor(
                &chunks1,
                deth * detw * fsz,
                deth * detw * csz,
                cancel,
                |slab, ci| {
                    let (t0, tc) = chunks1[ci];
                    let base = t0 * deth * detw;
                    let len = tc * deth * detw;
                    par_copy(&mut slab[..len], &proj[base..base + len]);
                },
                |din, dout, ci| {
                    let (t0, tc) = chunks1[ci];
                    let nlines = (tc * deth) as i64;
                    // Normalize the raw projection chunk in place before filtering.
                    if let Some(df) = &fused {
                        lam_fuse_normalize(din, t0, tc, deth, detw, df.as_ref())?;
                    }
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_ramp_pad(
                                din,
                                rbuf.ptr,
                                nlines,
                                detw as i32,
                                ne as i32,
                                pad as i32,
                                null,
                            )
                        },
                        "lam_ramp_pad",
                    )?;
                    ck(
                        unsafe { ffi::tomoxide_fft_1d_async(rbuf.ptr, ne, nlines as usize, 0) },
                        "lam_ramp_fft",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_ramp_mul(
                                rbuf.ptr,
                                filt_dev.ptr as *const f32,
                                wang.from(t0),
                                deth as i32,
                                nlines,
                                ne as i32,
                                shift,
                                null,
                            )
                        },
                        "lam_ramp_mul",
                    )?;
                    ck(
                        unsafe { ffi::tomoxide_fft_1d_async(rbuf.ptr, ne, nlines as usize, 1) },
                        "lam_ramp_ifft",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_ramp_crop(
                                rbuf.ptr,
                                din,
                                nlines,
                                detw as i32,
                                ne as i32,
                                pad as i32,
                                null,
                            )
                        },
                        "lam_ramp_crop",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_fft2d_pre(
                                din,
                                dout,
                                tc as i64,
                                deth as i32,
                                detw as i32,
                                null,
                            )
                        },
                        "lam_fft2d_pre",
                    )?;
                    ck(
                        unsafe { ffi::tomoxide_fft_2d_async(dout, deth, detw, tc, 0) },
                        "lam_fft2d",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_fft2d_post(
                                dout,
                                tc as i64,
                                deth as i32,
                                detw as i32,
                                null,
                            )
                        },
                        "lam_fft2d_post",
                    )?;
                    Ok(())
                },
                |slab, ci| {
                    let (t0, tc) = chunks1[ci];
                    let base = t0 * deth * detw * 2;
                    let len = tc * deth * detw * 2;
                    par_copy(&mut p22[base..base + len], &slab[..len]);
                },
            )?;
        }

        // --- stage 2: usfft2d_adj, chunked over depth-frequency ky (deth) ---
        // prep gathers p22[:, k0..k0+kc, :] into a contiguous [nproj, kc, detw] slab
        // (strided host copy); finalize scatters the [n1, kc, n0] f11 slab back into
        // p11[:, k0..k0+kc, :]. Compute scratch (xs/ys/fdee2/win) is allocated once,
        // sized for the largest chunk, with the accumulation grid async-zeroed per
        // chunk (gather2d atomicAdd-accumulates into it).
        {
            let (wy, wx) = (2 * n1, 2 * n0);
            let xs = DevBuf::new(nproj * dethc * detw * fsz)?;
            let ys = DevBuf::new(nproj * dethc * detw * fsz)?;
            let fdee2 = DevBuf::new(dethc * gy * gx * csz)?;
            let win = DevBuf::new(dethc * wy * wx * csz)?;
            run_lam_conveyor(
                &chunks2,
                nproj * detw * csz,
                n1 * n0 * csz,
                cancel,
                |slab, ci| {
                    let (k0, kc) = chunks2[ci];
                    // Strided gather p22[:, k0..k0+kc, :] → contiguous [nproj, kc, detw]
                    // slab; each tz-row is disjoint, so split the rows across cores.
                    let row = kc * detw * 2;
                    slab[..nproj * row]
                        .par_chunks_mut(row)
                        .enumerate()
                        .for_each(|(tz, out)| {
                            let src = (tz * deth + k0) * detw * 2;
                            out.copy_from_slice(&p22[src..src + row]);
                        });
                },
                |din, dout, ci| {
                    let kc = chunks2[ci].1;
                    let k0 = chunks2[ci].0;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_takexy2d(
                                theta_dev.ptr,
                                xs.ptr,
                                ys.ptr,
                                nproj as i64,
                                kc as i32,
                                detw as i32,
                                phi,
                                k0 as i32,
                                deth as i32,
                                null,
                            )
                        },
                        "lam_takexy2d",
                    )?;
                    // Zero only the kc grid; gather2d accumulates (atomicAdd) into it.
                    ck(
                        unsafe {
                            ffi::tomoxide_cuda_memset_async(fdee2.ptr, 0, kc * gy * gx * csz, null)
                        },
                        "lam_fdee2_zero",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_gather2d_adj(
                                din,
                                xs.ptr,
                                ys.ptr,
                                fdee2.ptr,
                                nproj as i64,
                                kc as i32,
                                detw as i32,
                                n0 as i32,
                                n1 as i32,
                                m0 as i32,
                                m1 as i32,
                                mu0,
                                mu1,
                                kc as i32, // g is a contiguous [nproj, kc, detw] chunk
                                0,
                                null,
                            )
                        },
                        "lam_gather2d_adj",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_wrap2d_adj(
                                fdee2.ptr, kc as i32, n0 as i32, n1 as i32, m0 as i32, m1 as i32,
                                null,
                            )
                        },
                        "lam_wrap2d_adj",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_win2d_extract(
                                fdee2.ptr, win.ptr, kc as i32, n0 as i32, n1 as i32, m0 as i32,
                                m1 as i32, null,
                            )
                        },
                        "lam_win2d_extract",
                    )?;
                    ck(
                        unsafe { ffi::tomoxide_fft_2d_async(win.ptr, wy, wx, kc, 1) },
                        "lam_usfft2d_ifft",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_win2d_scatter(
                                fdee2.ptr, win.ptr, kc as i32, n0 as i32, n1 as i32, m0 as i32,
                                m1 as i32, null,
                            )
                        },
                        "lam_win2d_scatter",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_divker2d_adj(
                                fdee2.ptr, dout, n1 as i32, kc as i32, n0 as i32, m0 as i32,
                                m1 as i32, mu0, mu1, kc as i32, 0, null,
                            )
                        },
                        "lam_divker2d_adj",
                    )?;
                    Ok(())
                },
                |slab, ci| {
                    let (k0, kc) = chunks2[ci];
                    // Strided scatter contiguous [n1, kc, n0] slab → p11[:, k0..k0+kc, :].
                    // p11 is n1 blocks of deth*n0*2; each ty-block is disjoint.
                    let blk = deth * n0 * 2;
                    let seg = kc * n0 * 2;
                    let off = k0 * n0 * 2;
                    p11.par_chunks_mut(blk).enumerate().for_each(|(ty, block)| {
                        let src = ty * seg;
                        block[off..off + seg].copy_from_slice(&slab[src..src + seg]);
                    });
                },
            )?;
        }
        drop(p22);

        // --- stage 3: usfft1d_adj, chunked over y-frequency rows (n1) ---
        // Each n1-chunk is a contiguous slab of p11 (prep) → a contiguous [yc, rh, n0]
        // real slab into p00 (finalize). `z` is chunk-independent, computed once;
        // fdee1 async-zeroed per chunk (gather1d atomicAdd-accumulates into it).
        {
            let z = DevBuf::new(deth * fsz)?;
            ck(
                unsafe { ffi::tomoxide_lam_takez1d(z.ptr, deth as i32, phi, null) },
                "lam_takez1d",
            )?;
            let fdee1 = DevBuf::new(ng * n1c * n0 * csz)?;
            let lines = DevBuf::new(n1c * n0 * (2 * rh) * csz)?;
            run_lam_conveyor(
                &chunks3,
                deth * n0 * csz,
                rh * n0 * fsz,
                cancel,
                |slab, ci| {
                    let (y0, yc) = chunks3[ci];
                    let base = y0 * deth * n0 * 2;
                    let len = yc * deth * n0 * 2;
                    par_copy(&mut slab[..len], &p11[base..base + len]);
                },
                |din, dout, ci| {
                    let yc = chunks3[ci].1;
                    // Zero only the yc grid; gather1d accumulates (atomicAdd) into it.
                    ck(
                        unsafe {
                            ffi::tomoxide_cuda_memset_async(fdee1.ptr, 0, ng * yc * n0 * csz, null)
                        },
                        "lam_fdee1_zero",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_gather1d_adj(
                                din,
                                z.ptr,
                                fdee1.ptr,
                                yc as i32,
                                deth as i32,
                                n0 as i32,
                                rh as i32,
                                m2 as i32,
                                mu2,
                                null,
                            )
                        },
                        "lam_gather1d_adj",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_wrap1d_adj(
                                fdee1.ptr, n0 as i32, yc as i32, rh as i32, m2 as i32, null,
                            )
                        },
                        "lam_wrap1d_adj",
                    )?;
                    let batch = (n0 * yc) as i64;
                    let len = 2 * rh;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_win1d_extract(
                                fdee1.ptr, lines.ptr, batch, rh as i32, m2 as i32, null,
                            )
                        },
                        "lam_win1d_extract",
                    )?;
                    ck(
                        unsafe { ffi::tomoxide_fft_1d_async(lines.ptr, len, batch as usize, 1) },
                        "lam_usfft1d_ifft",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_win1d_scatter(
                                fdee1.ptr, lines.ptr, batch, rh as i32, m2 as i32, null,
                            )
                        },
                        "lam_win1d_scatter",
                    )?;
                    ck(
                        unsafe {
                            ffi::tomoxide_lam_divker1d_adj(
                                fdee1.ptr, dout, yc as i32, rh as i32, n0 as i32, m2 as i32, mu2,
                                null,
                            )
                        },
                        "lam_divker1d_adj",
                    )?;
                    Ok(())
                },
                |slab, ci| {
                    let (y0, yc) = chunks3[ci];
                    let base = y0 * rh * n0;
                    let len = yc * rh * n0;
                    par_copy(&mut p00[base..base + len], &slab[..len]);
                },
            )?;
        }
        drop(p11);

        emit_p00_tiles(&p00, (n1, rh, n), LAM_FOURIER_TILE_BYTES, cancel, on_tile)
    }

    /// Host bytes per Fourierrec output tile: 16 planes at 2048², small beside
    /// the `p00` the tiles are transposed from.
    const LAM_FOURIER_TILE_BYTES: usize = 256 << 20;

    /// copyTransposed, a tile at a time: hand `p00` `[n1, rh, n]` to `on_tile`
    /// as ascending `[tlen, n1, n]` z-tiles of at most `tile_bytes`, each
    /// transposed as it is emitted, so the `[rh, n1, n]` volume is never held
    /// beside `p00`.
    fn emit_p00_tiles(
        p00: &[f32],
        (n1, rh, n): (usize, usize, usize),
        tile_bytes: usize,
        cancel: Option<&CancelToken>,
        on_tile: &mut super::LaminoTileFn,
    ) -> Result<()> {
        let rows = tile_bytes / (n1 * n * std::mem::size_of::<f32>()).max(1);
        for (z0, tlen) in chunk_ranges(rh, rows) {
            check_cancel(cancel)?;
            let mut tile = vec![0.0f32; tlen * n1 * n];
            // Planes are disjoint, so they transpose across cores (the gather
            // from p00 within a plane stays strided).
            tile.par_chunks_mut(n1 * n)
                .enumerate()
                .for_each(|(i, plane)| {
                    for ty in 0..n1 {
                        let src = (ty * rh + z0 + i) * n;
                        plane[ty * n..ty * n + n].copy_from_slice(&p00[src..src + n]);
                    }
                });
            let arr = Array3::from_shape_vec((tlen, n1, n), tile)
                .map_err(|e| Error::InvalidParam(format!("cuda lamino tile shape: {e}")))?;
            on_tile(z0, &Volume::new(arr))?;
        }
        Ok(())
    }

    #[cfg(test)]
    mod lam_fourier_tile_tests {
        use super::*;

        // Tiles of 3 planes over rh = 8 (a short last tile) reassemble to the
        // whole-volume transpose, ascending and each plane once.
        #[test]
        fn p00_tiles_reassemble_the_transposed_volume() {
            let (n1, rh, n) = (5usize, 8usize, 4usize);
            let p00: Vec<f32> = (0..n1 * rh * n).map(|i| i as f32).collect();
            let plane = n1 * n * std::mem::size_of::<f32>();
            let mut tiles = Vec::new();
            let mut vol = Vec::<f32>::new();
            emit_p00_tiles(&p00, (n1, rh, n), 3 * plane + 1, None, &mut |z0, tile| {
                tiles.push((z0, tile.array.dim()));
                vol.extend(tile.array.iter());
                Ok(())
            })
            .unwrap();
            assert_eq!(tiles, [(0, (3, n1, n)), (3, (3, n1, n)), (6, (2, n1, n))]);
            for z in 0..rh {
                for y in 0..n1 {
                    for x in 0..n {
                        assert_eq!(vol[(z * n1 + y) * n + x], p00[(y * rh + z) * n + x]);
                    }
                }
            }
        }
    }

    /// Parallel `dst.copy_from_slice(src)` for the large contiguous host-spectrum
    /// copies in the laminography conveyor. Single-threaded memcpy of the ~100 GB
    /// host spectra (the `prep_in`/`finalize` gather/scatter) is the host path's
    /// dominant cost — the GPU sits idle waiting on it — so these copies are split
    /// across cores. `dst` and `src` must have equal length.
    fn par_copy(dst: &mut [f32], src: &[f32]) {
        const CH: usize = 1 << 21; // 2 Mi f32 = 8 MiB per rayon task
        dst.par_chunks_mut(CH)
            .zip(src.par_chunks(CH))
            .for_each(|(d, s)| d.copy_from_slice(s));
    }

    /// Fused flat/dark + minus-log on a raw projection chunk `din`
    /// (`[tc, deth, detw]`, projection layout) in place, on the per-thread stream,
    /// immediately before ramp filtering. These are the same darkflat/minus-log
    /// kernels `normalize_dataset` runs on the whole stack, applied per stage-1
    /// chunk so the standalone full-stack GPU round-trip (upload → normalize →
    /// download → re-upload) is skipped. `darkflat` is the uploaded operands
    /// (broadcast over the `tc` projections starting at projection `t0`) or `None`
    /// for already-normalized input; minus-log always runs (matching
    /// `normalize_dataset`). Enqueued on the same null/per-thread stream as the
    /// ramp kernels, so it is ordered before them without an extra sync.
    fn lam_fuse_normalize(
        din: *mut c_void,
        t0: usize,
        tc: usize,
        deth: usize,
        detw: usize,
        darkflat: Option<&DevDarkFlat>,
    ) -> Result<()> {
        let null = std::ptr::null_mut::<c_void>();
        if let Some(df) = darkflat {
            ck(
                unsafe { df.apply(din, t0, tc, deth, detw, null) },
                "lam_fuse_darkflat",
            )?;
        }
        ck(
            unsafe { ffi::tomoxide_minuslog(din, tc * deth * detw, null) },
            "lam_fuse_minuslog",
        )?;
        Ok(())
    }

    /// Upload a [`LamNorm`]'s darkflat operands to the device once (they
    /// broadcast over every theta-chunk), validating them against the
    /// `[nproj, deth, detw]` stack. `Some(_)` ⟹ stage 1 applies minus-log; the
    /// inner `Option` is the uploaded operands. Returns `None` when no fused
    /// normalization was requested.
    fn lam_upload_norm(
        norm: Option<&super::LamNorm>,
        nproj: usize,
        deth: usize,
        detw: usize,
    ) -> Result<Option<Option<DevDarkFlat>>> {
        match norm {
            None => Ok(None),
            Some(nrm) => match &nrm.darkflat {
                None => Ok(Some(None)),
                Some(ops) => {
                    ops.check(nproj, deth, detw)?;
                    Ok(Some(Some(DevDarkFlat::upload(ops)?)))
                }
            },
        }
    }

    /// Split `0..total` into consecutive `[start, count)` chunks of at most `step`
    /// (the last is short when `total` is not a multiple of `step`). Used to plan
    /// each laminography stage's independent chunk axis.
    fn chunk_ranges(total: usize, step: usize) -> Vec<(usize, usize)> {
        let step = step.max(1);
        let mut v = Vec::new();
        let mut i = 0;
        while i < total {
            let c = step.min(total - i);
            v.push((i, c));
            i += c;
        }
        v
    }

    /// Drive a single-thread, async-overlapped conveyor over `chunks` for one
    /// host-resident laminography stage. The dominant cost of the host path is not
    /// the H2D/D2H transfers but the single-threaded CPU gather/scatter that
    /// shuttles the ~100 GB host spectra through the pinned staging slabs. Because
    /// `compute` issues its stage kernels and FFTs **asynchronously** on the
    /// per-thread stream (the `tomoxide_fft_*_async` variants enqueue without a host
    /// sync), the host returns from it immediately and runs the CPU gather (chunk
    /// `k`) and scatter (chunk `k-2`) while the GPU computes chunk `k-1` — the same
    /// overlap CuPy gives tomocupy's `*_chunks` loops for free, without the extra
    /// worker thread the blocking-FFT design required.
    ///
    /// - `prep_in(slab, idx)` fills the pinned input slab for chunk `idx`
    ///   (a contiguous or strided gather from the host spectrum).
    /// - `compute(din, dout, idx)` issues the stage kernels + async FFTs on the
    ///   per-thread/null stream, reading device input `din`, writing `dout`.
    /// - `finalize(slab, idx)` stores the drained pinned output slab for chunk
    ///   `idx` (a contiguous or strided scatter into the host spectrum).
    ///
    /// `in_stride`/`out_stride` are the per-chunk-unit byte sizes: chunk `idx`
    /// transfers `chunks[idx].1 * stride` bytes; the double-buffered device/pinned
    /// slabs are sized `max_count * stride`. The loop is a 3-deep software pipeline
    /// (compute `k-1` ∥ upload `k` ∥ drain `k-2`). Within one iteration the async
    /// compute overlaps both CPU copies and the two transfers; the end-of-iteration
    /// barrier (`ev_done` + `cstream.sync`) then bounds every buffer reuse to two
    /// slots, so no cross-stream reuse event is needed. The one device→host order
    /// the host awaits mid-iteration is `ev_drained` (chunk `k-2`'s D2H) before its
    /// scatter, so that scatter overlaps `compute(k-1)` instead of the barrier.
    /// That barrier also leaves nothing in flight at the top of an iteration,
    /// which is where `cancel` is checked.
    fn run_lam_conveyor(
        chunks: &[(usize, usize)],
        in_stride: usize,
        out_stride: usize,
        cancel: Option<&CancelToken>,
        mut prep_in: impl FnMut(&mut [f32], usize),
        mut compute: impl FnMut(*mut c_void, *mut c_void, usize) -> Result<()>,
        mut finalize: impl FnMut(&[f32], usize),
    ) -> Result<()> {
        let n = chunks.len();
        if n == 0 {
            return Ok(());
        }
        let fsz = std::mem::size_of::<f32>();
        let maxc = chunks.iter().map(|c| c.1).max().unwrap_or(0);
        let dev_in = [
            DevBuf::new(maxc * in_stride)?,
            DevBuf::new(maxc * in_stride)?,
        ];
        let dev_out = [
            DevBuf::new(maxc * out_stride)?,
            DevBuf::new(maxc * out_stride)?,
        ];
        let mut pin_in = [
            PinnedBuf::<f32>::new(maxc * in_stride / fsz)?,
            PinnedBuf::<f32>::new(maxc * in_stride / fsz)?,
        ];
        // D2H writes into pin_out through its raw `ptr`, so the binding need not be
        // `mut` (we only ever `as_slice` it on the host to read the drained chunk).
        let pin_out = [
            PinnedBuf::<f32>::new(maxc * out_stride / fsz)?,
            PinnedBuf::<f32>::new(maxc * out_stride / fsz)?,
        ];
        let cstream = Stream::new()?;
        let ev_done = [Event::new()?, Event::new()?]; // compute(slot) finished
        let ev_drained = [Event::new()?, Event::new()?]; // D2H(slot) finished

        for k in 0..n + 2 {
            check_cancel(cancel)?;
            // Launch compute(k-1) on the per-thread stream; the async FFTs mean this
            // returns at once, freeing the host to run the CPU copies below.
            if (1..=n).contains(&k) {
                let c = k - 1;
                let s = c % 2;
                compute(dev_in[s].ptr, dev_out[s].ptr, c)?;
                ev_done[s].record_compute()?;
            }
            // Drain chunk k-2's device output to its pinned slab (its compute was
            // completed by the previous iteration's barrier).
            if k >= 2 {
                let c = k - 2;
                let s = c % 2;
                let count = chunks[c].1;
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy_d2h_async(
                            pin_out[s].ptr,
                            dev_out[s].ptr as *const c_void,
                            count * out_stride,
                            cstream.ptr,
                        )
                    },
                    "lam_conv_d2h",
                )?;
                ev_drained[s].record_on(&cstream)?;
            }
            // Gather chunk k into its pinned slab (CPU — overlaps compute(k-1)), then
            // upload it. dev_in[s]/pin_in[s] last held chunk k-2, whose compute/H2D
            // the previous barriers completed, so the reuse is safe.
            if k < n {
                let s = k % 2;
                let count = chunks[k].1;
                prep_in(pin_in[s].as_mut_slice(), k);
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy_h2d_async(
                            dev_in[s].ptr,
                            pin_in[s].ptr as *const c_void,
                            count * in_stride,
                            cstream.ptr,
                        )
                    },
                    "lam_conv_h2d",
                )?;
            }
            // Scatter chunk k-2 to the host spectrum once its D2H has landed (CPU —
            // overlaps compute(k-1)).
            if k >= 2 {
                let c = k - 2;
                let s = c % 2;
                ck(
                    unsafe { ffi::tomoxide_cuda_event_sync(ev_drained[s].ptr) },
                    "lam_conv_drain",
                )?;
                finalize(pin_out[s].as_slice(), c);
            }
            // Barrier: compute(k-1) and this iteration's copies (H2D k, D2H k-2) must
            // finish before their two-slot buffers are reused two iterations on.
            if (1..=n).contains(&k) {
                ck(
                    unsafe { ffi::tomoxide_cuda_event_sync(ev_done[(k - 1) % 2].ptr) },
                    "lam_conv_compute_sync",
                )?;
            }
            cstream.sync()?;
        }
        Ok(())
    }

    /// The sizes, USFFT parameters and projection filter of one Fourier/USFFT
    /// laminography reconstruction, as each device-resident stage reads them.
    struct LamPlan {
        phi: f32,
        nproj: usize,
        deth: usize,
        detw: usize,
        n0: usize,
        n1: usize,
        rh: usize,
        m0: usize,
        mu0: f32,
        m1: usize,
        mu1: f32,
        m2: usize,
        mu2: f32,
        gx: usize,
        gy: usize,
        ng: usize,
        filt: Vec<f32>,
        pad: usize,
        ne: usize,
        /// The rotation-center linear phase.
        shift: f32,
    }

    impl LamPlan {
        fn new(proj: &[f32], theta: &[f32], p: LamFourierParams) -> Result<Self> {
            let LamFourierParams {
                phi,
                n,
                rh,
                center,
                filter,
            } = p;
            let nproj = theta.len();
            let detw = n;
            let deth = proj.len() / (nproj * n);
            if proj.len() != nproj * deth * detw {
                return Err(Error::InvalidParam(
                    "lamino fourierrec: proj shape != [nproj, nz, n]".into(),
                ));
            }
            let (n0, n1) = (detw, n);
            let (m0, mu0) = lam_usfft_params(n0);
            let (m1, mu1) = lam_usfft_params(n1);
            let (m2, mu2) = lam_usfft_params(rh);
            let (filt, pad) = crate::recon::lamino::projection_filter(filter, detw)?;
            Ok(LamPlan {
                phi,
                nproj,
                deth,
                detw,
                n0,
                n1,
                rh,
                m0,
                mu0,
                m1,
                mu1,
                m2,
                mu2,
                gx: 2 * n0 + 2 * m0,
                gy: 2 * n1 + 2 * m1,
                ng: 2 * rh + 2 * m2,
                ne: filt.len(),
                filt,
                pad,
                shift: detw as f32 / 2.0 - center,
            })
        }
    }

    /// Stage 1 on the current device: ramp_filter_center + centered 2-D FFT of
    /// every projection, chunked over ntheta, keeping depth-frequency rows `k0 ..
    /// k0 + kr` of each in `p22` `[nproj, kr, detw]` — written in place when
    /// those are all of its rows. Chunks are sized from `budget` bytes.
    ///
    /// Conveyor: chunk ci+1's projections upload on a copy stream while chunk
    /// ci's ramp+FFT runs on the compute (per-thread) stream; CUDA events order
    /// the shared double buffer so a copy never overwrites a slab still being
    /// read. Uploads stage `proj` through a [`PinnedStage`].
    #[allow(clippy::too_many_arguments)]
    fn lam_stage1_device(
        proj: &[f32],
        pl: &LamPlan,
        filt_dev: &DevBuf,
        wang: &DevAngleWeights,
        norm: Option<&super::LamNorm>,
        p22: &DevBuf,
        (k0, kr): (usize, usize),
        budget: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<()> {
        let (nproj, deth, detw, ne, pad) = (pl.nproj, pl.deth, pl.detw, pl.ne, pl.pad);
        let csz = 2 * std::mem::size_of::<f32>();
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let all_rows = kr == deth;
        // The stage-1 input slab is double-buffered for the copy conveyor, so its
        // per-chunk cost counts two slabs; keeping only some rows adds the chunk's
        // whole spectra.
        let per_theta =
            2 * deth * detw * fsz + deth * ne * csz + if all_rows { 0 } else { deth * detw * csz };
        let nthetac = (budget / per_theta.max(1)).clamp(1, nproj);
        let chunks = chunk_ranges(nproj, nthetac);
        let mut stage = PinnedStage::new(nthetac * deth * detw)?;
        let dev_in = [
            DevBuf::new(nthetac * deth * detw * fsz)?,
            DevBuf::new(nthetac * deth * detw * fsz)?,
        ];
        let rbuf = DevBuf::new(nthetac * deth * ne * csz)?;
        let spectra = match all_rows {
            true => None,
            false => Some(DevBuf::new(nthetac * deth * detw * csz)?),
        };
        // Fused flat/dark + minus-log frames, uploaded once (broadcast over
        // every theta-chunk). `Some(_)` ⟹ normalize each raw chunk in stage 1.
        let fused = lam_upload_norm(norm, nproj, deth, detw)?;
        let cstream = Stream::new()?;
        let ev_uploaded = [Event::new()?, Event::new()?];
        let ev_consumed = [Event::new()?, Event::new()?];

        // H2D one theta-chunk into `dev_in[slot]` on the copy stream.
        let mut h2d = |slot: usize, t0: usize, tc: usize| -> Result<()> {
            let frame = deth * detw;
            stage.upload(
                dev_in[slot].ptr,
                &proj[t0 * frame..][..tc * frame],
                &cstream,
            )
        };

        // Prime: upload chunk 0.
        let (t0, tc) = chunks[0];
        h2d(0, t0, tc)?;
        ev_uploaded[0].record_on(&cstream)?;

        for (ci, &(t0, tc)) in chunks.iter().enumerate() {
            check_cancel_drained(cancel)?;
            let slot = ci % 2;
            // Compute waits for this chunk's upload, then runs on the per-thread stream.
            ev_uploaded[slot].wait_compute()?;
            let din = &dev_in[slot];
            let nlines = (tc * deth) as i64;
            // Normalize the raw projection chunk in place before filtering.
            if let Some(df) = &fused {
                lam_fuse_normalize(din.ptr, t0, tc, deth, detw, df.as_ref())?;
            }
            ck(
                unsafe {
                    ffi::tomoxide_lam_ramp_pad(
                        din.ptr,
                        rbuf.ptr,
                        nlines,
                        detw as i32,
                        ne as i32,
                        pad as i32,
                        null,
                    )
                },
                "lam_ramp_pad",
            )?;
            ck(
                unsafe { ffi::tomoxide_fft_1d(rbuf.ptr, ne, nlines as usize, 0) },
                "lam_ramp_fft",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_ramp_mul(
                        rbuf.ptr,
                        filt_dev.ptr as *const f32,
                        wang.from(t0),
                        deth as i32,
                        nlines,
                        ne as i32,
                        pl.shift,
                        null,
                    )
                },
                "lam_ramp_mul",
            )?;
            ck(
                unsafe { ffi::tomoxide_fft_1d(rbuf.ptr, ne, nlines as usize, 1) },
                "lam_ramp_ifft",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_ramp_crop(
                        rbuf.ptr,
                        din.ptr,
                        nlines,
                        detw as i32,
                        ne as i32,
                        pad as i32,
                        null,
                    )
                },
                "lam_ramp_crop",
            )?;
            // The chunk's spectra: in place in p22 when it keeps every row.
            let spec = match &spectra {
                None => unsafe { (p22.ptr as *mut u8).add(t0 * deth * detw * csz) as *mut c_void },
                Some(s) => s.ptr,
            };
            ck(
                unsafe {
                    ffi::tomoxide_lam_fft2d_pre(
                        din.ptr,
                        spec,
                        tc as i64,
                        deth as i32,
                        detw as i32,
                        null,
                    )
                },
                "lam_fft2d_pre",
            )?;
            // din is fully consumed; let the copy stream reuse this slot.
            ev_consumed[slot].record_compute()?;
            ck(
                unsafe { ffi::tomoxide_fft_2d(spec, deth, detw, tc, 0) },
                "lam_fft2d",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_fft2d_post(spec, tc as i64, deth as i32, detw as i32, null)
                },
                "lam_fft2d_post",
            )?;
            if spectra.is_some() {
                let row = detw * csz;
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy2d_d2d_async(
                            (p22.ptr as *mut u8).add(t0 * kr * row) as *mut c_void,
                            kr * row,
                            (spec as *const u8).add(k0 * row) as *const c_void,
                            deth * row,
                            kr * row,
                            tc,
                            null,
                        )
                    },
                    "lam_keep_rows",
                )?;
            }
            // Prefetch the next chunk into the other slot while this one
            // computes; queued after it, so the host-side staging overlaps it.
            if ci + 1 < chunks.len() {
                let nslot = (ci + 1) % 2;
                let (nt0, ntc) = chunks[ci + 1];
                // Don't overwrite a slab whose compute has not consumed it yet.
                if ci + 1 >= 2 {
                    cstream.wait_event(&ev_consumed[nslot])?;
                }
                h2d(nslot, nt0, ntc)?;
                ev_uploaded[nslot].record_on(&cstream)?;
            }
        }
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")
    }

    /// Stage 2 on the current device: usfft2d_adj of depth-frequency rows `k0 ..
    /// k0 + kr`, read from `p22` `[nproj, kr, detw]` (stage 1's rows) into `p11`
    /// `[n1, kr, n0]`, chunked over those rows.
    ///
    /// gather2d reads p22 in place with (gdeth=kr, ky0) and divker2d writes p11
    /// in place with (fdeth=kr, ky0); no host gather/scatter copies. All buffers
    /// are allocated once (sized for the largest chunk) and reused, with an
    /// async zero of the accumulation grid per chunk — the per-chunk malloc/free
    /// was a source of the inter-chunk GPU stall.
    fn lam_stage2_device(
        pl: &LamPlan,
        theta_dev: &DevBuf,
        (p22, p11): (&DevBuf, &DevBuf),
        (k0, kr): (usize, usize),
        budget: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<()> {
        let (nproj, detw, n0, n1, m0, m1) = (pl.nproj, pl.detw, pl.n0, pl.n1, pl.m0, pl.m1);
        let (mu0, mu1, gx, gy) = (pl.mu0, pl.mu1, pl.gx, pl.gy);
        let csz = 2 * std::mem::size_of::<f32>();
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        let per_ky = gy * gx * csz + (2 * n1) * (2 * n0) * csz + 2 * nproj * detw * fsz;
        let dethc = (budget / per_ky.max(1)).clamp(1, kr);
        let (wy, wx) = (2 * n1, 2 * n0);
        let xs = DevBuf::new(nproj * dethc * detw * fsz)?;
        let ys = DevBuf::new(nproj * dethc * detw * fsz)?;
        let fdee2 = DevBuf::new(dethc * gy * gx * csz)?;
        let win = DevBuf::new(dethc * wy * wx * csz)?;
        let mut kk = 0;
        while kk < kr {
            check_cancel_drained(cancel)?;
            let kc = dethc.min(kr - kk);
            ck(
                unsafe {
                    ffi::tomoxide_lam_takexy2d(
                        theta_dev.ptr,
                        xs.ptr,
                        ys.ptr,
                        nproj as i64,
                        kc as i32,
                        detw as i32,
                        pl.phi,
                        (k0 + kk) as i32,
                        pl.deth as i32,
                        null,
                    )
                },
                "lam_takexy2d",
            )?;
            // Zero only the kc grid; gather2d accumulates (atomicAdd) into it.
            ck(
                unsafe { ffi::tomoxide_cuda_memset_async(fdee2.ptr, 0, kc * gy * gx * csz, null) },
                "lam_fdee2_zero",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_gather2d_adj(
                        p22.ptr,
                        xs.ptr,
                        ys.ptr,
                        fdee2.ptr,
                        nproj as i64,
                        kc as i32,
                        detw as i32,
                        n0 as i32,
                        n1 as i32,
                        m0 as i32,
                        m1 as i32,
                        mu0,
                        mu1,
                        kr as i32,
                        kk as i32,
                        null,
                    )
                },
                "lam_gather2d_adj",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_wrap2d_adj(
                        fdee2.ptr, kc as i32, n0 as i32, n1 as i32, m0 as i32, m1 as i32, null,
                    )
                },
                "lam_wrap2d_adj",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_win2d_extract(
                        fdee2.ptr, win.ptr, kc as i32, n0 as i32, n1 as i32, m0 as i32, m1 as i32,
                        null,
                    )
                },
                "lam_win2d_extract",
            )?;
            ck(
                unsafe { ffi::tomoxide_fft_2d(win.ptr, wy, wx, kc, 1) },
                "lam_usfft2d_ifft",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_win2d_scatter(
                        fdee2.ptr, win.ptr, kc as i32, n0 as i32, n1 as i32, m0 as i32, m1 as i32,
                        null,
                    )
                },
                "lam_win2d_scatter",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_divker2d_adj(
                        fdee2.ptr, p11.ptr, n1 as i32, kc as i32, n0 as i32, m0 as i32, m1 as i32,
                        mu0, mu1, kr as i32, kk as i32, null,
                    )
                },
                "lam_divker2d_adj",
            )?;
            kk += kc;
        }
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")
    }

    /// Stage 3 on the current device: usfft1d_adj of the `yr` y-frequency rows of
    /// `p11` `[yr, deth, n0]`, chunked over them, into `p00` `[yr, rh, n0]` on the
    /// host.
    ///
    /// Conveyor mirror of stage 1: chunk ci-1's finished f00 slab drains into
    /// `p00` through a [`PinnedStage`] on a copy stream while chunk ci computes.
    /// The drain returns before chunk ci+1, which reuses that slab, is queued.
    /// Each chunk is a contiguous slab of p11, read in place at its offset.
    fn lam_stage3_device(
        pl: &LamPlan,
        p11: &DevBuf,
        yr: usize,
        p00: &mut [f32],
        budget: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<()> {
        let (deth, n0, rh, m2, mu2, ng) = (pl.deth, pl.n0, pl.rh, pl.m2, pl.mu2, pl.ng);
        let csz = 2 * std::mem::size_of::<f32>();
        let fsz = std::mem::size_of::<f32>();
        let null = std::ptr::null_mut::<c_void>();
        // The stage-3 output slab is double-buffered for the copy conveyor.
        let per_ty = ng * n0 * csz + n0 * (2 * rh) * csz + 2 * rh * n0 * fsz;
        let n1c = (budget / per_ty.max(1)).clamp(1, yr);
        let z = DevBuf::new(deth * fsz)?;
        ck(
            unsafe { ffi::tomoxide_lam_takez1d(z.ptr, deth as i32, pl.phi, null) },
            "lam_takez1d",
        )?;
        let chunks = chunk_ranges(yr, n1c);
        let fdee1 = DevBuf::new(ng * n1c * n0 * csz)?;
        let lines = DevBuf::new(n1c * n0 * (2 * rh) * csz)?;
        let f00 = [
            DevBuf::new(n1c * rh * n0 * fsz)?,
            DevBuf::new(n1c * rh * n0 * fsz)?,
        ];
        let stage = PinnedStage::new(n1c * rh * n0)?;
        let cstream = Stream::new()?;
        let ev_computed = [Event::new()?, Event::new()?];
        // D2H chunk `c` into `p00` once computed; its f00 slab is free on return.
        let mut drain = |c: usize| -> Result<()> {
            let (y0, yc) = chunks[c];
            cstream.wait_event(&ev_computed[c % 2])?;
            let plane = rh * n0;
            stage.download(
                &mut p00[y0 * plane..][..yc * plane],
                f00[c % 2].ptr,
                &cstream,
            )
        };

        for (ci, &(y0, yc)) in chunks.iter().enumerate() {
            check_cancel_drained(cancel)?;
            let slot = ci % 2;
            let g_off = unsafe { (p11.ptr as *mut u8).add(y0 * deth * n0 * csz) as *mut c_void };
            // Zero only the yc grid; gather1d accumulates (atomicAdd) into it.
            ck(
                unsafe { ffi::tomoxide_cuda_memset_async(fdee1.ptr, 0, ng * yc * n0 * csz, null) },
                "lam_fdee1_zero",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_gather1d_adj(
                        g_off,
                        z.ptr,
                        fdee1.ptr,
                        yc as i32,
                        deth as i32,
                        n0 as i32,
                        rh as i32,
                        m2 as i32,
                        mu2,
                        null,
                    )
                },
                "lam_gather1d_adj",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_wrap1d_adj(
                        fdee1.ptr, n0 as i32, yc as i32, rh as i32, m2 as i32, null,
                    )
                },
                "lam_wrap1d_adj",
            )?;
            let batch = (n0 * yc) as i64;
            let len = 2 * rh;
            ck(
                unsafe {
                    ffi::tomoxide_lam_win1d_extract(
                        fdee1.ptr, lines.ptr, batch, rh as i32, m2 as i32, null,
                    )
                },
                "lam_win1d_extract",
            )?;
            ck(
                unsafe { ffi::tomoxide_fft_1d(lines.ptr, len, batch as usize, 1) },
                "lam_usfft1d_ifft",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_win1d_scatter(
                        fdee1.ptr, lines.ptr, batch, rh as i32, m2 as i32, null,
                    )
                },
                "lam_win1d_scatter",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lam_divker1d_adj(
                        fdee1.ptr,
                        f00[slot].ptr,
                        yc as i32,
                        rh as i32,
                        n0 as i32,
                        m2 as i32,
                        mu2,
                        null,
                    )
                },
                "lam_divker1d_adj",
            )?;
            // f00[slot] is ready for the copy stream.
            ev_computed[slot].record_compute()?;
            if ci >= 1 {
                drain(ci - 1)?;
            }
        }
        drain(chunks.len() - 1)?;
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")
    }

    /// Device-resident Fourier/USFFT laminography: the two large intermediate
    /// spectra `p22` (post-2-D-FFT projections) and `p11` (post-usfft2d) stay
    /// resident on the GPU across all three stages, so the only host↔device traffic
    /// is the input projections in and the output slabs out. This removes the
    /// ~48 GB of intermediate `p22`/`p11` shuttling that the host-resident path
    /// pays between stages — the shuttling is exactly what leaves the GPU idle in
    /// bursts — so utilization stays high without the tomocupy conveyor's explicit
    /// stream/double-buffer plumbing.
    ///
    /// `p00` is streamed to the host per stage-3 chunk rather than kept resident:
    /// the final transpose to output tiles runs on the host anyway, and holding only
    /// `p22`+`p11` (~24 GB at 1024²) leaves comfortable headroom for large grid
    /// chunks and cuFFT plan scratch, where all-three-resident (~30 GB) would leave
    /// almost none. The dispatcher [`analytic_lamino_fourierrec`] falls back to
    /// [`analytic_lamino_fourierrec_host`] when `p22`+`p11` do not fit.
    ///
    /// Numerically identical to the host path (same kernels, same chunk-independent
    /// axes); the strided `gdeth`/`ky0` gather2d/divker2d parameters let stage 2
    /// read and write the resident spectra in place instead of a contiguous copy.
    fn analytic_lamino_fourierrec_device(
        proj: &[f32],
        theta: &[f32],
        p: LamFourierParams,
        norm: Option<&super::LamNorm>,
        cancel: Option<&CancelToken>,
        on_tile: &mut super::LaminoTileFn,
    ) -> Result<()> {
        let pl = LamPlan::new(proj, theta, p)?;
        let (deth, n0, n1) = (pl.deth, pl.n0, pl.n1);
        let csz = 2 * std::mem::size_of::<f32>();
        let theta_dev = DevBuf::from_host_f32(theta)?;
        // FBP filter weights (ramp × apodisation window), uploaded once and
        // reused across every theta-chunk's stage-1 ramp multiply.
        let filt_dev = DevBuf::from_host_f32(&pl.filt)?;
        let wang = DevAngleWeights::upload(theta, Beam::Laminography { phi: pl.phi })?;
        // Resident spectra (complex, interleaved f32 pairs). No memset: stage 1
        // fully overwrites p22 and stage 2 fully overwrites p11.
        let p22 = DevBuf::new(pl.nproj * deth * pl.detw * csz)?; // [nproj, deth, detw]
        let p11 = DevBuf::new(n1 * deth * n0 * csz)?; // [n1, deth, n0]
                                                      // Chunk sizes are bounded by what is left after the resident spectra: only
                                                      // the transient USFFT grids and the input/output slabs compete for it.
        let budget = (device_free_bytes() / 100 * 60).max(1);
        lam_stage1_device(
            proj,
            &pl,
            &filt_dev,
            &wang,
            norm,
            &p22,
            (0, deth),
            budget,
            cancel,
        )?;
        lam_stage2_device(&pl, &theta_dev, (&p22, &p11), (0, deth), budget, cancel)?;
        drop(p22);
        let mut p00 = vec![0.0f32; n1 * pl.rh * n0]; // [n1, rh, n0] real
        lam_stage3_device(&pl, &p11, n1, &mut p00, budget, cancel)?;
        drop(p11);
        emit_p00_tiles(
            &p00,
            (n1, pl.rh, n0),
            LAM_FOURIER_TILE_BYTES,
            cancel,
            on_tile,
        )
    }

    /// Device memory one `on_parts` call hands to the same device's part of the
    /// next; freed on its own device.
    struct OnDevice {
        dev: i32,
        buf: DevBuf,
    }

    // Memory of the runtime's primary context, valid on any thread.
    unsafe impl Send for OnDevice {}

    impl Drop for OnDevice {
        fn drop(&mut self) {
            let _ = unsafe { ffi::tomoxide_cuda_set_device(self.dev) };
        }
    }

    /// [`analytic_lamino_fourierrec_device`] over the devices of `ky` and `ys`,
    /// part `i` of each on the same device. Each device runs stage 1 on every
    /// projection but keeps, and runs stage 2 on, only its part `ky[i]` of the
    /// depth-frequency rows. It keeps the `p11` rows of its own y part `ys[i]`
    /// and sends those of every other y part to the host, a piece each; then
    /// it gathers its y part from its own rows and the others' pieces, freeing
    /// each piece once uploaded, and runs stage 3 on it into its rows of `p00`.
    /// Stage 1 is repeated rather than its spectra exchanged: it is the
    /// cheapest stage, and these devices cannot copy to each other directly.
    ///
    /// The volume equals one device's to the f32 gridding floor, not bitwise:
    /// stages 2 and 3 grid with atomicAdd, which sums in a different order on
    /// every run, on one device as on several.
    #[allow(clippy::too_many_arguments)]
    fn analytic_lamino_fourierrec_split(
        proj: &[f32],
        theta: &[f32],
        p: LamFourierParams,
        norm: Option<&super::LamNorm>,
        cancel: Option<&CancelToken>,
        on_tile: &mut super::LaminoTileFn,
        (ky, ys): (&[super::DevicePart], &[super::DevicePart]),
    ) -> Result<()> {
        let pl = LamPlan::new(proj, theta, p)?;
        let (deth, n0, n1) = (pl.deth, pl.n0, pl.n1);
        let csz = 2 * std::mem::size_of::<f32>();
        let index = |parts: &[super::DevicePart], q: super::DevicePart| {
            parts.iter().position(|r| r.start == q.start).unwrap_or(0)
        };
        // A part that fails stops the others at their next chunk.
        let stop = cancel.map_or_else(CancelToken::new, CancelToken::child);
        let cancel = Some(&stop);
        // Part i's p11 `[n1, ky[i].len, n0]` complex, kept on its device, and
        // its pieces `[ys[e].len, ky[i].len, n0]` for every other y part e.
        let held = super::on_parts(ky, &stop, |q| {
            let theta_dev = DevBuf::from_host_f32(theta)?;
            let filt_dev = DevBuf::from_host_f32(&pl.filt)?;
            let wang = DevAngleWeights::upload(theta, Beam::Laminography { phi: pl.phi })?;
            let p22 = DevBuf::new(pl.nproj * q.len * pl.detw * csz)?;
            let p11 = DevBuf::new(n1 * q.len * n0 * csz)?;
            let budget = (device_free_bytes() / 100 * 60).max(1);
            let rows = (q.start, q.len);
            lam_stage1_device(
                proj, &pl, &filt_dev, &wang, norm, &p22, rows, budget, cancel,
            )?;
            lam_stage2_device(&pl, &theta_dev, (&p22, &p11), rows, budget, cancel)?;
            drop(p22);
            let i = index(ky, q);
            let row = q.len * n0 * csz;
            let tallest = ys.iter().map(|y| y.len).max().unwrap_or(0);
            let stage = PinnedStage::new(tallest * row / std::mem::size_of::<f32>())?;
            let stream = Stream::new()?;
            let mut pieces = Vec::with_capacity(ys.len());
            for (e, y) in ys.iter().enumerate() {
                if e == i {
                    pieces.push(Mutex::new(None));
                    continue;
                }
                let mut piece = vec![0.0f32; y.len * row / std::mem::size_of::<f32>()];
                let src = unsafe { (p11.ptr as *const u8).add(y.start * row) as *const c_void };
                stage.download(&mut piece, src, &stream)?;
                pieces.push(Mutex::new(Some(piece)));
            }
            let own = OnDevice {
                dev: q.dev,
                buf: p11,
            };
            Ok((Mutex::new(Some(own)), pieces))
        })?;
        fn take<T>(m: &Mutex<Option<T>>) -> Option<T> {
            m.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        }
        let widest = ky.iter().map(|k| k.len).max().unwrap_or(0);
        let mut p00 = vec![0.0f32; n1 * pl.rh * n0]; // [n1, rh, n0] real
        super::on_parts_into(ys, pl.rh * n0, &mut p00, &stop, |q, out| {
            let e = index(ys, q);
            let slab = DevBuf::new(q.len * deth * n0 * csz)?; // [q.len, deth, n0]
            let part = DevBuf::new(q.len * widest * n0 * csz)?;
            let mut stage = PinnedStage::new(q.len * widest * n0 * 2)?;
            let stream = Stream::new()?;
            for (i, (k, (own, pieces))) in ky.iter().zip(&held).enumerate() {
                let row = k.len * n0 * csz;
                // This device's own rows, or another's piece through the host.
                let own = if i == e { take(own) } else { None };
                let src = match &own {
                    Some(own) => unsafe { (own.buf.ptr as *const u8).add(q.start * row) },
                    None => {
                        let piece: Vec<f32> = take(&pieces[e])
                            .ok_or_else(|| Error::Backend("lamino p11 piece taken".into()))?;
                        stage.upload(part.ptr, &piece, &stream)?;
                        part.ptr as *const u8
                    }
                };
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy2d_d2d_async(
                            (slab.ptr as *mut u8).add(k.start * n0 * csz) as *mut c_void,
                            deth * n0 * csz,
                            src as *const c_void,
                            row,
                            row,
                            q.len,
                            stream.ptr,
                        )
                    },
                    "lam_gather_rows",
                )?;
                // `part` is refilled for the next piece; `own` is freed.
                stream.sync()?;
            }
            drop(part);
            let budget = (device_free_bytes() / 100 * 60).max(1);
            lam_stage3_device(&pl, &slab, q.len, out, budget, cancel)
        })?;
        drop(held);
        emit_p00_tiles(
            &p00,
            (n1, pl.rh, n0),
            LAM_FOURIER_TILE_BYTES,
            cancel,
            on_tile,
        )
    }

    /// [`check_cancel`] inside a loop that leaves copies and kernels in flight
    /// across iterations: the device finishes them before the early return
    /// frees the buffers they use.
    fn check_cancel_drained(cancel: Option<&CancelToken>) -> Result<()> {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        }
        check_cancel(cancel)
    }

    /// Fourier/USFFT laminography dispatcher. Split by the device rule over the
    /// depth-frequency rows, it runs on several devices
    /// ([`analytic_lamino_fourierrec_split`]) when each one's share of the two
    /// resident spectra (`p22`+`p11`) fits in ~80 % of its free VRAM. Otherwise
    /// it prefers the device-resident path on the first device
    /// ([`analytic_lamino_fourierrec_device`]) — spectra stay on the GPU, GPU
    /// utilization stays high — whenever the whole spectra fit there (leaving
    /// ≥20 % for the transient USFFT grids and cuFFT plan scratch), and else
    /// falls back to the host-resident streaming path
    /// ([`analytic_lamino_fourierrec_host`]), which bounds peak VRAM to a
    /// fraction of one grid at the cost of full-volume PCIe shuttling.
    ///
    /// Setting `TOMOXIDE_LAM_FOURIERREC_HOST=1` forces the host-resident path
    /// regardless of the fit test — an escape hatch for a shared card where the
    /// device path's ~95 % VRAM peak would collide with another process.
    ///
    /// Every path hands the `[rh, n, n]` volume to `on_tile` as ascending
    /// z-tiles, and only once all three stages are done: no stage is separable
    /// over the output rows, so the whole output is first held as `p00`.
    fn analytic_lamino_fourierrec(
        proj: &[f32],
        theta: &[f32],
        p: LamFourierParams,
        norm: Option<&super::LamNorm>,
        cancel: Option<&CancelToken>,
        on_tile: &mut super::LaminoTileFn,
    ) -> Result<()> {
        let n = p.n;
        let csz = 2 * std::mem::size_of::<f32>();
        let nproj = theta.len();
        let detw = n;
        let deth = proj.len() / (nproj * n).max(1);
        // p22 [nproj, rows, detw] + p11 [n1=n, rows, n0=detw], both complex, for
        // `rows` of the deth depth-frequency rows.
        let fits = |rows: usize, free: usize| {
            nproj
                .saturating_mul(rows)
                .saturating_mul(detw)
                .saturating_mul(csz)
                .saturating_add(
                    n.saturating_mul(rows)
                        .saturating_mul(detw)
                        .saturating_mul(csz),
                )
                .saturating_mul(5)
                <= free.saturating_mul(4)
        };
        let force_host = std::env::var_os("TOMOXIDE_LAM_FOURIERREC_HOST").is_some_and(|v| v == "1");
        let ky = super::device_parts(
            deth,
            1,
            p.rh * n * n * nproj,
            super::MIN_LAMINO_FOURIER_PART_WORK,
        );
        if !force_host && ky.len() > 1 {
            let rows = ky.iter().map(|q| q.len).max().unwrap_or(deth);
            let mut free = usize::MAX;
            for q in &ky {
                ck(
                    unsafe { ffi::tomoxide_cuda_set_device(q.dev) },
                    "set_device",
                )?;
                free = free.min(device_free_bytes());
            }
            ck(
                unsafe { ffi::tomoxide_cuda_set_device(ky[0].dev) },
                "set_device",
            )?;
            let devices: Vec<i32> = ky.iter().map(|q| q.dev).collect();
            let ys = super::split_parts(&devices, n, 1, usize::MAX, 1);
            if fits(rows, free) && ys.len() == ky.len() {
                return analytic_lamino_fourierrec_split(
                    proj,
                    theta,
                    p,
                    norm,
                    cancel,
                    on_tile,
                    (&ky, &ys),
                );
            }
        }
        if !force_host && fits(deth, device_free_bytes()) {
            analytic_lamino_fourierrec_device(proj, theta, p, norm, cancel, on_tile)
        } else {
            analytic_lamino_fourierrec_host(proj, theta, p, norm, cancel, on_tile)
        }
    }

    /// Half-precision (`Dtype::F16`) Fourierrec on the **current** device, whole
    /// stack in one chunk. Mirrors [`analytic_fourierrec`] with `f16` buffers and a
    /// half-precision cuFFT filter (`pad` must be a power of two; enforced by the
    /// caller). theta stays f32. Like the vendored f32 path the gather scatters with
    /// `atomicAdd`, so the low bits are nondeterministic; in f16 the precision floor
    /// is coarser — correlation-verified against f32, not bit-exact.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fourierrec_f16(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
    ) -> Result<Vec<f32>> {
        let hsz = std::mem::size_of::<half::f16>();
        let null = std::ptr::null_mut::<c_void>();
        let sino_dev = DevBuf::from_host_f16(raw)?;
        let w_dev = DevBuf::from_host_f16(w)?;
        let theta_dev = DevBuf::from_host_f32(theta)?;
        let wang = DevAngleWeights::upload(theta, Beam::Parallel)?;
        let gpad = DevBuf::zeroed(nz * nproj * pad * hsz)?;
        ck(
            unsafe {
                ffi::tomoxide_pad_fp16(
                    sino_dev.ptr,
                    gpad.ptr,
                    nz,
                    nproj,
                    ncols,
                    pad,
                    pad_side,
                    null,
                )
            },
            "pad_fp16",
        )?;
        let fh = Handle::new(
            unsafe { ffi::tomoxide_filter_fp16_new(nproj, nz, pad) },
            ffi::tomoxide_filter_fp16_free,
            "cfunc_filter (f16)",
        )?;
        ck(
            unsafe {
                ffi::tomoxide_filter_fp16_apply(fh.ptr, gpad.ptr, w_dev.ptr, wang.from(0), null)
            },
            "filter_fp16_apply",
        )?;
        drop(fh);
        let gf = DevBuf::zeroed(nz * nproj * ncols * hsz)?;
        ck(
            unsafe {
                ffi::tomoxide_crop_fp16(gpad.ptr, gf.ptr, nz, nproj, ncols, pad, pad_side, null)
            },
            "crop_fp16",
        )?;
        let gc = DevBuf::zeroed(nz * nproj * ncols * hsz)?; // complex [nz/2,nproj,ncols]
        ck(
            unsafe { ffi::tomoxide_pack_pairs_fp16(gf.ptr, gc.ptr, nz, nproj, ncols, null) },
            "pack_fp16",
        )?;
        let fc = DevBuf::zeroed(nz * n * n * hsz)?; // complex [nz/2,n,n]
        let h = Handle::new(
            unsafe {
                ffi::tomoxide_fourierrec_fp16_new(nproj, nz / 2, n, theta_dev.ptr as *const f32)
            },
            ffi::tomoxide_fourierrec_fp16_free,
            "cfunc_fourierrec (f16)",
        )?;
        ck(
            unsafe { ffi::tomoxide_fourierrec_fp16_backproject(h.ptr, fc.ptr, gc.ptr, null) },
            "fourierrec_fp16_backproject",
        )?;
        drop(h);
        let vol_dev = DevBuf::zeroed(nz * n * n * hsz)?;
        ck(
            unsafe { ffi::tomoxide_unpack_pairs_fp16(fc.ptr, vol_dev.ptr, nz, n, null) },
            "unpack_fp16",
        )?;
        ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync")?;
        vol_dev.to_host_f16_as_f32(nz * n * n)
    }

    /// Memory-safe driver for the fused Fourierrec path: split the z-stack into
    /// **even** tiles sized by [`fourierrec_tile_z`] and run [`analytic_fourierrec`]
    /// on each. Pairing `(s, s+nz/2)` is just a real-FFT packing trick, so
    /// re-pairing within each contiguous tile reconstructs the same per-slice
    /// volume; tiles land in z-order. `nz` is even (checked by the caller).
    /// The current device must already be selected. Writes the volume `[nz, n,
    /// n]` to `out`.
    #[allow(clippy::too_many_arguments)]
    fn analytic_fourierrec_stream(
        raw: &[f32],
        w: &[f32],
        theta: &[f32],
        nz: usize,
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        pad_side: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let nfreq2 = (pad / 2 + 1) * 2;
        let tile = fourierrec_tile_z(nproj, n, pad, device_free_bytes()).min(nz.max(2));
        if tile >= nz {
            return analytic_fourierrec(raw, w, theta, nz, nproj, ncols, n, pad, pad_side, out);
        }
        let mut z0 = 0;
        while z0 < nz {
            let t = tile.min(nz - z0); // even: even tile, even remainder
            analytic_fourierrec(
                &raw[z0 * nproj * ncols..(z0 + t) * nproj * ncols],
                &w[z0 * nfreq2..(z0 + t) * nfreq2],
                theta,
                t,
                nproj,
                ncols,
                n,
                pad,
                pad_side,
                &mut out[z0 * n * n..(z0 + t) * n * n],
            )?;
            z0 += t;
        }
        Ok(())
    }

    /// Disk-streaming laminography: reconstruct the output rh volume tile-by-tile
    /// and hand each finished tile to `on_tile(rh0, tlen, data)` (`data` is
    /// `[tlen, n, n]`) instead of assembling the whole `[rh, n, n]` volume in
    /// host RAM. Returns `(rh, n, n)`.
    ///
    /// Lamino cannot band its *input* (the tilt couples every detector row into
    /// every output voxel, so the whole nz stack is needed), so this streams the
    /// *output*: filter the whole stack once into host memory, then process the
    /// output rh-tiles in rounds of `k = device count` — each round back-projects
    /// up to `k` tiles concurrently (one GPU each, reading the shared read-only
    /// filtered stack), then `on_tile` is called on the **main thread** in row
    /// order and each tile is dropped. Host peak is `sino + filtered stack + k
    /// tiles`, never the whole output. `on_tile` runs single-threaded, so the
    /// caller's writer never crosses threads (H5File is `!Send`).
    ///
    /// Numerically equal to the whole-volume [`CudaBackend::reconstruct`]
    /// laminography path (same filter-to-host + accumulate-per-angle-chunk), which
    /// itself matches the un-streamed single shot to the f32 floor.
    ///
    /// Fourierrec is not separable over the output rows: it reconstructs the
    /// whole volume into host `p00` before the first tile, so its host peak is
    /// `p00` plus one tile and `on_tile` is first called after all of the work.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reconstruct_lamino_streaming(
        sino: &Tomo<f32>,
        geom: &Geometry,
        algorithm: crate::params::Algorithm,
        params: &crate::params::ReconParams,
        norm: Option<&super::LamNorm>,
        cancel: Option<&CancelToken>,
        on_tile: &mut super::LaminoTileFn,
    ) -> Result<(usize, usize, usize)> {
        use crate::params::Algorithm;

        let Beam::Laminography { phi } = geom.beam else {
            return Err(Error::InvalidParam(
                "reconstruct_lamino_streaming requires a laminography beam".into(),
            ));
        };
        if params.dtype == crate::dtype::Dtype::F16 {
            return Err(Error::InvalidParam(
                "cuda laminography f16 path is not implemented; use the default f32 dtype".into(),
            ));
        }
        let raw = sinogram_view(sino);
        let (nz, nproj, ncols) = raw.dim();
        let n = params.num_gridx.unwrap_or(ncols);
        if n != ncols {
            return Err(Error::InvalidParam(format!(
                "cuda analytic reconstruct needs a square grid = detector width {ncols}; got {n}"
            )));
        }
        let theta = &geom.angles.0;
        if theta.len() != nproj {
            return Err(Error::ShapeMismatch {
                expected: format!("{nproj} angles"),
                found: theta.len().to_string(),
            });
        }
        // Fourier/USFFT laminography holds the whole output as `p00` and
        // emits its tiles from there; host peak is `p00` plus one tile.
        if matches!(algorithm, Algorithm::Fourierrec) {
            let lamino_angle_deg = lamino_tilt_deg(phi);
            let rh = params.lamino_height(nz, lamino_angle_deg);
            let pj = sino.as_layout(Layout::Projection); // [nproj, nz, ncols]
            let proj = pj
                .array
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous projection stack".into()))?;
            let devices = selected_devices();
            ck(
                unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
                "set_device",
            )?;
            analytic_lamino_fourierrec(
                proj,
                theta,
                LamFourierParams {
                    phi,
                    n,
                    rh,
                    center: geom.center.at(0),
                    filter: params.filter_name,
                },
                norm,
                cancel,
                on_tile,
            )?;
            return Ok((rh, n, n));
        }
        if !super::lamino_streams(algorithm) {
            return Err(Error::InvalidParam(format!(
                "cuda laminography supports Fbp/Linerec/Fourierrec only; got {algorithm:?}"
            )));
        }
        // Fbp/Linerec have no stage-1 upload to fuse into; they require a
        // pre-normalized sinogram (the caller runs `normalize_dataset` for them).
        if norm.is_some() {
            return Err(Error::InvalidParam(
                "cuda laminography fused normalization (LamNorm) is Fourierrec-only".into(),
            ));
        }
        let filter = make_fbp_filter(params.filter_name, ncols)?;
        let pad = filter.len();
        let pad_side = pad / 2 - ncols / 2;
        let w = build_filter_w(&filter, geom, nz, ncols, pad);
        let lamino_angle_deg = lamino_tilt_deg(phi);
        let rh = params.lamino_height(nz, lamino_angle_deg);

        let devices = selected_devices();
        ck(
            unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
            "set_device",
        )?;
        let (host_gf, angle_chunks) = lamino_filter_to_host(
            raw,
            &DevAngleWeights::upload(theta, geom.beam)?,
            &w,
            pad,
            pad_side,
            device_free_bytes(),
            cancel,
        )?;
        let host_gf: &[Vec<f32>] = &host_gf;
        let angle_chunks: &[(usize, usize)] = &angle_chunks;

        // Rounds of up to one memory tile (first-device budget/index bound) per
        // device, each split over the devices by the device rule, its parts
        // handed to `on_tile` in row order before the next round starts.
        let ncproj_max = angle_chunks.iter().map(|&(_, l)| l).max().unwrap_or(0);
        let ncz = lamino_ncz(n, nz, ncols, ncproj_max, device_free_bytes());
        let round = ncz.max(1) * devices.len().max(1);
        for (r0, rlen) in even_z_chunks(rh, rh.div_ceil(round).max(1)) {
            check_cancel(cancel)?;
            let parts = super::device_parts(rlen, 1, rlen * n * n * nproj, super::MIN_PART_WORK);
            let tiles = super::on_parts(&parts, &CancelToken::new(), |p| {
                let mut tile = vec![0.0f32; p.len * n * n];
                lamino_backproject_shard(
                    host_gf,
                    angle_chunks,
                    theta,
                    nz,
                    nproj,
                    ncols,
                    n,
                    phi,
                    r0 + p.start,
                    p.len,
                    rh,
                    device_free_bytes(),
                    &mut tile,
                )?;
                Ok(tile)
            })?;
            for (p, tile) in parts.iter().zip(tiles) {
                let arr = Array3::from_shape_vec((p.len, n, n), tile)
                    .map_err(|e| Error::InvalidParam(format!("cuda lamino tile shape: {e}")))?;
                on_tile(r0 + p.start, &Volume::new(arr))?;
            }
        }
        Ok((rh, n, n))
    }

    impl crate::backend::AnalyticReconstruct for CudaBackend {
        /// Fused, device-resident analytic reconstruction: upload the raw
        /// sinogram once, then pad → cuFFT filter → crop → back-projection
        /// (`Fbp`/`Linerec` via `cfunc_linerec`) or pack → `cfunc_fourierrec` →
        /// unpack (`Fourierrec`) — all on the device — and download the volume
        /// once. No per-stage host round-trips. Square grid (`n == ncols`).
        fn reconstruct(
            &self,
            sino: &Tomo<f32>,
            geom: &Geometry,
            algorithm: crate::params::Algorithm,
            params: &crate::params::ReconParams,
        ) -> Result<Volume<f32>> {
            use crate::backend::make_fbp_filter;
            use crate::params::Algorithm;

            // Parallel beam and laminography (tilted axis) are both handled here;
            // cone beam is not. Laminography routes to a dedicated out-of-core
            // single-GPU path below (its output z-extent and detector-row coupling
            // break the per-slice chunking the parallel path uses).
            if !matches!(geom.beam, Beam::Parallel | Beam::Laminography { .. }) {
                return Err(Error::InvalidParam(
                    "cuda analytic reconstruct supports parallel beam and laminography only".into(),
                ));
            }
            let s = sino.as_layout(Layout::Sinogram); // [nz, nproj, ncols], no copy if already
            let (nz, nproj, ncols) = s.array.dim();
            let n = params.num_gridx.unwrap_or(ncols);
            if n != ncols {
                return Err(Error::InvalidParam(format!(
                    "cuda analytic reconstruct needs a square grid = detector width {ncols}; got {n}"
                )));
            }
            let theta = &geom.angles.0;
            if theta.len() != nproj {
                return Err(Error::ShapeMismatch {
                    expected: format!("{nproj} angles"),
                    found: theta.len().to_string(),
                });
            }
            let raw = s
                .array
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;

            let filter = make_fbp_filter(params.filter_name, ncols)?;
            let pad = filter.len();
            let pad_side = pad / 2 - ncols / 2;
            let w = build_filter_w(&filter, geom, nz, ncols, pad);
            let nfreq2 = (pad / 2 + 1) * 2; // floats per z row of `w`

            // Laminography (tilted rotation axis): single GPU, out-of-core via
            // `analytic_lamino_stream`. The tilt couples every detector row into
            // every output voxel, so the parallel-beam per-slice/multi-GPU z-split
            // does not apply; the stack is instead chunked over projection angles
            // (accumulated) and output rh-tiles, and `rh` (recon height) differs
            // from the detector-row count `nz`. Only Fbp/Linerec (the direct
            // back-projector) and f32 are supported for now — fourierrec-lamino and
            // f16 are not wired.
            if let Beam::Laminography { phi } = geom.beam {
                if params.dtype == crate::dtype::Dtype::F16 {
                    return Err(Error::InvalidParam(
                        "cuda laminography f16 path is not implemented; use the default f32 dtype"
                            .into(),
                    ));
                }
                // Fourier/USFFT laminography (tomocupy `LamFourierRec`) — a distinct
                // whole-volume algorithm (not the linerec back-projector), so it
                // routes to its own device-resident orchestrator with the raw
                // (unfiltered; it ramp-filters internally) projections in projection
                // layout `[nproj, nz, n]`.
                if matches!(algorithm, Algorithm::Fourierrec) {
                    let lamino_angle_deg = lamino_tilt_deg(phi);
                    let rh = params.lamino_height(nz, lamino_angle_deg);
                    let pj = sino.as_layout(Layout::Projection); // [nproj, nz, ncols]
                    let proj = pj.array.as_slice().ok_or_else(|| {
                        Error::InvalidParam("non-contiguous projection stack".into())
                    })?;
                    let devices = selected_devices();
                    ck(
                        unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
                        "set_device",
                    )?;
                    // In-memory AnalyticReconstruct receives an already-normalized
                    // sinogram, so no fused correction (norm = None).
                    let mut vol = Vec::with_capacity(rh * n * n);
                    analytic_lamino_fourierrec(
                        proj,
                        theta,
                        LamFourierParams {
                            phi,
                            n,
                            rh,
                            center: geom.center.at(0),
                            filter: params.filter_name,
                        },
                        None,
                        None,
                        &mut |_, tile| {
                            vol.extend(tile.array.iter());
                            Ok(())
                        },
                    )?;
                    return Ok(Volume::new(
                        Array3::from_shape_vec((rh, n, n), vol)
                            .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?,
                    ));
                }
                if !super::lamino_streams(algorithm) {
                    return Err(Error::InvalidParam(format!(
                        "cuda laminography supports Fbp/Linerec/Fourierrec only; got {algorithm:?}"
                    )));
                }
                let lamino_angle_deg = lamino_tilt_deg(phi);
                let rh = params.lamino_height(nz, lamino_angle_deg);
                // Multi-GPU: shard the OUTPUT rh axis across devices. Unlike
                // parallel-beam FBP (which shards detector rows = output slices),
                // laminography needs the whole nz filtered stack for any output
                // slab, so filter ONCE on the first device into a host-resident
                // stack, then back-project disjoint rh ranges concurrently, one GPU
                // each, each reading the shared (read-only) filtered stack. Like the
                // FBP split this differs from single-GPU at the cuFFT floor (chunked
                // filter batch) but is internally deterministic.
                let parts = super::device_parts(rh, 1, rh * n * n * nproj, super::MIN_PART_WORK);
                let mut vol = vec![0.0f32; rh * n * n];
                if parts.len() == 1 {
                    super::on_parts_into(
                        &parts,
                        n * n,
                        &mut vol,
                        &CancelToken::new(),
                        |_, out| {
                            analytic_lamino_stream(
                                raw, &w, theta, nz, nproj, ncols, n, pad, pad_side, phi, rh, out,
                            )
                        },
                    )?;
                    return Ok(Volume::new(
                        Array3::from_shape_vec((rh, n, n), vol)
                            .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?,
                    ));
                }
                ck(
                    unsafe { ffi::tomoxide_cuda_set_device(parts[0].dev) },
                    "set_device",
                )?;
                let (host_gf, angle_chunks) = lamino_filter_to_host(
                    s.array.view(),
                    &DevAngleWeights::upload(&geom.angles.0, geom.beam)?,
                    &w,
                    pad,
                    pad_side,
                    device_free_bytes(),
                    None,
                )?;
                super::on_parts_into(&parts, n * n, &mut vol, &CancelToken::new(), |p, out| {
                    lamino_backproject_shard(
                        &host_gf,
                        &angle_chunks,
                        theta,
                        nz,
                        nproj,
                        ncols,
                        n,
                        phi,
                        p.start,
                        p.len,
                        rh,
                        device_free_bytes(),
                        out,
                    )
                })?;
                return Ok(Volume::new(
                    Array3::from_shape_vec((rh, n, n), vol)
                        .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?,
                ));
            }

            // Fourierrec packs slice pairs (s, s+nz/2) for the real-FFT path,
            // so it needs an even count, same rule as `streaming()`: pad an odd
            // stack (and its per-row filter weights) with a zero row and drop
            // it from the output volume.
            let nz_out = nz;
            let nz = match algorithm {
                Algorithm::Fourierrec => nz + nz % 2,
                _ => nz,
            };
            let padded: Vec<f32>;
            let raw = if nz != nz_out {
                let mut v = Vec::with_capacity(nz * nproj * ncols);
                v.extend_from_slice(raw);
                v.resize(nz * nproj * ncols, 0.0);
                padded = v;
                &padded[..]
            } else {
                raw
            };
            let mut w = w;
            w.resize(nz * nfreq2, 0.0);

            // Half-precision path (tomocupy `--dtype float16`): single GPU, whole
            // stack in one chunk. The half cuFFT filter needs a power-of-two
            // transform width, so `pad` must be a power of two. f16 tiling, the
            // async pipeline, and the multi-GPU split are not implemented here yet
            // (f16 already doubles the per-GPU capacity); a stack too large for one
            // device surfaces as a `cudaMalloc` failure.
            if params.dtype == crate::dtype::Dtype::F16 {
                if !pad.is_power_of_two() {
                    return Err(Error::InvalidParam(format!(
                        "cuda f16 analytic path needs a power-of-two padded width (half cuFFT); \
                         filter pad={pad}. Use a power-of-two detector width, or the default f32 dtype."
                    )));
                }
                let devices = selected_devices();
                ck(
                    unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
                    "set_device",
                )?;
                let vol = match algorithm {
                    Algorithm::Fbp | Algorithm::Linerec => {
                        analytic_fbp_stream_f16(raw, &w, theta, nz, nproj, ncols, n, pad, pad_side)?
                    }
                    Algorithm::Fourierrec => {
                        // nz is even here by the pad above.
                        analytic_fourierrec_f16(raw, &w, theta, nz, nproj, ncols, n, pad, pad_side)?
                    }
                    other => {
                        return Err(Error::InvalidParam(format!(
                            "cuda f16 analytic reconstruct: unsupported algorithm {other:?}"
                        )))
                    }
                };
                let mut vol = vol;
                vol.truncate(nz_out * n * n);
                return Ok(Volume::new(
                    Array3::from_shape_vec((nz_out, n, n), vol)
                        .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?,
                ));
            }

            // Each slice is reconstructed from its own sinogram rows alone, so the
            // z-stack splits into one contiguous part per device. The cuFFT filter
            // batch is the part's and cuFFT picks its algorithm by batch size, so a
            // split volume differs from one device's at the f32 FFT floor: ~1e-7
            // relative for fbp, ~1e-5 of the peak for fourierrec, which also
            // pairs slices within its part. Parts write the volume in place.
            type SliceStream = fn(
                &[f32],
                &[f32],
                &[f32],
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                &mut [f32],
            ) -> Result<()>;
            let stream: SliceStream = match algorithm {
                Algorithm::Fbp | Algorithm::Linerec => analytic_fbp_stream,
                // nz is even here by the pad above, and so is every part.
                Algorithm::Fourierrec => analytic_fourierrec_stream,
                other => {
                    return Err(Error::InvalidParam(format!(
                        "cuda analytic reconstruct: unsupported algorithm {other:?}"
                    )))
                }
            };
            let granule = if algorithm == Algorithm::Fourierrec {
                2
            } else {
                1
            };
            let parts = super::device_parts(nz, granule, nz * n * n * nproj, super::MIN_PART_WORK);
            let w: &[f32] = &w;
            let mut vol = vec![0.0f32; nz * n * n];
            super::on_parts_into(&parts, n * n, &mut vol, &CancelToken::new(), |p, out| {
                let (a, len) = (p.start, p.len);
                stream(
                    &raw[a * nproj * ncols..(a + len) * nproj * ncols],
                    &w[a * nfreq2..(a + len) * nfreq2],
                    theta,
                    len,
                    nproj,
                    ncols,
                    n,
                    pad,
                    pad_side,
                    out,
                )
            })?;
            vol.truncate(nz_out * n * n);
            Ok(Volume::new(
                Array3::from_shape_vec((nz_out, n, n), vol)
                    .map_err(|e| Error::InvalidParam(format!("cuda volume shape: {e}")))?,
            ))
        }

        /// Reuse one set of device handles + uploaded grids across all streaming
        /// chunks (see `CudaFbpStream`). Handle-reusing for FBP/Linerec
        /// (`cfunc_filter`/`cfunc_linerec`), Fourierrec (`cfunc_fourierrec`), and
        /// lprec (the `LpRecDev` grids — built once here, not per chunk). Gridrec
        /// returns `None` and the caller falls back to per-chunk
        /// [`reconstruct`](crate::backend::AnalyticReconstruct::reconstruct).
        /// Binds the first selected device, as the f16 one-shot path does, since
        /// the handles are device-resident.
        fn streaming(
            &self,
            algorithm: crate::params::Algorithm,
            params: &crate::params::ReconParams,
            geom: &Geometry,
            ncols: usize,
            max_nz: usize,
        ) -> Result<Option<Box<dyn StreamingAnalytic>>> {
            use crate::params::Algorithm;
            if geom.beam != Beam::Parallel
                || !matches!(
                    algorithm,
                    Algorithm::Fbp | Algorithm::Linerec | Algorithm::Fourierrec | Algorithm::Lprec
                )
            {
                return Ok(None);
            }
            let n = params.num_gridx.unwrap_or(ncols);
            if n != ncols {
                return Ok(None); // square-grid only, like `reconstruct`
            }
            let f16 = params.dtype == crate::dtype::Dtype::F16;
            let fourier = matches!(algorithm, Algorithm::Fourierrec);
            let is_lprec = matches!(algorithm, Algorithm::Lprec);
            // Fourierrec packs slice pairs (s, s+max_nz/2) for the real-FFT
            // path, so it needs an even count. Allocate the stream at the
            // padded capacity; chunks smaller than capacity go through the
            // existing partial-chunk path (zeroed sino tail in
            // `reconstruct_chunk*`, tail rows dropped in `finish_recon`),
            // which never reads the pad rows as data.
            let max_nz = if fourier { max_nz + max_nz % 2 } else { max_nz };
            // lprec's gather/scatter + spline runtime is f32-only (no f16 port);
            // f16 lprec falls back to the per-chunk host-interp path.
            if is_lprec && f16 {
                return Ok(None);
            }
            // `make_fbp_filter` pads to `(4·ncols).next_power_of_two()`, always a
            // power of two, so the f16 half-cuFFT width constraint holds by
            // construction (mirrors the assert in `reconstruct`).
            let filter = make_fbp_filter(params.filter_name, ncols)?;
            let devices = selected_devices();
            ck(
                unsafe { ffi::tomoxide_cuda_set_device(*devices.first().unwrap_or(&0)) },
                "set_device",
            )?;
            // Build + upload the lprec grids once for the whole stream (the chunk
            // loop reuses them); other methods carry no grids.
            let lprec = if is_lprec {
                crate::recon::lprec::require_even_half_turn(&geom.angles.0)?;
                Some(LpRecDev::new(n, geom.angles.0.len())?)
            } else {
                None
            };
            let recon = CudaFbpStream::new(
                filter,
                &geom.angles.0,
                ncols,
                n,
                max_nz,
                f16,
                fourier,
                lprec,
            )?;
            Ok(Some(Box::new(recon)))
        }
    }

    impl FbpFilter for CudaBackend {
        /// FBP filter via the shared [`make_fbp_filter`].
        fn make_filter(&self, name: FilterName, n: usize) -> Result<Vec<f32>> {
            make_fbp_filter(name, n)
        }

        /// FBP filtering on the GPU via tomocupy's `cfunc_filter` (cuFFT R2C →
        /// ×w → C2R). The complex weight `w` folds the same ramp, signed-
        /// frequency centre-shift phase, and `1/ne` normalization the CPU
        /// `FbpFilter` uses, so the result matches the CPU filter (to the FFT
        /// f32 floor). Edge-replicate padding to `ne = filter.len()`.
        fn apply(&self, sino: &mut Tomo<f32>, filter: &[f32], geom: &Geometry) -> Result<()> {
            let pad = filter.len();
            if pad == 0 {
                return Err(Error::InvalidParam("empty filter".into()));
            }
            let orig = sino.layout;
            let s = sino.as_layout(Layout::Sinogram); // [nz, nproj, ncols], no copy if already
            let (nz, nproj, ncols) = s.array.dim();
            if pad < ncols {
                return Err(Error::ShapeMismatch {
                    expected: format!(">= {ncols} (n_cols)"),
                    found: pad.to_string(),
                });
            }
            let pad_side = pad / 2 - ncols / 2;
            let src = s
                .array
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;

            // Complex weight `w` [nz, pad/2+1] — small (≈ nz·pad·8 B) and
            // per-z (folds `geom.center.at(z)`). Built whole once, then sliced by
            // z-tile so each tile keeps its own slices' centre-shift phases.
            let nfreq = pad / 2 + 1;
            let w = build_filter_w(filter, geom, nz, ncols, pad);

            // The padded device buffer `tile·nproj·pad` and the filter's internal
            // R2C buffer index in 32-bit `int`, so the z-stack is processed in
            // tiles kept strictly under 2³¹ elements and inside free memory (same
            // overflow class the fused path tiles via `analytic_fbp_stream`).
            // Unfiltered `nz·nproj·pad` faulted lprec at nd=2048, nz=256 (= 2³¹).
            let tile = filter_tile_z(nproj, pad, device_free_bytes()).min(nz.max(1));
            let mut out = vec![0.0f32; nz * nproj * ncols];
            let mut z0 = 0;
            while z0 < nz {
                let tz = tile.min(nz - z0);

                // Padded real sinogram for this z-tile [tz, nproj, pad],
                // edge-replicated borders.
                let mut g = vec![0.0f32; tz * nproj * pad];
                for z in 0..tz {
                    for p in 0..nproj {
                        let row = ((z0 + z) * nproj + p) * ncols;
                        let first = src[row];
                        let last = src[row + ncols - 1];
                        let dst = (z * nproj + p) * pad;
                        for x in 0..pad_side {
                            g[dst + x] = first;
                        }
                        for x in 0..ncols {
                            g[dst + pad_side + x] = src[row + x];
                        }
                        for x in (pad_side + ncols)..pad {
                            g[dst + x] = last;
                        }
                    }
                }

                let g_dev = DevBuf::from_host_f32(&g)?;
                let w_dev = DevBuf::from_host_f32(&w[z0 * nfreq * 2..(z0 + tz) * nfreq * 2])?;
                let handle = Handle::new(
                    unsafe { ffi::tomoxide_filter_new(nproj, tz, pad) },
                    ffi::tomoxide_filter_free,
                    "cfunc_filter",
                )?;
                unsafe {
                    ck(
                        // Unweighted: `recon::recon` weighs the filtered angles
                        // itself, and this filter is the CPU one's twin.
                        ffi::tomoxide_filter_apply(
                            handle.ptr,
                            g_dev.ptr,
                            w_dev.ptr,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                        ),
                        "filter_apply",
                    )?;
                }
                let rc = unsafe { ffi::tomoxide_cuda_sync() };
                drop(handle);
                if rc != 0 {
                    return Err(Error::Backend(format!("cuda filter sync failed ({rc})")));
                }
                g_dev.to_host_f32(&mut g)?;

                // Crop the centred [pad_side, pad_side+ncols) window back to ncols
                // into this tile's z-slices of the output.
                for z in 0..tz {
                    for p in 0..nproj {
                        let dst = ((z0 + z) * nproj + p) * ncols;
                        let srcp = (z * nproj + p) * pad + pad_side;
                        out[dst..dst + ncols].copy_from_slice(&g[srcp..srcp + ncols]);
                    }
                }
                z0 += tz;
            }

            let arr = Array3::from_shape_vec((nz, nproj, ncols), out)
                .map_err(|e| Error::InvalidParam(format!("cuda filter shape: {e}")))?;
            *sino = Tomo::new(arr, Layout::Sinogram).to_layout(orig);
            Ok(())
        }
    }

    thread_local! {
        /// The devices of this thread's innermost [`super::DeviceScope`].
        static SCOPE: RefCell<Option<Vec<i32>>> = const { RefCell::new(None) };
    }

    /// The scope a [`super::DeviceScope`] replaced, back when dropped.
    pub(crate) struct Restore(Option<Vec<i32>>);

    pub(super) fn enter(devices: &[i32]) -> Result<Restore> {
        let count = unsafe { ffi::tomoxide_cuda_device_count() }.max(0);
        let Some(&first) = devices.first() else {
            return Err(Error::InvalidParam("a device scope names no device".into()));
        };
        if let Some(d) = devices.iter().find(|&&d| d < 0 || d >= count) {
            return Err(Error::InvalidParam(format!(
                "CUDA device {d}: this process sees {count}"
            )));
        }
        ck(
            unsafe { ffi::tomoxide_cuda_set_device(first) },
            "set_device",
        )?;
        Ok(Restore(SCOPE.with(|s| s.replace(Some(devices.to_vec())))))
    }

    impl Drop for Restore {
        fn drop(&mut self) {
            let outer = self.0.take();
            // Outside every scope the current device stays: making another
            // current would create a context on a device the work never used.
            if let Some(&dev) = outer.as_ref().and_then(|d| d.first()) {
                let _ = unsafe { ffi::tomoxide_cuda_set_device(dev) };
            }
            SCOPE.with(|s| *s.borrow_mut() = outer);
        }
    }

    /// [`super::on_parts`]' runs, each part's result in part order.
    pub(super) fn on_parts<T: Send>(
        parts: &[super::DevicePart],
        f: impl Fn(super::DevicePart) -> Result<T> + Sync,
    ) -> Vec<Result<T>> {
        let run = |p: super::DevicePart| -> Result<T> {
            let _scope = super::DeviceScope::enter(&[p.dev])?;
            f(p)
        };
        let Some((&first, rest)) = parts.split_first() else {
            return Vec::new();
        };
        if rest.is_empty() {
            return vec![run(first)];
        }
        std::thread::scope(|s| {
            let others: Vec<_> = rest
                .iter()
                .map(|&p| {
                    s.spawn(move || {
                        let r = run(p);
                        // The thread ends here; its cuFFT plans would stay on
                        // the device until the process does.
                        let _ = unsafe { ffi::tomoxide_fft_release_thread() };
                        r
                    })
                })
                .collect();
            let mut out = vec![run(first)];
            out.extend(others.into_iter().map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(Error::Backend("cuda device worker panicked".into())))
            }));
            out
        })
    }

    /// Devices to spread the per-slice loop over: this thread's
    /// [`super::DeviceScope`]'s, else **all** visible devices (multi-GPU);
    /// `TOMOXIDE_CUDA_DEVICES` overrides the default with a comma-separated
    /// index list — e.g. `0` pins a single GPU, `0,2` uses two. Out-of-range /
    /// unparsable entries are dropped; an empty result falls back to device 0.
    /// A thread running one device's part of a split job ([`on_parts`]) sees
    /// that device alone.
    pub(super) fn selected_devices() -> Vec<i32> {
        if let Some(devices) = SCOPE.with(|s| s.borrow().clone()) {
            return devices;
        }
        let count = unsafe { ffi::tomoxide_cuda_device_count() }.max(0);
        if let Ok(s) = std::env::var("TOMOXIDE_CUDA_DEVICES") {
            if !s.trim().is_empty() {
                let v: Vec<i32> = s
                    .split(',')
                    .filter_map(|t| t.trim().parse::<i32>().ok())
                    .filter(|&d| d >= 0 && d < count)
                    .collect();
                return if v.is_empty() { vec![0] } else { v };
            }
        }
        if count <= 0 {
            vec![0]
        } else {
            (0..count).collect()
        }
    }

    /// Hard ceiling on a single CUDA buffer's element count. The vendored
    /// tomocupy kernels compute linear indices in 32-bit `int`, so any buffer
    /// whose element count reaches 2³¹ overflows to a negative index and writes
    /// out of bounds (SIGSEGV). Streaming keeps every tile's largest buffer
    /// strictly under this — independent of how much memory is free.
    const I32_INDEX_LIMIT: usize = i32::MAX as usize; // 2³¹ − 1

    /// Free memory (bytes) on the **current** device. Caller must have already
    /// `cudaSetDevice`'d the device it means to allocate on. Falls back to a
    /// conservative 2 GiB if the query fails, so streaming still makes progress.
    fn device_free_bytes() -> usize {
        // Test/debug hook: cap the reported free memory to force the streaming
        // tiler + async pipeline onto stacks that would otherwise fit one chunk
        // (the only way to exercise the out-of-core path on a large GPU).
        if let Some(v) = std::env::var_os("TOMOXIDE_CUDA_MAX_FREE_BYTES") {
            if let Some(n) = v.to_str().and_then(|s| s.trim().parse::<usize>().ok()) {
                return n;
            }
        }
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { ffi::tomoxide_cuda_mem_info(&mut free, &mut total) };
        if rc == 0 && free > 0 {
            free
        } else {
            2 * 1024 * 1024 * 1024
        }
    }

    /// Total memory (bytes) on the **current** device. Caller must have already
    /// `cudaSetDevice`'d the device it means to query. Falls back to a
    /// conservative 8 GiB if the query fails.
    ///
    /// Used to size the per-slice worker pool: unlike free memory, total is a
    /// stable property of the GPU and does not shrink as thread-local cuFFT plan
    /// caches fill up, so the in-flight cap it yields is the same on every
    /// reconstruction (free memory would collapse the cap once plans are cached).
    fn device_total_bytes() -> usize {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { ffi::tomoxide_cuda_mem_info(&mut free, &mut total) };
        if rc == 0 && total > 0 {
            total
        } else {
            8 * 1024 * 1024 * 1024
        }
    }

    /// Largest z-tile for the fused Fbp/Linerec path on the current device.
    /// Bounded by BOTH (a) the 32-bit index ceiling on the padded buffer
    /// `tile·nproj·pad`, and (b) ~80% of free device memory against the
    /// per-z footprint (sino + padded + cropped + volume + the filter's own
    /// internal R2C buffers, ≈ padded again). When `tex_array` is set (the f16
    /// path), one more cropped-sinogram-sized buffer is added for
    /// cfunc_linerec's hardware-interpolation texture array. Always ≥ 1.
    fn fbp_tile_z(
        nproj: usize,
        ncols: usize,
        n: usize,
        pad: usize,
        free_bytes: usize,
        tex_array: bool,
    ) -> usize {
        let fsz = std::mem::size_of::<f32>();
        // Per-z device bytes (conservative: cfunc_filter allocates ~one more
        // padded buffer internally, so count `nproj·pad` twice). The trailing
        // `nproj·ncols` (f16 only) is cfunc_linerec's layered texture array,
        // a second copy of the cropped filtered sinogram, so tiling does not
        // OOM on it.
        let tex = if tex_array { nproj * ncols } else { 0 };
        let per_z = (nproj * ncols + 2 * nproj * pad + nproj * ncols + n * n + tex) * fsz;
        let by_mem = (free_bytes / 100 * 80) / per_z.max(1);
        // 88% of 2³¹ over the dominant per-z stride leaves >200M headroom for the
        // in-plane offset terms the kernels add on top of `z·nproj·pad`.
        let by_idx = (I32_INDEX_LIMIT / 100 * 88) / (nproj * pad).max(1);
        by_mem.min(by_idx).max(1)
    }

    /// Split `nz` into `k` contiguous chunks whose lengths differ by at most one
    /// (the first `nz % k` chunks get one extra slice), as `(start, len)` pairs
    /// summing to `nz`.
    fn even_z_chunks(nz: usize, k: usize) -> Vec<(usize, usize)> {
        let base = nz / k;
        let rem = nz % k;
        let mut chunks = Vec::with_capacity(k);
        let mut z0 = 0;
        for i in 0..k {
            let len = base + if i < rem { 1 } else { 0 };
            chunks.push((z0, len));
            z0 += len;
        }
        chunks
    }

    /// Largest z-tile for the **composed** FBP filter (`FbpFilter::apply`, used by
    /// the gridrec/lprec path, which filters before its own back-projection).
    /// Same 32-bit ceiling as the fused path: the padded device buffer
    /// `tile·nproj·pad` and the filter's internal R2C complex buffer both index
    /// in `int`, so a single tile of `nz·nproj·pad ≥ 2³¹` overflows (lprec at
    /// nd=2048, nz=256 hits exactly 2³¹ and SIGSEGVs). Bound by 88% of 2³¹ over
    /// `nproj·pad` and ~80% of free memory over the per-z device footprint
    /// (padded buffer + the internal R2C buffer, ≈ padded again).
    fn filter_tile_z(nproj: usize, pad: usize, free_bytes: usize) -> usize {
        let fsz = std::mem::size_of::<f32>();
        let per_z = 2 * nproj * pad * fsz;
        let by_mem = (free_bytes / 100 * 80) / per_z.max(1);
        let by_idx = (I32_INDEX_LIMIT / 100 * 88) / (nproj * pad).max(1);
        by_mem.min(by_idx).max(1)
    }

    /// Largest z-tile (in real slices) for the fused Fourierrec path. The
    /// oversampled grid is `(2n+2m)²` complex per *pair* (= 2 real slices), and
    /// `cfunc_fourierrec` indexes it with `int`, so the pair count
    /// `tile/2 · (2n+2m)²` must stay under the 32-bit ceiling; memory is bounded
    /// by the same grid (`fde`) which dominates. Returned value is **even**
    /// (pairs) and ≥ 2.
    fn fourierrec_tile_z(nproj: usize, n: usize, pad: usize, free_bytes: usize) -> usize {
        let fsz = std::mem::size_of::<f32>();
        // m = ceil(2n·(1/π)·sqrt(-mu·ln eps + (mu·n)²/4)) with eps=1e-3; for the
        // sizes we run this is 4, so 2n+2m = 2n+8.
        let stride = 2 * n + 8;
        let grid_pair = stride * stride * 2 * fsz; // real2 grid per pair (fde)
                                                   // Per-pair device bytes: fde grid + padded/cropped/packed/output buffers
                                                   // (≈ 2·nproj·pad real for the padded stages, plus n·n complex output).
        let per_pair = grid_pair + (2 * nproj * pad + 4 * n * n) * fsz;
        let by_mem = (free_bytes / 100 * 80) / per_pair.max(1); // pairs
                                                                // 88% of 2³¹, in *pairs*, bounded by BOTH index-bearing stages: the
                                                                // padded buffer (`z·nproj·pad`, z = 2·pairs real slices) and the
                                                                // oversampled grid (`pair·stride²`). The grid's gather adds an in-plane
                                                                // offset up to ~6n·stride on top, which the 12% headroom absorbs.
        let margin = I32_INDEX_LIMIT / 100 * 88;
        let by_pad = margin / (2 * nproj * pad).max(1);
        let by_grid = margin / (stride * stride).max(1);
        let pairs = by_mem.min(by_pad).min(by_grid).max(1);
        (pairs * 2).max(2)
    }

    /// The pool [`for_each_slice`](crate::backend::Fft::for_each_slice) runs
    /// device `dev`'s slices on when `devices` devices share the host cores:
    /// [`slice_pool`] sized to the device's in-flight cap, so a device has the
    /// same pool whichever thread or part asks for it first.
    fn device_slice_pool(dev: i32, devices: usize, n: usize) -> Result<&'static ThreadPool> {
        let cores = std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1);
        let threads = (cores / devices.max(1)).max(1);
        let total = {
            let _scope = super::DeviceScope::enter(&[dev])?;
            device_total_bytes()
        };
        Ok(slice_pool(dev, max_inflight(n, total, threads)))
    }

    /// A device-pinned rayon pool sized to exactly `nthreads`, built once per
    /// `(device, nthreads)` and cached for the process lifetime.
    ///
    /// The per-slice loop runs here instead of on the full host-core pool so that
    /// the number of *distinct* worker threads equals the in-flight cap. That
    /// matters because each worker lazily creates a **thread-local cuFFT plan**
    /// (see `cuda/fft.cu`) that is never destroyed: if the loop fanned across all
    /// 96 host cores, up to 96 oversampled `(2n)²` plan workspaces would
    /// accumulate and exhaust VRAM at large `n` (one GPU OOMs, or the next
    /// reconstruction sees no free memory and collapses to a serial cap). Pinning
    /// the loop to `nthreads = max_inflight` makes plan-count == concurrency ==
    /// cap by construction — one number governs both. Pools are leaked (process
    /// lifetime) so plans persist and are reused; only a
    /// handful of distinct `(device, nthreads)` keys arise per run.
    fn slice_pool(device: i32, nthreads: usize) -> &'static ThreadPool {
        static REG: OnceLock<Mutex<HashMap<(i32, usize), &'static ThreadPool>>> = OnceLock::new();
        let reg = REG.get_or_init(|| Mutex::new(HashMap::new()));
        let mut m = reg.lock().unwrap();
        if let Some(p) = m.get(&(device, nthreads)) {
            return p;
        }
        let pool: &'static ThreadPool = Box::leak(Box::new(
            ThreadPoolBuilder::new()
                .num_threads(nthreads.max(1))
                .start_handler(move |_| {
                    // A start handler cannot return an error and `device` is in
                    // range; a refused bind leaves the worker on device 0. The
                    // worker serves `device` alone for life: its scope is never
                    // dropped.
                    if let Ok(scope) = super::DeviceScope::enter(&[device]) {
                        std::mem::forget(scope);
                    }
                })
                .build()
                .expect("build cuda slice pool"),
        ));
        m.insert((device, nthreads), pool);
        pool
    }

    /// How many per-slice reconstructions may run concurrently on one device —
    /// which is also the worker-thread count handed to [`slice_pool`], so it
    /// bounds VRAM by construction (one thread ⇒ one in-flight slice ⇒ one
    /// persistent cuFFT plan).
    ///
    /// Each worker holds, for the lifetime of the process, an oversampled `(2n)²`
    /// cuFFT plan workspace, plus — while a slice is in flight — its `(2n)²`
    /// complex grid and padded staging buffers. The persistent plan dominates at
    /// large `n`, so the budget is taken against **total** device memory (a stable
    /// figure) rather than free memory: free memory shrinks as plans are cached,
    /// which would make the cap collapse on the second reconstruction. Cap at
    /// ~70% of total over a per-slice footprint of 6× the `(2n)²` grid (grid +
    /// plan workspace + staging), clamped to the host-core budget. Smaller `n`
    /// clamps to the pool size (plans are tiny, full host parallelism is kept).
    /// `TOMOXIDE_CUDA_MAX_INFLIGHT` overrides the computed value.
    fn max_inflight(n: usize, total_bytes: usize, pool_threads: usize) -> usize {
        if let Ok(s) = std::env::var("TOMOXIDE_CUDA_MAX_INFLIGHT") {
            if let Ok(v) = s.trim().parse::<usize>() {
                if v >= 1 {
                    return v.min(pool_threads);
                }
            }
        }
        // 6× the (2n)² complex grid covers the persistent plan workspace + the
        // in-flight grid + padded staging; calibrated so large-n fits VRAM with
        // headroom (e.g. n=2048 → ~27 of 32 GB) while small-n stays pool-bound.
        let per_slice = 6 * (2 * n) * (2 * n) * std::mem::size_of::<crate::dtype::Complex32>();
        let by_mem = (total_bytes / 100 * 70) / per_slice.max(1);
        by_mem.clamp(1, pool_threads.max(1))
    }

    impl crate::backend::Fft for CudaBackend {
        /// Fan the per-slice loop across the selected GPUs (and host cores).
        /// Slices are partitioned into one contiguous part per device by the
        /// device rule; each part runs on that device's `slice_pool` — a pinned
        /// pool sized to the device's in-flight cap — all devices concurrently.
        ///
        /// Bit-identical regardless of device count: each slice's cuFFT uses a
        /// fixed per-slice batch (independent of how slices are spread), and the
        /// host gather/deapodize is deterministic f32 — so gridrec/lprec/phase
        /// give max|Δ|=0 single-GPU vs multi-GPU. (This is *not* true of the
        /// fused filter path, whose batch scales with the chunk; see
        /// `analytic_fbp_chunk`'s caller.) Note gridrec is host-gather bound:
        /// one GPU already saturates the host cores, so extra GPUs help the
        /// GPU-heavier lprec/phase far more than gridrec.
        fn for_each_slice(
            &self,
            out: &mut Array3<f32>,
            f: &(dyn Fn(usize, ArrayViewMut2<f32>) -> Result<()> + Sync),
        ) -> Result<()> {
            let n = out.shape()[1]; // square recon grid width, before `out` is borrowed
                                    // The device rule without a minimum: a slice's cost is its caller's
                                    // (gridrec, lprec, phase), not known here.
            let parts = super::split_parts(&selected_devices(), out.shape()[0], 1, usize::MAX, 1);
            let mut slabs = out.axis_iter_mut(Axis(0));
            let chunks: Vec<Mutex<Vec<ArrayViewMut2<f32>>>> = parts
                .iter()
                .map(|p| Mutex::new(slabs.by_ref().take(p.len).collect()))
                .collect();
            super::on_parts(&parts, &CancelToken::new(), |p| {
                let i = parts.iter().position(|q| q.start == p.start).unwrap_or(0);
                let chunk = std::mem::take(
                    &mut *chunks[i]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
                // A pinned pool sized to the device's `max_inflight`, so the
                // in-flight slice count == worker count == persistent cuFFT plan
                // count (see `slice_pool` / `max_inflight`).
                let pool = device_slice_pool(p.dev, parts.len(), n)?;
                pool.install(|| {
                    chunk
                        .into_par_iter()
                        .enumerate()
                        .try_for_each(|(i, slab)| f(p.start + i, slab))
                })
            })
            .map(drop)
        }

        fn fft_1d(
            &self,
            buf: &mut [crate::dtype::Complex32],
            len: usize,
            batch: usize,
            inverse: bool,
        ) -> Result<()> {
            if len == 0 || batch == 0 {
                return Ok(());
            }
            if buf.len() != len * batch {
                return Err(Error::ShapeMismatch {
                    expected: (len * batch).to_string(),
                    found: buf.len().to_string(),
                });
            }
            let flat = complex_as_f32_mut(buf);
            with_fft_scratch(std::mem::size_of_val(flat), |d| {
                d.copy_from_host_f32(flat)?;
                ck(
                    unsafe { ffi::tomoxide_fft_1d(d.ptr, len, batch, inverse as i32) },
                    "fft_1d",
                )?;
                d.to_host_f32(flat)
            })
        }

        fn fft_2d(
            &self,
            buf: &mut [crate::dtype::Complex32],
            rows: usize,
            cols: usize,
            batch: usize,
            inverse: bool,
        ) -> Result<()> {
            if rows == 0 || cols == 0 || batch == 0 {
                return Ok(());
            }
            if buf.len() != rows * cols * batch {
                return Err(Error::ShapeMismatch {
                    expected: (rows * cols * batch).to_string(),
                    found: buf.len().to_string(),
                });
            }
            let flat = complex_as_f32_mut(buf);
            with_fft_scratch(std::mem::size_of_val(flat), |d| {
                d.copy_from_host_f32(flat)?;
                ck(
                    unsafe { ffi::tomoxide_fft_2d(d.ptr, rows, cols, batch, inverse as i32) },
                    "fft_2d",
                )?;
                d.to_host_f32(flat)
            })
        }
    }

    /// Reinterpret a `Complex32` slice as the equivalent interleaved
    /// `[re, im, …]` f32 slice — zero-copy, both for upload and for receiving the
    /// transform back in place.
    ///
    /// Sound because `Complex32 = num_complex::Complex<f32>` is `#[repr(C)]` with
    /// fields `{ re: f32, im: f32 }`, so `N` complex values occupy exactly the
    /// same bytes as `2N` contiguous f32 (matching cuFFT's `cufftComplex`). This
    /// replaces the per-call interleave/deinterleave `Vec<f32>` allocate-and-copy
    /// in `fft_1d`/`fft_2d` — the dominant host overhead of the composed path.
    fn complex_as_f32_mut(buf: &mut [crate::dtype::Complex32]) -> &mut [f32] {
        let len = buf.len() * 2;
        unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut f32, len) }
    }

    impl Elementwise for CudaBackend {
        /// `(data − mean(dark)) / (mean(flat) − mean(dark))` on the GPU (tomocupy
        /// `darkflat_correction`), the flat blended per projection when it was
        /// taken before and after the scan. Frame averages are computed
        /// host-side; the per-projection broadcast runs on the device.
        fn darkflat(
            &self,
            data: &mut Tomo<f32>,
            flat: &Frames<f32>,
            dark: &Frames<f32>,
        ) -> Result<()> {
            use_selected_device()?;
            let ops = darkflat_frames(flat, dark)?;

            let restore = data.layout == Layout::Sinogram;
            if restore {
                *data = data.to_layout(Layout::Projection);
            }
            let (nproj, nz, nx) = data.array.dim();
            ops.check(nproj, nz, nx)?;
            {
                let host = data
                    .array
                    .as_slice()
                    .ok_or_else(|| Error::InvalidParam("non-contiguous data".into()))?;
                let d_data = DevBuf::from_host_f32(host)?;
                let d_ops = DevDarkFlat::upload(&ops)?;
                let rc = unsafe { d_ops.apply(d_data.ptr, 0, nproj, nz, nx, std::ptr::null_mut()) };
                if rc != 0 {
                    return Err(Error::Backend(format!("cuda darkflat failed ({rc})")));
                }
                let sync = unsafe { ffi::tomoxide_cuda_sync() };
                if sync != 0 {
                    return Err(Error::Backend(format!(
                        "cuda darkflat sync failed ({sync})"
                    )));
                }
                let out = data
                    .array
                    .as_slice_mut()
                    .ok_or_else(|| Error::InvalidParam("non-contiguous data".into()))?;
                d_data.to_host_f32(out)?;
            }
            if restore {
                *data = data.to_layout(Layout::Sinogram);
            }
            Ok(())
        }

        /// In-place `−ln(max(x, 1e-6))` (non-finite → 0) on the GPU.
        fn minus_log(&self, data: &mut Tomo<f32>) -> Result<()> {
            use_selected_device()?;
            let n = data.array.len();
            let host = data
                .array
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous data".into()))?;
            let d_data = DevBuf::from_host_f32(host)?;
            let rc = unsafe { ffi::tomoxide_minuslog(d_data.ptr, n, std::ptr::null_mut()) };
            if rc != 0 {
                return Err(Error::Backend(format!("cuda minus_log failed ({rc})")));
            }
            let sync = unsafe { ffi::tomoxide_cuda_sync() };
            if sync != 0 {
                return Err(Error::Backend(format!(
                    "cuda minus_log sync failed ({sync})"
                )));
            }
            let out = data
                .array
                .as_slice_mut()
                .ok_or_else(|| Error::InvalidParam("non-contiguous data".into()))?;
            d_data.to_host_f32(out)?;
            Ok(())
        }
    }

    impl FourierReconstruct for CudaBackend {
        /// Fourier-gridding reconstruction via tomocupy's `cfunc_fourierrec`.
        ///
        /// The kernel processes `nz/2` **complex** slice-pairs: slice `s` and
        /// `s + nz/2` of the filtered sinogram are packed into the real/imag of
        /// one complex slice (tomocupy `FourierRec.backprojection`), and the
        /// output volume is de-interleaved the same way. Requires an even slice
        /// count and a square grid `n == ncols`. The FBP filter (incl. the
        /// rotation-centre shift) is applied by the caller, so the kernel is
        /// centre-agnostic. Output carries tomocupy's grid convention (verified
        /// by scale/flip-invariant correlation vs the CPU `fourierrec`).
        fn reconstruct(
            &self,
            filtered: &Tomo<f32>,
            geom: &Geometry,
            n: usize,
        ) -> Result<Volume<f32>> {
            let s = filtered.as_layout(Layout::Sinogram); // [nz, nproj, ncols], no copy if already
            let nz_out = s.n_rows();
            let nproj = s.n_angles();
            let ncols = s.n_cols();
            // The complex pairing needs an even slice count; pad an odd stack
            // with one zero slice (same batch-domain rule as the analytic
            // paths) and drop the pad row from the output.
            let nz = nz_out + nz_out % 2;
            if n != ncols {
                return Err(Error::InvalidParam(format!(
                    "cuda fourierrec needs a square grid = detector width {ncols}; got {n}"
                )));
            }
            let theta = &geom.angles.0;
            if theta.len() != nproj {
                return Err(Error::ShapeMismatch {
                    expected: format!("{nproj} angles"),
                    found: theta.len().to_string(),
                });
            }
            let src = s
                .array
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;

            // Pack slice pairs (s, s+nz/2) into interleaved complex: for each
            // complex element [s, p, x], re = filtered[s], im = filtered[s+nz/2].
            let half = nz / 2;
            // Rows at or past `nz_out` are the zero pad of an odd stack.
            let at = |row: usize, p: usize, x: usize| {
                if row < nz_out {
                    src[row * nproj * ncols + p * ncols + x]
                } else {
                    0.0
                }
            };
            let mut g = vec![0.0f32; nz * nproj * ncols];
            for sp in 0..half {
                for p in 0..nproj {
                    for x in 0..ncols {
                        let idx = sp * nproj * ncols + p * ncols + x;
                        g[2 * idx] = at(sp, p, x);
                        g[2 * idx + 1] = at(sp + half, p, x);
                    }
                }
            }

            let g_dev = DevBuf::from_host_f32(&g)?;
            let theta_dev = DevBuf::from_host_f32(theta)?;
            // Output: complex [nz/2, n, n] = nz*n*n floats.
            let f_dev = DevBuf::zeroed(nz * n * n * std::mem::size_of::<f32>())?;

            let handle = Handle::new(
                unsafe {
                    ffi::tomoxide_fourierrec_new(nproj, half, n, theta_dev.ptr as *const f32)
                },
                ffi::tomoxide_fourierrec_free,
                "cfunc_fourierrec",
            )?;
            unsafe {
                ck(
                    ffi::tomoxide_fourierrec_backproject(
                        handle.ptr,
                        f_dev.ptr,
                        g_dev.ptr,
                        std::ptr::null_mut(),
                    ),
                    "fourierrec_backproject",
                )?;
            }
            let rc = unsafe { ffi::tomoxide_cuda_sync() };
            drop(handle);
            if rc != 0 {
                return Err(Error::Backend(format!(
                    "cuda fourierrec sync failed ({rc})"
                )));
            }

            let mut fbuf = vec![0.0f32; nz * n * n];
            f_dev.to_host_f32(&mut fbuf)?;
            // De-interleave: re → slice sp, im → slice sp+nz/2.
            let mut vol = vec![0.0f32; nz * n * n];
            for sp in 0..half {
                for y in 0..n {
                    for x in 0..n {
                        let idx = sp * n * n + y * n + x;
                        vol[sp * n * n + y * n + x] = fbuf[2 * idx];
                        vol[(sp + half) * n * n + y * n + x] = fbuf[2 * idx + 1];
                    }
                }
            }
            vol.truncate(nz_out * n * n);
            Ok(Volume::new(
                Array3::from_shape_vec((nz_out, n, n), vol)
                    .map_err(|e| Error::InvalidParam(format!("cuda fourierrec shape: {e}")))?,
            ))
        }
    }

    /// Device-resident log-polar geometry grids plus the per-chunk runtime,
    /// shared by the whole-volume [`LpRecReconstruct`] path and the streaming
    /// reconstructor ([`CudaFbpStream`]). Built once — host `build_grids` then a
    /// single upload — and reused across every tile/chunk, so a streamed job pays
    /// the (host) precompute and the grid upload exactly once.
    struct LpRecDev {
        ntheta: usize,
        nrho: usize,
        n_lp: usize,
        n_w: usize,
        n_c: usize,
        /// Full Hermitian convolution kernel `[nrho, ntheta]` (folds the
        /// deapodization + the tomocupy constant).
        kfull: DevBuf,
        /// Span-independent target index sets (i32).
        lpids: DevBuf,
        wids: DevBuf,
        cids: DevBuf,
        /// Per-span coordinate arrays, NSPAN spans concatenated contiguously
        /// (span `k` lives at offset `k * npts`).
        lp2p1: DevBuf,
        lp2p2: DevBuf,
        lp2p1w: DevBuf,
        lp2p2w: DevBuf,
        c2lp1: DevBuf,
        c2lp2: DevBuf,
    }

    /// [`LpRecDev`]'s grids on the host, laid out for upload: built once and
    /// uploaded to every device that reconstructs with them.
    struct LpRecHost {
        ntheta: usize,
        nrho: usize,
        kfull: Vec<f32>,
        lpids: Vec<i32>,
        wids: Vec<i32>,
        cids: Vec<i32>,
        lp2p1: Vec<f32>,
        lp2p2: Vec<f32>,
        lp2p1w: Vec<f32>,
        lp2p2w: Vec<f32>,
        c2lp1: Vec<f32>,
        c2lp2: Vec<f32>,
    }

    impl LpRecHost {
        /// Precompute the log-polar grids on the host.
        fn new(n: usize, nproj: usize) -> Result<Self> {
            use crate::recon::lprec::{build_grids, LP_NSPAN};
            // build_grids' handful of small setup FFTs (adjoint zeta kernel + two
            // 1-D B-spline transforms) are one-time HOST precompute whose result
            // feeds the device kernels; running them on the CUDA backend round-trips
            // each to the GPU (the batched nthetalarge×nrho transform alone is a
            // large buffer). Use the in-process CPU rustfft instead — no PCIe
            // traffic, and the precompute FFT backend is output-neutral (see the
            // wgpu lprec precompute change). Cuts ~45ms off build_grids at 1024².
            let grids = build_grids(n, nproj, &crate::cpu::CpuBackend::new())?;
            let kfull_f32: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    grids.kfull.as_ptr() as *const f32,
                    grids.kfull.len() * 2,
                )
            };
            // The log-polar function is real, so the per-span convolution runs as
            // an in-place R2C → cmul → C2R. The spectrum is the half-complex
            // `[nrho, ntheta_c]` (ntheta_c = ntheta/2+1, the conjugate-symmetric
            // half), so `kfull` — the FFT of a real kernel, hence Hermitian — is
            // cropped to its first `ntheta_c` columns per row to match.
            let (nrho, ntheta) = (grids.nrho, grids.ntheta);
            let ntheta_c = ntheta / 2 + 1;
            let ntheta_pad = 2 * ntheta_c;
            let mut kfull_half = Vec::with_capacity(nrho * ntheta_c * 2);
            for row in 0..nrho {
                let base = row * ntheta * 2;
                for col in 0..ntheta_c {
                    kfull_half.push(kfull_f32[base + col * 2]);
                    kfull_half.push(kfull_f32[base + col * 2 + 1]);
                }
            }
            let to_i32 = |v: &[usize]| -> Vec<i32> { v.iter().map(|&x| x as i32).collect() };
            // Gather targets index the `[nrho, ntheta]` grid row-major; remap them
            // to the padded real layout (row stride ntheta_pad) used in place by
            // the R2C buffer. cids (Cartesian-output indices) are unaffected.
            let to_padded_i32 = |v: &[usize]| -> Vec<i32> {
                v.iter()
                    .map(|&t| ((t / ntheta) * ntheta_pad + (t % ntheta)) as i32)
                    .collect()
            };
            let concat = |spans: &[Vec<f32>; LP_NSPAN]| -> Vec<f32> {
                let mut v = Vec::with_capacity(spans.iter().map(Vec::len).sum());
                for sp in spans {
                    v.extend_from_slice(sp);
                }
                v
            };
            Ok(LpRecHost {
                ntheta,
                nrho,
                kfull: kfull_half,
                lpids: to_padded_i32(&grids.lpids),
                wids: to_padded_i32(&grids.wids),
                cids: to_i32(&grids.cids),
                lp2p1: concat(&grids.lp2p1),
                lp2p2: concat(&grids.lp2p2),
                lp2p1w: concat(&grids.lp2p1w),
                lp2p2w: concat(&grids.lp2p2w),
                c2lp1: concat(&grids.c2lp1),
                c2lp2: concat(&grids.c2lp2),
            })
        }
    }

    impl LpRecDev {
        /// Precompute the log-polar grids on the host and upload them.
        fn new(n: usize, nproj: usize) -> Result<Self> {
            Self::upload(&LpRecHost::new(n, nproj)?)
        }

        /// Upload `host`'s grids to the current device.
        fn upload(host: &LpRecHost) -> Result<Self> {
            Ok(LpRecDev {
                ntheta: host.ntheta,
                nrho: host.nrho,
                n_lp: host.lpids.len(),
                n_w: host.wids.len(),
                n_c: host.cids.len(),
                kfull: DevBuf::from_host_f32(&host.kfull)?,
                lpids: DevBuf::from_host_i32(&host.lpids)?,
                wids: DevBuf::from_host_i32(&host.wids)?,
                cids: DevBuf::from_host_i32(&host.cids)?,
                lp2p1: DevBuf::from_host_f32(&host.lp2p1)?,
                lp2p2: DevBuf::from_host_f32(&host.lp2p2)?,
                lp2p1w: DevBuf::from_host_f32(&host.lp2p1w)?,
                lp2p2w: DevBuf::from_host_f32(&host.lp2p2w)?,
                c2lp1: DevBuf::from_host_f32(&host.c2lp1)?,
                c2lp2: DevBuf::from_host_f32(&host.c2lp2)?,
            })
        }

        /// Complex half-width of the R2C spectrum (`ntheta/2 + 1`).
        fn ntheta_c(&self) -> usize {
            self.ntheta / 2 + 1
        }

        /// Padded real row width of the in-place R2C buffer (`2*(ntheta/2+1)`).
        fn ntheta_pad(&self) -> usize {
            2 * self.ntheta_c()
        }

        /// Bytes of the in-place R2C work buffer for `cz` slices: the padded real
        /// `[cz, nrho, ntheta_pad]` overlays the half-complex `[cz, nrho,
        /// ntheta_c]`, i.e. `cz*nrho*ntheta_c` complex — roughly half the old
        /// `[cz, nrho, ntheta]` full-complex buffer.
        fn flc_bytes(&self, cz: usize) -> usize {
            cz * self.nrho * self.ntheta_c() * 2 * std::mem::size_of::<f32>()
        }

        /// Per-chunk runtime (port of `recon/lprec.rs::process_row`): `g` is the
        /// **filtered** sinogram `[cz, nproj, n]`, consumed in place as the
        /// spline-coefficient buffer; `flc` a `[cz, nrho, ntheta]` complex scratch
        /// (clobbered); `f` the `[cz, n, n]` output, which the caller must zero
        /// first (the scatter accumulates over the NSPAN spans).
        fn run(
            &self,
            g: *mut c_void,
            flc: *mut c_void,
            f: *mut c_void,
            cz: usize,
            nproj: usize,
            n: usize,
        ) -> Result<()> {
            use crate::recon::lprec::LP_NSPAN;
            let null = std::ptr::null_mut::<c_void>();
            let (nrho, ntheta) = (self.nrho, self.ntheta);
            let (ntheta_c, ntheta_pad) = (self.ntheta_c(), self.ntheta_pad());
            let off = |buf: &DevBuf, elems: usize| -> *const c_void {
                unsafe { (buf.ptr as *const f32).add(elems) as *const c_void }
            };
            ck(
                unsafe {
                    ffi::tomoxide_lprec_prefilter_rows(g, cz as i32, nproj as i32, n as i32, null)
                },
                "lprec prefilter rows",
            )?;
            ck(
                unsafe {
                    ffi::tomoxide_lprec_prefilter_cols(g, cz as i32, nproj as i32, n as i32, null)
                },
                "lprec prefilter cols",
            )?;
            let flc_bytes = self.flc_bytes(cz);
            for k in 0..LP_NSPAN {
                ck(
                    unsafe { ffi::tomoxide_cuda_memset(flc, 0, flc_bytes) },
                    "memset flc",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_lprec_gather(
                            g,
                            flc,
                            self.lpids.ptr,
                            off(&self.lp2p2, k * self.n_lp),
                            off(&self.lp2p1, k * self.n_lp),
                            self.n_lp as i32,
                            cz as i32,
                            nproj as i32,
                            n as i32,
                            nrho as i32,
                            ntheta_pad as i32,
                            null,
                        )
                    },
                    "lprec gather main",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_lprec_gather(
                            g,
                            flc,
                            self.wids.ptr,
                            off(&self.lp2p2w, k * self.n_w),
                            off(&self.lp2p1w, k * self.n_w),
                            self.n_w as i32,
                            cz as i32,
                            nproj as i32,
                            n as i32,
                            nrho as i32,
                            ntheta_pad as i32,
                            null,
                        )
                    },
                    "lprec gather wrap",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fft_2d_r2c(flc, nrho, ntheta, cz) },
                    "lprec fft fwd (r2c)",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_lprec_cmul(
                            flc,
                            self.kfull.ptr,
                            cz as i32,
                            nrho as i32,
                            ntheta_c as i32,
                            null,
                        )
                    },
                    "lprec cmul",
                )?;
                ck(
                    unsafe { ffi::tomoxide_fft_2d_c2r(flc, nrho, ntheta, cz) },
                    "lprec fft inv (c2r)",
                )?;
                ck(
                    unsafe {
                        ffi::tomoxide_lprec_scatter(
                            flc,
                            f,
                            self.cids.ptr,
                            off(&self.c2lp1, k * self.n_c),
                            off(&self.c2lp2, k * self.n_c),
                            self.n_c as i32,
                            cz as i32,
                            n as i32,
                            nrho as i32,
                            ntheta as i32,
                            ntheta_pad as i32,
                            null,
                        )
                    },
                    "lprec scatter",
                )?;
            }
            Ok(())
        }
    }

    impl LpRecReconstruct for CudaBackend {
        /// Device-resident log-polar reconstruction — the GPU port of
        /// `crate::recon::lprec`'s per-slice runtime. The geometry grids are
        /// precomputed on the host by `build_grids` (the same precompute the CPU
        /// path uses) and uploaded once; the cubic-B-spline prefilter, the
        /// polar↔log-polar gather/scatter, and the per-span FFT convolution all
        /// run on the device (`cuda/lprec.cu`), replacing the host interpolation
        /// that dominated the composed `Fft`-only path. The slice batch is
        /// z-tiled to bound the large `[tile, nrho, ntheta]` complex work buffer.
        fn reconstruct(
            &self,
            filtered: &Tomo<f32>,
            geom: &Geometry,
            n: usize,
        ) -> Result<Volume<f32>> {
            if geom.beam != Beam::Parallel {
                return Err(Error::InvalidParam(
                    "cuda lprec supports parallel beam only".into(),
                ));
            }
            let s = filtered.as_layout(Layout::Sinogram); // [nz, nproj, ncols]
            let (nz, nproj, ncols) = s.array.dim();
            if ncols != n {
                return Err(Error::InvalidParam(format!(
                    "cuda lprec needs a square grid = detector width {ncols}; got {n}"
                )));
            }
            if nproj < 2 {
                return Err(Error::InvalidParam("cuda lprec needs >= 2 angles".into()));
            }
            let angles = &geom.angles.0;
            if angles.len() != nproj {
                return Err(Error::ShapeMismatch {
                    expected: format!("{nproj} angles"),
                    found: angles.len().to_string(),
                });
            }
            crate::recon::lprec::require_even_half_turn(angles)?;
            let raw = s
                .array
                .as_slice()
                .ok_or_else(|| Error::InvalidParam("non-contiguous sinogram".into()))?;

            // Precompute the geometry grids once; each device uploads them.
            let host = LpRecHost::new(n, nproj)?;
            // Slices are independent: one contiguous part of them per device.
            let parts = super::device_parts(nz, 1, nz * n * n * nproj, super::MIN_PART_WORK);
            let mut vol = vec![0.0f32; nz * n * n];
            super::on_parts_into(&parts, n * n, &mut vol, &CancelToken::new(), |p, vol| {
                let lp = LpRecDev::upload(&host)?;
                let (nrho, ntheta) = (lp.nrho, lp.ntheta);
                // z-tile so the [tile, nrho, ntheta] complex work buffer (plus the g
                // and f tiles) fits. A third of free memory leaves headroom for the
                // cuFFT plan and the resident grid uploads.
                let fsz = std::mem::size_of::<f32>();
                let per_slice = nrho * ntheta * 2 * fsz + nproj * ncols * fsz + n * n * fsz;
                let tile = (device_free_bytes() / 3 / per_slice.max(1)).clamp(1, p.len.max(1));
                let raw = &raw[p.start * nproj * ncols..(p.start + p.len) * nproj * ncols];
                let mut z = 0;
                while z < p.len {
                    let cz = tile.min(p.len - z);
                    let g =
                        DevBuf::from_host_f32(&raw[z * nproj * ncols..(z + cz) * nproj * ncols])?;
                    let flc = DevBuf::zeroed(lp.flc_bytes(cz))?;
                    let f = DevBuf::zeroed(cz * n * n * fsz)?; // scatter accumulates → zeroed
                    lp.run(g.ptr, flc.ptr, f.ptr, cz, nproj, n)?;
                    ck(unsafe { ffi::tomoxide_cuda_sync() }, "lprec sync")?;
                    f.to_host_f32(&mut vol[z * n * n..(z + cz) * n * n])?;
                    z += cz;
                }
                Ok(())
            })?;

            Ok(Volume::new(
                Array3::from_shape_vec((nz, n, n), vol)
                    .map_err(|e| Error::InvalidParam(format!("cuda lprec shape: {e}")))?,
            ))
        }
    }

    #[cfg(all(test, feature = "cuda"))]
    mod stripe_gpu_tests {
        use super::*;
        use crate::data::{Layout, Tomo};
        use crate::params::StripeMethod;
        use ndarray::Array3;

        fn pearson(a: &[f32], b: &[f32]) -> f64 {
            let n = a.len() as f64;
            let (mut sa, mut sb) = (0.0, 0.0);
            for i in 0..a.len() {
                sa += a[i] as f64;
                sb += b[i] as f64;
            }
            let (ma, mb) = (sa / n, sb / n);
            let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
            for i in 0..a.len() {
                let (da, db) = (a[i] as f64 - ma, b[i] as f64 - mb);
                cov += da * db;
                va += da * da;
                vb += db * db;
            }
            cov / (va.sqrt() * vb.sqrt())
        }

        // Synthetic sinogram [nz, nproj, ncol]: a smooth angle/column structure
        // plus a per-column constant offset (the classic stripe → ring), so the
        // Titarenko correction has something to remove.
        fn synthetic(nz: usize, nproj: usize, ncol: usize) -> Vec<f32> {
            let mut v = vec![0.0f32; nz * nproj * ncol];
            for z in 0..nz {
                for p in 0..nproj {
                    for c in 0..ncol {
                        let base = (p as f32 * 0.05).sin() + (c as f32 * 0.03).cos();
                        let stripe = (((c * 7 + 13) % 17) as f32 / 17.0 - 0.5) * 0.4;
                        v[(z * nproj + p) * ncol + c] = base + 1.0 + stripe + z as f32 * 0.01;
                    }
                }
            }
            v
        }

        // The GPU Titarenko kernel solves the same (HᵀH + αI)q = f systems as the
        // CPU golden via CG; parallel f64 reductions differ in summation order, so
        // it is held to correlation parity, not bit-exactness.
        #[test]
        fn stripe_ti_matches_cpu_golden() {
            let (nz, nproj, ncol) = (4usize, 180usize, 192usize);
            let host = synthetic(nz, nproj, ncol);

            // CPU golden.
            let mut cpu = Tomo::new(
                Array3::from_shape_vec((nz, nproj, ncol), host.clone()).unwrap(),
                Layout::Sinogram,
            );
            crate::prep::remove_stripe(
                &mut cpu,
                StripeMethod::Ti {
                    nblock: 0,
                    beta: 1.5,
                },
            )
            .unwrap();
            let cpu_v: Vec<f32> = cpu.array.iter().copied().collect();

            // GPU: run the kernel on a device copy of the same sinogram.
            let _b = CudaBackend::new().expect("cuda backend");
            ck(unsafe { ffi::tomoxide_cuda_set_device(0) }, "set_device").unwrap();
            let dev = DevBuf::from_host_f32(&host).unwrap();
            let scratch = DevBuf::zeroed(nz * 7 * ncol * std::mem::size_of::<f64>()).unwrap();
            let null = std::ptr::null_mut::<c_void>();
            ck(
                unsafe {
                    ffi::tomoxide_stripe_ti(dev.ptr, nz, nproj, ncol, 1.5, scratch.ptr, null)
                },
                "stripe_ti",
            )
            .unwrap();
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync").unwrap();
            let mut gpu_v = vec![0.0f32; nz * nproj * ncol];
            dev.to_host_f32(&mut gpu_v).unwrap();

            let r = pearson(&cpu_v, &gpu_v);
            let max_abs: f32 = cpu_v
                .iter()
                .zip(&gpu_v)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            let nan = gpu_v.iter().filter(|v| !v.is_finite()).count();
            println!("TI GPU vs CPU: pearson={r:.8} max_abs_diff={max_abs:.3e} nan={nan}");
            assert_eq!(nan, 0, "GPU TI produced non-finite values");
            // Same CG systems, same combine: matches the CPU golden to the f32
            // reduction-order floor (parallel dot products reassociate the sums).
            assert!(r > 0.99999, "TI GPU vs CPU correlation too low: {r}");
        }

        // Multi-GPU angle-split SIRT must equal the single-device SIRT for a
        // tilted (laminography) geometry. Sharding across `[0, 0]` runs two angle
        // chunks — both on device 0 — through the all-reduce path, so the logic
        // is exercised without needing two physical GPUs; the result must match
        // the single-pass `sirt_device` to the atomic-add + sum-reassociation
        // floor (the partials sum in a different order than one device's pass).
        #[test]
        fn sirt_multigpu_lamino_matches_single_device() {
            let _b = CudaBackend::new().expect("cuda backend");
            let (n, nproj, nz) = (32usize, 24usize, 8usize);
            let phi = std::f32::consts::FRAC_PI_2 + 20.0 * std::f32::consts::PI / 180.0;
            let geom = Geometry {
                angles: crate::geometry::Angles::uniform(nproj, 0.0, std::f32::consts::PI),
                center: crate::geometry::Center::Scalar(n as f32 / 2.0),
                beam: Beam::Laminography { phi },
                detector: crate::geometry::Detector {
                    width: n,
                    height: nz,
                    pixel_size: 1.0,
                },
            };
            // Deterministic pseudo-random non-negative sinogram (xorshift).
            let mut s = 0x1234_5678u64;
            let sino_vec: Vec<f32> = (0..nz * nproj * n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / (1u64 << 24) as f32
                })
                .collect();
            let sino = Tomo::new(
                Array3::from_shape_vec((nz, nproj, n), sino_vec).unwrap(),
                Layout::Sinogram,
            );

            // A volume taller than the detector, as the auto height makes it.
            let rh = crate::cuda::lamino_recon_height(nz, 20.0);
            assert!(rh > nz);
            let pair = DevPair::new(pair_geom(&geom).unwrap(), nz, rh, n).unwrap();
            let single = sirt_device(&sino, &geom, &pair, 6, None).unwrap();
            let multi = sirt_multigpu_lamino(&sino, &geom, n, rh, 6, None, &[0, 0]).unwrap();
            assert_eq!(single.dims(), (rh, n, n));

            let a = single.array.as_slice().unwrap();
            let b = multi.array.as_slice().unwrap();
            let r = pearson(a, b);
            let max_abs: f32 = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            let peak = a.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            println!(
                "multi-GPU vs single SIRT lamino: pearson={r:.8} max_abs_diff={max_abs:.3e} peak={peak:.3e}"
            );
            assert!(
                r > 0.999_99,
                "multi-GPU SIRT diverged from single: pearson={r}"
            );
            assert!(
                max_abs <= 1e-3 * peak.max(1e-6),
                "multi-GPU SIRT max abs diff too large: {max_abs:.3e} (peak {peak:.3e})"
            );
        }

        // The parallel-beam gather must be the scatter's operator at every chunk
        // size: one sequential sum per detector bin (so every scratch size gives
        // the same bits), equal to the atomic scatter up to summation order.
        // One- and three-slice scratch makes chunks end inside a PAR_G group;
        // the second case puts the volume off the detector's centre rows and the
        // rotation axis off voxel column n/2.
        #[test]
        fn parallel_forward_gather_matches_scatter_at_every_chunk_size() {
            let _b = CudaBackend::new().expect("cuda backend");
            ck(unsafe { ffi::tomoxide_cuda_set_device(0) }, "set_device").unwrap();
            let phi = std::f32::consts::FRAC_PI_2;
            let null = std::ptr::null_mut::<c_void>();
            // (n, nproj, detector rows nz, volume slices ncz, sz, rh, axis)
            let cases = [
                (63usize, 37usize, 9usize, 9usize, 0i32, 9usize, 31.0f32),
                (96, 50, 12, 5, 2, 12, 49.37),
            ];
            for (n, nproj, nz, ncz, sz, rh, axis) in cases {
                assert!(fwd_scratch(phi + 0.3, n, ncz).unwrap().is_none());
                let mut s = 0x2468_ace1u64 ^ n as u64;
                let vol: Vec<f32> = (0..ncz * n * n)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        (s >> 40) as f32 / (1u64 << 24) as f32
                    })
                    .collect();
                let theta: Vec<f32> = (0..nproj)
                    .map(|i| i as f32 * std::f32::consts::PI / nproj as f32)
                    .collect();
                let f = DevBuf::from_host_f32(&vol).unwrap();
                let theta_d = DevBuf::from_host_f32(&theta).unwrap();
                let slice = n * n * std::mem::size_of::<f32>();
                let project = |scratch: Option<DevBuf>| -> Vec<f32> {
                    let g = DevBuf::zeroed(nz * nproj * n * std::mem::size_of::<f32>()).unwrap();
                    let (sp, sb) = scratch_raw(&scratch);
                    unsafe {
                        ck(
                            ffi::tomoxide_forwardproject(
                                g.ptr,
                                f.ptr,
                                theta_d.ptr as *const f32,
                                phi,
                                axis,
                                sz,
                                ncz as i32,
                                nz as i32,
                                n as i32,
                                rh as i32,
                                nproj as i32,
                                sp,
                                sb,
                                null,
                            ),
                            "forwardproject",
                        )
                        .unwrap();
                        ck(ffi::tomoxide_cuda_sync(), "sync").unwrap();
                    }
                    let mut out = vec![0.0f32; nz * nproj * n];
                    g.to_host_f32(&mut out).unwrap();
                    out
                };
                let scatter = project(None);
                let full = project(fwd_scratch(phi, n, ncz).unwrap());
                for k in [1usize, 3] {
                    let chunked = project(Some(DevBuf::new(k * slice).unwrap()));
                    assert!(
                        chunked == full,
                        "n={n}: {k}-slice chunks changed the gather's bits"
                    );
                }
                let (mut d2, mut s2) = (0.0f64, 0.0f64);
                for (&a, &b) in full.iter().zip(&scatter) {
                    d2 += (a as f64 - b as f64).powi(2);
                    s2 += (b as f64).powi(2);
                }
                let rel = (d2 / s2).sqrt();
                println!("n={n}: gather vs scatter relL2 {rel:.2e}");
                assert!(s2 > 0.0, "n={n}: scatter projected nothing");
                assert!(
                    rel < 1e-4,
                    "n={n}: gather diverged from scatter, relL2 {rel:.2e}"
                );
            }
        }

        // Validate the db5 DWT/IDWT kernels against the pywt oracle (the same
        // [5,4] case as the CPU `wavelet::dwt2_idwt2_match_pywt` test).
        #[test]
        fn fw_wavelet_matches_pywt() {
            let _b = CudaBackend::new().expect("cuda backend");
            ck(unsafe { ffi::tomoxide_cuda_set_device(0) }, "set_device").unwrap();
            let null = std::ptr::null_mut::<c_void>();
            let f8 = std::mem::size_of::<f64>();
            let (nz, r, c) = (1usize, 5usize, 4usize);
            let (oc, or) = ((c + 9) / 2, (r + 9) / 2); // 6, 7
            let a: Vec<f64> = (0..r * c).map(|i| (i + 1) as f64).collect();
            let dev_a = DevBuf::from_host_f64(&a).unwrap();

            // Forward dwt2: rows then cols.
            let cols_a = DevBuf::zeroed(nz * r * oc * f8).unwrap();
            let cols_d = DevBuf::zeroed(nz * r * oc * f8).unwrap();
            ck(
                unsafe {
                    ffi::tomoxide_fw_dwt_rows(dev_a.ptr, cols_a.ptr, cols_d.ptr, nz, r, c, null)
                },
                "dwt_rows",
            )
            .unwrap();
            let (ca, ch, cv, cd) = (
                DevBuf::zeroed(nz * or * oc * f8).unwrap(),
                DevBuf::zeroed(nz * or * oc * f8).unwrap(),
                DevBuf::zeroed(nz * or * oc * f8).unwrap(),
                DevBuf::zeroed(nz * or * oc * f8).unwrap(),
            );
            ck(
                unsafe { ffi::tomoxide_fw_dwt_cols(cols_a.ptr, ca.ptr, ch.ptr, nz, r, oc, null) },
                "dwt_cols a",
            )
            .unwrap();
            ck(
                unsafe { ffi::tomoxide_fw_dwt_cols(cols_d.ptr, cv.ptr, cd.ptr, nz, r, oc, null) },
                "dwt_cols d",
            )
            .unwrap();
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync").unwrap();

            let ca_h = ca.to_host_f64(nz * or * oc).unwrap();
            let ch_h = ch.to_host_f64(nz * or * oc).unwrap();
            let cv_h = cv.to_host_f64(nz * or * oc).unwrap();
            let cd_h = cd.to_host_f64(nz * or * oc).unwrap();
            assert!(
                (ca_h[0] - 32.046313561434275).abs() < 1e-9,
                "ca {}",
                ca_h[0]
            );
            assert!((ch_h[0] - 0.426202580246038).abs() < 1e-9, "ch {}", ch_h[0]);
            assert!(
                (cv_h[0] - 0.1888883078383144).abs() < 1e-9,
                "cv {}",
                cv_h[0]
            );
            assert!(cd_h[0].abs() < 1e-9, "cd {}", cd_h[0]);

            // Inverse idwt2: cols then rows. rR = 2*or+2-10 = 6, rC = 2*oc+2-10 = 4.
            let rr = 2 * or + 2 - 10;
            let colsa2 = DevBuf::zeroed(nz * rr * oc * f8).unwrap();
            let colsd2 = DevBuf::zeroed(nz * rr * oc * f8).unwrap();
            ck(
                unsafe { ffi::tomoxide_fw_idwt_cols(ca.ptr, ch.ptr, colsa2.ptr, nz, or, oc, null) },
                "idwt_cols a",
            )
            .unwrap();
            ck(
                unsafe { ffi::tomoxide_fw_idwt_cols(cv.ptr, cd.ptr, colsd2.ptr, nz, or, oc, null) },
                "idwt_cols d",
            )
            .unwrap();
            let rc2 = 2 * oc + 2 - 10;
            let out = DevBuf::zeroed(nz * rr * rc2 * f8).unwrap();
            ck(
                unsafe {
                    ffi::tomoxide_fw_idwt_rows(colsa2.ptr, colsd2.ptr, out.ptr, nz, rr, oc, null)
                },
                "idwt_rows",
            )
            .unwrap();
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync").unwrap();
            let out_h = out.to_host_f64(nz * rr * rc2).unwrap();
            assert_eq!((rr, rc2), (6, 4));
            for row in 0..5 {
                for col in 0..4 {
                    let want = a[row * 4 + col];
                    let got = out_h[row * rc2 + col];
                    assert!(
                        (got - want).abs() < 1e-8,
                        "recon[{row},{col}] {got} vs {want}"
                    );
                }
            }
            assert!(
                (out_h[5 * rc2 + 3] - 20.0).abs() < 1e-8,
                "recon[5,3] {}",
                out_h[5 * rc2 + 3]
            );
        }

        // The Vo per-column bitonic sort must reproduce Rust's stable ascending
        // `sort_by` exactly — including tie-breaking by original row — so the
        // unsort scatter lands every value back on the right projection. Uses a
        // column with deliberate ties (clamped values) to exercise the composite
        // (value, row) key.
        #[test]
        fn vo_colsort_matches_stable_sort() {
            let _b = CudaBackend::new().expect("cuda backend");
            ck(unsafe { ffi::tomoxide_cuda_set_device(0) }, "set_device").unwrap();
            let null = std::ptr::null_mut::<c_void>();
            let (nz, nrow, nc) = (2usize, 90usize, 7usize);
            let mut host = vec![0.0f32; nz * nrow * nc];
            for z in 0..nz {
                for p in 0..nrow {
                    for c in 0..nc {
                        // Quantised to create many ties; pow2 padding (128) exercised.
                        let raw = (p as f32 * 0.3 + c as f32 * 1.7 + z as f32).sin();
                        host[(z * nrow + p) * nc + c] = (raw * 4.0).round() / 4.0;
                    }
                }
            }
            let dev = DevBuf::from_host_f32(&host).unwrap();
            let f4 = std::mem::size_of::<f32>();
            let i4 = std::mem::size_of::<i32>();
            let sorted = DevBuf::zeroed(nz * nrow * nc * f4).unwrap();
            let perm = DevBuf::zeroed(nz * nrow * nc * i4).unwrap();
            ck(
                unsafe {
                    ffi::tomoxide_vo_colsort(dev.ptr, sorted.ptr, perm.ptr, nz, nrow, nc, 1, null)
                },
                "vo_colsort",
            )
            .unwrap();
            ck(unsafe { ffi::tomoxide_cuda_sync() }, "sync").unwrap();
            let mut sorted_h = vec![0.0f32; nz * nrow * nc];
            sorted.to_host_f32(&mut sorted_h).unwrap();
            let mut perm_h = vec![0i32; nz * nrow * nc];
            {
                let bytes = std::mem::size_of_val(perm_h.as_slice());
                ck(
                    unsafe {
                        ffi::tomoxide_cuda_memcpy_d2h(
                            perm_h.as_mut_ptr() as *mut c_void,
                            perm.ptr,
                            bytes,
                        )
                    },
                    "perm d2h",
                )
                .unwrap();
            }
            for z in 0..nz {
                for c in 0..nc {
                    let mut idx: Vec<usize> = (0..nrow).collect();
                    idx.sort_by(|&a, &b| {
                        host[(z * nrow + a) * nc + c].total_cmp(&host[(z * nrow + b) * nc + c])
                    });
                    for rank in 0..nrow {
                        let o = (z * nrow + rank) * nc + c;
                        assert_eq!(
                            perm_h[o] as usize, idx[rank],
                            "perm mismatch z={z} c={c} rank={rank}"
                        );
                        let want = host[(z * nrow + idx[rank]) * nc + c];
                        assert_eq!(sorted_h[o], want, "value mismatch z={z} c={c} rank={rank}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(not(feature = "cuda"))]
    fn unavailable_without_feature() {
        assert!(matches!(
            CudaBackend::new(),
            Err(Error::BackendUnavailable(_))
        ));
    }

    #[test]
    fn advertises_cuda_device() {
        let b = CudaBackend;
        assert_eq!(b.name(), "cuda");
        assert_eq!(b.device(), DeviceKind::Cuda);
        assert!(b.supports(Dtype::F16));
    }
}
