//! High-level reconstruction pipelines.
//!
//! [`reconstruct`] is the in-memory ("full") path: preprocess → reconstruct.
//! [`ReconSteps`] is the chunked/streaming path (port of tomocupy
//! `rec_steps.py::recon_steps_all`): read → normalize → phase, then reconstruct
//! and write **by sinogram chunks**, so the volume is streamed to the writer a
//! chunk at a time instead of being held whole (see `docs/ARCHITECTURE.md` §5).

use crate::data::{Dataset, Frames, Layout, Tomo, Volume};
use crate::error::Result;
use crate::geometry::Geometry;
use crate::params::{Algorithm, PhaseMethod, ReconParams, StripeMethod};
use ndarray::Array3;
use std::borrow::Cow;

use crate::engine::Engine;

/// Preprocessing options applied before reconstruction.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrepOptions {
    /// Stripe-removal method (default: none).
    pub stripe: StripeMethod,
    /// Phase-retrieval method (default: none).
    pub phase: PhaseMethod,
}

impl PrepOptions {
    /// Whether this prep gives the same rows on a detector-row band as on the
    /// whole stack, so a reconstruction can read and process it chunk by chunk.
    /// Normalize is per pixel and stripe removal per sinogram, but phase
    /// retrieval filters each projection in 2D and so couples its rows.
    pub fn row_separable(&self) -> bool {
        self.phase == PhaseMethod::None
    }
}

/// Full in-memory reconstruction: normalize → minus-log → (stripe/phase) →
/// reconstruct. Ports tomocupy `rec.py::GPURec` at a high level.
///
/// In this scaffold it runs the real preprocessing wrappers and dispatches to
/// [`crate::recon::recon`]; it surfaces `NotImplemented` from the first
/// unported numeric kernel (the FBP filter / back-projection), which is the
/// expected behaviour until milestone M1.
pub fn reconstruct(
    mut ds: Dataset<f32>,
    geom: &Geometry,
    algorithm: Algorithm,
    params: &ReconParams,
    prep: &PrepOptions,
    engine: &Engine,
) -> Result<Volume<f32>> {
    let backend = engine.backend();

    // 1. Flat/dark correction + minus-log (real on the CPU backend).
    crate::prep::normalize_dataset(&mut ds, backend)?;

    // 2. Optional projection-domain corrections.
    crate::prep::retrieve_phase(&mut ds.data, prep.phase, backend)?;

    // 3. To sinogram order, then stripe removal, then reconstruct.
    let mut sino = ds.data.to_layout(Layout::Sinogram);
    crate::prep::remove_stripe(&mut sino, prep.stripe)?;
    crate::recon::recon(&sino, geom, algorithm, params, backend)
}

/// Detector rows `[z0, z1)` of `reader`, prepped as [`reconstruct`] preps the
/// whole stack (flat/dark + minus-log → phase → stripe) and returned as
/// `[z1 − z0, nproj, nx]` sinograms. Phase retrieval couples rows, so the read
/// takes [`margin_rows`](crate::prep::phase::margin_rows) more on each side and
/// drops them before stripe removal; without them the band's edge rows see a
/// truncated phase kernel.
pub fn prep_band(
    reader: &mut dyn crate::io::DatasetReader,
    z0: usize,
    z1: usize,
    prep: &PrepOptions,
    backend: &dyn crate::backend::Backend,
) -> Result<Tomo<f32>> {
    let (_nproj, nz, _nx, _nflat, _ndark) = reader.read_sizes()?;
    let m = crate::prep::phase::margin_rows(&prep.phase);
    let (r0, r1) = (z0.saturating_sub(m), (z1 + m).min(nz));
    // `read_all` for the whole stack keeps readers without `read_chunk` working.
    let mut ds = if (r0, r1) == (0, nz) {
        reader.read_all()?
    } else {
        reader.read_chunk(r0, r1)?
    };
    crate::prep::normalize_dataset(&mut ds, backend)?;
    crate::prep::retrieve_phase(&mut ds.data, prep.phase, backend)?;
    let rows = match ds.data.layout {
        Layout::Projection => ndarray::Axis(1),
        Layout::Sinogram => ndarray::Axis(0),
    };
    ds.data
        .array
        .slice_axis_inplace(rows, ndarray::Slice::from(z0 - r0..z1 - r0));
    let mut sino = ds.data.to_layout(Layout::Sinogram);
    crate::prep::remove_stripe(&mut sino, prep.stripe)?;
    Ok(sino)
}

/// Laminography reconstruction that streams the output rh-tiles to `on_tile`
/// instead of returning the whole `[rh, n, n]` volume — for outputs too large to
/// assemble in host RAM. Runs the same projection-domain prep as [`reconstruct`]
/// (flat/dark + minus-log, phase retrieval, stripe removal), then hands the
/// prepped sinogram to the CUDA out-of-core laminography streamer
/// ([`crate::cuda::reconstruct_lamino_streaming`], which filters the whole stack
/// once and back-projects the output tile-by-tile). `on_tile(rh0, tile)` is
/// called once per rh-tile on a single thread in ascending row order. CUDA-only:
/// errors on other engines or without the `cuda` feature. Returns `(rh, n, n)`.
pub fn reconstruct_lamino_streaming(
    mut ds: Dataset<f32>,
    geom: &Geometry,
    algorithm: Algorithm,
    params: &ReconParams,
    prep: &PrepOptions,
    engine: &Engine,
    on_tile: &mut crate::cuda::LaminoTileFn,
) -> Result<(usize, usize, usize)> {
    let backend = engine.backend();
    // Fuse flat/dark + minus-log into the fourierrec stage-1 upload when no
    // host-domain projection prep needs the normalized data first: the recon
    // normalizes each projection chunk it already uploads for stage 1, so the
    // standalone full-stack darkflat/minus-log GPU round-trip (upload → normalize
    // → download, then re-upload chunk by chunk) is skipped. Fourierrec-only —
    // Fbp/Linerec have no stage-1 upload to fuse into and keep the explicit
    // `normalize_dataset` below. Phase/stripe both consume the normalized stack
    // on the host, so a fused (deferred) normalization would starve them.
    if algorithm == Algorithm::Fourierrec
        && prep.phase == PhaseMethod::None
        && prep.stripe == StripeMethod::None
    {
        let norm = crate::cuda::LamNorm::from_dataset(&ds)?;
        return crate::cuda::reconstruct_lamino_streaming(
            &ds.data,
            geom,
            algorithm,
            params,
            Some(&norm),
            None,
            on_tile,
        );
    }
    crate::prep::normalize_dataset(&mut ds, backend)?;
    lamino_streaming_normalized(
        Cow::Owned(ds.data),
        geom,
        algorithm,
        params,
        prep,
        backend,
        on_tile,
    )
}

/// The rest of [`reconstruct_lamino_streaming`] on an already normalized
/// stack: phase, stripe, then the CUDA recon. A borrowed stack is copied only
/// for phase retrieval, which works in place.
pub(crate) fn lamino_streaming_normalized(
    mut data: Cow<'_, Tomo<f32>>,
    geom: &Geometry,
    algorithm: Algorithm,
    params: &ReconParams,
    prep: &PrepOptions,
    backend: &dyn crate::backend::Backend,
    on_tile: &mut crate::cuda::LaminoTileFn,
) -> Result<(usize, usize, usize)> {
    if prep.phase != PhaseMethod::None {
        crate::prep::retrieve_phase(data.to_mut(), prep.phase, backend)?;
    }
    // Stripe removal is the only sinogram-domain prep step here. When it is
    // disabled (`StripeMethod::None`), hand the recon the native projection stack
    // instead of transposing to sinogram order: the CUDA fourierrec laminography
    // path wants projection order anyway, so the old unconditional
    // `to_layout(Sinogram)` was a wasted round-trip — transpose the whole stack to
    // sinogram order, then transpose it straight back to projection order inside
    // the recon (`as_layout(Projection)`), i.e. two full-volume transposes for
    // nothing. Fbp/Linerec read the projection stack in place, a tile at a time.
    if prep.stripe == StripeMethod::None {
        crate::cuda::reconstruct_lamino_streaming(
            &data, geom, algorithm, params, None, None, on_tile,
        )
    } else {
        let mut sino = data.to_layout(Layout::Sinogram);
        crate::prep::remove_stripe(&mut sino, prep.stripe)?;
        crate::cuda::reconstruct_lamino_streaming(
            &sino, geom, algorithm, params, None, None, on_tile,
        )
    }
}

/// Cooperative cancellation flag for the chunked drivers and the align sweeps.
///
/// Clone the token, hand one clone to [`ReconSteps::with_cancel`] (or to a
/// sweep's `cancel`), and call [`cancel`](CancelToken::cancel) from any thread;
/// the driver checks the flag **between chunks** (never mid-kernel) and returns
/// [`Error::Cancelled`](crate::error::Error::Cancelled). Chunks already handed
/// to the writer stay written — cancellation truncates the run, it does not
/// roll it back. A default token never cancels.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(std::sync::Arc<CancelState>);

#[derive(Debug, Default)]
struct CancelState {
    cancelled: std::sync::atomic::AtomicBool,
    /// A token whose cancellation this one's follows.
    parent: Option<CancelToken>,
}

impl CancelToken {
    /// A fresh, not-cancelled token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation; every clone observes it at its next check.
    pub fn cancel(&self) {
        self.0
            .cancelled
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(std::sync::atomic::Ordering::Relaxed)
            || self
                .0
                .parent
                .as_ref()
                .is_some_and(CancelToken::is_cancelled)
    }

    /// A token cancelled with this one, or on its own without cancelling this.
    pub(crate) fn child(&self) -> CancelToken {
        CancelToken(std::sync::Arc::new(CancelState {
            cancelled: Default::default(),
            parent: Some(self.clone()),
        }))
    }
}

/// `Err(Cancelled)` once `cancel`, if given, has fired.
pub(crate) fn check_cancel(cancel: Option<&CancelToken>) -> Result<()> {
    match cancel {
        Some(c) if c.is_cancelled() => Err(crate::error::Error::Cancelled),
        _ => Ok(()),
    }
}

/// Chunked/streaming reconstruction driver (port of tomocupy
/// `rec_steps.py::GPURecSteps::recon_steps_all`).
///
/// Reads the whole dataset into memory, normalizes + phase-retrieves the full
/// projections (these stages couple detector rows, so they run once), then
/// reconstructs and writes **by sinogram (z) chunks** of [`chunk_rows`] slices.
/// This bounds the reconstruction/stripe working set and the output volume to
/// one chunk at a time and streams each chunk to the writer as soon as it is
/// done, instead of materializing the whole volume (which [`reconstruct`] does).
///
/// Because the analytic reconstructors are per-slice independent (FBP / gridrec
/// / fourierrec / lprec have no cross-row coupling), the chunked result is
/// bit-identical to the full in-memory [`reconstruct`].
///
/// [`chunk_rows`]: ReconSteps::chunk_rows
pub struct ReconSteps {
    /// Detector rows (slices) reconstructed and written per chunk.
    pub chunk_rows: usize,
    /// Cooperative cancellation, checked between chunks (default: never fires).
    cancel: CancelToken,
    /// The least work a device takes on in a streamed run.
    min_part_work: usize,
}

impl ReconSteps {
    /// Driver with the given z-chunk size (clamped to ≥1).
    pub fn new(chunk_rows: usize) -> Self {
        ReconSteps {
            chunk_rows: chunk_rows.max(1),
            cancel: CancelToken::new(),
            min_part_work: MIN_STREAMED_PART_WORK,
        }
    }

    /// Attach a cancellation token; [`CancelToken::cancel`] on any clone makes
    /// the driver return [`Error::Cancelled`](crate::error::Error::Cancelled)
    /// at the next chunk boundary.
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    /// `Err(Cancelled)` once the token has fired — the drivers call this at
    /// every chunk boundary.
    fn check_cancel(&self) -> Result<()> {
        check_cancel(Some(&self.cancel))
    }

    /// Run the chunked pipeline: read → normalize → phase → (per z-chunk:
    /// stripe → reconstruct → write).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        reader: &mut dyn crate::io::DatasetReader,
        writer: &mut dyn crate::io::VolumeWriter,
        geom: &Geometry,
        algorithm: Algorithm,
        params: &ReconParams,
        prep: &PrepOptions,
        engine: &Engine,
    ) -> Result<()> {
        let backend = engine.backend();

        // Read-all + row-coupling stages once (tomocupy recon_steps_all reads
        // the whole dataset to memory before processing by steps).
        self.check_cancel()?;
        let mut ds = reader.read_all()?;
        crate::prep::normalize_dataset(&mut ds, backend)?;
        crate::prep::retrieve_phase(&mut ds.data, prep.phase, backend)?;
        let sino = ds.data.as_layout(Layout::Sinogram); // [nz, nproj, ncols]
        let nz = sino.n_rows();

        // Pre-size single-container writers (H5/Zarr) to the full slice count
        // before the first chunk; TIFF's default no-op ignores it.
        writer.reserve(nz)?;
        let chunk = self.chunk_rows.max(1);
        let mut r0 = 0;
        let mut recon = None; // handle-reusing reconstructor, built on chunk 0
        while r0 < nz {
            self.check_cancel()?;
            let r1 = (r0 + chunk).min(nz);
            // Per-slice-independent stages on this z-chunk.
            let sub = sino
                .array
                .slice_axis(ndarray::Axis(0), ndarray::Slice::from(r0..r1))
                .to_owned();
            let mut sub = Tomo::new(sub, Layout::Sinogram);
            crate::prep::remove_stripe(&mut sub, prep.stripe)?;
            let chunk_geom = chunk_geometry(geom, r0, r1);
            let vol = recon_chunk_reusing(
                &mut recon,
                backend,
                &sub,
                geom,
                &chunk_geom,
                algorithm,
                params,
            )?;
            writer.write_chunk(&vol, r0, r1)?;
            r0 = r1;
        }
        writer.finalize()?;
        Ok(())
    }
}

impl ReconSteps {
    /// Out-of-core streaming reconstruction: read **only each chunk's detector
    /// rows** from disk ([`read_chunk`](crate::io::DatasetReader::read_chunk)),
    /// normalize and reconstruct that chunk, and write it — so the host never
    /// holds the whole dataset (unlike [`run`](ReconSteps::run), which reads it
    /// all up front). Peak memory is one chunk of projections + one chunk of the
    /// volume.
    ///
    /// Phase retrieval is **not** supported here: Paganin couples detector rows
    /// within a projection, so it cannot run on a row-chunked read — use
    /// [`run`](ReconSteps::run) for a phase pipeline. Normalize (per-pixel) and
    /// stripe/reconstruct (per-slice) chunk cleanly, so the output is identical
    /// to the full path.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streaming(
        &self,
        reader: &mut dyn crate::io::DatasetReader,
        writer: &mut dyn crate::io::VolumeWriter,
        geom: &Geometry,
        algorithm: Algorithm,
        params: &ReconParams,
        prep: &PrepOptions,
        engine: &Engine,
    ) -> Result<()> {
        if !prep.row_separable() {
            return Err(crate::error::Error::InvalidParam(
                "ReconSteps::run_streaming does not support phase retrieval (row-coupled); \
                 use run() for a phase pipeline"
                    .into(),
            ));
        }
        let backend = engine.backend();
        let (_nproj, nz, _nx, _nflat, _ndark) = reader.read_sizes()?;
        // Pre-size single-container writers (H5/Zarr) to the full slice count
        // before the first chunk; TIFF's default no-op ignores it.
        writer.reserve(nz)?;
        let chunk = self.chunk_rows.max(1);
        let mut r0 = 0;
        let mut recon = None; // handle-reusing reconstructor, built on chunk 0
        while r0 < nz {
            self.check_cancel()?;
            let r1 = (r0 + chunk).min(nz);
            let ds = reader.read_chunk(r0, r1)?;
            let chunk_geom = chunk_geometry(geom, r0, r1);
            let vol = chunk_to_volume(
                &mut recon,
                backend,
                ds,
                geom,
                &chunk_geom,
                (algorithm, chunk.min(nz)),
                params,
                prep,
            )?;
            writer.write_chunk(&vol, r0, r1)?;
            r0 = r1;
        }
        writer.finalize()?;
        Ok(())
    }
}

/// [`crate::cuda::MIN_PART_WORK`] for a streamed run, which starts each of its
/// devices for itself: a second RTX 5090 costs a `tomoxide recon` process
/// ~80 ms, and at 800² px × 1200 angles took it 0.38 → 0.42 s over 128 rows
/// and 0.56 → 0.52 s over 256.
const MIN_STREAMED_PART_WORK: usize = 1 << 36;

/// In-flight chunk slack per channel for [`ReconSteps::run_streaming_pipelined`].
///
/// `sync_channel(PIPELINE_DEPTH)` lets the reader run up to `PIPELINE_DEPTH`
/// chunks ahead of compute (and compute that many ahead of the writer) before
/// back-pressure stalls it, so peak host memory is bounded to ~`PIPELINE_DEPTH`
/// extra projection chunks + volume chunks rather than the whole dataset. Depth
/// 1 already overlaps all three stages (the classic double-buffer); 2 absorbs
/// per-chunk jitter at the cost of one more buffered chunk each way.
const PIPELINE_DEPTH: usize = 2;

impl ReconSteps {
    /// Pipelined out-of-core reconstruction — same numerics as
    /// [`run_streaming`](ReconSteps::run_streaming) but overlapping disk **read**,
    /// **compute**, and disk **write** across chunks (the tomocupy
    /// `rec.py`/`rec_steps.py` conveyor: read chunk *i+1* while reconstructing
    /// chunk *i* while writing chunk *i-1*).
    ///
    /// Because the HDF5 reader/writer (`rust-hdf5`'s `H5File`) are `!Send`, they
    /// cannot cross a thread boundary. Instead each I/O object is **constructed on
    /// the thread that owns it** via a factory closure: `make_reader` runs on the
    /// reader thread, `make_writer` on the writer thread, and compute (which holds
    /// the backend) stays on the calling thread. Only [`Dataset`]/[`Volume`] (both
    /// `Send`) cross the bounded channels, so no trait change is needed.
    ///
    /// On CUDA the rows are divided over the selected devices by the rule every
    /// multi-device job follows (`cuda::device_parts`), in whole chunks: each
    /// device's part is reconstructed by its own compute worker, chunk for chunk
    /// as one device would, and the reader feeds the parts in turn.
    ///
    /// Chunks carry their own row range `[r0, r1)` to the writer, which addresses
    /// each chunk by offset ([`VolumeWriter::write_chunk`](crate::io::VolumeWriter::write_chunk)),
    /// so the pipeline is correct regardless of completion order. The per-chunk
    /// work is identical to `run_streaming`, so the volume is bit-for-bit the same.
    ///
    /// Like `run_streaming`, phase retrieval is rejected (Paganin couples detector
    /// rows within a projection, which a row-chunked read cannot satisfy).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streaming_pipelined<RF, WF>(
        &self,
        make_reader: RF,
        make_writer: WF,
        geom: &Geometry,
        algorithm: Algorithm,
        params: &ReconParams,
        prep: &PrepOptions,
        engine: &Engine,
    ) -> Result<()>
    where
        RF: FnOnce() -> Result<Box<dyn crate::io::DatasetReader>> + Send,
        WF: FnOnce() -> Result<Box<dyn crate::io::VolumeWriter>> + Send,
    {
        // Full-volume case = the whole z-range; the reader clamps `usize::MAX` to nz.
        self.run_streaming_pipelined_range(
            0,
            usize::MAX,
            make_reader,
            make_writer,
            geom,
            algorithm,
            params,
            prep,
            engine,
        )
    }

    /// Like [`run_streaming_pipelined`](Self::run_streaming_pipelined) but
    /// reconstructs and writes only the **contiguous z-shard** `[z_start, z_end)`
    /// (clamped to the dataset's slice count). Each shard reads only its own rows
    /// and writes them at their *global* slice offset, so several shards — one per
    /// GPU, each in its own process via `CUDA_VISIBLE_DEVICES` — fan a single
    /// reconstruction across devices without coordinating: the per-slice analytic
    /// methods have no cross-row coupling and the TIFF writer keys each slice by
    /// its global index, so disjoint shards never collide.
    ///
    /// `reserve(total_nz)` still receives the *full* slice count (the writer sizes
    /// its container to the whole volume); only the read/reconstruct/write loop is
    /// bounded to the shard. Single-container writers (H5/Zarr) must therefore not
    /// be sharded across processes — the caller restricts sharding to TIFF output.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streaming_pipelined_range<RF, WF>(
        &self,
        z_start: usize,
        z_end: usize,
        make_reader: RF,
        make_writer: WF,
        geom: &Geometry,
        algorithm: Algorithm,
        params: &ReconParams,
        prep: &PrepOptions,
        engine: &Engine,
    ) -> Result<()>
    where
        RF: FnOnce() -> Result<Box<dyn crate::io::DatasetReader>> + Send,
        WF: FnOnce() -> Result<Box<dyn crate::io::VolumeWriter>> + Send,
    {
        if !prep.row_separable() {
            return Err(crate::error::Error::InvalidParam(
                "ReconSteps::run_streaming_pipelined does not support phase retrieval \
                 (row-coupled); use run() for a phase pipeline"
                    .into(),
            ));
        }
        self.check_cancel()?;
        let backend = engine.backend();
        let chunk = self.chunk_rows.max(1);
        let cuda = backend.device() == crate::backend::DeviceKind::Cuda;
        // Cancelled with `self.cancel`, or by the first compute worker to fail.
        // The reader polls its own clone (to stop issuing reads early); the
        // compute loop's check is the one that surfaces `Cancelled`.
        let stop = self.cancel.child();
        let cancel_reader = stop.clone();

        // read thread → compute (one worker per device part) → write thread,
        // each bounded. The reader learns the slice count, so it divides the
        // rows over the devices and hands compute the parts, their channels and
        // the rows one device's reconstructor would be sized to.
        type ChunkRx = std::sync::mpsc::Receiver<(usize, usize, ChunkMsg)>;
        type Plan = (usize, Vec<(crate::cuda::DevicePart, ChunkRx)>);
        let (plan_tx, plan_rx) = std::sync::mpsc::sync_channel::<Plan>(1);
        let (write_tx, write_rx) =
            std::sync::mpsc::sync_channel::<(usize, usize, Volume<f32>)>(PIPELINE_DEPTH);
        // One-shot: the reader thread (which owns `read_sizes`) hands the total
        // slice count to the writer thread so it can `reserve` before chunk 0
        // (H5/Zarr pre-size their container; TIFF's no-op ignores it).
        let (nz_tx, nz_rx) = std::sync::mpsc::sync_channel::<usize>(1);
        // Pinned-buffer pool (raw mode only): the reader fills a staging buffer
        // pulled from here, and the buffer comes back when whoever holds it last
        // drops it (`Pooled`), so the page-locked buffers are allocated ONCE — a
        // fresh `cudaHostAlloc` per chunk would cost more than the staging copy
        // it saves. `PIPELINE_DEPTH` per part plus one keeps the reader a full
        // depth ahead of every worker while one buffer is in flight.
        let (pool_tx, pool_rx) = std::sync::mpsc::channel::<Box<dyn crate::backend::HostBuffer>>();
        // Output-volume recycle pool: the writer hands each spent volume's
        // backing `Vec<f32>` back for the compute workers, which feed one per
        // chunk to their reconstructor (`give_reuse_buffer`) so the device→host
        // download copies into a warm allocation instead of a fresh 536 MB one
        // (~190 ms of first-touch page-faults per chunk avoided). Circulation is
        // bounded by the volume channel depth, so it cannot grow without limit.
        let spent = std::sync::Mutex::new(Vec::<Vec<f32>>::new());
        // The reader divides the rows over this thread's devices and pins its
        // staging buffers on the first of them.
        let carried = cuda.then(crate::cuda::carry);

        std::thread::scope(|s| {
            // Reader thread: build its own reader, stream each part's chunks.
            let reader_handle = s.spawn(move || -> Result<()> {
                let _scope = carried
                    .as_ref()
                    .map(crate::cuda::Carried::enter)
                    .transpose()?;
                let mut reader = make_reader()?;
                let (nproj, nz, nx, _nflat, _ndark) = reader.read_sizes()?;
                // This shard's row range, clamped to the dataset (full volume when
                // z_end == usize::MAX). z0 >= z1 means an empty shard: still hand the
                // writer the full count so it can reserve, then read nothing.
                let z0 = z_start.min(nz);
                let z1 = z_end.min(nz).max(z0);
                // Hand the writer the total slice count for `reserve` (ignore a
                // send error: a dropped receiver means the writer/compute side
                // already aborted, which the join below surfaces). This is the full
                // `nz`, not the shard extent — the writer sizes the whole volume.
                let _ = nz_tx.send(nz);
                // Whole chunks to each device, so every chunk is the one a single
                // device would reconstruct.
                let parts = match cuda {
                    true => crate::cuda::device_parts(
                        z1 - z0,
                        chunk,
                        (z1 - z0) * nx * nx * nproj,
                        self.min_part_work,
                    ),
                    false => vec![crate::cuda::DevicePart {
                        dev: 0,
                        start: 0,
                        len: z1 - z0,
                    }],
                };
                let mut txs = Vec::with_capacity(parts.len());
                let mut plan = Vec::with_capacity(parts.len());
                for &p in &parts {
                    let (tx, rx) = std::sync::mpsc::sync_channel(PIPELINE_DEPTH);
                    txs.push(tx);
                    plan.push((p, rx));
                }
                if plan_tx.send((chunk.min(z1 - z0), plan)).is_err() {
                    return Ok(());
                }
                // CUDA's device-resident raw path wants chunks read straight into a
                // pinned staging buffer (direct-DMA H2D, no driver staging copy);
                // CPU/wgpu take the owned-`Dataset` path.
                let raw_mode = backend.wants_raw_chunks();
                if raw_mode {
                    // Prime the pool, sized to the largest chunk, allocated once
                    // and recycled for the whole run.
                    let max_len = nproj * chunk.min(nz.max(1)) * nx;
                    for _ in 0..parts.len() * PIPELINE_DEPTH + 1 {
                        let _ = pool_tx.send(backend.alloc_host_buffer(max_len));
                    }
                }
                // Chunk `i` of every part in turn, so each worker is fed.
                let rounds = parts
                    .iter()
                    .map(|p| p.len.div_ceil(chunk))
                    .max()
                    .unwrap_or(0);
                for i in 0..rounds {
                    for (p, tx) in parts.iter().zip(&txs) {
                        if i * chunk >= p.len {
                            continue;
                        }
                        if cancel_reader.is_cancelled() {
                            return Ok(()); // compute's check owns the Cancelled error
                        }
                        let r0 = z0 + p.start + i * chunk;
                        let r1 = (r0 + chunk).min(z0 + p.start + p.len);
                        let msg = if raw_mode {
                            let rows = r1 - r0;
                            let need = nproj * rows * nx;
                            // Recycle a pinned buffer: every one in use is in a
                            // worker's hands or queue, and comes back when it
                            // is consumed or dropped.
                            let Ok(buf) = pool_rx.recv() else {
                                return Ok(());
                            };
                            let mut buf = Pooled {
                                buf: Some(buf),
                                pool: pool_tx.clone(),
                            };
                            let aux = reader.read_chunk_into(
                                r0,
                                r1,
                                &mut buf.get_mut().as_mut_slice()[..need],
                            )?;
                            ChunkMsg::Raw {
                                data: buf,
                                dims: (nproj, rows, nx),
                                flat: aux.flat,
                                dark: aux.dark,
                                theta: aux.theta,
                            }
                        } else {
                            ChunkMsg::Host(reader.read_chunk(r0, r1)?)
                        };
                        // A send error means compute hung up (errored/aborted); stop
                        // reading — the compute side already owns the real error.
                        if tx.send((r0, r1, msg)).is_err() {
                            return Ok(());
                        }
                    }
                }
                Ok(())
                // The part senders drop here → each worker's recv loop ends.
            });

            // Writer thread: build its own writer, drain results by row range.
            let spent = &spent;
            let writer_handle = s.spawn(move || -> Result<()> {
                let mut writer = make_writer()?;
                // Reserve from the reader's slice count before the first chunk.
                // A recv error means the reader died before sending nz — then no
                // chunks arrive either, so the loop below is a no-op.
                if let Ok(total_nz) = nz_rx.recv() {
                    writer.reserve(total_nz)?;
                }
                while let Ok((r0, r1, vol)) = write_rx.recv() {
                    writer.write_chunk(&vol, r0, r1)?;
                    // Return the spent volume's backing buffer for reuse.
                    // `into_raw_vec_and_offset` is a move, not a copy — the volume
                    // is standard C-layout here.
                    let buf = vol.array.into_raw_vec_and_offset().0;
                    spent
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(buf);
                }
                writer.finalize()?;
                Ok(())
            });

            // Compute: one worker per part, each on its part's device (the
            // backend lives here). The workers' `write_tx` clones and this one
            // drop when they end, terminating the writer thread.
            let compute = match plan_rx.recv() {
                // The reader died before planning; its join below owns the error.
                Err(_) => Ok(()),
                Ok((max_rows, plan)) => {
                    let parts: Vec<_> = plan.iter().map(|(p, _)| *p).collect();
                    let rxs: Vec<_> = plan
                        .into_iter()
                        .map(|(_, rx)| std::sync::Mutex::new(Some(rx)))
                        .collect();
                    let worker = |p: crate::cuda::DevicePart| {
                        let i = parts.iter().position(|q| q.start == p.start).unwrap_or(0);
                        let rx = rxs[i]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take();
                        let Some(rx) = rx else { return Ok(()) };
                        compute_chunks(
                            rx,
                            write_tx.clone(),
                            spent,
                            &stop,
                            backend,
                            geom,
                            (algorithm, max_rows),
                            params,
                            prep,
                        )
                    };
                    match cuda {
                        true => crate::cuda::on_parts(&parts, &stop, worker).map(drop),
                        false => parts.iter().try_for_each(|&p| worker(p)),
                    }
                }
            };
            drop(write_tx);

            // Join I/O threads, then surface the first error in causal order:
            // a reader error truncates the stream (compute ends Ok) so it must be
            // reported; a compute error is the root when reads succeeded.
            let read_res = reader_handle.join().expect("reader thread panicked");
            let write_res = writer_handle.join().expect("writer thread panicked");
            compute.and(read_res).and(write_res)
        })
    }
}

/// A staging buffer of the reader's pool, back in the pool when dropped: after
/// its chunk's upload, or unread when a failed worker drops its queue.
struct Pooled {
    buf: Option<Box<dyn crate::backend::HostBuffer>>,
    pool: std::sync::mpsc::Sender<Box<dyn crate::backend::HostBuffer>>,
}

impl Pooled {
    fn get(&self) -> &dyn crate::backend::HostBuffer {
        self.buf.as_deref().expect("held until dropped")
    }

    fn get_mut(&mut self) -> &mut dyn crate::backend::HostBuffer {
        self.buf.as_deref_mut().expect("held until dropped")
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let _ = self.pool.send(buf);
        }
    }
}

/// Compute stage of [`ReconSteps::run_streaming_pipelined`]: pull each read chunk,
/// run the per-chunk numeric pipeline (identical to `run_streaming`), and push the
/// reconstructed volume to the writer. Takes `write_tx` by value so it is dropped
/// when the stream ends, signalling the writer thread to finish.
/// One read chunk crossing reader→compute. Either **raw** projections read
/// straight into a host staging buffer (pinned for CUDA, for the device-resident
/// upload in [`reconstruct_chunk_raw`](crate::backend::StreamingAnalytic::reconstruct_chunk_raw)),
/// or a fully host-assembled [`Dataset`] (CPU/wgpu). The reader picks per
/// [`Backend::wants_raw_chunks`](crate::backend::Backend::wants_raw_chunks).
enum ChunkMsg {
    /// Raw projection chunk `[nproj, rows, nx]` in a staging buffer, plus the
    /// chunk's flat/dark frames and angles.
    Raw {
        data: Pooled,
        dims: (usize, usize, usize),
        flat: Option<Frames<f32>>,
        dark: Option<Frames<f32>>,
        theta: Vec<f32>,
    },
    /// Fully host-assembled dataset (the original owned-array path).
    Host(Dataset<f32>),
}

#[allow(clippy::too_many_arguments)]
fn compute_chunks(
    read_rx: std::sync::mpsc::Receiver<(usize, usize, ChunkMsg)>,
    write_tx: std::sync::mpsc::SyncSender<(usize, usize, Volume<f32>)>,
    spent: &std::sync::Mutex<Vec<Vec<f32>>>,
    cancel: &CancelToken,
    backend: &dyn crate::backend::Backend,
    geom: &Geometry,
    (algorithm, max_rows): (Algorithm, usize),
    params: &ReconParams,
    prep: &PrepOptions,
) -> Result<()> {
    // Reuse one backend reconstructor across all chunks (see
    // `recon_chunk_reusing`): a many-chunk job pays the cuFFT-plan / f16-texture
    // setup once, not per chunk.
    let mut recon: Option<Option<Box<dyn crate::backend::StreamingAnalytic>>> = None;
    while let Ok((r0, r1, msg)) = read_rx.recv() {
        if cancel.is_cancelled() {
            // Dropping read_rx/write_tx unwinds the reader (send fails, breaks)
            // and lets the writer finalize what was already written.
            return Err(crate::error::Error::Cancelled);
        }
        // Feed a volume buffer the writer has returned back to the
        // reconstructor so this chunk's device→host download reuses a warm
        // allocation (no-op for backends that build the volume on the host).
        let buf = spent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop();
        if let (Some(buf), Some(Some(r))) = (buf, recon.as_mut()) {
            r.give_reuse_buffer(buf);
        }
        let chunk_geom = chunk_geometry(geom, r0, r1);
        let vol = match msg {
            ChunkMsg::Raw {
                data,
                dims,
                flat,
                dark,
                theta,
            } => {
                let vol = raw_chunk_to_volume(
                    &mut recon,
                    backend,
                    data.get(),
                    dims,
                    flat,
                    dark,
                    theta,
                    geom,
                    &chunk_geom,
                    (algorithm, max_rows),
                    params,
                    prep,
                )?;
                // The H2D inside `reconstruct_chunk_raw` is synchronous, so the
                // buffer is free to go back to the pool now.
                drop(data);
                vol
            }
            ChunkMsg::Host(ds) => chunk_to_volume(
                &mut recon,
                backend,
                ds,
                geom,
                &chunk_geom,
                (algorithm, max_rows),
                params,
                prep,
            )?,
        };
        // A send error means the writer hung up (errored); stop — the writer
        // thread owns the real error, surfaced after join.
        if write_tx.send((r0, r1, vol)).is_err() {
            break;
        }
    }
    Ok(())
}

/// A copy of `geom` whose rotation center is restricted to detector rows
/// `[r0, r1)` (so a `PerRow` center lines up with a z-chunk; a scalar center is
/// unchanged).
fn chunk_geometry(geom: &Geometry, r0: usize, r1: usize) -> Geometry {
    use crate::geometry::Center;
    let center = match &geom.center {
        Center::Scalar(c) => Center::Scalar(*c),
        Center::PerRow(v) => Center::PerRow(v[r0..r1].to_vec()),
    };
    Geometry {
        center,
        ..geom.clone()
    }
}

/// Turn one raw read chunk into its reconstructed volume, reusing a single
/// backend reconstructor across chunks. Shared by [`run_streaming`] and the
/// pipelined `compute_chunks` so both run the identical per-chunk numeric
/// pipeline.
///
/// On the first chunk it asks the backend for a handle-reusing
/// [`StreamingAnalytic`] sized to the run's largest chunk, `max_rows` (what one
/// device's first chunk is, even where a device part starts with a shorter
/// one), and reuses it for every later chunk — so a streaming run pays the
/// FBP-filter / back-projection setup (cuFFT plans, f16 texture arrays) **once**
/// instead of per chunk. `slot` carries it across calls: `None` = not yet built,
/// `Some(None)` = the backend declined for this algorithm (CPU backend,
/// gridrec/lprec/fourierrec) so use the stateless [`crate::recon::recon`],
/// `Some(Some(_))` = reuse.
///
/// Two routes, identical output:
/// - **Device-resident** (CUDA): the raw projection chunk goes straight to
///   [`StreamingAnalytic::reconstruct_chunk_raw`], which does dark/flat
///   correction, minus-log, the projection→sinogram transpose, and any
///   GPU-ported `stripe` removal on the device — one PCIe upload, one download,
///   no host normalize round-trip or transpose copy. The reconstructor decides
///   whether it can run the requested `stripe` on the GPU; when it cannot (or
///   has no device path at all) it returns `Ok(None)` and the whole chunk falls
///   through to the host route.
/// - **Host** (CPU/wgpu, or a stripe method with no GPU port): normalize →
///   transpose → stripe removal on the host, then `reconstruct_chunk` /
///   stateless `recon`.
#[allow(clippy::too_many_arguments)]
fn chunk_to_volume(
    slot: &mut Option<Option<Box<dyn crate::backend::StreamingAnalytic>>>,
    backend: &dyn crate::backend::Backend,
    ds: Dataset<f32>,
    geom: &Geometry,
    chunk_geom: &Geometry,
    (algorithm, max_rows): (Algorithm, usize),
    params: &ReconParams,
    prep: &PrepOptions,
) -> Result<Volume<f32>> {
    // Build the reusable reconstructor on the first chunk, sized to the run's
    // largest chunk of `max_rows` rows.
    ensure_slot(
        slot,
        backend,
        algorithm,
        params,
        geom,
        ds.data.n_cols(),
        max_rows,
    )?;
    // Device-resident fast path. The reconstructor applies any GPU-ported stripe
    // method itself and returns `Ok(None)` when it cannot (no device path, or the
    // stripe method has no GPU port), in which case the whole chunk falls through
    // to the host route below.
    if let Some(Some(s)) = slot.as_mut() {
        let std = ds.data.array.as_standard_layout();
        let raw = std.as_slice().ok_or_else(|| {
            crate::error::Error::InvalidParam("non-contiguous projection chunk".into())
        })?;
        let dims = ds.data.array.dim();
        if let Some(vol) = s.reconstruct_chunk_raw(
            raw,
            dims,
            ds.flat.as_ref(),
            ds.dark.as_ref(),
            chunk_geom,
            prep.stripe,
        )? {
            return Ok(vol);
        }
    }
    host_path(slot, backend, ds, geom, chunk_geom, algorithm, params, prep)
}

/// Reconstruct one **raw** projection chunk delivered in a host staging buffer
/// (pinned for CUDA): the device-resident path uploads the staging slice straight
/// (a direct DMA when pinned), with no owned `ndarray` materialization. Only the
/// rare host fallback (a stripe method with no GPU port) copies the projections
/// into an owned array. Mirrors [`chunk_to_volume`]'s two routes.
#[allow(clippy::too_many_arguments)]
fn raw_chunk_to_volume(
    slot: &mut Option<Option<Box<dyn crate::backend::StreamingAnalytic>>>,
    backend: &dyn crate::backend::Backend,
    data: &dyn crate::backend::HostBuffer,
    dims: (usize, usize, usize),
    flat: Option<Frames<f32>>,
    dark: Option<Frames<f32>>,
    theta: Vec<f32>,
    geom: &Geometry,
    chunk_geom: &Geometry,
    (algorithm, max_rows): (Algorithm, usize),
    params: &ReconParams,
    prep: &PrepOptions,
) -> Result<Volume<f32>> {
    let (nproj, rows, nx) = dims;
    // The staging buffer is sized to the largest chunk; this (possibly smaller,
    // trailing) chunk occupies only its `need`-element prefix.
    let need = nproj * rows * nx;
    let raw = &data.as_slice()[..need];
    // Reconstructor sized to the run's largest chunk: ncols = nx, nz = max_rows.
    ensure_slot(slot, backend, algorithm, params, geom, nx, max_rows)?;
    if let Some(Some(s)) = slot.as_mut() {
        if let Some(vol) = s.reconstruct_chunk_raw(
            raw,
            dims,
            flat.as_ref(),
            dark.as_ref(),
            chunk_geom,
            prep.stripe,
        )? {
            return Ok(vol);
        }
    }
    // Host fallback: materialize the staging projections into an owned array once,
    // then run the identical host route as `chunk_to_volume`.
    let array = Array3::from_shape_vec((nproj, rows, nx), raw.to_vec()).map_err(|e| {
        crate::error::Error::ShapeMismatch {
            expected: format!("[{nproj}, {rows}, {nx}]"),
            found: e.to_string(),
        }
    })?;
    let ds = Dataset {
        data: Tomo::new(array, Layout::Projection),
        flat,
        dark,
        theta,
    };
    host_path(slot, backend, ds, geom, chunk_geom, algorithm, params, prep)
}

/// Build the reusable streaming reconstructor into `slot` on the first chunk
/// (sized to `ncols`/`nz`), reused for every later chunk. `Some(None)` records
/// that the backend declined for this algorithm (host fallback).
fn ensure_slot(
    slot: &mut Option<Option<Box<dyn crate::backend::StreamingAnalytic>>>,
    backend: &dyn crate::backend::Backend,
    algorithm: Algorithm,
    params: &ReconParams,
    geom: &Geometry,
    ncols: usize,
    nz: usize,
) -> Result<()> {
    if slot.is_none() {
        let built = match backend.analytic_reconstruct() {
            Some(ar) => ar.streaming(algorithm, params, geom, ncols, nz)?,
            None => None,
        };
        *slot = Some(built);
    }
    Ok(())
}

/// Host reconstruction route shared by [`chunk_to_volume`] and
/// [`raw_chunk_to_volume`]: normalize → transpose (to a C-contiguous sinogram so
/// the back-projector can take a flat slice) → stripe removal → reconstruct from
/// the prepared sinogram (`slot` is already built; `recon_chunk_reusing` just
/// dispatches).
#[allow(clippy::too_many_arguments)]
fn host_path(
    slot: &mut Option<Option<Box<dyn crate::backend::StreamingAnalytic>>>,
    backend: &dyn crate::backend::Backend,
    mut ds: Dataset<f32>,
    geom: &Geometry,
    chunk_geom: &Geometry,
    algorithm: Algorithm,
    params: &ReconParams,
    prep: &PrepOptions,
) -> Result<Volume<f32>> {
    crate::prep::normalize_dataset(&mut ds, backend)?;
    let mut sino = ds.data.to_layout(Layout::Sinogram);
    sino.array = sino.array.as_standard_layout().to_owned();
    crate::prep::remove_stripe(&mut sino, prep.stripe)?;
    recon_chunk_reusing(slot, backend, &sino, geom, chunk_geom, algorithm, params)
}

/// Reconstruct one **already-prepared** sinogram chunk, reusing a single backend
/// reconstructor across chunks. Used directly by [`ReconSteps::run`] (which
/// normalizes + transposes the whole dataset up front, then slices sinogram
/// chunks) and as the host fallback inside [`chunk_to_volume`].
///
/// Builds the handle-reusing [`StreamingAnalytic`] on the first chunk (sized to
/// that chunk's `nz`, the largest) when `slot` is still `None`, and reuses it
/// afterwards; `Some(None)` means the backend declined for this algorithm so the
/// stateless [`crate::recon::recon`] is used.
fn recon_chunk_reusing(
    slot: &mut Option<Option<Box<dyn crate::backend::StreamingAnalytic>>>,
    backend: &dyn crate::backend::Backend,
    sino: &Tomo<f32>,
    geom: &Geometry,
    chunk_geom: &Geometry,
    algorithm: Algorithm,
    params: &ReconParams,
) -> Result<Volume<f32>> {
    if slot.is_none() {
        let built = match backend.analytic_reconstruct() {
            Some(ar) => ar.streaming(algorithm, params, geom, sino.n_cols(), sino.n_rows())?,
            None => None,
        };
        *slot = Some(built);
    }
    match slot.as_mut().expect("slot built above").as_mut() {
        Some(s) => s.reconstruct_chunk(sino, chunk_geom),
        None => crate::recon::recon(sino, chunk_geom, algorithm, params, backend),
    }
}

#[cfg(all(test, feature = "cuda"))]
mod multi_device_tests {
    use super::*;
    use crate::io::{ChunkAux, DatasetReader, VolumeWriter};
    use crate::{BackendKind, CudaBackend};
    use ndarray::{Axis, Slice};
    use std::sync::{Arc, Mutex};

    struct MemReader(Dataset<f32>);

    impl DatasetReader for MemReader {
        fn read_sizes(&mut self) -> Result<(usize, usize, usize, usize, usize)> {
            let (nproj, nz, nx) = self.0.data.array.dim();
            Ok((nproj, nz, nx, 0, 0))
        }
        fn read_theta(&mut self) -> Result<Vec<f32>> {
            Ok(self.0.theta.clone())
        }
        fn read_all(&mut self) -> Result<Dataset<f32>> {
            Ok(self.0.clone())
        }
        fn read_chunk(&mut self, row0: usize, row1: usize) -> Result<Dataset<f32>> {
            let rows = self
                .0
                .data
                .array
                .slice_axis(Axis(1), Slice::from(row0..row1));
            Ok(Dataset {
                data: Tomo::new(rows.to_owned(), Layout::Projection),
                flat: None,
                dark: None,
                theta: self.0.theta.clone(),
            })
        }
        fn read_chunk_into(
            &mut self,
            row0: usize,
            row1: usize,
            out: &mut [f32],
        ) -> Result<ChunkAux> {
            let rows = self
                .0
                .data
                .array
                .slice_axis(Axis(1), Slice::from(row0..row1));
            for (o, v) in out.iter_mut().zip(rows.iter()) {
                *o = *v;
            }
            Ok(ChunkAux {
                flat: None,
                dark: None,
                theta: self.0.theta.clone(),
            })
        }
    }

    struct Collect(Arc<Mutex<Array3<f32>>>);

    impl VolumeWriter for Collect {
        fn write_chunk(&mut self, vol: &Volume<f32>, start: usize, end: usize) -> Result<()> {
            self.0
                .lock()
                .unwrap()
                .slice_axis_mut(Axis(0), Slice::from(start..end))
                .assign(&vol.array);
            Ok(())
        }
    }

    // A streamed run over two devices reconstructs each chunk as one device
    // does: bitwise for fbp, and for fourierrec to the atomicAdd gridding floor
    // two runs on one device already differ by.
    #[test]
    fn a_streamed_run_over_two_devices_matches_one() {
        if CudaBackend::new().is_err() || crate::cuda::selected_devices().len() < 2 {
            eprintln!("skipping: fewer than two CUDA devices");
            return;
        }
        let engine = Engine::new(BackendKind::Cuda).unwrap();
        let (nproj, nz, nx, chunk) = (180, 40, 64, 8);
        let data = Array3::from_shape_fn((nproj, nz, nx), |(p, z, x)| {
            let (t, u) = (p as f32 * 0.035, x as f32 / nx as f32 - 0.5);
            let d = u - 0.2 * t.cos() - 0.05 * (z as f32 * 0.3).sin();
            (-(1.5 * (-d * d * 60.0).exp() + 0.3 * (-u * u * 8.0).exp())).exp()
        });
        let theta: Vec<f32> = (0..nproj)
            .map(|p| p as f32 * std::f32::consts::PI / nproj as f32)
            .collect();
        let ds = Dataset {
            data: Tomo::new(data, Layout::Projection),
            flat: None,
            dark: None,
            theta: theta.clone(),
        };
        let geom = Geometry::parallel(crate::Angles(theta), nx, nz, 1.0);
        let params = ReconParams::default();
        let run = |devices: &str, algorithm| {
            std::env::set_var("TOMOXIDE_CUDA_DEVICES", devices);
            let parts = crate::cuda::device_parts(nz, chunk, nz * nx * nx * nproj, 1).len();
            let vol = Arc::new(Mutex::new(Array3::zeros((nz, nx, nx))));
            let (ds, out) = (ds.clone(), Arc::clone(&vol));
            let mut steps = ReconSteps::new(chunk);
            steps.min_part_work = 1;
            steps
                .run_streaming_pipelined(
                    move || Ok(Box::new(MemReader(ds)) as Box<dyn DatasetReader>),
                    move || Ok(Box::new(Collect(out)) as Box<dyn VolumeWriter>),
                    &geom,
                    algorithm,
                    &params,
                    &PrepOptions::default(),
                    &engine,
                )
                .unwrap();
            std::env::remove_var("TOMOXIDE_CUDA_DEVICES");
            let vol = vol.lock().unwrap().clone();
            (parts, vol)
        };
        let (one, fbp1) = run("0", Algorithm::Fbp);
        let (two, fbp2) = run("0,1", Algorithm::Fbp);
        assert_eq!((one, two), (1, 2));
        assert!(fbp1
            .iter()
            .zip(&fbp2)
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        let (_, f1) = run("0", Algorithm::Fourierrec);
        let (_, f2) = run("0,1", Algorithm::Fourierrec);
        let peak = f1.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = f1
            .iter()
            .zip(&f2)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            diff <= 2e-6 * peak,
            "fourierrec max |Δ| {diff:e} of peak {peak:e}"
        );
    }

    // 37 rows in chunks of 8 over three parts leave the last part one 5-row
    // chunk. Its reconstructor is sized as one device's, to a whole chunk, so
    // fourierrec pairs its slices as one device does: within the atomicAdd
    // floor two runs on one device differ by (1e-6 of the peak).
    #[test]
    fn a_part_shorter_than_a_chunk_reconstructs_as_one_device() {
        if CudaBackend::new().is_err() || crate::cuda::selected_devices().len() < 2 {
            eprintln!("skipping: fewer than two CUDA devices");
            return;
        }
        let engine = Engine::new(BackendKind::Cuda).unwrap();
        let (nproj, nz, nx, chunk) = (180, 37, 64, 8);
        let data = Array3::from_shape_fn((nproj, nz, nx), |(p, z, x)| {
            let (t, u) = (p as f32 * 0.035, x as f32 / nx as f32 - 0.5);
            let d = u - 0.2 * t.cos() - 0.05 * (z as f32 * 0.3).sin();
            (-(1.5 * (-d * d * 60.0).exp() + 0.3 * (-u * u * 8.0).exp())).exp()
        });
        let theta: Vec<f32> = (0..nproj)
            .map(|p| p as f32 * std::f32::consts::PI / nproj as f32)
            .collect();
        let ds = Dataset {
            data: Tomo::new(data, Layout::Projection),
            flat: None,
            dark: None,
            theta: theta.clone(),
        };
        let geom = Geometry::parallel(crate::Angles(theta), nx, nz, 1.0);
        let run = |devices: &str| {
            std::env::set_var("TOMOXIDE_CUDA_DEVICES", devices);
            let parts = crate::cuda::device_parts(nz, chunk, nz * nx * nx * nproj, 1);
            let vol = Arc::new(Mutex::new(Array3::zeros((nz, nx, nx))));
            let (ds, out) = (ds.clone(), Arc::clone(&vol));
            let mut steps = ReconSteps::new(chunk);
            steps.min_part_work = 1;
            steps
                .run_streaming_pipelined(
                    move || Ok(Box::new(MemReader(ds)) as Box<dyn DatasetReader>),
                    move || Ok(Box::new(Collect(out)) as Box<dyn VolumeWriter>),
                    &geom,
                    Algorithm::Fourierrec,
                    &ReconParams::default(),
                    &PrepOptions::default(),
                    &engine,
                )
                .unwrap();
            std::env::remove_var("TOMOXIDE_CUDA_DEVICES");
            let lens: Vec<usize> = parts.iter().map(|p| p.len).collect();
            let vol = vol.lock().unwrap().clone();
            (lens, vol)
        };
        let (_, one) = run("0");
        let (lens, three) = run("0,1,0");
        assert_eq!(lens, [16, 16, 5]);
        let peak = one.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = one
            .iter()
            .zip(&three)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff <= 2e-6 * peak, "max |Δ| {:e} of the peak", diff / peak);
    }

    /// A CUDA-like backend whose streamed reconstruction of the chunk starting at
    /// row `r0` (read by [`RowReader`] as its value) takes 400 ms below row
    /// `slow_below` and fails at the rows in `fail`.
    struct Faulty {
        slow_below: usize,
        fail: Vec<usize>,
    }

    impl crate::backend::Backend for Faulty {
        fn name(&self) -> &'static str {
            "cuda"
        }
        fn device(&self) -> crate::backend::DeviceKind {
            crate::backend::DeviceKind::Cuda
        }
        fn supports(&self, _: crate::dtype::Dtype) -> bool {
            true
        }
        fn analytic_reconstruct(&self) -> Option<&dyn crate::backend::AnalyticReconstruct> {
            Some(self)
        }
        fn wants_raw_chunks(&self) -> bool {
            true
        }
    }

    impl crate::backend::AnalyticReconstruct for Faulty {
        fn reconstruct(
            &self,
            _: &Tomo<f32>,
            _: &Geometry,
            _: Algorithm,
            _: &ReconParams,
        ) -> Result<Volume<f32>> {
            Err(crate::error::Error::Backend(
                "whole-volume path unused".into(),
            ))
        }
        fn streaming(
            &self,
            _: Algorithm,
            _: &ReconParams,
            _: &Geometry,
            _: usize,
            _: usize,
        ) -> Result<Option<Box<dyn crate::backend::StreamingAnalytic>>> {
            Ok(Some(Box::new(FaultyStream {
                slow_below: self.slow_below,
                fail: self.fail.clone(),
            })))
        }
    }

    struct FaultyStream {
        slow_below: usize,
        fail: Vec<usize>,
    }

    impl crate::backend::StreamingAnalytic for FaultyStream {
        fn reconstruct_chunk(&mut self, _: &Tomo<f32>, _: &Geometry) -> Result<Volume<f32>> {
            Err(crate::error::Error::Backend("host path unused".into()))
        }
        fn reconstruct_chunk_raw(
            &mut self,
            data: &[f32],
            (_, rows, nx): (usize, usize, usize),
            _: Option<&Frames<f32>>,
            _: Option<&Frames<f32>>,
            _: &Geometry,
            _: StripeMethod,
        ) -> Result<Option<Volume<f32>>> {
            let r0 = data[0] as usize;
            if r0 < self.slow_below {
                std::thread::sleep(std::time::Duration::from_millis(400));
            }
            if self.fail.contains(&r0) {
                return Err(crate::error::Error::Backend(format!(
                    "chunk at row {r0} fails"
                )));
            }
            Ok(Some(Volume::new(Array3::zeros((rows, nx, nx)))))
        }
    }

    /// A CUDA-like backend that records the device current where it pins a
    /// staging buffer and where it reconstructs a chunk, with the devices
    /// selected there.
    struct Seen(Arc<Mutex<Sightings>>);

    /// What happened, the device current there and the devices selected.
    type Sightings = std::collections::BTreeSet<(&'static str, i32, Vec<i32>)>;

    impl Seen {
        fn record(&self, what: &'static str) {
            let mut dev = -1;
            assert_eq!(
                unsafe { crate::cuda::ffi::tomoxide_cuda_get_device(&mut dev) },
                0
            );
            self.0
                .lock()
                .unwrap()
                .insert((what, dev, crate::cuda::selected_devices()));
        }
    }

    impl crate::backend::Backend for Seen {
        fn name(&self) -> &'static str {
            "cuda"
        }
        fn device(&self) -> crate::backend::DeviceKind {
            crate::backend::DeviceKind::Cuda
        }
        fn supports(&self, _: crate::dtype::Dtype) -> bool {
            true
        }
        fn analytic_reconstruct(&self) -> Option<&dyn crate::backend::AnalyticReconstruct> {
            Some(self)
        }
        fn wants_raw_chunks(&self) -> bool {
            true
        }
        fn alloc_host_buffer(&self, len: usize) -> Box<dyn crate::backend::HostBuffer> {
            self.record("pin");
            Box::new(crate::backend::VecHostBuffer::new(len))
        }
    }

    impl crate::backend::AnalyticReconstruct for Seen {
        fn reconstruct(
            &self,
            _: &Tomo<f32>,
            _: &Geometry,
            _: Algorithm,
            _: &ReconParams,
        ) -> Result<Volume<f32>> {
            Err(crate::error::Error::Backend(
                "whole-volume path unused".into(),
            ))
        }
        fn streaming(
            &self,
            _: Algorithm,
            _: &ReconParams,
            _: &Geometry,
            _: usize,
            _: usize,
        ) -> Result<Option<Box<dyn crate::backend::StreamingAnalytic>>> {
            Ok(Some(Box::new(Seen(Arc::clone(&self.0)))))
        }
    }

    impl crate::backend::StreamingAnalytic for Seen {
        fn reconstruct_chunk(&mut self, _: &Tomo<f32>, _: &Geometry) -> Result<Volume<f32>> {
            Err(crate::error::Error::Backend("host path unused".into()))
        }
        fn reconstruct_chunk_raw(
            &mut self,
            _: &[f32],
            (_, rows, nx): (usize, usize, usize),
            _: Option<&Frames<f32>>,
            _: Option<&Frames<f32>>,
            _: &Geometry,
            _: StripeMethod,
        ) -> Result<Option<Volume<f32>>> {
            self.record("chunk");
            Ok(Some(Volume::new(Array3::zeros((rows, nx, nx)))))
        }
    }

    // A streamed run in a device scope plans, pins and reconstructs on the
    // scope's devices, whatever TOMOXIDE_CUDA_DEVICES names: the reader thread
    // plans the parts and pins the staging buffers.
    #[test]
    fn a_streamed_run_in_a_scope_runs_on_its_devices() {
        if CudaBackend::new().is_err() || crate::cuda::selected_devices().len() < 2 {
            eprintln!("skipping: fewer than two CUDA devices");
            return;
        }
        let (nproj, nz, nx, chunk) = (4, 32, 8, 8);
        let run = |devices: &[i32]| {
            let seen = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
            let engine = Engine::from_backend(Box::new(Seen(Arc::clone(&seen))));
            let geom = Geometry::parallel(crate::Angles(vec![0.0; nproj]), nx, nz, 1.0);
            let mut steps = ReconSteps::new(chunk);
            steps.min_part_work = 1;
            let vol = Arc::new(Mutex::new(Array3::zeros((nz, nx, nx))));
            let _scope = crate::cuda::DeviceScope::enter(devices).unwrap();
            steps
                .run_streaming_pipelined(
                    move || Ok(Box::new(RowReader { nproj, nz, nx }) as Box<dyn DatasetReader>),
                    move || Ok(Box::new(Collect(vol)) as Box<dyn VolumeWriter>),
                    &geom,
                    Algorithm::Fbp,
                    &ReconParams::default(),
                    &PrepOptions::default(),
                    &engine,
                )
                .unwrap();
            let seen = seen.lock().unwrap().clone();
            seen
        };
        std::env::set_var("TOMOXIDE_CUDA_DEVICES", "0");
        let (one, two) = (run(&[1]), run(&[1, 0]));
        std::env::remove_var("TOMOXIDE_CUDA_DEVICES");
        assert_eq!(one, [("chunk", 1, vec![1]), ("pin", 1, vec![1])].into());
        assert_eq!(
            two,
            [
                ("chunk", 0, vec![0]),
                ("chunk", 1, vec![1]),
                ("pin", 1, vec![1, 0])
            ]
            .into()
        );
    }

    /// `nz` rows of `nproj` × `nx` frames whose every value is the row a chunk
    /// starts at.
    struct RowReader {
        nproj: usize,
        nz: usize,
        nx: usize,
    }

    impl DatasetReader for RowReader {
        fn read_sizes(&mut self) -> Result<(usize, usize, usize, usize, usize)> {
            Ok((self.nproj, self.nz, self.nx, 0, 0))
        }
        fn read_theta(&mut self) -> Result<Vec<f32>> {
            Ok(vec![0.0; self.nproj])
        }
        fn read_all(&mut self) -> Result<Dataset<f32>> {
            Err(crate::error::Error::Io("chunked reads only".into()))
        }
        fn read_chunk_into(&mut self, row0: usize, _: usize, out: &mut [f32]) -> Result<ChunkAux> {
            out.fill(row0 as f32);
            Ok(ChunkAux {
                flat: None,
                dark: None,
                theta: vec![0.0; self.nproj],
            })
        }
    }

    /// A streamed run over `devices` with the rows `fail` failing, or `None`
    /// if it has not returned after 30 s.
    fn streamed_with_failures(
        devices: &str,
        nz: usize,
        slow_below: usize,
        fail: &[usize],
    ) -> Option<Result<()>> {
        let (nproj, nx, chunk) = (4, 8, 8);
        let fail = fail.to_vec();
        std::env::set_var("TOMOXIDE_CUDA_DEVICES", devices);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let engine = Engine::from_backend(Box::new(Faulty { slow_below, fail }));
            let geom = Geometry::parallel(crate::Angles(vec![0.0; nproj]), nx, nz, 1.0);
            let mut steps = ReconSteps::new(chunk);
            steps.min_part_work = 1;
            let vol = Arc::new(Mutex::new(Array3::zeros((nz, nx, nx))));
            let r = steps.run_streaming_pipelined(
                move || Ok(Box::new(RowReader { nproj, nz, nx }) as Box<dyn DatasetReader>),
                move || Ok(Box::new(Collect(vol)) as Box<dyn VolumeWriter>),
                &geom,
                Algorithm::Fbp,
                &ReconParams::default(),
                &PrepOptions::default(),
                &engine,
            );
            let _ = tx.send(r);
        });
        let r = rx.recv_timeout(std::time::Duration::from_secs(30)).ok();
        std::env::remove_var("TOMOXIDE_CUDA_DEVICES");
        r
    }

    // Four parts of 24 rows: the first three are slow and fail on their first
    // chunk, holding every page-locked buffer the reader has, while the fourth
    // waits for its next chunk. The run still ends, with their error.
    #[test]
    fn a_streamed_run_ends_when_its_parts_fail() {
        if CudaBackend::new().is_err() || crate::cuda::selected_devices().len() < 2 {
            eprintln!("skipping: fewer than two CUDA devices");
            return;
        }
        crate::cuda::bring_up_devices();
        for (devices, nz, fail) in [
            ("0,1,0,1", 96, vec![0, 24, 48]),
            ("0,1,0,1", 96, vec![72]),
            ("0,1", 48, vec![0]),
            ("0,1,0", 72, vec![0, 24]),
        ] {
            let r = streamed_with_failures(devices, nz, 72, &fail);
            let r =
                r.unwrap_or_else(|| panic!("{devices}, rows {fail:?} failing: no return in 30 s"));
            let e = r.expect_err("a failing part fails the run");
            assert!(e.to_string().contains("fails"), "{devices}: {e}");
        }
    }
}
