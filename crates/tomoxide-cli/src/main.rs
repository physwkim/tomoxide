//! `tomoxide` — command-line front-end (ports tomocupy `__main__.py`:
//! `init` / `recon` / `recon_steps` / `status`).

mod chunk_cache;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Context};
use clap::{Parser, Subcommand};
use tomoxide::io::beamline::Format;
use tomoxide::io::DatasetReader;
use tomoxide::Algorithm;
use tomoxide::Center;
use tomoxide::{
    Angles, BackendKind, Dtype, Engine, Geometry, PhaseMethod, PrepOptions, ReconParams,
    StripeMethod,
};

use tomoxide::config::Config;
use tomoxide::recon::ring::{RingParams, RingWriter};

/// GPU/CPU tomographic reconstruction (tomopy + tomocupy, in Rust).
#[derive(Parser, Debug)]
#[command(name = "tomoxide", version = env!("TOMOXIDE_VERSION"), about)]
struct Cli {
    /// Backend: auto | cpu | cuda | wgpu.
    #[arg(long, global = true, default_value = "auto")]
    backend: String,
    /// Verbose logging.
    #[arg(long, short, global = true)]
    verbose: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
#[command(rename_all = "snake_case")] // match tomocupy command names (recon_steps)
enum Command {
    /// Write a default configuration file.
    Init {
        /// Output config path.
        #[arg(long, default_value = "tomoxide.toml")]
        config: PathBuf,
    },
    /// Show the resolved backend and configuration.
    Status {
        /// Config file to display (optional).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Find the rotation centre (and, for laminography, the tilt) without
    /// reconstructing the volume.
    ///
    /// Runs the procedure `docs/LAMINOGRAPHY_ALIGNMENT.md` prescribes, in its
    /// order: read the centre off the raw data first (the 360° mean projection is
    /// a bullseye on the axis — one pass, and it also says whether the scan was
    /// aligned at acquisition at all), then refine against reconstructions of a
    /// slice, or of the sample band `--focus_z` states. The refinement uses the CUDA probes, so a whole sweep is one
    /// launch per axis instead of one full volume per grid point.
    Align {
        /// Input DXchange HDF5 file.
        file: PathBuf,
        /// Output slice to refine on: a row of the reconstruction, `[0, nz)` for
        /// parallel beam and `[0, rh)` for laminography — the same volume z a
        /// reconstruction's slice index means, in any algorithm. Default: the
        /// midpoint of `--focus_z` if given, else the middle of the volume. It
        /// must be a slice the sample actually occupies — check the -v focus
        /// curve, a flat one means this slice is empty.
        #[arg(long)]
        slice: Option<usize>,
        /// Average every Nth projection for the ring estimate.
        #[arg(long, default_value_t = 10)]
        ring_step: usize,
        /// Skip the reconstruction refinement and report the ring estimate only
        /// (no GPU needed).
        #[arg(long)]
        rings_only: bool,
        /// Centre search half-width, in detector columns, around the ring estimate.
        #[arg(long, default_value_t = 8.0)]
        center_width: f32,
        /// Centre search step. Sub-pixel steps are exact — `center_probe_sweep`
        /// anchors one probe per fractional offset.
        #[arg(long, default_value_t = 0.25)]
        center_step: f32,
        /// Laminography tilt in DEGREES. Builds the geometry the centre is scored
        /// under, and is the starting guess for `--tilt_width`. Omit for
        /// parallel-beam.
        #[arg(long)]
        lamino_angle: Option<f32>,
        /// Search the tilt too: half-width in DEGREES around `--lamino_angle`.
        /// **This costs one full reconstruction per candidate** — a fixed slice
        /// cannot rank tilts (the in-focus layer moves in z with the tilt), so
        /// there is no probe shortcut. Omitted = the centre only, seconds not
        /// minutes.
        #[arg(long)]
        tilt_width: Option<f32>,
        /// Tilt search step, in degrees. Below ~0.5° the ~2 %/° response is not
        /// worth the reconstruction each step costs.
        #[arg(long, default_value_t = 1.0)]
        tilt_step: f32,
        /// The sample's z-band, `LO:HI` inclusive, read off a reconstruction at
        /// `--lamino_angle`. The centre sweep scores each candidate by its mean
        /// focus over it, and a tilt scan (`--tilt_width`) scores
        /// only inside it — the band follows the tilt into each candidate's
        /// volume by itself, since the sample's detector rows do not move.
        /// Useful wherever structured noise competes with the sample for the
        /// focus score.
        #[arg(long, value_parser = parse_zband)]
        focus_z: Option<(usize, usize)>,
        /// Ignore the ring estimate's misalignment flag and refine anyway.
        #[arg(long)]
        force: bool,
        /// discorpy coefficient file (.txt/.json): correct the detector's lens
        /// distortion before aligning. Needs the `distortion` feature.
        #[arg(long)]
        distortion_file: Option<PathBuf>,
        #[command(flatten)]
        format: FormatArgs,
    },
    /// Full in-memory reconstruction.
    Recon {
        #[command(flatten)]
        common: CommonRecon,
        /// Detector rows per streaming chunk for the auto-pipelined CUDA path.
        /// Omit to use the `tune_chunk` cache for this file/algorithm/GPU if
        /// present, else the safe default; an explicit value always overrides.
        #[arg(long)]
        chunk: Option<usize>,
        /// First detector row (slice) to reconstruct, inclusive. Together with
        /// `--end-row` restricts output to a contiguous z-shard. Omit for the
        /// whole volume. Set internally by the multi-GPU orchestrator (one
        /// process per GPU), but usable directly to reconstruct a sub-range.
        #[arg(long)]
        start_row: Option<usize>,
        /// One past the last detector row (slice) to reconstruct, exclusive. See
        /// `--start-row`. Omit for the whole volume.
        #[arg(long)]
        end_row: Option<usize>,
        /// Laminography tilt angle in DEGREES (tomocupy `--lamino-angle`). When
        /// set, the rotation axis is tilted by this angle and the whole stack is
        /// reconstructed at once (CUDA, f32 only): fbp/linerec/fourierrec by the
        /// streaming laminography back-projection, the iterative methods by the
        /// tilted projector pair. Omit for ordinary parallel-beam tomography.
        #[arg(long)]
        lamino_angle: Option<f32>,
        /// Laminography reconstruction height (output z-slices), the same for
        /// every method. Omit for tomocupy's auto height
        /// `ceil(nz / cos(lamino_angle) / 2) * 2`.
        #[arg(long)]
        lamino_rh: Option<usize>,
    },
    /// Chunked / streaming reconstruction (out-of-core).
    ReconSteps {
        #[command(flatten)]
        common: CommonRecon,
        /// Detector rows (slices) reconstructed/written per pipeline chunk
        /// (tomocupy `--nsino-per-chunk`). Omit to use the config's
        /// `nsino_per_chunk`, else the safe default. Smaller = more
        /// read/compute/write overlap; larger = fewer per-chunk launches.
        #[arg(long)]
        chunk: Option<usize>,
    },
    /// Measure the best pipeline `--chunk` for this file/algorithm/GPU and
    /// cache it (so a later `recon` auto-applies it). Times a full streaming
    /// reconstruction per power-of-two candidate and records the fastest.
    TuneChunk {
        /// Input DXchange HDF5 file.
        file: PathBuf,
        /// Algorithm to tune (must be a CUDA pipelined method: fbp, linerec,
        /// fourierrec, lprec).
        #[arg(long, default_value = "fbp")]
        algorithm: String,
        /// Rotation-axis column (omit to use the detector midline).
        #[arg(long)]
        center: Option<f32>,
        /// Reconstruction precision the chunk is tuned for: float32 | float16.
        #[arg(long, default_value = "float32")]
        dtype: String,
        #[command(flatten)]
        distortion: DistortionArgs,
    },
}

/// How the input is laid out when it is not a DXchange file: `recon`,
/// `recon_steps` and `align` then read another beamline's scan where it lies.
#[derive(clap::Args, Debug)]
#[command(rename_all = "snake_case")]
struct FormatArgs {
    /// The beamline format of the input, named as dxchange's reader of it
    /// (als_832, als_832h5, anka_topotomo, aps_1id, aps_2bm, aps_5bm, aps_7bm,
    /// aps_13bm, aps_32id, aps_tomoscan_hdf5, aus_microct, diamond_l12,
    /// elettra_syrmep, lnls_imx, nexus, nsls2_fxi18_h5, petraIII_p05,
    /// sesame_beats, sls_tomcat). The input is then that format's file,
    /// folder, or (als_832, aps_1id, sls_tomcat) file name without index and
    /// extension. Omit for a DXchange file (or the config's `file_format`).
    #[arg(long)]
    format: Option<String>,
    /// First projection's angle in DEGREES, with `--last_deg`: needed by a
    /// format whose files state no angles, refused by one that states them.
    #[arg(long, allow_hyphen_values = true)]
    first_deg: Option<f64>,
    /// Last projection's angle in DEGREES.
    #[arg(long, allow_hyphen_values = true)]
    last_deg: Option<f64>,
    /// File numbers of the projections to read, `N` or `A:B` (B excluded),
    /// comma-separated [default: the format's own, or every file there].
    #[arg(long, value_parser = parse_indices)]
    ind_tomo: Option<Indices>,
    /// File numbers of the flat fields to read (TIFF folder formats).
    #[arg(long, value_parser = parse_indices)]
    ind_flat: Option<Indices>,
    /// File numbers of the dark fields to read (TIFF folder formats).
    #[arg(long, value_parser = parse_indices)]
    ind_dark: Option<Indices>,
    /// APS tomoscan formats: read `/exchange<N>` in place of `/exchange`.
    #[arg(long)]
    exchange_rank: Option<usize>,
    /// aps_1id: the layer of the scan log to read [default: 0].
    #[arg(long)]
    layer: Option<usize>,
    /// nexus: the group holding `data` and `rotation_angle`
    /// [default: /entry1/tomo_entry/data].
    #[arg(long)]
    data_path: Option<String>,
    /// nexus: the dataset saying what each frame is
    /// [default: /entry1/instrument/image_key/image_key].
    #[arg(long)]
    image_key_path: Option<String>,
}

/// A list of file numbers, as one command-line value.
#[derive(Clone, Debug)]
struct Indices(Vec<usize>);

fn parse_indices(s: &str) -> Result<Indices, String> {
    let number = |t: &str| t.trim().parse::<usize>().map_err(|e| format!("`{t}`: {e}"));
    let mut out = Vec::new();
    for item in s.split(',') {
        match item.split_once(':') {
            Some((a, b)) => out.extend(number(a)?..number(b)?),
            None => out.push(number(item)?),
        }
    }
    Ok(Indices(out))
}

impl FormatArgs {
    /// Overrides the config's layout keys with the flags given.
    fn apply(&self, cfg: &mut Config) {
        let numbers = |i: &Option<Indices>| i.as_ref().map(|i| i.0.clone());
        for (slot, flag) in [
            (&mut cfg.ind_tomo, &self.ind_tomo),
            (&mut cfg.ind_flat, &self.ind_flat),
            (&mut cfg.ind_dark, &self.ind_dark),
        ] {
            set(slot, numbers(flag).map(Some));
        }
        set(&mut cfg.file_format, self.format.clone().map(Some));
        set(&mut cfg.first_deg, self.first_deg.map(Some));
        set(&mut cfg.last_deg, self.last_deg.map(Some));
        set(&mut cfg.exchange_rank, self.exchange_rank.map(Some));
        set(&mut cfg.layer, self.layer.map(Some));
        set(&mut cfg.data_path, self.data_path.clone().map(Some));
        set(
            &mut cfg.image_key_path,
            self.image_key_path.clone().map(Some),
        );
    }

    /// The flags that hand `format` to a child process.
    fn pass(cmd: &mut std::process::Command, format: &Format) {
        let list = |v: &[usize]| v.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        let given = &format.given;
        cmd.arg("--format").arg(&format.name);
        for (flag, deg) in [
            ("--first_deg", format.first_deg),
            ("--last_deg", format.last_deg),
        ] {
            if let Some(deg) = deg {
                cmd.arg(format!("{flag}={deg}"));
            }
        }
        for (flag, ind) in [
            ("--ind_tomo", &given.ind_tomo),
            ("--ind_flat", &given.ind_flat),
            ("--ind_dark", &given.ind_dark),
        ] {
            if let Some(ind) = ind {
                cmd.arg(flag).arg(list(ind));
            }
        }
        cmd.arg("--exchange_rank")
            .arg(given.exchange_rank.to_string())
            .arg("--layer")
            .arg(given.layer.to_string())
            .arg("--data_path")
            .arg(&given.data_path)
            .arg("--image_key_path")
            .arg(&given.image_key_path);
    }
}

/// The lens-distortion model `recon`, `recon_steps` and `tune_chunk` read through.
#[derive(clap::Args, Debug)]
#[command(rename_all = "snake_case")]
struct DistortionArgs {
    /// discorpy coefficient file (.txt/.json) of the detector's lens
    /// distortion; the flat-fielded projections are corrected with it as they
    /// are read. Needs a build with the `distortion` feature.
    #[arg(long)]
    distortion_file: Option<String>,
    /// Centre of distortion `FROM_LEFT,FROM_TOP` in pixels, with
    /// `--distortion_coeffs` in place of a file.
    #[arg(long)]
    distortion_center: Option<String>,
    /// Comma-separated polynomial coefficients of the backward model.
    #[arg(long)]
    distortion_coeffs: Option<String>,
    /// Pixels cropped from every side of the corrected projections.
    #[arg(long)]
    distortion_crop_edges: Option<usize>,
}

impl DistortionArgs {
    /// Overrides the config's model with the flags given.
    fn apply(&self, cfg: &mut Config) -> anyhow::Result<()> {
        if self.distortion_file.is_some() {
            cfg.distortion_file = self.distortion_file.clone();
        }
        if let Some(center) = &self.distortion_center {
            let center = parse_f64_list(center).context("--distortion_center")?;
            let center: [f64; 2] = center
                .try_into()
                .map_err(|_| anyhow!("--distortion_center takes FROM_LEFT,FROM_TOP"))?;
            cfg.distortion_center = Some(center);
        }
        if let Some(coeffs) = &self.distortion_coeffs {
            cfg.distortion_coeffs = parse_f64_list(coeffs).context("--distortion_coeffs")?;
        }
        if let Some(crop) = self.distortion_crop_edges {
            cfg.distortion_crop_edges = crop;
        }
        Ok(())
    }

    /// The flags that hand `model` to a child process, which then reads no
    /// coefficient file.
    fn pass(cmd: &mut std::process::Command, model: &tomoxide::params::DistortionModel) {
        let list = |v: &[f64]| v.iter().map(f64::to_string).collect::<Vec<_>>().join(",");
        cmd.arg(format!(
            "--distortion_center={}",
            list(&[model.xcenter, model.ycenter])
        ))
        .arg(format!("--distortion_coeffs={}", list(&model.factors)))
        .arg("--distortion_crop_edges")
        .arg(model.crop_edges.to_string());
    }
}

/// Reconstruction knobs shared by `recon` and `recon_steps`. Every flag is
/// optional; an omitted flag falls back to the `--config` file (if given), then
/// to the built-in default. A given flag always overrides the config
/// (tomocupy-style precedence). See [`resolve`].
#[derive(clap::Args, Debug)]
#[command(rename_all = "snake_case")]
struct CommonRecon {
    /// Input DXchange HDF5 file.
    file: PathBuf,
    /// Optional TOML config (from `tomoxide init`). Supplies defaults for
    /// algorithm/center/dtype/filter/stripe/phase/num_iter/save_format/output/
    /// chunk (and, for `recon`, lamino_angle); any flag below overrides its
    /// config value.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Algorithm (fbp, gridrec, fourierrec, lprec, linerec, sirt, …). A
    /// comma-separated list chains stages, warm-starting each from the previous
    /// stage's volume (e.g. `--algorithm fbp,sirt` seeds SIRT with the FBP
    /// result); chaining uses the whole-volume path (`recon` only). Append
    /// `:iters` to an iterative stage to give it its own iteration budget
    /// (e.g. `--algorithm fbp,sirt:30,tv:10`); stages without it use
    /// `--num_iter`. Analytic stages reject `:iters`.
    #[arg(long)]
    algorithm: Option<String>,
    /// Rotation-axis column (omit to auto-find / use the detector midline).
    #[arg(long)]
    center: Option<f32>,
    /// Reconstruction precision: float32 | float16 (CUDA analytic paths only)
    /// [default: float32].
    #[arg(long)]
    dtype: Option<String>,
    /// Output format: tiff | h5 | zarr (tomocupy `--save-format`).
    #[arg(long)]
    save_format: Option<String>,
    /// Output base path — each writer adds its own suffix (tiff:
    /// `<base>_NNNNN.tiff` per slice; h5: `<base>.h5`; zarr: `<base>.zarr`)
    /// [default: the input path without its extension, plus _rec].
    #[arg(long)]
    output: Option<PathBuf>,
    /// Apodization filter (none|ramp|shepp|cosine|cosine2|hamming|hann|parzen).
    #[arg(long)]
    filter: Option<String>,
    /// Stripe-removal method (none|fw|ti|sf|vo-all|vo-sort|vo-filter|vo-large|
    /// vo-dead|vo-fit), applied before recon with tomopy/tomocupy default
    /// parameters.
    #[arg(long)]
    remove_stripe: Option<String>,
    /// Phase-retrieval method (none|paganin|Gpaganin|farago), applied before
    /// recon using the physics flags below.
    #[arg(long)]
    retrieve_phase: Option<String>,
    /// Remove ring artefacts from each reconstructed slice (a polar filter
    /// about the rotation axis). `--remove_ring` alone enables it;
    /// `--remove_ring false` disables a config-file setting.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    remove_ring: Option<bool>,
    /// Ring removal: shortest arc treated as a ring, degrees [default: 30].
    #[arg(long)]
    ring_theta_min: Option<i32>,
    /// Ring removal: radial half-width of the median, pixels [default: 30].
    #[arg(long)]
    ring_rwidth: Option<i32>,
    /// Ring removal: largest correction applied [default: unbounded].
    #[arg(long, allow_hyphen_values = true)]
    ring_thresh: Option<f32>,
    /// Ring removal: slice values are clamped to
    /// `[ring_thresh_min, ring_thresh_max]` before filtering [default:
    /// unbounded].
    #[arg(long, allow_hyphen_values = true)]
    ring_thresh_min: Option<f32>,
    #[arg(long, allow_hyphen_values = true)]
    ring_thresh_max: Option<f32>,
    #[command(flatten)]
    distortion: DistortionArgs,
    #[command(flatten)]
    format: FormatArgs,
    /// Iterations for iterative algorithms (sirt/mlem/osem/… ). Ignored by the
    /// analytic methods. In a chain this is the default per stage; a stage's
    /// own `name:iters` suffix (see `--algorithm`) overrides it.
    #[arg(long)]
    num_iter: Option<usize>,
    /// Regularization parameters for iterative methods (`reg_par`), a
    /// comma-separated f32 list (e.g. `--reg_par 0.5,0.01`).
    #[arg(long)]
    reg_par: Option<String>,
    /// Truncated-projection support extension for iterative methods: solve on
    /// an edge-replicate widened lane (+`ncols/4` per side) and return the
    /// central crop, so samples overhanging the field of view stop producing a
    /// FOV-edge ring. `--ext_pad` alone enables it; `--ext_pad false` disables
    /// a config-file setting. Ignored by analytic methods. ~2.25x cost/iter.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    ext_pad: Option<bool>,
    /// Stripe removal (`fw`): damping factor `sigma` [default: 2.0].
    #[arg(long)]
    fw_sigma: Option<f32>,
    /// Stripe removal (`fw`): decomposition level (`0`/omitted = auto).
    #[arg(long)]
    fw_level: Option<usize>,
    /// Stripe removal (`ti`): number of blocks (`0` = whole sinogram) [default: 0].
    #[arg(long)]
    ti_nblock: Option<usize>,
    /// Stripe removal (`ti`): damping factor `beta` [default: 1.5].
    #[arg(long)]
    ti_beta: Option<f32>,
    /// Stripe removal (`sf`): median window size [default: 5].
    #[arg(long)]
    sf_size: Option<usize>,
    /// Stripe removal (`vo-all`): signal-to-noise ratio [default: 3.0].
    #[arg(long)]
    vo_snr: Option<f32>,
    /// Stripe removal (`vo-all`): large-stripe window size [default: 61].
    #[arg(long)]
    vo_la_size: Option<usize>,
    /// Stripe removal (`vo-all`): small-stripe window size [default: 21].
    #[arg(long)]
    vo_sm_size: Option<usize>,
    /// Stripe removal (`vo-sort`): median window size (`0` = tomopy auto) [default: 0].
    #[arg(long)]
    vo_sort_size: Option<usize>,
    /// Stripe removal (`vo-sort`): median-window dimensionality (1 or 2) [default: 1].
    #[arg(long)]
    vo_sort_dim: Option<u8>,
    /// Stripe removal (`vo-filter`): low-/high-pass Gaussian sigma [default: 3.0].
    #[arg(long)]
    vo_filter_sigma: Option<f32>,
    /// Stripe removal (`vo-filter`): inner-sort median window size (`0` = tomopy auto) [default: 0].
    #[arg(long)]
    vo_filter_size: Option<usize>,
    /// Stripe removal (`vo-filter`): median-window dimensionality (1 or 2) [default: 1].
    #[arg(long)]
    vo_filter_dim: Option<u8>,
    /// Stripe removal (`vo-large`): detection signal-to-noise ratio [default: 3.0].
    #[arg(long)]
    vo_large_snr: Option<f32>,
    /// Stripe removal (`vo-large`): median window size [default: 51].
    #[arg(long)]
    vo_large_size: Option<usize>,
    /// Stripe removal (`vo-large`): dropped extreme-pixel fraction [default: 0.1].
    #[arg(long)]
    vo_large_drop_ratio: Option<f32>,
    /// Stripe removal (`vo-large`): normalize columns by the intensity factor [default: true].
    #[arg(long)]
    vo_large_norm: Option<bool>,
    /// Stripe removal (`vo-dead`): detection signal-to-noise ratio [default: 3.0].
    #[arg(long)]
    vo_dead_snr: Option<f32>,
    /// Stripe removal (`vo-dead`): median window size [default: 51].
    #[arg(long)]
    vo_dead_size: Option<usize>,
    /// Stripe removal (`vo-dead`): run the residual large-stripe pass [default: true].
    #[arg(long)]
    vo_dead_norm: Option<bool>,
    /// Stripe removal (`vo-fit`): Savitzky–Golay fit order [default: 3].
    #[arg(long)]
    vo_fit_order: Option<usize>,
    /// Stripe removal (`vo-fit`): Gaussian sigma along detector columns [default: 5].
    #[arg(long)]
    vo_fit_sigma_x: Option<f32>,
    /// Stripe removal (`vo-fit`): Gaussian sigma along projections [default: 20].
    #[arg(long)]
    vo_fit_sigma_y: Option<f32>,
    /// Phase retrieval: detector pixel size (cm) [default: 1e-4].
    #[arg(long)]
    pixel_size: Option<f32>,
    /// Phase retrieval: sample-to-detector propagation distance (cm) [default: 50].
    #[arg(long)]
    propagation_distance: Option<f32>,
    /// Phase retrieval: X-ray energy (keV) [default: 30].
    #[arg(long)]
    energy: Option<f32>,
    /// Phase retrieval (paganin): regularization parameter `alpha` [default: 1e-3].
    #[arg(long)]
    alpha: Option<f32>,
    /// Phase retrieval (Gpaganin/farago): material `delta/beta` ratio [default: 1000].
    #[arg(long)]
    db: Option<f32>,
    /// Phase retrieval (Gpaganin): characteristic transverse length `W` (cm) [default: 2e-4].
    #[arg(long)]
    w: Option<f32>,
    /// Emit one flushed JSON line per completed output chunk on stdout:
    /// `{"start":s,"end":e,"total":nz,"secs":t}` — global slice range, total
    /// output slices, and wall-clock seconds since the run started. Machine
    /// progress for wrappers (the GUI tails these from its subprocess runs);
    /// progress lines are exactly the stdout lines starting with `{`, other
    /// human-readable output still appears. Runtime-only: not a config key.
    #[arg(long)]
    progress_json: bool,
}

/// One stage of a warm-start chain: an algorithm plus its resolved iteration
/// budget. `num_iter` is honored only by iterative algorithms (analytic stages
/// ignore it); it comes from a `name:iters` suffix in `--algorithm`, else the
/// global `--num_iter`/config value.
#[derive(Clone, Copy, Debug)]
struct ChainStage {
    algo: Algorithm,
    num_iter: usize,
}

/// Fully-resolved reconstruction settings (config merged with CLI flags), plus
/// the string forms needed to forward the choice to multi-GPU shard subprocesses.
struct ReconPlan {
    algorithm: String,
    /// Parsed algorithm chain (length 1 = single algorithm; >1 = warm-start chain).
    chain: Vec<ChainStage>,
    /// First (and, for a non-chain, only) algorithm — drives path dispatch.
    algo: Algorithm,
    center: Option<f32>,
    /// Output base path override (`--output`/config); `None` ⇒ derive
    /// `<input-without-extension>_rec` from the input file.
    out: Option<String>,
    save_format: tomoxide::io::SaveFormat,
    save_format_str: String,
    filter_str: String,
    /// The config's params with the flags laid over it, `num_iter` the first
    /// stage's.
    params: ReconParams,
    prep: PrepOptions,
    /// Ring removal on the reconstructed slices; `None`: off.
    ring: Option<RingParams>,
    stripe_str: String,
    phase_str: String,
    distortion: Option<tomoxide::params::DistortionModel>,
    /// How the input is laid out; `None`: a DXchange file.
    format: Option<Format>,
}

impl ReconPlan {
    /// The dataset reader, lens distortion corrected if the plan has a model.
    fn open(&self, file: &Path) -> tomoxide::Result<Box<dyn tomoxide::io::DatasetReader>> {
        tomoxide::prep::distortion::open(
            &file.to_string_lossy(),
            self.format.as_ref(),
            self.distortion.as_ref(),
        )
    }
}

/// Parse a comma-separated `f64` list.
fn parse_f64_list(s: &str) -> anyhow::Result<Vec<f64>> {
    s.split(',')
        .map(|v| v.trim().parse::<f64>().with_context(|| format!("`{v}`")))
        .collect()
}

/// Parse a comma-separated `f32` list (empty string ⇒ empty vector).
fn parse_f32_list(s: &str) -> anyhow::Result<Vec<f32>> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<f32>()
                .map_err(|e| anyhow!("bad value '{t}': {e}"))
        })
        .collect()
}

/// Parse one `--algorithm` chain segment: `name` or `name:iters`. The optional
/// `:iters` suffix sets that stage's iteration budget (iterative algorithms
/// only); without it the stage uses `default_iter` (the global `--num_iter` /
/// config value). Analytic algorithms reject a `:iters` suffix.
fn parse_chain_stage(seg: &str, default_iter: usize) -> anyhow::Result<ChainStage> {
    let (name, iters) = match seg.split_once(':') {
        Some((n, i)) => {
            let it = i
                .trim()
                .parse::<usize>()
                .map_err(|e| anyhow!("bad iteration count '{}' in stage '{seg}': {e}", i.trim()))?;
            if it == 0 {
                return Err(anyhow!("stage '{seg}': iteration count must be >= 1"));
            }
            (n.trim(), Some(it))
        }
        None => (seg, None),
    };
    let algo: Algorithm = name.parse().map_err(|e| anyhow!("{e}"))?;
    if let Some(it) = iters {
        if algo.is_analytic() {
            return Err(anyhow!(
                "analytic algorithm '{name}' takes no iteration count; drop the \
                 ':{it}' (per-stage iters apply only to iterative methods)"
            ));
        }
    }
    Ok(ChainStage {
        algo,
        num_iter: iters.unwrap_or(default_iter),
    })
}

/// Overwrite `slot` with an explicitly given flag.
fn set<T>(slot: &mut T, flag: Option<T>) {
    if let Some(v) = flag {
        *slot = v;
    }
}

/// Resolve the effective reconstruction settings: load the optional config, then
/// override each field with any explicitly-given CLI flag. Returns the plan plus
/// the loaded config (the caller reads `config.backend` for backend fallback).
fn resolve(c: &CommonRecon) -> anyhow::Result<(ReconPlan, Config)> {
    let mut cfg = match &c.config {
        Some(p) => Config::load(p).with_context(|| format!("loading {}", p.display()))?,
        None => Config::default(),
    };
    let algorithm = c.algorithm.clone().unwrap_or_else(|| cfg.algorithm.clone());
    // Global iteration default: any `name:iters` stage suffix overrides it.
    let global_num_iter = c.num_iter.unwrap_or(cfg.num_iter);
    // A comma-separated `--algorithm` is a warm-start chain; a single name is a
    // one-element chain. Each stage may carry a `:iters` suffix (iterative only)
    // for its own iteration budget. Parse every stage up front so a typo fails
    // before I/O.
    let chain: Vec<ChainStage> = algorithm
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| parse_chain_stage(s, global_num_iter))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let algo = chain
        .first()
        .ok_or_else(|| anyhow!("no algorithm given (empty --algorithm)"))?
        .algo;
    let center = c.center.or(cfg.rotation_axis);
    let out = c
        .output
        .as_ref()
        .map(|p| p.display().to_string())
        .or_else(|| cfg.output.clone().filter(|s| !s.is_empty()));
    let save_format_str = c
        .save_format
        .clone()
        .unwrap_or_else(|| cfg.save_format.clone());
    let save_format: tomoxide::io::SaveFormat =
        save_format_str.parse().map_err(|e| anyhow!("{e}"))?;
    // Each flag overrides its config value, then the config builds the
    // params and the stripe/phase methods, so the CLI and a recipe file
    // parse one way.
    set(&mut cfg.dtype, c.dtype.clone());
    set(&mut cfg.filter_name, c.filter.clone());
    set(
        &mut cfg.reg_par,
        c.reg_par.as_deref().map(parse_f32_list).transpose()?,
    );
    set(&mut cfg.ext_pad, c.ext_pad);
    set(&mut cfg.remove_stripe_method, c.remove_stripe.clone());
    set(&mut cfg.retrieve_phase_method, c.retrieve_phase.clone());
    set(&mut cfg.remove_ring, c.remove_ring);
    set(&mut cfg.ring_theta_min, c.ring_theta_min);
    set(&mut cfg.ring_rwidth, c.ring_rwidth);
    cfg.ring_thresh = c.ring_thresh.or(cfg.ring_thresh);
    cfg.ring_thresh_min = c.ring_thresh_min.or(cfg.ring_thresh_min);
    cfg.ring_thresh_max = c.ring_thresh_max.or(cfg.ring_thresh_max);
    c.distortion.apply(&mut cfg)?;
    c.format.apply(&mut cfg);
    set(&mut cfg.fw_sigma, c.fw_sigma);
    set(&mut cfg.fw_level, c.fw_level);
    set(&mut cfg.ti_nblock, c.ti_nblock);
    set(&mut cfg.ti_beta, c.ti_beta);
    set(&mut cfg.sf_size, c.sf_size);
    set(&mut cfg.vo_snr, c.vo_snr);
    set(&mut cfg.vo_la_size, c.vo_la_size);
    set(&mut cfg.vo_sm_size, c.vo_sm_size);
    set(&mut cfg.vo_sort_size, c.vo_sort_size);
    set(&mut cfg.vo_sort_dim, c.vo_sort_dim);
    set(&mut cfg.vo_filter_sigma, c.vo_filter_sigma);
    set(&mut cfg.vo_filter_size, c.vo_filter_size);
    set(&mut cfg.vo_filter_dim, c.vo_filter_dim);
    set(&mut cfg.vo_large_snr, c.vo_large_snr);
    set(&mut cfg.vo_large_size, c.vo_large_size);
    set(&mut cfg.vo_large_drop_ratio, c.vo_large_drop_ratio);
    set(&mut cfg.vo_large_norm, c.vo_large_norm);
    set(&mut cfg.vo_dead_snr, c.vo_dead_snr);
    set(&mut cfg.vo_dead_size, c.vo_dead_size);
    set(&mut cfg.vo_dead_norm, c.vo_dead_norm);
    set(&mut cfg.vo_fit_order, c.vo_fit_order);
    set(&mut cfg.vo_fit_sigma_x, c.vo_fit_sigma_x);
    set(&mut cfg.vo_fit_sigma_y, c.vo_fit_sigma_y);
    // f32 flag -> f64 config -> f32 method is exact.
    set(&mut cfg.pixel_size, c.pixel_size.map(f64::from));
    set(
        &mut cfg.propagation_distance,
        c.propagation_distance.map(f64::from),
    );
    set(&mut cfg.energy, c.energy.map(f64::from));
    set(&mut cfg.alpha, c.alpha.map(f64::from));
    set(&mut cfg.db, c.db.map(f64::from));
    set(&mut cfg.w, c.w.map(f64::from));
    let stripe_str = cfg.remove_stripe_method.clone();
    let phase_str = cfg.retrieve_phase_method.clone();
    let filter_str = cfg.filter_name.clone();
    // The primary stage's iters drive the single-algorithm paths
    // (streaming/whole-volume/shard); the chain path reads each stage's.
    let params = ReconParams {
        num_iter: chain[0].num_iter,
        ..cfg.recon_params()?
    };
    let prep = cfg.prep()?;
    Ok((
        ReconPlan {
            algorithm,
            chain,
            algo,
            center,
            out,
            save_format,
            save_format_str,
            filter_str,
            params,
            prep,
            ring: cfg.ring()?,
            stripe_str,
            phase_str,
            distortion: cfg.distortion()?,
            format: cfg.format()?,
        },
        cfg,
    ))
}

/// Default z-rows per streaming pipeline chunk. Small enough that the
/// read‖compute‖write conveyor overlaps well across a typical `nz` (≈128), large
/// enough that per-chunk launch/setup overhead stays amortized. Mirrors
/// tomocupy's `--nsino-per-chunk` default magnitude.
const DEFAULT_PIPELINE_CHUNK: usize = 8;

/// Minimum detector width (`nx` before any distortion edge crop) at which `recon` fans the CUDA TIFF job into
/// one z-shard process per GPU. Below this the per-process CUDA-init + startup
/// overhead of the extra shards outweighs the parallelism, so multi-GPU runs stay
/// on the single-GPU streaming pipeline. Empirical crossover on RTX 5000 Ada
/// (nz≈128): at nx≥2048 the 4-GPU wall drops below single-GPU for all analytic
/// methods; at nx≤1024 sharding regressed by ~0.5 s.
const MULTI_GPU_MIN_NX: usize = 2048;

/// Whether `recon` should reconstruct through the overlapped streaming pipeline
/// instead of the whole-volume path.
///
/// The pipeline overlaps disk read, GPU compute, and disk write and runs
/// normalize/minus-log/transpose **on the device** (one PCIe round-trip), so for
/// the per-slice-independent GPU analytic methods it is a strict win over the
/// serial whole-volume path (which transposes the full projection array on the
/// host before upload). It pays off only when the per-chunk GPU work dominates
/// the per-chunk host setup:
///
/// - **Fbp / Linerec**: device-resident streaming reconstructor (GPU
///   normalize/transpose + reused cuFFT/back-projection handles) — large win.
/// - **Fourierrec**: device-resident streaming reconstructor (GPU pack-pairs →
///   `cfunc_fourierrec` → unpack, cuFFT plans reused across chunks) — large win.
/// - **Lprec**: device-resident streaming reconstructor (GPU spline prefilter +
///   gather/FFT/scatter, log-polar grids uploaded once and reused) — the
///   whole-volume path otherwise pays a full-volume host transpose.
///
/// `Gridrec` does a host gather/deapodize per reconstruct call, so chunking
/// multiplies that host round-trip and makes the pipeline *slower* than
/// whole-volume — it stays on the whole-volume path. The CPU backend has no
/// device-resident streaming path, so it also stays whole-volume.
///
/// wgpu streams fbp/linerec/fourierrec (its `AnalyticReconstruct::streaming`
/// reconstructor normalizes each chunk on the CPU + fuses the device recon,
/// killing the whole-volume path's GPU minus-log round-trip and full-volume host
/// transpose, and bounding the working set so large-`n` fourierrec no longer
/// overflows the wgpu max-buffer limit). wgpu lprec has no `AnalyticReconstruct`
/// path, so it stays whole-volume.
fn pipelines_well(engine: &Engine, algo: Algorithm) -> bool {
    match engine.name() {
        "cuda" => matches!(
            algo,
            Algorithm::Fbp | Algorithm::Linerec | Algorithm::Fourierrec | Algorithm::Lprec
        ),
        "wgpu" => matches!(
            algo,
            Algorithm::Fbp | Algorithm::Linerec | Algorithm::Fourierrec | Algorithm::Lprec
        ),
        _ => false,
    }
}

fn parse_backend(s: &str) -> anyhow::Result<BackendKind> {
    Ok(match s {
        "auto" => BackendKind::Auto,
        "cpu" => BackendKind::Cpu,
        "cuda" => BackendKind::Cuda,
        "wgpu" => BackendKind::Wgpu,
        other => return Err(anyhow!("unknown backend '{other}' (auto|cpu|cuda|wgpu)")),
    })
}

/// `recon::center::judge_sweep`, with every way a sweep can fail to have an
/// answer made the caller's problem rather than a footer. A footer is how one bad
/// axis poisons the next.
fn pick(axis: &str, cands: &[f32], focus: &[f64], widen: &str) -> anyhow::Result<f32> {
    use tomoxide::recon::center::SweepVerdict;
    // `judge_sweep` returning `Some` is what says `cands` is non-empty.
    let verdict = tomoxide::recon::center::judge_sweep(cands, focus)
        .ok_or_else(|| anyhow!("the {axis} sweep has no candidates to pick from"))?;
    let (lo, hi) = (cands[0], cands[cands.len() - 1]);
    match verdict {
        SweepVerdict::Resolved { value, .. } => Ok(value),
        SweepVerdict::Railed { value, .. } => anyhow::bail!(
            "the {axis} sweep peaked at {value:.2} without ever coming back down inside its own \
             search range [{lo:.2}, {hi:.2}].\nThe true peak is at an edge or past it and there \
             is no way to tell which from in here — that is the range running out, not an \
             optimum: widen it with {widen}, or recentre the range on a better starting guess.",
        ),
        SweepVerdict::Ambiguous { value, rivals, .. } => anyhow::bail!(
            "the {axis} sweep does not resolve an answer over [{lo:.2}, {hi:.2}]: it peaked at \
             {value:.2}, but {} competes at {:.2}, only {:.2} % behind.\nThe metric does not \
             separate them, and neither is at an edge, so the winner is not the answer — this \
             sweep refines a prior, it does not find one. Narrow {widen} around an axis you \
             established independently (read it off the rings first: \
             docs/LAMINOGRAPHY_ALIGNMENT.md §1), and confirm by eye (§3).",
            if rivals.len() == 1 {
                "another lobe".to_string()
            } else {
                format!("{} other lobes, the strongest", rivals.len())
            },
            rivals[0].value,
            rivals[0].deficit * 100.0,
        ),
        SweepVerdict::Flat { .. } => anyhow::bail!(
            "the {axis} sweep scored every one of its {} candidates identically over \
             [{lo:.2}, {hi:.2}].\nThe metric did not respond at all, so no range will help: the \
             reconstruction is uniform, or the focus is being measured on empty field.",
            cands.len(),
        ),
    }
}

/// `LO:HI` → an inclusive slice band, for `--focus_z`.
fn parse_zband(s: &str) -> Result<(usize, usize), String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("expected LO:HI (e.g. 820:940), got `{s}`"))?;
    let lo: usize = a.trim().parse().map_err(|e| format!("LO `{a}`: {e}"))?;
    let hi: usize = b.trim().parse().map_err(|e| format!("HI `{b}`: {e}"))?;
    if lo > hi {
        return Err(format!("LO {lo} is above HI {hi}"));
    }
    Ok((lo, hi))
}

#[allow(clippy::too_many_arguments)]
fn run_align(
    file: &std::path::Path,
    backend_kind: BackendKind,
    verbose: bool,
    slice: Option<usize>,
    ring_step: usize,
    rings_only: bool,
    center_width: f32,
    center_step: f32,
    lamino_angle: Option<f32>,
    tilt_width: Option<f32>,
    tilt_step: f32,
    focus_z: Option<(usize, usize)>,
    force: bool,
    distortion: Option<&tomoxide::params::DistortionModel>,
    format: Option<&Format>,
) -> anyhow::Result<()> {
    use tomoxide::align::{grid, PreppedStack};
    use tomoxide::recon::center::SampleBand;

    // The tilt scan reconstructs at `--lamino_angle ± --tilt_width`, so without a
    // tilt there is nothing to search around — and a parallel-beam scan has no
    // tilt to find. Say that before spending a read on the file.
    if tilt_width.is_some() && lamino_angle.is_none() {
        anyhow::bail!(
            "--tilt_width searches around --lamino_angle, which was not given.\n\
             Pass the tilt you believe the scan was taken at; parallel-beam scans have\n\
             no tilt to search."
        );
    }
    // The band also anchors the centre sweep (its midpoint is the default
    // `--slice`), so unlike before it is meaningful without a tilt scan.

    let engine = Engine::new(backend_kind)?;
    let mut reader = tomoxide::prep::distortion::open(&file.to_string_lossy(), format, distortion)?;
    let st = PreppedStack::from_reader(engine.backend(), file, reader.as_mut())?;
    drop(reader);

    // --- step 1: the rings. One pass, and the acquisition check. ---
    let ring = st.rings(engine.backend(), ring_step)?;
    println!("rings (mean projection, every {ring_step}th frame):");
    println!("  centre      = {:.2}", ring.center);
    println!(
        "  prominence  = {:.2}   (trustworthy ≥ 8.0)",
        ring.prominence
    );
    if !ring.trustworthy {
        println!(
            "  VERDICT     = NOT trustworthy — the mean projection does not show a\n\
             \x20               bullseye, so the rings never closed. That is the signature\n\
             \x20               of a scan mis-aligned at acquisition, which no reconstruction\n\
             \x20               geometry repairs. Look at the mean projection before\n\
             \x20               spending a sweep on it (docs/LAMINOGRAPHY_ALIGNMENT.md §1)."
        );
        if !force {
            println!("  stopping; pass --force to refine anyway.");
            return Ok(());
        }
        println!("  --force given: refining anyway, treat the result with suspicion.");
    } else {
        println!("  VERDICT     = trustworthy (closed concentric rings)");
    }
    if rings_only {
        return Ok(());
    }

    // --- step 2: refine against reconstructions of a slice or the band. ---
    // The ring estimate above runs on any backend. The probes do not: a whole
    // sweep being one kernel launch is what makes this subcommand cheap, and
    // that kernel exists only in CUDA. Say so rather than sweeping on something
    // the user did not ask for.
    if engine.name() != "cuda" {
        anyhow::bail!(
            "the centre/tilt probes are CUDA-only, but the backend resolved to '{}'.\n\
             The ring estimate above is backend-generic — re-run with --rings_only to\n\
             keep it, or with --backend cuda to refine.",
            engine.name()
        );
    }
    let (nproj, _nz, nx) = st.shape();
    // `sz` indexes the output volume, whose depth under a tilt exceeds the
    // detector's. Since the z-centring unification it is the same volume z in
    // every algorithm — a Fourierrec slice index names the same plane here.
    // Without --focus_z the default is the middle of the volume; read the -v
    // curve to tell a peak from a flat line (flat = the slice is empty; give
    // --focus_z or --slice).
    let sz = slice.unwrap_or_else(|| st.default_slice(lamino_angle, focus_z));
    let depth = st.depth(lamino_angle);
    let scored = match focus_z {
        Some((lo, hi)) => format!("the mean of output slices {lo}..={hi}"),
        None => format!("output slice {sz}"),
    };
    println!(
        "\nrefining on {scored} of {depth} ({} centre candidates)",
        grid(0.0, center_width, center_step).len()
    );

    let curve = |cands: &[f32], f: &[f64], unit: &str| {
        if !verbose {
            return;
        }
        let peak = f.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for (c, &v) in cands.iter().zip(f) {
            let bar = "#".repeat(((v / peak) * 40.0).round().max(0.0) as usize);
            println!("      {c:8.2}{unit} {:.4e} {bar}", v);
        }
    };

    let cands = grid(ring.center, center_width, center_step);
    let f = st
        .center_sweep(lamino_angle, sz, focus_z, &cands, None, &mut |_, _| {})?
        .focus;
    curve(&cands, &f, "");
    let center = pick("centre", &cands, &f, "--center_width")?;
    println!(
        "  centre {center:.2}   (ring estimate {:.2}, refined by {:+.2} px)",
        ring.center,
        center - ring.center
    );

    // --- step 3: the tilt, if asked for. Centre first, tilt second (§4). ---
    // No probe here, and that is not an omission. The tilt moves the in-focus
    // layer in z, so ranking tilts means scoring over every z — which
    // needs every (tilt, z) pair, i.e. exactly the full reconstruction the probe
    // exists to avoid. See `lamino_tilt_scan`.
    let tilt = match (lamino_angle, tilt_width) {
        (Some(t0), Some(w)) => {
            let tilts = grid(t0, w, tilt_step);
            println!(
                "\nscanning {} tilts around {t0:.2}° at centre {center:.2}",
                tilts.len()
            );
            match focus_z {
                Some((lo, hi)) => println!(
                    "  Each candidate is a FULL reconstruction ({nproj} projections, \
                     {nx}×{nx}×~{depth}) scored\n  by the mean focus inside the sample band \
                     {lo}..{hi} (read at {t0:.2}°, carried to each\n  tilt through the \
                     detector rows). Minutes per tilt, not seconds."
                ),
                None => println!(
                    "  Each candidate is a FULL reconstruction ({nproj} projections, \
                     {nx}×{nx}×~{depth}) scored\n  by the mean focus over every one of its \
                     slices. Minutes per tilt, not seconds.\n  Optional: --focus_z LO:HI \
                     confines the score to the sample's own slices (read\n  the range off \
                     the focus-by-slice curve below) — useful where structured noise\n  \
                     competes with the sample."
                ),
            }
            let t_start = Instant::now();
            let scores = st.tilt_scan(
                center,
                &tilts,
                focus_z.map(|z| SampleBand { z, tilt_deg: t0 }),
                None,
                // The views are `align`'s to ignore: it prints, and
                // docs/LAMINOGRAPHY_ALIGNMENT.md §3 says confirm on a montage.
                &mut |r, _views| {
                    let band = match r.band {
                        Some((lo, hi)) => format!("  band {lo}..{hi}"),
                        None => String::new(),
                    };
                    println!(
                        "    {:6.2}°  focus {:.4e}  z_peak {} of {}{band}   [{:.0} s elapsed]",
                        r.tilt_deg,
                        r.focus,
                        r.z_peak,
                        r.depth,
                        t_start.elapsed().as_secs_f32()
                    );
                    Ok(())
                },
            )?;
            let tf: Vec<f64> = scores.iter().map(|r| r.focus).collect();
            curve(&tilts, &tf, "°");
            let best = pick("tilt", &tilts, &tf, "--tilt_width")?;
            // Each tilt's score is one number off a whole reconstruction, and an
            // argmax alone cannot say whether it sits on a hump over the sample or
            // on a spike at a z-edge, where few projections contribute and the
            // streaks are the gradient. The scan kept the profile; show it.
            if let Some(w) = scores.iter().find(|r| r.tilt_deg == best) {
                let step = (w.depth / 48).max(1);
                let z: Vec<f32> = (0..w.depth).step_by(step).map(|z| z as f32).collect();
                let f: Vec<f64> = z.iter().map(|&z| w.focus_by_z[z as usize]).collect();
                println!(
                    "\n  focus by slice at {best:.2}° (every {step} of {} slices; peak at {})",
                    w.depth, w.z_peak
                );
                curve(&z, &f, "");
            }
            Some(best)
        }
        _ => lamino_angle,
    };

    println!("\nresult:");
    println!("  --center {center:.2}");
    match (tilt, tilt_width) {
        (Some(t), Some(_)) => println!("  --lamino_angle {t:.2}"),
        (Some(t), None) => {
            println!("  --lamino_angle {t:.2}   (as given — pass --tilt_width to search it)")
        }
        _ => {}
    }
    println!(
        "\nThe centre is scored on one output slice, or with --focus_z by the mean focus\n\
         over the sample's z band (each slice peaks at its own centre by what it holds);\n\
         the tilt on the slices of a whole\n\
         reconstruction, and the asymmetry is the physics rather than an optimisation that\n\
         was skipped. The centre is an in-plane shift: it leaves the in-focus layer where\n\
         it is, so a fixed slice or band ranks it and a probe sweeps every candidate in a single\n\
         launch — but only near the answer, which is why --center_width refines the rings'\n\
         axis rather than searching for one. The tilt is the opposite on both\n\
         counts — ~2 % per 1°, and it drags the in-focus layer through z (measured: z_peak\n\
         800 -> 1120 as tilt went 40° -> 58°) — so a fixed slice scores a plane whose error\n\
         swamps the signal; a full reconstruction ranks it, by the mean focus over its\n\
         slices or inside the sample's z band (--focus_z) where noise competes.\n\
         docs/LAMINOGRAPHY_ALIGNMENT.md §2 and §4. If the tilt moved far, the centre was\n\
         scored under the old one: re-run with the new --lamino_angle. Use -v for the focus\n\
         curves, and confirm on a montage before committing a full reconstruction (§3)."
    );
    Ok(())
}

/// Resolve the backend for a recon subcommand: an explicit top-level `--backend`
/// wins; when it is left at the `auto` default, the `--config` file's `backend`
/// applies (so a config can pin a device without a flag). `auto` either way
/// leaves backend auto-detection to [`Engine`].
fn resolve_backend(flag: &str, cfg: &Config) -> anyhow::Result<BackendKind> {
    let chosen = if flag == "auto" { &cfg.backend } else { flag };
    parse_backend(chosen)
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let level = if cli.verbose { "debug" } else { "info" };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(level)).init();

    let backend_kind = parse_backend(&cli.backend)?;
    // The recon subcommands may override the backend from a `--config` file when
    // the top-level `--backend` is left at its `auto` default; captured here since
    // the match moves `cli.command`.
    let backend_flag = cli.backend.clone();

    match cli.command {
        Command::Init { config } => {
            let cfg = Config::default();
            cfg.write(&config)
                .with_context(|| format!("writing {}", config.display()))?;
            println!("wrote default config to {}", config.display());
        }
        Command::Status { config } => {
            let engine = Engine::new(backend_kind)?;
            println!("tomoxide {}", env!("CARGO_PKG_VERSION"));
            println!("backend (requested {}): {}", cli.backend, engine.name());
            if let Some(path) = config {
                let cfg =
                    Config::load(&path).with_context(|| format!("loading {}", path.display()))?;
                println!("config: {cfg:#?}");
            }
        }
        Command::Align {
            file,
            slice,
            ring_step,
            rings_only,
            center_width,
            center_step,
            lamino_angle,
            tilt_width,
            tilt_step,
            focus_z,
            force,
            distortion_file,
            format,
        } => {
            let distortion = distortion_file
                .as_deref()
                .map(tomoxide::prep::distortion::load_model)
                .transpose()?;
            run_align(
                &file,
                backend_kind,
                cli.verbose,
                slice,
                ring_step,
                rings_only,
                center_width,
                center_step,
                lamino_angle,
                tilt_width,
                tilt_step,
                focus_z,
                force,
                distortion.as_ref(),
                {
                    let mut cfg = Config::default();
                    format.apply(&mut cfg);
                    cfg.format()?
                }
                .as_ref(),
            )?;
        }
        Command::Recon {
            common,
            chunk,
            start_row,
            end_row,
            lamino_angle,
            lamino_rh,
        } => {
            let (plan, cfg) = resolve(&common)?;
            let engine = Engine::new(resolve_backend(&backend_flag, &cfg)?)?;
            let file = common.file.clone();
            let lamino_angle = lamino_angle.or(cfg.lamino_angle);
            if lamino_angle.is_some() && plan.ring.is_some() {
                return Err(anyhow!(
                    "remove_ring is not supported with lamino_angle: the ring \
                     filter has only been validated on tomography slices"
                ));
            }
            let dtype = plan.params.dtype;
            let save_format = plan.save_format;
            println!(
                "recon: file={} algorithm={:?} center={:?} dtype={} filter={} stripe={} phase={} backend={}",
                file.display(),
                plan.algorithm,
                plan.center,
                dtype.as_str(),
                plan.filter_str,
                plan.stripe_str,
                plan.phase_str,
                engine.name()
            );
            log::debug!(
                "resolved prep={:?} num_iter={} reg_par={:?}",
                plan.prep,
                plan.params.num_iter,
                plan.params.reg_par
            );
            let out = plan.out.clone().unwrap_or_else(|| recon_out_path(&file));
            // Algorithm chaining (`--algorithm a,b`) warm-starts each stage from the
            // previous stage's volume, which needs the whole prior volume — so it
            // takes the whole-volume path and never the per-slice pipeline/shard.
            // Laminography is likewise whole-stack only (the tilt couples all
            // detector rows into every output voxel), and so is a prep that is
            // not `row_separable` (phase retrieval couples each projection's rows).
            if plan.chain.len() > 1 {
                let mut reader = plan.open(&file)?;
                let mut geom = geometry_from_reader(reader.as_mut(), plan.center)?;
                let (z0, z1, banded) =
                    row_band(start_row, end_row, geom.detector.height, lamino_angle)?;
                if let Some(deg) = lamino_angle {
                    geom.beam = tomoxide::Beam::laminography(deg);
                    println!("  laminography: tilt={deg}° rh={lamino_rh:?}");
                }
                let nz_total = geom.detector.height;
                geom.detector.height = z1 - z0;
                let sino =
                    tomoxide::prep_band(reader.as_mut(), z0, z1, &plan.prep, engine.backend())?;
                let vol = reconstruct_chain(&sino, &geom, &plan, lamino_rh, &engine)?;
                let mut writer = open_writer(&out, save_format, plan.ring, common.progress_json)?;
                let nz = vol.dims().0;
                if banded {
                    writer.reserve(nz_total)?;
                    writer.write_chunk(&vol, z0, z0 + nz)?;
                } else {
                    writer.reserve(nz)?;
                    writer.write_chunk(&vol, 0, nz)?;
                }
                writer.finalize()?;
            } else if pipelines_well(&engine, plan.algo)
                && lamino_angle.is_none()
                && plan.prep.row_separable()
            {
                // Resolve the streaming chunk: explicit `--chunk` wins, else the
                // tuned value cached by `tune_chunk` for this file/algorithm/GPU,
                // else the safe default.
                let mut probe = plan.open(&file)?;
                let (nproj, nz, nx, _nflat, _ndark) = probe.read_sizes()?;
                drop(probe);
                let (chunk, source) =
                    resolve_chunk(chunk, &file, &plan.algorithm, dtype, nx, nproj, nz);
                println!("  chunk: {chunk} ({source})");
                // Multi-GPU fan-out: when this is the top-level invocation (no
                // explicit row range), the backend is CUDA, the output is TIFF
                // (per-slice files, so disjoint shards never collide), and more
                // than one device is selected, reconstruct one contiguous z-shard
                // per GPU in its own process (`CUDA_VISIBLE_DEVICES`). Each child
                // reads only its slab and writes at the global slice offset, so the
                // device compute *and* the HDF5 read / TIFF write parallelize —
                // mirroring tomocupy's multi-process shard. Otherwise run a single
                // pipeline over the requested range.
                // Below the crossover, one extra CUDA context + binary startup per
                // shard process (~0.5 s each, paid in parallel but contended) costs
                // more than splitting the small per-slice work saves — sharding a
                // 1024²-or-smaller volume runs *slower* than a single GPU. The
                // dominant per-slice cost grows with nx², so gate on nx: at nx≥2048
                // the compute/I/O the shards parallelize clearly outweighs the
                // startup, and the 4-GPU wall drops well below single-GPU (and below
                // tomocupy). Smaller volumes stay on the single-GPU streaming path.
                let devices = tomoxide::cuda::selected_devices();
                let top_level = start_row.is_none() && end_row.is_none();
                // The detector's width: a few cropped edge pixels leave the
                // work the crossover was measured on.
                let detector_nx = nx + 2 * plan.distortion.as_ref().map_or(0, |m| m.crop_edges);
                let shardable = engine.name() == "cuda"
                    && matches!(save_format, tomoxide::io::SaveFormat::Tiff)
                    && top_level
                    && devices.len() > 1
                    && nz > devices.len()
                    && detector_nx >= MULTI_GPU_MIN_NX;
                if shardable {
                    run_sharded_subprocesses(
                        &file,
                        &out,
                        &plan,
                        chunk,
                        nz,
                        &devices,
                        common.progress_json,
                    )?;
                } else {
                    // Overlapped streaming path: same output as the whole-volume
                    // path (cuFFT-floor identical, Pearson 1.0), lower peak memory,
                    // and it hides disk read/write behind GPU compute.
                    run_pipelined(
                        &file,
                        &out,
                        plan.algo,
                        plan.center,
                        plan.params.clone(),
                        save_format,
                        chunk,
                        start_row,
                        end_row,
                        plan.prep,
                        plan.distortion.clone(),
                        plan.format.clone(),
                        plan.ring,
                        common.progress_json,
                        &engine,
                    )?;
                }
            } else {
                // Whole-volume path (CPU/wgpu, chunking-hostile GPU methods,
                // laminography, or phase retrieval).
                let mut reader = plan.open(&file)?;
                let mut geom = geometry_from_reader(reader.as_mut(), plan.center)?;
                let (z0, z1, banded) =
                    row_band(start_row, end_row, geom.detector.height, lamino_angle)?;
                let mut params = plan.params.clone();
                if let Some(deg) = lamino_angle {
                    geom.beam = tomoxide::Beam::laminography(deg);
                    params.lamino_rh = lamino_rh;
                    println!("  laminography: tilt={deg}° rh={lamino_rh:?}");
                }
                let nz_total = geom.detector.height;
                geom.detector.height = z1 - z0;
                if let Some(deg) = lamino_angle.filter(|_| {
                    engine.name() == "cuda" && tomoxide::cuda::lamino_streams(plan.algo)
                }) {
                    // Analytic laminography on CUDA: disk-stream the OUTPUT. Reconstruct the
                    // rh volume tile-by-tile and write each tile as it lands, so
                    // the whole [rh, n, n] volume never sits in host RAM. The tilt
                    // still forces the *input* to be read whole (lamino can't band
                    // its detector rows); banded is always false for lamino
                    // (row_band rejects it), so tiles map 1:1 to the output rows.
                    let rh = params.lamino_height(nz_total, deg);
                    let mut writer =
                        open_writer(&out, save_format, plan.ring, common.progress_json)?;
                    writer.reserve(rh)?;
                    tomoxide::reconstruct_lamino_streaming(
                        reader.read_all()?,
                        &geom,
                        plan.algo,
                        &params,
                        &plan.prep,
                        &engine,
                        &mut |rh0, tile| writer.write_chunk(tile, rh0, rh0 + tile.dims().0),
                    )?;
                    writer.finalize()?;
                } else {
                    let sino =
                        tomoxide::prep_band(reader.as_mut(), z0, z1, &plan.prep, engine.backend())?;
                    let vol =
                        tomoxide::recon::recon(&sino, &geom, plan.algo, &params, engine.backend())?;
                    let mut writer =
                        open_writer(&out, save_format, plan.ring, common.progress_json)?;
                    let nz = vol.dims().0;
                    if banded {
                        writer.reserve(nz_total)?;
                        writer.write_chunk(&vol, z0, z0 + nz)?;
                    } else {
                        writer.reserve(nz)?;
                        writer.write_chunk(&vol, 0, nz)?;
                    }
                    writer.finalize()?;
                }
            }
            println!("wrote reconstruction to {out}");
        }
        Command::ReconSteps { common, chunk } => {
            let (plan, cfg) = resolve(&common)?;
            if plan.chain.len() > 1 {
                return Err(anyhow!(
                    "algorithm chaining ({}) needs the whole prior volume to \
                     warm-start; it is supported only by `recon` (whole-volume), \
                     not the streaming `recon_steps`",
                    plan.algorithm
                ));
            }
            if cfg.lamino_angle.is_some() {
                return Err(anyhow!(
                    "lamino_angle (from config) needs the whole-volume path; it is \
                     supported only by `recon`, not the streaming `recon_steps`"
                ));
            }
            if !plan.prep.row_separable() {
                return Err(anyhow!(
                    "phase retrieval ({}) couples detector rows, so it needs the \
                     whole-volume path; it is supported only by `recon`, not the \
                     streaming `recon_steps`",
                    plan.phase_str
                ));
            }
            let engine = Engine::new(resolve_backend(&backend_flag, &cfg)?)?;
            let file = common.file.clone();
            let chunk = chunk.unwrap_or(cfg.nsino_per_chunk);
            println!(
                "recon_steps: file={} algorithm={:?} center={:?} dtype={} filter={} stripe={} phase={} chunk={} backend={}",
                file.display(),
                plan.algo,
                plan.center,
                plan.params.dtype.as_str(),
                plan.filter_str,
                plan.stripe_str,
                plan.phase_str,
                chunk,
                engine.name()
            );
            log::debug!(
                "resolved prep={:?} num_iter={} reg_par={:?}",
                plan.prep,
                plan.params.num_iter,
                plan.params.reg_par
            );
            let out = plan.out.clone().unwrap_or_else(|| recon_out_path(&file));
            run_pipelined(
                &file,
                &out,
                plan.algo,
                plan.center,
                plan.params,
                plan.save_format,
                chunk,
                None,
                None,
                plan.prep,
                plan.distortion.clone(),
                plan.format.clone(),
                plan.ring,
                common.progress_json,
                &engine,
            )?;
            println!("wrote streamed reconstruction to {out}");
        }
        Command::TuneChunk {
            file,
            algorithm,
            center,
            dtype,
            distortion,
        } => {
            let engine = Engine::new(backend_kind)?;
            let algo: Algorithm = algorithm.parse().map_err(|e| anyhow!("{e}"))?;
            let dtype: Dtype = dtype.parse().map_err(|e| anyhow!("{e}"))?;
            let mut cfg = Config::default();
            distortion.apply(&mut cfg)?;
            let distortion = cfg.distortion()?;
            if !pipelines_well(&engine, algo) {
                return Err(anyhow!(
                    "tune_chunk applies only to CUDA pipelined algorithms \
                     (fbp, linerec, fourierrec, lprec); {:?} on backend {} uses the \
                     whole-volume path, where --chunk has no effect",
                    algo,
                    engine.name()
                ));
            }
            tune_chunk(
                &file,
                &algorithm,
                algo,
                center,
                dtype,
                distortion.as_ref(),
                &engine,
            )?;
        }
    }
    Ok(())
}

/// One `--progress_json` stdout line. Hand-formatted (no serde dependency for
/// four fixed fields); `start`/`end` are the chunk's global slice range,
/// `total` the full output slice count, `secs` wall-clock since run start.
fn progress_line(start: usize, end: usize, total: usize, secs: f64) -> String {
    format!("{{\"start\":{start},\"end\":{end},\"total\":{total},\"secs\":{secs:.3}}}\n")
}

/// `--progress_json` tee: forwards every call to the wrapped writer, then
/// prints one [`progress_line`] per completed chunk (docs/GUI.md §6 #4 — the
/// GUI's progress channel for subprocess runs). The line is emitted as a
/// single locked write + flush so lines from concurrent shard processes never
/// interleave mid-line. `total` comes from `reserve`, which every driver calls
/// with the *full* output slice count even for `--start_row/--end_row` shard
/// runs, so wrappers can aggregate shards against one denominator.
struct ProgressJsonWriter {
    inner: Box<dyn tomoxide::io::VolumeWriter>,
    total: usize,
    t0: std::time::Instant,
}

impl tomoxide::io::VolumeWriter for ProgressJsonWriter {
    fn reserve(&mut self, total_nz: usize) -> tomoxide::Result<()> {
        self.total = total_nz;
        self.inner.reserve(total_nz)
    }
    fn write_chunk(
        &mut self,
        vol: &tomoxide::Volume<f32>,
        start: usize,
        end: usize,
    ) -> tomoxide::Result<()> {
        self.inner.write_chunk(vol, start, end)?;
        use std::io::Write as _;
        let line = progress_line(start, end, self.total, self.t0.elapsed().as_secs_f64());
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(line.as_bytes());
        let _ = out.flush();
        Ok(())
    }
    fn finalize(&mut self) -> tomoxide::Result<()> {
        self.inner.finalize()
    }
}

/// The output writer of a reconstruction: the file writer, behind the ring
/// filter when the plan asks for one, behind the progress tee when enabled.
fn open_writer(
    out: &str,
    format: tomoxide::io::SaveFormat,
    ring: Option<RingParams>,
    progress_json: bool,
) -> tomoxide::Result<Box<dyn tomoxide::io::VolumeWriter>> {
    let mut writer = tomoxide::io::create_writer(out, format)?;
    if let Some(params) = ring {
        writer = Box::new(RingWriter::new(writer, params));
    }
    Ok(maybe_progress(writer, progress_json))
}

/// Wrap `writer` in the [`ProgressJsonWriter`] tee when `--progress_json` is
/// set; pass it through untouched otherwise.
fn maybe_progress(
    writer: Box<dyn tomoxide::io::VolumeWriter>,
    enabled: bool,
) -> Box<dyn tomoxide::io::VolumeWriter> {
    if enabled {
        Box::new(ProgressJsonWriter {
            inner: writer,
            total: 0,
            t0: std::time::Instant::now(),
        })
    } else {
        writer
    }
}

/// Run the overlapped read‖compute‖write streaming pipeline for one file.
///
/// Probes geometry (metadata only) on the calling thread, then hands
/// reader/writer **factories** to
/// [`ReconSteps::run_streaming_pipelined_range`](tomoxide::ReconSteps::run_streaming_pipelined_range) — the
/// `rust-hdf5` handles are `!Send`, so each I/O object is built on the thread
/// that owns it. Shared by `recon` (auto-pipelined GPU path) and `recon_steps`.
#[allow(clippy::too_many_arguments)]
fn run_pipelined(
    file: &Path,
    out: &str,
    algo: Algorithm,
    center: Option<f32>,
    params: ReconParams,
    save_format: tomoxide::io::SaveFormat,
    chunk: usize,
    start_row: Option<usize>,
    end_row: Option<usize>,
    prep: PrepOptions,
    distortion: Option<tomoxide::params::DistortionModel>,
    format: Option<Format>,
    ring: Option<RingParams>,
    progress_json: bool,
    engine: &Engine,
) -> anyhow::Result<()> {
    let path = file.to_string_lossy().into_owned();
    // Probe geometry from a short-lived reader open (metadata only); the pipeline
    // builds its own reader on the reader thread.
    let mut probe = tomoxide::prep::distortion::open(&path, format.as_ref(), distortion.as_ref())?;
    let geom = geometry_from_reader(probe.as_mut(), center)?;
    drop(probe);
    let read_path = path;
    let write_path = out.to_string();
    // Reconstruct only `[start_row, end_row)` (a z-shard); both omitted ⇒ the
    // whole volume (`usize::MAX` is clamped to nz by the reader).
    let z_start = start_row.unwrap_or(0);
    let z_end = end_row.unwrap_or(usize::MAX);
    tomoxide::ReconSteps::new(chunk).run_streaming_pipelined_range(
        z_start,
        z_end,
        move || tomoxide::prep::distortion::open(&read_path, format.as_ref(), distortion.as_ref()),
        move || open_writer(&write_path, save_format, ring, progress_json),
        &geom,
        algo,
        &params,
        &prep,
        engine,
    )?;
    Ok(())
}

/// Fan a CUDA TIFF reconstruction across the selected GPUs by spawning one child
/// `recon` process per device, each pinned to its GPU via `CUDA_VISIBLE_DEVICES`
/// and restricted to a contiguous z-shard with `--start-row`/`--end-row`. The
/// children write per-slice TIFFs at their global slice offset into the shared
/// output directory, so the result is identical to a single-process run — but the
/// HDF5 read, GPU compute, and TIFF write all parallelize across processes
/// (mirroring tomocupy's multi-process shard). Spawned children see exactly one
/// GPU, so they take the single-pipeline branch and do not recurse.
///
/// Each child re-executes this same binary. The parent passes the already-resolved
/// `chunk` (so children skip cache lookups and all use the same value) and the
/// full resolved [`ReconPlan`] as explicit flags (so children need no `--config`
/// and reproduce the parent's filter/stripe/phase/iteration settings exactly).
/// The call fails if any child fails.
///
/// With `--progress_json` the flag is forwarded and the children inherit the
/// parent's stdout, so their per-chunk JSON lines (global slice ranges against
/// the full-volume total) stream through to whoever tails the parent.
#[allow(clippy::too_many_arguments)]
fn run_sharded_subprocesses(
    file: &Path,
    out: &str,
    plan: &ReconPlan,
    chunk: usize,
    nz: usize,
    devices: &[i32],
    progress_json: bool,
) -> anyhow::Result<()> {
    let exe = std::env::current_exe().context("locating current executable")?;
    let n = devices.len();
    // Contiguous shards differing by at most one row, covering [0, nz).
    let base = nz / n;
    let rem = nz % n;
    println!("  multi-GPU: {n} shards across devices {devices:?}");
    let mut children = Vec::with_capacity(n);
    let mut z0 = 0usize;
    for (i, &dev) in devices.iter().enumerate() {
        let rows = base + if i < rem { 1 } else { 0 };
        let z1 = z0 + rows;
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("--backend")
            .arg("cuda")
            .arg("recon")
            .arg(file)
            .arg("--algorithm")
            .arg(&plan.algorithm)
            .arg("--dtype")
            .arg(plan.params.dtype.as_str())
            .arg("--save_format")
            .arg(&plan.save_format_str)
            .arg("--filter")
            .arg(&plan.filter_str)
            .arg("--remove_stripe")
            .arg(&plan.stripe_str)
            .arg("--retrieve_phase")
            .arg(&plan.phase_str)
            .arg("--num_iter")
            .arg(plan.params.num_iter.to_string())
            .arg("--chunk")
            .arg(chunk.to_string())
            .arg("--start_row")
            .arg(z0.to_string())
            .arg("--end_row")
            .arg(z1.to_string())
            // The parent's resolved output path, so a `--output`/config override
            // reaches every shard (children never see the parent's `--config`).
            .arg("--output")
            .arg(out);
        if plan.params.ext_pad {
            cmd.arg("--ext_pad").arg("true");
        }
        if !plan.params.reg_par.is_empty() {
            let csv = plan
                .params
                .reg_par
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",");
            cmd.arg("--reg_par").arg(csv);
        }
        if let Some(ring) = plan.ring {
            cmd.arg("--remove_ring")
                .arg("true")
                .arg("--ring_theta_min")
                .arg(ring.theta_min.to_string())
                .arg("--ring_rwidth")
                .arg(ring.rwidth.to_string())
                .arg("--ring_thresh")
                .arg(ring.thresh.to_string())
                .arg("--ring_thresh_min")
                .arg(ring.thresh_min.to_string())
                .arg("--ring_thresh_max")
                .arg(ring.thresh_max.to_string());
        }
        // Forward only the selected stripe method's parameters (the others would be
        // ignored) so each shard reproduces the parent's stripe removal exactly.
        match plan.prep.stripe {
            StripeMethod::None => {}
            StripeMethod::Fw { sigma, level } => {
                cmd.arg("--fw_sigma").arg(sigma.to_string());
                if let Some(l) = level {
                    cmd.arg("--fw_level").arg(l.to_string());
                }
            }
            StripeMethod::Ti { nblock, beta } => {
                cmd.arg("--ti_nblock")
                    .arg(nblock.to_string())
                    .arg("--ti_beta")
                    .arg(beta.to_string());
            }
            StripeMethod::Sf { size } => {
                cmd.arg("--sf_size").arg(size.to_string());
            }
            StripeMethod::VoAll {
                snr,
                la_size,
                sm_size,
            } => {
                cmd.arg("--vo_snr")
                    .arg(snr.to_string())
                    .arg("--vo_la_size")
                    .arg(la_size.to_string())
                    .arg("--vo_sm_size")
                    .arg(sm_size.to_string());
            }
            StripeMethod::VoSort { size, dim } => {
                // `0` round-trips as auto (`None`), the `fw_level` convention.
                cmd.arg("--vo_sort_size")
                    .arg(size.unwrap_or(0).to_string())
                    .arg("--vo_sort_dim")
                    .arg(dim.to_string());
            }
            StripeMethod::VoFilter { sigma, size, dim } => {
                cmd.arg("--vo_filter_sigma")
                    .arg(sigma.to_string())
                    .arg("--vo_filter_size")
                    .arg(size.unwrap_or(0).to_string())
                    .arg("--vo_filter_dim")
                    .arg(dim.to_string());
            }
            StripeMethod::VoLarge {
                snr,
                size,
                drop_ratio,
                norm,
            } => {
                cmd.arg("--vo_large_snr")
                    .arg(snr.to_string())
                    .arg("--vo_large_size")
                    .arg(size.to_string())
                    .arg("--vo_large_drop_ratio")
                    .arg(drop_ratio.to_string())
                    .arg("--vo_large_norm")
                    .arg(norm.to_string());
            }
            StripeMethod::VoDead { snr, size, norm } => {
                cmd.arg("--vo_dead_snr")
                    .arg(snr.to_string())
                    .arg("--vo_dead_size")
                    .arg(size.to_string())
                    .arg("--vo_dead_norm")
                    .arg(norm.to_string());
            }
            StripeMethod::VoFit { order, sigma } => {
                cmd.arg("--vo_fit_order")
                    .arg(order.to_string())
                    .arg("--vo_fit_sigma_x")
                    .arg(sigma.0.to_string())
                    .arg("--vo_fit_sigma_y")
                    .arg(sigma.1.to_string());
            }
        }
        if let Some(model) = &plan.distortion {
            DistortionArgs::pass(&mut cmd, model);
        }
        if let Some(format) = &plan.format {
            FormatArgs::pass(&mut cmd, format);
        }
        // Likewise only the selected phase method's physics.
        let physics = |cmd: &mut std::process::Command, px: f32, dist: f32, energy: f32| {
            cmd.arg("--pixel_size")
                .arg(px.to_string())
                .arg("--propagation_distance")
                .arg(dist.to_string())
                .arg("--energy")
                .arg(energy.to_string());
        };
        match plan.prep.phase {
            PhaseMethod::None => {}
            PhaseMethod::Paganin {
                pixel_size,
                dist,
                energy,
                alpha,
            } => {
                physics(&mut cmd, pixel_size, dist, energy);
                cmd.arg("--alpha").arg(alpha.to_string());
            }
            PhaseMethod::GPaganin {
                pixel_size,
                dist,
                energy,
                db,
                w,
            } => {
                physics(&mut cmd, pixel_size, dist, energy);
                cmd.arg("--db")
                    .arg(db.to_string())
                    .arg("--w")
                    .arg(w.to_string());
            }
            PhaseMethod::Farago {
                pixel_size,
                dist,
                energy,
                db,
            } => {
                physics(&mut cmd, pixel_size, dist, energy);
                cmd.arg("--db").arg(db.to_string());
            }
        }
        if let Some(c) = plan.center {
            cmd.arg("--center").arg(c.to_string());
        }
        if progress_json {
            cmd.arg("--progress_json");
        }
        // Pin the child to one physical GPU; clear any inherited multi-device
        // selection so the child's `selected_devices()` is exactly `[0]`.
        // With `--progress_json` the child inherits stdout so its JSON lines
        // reach the parent's consumer; otherwise child stdout is discarded.
        cmd.env("CUDA_VISIBLE_DEVICES", dev.to_string())
            .env("TOMOXIDE_CUDA_DEVICES", "0")
            .stdout(if progress_json {
                std::process::Stdio::inherit()
            } else {
                std::process::Stdio::null()
            })
            .stderr(std::process::Stdio::piped());
        let child = cmd
            .spawn()
            .with_context(|| format!("spawning shard {i} on device {dev}"))?;
        children.push((i, dev, z0, z1, child));
        z0 = z1;
    }
    // Wait for all shards; collect every failure rather than bailing on the first.
    let mut failures = Vec::new();
    for (i, dev, s, e, child) in children {
        let output = child
            .wait_with_output()
            .with_context(|| format!("waiting for shard {i} on device {dev}"))?;
        if !output.status.success() {
            let reason = subprocess_failure_reason(&output);
            failures.push(format!(
                "shard {i} (device {dev}, rows [{s}, {e})): {reason}"
            ));
        }
    }
    if !failures.is_empty() {
        return Err(anyhow!(
            "multi-GPU recon failed:\n  {}",
            failures.join("\n  ")
        ));
    }
    Ok(())
}

/// Resolve the streaming chunk size for `recon`'s auto-pipelined path.
///
/// Priority: an explicit `--chunk` always wins; otherwise the value cached by
/// `tune_chunk` for this `(file, algorithm, dtype, gpu)` is used **if** its
/// stored geometry still matches the dataset; otherwise the safe default. The
/// returned `&str` names the source for the log line.
fn resolve_chunk(
    explicit: Option<usize>,
    file: &Path,
    algorithm: &str,
    dtype: Dtype,
    nx: usize,
    nproj: usize,
    nz: usize,
) -> (usize, &'static str) {
    if let Some(c) = explicit {
        return (c.max(1), "--chunk");
    }
    let gpu = tomoxide::cuda::device_name().unwrap_or_else(|| "unknown".into());
    let key = chunk_cache::key(file, algorithm, dtype.as_str(), &gpu);
    if let Some(c) = chunk_cache::ChunkCache::load().get(&key, nx, nproj, nz) {
        return (c, "from cache");
    }
    (DEFAULT_PIPELINE_CHUNK, "default")
}

/// Power-of-two chunk candidates to measure, from [`DEFAULT_PIPELINE_CHUNK`] up
/// to `nz/2` so the pipeline keeps at least two chunks to overlap. A volume too
/// thin to split falls back to a single whole-volume chunk.
fn chunk_candidates(nz: usize) -> Vec<usize> {
    let mut c = Vec::new();
    let mut k = DEFAULT_PIPELINE_CHUNK;
    while k <= nz / 2 {
        c.push(k);
        k *= 2;
    }
    if c.is_empty() {
        c.push(nz.max(1));
    }
    c
}

/// Scratch directory for tuning runs, created next to the input file so a cheap
/// hard link to the dataset lands on the same filesystem. Each measured candidate
/// reconstructs the linked dataset here (never the real `<file>_rec`), and the
/// directory is removed when tuning finishes.
fn tune_scratch_dir(file: &Path) -> PathBuf {
    let parent = file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    parent.join(format!(".tomoxide_tune_{}", std::process::id()))
}

/// Measure one candidate by re-executing this binary as a fresh `recon`
/// subprocess at `chunk`, timing its wall clock. A separate process is the whole
/// point: the thread-local cuFFT plan cache is never destroyed within a process
/// (see `cuda/fft.cu`), so measuring every candidate in one process leaks plan
/// VRAM across candidates and makes the later/larger ones false-OOM. Each
/// subprocess starts on a clean device and frees all VRAM on exit. The measured
/// wall includes a fixed process + CUDA-init overhead — uniform across candidates,
/// so it does not change which chunk ranks fastest. Returns wall-clock seconds.
#[allow(clippy::too_many_arguments)]
fn measure_chunk_subprocess(
    exe: &Path,
    backend: &str,
    link: &Path,
    algorithm: &str,
    center: Option<f32>,
    dtype: Dtype,
    distortion: Option<&tomoxide::params::DistortionModel>,
    chunk: usize,
) -> anyhow::Result<f64> {
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--backend")
        .arg(backend)
        .arg("recon")
        .arg(link)
        .arg("--algorithm")
        .arg(algorithm)
        .arg("--dtype")
        .arg(dtype.as_str())
        .arg("--chunk")
        .arg(chunk.to_string());
    if let Some(c) = center {
        cmd.arg("--center").arg(c.to_string());
    }
    if let Some(model) = distortion {
        DistortionArgs::pass(&mut cmd, model);
    }
    // Tuning measures a single-GPU pipeline (the cache is keyed by one device
    // name): pin the candidate to one GPU so it does not fan into the multi-GPU
    // shard path, which would conflate per-shard chunk timing.
    cmd.env("TOMOXIDE_CUDA_DEVICES", "0")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    let t = Instant::now();
    let output = cmd
        .output()
        .with_context(|| format!("spawning {} recon", exe.display()))?;
    let secs = t.elapsed().as_secs_f64();
    if !output.status.success() {
        return Err(anyhow!("{}", subprocess_failure_reason(&output)));
    }
    Ok(secs)
}

/// One-line reason a candidate's `recon` subprocess failed, for the tune log.
///
/// A clean OOM returns a non-zero exit with an `Error:` line our extraction
/// surfaces. A *signal* kill leaves no such line: the vendored `cfunc_filter`
/// makes unchecked cuFFT calls, so when a plan's work area cannot be allocated
/// (the chunk does not fit) `cufftXtExec` dereferences a bad work area and the
/// process dies with SIGSEGV rather than a clean error. Without this, the last
/// stderr line is a stray env_logger record, which is useless as a skip reason.
fn subprocess_failure_reason(output: &std::process::Output) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = output.status.signal() {
            return format!("killed by signal {sig} (does not fit in device memory)");
        }
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    // Prefer anyhow's "Error: ..." line; else the last line that is not an
    // env_logger record (bracketed, e.g. "[2026-.. INFO module] ...").
    if let Some(e) = stderr
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("Error:"))
    {
        return e
            .trim_start()
            .trim_start_matches("Error:")
            .trim()
            .to_string();
    }
    stderr
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('['))
        .unwrap_or("recon subprocess failed")
        .to_string()
}

/// Tune and cache the best pipeline `--chunk` for one file/algorithm/GPU.
///
/// Hybrid: an analytic step builds the candidate set ([`chunk_candidates`] —
/// powers of two keeping ≥2 chunks), then an empirical step times a full
/// streaming reconstruction at each candidate and records the fastest. A
/// candidate that errors (e.g. out of device memory) is skipped, so memory-fit
/// is enforced by measurement rather than an estimated VRAM model. The result is
/// written to the chunk cache so `recon` auto-applies it.
fn tune_chunk(
    file: &Path,
    algorithm: &str,
    algo: Algorithm,
    center: Option<f32>,
    dtype: Dtype,
    distortion: Option<&tomoxide::params::DistortionModel>,
    engine: &Engine,
) -> anyhow::Result<()> {
    // The corrected sizes: what `recon` with this model matches the cache on.
    let mut probe = tomoxide::prep::distortion::open(&file.to_string_lossy(), None, distortion)?;
    let (nproj, nz, nx, _nflat, _ndark) = probe.read_sizes()?;
    drop(probe);
    let gpu = tomoxide::cuda::device_name().unwrap_or_else(|| "unknown".into());
    let candidates = chunk_candidates(nz);
    println!(
        "tune_chunk: file={} algorithm={:?} dtype={} gpu={} dims=(nx={} nproj={} nz={})",
        file.display(),
        algo,
        dtype.as_str(),
        gpu,
        nx,
        nproj,
        nz
    );
    println!("  candidates (powers of two, ≥2 chunks): {candidates:?}");

    // Each candidate runs as its own `recon` subprocess (see
    // `measure_chunk_subprocess`): the per-process cuFFT plan cache is never
    // freed, so isolating candidates is what keeps the larger ones from
    // false-OOMing on VRAM the earlier ones leaked. They reconstruct a cheap hard
    // link to the dataset inside a scratch dir, so the real `<file>_rec` is never
    // touched.
    let exe = std::env::current_exe().context("locating the tomoxide executable")?;
    let scratch = tune_scratch_dir(file);
    std::fs::create_dir_all(&scratch)
        .with_context(|| format!("creating scratch dir {}", scratch.display()))?;
    let link = scratch.join("in.h5");
    std::fs::hard_link(file, &link)
        .with_context(|| format!("hard-linking {} -> {}", file.display(), link.display()))?;
    let cand_out = recon_out_path(&link);

    let mut results: Vec<(usize, f64)> = Vec::new();
    for &c in &candidates {
        match measure_chunk_subprocess(
            &exe,
            engine.name(),
            &link,
            algorithm,
            center,
            dtype,
            distortion,
            c,
        ) {
            Ok(secs) => {
                println!("  chunk={c:>4}: {secs:.2}s (wall, incl. process+CUDA init)");
                results.push((c, secs));
            }
            Err(e) => println!("  chunk={c:>4}: skipped ({e})"),
        }
        // Drop this candidate's reconstruction before the next (TIFF writes a
        // directory); the hard link stays for the remaining candidates.
        let _ = std::fs::remove_dir_all(&cand_out);
        let _ = std::fs::remove_file(&cand_out);
    }
    // Remove the whole scratch dir (hard link + any leftover output).
    let _ = std::fs::remove_dir_all(&scratch);

    let (best_chunk, best_secs) = results
        .iter()
        .copied()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| anyhow!("all chunk candidates failed to run (see skip reasons above)"))?;

    let key = chunk_cache::key(file, algorithm, dtype.as_str(), &gpu);
    let mut cache = chunk_cache::ChunkCache::load();
    cache.insert(
        key,
        chunk_cache::Entry {
            chunk: best_chunk,
            nx,
            nproj,
            nz,
        },
    );
    cache.save()?;
    println!(
        "  best chunk = {best_chunk} ({best_secs:.2}s) → cached to {}",
        chunk_cache::CACHE_FILE
    );
    Ok(())
}

/// Build a parallel-beam geometry from the reader's sizes/angles, optionally
/// overriding the rotation center (else the detector midline).
/// Resolve an explicit `--start_row/--end_row` against the dataset's row count
/// for the whole-volume paths: clamp the end, reject an empty band, and reject
/// banding under laminography (the tilt couples every detector row into every
/// output voxel, so a row band is not a unit of work there). Returns
/// `(z0, z1, banded)`; both flags omitted ⇒ the full `[0, nz)` un-banded.
fn row_band(
    start: Option<usize>,
    end: Option<usize>,
    nz: usize,
    lamino_angle: Option<f32>,
) -> anyhow::Result<(usize, usize, bool)> {
    let banded = start.is_some() || end.is_some();
    if banded && lamino_angle.is_some() {
        return Err(anyhow!(
            "laminography reconstructs the whole stack; --start_row/--end_row are unsupported"
        ));
    }
    let z0 = start.unwrap_or(0);
    let z1 = end.unwrap_or(nz).min(nz);
    if z0 >= z1 {
        return Err(anyhow!(
            "row range [{z0}, {z1}) is empty (dataset has {nz} rows)"
        ));
    }
    Ok((z0, z1, banded))
}

fn geometry_from_reader(
    reader: &mut dyn DatasetReader,
    center: Option<f32>,
) -> anyhow::Result<Geometry> {
    let (_nproj, nz, nx, _nflat, _ndark) = reader.read_sizes()?;
    let theta = reader.read_theta()?;
    let mut geom = Geometry::parallel(Angles(theta), nx, nz, 1.0);
    if let Some(c) = center {
        geom.center = Center::Scalar(c);
    }
    Ok(geom)
}

/// Reconstruct through an algorithm chain (`--algorithm a,b,c`), warm-starting each
/// stage from the previous stage's volume via [`ReconParams::init`].
///
/// Every stage reconstructs the same sinograms, prepped once by
/// [`tomoxide::prep_band`], seeding its initial estimate with the prior stage's
/// output. The classic use is `fbp,sirt`: the analytic FBP gives a
/// fast seed the iterative SIRT then refines (fewer iterations for the same
/// quality). Each stage uses its own `num_iter` (from a `name:iters` suffix, else
/// the global `--num_iter`); `reg_par`/`filter` still apply to every stage
/// (analytic stages ignore iterations). Whole-volume only (the warm-start needs
/// the full prior volume). Returns the final stage's volume.
fn reconstruct_chain(
    sino: &tomoxide::Tomo<f32>,
    geom: &Geometry,
    plan: &ReconPlan,
    lamino_rh: Option<usize>,
    engine: &Engine,
) -> anyhow::Result<tomoxide::Volume<f32>> {
    let backend = engine.backend();

    let n = plan.chain.len();
    let mut init: Option<tomoxide::Volume<f32>> = None;
    for (i, stage) in plan.chain.iter().enumerate() {
        let mut params = ReconParams {
            num_iter: stage.num_iter,
            ..plan.params.clone()
        };
        params.lamino_rh = lamino_rh;
        params.init = init.take();
        let warm = params.init.is_some();
        let vol = tomoxide::recon::recon(sino, geom, stage.algo, &params, backend)?;
        let iters_note = if stage.algo.is_analytic() {
            String::new()
        } else {
            format!(" ×{} iters", stage.num_iter)
        };
        println!(
            "  chain [{}/{n}] {:?}{iters_note}{}",
            i + 1,
            stage.algo,
            if warm { " (warm-started)" } else { "" }
        );
        init = Some(vol);
    }
    init.ok_or_else(|| anyhow!("empty algorithm chain"))
}

/// Output path for a reconstruction: `<input-without-extension>_rec`.
fn recon_out_path(file: &Path) -> String {
    format!("{}_rec", file.with_extension("").display())
}

#[cfg(test)]
mod tests {
    use super::pick;

    /// An interior maximum with no rival is an answer.
    #[test]
    fn pick_returns_an_interior_peak() {
        let c = [40.0f32, 44.0, 48.0, 52.0];
        let f = [1.0f64, 3.0, 2.0, 0.5];
        assert_eq!(pick("tilt", &c, &f, "--tilt_width").unwrap(), 44.0);
    }

    /// An interior maximum with a rival the metric cannot separate is **not** an
    /// answer, and `align` must not print one. This is the real failure: a ±40 px
    /// centre sweep on the pouch-cell scan peaks at 417 while the known-correct
    /// 396 trails by 0.34 %, with neither at an edge, so no rail check fires.
    #[test]
    fn pick_rejects_a_peak_it_cannot_separate_from_its_rival() {
        // Two lobes of nearly equal height, well apart, both interior, and both
        // enclosed by the range — a lobe the range cuts off is a different
        // verdict, and `recon::center` pins that one on the measured curve.
        let c: Vec<f32> = (0..31).map(|k| 380.0 + k as f32 * 2.0).collect();
        let f: Vec<f64> = c
            .iter()
            .map(|&x| {
                let truth = (-((x - 396.0) / 6.0).powi(2)).exp() as f64;
                let impostor = (-((x - 416.0) / 6.0).powi(2)).exp() as f64 * 1.003;
                1.0 + truth.max(impostor)
            })
            .collect();
        let e = pick("centre", &c, &f, "--center_width")
            .unwrap_err()
            .to_string();
        assert!(e.contains("does not resolve"), "rival accepted: {e}");
        // Naming 396 as the *competitor* is the assertion — that it is the
        // impostor at 416 that won. Testing only that "396" appears somewhere
        // would pass on a fixture whose winner is 396, which is not this failure.
        assert!(
            e.contains("competes at 396.00"),
            "the message must name the lobe the winner failed to beat: {e}"
        );
    }

    /// A metric that never moved has no argmax worth the name — and its argmax is
    /// its first candidate, which `align` would otherwise print as the answer.
    #[test]
    fn pick_rejects_a_sweep_the_metric_never_responded_to() {
        let c = [40.0f32, 44.0, 48.0, 52.0];
        let e = pick("tilt", &c, &[0.0; 4], "--tilt_width")
            .unwrap_err()
            .to_string();
        assert!(e.contains("identically"), "a flat sweep was accepted: {e}");
    }

    /// A maximum on either end is the range running out, not an optimum. This is
    /// the check that stopped `align` from reporting a 60° tilt that was simply
    /// the top of a [28°, 60°] sweep — and from letting that value poison the
    /// centre re-sweep that used to follow it.
    #[test]
    fn pick_rejects_a_peak_on_either_boundary() {
        let c = [40.0f32, 44.0, 48.0, 52.0];
        for f in [[9.0f64, 3.0, 2.0, 0.5], [0.5, 2.0, 3.0, 9.0]] {
            let e = pick("tilt", &c, &f, "--tilt_width")
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("search range"),
                "boundary peak was accepted: {e}"
            );
        }
    }

    /// With one or two candidates every index is a boundary, so the rail test
    /// carries no information — it must not fire and block a legitimate answer.
    #[test]
    fn pick_does_not_rail_check_a_degenerate_sweep() {
        assert_eq!(pick("centre", &[396.0], &[1.0], "--w").unwrap(), 396.0);
        assert_eq!(
            pick("centre", &[396.0, 397.0], &[1.0, 2.0], "--w").unwrap(),
            397.0
        );
    }

    use super::*;

    /// The flags a shard is started with state the format it was read as.
    #[test]
    fn a_format_passed_to_a_child_is_the_one_given() {
        let args = [
            "tomoxide",
            "recon",
            "scan",
            "--format",
            "nexus",
            "--first_deg=-90",
            "--last_deg=90",
            "--ind_tomo",
            "0:3,7",
            "--ind_flat",
            "2",
            "--exchange_rank",
            "3",
            "--layer",
            "1",
            "--data_path",
            "/entry/data",
            "--image_key_path",
            "/entry/key",
        ];
        let format_of = |args: Vec<String>| match Cli::try_parse_from(args).unwrap().command {
            Command::Recon { common, .. } => {
                let mut cfg = Config::default();
                common.format.apply(&mut cfg);
                cfg.format().unwrap().unwrap()
            }
            _ => unreachable!(),
        };
        let given = format_of(args.map(String::from).to_vec());
        assert_eq!(given.given.ind_tomo, Some(vec![0, 1, 2, 7]));
        assert_eq!((given.first_deg, given.last_deg), (Some(-90.0), Some(90.0)));
        let mut cmd = std::process::Command::new("tomoxide");
        cmd.args(["recon", "scan"]);
        FormatArgs::pass(&mut cmd, &given);
        let child = std::iter::once("tomoxide".to_string())
            .chain(cmd.get_args().map(|a| a.to_string_lossy().into_owned()))
            .collect();
        assert_eq!(format_of(child), given);
    }

    #[test]
    fn chain_stage_uses_default_iters_without_suffix() {
        let s = parse_chain_stage("sirt", 25).unwrap();
        assert_eq!(s.algo, Algorithm::Sirt);
        assert_eq!(s.num_iter, 25);
    }

    #[test]
    fn chain_stage_suffix_overrides_default() {
        let s = parse_chain_stage("sirt:30", 25).unwrap();
        assert_eq!(s.algo, Algorithm::Sirt);
        assert_eq!(s.num_iter, 30);
    }

    #[test]
    fn chain_stage_trims_whitespace() {
        let s = parse_chain_stage(" tv : 10 ", 5).unwrap();
        assert_eq!(s.algo, Algorithm::Tv);
        assert_eq!(s.num_iter, 10);
    }

    #[test]
    fn analytic_stage_rejects_iters() {
        let err = parse_chain_stage("fbp:5", 25).unwrap_err().to_string();
        assert!(err.contains("analytic"), "{err}");
    }

    #[test]
    fn analytic_stage_without_iters_ok() {
        let s = parse_chain_stage("fbp", 25).unwrap();
        assert_eq!(s.algo, Algorithm::Fbp);
    }

    #[test]
    fn zero_iters_rejected() {
        let err = parse_chain_stage("sirt:0", 25).unwrap_err().to_string();
        assert!(err.contains(">= 1"), "{err}");
    }

    #[test]
    fn non_numeric_iters_rejected() {
        assert!(parse_chain_stage("sirt:abc", 25).is_err());
    }

    #[test]
    fn unknown_algorithm_rejected() {
        assert!(parse_chain_stage("nope", 25).is_err());
    }

    #[test]
    fn progress_line_format() {
        // The GUI parses these lines; pin the exact shape (keys, order, no
        // spaces, trailing newline, 3-decimal secs).
        assert_eq!(
            progress_line(8, 16, 128, 1.23456),
            "{\"start\":8,\"end\":16,\"total\":128,\"secs\":1.235}\n"
        );
    }

    /// The tee must forward `reserve`/`write_chunk`/`finalize` to the wrapped
    /// writer unchanged (the JSON side effect goes to stdout, which is not
    /// captured here — the format itself is pinned above).
    #[test]
    fn progress_tee_forwards_all_calls() {
        use std::sync::{Arc, Mutex};

        #[derive(Default)]
        struct Log {
            reserved: Option<usize>,
            chunks: Vec<(usize, usize, usize)>, // (start, end, n_slices)
            finalized: bool,
        }
        struct MockWriter(Arc<Mutex<Log>>);
        impl tomoxide::io::VolumeWriter for MockWriter {
            fn reserve(&mut self, total_nz: usize) -> tomoxide::Result<()> {
                self.0.lock().unwrap().reserved = Some(total_nz);
                Ok(())
            }
            fn write_chunk(
                &mut self,
                vol: &tomoxide::Volume<f32>,
                start: usize,
                end: usize,
            ) -> tomoxide::Result<()> {
                self.0
                    .lock()
                    .unwrap()
                    .chunks
                    .push((start, end, vol.dims().0));
                Ok(())
            }
            fn finalize(&mut self) -> tomoxide::Result<()> {
                self.0.lock().unwrap().finalized = true;
                Ok(())
            }
        }

        let log = Arc::new(Mutex::new(Log::default()));
        let mut w = maybe_progress(Box::new(MockWriter(log.clone())), true);
        w.reserve(64).unwrap();
        let vol = tomoxide::Volume::new(ndarray::Array3::<f32>::zeros((4, 2, 2)));
        w.write_chunk(&vol, 8, 12).unwrap();
        w.finalize().unwrap();

        let l = log.lock().unwrap();
        assert_eq!(l.reserved, Some(64));
        assert_eq!(l.chunks, vec![(8, 12, 4)]);
        assert!(l.finalized);
    }

    /// `maybe_progress(_, false)` must be a pass-through (no tee layer).
    #[test]
    fn maybe_progress_disabled_is_passthrough() {
        struct Counting(Arc<std::sync::atomic::AtomicUsize>);
        use std::sync::Arc;
        impl tomoxide::io::VolumeWriter for Counting {
            fn write_chunk(
                &mut self,
                _vol: &tomoxide::Volume<f32>,
                _start: usize,
                _end: usize,
            ) -> tomoxide::Result<()> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
        }
        let n = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut w = maybe_progress(Box::new(Counting(n.clone())), false);
        let vol = tomoxide::Volume::new(ndarray::Array3::<f32>::zeros((1, 2, 2)));
        w.write_chunk(&vol, 0, 1).unwrap();
        assert_eq!(n.load(std::sync::atomic::Ordering::Relaxed), 1);
    }
}
