# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **The MSRV is Rust 1.101** (was 1.89; `tomoxide-gui`'s was 1.95).

### Changed

- **rust-hdf5 0.8.5 → 0.8.8.** Its fixes are to writes a full disk refuses
  and to writers killed mid-write; its `crash_safe` and `sync_ordered` are
  off by default. A CPU recon's h5 file is byte for byte the one 0.8.5
  writes, and an 800³ fourierrec streaming recon to h5 on one GPU makes the
  same 105 writes and no sync, in the same time within run-to-run spread.

### Fixed

- **A parallel-beam scan past a half turn that stops short of the full one no
  longer counts twice the rays it saw from both sides.** `geometry::angle_weights` closed
  such a scan's angles at 2π and weighed every frame alike; they now close at
  π, where θ and θ + π are one ray. A full turn, laminography and cone are as
  before. A partial turn with the axis near the detector's edge sees the far
  side from one direction only: stitch a full turn with
  `prep::morph::sino_360_to_180` for that.

## [0.17.0] - 2026-12-17

### Added

- **Fourierrec (parallel beam and laminography), lprec,
  `cuda::LaminoBandFocus` and the CLI's streamed path split their output over
  every selected CUDA device, by one rule (`cuda::device_parts`).** A job
  takes contiguous near-equal parts on as many devices as each gets a measured
  minimum of work (voxel-angle updates), else one; laminography fbp and
  linerec divide each round of tiles by it too, so a volume in one tile
  splits. Results stay within one device's run-to-run noise, at one device's
  host-memory peak. On three RTX 5000 Adas, 128 slices of fourierrec took
  4.3 → 1.2 s at 2048² and of lprec 3.6 → 2.8 s at 1024²; laminography
  fourierrec gained on two RTX 5090s (19.8 → 12.5 s, 3600 projections, 1024
  wide) but not on these (`docs/PERFORMANCE.md`).
- **`cuda::DeviceScope` selects the CUDA devices a thread's work runs on,
  outranking `TOMOXIDE_CUDA_DEVICES`.** Scopes nest, the first device becomes
  current, and the threads tomoxide starts for the work inherit the scope, so
  one process can run work on different GPUs; the variable is still read per
  call but cannot change while a process runs.

### Changed

- **`tomoxide-gui` now depends on `rsplot` / `rsdm` `=0.8.1`** (was `=0.5.5`)
  and eframe 0.38, and needs Rust 1.95. Its lock no longer holds the yanked
  rust-zstd 0.1.0, and rsplot links no libcups, so building it needs no
  `libcups2-dev`. egui 0.38 draws taller widgets than 0.34.

## [0.16.0] - 2026-12-13

### Added

- **`io::beamline` reads other beamlines' scans where they lie, as a
  `DatasetReader`; `io::layouts` finds their frames and reads none.** Each
  format is one of dxchange's `exchange.py` readers (`io::beamline::FORMATS`);
  angles are degrees, and a format whose files state none needs them given.

### Changed

- **Breaking: `slice_focus`, and with it every centre sweep, tilt scan and
  `cuda::LaminoBandFocus`, weighs the gradient energy mean |∇|² by how much
  more concentrated the gradient is than white noise's,
  `√mean|∇|² / mean|∇| − 2/√π`, none below 0
  (`recon::center::focus_of_sums`).** In a half-turn scan a wrong axis moves
  a round sample whole and draws bands across the empty field; the energy
  counted the bands, so centre sweeps of three TXM scans ran to the end of
  their range. Noise scores 0 at any level.
- **Breaking: analytic reconstructions weigh each projection by its share
  of the turn (`Geometry::angle_weights`).** Every projection weighed alike,
  so angles not evenly spaced over-counted where frames bunch; a scan whose
  stage outran its nominal angles read 0.33° of stretch that was not there.
  Evenly spaced angles, and a wedge's missing gap, leave every value as it
  was. `lprec`, which reads its own angle grid, refuses angles not evenly
  spaced over [0, π), now on the CUDA streaming path too.
- **Breaking: `prep::alignment::move_frames`, `PreppedStack::moved` and
  `cuda::LaminoBandFocus` shift a frame without blurring it.** The fraction
  of a pixel in a shift is a phase ramp on the frame's spectrum
  (`prep::alignment::shift_frames`) and the whole pixels a copy, where a
  cubic spline read every sample between its neighbours and took a few
  per cent of a noisy stack's focus at half a pixel, so a focus search
  settled on whole pixels. Values differ from the spline's, most at a
  frame's edge; a roll is still a spline resampling.
- **rust-hdf5 0.7.10 → 0.8.5.** 0.8 keeps dimensions as `u64`; `io`
  converts them where it calls rust-hdf5, so tomoxide's API keeps `usize`.
  On 0.8.4 an 800³ fourierrec streaming recon of a 1200-projection uint16
  DXchange file wrote bit-identical data on the CPU backend and took the
  same 1.5 s on one GPU; 0.8.5 writes a CPU recon's file byte for byte as
  0.8.4 does. `distortion` takes orthoscopic 0.2, which reads HDF5
  through 0.8 too, so the build holds one rust-hdf5.

## [0.15.0] - 2026-11-28

### Added

- **`cuda::median3d` takes a volume's median over a `size³` cube, among a
  mask's voxels alone.** scipy's `median_filter` with `reflect` ends, `size`
  odd up to 9. With a mask only its non-zero voxels are ranked and the rest
  come back NaN, so a particle's median never takes the background in.

- **`ReconParams::volume_height` gives a method's output z-slices.** `nz`
  in parallel beam; under a tilt `ReconParams::lamino_height`, which is
  `lamino_rh` or tomocupy's auto height. Analytic and iterative methods
  both size their volume by it.

### Changed

- **The CUDA linerec projector kernels are faster.** Parallel-beam
  back-projection reads one row and reuses a column tap for eight slices
  (kernel time on 2048² x 1500 angles 1996 → 514 ms), and parallel-beam
  forward projection gathers instead of scattering, so it is deterministic
  (CGLS, 10 iterations on 2048² x 1500 angles x 32 rows: 47.0 → 11.0 s).
  The tilted pair runs eight slices per thread and sums the forward
  projection through a shared detector patch; on the pouch volume (1024² x
  1800 angles, rh 1424) back-projection takes 28.5 → 8.4 s, forward
  projection 265.5 → 18.2 s, and two-GPU SIRT 215 → 49 s.

- **Breaking (ffi): `tomoxide_forwardproject` takes `scratch` and
  `scratch_bytes`** for the parallel-beam gather;
  `tomoxide_forwardproject_scratch_bytes` gives the size it uses. A tilted
  axis, or scratch smaller than one slice, runs the atomic scatter.

- **Breaking: `make_fbp_filter` takes no ramp shape, and `RampShape` is
  gone.** Every backend builds tomocupy's `_wint` quadrature ramp. The CPU
  and wgpu backends sampled tomopy's `k/pad` line, which zeroes the DC
  cell and reads a known-µ disk 1.8% low (the quadrature ramp lands within
  3e-5); that split was the 0.137 gap between CPU and CUDA FBP.

- **Breaking (behaviour): iterative laminography reconstructs the
  `[rh, n, n]` volume of `ReconParams::volume_height`.** It built a volume
  as tall as the detector and dropped `lamino_rh`, so its slices did not
  line up with the analytic volume and an `fbp,sirt` chain failed
  `ShapeMismatch` on the init. Device SIRT no longer allocates an all-ones
  volume and sinogram beside its weights, so the pouch auto-height SIRT
  fits two GPUs (the three-GPU peak drops 30.4 → 24.6 GiB).

- **Breaking (behaviour): MLEM, OSEM, PML and OSPML start at tomopy's
  1e-6, not 1.** A voxel no ray reaches (the laminography z-edge corners
  when rh > nz) is never updated, so it kept the 1 and out-weighed the
  reconstruction. MLEM and OSEM do not depend on a constant start
  elsewhere (4e-7 apart on a 128² phantom); PML and OSPML move by about
  1e-4, to tomopy's.

### Fixed

- **Projector taps off the detector read as zero (`proj_tap`,
  `backend::linear_taps`).** The CUDA tap truncated `t - 1e-5` and needed
  both taps on the detector, so a chunk of over 256 slices lost its last
  slice (SIRT and CGLS zeroed the last slice of a taller stack) and a
  sample within a pixel of the detector edge was dropped, as the CPU and
  wgpu projectors dropped the last column. The one-slice pads and the
  two-row minimum are gone.

- **An infinite edge sample back-projects to inf, not NaN
  (`par_accumulate`).**

- **Per-slice solver dot products sum in f64.** CPU and CUDA CGLS drifted
  2.2e-2 apart after 20 iterations on real data; now 2.7e-5.

- **CUDA projections take cos/sin θ from `sincosf`.** `__cosf`/`__sinf`
  moved a 1024² corner tap by ~2e-4 px, which SIRT's 1/A(1) blows up in
  the sparse edge bins: the CPU-CUDA gap in the corners after 10 SIRT
  iterations drops 4.1e-3 → 9.5e-7.

- **`tomoxide recon --lamino_angle` runs SIRT, TV and MLEM on CUDA.** It
  sent every laminography method to the streamer, which takes only the
  analytic ones, and errored; `cuda::lamino_streams` names the streamed
  set.

## [0.14.0] - 2026-11-12

### Added

- **Breaking: `PreppedStack::center_sweep` takes `on_scored(done, of)`.** A
  band sweep back-projects the band once per candidate, minutes on a full
  scan, and said nothing until it returned; the callback runs after each
  candidate of a tilted band, or each slice of a parallel one.

- **`prep::alignment::warp_frames` resamples each frame by its own affine
  map.** A `FrameAffine { a, t }` reads output pixel o at `a·o + t` (row,
  column), as scipy's `affine_transform` with order 3 and mode nearest. A
  zone-plate XANES series images each energy at its own scale, which a
  shift and a roll cannot undo; `move_frames` now builds its map as a
  `FrameAffine` and resamples through `warp_frames`.

## [0.13.0] - 2026-11-10

### Added

- **`cuda::LaminoBandFocus::band` returns the band it scores.** The
  reconstruction's slices of the frames moved by a curve, back-projected
  from the frames already on the device: a caller registering the frames
  against that band's reprojection no longer writes the moved frames and
  reconstructs the whole volume to read one band of it.
- **Breaking: `cuda::LaminoBandFocus::new` and `PreppedStack::band_focus`
  take `cuda::BandFrames`, where the frames stay between evaluations.**
  `Device` is the stack on the device as before; `Host` keeps it in host
  memory and uploads an angle chunk per evaluation, for a device the stack
  does not fit. On a 3601x1024x1024 stack a 201-slice band took 25 s
  either way, in 7 GB of device memory under an 8 GB cap against 25 GB.

### Changed

- **Breaking: `PreppedStack::center_sweep` takes the sample band and scores
  a candidate by its mean `slice_focus` over it.** `CenterSweep::scored`
  names the slices; without a band it is the one slice, as before. On a
  quartz scan eleven slices of one band peaked from 1045 to 1063 px, the
  three sharpest within 1.2 px of their mean at 1055. Under a tilt the
  band is a linerec back-projection per candidate (`band_focus`; 200
  slices and 41 candidates in 4 minutes where one slice's probes take 1),
  in parallel beam a probe sweep per slice. `tomoxide align --focus_z` and
  the GUI's sample z band pass it.
- **Breaking (behaviour): `recon::center::lamino_tilt_scan` scores a
  candidate by the mean `slice_focus` over the scored slices, not the best
  one.** `TiltFocus::focus` is that mean; `z_peak` is still the sharpest
  scored slice and `focus_by_z` the whole profile. Each slice peaks at its
  own candidate by what it holds, so the best slice answered for one
  slice's content: on a phantom rolled 2° single slices peak from 1.1° to
  2.6°, the best one at 2.4°, the band's mean at 2.0°. Without a
  `SampleBand` the mean runs over every slice, noise planes included.
- **rust-hdf5 0.3.2 → 0.7.10, and the MSRV 1.82 → 1.89**, which 0.7.10
  needs. A crate that links tomoxide and reads HDF5 group attributes
  (`H5Group::attr`, new in 0.7.10) now builds one rust-hdf5. The h5 output
  is unchanged: a 512³ fbp streaming recon writes identical data in the
  same 0.54 s.

## [0.12.0] - 2026-11-03

### Added

- **`cuda::LaminoReprojector` keeps a band on the device across angle
  chunks.** `lamino_reproject` uploads its band on every call, so a caller
  splitting `theta` into launch-sized chunks sent the same band once per
  chunk; the reprojector uploads it once. `lamino_reproject` is one call of
  it.

### Changed

- **Breaking (ffi): the CUDA launch wrappers return `i32`, and
  `tomoxide_linerec_backproject` / `tomoxide_linerec_fp16_backproject` take
  `axis` after `phi`.** See the fixes below.

### Fixed

- **The CUDA projector pair projects about `geom.center`.**
  `ForwardProject`, `FilteredBackproject` and the device-resident iterative
  solvers put the volume's middle column on the detector's middle column
  whatever the centre, so an off-centre scan was solved about the wrong axis
  (CUDA against CPU SIRT at centre `n/2 + 5.5`: r = 0.12, now 1.0). They read
  the centre now, and refuse a `Center::PerRow` whose rows differ, since the
  kernels take one centre. The analytic paths centre the sinogram first and
  are unchanged.
- **A CUDA projector sample left of column 0 or above row 0 adds nothing.**
  `(int)` truncates toward zero, so a sample at `u` or `v` in (−1, 0) landed
  on column (row) 0 with a weight above 1 and on 1 with a negative one; the
  forward and back-projection kernels drop it now, as the CPU does.
- **A failed CUDA kernel launch reaches the caller.** The wrappers returned
  nothing, and a launch error is not sticky, so the sync after it could
  report success over a kernel that never ran. They return the launch error
  now (a cuFFT refusal as −2), and every call site checks it.

## [0.11.0] - 2026-11-03

### Added

- **`cuda::lamino_reproject` reprojects a band of a lamino volume at a
  rotation centre.** It gives the frames Fourierrec at that centre and tilt
  reads slices `z0..z0+nb` from, so reprojection matching runs on the GPU
  against the volume's own geometry. The CUDA forward kernel now takes the
  detector column the volume's middle lands on; the existing projectors pass
  the middle and are unchanged. On a 1001-frame scan, Lamino-Pal's
  reprojection matching went from 498 to 45 ms a frame.
- **`prep::alignment::move_frames` and `PreppedStack::moved` move frames by a
  per-frame shift and a roll.** They give scipy's
  `shift(rotate(p, roll, reshape=False), (-dy, -dx))` with order 3 and mode
  nearest, edges included, in one cubic resampling instead of two; `moved`
  applies it in transmission to a loaded stack, so a roll can be tried
  without writing the scan again.

## [0.10.3] - 2026-11-02

### Fixed

- **The CUDA lamino Fourier reconstruction no longer pins the whole
  dataset.** Its device path page-locked the full projection stack and the
  full output volume, and Windows pins at most about half of RAM, so a
  large scan failed `cudaHostAlloc` with memory still free. Transfers now
  go through two fixed 64 MiB pinned slabs; on Linux this also cut a
  1024×900×512 reconstruction from 9.2–10.1 s to 8.85 s.

## [0.10.2] - 2026-11-01

### Fixed

- **lprec on CUDA indexes past 2^31 elements on Windows.** Its kernels
  computed offsets in `long`, which is 32 bits under MSVC, so a chunk of
  more than 2^31 floats (8 GiB) wrapped and read and wrote the wrong
  memory. They use `long long` now, as every other kernel already did.

## [0.10.1] - 2026-11-01

### Fixed

- **The `cuda` feature builds with MSVC on Windows.** `build.rs` passed
  gcc's `-fPIC` to cl.exe, linked a `stdc++` MSVC does not have, and looked
  for the CUDA libraries only in `lib64`. It now builds the kernels against
  the CRT Rust links (`/MD`, or `/MT` with `crt-static`), leaves the C++
  runtime to cl.exe's objects, and also searches `%CUDA_PATH%\lib\x64`.
  `stripe.cu` read the Titarenko sinogram through a GNU statement
  expression, which nvcc rejects under cl.exe; it is a device function now.
  CI builds and links it on Windows with CUDA 13.0.

## [0.10.0] - 2026-10-30

### Changed

- **Breaking: `TiltViews` hands over the band-middle layer** (`layer`, at
  `layer_z` = `recon::center::middle_slice`) instead of the `z_peak` slice.
  Across a thick band the argmax wanders (z 843 at 16° against 387–467 at
  18–24° on one scan), so the montage compared different planes; the band
  middle is one layer at every tilt. `PreppedStack::default_slice` reads the
  same rule, and the GUI tilt montage shows that layer.
- **Breaking: `cuda::reconstruct_lamino_streaming` takes a
  `cancel: Option<&CancelToken>`** before `on_tile`, checked between the
  chunks of every stage and every Fbp/Linerec round; the device path drains
  its in-flight work before it returns `Error::Cancelled`. `lamino_tilt_scan`
  hands its token through, so a cancelled Fourierrec tilt stops before its
  first tile where it ran on for the whole volume.

### Fixed

- **`tomoxide --version` names lightweight release tags.** The release tags
  from v0.7.0 on are lightweight, which `git describe` skips without
  `--tags`, so a v0.9.0 build read `v0.6.0-126-gf7ba8ec7fcb1`. Tagging the
  built commit now reruns the build script, which kept the old name.
- **`cuda::center_probe` and `lamino_tilt_probe` stop at the next tile.** They
  transposed the stack to sinogram order before their first cancel check, and
  `lamino_filter_to_host` then filtered every tile unchecked, so a step1000
  bin-2 sweep could not stop for up to 8 s. Each tile now reads its rows in
  place and checks the token.

## [0.9.0] - 2026-10-29

### Added

- **`PreppedStack::reconstruct` and `select`.** `reconstruct` runs the phase,
  stripe and CUDA laminography tail of `reconstruct_lamino_streaming` on the
  normalized stack the driver already holds, so a preview does not reload the
  file; `select` keeps a subset of the projections (an even/odd half).
- **`Config::algorithm`, `recon_params` and `prep`** — the one reading of a
  recipe's algorithm, reconstruction parameters and stripe/phase prep.
  `tomoxide recon` lays its flags over the config and calls them, and the GUI
  builds its preview from them, so a preview runs what the saved recipe would.
- **`SampleBand::at`**: the band carried into another tilt's volume through the
  detector rows, which `lamino_tilt_scan` already did privately. A caller that
  read the band at one tilt can place it at another without a scan.
- **`tomoxide --version` names the commit** it was built from
  (`git describe --always --dirty --abbrev=12`), so a job log identifies the
  build. A copy built outside tomoxide's own checkout prints the version alone.

### Changed

- **Breaking: `lamino_tilt_scan` and `PreppedStack::tilt_scan` hand `on_tilt` a
  `TiltViews`** (the `z_peak` slice and the xz plane through `y = ny / 2` over
  the whole depth) instead of the slice alone. The xz plane is how the layers
  stack, which the eye compares across tilts and which the streamed volume was
  dropped before a caller could read.
- **Breaking: the align sweeps take a `cancel: Option<&CancelToken>`**:
  `PreppedStack::center_sweep` and `tilt_scan`, `cuda::center_probe`,
  `center_probe_sweep` and `lamino_tilt_probe` stop with `Error::Cancelled` at
  the next probe, angle-chunk, tilt or tile boundary. `lamino_tilt_scan` takes
  its tilts and band as one `TiltCandidates`. The GUI cancels both the centre
  sweep and the tilt scan with a per-job token.
- **CUDA Fourierrec laminography streams its output in z-tiles** of ≤256 MiB,
  each transposed from `p00` as it is emitted, where it built the whole
  volume beside `p00` and emitted it as one tile. Host peak drops by one
  volume; tiles still arrive only once the reconstruction is done.

## [0.8.0] - 2026-10-29

### Changed

- **`tomoxide-gui` now depends on `rsplot` / `rsdm` `=0.5.5`** (was `=0.5.2`).
  rsdm 0.5.5 builds against epics-rs 0.24 — the same version as the GUI's
  live-test `epics-pva-rs` dev-dependency — so the dependency tree unifies on
  one epics-pva-rs copy again (0.7.0 carried a 0.21 + 0.24 pair). rsplot moves
  in lockstep because rsdm 0.5.5 requires `rsplot ^0.5.5`; the jump also picks
  up rsplot 0.5.3's `VolumeRaycaster` rendering fixes (thickness cue,
  faint-voxel hue) for the XANES 3-D view.
- **Every tilt↔phi conversion goes through `geometry::lamino_phi` /
  `lamino_tilt_deg`.** The CPU lamino path spelled it `d/180·π`, which differs
  by 1 ULP from `d·π/180` at 298 of 1801 tenth-degree tilts; it now takes the
  latter, as the CLI, GUI and CUDA sites already did.

### Added

- **`tomoxide::align::PreppedStack` — the one alignment driver.** Loads and
  preps the stack once, then runs the rings estimate, the tilt-flow estimate,
  the centre probe sweep and the tilt scan on it (`align::grid` builds the
  sweep candidates). `tomoxide align` and the GUI each carried their own copy;
  both now drive this one.
- **`recon::tilt_flow::estimate_tilt_flow` — the laminography tilt with no
  reconstruction.** Fits the vertical flow between projections a few steps apart
  to a plane whose slope is the tilt and whose zero is the axis column. On the
  261003 step scan (bin 2, 20° nominal) it reads 19.40 ± 1.46°, every pair
  matching the Python original it ports.
- **`recon::center::register_shift`, `find_center_rings_from_mean`,
  `focus_by_z`.** `register_shift` is the phase-correlation registration
  `find_center_pc` runs, exposed for the 0°-vs-360° drift check.
  `find_center_rings_from_mean` runs the rings estimate on a mean projection
  already in hand or on a band of its rows; `find_center_rings` delegates to it.
  `focus_by_z` is the one bulk `slice_focus` scorer, which the tilt scan and
  the centre sweep now share.
- **`Geometry::valid_fov`** — per slice, the radius every projection saw. Off
  the middle of a laminography volume a voxel leaves the detector for part of
  the orbit, and the slice there is no longer the sample's.
- **`prep_band` and `PrepOptions::row_separable`; `Config::stripe_method` /
  `phase_method`.** `prep_band` preps a detector-row band as the whole stack is
  prepped, widening the read by the phase kernel's margin. `row_separable` says
  whether a prep may be run chunk by chunk. The two `Config` methods are the one
  method-name parser for the CLI and the GUI, so the GUI now accepts every case
  and the `vo_all` / `vo_sort` spellings the CLI did.

### Fixed

- **`find_center_rings` and `find_center_sift` read half a pixel right.** Both
  register an image against its left–right flip, which mirrors about column
  `(n − 1)/2`, but converted the shift about `n/2`. They now use `(n − 1)/2`,
  the axis `find_center_pc` and `find_center_vo` already use. A synthetic
  bullseye now reads its own column (was +0.50); the aligned pouch scan reads
  397.00 against a known 396 (was 397.50). tomocupy's SIFT formula `n//2 −
  shift/2` carries the same half pixel on even widths and is not copied.
- **Fourier laminography (`recon::lamino`, CUDA `Fourierrec`) came out flipped
  in y** against Linerec, FBP and the volume it was projected from. The USFFT
  divker kept tomocupy's `n1−ty−1` row, which matches tomocupy's own y-flipped
  linerec; tomoxide's linerec is not flipped. The row is now `ty`, so
  `lamino_project` at zero tilt equals the parallel projection and Fourierrec
  volumes are the y-flip of earlier ones and of tomocupy's.
- **Fourier laminography filtered its projections with its own ramp**, a plain
  linear `|f|` on a `2·detw` edge pad, while tomocupy's `LamFourierRec` uses its
  FBP filter: the `_wint` quadrature ramp on `4·detw`. Every backend now builds
  the lamino filter from `make_fbp_filter` (`RampShape::Wint`), and Pearson
  against tomocupy on the 261003 scan (parzen) rose from 0.9975 to 0.99996
  8×-binned and from 0.99933 to 0.999998 2×-binned. `--filter none` is now no
  filter, as for every other method, rather than the bare ramp.
- **`tomoxide recon` with phase retrieval took the row-chunked paths**, the
  CUDA/wgpu streaming pipeline and the multi-GPU shard, which refuse phase
  retrieval because a 2D phase filter couples rows. A plan that is not
  `row_separable` now takes the whole-volume path, and `recon_steps` refuses it
  as it does `chain` and `--lamino_angle`.
- **`--start_row` bands truncated the Paganin kernel at their edges.** The band
  was read as bare rows `z0..z1` before phase retrieval (relative error 0.25 at
  the edge rows of a 400..600 band); it now preps through `prep_band`.

## [0.7.0] - 2026-07-18

### Changed

- **`tomoxide-gui`'s live-test dev-dependency `epics-pva-rs` is now `0.24`**
  (was `0.21`). The in-process test server and rsdm's internal pvAccess client
  (`^0.21` at the pinned rsdm) are coupled only by a TCP address, so the two
  copies coexist and talk wire protocol — verified by the live source tests.
- **`tomoxide-gui` now depends on `rsplot` / `rsdm` `=0.5.2`** (was `=0.5.0`).
  0.5.1 adds the `VolumeRaycaster` widget the XANES 3-D chemical-map view uses
  and 0.5.2 hardens it; the GUI builds against crates.io again, with the
  local-checkout `[patch.crates-io]` block commented out.

### Added

- **`recon::center::judge_sweep` — a focus sweep's verdict, not just its
  argmax.** Returns `SweepVerdict::{Resolved, Railed, Ambiguous, Flat}`, and only
  `Resolved` carries a value (`SweepVerdict::resolved()`); `best()` exists to
  *show* the winner on a plot or montage, never to adopt it. Every caller — `align`,
  the GUI's centre and tilt steps — now refuses rather than reports a number the
  curve did not establish, which matters because a bad axis silently poisons the
  tilt search that consumes it.
  The verdict is one uniform test — does this lobe own at least 20 % of the
  curve's height? — asked of the winner and of every other lobe. It replaces an
  edge check, which measurement showed is blind to both ways a real sweep fails.
  On the aligned pouch scan (known axis 396, tilt 44°), swept ±40 px: on one
  probed slice the curve carries **three** lobes and the highest is 417 — 21 px
  wrong, interior, beating the truth by 0.34 %, so no edge check can fire
  (`Ambiguous`, naming 396 as the strongest rival at 55 % prominence). On
  another the curve instead rises across the whole window and turns over one
  sample *short* of the edge at 435 — an interior maximum with no rival to
  contradict it, and still nothing but the range running out (`Railed`). Both are
  the same fact: the winner owns no lobe of its own. Narrowed to ±8 px around a
  prior, the same curve resolves 395.75 at 83 %. (These sweeps predate the
  z-centring fix below, which found the probe's slice index offset by
  `(rh − nz)/2` from the volume z it claimed — the curve shapes and their
  verdicts, not the planes' names, are what these measurements establish.)
- **`tomoxide align` — the alignment workflow as a subcommand**, plus the two
  library pieces it stands on. `recon::center::find_center_rings` is the ring
  estimator from `docs/LAMINOGRAPHY_ALIGNMENT.md` §1: the 360° mean projection is
  a bullseye centred on the rotation axis, registered against its own mirror. It
  reports a `prominence` — `(peak − median)/MAD` of the registration profile —
  and flags the scan when the rings never closed, which is the acquisition-time
  misalignment no reconstruction geometry repairs (measured: aligned scan 397.50
  at prominence 21.0 → trustworthy; misaligned scan 281.09 at 2.44 → flagged, and
  `align` stops there unless `--force`). `cuda::center_probe` / `center_probe_sweep`
  then refine it: `cfunc_linerec`'s `backprojection_try` reconstructs one slice at
  N candidate centres in **one** launch off a single filtering. A probe slice
  equals the reconstruction exactly only when the shift is a whole number of
  columns (measured 2e-7…9e-7 of peak) and differs by ~1.6 % at half a column, so
  a naive sub-pixel sweep ranks integer offsets artificially sharp;
  `center_probe_sweep` removes that by construction, issuing one probe per
  fractional lattice, and never producing the biased slices at all. End to end on
  the aligned pouch scan, swept ±8 px around the axis read off the rings:
  `--center 395.00` against a known 396. Around a *prior* is the whole contract —
  the same sweep widened to ±40 px grows three lobes and picks 417, and that is
  what `judge_sweep` above now refuses rather than returns.
  The two axes are searched by different machinery, and the asymmetry is physics,
  not an optimisation left undone. A fixed slice is sound for the centre — an
  in-plane shift does not move the in-focus layer, so one slice can rank the
  candidates — and unsound for the tilt, whose response is broad
  (~2 % per degree) while the in-focus layer moves in z with it (`z_peak` 800 →
  1120 as tilt went 40° → 58°), so a fixed slice scores the wrong plane by more
  than the tilt signal is worth. Measured: a fixed-slice tilt sweep returns 48° at
  one slice and rails to the top of any range at another. Hence
  `recon::center::lamino_tilt_scan` (`--tilt_width` / `--tilt_step`): one **full**
  reconstruction per candidate — that needs every (tilt, z) pair, which is
  exactly the work `lamino_tilt_probe` skips, so the probe buys nothing there and
  remains for the case its saving is real, a plane that is already known — scored
  by the max `slice_focus` over its slices, optionally **inside the sample's z
  band** (`recon::center::SampleBand`, `--focus_z LO:HI`) — the reference
  workflow's practice, and the guard wherever structured noise competes with
  the sample. A band *fixed* in z would miss the layer (it moves: the sample's
  spike sits at z 837 / 890 / 956 at tilts 40° / 44° / 48°), so the band is
  stated once, at the tilt it was read from, and carried into each candidate's
  volume through the detector rows — which belong to the data and do not move
  (`v − nz/2 = cos(tilt)·(z − rh/2)`; the mapping reproduces those measured
  spikes to ~1 px, and that measurement is pinned as a unit test). End to end
  on the aligned pouch scan at 44°: the unbanded tilt curve over 36…52° is
  unimodal with its interior peak on the known 44° and a **3.0×** span, every
  candidate's `z_peak` on the sample layer, the three measured spikes among
  them. The scan streams the volume, so its memory cost is one
  rh-tile regardless of depth, and it keeps what the reconstruction already
  computed: the winning in-band slice (§3 confirms by eye) and `focus_by_z`, the
  focus of every slice — the profile the *next* band is read off, so it is never
  truncated to the current one.
- **`recon::center::pick_interior_max`** — the argmax of a sweep, plus whether the
  sweep earned the right to call it an optimum. A maximum on the first or last
  candidate is the range running out, and there is no way to tell from inside the
  range whether the true peak is at the edge or beyond it. Both `align` and the
  GUI refuse to adopt a railed pick; measured worth: it caught a real tilt scan
  railing at 47° on the pouch scan, and a centre sweep flat to 1.8 % and railing
  when pointed at an empty slice.
- **`recon::center::slice_focus` and `mean_projection`** — the two measurements
  the alignment method is written in, as library functions rather than copies in
  each consumer. `slice_focus` is §2's score (mean |∇|² inside a 0.92-FOV disk;
  the disk matters — reconstruction geometry decides where the sampling leaves the
  detector, so scoring the full frame scores a boundary that moves with the
  parameter being scored). `mean_projection` is the bullseye `find_center_rings`
  measures, exposed because §1 makes *looking* at it step one and treats
  eye-vs-correlation disagreement as the misalignment flag — which needs the
  image, not only the number.
- **`tomoxide-gui`: laminography alignment on the Center screen** (Beam:
  Parallel | Laminography). The toggle is not a display option: under a
  laminographic tilt the axis leans along the beam, so 0°/180° is not a mirror of
  the object and `find_center_vo` / `_pc` / `_sift` all lose the symmetry they
  assume (mirror registration scattered 395…607 against a known 396). It picks the
  estimator family valid for the beam. The three steps are the doc's, and each is
  a picture the CLI can only summarise as a number: **1 Rings** shows the mean
  projection itself, so closed rings versus arcs that never close is a thing you
  see rather than a prominence you trust; **2 Centre** is the probe sweep as a
  montage plus a focus curve with click-to-pick; **3 Tilt** streams one result per
  full reconstruction — the in-focus slice into a montage, focus-vs-tilt, and
  focus-by-slice for the selected candidate — with a cancel, since it is minutes
  per candidate. Railed picks are shown as such and never adopted.
- **`docs/LAMINOGRAPHY_ALIGNMENT.md` — how to find the laminography rotation
  center and tilt.** A field-tested recipe, validated against a scan whose center
  was already known independently. Leads with reading the center off the raw data
  before reconstructing anything: the mean of all projections over 360° is a
  bullseye of rings centred on the rotation axis, so the center column is
  readable by eye (automated flip-registration measured 397.5 vs a known 396),
  and rings that open into arcs instead of closing diagnose a scan that was
  mis-aligned at acquisition. Also documents the reconstruction sweep that
  follows (full projections; focus scored as the max over z, optionally confined
  to a sample band carried per tilt) and records the three methods that failed
  validation — 0°/180° mirror registration (the tilted axis breaks the mirror
  symmetry), 1-D column-profile symmetry (truncation destroys it), and
  sub-sampled projections with a fixed z band.
- **Fourier laminography (`LamFourierRec`) now honours `--filter`.** The
  Fourier/USFFT lamino path applied a plain `|f|` ramp and ignored the selected
  apodisation, unlike tomocupy's `LamFourierRec` (which filters with
  `args.fbp_filter`, default parzen) and unlike tomoxide's own fbp/linerec lamino
  paths. The apodisation window is now folded into the projection ramp on all
  three paths (CPU golden, CUDA host, CUDA device) from a single window
  definition shared with `make_fbp_filter`. The default is parzen (tomocupy
  parity); pass `--filter ramp` for the previous plain-ramp behaviour.
- **Multi-GPU angle-split SIRT for laminography.** Laminographic SIRT can now run
  across multiple GPUs by partitioning the projection angles into contiguous
  per-device chunks; each GPU holds the full volume and its angle chunk and
  contributes a partial tilted back-projection, with the correction all-reduced
  each iteration. The result is bit-identical to single-device SIRT.
- **CUDA laminography now streams out-of-core, across all GPUs.** The tilted
  back-projector previously built the whole filtered stack in one shot on a
  single GPU, which overflowed the kernels' 32-bit index (`nz·nproj·ncols ≈
  7.5e9 > 2³¹`, SIGSEGV) and exceeded VRAM at production resolutions. It now
  mirrors tomocupy's laminography chunking: filter the stack once into host
  memory (nz-sub-chunked so the padded scratch stays under VRAM and the index
  ceiling), then a nested output-rh-tile × projection-angle-chunk loop uploads
  each filtered angle chunk and accumulates its back-projection into the tile.
  Multi-GPU shards the output rh axis across every selected device (the whole
  stack is filtered once, then per-device back-projection shards read it
  read-only). Chunk sizes are derived from free VRAM and the index ceiling. The
  fits-in-one-chunk case stays byte-identical to the previous single-shot path.
  The CLI now streams the result to disk as well: `reconstruct_lamino_streaming`
  (library + pipeline) emits the output one rh-tile at a time through a callback,
  so `tomoxide-cli` writes the volume tile-by-tile and never holds the whole
  reconstruction in host RAM. Tiles are computed a round of GPUs at a time and
  written from the main thread (the H5 writer is `!Send`), bounding host peak to
  the sinogram plus the filtered host stack plus one in-flight tile per device.
- **GUI: Live streaming reconstruction screen** (`tomoxide-gui`, the seventh
  mode wired up — docs/GUI.md §2.6, milestone M3 first cut). Connects a
  tomoScanStream-style pvAccess projection stream through rsdm's headless data
  engine: NTNDArray frames land in a fixed-capacity ~180°-of-projections ring
  buffer (with rolling dark/flat), and a self-contained live thread
  reconstructs the selected **Z (horizontal) slice** every loop, re-reading the
  parameters each iteration (tomostream semantics — a center tweak or filter
  change applies on the next pass). Controls: PVA channel addresses
  (image/theta/companion width+height/optional dark+flat), slice index, live
  center + tweak, analytic algorithm, filter, Fourier-wavelet ring removal,
  buffer depth. rsdm delivers frames as a flat pixel array, so the detector
  width comes from a companion width PV (or a manual value) and the height is
  either a PV, a manual value, or **derived from the frame length** (`len /
  width`) — so only the width is ever required. The rotation angle likewise
  comes from a theta PV or a manual constant step per frame (deg/frame), for
  streams that publish no theta PV. When a theta PV is used each frame is paired
  with the latest scalar angle (no NTNDArray `uniqueId` is exposed). X/Y
  ortho panes need dedicated backprojection kernels (§6 #7) and are out of
  scope for this pass — Z-only, as the design's honesty note calls for. Verified
  end-to-end against an in-process `epics_pva_rs::PvaServer` (no beamline
  required).
- **`tomoxide::xanes` — per-voxel XANES peak-energy fitting** (new `xanes`
  feature, off by default). Ports the reference `txm_pal_core` fit core
  (Levenberg–Marquardt quadratic / Gaussian white-line fits + Savitzky–Golay /
  median / 3-point / boxcar smoothers) to pure Rust with no PyO3. `fit_peak_energy`
  is the per-voxel core (smooth → locate peak → windowed curve fit → range-check
  → NaN on failure); `fit_map` is a `rayon` driver over a `(E, z, y, x)` `f32`
  volume view, parallel across `z`, that reads views and never materialises the
  full `f64` stack (so a 40-energy 500³ volume streams a z-band at a time) and
  polls a `CancelToken` between slices. This is library-side milestone-M4 item
  #11.
- **`tomoxide::xanes::MultiEnergyVolume` — multi-energy stack reader** (M4 #12)
  plus **`io::read_h5_band`** (coalesced `[z0, z1)` band hyperslab read, dtype-
  dispatching like `read_h5_frame`). A `MultiEnergyVolume` is a common-grid set
  of per-energy recon volumes — either separate files sharing a dataset key
  (tomoxide's own per-energy output, `from_files`) or one combined file with an
  explicit `(energy, dataset)` per energy (`from_combined`) — validated to one
  grid, sorted by energy, and read a `z`-band at a time into `(E, band, ny, nx)`
  `f32` to feed `fit_map` without holding the full stack. Dataset keys are
  always caller-supplied; the reader never guesses a combined file's per-energy
  naming scheme.
- **`tomoxide::xanes::write_peak_map_h5`** + **`io::list_h5_datasets`**. The
  results writer emits a fitted map (`peak_energies`, `energies`, `edge_jump`,
  finite-voxel `mask`) in the layout the `xanes_tools` Python viewer reads; the dataset
  lister returns every key in a file so a combined-stack loader can discover
  per-energy volumes without guessing the writer's name formatting.
- **`tomoxide::xanes` — zone-plate magnification correction** (M4 #14). Ports the
  reference `magnification_correction.py`: `magnification_corr_factors` derives a
  per-energy scale factor from the zone-plate focal-length model (focal length
  grows with photon energy, so each energy images the sample at a slightly
  different magnification), normalised to the first energy; `apply_magnification`
  rescales a `(z, y, x)` volume about its centre by that factor (bilinear over
  `z`/`x`, the `y` rotation axis untouched, zero-fill outside — matching
  `scipy.ndimage.affine_transform(diag(cf, 1, cf), order=1, mode="constant")`).
  `MagnificationParams` carries the zone-plate geometry with reference defaults.
- **GUI: XANES chemical-mapping screen** (`tomoxide-gui`, a seventh mode). Loads
  a combined registered stack (`registered.h5`: an `energies` axis +
  `reconstructions/{energy}` volumes — per-energy keys discovered by parsing the
  dataset-name leaves, no formatting assumed), streams it a `z`-band at a time
  through `xanes::fit_map` on a cancellable background thread with a live
  progress bar, and browses the peak-energy map slice-by-slice (a click reads
  that voxel's spectrum; a histogram summarises the map). Fit controls cover
  method (quadratic / Gaussian), window width, energy range, smoothing, a
  mean-absorption mask threshold, and band size; the result saves via
  `write_peak_map_h5`. This is milestone-M4 item #13 (viewer); the stack it
  consumes is produced upstream (energy-looped recon + external registration).
  The central panel toggles between the 2-D slice browser and a **3-D direct
  volume rendering** of the chemical map (rsplot's new GPU `VolumeRaycaster`:
  front-to-back alpha-composited ray-march, orbit / pan / wheel-zoom). The
  transfer function reuses the same viridis peak-energy colormap as the 2-D map
  for hue, with fitted voxels opaque and unfitted (masked / out-of-window)
  voxels transparent; an opacity slider scales the composite and the volume is
  decimated to a bounded edge so the GPU upload stays small (docs/GUI.md §2.7).
- **GUI: XANES per-energy magnification correction** (`tomoxide-gui`). A
  side-panel toggle applies `xanes::apply_magnification` to each energy's volume
  before fitting, driven by editable zone-plate geometry (magnification, ZP
  diameter, outermost zone width) with a live preview of the resulting factor
  range. Because the correction scales the `z` axis it cannot be applied to the
  streamed `z`-bands independently, so enabling it reads the whole stack into
  memory and fits from the corrected copy; the default streaming path is
  unchanged (docs/GUI.md §6 #14).
- **GUI design: XANES spectroscopic-mapping screen** (`docs/GUI.md` §2.7, a
  seventh mode). Post-reconstruction per-voxel white-line / edge-shift fitting
  over a multi-energy volume stack, reusing the existing `txm_pal_core` Rust
  fit core (Levenberg–Marquardt + rayon, no GPU); 2-D chemical maps +
  histogram + click-to-spectrum, with a results-HDF5 save interoperable with
  the `xanes_tools` Python viewer. New library additions — fitting-module port,
  multi-energy stack reader, energy-to-energy registration, zone-plate
  magnification prep — are catalogued in §6 (#11–#14) and milestone M4 (§7).
  Per-energy reconstruction reuses the **existing CUDA streaming pipeline**
  (`run_streaming_pipelined_range`) looped over energies with the current
  DXchange preprocessing unchanged — no new recon or prep code. Energy-to-energy
  3-D registration (SimpleITK rigid Mutual-Information) has no pure-Rust
  equivalent and stays an upstream Python step in v1.

### Fixed

- **Laminography volume z-centring unified: a slice index — and the probes'
  `sz` — now names the same volume z in every algorithm.** The linerec-family
  CUDA kernels (back-projection, both try-probes, and the forward projector)
  centred the volume z on `nz/2`, the detector-row midpoint, while the
  Fourier/USFFT path centres it on `rh/2`, the volume's own midpoint — so for a
  tilted axis (`rh > nz`) every Linerec/Fbp/SIRT laminography volume, and every
  probe slice, sat `(rh − nz)/2` slices off the Fourierrec volume of the same
  data: 200 slices on the reference pouch scan (rh 1424, nz 1024). This is the
  defect behind the centre sweep's slice dependence — a probe pointed at the
  "middle of the volume" was in fact scoring 200 slices above it. Every kernel
  now takes the full reconstruction height and centres z on `rh/2`; the parallel
  beam passes `rh == nz`, so that path is bit-identical, and the tilt probe
  carries a per-tilt height (the in-focus height depends on the tilt). A new
  test (`cuda_lamino_z_convention`) pins the convention by placing a slab at a
  known off-centre z and requiring Linerec and Fourierrec to put its peak at
  the same volume z — it fails under the old centring. `tomoxide align` now
  defaults the centre-sweep slice to the `--focus_z` band's midpoint — the
  plane the sample occupies — falling back to `rh/2` (`--focus_z` no longer
  requires `--tilt_width`). Validated on the reference scan: probed at the band
  midpoint (slice 890) the sweep resolves **395.00** against the known 396;
  probed at the empty volume midpoint the focus response is ~100× weaker and
  `judge_sweep` refuses the railed curve instead of reporting a number.
- **`align` and the GUI Center screen applied minus-log twice.** Both preceded
  their reconstructions with `normalize_dataset` — which already ends in the
  minus-log — and then called `minus_log` again. `−log` of a line integral
  amplifies the noise floor everywhere the integral is near zero (air) while
  leaving the sample recognisable, so every recon these paths scored was
  quietly noise-inflated: on the aligned pouch scan the double-prepped volume
  put a pure-noise plane 1.7× **above** the eye-confirmed electrode plane
  (1.95e-5 vs 1.15e-5), which made whole-volume focus scoring unusable and
  was misdiagnosed as a defect of the focus metric itself. With the prep
  applied once, the same metric on the same scan puts the sample ≈6× above
  the noise floor, the **unbanded** tilt scan resolves the known 44° with a
  3.0× span (previously a 1.4 % spread with no identifiable optimum), and the
  rings' flip-registration reads 397.50 at prominence 21.0.
  `normalize_dataset`'s doc now states the minus-log is included.
- **Fourier laminography reconstruction sign corrected.** The Fourier/USFFT
  lamino path (`recon::lamino::lamino` and its CUDA analytic mirror) reconstructed
  dense material as **negative** attenuation — inverted versus the physical
  minus-log convention that linerec/fbp (direct back-projection) and SIRT (physical
  forward model) follow. The cause was a global `-1` in tomocupy's `irfftshiftc`
  fft2d step, ported faithfully; it is a pure sign, independent of the fftshift
  centering. It is now dropped in `fft2d_fwd` and, symmetrically, in the paired
  `fft2d_inv`, so the reconstruction matches linerec/fbp/SIRT (positive material)
  while the `fft2d_inv(fft2d_fwd) == id` round-trip and CPU↔CUDA parity are
  preserved. Output now differs from tomocupy's raw fourierrec by a global sign
  only (magnitudes identical).

## [0.6.0] - 2026-07-06

### Changed

- **`tomoxide-gui` now depends on `rsplot` 0.5.0 from crates.io** (was the
  `siplot` git dependency pinned to a rev). The plotting crate and its GitHub
  repo were renamed `siplot` → `rsplot` (and the sibling EPICS engine
  `sidm` → `rsdm`) and published to crates.io; the GUI switches to
  `rsplot = "=0.5.0"` with a commented-out `[patch.crates-io]` for local dev.
  Mostly a `use siplot` → `use rsplot` identifier rename. The one behavioural
  gap: the local `siplot` carried an unpushed commit making a `Plot2D`
  crosshair read out the pixel value under the cursor ("x, y, value"); `rsplot`
  0.5.0 instead exposes the value via the higher-level `ImageView`
  (`value_changed`, silx `PositionInfo` "Data"). The Data sinogram inspector and
  the Tune single-slice preview were migrated `Plot2D` → `ImageView` to keep the
  value readout (the preview's `ColormapDialog` is replaced by `ImageView`'s
  interactive colorbar). GUI build/clippy/35 tests green on CPU and CUDA. The
  Data sinogram inspector and Tune preview `ImageView` layout was fixed and
  verified on-screen: the `ImageView` position-info bar is emptied and the value
  readout is pinned to the bottom so the image fills exactly the available
  height, keeping the sinogram's resizable bottom panel stable (an earlier
  version let it grow into / collapse away from the projection browser).
- **`tomoxide-gui` is now published to crates.io** at `0.6.0` (its first
  release, aligned with the library and CLI). To make it installable
  everywhere, its default features are CPU-only (`["sift-center"]`, was
  `["cuda", "sift-center"]`) so `cargo install tomoxide-gui` and the docs.rs
  build succeed without an NVIDIA toolkit — enable the CUDA backend explicitly
  with `--features cuda`. Its `tomoxide` path dependency gained a matching
  `version` (`0.6.0`), which crates.io requires to publish. The crate still
  lives outside the Cargo workspace (edition 2024 / rust 1.92, own lockfile).

### Added

- **CLI `--progress_json`** (`recon`, `recon_steps`) — one flushed JSON line
  per completed output chunk on stdout
  (`{"start":s,"end":e,"total":nz,"secs":t}`; global slice range, full output
  slice count, wall-clock seconds since run start), implemented as a thin
  `VolumeWriter` tee. The multi-GPU shard orchestrator forwards the flag and
  lets children inherit stdout, so shard lines stream through with global
  ranges against one total. Machine progress for wrappers — the GUI Run
  screen tails these from its subprocess runs. Runtime-only (not a config
  key); progress lines are exactly the stdout lines starting with `{`.
- **Cooperative cancellation for the chunked drivers** — new
  `pipeline::CancelToken` (`Clone`-able atomic flag) attachable via
  `ReconSteps::with_cancel`; all three drivers (`run`, `run_streaming`,
  `run_streaming_pipelined_range`) check it at chunk boundaries and stop with
  the new `Error::Cancelled`. Cancellation truncates: chunks already written
  stay on disk and the writer finalizes the partial output.
- **`io::InMemoryWriter`** — a `VolumeWriter` that collects the reconstruction
  into a shared in-memory `InMemoryVolume` (the `Arc<Mutex<…>>` handle
  survives the pipelined driver consuming the writer) with an optional
  `on_chunk` progress callback. Backing store for GUI previews.
- **`tomoxide::config` (feature `config`)** — the CLI's TOML `Config` moved
  into the library behind a default-off feature (optional `serde`/`toml`
  deps) so GUI recipes and CLI configs are one format. Gains three fields:
  `lamino_angle`, `dtype`, and `output` (base path; each writer adds its own
  suffix). The CLI gained the matching `--output` flag, `--config` now feeds
  all three, and the multi-GPU z-shard fan-out forwards the resolved output
  path to its children.
- **`io::read_h5_frame`** — read one `[ny, nx]` frame of a 3-D HDF5 stack as
  `f32` through the reader's full dtype dispatch (u8/i8/u16/i16/u32/i32/f32/
  f64). Real beamline stacks are usually `uint16`; the GUI projection browser
  reads through this (rsplot's own HDF5 loader handles 4/8-byte floats only).
- **`io::read_h5_sizes`** — the `(n, ny, nx)` shape probe paired with
  `read_h5_frame`, so a volume browser can size its frame list without
  reading any data.
- **Vo 2018 single-method stripe variants through config/CLI** — the
  long-implemented `StripeMethod::VoSort`/`VoFilter`/`VoLarge`/`VoDead`/
  `VoFit` are now selectable as `--remove_stripe vo-sort | vo-filter |
  vo-large | vo-dead | vo-fit`, with per-method config fields/flags
  (`vo_sort_*`, `vo_filter_*`, `vo_large_*`, `vo_dead_*`, `vo_fit_*`;
  median sizes use the `fw_level` convention `0` = tomopy auto) and
  multi-GPU shard forwarding.
- **`tomoxide-gui` M1 (offline preview loop)** — new repo-internal but
  workspace-`exclude`d crate (rsplot is edition-2024/rust-1.92; workspace
  membership would raise the repo's effective MSRV above 1.82) implementing
  docs/GUI.md M1: a single worker thread owns the `Engine` and all HDF5
  handles (`!Send`); **Data** (DXchange open + metadata, projection browser —
  frames load through `io::read_h5_frame` so `uint16` beamline stacks render,
  with the colormap scaled to the stack's raw-count range — theta plot, raw
  sinogram inspector), **Tune** (single-slice preview through
  `run_streaming_pipelined_range` into `io::InMemoryWriter`, parameter panel
  with auto-recon, A/B pin compare), **Center** (Vo / entropy /
  phase-correlation / SIFT auto methods, ±0.5/±0.25 px tweak, hand-off to
  Tune), and recipe save/load (recipe file = CLI config TOML plus a `[gui]`
  table the CLI ignores). `tomoxide-gui [FILE] [--mode <mode>]` opens a
  dataset and/or picks the starting mode from the command line, and Tune
  fires the first preview of a fresh dataset by itself (the auto toggle
  still gates re-runs on parameter changes).
- **GUI Tune — λ sweep (L-curve regularization tuner).** For algorithms whose
  `reg_par[0]` is a regularization strength λ (`tv`, `grad`, `tikh`,
  `pml_*`, `ospml_*`), a new worker `Job::LambdaSweep` reconstructs the preview
  slice once per λ across a log-spaced grid and scores each on the L-curve —
  data residual `‖A x − b‖₂` (the fidelity term, via `sim::project`) vs the
  reconstruction's isotropic TV seminorm (roughness). A floating window shows
  the per-λ montage over the L-curve; the max-distance-to-chord corner is the
  suggested λ, a click picks any point, and "Use selected λ" writes it to
  `reg_par[0]`. The guide is the L-curve corner, not a sharpness auto-pick:
  sharpness falls monotonically with λ and real data has no ground truth
  (`docs/BENCHMARKS.md` §10), so the choice stays the user's. Verified finite
  and λ-varying on both CPU and the CUDA device-resident 1-slice path.
- **GUI design document** (`docs/GUI.md`) — design for a `tomoxide-gui`
  desktop application built on rsplot (egui + wgpu) and rsdm (EPICS PVA):
  offline workflow (dataset browsing, single-slice tune loop with A/B
  compare, center finding with a `write_center` sweep montage, subprocess
  full-volume runs, output browsing) plus a tomostream-style live streaming
  mode, with the prioritized list of library additions it requires.

### Added

- **`ext_pad` — truncated-projection support extension for iterative
  methods.** Real samples routinely overhang the field of view, so the
  projections don't end at zero; an iterative forward model whose support is
  the detector-width grid then dumps that inconsistency into a huge FOV-edge
  ring and background offset that swamp the (intact) interior — on real
  800-wide data a 10-iteration CGLS correlated only 0.56 with fbp full-frame
  while agreeing 0.99 in the interior. With `ReconParams::ext_pad` (CLI
  `--ext_pad`, config `ext_pad`, GUI Tune "extend FOV" — on by default in the
  GUI) the sinogram is edge-replicate extended by `ncols/4` per side, the
  solve runs on the wider grid, and the central crop is returned; the wrapper
  sits above the backend dispatch so CPU/CUDA/wgpu see the identical extended
  problem. Real-data result: CGLS-10 full-frame correlation with fbp 0.56 →
  0.996, interior display contrast restored to fbp's level. Off by default in
  the library (tomopy-parity semantics unchanged; ~2.25× cost per iteration).

### Changed

- **Analytic reconstructions now emit the physical μ** — the shared
  `make_fbp_filter` base ramp is the physical `|ω|` inversion filter (peak
  `0.5` at Nyquist) instead of tomopy/tomocupy's doubled ramp (peak `1`), and
  `recon::gridrec`'s `ramp_scale` drops its matching empirical `×2`. Every
  analytic method (FBP, linerec, fourierrec, lprec, gridrec, on all backends)
  therefore reconstructs the attenuation μ per pixel-unit rather than `2×μ` —
  the same scale the iterative solvers converge to, so fbp→iterative
  warm-starts are now scale-consistent. **All analytic output amplitudes are
  halved**; downstream code that hard-coded the old scale (rescale windows,
  8/16-bit export ranges) must adjust. Cross-method and cross-backend ratios
  are unchanged (both sides halve). Pinned by `tests/analytic_amplitude.rs` (a
  unit disk reconstructs to core mean ≈ 1.0). This is a deliberate departure
  from both upstreams, whose absolute analytic amplitude is itself
  convention-dependent (tomopy gridrec ≈ 1.16×μ, tomocupy ≈ 4/π×μ).
- **Iterative reconstructions now converge to the physical μ** — the
  forward/back-projector pair used by the iterative solvers is the plain
  line-integral Radon transform `W` and its pure adjoint `Wᵀ` on every
  backend (CPU, CUDA, wgpu); the `π/nproj` FBP angular-quadrature weight
  previously baked into both operators is now passed by the *analytic* FBP
  call sites only, where it belongs. A converged SIRT/CGLS/MLEM/… solve of
  `W x = p` therefore lands on the attenuation per pixel-unit (pinned by the
  new `tests/iterative_amplitude.rs` against an analytic disk sinogram)
  instead of `(nproj/π)·μ` — e.g. ≈ 143× smaller at 450 projections —
  matching ART/BART, which always solved the ungained ray equations. Iterate
  trajectories are unchanged up to that overall scale for the self-scaling
  methods (SIRT/CGLS/MLEM/OSEM/PML/OSPML); for `grad`/`tikh`/`tv` the fixed
  step and regularization now act on the physical scale, so hand-tuned
  `reg_par` values from before may need retuning. The grad/tv host and CUDA
  gain-compensation machinery (`adj_scale`/`fwd_gain_inv`) is deleted.
  Analytic (FBP/gridrec/…) outputs are unchanged.
- **GUI preview autoscale is percentile-robust** — image colormaps scale to
  the 0.5–99.5 % range instead of the absolute min/max, so a handful of
  extreme pixels (e.g. the FOV-edge ring iterative methods produce on
  truncated-FOV data) no longer own the whole gray range and flatten the
  interior structure.
- **`sift-center` is pure Rust** — `find_center_sift` now runs on the
  `lowe-sift` crate instead of the `opencv` binding, dropping the system
  OpenCV + clang build requirement entirely. The uint8 normalization stays
  bit-exact vs numpy; the SIFT stage is an independent implementation of
  Lowe's paper, so recovered shifts land within ~0.034 px and the center
  within 0.008 px of the cv2 golden (tolerances in `sift_center_parity`
  updated from float-noise to algorithmic bounds). The feature now needs
  rustc ≥ 1.92 (above the 1.82 MSRV, which is unchanged for default builds).
- **`tomoxide-gui` builds with `sift-center` on by default** (alongside
  `cuda`), so the Center screen's SIFT method is always available with no
  extra system packages. A feature-gated smoke test pins the SIFT center
  call chain end-to-end.
- **HDF5/TIFF writers are zero-copy** — `H5Writer`/`TiffWriter` handed each
  chunk through an elementwise gather copy before writing; a standard C-layout
  chunk (what every driver produces) is now passed straight to the write call
  (`as_slice`), with the gather kept only as a non-contiguous fallback. The
  gather was the H5 writer's dominant cost (~2× the raw file write at 512³).
- **The HDF5 reconstruction output is finalized without `fsync`** — new
  `VolumeWriter::finalize` hook (called once by every driver on the success
  path); `H5Writer` implements it with rust-hdf5 0.3.1's `close_no_sync`
  (complete, valid HDF5; durability left to OS page-cache writeback, matching
  the TIFF/Zarr writers). Dropping the writer without `finalize` (error paths)
  still closes durably. Also removes the H5 writer's per-chunk `flush()`
  (a documented no-op in rust-hdf5) and its stale "durable partial output"
  doc claim. Combined effect on a 512³ fbp streaming recon (1 GPU): h5 output
  1.61 s → 0.84 s, on par with tiff (0.83 s), bit-identical output.
  rust-hdf5 0.3.2 supplies the second half of that win: its `create` no longer
  `ftruncate`s a brand-new empty file — that truncate armed ext4
  `auto_da_alloc`, whose implicit writeback inside the final `close(2)`
  (~325 ms at 512³) silently defeated `close_no_sync`.
- **The HDF5 writer unlinks a stale output before creating** — re-running a
  reconstruction over an existing `.h5` output now lands on a fresh inode
  instead of truncating the old file, so the overwrite rerun no longer pays
  the `auto_da_alloc` writeback either (was +0.44 s end-to-end at 512³). The
  unlink trades away rust-hdf5's lock-before-truncate protection for this one
  regenerable output file.
- **The Zarr writer emits `<f4` chunk bytes zero-copy** on little-endian
  targets (bytemuck safe Pod cast — bytemuck core is now an unconditional
  dependency, its `derive` feature still gated behind `gpu-wgpu`); the
  per-element `to_le_bytes` gather remains only for big-endian targets and
  non-contiguous callers.

### Fixed

- **CUDA analytic reconstruction of a single slice was silently all-zero**
  (and an odd Fourierrec slice count a hard error). The z-bilinear
  back-projection kernel samples slice pairs, so it needs a ≥2-slice batch,
  and `cfunc_fourierrec` packs slice pairs, so it needs an even one — but a
  1-slice job (GUI preview, `recon --start_row R --end_row R+1`) built the
  streaming handle at capacity 1 and the one-shot path handed the kernels the
  raw count. Both now pad the batch with zero rows up to the kernel domain
  (≥2, even for Fourierrec) and drop the pad rows from the output, reusing
  the existing partial-chunk machinery; `FourierReconstruct::reconstruct`
  likewise zero-pads an odd stack instead of erroring. Multi-slice outputs
  are unchanged (single-row CLI recon is bit-identical to the same row of a
  multi-row run).
- **CUDA iterative reconstruction of a single slice was garbage** (the same
  batch-domain family as the analytic fix above, via the other kernel pair):
  the device-resident solvers and the `FilteredBackproject`/`ForwardProject`
  wrappers share the z-bilinear projection kernels, so a 1-slice problem
  forward-projected to zero and the solve iterated on nothing — a GUI Tune
  preview of sirt/tv showed garbage. `IterativeReconstruct::solve` and both
  wrappers now duplicate the slice into a 2-slice problem (exact: the z-interp
  weights sum to 1 on identical rows, and EM ratios stay finite where zero-pad
  rows would 0/0) and drop the duplicate; the 1-slice solve equals the same
  slice of a multi-slice solve.
- **fourierrec output was uniformly π·nd² smaller than every other method**
  (read as "all zeros" on real data — ~10⁻⁸ at nd = 800) on all three
  backends: the deapodization missed the Δθ = π/nang angular quadrature
  weight and compensated the inverse-FFT normalization against the wrong
  reference amplitude. Invisible to every parity test because they compare
  Pearson-style (scale-invariant) or fourierrec-to-fourierrec; the best-fit
  fbp/fourierrec amplitude is now pinned ≈1 by a regression test. Host
  (`phi_amp = π·nd²/nang`), CUDA (`divphi` ×π/4 over the unnormalized cuFFT
  inverse), and wgpu (deapodize `norm = π/4`) all land on the unified
  fbp/tomopy scale; cross-backend ratios are unchanged.
- **gridrec disagreed with fbp/fourierrec on real data and sat on an
  arbitrary amplitude.** Three defects in one method: (1) its output was
  never masked to the detector-width disk, so gridding leakage outside the
  field of view dominated the frame (corr vs fbp 0.36 on real 800-wide data
  while agreeing 0.97 inside a 0.9-radius disk); (2) its radial FFT was
  zero-padded, so the nonzero borders of real (truncated-FOV/absorbance)
  projections became a hard step that rang across the FOV-edge annulus — it
  now edge-replicates the padding exactly like `FbpFilter::apply`; (3) its
  ramp weight and deapodization were unnormalized (the Kaiser–Bessel pair's
  W/I₀(β) constant was dropped and no polar density compensation applied),
  leaving a size-dependent scale (~2600× below fbp at n=128) — samples now
  carry `2π·|ρ|/nang` and the true KB constant, landing on the unified
  fbp/tomopy amplitude. Pinned by amplitude and truncated-projection
  regression tests; real 800-wide data now: gridrec↔fourierrec corr 0.992,
  gridrec↔ramp-fbp corr 0.963, scales within 3 %.
- **`recon --start_row/--end_row` was silently ignored by the whole-volume
  paths** (algorithms without a streaming handle — gridrec and the iterative
  set, everything on CPU/wgpu — plus `--algorithm` chains): a 1-row request
  read and wrote all rows. Both whole-volume branches now read only the
  requested detector-row band and write it at its global slice offset
  (matching the streaming/shard semantics); an explicit row range under
  laminography is rejected (the tilt couples all rows) instead of dropped.

### Documentation

- **`docs/BENCHMARKS.md` §10 — FBP vs iterative accuracy against a known-truth
  phantom.** Settles whether FBP's sharper *look* is accuracy or contrast using a
  synthetic Shepp–Logan phantom (piecewise-const + a TV-adversarial textured
  variant), inverse-crime-mitigated (generate at 2×, bin detector, recon at 1×),
  with a transmission-Poisson noise sweep. Finding: a properly-regularised
  iterative recon (TV, λ tuned to the noise) is closest to truth in every regime
  (≈ halves FBP NRMSE at 450 views), FBP is the noise-robust floor whose extra
  detail is contrast not accuracy, and unregularised fixed-iter CGLS is best at
  high SNR but worse than FBP under noise. Also documents that real-data dense
  references are method-dependent (FBP vs iterative disagree at r ≈ 0.73–0.81),
  qualifying the §1 quality-proxy caveat.

## [0.5.1] - 2026-07-02

### Changed

- **HDF5 reads are now rayon-parallel** (rust-hdf5 0.3.0 with the `parallel`
  feature: parallel chunk decode — deflate inflate + chunk gather). Read sits on
  the critical path of the streaming reconstruction (each row-chunk re-decodes
  the whole projection-chunked dataset), so this is a large end-to-end win. On a
  1200×512×512 `fbp` streaming reconstruction (1 GPU): gzip-chunked input
  73.5 s → 4.3 s (**17×**), uncompressed-chunked 9.5 s → 3.1 s (**3.1×**);
  reconstruction output is byte-for-byte identical (the decode is deterministic).

## [0.5.0] - 2026-07-02

Headline: the **wgpu (portable GPU) backend becomes device-resident end to end**,
closing most of the gap to CUDA — analytic recon, streaming, SIRT and the
gridding recons now keep their data on the GPU across the pipeline, and the
scatter kernels use native `f32` atomics (wgpu 30). The workspace is also now
**self-contained** (all dependencies resolve from crates.io) and gains
**CI on every branch push** across Linux, Windows and macOS.

### Added

- **CGLS reconstruction (`--algorithm cgls`).** Conjugate-gradient least squares
  (the standard algorithm; recurrence parity-checked against ASTRA's
  `CglsAlgorithm` but implemented independently — ASTRA is GPL-3.0, no ASTRA code
  is used): a Krylov solver of the same `‖Ax − b‖²` normal equations as SIRT/GRAD
  but with the optimal step and conjugate directions, so it reaches a given
  residual in far fewer iterations (≈4–30× vs SIRT). Runs on every backend via
  the generic solver, plus a CUDA device-resident fast path (per-slice dot/axpy
  kernels; one upload / one download across all iterations). Parameter-free;
  supports warm-start chaining. No built-in regularization, so it needs early
  stopping on ill-posed data.
- **Per-stage iteration budgets in algorithm chains.** An iterative stage in a
  `--algorithm` chain can carry a `:iters` suffix
  (e.g. `--algorithm fbp,sirt:30,tv:10`); stages without one fall back to
  `--num_iter`. Analytic stages reject the suffix. Lets a chain spend, say, 30
  SIRT iterations then 10 TV iterations in one run — previously every stage shared
  a single `--num_iter`.
- **Continuous integration (GitHub Actions).** Runs on every branch push and
  every pull request: `rustfmt`, then a per-platform matrix — Linux/x86_64,
  Windows/x86_64, macOS/arm64 — each running `clippy -D warnings`, the test
  suite and doctests on the default (CPU) build plus a `gpu-wgpu` compile-check,
  and a Linux job that type-checks the CUDA FFI bindings without an nvcc toolkit.

### Changed

- **wgpu backend upgraded to wgpu 30** (from 23). Enables `SHADER_FLOAT32_ATOMIC`
  (Vulkan `VK_EXT_shader_atomic_float`); devices without it fall back to the
  portable compare-exchange emulation automatically.
- **wgpu reconstruction is now device-resident.** A fused analytic path keeps the
  filtered sinogram on-GPU (fbp/linerec/fourierrec); device-resident streaming
  reconstructs chunk-by-chunk (fbp/linerec/fourierrec and lprec, the latter
  caching its log-polar grids across chunks); SIRT keeps volume/sinogram resident
  across iterations; the FBP filter and the fourierrec/lprec gridding run on the
  GPU. The scatter kernels (forward projection, fourierrec gather/wrap, lprec
  gather) use native `f32` `atomicAdd`, replacing the CAS-emulation penalty —
  forward projection ~6.6× and SIRT ~6.4× faster (same-build A/B). Net effect:
  fbp/linerec reach CUDA parity, SIRT and lprec beat CUDA on this hardware.
- **Shared host precompute sped up.** lprec precomputes its FFTs on the CPU
  (rustfft) instead of a GPU round-trip (wgpu and CUDA), `build_grids` coordinate
  loops are parallelised with rayon, and the CPU `minus_log` prep is parallelised
  across the projection volume.
- **`xraylib` (the optional `beam-hardening` dependency) is now sourced from
  crates.io** instead of an out-of-repo path dependency, so a fresh clone / CI
  resolves the workspace without a sibling checkout. Local development against a
  sibling checkout can override via `[patch.crates-io]`.

### Fixed

- **wgpu forward projection** now applies the `π/nproj` adjoint gain, so the
  `{A, Aᵀ}` pair is matched — fixes `forward_project` output scale and the
  iterative solvers built on it (SIRT).
- **stripe TI block-size division** uses `checked_div` (satisfies
  `clippy::manual_checked_ops`, new on stable Rust 1.96).
- **HDF5 test fixtures** were swallowed by the repo-wide `*.h5` gitignore and
  never committed; they are now tracked so the test suite runs on a fresh clone.

## [0.4.0] - 2026-07-01

Two headline themes. First, the **full iterative reconstruction suite now runs on
the GPU**, device-resident (one upload / one download across all iterations).
Second, a **cross-backend convention unification**: CUDA analytic reconstruction
now matches the **CPU/wgpu (tomopy) convention** in both orientation and
amplitude, replacing 0.3.0's deliberate CUDA-matches-tomocupy parity. The CLI
also gains the full preprocessing / iterative / filter composition surface and a
live TOML config.

> **Behaviour changes — read before upgrading.** CUDA analytic output changes
> *orientation* (the tomocupy vertical flip is removed) and *amplitude* (now
> tomopy scale, not tomocupy's) relative to 0.3.0. If you depended on CUDA output
> matching tomocupy, this is a breaking change.

### Added

- **GPU iterative reconstruction suite (device-resident).** `ForwardProject for
  CudaBackend` (an exact adjoint of the `cfunc_linerec` back-projector) unlocks
  tomopy's iterative family on CUDA via the backend-generic solvers. `sirt`,
  `mlem`, `osem`, `ospml_hybrid`/`ospml_quad`, `pml_hybrid`/`pml_quad`, `grad`,
  `tikh`, and `tv` keep the volume and sinogram resident on the device across all
  iterations (H2D once, D2H once, fused per-iteration kernels), 1.3–11.4× faster
  than a per-iteration CUDA loop and 51–95× faster than CPU at 512²; output
  matches the host solvers. `art`/`bart` run on CUDA via shared row-action
  geometry, bit-identical to CPU.
- **Warm-start / algorithm chaining.** `ReconParams.init` seeds a solver from a
  prior volume, so an analytic result can warm-start an iterative refinement
  (e.g. `fbp` → `sirt` converges in fewer iterations). Available across the
  iterative suite on both the host and the CUDA device-resident path.
- **CLI preprocessing / iterative / filter knobs + live config.** `recon` and
  `recon_steps` gain `--filter`, `--remove_stripe`, `--retrieve_phase` (with the
  phase physics flags), `--num_iter`, `--reg_par`, and the per-method stripe/phase
  parameters (`--fw_*`, `--ti_*`, `--sf_size`, `--vo_*`). `--config` (a
  `tomoxide init` TOML) now actually drives reconstruction, with precedence
  `flag > config > default`. `--algorithm a,b` chains stages (warm-start) on the
  whole-volume path.

### Changed

- **CUDA analytic orientation → CPU/tomopy.** The tomocupy y-flip is removed from
  `cfunc_linerec` (back-projection storage index) and `cfunc_fourierrec` (a clean
  output-row flip in `divphi`), so CUDA emits the CPU/wgpu handedness. Back- and
  forward-projectors flip together, so they remain a discrete transpose.
- **CUDA analytic scale → CPU/tomopy.** The `cfunc_linerec` back-projection
  constant `4/nproj` (tomocupy) becomes `π/nproj` (tomopy); the CUDA-only `½` FBP
  filter gain in `build_filter_w` is removed; the CUDA `fourierrec` divides its
  unnormalized cuFFT inverse by `(2n)²` to match the CPU's normalized inverse FFT.
  Net: `cuda/cpu ≈ 1` for `fbp`/`linerec`/`fourierrec`/`lprec`.
- **CPU forward projector is now a true adjoint.** `sim::project` is scaled by
  `π/nproj` so the CPU `{A, Aᵀ}` pair is symmetric at one scale (matching the CUDA
  pair), keeping the iterative solvers well-posed cross-backend. The fixed-step
  `grad`/`tv` solvers gain-normalize the data residual (`nproj/π`) so their
  conditioning is unchanged by the forward-scale change. **`sim::project` output
  values change by `π/nproj`.**

### Not changed (documented exceptions)

- **Laminography is excluded from the unification.** The CUDA lamino path
  (`cfunc_linerec` tilted back-projector) and the CPU `recon::lamino` path (a USFFT
  algorithm) are *different reconstruction algorithms* with different filter
  frameworks, so they are not scale-comparable (measured `cuda/cpu ≈ −0.89`, a sign
  flip plus a filter-gain difference). Each is validated against its own reference
  (CUDA vs tomocupy, CPU vs wgpu); both stay y-flipped, consistently. Do not
  warm-start one lamino backend from the other.
- **`gridrec`** is backend-agnostic (`recon::gridrec` over the `Fft` capability),
  already identical across backends — unaffected.

### Fixed

- **CPU `osem`/`ospml`/`pml` crashed on multi-slice reconstruction.** Their
  subset builder (and the CPU back-projector) indexed with `select(Axis(1))`,
  which is non-contiguous for any `nz > 1`; both now take standard-layout arrays,
  so these methods work for real multi-slice volumes.
- **`tomoxide init` template serialization.** The phase-physics config fields are
  now `f64`, so the template writes clean decimals (`pixel_size = 0.0001`) instead
  of f32→f64 promotion noise (`0.00009999999747…`).

### Removed

- **`docs/ROADMAP.md`.** Superseded by this changelog and the per-release notes;
  all references were removed.

### Documentation

- Rewrote the README to the working v0.4.0 state: accurate two-crate layout,
  feature-gated build instructions, and a detailed command-line usage section
  (all subcommands, options, config precedence, chaining, multi-GPU, examples).
- Added an iterative-algorithm selection guide and a chaining (warm-start)
  section to `docs/ALGORITHMS.md`, and documented the convention unification
  across `docs/ARCHITECTURE.md` and `docs/ALGORITHMS.md`.

## [0.3.0] - 2026-06-30

A filter correctness / convention release. The CUDA backend now matches
tomocupy's analytic reconstruction in **absolute amplitude** (0.2.0's CUDA
analytic output was 2× too large), the **default FBP filter switches to
`parzen`** to match tomocupy, and the CUDA filter ramp is ported to tomocupy's
exact degree-12 quadrature *shape* (not just its scale). Also adds GPU
laminography.

> **Behaviour changes — read before upgrading.** Both the default-filter switch
> and the CUDA amplitude halving change reconstruction *values* relative to
> 0.2.0. See **Changed** below for how to restore the old behaviour.

### Added

- **GPU laminography.** `recon --lamino_angle` runs the analytic linerec path
  with a tilted rotation axis on CUDA (port of tomocupy's scalar-`phi` linerec),
  verified against tomocupy on real leaf data (Pearson 0.99997).
- **tomocupy `_wint` quadrature ramp** (`backend::wint_ramp`) — a faithful port
  of tomocupy's degree-12 Newton–Cotes interpolatory quadrature (inverse
  Vandermonde weights over overlapping order-point windows + the 40-sample
  endpoint correction), so the CUDA analytic filter reproduces tomocupy's ramp
  *shape* bit-for-bit, closing a ~1% straight-line-ramp gap near DC/Nyquist.
- **`backend::RampShape`** — selects the base ramp per backend (`Linear` =
  tomopy for CPU/wgpu, `Wint` = tomocupy for CUDA).

### Changed

- **Default FBP filter is now `parzen`** (was `ramp`), matching tomocupy's
  default. Reconstructions that used the default filter will be smoother than
  under 0.2.0; set `filter_name = FilterName::Ramp` (library) to restore the
  sharp ramp.
- **CUDA analytic output amplitude halved to match tomocupy.** `build_filter_w`
  used `1.0/pad`, making every CUDA analytic method
  (fbp / linerec / fourierrec / lprec / laminography, f32 + fp16) exactly 2×
  tomocupy. It now uses `0.5/pad`: CUDA matches **tomocupy** in absolute
  amplitude while the CPU/wgpu path still matches **tomopy**. The documented
  CUDA↔CPU convention scales become `2/π` (fbp/linerec), `≈2·n²` (fourierrec),
  `½` (lprec); gridrec stays `1`.
- **Per-backend filter ramp shape.** The base ramp is no longer shared between
  backends: CPU/wgpu build tomopy's linear ramp, CUDA builds tomocupy's `_wint`
  quadrature ramp. Apodization, padding, the `≥0` clamp, DC doubling and the
  symmetric FFT layout remain shared in `make_fbp_filter`; all tomocupy-specific
  filter behaviour (the `½` gain and the `_wint` shape) now lives on the CUDA
  side.
- **API:** `backend::make_fbp_filter` gained a `RampShape` argument.

### Fixed

- `docs/ARCHITECTURE.md` §4.1: lprec's CUDA/CPU amplitude-scale row corrected
  `1` → `½` (stale since the `½` normalization landed; the parity test already
  undoes the `½`).

## [0.2.0] - 2026-06-30

This release turns the CUDA backend into a full streaming, multi-GPU
reconstruction engine that beats tomocupy end-to-end on every analytic method,
adds half-precision (fp16) and on-device stripe removal, makes the portable
wgpu backend work at realistic volume sizes, and consolidates the workspace into
a single library crate.

### Added

- **New algorithms / preprocessing**
  - Vector tomography reconstruction (port of tomopy `vector.c`), bit-exact vs
    the reference.
  - Beam-hardening correction backed by xraylib (`beam-hardening` feature).
  - `find_center_sift` via OpenCV (`sift-center` feature).
  - Final two deferred preprocessing paths: `stripe_ti` with `nblock > 0`, and
    median-based `normalize`.

- **CUDA backend**
  - GPU FBP back-projection (`cfunc_linerec`), Fourier reconstruction
    (`cfunc_fourierrec`), and the on-device FBP filter (`cfunc_filter`) — the
    full analytic FBP/fourierrec path runs on-device with no per-stage host
    copies.
  - cuFFT-backed `Fft` capability, unlocking gridrec, lprec, and phase
    retrieval on the GPU.
  - Multi-GPU per-slice reconstruction (device-pinned pools) and multi-GPU
    fused analytic reconstruction (Fbp/Linerec).
  - Memory-aware streaming to lift the large-volume GPU ceiling, with an async
    double-buffered H2D∥compute∥D2H pipeline for the fused Fbp/Linerec path.
  - Half-precision (fp16) analytic reconstruction path, including out-of-core
    fp16 Fbp/Linerec via a tiled async pipeline and device-resident fp16
    fourierrec streaming.
  - Device-resident streaming reconstructors for fourierrec and lprec (one
    upload / one download per chunk; GPU gather/scatter/prefilter for lprec).
  - On-device stripe removal in the streaming raw path: Titarenko,
    Fourier-Wavelet, and Vo all-stripe.

- **CLI**
  - `--dtype float32|float16` flag for `recon` / `recon_steps`.
  - `--save-format` and a per-chunk `VolumeWriter::reserve` contract.
  - `tune_chunk` subcommand to empirically pick the best-fitting pipeline chunk.
  - Multi-GPU z-shard fan-out for streaming `recon` (uses all GPUs).
  - Auto-pipelined GPU recon for analytic methods.

- **Pipeline / IO**
  - Out-of-core streaming reconstruction (`read_chunk`, `ReconSteps::run`) and a
    pipelined read‖compute‖write variant.
  - TIFF writer that streams per-chunk volumes by global index.

- **Tests / docs**
  - Cross-backend parity test for the tomocupy output convention
    (`tests/cuda_cpu_convention_parity.rs`) and `docs/ARCHITECTURE.md` §4.1
    documenting the CUDA analytic orientation/scale convention.
  - wgpu dispatch-overflow regression test.

### Changed

- Consolidated the nine library crates into a single `tomoxide` crate.
- Parallelized FFT-based reconstruction on the CPU (bit-exact), with
  backend-owned per-slice scheduling via `Fft::for_each_slice`.
- CUDA performance work: thread-local cuFFT plan cache + per-thread default
  stream; cached cos/sin(theta) in shared memory; hardware-texture
  back-projection for the fp16 path; sliding-window Vo median filter; pinned-host
  D2H for streaming downloads; lprec log-polar FFT switched from C2C to in-place
  R2C/C2R (2× faster, half the memory); recycled output volume buffers across
  streaming chunks; HDF5 chunks read into pinned host buffers for direct-DMA
  H2D.
- Bumped `rust-hdf5` to 0.2.27 for coalesced hyperslab reads.

### Fixed

- **wgpu**: fold the 1-D dispatch into a 2-D grid to clear the
  65535-workgroup-per-dimension cap, and request the adapter's real limits
  instead of the WebGL downlevel defaults — wgpu now reconstructs
  512²/1024²/2048² volumes.
- **CUDA**: never hand `cfunc_linerec` a <2-slice z-chunk (the fused path
  returned zeros); z-tile the composed FBP filter to lift the lprec large-volume
  ceiling; bound the per-slice pool to the in-flight cap so cuFFT plans cannot
  exhaust VRAM; harden vendored `cfunc_filter`/`cfunc_fourierrec` against OOM
  (no more SIGSEGV).
- **IO**: guarantee `Tomo::to_layout` yields a C-contiguous array; fix
  `TiffWriter::write_chunk` underflow on an inverted range.
- **recon**: cfg-gate `LP_NSPAN` to the `cuda` feature to clear a dead-code
  warning.

## [0.1.0] - 2026-06-25

Initial release: tri-backend (CPU / CUDA / wgpu) tomographic reconstruction
toolkit porting tomopy and tomocupy, with the CPU `libtomo` algorithm set and
the first CUDA FBP back-projection.

[Unreleased]: https://github.com/physwkim/tomoxide/compare/v0.17.0...HEAD
[0.17.0]: https://github.com/physwkim/tomoxide/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/physwkim/tomoxide/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/physwkim/tomoxide/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/physwkim/tomoxide/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/physwkim/tomoxide/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/physwkim/tomoxide/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/physwkim/tomoxide/compare/v0.10.3...v0.11.0
[0.10.3]: https://github.com/physwkim/tomoxide/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/physwkim/tomoxide/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/physwkim/tomoxide/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/physwkim/tomoxide/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/physwkim/tomoxide/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/physwkim/tomoxide/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/physwkim/tomoxide/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/physwkim/tomoxide/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/physwkim/tomoxide/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/physwkim/tomoxide/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/physwkim/tomoxide/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/physwkim/tomoxide/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/physwkim/tomoxide/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/physwkim/tomoxide/releases/tag/v0.1.0
