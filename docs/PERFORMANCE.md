# Choosing a backend (performance)

Not every algorithm is faster on the GPU — there are two reconstruction paths
and they scale very differently:

- **Fused / device-resident path — `Fbp`, `Linerec`, `Fourierrec`, `lprec`.**
  Filtering, back-projection and — for `lprec` — the log-polar spline prefilter,
  gather/FFT/scatter all stay resident on the device (one upload, one download),
  so the GPU wins decisively. On CUDA the `recon`/`recon_steps` path streams
  these per chunk with the cuFFT plans and log-polar grids reused across chunks;
  `Fbp`, `Linerec`, `Fourierrec` and `lprec` additionally split across multiple
  GPUs.
- **Composed FFT path — `gridrec`.** Only the per-slice FFT is offloaded
  (cuFFT); the Fourier-grid build, the gather/scatter and the Cartesian
  resampling all run on the host. This is **host-gather bound**: on a strong
  multi-core CPU the GPU's FFT offload does not pay for the host gather plus the
  upload/download round-trip.

## Measured scaling by image size

Reconstruction time per backend on this machine (96-core CPU, 4× RTX 5000 Ada),
sweeping the in-plane image size at fixed depth `nz=128`. GPU columns are the
median of 5 runs (3 at 2048²) after a warmup, with the GPU clocks left dynamic
(unlocked boost — idle 210 MHz, boosting toward 3105 MHz under load), so the GPU
times carry run-to-run variance; CPU columns are clock-independent and carried
over. Times in seconds; **bold** is the fastest backend for that row.

`Fbp` (fused) — GPU wins, and the gap widens with size:

| image | CPU | 1-GPU | 4-GPU |
|---|---|---|---|
| 128²  | 0.077  | **0.008** | 0.012 |
| 256²  | 0.485  | 0.050     | **0.040** |
| 512²  | 2.876  | 0.219     | **0.200** |
| 1024² | 18.86  | 1.041     | **0.614** |
| 2048² | 164.2  | 5.681     | **2.245** |

`Fourierrec` (fused) — GPU wins ~4–8× at every size, and split over the devices
from 256² up. Its GPU columns, and `lprec`'s below, were re-measured once it
split: on one and three GPUs (the fourth ran other work), the median of three
runs' medians, on a machine shared with other jobs, so one GPU's times sit above
the earlier ones:

| image | CPU | 1-GPU | 3-GPU |
|---|---|---|---|
| 128²  | 0.103 | **0.013** | 0.014 |
| 256²  | 0.283 | 0.055     | **0.029** |
| 512²  | 0.761 | 0.244     | **0.114** |
| 1024² | 3.427 | 0.861     | **0.403** |
| 2048² | 16.59 | 4.295     | **1.167** |

`Gridrec` (composed, host-gather bound) — 4-GPU wins at every size; 1-GPU
trails the CPU only at 2048²:

| image | CPU | 1-GPU | 4-GPU |
|---|---|---|---|
| 128²  | 0.207 | 0.110 | **0.097** |
| 256²  | 0.656 | 0.414 | **0.374** |
| 512²  | 1.771 | 1.345 | **1.292** |
| 1024² | 6.867 | 4.965 | **4.434** |
| 2048² | 23.00 | 28.18 | **15.88** |

`lprec` and `Paganin` — after the device-resident log-polar rewrite, `lprec` wins
on the GPU at **every** size, including the smallest (its GPU columns re-measured
as `Fourierrec`'s). `Paganin`'s light per-projection FFT still leaves the CPU ahead
at small sizes, with multi-GPU overtaking from 1024²:

| image | lprec CPU | lprec 1-GPU | lprec 3-GPU | Paganin CPU | Paganin 1-GPU | Paganin 4-GPU |
|---|---|---|---|---|---|---|
| 128²  | 0.091 | 0.085 | **0.071** | **0.023** | 0.114 | 0.038 |
| 256²  | 0.305 | **0.260** | 0.318 | **0.089** | 0.244 | 0.090 |
| 512²  | 1.030 | 1.040 | **0.919** | **0.261** | 0.680 | 0.298 |
| 1024² | 4.516 | 3.587 | **2.761** | 1.145 | 1.511 | **0.981** |
| 2048² | 18.72 | 14.24 | **12.42** | 5.198 | 5.436 | **3.337** |

What this means in practice:

- **`Fbp`** — use the GPU; the CPU/GPU gap grows from ~6× at 128² to ~70× at
  2048² (CPU dense back-projection scales as `nd²`). 4-GPU is fastest from 256²
  up. Essential for large images.
- **`Fourierrec`** — GPU, ~4–8× over the CPU at all sizes on one device. Split
  over three, it took about half of one's time from 256² to 1024² and a quarter
  at 2048² (4.3 → 1.2 s), where one GPU completes the oversampled Fourier grid.
- **`Gridrec`** — host-gather bound, but the GPU still wins: 4-GPU is fastest at
  every size and 1-GPU beats the CPU except at 2048², where one device's
  host-core pool saturates on the gather and the CPU edges ahead.
- **`lprec`** — GPU at every size after the device-resident log-polar rewrite;
  the old per-slice-FFT overhead that lost to the CPU below 512² is gone. Split
  over three GPUs it gains less than `Fourierrec`: 1024² 3.6 → 2.8 s, 2048²
  14.2 → 12.4 s, nothing at 256².
- **`Paganin`** — CPU at small sizes, where the light per-projection FFT cannot
  amortize the GPU's per-call malloc + H2D/D2H + sync. The multi-GPU z-split
  overtakes the CPU once the work is large enough — from 1024².
- **Multi-GPU** pays off on the z-splittable paths — `Fbp` (2048² 5.7→2.2 s),
  `Gridrec` (28.2→15.9 s), `Paganin` (5.4→3.3 s), and on three GPUs
  `Fourierrec` (4.3→1.2 s) and `lprec` (14.2→12.4 s) — when the work is large.
  Laminography `Fourierrec` splits too, but through the CLI a 1800-projection
  1024² scan at 44° took ~20 s on one to three of these GPUs, and at 2048² it
  runs its host path on one device. At small sizes the per-device fixed cost
  (and splitting host cores across pools) makes 4-GPU tie or lose to 1-GPU.
  Multi-GPU also scales with depth `nz` (deeper stacks = more slices to
  spread). Select GPUs with `TOMOXIDE_CUDA_DEVICES` (comma-separated indices;
  unset = all visible, the default), or in a program per thread with
  `tomoxide::cuda::DeviceScope`, which the threads tomoxide starts for the work
  inherit and which outranks the variable.

The exact numbers are hardware-specific — a weaker CPU or a single faster GPU
shifts each crossover — but the structural reasons (fused vs host-gather bound;
per-call overhead) hold regardless. GPU columns were measured with dynamic
(unlocked boost) clocks, so they reflect real-world boost performance but carry
run-to-run variance; small times and the run-to-run-nondeterministic `Fourierrec`
carry the most ± noise. Locking the clock (`nvidia-smi -lgc <MHz>`) trades some
speed for reproducibility. Reproduce with the `bench_parallel` example (CPU /
single-GPU / all-GPU):

```sh
cargo run --release --features cuda --example bench_parallel -- cpu 1024 1024 128 1
TOMOXIDE_CUDA_DEVICES=0 cargo run --release --features cuda --example bench_parallel -- cuda 1024 1024 128 1
cargo run --release --features cuda --example bench_parallel -- cuda 1024 1024 128 1
```

## Head-to-head vs tomocupy (end-to-end wall)

Full-pipeline wall time — HDF5 read → normalize → reconstruct → TIFF write — for
the three algorithms both tools implement (`linerec`, `fourierrec`, `lprec`), on
the same synthetic DXchange file in `/dev/shm` (RAM I/O, so the comparison is
compute- not disk-bound), `nz=128`, dynamic (unlocked boost) GPU clocks. Both
tools ran under the same clock regime, so the relative comparison is fair;
absolute times carry boost-clock variance. All three fp32 tables and the fp16
table were re-measured together (best of 3 runs, sizes through 4096², 1- and
4-GPU). Times in seconds; **bold** is the faster tool in each 1-GPU / 4-GPU pair.
For nx≥2048 tomoxide multi-GPU fans one z-shard process per device (each pinned
via `CUDA_VISIBLE_DEVICES` over a quarter of the `z` rows, `--start_row/--end_row`,
wall = slowest shard) — the same shape as tomocupy 1.0.4, which is single-GPU per
process so its "4-GPU" is 4 concurrent shard processes too. Below nx=2048 tomoxide
stays single-GPU (the extra per-process CUDA init isn't worth the split), so those
"4-GPU" cells equal its 1-GPU streaming path.

`linerec` (fp32):

| image | tomoxide 1-GPU | tomocupy 1-GPU | tomoxide 4-GPU | tomocupy 4-GPU |
|---|---|---|---|---|
| 128²  | **0.41** | 1.07 | **0.51** | 1.64 |
| 256²  | **0.44** | 1.18 | **0.55** | 1.76 |
| 512²  | **0.63** | 2.20 | **0.66** | 2.71 |
| 1024² | **1.22** | 3.22 | **1.21** | 3.46 |
| 2048² | **4.28** | 6.42 | **2.53** | 4.84 |
| 4096² | **30.79** | 36.86 | **10.15** | 15.92 |

`fourierrec` (fp32):

| image | tomoxide 1-GPU | tomocupy 1-GPU | tomoxide 4-GPU | tomocupy 4-GPU |
|---|---|---|---|---|
| 128²  | **0.49** | 1.10 | **0.52** | 1.90 |
| 256²  | **0.52** | 1.70 | **0.58** | 2.40 |
| 512²  | **0.63** | 2.16 | **0.69** | 2.33 |
| 1024² | **1.05** | 3.21 | **1.14** | 3.59 |
| 2048² | **2.61** | 4.56 | **2.05** | 5.08 |
| 4096² | **9.24** | 12.56 | **4.94** | 10.58 |

`lprec` (fp32):

| image | tomoxide 1-GPU | tomocupy 1-GPU | tomoxide 4-GPU | tomocupy 4-GPU |
|---|---|---|---|---|
| 128²  | **0.52** | 1.30 | **0.53** | 2.10 |
| 256²  | **0.55** | 1.87 | **0.63** | 2.53 |
| 512²  | **0.70** | 2.33 | **0.72** | 2.87 |
| 1024² | **1.34** | 3.48 | **1.30** | 3.76 |
| 2048² | **3.14** | 5.09 | **3.46** | 5.10 |
| 4096² | **11.12** | 11.84 | **9.37** | 10.75 |

fp16 (`linerec`, `fourierrec`; tomoxide fp16 covers only the analytic paths):

| image | linerec tox/tc 1-GPU | linerec tox/tc 4-GPU | fourierrec tox/tc 1-GPU | fourierrec tox/tc 4-GPU |
|---|---|---|---|---|
| 128²  | **0.56**/1.53 | **0.52**/1.88 | **0.59**/1.59 | **0.69**/2.15 |
| 256²  | **0.57**/1.64 | **0.62**/2.39 | **0.90**/1.72 | **0.85**/2.41 |
| 512²  | **0.65**/2.02 | **0.71**/2.60 | **1.29**/2.09 | **1.30**/2.59 |
| 1024² | **1.13**/3.12 | **1.14**/3.22 | **3.20**/3.27 | **3.11**/3.23 |
| 2048² | **3.49**/6.01 | **2.23**/4.75 | **2.70**/5.41 | **1.93**/5.18 |

What this means:

- **tomoxide wins end-to-end across the whole sweep for all three algorithms, on
  both 1- and 4-GPU.** `recon` on CUDA streams per chunk (GPU normalize/transpose,
  cuFFT plans + log-polar grids reused, output volume buffers recycled across
  chunks rather than re-allocated). Two compounding wins: the compiled binary
  starts in ~0.3 s vs tomocupy's ~1.3–1.7 s Python + CuPy/context init, and the
  per-chunk GPU path keeps the device busy without a full-volume host transpose.
- **`lprec` 4096² 1-GPU is now a tomoxide win** (11.12 s vs 11.84 s). Recycling
  the per-chunk output buffer (no fresh 536 MB allocation + page-faults per chunk)
  cut ~3 s off the wall and closed tomocupy's last single-GPU lead; the crossover
  that used to sit at ~512² is gone through 4096².
- **Multi-GPU.** At nx≥2048 `recon` fans one z-shard process per GPU
  (`CUDA_VISIBLE_DEVICES`, one contiguous row range each), so the GPU compute *and*
  the HDF5 read / TIFF write parallelize across processes — the same multi-process
  shard tomocupy uses, but with the leaner per-process startup. This closed the
  4096² 4-GPU gap that the old single-device streaming left: `linerec` 30.8→10.2 s
  (vs tomocupy 15.9 s), `fourierrec` 9.3→4.9 s (vs 10.6 s), `lprec` 11.6→9.4 s
  (vs 10.8 s) — all now tomoxide wins, bit-identical to the single-GPU output
  (`fourierrec` Pearson 1.0, atomicAdd floor). Below nx=2048 the extra CUDA-init
  per shard process outweighs the split, so `recon` streams in one process
  (still ahead of tomocupy, whose 4-process Python startup is heavier), which
  divides its rows over the GPUs only when each gets enough work; a 1800 × 1024²
  scan took ~6.5 s (`fbp`) and ~6.9 s (`fourierrec`) on one to three GPUs.
- **fp16.** tomoxide wins both algorithms at every size on 1- and 4-GPU through
  2048². `fourierrec` fp16 used to be the exception (9.8 s at 2048², slower than
  its own fp32) because its half-precision path fell back to the per-chunk
  reconstructor; it now shares the device-resident streaming handle (pack →
  `cfunc_fourierrec` (f16) → unpack reusing one handle set), dropping the 2048²
  1-GPU wall to 2.70 s and beating tomocupy 5.41 s.

Caveat: this is **wall-to-wall** time. tomocupy's own internal "Reconstruction
time" (compute only, excluding Python import) is far smaller (e.g. fourierrec
256² ≈ 0.39 s), so the small/medium wins are tomoxide avoiding interpreter
startup, not a faster core loop; for very large or batched streaming jobs
tomocupy's pipeline dominates. Reproduce by generating a DXchange file with the
`make_synthetic_dxchange` example and timing `tomoxide recon` against
`tomocupy recon` on it.
