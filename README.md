# tomoxide

[![crates.io](https://img.shields.io/crates/v/tomoxide.svg)](https://crates.io/crates/tomoxide)
[![docs.rs](https://img.shields.io/docsrs/tomoxide)](https://docs.rs/tomoxide)
[![docs site](https://img.shields.io/badge/docs-mdBook-blue)](https://physwkim.github.io/tomoxide/)

A Rust tomographic reconstruction toolkit: the algorithms of
[tomopy](https://github.com/tomopy/tomopy) and the GPU streaming
reconstruction of [tomocupy](https://github.com/tomography/tomocupy) behind
one backend abstraction — **CPU · CUDA · wgpu** (Metal / Vulkan / DX12).

| | tomopy | tomocupy | **tomoxide** |
|---|---|---|---|
| Language | Python + C | Python + CUDA (CuPy) | **Rust** |
| Algorithms | analytic + iterative | fourierrec, lprec, linerec | both |
| GPU | partial | CUDA streaming | CUDA + portable wgpu |
| Without an NVIDIA GPU | CPU | — | CPU or wgpu |

Analytic: `fbp` `gridrec` `fourierrec` `lprec` `linerec`. Iterative: `art`
`bart` `sirt` `mlem` `osem` `ospml` `pml` `tv` `grad` `tikh` `cgls`. The CUDA
backend adds multi-GPU, fp16 and laminography; wgpu runs a portable subset.

## Paper

tomoxide and [Tomo-Pal](https://github.com/physwkim/Tomo-Pal) are described
in a manuscript submitted to the *Journal of Synchrotron Radiation*: Sugeun
Jo, Sangwoo Kim, Minho Kim, Yunseo Lee, Won Bae Kim and Jun Lim, "Tomo-Pal and
tomoxide: tomography, laminography and three-dimensional spectroscopic imaging
software with gradient-ascent wobble correction".

## Install

```sh
cargo add tomoxide          # library
cargo install tomoxide-cli  # the `tomoxide` command
```

The default build is CPU only and builds anywhere. `--features cuda` needs
the CUDA toolkit (`nvcc`); `--features gpu-wgpu` needs no NVIDIA toolkit.
From a checkout:

```sh
cargo build --release -p tomoxide-cli --features cuda   # → target/release/tomoxide
cargo nextest run --workspace
```

## Use

The input is a DXchange/HDF5 file, or another beamline's scan with
`--format <NAME>`; the output is written next to it as `<name>_rec`.

```sh
tomoxide recon scan.h5 --algorithm fbp
tomoxide --backend cuda recon scan.h5 --algorithm fbp --dtype float16 --save_format h5
tomoxide recon scan.h5 --algorithm fbp,sirt:30 --remove_stripe vo-all
tomoxide --backend cuda recon scan.h5 --algorithm linerec --lamino_angle 20 --center 512
tomoxide recon_steps scan.h5 --algorithm sirt --num_iter 50 --chunk 16
```

Every option, the config file and the formats are in
[docs/CLI.md](docs/CLI.md).

## Layout

```
crates/
  tomoxide           library: backends, reconstruction, preprocessing, I/O, pipelines
  tomoxide-cli       the `tomoxide` command
  tomoxide-gui       desktop app; outside the workspace, not published
```

## Documentation

Browsable at <https://physwkim.github.io/tomoxide/>; API reference on
[docs.rs/tomoxide](https://docs.rs/tomoxide).

- [CLI](docs/CLI.md) — commands, options, config file, examples.
- [Performance](docs/PERFORMANCE.md) — which backend for which algorithm; timings against tomocupy.
- [Benchmarks](docs/BENCHMARKS.md) — reconstruction quality and iteration behaviour on real data.
- [Architecture](docs/ARCHITECTURE.md) · [Algorithms](docs/ALGORITHMS.md) · [GUI](docs/GUI.md) · [Porting](docs/PORTING.md) · [Changelog](CHANGELOG.md)

## License

BSD-3-Clause. Derived in part from tomopy and tomocupy (both BSD-3-Clause,
UChicago Argonne LLC). See [LICENSE](LICENSE) and [docs/PORTING.md](docs/PORTING.md).
