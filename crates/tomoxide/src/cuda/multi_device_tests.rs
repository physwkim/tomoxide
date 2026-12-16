//! One device against two for each job the device rule splits. Each test pins
//! `TOMOXIDE_CUDA_DEVICES` (nextest runs every test in its own process) and
//! skips with fewer than two devices.

use super::*;
use crate::{Algorithm, Angles, Beam, Center, Geometry, Layout, ReconParams, Tomo};
use ndarray::Array3;

fn two_devices() -> bool {
    let two = CudaBackend::new().is_ok() && selected_devices().len() >= 2;
    if !two {
        eprintln!("skipping: fewer than two CUDA devices");
    }
    two
}

fn on<T>(devices: &str, f: impl FnOnce() -> T) -> T {
    std::env::set_var("TOMOXIDE_CUDA_DEVICES", devices);
    let r = f();
    std::env::remove_var("TOMOXIDE_CUDA_DEVICES");
    r
}

/// Smooth projections `[nproj, rows, n]` of a few blobs turning with the angle.
fn frames(nproj: usize, rows: usize, n: usize) -> Array3<f32> {
    Array3::from_shape_fn((nproj, rows, n), |(p, r, x)| {
        let th = p as f32 * std::f32::consts::TAU / nproj as f32;
        let (z, u) = (r as f32 / rows as f32 - 0.5, x as f32 / n as f32 - 0.5);
        let blob = |ox: f32, oy: f32, oz: f32, s: f32| {
            let d = u - ox * th.cos() - oy * th.sin();
            (-(d * d + (z - oz) * (z - oz)) / (s * s)).exp()
        };
        blob(0.0, 0.0, 0.0, 0.08)
            + 0.7 * blob(0.2, -0.1, 0.1, 0.05)
            + 0.5 * blob(-0.15, 0.2, -0.2, 0.03)
    })
}

/// `max |a − b| / max |a|`.
fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let peak = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / peak
}

fn bitwise(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// Slices split over two devices. lprec's per-slice runtime does not depend on
// the slices around it, so its parts are bitwise one device's. fbp's filter
// batches the part's rows, and cuFFT rounds by batch size: the f32 FFT floor.
// fourierrec packs slice s with s + nz/2 of whatever it reconstructs at once,
// and a slice's rounding follows its partner's: one device reconstructing this
// stack in two halves, as it does when memory makes it tile, differs from the
// whole by 1.04e-5 of the peak, the same as the split (two whole runs differ
// by 2.2e-7, the atomicAdd gridding).
#[test]
fn slices_split_over_two_devices_match_one() {
    if !two_devices() {
        return;
    }
    let (nproj, nz, n) = (360, 32, 256);
    let work = nz * n * n * nproj;
    assert_eq!(
        on("0,1", || device_parts(nz, 1, work, MIN_PART_WORK)).len(),
        2
    );
    let sino = Tomo::new(frames(nproj, nz, n), Layout::Projection).to_layout(Layout::Sinogram);
    let sino = Tomo::new(sino.array.as_standard_layout().to_owned(), Layout::Sinogram);
    let theta = (0..nproj)
        .map(|p| p as f32 * std::f32::consts::PI / nproj as f32)
        .collect();
    let geom = Geometry::parallel(Angles(theta), n, nz, 1.0);
    let params = ReconParams::default();
    let recon = |devices: &str, algorithm: Algorithm| {
        on(devices, || {
            crate::recon::recon(&sino, &geom, algorithm, &params, &CudaBackend)
                .unwrap()
                .array
                .into_raw_vec_and_offset()
                .0
        })
    };
    for (algorithm, tol) in [
        (Algorithm::Lprec, 0.0),
        (Algorithm::Fbp, 2e-6),
        (Algorithm::Fourierrec, 2e-5),
    ] {
        let (one, two) = (recon("0", algorithm), recon("0,1", algorithm));
        let d = max_rel(&one, &two);
        assert!(d <= tol, "{algorithm:?}: max |Δ| {d:e} of the peak");
        if tol == 0.0 {
            assert!(
                bitwise(&one, &two),
                "{algorithm:?} is not bitwise one device's"
            );
        }
    }
}

fn lamino_geom(nproj: usize, rows: usize, n: usize) -> Geometry {
    let theta = (0..nproj)
        .map(|p| p as f32 * std::f32::consts::TAU / nproj as f32)
        .collect();
    Geometry {
        center: Center::Scalar(n as f32 / 2.0),
        beam: Beam::laminography(20.0),
        ..Geometry::parallel(Angles(theta), n, rows, 1.0)
    }
}

fn lamino(devices: &str, proj: &Tomo<f32>, geom: &Geometry, algorithm: Algorithm) -> Vec<f32> {
    on(devices, || {
        let mut vol = Vec::new();
        reconstruct_lamino_streaming(
            proj,
            geom,
            algorithm,
            &ReconParams::default(),
            None,
            None,
            &mut |z0, tile| {
                assert_eq!(z0 * proj.n_cols() * proj.n_cols(), vol.len());
                vol.extend(tile.array.iter());
                Ok(())
            },
        )
        .unwrap();
        vol
    })
}

// Laminography fourierrec split over its depth-frequency and y-frequency rows:
// stages 2 and 3 grid with atomicAdd, so two runs on one device already differ
// (3.5e-7 of the peak at 1024², 3600 angles); the split adds nothing to that,
// and 2e-6 of the peak leaves room over it.
#[test]
fn lamino_fourierrec_over_two_devices_matches_one() {
    if !two_devices() {
        return;
    }
    let (nproj, rows, n) = (2048, 256, 256);
    let rh = lamino_recon_height(rows, 20.0);
    let work = rh * n * n * nproj;
    let parts = on("0,1", || {
        device_parts(rows, 1, work, MIN_LAMINO_FOURIER_PART_WORK)
    });
    assert_eq!(parts.len(), 2);
    let proj = Tomo::new(frames(nproj, rows, n), Layout::Projection);
    let geom = lamino_geom(nproj, rows, n);
    let one = lamino("0", &proj, &geom, Algorithm::Fourierrec);
    let two = lamino("0,1", &proj, &geom, Algorithm::Fourierrec);
    assert_eq!(one.len(), rh * n * n);
    let d = max_rel(&one, &two);
    assert!(d <= 2e-6, "max |Δ| {d:e} of the peak");
}

// Laminography linerec split over its output rows: each row sums the same
// filtered angle chunks in the same order on either device.
#[test]
fn lamino_linerec_over_two_devices_matches_one_bitwise() {
    if !two_devices() {
        return;
    }
    let (nproj, rows, n) = (720, 64, 128);
    let rh = lamino_recon_height(rows, 20.0);
    assert_eq!(
        on("0,1", || device_parts(
            rh,
            1,
            rh * n * n * nproj,
            MIN_PART_WORK
        ))
        .len(),
        2
    );
    let proj = Tomo::new(frames(nproj, rows, n), Layout::Projection);
    let geom = lamino_geom(nproj, rows, n);
    let one = lamino("0", &proj, &geom, Algorithm::Linerec);
    let two = lamino("0,1", &proj, &geom, Algorithm::Linerec);
    assert!(bitwise(&one, &two));
}

// A part runs with its device as the only one selected, so nothing it calls
// splits again; an error in any part is the call's.
#[test]
fn a_part_sees_its_device_alone() {
    if !two_devices() {
        return;
    }
    let parts = [
        DevicePart {
            dev: 0,
            start: 0,
            len: 1,
        },
        DevicePart {
            dev: 1,
            start: 1,
            len: 1,
        },
    ];
    let seen = on_parts(&parts, |p| Ok((p.start, selected_devices()))).unwrap();
    assert_eq!(seen, [(0, vec![0]), (1, vec![1])]);
    assert!(selected_devices().len() >= 2);
    let failed = on_parts(&parts, |p| match p.dev {
        1 => Err(crate::error::Error::Backend("part 1".into())),
        _ => Ok(()),
    });
    assert!(failed.is_err());
}
