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

fn bitwise(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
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
