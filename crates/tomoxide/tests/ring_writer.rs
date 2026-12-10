//! `RingParams`/`RingWriter` — ring removal as a reconstruction option.
//!
//! `ring_parity.rs` holds the filter itself to tomopy. These hold what the
//! option adds: that the filter is centred where a reconstruction puts the
//! rotation axis, and that the writer filters what passes through it.

use ndarray::Array3;
use tomoxide::data::{Layout, Tomo};
use tomoxide::io::{InMemoryWriter, VolumeWriter};
use tomoxide::recon::recon;
use tomoxide::recon::ring::{remove_ring, RingIntMode, RingParams, RingWriter};
use tomoxide::{Algorithm, Angles, Center, CpuBackend, Geometry, ReconParams, Volume};

const N: usize = 128;
const NANG: usize = 360;
const RADIUS: f32 = 0.25 * N as f32;
/// A detector centre well off the midline: the reconstruction still puts the
/// axis on pixel N/2, which is where the filter must look for it.
const CENTER: f32 = N as f32 / 2.0 + 24.0;
/// Radius of the ring the bad column draws.
const RING: usize = 12;

const PARAMS: RingParams = RingParams {
    thresh: f32::INFINITY,
    thresh_min: f32::NEG_INFINITY,
    thresh_max: f32::INFINITY,
    theta_min: 30,
    rwidth: 5,
};

/// A disk's sinogram; `bad_column` adds a miscalibrated detector column, which
/// reconstructs to a ring.
fn reconstruct(bad_column: Option<usize>) -> Volume<f32> {
    let mut s = Array3::<f32>::zeros((2, NANG, N));
    for z in 0..2 {
        for ia in 0..NANG {
            for ix in 0..N {
                let d = ix as f32 - CENTER;
                if d.abs() < RADIUS {
                    s[[z, ia, ix]] = 2.0 * (RADIUS * RADIUS - d * d).sqrt();
                }
                if bad_column == Some(ix) {
                    s[[z, ia, ix]] *= 1.05;
                }
            }
        }
    }
    let mut g = Geometry::parallel(Angles::uniform(NANG, 0.0, std::f32::consts::PI), N, 2, 1.0);
    g.center = Center::Scalar(CENTER);
    recon(
        &Tomo::new(s, Layout::Sinogram),
        &g,
        Algorithm::Fbp,
        &ReconParams::default(),
        &CpuBackend::new(),
    )
    .unwrap()
}

/// Ring amplitude left in `a`: the largest azimuthal mean of `a - clean` over
/// the one-pixel annuli about the axis. Averaging round the annulus keeps a
/// ring and cancels what is not one.
fn ring(a: &Array3<f32>, clean: &Array3<f32>) -> f32 {
    let c = N as f32 / 2.0;
    let nbin = (RADIUS - 8.0) as usize;
    let (mut sum, mut cnt) = (vec![0.0f64; nbin], vec![0u32; nbin]);
    for y in 0..N {
        for x in 0..N {
            let r = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2))
                .sqrt()
                .round() as usize;
            if (3..nbin).contains(&r) {
                sum[r] += (a[[0, y, x]] - clean[[0, y, x]]) as f64;
                cnt[r] += 1;
            }
        }
    }
    (3..nbin).fold(0.0f32, |m, r| m.max((sum[r] / cnt[r] as f64).abs() as f32))
}

#[test]
fn the_filter_removes_a_ring_from_a_reconstruction_with_an_off_centre_axis() {
    let clean = reconstruct(None);
    let ringed = reconstruct(Some(CENTER as usize + RING));
    let mut filtered = Volume::new(ringed.array.clone());
    PARAMS.apply(&mut filtered).unwrap();

    // The same filter centred on the detector's centre column instead.
    let mut misplaced = Volume::new(ringed.array.clone());
    remove_ring(
        &mut misplaced,
        CENTER,
        N as f32 / 2.0,
        PARAMS.thresh,
        PARAMS.thresh_min,
        PARAMS.thresh_max,
        PARAMS.theta_min,
        PARAMS.rwidth,
        RingIntMode::Wrap,
    )
    .unwrap();

    let before = ring(&ringed.array, &clean.array);
    let after = ring(&filtered.array, &clean.array);
    let off_axis = ring(&misplaced.array, &clean.array);
    eprintln!("ring before {before}, after {after}, centred off the axis {off_axis}");
    assert!(
        after < 0.4 * before,
        "ring not removed: {before} -> {after}"
    );
    assert!(
        after < 0.5 * off_axis,
        "the filter is no better on the axis ({after}) than off it ({off_axis})"
    );
}

#[test]
fn the_writer_passes_on_the_filtered_chunk_at_its_own_range() {
    let ringed = reconstruct(Some(CENTER as usize + RING));
    let mut want = Volume::new(ringed.array.clone());
    PARAMS.apply(&mut want).unwrap();

    let sink = InMemoryWriter::new();
    let buffer = sink.buffer();
    let mut writer = RingWriter::new(Box::new(sink), PARAMS);
    writer.reserve(4).unwrap();
    writer.write_chunk(&ringed, 2, 4).unwrap();
    writer.finalize().unwrap();

    let got = buffer.lock().unwrap().to_volume().unwrap();
    assert_eq!(got.array.slice(ndarray::s![2..4, .., ..]), want.array);
    assert!(got
        .array
        .slice(ndarray::s![0..2, .., ..])
        .iter()
        .all(|&v| v == 0.0));
}
