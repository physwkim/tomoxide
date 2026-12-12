//! An analytic reconstruction weighs each projection by its share of the turn
//! (`Geometry::angle_weights`). A frame taken twice at one angle then splits
//! that angle's share and leaves the volume as it was; weighed evenly it
//! would count twice and, at 90 angles, move the volume by about 1%.

use ndarray::{concatenate, s, Array3, Axis};
use tomoxide::recon::lamino::{lamino, lamino_project};
use tomoxide::{
    recon, sim, Algorithm, Angles, Beam, Center, CpuBackend, Detector, Error, FilterName, Geometry,
    Layout, ReconParams, Tomo, Volume,
};

const N: usize = 64;
const NANG: usize = 90;

/// `sino` (sinogram layout) and `theta` with projection `k` taken again
/// right after itself.
fn twice(sino: &Tomo<f32>, theta: &[f32], k: usize) -> (Tomo<f32>, Vec<f32>) {
    let a = &sino.array;
    let array = concatenate(
        Axis(1),
        &[
            a.slice(s![.., ..=k, ..]),
            a.slice(s![.., k..k + 1, ..]),
            a.slice(s![.., k + 1.., ..]),
        ],
    )
    .unwrap();
    let mut t = theta.to_vec();
    t.insert(k + 1, theta[k]);
    (
        Tomo::new(array.as_standard_layout().into_owned(), Layout::Sinogram),
        t,
    )
}

/// ‖a − b‖ / ‖b‖.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let r: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (d / r).sqrt()
}

/// A Shepp-Logan slice stacked `nz` deep, projected at `theta` in parallel beam.
fn shepp_sino(theta: &[f32], nz: usize) -> Tomo<f32> {
    let p = sim::shepp2d(N).unwrap();
    let mut v = Array3::<f32>::zeros((nz, N, N));
    for z in 0..nz {
        v.index_axis_mut(Axis(0), z).assign(&p);
    }
    let g = Geometry::parallel(Angles(theta.to_vec()), N, nz, 1.0);
    sim::project(&Volume::new(v), &g, &CpuBackend::new())
        .unwrap()
        .as_layout(Layout::Sinogram)
        .into_owned()
}

#[test]
fn a_frame_taken_twice_leaves_every_parallel_reconstruction_as_it_was() {
    let theta = Angles::uniform(NANG, 0.0, std::f32::consts::PI).0;
    let sino = shepp_sino(&theta, 2);
    let (sino2, theta2) = twice(&sino, &theta, 30);
    let params = ReconParams {
        num_gridx: Some(N),
        filter_name: FilterName::Ramp,
        ..Default::default()
    };
    let cpu = CpuBackend::new();
    for alg in [
        Algorithm::Fbp,
        Algorithm::Linerec,
        Algorithm::Fourierrec,
        Algorithm::Gridrec,
    ] {
        let at = |s: &Tomo<f32>, t: &[f32]| {
            let g = Geometry::parallel(Angles(t.to_vec()), N, 2, 1.0);
            recon::recon(s, &g, alg, &params, &cpu).unwrap()
        };
        let (once, again) = (at(&sino, &theta), at(&sino2, &theta2));
        let e = rel(
            again.array.as_slice().unwrap(),
            once.array.as_slice().unwrap(),
        );
        assert!(
            e < 1e-5,
            "{alg:?}: a frame taken twice moved the volume by {e:.2e}"
        );
    }
}

/// The CPU USFFT laminography's amplitude is not a quadrature's (it sums the
/// frames over √nproj, not nproj), so the two volumes are compared up to a
/// scale.
#[test]
fn a_frame_taken_twice_leaves_a_laminography_reconstruction_as_it_was() {
    let (nz, rh, tilt) = (16usize, 16usize, 20.0f32);
    let theta = Angles::uniform(NANG, 0.0, 2.0 * std::f32::consts::PI).0;
    let p = sim::shepp2d(N).unwrap();
    let mut v = vec![0.0f32; rh * N * N];
    for (z, plane) in v.as_chunks_mut::<{ N * N }>().0.iter_mut().enumerate() {
        if (4..12).contains(&z) {
            plane.copy_from_slice(p.as_slice().unwrap());
        }
    }
    let cpu = CpuBackend::new();
    let proj = lamino_project(&v, &theta, tilt, N, nz, &cpu).unwrap();
    let frame = nz * N;
    let k = 30;
    let mut proj2 = proj[..(k + 1) * frame].to_vec();
    proj2.extend_from_slice(&proj[k * frame..]);
    let mut theta2 = theta.clone();
    theta2.insert(k + 1, theta[k]);
    let once = lamino(&proj, &theta, tilt, N, rh, FilterName::Ramp, &cpu).unwrap();
    let again = lamino(&proj2, &theta2, tilt, N, rh, FilterName::Ramp, &cpu).unwrap();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>();
    let scale = (dot(&again, &once) / dot(&again, &again)) as f32;
    let scaled: Vec<f32> = again.iter().map(|x| x * scale).collect();
    let e = rel(&scaled, &once);
    assert!(e < 1e-4, "a frame taken twice moved the volume by {e:.2e}");
}

/// The first step even and the later ones not: lprec reads its own grid and
/// would take them as even.
#[test]
fn lprec_refuses_angles_that_are_not_evenly_spaced() {
    let step = std::f32::consts::PI / N as f32;
    let theta: Vec<f32> = (0..N)
        .map(|k| (k as f32 + if k > 2 && k % 2 == 1 { 0.3 } else { 0.0 }) * step)
        .collect();
    let sino = shepp_sino(&theta, 1);
    let geom = Geometry {
        angles: Angles(theta),
        center: Center::Scalar(N as f32 / 2.0),
        beam: Beam::Parallel,
        detector: Detector {
            width: N,
            height: 1,
            pixel_size: 1.0,
        },
    };
    let r = recon::recon(
        &sino,
        &geom,
        Algorithm::Lprec,
        &ReconParams::default(),
        &CpuBackend::new(),
    );
    assert!(matches!(r, Err(Error::InvalidParam(m)) if m.contains("equally spaced")));
}
