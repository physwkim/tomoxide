//! `tests/cuda_angle_weights.rs` on the out-of-core laminography path: the
//! filter runs angle chunk by chunk, each reading the weights from its own
//! first projection on. `TOMOXIDE_CUDA_MAX_FREE_BYTES` forces the chunks, and
//! is process-global, so this test has its own binary.

use ndarray::{concatenate, s, Array3, Axis};
use tomoxide::{
    recon, sim, Algorithm, Angles, Beam, Center, CpuBackend, CudaBackend, Detector, FilterName,
    Geometry, Layout, ReconParams, Tomo, Volume,
};

const N: usize = 64;
const NANG: usize = 90;
const NZ: usize = 8;

fn cuda() -> Option<CudaBackend> {
    match CudaBackend::new() {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            None
        }
    }
}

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

/// A Shepp-Logan slice stacked `NZ` deep, projected at `theta` in parallel beam.
fn shepp_sino(theta: &[f32]) -> Tomo<f32> {
    let p = sim::shepp2d(N).unwrap();
    let mut v = Array3::<f32>::zeros((NZ, N, N));
    for z in 0..NZ {
        v.index_axis_mut(Axis(0), z).assign(&p);
    }
    let g = Geometry::parallel(Angles(theta.to_vec()), N, NZ, 1.0);
    sim::project(&Volume::new(v), &g, &CpuBackend::new())
        .unwrap()
        .as_layout(Layout::Sinogram)
        .into_owned()
}

fn geometry(theta: Vec<f32>, beam: Beam) -> Geometry {
    Geometry {
        angles: Angles(theta),
        center: Center::Scalar(N as f32 / 2.0),
        beam,
        detector: Detector {
            width: N,
            height: NZ,
            pixel_size: 1.0,
        },
    }
}

#[test]
fn a_frame_taken_twice_leaves_a_chunked_cuda_laminography_as_it_was() {
    let Some(cuda) = cuda() else { return };
    let params = ReconParams {
        lamino_rh: Some(16),
        filter_name: FilterName::Ramp,
        ..Default::default()
    };
    let theta = Angles::uniform(NANG, 0.0, 2.0 * std::f32::consts::PI).0;
    let sino = shepp_sino(&theta);
    let (sino2, theta2) = twice(&sino, &theta, 60);
    let lam = Beam::laminography(20.0);
    let at = |s: &Tomo<f32>, t: &[f32]| {
        recon::recon(
            s,
            &geometry(t.to_vec(), lam),
            Algorithm::Linerec,
            &params,
            &cuda,
        )
        .unwrap()
    };
    let once = at(&sino, &theta);
    // 60 kB: angle chunks of 11 projections, the frame taken twice in the sixth.
    std::env::set_var("TOMOXIDE_CUDA_MAX_FREE_BYTES", "60000");
    let again = at(&sino2, &theta2);
    std::env::remove_var("TOMOXIDE_CUDA_MAX_FREE_BYTES");
    let e = rel(
        again.array.as_slice().unwrap(),
        once.array.as_slice().unwrap(),
    );
    assert!(
        e < 1e-5,
        "a frame taken twice moved the chunked volume by {e:.2e}"
    );
}
