//! The CUDA analytic reconstructions weigh each projection by its share of
//! the turn, as the CPU ones do (`tests/angle_weights.rs`): a frame taken twice
//! at one angle leaves the volume as it was.

use ndarray::{concatenate, s, Array3, Axis};
use tomoxide::{
    recon, sim, Algorithm, Angles, Beam, Center, CpuBackend, CudaBackend, Detector, Dtype,
    FilterName, Geometry, Layout, ReconParams, Tomo, Volume,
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

/// How far a frame taken twice moves the reconstruction of `alg` under `beam`
/// over the turn `span`, its amplitude going as `amp(nproj)`.
fn moved(
    cuda: &CudaBackend,
    alg: Algorithm,
    beam: Beam,
    span: f32,
    params: &ReconParams,
    amp: fn(usize) -> f32,
) -> f64 {
    let theta = Angles::uniform(NANG, 0.0, span).0;
    let sino = shepp_sino(&theta);
    let (sino2, theta2) = twice(&sino, &theta, 30);
    let once = recon::recon(&sino, &geometry(theta, beam), alg, params, cuda).unwrap();
    let again = recon::recon(&sino2, &geometry(theta2, beam), alg, params, cuda).unwrap();
    let k = amp(NANG) / amp(NANG + 1);
    let again: Vec<f32> = again.array.iter().map(|v| v * k).collect();
    rel(&again, once.array.as_slice().unwrap())
}

/// A quadrature's amplitude, which the frame count does not change.
fn quadrature(_: usize) -> f32 {
    1.0
}

/// The USFFT laminography's, which sums the frames over √nproj, not nproj.
fn usfft(nproj: usize) -> f32 {
    (nproj as f32).sqrt()
}

#[test]
fn a_frame_taken_twice_leaves_every_cuda_parallel_reconstruction_as_it_was() {
    let Some(cuda) = cuda() else { return };
    let params = ReconParams {
        num_gridx: Some(N),
        filter_name: FilterName::Ramp,
        ..Default::default()
    };
    let pi = std::f32::consts::PI;
    for alg in [Algorithm::Fbp, Algorithm::Linerec, Algorithm::Fourierrec] {
        let e = moved(&cuda, alg, Beam::Parallel, pi, &params, quadrature);
        assert!(
            e < 1e-5,
            "{alg:?}: a frame taken twice moved the volume by {e:.2e}"
        );
    }
    // Half precision: unweighed, the frame would move it by ~3e-2.
    let half = ReconParams {
        dtype: Dtype::F16,
        ..params
    };
    for alg in [Algorithm::Fbp, Algorithm::Fourierrec] {
        let e = moved(&cuda, alg, Beam::Parallel, pi, &half, quadrature);
        assert!(
            e < 3e-3,
            "{alg:?} f16: a frame taken twice moved the volume by {e:.2e}"
        );
    }
}

/// Against the CPU's volume at 180°, fbp and linerec are ~1e-6 apart and
/// fourierrec, gridded differently, ~4e-2: a longer scan adds nothing.
#[test]
fn cuda_weighs_a_scan_past_a_half_turn_as_the_cpu_does() {
    let Some(cuda) = cuda() else { return };
    let params = ReconParams {
        num_gridx: Some(N),
        filter_name: FilterName::Ramp,
        ..Default::default()
    };
    for alg in [Algorithm::Fbp, Algorithm::Linerec, Algorithm::Fourierrec] {
        let apart = |span: f32| {
            let theta = Angles::uniform((span / 2.0) as usize, 0.0, span.to_radians()).0;
            let sino = shepp_sino(&theta);
            let g = geometry(theta, Beam::Parallel);
            let on_cpu = recon::recon(&sino, &g, alg, &params, &CpuBackend::new()).unwrap();
            let on_cuda = recon::recon(&sino, &g, alg, &params, &cuda).unwrap();
            rel(
                on_cuda.array.as_slice().unwrap(),
                on_cpu.array.as_slice().unwrap(),
            )
        };
        let half = apart(180.0);
        for span in [181.0, 200.0, 211.0, 270.0, 360.0] {
            let e = apart(span);
            assert!(
                e < 1.1 * half + 1e-6,
                "{alg:?} over {span}: CUDA {e:.2e} from the CPU, {half:.2e} at 180"
            );
        }
    }
}

#[test]
fn a_frame_taken_twice_leaves_every_cuda_laminography_reconstruction_as_it_was() {
    let Some(cuda) = cuda() else { return };
    let params = ReconParams {
        lamino_rh: Some(16),
        filter_name: FilterName::Ramp,
        ..Default::default()
    };
    let lam = Beam::laminography(20.0);
    let turn = 2.0 * std::f32::consts::PI;
    for (alg, amp) in [
        (Algorithm::Linerec, quadrature as fn(usize) -> f32),
        (Algorithm::Fourierrec, usfft),
    ] {
        let e = moved(&cuda, alg, lam, turn, &params, amp);
        assert!(
            e < 1e-5,
            "{alg:?}: a frame taken twice moved the volume by {e:.2e}"
        );
    }
}
