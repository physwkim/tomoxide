//! CUDA elementwise preprocessing parity (M4): dark/flat correction + minus-log
//! on the GPU vs the CPU backend.
#![cfg(feature = "cuda")]

use ndarray::Array3;
use tomoxide::backend::Backend;
use tomoxide::{After, CpuBackend, CudaBackend, Frames, Layout, Tomo};

fn max_abs(a: &Tomo<f32>, b: &Tomo<f32>) -> f32 {
    a.array
        .iter()
        .zip(b.array.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn cuda_darkflat_and_minus_log_match_cpu() {
    let cuda = match CudaBackend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (nproj, nz, nx) = (8usize, 3, 16);

    // Deterministic raw intensities in a sensible transmission range, with
    // flat > dark so the denominator is well-conditioned.
    let data = Array3::from_shape_fn((nproj, nz, nx), |(p, z, x)| {
        200.0 + 600.0 * ((p * 7 + z * 3 + x) % 11) as f32 / 11.0
    });
    let flat = Array3::from_shape_fn((2, nz, nx), |(_f, z, x)| 950.0 + (z * nx + x) as f32 * 0.1);
    let dark = Array3::from_shape_fn((2, nz, nx), |(_f, z, x)| 10.0 + (z + x) as f32 * 0.05);
    let frames_flat = Frames::new(flat);
    let frames_dark = Frames::new(dark);

    // darkflat parity.
    let mut t_cpu = Tomo::new(data.clone(), Layout::Projection);
    let mut t_cuda = Tomo::new(data.clone(), Layout::Projection);
    cpu.elementwise()
        .unwrap()
        .darkflat(&mut t_cpu, &frames_flat, &frames_dark)
        .unwrap();
    cuda.elementwise()
        .unwrap()
        .darkflat(&mut t_cuda, &frames_flat, &frames_dark)
        .unwrap();
    let d_df = max_abs(&t_cpu, &t_cuda);
    eprintln!("darkflat max|Δ| = {d_df:e}");
    assert!(d_df < 1e-5, "darkflat GPU≠CPU: {d_df}");

    // minus_log parity (run on the corrected data).
    cpu.elementwise().unwrap().minus_log(&mut t_cpu).unwrap();
    cuda.elementwise().unwrap().minus_log(&mut t_cuda).unwrap();
    let d_ml = max_abs(&t_cpu, &t_cuda);
    eprintln!("minus_log max|Δ| = {d_ml:e}");
    // CUDA logf vs libm ln differ by ~1 ULP; loose absolute floor.
    assert!(d_ml < 1e-5, "minus_log GPU≠CPU: {d_ml}");
}

/// A flat taken before and after the scan is blended per projection on the
/// GPU as on the CPU, including where the blend meets the dark.
#[test]
fn cuda_darkflat_blends_before_and_after_flats_like_cpu() {
    let cuda = match CudaBackend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (nproj, nz, nx) = (8usize, 3, 16);
    let data = Array3::from_shape_fn((nproj, nz, nx), |(p, z, x)| {
        200.0 + 600.0 * ((p * 7 + z * 3 + x) % 11) as f32 / 11.0
    });
    let dark = Array3::from_shape_fn((2, nz, nx), |(_f, z, x)| 10.0 + (z + x) as f32 * 0.05);
    // Pixel (0, 0): before − dark = +2 and after − dark = −2, so the blend is
    // exactly the dark at weight 0.5 (projection 4 of 8).
    let before = Array3::from_shape_fn((2, nz, nx), |(_f, z, x)| {
        if (z, x) == (0, 0) {
            12.0
        } else {
            950.0 + (z * nx + x) as f32 * 0.1
        }
    });
    let after = Array3::from_shape_fn((3, nz, nx), |(_f, z, x)| {
        if (z, x) == (0, 0) {
            8.0
        } else {
            700.0 + (z * nx + x) as f32 * 0.3
        }
    });
    let mut flat = Frames::new(before);
    flat.after = Some(After::in_scan_order(after, nproj));
    let dark = Frames::new(dark);

    for layout in [Layout::Projection, Layout::Sinogram] {
        let base = Tomo::new(data.clone(), Layout::Projection).to_layout(layout);
        let (mut t_cpu, mut t_cuda) = (base.clone(), base);
        cpu.elementwise()
            .unwrap()
            .darkflat(&mut t_cpu, &flat, &dark)
            .unwrap();
        cuda.elementwise()
            .unwrap()
            .darkflat(&mut t_cuda, &flat, &dark)
            .unwrap();
        let d = max_abs(&t_cpu, &t_cuda);
        eprintln!("{layout:?}: blended darkflat max|Δ| = {d:e}");
        assert!(d < 1e-5, "{layout:?}: blended darkflat GPU≠CPU: {d}");
    }
}
