//! Exercises the device-resident Fourierrec streaming reconstructor: the CUDA
//! `streaming()` handle path (`CudaFbpStream` with `fourier = true`) reuses one
//! `cfunc_filter`/`cfunc_fourierrec` handle set and runs pad → filter → crop →
//! pack-pairs → `cfunc_fourierrec` → unpack-pairs across chunks. This checks the
//! pipelined output matches the whole-volume `reconstruct` Fourierrec to the
//! cuFFT floor, including the partial last chunk (nz=6, chunk 4 → [0,4),[4,6)).
//!
//! Sets process-global CUDA device state, so it lives in its own test binary.

use std::sync::{Arc, Mutex};

use ndarray::{Array3, Axis};
use tomoxide::io::{self, VolumeWriter};
use tomoxide::{
    Algorithm, Angles, BackendKind, CudaBackend, Dtype, Engine, Geometry, PrepOptions, ReconParams,
    ReconSteps, Volume,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

/// Writer assembling chunks into a shared volume across the pipeline's threads.
struct SharedCollectWriter {
    vol: Arc<Mutex<Array3<f32>>>,
}
impl VolumeWriter for SharedCollectWriter {
    fn write_chunk(&mut self, vol: &Volume<f32>, start: usize, end: usize) -> tomoxide::Result<()> {
        self.vol
            .lock()
            .unwrap()
            .slice_axis_mut(Axis(0), ndarray::Slice::from(start..end))
            .assign(&vol.array);
        Ok(())
    }
}

fn pearson(a: &ndarray::Array2<f32>, b: &ndarray::Array2<f32>) -> f32 {
    let n = a.len() as f32;
    let (ma, mb) = (a.sum() / n, b.sum() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0f32, 0.0f32, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (dx, dy) = (x - ma, y - mb);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return 0.0;
    }
    sxy / (sxx.sqrt() * syy.sqrt())
}

#[test]
fn cuda_fourierrec_pipelined_matches_whole_volume() {
    check_pipelined_matches_whole_volume(Dtype::F32, 0.999);
}

/// f16 Fourierrec also has a device-resident streaming tail (pack → `cfunc_
/// fourierrec` (f16) → unpack); it must match the whole-volume f16 Fourierrec.
/// Half precision + the `atomicAdd` gather floor make the agreement coarser than
/// f32, so the per-slice correlation bar is relaxed.
#[test]
fn cuda_fourierrec_f16_pipelined_matches_whole_volume() {
    check_pipelined_matches_whole_volume(Dtype::F16, 0.99);
}

fn check_pipelined_matches_whole_volume(dtype: Dtype, min_r: f32) {
    if CudaBackend::new().is_err() {
        eprintln!("skipping CUDA test: no usable CUDA device");
        return;
    }
    let engine = Engine::new(BackendKind::Cuda).unwrap();
    if engine.name() != "cuda" {
        eprintln!("skipping CUDA test: engine resolved to {}", engine.name());
        return;
    }

    let path = format!("{FIXTURES}/streaming_dxchange.h5");
    let mut probe = io::open_dxchange(&path).unwrap();
    let (_nproj, nz, nx, _nf, _nd) = probe.read_sizes().unwrap();
    let theta = probe.read_theta().unwrap();
    drop(probe);
    let geom = Geometry::parallel(Angles(theta), nx, nz, 1.0);
    let params = ReconParams {
        num_gridx: Some(nx),
        dtype,
        ..Default::default()
    };
    let prep = PrepOptions::default();

    // Whole-volume reference (the benchmark path).
    let mut rd = io::open_dxchange(&path).unwrap();
    let ds = rd.read_all().unwrap();
    let whole =
        tomoxide::reconstruct(ds, &geom, Algorithm::Fourierrec, &params, &prep, &engine).unwrap();

    // Pipelined device-resident streaming path. chunk 4 over nz=6 → [0,4),[4,6),
    // so the second chunk is partial and the handle's `max_nz=4` pair-packing
    // must still produce the correct per-slice result.
    let shared = Arc::new(Mutex::new(Array3::<f32>::zeros((nz, nx, nx))));
    let read_path = path.clone();
    let shared_w = Arc::clone(&shared);
    ReconSteps::new(4)
        .run_streaming_pipelined(
            move || io::open_dxchange(&read_path),
            move || Ok(Box::new(SharedCollectWriter { vol: shared_w }) as Box<dyn VolumeWriter>),
            &geom,
            Algorithm::Fourierrec,
            &params,
            &prep,
            &engine,
        )
        .unwrap();
    let piped = shared.lock().unwrap();

    assert_eq!(whole.array.dim(), piped.dim());
    for z in 0..nz {
        let a = whole.array.index_axis(Axis(0), z).to_owned();
        let b = piped.index_axis(Axis(0), z).to_owned();
        let r = pearson(&a, &b);
        assert!(
            r > min_r,
            "pipelined fourierrec slice {z} disagrees with whole-volume: r = {r:.6} (min {min_r})"
        );
    }
    eprintln!("device-resident fourierrec pipeline matches whole-volume across all {nz} slices");
}

/// The fixture with its flat split into a before-scan and a dimmer after-scan
/// half (`with_after`), or with the before-scan half alone.
fn write_scan(dir: &std::path::Path, with_after: bool) -> String {
    let ds = io::open_dxchange(&format!("{FIXTURES}/streaming_dxchange.h5"))
        .unwrap()
        .read_all()
        .unwrap();
    let flat = ds.flat.unwrap().array;
    let path = dir.join(if with_after { "split.h5" } else { "single.h5" });
    let file = rust_hdf5::H5File::create(&path).unwrap();
    let g = file.create_group("exchange").unwrap();
    let put = |name: &str, a: &Array3<f32>| {
        let (n, nz, nx) = a.dim();
        g.new_dataset::<f32>()
            .shape([n as u64, nz as u64, nx as u64])
            .create(name)
            .unwrap()
            .write_raw::<f32>(a.as_standard_layout().as_slice().unwrap())
            .unwrap();
    };
    let degrees: Vec<f32> = ds.theta.iter().map(|t| t.to_degrees()).collect();
    let angles = |name: &str, v: &[f32]| {
        g.new_dataset::<f32>()
            .shape([v.len() as u64])
            .create(name)
            .unwrap()
            .write_raw::<f32>(v)
            .unwrap();
    };
    put("data", &ds.data.array);
    put("data_dark", &ds.dark.unwrap().array);
    if with_after {
        // Dimmer towards one side: a uniform change would only shift each
        // projection by a constant, which the ramp filter removes.
        let nx = flat.dim().2 as f32;
        let mut after = flat.clone();
        for ((_, _, x), v) in after.indexed_iter_mut() {
            *v *= 1.0 - 0.5 * x as f32 / nx;
        }
        let both = ndarray::concatenate(ndarray::Axis(0), &[flat.view(), after.view()]).unwrap();
        put("data_white", &both);
        let (first, last) = (degrees[0], degrees[degrees.len() - 1]);
        let at = |f: usize| if f < flat.dim().0 { first } else { last };
        angles(
            "theta_white",
            &(0..both.dim().0).map(at).collect::<Vec<_>>(),
        );
    } else {
        put("data_white", &flat);
    }
    angles("theta", &degrees);
    file.flush().unwrap();
    path.to_str().unwrap().to_owned()
}

/// A flat taken before and after the scan is blended per projection on the
/// device-resident raw-chunk path as it is on the whole-volume path.
#[test]
fn cuda_pipelined_blends_before_and_after_flats() {
    if CudaBackend::new().is_err() {
        eprintln!("skipping CUDA test: no usable CUDA device");
        return;
    }
    let engine = Engine::new(BackendKind::Cuda).unwrap();
    if engine.name() != "cuda" {
        eprintln!("skipping CUDA test: engine resolved to {}", engine.name());
        return;
    }
    let dir = std::env::temp_dir().join(format!("tomoxide_stream_flat_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let split = write_scan(&dir, true);
    let single = write_scan(&dir, false);

    let mut probe = io::open_dxchange(&split).unwrap();
    let (_nproj, nz, nx, _nf, _nd) = probe.read_sizes().unwrap();
    let geom = Geometry::parallel(Angles(probe.read_theta().unwrap()), nx, nz, 1.0);
    drop(probe);
    let params = ReconParams {
        num_gridx: Some(nx),
        ..Default::default()
    };
    let prep = PrepOptions::default();
    let whole = |path: &str| {
        let ds = io::open_dxchange(path).unwrap().read_all().unwrap();
        tomoxide::reconstruct(ds, &geom, Algorithm::Fourierrec, &params, &prep, &engine).unwrap()
    };
    let blended = whole(&split);
    let unblended = whole(&single);

    let shared = Arc::new(Mutex::new(Array3::<f32>::zeros((nz, nx, nx))));
    let shared_w = Arc::clone(&shared);
    ReconSteps::new(4)
        .run_streaming_pipelined(
            move || io::open_dxchange(&split),
            move || Ok(Box::new(SharedCollectWriter { vol: shared_w }) as Box<dyn VolumeWriter>),
            &geom,
            Algorithm::Fourierrec,
            &params,
            &prep,
            &engine,
        )
        .unwrap();
    let piped = shared.lock().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    let max_diff = |a: &Array3<f32>| {
        a.iter()
            .zip(piped.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let scale = blended.array.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (same, other) = (max_diff(&blended.array), max_diff(&unblended.array));
    eprintln!("pipelined vs blended {same:e}, vs unblended {other:e} (scale {scale:e})");
    assert!(
        same < 1e-3 * scale,
        "pipelined differs from the blend: {same}"
    );
    assert!(other > 10.0 * same, "the blend did not change the result");
}
