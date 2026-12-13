//! `cuda::lamino_tilt_probe` — the laminography tilt-search primitive.
//!
//! `cfunc_linerec`'s `backprojection_try_lamino` indexes `phi` per output slot,
//! so one launch reconstructs one slice at N tilts. That is only worth anything
//! if a probe image IS the slice the reconstruction produces at that tilt: a
//! focus metric ranking a differently-scaled or y-flipped proxy would pick a
//! tilt for the wrong image. tomocupy's kernel writes `(n-ty-1)` and scales by
//! 4/nproj; the convention unification (`docs/ARCHITECTURE.md` §4.1) moved this
//! file's other kernels off both and left the lamino one behind — not because it
//! was uncalled (`backprojection_try_ker` is uncalled too and was migrated) but
//! because §4.1 then declared laminography exempt. So equality against
//! `Algorithm::Linerec` is the thing to pin: it is the assertion that does not
//! care why the two ever diverged.
#![cfg(feature = "cuda")]

use ndarray::{Array2, Axis};
use tomoxide::{
    cuda, recon, sim, Algorithm, Angles, Beam, Center, CpuBackend, CudaBackend, Detector, Geometry,
    Layout, ReconParams, Volume,
};

fn lamino_sino(
    n: usize,
    nproj: usize,
    nz: usize,
    cpu: &CpuBackend,
) -> (tomoxide::Tomo<f32>, Angles) {
    let phantom = sim::shepp2d(n).unwrap();
    let mut stack = ndarray::Array3::<f32>::zeros((nz, n, n));
    for z in 0..nz {
        stack.index_axis_mut(Axis(0), z).assign(&phantom);
    }
    let angles = Angles::uniform(nproj, 0.0, std::f32::consts::PI);
    let geom_p = Geometry::parallel(angles.clone(), n, nz, 1.0);
    let sino = sim::project(&Volume::new(stack), &geom_p, cpu).unwrap();
    (sino, angles)
}

fn geom_lamino(angles: &Angles, n: usize, nz: usize, tilt_deg: f32) -> Geometry {
    Geometry {
        angles: angles.clone(),
        center: Center::Scalar(n as f32 / 2.0),
        beam: Beam::Laminography {
            phi: std::f32::consts::FRAC_PI_2 + tilt_deg * std::f32::consts::PI / 180.0,
        },
        detector: Detector {
            width: n,
            height: nz,
            pixel_size: 1.0,
        },
    }
}

fn max_abs(a: &Array2<f32>, b: &Array2<f32>) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// A probe image at tilt `t`, slice `z`, equals the `Algorithm::Linerec`
/// laminography reconstruction's slice `z` at the same tilt — exactly. Same
/// filter, same back-projection math; the probe's only difference is that its
/// output index selects the tilt instead of z, so any mismatch is a convention
/// bug (the y-flip or the 4/nproj gain), not round-off.
#[test]
fn cuda_lamino_tilt_probe_matches_linerec_recon() {
    let cuda = match CudaBackend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (n, nproj, nz) = (64usize, 90usize, 32usize);
    let (sino, angles) = lamino_sino(n, nproj, nz, &cpu);

    let rh = 48usize;
    let params = ReconParams {
        lamino_rh: Some(rh),
        ..Default::default()
    };
    // Well inside `rh` and off-centre, so a z-offset error cannot hide.
    let z = 17usize;
    let tilts = [12.0f32, 20.0, 31.5];

    let probe = cuda::lamino_tilt_probe(
        &sino,
        &geom_lamino(&angles, n, nz, 0.0), // beam ignored — `tilts` supplies it
        &params,
        &tilts,
        z as i32,
        None,
    )
    .unwrap();
    assert_eq!(probe.dim(), (tilts.len(), n, n));

    for (i, &t) in tilts.iter().enumerate() {
        let geom = geom_lamino(&angles, n, nz, t);
        let vol = recon::recon(&sino, &geom, Algorithm::Linerec, &params, &cuda).unwrap();
        assert_eq!(vol.array.dim(), (rh, n, n));
        let want = vol.array.index_axis(Axis(0), z).to_owned();
        let got = probe.index_axis(Axis(0), i).to_owned();

        let peak = want.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = max_abs(&want, &got);
        eprintln!("tilt {t}°: peak {peak:e}, max abs diff vs recon slice {z} = {d:e}");
        assert!(peak > 0.0, "tilt {t}°: reference slice is all zeros");
        assert_eq!(want, got, "tilt {t}°: probe ≠ Linerec recon slice {z}");
    }
}

/// Angles not evenly spaced weigh the probe as they weigh the reconstruction
/// (`Geometry::angle_weights`): the two stay equal.
#[test]
fn cuda_lamino_tilt_probe_matches_linerec_recon_at_uneven_angles() {
    let cuda = match CudaBackend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (n, nproj, nz) = (64usize, 90usize, 32usize);
    let (sino, even) = lamino_sino(n, nproj, nz, &cpu);
    let step = std::f32::consts::PI / nproj as f32;
    let angles = Angles(
        even.0
            .iter()
            .enumerate()
            .map(|(k, &a)| if k % 3 == 1 { a + 0.3 * step } else { a })
            .collect(),
    );
    let geom = geom_lamino(&angles, n, nz, 20.0);
    assert!(geom.angle_weights().is_some());
    let params = ReconParams {
        lamino_rh: Some(48),
        ..Default::default()
    };
    let z = 17usize;
    let probe = cuda::lamino_tilt_probe(&sino, &geom, &params, &[20.0], z as i32, None).unwrap();
    let vol = recon::recon(&sino, &geom, Algorithm::Linerec, &params, &cuda).unwrap();
    assert_eq!(
        vol.array.index_axis(Axis(0), z).to_owned(),
        probe.index_axis(Axis(0), 0).to_owned(),
        "probe ≠ Linerec recon slice {z} at uneven angles"
    );
}

/// One launch, N tilts: every row of the probe is the tilt it was asked for, not
/// a copy of the first. `phi` is per-output-slot inside the kernel, so a wiring
/// that passed a scalar (or bound the array wrong) would still return the right
/// shape while every row held the same image.
#[test]
fn cuda_lamino_tilt_probe_rows_are_distinct_tilts() {
    // `lamino_tilt_probe` is a free function over the selected devices, so this
    // only needs to know a device exists — no backend handle is used below.
    if let Err(e) = CudaBackend::new() {
        eprintln!("skipping CUDA test: {e}");
        return;
    }
    let cpu = CpuBackend::new();
    let (n, nproj, nz) = (64usize, 90usize, 32usize);
    let (sino, angles) = lamino_sino(n, nproj, nz, &cpu);
    let params = ReconParams {
        lamino_rh: Some(48),
        ..Default::default()
    };
    let tilts = [5.0f32, 25.0];

    let probe = cuda::lamino_tilt_probe(
        &sino,
        &geom_lamino(&angles, n, nz, 0.0),
        &params,
        &tilts,
        17,
        None,
    )
    .unwrap();

    let a = probe.index_axis(Axis(0), 0).to_owned();
    let b = probe.index_axis(Axis(0), 1).to_owned();
    let d = max_abs(&a, &b);
    eprintln!("tilt 5° vs 25° max abs diff = {d:e}");
    assert!(d > 0.0, "both probe rows identical — phi is not per-tilt");
}

/// Probing N tilts costs one pass, and the focus peak it finds is the peak the
/// full reconstructions agree on **at the same slice**.
///
/// Read that scope literally. Both sides score the same fixed `z`, and
/// `lamino_sino` stacks one 2-D phantom into every z, so the object has no z
/// structure to move. Passing therefore says the probe reproduces the
/// reconstruction — it does NOT say a fixed-`z` sweep finds the right tilt. On
/// real data it does not: the in-focus layer moves in z with the tilt (`z_peak`
/// 800 → 1120 for 40° → 58° on the pouch scans), and a fixed row returns 48° or
/// rails to the range edge depending only on which row you picked. Believing
/// this test covered that is how `tomoxide align` got a tilt sweep it had to
/// lose; `docs/LAMINOGRAPHY_ALIGNMENT.md` §2 had said so all along.
#[test]
fn cuda_lamino_tilt_probe_finds_the_same_peak_as_full_recons() {
    let cuda = match CudaBackend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (n, nproj, nz) = (64usize, 90usize, 32usize);
    let (sino, angles) = lamino_sino(n, nproj, nz, &cpu);
    let params = ReconParams {
        lamino_rh: Some(48),
        ..Default::default()
    };
    let z = 24usize; // mid-volume
    let tilts: Vec<f32> = (0..7).map(|k| k as f32 * 5.0).collect();

    // Mean |∇|² — the focus metric an autofocus sweep scores with.
    let focus = |img: &Array2<f32>| -> f64 {
        let mut acc = 0.0f64;
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let gx = (img[[y, x + 1]] - img[[y, x - 1]]) as f64;
                let gy = (img[[y + 1, x]] - img[[y - 1, x]]) as f64;
                acc += gx * gx + gy * gy;
            }
        }
        acc / ((n - 2) * (n - 2)) as f64
    };

    let probe = cuda::lamino_tilt_probe(
        &sino,
        &geom_lamino(&angles, n, nz, 0.0),
        &params,
        &tilts,
        z as i32,
        None,
    )
    .unwrap();
    let from_probe: Vec<f64> = (0..tilts.len())
        .map(|i| focus(&probe.index_axis(Axis(0), i).to_owned()))
        .collect();

    let from_recon: Vec<f64> = tilts
        .iter()
        .map(|&t| {
            let geom = geom_lamino(&angles, n, nz, t);
            let vol = recon::recon(&sino, &geom, Algorithm::Linerec, &params, &cuda).unwrap();
            focus(&vol.array.index_axis(Axis(0), z).to_owned())
        })
        .collect();

    for (i, &t) in tilts.iter().enumerate() {
        eprintln!(
            "tilt {t:>5}°  probe {:.6e}  recon {:.6e}",
            from_probe[i], from_recon[i]
        );
    }
    let argmax = |v: &[f64]| {
        v.iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &x)| {
                if x > bv {
                    (i, x)
                } else {
                    (bi, bv)
                }
            })
            .0
    };
    assert_eq!(
        argmax(&from_probe),
        argmax(&from_recon),
        "probe sweep peaks at a different tilt than the full reconstructions"
    );
    for (p, r) in from_probe.iter().zip(&from_recon) {
        assert!(
            (p - r).abs() <= r.abs() * 1e-6,
            "probe focus {p:e} ≠ recon focus {r:e}"
        );
    }
}

/// Same defect, same fix, other probe: the padded stack used to be one device
/// allocation, so a real 1800×1024×1024 scan asked for 30 GB and the probe died
/// on exactly the data it was written for. Filtering runs through
/// `lamino_filter_to_host` in angle chunks now and the try kernel accumulates.
/// Forcing that path must not move the images, and therefore must not move the
/// tilt a focus metric picks.
#[test]
fn cuda_lamino_tilt_probe_is_unchanged_when_the_stack_is_angle_chunked() {
    // `cuda::lamino_tilt_probe` selects the device itself; this only asks
    // whether there is one to select.
    if let Err(e) = CudaBackend::new() {
        eprintln!("skipping CUDA test: {e}");
        return;
    }
    let cpu = CpuBackend::new();
    let (n, nproj, nz) = (64usize, 90usize, 32usize);
    let (sino, angles) = lamino_sino(n, nproj, nz, &cpu);
    let rh = 48usize;
    let params = ReconParams {
        lamino_rh: Some(rh),
        ..Default::default()
    };
    let z = 17usize;
    let tilts = [12.0f32, 20.0, 31.5];
    let geom = geom_lamino(&angles, n, nz, 0.0);

    let single = cuda::lamino_tilt_probe(&sino, &geom, &params, &tilts, z as i32, None).unwrap();

    std::env::set_var("TOMOXIDE_CUDA_MAX_FREE_BYTES", "500000");
    let chunked = cuda::lamino_tilt_probe(&sino, &geom, &params, &tilts, z as i32, None);
    std::env::remove_var("TOMOXIDE_CUDA_MAX_FREE_BYTES");
    let chunked = chunked.unwrap();

    assert_eq!(chunked.dim(), single.dim());
    for (i, &t) in tilts.iter().enumerate() {
        let a = single.index_axis(Axis(0), i).to_owned();
        let b = chunked.index_axis(Axis(0), i).to_owned();
        let peak = a.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(peak > 0.0, "reference tilt {t} slice is all zeros");
        let d = a
            .iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(
            d / peak < 1e-4,
            "tilt {t}: angle-chunked probe differs from single-chunk by {:.2e} of peak",
            d / peak
        );
    }
}

/// A projection-order stack is read in place, a tile at a time; with the
/// stack split over z and angle tiles every tile must gather the same rows.
#[test]
fn cuda_lamino_tilt_probe_reads_a_projection_stack_alike() {
    if let Err(e) = CudaBackend::new() {
        eprintln!("skipping CUDA test: {e}");
        return;
    }
    let (n, nproj, nz) = (64usize, 90usize, 32usize);
    let (sino, angles) = lamino_sino(n, nproj, nz, &CpuBackend::new());
    let proj = sino.to_layout(Layout::Projection);
    let params = ReconParams {
        lamino_rh: Some(48),
        ..Default::default()
    };
    let tilts = [12.0f32, 20.0, 31.5];
    let geom = geom_lamino(&angles, n, nz, 0.0);
    let probe = |s| cuda::lamino_tilt_probe(s, &geom, &params, &tilts, 17, None);

    std::env::set_var("TOMOXIDE_CUDA_MAX_FREE_BYTES", "500000");
    let (a, b) = (probe(&proj), probe(&sino));
    std::env::remove_var("TOMOXIDE_CUDA_MAX_FREE_BYTES");
    assert_eq!(a.unwrap(), b.unwrap());
}
