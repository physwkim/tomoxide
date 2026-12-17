//! One device against two for each job the device rule splits. Each test pins
//! `TOMOXIDE_CUDA_DEVICES` (nextest runs every test in its own process) and
//! skips with fewer than two devices.

use super::*;
use crate::{Algorithm, Angles, Beam, Center, FilterName, Geometry, Layout, ReconParams, Tomo};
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

// A band focus split over two devices. Each slice back-projects the angles in
// chunks as long as its device's free memory allows, so one device's own
// profile and gradient already move with its free memory: up to 6e-8 of a
// slice's focus and 2e-5 of the gradient's peak, measured at 512² and 800²
// with 1200 to 3600 angles. 1e-6 and 1e-4 leave room over that. The parts'
// gradients are summed in part order.
#[test]
fn band_focus_over_two_devices_matches_one() {
    if !two_devices() {
        return;
    }
    let (nproj, rows, n, nb) = (720, 128, 128, 50);
    let depth = lamino_recon_height(rows, 20.0);
    let z0 = (depth - nb) / 2;
    assert_eq!(
        on("0,1", || device_parts(
            nb,
            1,
            nb * n * n * nproj,
            MIN_PART_WORK
        ))
        .len(),
        2
    );
    let proj = frames(nproj, rows, n);
    let theta: Vec<f32> = (0..nproj)
        .map(|p| p as f32 * std::f32::consts::TAU / nproj as f32)
        .collect();
    let dy: Vec<f32> = (0..nproj).map(|p| 0.3 * (p as f32 * 0.01).sin()).collect();
    let dx: Vec<f32> = (0..nproj).map(|p| 0.4 * (p as f32 * 0.013).cos()).collect();
    let center = n as f32 / 2.0 + 0.3;
    let score = |devices: &str| {
        on(devices, || {
            let mut bf = LaminoBandFocus::new(
                proj.view(),
                &theta,
                FilterName::Parzen,
                Some(20.0),
                (z0, z0 + nb - 1),
                BandFrames::Device,
            )
            .unwrap();
            let band = bf.band(&dy, &dx, center).unwrap();
            (bf.gradient(&dy, &dx, center).unwrap(), band)
        })
    };
    let ((g1, b1), (g2, b2)) = (score("0"), score("0,1"));
    assert_eq!((g2.profile.len(), b2.dim()), (nb, (nb, n, n)));
    for (z, (a, b)) in g1.profile.iter().zip(&g2.profile).enumerate() {
        assert!(
            ((a - b) / a).abs() <= 1e-6,
            "slice {z}: focus {a} against {b}"
        );
    }
    let peak = g1.shift.iter().fold(0f64, |m, v| m.max(v.abs()));
    let d = g1
        .shift
        .iter()
        .zip(&g2.shift)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        d <= 1e-4 * peak,
        "shift gradient: max |Δ| {d:e} of {peak:e}"
    );
    assert!(((g1.center - g2.center) / g1.center).abs() <= 1e-5);
    let (b1, b2) = (
        b1.into_raw_vec_and_offset().0,
        b2.into_raw_vec_and_offset().0,
    );
    assert!(max_rel(&b1, &b2) <= 1e-6);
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
    let stop = crate::pipeline::CancelToken::new();
    let seen = on_parts(&parts, &stop, |p| Ok((p.start, selected_devices()))).unwrap();
    assert_eq!(seen, [(0, vec![0]), (1, vec![1])]);
    assert!(selected_devices().len() >= 2);
    let failed = on_parts(&parts, &stop, |p| match p.dev {
        1 => Err(crate::error::Error::Backend("part 1".into())),
        _ => Ok(()),
    });
    assert!(failed.is_err());
}

// The first part to fail cancels the token the others check, and its error,
// not their cancellation, is the call's.
#[test]
fn a_failing_part_stops_the_others() {
    if !two_devices() {
        return;
    }
    let parts = [
        DevicePart {
            dev: 1,
            start: 0,
            len: 1,
        },
        DevicePart {
            dev: 0,
            start: 1,
            len: 1,
        },
    ];
    let stop = crate::pipeline::CancelToken::new();
    bring_up_devices();
    let start = std::time::Instant::now();
    let r: crate::error::Result<Vec<()>> = on_parts(&parts, &stop, |p| {
        if p.start == 1 {
            return Err(crate::error::Error::Backend("part 1 fails".into()));
        }
        while start.elapsed() < std::time::Duration::from_secs(20) {
            crate::pipeline::check_cancel(Some(&stop))?;
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    });
    let e = r.unwrap_err();
    assert!(e.to_string().contains("part 1 fails"), "{e}");
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
}

// One thread reconstructing on one device and then on another: each device
// needs cuFFT plans of its own.
#[test]
fn a_thread_runs_the_fft_on_one_device_then_another() {
    if !two_devices() {
        return;
    }
    let (nproj, rows, n) = (360, 64, 64);
    let proj = Tomo::new(frames(nproj, rows, n), Layout::Projection);
    let geom = lamino_geom(nproj, rows, n);
    let on0 = lamino("0", &proj, &geom, Algorithm::Fourierrec);
    let on1 = lamino("1", &proj, &geom, Algorithm::Fourierrec);
    let d = max_rel(&on0, &on1);
    assert!(d <= 2e-6, "max |Δ| {d:e} of the peak");
}

/// The devices `for_each_slice` runs `nz` slices on, from this thread.
fn slice_devices(nz: usize) -> std::collections::BTreeSet<i32> {
    let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut out = Array3::zeros((nz, 4, 4));
    crate::backend::Fft::for_each_slice(&CudaBackend, &mut out, &|_, _| {
        let mut dev = -1;
        assert_eq!(unsafe { ffi::tomoxide_cuda_get_device(&mut dev) }, 0);
        seen.lock().unwrap().insert(dev);
        Ok(())
    })
    .unwrap();
    seen.into_inner().unwrap()
}

/// `for_each_slice` from a part on device 1, and from this thread, in `order`.
fn slice_devices_in_order(part_first: bool) {
    if !two_devices() {
        return;
    }
    let part = [DevicePart {
        dev: 1,
        start: 0,
        len: 1,
    }];
    let in_part = || {
        on_parts(&part, &crate::pipeline::CancelToken::new(), |_| {
            Ok(slice_devices(8))
        })
        .unwrap()[0]
            .clone()
    };
    let (inside, outside) = match part_first {
        true => {
            let inside = in_part();
            (inside, slice_devices(8))
        }
        false => {
            let outside = slice_devices(8);
            (in_part(), outside)
        }
    };
    let all: std::collections::BTreeSet<i32> = selected_devices().into_iter().collect();
    assert_eq!(inside, [1].into());
    assert_eq!(outside, all);
}

// for_each_slice runs on the devices selected where it is called: a part's
// device alone, or all of them, whichever asks first.
#[test]
fn slices_run_on_the_callers_devices_part_first() {
    slice_devices_in_order(true);
}

#[test]
fn slices_run_on_the_callers_devices_whole_first() {
    slice_devices_in_order(false);
}

/// Host memory this process has held at most since the last [`reset_peak`],
/// and holds now, in MiB.
fn peak_and_now_mib() -> (usize, usize) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kb = |key: &str| -> usize {
        status
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse().ok())
            .unwrap()
    };
    (kb("VmHWM:") >> 10, kb("VmRSS:") >> 10)
}

fn reset_peak() {
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
}

/// What a second device may add to one device's host peak: its own
/// `PinnedStage`, two 64 MiB slabs.
const STAGING_MIB: usize = 128;

/// The host memory `f` takes at its peak beyond what was held before it, in
/// MiB, with every selected device's context already up.
fn peak_of<T>(f: impl FnOnce() -> T) -> usize {
    bring_up_devices();
    reset_peak();
    let (_, before) = peak_and_now_mib();
    drop(f());
    let (peak, _) = peak_and_now_mib();
    peak - before
}

// Two devices take the host memory one does, but a second device's staging:
// the band focus parts share one host copy of the frames (720 × 512² frames held on the host: 840 MiB at
// peak on one device, 1595 on two before they did).
#[test]
fn band_focus_parts_share_the_host_frames() {
    if !two_devices() {
        return;
    }
    let (nproj, rows, n, nb) = (720, 512, 512, 10);
    let z0 = (lamino_recon_height(rows, 20.0) - nb) / 2;
    assert_eq!(
        on("0,1", || device_parts(
            nb,
            1,
            nb * n * n * nproj,
            MIN_PART_WORK
        ))
        .len(),
        2
    );
    let proj = frames(nproj, rows, n);
    let theta: Vec<f32> = (0..nproj)
        .map(|p| p as f32 * std::f32::consts::TAU / nproj as f32)
        .collect();
    let hold = |devices: &str| {
        on(devices, || {
            peak_of(|| {
                LaminoBandFocus::new(
                    proj.view(),
                    &theta,
                    FilterName::Parzen,
                    Some(20.0),
                    (z0, z0 + nb - 1),
                    BandFrames::Host,
                )
                .unwrap()
            })
        })
    };
    let (one, two) = (hold("0"), hold("0,1"));
    eprintln!("band focus host frames: one device {one} MiB, two {two} MiB");
    assert!(
        two <= one + STAGING_MIB,
        "one device {one} MiB, two {two} MiB"
    );
}

// Split slices write the volume in place, so two devices hold one volume, not
// a part each and the parts joined (fourierrec of 1 GiB: 1034 MiB at peak on
// one device, 2048 on two before).
#[test]
fn split_slices_write_the_volume_in_place() {
    if !two_devices() {
        return;
    }
    let (nproj, nz, n) = (360, 256, 1024);
    assert_eq!(
        on("0,1", || device_parts(
            nz,
            2,
            nz * n * n * nproj,
            MIN_PART_WORK
        ))
        .len(),
        2
    );
    let sino = Tomo::new(
        Array3::from_shape_fn((nz, nproj, n), |(z, p, x)| ((z + p + x) % 17) as f32 * 0.01),
        Layout::Sinogram,
    );
    let theta = (0..nproj)
        .map(|p| p as f32 * std::f32::consts::PI / nproj as f32)
        .collect();
    let geom = Geometry::parallel(Angles(theta), n, nz, 1.0);
    for algorithm in [Algorithm::Fourierrec, Algorithm::Fbp, Algorithm::Lprec] {
        let recon = |devices: &str| {
            on(devices, || {
                peak_of(|| {
                    crate::recon::recon(
                        &sino,
                        &geom,
                        algorithm,
                        &ReconParams::default(),
                        &CudaBackend,
                    )
                    .unwrap()
                })
            })
        };
        let (one, two) = (recon("0"), recon("0,1"));
        eprintln!("{algorithm:?} 1 GiB volume: one device {one} MiB, two {two} MiB");
        assert!(
            two <= one + STAGING_MIB,
            "{algorithm:?}: one device {one} MiB, two {two} MiB"
        );
    }
}

// Laminography fourierrec over two devices frees each host piece of p11 once
// uploaded and keeps each device's own rows on it, so its host peak stays near
// one device's (3000 × 256²: 217 MiB at peak on one device, 419 on two before).
#[test]
fn lamino_fourierrec_split_frees_p11_as_it_goes() {
    if !two_devices() {
        return;
    }
    let (nproj, rows, n) = (3000, 256, 256);
    let rh = lamino_recon_height(rows, 20.0);
    let work = rh * n * n * nproj;
    assert_eq!(
        on("0,1", || device_parts(
            rows,
            1,
            work,
            MIN_LAMINO_FOURIER_PART_WORK
        ))
        .len(),
        2
    );
    let proj = Tomo::new(frames(nproj, rows, n), Layout::Projection);
    let geom = lamino_geom(nproj, rows, n);
    let one = peak_of(|| lamino("0", &proj, &geom, Algorithm::Fourierrec));
    let two = peak_of(|| lamino("0,1", &proj, &geom, Algorithm::Fourierrec));
    eprintln!("lamino fourierrec: one device {one} MiB, two {two} MiB");
    assert!(
        two <= one + STAGING_MIB,
        "one device {one} MiB, two {two} MiB"
    );
}

fn current_device() -> i32 {
    let mut dev = -1;
    assert_eq!(unsafe { ffi::tomoxide_cuda_get_device(&mut dev) }, 0);
    dev
}

// A scope is the thread's devices and makes its first current; dropping it
// gives back the scope before, and outside every scope leaves the device.
#[test]
fn a_scope_selects_its_devices_until_dropped() {
    if !two_devices() {
        return;
    }
    let all = selected_devices();
    let outer = DeviceScope::enter(&[1]).unwrap();
    assert_eq!((selected_devices(), current_device()), (vec![1], 1));
    let inner = DeviceScope::enter(&[0, 1]).unwrap();
    assert_eq!((selected_devices(), current_device()), (vec![0, 1], 0));
    drop(inner);
    assert_eq!((selected_devices(), current_device()), (vec![1], 1));
    drop(outer);
    assert_eq!((selected_devices(), current_device()), (all, 1));
}

#[test]
fn a_scope_names_devices_the_process_sees() {
    if !two_devices() {
        return;
    }
    let count = unsafe { ffi::tomoxide_cuda_device_count() };
    for devices in [vec![], vec![count], vec![0, -1]] {
        assert!(DeviceScope::enter(&devices).is_err(), "{devices:?}");
    }
    assert_eq!(selected_devices().len(), count as usize);
}

// A scope outranks TOMOXIDE_CUDA_DEVICES, and two threads in scopes of their
// own run their slices on their own devices at once.
#[test]
fn threads_in_scopes_of_their_own_run_on_their_own_devices() {
    if !two_devices() {
        return;
    }
    let seen = on("0,1", || {
        std::thread::scope(|s| {
            let runs: Vec<_> = [0, 1]
                .map(|dev| {
                    s.spawn(move || {
                        let _scope = DeviceScope::enter(&[dev]).unwrap();
                        slice_devices(16)
                    })
                })
                .into_iter()
                .collect();
            runs.into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        })
    });
    assert_eq!(seen, [[0].into(), [1].into()]);
}

// A slice worker serves its device alone: what it calls does not split again.
#[test]
fn a_slice_worker_sees_its_device_alone() {
    if !two_devices() {
        return;
    }
    let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut out = Array3::zeros((16, 4, 4));
    on("0,1", || {
        crate::backend::Fft::for_each_slice(&CudaBackend, &mut out, &|_, _| {
            seen.lock()
                .unwrap()
                .insert((current_device(), selected_devices()));
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(
        seen.into_inner().unwrap(),
        [(0, vec![0]), (1, vec![1])].into()
    );
}
