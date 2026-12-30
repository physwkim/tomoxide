//! CUDA `Fft` capability + the methods that compose from it (gridrec, lprec,
//! Paganin phase) running on the GPU vs the CPU backend.
//!
//! Implementing one cuFFT-backed `Fft` capability makes every Fft-composing
//! method work on CUDA through the backend-agnostic code — exactly as they
//! compose onto wgpu. cuFFT vs rustfft differ only by f32 FFT round-off, so the
//! GPU results match the CPU ones to a tight floor.
#![cfg(feature = "cuda")]

use ndarray::{Array2, Array3, Axis};
use tomoxide::backend::Fft;
use tomoxide::{
    prep, recon, sim, Algorithm, Angles, CpuBackend, CudaBackend, Geometry, Layout, PhaseMethod,
    ReconParams, Tomo, Volume,
};

fn cuda_or_skip() -> Option<CudaBackend> {
    match CudaBackend::new() {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            None
        }
    }
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-12);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
        / scale
}

#[test]
fn cuda_fft_roundtrips() {
    let Some(cuda) = cuda_or_skip() else { return };
    // 1-D: ifft(fft(x)) == x.
    let orig: Vec<tomoxide::Complex32> = (0..16)
        .map(|k| tomoxide::Complex32::new(k as f32, -(k as f32) * 0.3))
        .collect();
    let mut buf = orig.clone();
    Fft::fft_1d(&cuda, &mut buf, 8, 2, false).unwrap();
    Fft::fft_1d(&cuda, &mut buf, 8, 2, true).unwrap();
    for (a, b) in buf.iter().zip(&orig) {
        assert!(
            (a.re - b.re).abs() < 1e-3 && (a.im - b.im).abs() < 1e-3,
            "fft_1d rt"
        );
    }
    // 2-D: ifft2(fft2(x)) == x.
    let orig2: Vec<tomoxide::Complex32> = (0..12)
        .map(|k| tomoxide::Complex32::new(k as f32, 1.0))
        .collect();
    let mut b2 = orig2.clone();
    cuda.fft_2d(&mut b2, 3, 4, 1, false).unwrap();
    cuda.fft_2d(&mut b2, 3, 4, 1, true).unwrap();
    for (a, b) in b2.iter().zip(&orig2) {
        assert!(
            (a.re - b.re).abs() < 1e-3 && (a.im - b.im).abs() < 1e-3,
            "fft_2d rt"
        );
    }
}

/// A batch too large for one plan's scratch is run in sub-batches, and doing so
/// changes nothing about the result.
///
/// cuFFT needs no scratch for a smooth length but falls back to Bluestein for
/// any other, where the scratch scales with `batch` — a laminography `2*rh` of
/// 5988 (= 2²·3·499) asked for 8.8 GiB and `cufftMakePlanMany` failed outright.
/// The transforms are contiguous, so splitting the batch is exact; this pins
/// that. `TOMOXIDE_CUFFT_MAX_WORK_MB` forces the split at a size that fits a
/// test — without it, reaching the real 512 MiB cap would take gigabytes, and
/// the test would pass while never touching the path it exists to cover.
#[test]
fn cuda_fft_split_batch_matches_unsplit() {
    let Some(cuda) = cuda_or_skip() else { return };
    let len = 4099usize; // prime and large enough that cuFFT goes Bluestein here
    let batch = 512usize;

    let split_of = |cap_mb: Option<&str>| -> i32 {
        match cap_mb {
            Some(v) => std::env::set_var("TOMOXIDE_CUFFT_MAX_WORK_MB", v),
            None => std::env::remove_var("TOMOXIDE_CUFFT_MAX_WORK_MB"),
        }
        unsafe { tomoxide::cuda::ffi::tomoxide_fft_plan_split(1, len as i32, 0, batch as i32, 0) }
    };

    // The cap is what decides: uncapped this shape runs in one plan, and at
    // 1 MiB it cannot. Assert both, so a cuFFT whose scratch no longer behaves
    // this way fails here rather than silently skipping the split below.
    assert_eq!(split_of(None), batch as i32, "unsplit baseline");
    let sub = split_of(Some("1"));
    assert!(
        sub < batch as i32 && sub >= 1,
        "cap of 1 MiB must split: {sub}"
    );

    let orig: Vec<tomoxide::Complex32> = (0..len * batch)
        .map(|k| {
            let x = k as f32 * 0.017;
            tomoxide::Complex32::new(x.sin(), (x * 0.6).cos())
        })
        .collect();

    let mut got = orig.clone();
    Fft::fft_1d(&cuda, &mut got, len, batch, false).unwrap(); // split (cap still 1 MiB)
    std::env::remove_var("TOMOXIDE_CUFFT_MAX_WORK_MB");
    let mut want = orig.clone();
    Fft::fft_1d(&cuda, &mut want, len, batch, false).unwrap(); // one plan

    let d = max_rel(
        &want.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<_>>(),
        &got.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<_>>(),
    );
    eprintln!("fft_1d split(sub={sub}) ↔ unsplit(batch={batch}) max rel = {d:e}");
    assert!(d < 1e-6, "split batch changed the transform: rel {d}");
}

/// Once a shape has been run, the async transforms only enqueue: a call returns
/// before the work already queued on the stream has run. `cufftEstimateMany`
/// waits for the device to drain, so asking it on every call made each async
/// call wait for the one before, and the threads of a multi-GPU split wait for
/// each other through the driver lock it holds meanwhile.
#[test]
fn cuda_fft_async_returns_before_queued_work_runs() {
    use tomoxide::cuda::ffi;
    let Some(_cuda) = cuda_or_skip() else { return };
    let len = 4099usize; // Bluestein, so each transform is several kernels long
    let batch = 2048usize;
    let calls = 32;
    let bytes = len * batch * std::mem::size_of::<tomoxide::Complex32>();
    let p = unsafe { ffi::tomoxide_cuda_malloc(bytes) };
    assert!(!p.is_null(), "cudaMalloc of {bytes} bytes");
    unsafe {
        assert_eq!(ffi::tomoxide_cuda_memset(p, 0, bytes), 0);
        assert_eq!(ffi::tomoxide_fft_1d(p, len, batch, 0), 0); // makes the plan
    }

    let t0 = std::time::Instant::now();
    for _ in 0..calls {
        assert_eq!(unsafe { ffi::tomoxide_fft_1d_async(p, len, batch, 0) }, 0);
    }
    let enqueue = t0.elapsed();
    assert_eq!(unsafe { ffi::tomoxide_cuda_sync() }, 0);
    let total = t0.elapsed();
    unsafe { ffi::tomoxide_cuda_free(p) };

    eprintln!("{calls} async fft_1d: enqueue {enqueue:?}, run {total:?}");
    assert!(
        enqueue * 4 < total,
        "async calls waited for the device: enqueue {enqueue:?} of {total:?}"
    );
}

/// `cufftEstimateMany` is approximate, so cuFFT can refuse a plan the split let
/// through; the batch is then halved until a plan is made. A call that retried
/// the refused plan would drain the device first, so an async transform of
/// that shape would wait for all the work queued before it.
#[test]
fn cuda_fft_async_does_not_retry_a_refused_plan() {
    use tomoxide::cuda::ffi;
    let Some(_cuda) = cuda_or_skip() else { return };
    let (len, batch, calls) = (4099usize, 2048usize, 32);
    // The whole batch's estimated scratch: the smallest cap, in MiB, that
    // leaves it unsplit.
    let unsplit_at = |mb: usize| {
        std::env::set_var("TOMOXIDE_CUFFT_MAX_WORK_MB", mb.to_string());
        let sub = unsafe { ffi::tomoxide_fft_plan_split(1, len as i32, 0, batch as i32, 0) };
        sub == batch as i32
    };
    let (mut lo, mut hi) = (1usize, 512usize);
    assert!(
        unsplit_at(hi),
        "the batch must run unsplit under the default cap"
    );
    while lo < hi {
        let mid = (lo + hi) / 2;
        if unsplit_at(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    std::env::remove_var("TOMOXIDE_CUFFT_MAX_WORK_MB");
    let work = hi << 20;

    let alloc = |bytes: usize| {
        let p = unsafe { ffi::tomoxide_cuda_malloc(bytes) };
        assert!(!p.is_null(), "cudaMalloc of {bytes} bytes");
        p
    };
    let bytes = len * batch * std::mem::size_of::<tomoxide::Complex32>();
    let p = alloc(bytes);
    assert_eq!(unsafe { ffi::tomoxide_cuda_memset(p, 0, bytes) }, 0);
    // Leave room for half the batch's scratch but not the whole batch's.
    let (mut free, mut total) = (0usize, 0usize);
    assert_eq!(
        unsafe { ffi::tomoxide_cuda_mem_info(&mut free, &mut total) },
        0
    );
    let taken = alloc(free - work * 3 / 4);
    assert_eq!(unsafe { ffi::tomoxide_fft_1d(p, len, batch, 0) }, 0);

    let t0 = std::time::Instant::now();
    for _ in 0..calls {
        assert_eq!(unsafe { ffi::tomoxide_fft_1d_async(p, len, batch, 0) }, 0);
    }
    let enqueue = t0.elapsed();
    assert_eq!(unsafe { ffi::tomoxide_cuda_sync() }, 0);
    let run = t0.elapsed();
    unsafe {
        ffi::tomoxide_cuda_free(taken);
        ffi::tomoxide_cuda_free(p);
    }

    eprintln!("scratch {hi} MiB; {calls} async fft_1d: enqueue {enqueue:?}, run {run:?}");
    assert!(
        enqueue * 4 < run,
        "async calls retried the refused plan: enqueue {enqueue:?} of {run:?}"
    );
}

/// cuFFT's planning calls (plan creation, size estimate, destruction) wait for
/// all of their device's queued work while holding a lock every such call in the
/// process takes, so planning behind a long queue on one GPU used to stall the
/// first transform of a shape on an idle GPU. Runs `plan` on a busy GPU and
/// requires the idle GPU's planning to finish well inside that wait.
fn planning_on_a_busy_gpu_leaves_another_free(what: &str, plan: impl FnOnce() + Send) {
    use std::time::{Duration, Instant};
    use tomoxide::cuda::ffi;
    let Some(_cuda) = cuda_or_skip() else { return };
    if unsafe { ffi::tomoxide_cuda_device_count() } < 2 {
        eprintln!("skipping: needs two GPUs");
        return;
    }
    let csz = std::mem::size_of::<tomoxide::Complex32>();
    let alloc = |bytes: usize| {
        let p = unsafe { ffi::tomoxide_cuda_malloc(bytes) };
        assert!(!p.is_null(), "cudaMalloc of {bytes} bytes");
        assert_eq!(unsafe { ffi::tomoxide_cuda_memset(p, 0, bytes) }, 0);
        p as usize
    };
    let barrier = std::sync::Barrier::new(2);
    let (waited, took) = std::thread::scope(|s| {
        let busy = s.spawn(|| {
            assert_eq!(unsafe { ffi::tomoxide_cuda_set_device(0) }, 0);
            let (len, batch) = (4099usize, 2048usize);
            let p = alloc(len * batch * csz) as *mut std::ffi::c_void;
            assert_eq!(unsafe { ffi::tomoxide_fft_1d(p, len, batch, 0) }, 0);
            for _ in 0..128 {
                assert_eq!(unsafe { ffi::tomoxide_fft_1d_async(p, len, batch, 0) }, 0);
            }
            barrier.wait();
            let t = Instant::now();
            plan();
            let waited = t.elapsed();
            unsafe { ffi::tomoxide_cuda_free(p) };
            waited
        });
        let idle = s.spawn(|| {
            assert_eq!(unsafe { ffi::tomoxide_cuda_set_device(1) }, 0);
            let p = alloc(4096 * 16 * csz) as *mut std::ffi::c_void;
            assert_eq!(unsafe { ffi::tomoxide_fft_1d(p, 4096, 16, 0) }, 0); // cuFFT warm
            barrier.wait();
            std::thread::sleep(Duration::from_millis(20));
            let t = Instant::now();
            assert_eq!(unsafe { ffi::tomoxide_fft_1d(p, 4093, 16, 0) }, 0); // new shape
            let took = t.elapsed();
            unsafe { ffi::tomoxide_cuda_free(p) };
            took
        });
        (busy.join().unwrap(), idle.join().unwrap())
    });
    eprintln!("{what} on the busy GPU took {waited:?}; idle GPU planned in {took:?}");
    assert!(
        took * 4 < waited,
        "the idle GPU's planning waited for {what}: {took:?} of {waited:?}"
    );
}

#[test]
fn cuda_fft_planning_waits_for_no_other_device() {
    use tomoxide::cuda::ffi;
    planning_on_a_busy_gpu_leaves_another_free("a new transform shape", || {
        let bytes = 4097 * 16 * std::mem::size_of::<tomoxide::Complex32>();
        let p = unsafe { ffi::tomoxide_cuda_malloc(bytes) };
        assert!(!p.is_null());
        assert_eq!(unsafe { ffi::tomoxide_fft_1d(p, 4097, 16, 0) }, 0);
        unsafe { ffi::tomoxide_cuda_free(p) };
    });
}

#[test]
fn cuda_filter_planning_waits_for_no_other_device() {
    use tomoxide::cuda::ffi;
    planning_on_a_busy_gpu_leaves_another_free("an FBP filter's plans", || {
        let h = unsafe { ffi::tomoxide_filter_new(180, 4, 1024) };
        assert!(!h.is_null(), "tomoxide_filter_new");
        unsafe { ffi::tomoxide_filter_free(h) };
    });
}

fn sino(n: usize, nang: usize, nz: usize, cpu: &CpuBackend) -> (Tomo<f32>, Geometry, Array2<f32>) {
    let phantom = sim::shepp2d(n).unwrap();
    let mut stack = Array3::<f32>::zeros((nz, n, n));
    for z in 0..nz {
        stack.index_axis_mut(Axis(0), z).assign(&phantom);
    }
    let geom = Geometry::parallel(Angles::uniform(nang, 0.0, std::f32::consts::PI), n, nz, 1.0);
    let s = sim::project(&Volume::new(stack), &geom, cpu).unwrap();
    (s, geom, phantom)
}

#[test]
fn cuda_gridrec_matches_cpu() {
    let Some(cuda) = cuda_or_skip() else { return };
    let cpu = CpuBackend::new();
    let (n, nang) = (128usize, 180usize);
    let (s, geom, _) = sino(n, nang, 1, &cpu);
    let params = ReconParams {
        num_gridx: Some(n),
        ..Default::default()
    };
    let rc = recon::recon(&s, &geom, Algorithm::Gridrec, &params, &cpu).unwrap();
    let rg = recon::recon(&s, &geom, Algorithm::Gridrec, &params, &cuda).unwrap();
    let d = max_rel(rc.array.as_slice().unwrap(), rg.array.as_slice().unwrap());
    eprintln!("gridrec cuda↔cpu max rel = {d:e}");
    assert!(d < 2e-3, "gridrec GPU≠CPU: rel {d}");
}

#[test]
fn cuda_lprec_matches_cpu() {
    let Some(cuda) = cuda_or_skip() else { return };
    let cpu = CpuBackend::new();
    let (n, nang) = (128usize, 180usize);
    let (s, geom, _) = sino(n, nang, 1, &cpu);
    let params = ReconParams {
        num_gridx: Some(n),
        ..Default::default()
    };
    let rc = recon::recon(&s, &geom, Algorithm::Lprec, &params, &cpu).unwrap();
    let rg = recon::recon(&s, &geom, Algorithm::Lprec, &params, &cuda).unwrap();
    // lprec matches CPU directly (same scale, orientation and FBP filter), so the
    // bar is the f32/cuFFT floor (measured 4.2e-7); the theta-order bug gave
    // rel ≈ 1.0, the vertical-flip bug ≈ 0.58, a per-backend ramp split 5.6e-3.
    let d = max_rel(rc.array.as_slice().unwrap(), rg.array.as_slice().unwrap());
    eprintln!("lprec cuda ↔ cpu max rel = {d:e}");
    assert!(d < 1e-5, "lprec GPU≠CPU: rel {d}");
}

#[test]
fn cuda_paganin_matches_cpu() {
    let Some(cuda) = cuda_or_skip() else { return };
    let cpu = CpuBackend::new();
    let (n, nang) = (128usize, 16usize);
    let (s, _geom, _) = sino(n, nang, 1, &cpu);
    let data = s.to_layout(Layout::Projection);
    let phase = PhaseMethod::Paganin {
        pixel_size: 1e-4,
        dist: 50.0,
        energy: 30.0,
        alpha: 1e-3,
    };

    let mut d_cpu = data.clone();
    let mut d_cuda = data.clone();
    prep::retrieve_phase(&mut d_cpu, phase, &cpu).unwrap();
    prep::retrieve_phase(&mut d_cuda, phase, &cuda).unwrap();
    let d = max_rel(
        d_cpu.array.as_slice().unwrap(),
        d_cuda.array.as_slice().unwrap(),
    );
    eprintln!("paganin cuda↔cpu max rel = {d:e}");
    assert!(d < 2e-3, "paganin GPU≠CPU: rel {d}");
}
