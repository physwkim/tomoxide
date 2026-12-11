//! A flat field taken before and after the scan: each projection is corrected
//! with the blend of the two at its place in the scan.

use ndarray::{s, Array3};
use rust_hdf5::H5File;
use tomoxide::backend::Backend;
use tomoxide::io::open_dxchange;
use tomoxide::{After, CpuBackend, Frames, Layout, Tomo};

const SHAPE: (usize, usize, usize) = (8, 3, 5);

fn dark_at(z: usize, x: usize) -> f32 {
    10.0 + (z + x) as f32
}
fn before_at(z: usize, x: usize) -> f32 {
    900.0 + (z * 5 + x) as f32 * 4.0
}
/// The field after the scan: dimmer, and by a different amount per pixel.
fn after_at(z: usize, x: usize) -> f32 {
    before_at(z, x) * (0.8 - 0.02 * x as f32)
}
fn weight(p: usize) -> f32 {
    p as f32 / SHAPE.0 as f32
}
fn transmission(p: usize, z: usize, x: usize) -> f32 {
    0.2 + 0.05 * ((p * 7 + z * 3 + x) % 11) as f32
}

/// Raw counts of a sample seen through a field drifting linearly from the
/// before-flat to the after-flat across the scan.
fn raw() -> Array3<f32> {
    Array3::from_shape_fn(SHAPE, |(p, z, x)| {
        let field = before_at(z, x) + weight(p) * (after_at(z, x) - before_at(z, x));
        dark_at(z, x) + (field - dark_at(z, x)) * transmission(p, z, x)
    })
}

fn frames(n: usize, at: fn(usize, usize) -> f32) -> Array3<f32> {
    Array3::from_shape_fn((n, SHAPE.1, SHAPE.2), |(_, z, x)| at(z, x))
}

fn flat() -> Frames<f32> {
    let mut flat = Frames::new(frames(2, before_at));
    flat.after = Some(After::in_scan_order(frames(3, after_at), SHAPE.0));
    flat
}

fn max_error(got: &Array3<f32>, projections: &[usize]) -> f32 {
    got.indexed_iter()
        .map(|((i, z, x), v)| (v - transmission(projections[i], z, x)).abs())
        .fold(0.0, f32::max)
}

/// The drift is removed: every projection comes back as the sample's
/// transmission, in either layout.
#[test]
fn linear_drift_is_removed() {
    let all: Vec<usize> = (0..SHAPE.0).collect();
    for layout in [Layout::Projection, Layout::Sinogram] {
        let mut data = Tomo::new(raw(), Layout::Projection).to_layout(layout);
        CpuBackend
            .elementwise()
            .unwrap()
            .darkflat(&mut data, &flat(), &Frames::new(frames(1, dark_at)))
            .unwrap();
        assert_eq!(data.layout, layout);
        let err = max_error(&data.to_layout(Layout::Projection).array, &all);
        assert!(err < 1e-5, "{layout:?}: transmission off by {err}");
    }
}

/// The mean of all the flats — what a file without the split gives — leaves
/// the drift in, so the test above is not passing by accident.
#[test]
fn one_averaged_flat_leaves_the_drift() {
    let mut mean = frames(1, before_at);
    mean.zip_mut_with(&frames(1, after_at), |b, &a| *b = 0.5 * (*b + a));
    let mut data = Tomo::new(raw(), Layout::Projection);
    CpuBackend
        .elementwise()
        .unwrap()
        .darkflat(
            &mut data,
            &Frames::new(mean),
            &Frames::new(frames(1, dark_at)),
        )
        .unwrap();
    let err = max_error(&data.array, &(0..SHAPE.0).collect::<Vec<_>>());
    assert!(err > 0.02, "drift unexpectedly removed (error {err})");
}

/// A subset of the projections carries its own weights, so it is corrected as
/// it would be inside the whole scan.
#[test]
fn weights_follow_a_subset_of_projections() {
    let picked = [6usize, 1, 3];
    let mut subset = Array3::zeros((picked.len(), SHAPE.1, SHAPE.2));
    let whole = raw();
    for (i, &p) in picked.iter().enumerate() {
        subset
            .slice_mut(s![i, .., ..])
            .assign(&whole.slice(s![p, .., ..]));
    }
    let mut flat = flat();
    let after = flat.after.as_mut().unwrap();
    after.weight = picked.iter().map(|&p| after.weight[p]).collect();

    let mut data = Tomo::new(subset, Layout::Projection);
    CpuBackend
        .elementwise()
        .unwrap()
        .darkflat(&mut data, &flat, &Frames::new(frames(1, dark_at)))
        .unwrap();
    let err = max_error(&data.array, &picked);
    assert!(err < 1e-5, "transmission off by {err}");
}

/// Weights that do not match the projections are refused, not misapplied.
#[test]
fn a_weight_per_projection_is_required() {
    let mut data = Tomo::new(raw().slice(s![..5, .., ..]).to_owned(), Layout::Projection);
    let err = CpuBackend
        .elementwise()
        .unwrap()
        .darkflat(&mut data, &flat(), &Frames::new(frames(1, dark_at)))
        .unwrap_err();
    assert!(err.to_string().contains("flat weights"), "{err}");
}

/// Dark frames have no after-scan half to blend.
#[test]
fn after_scan_dark_frames_are_refused() {
    let mut dark = Frames::new(frames(1, dark_at));
    dark.after = Some(After::in_scan_order(frames(1, dark_at), SHAPE.0));
    let mut data = Tomo::new(raw(), Layout::Projection);
    assert!(CpuBackend
        .elementwise()
        .unwrap()
        .darkflat(&mut data, &flat(), &dark)
        .is_err());
}

/// A flat equal to the dark at some pixel divides by one there, whichever
/// projection the blend makes them meet in.
#[test]
fn a_blend_meeting_the_dark_divides_by_one() {
    // before − dark = +2, after − dark = −2: the blend crosses zero at w = 0.5.
    let dark = Frames::new(Array3::from_elem((1, 1, 1), 10.0f32));
    let mut flat = Frames::new(Array3::from_elem((1, 1, 1), 12.0f32));
    flat.after = Some(After::in_scan_order(
        Array3::from_elem((1, 1, 1), 8.0f32),
        4,
    ));
    let mut data = Tomo::new(Array3::from_elem((4, 1, 1), 13.0f32), Layout::Projection);
    CpuBackend
        .elementwise()
        .unwrap()
        .darkflat(&mut data, &flat, &dark)
        .unwrap();
    let got: Vec<f32> = data.array.iter().copied().collect();
    assert_eq!(got, [1.5, 3.0, 3.0, -3.0]);
}

/// Flats in `/exchange/data_white` with `theta_white` on both sides of the
/// scan are read as two sets by angle, whatever order they are stored in,
/// each projection weighted by its own angle, and sliced to a row chunk like
/// every other frame.
#[test]
fn dxchange_reader_splits_the_flats_by_theta_white() {
    let dir = std::env::temp_dir().join(format!("tomoxide_flat_after_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("scan.h5");
    // after, before, after, before, after.
    let white = Array3::from_shape_fn((5, SHAPE.1, SHAPE.2), |(f, z, x)| {
        if f % 2 == 0 {
            after_at(z, x)
        } else {
            before_at(z, x)
        }
    });
    {
        let file = H5File::create(&path).unwrap();
        let g = file.create_group("exchange").unwrap();
        let put = |name: &str, a: &Array3<f32>| {
            let (n, nz, nx) = a.dim();
            g.new_dataset::<f32>()
                .shape([n as u64, nz as u64, nx as u64])
                .create(name)
                .unwrap()
                .write_raw::<f32>(a.as_slice().unwrap())
                .unwrap();
        };
        let angles = |name: &str, v: &[f32]| {
            g.new_dataset::<f32>()
                .shape([v.len() as u64])
                .create(name)
                .unwrap()
                .write_raw::<f32>(v)
                .unwrap();
        };
        put("data", &raw());
        put("data_white", &white);
        put("data_dark", &frames(1, dark_at));
        let step = 360.0 / SHAPE.0 as f32;
        angles(
            "theta",
            &(0..SHAPE.0).map(|p| p as f32 * step).collect::<Vec<_>>(),
        );
        angles("theta_white", &[360.0, 0.0, 360.0, 0.0, 360.0]);
        file.flush().unwrap();
    }
    let path = path.to_str().unwrap();
    let weights = |got: &[f32]| {
        assert_eq!(got.len(), SHAPE.0);
        for (p, w) in got.iter().enumerate() {
            assert!((w - weight(p)).abs() < 1e-6, "projection {p}: weight {w}");
        }
    };

    let ds = open_dxchange(path).unwrap().read_all().unwrap();
    let flat = ds.flat.expect("flat present");
    assert_eq!(flat.array, frames(2, before_at));
    let after = flat.after.expect("after-scan flats present");
    assert_eq!(after.array, frames(3, after_at));
    weights(&after.weight);

    let chunk = open_dxchange(path).unwrap().read_chunk(1, 3).unwrap();
    let after = chunk
        .flat
        .unwrap()
        .after
        .expect("after-scan flats in a chunk");
    assert_eq!(after.array, frames(3, after_at).slice(s![.., 1..3, ..]));
    weights(&after.weight);

    let mut buf = vec![0.0f32; SHAPE.0 * 2 * SHAPE.2];
    let aux = open_dxchange(path)
        .unwrap()
        .read_chunk_into(1, 3, &mut buf)
        .unwrap();
    let after = aux
        .flat
        .unwrap()
        .after
        .expect("after-scan flats beside a raw chunk");
    assert_eq!(after.array, frames(3, after_at).slice(s![.., 1..3, ..]));

    let fields = tomoxide::io::read_dxchange_fields(path).unwrap();
    let flat = fields.flat.expect("flat without the projections");
    assert_eq!(flat.array, frames(2, before_at));
    weights(&flat.after.unwrap().weight);
    assert_eq!(fields.dark.unwrap().array, frames(1, dark_at));
    assert_eq!(fields.theta.len(), SHAPE.0);

    // Corrected end to end, the file gives back the sample's transmission.
    let mut ds = open_dxchange(path).unwrap().read_all().unwrap();
    tomoxide::prep::flat_field(&mut ds, &CpuBackend).unwrap();
    let err = max_error(&ds.data.array, &(0..SHAPE.0).collect::<Vec<_>>());
    assert!(err < 1e-4, "transmission off by {err}");
    std::fs::remove_dir_all(&dir).unwrap();
}
