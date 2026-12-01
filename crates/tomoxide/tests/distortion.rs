//! The corrected reader serves flat-fielded, distortion-corrected
//! projections: every row range equals the whole frame's rows to the bit, so
//! whatever reads through it (bands, row chunks) needs no distortion logic.

use ndarray::{Array3, Axis, Slice};
use tomoxide::io::DatasetReader;
use tomoxide::params::DistortionModel;
use tomoxide::prep::distortion::corrected;
use tomoxide::{Dataset, Layout, Tomo};

const SHAPE: (usize, usize, usize) = (5, 48, 32);
/// Flat level of the in-memory dataset (dark is zero).
const FLAT: f32 = 2.0;

/// In-memory projections `[nproj, nz, nx]` with row-chunked reads.
struct MemReader {
    ds: Dataset<f32>,
}

impl DatasetReader for MemReader {
    fn read_sizes(&mut self) -> tomoxide::Result<(usize, usize, usize, usize, usize)> {
        let (nproj, nz, nx) = self.ds.data.array.dim();
        Ok((nproj, nz, nx, 1, 1))
    }
    fn read_theta(&mut self) -> tomoxide::Result<Vec<f32>> {
        Ok(self.ds.theta.clone())
    }
    fn read_all(&mut self) -> tomoxide::Result<Dataset<f32>> {
        Ok(self.ds.clone())
    }
    fn read_chunk(&mut self, row0: usize, row1: usize) -> tomoxide::Result<Dataset<f32>> {
        let rows = |a: &Array3<f32>| a.slice_axis(Axis(1), Slice::from(row0..row1)).to_owned();
        let frames = |f: &Option<tomoxide::Frames<f32>>| {
            f.as_ref().map(|f| tomoxide::Frames::new(rows(&f.array)))
        };
        Ok(Dataset {
            data: Tomo::new(rows(&self.ds.data.array), Layout::Projection),
            flat: frames(&self.ds.flat),
            dark: frames(&self.ds.dark),
            theta: self.ds.theta.clone(),
        })
    }
}

/// Flat-fielded intensities of the dataset [`reader`] holds.
fn stack() -> Array3<f32> {
    Array3::from_shape_fn(SHAPE, |(p, z, x)| {
        let h = ((p * 7919 + z * 104_729 + x * 1_299_709) as f32 * 12.9898).sin() * 43_758.547;
        0.3 + 0.5 * (h - h.floor())
    })
}

fn reader() -> Box<dyn DatasetReader> {
    let frame = |v: f32| tomoxide::Frames::new(Array3::from_elem((1, SHAPE.1, SHAPE.2), v));
    Box::new(MemReader {
        ds: Dataset {
            data: Tomo::new(stack().mapv(|v| v * FLAT), Layout::Projection),
            flat: Some(frame(FLAT)),
            dark: Some(frame(0.0)),
            theta: (0..SHAPE.0).map(|i| i as f32 * 0.5).collect(),
        },
    })
}

/// A radial model that moves the corners by about two pixels.
fn model() -> DistortionModel {
    DistortionModel {
        xcenter: 15.3,
        ycenter: 23.6,
        factors: vec![1.0, -3.0e-3, 4.0e-5],
        crop_edges: 0,
    }
}

#[cfg(not(feature = "distortion"))]
#[test]
fn without_the_feature_the_correction_is_refused() {
    let Err(err) = corrected(reader(), &model()) else {
        panic!("corrected without the feature");
    };
    assert!(err.to_string().contains("`distortion` feature"), "{err}");
    let Err(err) = tomoxide::prep::distortion::load_model(std::path::Path::new("coef.txt")) else {
        panic!("loaded without the feature");
    };
    assert!(err.to_string().contains("`distortion` feature"), "{err}");
}

#[cfg(feature = "distortion")]
mod with_feature {
    use super::*;
    use ndarray::s;
    use tomoxide::{prep_band, CpuBackend, PhaseMethod, PrepOptions};

    /// discorpy's `unwarp_image_backward` written out: the source of a pixel
    /// clipped to the image and rounded to float32, then bilinear.
    fn unwarp(frame: ndarray::ArrayView2<f32>, model: &DistortionModel) -> ndarray::Array2<f32> {
        let (nz, nx) = frame.dim();
        ndarray::Array2::from_shape_fn((nz, nx), |(row, col)| {
            let (xu, yu) = (col as f64 - model.xcenter, row as f64 - model.ycenter);
            let r = (xu * xu + yu * yu).sqrt();
            let fact: f64 = model
                .factors
                .iter()
                .enumerate()
                .map(|(i, f)| f * r.powi(i as i32))
                .sum();
            let x = f64::from((model.xcenter + fact * xu).clamp(0.0, nx as f64 - 1.0) as f32);
            let y = f64::from((model.ycenter + fact * yu).clamp(0.0, nz as f64 - 1.0) as f32);
            let (x0, y0) = (x.floor() as usize, y.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(nx - 1), (y0 + 1).min(nz - 1));
            let (fx, fy) = (x - x0 as f64, y - y0 as f64);
            let at = |r: usize, c: usize| f64::from(frame[[r, c]]);
            ((1.0 - fy) * ((1.0 - fx) * at(y0, x0) + fx * at(y0, x1))
                + fy * ((1.0 - fx) * at(y1, x0) + fx * at(y1, x1))) as f32
        })
    }

    #[test]
    fn read_all_is_discorpys_backward_unwarp_of_the_flat_fielded_frames() {
        let raw = stack();
        let mut reader = corrected(reader(), &model()).unwrap();
        assert_eq!(
            reader.read_sizes().unwrap(),
            (SHAPE.0, SHAPE.1, SHAPE.2, 0, 0)
        );
        let ds = reader.read_all().unwrap();
        assert!(ds.flat.is_none() && ds.dark.is_none());
        assert_eq!(ds.theta.len(), SHAPE.0);
        let mut moved = 0.0f32;
        for p in 0..SHAPE.0 {
            let want = unwarp(raw.index_axis(Axis(0), p), &model());
            for ((z, x), want) in want.indexed_iter() {
                let got = ds.data.array[[p, z, x]];
                assert!((got - want).abs() <= 1e-6, "{got} vs {want}");
                moved = moved.max((got - raw[[p, z, x]]).abs());
            }
        }
        assert!(moved > 0.1, "the model moved nothing: {moved}");
    }

    #[test]
    fn every_row_range_is_the_whole_frames_rows_to_the_bit() {
        let mut reader = corrected(reader(), &model()).unwrap();
        let whole = reader.read_all().unwrap().data.array;
        for (z0, z1) in [(0, 1), (0, 7), (22, 25), (30, 38), (47, 48), (0, 48)] {
            let want = whole.slice(s![.., z0..z1, ..]);
            let chunk = reader.read_chunk(z0, z1).unwrap();
            assert_eq!(chunk.data.array, want, "read_chunk {z0}..{z1}");
            let mut buf = vec![0.0f32; SHAPE.0 * (z1 - z0) * SHAPE.2];
            let aux = reader.read_chunk_into(z0, z1, &mut buf).unwrap();
            assert!(aux.flat.is_none() && aux.dark.is_none());
            assert_eq!(
                buf,
                want.iter().copied().collect::<Vec<_>>(),
                "into {z0}..{z1}"
            );
        }
        assert!(reader.read_chunk(3, 3).is_err());
        assert!(reader.read_chunk(40, 49).is_err());
        assert!(reader.read_chunk_into(0, 2, &mut [0.0; 3]).is_err());
    }

    #[test]
    fn crop_edges_keeps_the_interior_of_the_corrected_frame() {
        let crop = 3;
        let cropped = DistortionModel {
            crop_edges: crop,
            ..model()
        };
        let whole = corrected(reader(), &model()).unwrap().read_all().unwrap();
        let mut reader = corrected(reader(), &cropped).unwrap();
        let (nz, nx) = (SHAPE.1 - 2 * crop, SHAPE.2 - 2 * crop);
        assert_eq!(reader.read_sizes().unwrap(), (SHAPE.0, nz, nx, 0, 0));
        let want = whole
            .data
            .array
            .slice(s![.., crop..SHAPE.1 - crop, crop..SHAPE.2 - crop]);
        assert_eq!(reader.read_all().unwrap().data.array, want);
        assert_eq!(
            reader.read_chunk(5, 9).unwrap().data.array,
            want.slice(s![.., 5..9, ..])
        );
        assert!(reader.read_chunk(nz - 1, nz + 1).is_err());
    }

    #[test]
    fn unusable_models_are_refused() {
        let none = DistortionModel {
            factors: vec![],
            ..model()
        };
        assert!(corrected(reader(), &none).is_err());
        let all = DistortionModel {
            crop_edges: SHAPE.2 / 2,
            ..model()
        };
        assert!(corrected(reader(), &all).is_err());
    }

    /// The pipeline needs no distortion option: it preps what the reader
    /// serves, minus-log after the resampling (Savu's order).
    #[test]
    fn prep_band_over_the_corrected_reader_matches_the_whole_stack() {
        let backend = CpuBackend::new();
        let (z0, z1) = (30, 38);
        let mut reader = corrected(reader(), &model()).unwrap();
        let prep = PrepOptions::default();
        let whole = prep_band(reader.as_mut(), 0, SHAPE.1, &prep, &backend).unwrap();
        let band = prep_band(reader.as_mut(), z0, z1, &prep, &backend).unwrap();
        assert_eq!(band.array, whole.array.slice(s![z0..z1, .., ..]));
        let raw = stack();
        for p in 0..SHAPE.0 {
            let want = unwarp(raw.index_axis(Axis(0), p), &model());
            for ((z, x), want) in want.indexed_iter() {
                let got = whole.array[[z, p, x]];
                assert!((got + want.ln()).abs() <= 1e-5, "{got} vs {}", -want.ln());
            }
        }

        // Under a phase margin the band differs from the whole stack only by
        // the FFT grid.
        let prep = PrepOptions {
            phase: PhaseMethod::Paganin {
                pixel_size: 1e-4,
                dist: 3.0,
                energy: 30.0,
                alpha: 1e-3,
            },
            ..Default::default()
        };
        let whole = prep_band(reader.as_mut(), 0, SHAPE.1, &prep, &backend).unwrap();
        let band = prep_band(reader.as_mut(), z0, z1, &prep, &backend).unwrap();
        let want = whole.array.slice(s![z0..z1, .., ..]);
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = band
            .array
            .iter()
            .zip(want.iter())
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff < 0.02 * scale, "{diff} of {scale}");
    }
}
