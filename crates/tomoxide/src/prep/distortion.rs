//! Lens-distortion correction of the projections: discorpy's
//! `unwarp_image_backward` (linear interpolation, clipped source coordinates)
//! through the `orthoscopic` port, placed where Savu's `DistortionCorrection`
//! sits — on the flat-fielded intensities, before the minus-log.
//!
//! The correction belongs to the read: [`open`] / [`corrected`] wrap a
//! [`DatasetReader`] so that every row range it serves is already
//! flat-fielded and corrected, read from the detector rows it is resampled
//! from. Whole-volume, banded, row-chunked and sharded runs therefore see the
//! same pixels without knowing a correction exists. Needs the `distortion`
//! feature; without it a model is refused.

use crate::error::{Error, Result};
use crate::io::beamline::Format;
use crate::io::DatasetReader;
use crate::params::DistortionModel;

/// The model in a discorpy coefficient file (`.json`, else the text format),
/// with no edge crop.
pub fn load_model(path: &std::path::Path) -> Result<DistortionModel> {
    #[cfg(feature = "distortion")]
    {
        let json = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
        let (xcenter, ycenter, factors) = if json {
            orthoscopic::losa::load_metadata_json(path)
        } else {
            orthoscopic::losa::load_metadata_txt(path)
        }
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Ok(DistortionModel {
            xcenter,
            ycenter,
            factors,
            crop_edges: 0,
        })
    }
    #[cfg(not(feature = "distortion"))]
    {
        let _ = path;
        unavailable()
    }
}

/// The scan at `path` — a DXchange file, or another beamline's laid out as
/// `format` — corrected by `model` if any.
pub fn open(
    path: &str,
    format: Option<&Format>,
    model: Option<&DistortionModel>,
) -> Result<Box<dyn DatasetReader>> {
    let reader = crate::io::beamline::open(path, format)?;
    match model {
        Some(model) => corrected(reader, model),
        None => Ok(reader),
    }
}

/// `inner` seen through the correction: flat-fielded, corrected projections
/// (no flat or dark frames left), `crop_edges` pixels narrower on every side.
pub fn corrected(
    inner: Box<dyn DatasetReader>,
    model: &DistortionModel,
) -> Result<Box<dyn DatasetReader>> {
    #[cfg(feature = "distortion")]
    {
        Ok(Box::new(imp::CorrectedReader::new(inner, model)?))
    }
    #[cfg(not(feature = "distortion"))]
    {
        let _ = (inner, model);
        unavailable()
    }
}

#[cfg(not(feature = "distortion"))]
fn unavailable<T>() -> Result<T> {
    Err(Error::InvalidParam(
        "distortion correction needs tomoxide built with the `distortion` feature".into(),
    ))
}

#[cfg(feature = "distortion")]
mod imp {
    use super::*;
    use crate::data::{Dataset, Layout, Tomo};
    use crate::io::ChunkAux;
    use ndarray::{Array3, ArrayView2, Axis};
    use orthoscopic::ndi::{map_coordinates, Mode};
    use orthoscopic::post::CoordMap;
    use rayon::prelude::*;

    pub(super) struct CorrectedReader {
        inner: Box<dyn DatasetReader>,
        /// Source coordinates of the kept pixels, row-major `height × width`.
        ys: Vec<f64>,
        xs: Vec<f64>,
        /// Rows of the detector, and the kept frame.
        nz: usize,
        height: usize,
        width: usize,
    }

    impl CorrectedReader {
        pub(super) fn new(
            mut inner: Box<dyn DatasetReader>,
            model: &DistortionModel,
        ) -> Result<Self> {
            let (_nproj, nz, nx, _nflat, _ndark) = inner.read_sizes()?;
            let crop = model.crop_edges;
            if model.factors.is_empty() {
                return Err(Error::InvalidParam(
                    "distortion model without coefficients".into(),
                ));
            }
            if 2 * crop >= nz.min(nx) {
                return Err(Error::InvalidParam(format!(
                    "crop_edges {crop} leaves nothing of a {nz}x{nx} detector"
                )));
            }
            let map = CoordMap::backward(nz, nx, model.xcenter, model.ycenter, &model.factors);
            let (height, width) = (nz - 2 * crop, nx - 2 * crop);
            let kept = |v: &[f64]| -> Vec<f64> {
                (crop..nz - crop)
                    .flat_map(|z| v[z * nx + crop..z * nx + nx - crop].iter().copied())
                    .collect()
            };
            Ok(CorrectedReader {
                ys: kept(map.ys()),
                xs: kept(map.xs()),
                inner,
                nz,
                height,
                width,
            })
        }

        /// Corrected rows `[z0, z1)` of the kept frame, `[nproj, z1 − z0, width]`.
        fn rows(&mut self, z0: usize, z1: usize) -> Result<Dataset<f32>> {
            if z0 >= z1 || z1 > self.height {
                return Err(Error::InvalidParam(format!(
                    "rows {z0}..{z1} of a {}-row corrected dataset",
                    self.height
                )));
            }
            let band = z0 * self.width..z1 * self.width;
            let xs = &self.xs[band.clone()];
            let (lo, hi) = self.ys[band.clone()]
                .iter()
                .fold((f64::INFINITY, 0.0f64), |(lo, hi), &y| {
                    (lo.min(y), hi.max(y))
                });
            // Linear interpolation reads the row below a source coordinate too.
            let (r0, r1) = (lo.floor() as usize, (hi.floor() as usize + 2).min(self.nz));
            // `read_all` keeps readers without `read_chunk` working.
            let mut ds = if (r0, r1) == (0, self.nz) {
                self.inner.read_all()?
            } else {
                self.inner.read_chunk(r0, r1)?
            };
            crate::prep::flat_field(&mut ds, &crate::CpuBackend::new())?;
            let ys: Vec<f64> = self.ys[band].iter().map(|y| y - r0 as f64).collect();
            let proj_axis = match ds.data.layout {
                Layout::Projection => Axis(0),
                Layout::Sinogram => Axis(1),
            };
            let nproj = ds.data.array.len_of(proj_axis);
            let frames = (0..nproj)
                .into_par_iter()
                .map(|p| {
                    let frame = ds.data.array.index_axis(proj_axis, p);
                    let frame = frame.as_standard_layout();
                    map_coordinates(frame.view(), &ys, xs, 1, Mode::Reflect)
                        .map_err(|e| Error::InvalidParam(e.to_string()))
                })
                .collect::<Result<Vec<Vec<f32>>>>()?;
            let shape = (z1 - z0, self.width);
            let mut out = Array3::<f32>::zeros((nproj, shape.0, shape.1));
            for (p, frame) in frames.into_iter().enumerate() {
                let frame = ArrayView2::from_shape(shape, &frame)
                    .map_err(|e| Error::InvalidParam(e.to_string()))?;
                out.index_axis_mut(Axis(0), p).assign(&frame);
            }
            Ok(Dataset {
                data: Tomo::new(out, Layout::Projection),
                flat: None,
                dark: None,
                theta: ds.theta,
            })
        }
    }

    impl DatasetReader for CorrectedReader {
        fn read_sizes(&mut self) -> Result<(usize, usize, usize, usize, usize)> {
            let (nproj, ..) = self.inner.read_sizes()?;
            Ok((nproj, self.height, self.width, 0, 0))
        }

        fn read_theta(&mut self) -> Result<Vec<f32>> {
            self.inner.read_theta()
        }

        fn read_all(&mut self) -> Result<Dataset<f32>> {
            self.rows(0, self.height)
        }

        fn read_chunk(&mut self, row0: usize, row1: usize) -> Result<Dataset<f32>> {
            self.rows(row0, row1)
        }

        fn read_chunk_into(
            &mut self,
            row0: usize,
            row1: usize,
            data_out: &mut [f32],
        ) -> Result<ChunkAux> {
            let ds = self.rows(row0, row1)?;
            let data = ds.data.array.as_slice().expect("built row-major");
            if data_out.len() != data.len() {
                return Err(Error::InvalidParam(format!(
                    "read_chunk_into: buffer of {} for {} values",
                    data_out.len(),
                    data.len()
                )));
            }
            data_out.copy_from_slice(data);
            Ok(ChunkAux {
                flat: None,
                dark: None,
                theta: ds.theta,
            })
        }
    }
}
