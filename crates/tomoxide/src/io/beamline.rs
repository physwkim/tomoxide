//! Other beamlines' scans, read where they lie: the layouts
//! [`tomoxide_dxchange`] finds, served as a [`DatasetReader`].

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use ndarray::Array3;
use rayon::prelude::*;
use rust_hdf5::{H5Dataset, H5File};
use tiff::decoder::{Decoder, DecodingResult};
use tomoxide_dxchange as dx;

use super::{before_after, dims, read_f32_slice_into, DatasetReader};
use crate::data::{Dataset, Frames, Layout, Tomo};
use crate::error::{Error, Result};
use crate::io::ChunkAux;

pub use tomoxide_dxchange::{Given, FORMATS};

/// How a scan that is not a DXchange file is laid out.
#[derive(Clone, Debug, PartialEq)]
pub struct Format {
    /// One of [`FORMATS`].
    pub name: String,
    /// What the format needs stated beyond the path.
    pub given: Given,
    /// The first and last projection's angles, degrees, for a format whose
    /// files state none.
    pub first_deg: Option<f64>,
    pub last_deg: Option<f64>,
}

impl Format {
    /// `name` with nothing more stated.
    pub fn named(name: &str) -> Self {
        Format {
            name: name.into(),
            given: Given::default(),
            first_deg: None,
            last_deg: None,
        }
    }
}

/// Open the scan at `path` — a file, a folder or a file-name prefix, as the
/// format has it — laid out as `format`. Flats taken along the scan are
/// blended per projection, as a DXchange file's `theta_white` has them.
pub fn open_format(path: &str, format: &Format) -> Result<Box<dyn DatasetReader>> {
    Ok(Box::new(laid(path, format)?))
}

fn laid(path: &str, format: &Format) -> Result<LayoutReader> {
    let refused = |e: dx::Refused| Error::InvalidParam(e.0);
    let lay = dx::layout(&format.name, Path::new(path), &format.given).map_err(refused)?;
    let what = format!("{} {path}", format.name);
    let deg = dx::angles(&lay, format.first_deg, format.last_deg, &what).map_err(refused)?;
    // As the DXchange reader turns its degrees, so one file gives one scan
    // by either.
    let rad = |deg: Vec<f64>| -> Vec<f32> {
        deg.iter()
            .map(|d| *d as f32 / 180.0 * std::f32::consts::PI)
            .collect()
    };
    let white = dx::theta_white(&lay, &deg).map(rad);
    let (nz, nx) = frame_size(&lay.proj)?;
    Ok(LayoutReader {
        lay,
        theta: rad(deg),
        white,
        nz,
        nx,
    })
}

/// [`open_dxchange`](super::open_dxchange), or [`open_format`] when the scan
/// is laid out as another `format`.
pub fn open(path: &str, format: Option<&Format>) -> Result<Box<dyn DatasetReader>> {
    match format {
        Some(format) => open_format(path, format),
        None => super::open_dxchange(path),
    }
}

/// A scan's projections one frame at a time, as a browser pages them. The
/// scan is laid out once, at [`open`](Self::open).
#[derive(Debug)]
pub struct Projections(Stack);

#[derive(Debug)]
enum Stack {
    Dxchange(String),
    Laid(Box<LayoutReader>),
}

impl Projections {
    pub fn open(path: &str, format: Option<&Format>) -> Result<Self> {
        Ok(Projections(match format {
            Some(format) => Stack::Laid(Box::new(laid(path, format)?)),
            None => Stack::Dxchange(path.into()),
        }))
    }

    /// Projection `index` as `(rows, columns, values)`.
    pub fn frame(&self, index: usize) -> Result<(usize, usize, Vec<f32>)> {
        let reader = match &self.0 {
            Stack::Dxchange(path) => {
                return super::read_h5_frame(path, super::dxchange::DATA, index)
            }
            Stack::Laid(reader) => reader,
        };
        let n = reader.lay.proj.len();
        if index >= n {
            return Err(Error::InvalidParam(format!(
                "frame {index} out of range (scan has {n})"
            )));
        }
        let one = match &reader.lay.proj {
            dx::Frames::H5 {
                path,
                dataset,
                index: of,
            } => dx::Frames::H5 {
                path: path.clone(),
                dataset: dataset.clone(),
                index: vec![of[index]],
            },
            dx::Frames::H5Stack { path, group, names } => dx::Frames::H5Stack {
                path: path.clone(),
                group: group.clone(),
                names: vec![names[index].clone()],
            },
            dx::Frames::Tiffs { paths, swap } => dx::Frames::Tiffs {
                paths: vec![paths[index].clone()],
                swap: *swap,
            },
            dx::Frames::Level(v) => dx::Frames::Level(*v),
        };
        let mut out = vec![0.0; reader.nz * reader.nx];
        reader.rows_into(&one, 0, reader.nz, &mut out)?;
        Ok((reader.nz, reader.nx, out))
    }
}

#[derive(Debug)]
struct LayoutReader {
    lay: dx::Layout,
    /// Radians.
    theta: Vec<f32>,
    /// The flats' angles, radians; `None`: one set.
    white: Option<Vec<f32>>,
    nz: usize,
    nx: usize,
}

fn io(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

fn h5(path: &Path) -> Result<H5File> {
    H5File::open(path).map_err(|e| io(path, e))
}

fn h5_dataset(path: &Path, f: &H5File, name: &str) -> Result<H5Dataset> {
    f.dataset(name)
        .map_err(|e| io(path, format!("{name}: {e}")))
}

/// One TIFF as `(height, width, values)`; `swap`: each value's bytes are in
/// the other order.
fn tiff_frame(path: &Path, swap: bool) -> Result<(usize, usize, Vec<f32>)> {
    let file = File::open(path).map_err(|e| io(path, e))?;
    let mut dec = Decoder::new(BufReader::new(file)).map_err(|e| io(path, e))?;
    let (w, h) = dec.dimensions().map_err(|e| io(path, e))?;
    macro_rules! cast {
        ($v:expr) => {
            $v.into_iter()
                .map(|x| if swap { x.swap_bytes() } else { x } as f32)
                .collect()
        };
    }
    macro_rules! float {
        ($v:expr, $bits:ty, $t:ty) => {
            $v.into_iter()
                .map(|x| match swap {
                    true => <$t>::from_bits(x.to_bits().swap_bytes()),
                    false => x,
                })
                .map(|x| f64::from(x) as f32)
                .collect()
        };
    }
    let data: Vec<f32> = match dec.read_image().map_err(|e| io(path, e))? {
        DecodingResult::U8(v) => cast!(v),
        DecodingResult::U16(v) => cast!(v),
        DecodingResult::U32(v) => cast!(v),
        DecodingResult::U64(v) => cast!(v),
        DecodingResult::I8(v) => cast!(v),
        DecodingResult::I16(v) => cast!(v),
        DecodingResult::I32(v) => cast!(v),
        DecodingResult::I64(v) => cast!(v),
        DecodingResult::F16(v) => float!(v, u16, half::f16),
        DecodingResult::F32(v) => float!(v, u32, f32),
        DecodingResult::F64(v) => float!(v, u64, f64),
    };
    let (h, w) = (h as usize, w as usize);
    if data.len() != h * w {
        return Err(io(path, "not one grey frame"));
    }
    Ok((h, w, data))
}

/// The projections' `(rows, columns)`.
fn frame_size(proj: &dx::Frames) -> Result<(usize, usize)> {
    match proj {
        dx::Frames::H5 { path, dataset, .. } => {
            let shape = dims(&h5_dataset(path, &h5(path)?, dataset)?)?;
            Ok((shape[1], shape[2]))
        }
        dx::Frames::H5Stack { path, group, names } => {
            let name = format!("{group}/{}", names[0]);
            let shape = dims(&h5_dataset(path, &h5(path)?, &name)?)?;
            match shape[..] {
                [.., h, w] => Ok((h, w)),
                _ => Err(io(path, format!("{name} is not a frame"))),
            }
        }
        dx::Frames::Tiffs { paths, swap } => {
            let (h, w, _) = tiff_frame(&paths[0], *swap)?;
            Ok((h, w))
        }
        dx::Frames::Level(_) => Err(Error::InvalidParam("projections of one level".into())),
    }
}

impl LayoutReader {
    fn check_rows(&self, row0: usize, row1: usize) -> Result<usize> {
        if row0 > row1 || row1 > self.nz {
            return Err(Error::InvalidParam(format!(
                "rows [{row0}, {row1}) out of range for nz={}",
                self.nz
            )));
        }
        Ok(row1 - row0)
    }

    /// A frame of `found` rows and columns is one of this scan's.
    fn same_size(&self, path: &Path, what: &str, found: &[usize]) -> Result<()> {
        if found == [self.nz, self.nx] {
            return Ok(());
        }
        Err(Error::ShapeMismatch {
            expected: format!("frames of [{}, {}], as the projections", self.nz, self.nx),
            found: format!("{found:?} in {} {what}", path.display()),
        })
    }

    /// Rows `[row0, row1)` of every frame of `frames`, into `out`
    /// (`[frame, row, column]`).
    fn rows_into(
        &self,
        frames: &dx::Frames,
        row0: usize,
        row1: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let rows = self.check_rows(row0, row1)?;
        let (nx, per) = (self.nx, rows * self.nx);
        if out.len() != frames.len() * per {
            return Err(Error::ShapeMismatch {
                expected: format!(
                    "{} elems ([{}, {rows}, {nx}])",
                    frames.len() * per,
                    frames.len()
                ),
                found: format!("{} elems", out.len()),
            });
        }
        if per == 0 {
            return Ok(());
        }
        match frames {
            dx::Frames::H5 {
                path,
                dataset,
                index,
            } => {
                let ds = h5_dataset(path, &h5(path)?, dataset)?;
                let shape = dims(&ds)?;
                self.same_size(path, dataset, &shape[1..])?;
                // One hyperslab for each run of consecutive frames.
                let (mut a, mut done) = (0, 0);
                while a < index.len() {
                    let mut b = a + 1;
                    while b < index.len() && index[b] == index[b - 1] + 1 {
                        b += 1;
                    }
                    if index[b - 1] >= shape[0] {
                        return Err(io(path, format!("{dataset} has no frame {}", index[b - 1])));
                    }
                    let n = b - a;
                    read_f32_slice_into(
                        &ds,
                        &[index[a], row0, 0],
                        &[n, rows, nx],
                        &mut out[done..done + n * per],
                    )?;
                    (a, done) = (b, done + n * per);
                }
            }
            dx::Frames::H5Stack { path, group, names } => {
                let f = h5(path)?;
                for (name, out) in names.iter().zip(out.chunks_mut(per)) {
                    let name = format!("{group}/{name}");
                    let ds = h5_dataset(path, &f, &name)?;
                    let shape = dims(&ds)?;
                    match shape[..] {
                        [h, w] => {
                            self.same_size(path, &name, &[h, w])?;
                            read_f32_slice_into(&ds, &[row0, 0], &[rows, nx], out)?
                        }
                        [1, h, w] => {
                            self.same_size(path, &name, &[h, w])?;
                            read_f32_slice_into(&ds, &[0, row0, 0], &[1, rows, nx], out)?
                        }
                        _ => return Err(io(path, format!("{name} is {shape:?}, not a frame"))),
                    }
                }
            }
            dx::Frames::Tiffs { paths, swap } => {
                paths
                    .par_iter()
                    .zip(out.par_chunks_mut(per))
                    .try_for_each(|(path, out)| {
                        let (h, w, data) = tiff_frame(path, *swap)?;
                        self.same_size(path, "", &[h, w])?;
                        out.copy_from_slice(&data[row0 * nx..row1 * nx]);
                        Ok::<_, Error>(())
                    })?;
            }
            dx::Frames::Level(v) => out.fill(*v),
        }
        Ok(())
    }

    fn rows(&self, frames: &dx::Frames, row0: usize, row1: usize) -> Result<Array3<f32>> {
        let dims = (frames.len(), row1.saturating_sub(row0), self.nx);
        let mut out = vec![0.0; dims.0 * dims.1 * dims.2];
        self.rows_into(frames, row0, row1, &mut out)?;
        Array3::from_shape_vec(dims, out).map_err(|e| Error::ShapeMismatch {
            expected: format!("{dims:?}"),
            found: e.to_string(),
        })
    }

    /// The flat and dark frames of rows `[row0, row1)`.
    fn aux(&self, row0: usize, row1: usize) -> Result<ChunkAux> {
        let flat = self.rows(&self.lay.flat, row0, row1)?;
        let flat = match &self.white {
            Some(at) => before_after(flat, at, &self.theta),
            None => Frames::new(flat),
        };
        Ok(ChunkAux {
            flat: Some(flat),
            dark: Some(Frames::new(self.rows(&self.lay.dark, row0, row1)?)),
            theta: self.theta.clone(),
        })
    }
}

impl DatasetReader for LayoutReader {
    fn read_sizes(&mut self) -> Result<(usize, usize, usize, usize, usize)> {
        let lay = &self.lay;
        Ok((
            lay.proj.len(),
            self.nz,
            self.nx,
            lay.flat.len(),
            lay.dark.len(),
        ))
    }

    fn read_theta(&mut self) -> Result<Vec<f32>> {
        Ok(self.theta.clone())
    }

    fn read_all(&mut self) -> Result<Dataset<f32>> {
        self.read_chunk(0, self.nz)
    }

    fn read_chunk(&mut self, row0: usize, row1: usize) -> Result<Dataset<f32>> {
        let data = self.rows(&self.lay.proj, row0, row1)?;
        let ChunkAux { flat, dark, theta } = self.aux(row0, row1)?;
        Ok(Dataset {
            data: Tomo::new(data, Layout::Projection),
            flat,
            dark,
            theta,
        })
    }

    fn read_chunk_into(
        &mut self,
        row0: usize,
        row1: usize,
        data_out: &mut [f32],
    ) -> Result<ChunkAux> {
        self.rows_into(&self.lay.proj, row0, row1, data_out)?;
        self.aux(row0, row1)
    }
}
