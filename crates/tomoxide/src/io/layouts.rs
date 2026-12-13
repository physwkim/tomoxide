//! Where each beamline's tomography scan keeps its frames.
//!
//! Each format is one of dxchange's `exchange.py` readers
//! (data-exchange/dxchange 93c0f11): the file names, HDF5 paths and log
//! entries are that reader's. [`layout`] finds the frames and reads none of
//! them. What differs from dxchange is said where it does: angles are
//! degrees, a format that states no angles needs them given ([`angles`]),
//! and flats taken along the scan keep their place in it
//! ([`Layout::flat_at`]).

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use rust_hdf5::{DatatypeMessage, H5Attribute, H5Dataset, H5File, H5Group, Hdf5Error};

/// Why a scan cannot be read as the format asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Refused(pub String);

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

type Result<T> = std::result::Result<T, Refused>;

fn refused<T>(why: String) -> Result<T> {
    Err(Refused(why))
}

/// A run of frames.
#[derive(Debug, Clone, PartialEq)]
pub enum Frames {
    /// Frames `index` (increasing) of the 3-D dataset `dataset`.
    H5 {
        path: PathBuf,
        dataset: String,
        index: Vec<usize>,
    },
    /// Datasets `names` of group `group`, one frame each (`[1, h, w]` or
    /// `[h, w]`).
    H5Stack {
        path: PathBuf,
        group: String,
        names: Vec<String>,
    },
    /// One TIFF a frame; `swap`: its values' bytes are in the other order.
    Tiffs { paths: Vec<PathBuf>, swap: bool },
    /// One frame of this value throughout, as large as the projections.
    Level(f32),
}

impl Frames {
    /// How many frames.
    pub fn len(&self) -> usize {
        match self {
            Frames::H5 { index, .. } => index.len(),
            Frames::H5Stack { names, .. } => names.len(),
            Frames::Tiffs { paths, .. } => paths.len(),
            Frames::Level(_) => 1,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A scan's frames and what its files say of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub proj: Frames,
    pub flat: Frames,
    pub dark: Frames,
    /// The projections' angles, degrees; `None`: the format states none.
    pub theta: Option<Vec<f64>>,
    /// Where each flat was taken, as a projection index (the number of
    /// projections: after the last); `None`: all before the scan.
    pub flat_at: Option<Vec<f64>>,
    /// The flats' angles, degrees, when the file states them.
    pub theta_white: Option<Vec<f64>>,
}

impl Layout {
    fn of(proj: Frames, flat: Frames, dark: Frames) -> Self {
        Layout {
            proj,
            flat,
            dark,
            theta: None,
            flat_at: None,
            theta_white: None,
        }
    }
}

/// What the caller states about a scan beyond its path.
#[derive(Debug, Clone, PartialEq)]
pub struct Given {
    /// File numbers to read; `None`: the format's own, or every file there.
    pub ind_tomo: Option<Vec<usize>>,
    pub ind_flat: Option<Vec<usize>>,
    pub ind_dark: Option<Vec<usize>>,
    /// APS tomoscan: read `/exchange<rank>` (0: `/exchange`).
    pub exchange_rank: usize,
    /// aps_1id: the layer of the log to read.
    pub layer: usize,
    /// nexus: the group holding `data` and `rotation_angle`.
    pub data_path: String,
    /// nexus: the dataset saying what each frame is.
    pub image_key_path: String,
}

impl Default for Given {
    fn default() -> Self {
        Given {
            ind_tomo: None,
            ind_flat: None,
            ind_dark: None,
            exchange_rank: 0,
            layer: 0,
            data_path: "/entry1/tomo_entry/data".into(),
            image_key_path: "/entry1/instrument/image_key/image_key".into(),
        }
    }
}

/// The formats [`layout`] reads, named as dxchange's readers are
/// (`dxchange.read_<format>`).
pub const FORMATS: [&str; 19] = [
    "als_832",
    "als_832h5",
    "anka_topotomo",
    "aps_1id",
    "aps_2bm",
    "aps_5bm",
    "aps_7bm",
    "aps_13bm",
    "aps_32id",
    "aps_tomoscan_hdf5",
    "aus_microct",
    "diamond_l12",
    "elettra_syrmep",
    "lnls_imx",
    "nexus",
    "nsls2_fxi18_h5",
    "petraIII_p05",
    "sesame_beats",
    "sls_tomcat",
];

/// The frames of the scan at `src` — a file, a folder, or (als_832, aps_1id,
/// sls_tomcat) the scan's file name without index and extension — laid out
/// as `format`. Every TIFF it names is there.
pub fn layout(format: &str, src: &Path, g: &Given) -> Result<Layout> {
    let lay = match format {
        "aps_2bm" | "aps_13bm" | "aps_32id" | "aps_tomoscan_hdf5" | "sesame_beats" => {
            aps_tomoscan(src, g)
        }
        "aps_7bm" => aps_7bm(src),
        "nexus" => nexus(src, g),
        "nsls2_fxi18_h5" => nsls2_fxi18(src),
        "lnls_imx" => lnls_imx(src),
        "als_832h5" => als_832h5(src, g),
        "als_832" => als_832(src, g),
        "aps_1id" => aps_1id(src, g),
        "sls_tomcat" => sls_tomcat(src, g),
        "diamond_l12" => diamond_l12(src, g),
        "anka_topotomo" => folder(
            src,
            g,
            "radios/image_00000.tif",
            "flats/image_00000.tif",
            Some("darks/image_00000.tif"),
            false,
        ),
        // Its values read with their bytes in the other order.
        "aps_5bm" => folder(
            src,
            g,
            "sdat0000.xmt",
            "snor0000.xmt",
            Some("sdarkfile.xmt"),
            true,
        ),
        "aus_microct" => folder(
            src,
            g,
            "SAMPLE_T_0000.tif",
            "BG__BEFORE_00.tif",
            Some("DF__BEFORE_00.tif"),
            false,
        ),
        "elettra_syrmep" => folder(
            src,
            g,
            "tomo_0001.tif",
            "flat_1.tif",
            Some("dark_1.tif"),
            false,
        ),
        "petraIII_p05" => folder(
            src,
            g,
            "scan_0002/ccd/pco01/ccd_0000.tif",
            "scan_0001/ccd/pco01/ccd_0000.tif",
            Some("scan_0000/ccd/pco01/ccd_0000.tif"),
            false,
        ),
        other => {
            return refused(format!(
                "unknown format {other}: one of {}",
                FORMATS.join(", ")
            ))
        }
    }?;
    for frames in [&lay.proj, &lay.flat, &lay.dark] {
        if let Frames::Tiffs { paths, .. } = frames {
            if let Some(p) = paths.iter().find(|p| !p.is_file()) {
                return refused(format!("no {}", p.display()));
            }
        }
        if frames.is_empty() {
            return refused(format!(
                "{}: {format} names no frames of one kind",
                src.display()
            ));
        }
    }
    Ok(lay)
}

/// The `n` projections' angles, degrees: the layout's own, or `first` to
/// `last` in equal steps for a format that states none. `what` names the
/// scan in a refusal.
pub fn angles(lay: &Layout, first: Option<f64>, last: Option<f64>, what: &str) -> Result<Vec<f64>> {
    let n = lay.proj.len();
    match (&lay.theta, first, last) {
        (None, Some(a), Some(b)) => Ok((0..n)
            .map(|i| a + (b - a) * i as f64 / (n.max(2) - 1) as f64)
            .collect()),
        (None, ..) => refused(format!(
            "{what} states no angles: give the first and last projection's"
        )),
        (Some(theta), None, None) if theta.len() == n => Ok(theta.clone()),
        (Some(theta), None, None) => refused(format!(
            "{what} has {n} projections and {} angles",
            theta.len()
        )),
        (Some(_), ..) => refused(format!(
            "{what} states its own angles: a first and last angle are for a format that does not"
        )),
    }
}

/// The flats' angles, degrees, over a scan of angles `theta`: the file's
/// own, or those of the projections they were taken at. `None`: all taken
/// before the scan.
pub fn theta_white(lay: &Layout, theta: &[f64]) -> Option<Vec<f64>> {
    if let Some(white) = lay
        .theta_white
        .as_ref()
        .filter(|w| w.len() == lay.flat.len())
    {
        return Some(white.clone());
    }
    let (first, last) = (*theta.first()?, *theta.last()?);
    // Projection `i` is at first + i * step; `n` is one step past the last.
    let step = (last - first) / (theta.len().max(2) - 1) as f64;
    let at = lay.flat_at.as_ref()?;
    Some(at.iter().map(|a| first + step * a).collect())
}

// ---- HDF5 ----------------------------------------------------------------

fn open(path: &Path) -> Result<H5File> {
    H5File::open(path).map_err(|e| Refused(format!("open {}: {e}", path.display())))
}

/// Dataset `name` of `f`, if there (rust-hdf5 keys carry no leading slash).
fn dataset(f: &H5File, name: &str) -> Option<H5Dataset> {
    f.dataset(name.trim_start_matches('/')).ok()
}

/// The dimensions of a dataset.
fn shape(ds: &H5Dataset, what: &str) -> Result<Vec<usize>> {
    let dims = ds.shape().map_err(|e| Refused(format!("{what}: {e}")))?;
    Ok(dims.into_iter().map(|d| d as usize).collect())
}

/// The values of a numeric dataset.
fn numbers(ds: &H5Dataset, what: &str) -> Result<Vec<f64>> {
    let bad = |e: Hdf5Error| Refused(format!("{what}: {e}"));
    match ds.datatype().map_err(bad)? {
        DatatypeMessage::FloatingPoint { .. } => ds.read_numeric_as::<f64>().map_err(bad),
        _ => Ok(ds
            .read_numeric_as::<i64>()
            .map_err(bad)?
            .into_iter()
            .map(|v| v as f64)
            .collect()),
    }
}

fn scalar(f: &H5File, name: &str) -> Result<Option<f64>> {
    match dataset(f, name) {
        Some(ds) => Ok(numbers(&ds, name)?.first().copied()),
        None => Ok(None),
    }
}

/// Every frame of the 3-D dataset `name` of the file at `path`.
fn h5_frames(path: &Path, f: &H5File, name: &str) -> Result<Frames> {
    match dataset(f, name).map(|d| shape(&d, name)).transpose()? {
        Some(shape) if shape.len() == 3 => Ok(Frames::H5 {
            path: path.to_path_buf(),
            dataset: name.trim_start_matches('/').to_string(),
            index: (0..shape[0]).collect(),
        }),
        _ => refused(format!("{} has no 3-D {name}", path.display())),
    }
}

/// APS tomoscan HDF5 (2-BM, 13-BM, 32-ID, SESAME BEATS): `/exchange`, or
/// `/exchange<rank>` of an intermediate result.
fn aps_tomoscan(src: &Path, g: &Given) -> Result<Layout> {
    let ex = match g.exchange_rank {
        0 => "exchange".to_string(),
        rank => format!("exchange{rank}"),
    };
    let acq = "process/acquisition";
    let f = open(src)?;
    // A file whose frames were not taken holds one frame of zeros and the
    // level to use in their place.
    let frames = |name: &str, level: &str| -> Result<Option<Frames>> {
        let path = format!("{ex}/{name}");
        if let Some(ds) = dataset(&f, &path) {
            let placeholder = shape(&ds, &path)?.first() == Some(&1)
                && numbers(&ds, &path)?.iter().all(|v| *v == 0.0);
            if !placeholder {
                return h5_frames(src, &f, &path).map(Some);
            }
        }
        Ok(scalar(&f, level)?.map(|v| Frames::Level(v as f32)))
    };
    let Some(flat) = frames("data_white", &format!("{acq}/flat_fields/flat_field_value"))? else {
        return refused(format!(
            "{} has no flat field: neither {ex}/data_white nor flat_field_value",
            src.display()
        ));
    };
    let dark = frames("data_dark", &format!("{acq}/dark_fields/dark_field_value"))?
        .unwrap_or(Frames::Level(0.0));
    let rot = format!("{acq}/rotation");
    let theta = if let Some(ds) = dataset(&f, &format!("{ex}/theta")) {
        Some(numbers(&ds, "theta")?)
    } else if let (Some(start), Some(step), Some(n)) = (
        scalar(&f, &format!("{rot}/rotation_start"))?,
        scalar(&f, &format!("{rot}/rotation_step"))?,
        scalar(&f, &format!("{rot}/num_angles"))?,
    ) {
        Some((0..n as usize).map(|i| start + step * i as f64).collect())
    } else {
        None
    };
    let theta_white = match (dataset(&f, &format!("{ex}/theta_white")), &flat) {
        (Some(ds), Frames::H5 { .. }) => Some(numbers(&ds, "theta_white")?),
        _ => None,
    };
    Ok(Layout {
        theta,
        theta_white,
        ..Layout::of(h5_frames(src, &f, &format!("{ex}/data"))?, flat, dark)
    })
}

/// APS 7-BM HDF5: `/exchange/data` and `theta` alone, already normalised.
fn aps_7bm(src: &Path) -> Result<Layout> {
    let f = open(src)?;
    let theta = match dataset(&f, "exchange/theta") {
        Some(ds) => Some(numbers(&ds, "theta")?),
        None => None,
    };
    Ok(Layout {
        theta,
        ..Layout::of(
            h5_frames(src, &f, "exchange/data")?,
            Frames::Level(1.0),
            Frames::Level(0.0),
        )
    })
}

/// NeXus tomo HDF5 (NXtomo, as Diamond writes): one stack whose `image_key`
/// says projection (0), flat (1) or dark (2) of each frame. dxchange's
/// `read_nexus` does not run; this is what it documents.
fn nexus(src: &Path, g: &Given) -> Result<Layout> {
    let f = open(src)?;
    let angle_path = format!("{}/rotation_angle", g.data_path);
    let (Some(key), Some(angle)) = (dataset(&f, &g.image_key_path), dataset(&f, &angle_path))
    else {
        return refused(format!(
            "{} has no {} and {angle_path}",
            src.display(),
            g.image_key_path
        ));
    };
    let key = numbers(&key, "image_key")?;
    let angle = numbers(&angle, "rotation_angle")?;
    let of = |k: f64| -> Vec<usize> { (0..key.len()).filter(|&i| key[i] == k).collect() };
    let (proj, flat, dark) = (of(0.0), of(1.0), of(2.0));
    if proj.is_empty() || flat.is_empty() {
        return refused(format!(
            "{}: image_key names {} projections and {} flats",
            src.display(),
            proj.len(),
            flat.len()
        ));
    }
    let data = format!("{}/data", g.data_path);
    let Frames::H5 {
        path,
        dataset,
        index,
    } = h5_frames(src, &f, &data)?
    else {
        unreachable!()
    };
    if key.len() != index.len() || angle.len() != index.len() {
        return refused(format!(
            "{}: {} frames, {} image keys and {} angles",
            src.display(),
            index.len(),
            key.len(),
            angle.len()
        ));
    }
    let pick = |index: Vec<usize>| Frames::H5 {
        path: path.clone(),
        dataset: dataset.clone(),
        index,
    };
    // A flat's place is the number of projections taken before it.
    let flat_at = flat
        .iter()
        .map(|&i| proj.partition_point(|&p| p < i) as f64)
        .collect();
    Ok(Layout {
        theta: Some(proj.iter().map(|&i| angle[i]).collect()),
        flat_at: Some(flat_at),
        ..Layout::of(
            pick(proj),
            pick(flat),
            if dark.is_empty() {
                Frames::Level(0.0)
            } else {
                pick(dark)
            },
        )
    })
}

/// NSLS-II FXI (18-ID) HDF5: `img_tomo`, `img_bkg`, `img_dark`, `angle`.
fn nsls2_fxi18(src: &Path) -> Result<Layout> {
    let f = open(src)?;
    let theta = match dataset(&f, "angle") {
        Some(ds) => Some(numbers(&ds, "angle")?),
        None => None,
    };
    Ok(Layout {
        theta,
        ..Layout::of(
            h5_frames(src, &f, "img_tomo")?,
            h5_frames(src, &f, "img_bkg")?,
            h5_frames(src, &f, "img_dark")?,
        )
    })
}

/// LNLS IMX: a folder with `tomo.h5`, `tomo_flat_before.h5` and
/// `tomo_dark_before.h5`.
fn lnls_imx(src: &Path) -> Result<Layout> {
    let one = |file: &str, name: &str| -> Result<Frames> {
        let path = src.join(file);
        h5_frames(&path, &open(&path)?, name)
    };
    Ok(Layout::of(
        one("tomo.h5", "images")?,
        one("tomo_flat_before.h5", "flats")?,
        one("tomo_dark_before.h5", "darks")?,
    ))
}

/// The group of an ALS 8.3.2 file whose datasets are its frames, as its
/// path and the group: the first child, by name, of each level down to one
/// whose first child is a dataset.
fn als_group(src: &Path, f: &H5File) -> Result<(String, H5Group)> {
    let none = || Refused(format!("{} has no group of frame datasets", src.display()));
    let (mut path, mut node) = (String::new(), f.root_group());
    loop {
        let groups = node.group_names().map_err(|_| none())?;
        let datasets = node.dataset_names().map_err(|_| none())?;
        let first = groups.first().ok_or_else(none)?;
        if datasets.first().is_some_and(|d| d < first) {
            return Err(none());
        }
        node = node.group(first).map_err(|_| none())?;
        path = format!("{path}{first}/");
        let inner_groups = node.group_names().map_err(|_| none())?;
        let inner = node.dataset_names().map_err(|_| none())?;
        match (inner.first(), inner_groups.first()) {
            (Some(d), Some(g)) if d < g => break,
            (Some(_), None) => break,
            _ => {}
        }
    }
    Ok((path.trim_end_matches('/').to_string(), node))
}

/// An integer attribute, stored as a number or as its text.
fn attr_int(a: &H5Attribute) -> Option<i64> {
    match a.read_string() {
        Ok(s) => s.trim().trim_end_matches('\0').parse().ok(),
        Err(_) => a.read_numeric_as::<i64>().ok()?.first().copied(),
    }
}

/// The projections ALS 8.3.2 took flats at when `cycle` is its `i0cycle`.
fn als_flats(nproj: usize, cycle: usize) -> Vec<usize> {
    if cycle == 0 {
        return vec![0, nproj - 1];
    }
    let mut at: Vec<usize> = (0..nproj).step_by(cycle).collect();
    if at.last() != Some(&(nproj - 1)) {
        at.push(nproj - 1);
    }
    at
}

/// ALS 8.3.2 HDF5: a group of one dataset a frame, with the counts in its
/// attributes; flats are numbered by the projection they were taken at.
/// Without the flat and dark counts they are counted from the names
/// (dxchange's own count assumes a scan `i0cycle` divides).
fn als_832h5(src: &Path, g: &Given) -> Result<Layout> {
    let f = open(src)?;
    let (group, node) = als_group(src, &f)?;
    let name = group.rsplit('/').next().unwrap_or(&group).to_string();
    let int = |attr: &str| node.attr(attr).ok().and_then(|a| attr_int(&a));
    let (Some(nproj), Some(cycle)) = (int("nangles"), int("i0cycle")) else {
        return refused(format!(
            "{}: {group} has no nangles and i0cycle",
            src.display()
        ));
    };
    if nproj < 1 {
        return refused(format!("{}: nangles is {nproj}", src.display()));
    }
    let nproj = nproj as usize;
    let keys = node.dataset_names().map_err(|e| Refused(e.to_string()))?;
    let count = |tag: &str| {
        keys.iter()
            .filter(|k| k.contains(&format!("{name}{tag}_")))
            .count()
    };
    let at = (cycle >= 0).then(|| als_flats(nproj, cycle as usize));
    let nflat = match int("num_bright_field") {
        Some(n) => n as usize,
        None => count("bak") / at.as_ref().map_or(1, Vec::len),
    };
    let ndark = match int("num_dark_fields") {
        Some(n) => n as usize,
        None => count("drk"),
    };
    let (flats, flat_at) = match &at {
        None => (
            (0..nflat)
                .map(|k| format!("{name}bak_{k:04}.tif"))
                .collect(),
            None,
        ),
        Some(at) => (
            at.iter()
                .flat_map(|a| (0..nflat).map(move |k| (k, *a)))
                .map(|(k, a)| format!("{name}bak_{k:04}_{a:04}.tif"))
                .collect(),
            Some(
                at.iter()
                    .flat_map(|a| std::iter::repeat_n(*a as f64, nflat))
                    .collect(),
            ),
        ),
    };
    let ind = g.ind_tomo.clone().unwrap_or_else(|| (0..nproj).collect());
    let stack = |names: Vec<String>| Frames::H5Stack {
        path: src.to_path_buf(),
        group: group.clone(),
        names,
    };
    Ok(Layout {
        flat_at,
        ..Layout::of(
            stack(
                ind.iter()
                    .map(|i| format!("{name}_0000_{i:04}.tif"))
                    .collect(),
            ),
            stack(flats),
            stack(
                (0..ndark)
                    .map(|k| format!("{name}drk_{k:04}_{:04}.tif", nproj - 1))
                    .collect(),
            ),
        )
    })
}

// ---- TIFF sequences and their logs -----------------------------------------

fn tiffs(paths: Vec<PathBuf>) -> Frames {
    Frames::Tiffs { paths, swap: false }
}

/// `prefix` with `tail` added to its file name.
fn prefixed(prefix: &Path, tail: &str) -> PathBuf {
    let mut name = prefix.file_name().unwrap_or_default().to_os_string();
    name.push(tail);
    prefix.with_file_name(name)
}

fn log_of(prefix: &Path, tail: &str) -> Result<String> {
    let log = prefixed(prefix, tail);
    match std::fs::read(&log) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        Err(_) => refused(format!("no {}", log.display())),
    }
}

/// The runs of digits in `line`.
fn digit_runs(line: &str) -> Vec<usize> {
    line.split(|c: char| !c.is_ascii_digit())
        .filter_map(|s| s.parse().ok())
        .collect()
}

/// The stem of file name `name` split before its trailing digits, and its
/// extension with the dot.
fn numbered(name: &str) -> (&str, &str, &str) {
    let (stem, ext) = match name.rfind('.') {
        Some(dot) if dot > 0 => name.split_at(dot),
        _ => (name, ""),
    };
    let body = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    (body, &stem[body.len()..], ext)
}

/// The files named as `first` with its trailing number replaced by each of
/// `ind`, zero-padded to that number's width (dxchange's `_list_file_stack`);
/// `None`: every one there, in order.
fn stack(first: &Path, ind: Option<&[usize]>) -> Result<Vec<PathBuf>> {
    let name = first.file_name().unwrap_or_default().to_string_lossy();
    let (body, number, ext) = numbered(&name);
    let width = number.len();
    let found;
    let ind = match ind {
        Some(ind) => ind,
        None => {
            let dir = first.parent().unwrap_or(Path::new("."));
            let mut there: Vec<usize> = std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    let digits = n.strip_prefix(body)?.strip_suffix(ext)?;
                    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| digits.parse().ok())?
                })
                .collect();
            if there.is_empty() {
                return refused(format!(
                    "no {body}{}{ext} in {}",
                    "N".repeat(width.max(1)),
                    dir.display()
                ));
            }
            there.sort_unstable();
            found = there;
            &found
        }
    };
    Ok(ind
        .iter()
        .map(|i| first.with_file_name(format!("{body}{i:0width$}{ext}")))
        .collect())
}

/// ALS 8.3.2 TIFFs: `src` is the scan's name without index or extension,
/// beside its `.sct` log.
fn als_832(src: &Path, g: &Given) -> Result<Layout> {
    let log = log_of(src, ".sct")?;
    let mut n = BTreeMap::new();
    for line in log.lines() {
        // The 0 of `i0cycle` is that line's first number.
        for (word, which) in [
            ("-nangles", 0),
            ("-num_bright_field", 0),
            ("-i0cycle", 1),
            ("-num_dark_fields", 0),
        ] {
            if line.contains(word) {
                if let Some(v) = digit_runs(line).get(which) {
                    n.insert(word, *v);
                }
            }
        }
    }
    let (Some(&nproj), Some(&nflat), Some(&every), Some(&ndark)) = (
        n.get("-nangles"),
        n.get("-num_bright_field"),
        n.get("-i0cycle"),
        n.get("-num_dark_fields"),
    ) else {
        return refused(format!(
            "{} does not state -nangles, -num_bright_field, -i0cycle and -num_dark_fields",
            prefixed(src, ".sct").display()
        ));
    };
    if nproj < 1 {
        return refused(format!(
            "{}: -nangles is 0",
            prefixed(src, ".sct").display()
        ));
    }
    let (flats, flat_at): (Vec<String>, Vec<usize>) = if every > 0 {
        (0..nproj)
            .step_by(every)
            .map(|a| (format!("bak_0000_{a:04}.tif"), a))
            .unzip()
    } else {
        (0..nflat)
            .flat_map(|k| [0, nproj - 1].map(|a| (format!("bak_{k:04}_{a:04}.tif"), a)))
            .unzip()
    };
    let ind = g.ind_tomo.clone().unwrap_or_else(|| (0..nproj).collect());
    Ok(Layout {
        flat_at: Some(flat_at.into_iter().map(|a| a as f64).collect()),
        ..Layout::of(
            tiffs(
                ind.iter()
                    .map(|i| prefixed(src, &format!("_0000_{i:04}.tif")))
                    .collect(),
            ),
            tiffs(flats.iter().map(|t| prefixed(src, t)).collect()),
            tiffs(
                (0..ndark)
                    .map(|k| prefixed(src, &format!("drk_{k:04}_{:04}.tif", nproj - 1)))
                    .collect(),
            ),
        )
    })
}

/// The fields of a log line, which two or more spaces part.
fn fields(line: &str) -> Vec<&str> {
    line.trim()
        .split("  ")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

/// APS 1-ID TIFFs: `src` is the image prefix, beside its
/// `TomoStillScan.dat`, which numbers the frames of layer `layer`. As in
/// dxchange, only the flats before the scan are read.
fn aps_1id(src: &Path, g: &Given) -> Result<Layout> {
    let log_path = prefixed(src, "TomoStillScan.dat");
    let log = log_of(src, "TomoStillScan.dat")?;
    let lines: Vec<&str> = log.lines().collect();
    let mut heads: Vec<usize> = (0..lines.len())
        .filter(|&i| lines[i].contains("Beginning of tomography"))
        .collect();
    heads.push(lines.len());
    // A layer counts by its place in the log, whether or not it finished.
    let whole = |k: usize| {
        lines[heads[k]..heads[k + 1]]
            .iter()
            .any(|l| l.contains("End of the full scan"))
    };
    if g.layer + 1 >= heads.len() || !whole(g.layer) {
        let have: Vec<usize> = (0..heads.len() - 1).filter(|&k| whole(k)).collect();
        return refused(format!(
            "{} has no complete layer {}: its layers are {have:?}",
            log_path.display(),
            g.layer
        ));
    }
    let kinds = ["pre_white", "still", "post_white", "post_dark"];
    let mut seq: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let (mut turn, mut col) = (0usize, None);
    for line in &lines[heads[g.layer]..heads[g.layer + 1]] {
        if line.contains("num    nSeq") {
            col = fields(line).iter().position(|f| *f == "nSeq");
        } else if let Some(c) = col {
            if line.trim().is_empty() {
                col = None;
            } else if let Some(n) = fields(line).get(c).and_then(|f| f.parse().ok()) {
                // The block follows the `turn`-th "New omega position".
                if let Some(kind) = turn.checked_sub(1) {
                    seq.entry(kinds[kind % 4]).or_default().push(n);
                }
            }
        } else if line
            .split(':')
            .next()
            .is_some_and(|w| w.eq_ignore_ascii_case("new omega position"))
        {
            turn += 1;
        }
    }
    let of = |kind: &str| -> Result<&Vec<usize>> {
        seq.get(kind).ok_or_else(|| {
            Refused(format!(
                "{}: layer {} has no {kind} frames",
                log_path.display(),
                g.layer
            ))
        })
    };
    let first = prefixed(src, "000001.tif");
    Ok(Layout::of(
        tiffs(stack(
            &first,
            Some(g.ind_tomo.as_ref().unwrap_or(of("still")?)),
        )?),
        tiffs(stack(&first, Some(of("pre_white")?))?),
        tiffs(stack(&first, Some(of("post_dark")?))?),
    ))
}

/// SLS TOMCAT TIFFs: `src` is the scan's name without index or extension,
/// beside its `.log`: darks, then flats, then projections, in one numbering
/// from 1. As in dxchange, the flats after the scan are not read.
fn sls_tomcat(src: &Path, g: &Given) -> Result<Layout> {
    let log = log_of(src, ".log")?;
    let mut n = BTreeMap::new();
    for line in log.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() > 4 && w[0] == "Number" && ["projections", "flats", "darks"].contains(&w[2]) {
            if let Ok(v) = w[4].parse::<usize>() {
                n.insert(w[2], v);
            }
        }
    }
    let (Some(&nproj), Some(&nflat), Some(&ndark)) =
        (n.get("projections"), n.get("flats"), n.get("darks"))
    else {
        return refused(format!(
            "{} does not state the number of projections, flats and darks",
            prefixed(src, ".log").display()
        ));
    };
    let first = prefixed(src, "0001.tif");
    let flat0 = 1 + ndark;
    let proj0 = flat0 + nflat;
    let proj: Vec<usize> = g
        .ind_tomo
        .clone()
        .unwrap_or_else(|| (proj0..proj0 + nproj).collect());
    Ok(Layout::of(
        tiffs(stack(&first, Some(&proj))?),
        tiffs(stack(&first, Some(&(flat0..proj0).collect::<Vec<_>>()))?),
        tiffs(stack(&first, Some(&(1..flat0).collect::<Vec<_>>()))?),
    ))
}

/// A folder of TIFF sequences named as `proj`, `flat` and `dark` (`None`: no
/// darks; a name without a number: that one file).
fn folder(
    src: &Path,
    g: &Given,
    proj: &str,
    flat: &str,
    dark: Option<&str>,
    swap: bool,
) -> Result<Layout> {
    let seq = |name: &str, ind: &Option<Vec<usize>>| -> Result<Frames> {
        let first = src.join(name);
        let file = first.file_name().unwrap_or_default().to_string_lossy();
        let paths = if numbered(&file).1.is_empty() {
            vec![first.clone()]
        } else {
            stack(&first, ind.as_deref())?
        };
        Ok(Frames::Tiffs { paths, swap })
    };
    Ok(Layout::of(
        seq(proj, &g.ind_tomo)?,
        seq(flat, &g.ind_flat)?,
        match dark {
            Some(dark) => seq(dark, &g.ind_dark)?,
            None => Frames::Level(0.0),
        },
    ))
}

/// Diamond I12 (JEEP) TIFFs: `im_NNNNNN.tif` and the one `flat_000000.tif`.
fn diamond_l12(src: &Path, g: &Given) -> Result<Layout> {
    Ok(Layout::of(
        tiffs(stack(&src.join("im_001000.tif"), g.ind_tomo.as_deref())?),
        tiffs(vec![src.join("flat_000000.tif")]),
        Frames::Level(0.0),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lay(n: usize, theta: Option<Vec<f64>>) -> Layout {
        let index = (0..n).collect();
        let proj = Frames::H5 {
            path: "s.h5".into(),
            dataset: "exchange/data".into(),
            index,
        };
        Layout {
            theta,
            ..Layout::of(proj, Frames::Level(1.0), Frames::Level(0.0))
        }
    }

    #[test]
    fn angles_are_the_files_or_the_span_given_never_both_or_neither() {
        let stated = lay(3, Some(vec![0.0, 1.0, 2.0]));
        assert_eq!(angles(&stated, None, None, "s").unwrap(), [0.0, 1.0, 2.0]);
        let why = |r: Result<Vec<f64>>| r.unwrap_err().0;
        assert!(why(angles(&stated, Some(0.0), Some(180.0), "s")).contains("states its own"));
        assert!(why(angles(&lay(4, Some(vec![0.0])), None, None, "s")).contains("4 projections"));
        let silent = lay(5, None);
        assert_eq!(
            angles(&silent, Some(0.0), Some(180.0), "s").unwrap(),
            [0.0, 45.0, 90.0, 135.0, 180.0]
        );
        assert_eq!(
            angles(&lay(1, None), Some(7.0), Some(9.0), "s").unwrap(),
            [7.0]
        );
        for (first, last) in [(None, None), (Some(0.0), None), (None, Some(1.0))] {
            assert!(why(angles(&silent, first, last, "s")).contains("states no angles"));
        }
    }

    #[test]
    fn flats_take_the_angle_of_the_projection_they_were_taken_at() {
        let theta = [10.0, 20.0, 30.0, 40.0];
        let mut l = lay(4, None);
        assert_eq!(theta_white(&l, &theta), None);
        // Index 4 is one step past the last projection.
        l.flat_at = Some(vec![0.0, 2.0, 4.0]);
        assert_eq!(theta_white(&l, &theta), Some(vec![10.0, 30.0, 50.0]));
        // The file's own angles are used when there is one for each flat.
        l.theta_white = Some(vec![5.0]);
        assert_eq!(theta_white(&l, &theta), Some(vec![5.0]));
        l.theta_white = Some(vec![5.0, 6.0]);
        assert_eq!(theta_white(&l, &theta), Some(vec![10.0, 30.0, 50.0]));
    }

    #[test]
    fn a_file_name_splits_before_its_trailing_number() {
        assert_eq!(numbered("tomo_0001.tif"), ("tomo_", "0001", ".tif"));
        assert_eq!(numbered("flat_1.tif"), ("flat_", "1", ".tif"));
        assert_eq!(numbered("sdarkfile.xmt"), ("sdarkfile", "", ".xmt"));
        assert_eq!(numbered("scan0007"), ("scan", "0007", ""));
    }

    #[test]
    fn als_flats_are_every_cycle_and_the_last_projection() {
        assert_eq!(als_flats(4, 0), [0, 3]);
        assert_eq!(als_flats(4, 2), [0, 2, 3]);
        assert_eq!(als_flats(5, 2), [0, 2, 4]);
        assert_eq!(digit_runs("-i0cycle 12 x3"), [0, 12, 3]);
    }
}
