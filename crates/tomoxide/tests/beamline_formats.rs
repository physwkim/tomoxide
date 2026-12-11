//! Other beamlines' scans read where they lie: each layout is built to the
//! names dxchange's reader of that format looks for.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, H5Group};
use tiff::encoder::{colortype::Gray16, TiffEncoder};
use tomoxide::io::beamline::{open, open_format, Format, Projections, FORMATS};

const H: usize = 4;
const W: usize = 6;
const PROJ: u16 = 100;
const FLAT: u16 = 1000;
const DARK: u16 = 10;

/// Frame `k` of the kind whose base is `base`: every pixel its own value.
fn frame(base: u16, k: usize) -> Vec<u16> {
    (0..H * W)
        .map(|i| base + 50 * k as u16 + i as u16)
        .collect()
}

fn stack(base: u16, n: usize) -> Vec<u16> {
    (0..n).flat_map(|k| frame(base, k)).collect()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tomoxide_beamline_{}_{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn tif_of(path: &Path, w: usize, values: &[u16], swap: bool) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let values: Vec<u16> = values
        .iter()
        .map(|v| if swap { v.swap_bytes() } else { *v })
        .collect();
    let mut enc = TiffEncoder::new(BufWriter::new(File::create(path).unwrap())).unwrap();
    enc.write_image::<Gray16>(w as u32, (values.len() / w) as u32, &values)
        .unwrap();
}

fn tif(path: &Path, base: u16, k: usize) {
    tif_of(path, W, &frame(base, k), false);
}

fn frames(g: &H5Group, name: &str, base: u16, n: usize) {
    g.new_dataset::<u16>()
        .shape([n as u64, H as u64, W as u64])
        .create(name)
        .unwrap()
        .write_raw::<u16>(&stack(base, n))
        .unwrap();
}

fn numbers(g: &H5Group, name: &str, v: &[f64]) {
    g.new_dataset::<f64>()
        .shape([v.len() as u64])
        .create(name)
        .unwrap()
        .write_raw::<f64>(v)
        .unwrap();
}

const DEG: [f64; 4] = [0.0, 45.0, 90.0, 135.0];

fn tomoscan(d: &Path) -> PathBuf {
    let path = d.join("s.h5");
    let f = H5File::create(&path).unwrap();
    let ex = f.create_group("exchange").unwrap();
    frames(&ex, "data", PROJ, 4);
    frames(&ex, "data_white", FLAT, 2);
    frames(&ex, "data_dark", DARK, 1);
    numbers(&ex, "theta", &DEG);
    path
}

/// The frames in the order `key` gives their kinds, with `angle` beside.
fn nexus_of(path: &Path, key: &[i32], angle: &[f64], all: &[u16]) {
    let f = H5File::create(path).unwrap();
    let entry = f.create_group("entry1").unwrap();
    let data = entry
        .create_group("tomo_entry")
        .unwrap()
        .create_group("data")
        .unwrap();
    data.new_dataset::<u16>()
        .shape([key.len() as u64, H as u64, W as u64])
        .create("data")
        .unwrap()
        .write_raw::<u16>(all)
        .unwrap();
    numbers(&data, "rotation_angle", angle);
    entry
        .create_group("instrument")
        .unwrap()
        .create_group("image_key")
        .unwrap()
        .new_dataset::<i32>()
        .shape([key.len() as u64])
        .create("image_key")
        .unwrap()
        .write_raw::<i32>(key)
        .unwrap();
}

fn nexus(d: &Path) -> PathBuf {
    // dark, flat, four projections, flat
    let all = [
        frame(DARK, 0),
        frame(FLAT, 0),
        frame(PROJ, 0),
        frame(PROJ, 1),
        frame(PROJ, 2),
        frame(PROJ, 3),
        frame(FLAT, 1),
    ]
    .concat();
    let path = d.join("n.nxs");
    nexus_of(
        &path,
        &[2, 1, 0, 0, 0, 0, 1],
        &[0.0, 0.0, 0.0, 45.0, 90.0, 135.0, 135.0],
        &all,
    );
    path
}

fn fxi(d: &Path) -> PathBuf {
    let path = d.join("fxi.h5");
    let f = H5File::create(&path).unwrap();
    let root = f.root_group();
    frames(&root, "img_tomo", PROJ, 4);
    frames(&root, "img_bkg", FLAT, 2);
    frames(&root, "img_dark", DARK, 1);
    numbers(&root, "angle", &DEG);
    path
}

fn lnls(d: &Path) -> PathBuf {
    let path = d.join("imx");
    fs::create_dir_all(&path).unwrap();
    for (file, name, base, n) in [
        ("tomo.h5", "images", PROJ, 4),
        ("tomo_flat_before.h5", "flats", FLAT, 2),
        ("tomo_dark_before.h5", "darks", DARK, 1),
    ] {
        let f = H5File::create(path.join(file)).unwrap();
        frames(&f.root_group(), name, base, n);
    }
    path
}

/// One flat at each of projections 0, 2 and the last, numbered by them.
fn als_h5(d: &Path) -> PathBuf {
    let path = d.join("a.h5");
    let f = H5File::create(&path).unwrap();
    let g = f.create_group("scan").unwrap();
    for (name, value) in [("nangles", "4"), ("i0cycle", "2"), ("num_dark_fields", "1")] {
        g.set_attr_string(name, value).unwrap();
    }
    let one = |name: String, base: u16, k: usize| {
        g.new_dataset::<u16>()
            .shape([1, H as u64, W as u64])
            .create(&name)
            .unwrap()
            .write_raw::<u16>(&frame(base, k))
            .unwrap();
    };
    for i in 0..4 {
        one(format!("scan_0000_{i:04}.tif"), PROJ, i);
    }
    for (k, at) in [0, 2, 3].into_iter().enumerate() {
        one(format!("scanbak_0000_{at:04}.tif"), FLAT, k);
    }
    one("scandrk_0000_0003.tif".into(), DARK, 0);
    path
}

/// Two flats at each end of the scan.
fn als(d: &Path) -> PathBuf {
    let a = d.join("als");
    fs::create_dir_all(&a).unwrap();
    fs::write(
        a.join("scan.sct"),
        "-nangles 4\n-num_bright_field 2\n-i0cycle 0\n-num_dark_fields 1\n",
    )
    .unwrap();
    for i in 0..4 {
        tif(&a.join(format!("scan_0000_{i:04}.tif")), PROJ, i);
    }
    let flats = [
        "bak_0000_0000",
        "bak_0000_0003",
        "bak_0001_0000",
        "bak_0001_0003",
    ];
    for (k, name) in flats.into_iter().enumerate() {
        tif(&a.join(format!("scan{name}.tif")), FLAT, k);
    }
    tif(&a.join("scandrk_0000_0003.tif"), DARK, 0);
    a.join("scan")
}

fn tomcat(d: &Path) -> PathBuf {
    let s = d.join("sls");
    fs::create_dir_all(&s).unwrap();
    fs::write(
        s.join("scan.log"),
        "Number of projections : 4\nNumber of flats : 2\nNumber of darks : 1\n",
    )
    .unwrap();
    let order = [
        (DARK, 0),
        (FLAT, 0),
        (FLAT, 1),
        (PROJ, 0),
        (PROJ, 1),
        (PROJ, 2),
        (PROJ, 3),
    ];
    for (i, (base, k)) in order.into_iter().enumerate() {
        tif(&s.join(format!("scan{:04}.tif", i + 1)), base, k);
    }
    s.join("scan")
}

fn aps_1id(d: &Path) -> PathBuf {
    let block = |first: usize, n: usize| {
        let rows: String = (0..n)
            .map(|k| format!("{k}    {:06}    2026-01-01 00:00:0{k}    1.0\n", first + k))
            .collect();
        format!("New omega position: 0\nnum    nSeq    Date    exposure\n{rows}\n")
    };
    let s = d.join("1id");
    fs::create_dir_all(&s).unwrap();
    fs::write(
        s.join("sTomoStillScan.dat"),
        format!(
            "Beginning of tomography\nPath: /x\nImage prefix: s\n{}{}{}{}End of the full scan\n",
            block(1, 2),
            block(3, 4),
            block(7, 2),
            block(9, 1)
        ),
    )
    .unwrap();
    // pre-scan flats, the scan, post-scan flats (not read), the dark
    let order = [
        (FLAT, 0),
        (FLAT, 1),
        (PROJ, 0),
        (PROJ, 1),
        (PROJ, 2),
        (PROJ, 3),
        (0, 0),
        (0, 0),
        (DARK, 0),
    ];
    for (i, (base, k)) in order.into_iter().enumerate() {
        tif(&s.join(format!("s{:06}.tif", i + 1)), base, k);
    }
    s.join("s")
}

/// Sequences named by `name(kind, k)`; `None`: that kind has one file only.
fn folder(d: &Path, swap: bool, name: impl Fn(u16, usize) -> String) -> PathBuf {
    let f = d.join("f");
    for (base, n) in [(PROJ, 4), (FLAT, 2), (DARK, 1)] {
        for k in 0..n {
            tif_of(&f.join(name(base, k)), W, &frame(base, k), swap);
        }
    }
    f
}

fn kind(base: u16, names: [&'static str; 3]) -> &'static str {
    names[[PROJ, FLAT, DARK].iter().position(|b| *b == base).unwrap()]
}

/// The scan of `format`, and whether its files state the angles.
fn build(format: &str, d: &Path) -> (PathBuf, bool) {
    match format {
        "aps_tomoscan_hdf5" | "aps_2bm" | "aps_13bm" | "aps_32id" | "sesame_beats" => {
            (tomoscan(d), true)
        }
        "nexus" => (nexus(d), true),
        "nsls2_fxi18_h5" => (fxi(d), true),
        "lnls_imx" => (lnls(d), false),
        "als_832h5" => (als_h5(d), false),
        "als_832" => (als(d), false),
        "sls_tomcat" => (tomcat(d), false),
        "aps_1id" => (aps_1id(d), false),
        "anka_topotomo" => (
            folder(d, false, |b, k| {
                format!("{}/image_{k:05}.tif", kind(b, ["radios", "flats", "darks"]))
            }),
            false,
        ),
        "aus_microct" => (
            folder(d, false, |b, k| match b {
                PROJ => format!("SAMPLE_T_{k:04}.tif"),
                FLAT => format!("BG__BEFORE_{k:02}.tif"),
                _ => format!("DF__BEFORE_{k:02}.tif"),
            }),
            false,
        ),
        "elettra_syrmep" => (
            folder(d, false, |b, k| match b {
                PROJ => format!("tomo_{:04}.tif", k + 1),
                FLAT => format!("flat_{}.tif", k + 1),
                _ => format!("dark_{}.tif", k + 1),
            }),
            false,
        ),
        "petraIII_p05" => (
            folder(d, false, |b, k| {
                let scan = kind(b, ["scan_0002", "scan_0001", "scan_0000"]);
                format!("{scan}/ccd/pco01/ccd_{k:04}.tif")
            }),
            false,
        ),
        // Its values read with their bytes in the other order.
        "aps_5bm" => (
            folder(d, true, |b, k| match b {
                PROJ => format!("sdat{k:04}.xmt"),
                FLAT => format!("snor{k:04}.xmt"),
                _ => "sdarkfile.xmt".into(),
            }),
            false,
        ),
        other => panic!("no layout for {other}"),
    }
}

fn spanning(format: &str, stated: bool) -> Format {
    let mut f = Format::named(format);
    if !stated {
        (f.first_deg, f.last_deg) = (Some(0.0), Some(135.0));
    }
    f
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn as_f32(v: Vec<u16>) -> Vec<f32> {
    v.into_iter().map(f32::from).collect()
}

fn degrees(theta: &[f32]) -> Vec<f32> {
    theta.iter().map(|t| t.to_degrees().round()).collect()
}

/// The flats before and after the middle of each format's scan, as the
/// frame numbers of [`FLAT`], and the angle the later set was taken at.
fn flats_of(format: &str) -> (Vec<usize>, Vec<usize>, f32) {
    match format {
        "nexus" => (vec![0], vec![1], 180.0),
        "als_832h5" => (vec![0], vec![1, 2], 112.5),
        "als_832" => (vec![0, 2], vec![1, 3], 135.0),
        _ => (vec![0, 1], vec![], 0.0),
    }
}

fn pick(base: u16, ks: &[usize]) -> Vec<f32> {
    as_f32(ks.iter().flat_map(|&k| frame(base, k)).collect())
}

/// Rows `[r0, r1)` of `[frame, H, W]` values.
fn rows(v: &[f32], r0: usize, r1: usize) -> Vec<f32> {
    v.chunks(H * W)
        .flat_map(|f| f[r0 * W..r1 * W].to_vec())
        .collect()
}

#[test]
fn each_format_reads_as_the_scan_it_holds() {
    let made: Vec<&str> = FORMATS
        .into_iter()
        .filter(|f| !["aps_7bm", "diamond_l12"].contains(f))
        .collect();
    assert_eq!(made.len(), 17);
    for format in made {
        let d = dir(format);
        let (path, stated) = build(format, &d);
        let mut r = open_format(text(&path), &spanning(format, stated))
            .unwrap_or_else(|e| panic!("{format}: {e}"));
        let (before, after, at) = flats_of(format);
        let nflat = before.len() + after.len();
        assert_eq!(r.read_sizes().unwrap(), (4, H, W, nflat, 1), "{format}");
        assert_eq!(
            degrees(&r.read_theta().unwrap()),
            DEG.map(|d| d as f32),
            "{format}"
        );

        let all = r.read_all().unwrap();
        let proj = as_f32(stack(PROJ, 4));
        assert_eq!(all.data.array.as_slice().unwrap(), &proj[..], "{format}");
        assert_eq!(degrees(&all.theta), DEG.map(|d| d as f32), "{format}");
        let flat = all.flat.unwrap();
        assert_eq!(
            flat.array.as_slice().unwrap(),
            &pick(FLAT, &before)[..],
            "{format}"
        );
        match &flat.after {
            None => assert!(after.is_empty(), "{format}"),
            Some(a) => {
                assert_eq!(
                    a.array.as_slice().unwrap(),
                    &pick(FLAT, &after)[..],
                    "{format}"
                );
                let weight: Vec<f32> = DEG.iter().map(|d| *d as f32 / at).collect();
                for (got, want) in a.weight.iter().zip(&weight) {
                    assert!((got - want).abs() < 1e-5, "{format}: {:?}", a.weight);
                }
            }
        }
        let dark = all.dark.unwrap();
        assert_eq!(
            dark.array.as_slice().unwrap(),
            &pick(DARK, &[0])[..],
            "{format}"
        );

        // One frame at a time, as a browser pages them.
        let paged = Projections::open(text(&path), Some(&spanning(format, stated))).unwrap();
        for i in 0..4 {
            let frame = (H, W, proj[i * H * W..(i + 1) * H * W].to_vec());
            assert_eq!(paged.frame(i).unwrap(), frame, "{format}");
        }
        assert!(paged.frame(4).is_err(), "{format}");

        // A band of rows is those rows of every frame, by either call.
        let band = r.read_chunk(1, 3).unwrap();
        assert_eq!(band.data.array.dim(), (4, 2, W), "{format}");
        assert_eq!(
            band.data.array.as_slice().unwrap(),
            &rows(&proj, 1, 3)[..],
            "{format}"
        );
        let mut into = vec![0.0; 4 * 2 * W];
        let aux = r.read_chunk_into(1, 3, &mut into).unwrap();
        assert_eq!(into, rows(&proj, 1, 3), "{format}");
        let (band_flat, aux_flat) = (band.flat.unwrap(), aux.flat.unwrap());
        assert_eq!(band_flat.array, aux_flat.array, "{format}");
        assert_eq!(
            aux_flat.array.as_slice().unwrap(),
            &rows(&pick(FLAT, &before), 1, 3)[..],
            "{format}"
        );
        assert_eq!(
            aux.dark.unwrap().array.as_slice().unwrap(),
            &rows(&pick(DARK, &[0]), 1, 3)[..],
            "{format}"
        );
        fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn frames_without_flats_or_darks_get_the_ones_that_change_nothing() {
    let d = dir("none");
    let path = d.join("7bm.h5");
    {
        let f = H5File::create(&path).unwrap();
        let ex = f.create_group("exchange").unwrap();
        ex.new_dataset::<f32>()
            .shape([4, H as u64, W as u64])
            .create("data")
            .unwrap()
            .write_raw::<f32>(&as_f32(stack(PROJ, 4)))
            .unwrap();
        numbers(&ex, "theta", &DEG);
    }
    let all = open_format(text(&path), &Format::named("aps_7bm"))
        .unwrap()
        .read_all()
        .unwrap();
    assert_eq!(
        all.data.array.as_slice().unwrap(),
        &as_f32(stack(PROJ, 4))[..]
    );
    let (flat, dark) = (all.flat.unwrap().array, all.dark.unwrap().array);
    assert_eq!((flat.dim(), dark.dim()), ((1, H, W), (1, H, W)));
    assert!(flat.iter().all(|v| *v == 1.0) && dark.iter().all(|v| *v == 0.0));

    let i12 = d.join("i12");
    for i in 0..4 {
        tif(&i12.join(format!("im_{:06}.tif", 1000 + i)), PROJ, i);
    }
    tif(&i12.join("flat_000000.tif"), FLAT, 0);
    let all = open_format(text(&i12), &spanning("diamond_l12", false))
        .unwrap()
        .read_all()
        .unwrap();
    assert_eq!(
        all.data.array.as_slice().unwrap(),
        &as_f32(stack(PROJ, 4))[..]
    );
    assert_eq!(
        all.flat.unwrap().array.as_slice().unwrap(),
        &pick(FLAT, &[0])[..]
    );
    assert!(all.dark.unwrap().array.iter().all(|v| *v == 0.0));
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_tomoscan_file_without_frames_or_angles_takes_what_it_states_instead() {
    let d = dir("levels");
    let path = d.join("s.h5");
    {
        let f = H5File::create(&path).unwrap();
        let ex = f.create_group("exchange3").unwrap();
        frames(&ex, "data", PROJ, 4);
        ex.new_dataset::<u16>()
            .shape([1, H as u64, W as u64])
            .create("data_white")
            .unwrap()
            .write_raw::<u16>(&[0; H * W])
            .unwrap();
        let acq = f
            .create_group("process")
            .unwrap()
            .create_group("acquisition")
            .unwrap();
        numbers(
            &acq.create_group("flat_fields").unwrap(),
            "flat_field_value",
            &[2000.0],
        );
        numbers(
            &acq.create_group("dark_fields").unwrap(),
            "dark_field_value",
            &[7.0],
        );
        let rot = acq.create_group("rotation").unwrap();
        numbers(&rot, "rotation_start", &[10.0]);
        numbers(&rot, "rotation_step", &[0.5]);
        rot.new_dataset::<i32>()
            .shape([1])
            .create("num_angles")
            .unwrap()
            .write_raw::<i32>(&[4])
            .unwrap();
    }
    let mut format = Format::named("aps_32id");
    format.given.exchange_rank = 3;
    let all = open_format(text(&path), &format)
        .unwrap()
        .read_all()
        .unwrap();
    assert!(all.flat.unwrap().array.iter().all(|v| *v == 2000.0));
    assert!(all.dark.unwrap().array.iter().all(|v| *v == 7.0));
    let deg: Vec<f32> = all.theta.iter().map(|t| t.to_degrees()).collect();
    for (got, want) in deg.iter().zip([10.0, 10.5, 11.0, 11.5]) {
        assert!((got - want).abs() < 1e-4, "{deg:?}");
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn the_file_numbers_to_read_may_be_given() {
    let d = dir("numbers");
    let (path, _) = build("elettra_syrmep", &d);
    let mut format = spanning("elettra_syrmep", false);
    format.given.ind_tomo = Some(vec![2, 4]);
    format.given.ind_flat = Some(vec![2]);
    let all = open_format(text(&path), &format)
        .unwrap()
        .read_all()
        .unwrap();
    assert_eq!(all.data.array.as_slice().unwrap(), &pick(PROJ, &[1, 3])[..]);
    assert_eq!(
        all.flat.unwrap().array.as_slice().unwrap(),
        &pick(FLAT, &[1])[..]
    );
    assert_eq!(degrees(&all.theta), [0.0, 135.0]);
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_scan_is_refused_for_what_cannot_be_read() {
    let d = dir("refused");
    let (path, _) = build("elettra_syrmep", &d);
    let refused = |path: &Path, format: &Format, why: &str| {
        let e = match open_format(text(path), format).and_then(|mut r| r.read_all()) {
            Ok(_) => panic!("{} was read; expected: {why}", format.name),
            Err(e) => e.to_string(),
        };
        assert!(e.contains(why), "{e}\n  expected: {why}");
    };
    let syrmep = spanning("elettra_syrmep", false);
    refused(&path, &Format::named("elettra_syrmep"), "states no angles");
    let mut ninth = syrmep.clone();
    ninth.given.ind_tomo = Some(vec![9]);
    refused(&path, &ninth, "tomo_0009.tif");
    refused(
        &path,
        &spanning("anka_topotomo", false),
        "no image_NNNNN.tif",
    );
    refused(&path, &spanning("nowhere", false), "unknown format nowhere");
    // A frame of another size is named when it is read.
    tif_of(&path.join("flat_3.tif"), W + 1, &[0; H * (W + 1)], false);
    refused(&path, &syrmep, "flat_3.tif");
    fs::remove_file(path.join("flat_3.tif")).unwrap();

    let h5 = tomoscan(&d);
    let mut own = Format::named("aps_2bm");
    (own.first_deg, own.last_deg) = (Some(0.0), Some(180.0));
    refused(&h5, &own, "states its own angles");
    let mut second = Format::named("aps_2bm");
    second.given.exchange_rank = 2;
    refused(&h5, &second, "no flat field");
    refused(
        &d.join("missing.h5"),
        &Format::named("aps_2bm"),
        "missing.h5",
    );
    fs::remove_dir_all(d).unwrap();
}

/// Without a format the file is a DXchange one, as before.
#[test]
fn no_format_is_the_dxchange_file() {
    let d = dir("plain");
    let path = tomoscan(&d);
    let mut r = open(text(&path), None).unwrap();
    assert_eq!(r.read_sizes().unwrap(), (4, H, W, 2, 1));
    let paged = Projections::open(text(&path), None).unwrap();
    let all = r.read_all().unwrap();
    let frame = all.data.array.as_slice().unwrap()[H * W..2 * H * W].to_vec();
    assert_eq!(paged.frame(1).unwrap(), (H, W, frame));
    fs::remove_dir_all(d).unwrap();
}
