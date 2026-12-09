//! `--format` reaches the read: the fixture is laid out as an APS tomoscan
//! file too, so read as one it reconstructs to the same slices by `recon`,
//! a `--start_row/--end_row` band and the row-chunked `recon_steps`.

use std::process::{Command, Output};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../tomoxide/tests/fixtures/streaming_dxchange.h5"
);
const TOMOSCAN: &[&str] = &["--format", "aps_tomoscan_hdf5"];

fn out_base(out: &str) -> String {
    format!("{}/{out}", env!("CARGO_TARGET_TMPDIR"))
}

fn run(subcommand: &str, out: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tomoxide"))
        .args(["--backend", "cpu", subcommand, FIXTURE])
        .args(["--algorithm", "fbp"])
        .args(["--save_format", "h5", "--output", &out_base(out)])
        .args(extra)
        .output()
        .unwrap()
}

/// Reconstruct and read back slices `[row0, row1)`.
fn slices(subcommand: &str, out: &str, extra: &[&str], rows: (usize, usize)) -> Vec<f32> {
    let o = run(subcommand, out, extra);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let path = format!("{}.h5", out_base(out));
    tomoxide::io::read_h5_band(&path, "/exchange/data", rows.0, rows.1)
        .unwrap()
        .3
}

#[test]
fn a_format_reads_the_scan_the_dxchange_reader_does() {
    let plain = slices("recon", "format_plain", &[], (0, 6));
    assert!(plain.iter().any(|v| *v != 0.0));
    assert_eq!(plain, slices("recon", "format_whole", TOMOSCAN, (0, 6)));
    let band = [TOMOSCAN, &["--start_row", "2", "--end_row", "4"]].concat();
    let rows = slices("recon", "format_band", &band, (2, 4));
    assert_eq!(rows, slices("recon", "format_plain", &[], (2, 4)));
    let chunked = [TOMOSCAN, &["--chunk", "2"]].concat();
    assert_eq!(
        plain,
        slices("recon_steps", "format_steps", &chunked, (0, 6))
    );
}

#[test]
fn what_a_format_cannot_read_is_refused() {
    let refused = |extra: &[&str], why: &str| {
        let o = run("recon", "format_refused", extra);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && err.contains(why), "{err}");
    };
    let own = [TOMOSCAN, &["--first_deg", "0", "--last_deg", "180"]].concat();
    refused(&own, "states its own angles");
    refused(&["--format", "nowhere"], "unknown format nowhere");
    refused(&["--format", "nexus"], "image_key");
    refused(&["--format", "elettra_syrmep"], "tomo_NNNN.tif");
    // The angles are a format's: a DXchange file states its own.
    refused(&["--first_deg", "0"], "first_deg is for a file_format");
}
