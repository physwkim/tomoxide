//! The distortion options reach the read: a build without the `distortion`
//! feature refuses them; one with it gives the same slices for a whole run, a
//! `--start_row/--end_row` band and the row-chunked `recon_steps`, from a
//! coefficient file or the same model given inline.

use std::process::{Command, Output};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../tomoxide/tests/fixtures/streaming_dxchange.h5"
);

fn out_base(out: &str) -> String {
    format!("{}/{out}", env!("CARGO_TARGET_TMPDIR"))
}

/// A discorpy text file whose model moves the fixture's rows by up to a pixel.
fn coefficients() -> String {
    let path = out_base("distortion_coef.txt");
    std::fs::write(
        &path,
        "xcenter = 30.0\nycenter = 2.5\nfactor0 = 1.0\nfactor1 = -8.0e-3\n",
    )
    .unwrap();
    path
}

const FILE_MODEL: &[&str] = &["--distortion_file"];
const INLINE_MODEL: &[&str] = &[
    "--distortion_center=30.0,2.5",
    "--distortion_coeffs=1.0,-8.0e-3",
];

fn fbp(subcommand: &str, out: &str, extra: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tomoxide"));
    cmd.args(["--backend", "cpu", subcommand, FIXTURE])
        .args(["--algorithm", "fbp"])
        .args(["--save_format", "h5", "--output", &out_base(out)]);
    for arg in extra {
        cmd.arg(arg);
        if *arg == "--distortion_file" {
            cmd.arg(coefficients());
        }
    }
    cmd.output().unwrap()
}

#[cfg(not(feature = "distortion"))]
#[test]
fn a_build_without_the_feature_refuses_the_file() {
    let o = fbp("recon", "distortion_refused", FILE_MODEL);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success());
    assert!(err.contains("`distortion` feature"), "{err}");
    let o = fbp("recon", "distortion_refused_inline", INLINE_MODEL);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success());
    assert!(err.contains("`distortion` feature"), "{err}");
}

#[cfg(feature = "distortion")]
mod with_feature {
    use super::*;

    /// Reconstruct and read back `(ny, nx, slices [row0, row1))`.
    fn slices(subcommand: &str, out: &str, extra: &[&str], rows: (usize, usize)) -> Vec<f32> {
        let o = fbp(subcommand, out, extra);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let path = format!("{}.h5", out_base(out));
        tomoxide::io::read_h5_band(&path, "/exchange/data", rows.0, rows.1)
            .unwrap()
            .3
    }

    #[test]
    fn distortion_band_reconstructs_the_full_runs_rows() {
        let full = slices("recon", "distortion_full", FILE_MODEL, (2, 4));
        let band = [FILE_MODEL, &["--start_row", "2", "--end_row", "4"]].concat();
        assert_eq!(full, slices("recon", "distortion_band", &band, (2, 4)));
        // The file changes the result.
        assert_ne!(full, slices("recon", "distortion_none", &[], (2, 4)));
    }

    #[test]
    fn inline_coefficients_equal_the_file() {
        let file = slices("recon", "distortion_by_file", FILE_MODEL, (0, 6));
        let inline = slices("recon", "distortion_inline", INLINE_MODEL, (0, 6));
        assert_eq!(file, inline);
    }

    #[test]
    fn recon_steps_reads_through_the_correction() {
        let whole = slices("recon", "distortion_whole", FILE_MODEL, (0, 6));
        let steps = slices("recon_steps", "distortion_steps", FILE_MODEL, (0, 6));
        assert_eq!(whole, steps);
        let chunked = [FILE_MODEL, &["--chunk", "2"]].concat();
        assert_eq!(
            whole,
            slices("recon_steps", "distortion_steps_2", &chunked, (0, 6))
        );
    }

    #[test]
    fn crop_edges_shrinks_the_volume_on_every_side() {
        let cropped = [FILE_MODEL, &["--distortion_crop_edges", "1"]].concat();
        let o = fbp("recon", "distortion_crop", &cropped);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let dims = |out: &str| {
            let (nz, ny, nx) =
                tomoxide::io::read_h5_sizes(&format!("{}.h5", out_base(out)), "/exchange/data")
                    .unwrap();
            (nz, ny, nx)
        };
        let _ = slices("recon", "distortion_uncropped", FILE_MODEL, (0, 6));
        let (nz, ny, nx) = dims("distortion_uncropped");
        assert_eq!(dims("distortion_crop"), (nz - 2, ny - 2, nx - 2));
    }
}
