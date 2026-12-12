//! What a wrong axis does to a round sample in a half-turn scan, and what the
//! focus must make of it: the sample moves whole, its edges still sharp, and
//! faint bands run from it across the empty field. The bands add gradient,
//! so a score of gradient energy rose away from the axis on TXM scans; the
//! focus must fall there.

use ndarray::Array2;
use tomoxide::recon::center::slice_focus;

const N: usize = 128;

/// A sharp disk of radius 24 about `(cy, cx)` on an empty field, with the
/// same faint noise wherever it is drawn.
fn disk(cy: f32, cx: f32) -> Array2<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    Array2::from_shape_fn((N, N), |(y, x)| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let noise = 0.01 * ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5);
        let r = (y as f32 - cy).hypot(x as f32 - cx);
        f32::from(u8::from(r < 24.0)) + noise
    })
}

#[test]
fn bands_across_the_empty_field_lower_the_focus() {
    let c = N as f32 / 2.0;
    let moved = disk(c + 6.0, c);
    let mut banded = moved.clone();
    // Two bands the disk's width apart, 1/10 of its contrast, top to bottom.
    for ((_, x), v) in banded.indexed_iter_mut() {
        if (x as f32 - (c - 24.0)).abs() < 4.0 || (x as f32 - (c + 24.0)).abs() < 4.0 {
            *v += 0.1;
        }
    }
    let (clear, smeared) = (slice_focus(&moved.view()), slice_focus(&banded.view()));
    assert!(
        smeared < 0.9 * clear,
        "the banded slice scores {smeared} against {clear} without the bands"
    );
    // Moving the sample alone costs it next to nothing: the bands are what a
    // wrong axis can be told by.
    let on_axis = slice_focus(&disk(c, c).view());
    assert!((clear / on_axis - 1.0).abs() < 0.02, "{clear} vs {on_axis}");
}

/// White noise scores 0 at any level, as an empty slice does: noise alone,
/// however strong, does not outrank a sample.
#[test]
fn white_noise_scores_zero_at_any_level() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f64 + 0.5) / (1u64 << 24) as f64
    };
    // Box–Muller: |∇| of Gaussian noise is Rayleigh.
    let noise = Array2::from_shape_simple_fn((N, N), || {
        let (u, v) = (uniform(), uniform());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    });
    let c = N as f32 / 2.0;
    let sample = slice_focus(&disk(c, c).view());
    for level in [1e-3f32, 1.0, 1e3] {
        let f = slice_focus(&noise.mapv(|v| v * level).view());
        // mean |∇|² of unit noise is 4; 1% of it is the spread of 2/√π over
        // this many pixels.
        let bound = 0.04 * f64::from(level).powi(2);
        assert!(f.abs() < bound, "noise at {level} scores {f}, past {bound}");
    }
    assert!(sample > 100.0 * 0.04 * 1e-6, "{sample}");
}

/// A gradient spread more evenly than noise's is no focus either: a ramp, or a
/// checkerboard at the pixel pitch, scores 0, not below it, where blurring it
/// would raise the score.
#[test]
fn smoother_than_noise_scores_zero() {
    let ramp = Array2::from_shape_fn((N, N), |(_, x)| x as f32 / N as f32);
    let board = Array2::from_shape_fn((N, N), |(y, x)| ((y / 3 + x / 3) % 2) as f32);
    assert_eq!(slice_focus(&ramp.view()), 0.0);
    assert_eq!(slice_focus(&board.view()), 0.0);
}
