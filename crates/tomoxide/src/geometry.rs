//! Acquisition geometry: angles, rotation center, beam type, detector.
//!
//! See `docs/ARCHITECTURE.md` §1.

use crate::error::{Error, Result};

/// Projection angles in radians.
#[derive(Clone, Debug)]
pub struct Angles(pub Vec<f32>);

impl Angles {
    /// `nang` uniformly spaced angles over `[ang1, ang2)` radians.
    ///
    /// Mirrors tomopy `sim/project.py::angles` (default `0..π`).
    pub fn uniform(nang: usize, ang1: f32, ang2: f32) -> Self {
        if nang == 0 {
            return Angles(Vec::new());
        }
        let step = (ang2 - ang1) / nang as f32;
        Angles((0..nang).map(|i| ang1 + step * i as f32).collect())
    }

    /// Number of angles.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are no angles.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Rotation-axis position, in detector-column coordinates.
///
/// tomopy accepts a per-slice center array; tomocupy searches it per chunk.
#[derive(Clone, Debug)]
pub enum Center {
    /// One center shared by every slice.
    Scalar(f32),
    /// One center per detector row (slice).
    PerRow(Vec<f32>),
}

impl Center {
    /// The center for row `row`.
    pub fn at(&self, row: usize) -> f32 {
        match self {
            Center::Scalar(c) => *c,
            Center::PerRow(v) => v[row],
        }
    }
}

/// Beam geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Beam {
    /// Parallel-beam (synchrotron); slices reconstruct independently.
    Parallel,
    /// Cone-beam with the given source-to-sample distance.
    Cone {
        /// Source-to-sample distance (same units as `pixel_size`).
        source_dist: f32,
    },
    /// Laminography with the given pitch angle `phi` in radians (tomocupy).
    Laminography {
        /// Laminographic tilt angle in radians.
        phi: f32,
    },
}

impl Beam {
    /// Laminography beam for a rotation-axis tilt of `tilt_deg` degrees.
    pub fn laminography(tilt_deg: f32) -> Self {
        Beam::Laminography {
            phi: lamino_phi(tilt_deg),
        }
    }
}

/// Beam pitch `phi = π/2 + tilt_deg·π/180` (radians) for a rotation-axis tilt
/// in degrees — tomocupy's `--lamino_angle` convention. The only tilt→phi
/// conversion; [`lamino_tilt_deg`] is its inverse.
pub fn lamino_phi(tilt_deg: f32) -> f32 {
    std::f32::consts::FRAC_PI_2 + tilt_deg * std::f32::consts::PI / 180.0
}

/// Rotation-axis tilt in degrees for beam pitch `phi` (inverse of
/// [`lamino_phi`]).
pub fn lamino_tilt_deg(phi: f32) -> f32 {
    (phi - std::f32::consts::FRAC_PI_2) * 180.0 / std::f32::consts::PI
}

/// Detector dimensions and pixel size.
#[derive(Clone, Copy, Debug)]
pub struct Detector {
    /// Width in pixels (detector columns).
    pub width: usize,
    /// Height in pixels (detector rows).
    pub height: usize,
    /// Physical pixel size (cm), used by phase retrieval and cone-beam.
    pub pixel_size: f32,
}

/// Full acquisition geometry passed to projectors/backprojectors.
#[derive(Clone, Debug)]
pub struct Geometry {
    /// Projection angles (radians).
    pub angles: Angles,
    /// Rotation-axis position.
    pub center: Center,
    /// Beam type.
    pub beam: Beam,
    /// Detector description.
    pub detector: Detector,
}

impl Geometry {
    /// A minimal parallel-beam geometry centred on the detector midline.
    pub fn parallel(angles: Angles, width: usize, height: usize, pixel_size: f32) -> Self {
        Geometry {
            center: Center::Scalar(width as f32 / 2.0),
            angles,
            beam: Beam::Parallel,
            detector: Detector {
                width,
                height,
                pixel_size,
            },
        }
    }

    /// [`angle_weights`] of these angles under this beam.
    pub fn angle_weights(&self) -> Option<Vec<f32>> {
        angle_weights(&self.angles.0, self.beam)
    }

    /// Where every projection saw the sample, slice by slice, in a `depth`-deep
    /// reconstruction. A voxel at radius `r` from the rotation axis and height
    /// `h = z − depth/2` reaches detector row `h·cos t ± r·sin t` from the
    /// middle and column `c ± r`, so it stayed on the detector all the way round
    /// iff `r ≤ min(c, W − c)` and `|h|·cos t + r·sin t ≤ H/2`. Outside that
    /// radius a slice is built from a partial orbit, and its texture is not the
    /// sample's. Parallel beam is the `t = 0` case. Cone beam is refused: its
    /// magnification makes the bound depend on the source distance.
    pub fn valid_fov(&self, depth: usize) -> Result<ValidFov> {
        let tilt = match self.beam {
            Beam::Parallel => 0.0,
            Beam::Laminography { phi } => f64::from(lamino_tilt_deg(phi)).to_radians(),
            Beam::Cone { .. } => {
                return Err(Error::InvalidParam(
                    "valid_fov: cone beam has no parallel-projection field of view".into(),
                ))
            }
        };
        let w = self.detector.width as f64;
        let lateral = |c: f32| f64::from(c).min(w - f64::from(c));
        let r_lateral = match &self.center {
            Center::Scalar(c) => lateral(*c),
            Center::PerRow(v) => v.iter().map(|&c| lateral(c)).fold(f64::INFINITY, f64::min),
        }
        .max(0.0);
        let (sin, cos) = (tilt.sin().abs(), tilt.cos());
        let half_h = self.detector.height as f64 / 2.0;
        let radius = (0..depth)
            .map(|z| {
                let reach = half_h - (z as f64 - depth as f64 / 2.0).abs() * cos;
                let r = if sin > 0.0 {
                    reach / sin
                } else if reach >= 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                r.clamp(0.0, r_lateral)
            })
            .collect();
        Ok(ValidFov { r_lateral, radius })
    }
}

/// Each projection's share of the angular integral an analytic
/// reconstruction sums, the even share `period / n` being 1: half the angle
/// to each neighbour on the circle the angles close. That is the full turn,
/// except for a parallel-beam scan that leaves a wedge of it: θ + π is the
/// same ray reversed, so its angles close at π, and frames past a half turn
/// share their rays with the first ones. (A parallel-beam scan that closes the
/// full turn is right either way where both sides of the axis are on the
/// detector; where one is not, each ray was seen once and only 2π is.)
/// Even shares are right only for evenly spaced angles: angles stretched or
/// shrunk leave the seam between the last frame and the first wider or
/// narrower than the steps. A gap over four median steps is a wedge no frame
/// sampled, not a step, and counts as one median step. `None` when every share
/// is within 1e-3 of 1, as evenly spaced f32 angles are (their shares miss 1 by
/// ~1e-5): those are reconstructed exactly as before.
pub fn angle_weights(a: &[f32], beam: Beam) -> Option<Vec<f32>> {
    const PI: f64 = std::f64::consts::PI;
    let n = a.len();
    if n < 3 || a.iter().any(|t| !t.is_finite()) {
        return None;
    }
    let full = AngleGaps::on_circle(a, 2.0 * PI);
    let mut sorted = full.gap.clone();
    sorted.sort_by(f64::total_cmp);
    // Folded frames fall between one another: the step is the full turn's.
    let (median, widest) = (sorted[n / 2], sorted[n - 1]);
    if median <= 0.0 {
        return None;
    }
    let closes_full_turn = widest <= 4.0 * median && widest < PI;
    let AngleGaps { order, gap } = if beam == Beam::Parallel && !closes_full_turn {
        AngleGaps::on_circle(a, PI)
    } else {
        full
    };
    let counted = |g: f64| if g > 4.0 * median { median } else { g };
    let mut share = vec![0.0f64; n];
    for j in 0..n {
        share[order[j]] = (counted(gap[(j + n - 1) % n]) + counted(gap[j])) / 2.0;
    }
    let mean = share.iter().sum::<f64>() / n as f64;
    let w: Vec<f32> = share.iter().map(|s| (s / mean) as f32).collect();
    w.iter().any(|w| (w - 1.0).abs() > 1e-3).then_some(w)
}

/// Angles in their order round a circle, and `gap[j]` from the `j`-th in that
/// order to the next, the last to the first.
struct AngleGaps {
    order: Vec<usize>,
    gap: Vec<f64>,
}

impl AngleGaps {
    fn on_circle(a: &[f32], period: f64) -> Self {
        let n = a.len();
        let lo = f64::from(a.iter().copied().fold(f32::INFINITY, f32::min));
        let x: Vec<f64> = a
            .iter()
            .map(|&t| (f64::from(t) - lo).rem_euclid(period))
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
        let gap = (0..n)
            .map(|j| {
                let next = if j + 1 < n {
                    x[order[j + 1]]
                } else {
                    x[order[0]] + period
                };
                next - x[order[j]]
            })
            .collect();
        AngleGaps { order, gap }
    }
}

/// From [`Geometry::valid_fov`]: the disk about the rotation axis — the
/// reconstruction's centre — that every projection saw, per slice.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidFov {
    /// `min(c, W − c)`: the radius the detector width allows at any height
    /// (the tightest row of a per-row centre).
    pub r_lateral: f64,
    /// Per slice `z`, the valid radius in pixels: `r_lateral` near the middle,
    /// shrinking to 0 where `|h|·cos t` reaches `H/2`.
    pub radius: Vec<f64>,
}

impl ValidFov {
    /// The inclusive slice range whose whole `r_lateral` disk is valid; `None`
    /// when no slice is.
    pub fn full_z(&self) -> Option<(usize, usize)> {
        let full = |r: &f64| *r >= self.r_lateral;
        Some((
            self.radius.iter().position(full)?,
            self.radius.iter().rposition(full)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lamino_phi_is_tomocupy_convention_and_inverts() {
        assert_eq!(lamino_phi(0.0), std::f32::consts::FRAC_PI_2);
        assert!((lamino_phi(20.0) - (90.0f32 + 20.0).to_radians()).abs() < 1e-6);
        assert_eq!(
            Beam::laminography(20.0),
            Beam::Laminography {
                phi: lamino_phi(20.0)
            }
        );
        for d in [-30.0f32, 0.0, 17.5, 20.0, 35.0] {
            assert!((lamino_tilt_deg(lamino_phi(d)) - d).abs() < 1e-4, "{d}");
        }
    }

    fn lamino(center: f32, n: usize, tilt_deg: f32) -> Geometry {
        Geometry {
            beam: Beam::laminography(tilt_deg),
            center: Center::Scalar(center),
            ..Geometry::parallel(Angles(vec![0.0]), n, n, 1.0)
        }
    }

    /// The 261003 scan at bin 2 (axis 504 of 1024, 20°) is whole for
    /// `|h| ≤ (512 − 504·sin t)/cos t = 361.4` and blind at `512/cos t = 544.9`;
    /// at full resolution the bound is 722.8.
    #[test]
    fn valid_fov_bounds_the_laminography_disk_by_height() {
        let fov = lamino(504.0, 1024, 20.0).valid_fov(1090).unwrap();
        assert_eq!(fov.r_lateral, 504.0);
        assert_eq!(fov.full_z(), Some((545 - 361, 545 + 361)));
        assert_eq!(fov.radius[545], 504.0);
        assert!(fov.radius[545 - 362] < 504.0);
        assert_eq!(fov.radius[0], 0.0);
        let full = lamino(1008.0, 2048, 20.0).valid_fov(2180).unwrap();
        assert_eq!(full.full_z(), Some((1090 - 722, 1090 + 722)));
    }

    #[test]
    fn valid_fov_parallel_is_the_lateral_disk_on_every_detector_row() {
        let mut g = Geometry::parallel(Angles(vec![0.0]), 100, 50, 1.0);
        g.center = Center::PerRow(vec![40.0, 70.0]);
        let fov = g.valid_fov(60).unwrap();
        assert_eq!(fov.r_lateral, 30.0);
        assert_eq!(fov.full_z(), Some((5, 55)));
        assert_eq!(fov.radius[4], 0.0);
        g.beam = Beam::Cone { source_dist: 1.0 };
        assert!(matches!(g.valid_fov(60), Err(Error::InvalidParam(_))));
    }

    fn turn(beam: Beam, theta: Vec<f32>) -> Geometry {
        Geometry {
            beam,
            ..Geometry::parallel(Angles(theta), 8, 8, 1.0)
        }
    }

    #[test]
    fn evenly_spaced_angles_and_a_wedge_have_no_weights() {
        use std::f32::consts::PI;
        let lam = Beam::laminography(20.0);
        assert_eq!(
            turn(Beam::Parallel, Angles::uniform(181, 0.0, PI).0).angle_weights(),
            None
        );
        assert_eq!(
            turn(Beam::Parallel, Angles::uniform(571, 0.0, 2.0 * PI).0).angle_weights(),
            None
        );
        assert_eq!(
            turn(lam, Angles::uniform(571, 0.0, 2.0 * PI).0).angle_weights(),
            None
        );
        // 120° of a half turn: the 60° no frame saw counts as one step.
        assert_eq!(
            turn(Beam::Parallel, Angles::uniform(120, 0.0, PI * 2.0 / 3.0).0).angle_weights(),
            None
        );
    }

    /// A 360° scan whose stage turned 1% further, listed last frame first:
    /// every step is 1.01 of an even one, and the seam between the last frame
    /// and the first takes the rest of the turn.
    #[test]
    fn a_stretched_turn_weighs_the_frames_at_its_seam_by_what_it_leaves() {
        let n = 90;
        let even = 2.0 * std::f64::consts::PI / n as f64;
        let theta: Vec<f32> = (0..n)
            .rev()
            .map(|k| (k as f64 * even * 1.01) as f32)
            .collect();
        let w = turn(Beam::laminography(20.0), theta)
            .angle_weights()
            .unwrap();
        let seam = (1.01 + (n as f64 - (n - 1) as f64 * 1.01)) / 2.0;
        for (k, &w) in w.iter().enumerate() {
            let want = if k == 0 || k == n - 1 { seam } else { 1.01 };
            assert!(
                (f64::from(w) - want).abs() < 1e-4,
                "{k}: {w} against {want}"
            );
        }
    }

    /// 0..=π: the two ends see the same ray reversed and share one step.
    #[test]
    fn a_half_turn_that_closes_on_its_first_ray_halves_both_ends() {
        let n = 180;
        let theta: Vec<f32> = (0..=n)
            .map(|k| k as f32 * std::f32::consts::PI / n as f32)
            .collect();
        let w = turn(Beam::Parallel, theta).angle_weights().unwrap();
        let inner = (n + 1) as f32 / n as f32;
        assert!((w[1] - inner).abs() < 1e-4 && (w[n - 1] - inner).abs() < 1e-4);
        assert!((w[0] - inner / 2.0).abs() < 1e-4 && (w[n] - inner / 2.0).abs() < 1e-4);
    }

    /// 211 steps of 1° cover 0..31° twice, once from each side: those
    /// frames share their ray with the reversed one, the rest have it alone.
    #[test]
    fn a_parallel_scan_past_a_half_turn_shares_the_rays_it_saw_twice() {
        let theta: Vec<f32> = (0..211).map(|k| (k as f32).to_radians()).collect();
        let w = turn(Beam::Parallel, theta.clone()).angle_weights().unwrap();
        let single = 211.0 / 180.0;
        for (k, &w) in w.iter().enumerate() {
            let shared = k <= 30 || k >= 180;
            let want = if shared { single / 2.0 } else { single };
            assert!((w - want).abs() < 1e-3, "{k}: {w} against {want}");
        }
        assert!((w.iter().sum::<f32>() - 211.0).abs() < 1e-2);
        // θ and θ + π are different rays of a tilted turn.
        assert_eq!(turn(Beam::laminography(20.0), theta).angle_weights(), None);
    }

    /// The reversed frames half a step off, and 0.01 of one: the frames fall
    /// between or almost on each other, and share alike.
    #[test]
    fn reversed_frames_share_alike_wherever_they_fall_between_the_others() {
        for off in [0.5f32, 0.01] {
            let step = 180.0 / (90.0 - off);
            let theta: Vec<f32> = (0..135).map(|k| (k as f32 * step).to_radians()).collect();
            let w = turn(Beam::Parallel, theta).angle_weights().unwrap();
            for k in 1..44 {
                assert!((w[k] / w[60] - 0.5).abs() < 1e-3, "{off} {k}: {}", w[k]);
                assert!((w[k + 90] / w[60] - 0.5).abs() < 1e-3, "{off} {k}");
            }
        }
    }
}
