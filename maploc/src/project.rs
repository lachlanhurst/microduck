//! One depth frame → what it says about the floor plan, in the odometry frame.
//!
//! The map is 2D but the beams are not: the head sits ~25 cm up on a trunk that pitches and
//! rolls, and its 8×8 fan spans 45° of elevation. Flattening every return onto the floor plane —
//! what the first maploc did — gets two things wrong that matter for a robot this small:
//!
//!   - A beam that passes *over* a low box on its way to a far wall carved the box's cells free.
//!     Each column of the fan has one azimuth, so the rows that clear the box outvote the rows
//!     that hit it, and the box is erased.
//!   - Table tops and shelf undersides were inked as walls, so the map said the duck could not
//!     go where it walks every day.
//!
//! So every return is placed in 3D and judged by **height** against a band that is the duck's own
//! business: below the band is floor, above it is overhead and blocks nothing, inside it is an
//! obstacle. And a beam only proves *free floor* along the stretch where it runs low enough that
//! anything the duck could trip on would have stopped it — in practice the last few tens of
//! centimetres of a beam that lands on the floor. That is less free space per frame than carving
//! whole rays, and it is the only kind that is true.

use kinematics::{Pose, Quat};
use serde::{Deserialize, Serialize};

use crate::input::{DepthFrame, StateSample};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProjectConfig {
    /// Zone statuses whose distance is believed. ST's "valid" are 5 and 9; mapping stays strict
    /// because a believed-bad range here is a phantom wall that persists, not one wrong note
    /// (the theremin accepts more, for the opposite reason).
    pub statuses: Vec<u8>,
    /// Closer than this the sensor reports its own cover glass.
    pub min_range_m: f64,
    /// Further than this a return is too weak and too wide (one zone is ~10 cm across at 1 m) to
    /// draw a wall with.
    pub max_range_m: f64,
    /// Whether the sensor reports distance along its optical axis rather than along each zone's
    /// beam. Unsettled for the VL53L5CX/L8CX; the difference is 1 − cos(off-axis) — about 11 % at
    /// the corner zones, which bends a flat wall. The replay bench's flat-wall fit decides it.
    pub range_is_axial: bool,
    /// A return lower than `floor_margin_m + floor_margin_per_m × horizontal range` is the floor.
    /// The slope is there because pitch error grows into height error with range: 1.7 cm per
    /// metre per degree.
    pub floor_margin_m: f64,
    pub floor_margin_per_m: f64,
    /// A return higher than this is overhead — a table top, a shelf — and blocks nothing the
    /// duck does. Its full height with the head up, plus a margin.
    pub ceiling_m: f64,
    /// A beam proves floor-level free space only where it runs at or below this height.
    pub free_height_m: f64,
    /// A turn of the sensor about its own +y (left) axis that the head's kinematics do not know
    /// about — a mount or head-calibration error. Positive tips the beams down.
    pub pitch_offset_rad: f64,
    /// A range the sensor itself gives a sigma above this, millimetres, is not believed — it is
    /// dropped whole, hit and free run both. Zero is no such gate. Only where the frame reports
    /// sigma (`tofd` built with its `quality` feature); a frame that does not is taken as before.
    pub max_sigma_mm: f64,
    /// The same gate as a share of the range, so a far return may be as noisy as its distance
    /// makes it and a near one may not: sigma above this fraction of the range is not believed.
    /// Zero is no such gate.
    pub max_sigma_frac: f64,
    /// A range measured from a return weaker than this, kcps per SPAD, is not believed. Zero is
    /// no such gate; only where the frame reports signal.
    pub min_signal_kcps: f64,
    /// A return more than this far under the floor, metres, is not the floor and proves none:
    /// it is dropped whole. Zero is the mapper as it was, to which anything under the floor is
    /// the floor — so the first tread down a flight of stairs, seen from the top, is drawn as
    /// floor seen clear, a step past the edge.
    pub drop_m: f64,
    /// A return at least this high is of something that may stand clear of the floor: the body
    /// of a couch on legs, a shelf, a chair's seat. It is reported as tall as well as a hit, and
    /// the stretch of every beam that runs between this height and the ceiling is reported as
    /// open air ([`Projected::open`]), so that what is tall is told against by a beam that went
    /// through where it stood and not by the floor seen under it. Zero is the mapper as it was:
    /// from further back the floor under a couch is seen between its legs, each stop that sees
    /// it votes the cells clear, and the couch is voted off the map (Dukki, 2026-12-08: a couch
    /// two to five stops had seen was clear floor to twelve to twenty, and routes were planned
    /// through it).
    pub tall_m: f64,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            statuses: vec![5, 9],
            min_range_m: 0.08,
            max_range_m: 2.0,
            // Measured against a scanned room (graphite-bang, 2026-10-14): with the true pose,
            // axial range puts the returns on the room's obstacles (58 → 69 % within 5 cm).
            range_is_axial: true,
            floor_margin_m: 0.03,
            floor_margin_per_m: 0.03,
            ceiling_m: 0.40,
            free_height_m: 0.04,
            // Same measurement: the sensor sits ~3° further down than the head's kinematics say
            // (69 → 81 % with the 60 ms latency). Measured on one alpha; a per-robot number when
            // more are measured.
            pitch_offset_rad: 3f64.to_radians(),
            max_sigma_mm: 0.0,
            max_sigma_frac: 0.0,
            min_signal_kcps: 0.0,
            drop_m: 0.0,
            tall_m: 0.0,
        }
    }
}

/// What a frame says, in the odometry frame's floor plane.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Projected {
    pub t_ns: u64,
    /// Obstacles: returns inside the height band.
    pub hits: Vec<[f64; 2]>,
    /// Stretches of floor the beams proved clear. `ends_at_hit` marks a stretch that ends on an
    /// obstacle, so the cells right before the obstacle are not called free — a beam grazing a
    /// wall at a shallow angle crosses cells the wall occupies.
    pub free: Vec<FreeRun>,
    /// The hits at or above [`ProjectConfig::tall_m`]; empty when that is zero.
    pub tall: Vec<[f64; 2]>,
    /// Stretches of air the beams went through between [`ProjectConfig::tall_m`] and the
    /// ceiling: nothing tall stands there. `ends_at_hit` as for `free`. Empty when `tall_m` is
    /// zero.
    pub open: Vec<FreeRun>,
    /// Zones that produced anything at all, for diagnostics.
    pub n_used: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeRun {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub ends_at_hit: bool,
}

pub struct Projector {
    cfg: ProjectConfig,
    beams: [[f64; 3]; 64],
}

impl Projector {
    pub fn new(cfg: ProjectConfig) -> Self {
        Self {
            cfg,
            beams: *kinematics::tof::Reprojector::alpha().beams(),
        }
    }

    pub fn config(&self) -> &ProjectConfig {
        &self.cfg
    }

    /// Place `frame` using the robot state at its capture instant.
    pub fn project(&self, frame: &DepthFrame, state: &StateSample) -> Projected {
        let mut sensor: Pose = state.trunk_pose() * state.tof_in_trunk;
        if self.cfg.pitch_offset_rad != 0.0 {
            sensor.quat =
                sensor.quat * Quat::from_axis_angle([0.0, 1.0, 0.0], self.cfg.pitch_offset_rad);
        }
        let o = sensor.pos;
        let mut out = Projected {
            t_ns: frame.t_ns,
            ..Projected::default()
        };
        for (i, beam) in self.beams.iter().enumerate() {
            if !self.cfg.statuses.contains(&frame.status[i]) || frame.distance_mm[i] <= 0 {
                continue;
            }
            let mut r = f64::from(frame.distance_mm[i]) / 1000.0;
            if self.cfg.range_is_axial {
                r /= beam[0];
            }
            if r < self.cfg.min_range_m || r > self.cfg.max_range_m {
                continue;
            }
            // The sensor's own doubts, where it was asked for them.
            if let Some(&sigma) = frame.sigma_mm.get(i) {
                let sigma = f64::from(sigma);
                if (self.cfg.max_sigma_mm > 0.0 && sigma > self.cfg.max_sigma_mm)
                    || (self.cfg.max_sigma_frac > 0.0
                        && sigma > self.cfg.max_sigma_frac * r * 1000.0)
                {
                    continue;
                }
            }
            if let Some(&signal) = frame.signal_kcps.get(i)
                && self.cfg.min_signal_kcps > 0.0
                && f64::from(signal) < self.cfg.min_signal_kcps
            {
                continue;
            }
            let d = sensor.quat.rotate(*beam);
            let p = [o[0] + r * d[0], o[1] + r * d[1], o[2] + r * d[2]];
            let h = (p[0] - o[0]).hypot(p[1] - o[1]);
            let floor = self.cfg.floor_margin_m + self.cfg.floor_margin_per_m * h;
            let is_floor = p[2] < floor;
            if self.cfg.drop_m > 0.0 && p[2] < -self.cfg.drop_m {
                continue;
            }
            // The air the beam went through at the height of what is tall: from where it enters
            // the band between `tall_m` and the ceiling to where it leaves it, or ends in it.
            if self.cfg.tall_m > 0.0 {
                let (lo, hi) = (self.cfg.tall_m, self.cfg.ceiling_m);
                let span = if d[2].abs() < 1e-9 {
                    (lo..=hi).contains(&o[2]).then_some((0.0, r))
                } else {
                    let (a, b) = ((lo - o[2]) / d[2], (hi - o[2]) / d[2]);
                    Some((a.min(b).max(0.0), a.max(b).min(r)))
                };
                if let Some((t0, t1)) = span.filter(|(t0, t1)| t1 > t0) {
                    out.open.push(FreeRun {
                        from: [o[0] + t0 * d[0], o[1] + t0 * d[1]],
                        to: [o[0] + t1 * d[0], o[1] + t1 * d[1]],
                        ends_at_hit: t1 >= r - 1e-9,
                    });
                }
            }
            if p[2] > self.cfg.ceiling_m {
                continue;
            }
            out.n_used += 1;
            if !is_floor {
                out.hits.push([p[0], p[1]]);
                if self.cfg.tall_m > 0.0 && p[2] >= self.cfg.tall_m {
                    out.tall.push([p[0], p[1]]);
                }
            }
            // The low stretch of the beam: from where it descends through `free_height_m` to
            // where it ended. A beam that never gets that low proves nothing about the floor.
            let low_from = if o[2] <= self.cfg.free_height_m {
                Some(0.0)
            } else if d[2] < 0.0 {
                Some((self.cfg.free_height_m - o[2]) / d[2])
            } else {
                None
            };
            if let Some(t0) = low_from.filter(|&t0| t0 < r) {
                out.free.push(FreeRun {
                    from: [o[0] + t0 * d[0], o[1] + t0 * d[1]],
                    to: [p[0], p[1]],
                    ends_at_hit: !is_floor,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Activity;
    use kinematics::Quat;

    /// The sensor these tests draw frames for: ranges along each beam, mounted exactly where
    /// the kinematics say — the geometry, not the real sensor's quirks.
    fn ideal() -> ProjectConfig {
        ProjectConfig {
            range_is_axial: false,
            pitch_offset_rad: 0.0,
            ..ProjectConfig::default()
        }
    }

    /// A level sensor 25 cm up, pitched down by `pitch` radians.
    fn state(pitch: f64) -> StateSample {
        StateSample {
            t_ns: 1,
            trunk_pos: [0.0, 0.0, 0.12],
            odom_yaw: 0.0,
            trunk_quat: Quat::IDENTITY,
            tof_in_trunk: Pose::new(
                [0.08, 0.0, 0.13],
                Quat::from_axis_angle([0.0, 1.0, 0.0], pitch),
            ),
            activity: Activity::default(),
        }
    }

    /// The top of a flight of stairs, seen looking down: returns from well under the floor. As
    /// it was, the mapper draws them as floor seen clear; given a drop depth it draws nothing,
    /// and the floor itself is drawn as ever.
    #[test]
    fn a_return_far_under_the_floor_proves_no_floor() {
        let st = state(0.5);
        let under = |m: f64| {
            let mut f = frame(0);
            for (i, beam) in Projector::new(ideal()).beams.iter().enumerate() {
                let fall = -st.tof_in_trunk.quat.rotate(*beam)[2];
                if fall > 0.3 {
                    f.distance_mm[i] = ((0.25 + m) / fall * 1000.0) as i16;
                }
            }
            f
        };
        let wary = ProjectConfig {
            drop_m: 0.12,
            ..ideal()
        };
        let floor = under(0.0);
        let seen = Projector::new(ideal()).project(&floor, &st);
        assert!(seen.free.len() >= 16 && seen.hits.is_empty());
        assert_eq!(Projector::new(wary.clone()).project(&floor, &st), seen);
        let stairs = under(0.3);
        let as_it_was = Projector::new(ideal()).project(&stairs, &st);
        assert_eq!(as_it_was.free.len(), seen.free.len(), "drawn as floor");
        let now = Projector::new(wary).project(&stairs, &st);
        assert!(now.free.is_empty() && now.hits.is_empty() && now.n_used == 0);
    }

    fn frame(mm: i16) -> DepthFrame {
        DepthFrame {
            t_ns: 1,
            distance_mm: vec![mm; 64],
            status: vec![5; 64],
            ..DepthFrame::default()
        }
    }

    /// The sensor's own doubts gate a range only where they are asked to and where the frame
    /// carries them: off by default, and a frame from a `tofd` that reports none passes whole.
    #[test]
    fn a_doubted_range_is_dropped_only_when_asked_and_reported() {
        let wall = frame(1000);
        let all = Projector::new(ideal()).project(&wall, &state(0.0)).n_used;
        assert!(all > 0);
        // Half the zones noisy and faint, by the sensor's account.
        let doubted = DepthFrame {
            sigma_mm: (0..64).map(|i| if i % 2 == 0 { 3 } else { 40 }).collect(),
            signal_kcps: (0..64).map(|i| if i % 2 == 0 { 900 } else { 12 }).collect(),
            ..wall.clone()
        };
        let used =
            |cfg: ProjectConfig, f: &DepthFrame| Projector::new(cfg).project(f, &state(0.0)).n_used;
        assert_eq!(used(ideal(), &doubted), all, "no gate set: all of it");
        for gated in [
            ProjectConfig {
                max_sigma_mm: 20.0,
                ..ideal()
            },
            ProjectConfig {
                max_sigma_frac: 0.02,
                ..ideal()
            },
            ProjectConfig {
                min_signal_kcps: 50.0,
                ..ideal()
            },
        ] {
            let kept = used(gated.clone(), &doubted);
            assert!(
                kept > 0 && kept < all,
                "the doubted half goes: {kept} of {all}"
            );
            assert_eq!(used(gated, &wall), all, "nothing reported, nothing dropped");
        }
    }

    #[test]
    fn rows_over_a_low_box_do_not_erase_it() {
        // The first maploc's failure: a 15 cm box at 0.6 m in front of a wall. Upper rows clear
        // the box and hit the wall; lower rows hit the box. Projected in 3D, the wall rows prove
        // no floor free in front of the wall — they never run below 4 cm — so nothing votes the
        // box's cells free.
        let p = Projector::new(ideal());
        let s = state(0.0);
        let mut f = frame(1500);
        let beams = *kinematics::tof::Reprojector::alpha().beams();
        for (i, b) in beams.iter().enumerate() {
            // Where along this beam does it reach 15 cm high at 0.6 m out?
            let t = 0.6 / b[0];
            if 0.25 + t * b[2] < 0.15 {
                f.distance_mm[i] = (t * 1000.0) as i16;
            }
        }
        let out = p.project(&f, &s);
        assert!(out.hits.iter().any(|h| (h[0] - 0.68).abs() < 0.05));
        for run in &out.free {
            // No free stretch may pass through the box's footprint (x in 0.6..0.75 m).
            assert!(run.to[0] < 0.68 + 0.05 || run.from[0] > 0.75, "{run:?}");
        }
    }

    /// With a height given for what is tall: a wall's returns above it are tall as well as
    /// hits, each beam says where it ran through the air at that height (short of what it
    /// ended on), and a beam on its way down to the floor says so only as far as it stays that
    /// high — never where it lands, which is where the floor under a couch is seen.
    #[test]
    fn beams_say_where_they_went_through_the_air_at_the_height_of_what_is_tall() {
        let tall = ProjectConfig {
            tall_m: 0.15,
            ..ideal()
        };
        let wall = Projector::new(tall.clone()).project(&frame(1000), &state(0.0));
        assert!(!wall.tall.is_empty() && wall.tall.len() < wall.hits.len());
        assert!(wall.tall.iter().all(|t| wall.hits.contains(t)));
        assert!(
            wall.open
                .iter()
                .any(|run| run.ends_at_hit && run.to[0] > 0.9),
            "a beam that ends on the wall at its height runs through open air up to it"
        );

        // Looking down ~29°: every beam lands on the floor within a metre.
        let s = state(0.5);
        let sensor = s.trunk_pose() * s.tof_in_trunk;
        let mut f = frame(0);
        let beams = *kinematics::tof::Reprojector::alpha().beams();
        let mut lands = Vec::new();
        for (i, b) in beams.iter().enumerate() {
            let d = sensor.quat.rotate(*b);
            let t = -sensor.pos[2] / d[2];
            f.distance_mm[i] = (t * 1000.0) as i16;
            lands.push(sensor.pos[0] + t * d[0]);
        }
        let floor = Projector::new(tall).project(&f, &s);
        assert!(floor.hits.is_empty() && floor.tall.is_empty());
        assert_eq!(floor.open.len(), 64);
        // The sensor is 25 cm up, so each beam is under 15 cm for the last three fifths of its
        // way down.
        for (run, land) in floor.open.iter().zip(&lands) {
            assert!(!run.ends_at_hit);
            let (went, whole) = (run.to[0] - sensor.pos[0], land - sensor.pos[0]);
            assert!(
                went < 0.45 * whole,
                "open air reported {went:.2} m out along a beam that lands {whole:.2} m out"
            );
        }

        let as_it_was = Projector::new(ideal()).project(&frame(1000), &state(0.0));
        assert!(as_it_was.tall.is_empty() && as_it_was.open.is_empty());
        assert_eq!(as_it_was.hits, wall.hits);
        assert_eq!(as_it_was.free, wall.free);
    }

    #[test]
    fn a_table_top_is_overhead_not_a_wall() {
        let p = Projector::new(ideal());
        // Head tilted up ~34°: even the bottom row climbs 14°, and is above 40 cm by 0.8 m.
        let s = state(-0.6);
        let out = p.project(&frame(800), &s);
        // A table top must not become a wall the duck cannot walk under.
        assert!(out.hits.is_empty(), "{:?}", out.hits);
    }

    #[test]
    fn floor_returns_prove_the_floor_near_where_they_land() {
        let p = Projector::new(ideal());
        let s = state(0.5); // looking down ~29°
        let sensor = s.trunk_pose() * s.tof_in_trunk;
        let mut f = frame(0);
        let beams = *kinematics::tof::Reprojector::alpha().beams();
        for (i, b) in beams.iter().enumerate() {
            let d = sensor.quat.rotate(*b);
            f.distance_mm[i] = (-sensor.pos[2] / d[2] * 1000.0) as i16;
        }
        let out = p.project(&f, &s);
        assert!(
            out.hits.is_empty(),
            "floor read as obstacles: {:?}",
            out.hits
        );
        assert!(out.free.len() > 40);
        for run in &out.free {
            assert!(!run.ends_at_hit);
            // The low stretch is short: 4 cm of height at 7–51° down is 5–33 cm of floor.
            let len = (run.to[0] - run.from[0]).hypot(run.to[1] - run.from[1]);
            assert!(len < 0.35, "{len}");
        }
    }
}
