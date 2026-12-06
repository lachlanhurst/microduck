//! The head ToF sensor: an 8×8 matrix of distances, once per scan.
//!
//! A VL53L5CX or VL53L8CX on the HAT's I²C bus — the same `i2c3` bus the audio
//! codec sits on — or, on the beta board, a VL53L8CX on SPI ([`link`]), looking
//! where the head looks. This crate is the driver and the frame shape; `tofd`
//! (`src/main.rs`) is the daemon that owns the sensor and publishes frames on a
//! socket.
//!
//! **Both generations, decided at runtime.** The two are interchangeable on the
//! board and differ only in firmware and a driver prefix, so which one is fitted
//! is not a build-time choice: an ID read picks the driver before any firmware is
//! uploaded ([`Generation`]). Ducks in the field have both.
//!
//! ## Why the C is vendored
//!
//! Each of ST's Ultra Lite Drivers is 40 KB of register sequences plus a 550 KB
//! firmware blob that is uploaded into the sensor on every start. Reimplementing
//! that in Rust would be transcribing a binary blob and a state machine nobody
//! has documented outside the driver; depending on a third-party crate would put
//! a sensor this robot needs behind someone else's maintenance. So both ULDs are
//! vendored verbatim (BSD-3-Clause, `vendor/LICENSE.txt`), the Linux i2c-dev
//! platform hooks come from `microduck_runtime` where they were measured — one
//! implementation, compiled once per generation — and a flat shim keeps every
//! struct on the C side of the boundary. `build.rs` compiles them and explains
//! the one trick involved; there is no system library and no Python. The
//! prototype reached the older sensor through a pip package and a `.so` loaded by
//! ctypes; nothing here needs either.
//!
//! Which makes the driver **Linux-only**, and deliberately visibly so: on any
//! other target `build.rs` compiles none of the C and [`Sensor`] is uninhabited,
//! so `open` refuses rather than a build failing. `tofd --fake` is how this daemon
//! runs off a board, and it is unaffected — as is `cargo test --workspace`, which
//! is the point.
//!
//! ## What a frame is, and is not
//!
//! Raw zone distances and ST's per-zone status, in the sensor's own frame —
//! except that `tofd` turns the frame upright when the sensor is mounted turned
//! in the head ([`Frame::rotated_cw`], `tofd --rotate`), so row 0 is always the
//! top of the view and column 0 its left. There is **no reprojection**: turning zones into directions in the robot's frame
//! needs the head's forward kinematics, which this daemon does not have and does
//! not fake. Consumers that want geometry (mapping, obstacle avoidance) will
//! combine `tof.frame` with joint state when the kinematics arrive; consumers
//! that want to *look* at the sensor — `robotctl monitor` — need none of it.

pub mod link;
pub mod sensor;

pub use link::Link;
pub use sensor::{Generation, Sensor};

/// The sensor's resolution. Pinned: 8×8 is what `start` configures and what the
/// wire format carries.
pub const ROWS: usize = 8;
pub const COLS: usize = 8;
pub const ZONES: usize = ROWS * COLS;

/// One scan, as the driver produces it.
///
/// `distance_mm` and `status` are parallel, row-major, `ZONES` long. A distance
/// is only meaningful where the status says so — see [`Zone`].
///
/// `sigma_mm` and `signal_kcps` are the sensor's word on how good each range is — its own
/// estimate of the range's noise, in millimetres, and the strength of the return it came from,
/// in kcps per SPAD. Parallel to the other two when the build asks the sensor for them (the
/// `quality` feature, on a VL53L8CX), and **empty** when it does not: empty is "not reported",
/// never "perfect".
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Frame {
    pub rows: u8,
    pub cols: u8,
    pub distance_mm: Vec<i16>,
    pub status: Vec<u8>,
    pub sigma_mm: Vec<u16>,
    pub signal_kcps: Vec<u32>,
}

/// What one zone of a frame actually says.
///
/// ST's status byte is the difference between "nothing is there" and "I could not
/// tell", and collapsing them loses the distinction a map most needs: empty space
/// is information, an unusable measurement is not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Zone {
    /// A measurement, in metres. Status 5 (valid) or 9 (valid, large pulse).
    Range(f32),
    /// Status 255: the sensor looked and found nothing in range. Empty space.
    NoTarget,
    /// Any other status: the measurement failed. Says nothing about what is out
    /// there — carries the raw code, because the codes mean specific things to
    /// anyone reading ST's table.
    Unusable(u8),
}

/// Status codes ST documents as a usable range: valid, and valid with a large
/// pulse (~50% confidence, which the sensor still stands behind).
pub const STATUS_VALID: [u8; 2] = [5, 9];
/// Status code for "measured, nothing there".
pub const STATUS_NO_TARGET: u8 = 255;

impl Frame {
    /// The zone at `index`, interpreted.
    pub fn zone(&self, index: usize) -> Zone {
        let status = self.status.get(index).copied().unwrap_or(STATUS_NO_TARGET);
        let distance = self.distance_mm.get(index).copied().unwrap_or(0);
        if STATUS_VALID.contains(&status) {
            // Negative distances come back from the sensor occasionally on a
            // failed convergence; they are not a range whatever the status says.
            if distance > 0 {
                return Zone::Range(f32::from(distance) / 1000.0);
            }
            return Zone::Unusable(status);
        }
        if status == STATUS_NO_TARGET {
            return Zone::NoTarget;
        }
        Zone::Unusable(status)
    }

    /// Every zone, row-major, interpreted.
    pub fn zones(&self) -> impl Iterator<Item = Zone> + '_ {
        (0..self.distance_mm.len()).map(|i| self.zone(i))
    }

    /// How many zones carry a usable range. The one number that says whether the
    /// sensor is seeing anything at all.
    pub fn valid_count(&self) -> usize {
        self.zones().filter(|z| matches!(z, Zone::Range(_))).count()
    }

    /// The frame turned `quarter_turns` × 90° clockwise, as an image: one clockwise
    /// quarter turn puts the old left column on the top row and the old right
    /// column on the bottom row.
    ///
    /// For a sensor mounted turned in its head, so that everything downstream —
    /// which reads row 0 as the top of the view and column 0 as its left — gets an
    /// upright frame. A pure rotation, never a mirror: turning the package on the
    /// board cannot flip the image. Distance and status move together, and the quality
    /// blocks with them when the frame carries any.
    ///
    /// A frame that is not square (or is ragged) is returned unchanged: the turn
    /// is only defined for the 8×8 the sensor produces.
    pub fn rotated_cw(&self, quarter_turns: u8) -> Frame {
        let n = usize::from(self.rows);
        let square =
            self.rows == self.cols && self.distance_mm.len() == n * n && self.status.len() == n * n;
        let turns = quarter_turns % 4;
        if !square || turns == 0 {
            return self.clone();
        }
        // Clockwise: the new (row, col) is the old (n-1-col, row).
        fn turn<T: Copy>(zones: &mut [T], n: usize) {
            let old = zones.to_vec();
            for row in 0..n {
                for col in 0..n {
                    zones[row * n + col] = old[(n - 1 - col) * n + row];
                }
            }
        }
        let mut out = self.clone();
        for _ in 0..turns {
            turn(&mut out.distance_mm, n);
            turn(&mut out.status, n);
            // Either a full block or none; anything else is not a frame this sensor makes, and
            // is passed on as it came.
            if out.sigma_mm.len() == n * n {
                turn(&mut out.sigma_mm, n);
            }
            if out.signal_kcps.len() == n * n {
                turn(&mut out.signal_kcps, n);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(status: u8, distance_mm: i16) -> Frame {
        Frame {
            rows: ROWS as u8,
            cols: COLS as u8,
            distance_mm: vec![distance_mm; ZONES],
            status: vec![status; ZONES],
            ..Frame::default()
        }
    }

    /// The three classes a consumer must be able to tell apart. Especially the
    /// last two: "nothing there" and "I could not measure" look identical in a
    /// distance-only view, and mean opposite things to a map.
    #[test]
    fn status_decides_what_a_distance_means() {
        assert_eq!(frame(5, 1234).zone(0), Zone::Range(1.234));
        assert_eq!(frame(9, 500).zone(0), Zone::Range(0.5));
        assert_eq!(frame(255, 0).zone(0), Zone::NoTarget);
        assert_eq!(frame(4, 900).zone(0), Zone::Unusable(4));
        assert_eq!(
            frame(5, -3).zone(0),
            Zone::Unusable(5),
            "a valid status with a negative range is not a range"
        );
    }

    #[test]
    fn valid_count_counts_ranges_only() {
        assert_eq!(frame(5, 1000).valid_count(), ZONES);
        assert_eq!(frame(255, 0).valid_count(), 0);
        assert_eq!(frame(4, 1000).valid_count(), 0);
    }

    /// A frame with distance = its own index, so where each zone lands is readable.
    fn numbered() -> Frame {
        Frame {
            rows: ROWS as u8,
            cols: COLS as u8,
            distance_mm: (0..ZONES as i16).collect(),
            status: (0..ZONES as u8).collect(),
            ..Frame::default()
        }
    }

    /// Dukki's case, as measured on the robot 04/12/2026: a cup low in front of
    /// the head showed in the raw frame's right column, and must land on the
    /// bottom row. Clockwise does that; anticlockwise would put it on the top.
    #[test]
    fn a_clockwise_turn_puts_the_right_column_on_the_bottom_row() {
        let turned = numbered().rotated_cw(1);
        let bottom: Vec<i16> = (0..COLS)
            .map(|c| turned.distance_mm[7 * COLS + c])
            .collect();
        // Old right column, top to bottom (7, 15, ... 63), reads right to left.
        assert_eq!(bottom, vec![63, 55, 47, 39, 31, 23, 15, 7]);
        // Old left column lands on the top row, read left to right bottom-up.
        let top: Vec<i16> = (0..COLS).map(|c| turned.distance_mm[c]).collect();
        assert_eq!(top, vec![56, 48, 40, 32, 24, 16, 8, 0]);
        // Status travels with its distance.
        for i in 0..ZONES {
            assert_eq!(turned.status[i] as i16, turned.distance_mm[i]);
        }
    }

    #[test]
    fn four_quarter_turns_are_no_turn() {
        let frame = numbered();
        assert_eq!(frame.rotated_cw(0), frame);
        assert_eq!(frame.rotated_cw(4), frame);
        assert_eq!(frame.rotated_cw(1).rotated_cw(3), frame);
        assert_eq!(frame.rotated_cw(2), frame.rotated_cw(1).rotated_cw(1));
    }

    /// The quality blocks belong to their zones: turned, each zone's sigma and signal are
    /// still the ones measured with its distance. A frame without them stays without.
    #[test]
    fn the_quality_blocks_turn_with_the_zones() {
        let frame = Frame {
            sigma_mm: (0..ZONES as u16).collect(),
            signal_kcps: (0..ZONES as u32).collect(),
            ..numbered()
        };
        for turns in 1..4 {
            let turned = frame.rotated_cw(turns);
            for i in 0..ZONES {
                assert_eq!(
                    i32::from(turned.sigma_mm[i]),
                    i32::from(turned.distance_mm[i])
                );
                assert_eq!(turned.signal_kcps[i], u32::from(turned.status[i]));
            }
        }
        let bare = numbered().rotated_cw(1);
        assert!(bare.sigma_mm.is_empty() && bare.signal_kcps.is_empty());
    }

    #[test]
    fn a_ragged_frame_is_not_turned() {
        let ragged = Frame {
            rows: ROWS as u8,
            cols: COLS as u8,
            distance_mm: vec![1000; 3],
            status: vec![5; 2],
            ..Frame::default()
        };
        assert_eq!(ragged.rotated_cw(1), ragged);
    }

    /// A short or ragged frame must not panic a consumer — the wire carries
    /// vectors, and a peer from another release could send fewer.
    #[test]
    fn a_ragged_frame_reads_as_no_target() {
        let ragged = Frame {
            rows: ROWS as u8,
            cols: COLS as u8,
            distance_mm: vec![1000; 3],
            status: vec![5; 2],
            ..Frame::default()
        };
        assert_eq!(ragged.zone(0), Zone::Range(1.0));
        assert_eq!(ragged.zone(2), Zone::NoTarget, "missing status");
        assert_eq!(ragged.zone(99), Zone::NoTarget, "past the end");
    }
}
