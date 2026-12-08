//! The `imu_to_dxl` v2 board (LSM6DSV16X), decoded.
//!
//! One IMU, one code path. The board rides the Dynamixel bus and its 12-byte block is
//! fetched in the same `sync_read` as the servos, so there is no separate sensor to poll
//! and no fusion to run on the host — the chip's SFLP block ships a game-rotation
//! quaternion and estimates its own gyro bias.
//!
//! Block layout at address 124:
//!
//! | bytes | contents |
//! |---|---|
//! | 0..6  | gyro x/y/z, `i16` LE raw counts, ±500 dps (the bridge's: ±2000, [`SflpDecoder::with_gyro_mdps_per_lsb`]) |
//! | 6..12 | SFLP quaternion x/y/z as IEEE half-precision; `w = √(1 − x² − y² − z²)` |
//!
//! The board's full diagnostic block is 20 bytes (it also carries raw accelerometer, a
//! sample counter and status flags). The control loop consumes only the first 12 so the
//! read fits alongside the servos in one transaction.
//!
//! Dukki's bridge sends a different block ([`SflpDecoder::decode_bridge`]): the same gyro, then
//! the quaternion with w, at full precision. Rebuilding w from three half floats loses it within a
//! few degrees of a half turn from the chip's start frame, where the orientation flickered by up
//! to about 1.5° with nothing moving; the bridge now carries the chip's quaternion through those
//! headings on the gyro (dukki `src/bridge/src/attitude.rs`).

use crate::model::NUM_JOINTS;

/// Bytes of the v2 board's block consumed per tick.
pub const IMU_BLOCK_LEN: usize = 12;

/// What the control loop knows about the robot's orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuData {
    /// Angular velocity in the trunk frame, rad/s.
    pub gyro: [f64; 3],
    /// Projected gravity in the trunk frame, unit vector. Upright is `[0, 0, -1]`.
    ///
    /// This is what the policy observes, and what fall detection thresholds on.
    pub gravity: [f64; 3],
    /// Orientation, trunk→world, scalar-first `[w, x, y, z]`.
    pub quat: [f64; 4],
}

impl Default for ImuData {
    fn default() -> Self {
        Self {
            gyro: [0.0; 3],
            gravity: [0.0, 0.0, -1.0],
            quat: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// ±500 dps at 17.5 mdps/LSB, in rad/s: the `imu_to_dxl` board's.
const GYRO_RAD_PER_LSB: f64 = 0.0175 * std::f64::consts::PI / 180.0;

/// Decodes the board's block into [`ImuData`].
///
/// Stateful only for spike rejection and for holding the last good quaternion — there is
/// no filter here. Keeping the state explicit means [`crate::io::FakeIo`] can drive the
/// same decoder in tests.
pub struct SflpDecoder {
    /// Sensor→trunk mounting rotation, scalar-first.
    mount: [f64; 4],
    /// Last quaternion the board actually produced. Held across blocks that arrive before
    /// SFLP has written its table — snapping to identity would report a robot as upright
    /// when its orientation is simply unknown, which is the worst possible lie to tell
    /// fall detection.
    last_quat: [f64; 4],
    /// Blocks carrying a live quaternion. Gates [`SflpDecoder::ready`].
    quat_samples: u32,
    gyro_history: [[f64; 3]; 2],
    gravity_history: [[f64; 3]; 2],
    /// One gyro count in rad/s: [`GYRO_RAD_PER_LSB`] unless [`Self::with_gyro_mdps_per_lsb`].
    gyro_rad_per_lsb: f64,
    /// Pass gyro and gravity through the three-sample median (the runtime's spike rejection).
    /// On by default. The median of the last three ticks holds a smoothly changing signal back
    /// by about one tick, 20 ms at 50 Hz, on top of the IMU's own latency; see [`Self::with_median`].
    median: bool,
}

impl Default for SflpDecoder {
    fn default() -> Self {
        Self::new(Self::DEFAULT_MOUNT)
    }
}

impl SflpDecoder {
    /// The `zero3` robot's mount: the board is mounted so that trunk = `[+raw_z, +raw_y, −raw_x]`,
    /// a +90° rotation about Y.
    pub const DEFAULT_MOUNT: [f64; 4] = [
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    ];

    /// The `beta` robot's mount: the power board lies flat, its axes already the trunk's
    /// (`x` forward, `y` left, `z` up). Read off a beta standing straight (2026-10-06): under
    /// [`Self::DEFAULT_MOUNT`] its trunk read `x` up, a 90° rotation about Y away from this.
    pub const BETA_MOUNT: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

    /// Dukki's mount as designed: the LSM6DSV16X on the bridge PCB, its axes `x` along the
    /// trunk's `+y`, `y` along `−z` and `z` along `−x` (the `imu_chip` site of Dukki's MJCF, from
    /// the Fusion model). A built robot's board sits a few degrees off it; robotd takes the
    /// measured mount from `bus.bridge_imu_mount` when it has one.
    pub const DUKKI_MOUNT: [f64; 4] = [0.5, -0.5, -0.5, 0.5];

    pub fn new(mount: [f64; 4]) -> Self {
        Self {
            mount,
            last_quat: [1.0, 0.0, 0.0, 0.0],
            quat_samples: 0,
            gyro_history: [[0.0; 3]; 2],
            gravity_history: [[0.0, 0.0, -1.0]; 2],
            gyro_rad_per_lsb: GYRO_RAD_PER_LSB,
            median: true,
        }
    }

    /// The gyro counts' scale, mdps per count, where the block is not the `imu_to_dxl` board's
    /// ±500 dps: the bridge runs its LSM6DSV16X at ±2000 dps
    /// (`duck_bridge_proto::IMU_GYRO_MDPS_PER_LSB`).
    pub fn with_gyro_mdps_per_lsb(mut self, mdps: f64) -> Self {
        self.gyro_rad_per_lsb = mdps * 1e-3 * std::f64::consts::PI / 180.0;
        self
    }

    /// Turn the three-sample median on gyro and gravity on or off. Off, the policy sees each
    /// tick's own reading: about 20 ms fresher, with no rejection of a single wild block. The
    /// Dukki training envs delay the IMU by 0 to 1 tick, so with the median and the chip's own
    /// latency the robot sits past the top of that range.
    pub fn with_median(mut self, on: bool) -> Self {
        self.median = on;
        self
    }

    /// Whether the chip has demonstrably produced fused output — roughly 0.25 s at 100 Hz.
    ///
    /// Until this is true the orientation is a default, not a measurement. Slice 2's fall
    /// detection must not run before it.
    pub fn ready(&self) -> bool {
        self.quat_samples >= 25
    }

    /// The `imu_to_dxl` board's block: the quaternion as three half floats, w rebuilt.
    pub fn decode(&mut self, raw: &[u8; IMU_BLOCK_LEN]) -> ImuData {
        // All-zero quaternion bytes mean SFLP has not written its table yet — the board
        // just powered up, or its init failed. Keep the last good value.
        let packed = [
            u16::from_le_bytes([raw[6], raw[7]]),
            u16::from_le_bytes([raw[8], raw[9]]),
            u16::from_le_bytes([raw[10], raw[11]]),
        ];
        let mut quat = None;
        if packed != [0, 0, 0] {
            let (x, y, z) = (half(packed[0]), half(packed[1]), half(packed[2]));
            let norm_sq = x * x + y * y + z * z;
            // A quaternion the chip never produced would fail this; ≤ 1.02 allows for
            // half-precision rounding at full scale.
            if x.is_finite() && y.is_finite() && z.is_finite() && norm_sq <= 1.02 {
                quat = Some([(1.0 - norm_sq).max(0.0).sqrt(), x, y, z]);
            }
        }
        self.apply(gyro_counts(raw), quat)
    }

    /// Dukki's bridge's block ([`duck_bridge_proto::ImuState::block`]): the quaternion as w, x, y, z
    /// in `i16` counts of [`duck_bridge_proto::IMU_QUAT_LSB`].
    pub fn decode_bridge(&mut self, raw: &[u8; duck_bridge_proto::IMU_BLOCK_LEN]) -> ImuData {
        let c = |i: usize| i16::from_le_bytes([raw[i], raw[i + 1]]);
        let counts = [c(6), c(8), c(10), c(12)];
        // All zero until the bridge has the chip's first quaternion, as on the board.
        let quat = (counts != [0; 4])
            .then(|| counts.map(|n| n as f64 * duck_bridge_proto::IMU_QUAT_LSB))
            .filter(|q| {
                let n = q.iter().map(|c| c * c).sum::<f64>();
                (0.9..=1.1).contains(&n)
            });
        let gyro: &[u8; IMU_BLOCK_LEN] = raw[..IMU_BLOCK_LEN]
            .try_into()
            .expect("block holds the gyro");
        self.apply(gyro_counts(gyro), quat)
    }

    /// Gyro counts and the sensor-to-world quaternion, scalar first, to [`ImuData`]; `None` holds
    /// the last orientation.
    fn apply(&mut self, counts: [i16; 3], quat: Option<[f64; 4]>) -> ImuData {
        let gyro_sensor = counts.map(|n| n as f64 * self.gyro_rad_per_lsb);
        let gyro = rotate(self.mount, gyro_sensor);

        if let Some(sensor_quat) = quat {
            let mount_inv = [
                self.mount[0],
                -self.mount[1],
                -self.mount[2],
                -self.mount[3],
            ];
            let q = mul(sensor_quat, mount_inv);
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if norm > 0.5 {
                self.last_quat = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
                self.quat_samples = self.quat_samples.saturating_add(1);
            }
        }

        // Normalise *before* the median, matching the runtime. Note the consequence: a
        // component-wise median across three unit vectors is not itself unit-norm, so
        // during a transient the policy sees a slightly short vector. Steady state is
        // exact. Whether the training env expects strict unit norm is worth settling when
        // slice 2 wires up observations — normalising after the median would guarantee it,
        // but that is a behaviour change to a path that currently walks.
        let gravity = normalise(rotate_inverse(self.last_quat, [0.0, 0.0, -1.0]));

        let out = if self.median {
            ImuData {
                gyro: median3_each(&self.gyro_history, gyro),
                gravity: median3_each(&self.gravity_history, gravity),
                quat: self.last_quat,
            }
        } else {
            ImuData {
                gyro,
                gravity,
                quat: self.last_quat,
            }
        };
        self.gyro_history = [self.gyro_history[1], gyro];
        self.gravity_history = [self.gravity_history[1], gravity];
        out
    }
}

fn gyro_counts(raw: &[u8; IMU_BLOCK_LEN]) -> [i16; 3] {
    [
        i16::from_le_bytes([raw[0], raw[1]]),
        i16::from_le_bytes([raw[2], raw[3]]),
        i16::from_le_bytes([raw[4], raw[5]]),
    ]
}

/// Single-sample spike rejection. A dropped or corrupted block shows up as one wild value;
/// a median over three discards it without the lag of an average.
fn median3_each(history: &[[f64; 3]; 2], now: [f64; 3]) -> [f64; 3] {
    let m = |a: f64, b: f64, c: f64| a.max(b).min(c).max(a.min(b));
    [
        m(history[0][0], history[1][0], now[0]),
        m(history[0][1], history[1][1], now[1]),
        m(history[0][2], history[1][2], now[2]),
    ]
}

/// IEEE 754 binary16 → f64. The LSM6DSV16X ships quaternion components in this format.
fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as f64;
    match exp {
        0 => sign * frac * 2.0_f64.powi(-24),
        0x1F if frac == 0.0 => sign * f64::INFINITY,
        0x1F => f64::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2.0_f64.powi(exp - 15),
    }
}

/// Hamilton product, scalar-first.
fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let ([aw, ax, ay, az], [bw, bx, by, bz]) = (a, b);
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// `q · v · q⁻¹`
fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (t, c) = cross_terms(q, v);
    [
        v[0] + q[0] * t[0] + c[0],
        v[1] + q[0] * t[1] + c[1],
        v[2] + q[0] * t[2] + c[2],
    ]
}

/// `q⁻¹ · v · q` — world vector expressed in the body frame.
fn rotate_inverse(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (t, c) = cross_terms(q, v);
    [
        v[0] - q[0] * t[0] + c[0],
        v[1] - q[0] * t[1] + c[1],
        v[2] - q[0] * t[2] + c[2],
    ]
}

fn cross_terms(q: [f64; 4], v: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (x, y, z) = (q[1], q[2], q[3]);
    let t = [
        (y * v[2] - z * v[1]) * 2.0,
        (z * v[0] - x * v[2]) * 2.0,
        (x * v[1] - y * v[0]) * 2.0,
    ];
    let c = [
        y * t[2] - z * t[1],
        z * t[0] - x * t[2],
        x * t[1] - y * t[0],
    ];
    (t, c)
}

/// Unit vector, falling back to "upright" rather than dividing by ~zero.
fn normalise(v: [f64; 3]) -> [f64; 3] {
    let mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if mag > 0.1 {
        [v[0] / mag, v[1] / mag, v[2] / mag]
    } else {
        [0.0, 0.0, -1.0]
    }
}

/// Compile-time assurance that the joint count and this module stay independent — the IMU
/// block is fixed-size regardless of how many servos share the bus.
const _: () = assert!(NUM_JOINTS > 0);

#[cfg(test)]
mod tests {
    use super::*;

    /// Dukki's designed mount, as its MJCF's `imu_chip` site has it: on its back (the jig) the
    /// trunk's down is `−x` and the chip reads it along its `+z`; upright the trunk's down is
    /// `−z` and the chip reads it along its `+y`.
    #[test]
    fn dukki_mount_matches_the_chip_site() {
        for (sensor, trunk) in [
            ([0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, -1.0]),
        ] {
            let got = rotate(SflpDecoder::DUKKI_MOUNT, sensor);
            for k in 0..3 {
                assert!(
                    (got[k] - trunk[k]).abs() < 1e-12,
                    "{sensor:?} -> {got:?}, want {trunk:?}"
                );
            }
        }
    }

    /// Half-precision decoding is hand-rolled, so pin the cases that matter: zero, one,
    /// a negative, and a subnormal. A wrong exponent bias here silently tilts the horizon.
    #[test]
    fn half_precision_decodes_known_values() {
        assert_eq!(half(0x0000), 0.0);
        assert_eq!(half(0x3C00), 1.0);
        assert_eq!(half(0xBC00), -1.0);
        assert_eq!(half(0x3800), 0.5);
        assert!((half(0x3555) - 0.333).abs() < 1e-3);
    }

    /// A block of zeroes is the board saying "SFLP has not started". Reporting identity —
    /// i.e. perfectly upright — would tell fall detection the robot is fine when its
    /// orientation is simply unknown.
    #[test]
    fn all_zero_quaternion_bytes_hold_the_last_good_value() {
        let mut d = SflpDecoder::default();
        assert!(!d.ready());

        let zero = d.decode(&[0u8; IMU_BLOCK_LEN]);
        assert_eq!(zero.quat, [1.0, 0.0, 0.0, 0.0]);
        assert!(!d.ready(), "a zero block must not count as a live sample");

        // 0x3C00 = 1.0 in the x slot would exceed unit norm on its own; use a modest
        // rotation the chip could actually emit.
        let mut block = [0u8; IMU_BLOCK_LEN];
        block[6..8].copy_from_slice(&0x3000u16.to_le_bytes()); // x = 0.125
        let live = d.decode(&block);
        assert_ne!(live.quat, [1.0, 0.0, 0.0, 0.0]);

        let held = d.decode(&[0u8; IMU_BLOCK_LEN]);
        assert_eq!(held.quat, live.quat, "zero block must hold, not reset");
    }

    /// `ready()` gates fall detection in slice 2. If it were true from the first block,
    /// the robot would be judged on a default orientation for the first quarter second.
    #[test]
    fn not_ready_until_the_chip_has_produced_output() {
        let mut d = SflpDecoder::default();
        let mut block = [0u8; IMU_BLOCK_LEN];
        block[6..8].copy_from_slice(&0x3000u16.to_le_bytes());
        for _ in 0..24 {
            d.decode(&block);
        }
        assert!(!d.ready());
        d.decode(&block);
        assert!(d.ready());
    }

    /// In steady state gravity must be a unit vector at any orientation — the policy
    /// observes it directly and was trained on normalised input.
    ///
    /// Three identical blocks per orientation so the median settles. Mid-transient the
    /// median blends three different unit vectors component-wise and the result is
    /// slightly short; that is the runtime's behaviour and is deliberately preserved (see
    /// the note in `decode`).
    #[test]
    fn gravity_is_a_unit_vector_in_steady_state() {
        let mut d = SflpDecoder::default();
        let mut block = [0u8; IMU_BLOCK_LEN];
        for packed in [0x0000u16, 0x3000, 0x3800, 0xB000] {
            block[6..8].copy_from_slice(&packed.to_le_bytes());
            d.decode(&block);
            d.decode(&block);
            let g = d.decode(&block).gravity;
            let mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            assert!(
                (mag - 1.0).abs() < 1e-9,
                "gravity magnitude {mag} for {packed:#06x}"
            );
        }
    }

    /// The transient case, pinned so the bound is known rather than assumed: switching
    /// orientation between ticks blends three vectors and shortens the result. If this
    /// ever gets far from 1.0 the policy is being fed something training never saw.
    #[test]
    fn gravity_stays_close_to_unit_through_a_transient() {
        let mut d = SflpDecoder::default();
        let mut block = [0u8; IMU_BLOCK_LEN];
        block[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
        d.decode(&block);
        block[6..8].copy_from_slice(&0x3800u16.to_le_bytes());
        let g = d.decode(&block).gravity;
        let mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        assert!(mag > 0.5, "transient gravity collapsed to {mag}");
        assert!(mag <= 1.0 + 1e-9);
    }

    /// Gyro counts are signed. Reading them as unsigned would turn every negative rate
    /// into a large positive one, which reads as a robot spinning.
    #[test]
    fn gyro_counts_are_signed() {
        let mut d = SflpDecoder::default();
        let mut block = [0u8; IMU_BLOCK_LEN];
        block[0..2].copy_from_slice(&(-1000i16).to_le_bytes());
        // Three identical blocks so the median settles on this sample.
        d.decode(&block);
        d.decode(&block);
        let out = d.decode(&block);
        let magnitude: f64 = out.gyro.iter().map(|v| v.abs()).sum();
        assert!(magnitude > 0.0);
        let expected = 1000.0 * GYRO_RAD_PER_LSB;
        assert!(
            (magnitude - expected).abs() < 1e-9,
            "expected |gyro| {expected}, got {magnitude}"
        );
    }

    /// The bridge's ±2000 dps counts are four times the `imu_to_dxl` board's.
    #[test]
    fn gyro_scale_follows_the_full_scale() {
        let mut block = [0u8; IMU_BLOCK_LEN];
        block[0..2].copy_from_slice(&1000i16.to_le_bytes());
        let rate = |mut d: SflpDecoder| {
            d = d.with_median(false);
            d.decode(&block).gyro.iter().map(|v| v.abs()).sum::<f64>()
        };
        let at_500 = rate(SflpDecoder::default());
        let at_2000 = rate(SflpDecoder::default().with_gyro_mdps_per_lsb(70.0));
        assert!((at_500 - 1000.0 * 0.0175_f64.to_radians()).abs() < 1e-9);
        assert!(
            (at_2000 - 4.0 * at_500).abs() < 1e-9,
            "{at_2000} vs 4 x {at_500}"
        );
    }

    /// With the median on, a step in the gyro shows a tick late; off, on the tick it happens.
    #[test]
    fn median_off_passes_each_reading_through() {
        let still = [0u8; IMU_BLOCK_LEN];
        let mut turning = [0u8; IMU_BLOCK_LEN];
        turning[0..2].copy_from_slice(&(1000i16).to_le_bytes());
        let magnitude = |d: &ImuData| d.gyro.iter().map(|v| v.abs()).sum::<f64>();

        let mut with = SflpDecoder::new(SflpDecoder::DUKKI_MOUNT);
        let mut without = SflpDecoder::new(SflpDecoder::DUKKI_MOUNT).with_median(false);
        for d in [&mut with, &mut without] {
            d.decode(&still);
            d.decode(&still);
        }
        assert_eq!(
            magnitude(&with.decode(&turning)),
            0.0,
            "median: one new reading is outvoted"
        );
        assert!(
            magnitude(&with.decode(&turning)) > 0.0,
            "median: shows on the second"
        );
        assert!(
            magnitude(&without.decode(&turning)) > 0.0,
            "no median: shows at once"
        );
    }

    fn bridge_block(gyro: [i16; 3], q: [f64; 4]) -> [u8; duck_bridge_proto::IMU_BLOCK_LEN] {
        let mut b = [0u8; duck_bridge_proto::IMU_BLOCK_LEN];
        for (i, g) in gyro.iter().enumerate() {
            b[2 * i..2 * i + 2].copy_from_slice(&g.to_le_bytes());
        }
        for (i, c) in q.iter().enumerate() {
            let n = (c / duck_bridge_proto::IMU_QUAT_LSB).round() as i16;
            b[6 + 2 * i..8 + 2 * i].copy_from_slice(&n.to_le_bytes());
        }
        b
    }

    /// The bridge's block keeps w: a quaternion a hair short of a half turn, which three half floats
    /// cannot tell from the half turn itself, comes through to the hundredth of a degree.
    #[test]
    fn bridge_block_keeps_w_near_a_half_turn() {
        let angle = 179.5_f64.to_radians();
        let axis = [0.6, -0.48, 0.64];
        let s = (angle / 2.0).sin();
        let sensor = [(angle / 2.0).cos(), axis[0] * s, axis[1] * s, axis[2] * s];
        let mut d = SflpDecoder::new([1.0, 0.0, 0.0, 0.0]).with_median(false);
        let got = d.decode_bridge(&bridge_block([0; 3], sensor)).quat;
        let dot: f64 = got.iter().zip(&sensor).map(|(a, b)| a * b).sum();
        let err_deg = 2.0 * dot.abs().min(1.0).acos().to_degrees();
        assert!(err_deg < 0.01, "{err_deg} deg off");
    }

    /// Same gyro, same mount, same orientation as the board's block where the half floats are good.
    #[test]
    fn bridge_block_matches_the_board_block() {
        let q = [0.9238795, 0.0, 0.3826834, 0.0]; // 45 deg about y
        let mut board = [0u8; IMU_BLOCK_LEN];
        board[0..2].copy_from_slice(&123i16.to_le_bytes());
        board[4..6].copy_from_slice(&(-45i16).to_le_bytes());
        board[8..10].copy_from_slice(&0x361Fu16.to_le_bytes()); // 0.3826 as a half
        let a = SflpDecoder::default().with_median(false).decode(&board);
        let b = SflpDecoder::default()
            .with_median(false)
            .decode_bridge(&bridge_block([123, 0, -45], q));
        assert_eq!(a.gyro, b.gyro);
        for k in 0..4 {
            assert!(
                (a.quat[k] - b.quat[k]).abs() < 1e-3,
                "{:?} vs {:?}",
                a.quat,
                b.quat
            );
        }
    }

    #[test]
    fn bridge_block_of_zeroes_holds_and_is_not_ready() {
        let mut d = SflpDecoder::default();
        d.decode_bridge(&bridge_block([0; 3], [0.0; 4]));
        assert!(!d.ready());
        let live = d.decode_bridge(&bridge_block([0; 3], [0.0, 1.0, 0.0, 0.0]));
        let held = d.decode_bridge(&bridge_block([0; 3], [0.0; 4]));
        assert_eq!(live.quat, held.quat);
    }
}
