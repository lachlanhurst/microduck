//! A synthetic world with ground truth, for testing the mapper without a robot.
//!
//! Rooms are vertical prisms — walls, boxes, table legs and table tops — and the robot is a
//! script of walks, stops and carries. It produces the two streams the service consumes, built
//! the way the real ones are: state at 50 Hz carrying odometry that drifts (stride scale, gyro
//! bias, lateral slip), depth at 15 Hz stamped when read rather than when captured, the head
//! sweeping during stops, the trunk bobbing while it walks. The truth is kept alongside, so a
//! test can ask how wrong the mapper is, not merely whether it ran.
//!
//! The MuJoCo twin is the higher-fidelity bench; this one is deterministic, runs in
//! milliseconds, and lives next to the code it tests.

use kinematics::{Pose, Quat};

use crate::input::{Activity, DepthFrame, StateSample};
use crate::se2::{Pose2, wrap};

/// A convex polygon (counter-clockwise) extruded between two heights.
#[derive(Debug, Clone)]
pub struct Prism {
    pub poly: Vec<[f64; 2]>,
    pub z0: f64,
    pub z1: f64,
}

impl Prism {
    pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64, z0: f64, z1: f64) -> Self {
        Self {
            poly: vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            z0,
            z1,
        }
    }

    /// Distance along the unit ray `o + t·d` to where it enters, if it does, by clipping the ray
    /// against every face's half-space.
    fn hit(&self, o: [f64; 3], d: [f64; 3]) -> Option<f64> {
        let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut clip = |num: f64, den: f64| -> bool {
            // Inside where num + t·den <= 0.
            if den.abs() < 1e-12 {
                return num <= 0.0;
            }
            let t = -num / den;
            if den < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            true
        };
        let n = self.poly.len();
        for i in 0..n {
            let a = self.poly[i];
            let b = self.poly[(i + 1) % n];
            let nrm = [b[1] - a[1], a[0] - b[0]];
            if !clip(
                nrm[0] * (o[0] - a[0]) + nrm[1] * (o[1] - a[1]),
                nrm[0] * d[0] + nrm[1] * d[1],
            ) {
                return None;
            }
        }
        if !clip(self.z0 - o[2], -d[2]) || !clip(o[2] - self.z1, d[2]) {
            return None;
        }
        (t0 <= t1 && t0 > 0.0).then_some(t0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct World {
    pub prisms: Vec<Prism>,
}

impl World {
    /// Nearest surface along a unit ray, the floor included.
    pub fn cast(&self, o: [f64; 3], d: [f64; 3]) -> Option<f64> {
        let mut best = (d[2] < -1e-9).then(|| -o[2] / d[2]);
        for p in &self.prisms {
            if let Some(t) = p.hit(o, d) {
                best = Some(best.map_or(t, |b: f64| b.min(t)));
            }
        }
        best
    }

    /// A walled room with one thin wall per side, `w × h`, its low corner at the origin.
    pub fn room(w: f64, h: f64) -> Self {
        let t = 0.05;
        Self {
            prisms: vec![
                Prism::rect(-t, -t, w + t, 0.0, 0.0, 1.0),
                Prism::rect(-t, h, w + t, h + t, 0.0, 1.0),
                Prism::rect(-t, 0.0, 0.0, h, 0.0, 1.0),
                Prism::rect(w, 0.0, w + t, h, 0.0, 1.0),
            ],
        }
    }

    pub fn with(mut self, p: Prism) -> Self {
        self.prisms.push(p);
        self
    }

    /// A table: four legs and a top at 0.7 m — open underneath for a duck.
    pub fn with_table(self, x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let l = 0.04;
        self.with(Prism::rect(x0, y0, x0 + l, y0 + l, 0.0, 0.7))
            .with(Prism::rect(x1 - l, y0, x1, y0 + l, 0.0, 0.7))
            .with(Prism::rect(x0, y1 - l, x0 + l, y1, 0.0, 0.7))
            .with(Prism::rect(x1 - l, y1 - l, x1, y1, 0.0, 0.7))
            .with(Prism::rect(x0, y0, x1, y1, 0.66, 0.7))
    }
}

/// How the robot's odometry lies.
#[derive(Debug, Clone, Copy)]
pub struct Drift {
    /// Stride scale error: odometry reads `1 + scale` times the distance walked.
    pub scale: f64,
    /// Sideways slip per metre walked, metres (a constant crab).
    pub slip_per_m: f64,
    /// Gyro bias left after fusion, rad/s.
    pub yaw_bias: f64,
    /// Gyro scale error on turns.
    pub yaw_scale: f64,
}

impl Drift {
    pub const NONE: Self = Self {
        scale: 0.0,
        slip_per_m: 0.0,
        yaw_bias: 0.0,
        yaw_scale: 0.0,
    };
}

/// Odometry error that is different every time — a random walk on top of [`Drift`]'s constants,
/// its variance growing with the distance walked and the angle turned. All zero by default.
#[derive(Debug, Clone, Copy, Default)]
pub struct OdoNoise {
    /// Along the direction of travel, metres per √metre walked.
    pub along_per_sqrt_m: f64,
    /// Across it, metres per √metre walked (feet slipping sideways).
    pub across_per_sqrt_m: f64,
    /// Position error from turning, metres per √radian (feet scrubbing in a turn on the spot).
    pub xy_per_sqrt_rad: f64,
    /// Heading error from turning, radians per √radian.
    pub yaw_per_sqrt_rad: f64,
    /// Every walk gets its own stride scale and sideways slip on top of [`Drift`]'s, drawn with
    /// these spreads (one σ): feet that skid differently at every speed and on every stretch of
    /// floor.
    pub hop_scale_sd: f64,
    pub hop_slip_sd: f64,
}

/// A closer model of the real sensor than uniform noise under a hard cutoff: noise that grows with
/// range, zones that return nothing, and zones that straddle a depth edge. Fitted to a recording
/// of a VL53L8CX on a robot (`Robot::dukki`); `None` keeps the simple model.
#[derive(Debug, Clone, Copy)]
pub struct Sensor {
    /// Range noise, one σ: `noise_m + noise_per_m × range`.
    pub noise_m: f64,
    pub noise_per_m: f64,
    /// Chance a zone reports nothing valid: `dropout + dropout_per_m × range`.
    pub dropout: f64,
    pub dropout_per_m: f64,
    /// Half the width of a zone, radians. A zone is a cone, not a ray: when the surfaces inside
    /// it differ in range by more than `edge_min_m` it reports the nearest, a blend, or nothing.
    /// Zero casts one ray a zone.
    pub edge_half_rad: f64,
    pub edge_min_m: f64,
    /// Range scale error: the sensor reads `1 + range_scale` times the truth.
    pub range_scale: f64,
}

/// The idle glances of a robot left standing (`robotd`'s `[idle]`): after a pause it looks
/// somewhere, holds, and looks somewhere else — not a sweep.
#[derive(Debug, Clone, Copy)]
pub struct Idle {
    /// Stillness before the first glance, seconds.
    pub after_s: f64,
    /// Furthest a glance turns the head, radians.
    pub yaw: f64,
    /// Furthest it tips it up or down, radians.
    pub pitch: f64,
    pub hold_min_s: f64,
    pub hold_max_s: f64,
    pub travel_s: f64,
    /// How often a glance goes back to the middle.
    pub centre_chance: f64,
}

impl Default for Idle {
    fn default() -> Self {
        Self {
            after_s: 2.0,
            yaw: 0.6,
            pitch: 0.2,
            hold_min_s: 1.0,
            hold_max_s: 3.0,
            travel_s: 0.6,
            centre_chance: 0.25,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Step {
    /// Turn to face the target, then walk straight to it.
    Walk { to: [f64; 2] },
    /// Turn in place to a heading.
    Turn { yaw: f64 },
    /// Turn in place by an angle, radians — any amount, where `Turn` takes the short way round.
    Spin { by: f64 },
    /// Stand still for `secs`, sweeping the head if `sweep`.
    Stop { secs: f64, sweep: bool },
    /// Stand still for `secs` with the idle glances ([`Idle`]) instead of a sweep.
    Idle { secs: f64 },
    /// Picked up, carried to a pose, put down. Odometry position freezes while carried (its feet
    /// are in the air); the gyro keeps the heading.
    Carry { to: Pose2 },
    /// Sits for `secs`, then stands. With `to`, it is carried there while seated: the pick-up
    /// detector does not watch a seated robot, so nothing but the sit says it moved; the legs see
    /// nothing and the gyro sees the turn.
    Sit { secs: f64, to: Option<Pose2> },
    /// A stumble: the pick-up detector fires for a third of a second while the robot lurches by
    /// `by` (in its own frame), the way a fall begins on the real robot.
    Stumble { by: Pose2 },
}

pub struct Robot {
    pub world: World,
    pub drift: Drift,
    pub truth: Pose2,
    pub odom: Pose2,
    pub t_ns: u64,
    /// Read latency of a depth frame after its capture.
    pub tof_latency_ns: u64,
    /// Range noise, metres, deterministic.
    pub range_noise_m: f64,
    /// The sensor stops reporting beyond this.
    pub max_range_m: f64,
    /// The sensor's turn about its own +y that the kinematic model does not know — the real
    /// head's, measured (`ProjectConfig::pitch_offset_rad`).
    pub tof_pitch_error_rad: f64,
    pub head_pitch: f64,
    pub walk_speed: f64,
    pub turn_speed: f64,
    /// Trunk pitch swing while walking, radians.
    pub bob_rad: f64,
    /// The realistic sensor model, when set; `range_noise_m` is then unused.
    pub sensor: Option<Sensor>,
    pub odo_noise: OdoNoise,
    pub idle: Idle,
    /// A sweeping stop's amplitude, radians, and period, seconds.
    pub sweep_yaw: f64,
    pub sweep_period_s: f64,
    /// Sensor pitch the kinematics do not see, different every frame (gear play, the head
    /// bouncing on its neck): one σ, standing and moving.
    pub pitch_jitter_still_rad: f64,
    pub pitch_jitter_moving_rad: f64,
    next_frame_ns: u64,
    rng: u64,
    head_yaw: f64,
    glance_pitch: f64,
    hop_scale: f64,
    hop_slip: f64,
    seated: bool,
    /// The truth at each state tick, for tests.
    pub truth_log: Vec<(u64, Pose2)>,
}

/// Something the robot emitted, in time order.
pub enum Out {
    State(StateSample),
    Depth(DepthFrame),
}

const TICK_NS: u64 = 20_000_000;
const FRAME_NS: u64 = 66_666_667;
const WALK_SPEED: f64 = 0.15;
const TURN_SPEED: f64 = 0.6;

impl Robot {
    pub fn new(world: World, start: Pose2, drift: Drift) -> Self {
        Self {
            world,
            drift,
            truth: start,
            odom: start,
            t_ns: 1_000_000_000,
            tof_latency_ns: 60_000_000,
            range_noise_m: 0.01,
            max_range_m: 1.6,
            tof_pitch_error_rad: 3f64.to_radians(),
            head_pitch: 8f64.to_radians(),
            walk_speed: WALK_SPEED,
            turn_speed: TURN_SPEED,
            bob_rad: 0.03,
            sensor: None,
            odo_noise: OdoNoise::default(),
            idle: Idle::default(),
            sweep_yaw: 0.9,
            sweep_period_s: 6.0,
            pitch_jitter_still_rad: 0.0,
            pitch_jitter_moving_rad: 0.0,
            next_frame_ns: 1_000_000_000,
            rng: 0x2545_f491_4f6c_dd1d,
            head_yaw: 0.0,
            glance_pitch: 0.0,
            hop_scale: 0.0,
            hop_slip: 0.0,
            seated: false,
            truth_log: Vec::new(),
        }
    }

    fn noise(&mut self) -> f64 {
        // xorshift: deterministic, so a failing test fails the same way twice.
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    /// Seed the noise, for runs that differ.
    pub fn seed(&mut self, seed: u64) {
        self.rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        for _ in 0..8 {
            self.noise();
        }
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.noise() + 0.5
    }

    /// Standard normal (Box–Muller).
    fn gauss(&mut self) -> f64 {
        let u = self.uniform().max(1e-12);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    /// Run a script, handing every emitted sample to `sink` in time order.
    pub fn run(&mut self, steps: &[Step], sink: &mut dyn FnMut(Out)) {
        for &s in steps {
            match s {
                Step::Walk { to } => {
                    if self.odo_noise.hop_scale_sd != 0.0 || self.odo_noise.hop_slip_sd != 0.0 {
                        self.hop_scale = self.odo_noise.hop_scale_sd * self.gauss();
                        self.hop_slip = self.odo_noise.hop_slip_sd * self.gauss();
                    }
                    let yaw = (to[1] - self.truth.y).atan2(to[0] - self.truth.x);
                    self.turn_to(yaw, sink);
                    let dist = (to[0] - self.truth.x).hypot(to[1] - self.truth.y);
                    let n = (dist / (self.walk_speed * TICK_NS as f64 * 1e-9))
                        .ceil()
                        .max(1.0) as usize;
                    let step = dist / n as f64;
                    for k in 0..n {
                        let bob = self.bob_rad * (k as f64 * 0.8).sin();
                        self.tick(Pose2::new(step, 0.0, 0.0), true, false, bob, sink);
                    }
                }
                Step::Turn { yaw } => self.turn_to(yaw, sink),
                Step::Spin { by } => self.turn_by(by, sink),
                Step::Idle { secs } => {
                    let dt = TICK_NS as f64 * 1e-9;
                    let n = (secs / dt) as usize;
                    let idle = self.idle;
                    let (mut from, mut to) = ([0.0; 2], [0.0; 2]);
                    let (mut start, mut next) = (0.0, idle.after_s);
                    for k in 0..n {
                        let t = k as f64 * dt;
                        if t >= next {
                            from = [self.head_yaw, self.glance_pitch];
                            to = if self.uniform() < idle.centre_chance {
                                [0.0, 0.0]
                            } else {
                                [
                                    idle.yaw * 2.0 * self.noise(),
                                    idle.pitch * 2.0 * self.noise(),
                                ]
                            };
                            start = t;
                            next = t
                                + idle.travel_s
                                + idle.hold_min_s
                                + (idle.hold_max_s - idle.hold_min_s) * self.uniform();
                        }
                        let u = ((t - start) / idle.travel_s).clamp(0.0, 1.0);
                        let e = u * u * (3.0 - 2.0 * u);
                        self.head_yaw = from[0] + e * (to[0] - from[0]);
                        self.glance_pitch = from[1] + e * (to[1] - from[1]);
                        self.tick(Pose2::IDENTITY, false, false, 0.0, sink);
                    }
                    self.head_yaw = 0.0;
                    self.glance_pitch = 0.0;
                }
                Step::Stop { secs, sweep } => {
                    let n = (secs / (TICK_NS as f64 * 1e-9)) as usize;
                    for k in 0..n {
                        // A head sweep of ±0.9 rad over 6 s, starting forward.
                        self.head_yaw = if sweep {
                            self.sweep_yaw
                                * (2.0 * std::f64::consts::PI * k as f64 * TICK_NS as f64 * 1e-9
                                    / self.sweep_period_s)
                                    .sin()
                        } else {
                            0.0
                        };
                        self.tick(Pose2::IDENTITY, false, false, 0.0, sink);
                    }
                    self.head_yaw = 0.0;
                }
                Step::Stumble { by } => {
                    let to = self.truth.compose(by);
                    for _ in 0..18 {
                        self.tick(Pose2::IDENTITY, false, true, 0.0, sink);
                    }
                    let dyaw = wrap(to.yaw - self.truth.yaw);
                    self.truth = to;
                    self.odom.yaw = wrap(self.odom.yaw + dyaw * (1.0 + self.drift.yaw_scale));
                    // Getting back up: a second of limp-and-pose before it stands again.
                    for _ in 0..50 {
                        self.tick(Pose2::IDENTITY, true, false, 0.0, sink);
                    }
                }
                Step::Sit { secs, to } => {
                    self.seated = true;
                    let n = ((secs / (TICK_NS as f64 * 1e-9)) as usize).max(2);
                    for _ in 0..n / 2 {
                        self.tick(Pose2::IDENTITY, false, false, 0.0, sink);
                    }
                    if let Some(to) = to {
                        let dyaw = wrap(to.yaw - self.truth.yaw);
                        self.truth = to;
                        self.odom.yaw = wrap(self.odom.yaw + dyaw * (1.0 + self.drift.yaw_scale));
                    }
                    for _ in n / 2..n {
                        self.tick(Pose2::IDENTITY, false, false, 0.0, sink);
                    }
                    self.seated = false;
                }
                Step::Carry { to } => {
                    for _ in 0..100 {
                        self.tick(Pose2::IDENTITY, false, true, 0.0, sink);
                    }
                    let dyaw = wrap(to.yaw - self.truth.yaw);
                    self.truth = to;
                    // The gyro sees the turn; the legs see nothing.
                    self.odom.yaw = wrap(self.odom.yaw + dyaw * (1.0 + self.drift.yaw_scale));
                    for _ in 0..50 {
                        self.tick(Pose2::IDENTITY, false, true, 0.0, sink);
                    }
                }
            }
        }
    }

    fn turn_to(&mut self, yaw: f64, sink: &mut dyn FnMut(Out)) {
        self.turn_by(wrap(yaw - self.truth.yaw), sink);
    }

    fn turn_by(&mut self, d: f64, sink: &mut dyn FnMut(Out)) {
        let n = (d.abs() / (self.turn_speed * TICK_NS as f64 * 1e-9)).ceil() as usize;
        for _ in 0..n {
            self.tick(Pose2::new(0.0, 0.0, d / n as f64), true, false, 0.0, sink);
        }
    }

    /// Advance one control tick by `delta` in the body frame, emitting state and any depth frame
    /// captured during it.
    fn tick(
        &mut self,
        delta: Pose2,
        commanded: bool,
        carried: bool,
        pitch: f64,
        sink: &mut dyn FnMut(Out),
    ) {
        let dt = TICK_NS as f64 * 1e-9;
        self.truth = self.truth.compose(delta);
        if !carried {
            let d = self.drift;
            let lin = delta.x.hypot(delta.y);
            let scale = d.scale + self.hop_scale;
            let mut od = Pose2::new(
                delta.x * (1.0 + scale),
                delta.y * (1.0 + scale) + (d.slip_per_m + self.hop_slip) * lin,
                delta.yaw * (1.0 + d.yaw_scale),
            );
            let n = self.odo_noise;
            if lin > 0.0 && (n.along_per_sqrt_m != 0.0 || n.across_per_sqrt_m != 0.0) {
                od.x += n.along_per_sqrt_m * lin.sqrt() * self.gauss();
                od.y += n.across_per_sqrt_m * lin.sqrt() * self.gauss();
            }
            let ang = delta.yaw.abs();
            if ang > 0.0 && (n.xy_per_sqrt_rad != 0.0 || n.yaw_per_sqrt_rad != 0.0) {
                od.x += n.xy_per_sqrt_rad * ang.sqrt() * self.gauss();
                od.y += n.xy_per_sqrt_rad * ang.sqrt() * self.gauss();
                od.yaw += n.yaw_per_sqrt_rad * ang.sqrt() * self.gauss();
            }
            self.odom = self.odom.compose(od);
        }
        self.odom.yaw = wrap(self.odom.yaw + self.drift.yaw_bias * dt);
        self.t_ns += TICK_NS;
        self.truth_log.push((self.t_ns, self.truth));

        // Depth frames captured during this tick, emitted after it (they are read later).
        while self.next_frame_ns <= self.t_ns {
            let cap = self.next_frame_ns;
            self.next_frame_ns += FRAME_NS;
            let f = self.depth(cap, pitch, commanded);
            // The reading lags the capture; the service sees it after this tick's state, which is
            // what a mapper waiting on state history must cope with.
            sink(Out::Depth(f));
        }
        sink(Out::State(self.state(commanded, carried, pitch)));
    }

    fn trunk_quat(&self, yaw: f64, pitch: f64) -> Quat {
        Quat::from_axis_angle([0.0, 0.0, 1.0], yaw) * Quat::from_axis_angle([0.0, 1.0, 0.0], pitch)
    }

    fn tof_in_trunk(&self) -> Pose {
        let q = Quat::from_axis_angle([0.0, 0.0, 1.0], self.head_yaw)
            * Quat::from_axis_angle([0.0, 1.0, 0.0], self.head_pitch + self.glance_pitch);
        let (s, c) = self.head_yaw.sin_cos();
        // The sensor sits ahead of the neck's yaw axis; turning the head swings it round.
        Pose::new([0.05 + 0.03 * c, 0.03 * s, 0.13], q)
    }

    fn state(&self, commanded: bool, carried: bool, pitch: f64) -> StateSample {
        StateSample {
            t_ns: self.t_ns,
            trunk_pos: [self.odom.x, self.odom.y, 0.12],
            odom_yaw: self.odom.yaw,
            trunk_quat: self.trunk_quat(self.odom.yaw, pitch),
            tof_in_trunk: self.tof_in_trunk(),
            activity: Activity {
                commanded,
                picked_up: carried,
                sitting: self.seated,
                ..Activity::default()
            },
        }
    }

    fn depth(&mut self, capture_ns: u64, pitch: f64, moving: bool) -> DepthFrame {
        let trunk = Pose::new(
            [self.truth.x, self.truth.y, 0.12],
            self.trunk_quat(self.truth.yaw, pitch),
        );
        let mut sensor = trunk * self.tof_in_trunk();
        let jitter = if moving {
            self.pitch_jitter_moving_rad
        } else {
            self.pitch_jitter_still_rad
        };
        let unseen = self.tof_pitch_error_rad
            + if jitter != 0.0 {
                jitter * self.gauss()
            } else {
                0.0
            };
        sensor.quat = sensor.quat * Quat::from_axis_angle([0.0, 1.0, 0.0], unseen);
        let beams = *kinematics::tof::Reprojector::alpha().beams();
        let mut distance_mm = vec![0i16; 64];
        let mut status = vec![0u8; 64];
        for (i, b) in beams.iter().enumerate() {
            let d = sensor.quat.rotate(*b);
            let Some(model) = self.sensor else {
                if let Some(t) = self.world.cast(sensor.pos, d)
                    && t <= self.max_range_m
                {
                    // The VL53L5CX reports distance along its optical axis, not along each zone's beam.
                    let r = t * b[0] + self.range_noise_m * 2.0 * self.noise();
                    distance_mm[i] = (r * 1000.0) as i16;
                    status[i] = 5;
                }
                continue;
            };
            let Some(centre) = self
                .world
                .cast(sensor.pos, d)
                .filter(|&t| t <= self.max_range_m)
            else {
                continue;
            };
            let mut t = centre;
            if model.edge_half_rad > 0.0 {
                // The zone is a cone: four more rays at its corners. Where they disagree it
                // straddles an edge, and the real sensor reports the nearer surface, a blend of
                // the two, or nothing it calls valid.
                let e = model.edge_half_rad;
                let (mut lo, mut hi, mut sum, mut n) = (centre, centre, centre, 1.0);
                for (az, el) in [(e, e), (e, -e), (-e, e), (-e, -e)] {
                    let sub = Quat::from_axis_angle([0.0, 0.0, 1.0], az)
                        * Quat::from_axis_angle([0.0, 1.0, 0.0], el);
                    let ds = sensor.quat.rotate(sub.rotate(*b));
                    match self
                        .world
                        .cast(sensor.pos, ds)
                        .filter(|&t| t <= self.max_range_m)
                    {
                        Some(ts) => {
                            lo = lo.min(ts);
                            hi = hi.max(ts);
                            sum += ts;
                            n += 1.0;
                        }
                        None => hi = f64::INFINITY,
                    }
                }
                if hi - lo > model.edge_min_m.max(0.1 * lo) {
                    let u = self.uniform();
                    if u < 0.4 {
                        t = lo;
                    } else if u < 0.7 {
                        t = sum / n;
                    } else {
                        continue;
                    }
                }
            }
            if self.uniform() < model.dropout + model.dropout_per_m * t {
                continue;
            }
            let sigma = model.noise_m + model.noise_per_m * t;
            let r = (t * (1.0 + model.range_scale) + sigma * self.gauss()) * b[0];
            if r > 0.0 {
                distance_mm[i] = (r * 1000.0) as i16;
                status[i] = 5;
            }
        }
        DepthFrame {
            t_ns: capture_ns + self.tof_latency_ns,
            distance_mm,
            status,
            ..DepthFrame::default()
        }
    }

    /// The true pose at a time.
    pub fn truth_at(&self, t_ns: u64) -> Option<Pose2> {
        let i = self.truth_log.partition_point(|(t, _)| *t <= t_ns);
        self.truth_log.get(i.checked_sub(1)?).map(|(_, p)| *p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_hit_walls_tables_and_floor_where_they_should() {
        let w = World::room(4.0, 3.0).with_table(2.0, 1.0, 3.0, 2.0);
        // Level ray along +x from (1, 1.5, 0.25): passes under the table top (0.66 m) between
        // the legs, reaches the far wall at x = 4.
        let t = w.cast([1.0, 1.5, 0.25], [1.0, 0.0, 0.0]).unwrap();
        assert!((t - 3.0).abs() < 1e-9, "{t}");
        // Down at 45°: the floor at 0.25·√2.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let t = w.cast([1.0, 1.5, 0.25], [s, 0.0, -s]).unwrap();
        assert!((t - 0.25 * 2f64.sqrt()).abs() < 1e-9);
        // Through a leg at y = 1.02.
        let t = w.cast([1.0, 1.02, 0.25], [1.0, 0.0, 0.0]).unwrap();
        assert!((t - 1.0).abs() < 1e-9, "{t}");
    }
}
