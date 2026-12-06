//! Mapping variants against a simulated Dukki with ground truth.
//!
//! The simulated robot is `maploc::sim` set to what a recorded pad session on the real robot
//! measured (dukki `docs/mapping-study.md`): the ToF's reach, noise and dropouts, the head pitched
//! down with the idle glances instead of a sweep, odometry that reads a few percent short and
//! wanders a few centimetres, and pad-style driving — hops of a metre or so with a lot of turning.
//! Each variant changes one thing about the robot's behaviour or the mapper's settings and is run
//! over the same seeds and rooms; the table is how well the mapper knew where it was and how much
//! of the room it drew.
//!
//! ```text
//! cargo run -p maploc --release --example dukki_bench -- [--seeds N] [--only name,name] [--detail name]
//! ```

use std::collections::HashSet;

use maploc::mapper::{Event, Mapper, MapperConfig, MatchSummary};
use maploc::se2::{Pose2, wrap};
use maploc::sim::{Drift, Idle, OdoNoise, Out, Prism, Robot, Sensor, Step, World};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        for _ in 0..8 {
            r.next();
        }
        r
    }
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
    fn gauss(&mut self) -> f64 {
        let u = self.next().max(1e-12);
        let v = self.next();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

struct Room {
    #[allow(dead_code)]
    name: &'static str,
    world: World,
    size: [f64; 2],
    start: Pose2,
}

fn rotated(cx: f64, cy: f64, w: f64, h: f64, deg: f64, z1: f64) -> Prism {
    let (s, c) = deg.to_radians().sin_cos();
    let corner = |x: f64, y: f64| [cx + c * x - s * y, cy + s * x + c * y];
    Prism {
        poly: vec![
            corner(-w / 2.0, -h / 2.0),
            corner(w / 2.0, -h / 2.0),
            corner(w / 2.0, h / 2.0),
            corner(-w / 2.0, h / 2.0),
        ],
        z0: 0.0,
        z1,
    }
}

fn leg(x: f64, y: f64) -> Prism {
    Prism::rect(x, y, x + 0.03, y + 0.03, 0.0, 0.45)
}

/// The rooms with the furniture a flat map draws badly: see [`Opts::overhang`].
fn with_overhangs(mut rooms: Vec<Room>) -> Vec<Room> {
    for room in &mut rooms {
        let mut out = Vec::new();
        for p in std::mem::take(&mut room.world.prisms) {
            let (x0, x1) = p
                .poly
                .iter()
                .fold((f64::MAX, f64::MIN), |a, q| (a.0.min(q[0]), a.1.max(q[0])));
            let (y0, y1) = p
                .poly
                .iter()
                .fold((f64::MAX, f64::MIN), |a, q| (a.0.min(q[1]), a.1.max(q[1])));
            let furniture =
                p.z0 == 0.0 && p.z1 > 0.30 && p.z1 < 0.99 && (x1 - x0) > 0.3 && (y1 - y0) > 0.3;
            if !furniture {
                out.push(p);
                continue;
            }
            // The lower third stands 8 cm proud on its long open sides (a seat, a plinth turned
            // inside out); the rest is the body.
            out.push(Prism {
                z0: 0.18,
                ..p.clone()
            });
            out.push(Prism::rect(
                x0 - 0.08,
                y0 - 0.08,
                x1 + 0.08,
                y1 + 0.08,
                0.0,
                0.18,
            ));
        }
        room.world.prisms = out;
    }
    rooms
}

fn rooms() -> Vec<Room> {
    vec![
        // About the room the recording was made in: 5.5 × 4 m, furniture round the walls.
        Room {
            name: "lounge",
            world: World::room(5.5, 4.0)
                .with(Prism::rect(0.0, 1.0, 0.9, 2.8, 0.0, 0.45)) // sofa
                .with(Prism::rect(1.7, 1.6, 2.4, 2.2, 0.0, 0.35)) // coffee table, solid
                .with(Prism::rect(2.5, 0.0, 4.0, 0.4, 0.0, 0.6)) // cabinet
                .with_table(3.7, 2.5, 4.9, 3.4)
                .with(leg(3.5, 2.7))
                .with(leg(3.5, 3.1))
                .with(leg(3.2, 2.7))
                .with(leg(3.2, 3.1))
                .with(rotated(4.8, 1.1, 0.5, 0.4, 12.0, 0.5)) // an armchair, askew
                .with(Prism::rect(1.4, 3.65, 2.6, 4.0, 0.0, 1.0)), // bookshelf
            size: [5.5, 4.0],
            start: Pose2::new(1.5, 0.8, 0.3),
        },
        // Upstream's test room: small, everything close.
        Room {
            name: "small",
            world: World::room(4.0, 3.0)
                .with_table(2.4, 1.8, 3.4, 2.6)
                .with(Prism::rect(0.0, 1.2, 0.5, 1.9, 0.0, 0.45))
                .with(Prism::rect(1.6, 0.0, 2.3, 0.35, 0.0, 0.5))
                .with(Prism::rect(1.9, 1.3, 2.1, 1.5, 0.0, 0.15)),
            size: [4.0, 3.0],
            start: Pose2::new(1.0, 0.8, 0.0),
        },
        // Big and bare: long walls, little else. The hard case for a short-range sensor.
        Room {
            name: "bare",
            world: World::room(7.0, 5.0)
                .with(Prism::rect(0.0, 3.6, 0.6, 5.0, 0.0, 0.8))
                .with(Prism::rect(3.0, 2.2, 3.8, 2.8, 0.0, 0.4))
                .with(rotated(6.2, 0.9, 0.6, 0.6, 30.0, 0.5)),
            size: [7.0, 5.0],
            start: Pose2::new(1.2, 1.0, 0.5),
        },
    ]
}

fn dist_to_poly(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    let mut inside = true;
    let mut best = f64::INFINITY;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let (px, py) = (p[0] - a[0], p[1] - a[1]);
        if ex * py - ey * px < 0.0 {
            inside = false;
        }
        let u = ((px * ex + py * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
        best = best.min((px - u * ex).hypot(py - u * ey));
    }
    if inside { 0.0 } else { best }
}

/// Whether the duck can stand at `p`: clear of everything it could walk into (a table top is not).
fn clear(room: &Room, p: [f64; 2], margin: f64) -> bool {
    p[0] > margin
        && p[1] > margin
        && p[0] < room.size[0] - margin
        && p[1] < room.size[1] - margin
        && room
            .world
            .prisms
            .iter()
            .filter(|q| q.z0 < 0.30)
            .all(|q| dist_to_poly(p, &q.poly) >= margin)
}

#[derive(Clone, Copy, PartialEq)]
enum Look {
    /// `robotd`'s idle glances: what a pad-driven robot does today.
    Glance,
    /// A deliberate sweep, ±`Robot::sweep_yaw`.
    Sweep,
    /// A full turn on the spot before standing: the legs as the scanner.
    Spin,
    /// Sweep, and spin.
    SweepSpin,
}

/// A pad-style drive: hops to somewhere clear, often with extra turning, a stop at each.
fn route(room: &Room, seed: u64, hops: usize, look: Look) -> Vec<Step> {
    route_from(room, seed, hops, look, [room.start.x, room.start.y])
}

fn route_from(room: &Room, seed: u64, hops: usize, look: Look, from: [f64; 2]) -> Vec<Step> {
    let mut rng = Rng::new(seed);
    let mut at = from;
    let mut steps = Vec::new();
    let mut spin_sign = 1.0;
    let mut stop = |rng: &mut Rng, steps: &mut Vec<Step>| {
        let secs = rng.range(4.0, 12.0);
        // Alternate ways round: a gyro scale error then cancels instead of adding up.
        spin_sign = -spin_sign;
        match look {
            Look::Glance => steps.push(Step::Idle { secs }),
            Look::Sweep => steps.push(Step::Stop { secs, sweep: true }),
            Look::Spin => {
                steps.push(Step::Spin {
                    by: spin_sign * 2.0 * std::f64::consts::PI,
                });
                steps.push(Step::Idle { secs });
            }
            Look::SweepSpin => {
                steps.push(Step::Spin {
                    by: spin_sign * 2.0 * std::f64::consts::PI,
                });
                steps.push(Step::Stop { secs, sweep: true });
            }
        }
    };
    stop(&mut rng, &mut steps);
    for _ in 0..hops {
        let mut to = None;
        for _ in 0..400 {
            let (a, d) = (
                rng.range(-std::f64::consts::PI, std::f64::consts::PI),
                rng.range(0.4, 2.6),
            );
            let p = [at[0] + d * a.cos(), at[1] + d * a.sin()];
            let n = (d / 0.05).ceil() as usize;
            let path_clear = (0..=n).all(|k| {
                let u = k as f64 / n as f64;
                clear(
                    room,
                    [at[0] + u * (p[0] - at[0]), at[1] + u * (p[1] - at[1])],
                    0.22,
                )
            });
            if clear(room, p, 0.30) && path_clear {
                to = Some(p);
                break;
            }
        }
        let Some(to) = to else { continue };
        // The pad session turned ~130° a hop on average, up to two full turns.
        if rng.next() < 0.4 {
            let sign = if rng.next() < 0.5 { -1.0 } else { 1.0 };
            steps.push(Step::Spin {
                by: sign * rng.range(1.5, 7.0),
            });
        }
        steps.push(Step::Walk { to });
        at = to;
        stop(&mut rng, &mut steps);
    }
    steps
}

/// The robot as measured: see the module doc.
fn dukki(room: &Room, seed: u64) -> Robot {
    let mut rng = Rng::new(seed ^ 0x5eed);
    // At pad speeds the same walls come out 10–15 % nearer after a walk toward them than
    // odometry predicts, and the robot ends about 9 % of the distance to the right of where
    // odometry puts it; a slow taped walk read 4 % short. Each walk differs.
    let drift = Drift {
        scale: -0.07 + 0.02 * rng.gauss(),
        slip_per_m: 0.09 + 0.02 * rng.gauss(),
        yaw_bias: (0.2f64.to_radians() / 60.0) * rng.gauss(),
        yaw_scale: 0.001 * rng.gauss(),
    };
    let mut r = Robot::new(room.world.clone(), room.start, drift);
    r.seed(seed);
    r.walk_speed = 0.25;
    r.turn_speed = 1.0;
    // Standing, the sensor axis sits 14° below level by the joints, and a degree or two more by
    // what the joints do not show; the mapper assumes 3°.
    r.head_pitch = 14f64.to_radians();
    r.tof_pitch_error_rad = 1.6f64.to_radians();
    r.pitch_jitter_still_rad = 0.3f64.to_radians();
    r.pitch_jitter_moving_rad = 1.2f64.to_radians();
    r.max_range_m = 3.0;
    r.sensor = Some(Sensor {
        noise_m: 0.003,
        noise_per_m: 0.008,
        dropout: 0.06,
        dropout_per_m: 0.04,
        edge_half_rad: 2f64.to_radians(),
        edge_min_m: 0.08,
        range_scale: 0.0,
    });
    r.odo_noise = OdoNoise {
        along_per_sqrt_m: 0.010,
        across_per_sqrt_m: 0.015,
        xy_per_sqrt_rad: 0.004,
        yaw_per_sqrt_rad: 0.0035,
        hop_scale_sd: 0.02,
        hop_slip_sd: 0.015,
    };
    r.idle = Idle {
        after_s: 3.0,
        yaw: 0.55,
        pitch: 0.15,
        hold_min_s: 1.0,
        hold_max_s: 3.0,
        travel_s: 0.6,
        centre_chance: 0.25,
    };
    r
}

/// What a run adds to its variant, from the command line.
#[derive(Clone, Default)]
struct Opts {
    /// Mapper settings laid over the variant's, as `replay --set` takes them.
    sets: Vec<(String, String)>,
    /// The odometry the robot has: "skid" (the default, as recorded), "right" (the bridge taking
    /// all of it out, as on the recording) or "left8" (8 % still short, as the bridge leaves the
    /// physics simulation).
    odo: String,
    /// What happens to the robot after the map is made: "carry", "sitcarry", "sit", "stumble".
    kidnap: Option<String>,
    /// A room that is not all upright blocks standing still.
    clutter: bool,
    /// Furniture whose front is at a different depth at different heights: a sofa's seat ahead
    /// of its back, a cabinet on a recessed plinth, a shelf over its base.
    overhang: bool,
}

struct Variant {
    name: &'static str,
    what: &'static str,
    look: Look,
    robot: fn(&mut Robot),
    cfg: fn(&mut MapperConfig),
}

fn nop_r(_: &mut Robot) {}
fn nop_c(_: &mut MapperConfig) {}
fn head_level(r: &mut Robot) {
    r.head_pitch = 0.0;
}
fn head_half(r: &mut Robot) {
    r.head_pitch = 7f64.to_radians();
}
fn range3(c: &mut MapperConfig) {
    c.project.max_range_m = 3.0;
}
fn wide_sweep(r: &mut Robot) {
    r.sweep_yaw = 1.4;
    r.sweep_period_s = 8.0;
}
/// Odometry as a slow walk measured it: 4 % short and little else.
fn slow_odometry(r: &mut Robot) {
    r.drift.scale = -0.04;
    r.drift.slip_per_m = 0.0;
    r.odo_noise.hop_scale_sd = 0.015;
    r.odo_noise.hop_slip_sd = 0.01;
}
fn perfect_odometry(r: &mut Robot) {
    r.odo_noise = OdoNoise::default();
    r.drift = Drift::NONE;
}

fn motion(c: &mut MapperConfig) {
    c.motion.enabled = true;
}
fn motion_range3(c: &mut MapperConfig) {
    c.motion.enabled = true;
    c.project.max_range_m = 3.0;
}
fn level_range3(r: &mut Robot) {
    r.head_pitch = 0.0;
}

/// The two numbers a calibration would find for the simulated robot's mean skid.
fn cal(c: &mut MapperConfig) {
    c.odom_cal.forward_scale = 1.0 / 0.93;
    c.odom_cal.crab_per_m = -0.09 / 0.93;
}
fn gate(c: &mut MapperConfig) {
    c.track_correction_per_m = 0.15;
}
fn moving_cal(c: &mut MapperConfig) {
    motion_range3(c);
    cal(c);
}
fn moving_gate(c: &mut MapperConfig) {
    motion_range3(c);
    gate(c);
}
fn moving_cal_gate(c: &mut MapperConfig) {
    motion_range3(c);
    cal(c);
    gate(c);
}
fn cal_gate(c: &mut MapperConfig) {
    cal(c);
    gate(c);
}

fn variants() -> Vec<Variant> {
    let v = |name, what, look, robot, cfg| Variant {
        name,
        what,
        look,
        robot,
        cfg,
    };
    vec![
        v(
            "today",
            "head 14° down, idle glances",
            Look::Glance,
            nop_r,
            nop_c,
        ),
        v("level", "head level", Look::Glance, head_level, nop_c),
        v("half", "head 7° down", Look::Glance, head_half, nop_c),
        v(
            "range3",
            "mapper keeps returns to 3 m",
            Look::Glance,
            nop_r,
            range3,
        ),
        v(
            "sweep",
            "sweep ±0.9 rad at each stop",
            Look::Sweep,
            nop_r,
            nop_c,
        ),
        v(
            "sweep-wide",
            "sweep ±1.4 rad",
            Look::Sweep,
            wide_sweep,
            nop_c,
        ),
        v(
            "sweep-level",
            "sweep ±0.9, head level",
            Look::Sweep,
            head_level,
            nop_c,
        ),
        v(
            "level-range3",
            "head level, returns to 3 m",
            Look::Glance,
            level_range3,
            range3,
        ),
        v(
            "moving",
            "frames while moving near a stop",
            Look::Glance,
            nop_r,
            motion,
        ),
        v(
            "moving-r3",
            "moving frames, returns to 3 m",
            Look::Glance,
            nop_r,
            motion_range3,
        ),
        v(
            "moving-level",
            "moving frames, head level",
            Look::Glance,
            head_level,
            motion,
        ),
        v(
            "spin",
            "full turn on the spot at each stop, stops only",
            Look::Spin,
            nop_r,
            nop_c,
        ),
        v(
            "spin-moving",
            "full turn at each stop, moving frames",
            Look::Spin,
            nop_r,
            motion,
        ),
        v(
            "sweep-moving",
            "sweep ±0.9, moving frames",
            Look::Sweep,
            nop_r,
            motion,
        ),
        v(
            "all",
            "sweep, spin, moving frames, 3 m",
            Look::SweepSpin,
            nop_r,
            motion_range3,
        ),
        v(
            "cal",
            "today, odometry calibrated",
            Look::Glance,
            nop_r,
            cal,
        ),
        v(
            "gate",
            "today, limit grows 15 cm a metre walked",
            Look::Glance,
            nop_r,
            gate,
        ),
        v(
            "cal-gate",
            "today, calibrated, limit grows",
            Look::Glance,
            nop_r,
            cal_gate,
        ),
        v(
            "moving-cal",
            "moving frames, 3 m, calibrated",
            Look::Glance,
            nop_r,
            moving_cal,
        ),
        v(
            "moving-gate",
            "moving frames, 3 m, limit grows",
            Look::Glance,
            nop_r,
            moving_gate,
        ),
        v(
            "moving-both",
            "moving frames, 3 m, calibrated, limit grows",
            Look::Glance,
            nop_r,
            moving_cal_gate,
        ),
        v(
            "sweep-both",
            "sweep, calibrated, limit grows",
            Look::Sweep,
            nop_r,
            cal_gate,
        ),
        v(
            "spin-both",
            "spin, moving frames, 3 m, calibrated, limit grows",
            Look::Spin,
            nop_r,
            moving_cal_gate,
        ),
        v(
            "odo-slow",
            "today, odometry as at a slow walk",
            Look::Glance,
            slow_odometry,
            nop_c,
        ),
        v(
            "odo-perfect",
            "today, perfect odometry",
            Look::Glance,
            perfect_odometry,
            nop_c,
        ),
    ]
}

/// A room that changes as a real one does. Every sixth step a chair is somewhere else, and at
/// some stops a person stands in view, half a metre or so ahead of the robot.
fn clutter(robot: &mut Robot, room: &Room, seed: u64, step_no: usize) {
    let fixed = room.world.prisms.len();
    let mut rng = Rng::new(seed ^ ((step_no as u64 / 6) << 20) ^ 0xc1a7);
    // The chair: four legs, moved about a spot in the open.
    let home = [room.size[0] * 0.55, room.size[1] * 0.45];
    let c = [
        home[0] + rng.range(-0.25, 0.25),
        home[1] + rng.range(-0.25, 0.25),
    ];
    let mut extra = vec![
        leg(c[0] - 0.17, c[1] - 0.17),
        leg(c[0] + 0.17, c[1] - 0.17),
        leg(c[0] - 0.17, c[1] + 0.17),
        leg(c[0] + 0.17, c[1] + 0.17),
    ];
    // The person: two legs ahead of the robot, at about one stop in four, for that stop only.
    let mut rng = Rng::new(seed ^ ((step_no as u64) << 24) ^ 0x9e45);
    if rng.next() < 0.25 {
        let (d, a) = (rng.range(0.45, 0.9), robot.truth.yaw + rng.range(-0.5, 0.5));
        let p = [robot.truth.x + d * a.cos(), robot.truth.y + d * a.sin()];
        for off in [-0.09, 0.09] {
            extra.push(Prism::rect(
                p[0] + off - 0.05,
                p[1] - 0.06,
                p[0] + off + 0.05,
                p[1] + 0.06,
                0.0,
                1.0,
            ));
        }
    }
    robot.world.prisms.truncate(fixed);
    robot.world.prisms.extend(extra);
}

#[derive(Default, Clone)]
struct Stats {
    /// Pose error while tracking, sampled twice a second: metres, degrees.
    err_xy: Vec<f64>,
    err_yaw: Vec<f64>,
    odo_xy: Vec<f64>,
    odo_yaw: Vec<f64>,
    /// Coming back to a place after a minute or more: how far the estimate of the move between
    /// the two visits is from the truth. What a robot going back somewhere depends on, and blind
    /// to a map that is merely drawn a few percent small.
    revisit: Vec<f64>,
    odo_revisit: Vec<f64>,
    samples: usize,
    lost: usize,
    stops: usize,
    accepted: usize,
    gate_only: usize,
    quality: usize,
    rank3: usize,
    occ: Vec<f64>,
    span: Vec<f64>,
    loops: usize,
    /// Accepted matches judged against the truth: the pose ended 5 cm or more further from it,
    /// or 2 cm or more nearer.
    bad_accepts: usize,
    good_accepts: usize,
    /// After a kidnap: seconds until the mapper tracked within 20 cm of the truth, whether it
    /// did by the end, and the share of the time after it spent tracking 40 cm or more off.
    found_s: f64,
    found: bool,
    wrong: f64,
    end_err: f64,
    relocs: usize,
    /// After a kidnap: joins, those more than 30 cm or 15° from the truth as they were made,
    /// joins undone, and the right ones among those.
    joins: usize,
    wrong_joins: usize,
    undone: usize,
    undone_right: usize,
    lost_events: usize,
    precision: f64,
    recall: f64,
    final_xy: f64,
    final_yaw: f64,
    path: f64,
}

fn classify(cfg: &MapperConfig, m: &MatchSummary, s: &mut Stats) {
    let quality_ok = m.n_points >= cfg.min_match_points
        && m.known_frac >= cfg.min_known_frac
        && m.hit_frac >= cfg.min_hit_frac
        && m.conflict_frac <= cfg.max_conflict
        && m.rank > 0;
    if m.accepted {
        s.accepted += 1;
    } else if quality_ok {
        s.gate_only += 1;
    } else {
        s.quality += 1;
    }
    if quality_ok && m.rank == 3 {
        s.rank3 += 1;
    }
}

/// Points along every surface the sensor could draw: prism edges inside the room, in the height
/// band the mapper keeps.
fn truth_points(room: &Room) -> Vec<[f64; 2]> {
    let mut v = Vec::new();
    for p in room
        .world
        .prisms
        .iter()
        .filter(|p| p.z0 < 0.30 && p.z1 > 0.06)
    {
        let n = p.poly.len();
        for i in 0..n {
            let (a, b) = (p.poly[i], p.poly[(i + 1) % n]);
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            let k = (len / 0.02).ceil().max(1.0) as usize;
            for j in 0..=k {
                let u = j as f64 / k as f64;
                let q = [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])];
                if q[0] >= -1e-9
                    && q[1] >= -1e-9
                    && q[0] <= room.size[0] + 1e-9
                    && q[1] <= room.size[1] + 1e-9
                {
                    v.push(q);
                }
            }
        }
    }
    v
}

const NEAR: f64 = 0.06;

fn hash(points: &[[f64; 2]]) -> HashSet<(i64, i64)> {
    points
        .iter()
        .map(|p| ((p[0] / NEAR).floor() as i64, (p[1] / NEAR).floor() as i64))
        .collect()
}

fn near(set: &HashSet<(i64, i64)>, p: [f64; 2]) -> bool {
    let (cx, cy) = ((p[0] / NEAR).floor() as i64, (p[1] / NEAR).floor() as i64);
    (-1..=1).any(|dx| (-1..=1).any(|dy| set.contains(&(cx + dx, cy + dy))))
}

fn run_one(room: &Room, seed: u64, hops: usize, v: &Variant, opts: &Opts, detail: bool) -> Stats {
    let mut cfg = MapperConfig::default();
    (v.cfg)(&mut cfg);
    for (k, val) in &opts.sets {
        let mut root = serde_json::to_value(&cfg).expect("config is JSON");
        let mut at = &mut root;
        for part in k.split('.') {
            at = at.get_mut(part).unwrap_or_else(|| panic!("no setting {k}"));
        }
        *at = serde_json::from_str(val).unwrap_or(serde_json::Value::String(val.clone()));
        cfg = serde_json::from_value(root).expect("a valid setting");
    }
    let mut robot = dukki(room, seed);
    match opts.odo.as_str() {
        "right" => {
            robot.drift.scale = 0.0;
            robot.drift.slip_per_m = 0.0;
        }
        "left8" => {
            robot.drift.scale = -0.08;
            robot.drift.slip_per_m = 0.0;
        }
        _ => {}
    }
    (v.robot)(&mut robot);
    let mut steps = route(room, seed, hops, v.look);
    let kidnap_at = steps.len();
    let mut reboot_to: Option<Pose2> = None;
    if let Some(kind) = &opts.kidnap {
        // Where the drive ended, and somewhere else in the room to be put down.
        let end = steps
            .iter()
            .rev()
            .find_map(|s| match s {
                Step::Walk { to } => Some(*to),
                _ => None,
            })
            .unwrap_or([room.start.x, room.start.y]);
        let mut rng = Rng::new(seed ^ 0xca44);
        let mut to = end;
        for _ in 0..2000 {
            let p = [
                rng.range(0.3, room.size[0] - 0.3),
                rng.range(0.3, room.size[1] - 0.3),
            ];
            if clear(room, p, 0.30) && (p[0] - end[0]).hypot(p[1] - end[1]) > 1.2 {
                to = p;
                break;
            }
        }
        let pose = Pose2::new(to[0], to[1], rng.range(-3.1, 3.1));
        let (step, from) = match kind.as_str() {
            "carry" => (Step::Carry { to: pose }, to),
            "sitcarry" => (
                Step::Sit {
                    secs: 4.0,
                    to: Some(pose),
                },
                to,
            ),
            "sit" => (
                Step::Sit {
                    secs: 4.0,
                    to: None,
                },
                end,
            ),
            "stumble" => (
                Step::Stumble {
                    by: Pose2::new(
                        rng.range(0.15, 0.3),
                        rng.range(-0.15, 0.15),
                        rng.range(-0.3, 0.3),
                    ),
                },
                end,
            ),
            // Switched off, carried, switched on: nothing is known but the map. The swap of
            // robot and mapper is made in the loop below, at this step.
            "reboot" | "reboot-stand" => {
                reboot_to = Some(pose);
                (
                    Step::Stop {
                        // Left standing half a minute first, or walked off at once.
                        secs: if kind == "reboot-stand" { 32.0 } else { 0.5 },
                        sweep: matches!(v.look, Look::Sweep | Look::SweepSpin),
                    },
                    to,
                )
            }
            other => panic!("unknown kidnap {other}"),
        };
        steps.push(step);
        // Short hops afterwards: looking for itself, as the duck on its own does.
        steps.extend(route_from(room, seed + 1000, 12, v.look, from));
    }
    let mut after: Vec<(f64, Option<f64>)> = Vec::new();
    let mut kidnap_tick = 0usize;
    let mut mapper = Mapper::new(cfg.clone());
    let mut s = Stats::default();
    let mut tick = 0usize;
    let mut last_truth = robot.truth;
    let mut track: Vec<(usize, Pose2, Pose2, Option<Pose2>)> = Vec::new();
    // The sink cannot borrow the robot while it runs, so the truth is read from the samples it
    // logs: run the script a step at a time.
    // Whether the join now standing was made in the wrong place.
    let mut standing_wrong = false;
    for (step_no, step) in steps.iter().enumerate() {
        if opts.clutter {
            clutter(&mut robot, room, seed, step_no);
        }
        if let (true, Some(to)) = (step_no == kidnap_at, reboot_to) {
            // The map as saved; a robot somewhere else, in a fresh odometry frame.
            mapper = Mapper::resume(cfg.clone(), mapper.session());
            robot.truth = to;
            robot.odom = Pose2::IDENTITY;
            last_truth = to;
        }
        let mut outs = Vec::new();
        robot.run(std::slice::from_ref(step), &mut |o| outs.push(o));
        if step_no == kidnap_at {
            kidnap_tick = tick + outs.iter().filter(|o| matches!(o, Out::State(_))).count();
        }
        let n_states = outs.iter().filter(|o| matches!(o, Out::State(_))).count();
        let log = &robot.truth_log[robot.truth_log.len() - n_states..];
        let mut k = 0;
        for o in outs {
            let before = mapper.pose();
            match o {
                Out::Depth(f) => mapper.on_depth(f),
                Out::State(st) => {
                    let (_, truth) = log[k];
                    k += 1;
                    let odo = st.odom_pose();
                    mapper.on_state(st);
                    s.path += truth.dist(last_truth);
                    last_truth = truth;
                    tick += 1;
                    if tick.is_multiple_of(25) && opts.kidnap.is_some() && step_no > kidnap_at {
                        after.push((
                            (tick - kidnap_tick) as f64 * 0.02,
                            mapper.pose().map(|p| p.dist(truth)),
                        ));
                    }
                    if tick.is_multiple_of(25) && step_no < kidnap_at {
                        s.samples += 1;
                        s.odo_xy.push(odo.dist(truth));
                        s.odo_yaw.push(wrap(odo.yaw - truth.yaw).abs().to_degrees());
                        track.push((tick, truth, odo, mapper.pose()));
                        match mapper.pose() {
                            Some(p) => {
                                s.err_xy.push(p.dist(truth));
                                s.err_yaw.push(wrap(p.yaw - truth.yaw).abs().to_degrees());
                            }
                            None => s.lost += 1,
                        }
                    }
                }
            }
            for e in mapper.take_events() {
                match &e {
                    Event::Keyframe {
                        id, matched, occ, ..
                    } => {
                        s.stops += 1;
                        s.occ.push(*occ as f64);
                        if let Some(kf) = mapper.keyframes().get(*id as usize) {
                            s.span.push(kf.span_rad.to_degrees());
                        }
                        if let Some(m) = matched {
                            classify(&cfg, m, &mut s);
                            if let (true, Some(b), Some(a)) = (m.accepted, before, mapper.pose()) {
                                let (eb, ea) = (b.dist(last_truth), a.dist(last_truth));
                                if ea > eb + 0.05 {
                                    s.bad_accepts += 1;
                                } else if ea < eb - 0.02 {
                                    s.good_accepts += 1;
                                }
                            }
                        }
                        if detail {
                            let p = mapper.graph().nodes[*id as usize];
                            let t = robot.truth;
                            eprintln!(
                                "kf {id:3} occ {occ:4} err {:.3} m {:4.1}°  {}",
                                p.dist(t),
                                wrap(p.yaw - t.yaw).abs().to_degrees(),
                                matched.as_ref().map_or("-".into(), |m| format!(
                                    "{} r{} corr {:+.3} {:+.3} {:+.1}° hit {:.2} known {:.2} n {}",
                                    if m.accepted { "OK" } else { "no" },
                                    m.rank,
                                    m.correction.x,
                                    m.correction.y,
                                    m.correction.yaw.to_degrees(),
                                    m.hit_frac,
                                    m.known_frac,
                                    m.n_points
                                ))
                            );
                        }
                    }
                    Event::Covered { matched, .. } => {
                        s.stops += 1;
                        if let Some(m) = matched {
                            classify(&cfg, m, &mut s);
                        }
                    }
                    Event::LoopClosed { .. } => s.loops += 1,
                    Event::Relocalized { .. } => {
                        s.relocs += 1;
                        if opts.kidnap.is_some() && step_no >= kidnap_at {
                            s.joins += 1;
                            standing_wrong = mapper.pose().is_some_and(|p| {
                                p.dist(last_truth) > 0.30
                                    || wrap(p.yaw - last_truth.yaw).abs() > 15f64.to_radians()
                            });
                            s.wrong_joins += usize::from(standing_wrong);
                            if standing_wrong && std::env::var_os("WRONG_JOINS").is_some() {
                                let p = mapper.pose().expect("just joined");
                                eprintln!(
                                    "wrong join: {} seed {seed}: {:.2} m, {:.0}° from the truth",
                                    room.name,
                                    p.dist(last_truth),
                                    wrap(p.yaw - last_truth.yaw).abs().to_degrees()
                                );
                            }
                        }
                    }
                    Event::RelocalizationUndone { .. } => {
                        s.undone += 1;
                        s.undone_right += usize::from(!standing_wrong);
                    }
                    Event::Lost { .. } => s.lost_events += 1,
                    _ => {}
                }
                if detail && !matches!(e, Event::Keyframe { .. }) {
                    eprintln!("{e:?}");
                }
            }
        }
    }
    s.found_s = after
        .iter()
        .find(|(_, e)| e.is_some_and(|e| e < 0.20))
        .map_or(f64::NAN, |(t, _)| *t);
    s.found = after
        .last()
        .is_some_and(|(_, e)| e.is_some_and(|e| e < 0.20));
    s.wrong = after
        .iter()
        .filter(|(_, e)| e.is_some_and(|e| e > 0.40))
        .count() as f64
        / after.len().max(1) as f64;
    s.end_err = after.last().and_then(|(_, e)| *e).unwrap_or(f64::NAN);
    let truth = robot.truth;
    if let Some(p) = mapper.pose() {
        s.final_xy = p.dist(truth);
        s.final_yaw = wrap(p.yaw - truth.yaw).abs().to_degrees();
    } else {
        s.final_xy = f64::NAN;
        s.final_yaw = f64::NAN;
    }
    for (i, a) in track.iter().enumerate() {
        for b in &track[i + 1..] {
            if b.0 - a.0 < 3000 || a.1.dist(b.1) > 0.25 {
                continue;
            }
            let moved = [b.1.x - a.1.x, b.1.y - a.1.y];
            s.odo_revisit
                .push((b.2.x - a.2.x - moved[0]).hypot(b.2.y - a.2.y - moved[1]));
            if let (Some(pa), Some(pb)) = (a.3, b.3) {
                s.revisit
                    .push((pb.x - pa.x - moved[0]).hypot(pb.y - pa.y - moved[1]));
            }
        }
    }
    // The map against the room, at the scale that fits it best: odometry reading a few percent
    // short draws the whole room a few percent small, which is not what is being judged here.
    let tp = truth_points(room);
    let th = hash(&tp);
    let raw: Vec<[f64; 2]> = mapper
        .map_keyframes()
        .flat_map(|(pose, kf)| {
            kf.occ_points()
                .map(move |p| pose.apply(p))
                .collect::<Vec<_>>()
        })
        .collect();
    s.precision = f64::NAN;
    s.recall = f64::NAN;
    for k in -8..=4 {
        let scale = 1.0 + f64::from(k) * 0.01;
        let drawn: Vec<[f64; 2]> = raw
            .iter()
            .map(|p| {
                [
                    room.start.x + (p[0] - room.start.x) / scale,
                    room.start.y + (p[1] - room.start.y) / scale,
                ]
            })
            .collect();
        if drawn.is_empty() {
            break;
        }
        let precision = drawn.iter().filter(|p| near(&th, **p)).count() as f64 / drawn.len() as f64;
        if s.precision.is_nan() || precision > s.precision {
            let dh = hash(&drawn);
            s.precision = precision;
            s.recall = tp.iter().filter(|p| near(&dh, **p)).count() as f64 / tp.len() as f64;
        }
    }
    s
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = v.filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn main() {
    let mut seeds = 12u64;
    let mut hops = 30usize;
    let mut only: Option<Vec<String>> = None;
    let mut detail: Option<String> = None;
    let mut opts = Opts::default();
    let mut label = String::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seeds" => seeds = args.next().unwrap().parse().unwrap(),
            "--hops" => hops = args.next().unwrap().parse().unwrap(),
            "--only" => only = Some(args.next().unwrap().split(',').map(str::to_owned).collect()),
            "--detail" => detail = args.next(),
            "--set" => {
                let kv = args.next().unwrap();
                let (k, v) = kv.split_once('=').expect("--set key=value");
                opts.sets.push((k.to_owned(), v.to_owned()));
                label.push_str(&format!(" {kv}"));
            }
            "--odo" => {
                opts.odo = args.next().unwrap();
                label.push_str(&format!(" odo={}", opts.odo));
            }
            "--kidnap" => opts.kidnap = args.next(),
            "--clutter" => {
                opts.clutter = true;
                label.push_str(" clutter");
            }
            "--overhang" => {
                opts.overhang = true;
                label.push_str(" overhang");
            }
            "--quiet-header" => label.push_str(""),
            other => panic!("unknown argument {other}"),
        }
    }
    let rooms = if opts.overhang {
        with_overhangs(rooms())
    } else {
        rooms()
    };
    if let Some(name) = detail {
        let v = variants()
            .into_iter()
            .find(|v| v.name == name)
            .expect("variant");
        run_one(&rooms[0], 1, hops, &v, &opts, true);
        return;
    }
    if let Some(kind) = &opts.kidnap {
        println!(
            "{kind}: found% is tracking within 20 cm of the truth at the end; wrong% is the time after spent tracking 40 cm or more off"
        );
        println!(
            "{:<13} {:>6} {:>8} {:>7} {:>8} {:>6} {:>6} {:>7} {:>7}  settings",
            "variant",
            "found%",
            "after s",
            "wrong%",
            "end cm",
            "joins",
            "wrong",
            "undone",
            "(right)"
        );
        for v in variants() {
            if only
                .as_ref()
                .is_some_and(|o| !o.iter().any(|n| n == v.name))
            {
                continue;
            }
            let mut runs = Vec::new();
            for room in &rooms {
                for seed in 1..=seeds {
                    runs.push(run_one(room, seed, hops, &v, &opts, false));
                }
            }
            let mut found_s: Vec<f64> = runs
                .iter()
                .map(|r| r.found_s)
                .filter(|x| x.is_finite())
                .collect();
            println!(
                "{:<13} {:6.0} {:8.0} {:7.1} {:8.1} {:6} {:6} {:7} {:7} {}",
                v.name,
                100.0 * runs.iter().filter(|r| r.found).count() as f64 / runs.len() as f64,
                pct(&mut found_s, 0.5),
                100.0 * mean(runs.iter().map(|r| r.wrong)),
                100.0 * mean(runs.iter().filter(|r| r.found).map(|r| r.end_err)),
                runs.iter().map(|r| r.joins).sum::<usize>(),
                runs.iter().map(|r| r.wrong_joins).sum::<usize>(),
                runs.iter().map(|r| r.undone).sum::<usize>(),
                runs.iter().map(|r| r.undone_right).sum::<usize>(),
                label
            );
        }
        return;
    }
    if !label.is_empty() {
        println!("#{label}");
    }
    println!(
        "{:<13} {:>5} {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} | {:>4} {:>5} {:>5} {:>4} | {:>4} {:>4} | {:>5} {:>5} | {:>4} {:>4}  (o.r = odometry alone, revisit)",
        "variant",
        "rev50",
        "rev90",
        "xy50",
        "xy90",
        "yaw90",
        "o.r50",
        "o.r90",
        "acc%",
        "gate%",
        "qual%",
        "r3%",
        "occ",
        "span",
        "prec",
        "rec",
        "lost",
        "loop",
    );
    for v in variants() {
        if only
            .as_ref()
            .is_some_and(|o| !o.iter().any(|n| n == v.name))
        {
            continue;
        }
        let mut runs = Vec::new();
        for room in &rooms {
            for seed in 1..=seeds {
                runs.push(run_one(room, seed, hops, &v, &opts, false));
            }
        }
        let mut all = Stats::default();
        for r in &runs {
            all.err_xy.extend(&r.err_xy);
            all.err_yaw.extend(&r.err_yaw);
            all.odo_xy.extend(&r.odo_xy);
            all.odo_yaw.extend(&r.odo_yaw);
            all.revisit.extend(&r.revisit);
            all.odo_revisit.extend(&r.odo_revisit);
            all.occ.extend(&r.occ);
            all.span.extend(&r.span);
            all.samples += r.samples;
            all.lost += r.lost;
            all.stops += r.stops;
            all.accepted += r.accepted;
            all.gate_only += r.gate_only;
            all.quality += r.quality;
            all.rank3 += r.rank3;
            all.loops += r.loops;
            all.bad_accepts += r.bad_accepts;
            all.good_accepts += r.good_accepts;
        }
        let matched = (all.accepted + all.gate_only + all.quality).max(1) as f64;
        println!(
            "{:<13} {:5.3} {:5.3} {:5.3} {:5.3} {:5.1} | {:5.3} {:5.3} | {:4.0} {:5.0} {:5.0} {:4.0} | {:4.0} {:4.0} | {:5.2} {:5.2} | {:4.1} {:4.1}  bad {:4.1}% good {:4.1}%  {}",
            v.name,
            pct(&mut all.revisit, 0.5),
            pct(&mut all.revisit, 0.9),
            pct(&mut all.err_xy, 0.5),
            pct(&mut all.err_xy, 0.9),
            pct(&mut all.err_yaw, 0.9),
            pct(&mut all.odo_revisit, 0.5),
            pct(&mut all.odo_revisit, 0.9),
            100.0 * all.accepted as f64 / matched,
            100.0 * all.gate_only as f64 / matched,
            100.0 * all.quality as f64 / matched,
            100.0 * all.rank3 as f64 / matched,
            pct(&mut all.occ, 0.5),
            pct(&mut all.span, 0.5),
            mean(runs.iter().map(|r| r.precision)),
            mean(runs.iter().map(|r| r.recall)),
            100.0 * all.lost as f64 / all.samples.max(1) as f64,
            all.loops as f64 / runs.len() as f64,
            100.0 * all.bad_accepts as f64 / all.accepted.max(1) as f64,
            100.0 * all.good_accepts as f64 / all.accepted.max(1) as f64,
            v.what,
        );
    }
    let r = run_one(&rooms[0], 1, hops, &variants()[0], &Opts::default(), false);
    eprintln!(
        "one 'today' run in the lounge: {:.1} m walked, {} stops",
        r.path, r.stops
    );
}
