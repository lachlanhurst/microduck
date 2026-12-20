//! The obstacle model over a recorded session: what the brain's gate saw, and which returns made it
//! say so.
//!
//! ```text
//! cargo run -p autod --release --example obstacle_replay -- <session dir> [--hits] [--dump FILE] [--trace FILE]
//!     [--zones FILE] [--gate-hits FILE] [--floor-like-mapper] [--react-m M] [--stop-m M] [--drop-m M]
//!     [--floor-offset-m M] [--floor-plane-m H] [--floor-derived-m H --head-imu-mount w,x,y,z]
//! ```
//!
//! The session is the recorder's: `state.jsonl` holds `robot.state` notifications and `tof.jsonl`
//! holds `tof.frame` ones, each `{"arrival_ns", "params"}`; `head_imu.jsonl`, where the recorder
//! made one, holds `head_imu.frame` ones, which `--floor-derived-m` reads. Every depth frame is paired with the
//! state nearest its `t_ns` and folded into [`obstacle::Model`], exactly as `autod` does, and the
//! summary is read at every state sample. Printed: how long the corridor ahead read clear, inside
//! the reaction distance and inside the stop distance; and for the returns that put something in
//! the corridor, where on the sensor they came from (row 0 is the top), how far, how high above
//! the floor, and where the head was pointing. `--hits` lists them one by one; `--dump FILE` writes
//! every return the model could act on, in the odometry frame, for plotting or measuring a room;
//! `--trace FILE` writes the summary the brain was given, ten times a second, with the robot's
//! pose, its head's yaw and the twist asked for; `--gate-hits FILE` writes every return the gate
//! took for an obstacle under the rule in force, which `--hits` and `--dump` (the kinematics' own
//! reading) do not show.
//!
//! It answers one question a log cannot: when the duck keeps turning away from nothing, is the
//! nothing the floor, the robot, or a wall.

#[path = "../src/obstacle.rs"]
#[allow(dead_code)]
mod obstacle;

/// The one thing `obstacle.rs` takes from the brain.
mod brain {
    pub fn wrap_angle(a: f64) -> f64 {
        let two_pi = std::f64::consts::TAU;
        (a + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI
    }
}

use std::io::{BufRead, BufReader};
use std::path::Path;

use duck_ipc_proto::{HeadImuFrame, RobotState, TofFrame};
use kinematics::tof::{COLS, Posture, ROWS, Reprojector, Zone};

#[derive(serde::Deserialize)]
struct Line<T> {
    params: T,
}

fn load<T: serde::de::DeserializeOwned>(path: &Path) -> std::io::Result<Vec<T>> {
    let mut out = Vec::new();
    for line in BufReader::new(std::fs::File::open(path)?).lines() {
        if let Ok(l) = serde_json::from_str::<Line<T>>(&line?) {
            out.push(l.params);
        }
    }
    Ok(out)
}

/// One return that landed in the walking corridor.
struct Hit {
    t_s: f64,
    row: usize,
    col: usize,
    /// In the trunk frame, metres.
    x: f64,
    y: f64,
    height: f64,
    range: f64,
    raw_mm: i16,
    status: u8,
    head: [f64; 4],
    trunk_height: Option<f64>,
    walking: bool,
    /// What the mapper's projection makes of the same return (`maploc::project`).
    mapper: Mapper,
}

/// The mapper reads the same sensor more strictly: only statuses 5 and 9, the distance taken as
/// along the optical axis, the sensor 3° further down than the head's kinematics say, and a floor
/// margin of 3 cm plus 3 cm per metre. Its maps are what vouch for those numbers.
#[derive(Clone, Copy, PartialEq)]
enum Mapper {
    /// A status the mapper does not believe.
    Untrusted,
    Floor,
    Obstacle,
}

/// The mapper's verdict on one return, from the trunk frame: `up` is the measured gravity turned
/// round, `trunk_height` the odometry's.
fn mapper_view(
    sensor: kinematics::Pose,
    beam: [f64; 3],
    raw_mm: i16,
    status: u8,
    up: [f64; 3],
    trunk_height: f64,
) -> Mapper {
    if ![5u8, 9].contains(&status) {
        return Mapper::Untrusted;
    }
    let gravity = [-up[0], -up[1], -up[2]];
    if obstacle::FloorRule::mapper().is_floor(
        &sensor,
        beam,
        f64::from(raw_mm) / 1000.0,
        gravity,
        trunk_height,
    ) {
        Mapper::Floor
    } else {
        Mapper::Obstacle
    }
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .expect("usage: obstacle_replay <session dir> [--hits] [--dump FILE] [--trace FILE]");
    let rest: Vec<String> = args.collect();
    let list = rest.iter().any(|a| a == "--hits");
    // Every return the model could act on (not floor, under the height and range limits), in the
    // odometry frame, with the robot's pose: `t_s,x,y,height,robot_x,robot_y,robot_yaw`.
    let mut dump = rest
        .iter()
        .position(|a| a == "--dump")
        .and_then(|i| rest.get(i + 1))
        .map(|f| std::io::BufWriter::new(std::fs::File::create(f).expect("cannot write the dump")));
    // Every return of a status the model believes, floor or not, in the trunk frame:
    // `t_s,row,col,status,raw_mm,class,x,y,height,walking,head_pitch,wz_asked,sigma_mm,signal_kcps,
    // robot_x,robot_y,robot_yaw`, the height by `--floor-like-mapper`'s rule where it is given,
    // with class `F` the floor, `R` the floor by `--floor-like-mapper`'s rule, `H` a hit.
    let mut zones_out = rest
        .iter()
        .position(|a| a == "--zones")
        .and_then(|i| rest.get(i + 1))
        .map(|f| {
            std::io::BufWriter::new(std::fs::File::create(f).expect("cannot write the zones"))
        });
    let dir = Path::new(&dir);
    let states: Vec<RobotState> = load(&dir.join("state.jsonl"))?;
    let frames: Vec<TofFrame> = load(&dir.join("tof.jsonl"))?;
    println!("{} states, {} depth frames", states.len(), frames.len());
    let Some(first) = states.first() else {
        return Ok(());
    };
    let t0 = first.t_ns;
    let secs = |t_ns: u64| (t_ns.saturating_sub(t0)) as f64 * 1e-9;

    let reprojector = Reprojector::alpha();
    let mut model = obstacle::Model::default();
    // `--floor-like-mapper`: the model as `autod --floor-like-mapper` runs it. `--react-m` and
    // `--stop-m`: the gate's distances as the robot was given them, for the accounting below.
    // `--floor-offset-m M` and `--floor-offset-within-m W`: with it, metres added to the height
    // of a return within W of the sensor (`FloorRule::offset_m`, `offset_within_m`).
    let number = |name: &str, default: f64| {
        rest.iter()
            .position(|a| a == name)
            .and_then(|i| rest.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let floor_offset_m = number("--floor-offset-m", 0.0);
    let floor_offset_within_m = number("--floor-offset-within-m", 0.35);
    let floor_rule = rest
        .iter()
        .any(|a| a == "--floor-like-mapper")
        .then(|| obstacle::FloorRule {
            offset_m: floor_offset_m,
            offset_within_m: floor_offset_within_m,
            ..obstacle::FloorRule::mapper()
        });
    model.floor = floor_rule;
    // `--floor-plane-m H`: judge what is floor by the plane each frame shows
    // (`obstacle::PlaneRule`): a near return H out of it is an obstacle. `--floor-plane-within-m`,
    // `--floor-plane-reach-m` and `--floor-plane-far-per-m` are its other three.
    let floor_plane_m = number("--floor-plane-m", 0.0);
    if floor_plane_m > 0.0 {
        model.plane = Some(obstacle::PlaneRule {
            above_m: floor_plane_m,
            within_m: number("--floor-plane-within-m", obstacle::PLANE_WITHIN_M),
            reach_m: number("--floor-plane-reach-m", obstacle::PLANE_REACH_M),
            far_per_m: number("--floor-plane-far-per-m", obstacle::PLANE_FAR_PER_M),
        });
    }
    // `--floor-derived-m H --head-imu-mount w,x,y,z`: judge what is floor by the kinematics as
    // the head IMU and the floor's own returns correct them (`obstacle::DerivedRule`): a near
    // return H above that floor is an obstacle. `--floor-derived-within-m`,
    // `--floor-derived-far-per-m` and `--floor-derived-frame-m` are its other three. Needs the session's `head_imu.jsonl`.
    let floor_derived_m = number("--floor-derived-m", 0.0);
    let mut imu: Vec<HeadImuFrame> = Vec::new();
    if floor_derived_m > 0.0 {
        let mount: Vec<f64> = rest
            .iter()
            .position(|a| a == "--head-imu-mount")
            .and_then(|i| rest.get(i + 1))
            .map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect())
            .unwrap_or_default();
        let &[w, x, y, z] = mount.as_slice() else {
            panic!("--floor-derived-m needs --head-imu-mount w,x,y,z");
        };
        model.derived = Some(obstacle::DerivedRule {
            above_m: floor_derived_m,
            within_m: number("--floor-derived-within-m", obstacle::PLANE_WITHIN_M),
            far_per_m: number("--floor-derived-far-per-m", obstacle::PLANE_FAR_PER_M),
            mount: kinematics::Quat::new(w, x, y, z).normalized(),
            frame_m: number("--floor-derived-frame-m", obstacle::DERIVED_FRAME_M),
        });
        imu = load(&dir.join("head_imu.jsonl")).unwrap_or_default();
        println!("{} head IMU samples", imu.len());
    }
    let mut next_imu = 0usize;
    // `--gate-hits FILE`: every return the gate took for an obstacle, by whichever rule was in
    // force, before confirmation: `t_s,x,y,height,walking,vx_asked`, x and y in the trunk frame.
    let mut gate_hits = rest
        .iter()
        .position(|a| a == "--gate-hits")
        .and_then(|i| rest.get(i + 1))
        .map(|f| {
            std::io::BufWriter::new(std::fs::File::create(f).expect("cannot write the gate hits"))
        });
    // What the rule measured, at every frame it had a measure: `[tilt, down, height]`.
    let mut measured: Vec<[f64; 3]> = Vec::new();
    let (mut derived_frames, mut restarts) = (0usize, 0usize);
    // `--statuses 5,9`, `--max-sigma-mm S`, `--min-signal-kcps K`: which returns may be an
    // obstacle (`obstacle::Quality`), for trying a rule on a recording before the robot gets it.
    let value = |name: &str| {
        rest.iter()
            .position(|a| a == name)
            .and_then(|i| rest.get(i + 1))
    };
    let statuses: Option<Vec<u8>> =
        value("--statuses").map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect());
    let max_sigma_mm: f64 = value("--max-sigma-mm")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let min_signal_kcps: f64 = value("--min-signal-kcps")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    if statuses.is_some() || max_sigma_mm > 0.0 || min_signal_kcps > 0.0 {
        model.quality = Some(obstacle::Quality {
            statuses: statuses.unwrap_or_else(|| obstacle::TRUSTED.to_vec()),
            max_sigma_mm,
            min_signal_kcps,
        });
    }
    let gap = |name: &str, default: f64| {
        rest.iter()
            .position(|a| a == name)
            .and_then(|i| rest.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (react_m, stop_m) = (
        gap("--react-m", obstacle::REACT_M),
        gap("--stop-m", obstacle::STOP_M),
    );
    // `--frame-lag-ms L`: pair each frame with the robot as it was L ms before the frame's stamp,
    // to measure how late the stamp is (a frame is a measurement over the tens of ms before it).
    let frame_lag_ns = (gap("--frame-lag-ms", 0.0) * 1e6) as u64;
    // `--drop-m D`: stop where the floor is missing (`obstacle::DropRule`), with a return D under
    // the floor not the floor; `--drop-within-m W` and `--drop-pitch-rate R` are its other two.
    let drop_m = gap("--drop-m", 0.0);
    if drop_m > 0.0 {
        model.drops = Some(obstacle::DropRule {
            below_m: drop_m,
            within_m: gap("--drop-within-m", obstacle::DROP_WITHIN_M),
            max_pitch_rate: gap("--drop-pitch-rate", obstacle::DROP_PITCH_RATE),
            pitch_slack_s: gap("--drop-pitch-slack-s", obstacle::DROP_PITCH_SLACK_S),
            far_m: gap("--drop-far-m", obstacle::DROP_FAR_M),
        });
    }
    let (mut drop_stops, mut drop_stops_walking, mut drop_s) = (0usize, 0usize, 0.0f64);
    let mut drop_log: Vec<(f64, [f64; 3], bool, usize)> = Vec::new();
    // How many returns of each of the last frames (half a second of them) came from 0.8 m or more
    // under the floor, by the joints' own geometry: a stairwell does that in a dozen beams and
    // more, a head caught nodding at a wall in none or a few.
    let mut deep_lately: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    // What a cap on the speed would cost: time walking forward with a drop remembered within
    // `--cap-within-m` of the beak, and the ground not covered were the walk held to `--cap-vx`.
    let (cap_within_m, cap_vx) = (gap("--cap-within-m", 0.8), gap("--cap-vx", 0.2));
    let (mut walking_s, mut walked_m, mut capped_s, mut lost_m, mut caps) = (0.0, 0.0, 0.0, 0.0, 0);
    let mut was_capped = false;
    let mut history = obstacle::History::default();
    let mut hits: Vec<Hit> = Vec::new();
    // The summary at every fifth state:
    // `t_s,x,y,yaw,head_yaw,vx_asked,wz_asked,ahead_m,age_s,drop_caution`.
    let mut trace = rest
        .iter()
        .position(|a| a == "--trace")
        .and_then(|i| rest.get(i + 1))
        .map(|f| {
            std::io::BufWriter::new(std::fs::File::create(f).expect("cannot write the trace"))
        });
    let mut n_state = 0usize;
    let (mut clear_s, mut react_s, mut stop_s, mut unseen_s) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut stops_while_walking = 0usize;
    let mut was_stop = false;
    // Zones by what the projection made of them, over the whole session.
    let (mut n_floor, mut n_hit, mut n_empty, mut n_close) = (0usize, 0usize, 0usize, 0usize);
    let mut next_frame = 0usize;
    let mut last_t = t0;

    for state in &states {
        let sample = obstacle::Sample::of(state);
        history.push(sample);
        while next_imu < imu.len() && imu[next_imu].t_ns <= state.t_ns {
            model.head_imu(obstacle::HeadImu::of(&imu[next_imu]));
            next_imu += 1;
        }
        // Frames up to this state, each paired with the sample nearest its own time.
        while next_frame < frames.len() && frames[next_frame].t_ns <= state.t_ns {
            let frame = &frames[next_frame];
            next_frame += 1;
            let Some(at) = history.nearest(frame.t_ns.saturating_sub(frame_lag_ns)) else {
                continue;
            };
            model.observe(frame, &at);
            derived_frames += 1;
            if let Some(out) = gate_hits.as_mut() {
                use std::io::Write;
                let (sin, cos) = at.pose[2].sin_cos();
                for hit in model.last_hits() {
                    let (dx, dy) = (hit[0] - at.pose[0], hit[1] - at.pose[1]);
                    writeln!(
                        out,
                        "{:.2},{:.3},{:.3},{:.3},{},{:.2}",
                        secs(frame.t_ns),
                        cos * dx + sin * dy,
                        -sin * dx + cos * dy,
                        hit[2],
                        u8::from(state.policy == "walk" && state.movement.requested[0] > 0.01),
                        state.movement.requested[0],
                    )?;
                }
            }
            if let Some((tilt, down, height)) = model.derived_floor() {
                // A floor distance that moves a centimetre and a half in one frame began again.
                if measured
                    .last()
                    .is_some_and(|m| (m[2] - height * 1000.0).abs() > 15.0)
                {
                    restarts += 1;
                }
                measured.push([tilt, down, height * 1000.0]);
            }
            let n = frame.distance_mm.len().min(frame.status.len());
            if n != ROWS * COLS {
                continue;
            }
            let mut ranges = [None; ROWS * COLS];
            for (i, slot) in ranges.iter_mut().enumerate() {
                if obstacle::TRUSTED.contains(&frame.status[i]) && frame.distance_mm[i] > 0 {
                    *slot = Some(f64::from(frame.distance_mm[i]) / 1000.0);
                }
            }
            let posture = Posture {
                gravity: at.gravity,
                trunk_height_m: at.trunk_height_m,
            };
            let sensor = reprojector.sensor_in_trunk(at.head);
            let g = at.gravity;
            let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-6);
            let up = [-g[0] / norm, -g[1] / norm, -g[2] / norm];
            let walking = state.policy == "walk" && state.movement.requested[0] > 0.01;
            let zones_now = reprojector.project(&ranges, at.head, &posture);
            let deep = zones_now
                .iter()
                .filter(|zone| match **zone {
                    Zone::Floor { point } | Zone::Hit { point, .. } => {
                        at.trunk_height_m.unwrap_or(0.12)
                            + up[0] * point[0]
                            + up[1] * point[1]
                            + up[2] * point[2]
                            < -0.8
                    }
                    _ => false,
                })
                .count();
            deep_lately.push_back(deep);
            if deep_lately.len() > 8 {
                deep_lately.pop_front();
            }
            for (i, zone) in zones_now.iter().enumerate() {
                if let Some(out) = zones_out.as_mut() {
                    use std::io::Write;
                    let ruled = floor_rule.is_some_and(|rule| {
                        ranges[i].is_some_and(|raw| {
                            rule.is_floor(
                                &sensor,
                                reprojector.beams()[i],
                                raw,
                                at.gravity,
                                at.trunk_height_m.unwrap_or(0.12),
                            )
                        })
                    });
                    let seen = match *zone {
                        Zone::Floor { point } => Some(('F', point, None)),
                        Zone::Hit { point, height, .. } => {
                            Some((if ruled { 'R' } else { 'H' }, point, Some(height)))
                        }
                        _ => None,
                    };
                    if let Some((class, p, height)) = seen {
                        // The height by the rule in force, where there is one.
                        let ruled_height = floor_rule.zip(ranges[i]).map(|(rule, raw)| {
                            rule.reading(
                                &sensor,
                                reprojector.beams()[i],
                                raw,
                                at.gravity,
                                at.trunk_height_m.unwrap_or(0.12),
                            )
                            .0
                        });
                        let height = ruled_height.or(height).unwrap_or_else(|| {
                            at.trunk_height_m.unwrap_or(0.12)
                                + up[0] * p[0]
                                + up[1] * p[1]
                                + up[2] * p[2]
                        });
                        writeln!(
                            out,
                            "{:.2},{},{},{},{},{},{:.3},{:.3},{:.3},{},{:.2},{:.2},{},{},{:.3},{:.3},{:.3}",
                            secs(frame.t_ns),
                            i / COLS,
                            i % COLS,
                            frame.status[i],
                            frame.distance_mm[i],
                            class,
                            p[0],
                            p[1],
                            height,
                            u8::from(walking),
                            at.head[1],
                            state.movement.requested[2],
                            frame.sigma_mm.get(i).copied().unwrap_or(0),
                            frame.signal_kcps.get(i).copied().unwrap_or(0),
                            at.pose[0],
                            at.pose[1],
                            at.pose[2],
                        )?;
                    }
                }
                match *zone {
                    Zone::Empty => n_empty += 1,
                    Zone::TooClose => n_close += 1,
                    Zone::Floor { .. } => n_floor += 1,
                    Zone::Hit { .. }
                        if floor_rule.is_some_and(|rule| {
                            ranges[i].is_some_and(|raw| {
                                rule.is_floor(
                                    &sensor,
                                    reprojector.beams()[i],
                                    raw,
                                    at.gravity,
                                    at.trunk_height_m.unwrap_or(0.12),
                                )
                            })
                        }) =>
                    {
                        n_floor += 1
                    }
                    Zone::Hit {
                        point,
                        range,
                        height,
                    } => {
                        n_hit += 1;
                        if let Some(out) = dump.as_mut()
                            && height <= obstacle::MAX_HEIGHT_M
                            && range <= obstacle::MAX_RANGE_M
                        {
                            use std::io::Write;
                            let (s, c) = at.pose[2].sin_cos();
                            writeln!(
                                out,
                                "{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
                                secs(frame.t_ns),
                                at.pose[0] + c * point[0] - s * point[1],
                                at.pose[1] + s * point[0] + c * point[1],
                                height,
                                at.pose[0],
                                at.pose[1],
                                at.pose[2]
                            )?;
                        }
                        if height <= obstacle::MAX_HEIGHT_M
                            && range <= obstacle::MAX_RANGE_M
                            && point[0] > 0.0
                            && point[1].abs() < obstacle::HALF_WIDTH_M
                            && point[0] - obstacle::BEAK_M < react_m
                        {
                            hits.push(Hit {
                                t_s: secs(frame.t_ns),
                                row: i / COLS,
                                col: i % COLS,
                                x: point[0],
                                y: point[1],
                                height,
                                range,
                                raw_mm: frame.distance_mm[i],
                                status: frame.status[i],
                                head: at.head,
                                trunk_height: at.trunk_height_m,
                                walking,
                                mapper: mapper_view(
                                    sensor,
                                    reprojector.beams()[i],
                                    frame.distance_mm[i],
                                    frame.status[i],
                                    up,
                                    at.trunk_height_m.unwrap_or(0.12),
                                ),
                            });
                        }
                    }
                }
            }
        }
        let dt = (state.t_ns.saturating_sub(last_t)) as f64 * 1e-9;
        last_t = state.t_ns;
        n_state += 1;
        if let Some(out) = trace.as_mut()
            && n_state.is_multiple_of(5)
        {
            use std::io::Write;
            let (ahead, age) = model
                .summary(&sample)
                .map_or((f64::NAN, f64::NAN), |o| (o.ahead_m, o.age_s));
            writeln!(
                out,
                "{:.2},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.2},{:.2},{}",
                secs(state.t_ns),
                sample.pose[0],
                sample.pose[1],
                sample.pose[2],
                sample.head[2],
                state.movement.requested[0],
                state.movement.requested[2],
                ahead,
                age,
                model
                    .drop_caution(&sample, cap_within_m)
                    .map_or("nan".to_string(), |s| format!("{s:.0}"))
            )?;
        }
        let stop = match model.summary(&sample) {
            None => {
                unseen_s += dt;
                false
            }
            Some(o) if o.age_s > obstacle::STALE_S => {
                unseen_s += dt;
                false
            }
            Some(o) if o.ahead_m < stop_m => {
                stop_s += dt;
                true
            }
            Some(o) if o.ahead_m < react_m => {
                react_s += dt;
                false
            }
            Some(_) => {
                clear_s += dt;
                false
            }
        };
        if stop && !was_stop {
            stops_while_walking += 1;
        }
        let asked = state.movement.requested[0];
        if state.policy == "walk" && asked > 0.01 {
            walking_s += dt;
            walked_m += asked * dt;
            let capped = model.drop_caution(&sample, cap_within_m).is_some();
            if capped {
                capped_s += dt;
                lost_m += (asked - cap_vx).max(0.0) * dt;
                caps += usize::from(!was_capped);
            }
            was_capped = capped;
        } else {
            was_capped = false;
        }
        if stop && model.drop_ahead(&sample, stop_m) {
            drop_s += dt;
            if !was_stop {
                let walking = state.policy == "walk" && state.movement.requested[0] > 0.01;
                drop_stops += 1;
                drop_stops_walking += usize::from(walking);
                drop_log.push((
                    secs(state.t_ns),
                    sample.pose,
                    walking,
                    deep_lately.iter().copied().max().unwrap_or(0),
                ));
            }
        }
        was_stop = stop;
    }

    let total = clear_s + react_s + stop_s + unseen_s;
    println!(
        "corridor ahead: clear {clear_s:.0} s, inside {:.2} m {react_s:.0} s, inside {:.2} m {stop_s:.0} s, \
         unseen {unseen_s:.0} s (of {total:.0} s); {stops_while_walking} times it went inside the stop distance",
        react_m, stop_m
    );
    if floor_derived_m > 0.0 && !measured.is_empty() {
        let stat = |k: usize| {
            let mean = measured.iter().map(|m| m[k]).sum::<f64>() / measured.len() as f64;
            let var =
                measured.iter().map(|m| (m[k] - mean).powi(2)).sum::<f64>() / measured.len() as f64;
            (mean, var.sqrt())
        };
        let ((tilt, tilt_sd), (down, down_sd), (height, height_sd)) = (stat(0), stat(1), stat(2));
        println!(
            "the floor as measured, over {} of {derived_frames} frames: the sensor's up {tilt:.1} deg from the joints' (sd {tilt_sd:.1}), \
             pointing {down:+.1} deg further down (sd {down_sd:.1}), standing {height:+.0} mm higher (sd {height_sd:.0}); \
             the floor's distance began again {restarts} times",
            measured.len()
        );
    }
    if drop_m > 0.0 {
        println!(
            "cap: walking forward {walking_s:.0} s and {walked_m:.1} m asked; a drop within {cap_within_m} m for {capped_s:.1} s of it, {caps} times; held to {cap_vx} m/s it asks {lost_m:.2} m less"
        );
        println!(
            "drops: {drop_stops} of those times for missing floor ({drop_stops_walking} while walking forward), {drop_s:.0} s"
        );
        for (t, pose, walking, deep) in &drop_log {
            println!(
                "  drop at {t:.1} s, odometry {:.2} {:.2} {:.2}{}; {deep} returns from 0.8 m or more under the floor in a frame of the half second before",
                pose[0],
                pose[1],
                pose[2],
                if *walking { ", walking" } else { "" }
            );
        }
    }
    let zones = (n_floor + n_hit + n_empty + n_close).max(1) as f64;
    println!(
        "zones: floor {:.0} %, hit {:.0} %, empty {:.0} %, too close {:.0} %",
        100.0 * n_floor as f64 / zones,
        100.0 * n_hit as f64 / zones,
        100.0 * n_empty as f64 / zones,
        100.0 * n_close as f64 / zones
    );

    println!(
        "\n{} returns in the corridor within {:.2} m of the beak ({} while a walk was asked for)",
        hits.len(),
        react_m,
        hits.iter().filter(|h| h.walking).count()
    );
    if hits.is_empty() {
        return Ok(());
    }
    let share = |n: usize| 100.0 * n as f64 / hits.len() as f64;
    println!("by sensor row (0 is the top):");
    for row in 0..ROWS {
        let of: Vec<&Hit> = hits.iter().filter(|h| h.row == row).collect();
        if of.is_empty() {
            continue;
        }
        let mut heights: Vec<f64> = of.iter().map(|h| h.height).collect();
        let mut gaps: Vec<f64> = of.iter().map(|h| h.x - obstacle::BEAK_M).collect();
        heights.sort_by(f64::total_cmp);
        gaps.sort_by(f64::total_cmp);
        println!(
            "  row {row}: {:5.1} %  height median {:+.3} m ({:+.3} to {:+.3}), gap to the beak median {:+.2} m",
            share(of.len()),
            heights[heights.len() / 2],
            heights[0],
            heights[heights.len() - 1],
            gaps[gaps.len() / 2]
        );
    }
    println!("by height above the floor:");
    for (lo, hi) in [
        (f64::NEG_INFINITY, 0.0),
        (0.0, 0.02),
        (0.02, 0.05),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.20, 0.36),
    ] {
        let n = hits
            .iter()
            .filter(|h| h.height >= lo && h.height < hi)
            .count();
        println!("  {lo:+.2} to {hi:+.2} m: {:5.1} %", share(n));
    }
    println!("by gap to the beak:");
    for (lo, hi) in [
        (f64::NEG_INFINITY, 0.0),
        (0.0, 0.05),
        (0.05, 0.15),
        (0.15, 0.30),
        (0.30, 0.45),
    ] {
        let n = hits
            .iter()
            .filter(|h| h.x - obstacle::BEAK_M >= lo && h.x - obstacle::BEAK_M < hi)
            .count();
        println!("  {lo:+.2} to {hi:+.2} m: {:5.1} %", share(n));
    }
    println!("what the mapper's projection makes of the same returns:");
    for (name, which) in [
        ("an obstacle", Mapper::Obstacle),
        ("the floor", Mapper::Floor),
        ("a status it does not believe", Mapper::Untrusted),
    ] {
        let of: Vec<&Hit> = hits.iter().filter(|h| h.mapper == which).collect();
        let near = of
            .iter()
            .filter(|h| h.x - obstacle::BEAK_M < obstacle::STOP_M)
            .count();
        println!(
            "  {name}: {:5.1} %  ({near} of them inside the stop distance)",
            share(of.len())
        );
    }
    println!("by status:");
    let mut statuses: Vec<u8> = hits.iter().map(|h| h.status).collect();
    statuses.sort_unstable();
    statuses.dedup();
    for st in statuses {
        println!(
            "  {st:3}: {:5.1} %",
            share(hits.iter().filter(|h| h.status == st).count())
        );
    }
    if list {
        println!(
            "\n    t_s row col      x      y height  range raw_mm st  neck  pitch    yaw   roll trunk_h walk"
        );
        for h in &hits {
            println!(
                "{:7.2} {:3} {:3} {:+.3} {:+.3} {:+.3} {:6.3} {:6} {:2} {:+.2} {:+.2} {:+.2} {:+.2} {:>7} {}",
                h.t_s,
                h.row,
                h.col,
                h.x,
                h.y,
                h.height,
                h.range,
                h.raw_mm,
                h.status,
                h.head[0],
                h.head[1],
                h.head[2],
                h.head[3],
                h.trunk_height.map_or("-".to_owned(), |v| format!("{v:.3}")),
                u8::from(h.walking)
            );
        }
    }
    Ok(())
}
