//! Are depth frames taken while the robot moves near a stop rigid with the stop's own frames?
//!
//! For every stop of a recorded session (`state.jsonl` + `tof.jsonl`, as `replay` reads), two
//! scans are built in the stop's frame: one from the frames taken while it stood — what the mapper
//! uses — and one from the frames taken while it walked or turned within `--radius` of where it
//! stood, before and after. The second is then matched against the first. If odometry holds over
//! those moments, the match wants no correction; what it wants is the error moving frames would
//! bring into a keyframe ([`maploc::mapper::MotionConfig`]). A stop's standing frames split in two
//! halves and matched the same way give the matcher's own floor.
//!
//! ```text
//! cargo run -p maploc --release --example motion_check -- <session-dir> [--radius 0.2] [--max-range 2.0]
//! ```

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use duck_ipc_proto::{RobotState, TofFrame};
use maploc::field::Field;
use maploc::input::{Coverage, DepthFrame, History, StateSample};
use maploc::keyframe::{Keyframe, KeyframeBuilder};
use maploc::mapper::{Mapper, MapperConfig};
use maploc::matcher::{Window, match_local};
use maploc::project::{Projected, Projector};
use maploc::se2::Pose2;
use serde::Deserialize;

#[derive(Deserialize)]
struct Line<T> {
    params: T,
}

enum Ev {
    State(Box<StateSample>),
    Depth(DepthFrame),
}

struct Placed {
    t_ns: u64,
    p: Projected,
    at: [f64; 2],
    usable: bool,
}

fn scan(cfg: &MapperConfig, odom: Pose2, frames: &[&Placed]) -> Option<Keyframe> {
    let mut b = KeyframeBuilder::new(cfg.keyframe.clone(), odom, 0);
    for f in frames {
        b.add(&f.p);
    }
    b.finish(0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("usage: motion_check <session-dir>")?);
    let mut cfg = MapperConfig::default();
    let mut radius = cfg.motion.radius_m;
    let mut window_s = 15.0;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--radius" => radius = args.next().ok_or("--radius needs metres")?.parse()?,
            "--window" => window_s = args.next().ok_or("--window needs seconds")?.parse()?,
            "--max-range" => {
                cfg.project.max_range_m = args.next().ok_or("--max-range needs metres")?.parse()?
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let mut events: Vec<(u64, Ev)> = Vec::new();
    for line in BufReader::new(std::fs::File::open(dir.join("state.jsonl"))?).lines() {
        let l: Line<RobotState> = serde_json::from_str(&line?)?;
        if let Some(s) = StateSample::from_proto(&l.params) {
            events.push((s.t_ns, Ev::State(Box::new(s))));
        }
    }
    for line in BufReader::new(std::fs::File::open(dir.join("tof.jsonl"))?).lines() {
        let l: Line<TofFrame> = serde_json::from_str(&line?)?;
        if let Some(f) = DepthFrame::from_proto(&l.params) {
            events.push((f.t_ns, Ev::Depth(f)));
        }
    }
    events.sort_by_key(|(t, _)| *t);

    // The stops, as the mapper itself cuts them; and every frame placed by odometry.
    let mut mapper = Mapper::new(cfg.clone());
    let mut stops: Vec<(u64, u64, Pose2)> = Vec::new();
    let projector = Projector::new(cfg.project.clone());
    let mut history = History::default();
    let mut pending: VecDeque<DepthFrame> = VecDeque::new();
    let mut placed: Vec<Placed> = Vec::new();
    let lat = (cfg.tof_latency_ms * 1e6) as u64;
    for (_, e) in events {
        match e {
            Ev::State(s) => {
                mapper.on_state(*s);
                history.push(*s);
            }
            Ev::Depth(f) => {
                mapper.on_depth(f.clone());
                pending.push_back(f);
            }
        }
        for ev in mapper.take_events() {
            if let maploc::mapper::Event::Keyframe { id, .. } = ev {
                let k = &mapper.keyframes()[id as usize];
                stops.push((k.t_start_ns, k.t_end_ns, k.odom));
            }
        }
        while let Some(f) = pending.front() {
            let t = f.t_ns.saturating_sub(lat);
            match history.covers(t) {
                Coverage::Later => break,
                Coverage::Never => {
                    pending.pop_front();
                }
                Coverage::Now => {
                    let f = pending.pop_front().expect("front exists");
                    if let Some(state) = history.at(t) {
                        let a = state.activity;
                        let mut p = projector.project(&f, &state);
                        p.t_ns = t;
                        placed.push(Placed {
                            t_ns: t,
                            p,
                            at: [state.trunk_pos[0], state.trunk_pos[1]],
                            usable: !(a.sitting || a.fallen || a.picked_up || a.unpowered),
                        });
                    }
                }
            }
        }
    }

    let in_a_stop = |t: u64| stops.iter().any(|&(a, b, _)| t >= a && t <= b);
    let win = Window {
        center: Pose2::IDENTITY,
        half_xy: 0.30,
        half_yaw: 10f64.to_radians(),
        step_yaw: 1f64.to_radians(),
    };
    let w = (window_s * 1e9) as u64;
    println!(
        "stop   t s | standing: frames occ span | moving: frames occ span | moving vs standing: dx dy m, yaw °, hit, rank, pts | halves: d m, yaw °"
    );
    let t0 = placed.first().map_or(0, |p| p.t_ns);
    let (mut d_all, mut yaw_all, mut n_gain) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &(a, b, odom)) in stops.iter().enumerate() {
        let standing: Vec<&Placed> = placed
            .iter()
            .filter(|f| f.t_ns >= a && f.t_ns <= b)
            .collect();
        let moving: Vec<&Placed> = placed
            .iter()
            .filter(|f| {
                f.usable
                    && f.t_ns + w >= a
                    && f.t_ns <= b + w
                    && !in_a_stop(f.t_ns)
                    && (f.at[0] - odom.x).hypot(f.at[1] - odom.y) <= radius
            })
            .collect();
        let (Some(ks), km) = (scan(&cfg, odom, &standing), scan(&cfg, odom, &moving)) else {
            continue;
        };
        let field = Field::build(&cfg.field, &[(Pose2::IDENTITY, &ks)], 0.5);
        let m = match (&field, &km) {
            (Some(f), Some(km)) => match_local(f, km, win, &cfg.matcher),
            _ => None,
        };
        let even: Vec<&Placed> = standing.iter().copied().step_by(2).collect();
        let odd: Vec<&Placed> = standing.iter().copied().skip(1).step_by(2).collect();
        let halves = match (scan(&cfg, odom, &even), scan(&cfg, odom, &odd)) {
            (Some(e), Some(o)) => Field::build(&cfg.field, &[(Pose2::IDENTITY, &e)], 0.5)
                .and_then(|f| match_local(&f, &o, win, &cfg.matcher)),
            _ => None,
        };
        let both: Vec<&Placed> = standing.iter().chain(&moving).copied().collect();
        let kb = scan(&cfg, odom, &both);
        print!(
            "{i:4} {:5.0} | {:4} {:4} {:4.0} | {:4} {:4} {:4.0} |",
            (a - t0) as f64 * 1e-9,
            standing.len(),
            ks.occ.len(),
            ks.span_rad.to_degrees(),
            moving.len(),
            km.as_ref().map_or(0, |k| k.occ.len()),
            km.as_ref().map_or(0.0, |k| k.span_rad.to_degrees()),
        );
        match &m {
            Some(m) if m.rank == 3 && m.hit_frac >= 0.5 => {
                print!(
                    " {:+.3} {:+.3} {:+5.1}  {:.2}  r{}  {:3} |",
                    m.pose.x,
                    m.pose.y,
                    m.pose.yaw.to_degrees(),
                    m.hit_frac,
                    m.rank,
                    m.n_points
                );
                d_all.push(m.pose.x.hypot(m.pose.y));
                yaw_all.push(m.pose.yaw.abs().to_degrees());
            }
            Some(m) => print!(
                " (weak: hit {:.2} r{} {} pts)            |",
                m.hit_frac, m.rank, m.n_points
            ),
            None => print!(" (nothing to match)                  |"),
        }
        match &halves {
            Some(h) if h.rank == 3 => println!(
                " {:.3} {:4.1}",
                h.pose.x.hypot(h.pose.y),
                h.pose.yaw.abs().to_degrees()
            ),
            _ => println!(" -"),
        }
        if let Some(kb) = kb {
            n_gain.push((ks.occ.len(), kb.occ.len(), ks.span_rad, kb.span_rad));
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let within = d_all
        .iter()
        .zip(&yaw_all)
        .filter(|(d, y)| **d <= 0.05 && **y <= 3.0)
        .count();
    println!(
        "\n{} stops, {} with a firm moving-vs-standing match: median {:.3} m and {:.1}°, {} within 5 cm and 3°",
        stops.len(),
        d_all.len(),
        med(&mut d_all.clone()),
        med(&mut yaw_all.clone()),
        within
    );
    let mut occ_s: Vec<f64> = n_gain.iter().map(|g| g.0 as f64).collect();
    let mut occ_b: Vec<f64> = n_gain.iter().map(|g| g.1 as f64).collect();
    let mut span_s: Vec<f64> = n_gain.iter().map(|g| g.2.to_degrees()).collect();
    let mut span_b: Vec<f64> = n_gain.iter().map(|g| g.3.to_degrees()).collect();
    println!(
        "obstacle cells a stop, median: standing {:.0}, with moving frames {:.0}; span {:.0}° → {:.0}°",
        med(&mut occ_s),
        med(&mut occ_b),
        med(&mut span_s),
        med(&mut span_b)
    );
    Ok(())
}
