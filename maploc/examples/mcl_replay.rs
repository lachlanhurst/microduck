//! Run the particle filter ([`maploc::mcl`]) over a recorded session, against the map the mapper
//! builds from that same session, and say how well it knows where the robot is as it arrives at
//! each stop.
//!
//! ```text
//! cargo run -p maploc --release --example mcl_replay -- <session-dir> [--map others|causal|final]
//!     [--set key=value]... [--mcl key=value]... [--anchor] [--tall] [--seed N] [--rows] [--track track.csv]
//! ```
//!
//! Two passes. The first is `replay`: the mapper, with `--set` settings, builds its map from the
//! recording. The second walks the filter through the same recording from the first stop's
//! place. It is fed odometry as the robot reports it and every depth frame, walking or standing.
//!
//! `--map others` (the default) gives the filter the whole final map but for the stop it is
//! walking to: a robot in a house it has mapped, arriving somewhere it has not itself stood.
//! `--map causal` lets it see only the stops that were finished before the moment it is at, each
//! at its place in the final map: what a robot mapping as it goes would have, give or take the
//! later straightening of the map, and with nothing telling the filter where the mapper put each
//! new stop. `--map final` gives it everything, the stop it is walking to included.
//!
//! `--anchor` tells the filter where each believed stop was placed, as that stop ends: the guesses
//! are drawn again about its final place (3 cm, 2°), keeping their scales. That is the mapper and
//! the filter working together, and it makes the comparison below like for like: both start each
//! walk from the same place. Without it the filter runs the whole recording on its own.
//!
//! There is no ground truth in a recording. The measure is each stop the mapper believed, at
//! its place in the final map, against where the filter had the robot when that stop began; and
//! beside it, the same for what the mapper itself has at that moment, which is the stop before
//! carried forward by odometry. `--set odom_cal.forward_scale=` is the mapper's odometry
//! scale; the filter starts from the same figure unless `--mcl forward_scale=` says otherwise,
//! and finds its own from there.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

use duck_ipc_proto::{RobotState, TofFrame};
use maploc::field::Field;
use maploc::input::{DepthFrame, History, StateSample};
use maploc::keyframe::Keyframe;
use maploc::mapper::{Event, Mapper, MapperConfig};
use maploc::mcl::{Mcl, MclConfig, Weighed};
use maploc::project::Projector;
use maploc::se2::{Pose2, wrap};
use serde::Deserialize;

#[derive(Deserialize)]
struct Line<T> {
    params: T,
}

#[derive(Clone, Copy, PartialEq)]
enum Known {
    Others,
    Causal,
    Final,
}

#[derive(Clone)]
enum Ev {
    State(Box<StateSample>),
    Depth(DepthFrame),
}

/// `key.path=value` into any serde settings struct, the value read as JSON.
fn set<T: serde::Serialize + serde::de::DeserializeOwned>(
    cfg: &T,
    kv: &str,
) -> Result<T, Box<dyn std::error::Error>> {
    let (k, v) = kv.split_once('=').ok_or("needs key=value")?;
    let mut root = serde_json::to_value(cfg)?;
    let mut at = &mut root;
    for part in k.split('.') {
        at = at.get_mut(part).ok_or_else(|| format!("no setting {k}"))?;
    }
    *at = serde_json::from_str(v).unwrap_or(serde_json::Value::String(v.to_owned()));
    Ok(serde_json::from_value(root)?)
}

fn median(v: &mut [f64]) -> f64 {
    quantile(v, 0.5)
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

struct Stop {
    id: u32,
    t_start_ns: u64,
    truth: Pose2,
    believed: bool,
    /// The stop before, at its final place, carried here by the mapper's odometry; and how far
    /// that was.
    carried: Option<(Pose2, f64)>,
    filter: Option<(Pose2, f64, f64, f64)>,
    /// Odometry as the robot reported it when the stop began.
    raw_start: Option<Pose2>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or(
        "usage: mcl_replay <session-dir> [--map causal|final] [--set key=value] [--mcl key=value] [--seed N] [--rows] [--track FILE]",
    )?);
    let mut cfg = MapperConfig::default();
    let mut mcl_cfg = MclConfig::default();
    let mut scale_given = false;
    let (mut known, mut rows, mut seed) = (Known::Others, false, 1u64);
    let mut track_to: Option<PathBuf> = None;
    let mut anchor = false;
    let mut tall_only = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--set" => cfg = set(&cfg, &args.next().ok_or("--set needs key=value")?)?,
            "--mcl" => {
                let kv = args.next().ok_or("--mcl needs key=value")?;
                scale_given |= kv.starts_with("forward_scale=");
                mcl_cfg = set(&mcl_cfg, &kv)?;
            }
            "--map" => {
                known = match args.next().as_deref() {
                    Some("others") => Known::Others,
                    Some("causal") => Known::Causal,
                    Some("final") => Known::Final,
                    _ => return Err("--map needs others, causal or final".into()),
                }
            }
            "--seed" => seed = args.next().ok_or("--seed needs a number")?.parse()?,
            "--rows" => rows = true,
            "--anchor" => anchor = true,
            // Only the returns that stand `project.tall_m` or more over the floor: a floor
            // misread under a tilted head is never one of those.
            "--tall" => tall_only = true,
            "--track" => track_to = Some(args.next().ok_or("--track needs a path")?.into()),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if !scale_given {
        mcl_cfg.forward_scale = cfg.odom_cal.forward_scale;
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

    // First pass: the mapper's map, and which stops it believed.
    let mut m = Mapper::new(cfg.clone());
    let mut believed = std::collections::HashMap::new();
    for (_, e) in events.iter().cloned() {
        match e {
            Ev::State(s) => m.on_state(*s),
            Ev::Depth(f) => m.on_depth(f),
        }
        for ev in m.take_events() {
            if let Event::Keyframe { id, matched, .. } = ev {
                believed.insert(id, matched.is_some_and(|ms| ms.accepted));
            }
        }
    }
    let map: Vec<(Pose2, Keyframe)> = m.map_keyframes().map(|(p, k)| (p, k.clone())).collect();
    let Some((first_pose, first)) = map.first().cloned() else {
        return Err("the mapper kept no stop".into());
    };
    let mut stops: Vec<Stop> = Vec::new();
    for (n, (pose, kf)) in map.iter().enumerate() {
        let carried = (n > 0).then(|| {
            let (prev_pose, prev) = &map[n - 1];
            let hop = prev.odom.between(kf.odom);
            (prev_pose.compose(hop), hop.x.hypot(hop.y))
        });
        stops.push(Stop {
            id: kf.id,
            t_start_ns: kf.t_start_ns,
            truth: *pose,
            believed: believed.get(&kf.id).copied().unwrap_or(false),
            carried,
            filter: None,
            raw_start: None,
        });
    }

    // Second pass: the filter.
    let projector = Projector::new(cfg.project.clone());
    let lat = (cfg.tof_latency_ms * 1e6) as u64;
    // The map the filter may see at `now_ns`, and a number that changes when that map does.
    let field_of = |now_ns: u64| -> (Option<Field>, usize) {
        // The stop being walked to, or stood at: the first that has not ended.
        let ahead = map.iter().position(|(_, k)| k.t_end_ns > now_ns);
        let set: Vec<(Pose2, &Keyframe)> = map
            .iter()
            .enumerate()
            .filter(|(n, (_, k))| match known {
                Known::Final => true,
                Known::Causal => k.t_end_ns <= now_ns,
                Known::Others => Some(*n) != ahead,
            })
            .map(|(_, (p, k))| (*p, k))
            .collect();
        (
            Field::build(&cfg.field, &set, 0.5),
            ahead.unwrap_or(map.len()),
        )
    };
    let mut history = History::default();
    let mut mcl: Option<Mcl> = None;
    let (mut field, mut field_n) = (None, usize::MAX);
    let mut next_stop = 1usize;
    // Believed stops, by when they end: where the filter is told its place.
    let mut anchors: Vec<(u64, usize)> = stops
        .iter()
        .zip(&map)
        .enumerate()
        .filter(|(_, (s, _))| anchor && s.believed)
        .map(|(n, (_, (_, k)))| (k.t_end_ns, n))
        .collect();
    anchors.reverse();
    let (mut frames, mut used, mut still, mut resampled) = (0u32, 0u32, 0u32, 0u32);
    let mut down = false;
    let mut spent = std::time::Duration::ZERO;
    let mut track = match &track_to {
        Some(p) => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
            writeln!(f, "t_s,x,y,yaw,spread_m,spread_rad,scale,scale_sd")?;
            Some(f)
        }
        None => None,
    };
    let mut next_track_ns = 0u64;
    let t0 = events.first().map_or(0, |(t, _)| *t);
    for (_, e) in events {
        match e {
            Ev::State(s) => {
                let s = *s;
                history.push(s);
                if mcl.is_none() && s.t_ns >= first.t_start_ns {
                    mcl = Some(Mcl::new(mcl_cfg.clone(), first_pose, 0.03, 0.03, seed));
                }
                let Some(f) = mcl.as_mut() else { continue };
                f.step(s.odom_pose(), s.t_ns);
                let a = s.activity;
                let now_down = a.fallen || a.picked_up;
                if now_down && !down {
                    f.disturb(0.15, 0.3);
                }
                down = now_down;
                while next_stop < stops.len() && s.t_ns >= stops[next_stop].t_start_ns {
                    stops[next_stop].raw_start = Some(s.odom_pose());
                    let e = f.estimate();
                    stops[next_stop].filter = Some((e.pose, e.spread_m, e.spread_rad, e.scale));
                    next_stop += 1;
                }
                while anchors.last().is_some_and(|(t, _)| s.t_ns >= *t) {
                    let (_, n) = anchors.pop().expect("there is one");
                    // The stop's place is the trunk's as the stop began; odometry has moved on
                    // by the end of it, if only by a shuffle.
                    if let Some(at) = stops[n].raw_start {
                        f.anchor(
                            stops[n].truth.compose(at.between(s.odom_pose())),
                            0.03,
                            0.035,
                        );
                    }
                }
                if let Some(w) = track.as_mut()
                    && s.t_ns >= next_track_ns
                {
                    next_track_ns = s.t_ns + 100_000_000;
                    let e = f.estimate();
                    writeln!(
                        w,
                        "{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                        (s.t_ns - t0) as f64 * 1e-9,
                        e.pose.x,
                        e.pose.y,
                        e.pose.yaw,
                        e.spread_m,
                        e.spread_rad,
                        e.scale,
                        e.scale_sd
                    )?;
                }
            }
            Ev::Depth(d) => {
                let Some(f) = mcl.as_mut() else { continue };
                let t = d.t_ns.saturating_sub(lat);
                let (Some(then), Some(now)) = (history.at(t), history.latest().copied()) else {
                    continue;
                };
                let a = then.activity;
                if a.sitting || a.fallen || a.picked_up || a.unpowered {
                    continue;
                }
                let ahead = map
                    .iter()
                    .position(|(_, k)| k.t_end_ns > d.t_ns)
                    .unwrap_or(map.len());
                if ahead != field_n && (known != Known::Final || field.is_none()) {
                    (field, field_n) = field_of(d.t_ns);
                }
                let Some(fld) = field.as_ref() else { continue };
                // The projector places the returns with odometry as of the frame; the filter's
                // guesses are as of the latest state. Odometry over the time between is good.
                let here = now.odom_pose().inverse();
                let projected = projector.project(&d, &then);
                let seen = if tall_only {
                    &projected.tall
                } else {
                    &projected.hits
                };
                let returns: Vec<[f64; 2]> = seen.iter().map(|&h| here.apply(h)).collect();
                frames += 1;
                let started = std::time::Instant::now();
                match f.weigh(fld, &returns) {
                    Weighed::Used { resampled: r, .. } => {
                        used += 1;
                        resampled += u32::from(r);
                    }
                    Weighed::Still => still += 1,
                    Weighed::Nothing => {}
                }
                spent += started.elapsed();
            }
        }
    }

    // The score.
    let limit = |hop: f64| cfg.track_max_correction_m + cfg.track_correction_per_m * hop;
    let (mut ours_m, mut ours_deg, mut theirs_m, mut theirs_deg) = (vec![], vec![], vec![], vec![]);
    let (mut ours_in, mut theirs_in, mut ours_better) = (0, 0, 0);
    let (mut ours_walked, mut theirs_walked) = (vec![], vec![]);
    if rows {
        println!(
            " stop    t_s  believed   hop m | odometry from the stop before: cm, deg | filter: cm, deg (spread cm, deg; scale)"
        );
    }
    for s in &stops {
        let (Some((carried, hop)), Some((pose, sp_m, sp_rad, scale))) = (s.carried, s.filter)
        else {
            continue;
        };
        let (a_m, a_deg) = (
            carried.dist(s.truth),
            wrap(carried.yaw - s.truth.yaw).to_degrees(),
        );
        let (b_m, b_deg) = (
            pose.dist(s.truth),
            wrap(pose.yaw - s.truth.yaw).to_degrees(),
        );
        if rows {
            println!(
                "{:5} {:6.0}  {:8} {:7.2} | {:6.1} {:+6.1} | {:6.1} {:+6.1}  ({:4.1}, {:4.1}; {:.3})",
                s.id,
                (s.t_start_ns - t0) as f64 * 1e-9,
                s.believed,
                hop,
                100.0 * a_m,
                a_deg,
                100.0 * b_m,
                b_deg,
                100.0 * sp_m,
                sp_rad.to_degrees(),
                scale
            );
        }
        if !s.believed {
            continue;
        }
        theirs_m.push(a_m);
        theirs_deg.push(a_deg.abs());
        ours_m.push(b_m);
        ours_deg.push(b_deg.abs());
        let max_deg = cfg.track_max_correction_rad.to_degrees();
        theirs_in += usize::from(a_m <= limit(hop) && a_deg.abs() <= max_deg);
        ours_in += usize::from(b_m <= limit(hop) && b_deg.abs() <= max_deg);
        ours_better += usize::from(b_m < a_m);
        if hop >= 0.3 {
            theirs_walked.push(a_m);
            ours_walked.push(b_m);
        }
    }
    let n = ours_m.len();
    let last_scale = stops.iter().rev().find_map(|s| s.filter.map(|f| f.3));
    println!(
        "{}: {} stops in the map, {n} believed after the first; map {}; filter {} guesses from scale {:.2}{}",
        dir.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
        stops.len(),
        match known {
            Known::Others => "whole but for the stop ahead",
            Known::Causal => "as it grew",
            Known::Final => "whole",
        },
        mcl_cfg.particles,
        mcl_cfg.forward_scale,
        if anchor {
            ", told where each believed stop was placed"
        } else {
            ""
        },
    );
    println!(
        "   arriving at a believed stop, off its final place: odometry from the stop before {:.1} cm median ({:.1} at 90 %), {:.1} deg ({:.1}); filter {:.1} cm ({:.1}), {:.1} deg ({:.1})",
        100.0 * median(&mut theirs_m),
        100.0 * quantile(&mut theirs_m, 0.9),
        median(&mut theirs_deg),
        quantile(&mut theirs_deg, 0.9),
        100.0 * median(&mut ours_m),
        100.0 * quantile(&mut ours_m, 0.9),
        median(&mut ours_deg),
        quantile(&mut ours_deg, 0.9),
    );
    println!(
        "   after a walk of 0.3 m or more ({} stops): odometry {:.1} cm median ({:.1} at 90 %), filter {:.1} cm ({:.1})",
        ours_walked.len(),
        100.0 * median(&mut theirs_walked),
        100.0 * quantile(&mut theirs_walked, 0.9),
        100.0 * median(&mut ours_walked),
        100.0 * quantile(&mut ours_walked, 0.9),
    );
    println!(
        "   inside the mapper's limit on a correction: odometry {theirs_in} of {n}, filter {ours_in} of {n}; filter nearer than odometry at {ours_better} of {n}"
    );
    println!(
        "   depth frames {frames}: used {used}, the same look {still}, nothing to say {}; resampled {resampled} times; scale at the end {}; {:.2} ms a frame used",
        frames - used - still,
        last_scale.map_or("-".to_owned(), |s| format!("{s:.3}")),
        spent.as_secs_f64() * 1e3 / f64::from(used.max(1)),
    );
    Ok(())
}
