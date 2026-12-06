//! How well a lost robot finds itself in a map, measured on a recording.
//!
//! A recorded session has no ground truth, but a mapper that tracked through all of it knows
//! where the robot was to a few centimetres. So: run the mapper over the whole session (the
//! **reference**) and keep its map. Then split the session's stops in two, alternately. One half
//! stays in the map. The other half is what a lost robot gets to see: once for each of its
//! stops, a mapper that has the half-map and has just been switched on — lost, with no idea
//! where — is fed the session from there on, with the depth frames of the map's own stops left
//! out, so it never sees a view the map was built from. Where it says it is, against where the
//! reference says it was at the same instant, is the score. Then the halves swap.
//!
//! That is a map of the place from other standpoints a stride or two away, which is what a map
//! is on any later day.
//!
//! ```text
//! cargo run -p maploc --release --example reloc_bench -- <session-dir> [--stops 8]
//!     [--set key=value]...        a mapper setting for the reference and the trials alike
//!     [--trial-set key=value]...  one for the trials only: the relocalization policy under test
//!     [--keep]                    leave every stop in the map and every frame in: a check of
//!                                 the bench itself, which should then be right nearly always
//!     [--detail]
//! ```
//!
//! It reports how many trials joined the map and how many of those joins were in the wrong
//! place (further than `WRONG_M` or `WRONG_DEG` from the reference), how much of the time after
//! a join was spent tracking wrongly, how many joins were undone or borne out, and — separately
//! — how often a *single stop's* best place in the map was the right one, which is the question
//! of how far one view can be trusted at all. That last is split by whether the map had a stop
//! near that one (`KNOWN_M`, `KNOWN_DEG`) or not.
//!
//! The trials see the same odometry the reference did and the same robot's scans, so this is
//! kinder than another day's map. The map's poses are held fixed in the trials: it is a
//! relocalization that is being judged, not what the map does with it afterwards.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use duck_ipc_proto::{RobotState, TofFrame};
use maploc::input::{DepthFrame, StateSample};
use maploc::mapper::{Event, Mapper, MapperConfig, Session};
use maploc::se2::{Pose2, wrap};
use serde::Deserialize;

/// A pose further than this from the reference is the wrong place.
const WRONG_M: f64 = 0.35;
const WRONG_DEG: f64 = 20.0;
/// The map knows a stop when one of its own stood this near, facing within this of the same
/// way: near enough to have seen much of what the stop sees.
const KNOWN_M: f64 = 0.6;
const KNOWN_DEG: f64 = 60.0;
/// Two keyframes in a row are one stop when their odometry poses are this close: a long stop
/// is cut into several.
const SAME_M: f64 = 0.05;
const SAME_DEG: f64 = 5.0;
/// Depth frames this long either side of one of the map's stops are kept from a trial.
const HIDE_NS: u64 = 1_000_000_000;

#[derive(Deserialize)]
struct Line<T> {
    params: T,
}

#[derive(Clone)]
enum Ev {
    State(Box<StateSample>),
    Depth(DepthFrame),
}

fn set(cfg: MapperConfig, kv: &str) -> Result<MapperConfig, Box<dyn std::error::Error>> {
    let (k, v) = kv.split_once('=').ok_or("--set needs key=value")?;
    let mut root = serde_json::to_value(&cfg)?;
    let mut at = &mut root;
    for part in k.split('.') {
        at = at.get_mut(part).ok_or_else(|| format!("no setting {k}"))?;
    }
    *at = serde_json::from_str(v).unwrap_or(serde_json::Value::String(v.to_owned()));
    Ok(serde_json::from_value(root)?)
}

/// The reference pose at `t_ns`: the nearest sample within a tenth of a second, when the
/// reference was tracking then.
fn reference_at(track: &[(u64, Option<Pose2>)], t_ns: u64) -> Option<Pose2> {
    let i = track.partition_point(|(t, _)| *t < t_ns);
    [i.checked_sub(1), Some(i)]
        .into_iter()
        .flatten()
        .filter_map(|k| track.get(k))
        .filter(|(t, _)| t.abs_diff(t_ns) <= 100_000_000)
        .min_by_key(|(t, _)| t.abs_diff(t_ns))
        .and_then(|(_, p)| *p)
}

fn wrong(p: Pose2, r: Pose2) -> bool {
    p.dist(r) > WRONG_M || wrap(p.yaw - r.yaw).abs().to_degrees() > WRONG_DEG
}

/// The map with only the nodes `keep` says to: renumbered, with the edges among them, every
/// pose held where the reference left it.
fn only(map: &Session, keep: impl Fn(usize) -> bool) -> Session {
    let kept: Vec<usize> = (0..map.keyframes.len())
        .filter(|&i| map.island[i] == map.island[0] && keep(i))
        .collect();
    let mut new_of = vec![usize::MAX; map.keyframes.len()];
    for (k, &i) in kept.iter().enumerate() {
        new_of[i] = k;
    }
    let mut out = map.clone();
    out.keyframes = kept
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let mut kf = map.keyframes[i].clone();
            kf.id = k as u32;
            kf
        })
        .collect();
    out.island = vec![0; kept.len()];
    out.graph.nodes = kept.iter().map(|&i| map.graph.nodes[i]).collect();
    out.graph.fixed = vec![true; kept.len()];
    out.graph.edges = map
        .graph
        .edges
        .iter()
        .filter(|e| new_of[e.from] != usize::MAX && new_of[e.to] != usize::MAX)
        .map(|e| {
            let mut e = e.clone();
            e.from = new_of[e.from];
            e.to = new_of[e.to];
            e
        })
        .collect();
    out.last_pose = None;
    out
}

#[derive(Default)]
struct Trial {
    /// Stops seen before the first join, when it joined.
    joined_after: Option<usize>,
    /// Whether that join was in the wrong place; `None` when the reference was not tracking.
    join_wrong: Option<bool>,
    /// Joins in all, those in the wrong place, joins undone (and the right ones among them) and
    /// joins borne out.
    joins: usize,
    wrong_joins: usize,
    undone: usize,
    undone_right: usize,
    confirmed: usize,
    /// Seconds tracking after the first join, and those of them spent in the wrong place.
    tracked_s: f64,
    wrong_s: f64,
    /// Whether it was tracking, and wrongly, when its stretch ended.
    ends_tracking: bool,
    ends_wrong: bool,
    stops: usize,
    /// One stop's own best place, [where the map knew the stop, where it did not] × [right,
    /// wrong].
    cand: [[usize; 2]; 2],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("usage: reloc_bench <session-dir> [options]")?,
    );
    let (mut base, mut span, mut detail, mut keep) =
        (MapperConfig::default(), 8usize, false, false);
    let mut trial_sets: Vec<String> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--stops" => span = args.next().ok_or("--stops needs a count")?.parse()?,
            "--set" => base = set(base, &args.next().ok_or("--set needs key=value")?)?,
            "--trial-set" => trial_sets.push(args.next().ok_or("--trial-set needs key=value")?),
            "--detail" => detail = true,
            "--keep" => keep = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let mut trial_cfg = base.clone();
    for kv in &trial_sets {
        trial_cfg = set(trial_cfg, kv)?;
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

    // The reference: the whole session, tracked.
    let mut m = Mapper::new(base);
    let mut track: Vec<(u64, Option<Pose2>)> = Vec::new();
    for (t, e) in &events {
        match e.clone() {
            Ev::State(s) => {
                m.on_state(*s);
                track.push((*t, m.pose()));
            }
            Ev::Depth(f) => m.on_depth(f),
        }
        m.take_events();
    }
    let map = m.session();
    // Its stops, in order: the map's keyframes, a long stop's several keyframes as one.
    // Each is (nodes, when the robot began standing there, when its last keyframe ended).
    let mut places: Vec<(Vec<usize>, u64, u64)> = Vec::new();
    for (i, kf) in map.keyframes.iter().enumerate() {
        if map.island[i] != map.island[0] {
            continue;
        }
        let same = places.last().is_some_and(|(nodes, _, _)| {
            let last = &map.keyframes[*nodes.last().expect("a place has a node")];
            last.odom.dist(kf.odom) <= SAME_M
                && wrap(last.odom.yaw - kf.odom.yaw).abs().to_degrees() <= SAME_DEG
        });
        if same {
            let p = places.last_mut().expect("just checked");
            p.0.push(i);
            p.2 = kf.t_end_ns;
        } else {
            places.push((vec![i], kf.t_start_ns, kf.t_end_ns));
        }
    }
    if places.len() < 12 {
        return Err(format!("only {} stops in this session", places.len()).into());
    }
    println!(
        "{}: {} stops ({} keyframes) in the reference",
        dir.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("session"),
        places.len(),
        map.keyframes.len()
    );

    let mut trials: Vec<Trial> = Vec::new();
    for parity in 0..2 {
        // The map keeps the places of the other parity; a trial sees these.
        let mine = |g: usize| keep || g % 2 == parity;
        let in_map: Vec<usize> = places
            .iter()
            .enumerate()
            .filter(|(g, _)| keep || g % 2 != parity)
            .flat_map(|(_, p)| p.0.iter().copied())
            .collect();
        let half = only(&map, |i| in_map.contains(&i));
        let left = half.graph.nodes.clone();
        let known = |r: Pose2| {
            left.iter().any(|n| {
                n.dist(r) <= KNOWN_M && wrap(n.yaw - r.yaw).abs().to_degrees() <= KNOWN_DEG
            })
        };
        // When the map's own stops were being made: no depth for a trial then.
        let hidden: Vec<(u64, u64)> = places
            .iter()
            .enumerate()
            .filter(|(g, _)| !mine(*g))
            .map(|(_, p)| (p.1.saturating_sub(HIDE_NS), p.2 + HIDE_NS))
            .collect();
        let starts: Vec<usize> = (0..places.len()).filter(|&g| mine(g)).collect();
        for (n, &g) in starts.iter().enumerate() {
            // Enough of its own stops ahead to find itself with.
            let Some(&last) = starts.get(n + span - 1) else {
                break;
            };
            // From a few seconds before it stood at the first, so the frames of its arrival are
            // there as they would be; to the end of the last.
            let (t0, t1) = (
                places[g].1.saturating_sub(4_000_000_000),
                places[last].2 + HIDE_NS,
            );
            let mut m = Mapper::resume(trial_cfg.clone(), half.clone());
            let mut tr = Trial::default();
            let mut joined = false;
            let mut last_t = 0u64;
            // Whether the join now standing is in the wrong place.
            let mut standing_wrong: Option<bool> = None;
            for (t, e) in events.iter().filter(|(t, _)| *t > t0 && *t <= t1) {
                match e.clone() {
                    Ev::State(s) => {
                        m.on_state(*s);
                        if joined {
                            let dt = if last_t == 0 {
                                0.0
                            } else {
                                (*t - last_t) as f64 * 1e-9
                            };
                            if let (Some(p), Some(r)) = (m.pose(), reference_at(&track, *t)) {
                                tr.tracked_s += dt;
                                if wrong(p, r) {
                                    tr.wrong_s += dt;
                                }
                            }
                        }
                        last_t = *t;
                    }
                    Ev::Depth(f) => {
                        if !hidden.iter().any(|(a, b)| (*a..=*b).contains(&f.t_ns)) {
                            m.on_depth(f);
                        }
                    }
                }
                for ev in m.take_events() {
                    match ev {
                        Event::Keyframe { id, matched, .. } => {
                            tr.stops += 1;
                            // After a join: what each stop's match against the map looked like,
                            // and whether the pose it was matched from was the right one.
                            if let (true, Some(ms), true) = (detail, matched, joined) {
                                let kf = &m.keyframes()[id as usize];
                                let r = reference_at(&track, kf.t_start_ns);
                                let p = m.graph().nodes[id as usize];
                                println!(
                                    "  trial {parity}/{g:2} stop {:2} after-join {} | {} corr {:.2} m {:+.0}° hit {:.2} known {:.2} conflict {:.2} n {}",
                                    tr.stops,
                                    r.map_or("?", |r| if wrong(p, r) {
                                        "POSE-WRONG"
                                    } else {
                                        "pose-right"
                                    }),
                                    if ms.accepted { "believed" } else { "refused" },
                                    ms.correction.x.hypot(ms.correction.y),
                                    ms.correction.yaw.to_degrees(),
                                    ms.hit_frac,
                                    ms.known_frac,
                                    ms.conflict_frac,
                                    ms.n_points
                                );
                            }
                        }
                        Event::Searched {
                            node,
                            found: Some(p),
                            outcome,
                            scope,
                            ..
                        } => {
                            // A stop's pose is where the robot stood, and its keyframe is handed
                            // over only once the robot has walked on: judge it at the stop's time.
                            let r = reference_at(&track, m.keyframes()[node].t_start_ns);
                            // What one stop alone says, before any other stop is asked.
                            if let (Some(r), false) = (r, outcome.starts_with("refused")) {
                                tr.cand[usize::from(!known(r))][usize::from(wrong(p, r))] += 1;
                            }
                            if detail {
                                println!(
                                    "  trial {parity}/{g:2} stop {:2} [{scope}] found {:+.2} {:+.2} {:+4.0}° {} | {}",
                                    tr.stops,
                                    p.x,
                                    p.y,
                                    p.yaw.to_degrees(),
                                    r.map_or("reference lost".into(), |r| format!(
                                        "{} ({})",
                                        if wrong(p, r) { "WRONG" } else { "right" },
                                        if known(r) { "known" } else { "unknown" }
                                    )),
                                    outcome
                                );
                            }
                        }
                        Event::Relocalized { node, pose, .. } => {
                            let w = reference_at(&track, m.keyframes()[node].t_start_ns)
                                .map(|r| wrong(pose, r));
                            standing_wrong = w;
                            tr.joins += 1;
                            tr.wrong_joins += usize::from(w == Some(true));
                            if !joined {
                                joined = true;
                                tr.joined_after = Some(tr.stops);
                                tr.join_wrong = w;
                            }
                            if detail {
                                println!(
                                    "  trial {parity}/{g:2}: JOINED after {:2} stops — {}",
                                    tr.stops,
                                    match w {
                                        Some(true) => "WRONG",
                                        Some(false) => "right",
                                        None => "reference not tracking",
                                    }
                                );
                            }
                        }
                        Event::RelocalizationUndone { .. } => {
                            tr.undone += 1;
                            tr.undone_right += usize::from(standing_wrong == Some(false));
                            if detail {
                                println!(
                                    "  trial {parity}/{g:2}: join UNDONE at stop {}",
                                    tr.stops
                                );
                            }
                        }
                        Event::RelocalizationConfirmed { .. } => tr.confirmed += 1,
                        _ => {}
                    }
                }
            }
            if let Some(p) = m.pose() {
                tr.ends_tracking = true;
                tr.ends_wrong = reference_at(&track, t1.min(track.last().map_or(t1, |l| l.0)))
                    .is_some_and(|r| wrong(p, r));
            }
            trials.push(tr);
        }
    }

    let n = trials.len();
    let joined: Vec<&Trial> = trials.iter().filter(|t| t.joined_after.is_some()).collect();
    let first_wrong = joined.iter().filter(|t| t.join_wrong == Some(true)).count();
    let mut after: Vec<usize> = joined.iter().filter_map(|t| t.joined_after).collect();
    after.sort_unstable();
    let (tracked, wrong_s): (f64, f64) = trials
        .iter()
        .fold((0.0, 0.0), |a, t| (a.0 + t.tracked_s, a.1 + t.wrong_s));
    let sum = |f: fn(&Trial) -> usize| trials.iter().map(f).sum::<usize>();
    println!(
        "trials {n} | joined {} (first join wrong {first_wrong}) | never {} | stops to join median {} worst {}",
        joined.len(),
        n - joined.len(),
        after
            .get(after.len() / 2)
            .map_or("-".into(), |v| v.to_string()),
        after.last().map_or("-".into(), |v| v.to_string()),
    );
    println!(
        "joins {} (wrong {}) | undone {} (of them right {}) | borne out {} | tracking after a join {:.0} s, wrongly {:.0} s | at the end tracking {} (wrongly {})",
        sum(|t| t.joins),
        sum(|t| t.wrong_joins),
        sum(|t| t.undone),
        sum(|t| t.undone_right),
        sum(|t| t.confirmed),
        tracked,
        wrong_s,
        trials.iter().filter(|t| t.ends_tracking).count(),
        trials.iter().filter(|t| t.ends_wrong).count(),
    );
    let c = trials.iter().fold([[0; 2]; 2], |a, t| {
        [
            [a[0][0] + t.cand[0][0], a[0][1] + t.cand[0][1]],
            [a[1][0] + t.cand[1][0], a[1][1] + t.cand[1][1]],
        ]
    });
    println!(
        "one stop's own best place: where the map knew the stop right {} wrong {} | where it did not right {} wrong {}",
        c[0][0], c[0][1], c[1][0], c[1][1]
    );
    Ok(())
}
