//! The memory of things over a recorded session: where would `autod --remember` have put what the
//! camera named?
//!
//! ```text
//! cargo run -p autod --release --example things_replay -- <session dir> <looks.jsonl>
//!     --clock S [--lag-ms MS] [--min-score X] [--again-s S] [--set key=value]... [--list]
//! ```
//!
//! The session is the recorder's (`state.jsonl`, `tof.jsonl`). The looks are what
//! `scripts/detector/things_watch.py` wrote beside it: one `media.detected` a line with the wall
//! time it was heard as `t`. `--clock` is what to add to the recording's clock (`t_ns`, seconds)
//! for the wall clock, since the two files share none.
//!
//! The mapper runs over the recording as `mapd` would (`--set` as `mapd --set`), each look is put
//! on the map with the robot as it was `--lag-ms` before the look was heard, and the memory is
//! fed as `autod` feeds it. Printed: for each name, how many findings were placed and by what;
//! what is remembered at the end; and how far each placed finding of a thing that stays put was
//! from where the memory ended up having that thing, which is the measure of whether the camera,
//! the head and the map agree. A wrong lag or a wrong camera mount shows there as a smear.
//!
//! And whom `autod --greet` would have set off towards, by its own rule for who is worth a
//! visit (`things::Visits`) and the brain's for when (within 3 m, seen in the last 2 s, 30 s
//! after the last): a count of how often a recorded walk gave it cause, not of what a duck
//! that had gone would have met next.

#[path = "../src/map.rs"]
#[allow(dead_code)]
mod map;
#[path = "../src/obstacle.rs"]
#[allow(dead_code)]
mod obstacle;
#[path = "../src/things.rs"]
#[allow(dead_code)]
mod things;

/// The one thing those take from the brain.
mod brain {
    pub fn wrap_angle(a: f64) -> f64 {
        let two_pi = std::f64::consts::TAU;
        (a + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI
    }
}

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use duck_ipc_proto::{self as proto, RobotState, TofFrame};
use maploc::input::{DepthFrame, StateSample};
use maploc::mapper::{Mapper, MapperConfig};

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

/// One look as the watcher wrote it.
#[derive(serde::Deserialize)]
struct Look {
    t: f64,
    #[serde(default)]
    objects: Vec<proto::SeenObject>,
}

fn grid_of(mapper: &Mapper) -> Option<map::Grid> {
    let og = mapper.grid(0.05)?;
    let cells: String = og
        .cells
        .iter()
        .map(|c| match c {
            maploc::grid::Cell::Free => '.',
            maploc::grid::Cell::Occupied => '#',
            maploc::grid::Cell::Unknown => '?',
        })
        .collect();
    map::Grid::of(&proto::MapGridResult {
        res_m: og.res,
        origin: og.origin,
        width: og.w as u32,
        height: og.h as u32,
        cells,
        ..Default::default()
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir: PathBuf = args
        .next()
        .ok_or("usage: things_replay <session dir> <looks.jsonl> --clock S")?
        .into();
    let looks_path: PathBuf = args.next().ok_or("which looks?")?.into();
    let mut cfg = MapperConfig::default();
    let (mut clock, mut lag_ms, mut min_score, mut list) = (None, 150.0, 0.5f32, false);
    let mut again_s = 180.0f64;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--clock" => clock = Some(args.next().ok_or("--clock needs seconds")?.parse::<f64>()?),
            "--lag-ms" => lag_ms = args.next().ok_or("--lag-ms needs a number")?.parse()?,
            "--min-score" => {
                min_score = args.next().ok_or("--min-score needs a number")?.parse()?
            }
            "--list" => list = true,
            "--again-s" => again_s = args.next().ok_or("--again-s needs seconds")?.parse()?,
            "--set" => {
                let kv = args.next().ok_or("--set needs key=value")?;
                let (k, v) = kv.split_once('=').ok_or("--set needs key=value")?;
                let mut root = serde_json::to_value(&cfg)?;
                let mut at = &mut root;
                for part in k.split('.') {
                    at = at.get_mut(part).ok_or_else(|| format!("no setting {k}"))?;
                }
                *at = serde_json::from_str(v).unwrap_or(serde_json::Value::String(v.to_owned()));
                cfg = serde_json::from_value(root)?;
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let clock = clock.ok_or("--clock: what to add to the recording's clock for the wall clock")?;

    let states: Vec<RobotState> = load(&dir.join("state.jsonl"))?;
    let frames: Vec<TofFrame> = load(&dir.join("tof.jsonl"))?;
    let mut looks: Vec<Look> = Vec::new();
    for line in BufReader::new(std::fs::File::open(&looks_path)?).lines() {
        if let Ok(look) = serde_json::from_str::<Look>(&line?) {
            looks.push(look);
        }
    }
    looks.sort_by(|a, b| a.t.total_cmp(&b.t));

    let fk = kinematics::head::HeadFk::alpha();
    let options = things::Options::default();
    let mut memory = things::Memory::new(options);
    let mut mapper = Mapper::new(cfg);
    let mut grid: Option<map::Grid> = None;
    let mut stops = 0usize;
    // name → [placed by its feet, placed by the map, not placed, heard with no map pose].
    let mut tally: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut placed_at: Vec<(String, [f64; 2], f64)> = Vec::new();
    let (mut next_frame, mut next_look) = (0usize, 0usize);
    let mut history: std::collections::VecDeque<(obstacle::Sample, Option<[f64; 3]>)> =
        std::collections::VecDeque::new();
    // Whom a duck that greets would have set off towards: when, who, how far off, how sure.
    let mut greeting = things::Visits::new(things::Greeting {
        kinds: vec!["person".into(), "cat".into(), "dog".into()],
        again_s,
        min_score: 0.6,
    });
    let t0 = std::time::Instant::now();
    let mut set_off: Vec<(f64, String, f64, f32, u32)> = Vec::new();

    for state in &states {
        while next_frame < frames.len() && frames[next_frame].t_ns <= state.t_ns {
            if let Some(f) = DepthFrame::from_proto(&frames[next_frame]) {
                mapper.on_depth(f);
            }
            next_frame += 1;
        }
        let Some(sample) = StateSample::from_proto(state) else {
            continue;
        };
        mapper.on_state(sample);
        let _ = mapper.take_events();
        let (in_map, _) = mapper.counts();
        if in_map != stops {
            stops = in_map;
            grid = grid_of(&mapper);
        }
        let pose = mapper
            .pose()
            .filter(|_| mapper.lost().is_none())
            .map(|p| [p.x, p.y, p.yaw]);
        history.push_back((obstacle::Sample::of(state), pose));
        // Three seconds: more than any lag worth trying.
        while history.len() > 150 {
            history.pop_front();
        }

        let now = state.t_ns as f64 * 1e-9 + clock;
        while next_look < looks.len() && looks[next_look].t <= now {
            let look = &looks[next_look];
            next_look += 1;
            let then_ns = ((look.t - clock - lag_ms / 1000.0) * 1e9).max(0.0) as u64;
            let Some((at, pose)) = history
                .iter()
                .min_by_key(|(s, _)| s.t_ns.abs_diff(then_ns))
                .copied()
            else {
                continue;
            };
            let fallen = state.safety.fallen;
            for o in look.objects.iter().filter(|o| o.score >= min_score) {
                let counts = tally.entry(o.label.clone()).or_default();
                let (Some(pose), false) = (pose, fallen) else {
                    counts[3] += 1;
                    continue;
                };
                let seen = things::Sighting {
                    label: o.label.clone(),
                    score: o.score,
                    ray: o.ray,
                    foot_ray: o.foot_ray,
                    clipped: o.clipped,
                };
                let to_map = map::offset(pose, at.pose);
                let placed = things::Eye::of(&fk, &at)
                    .and_then(|eye| things::place(&seen, &eye, to_map, grid.as_ref(), &options));
                match placed {
                    Some(p) => {
                        counts[usize::from(p.by == things::By::Map)] += 1;
                        let how = memory.saw(&o.label, p.at, p.range_m, o.score, look.t);
                        placed_at.push((o.label.clone(), p.at, p.range_m));
                        if list {
                            println!(
                                "{:8.1} s  {:14} {:+6.2} {:+6.2}  {:4.2} m  {:?}  {:?}",
                                look.t - looks[0].t,
                                o.label,
                                p.at[0],
                                p.at[1],
                                p.range_m,
                                p.by,
                                how
                            );
                        }
                    }
                    None => counts[2] += 1,
                }
            }
            memory.tidy(look.t);
        }
        if let (Some(pose), false, Some(first)) = (pose, state.safety.fallen, looks.first()) {
            let since = (now - first.t).max(0.0);
            let tick = t0 + std::time::Duration::from_secs_f64(since);
            let due = greeting
                .offer(&memory, None, [pose[0], pose[1]], now, tick)
                .map(|t| {
                    let away = (t.at[0] - pose[0]).hypot(t.at[1] - pose[1]);
                    (t.label.clone(), away, t.run_score, t.run, now - t.last_s)
                });
            if let Some((who, away, score, seen, age_s)) = due
                && away <= 3.0
                && age_s <= 2.0
                && set_off.last().is_none_or(|(at, ..)| since - at >= 30.0)
            {
                greeting.taken(true, tick);
                set_off.push((since, who, away, score, seen));
            }
            greeting.taken(false, tick);
        }
    }

    println!(
        "{} looks, {} stops in the map, lag {lag_ms} ms",
        looks.len(),
        stops
    );
    println!("findings by name: placed by the feet, by the map, not placed, heard while lost");
    for (label, c) in &tally {
        println!("  {label:14} {:4} {:4} {:4} {:4}", c[0], c[1], c[2], c[3]);
    }
    println!(
        "a duck that greets would have set off {} times:",
        set_off.len()
    );
    for (at, who, away, score, seen) in &set_off {
        println!(
            "  {at:6.1} s  {who:8} {away:4.2} m off, found in {seen} looks running, best score {score:.2}"
        );
    }
    let end = looks.last().map_or(0.0, |l| l.t);
    println!("remembered at the end (things that move about are kept five minutes):");
    for t in memory.known() {
        // Every placed finding of that name within a metre and a half of it: how they scatter.
        let near: Vec<f64> = placed_at
            .iter()
            .filter(|(l, _, _)| *l == t.label)
            .map(|(_, at, _)| (at[0] - t.at[0]).hypot(at[1] - t.at[1]))
            .filter(|d| *d <= 1.5)
            .collect();
        let mut sorted = near.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN);
        println!(
            "  {:14} at {:+6.2} {:+6.2}  seen {:3}  last {:4.0} s before the end  findings near it {:3}, median {:.2} m off",
            t.label,
            t.at[0],
            t.at[1],
            t.seen,
            end - t.last_s,
            near.len(),
            median
        );
    }
    // One number for a lag or a mount: over the things that stay put and were seen ten times
    // or more, the median distance of a finding from its thing.
    let mut all: Vec<f64> = Vec::new();
    for t in memory
        .known()
        .filter(|t| !things::moves(&t.label) && t.seen >= 10)
    {
        all.extend(
            placed_at
                .iter()
                .filter(|(l, _, _)| *l == t.label)
                .map(|(_, at, _)| (at[0] - t.at[0]).hypot(at[1] - t.at[1]))
                .filter(|d| *d <= 1.5),
        );
    }
    all.sort_by(f64::total_cmp);
    if !all.is_empty() {
        println!(
            "scatter of things that stay put: {} findings, median {:.3} m, 90 % within {:.3} m",
            all.len(),
            all[all.len() / 2],
            all[all.len() * 9 / 10]
        );
    }
    Ok(())
}
