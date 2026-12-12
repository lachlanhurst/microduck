//! The mapper against a synthetic world with ground truth: does it actually know where it is?

use maploc::mapper::{Event, Mapper, MapperConfig};
use maploc::se2::{Pose2, wrap};
use maploc::sim::{Drift, Out, Prism, Robot, Step, World};

fn living_room() -> World {
    World::room(4.0, 3.0)
        .with_table(2.4, 1.8, 3.4, 2.6)
        .with(Prism::rect(0.0, 1.2, 0.5, 1.9, 0.0, 0.45)) // a sofa end against the wall
        .with(Prism::rect(1.6, 0.0, 2.3, 0.35, 0.0, 0.5)) // a low cabinet
        .with(Prism::rect(1.9, 1.3, 2.1, 1.5, 0.0, 0.15)) // a low box in the middle
}

fn realistic_drift() -> Drift {
    Drift {
        scale: 0.06,
        slip_per_m: 0.04,
        yaw_bias: 1f64.to_radians() / 60.0,
        yaw_scale: 0.015,
    }
}

/// A lap of the room with a sweeping stop every ~0.6 m.
fn lap() -> Vec<Step> {
    let pts = [
        [1.0, 0.8],
        [1.6, 0.8],
        [2.2, 0.8],
        [2.8, 0.8],
        [3.3, 0.9],
        [3.3, 1.5],
        [2.8, 1.5],
        [2.2, 1.1],
        [1.5, 1.4],
        [1.0, 2.0],
        [1.0, 2.6],
        [1.6, 2.5],
        [2.0, 2.0],
        [1.4, 1.2],
        [1.0, 0.8],
    ];
    let mut v = Vec::new();
    for p in pts {
        v.push(Step::Walk { to: p });
        v.push(Step::Stop {
            secs: 4.0,
            sweep: true,
        });
    }
    v
}

struct Run {
    mapper: Mapper,
    robot: Robot,
    events: Vec<Event>,
}

fn run(mapper: Mapper, robot: Robot, steps: &[Step]) -> Run {
    let mut r = Run {
        mapper,
        robot,
        events: Vec::new(),
    };
    let Run {
        mapper,
        robot,
        events,
    } = &mut r;
    robot.run(steps, &mut |o| {
        match o {
            Out::State(s) => mapper.on_state(s),
            Out::Depth(f) => mapper.on_depth(f),
        }
        events.extend(mapper.take_events());
    });
    r
}

fn err(a: Pose2, b: Pose2) -> (f64, f64) {
    (a.dist(b), wrap(a.yaw - b.yaw).abs().to_degrees())
}

fn start() -> Robot {
    Robot::new(living_room(), Pose2::new(1.0, 0.8, 0.0), realistic_drift())
}

fn first_stop() -> Vec<Step> {
    vec![Step::Stop {
        secs: 4.0,
        sweep: true,
    }]
}

#[test]
fn tracking_beats_odometry_over_two_laps() {
    let mut steps = first_stop();
    steps.extend(lap());
    steps.extend(lap());
    let r = run(Mapper::new(MapperConfig::default()), start(), &steps);
    let truth = r.robot.truth;
    let pose = r.mapper.pose().expect("tracking at the end");
    let (e_map, a_map) = err(pose, truth);
    let (e_odo, a_odo) = err(r.robot.odom, truth);
    let n_kf = r
        .events
        .iter()
        .filter(|e| matches!(e, Event::Keyframe { .. }))
        .count();
    let n_matched = r
        .events
        .iter()
        .filter(|e| matches!(e, Event::Keyframe { matched: Some(m), .. } if m.accepted))
        .count();
    let loops = r
        .events
        .iter()
        .filter(|e| matches!(e, Event::LoopClosed { .. }))
        .count();
    eprintln!("keyframes {n_kf} matched {n_matched} loops {loops}");
    eprintln!("mapper error {e_map:.3} m {a_map:.1}°, odometry error {e_odo:.3} m {a_odo:.1}°");
    assert!(r.mapper.lost().is_none());
    assert!(e_map < 0.10, "mapper ended {e_map:.3} m off");
    assert!(
        e_map < 0.5 * e_odo,
        "no better than odometry: {e_map:.3} vs {e_odo:.3}"
    );
}

#[test]
#[ignore]
fn debug_per_keyframe() {
    let mut steps = first_stop();
    steps.extend(lap());
    steps.extend(lap());
    let r = run(Mapper::new(MapperConfig::default()), start(), &steps);
    for e in &r.events {
        if let Event::Keyframe {
            id, matched, occ, ..
        } = e
        {
            let kf = &r.mapper.keyframes()[*id as usize];
            let t = r.robot.truth_at(kf.t_start_ns).unwrap();
            let p = r.mapper.graph().nodes[*id as usize];
            let (e, a) = err(p, t);
            eprintln!("kf {id:2} occ {occ:4} span {:3.0}° err {e:.3} m {a:4.1}°  {}", kf.span_rad.to_degrees(), matched.as_ref().map_or("-".into(), |m| format!("{} r{} corr {:.3} {:.3} {:.1}° hit {:.2} known {:.2} confl {:.2} n {} σ {:.3} {:.3} {:.2}°", if m.accepted {"OK "} else {"no "}, m.rank, m.correction.x, m.correction.y, m.correction.yaw.to_degrees(), m.hit_frac, m.known_frac, m.conflict_frac, m.n_points, m.sigma[0], m.sigma[1], m.sigma[2])));
        } else {
            eprintln!("{e:?}");
        }
    }
}

fn mapped_room() -> Run {
    let mut steps = first_stop();
    steps.extend(lap());
    run(Mapper::new(MapperConfig::default()), start(), &steps)
}

/// A short wander with sweeping stops from wherever the robot is.
fn wander(from: [f64; 2]) -> Vec<Step> {
    let mut v = vec![Step::Stop {
        secs: 4.0,
        sweep: true,
    }];
    for d in [[0.3, 0.0], [0.3, 0.3], [0.0, 0.3]] {
        v.push(Step::Walk {
            to: [from[0] + d[0], from[1] + d[1]],
        });
        v.push(Step::Stop {
            secs: 4.0,
            sweep: true,
        });
    }
    v
}

/// How close a relocalization must land to the truth. The heading allowance is not the search's
/// error — without drift it lands within 4 cm and 1° — but the map's: one lap under
/// [`realistic_drift`] leaves ~2° of heading error baked into the first lap's keyframes, and a
/// relocalized pose is right *in the map*, not in the world.
const RELOC_M: f64 = 0.15;
const RELOC_DEG: f64 = 6.0;

fn relocalized_after(events: &[Event]) -> Option<usize> {
    events.iter().find_map(|e| match e {
        Event::Relocalized {
            after_keyframes, ..
        } => Some(*after_keyframes),
        _ => None,
    })
}

#[test]
fn a_carried_robot_finds_itself_again() {
    let mut r = mapped_room();
    let n_before = r.events.len();
    let to = Pose2::new(2.6, 1.0, 2.2);
    let mut steps = vec![Step::Carry { to }];
    steps.extend(wander([to.x, to.y]));
    let Run {
        mapper,
        robot,
        events,
    } = &mut r;
    robot.run(&steps, &mut |o| {
        match o {
            Out::State(s) => mapper.on_state(s),
            Out::Depth(f) => mapper.on_depth(f),
        }
        events.extend(mapper.take_events());
    });
    let after = &r.events[n_before..];
    assert!(
        after.iter().any(|e| matches!(e, Event::Lost { .. })),
        "the carry went unnoticed"
    );
    let n = relocalized_after(after).expect("never relocalized");
    let (e, a) = err(r.mapper.pose().unwrap(), r.robot.truth);
    eprintln!("relocalized after {n} stops, error {e:.3} m {a:.1}°");
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

fn reboot(r: &Run, truth: Pose2) -> (Mapper, Robot) {
    reboot_with(MapperConfig::default(), r, truth)
}

fn reboot_with(cfg: MapperConfig, r: &Run, truth: Pose2) -> (Mapper, Robot) {
    let session: maploc::mapper::Session =
        serde_json::from_str(&serde_json::to_string(&r.mapper.session()).unwrap()).unwrap();
    let mapper = Mapper::resume(cfg, session);
    let mut robot = Robot::new(living_room(), truth, realistic_drift());
    // A fresh odometry frame: wherever it boots is the origin, facing an arbitrary way.
    robot.odom = Pose2::IDENTITY;
    (mapper, robot)
}

#[test]
fn after_a_power_cycle_in_place_it_resumes_where_it_was() {
    let r = mapped_room();
    let parked = r.robot.truth;
    let (mapper, robot) = reboot(&r, parked);
    assert!(
        mapper.lost().is_some(),
        "a rebooted mapper cannot know where it is yet"
    );
    let r2 = run(mapper, robot, &wander([parked.x, parked.y]));
    let n = relocalized_after(&r2.events).expect("never relocalized after reboot");
    let (e, a) = err(r2.mapper.pose().unwrap(), r2.robot.truth);
    eprintln!("relocalized after {n} stops, error {e:.3} m {a:.1}°");
    assert!(n <= 3);
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

#[test]
fn after_a_power_cycle_somewhere_else_it_searches_the_whole_map() {
    let r = mapped_room();
    let moved = Pose2::new(2.8, 1.2, -2.5);
    let (mapper, robot) = reboot(&r, moved);
    let r2 = run(mapper, robot, &wander([moved.x, moved.y]));
    let n = relocalized_after(&r2.events).expect("never relocalized after being moved while off");
    let (e, a) = err(r2.mapper.pose().unwrap(), r2.robot.truth);
    eprintln!("relocalized after {n} stops, error {e:.3} m {a:.1}°");
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

/// A lost robot left standing makes several keyframes of one view — a stop is closed and a fresh
/// one opened every `keyframe.max_frames` — and the second agrees with whatever the first found.
/// As shipped that joins the map on one look. With `reloc_apart_m` set, the look only stays a
/// candidate however long the robot stands, and a stop somewhere else is what confirms it.
#[test]
fn standing_long_in_one_place_does_not_confirm_itself_when_stops_must_be_apart() {
    let r = mapped_room();
    let moved = Pose2::new(2.8, 1.2, -2.5);
    // Half a minute on the spot: three keyframes and more, all one view.
    let long_stop = [Step::Stop {
        secs: 32.0,
        sweep: true,
    }];
    let searches = |events: &[Event]| {
        events
            .iter()
            .filter(|e| matches!(e, Event::Searched { .. }))
            .count()
    };

    // As shipped: the long stop relocalizes by itself.
    let (mapper, robot) = reboot(&r, moved);
    let shipped = run(mapper, robot, &long_stop);
    assert!(
        searches(&shipped.events) >= 2,
        "it made more than one keyframe"
    );
    assert!(
        relocalized_after(&shipped.events).is_some(),
        "the shipped mapper lets one view confirm itself"
    );

    // Asked for stops apart: it does not, and says why.
    let cfg = MapperConfig {
        reloc_apart_m: 0.25,
        reloc_apart_rad: 1.0,
        ..MapperConfig::default()
    };
    let (mapper, robot) = reboot_with(cfg, &r, moved);
    let mut apart = run(mapper, robot, &long_stop);
    assert!(searches(&apart.events) >= 2);
    assert!(
        relocalized_after(&apart.events).is_none(),
        "one view, however long, is one view"
    );
    assert!(
        apart.events.iter().any(|e| matches!(
            e,
            Event::Searched { outcome, .. } if outcome.contains("somewhere else")
        )),
        "and the log says what it is waiting for"
    );
    // Then it walks a little and stops: that confirms it, in the right place.
    continue_run(&mut apart, &wander([moved.x, moved.y])[1..]);
    assert!(
        relocalized_after(&apart.events).is_some(),
        "a stop somewhere else confirms it"
    );
    let (e, a) = err(apart.mapper.pose().unwrap(), apart.robot.truth);
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

/// What the duck on its own does when lost (`autod`): it stays where it is, sweeping its head,
/// turning on the spot, sweeping again. With stops that must be apart, the turn between two
/// sweeps is what makes the second a different look: turned far enough, the stops find the robot;
/// turned a little one way and back the other, they are one look seen again and again.
#[test]
fn a_lost_robot_turning_on_the_spot_finds_itself_when_it_turns_far_enough() {
    let r = mapped_room();
    let cfg = MapperConfig {
        reloc_apart_m: 0.3,
        reloc_apart_rad: 1.0,
        ..MapperConfig::default()
    };
    let turning = |turns: &[f64]| {
        let mut steps = vec![Step::Stop {
            secs: 5.0,
            sweep: true,
        }];
        for by in turns {
            steps.push(Step::Spin { by: *by });
            steps.push(Step::Stop {
                secs: 5.0,
                sweep: true,
            });
        }
        steps
    };
    for moved in [
        Pose2::new(2.8, 1.2, -2.5),
        Pose2::new(1.4, 2.0, 0.6),
        Pose2::new(2.2, 1.8, 2.0),
    ] {
        // 1.2 rad each time, the same way round.
        let (mapper, robot) = reboot_with(cfg.clone(), &r, moved);
        let far = run(mapper, robot, &turning(&[1.2; 3]));
        let n = relocalized_after(&far.events)
            .unwrap_or_else(|| panic!("never found itself at {moved:?}"));
        let (e, a) = err(far.mapper.pose().unwrap(), far.robot.truth);
        eprintln!("at {moved:?}: found after {n} stops, error {e:.3} m {a:.1}°");
        // Looser than a walked relocalization: every stop is on one spot, so the looks differ
        // only by the turn, and the place found is coarser for it.
        assert!(e < 0.2 && a < 10.0, "{e:.3} m {a:.1}°");

        // 0.6 rad there and back: no two stops are a radian apart.
        let (mapper, robot) = reboot_with(cfg.clone(), &r, moved);
        let near = run(mapper, robot, &turning(&[0.6, -0.6, 0.6, -0.6, 0.6, -0.6]));
        assert!(
            relocalized_after(&near.events).is_none(),
            "stops under a radian apart confirmed each other at {moved:?}"
        );
    }
}

/// Stops about the middle of the room, each a stride from the last: what a lost robot looking
/// for itself does, for as long as it takes.
fn look_about() -> Vec<Step> {
    let mut v = Vec::new();
    for p in [
        [2.5, 1.2],
        [2.0, 1.0],
        [1.5, 1.2],
        [1.2, 1.8],
        [1.5, 2.3],
        [2.0, 2.0],
        [2.2, 1.2],
        [1.6, 0.9],
        [1.1, 1.3],
        [1.3, 2.1],
    ] {
        v.push(Step::Walk { to: p });
        v.push(Step::Stop {
            secs: 4.0,
            sweep: true,
        });
    }
    v
}

fn count(events: &[Event], which: fn(&Event) -> bool) -> usize {
    events.iter().filter(|e| which(e)).count()
}

/// Asked for three stops to agree, a whole-map search joins after three, not two — and in the
/// right place.
#[test]
fn a_whole_map_join_can_be_made_to_wait_for_a_third_stop() {
    let r = mapped_room();
    let moved = Pose2::new(2.8, 1.2, -2.5);
    let apart = MapperConfig {
        reloc_apart_m: 0.25,
        reloc_apart_rad: 1.0,
        ..MapperConfig::default()
    };
    let (mapper, robot) = reboot_with(apart.clone(), &r, moved);
    let two = run(mapper, robot, &look_about());
    let n2 = relocalized_after(&two.events).expect("two stops: never relocalized");

    let (mapper, robot) = reboot_with(
        MapperConfig {
            reloc_confirm_stops: 3,
            reloc_candidates: 8,
            ..apart
        },
        &r,
        moved,
    );
    let three = run(mapper, robot, &look_about());
    let n3 = relocalized_after(&three.events).expect("three stops: never relocalized");
    assert!(n3 >= 3, "joined after {n3} stops with three asked for");
    assert!(n3 > n2, "{n3} stops with three asked for, {n2} with two");
    assert!(
        three.events.iter().any(|e| matches!(
            e,
            Event::Searched { outcome, .. } if outcome.contains("more must")
        )),
        "and the log says what it is waiting for"
    );
    let (e, a) = err(three.mapper.pose().unwrap(), three.robot.truth);
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

/// A whole-map join on probation is borne out by the stops after it, where it was right: it
/// stays, and the mapper says so.
#[test]
fn a_right_join_comes_through_its_probation() {
    let r = mapped_room();
    let moved = Pose2::new(2.8, 1.2, -2.5);
    let cfg = MapperConfig {
        reloc_apart_m: 0.25,
        reloc_apart_rad: 1.0,
        reloc_probation_stops: 2,
        ..MapperConfig::default()
    };
    let (mapper, robot) = reboot_with(cfg, &r, moved);
    let run = run(mapper, robot, &look_about());
    assert_eq!(
        count(&run.events, |e| matches!(e, Event::Relocalized { .. })),
        1
    );
    assert_eq!(
        count(&run.events, |e| matches!(
            e,
            Event::RelocalizationConfirmed { .. }
        )),
        1,
        "borne out"
    );
    assert_eq!(
        count(&run.events, |e| matches!(
            e,
            Event::RelocalizationUndone { .. }
        )),
        0
    );
    let (e, a) = err(run.mapper.pose().unwrap(), run.robot.truth);
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

/// A join that is not borne out is undone: the island comes back out of the map, which is left
/// as it was; the robot is lost again; and the place it was joined at is not taken a second
/// time. Here nothing could bear it out — more believed stops are asked for than the patience
/// allows — so it is the undoing itself that is on show, on a join that happened to be right.
#[test]
fn a_join_not_borne_out_is_undone_and_not_taken_again() {
    let r = mapped_room();
    let before = r.mapper.counts().0;
    let moved = Pose2::new(2.8, 1.2, -2.5);
    let cfg = MapperConfig {
        reloc_apart_m: 0.25,
        reloc_apart_rad: 1.0,
        reloc_probation_stops: 99,
        reloc_probation_patience: 2,
        ..MapperConfig::default()
    };
    let (mapper, robot) = reboot_with(cfg, &r, moved);
    let run = run(mapper, robot, &look_about());
    let joined = run
        .events
        .iter()
        .position(|e| matches!(e, Event::Relocalized { .. }))
        .expect("never relocalized");
    let undone = run
        .events
        .iter()
        .position(|e| matches!(e, Event::RelocalizationUndone { .. }))
        .expect("the join was never undone");
    assert!(undone > joined);
    assert!(
        matches!(
            run.events[undone],
            Event::RelocalizationUndone { stops: 2, .. }
        ),
        "after the two stops its patience allows: {:?}",
        run.events[undone]
    );
    // Not joined there again, and told why.
    assert!(
        !run.events[undone..]
            .iter()
            .any(|e| matches!(e, Event::Relocalized { .. })),
        "the same place was taken twice"
    );
    assert!(
        run.events[undone..].iter().any(|e| matches!(
            e,
            Event::Searched { outcome, .. } if outcome.contains("joined at before")
        )),
        "the search says why it will not have that place"
    );
    assert!(run.mapper.lost().is_some(), "lost again");
    // The map is what it was: the island's stops are on their own again.
    let (in_map, outside) = run.mapper.counts();
    assert_eq!(in_map, before, "the map has its own stops and no others");
    assert!(
        outside >= 3,
        "and the island is still there: {outside} stops"
    );
}

/// A lost robot looking about until its first join, which is then on probation for good (the
/// stops asked for are more than it will make).
fn joined_on_probation(r: &Run) -> Run {
    let cfg = MapperConfig {
        reloc_apart_m: 0.25,
        reloc_apart_rad: 1.0,
        reloc_probation_stops: 99,
        reloc_probation_patience: 99,
        ..MapperConfig::default()
    };
    let (mapper, robot) = reboot_with(cfg, r, Pose2::new(2.8, 1.2, -2.5));
    let mut run = run(mapper, robot, &[]);
    for pair in look_about().chunks(2) {
        continue_run(&mut run, pair);
        if relocalized_after(&run.events).is_some() {
            break;
        }
    }
    assert!(
        relocalized_after(&run.events).is_some(),
        "never relocalized"
    );
    assert!(run.mapper.pose().is_some(), "tracking, on probation");
    run
}

/// Picked up and carried straight after a join, before any stop has borne it out: the join is
/// not kept on trust.
#[test]
fn a_join_nothing_has_borne_out_does_not_survive_a_carry() {
    let r = mapped_room();
    let before = r.mapper.counts().0;
    let mut run = joined_on_probation(&r);
    continue_run(
        &mut run,
        &[Step::Carry {
            to: Pose2::new(1.2, 2.2, 0.4),
        }],
    );
    assert_eq!(
        count(&run.events, |e| matches!(
            e,
            Event::RelocalizationUndone { .. }
        )),
        1
    );
    assert!(run.mapper.lost().is_some());
    assert_eq!(run.mapper.counts().0, before, "the map is as it was");
}

/// A robot that finds itself, makes one more stop the old map agrees with, and sits down for a
/// nap: the sit ends the probation, as any break in the odometry does, but the join has been
/// borne out once and nothing has told against it, so it stays. Seen on Dukki, 2026-12-06: the
/// duck on its own napped eleven seconds after a right join, and the join was thrown away.
#[test]
fn a_join_borne_out_once_survives_a_sit() {
    let r = mapped_room();
    let before = r.mapper.counts().0;
    let mut run = joined_on_probation(&r);
    // One more stop, somewhere else, that the map as it was agrees with.
    continue_run(
        &mut run,
        &[
            Step::Walk { to: [1.6, 1.4] },
            Step::Stop {
                secs: 4.0,
                sweep: true,
            },
        ],
    );
    assert!(run.mapper.pose().is_some(), "still tracking");
    let joined = run.mapper.counts().0;
    assert!(joined > before, "the island is in the map");
    continue_run(
        &mut run,
        &[
            Step::Sit {
                secs: 20.0,
                to: None,
            },
            // On its feet again: the moment the mapper learns of the sit.
            Step::Stop {
                secs: 0.2,
                sweep: false,
            },
        ],
    );
    assert_eq!(
        count(&run.events, |e| matches!(
            e,
            Event::RelocalizationUndone { .. }
        )),
        0,
        "a nap undid a join that had been borne out"
    );
    assert_eq!(
        count(&run.events, |e| matches!(
            e,
            Event::RelocalizationConfirmed { .. }
        )),
        1
    );
    assert!(
        run.mapper.counts().0 >= joined,
        "what was joined stays in the map"
    );
    assert_eq!(
        run.mapper.lost(),
        Some(maploc::mapper::LostCause::Sat),
        "checking where it sat, not lost in the whole map"
    );
}

#[test]
fn a_low_box_is_on_the_map_and_a_table_top_is_not() {
    let r = mapped_room();
    let g = r.mapper.grid(0.05).unwrap();
    let at = |x: f64, y: f64| {
        let i = ((x - g.origin[0]) / g.res) as usize;
        let j = ((y - g.origin[1]) / g.res) as usize;
        g.cells[j * g.w + i]
    };
    let occupied_near = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let mut n = 0;
        let mut x = x0;
        while x <= x1 {
            let mut y = y0;
            while y <= y1 {
                n += usize::from(at(x, y) == maploc::grid::Cell::Occupied);
                y += 0.05;
            }
            x += 0.05;
        }
        n
    };
    // The 15 cm box at (1.9–2.1, 1.3–1.5), with 10 cm of slack for the map's own error.
    let box_cells = occupied_near(1.8, 1.2, 2.2, 1.6);
    // Under the table top (2.4–3.4, 1.8–2.6), away from its legs: nothing the duck hits.
    let under_table = occupied_near(2.6, 2.0, 3.2, 2.4);
    eprintln!("box cells {box_cells}, under the table {under_table}");
    assert!(box_cells >= 2, "the low box was erased");
    assert_eq!(under_table, 0, "the table top was drawn as a wall");
}

#[test]
#[ignore]
fn debug_reloc_without_drift() {
    let mut steps = first_stop();
    steps.extend(lap());
    let r = run(
        Mapper::new(MapperConfig::default()),
        Robot::new(living_room(), Pose2::new(1.0, 0.8, 0.0), Drift::NONE),
        &steps,
    );
    for truth in [r.robot.truth, Pose2::new(2.8, 1.2, -2.5)] {
        let session = r.mapper.session();
        let mapper = Mapper::resume(MapperConfig::default(), session);
        let mut robot = Robot::new(living_room(), truth, Drift::NONE);
        robot.odom = Pose2::IDENTITY;
        let r2 = run(mapper, robot, &wander([truth.x, truth.y]));
        for e in &r2.events {
            if !matches!(e, Event::Keyframe { .. }) {
                eprintln!("{e:?}");
            }
        }
        let (e, a) = err(r2.mapper.pose().unwrap(), r2.robot.truth);
        eprintln!("no drift: error {e:.3} m {a:.1}°");
    }
}

/// The real robot's fall, as its journal told it: the pick-up detector fires for a third of a
/// second as the stumble begins, then the robot lands a little way off and stands back up. That is
/// not a carry — nobody takes a duck anywhere in 0.36 s — and searching the whole map for it, as
/// the first cut did, left the robot lost for good in a thin map. It must look nearby.
#[test]
fn a_stumble_is_searched_for_nearby_and_found() {
    let mut r = mapped_room();
    let n_before = r.events.len();
    let here = r.robot.truth;
    let mut steps = vec![Step::Stumble {
        by: Pose2::new(0.15, -0.10, 0.5),
    }];
    let after = here.compose(Pose2::new(0.15, -0.10, 0.5));
    steps.extend(wander([after.x, after.y]));
    let Run {
        mapper,
        robot,
        events,
    } = &mut r;
    robot.run(&steps, &mut |o| {
        match o {
            Out::State(s) => mapper.on_state(s),
            Out::Depth(f) => mapper.on_depth(f),
        }
        events.extend(mapper.take_events());
    });
    let after = &r.events[n_before..];
    // A bump, not a loss: the ground-truth set showed brief pick-ups landing within ~40 cm, and
    // going lost over one asked for a relocalization the narrow ToF rarely gets. The mapper stays
    // on track and matches the next stop in a wider window.
    assert!(
        after.iter().any(|e| matches!(e, Event::Bumped { .. })),
        "a third of a second in the air was not taken for a bump"
    );
    // The pick-up's start is reported as a carry — its length is not known yet — and the
    // put-down turns it into a bump; what must not happen is a search.
    assert!(
        !after.iter().any(|e| matches!(e, Event::Searched { .. })),
        "a bump sent it searching"
    );
    let (e, a) = err(
        r.mapper.pose().expect("tracking after the bump"),
        r.robot.truth,
    );
    eprintln!("after the bump and a wander: {e:.3} m {a:.1}° off");
    assert!(e < RELOC_M && a < 4.5, "{e:.3} m {a:.1}°");
}

#[test]
#[ignore]
fn debug_stumble_without_drift() {
    let drift = if std::env::var("DRIFT").is_ok() {
        realistic_drift()
    } else {
        Drift::NONE
    };
    let mut steps = first_stop();
    steps.extend(lap());
    let mut r = run(
        Mapper::new(MapperConfig::default()),
        Robot::new(living_room(), Pose2::new(1.0, 0.8, 0.0), drift),
        &steps,
    );
    let n0 = r.events.len();
    let after = r.robot.truth.compose(Pose2::new(0.15, -0.10, 0.5));
    let mut steps = vec![Step::Stumble {
        by: Pose2::new(0.15, -0.10, 0.5),
    }];
    steps.extend(wander([after.x, after.y]));
    let Run {
        mapper,
        robot,
        events,
    } = &mut r;
    robot.run(&steps, &mut |o| {
        match o {
            Out::State(s) => mapper.on_state(s),
            Out::Depth(f) => mapper.on_depth(f),
        }
        events.extend(mapper.take_events());
    });
    for e in &r.events[n0..] {
        match e {
            Event::Keyframe { id, .. } => {
                let kf = &r.mapper.keyframes()[*id as usize];
                let t = r.robot.truth_at(kf.t_start_ns).unwrap();
                let p = r.mapper.graph().nodes[*id as usize];
                eprintln!(
                    "kf {id} truth {:.2} {:.2} {:.1}° node {:.2} {:.2} {:.1}°",
                    t.x,
                    t.y,
                    t.yaw.to_degrees(),
                    p.x,
                    p.y,
                    p.yaw.to_degrees()
                );
            }
            other => eprintln!("{other:?}"),
        }
    }
    let (e, a) = err(r.mapper.pose().unwrap(), r.robot.truth);
    eprintln!("no drift: {e:.3} m {a:.1}°");
}

/// Runs `steps` on from where `r` is, and the events they produced.
fn continue_run(r: &mut Run, steps: &[Step]) -> usize {
    let n_before = r.events.len();
    let Run {
        mapper,
        robot,
        events,
    } = r;
    robot.run(steps, &mut |o| {
        match o {
            Out::State(s) => mapper.on_state(s),
            Out::Depth(f) => mapper.on_depth(f),
        }
        events.extend(mapper.take_events());
    });
    n_before
}

/// Sitting down and standing up where it was: lost for a moment, since it cannot know it was not
/// carried, and found again where it sat within a few stops. Judged against the pose the mapper
/// itself held before the sit — the robot did not move, so the map must put it back there, whatever
/// error the map carries against the world at that spot. Within a few centimetres rather than
/// exactly: the spot is the map's origin and the lap's last stop at once, two stops that disagree
/// by about that much, and the join is matched against both.
#[test]
fn a_robot_that_sat_and_stood_where_it_was_resumes_there() {
    let mut r = mapped_room();
    let here = r.robot.truth;
    let before = r.mapper.pose().expect("tracking before the sit");
    let mut steps = vec![Step::Sit {
        secs: 6.0,
        to: None,
    }];
    steps.extend(wander([here.x, here.y]));
    let n_before = continue_run(&mut r, &steps);
    let after = &r.events[n_before..];
    assert!(
        after.iter().any(|e| matches!(
            e,
            Event::Lost {
                cause: maploc::mapper::LostCause::Sat
            }
        )),
        "standing up did not end the chain"
    );
    for e in after {
        if let Event::Searched { scope, outcome, .. } = e {
            eprintln!("search ({scope}): {outcome}");
        }
    }
    let n = relocalized_after(after).expect("never found itself after sitting");
    // The first stop after standing is on the spot it sat.
    let first = after
        .iter()
        .find_map(|e| match e {
            Event::Keyframe { id, .. } => Some(*id as usize),
            _ => None,
        })
        .unwrap();
    let (e, a) = err(r.mapper.graph().nodes[first], before);
    eprintln!("relocalized after {n} stops; the spot it sat is {e:.3} m {a:.1}° from where it was");
    assert!(n <= 3, "an unmoved robot took {n} stops");
    // 10 cm since the simulated ToF reports axial range from a sensor tilted 3° off its
    // kinematics, as the real one measured: 9 cm here, 6 cm on the ground-truth session.
    assert!(e < 0.10 && a < 2.0, "{e:.3} m {a:.1}°");
}

/// The field test of 2026-10-14: sat down, carried to another part of the room it had mapped,
/// stood up. The pick-up detector never fired — it does not watch a seated robot — and the first
/// cut kept tracking from where it sat. The sit is the marker: it must end up at the new place.
#[test]
fn a_robot_carried_while_seated_finds_where_it_was_put_down() {
    let mut r = mapped_room();
    let to = Pose2::new(2.6, 1.0, 2.2);
    assert!(
        r.robot.truth.dist(to) > 1.0,
        "the carry must go somewhere else"
    );
    let mut steps = vec![Step::Sit {
        secs: 6.0,
        to: Some(to),
    }];
    steps.extend(wander([to.x, to.y]));
    steps.extend(wander([to.x + 0.3, to.y + 0.3]));
    let n_before = continue_run(&mut r, &steps);
    let after = &r.events[n_before..];
    assert!(
        after.iter().any(|e| matches!(
            e,
            Event::Lost {
                cause: maploc::mapper::LostCause::Sat
            }
        )),
        "the seated carry went unnoticed"
    );
    for e in after {
        if let Event::Searched { scope, outcome, .. } = e {
            eprintln!("search ({scope}): {outcome}");
        }
    }
    let n = relocalized_after(after).expect("never found itself after a seated carry");
    let pose = r.mapper.pose().expect("tracking at the end");
    let (e, a) = err(pose, r.robot.truth);
    eprintln!("relocalized after {n} stops, error {e:.3} m {a:.1}°");
    assert!(e < RELOC_M && a < RELOC_DEG, "{e:.3} m {a:.1}°");
}

#[test]
fn lapping_one_room_the_map_stops_growing() {
    // Eight laps of the same room: the later ones are stops at places the map already has twice.
    // They must not each become a keyframe, and the robot must still know where it is.
    let mut steps = first_stop();
    for _ in 0..8 {
        steps.extend(lap());
    }
    let r = run(Mapper::new(MapperConfig::default()), start(), &steps);
    let kfs = r
        .events
        .iter()
        .filter(|e| matches!(e, Event::Keyframe { .. }))
        .count();
    let covered = r
        .events
        .iter()
        .filter(|e| matches!(e, Event::Covered { .. }))
        .count();
    let (e, a) = err(r.mapper.pose().expect("tracking at the end"), r.robot.truth);
    let (e_odo, _) = err(r.robot.odom, r.robot.truth);
    eprintln!(
        "{} stops: {kfs} keyframes, {covered} covered; error {e:.3} m {a:.1}°, odometry {e_odo:.3} m",
        kfs + covered
    );
    assert!(
        covered * 3 > kfs + covered,
        "only {covered} of {} stops covered",
        kfs + covered
    );
    assert!(e < 0.10 && a < 3.0, "{e:.3} m {a:.1}°");
}

#[test]
fn a_map_of_one_stop_and_a_sit_starts_over_instead_of_staying_lost() {
    // Measured on the robot: the map wiped, one thin stop, a sit — and every stop after it was
    // searched for in that one stop, refused, and kept apart: the map never grew.
    let mut steps = first_stop();
    steps.push(Step::Sit {
        secs: 3.0,
        to: None,
    });
    steps.extend(lap());
    let r = run(Mapper::new(MapperConfig::default()), start(), &steps);
    assert!(
        r.events
            .iter()
            .any(|e| matches!(e, Event::MapRestarted { .. })),
        "the one-stop map was searched for, not restarted"
    );
    assert!(r.mapper.lost().is_none(), "still lost at the end");
    let (in_map, islands) = r.mapper.counts();
    assert!(
        in_map > 5 && islands == 0,
        "{in_map} in the map, {islands} apart"
    );
}

/// The widest keyframe of a run, degrees of the circle its obstacles cover.
fn widest_span(r: &Run) -> f64 {
    r.mapper
        .keyframes()
        .iter()
        .map(|k| k.span_rad.to_degrees())
        .fold(0.0, f64::max)
}

#[test]
fn a_turn_on_the_spot_widens_the_stop_when_moving_frames_are_used() {
    // Stand, turn right round on the spot, stand, walk off. A stop's own frames see the 45° ahead
    // (no sweep here); the turn swings that keyhole through the whole room.
    let steps = [
        Step::Stop {
            secs: 3.0,
            sweep: false,
        },
        Step::Spin {
            by: 2.0 * std::f64::consts::PI,
        },
        Step::Stop {
            secs: 3.0,
            sweep: false,
        },
        Step::Walk { to: [2.0, 0.8] },
        Step::Stop {
            secs: 3.0,
            sweep: false,
        },
    ];
    let robot = || Robot::new(living_room(), Pose2::new(1.0, 0.8, 0.0), Drift::NONE);
    let plain = run(Mapper::new(MapperConfig::default()), robot(), &steps);
    let mut cfg = MapperConfig::default();
    cfg.motion.enabled = true;
    let moving = run(Mapper::new(cfg), robot(), &steps);
    let (a, b) = (widest_span(&plain), widest_span(&moving));
    eprintln!("widest stop: {a:.0}° standing only, {b:.0}° with the turn's frames");
    assert!(a <= 120.0, "a stop without a sweep saw {a:.0}°");
    assert!(b >= 200.0, "the turn's frames only widened it to {b:.0}°");
    // The standing stops either side of the turn are one stop: the robot never left the spot.
    assert!(moving.mapper.keyframes().len() < plain.mapper.keyframes().len());
}

#[test]
fn moving_frames_off_changes_nothing() {
    // The default must stay the mapper upstream benches: same keyframes, same poses.
    let mut steps = first_stop();
    steps.extend(lap());
    let a = run(Mapper::new(MapperConfig::default()), start(), &steps);
    let mut cfg = MapperConfig::default();
    cfg.motion.radius_m = 0.5;
    cfg.motion.max_lead_s = 60.0;
    let b = run(Mapper::new(cfg), start(), &steps);
    assert_eq!(a.mapper.keyframes(), b.mapper.keyframes());
    assert_eq!(a.mapper.graph().nodes, b.mapper.graph().nodes);
}

#[test]
fn odometry_that_skids_is_put_right_by_its_calibration() {
    // Odometry reading 10 % short and missing a drift to the right, as feet that skid give it.
    let skid = Drift {
        scale: -0.10,
        slip_per_m: 0.08,
        yaw_bias: 0.0,
        yaw_scale: 0.0,
    };
    let steps = [
        Step::Stop {
            secs: 2.0,
            sweep: false,
        },
        Step::Walk { to: [3.0, 0.8] },
    ];
    let robot = || Robot::new(World::default(), Pose2::new(1.0, 0.8, 0.0), skid);
    let raw = run(Mapper::new(MapperConfig::default()), robot(), &steps);
    let mut cfg = MapperConfig::default();
    cfg.odom_cal.forward_scale = 1.0 / 0.9;
    cfg.odom_cal.crab_per_m = -0.08 / 0.9;
    let cal = run(Mapper::new(cfg), robot(), &steps);
    let e_raw = raw.mapper.pose().expect("tracking").dist(raw.robot.truth);
    let e_cal = cal.mapper.pose().expect("tracking").dist(cal.robot.truth);
    eprintln!("after 2 m: {e_raw:.3} m off uncalibrated, {e_cal:.3} m calibrated");
    assert!(e_raw > 0.2, "the skid should show: {e_raw:.3}");
    assert!(e_cal < 0.01, "calibrated odometry ended {e_cal:.3} m off");
}

#[test]
fn a_limit_that_grows_with_the_walk_believes_a_match_after_a_long_skid() {
    // Odometry 20 % short: after 0.8 m everything ahead is 16 cm nearer than predicted — past the
    // fixed 10 cm limit, inside one that grows 15 cm for every metre walked. Each stop turns right
    // round on the spot with the frames of the turn kept, so both see the whole room and the
    // match is right.
    let skid = Drift {
        scale: -0.20,
        slip_per_m: 0.0,
        yaw_bias: 0.0,
        yaw_scale: 0.0,
    };
    let look = Step::Stop {
        secs: 6.0,
        sweep: true,
    };
    let spin = Step::Spin {
        by: 2.0 * std::f64::consts::PI,
    };
    let steps = [
        look,
        spin,
        look,
        Step::Walk { to: [1.8, 0.8] },
        look,
        spin,
        look,
        Step::Walk { to: [2.4, 1.2] },
    ];
    let go = |per_m: f64| {
        let robot = Robot::new(living_room(), Pose2::new(1.0, 0.8, 0.0), skid);
        let mut cfg = MapperConfig::default();
        cfg.motion.enabled = true;
        cfg.track_correction_per_m = per_m;
        run(Mapper::new(cfg), robot, &steps)
    };
    let the_match = |r: &Run| {
        r.events
            .iter()
            .rev()
            .find_map(|e| match e {
                Event::Keyframe { matched, .. } | Event::Covered { matched, .. } => matched.clone(),
                _ => None,
            })
            .expect("the second stop was matched")
    };
    let (fixed, grows) = (go(0.0), go(0.15));
    let (f, g) = (the_match(&fixed), the_match(&grows));
    eprintln!(
        "after the walk: the match wants {:+.3} m along; fixed limit believes it: {}, growing limit: {}",
        f.correction.x, f.accepted, g.accepted
    );
    assert!(f.rank == 3 && f.correction.x > 0.12, "{f:?}");
    assert!(!f.accepted, "the fixed limit should refuse it");
    assert!(g.accepted, "the growing limit should believe it");
    let (e_fixed, e_grows) = (
        fixed
            .mapper
            .pose()
            .expect("tracking")
            .dist(fixed.robot.truth),
        grows
            .mapper
            .pose()
            .expect("tracking")
            .dist(grows.robot.truth),
    );
    eprintln!("pose error at the end: {e_fixed:.3} m fixed, {e_grows:.3} m growing");
    // The walk off after the stop skids too; what the believed match took out is the first one.
    assert!(e_grows < e_fixed - 0.08, "{e_grows:.3} vs {e_fixed:.3}");
}

fn occupied_in(g: &maploc::grid::OccupancyGrid, x0: f64, y0: f64, x1: f64, y1: f64) -> usize {
    let mut n = 0;
    for j in 0..g.h {
        for i in 0..g.w {
            let (x, y) = (
                g.origin[0] + (i as f64 + 0.5) * g.res,
                g.origin[1] + (j as f64 + 0.5) * g.res,
            );
            n += usize::from(
                (x0..=x1).contains(&x)
                    && (y0..=y1).contains(&y)
                    && g.cells[j * g.w + i] == maploc::grid::Cell::Occupied,
            );
        }
    }
    n
}

/// A brain that walks a planned route goes round a thing between two stops, and the line between
/// the stops runs through it. Drawn as floor the duck walked on, as the mapper always drew it,
/// the line wipes the thing off the map both stops saw; asked that the walk was near enough
/// straight, it does not.
#[test]
fn a_walk_round_a_thing_is_not_drawn_through_it() {
    let room = || World::room(4.0, 3.0).with(Prism::rect(1.9, 1.3, 2.1, 1.5, 0.0, 0.3));
    let look = Step::Stop {
        secs: 4.0,
        sweep: true,
    };
    let steps = [
        look,
        Step::Walk { to: [2.0, 0.7] },
        Step::Walk { to: [3.0, 1.4] },
        Step::Turn {
            yaw: std::f64::consts::PI,
        },
        look,
        // A stop is closed by walking off from it.
        Step::Walk { to: [3.2, 1.4] },
    ];
    let mapped = |walked_straight: f64| {
        let cfg = MapperConfig {
            walked_straight,
            ..MapperConfig::default()
        };
        let robot = Robot::new(room(), Pose2::new(1.0, 1.4, 0.0), realistic_drift());
        let r = run(Mapper::new(cfg), robot, &steps);
        let g = r.mapper.grid(0.05).unwrap();
        occupied_in(&g, 1.85, 1.3, 2.15, 1.5)
    };
    let (as_it_was, now) = (mapped(0.0), mapped(1.1));
    eprintln!("cells of the thing on the line: {as_it_was} as it was, {now} now");
    assert!(now >= 5, "the thing was wiped off the map ({now} cells)");
    assert!(
        as_it_was + 2 < now,
        "the phenomenon: the line wipes it ({as_it_was} cells left)"
    );

    // A straight walk is still drawn: the floor between two stops with nothing to go round.
    let straight = [
        look,
        Step::Walk { to: [1.0, 2.4] },
        look,
        Step::Walk { to: [1.2, 2.4] },
    ];
    let cfg = MapperConfig {
        walked_straight: 1.1,
        ..MapperConfig::default()
    };
    let robot = Robot::new(
        room(),
        Pose2::new(1.0, 1.4, std::f64::consts::FRAC_PI_2),
        realistic_drift(),
    );
    let r = run(Mapper::new(cfg), robot, &straight);
    let g = r.mapper.grid(0.05).unwrap();
    let cell = |x: f64, y: f64| {
        g.cells[((y - g.origin[1]) / g.res) as usize * g.w + ((x - g.origin[0]) / g.res) as usize]
    };
    assert_eq!(cell(1.0, 1.9), maploc::grid::Cell::Free);
}

/// A couch on legs, its body from 13 cm up.
fn couch_room() -> World {
    let (x0, y0, x1, y1, l) = (1.5, 2.0, 2.7, 2.6, 0.05);
    World::room(4.0, 3.0)
        .with(Prism::rect(x0, y0, x1, y1, 0.13, 0.5))
        .with(Prism::rect(x0, y0, x0 + l, y0 + l, 0.0, 0.13))
        .with(Prism::rect(x1 - l, y0, x1, y0 + l, 0.0, 0.13))
        .with(Prism::rect(x0, y1 - l, x0 + l, y1, 0.0, 0.13))
        .with(Prism::rect(x1 - l, y1 - l, x1, y1, 0.0, 0.13))
}

/// Telling tall from low draws the couch whole and nothing that is not there. (That the floor
/// seen under it no longer votes it off the map is `keyframe`'s and `grid`'s own tests: this
/// room's stops are placed too well, and all see the couch's body, for the vote to be lost here
/// as it was on the robot.)
#[test]
fn a_couch_on_legs_is_drawn_whole_and_the_floor_before_it_is_clear() {
    let look = Step::Stop {
        secs: 4.0,
        sweep: true,
    };
    let north = Step::Turn {
        yaw: std::f64::consts::FRAC_PI_2,
    };
    let mut steps = vec![look];
    for to in [
        [1.6, 0.6],
        [2.2, 0.6],
        [2.8, 0.7],
        [2.5, 1.2],
        [2.0, 1.4],
        [1.5, 1.2],
        [1.2, 0.8],
        [2.0, 0.9],
    ] {
        steps.extend([Step::Walk { to }, north, look]);
    }
    // A stop is closed by walking off from it.
    steps.push(Step::Walk { to: [2.0, 0.6] });
    let mut cfg = MapperConfig::default();
    cfg.project.tall_m = 0.15;
    let robot = Robot::new(
        couch_room(),
        Pose2::new(1.0, 0.6, std::f64::consts::FRAC_PI_2),
        realistic_drift(),
    );
    let r = run(Mapper::new(cfg), robot, &steps);
    let g = r.mapper.grid(0.05).unwrap();
    // The front of the body, between the legs, with 10 cm of slack for the map's own error:
    // how many of its twenty 5 cm columns have a wall in them.
    let front = (0..20)
        .filter(|k| {
            let x = 1.6 + 0.05 * f64::from(*k);
            occupied_in(&g, x, 1.9, x + 0.05, 2.15) > 0
        })
        .count();
    let before_it = occupied_in(&g, 1.2, 0.8, 3.0, 1.75);
    eprintln!(
        "columns of the couch's front with a wall: {front}; walls on the floor before it: {before_it}"
    );
    assert!(front >= 16, "the couch has gaps: {front} of 20 columns");
    assert_eq!(before_it, 0, "walls where there is open floor");
    assert!(
        r.mapper
            .session()
            .keyframes
            .iter()
            .any(|k| !k.tall.is_empty()),
        "no stop said what was tall"
    );
}

/// A room mapped with an odometry that tells the truth, then a lap with one that reads long, as
/// Dukki's does: each time the robot arrives somewhere, before it has stood and looked, how far
/// from where it really is does the mapper have it?
fn arrival_errors(walk: bool) -> (Vec<f64>, Vec<Event>) {
    let mut cfg = MapperConfig {
        track_correction_per_m: 0.10,
        track_max_correction_rad: 5f64.to_radians(),
        ..MapperConfig::default()
    };
    cfg.walk.enabled = walk;
    let mut steps = first_stop();
    steps.extend(lap());
    let mut r = run(
        Mapper::new(cfg),
        Robot::new(living_room(), Pose2::new(1.0, 0.8, 0.0), Drift::NONE),
        &steps,
    );
    r.robot.drift = Drift {
        scale: 0.12,
        ..realistic_drift()
    };
    let from = r.events.len();
    let mut errs = Vec::new();
    for s in lap() {
        continue_run(&mut r, std::slice::from_ref(&s));
        if matches!(s, Step::Walk { .. }) {
            let pose = r.mapper.pose().expect("tracking");
            errs.push(pose.dist(r.robot.truth));
        }
    }
    (errs, r.events.split_off(from))
}

#[test]
fn with_the_walk_filter_it_knows_where_it_is_on_arriving() {
    let (carried, _) = arrival_errors(false);
    let (walked, events) = arrival_errors(true);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let used = count(&events, |e| matches!(e, Event::Walked { used: true, .. }));
    let refused = count(&events, |e| matches!(e, Event::Walked { used: false, .. }));
    eprintln!(
        "on arriving, {} times: odometry from the last stop {:.3} m off on average (worst {:.3}), the walk filter {:.3} m (worst {:.3}); taken at {used} stops, not trusted at {refused}",
        carried.len(),
        mean(&carried),
        carried.iter().fold(0.0f64, |a, &b| a.max(b)),
        mean(&walked),
        walked.iter().fold(0.0f64, |a, &b| a.max(b)),
    );
    assert!(
        used >= 12 && refused <= 2,
        "taken {used}, not trusted {refused}"
    );
    assert!(
        mean(&walked) < 0.6 * mean(&carried),
        "the filter {:.3} m, odometry {:.3} m",
        mean(&walked),
        mean(&carried)
    );
}
