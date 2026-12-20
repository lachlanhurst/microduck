//! Where the things the duck has seen are (`--remember`): each of `mediad`'s findings put on the
//! map, and kept.
//!
//! [`crate::sight`] hears what the detector found in each look, each thing with the camera rays
//! of its box's centre and foot. Here a finding becomes a place:
//!
//! - A thing that **stands on the floor** (a person, a dog, a chair) is where the ray of its foot
//!   meets the floor, by the head's joints and the trunk's measured gravity and height: the same
//!   projection `robotd`'s follower walks after.
//! - A thing that **does not** (a television, a cup on a table) has no foot on the floor, and a
//!   box alone gives no distance. It is put at the first wall `mapd`'s grid has along its
//!   bearing: the cabinet or the table it is on. Where the map has no wall that way yet, it is
//!   not placed.
//!
//! Places are in the map's frame, so they are taken only while the duck knows where it is. The
//! [`Memory`] joins a finding to a thing of the same name near it, counts the sightings, and
//! forgets: a thing seen once and never again within a minute was most likely the detector's
//! mistake, and a thing that moves about (a person, a cat) is dropped a few minutes after it was
//! last seen. What is left goes to the status socket for the dashboard's map, and to a file, so
//! the next session knows the room.
//!
//! Pure, but for [`Eye::of`]'s kinematics: `main.rs` owns the sockets and the clock.

use serde::{Deserialize, Serialize};

use crate::map::{self, Grid, Se2};
use crate::obstacle::Sample;

/// How findings are joined and forgotten.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// A finding this near a thing of the same name is that thing, metres…
    pub same_m: f64,
    /// …and this much more for each metre it was seen from: a place from far off is a rough one.
    pub same_per_m: f64,
    /// Nothing is placed further from the camera than this.
    pub max_range_m: f64,
    /// Sightings before a thing is shown or spoken of as remembered.
    pub min_seen: u32,
    /// A thing seen fewer times than that is dropped this long after its last sighting, seconds.
    pub doubt_s: f64,
    /// A thing that moves about is dropped this long after its last sighting, seconds.
    pub movable_s: f64,
    /// Seen again after this long away, a remembered thing is "still there", seconds.
    pub again_s: f64,
    /// The most things kept.
    pub most: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            same_m: 0.7,
            same_per_m: 0.2,
            max_range_m: 4.0,
            min_seen: 2,
            doubt_s: 60.0,
            movable_s: 300.0,
            again_s: 120.0,
            most: 200,
        }
    }
}

/// Things that are not on the floor where their box ends: on a table, a shelf or a wall.
const RAISED: [&str; 8] = [
    "tv", "laptop", "book", "bottle", "cup", "clock", "vase", "remote",
];
/// Things that are somewhere else the next time.
const MOVES: [&str; 5] = ["person", "cat", "dog", "bird", "sports ball"];

pub fn stands_on_floor(label: &str) -> bool {
    !RAISED.contains(&label)
}

pub fn moves(label: &str) -> bool {
    MOVES.contains(&label)
}

/// One thing a look found, as `mediad` sends it (`SeenObject`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sighting {
    pub label: String,
    pub score: f32,
    /// The box centre's direction, a cv2 ray `[x, y, 1]` of the camera upright.
    pub ray: [f64; 2],
    /// The middle of the box's bottom edge, the same way.
    pub foot_ray: [f64; 2],
    /// The box runs off the bottom of the picture: the foot is nearer than `foot_ray` lands.
    pub clipped: bool,
}

/// The camera at the instant of a look, levelled, in odometry's frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eye {
    /// Where it is over the floor, and how high.
    pub at: [f64; 2],
    pub height: f64,
    /// The camera's cv2 axes in a frame with x and y level along odometry's and z up: rows.
    axes: [[f64; 3]; 3],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl Eye {
    /// From the head's joints and the trunk's gravity, height and odometry at `at`.
    pub fn of(fk: &kinematics::head::HeadFk, at: &Sample) -> Option<Self> {
        let camera = fk.camera_in_trunk_cv2(at.head);
        let trunk_height = at
            .trunk_height_m
            .unwrap_or_else(|| kinematics::Model::alpha().trunk_height_m());
        Self::from_parts(
            camera.pos,
            [
                camera.quat.rotate([1.0, 0.0, 0.0]),
                camera.quat.rotate([0.0, 1.0, 0.0]),
                camera.quat.rotate([0.0, 0.0, 1.0]),
            ],
            at.gravity,
            trunk_height,
            at.pose,
        )
    }

    /// `pos` and `cv2` (the camera's x, y and z axes) in the trunk frame; `gravity` in it too.
    fn from_parts(
        pos: [f64; 3],
        cv2: [[f64; 3]; 3],
        gravity: [f64; 3],
        trunk_height: f64,
        pose: [f64; 3],
    ) -> Option<Self> {
        let g = dot(gravity, gravity).sqrt();
        if g < 1e-6 {
            return None;
        }
        let up = [-gravity[0] / g, -gravity[1] / g, -gravity[2] / g];
        // Level axes in the trunk's frame: ahead is the trunk's x with its tilt taken out.
        let ahead = [1.0 - up[0] * up[0], -up[0] * up[1], -up[0] * up[2]];
        let n = dot(ahead, ahead).sqrt();
        if n < 1e-6 {
            return None;
        }
        let ahead = [ahead[0] / n, ahead[1] / n, ahead[2] / n];
        let left = cross(up, ahead);
        let (s, c) = pose[2].sin_cos();
        // A trunk-frame vector in the level frame turned to odometry's heading.
        let level = |v: [f64; 3]| {
            let (a, l) = (dot(v, ahead), dot(v, left));
            [c * a - s * l, s * a + c * l, dot(v, up)]
        };
        let p = level(pos);
        let (x, y, z) = (level(cv2[0]), level(cv2[1]), level(cv2[2]));
        Some(Self {
            at: [pose[0] + p[0], pose[1] + p[1]],
            height: trunk_height + p[2],
            // Rows, so that `axes · ray` is the ray in the level frame.
            axes: [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]],
        })
    }

    fn direction(&self, ray: [f64; 2]) -> [f64; 3] {
        let r = [ray[0], ray[1], 1.0];
        [
            dot(self.axes[0], r),
            dot(self.axes[1], r),
            dot(self.axes[2], r),
        ]
    }

    /// Which way a ray points over the floor, as a heading in odometry's frame. `None` for one
    /// that points straight up or down.
    pub fn bearing(&self, ray: [f64; 2]) -> Option<f64> {
        let d = self.direction(ray);
        (d[0].hypot(d[1]) > 1e-6).then(|| d[1].atan2(d[0]))
    }

    /// Where a ray meets the floor, in odometry's frame, and how far from the camera that is
    /// over the floor. `None` for a ray that does not come down within `max_range_m`.
    pub fn on_floor(&self, ray: [f64; 2], max_range_m: f64) -> Option<([f64; 2], f64)> {
        let d = self.direction(ray);
        if self.height <= 0.02 || d[2] >= -1e-3 {
            return None;
        }
        let t = self.height / -d[2];
        let range = t * d[0].hypot(d[1]);
        (range <= max_range_m).then(|| ([self.at[0] + t * d[0], self.at[1] + t * d[1]], range))
    }
}

/// How far a thing that stands on the floor is from the camera, over the floor, from where
/// the foot of its box meets it. No map is needed, so this is known to a duck that is lost
/// in its map. For a box that runs off the bottom of the picture it is the most it can be.
/// `None` for a thing that hangs or stands on something, and for a foot at or above the
/// horizon.
pub fn floor_range(seen: &Sighting, eye: &Eye, options: &Options) -> Option<f64> {
    if !stands_on_floor(&seen.label) {
        return None;
    }
    eye.on_floor(seen.foot_ray, options.max_range_m)
        .map(|(_, range)| range)
}

/// What a place was taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    /// The foot of its box on the floor.
    Feet,
    /// The first wall the map has along its bearing.
    Map,
}

/// A finding on the map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub at: [f64; 2],
    /// How far from the camera, over the floor.
    pub range_m: f64,
    pub by: By,
}

/// Put one finding on the map. `to_map` carries odometry's frame into the map's; `grid` is
/// `mapd`'s, in the map's frame.
pub fn place(
    seen: &Sighting,
    eye: &Eye,
    to_map: Se2,
    grid: Option<&Grid>,
    options: &Options,
) -> Option<Placed> {
    let eye_map = map::apply(to_map, eye.at);
    let wall = || {
        let bearing = eye.bearing(seen.ray)? + to_map[2];
        let range = grid?.first_wall(eye_map, bearing, options.max_range_m)?;
        Some(Placed {
            at: [
                eye_map[0] + range * bearing.cos(),
                eye_map[1] + range * bearing.sin(),
            ],
            range_m: range,
            by: By::Map,
        })
    };
    if !stands_on_floor(&seen.label) {
        return wall();
    }
    let feet = eye
        .on_floor(seen.foot_ray, options.max_range_m)
        .map(|(at, range)| Placed {
            at: map::apply(to_map, at),
            range_m: range,
            by: By::Feet,
        });
    match feet {
        // The whole thing is in the picture: its foot is where it stands.
        Some(feet) if !seen.clipped => Some(feet),
        // Its foot is below the picture, so it is nearer than that: the map may know how near.
        Some(feet) => Some(match wall() {
            Some(wall) if wall.range_m < feet.range_m => wall,
            _ => feet,
        }),
        None => wall(),
    }
}

/// One thing, remembered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Thing {
    pub label: String,
    /// In the map's frame.
    pub at: [f64; 2],
    /// Looks it has been found in.
    pub seen: u32,
    /// The best score it has had.
    pub score: f32,
    /// When it was first and last seen, seconds since the epoch.
    pub first_s: f64,
    pub last_s: f64,
    /// Looks it has been found in this time round: one after another, none more than
    /// [`SIGHTING_GAP_S`] after the last. And the best score among those.
    #[serde(default)]
    pub run: u32,
    #[serde(default)]
    pub run_score: f32,
    /// How much its place is worth against a new sighting's.
    weight: f64,
}

/// Looks further apart than this are not the same sighting, seconds. A few looks a second are
/// asked for, so this forgives one or two that missed.
pub const SIGHTING_GAP_S: f64 = 1.0;

impl Thing {
    /// Found in one more look, at `now_s`.
    fn found(&mut self, score: f32, now_s: f64) {
        if now_s - self.last_s > SIGHTING_GAP_S {
            self.run = 0;
            self.run_score = 0.0;
        }
        self.run += 1;
        self.run_score = self.run_score.max(score);
        self.seen += 1;
        self.score = self.score.max(score);
        self.last_s = now_s;
    }
}

/// What a finding was to the memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Met {
    /// Nothing of that name was known near there.
    New,
    /// A thing already in view a moment ago.
    Same,
    /// A remembered thing, where it was, after this long out of sight.
    Again { away_s: f64 },
    /// The one remembered thing of that name, somewhere else than it was.
    Moved { from: [f64; 2] },
}

/// What is kept on disk: the things, when, and how big the map was.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Saved {
    pub saved_at: f64,
    /// Stops in `mapd`'s map at the time: a map with far fewer is not that map.
    pub keyframes: u32,
    pub things: Vec<Thing>,
}

#[derive(Debug, Clone, Default)]
pub struct Memory {
    pub options: Options,
    things: Vec<Thing>,
}

impl Memory {
    pub fn new(options: Options) -> Self {
        Self {
            options,
            things: Vec::new(),
        }
    }

    /// A finding placed at `at` from `range_m` away, at `now_s` (seconds since the epoch).
    pub fn saw(&mut self, label: &str, at: [f64; 2], range_m: f64, score: f32, now_s: f64) -> Met {
        let o = self.options;
        let gate = o.same_m + o.same_per_m * range_m;
        let weight = 1.0 / range_m.max(0.3).powi(2);
        let nearest = self
            .things
            .iter_mut()
            .filter(|t| t.label == label)
            .map(|t| ((t.at[0] - at[0]).hypot(t.at[1] - at[1]), t))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((d, thing)) = nearest
            && d <= gate
        {
            let away_s = now_s - thing.last_s;
            let known = thing.seen >= o.min_seen;
            // A thing that moves about is where it was last seen; one that does not is where
            // its sightings agree it is, the near ones counting most.
            let least = if moves(label) { 0.5 } else { 0.1 };
            let alpha = (weight / (thing.weight + weight)).max(least);
            thing.at = [
                thing.at[0] + alpha * (at[0] - thing.at[0]),
                thing.at[1] + alpha * (at[1] - thing.at[1]),
            ];
            thing.weight = (thing.weight + weight).min(20.0);
            thing.found(score, now_s);
            return if known && away_s >= o.again_s {
                Met::Again { away_s }
            } else {
                Met::Same
            };
        }
        // Not where anything of that name was. One dog seen somewhere else is the dog, moved;
        // a chair seen somewhere else is another chair.
        if moves(label) {
            let mut known = self
                .things
                .iter_mut()
                .filter(|t| t.label == label && t.seen >= o.min_seen);
            if let (Some(thing), None) = (known.next(), known.next()) {
                let from = thing.at;
                thing.at = at;
                thing.weight = weight;
                thing.found(score, now_s);
                return Met::Moved { from };
            }
        }
        self.things.push(Thing {
            label: label.to_owned(),
            at,
            seen: 1,
            score,
            first_s: now_s,
            last_s: now_s,
            run: 1,
            run_score: score,
            weight,
        });
        Met::New
    }

    /// Forget what is not to be kept at `now_s`.
    pub fn tidy(&mut self, now_s: f64) {
        let o = self.options;
        self.things.retain(|t| {
            let away = now_s - t.last_s;
            !(t.seen < o.min_seen && away > o.doubt_s || moves(&t.label) && away > o.movable_s)
        });
        if self.things.len() > o.most {
            // The least seen go first, and of those the longest unseen.
            self.things
                .sort_by(|a, b| b.seen.cmp(&a.seen).then(b.last_s.total_cmp(&a.last_s)));
            self.things.truncate(o.most);
        }
    }

    /// The things seen often enough to be taken as there.
    pub fn known(&self) -> impl Iterator<Item = &Thing> {
        self.things
            .iter()
            .filter(|t| t.seen >= self.options.min_seen)
    }

    /// The thing taken as there that is `wanted`, seen within `fresh_s` of `now_s`, and nearest
    /// `from`: somebody to walk up to.
    pub fn newest_near(
        &self,
        wanted: impl Fn(&Thing) -> bool,
        from: [f64; 2],
        now_s: f64,
        fresh_s: f64,
    ) -> Option<&Thing> {
        self.known()
            .filter(|t| now_s - t.last_s <= fresh_s && wanted(t))
            .min_by(|a, b| {
                let d = |t: &Thing| (t.at[0] - from[0]).hypot(t.at[1] - from[1]);
                d(a).total_cmp(&d(b))
            })
    }

    /// The thing taken as there called `label` nearest `at`, no further from it than `within_m`.
    pub fn nearest(&self, label: &str, at: [f64; 2], within_m: f64) -> Option<&Thing> {
        self.known()
            .filter(|t| t.label == label)
            .map(|t| ((t.at[0] - at[0]).hypot(t.at[1] - at[1]), t))
            .filter(|(d, _)| *d <= within_m)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, t)| t)
    }

    /// The map is another map: nothing remembered is anywhere in it.
    pub fn clear(&mut self) {
        self.things.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.things.is_empty()
    }

    /// What to keep on disk.
    pub fn saved(&self, now_s: f64, keyframes: u32) -> Saved {
        Saved {
            saved_at: now_s,
            keyframes,
            things: self.known().cloned().collect(),
        }
    }

    /// Take up what an earlier session kept.
    pub fn restore(&mut self, saved: Saved, now_s: f64) {
        self.things = saved.things;
        self.tidy(now_s);
    }

    /// The status socket's `things`: what the dashboard draws on the map.
    pub fn status(&self, now_s: f64) -> serde_json::Value {
        serde_json::Value::Array(
            self.known()
                .map(|t| {
                    serde_json::json!({
                        "label": t.label,
                        "at": [round(t.at[0]), round(t.at[1])],
                        "seen": t.seen,
                        "score": (f64::from(t.score) * 100.0).round() / 100.0,
                        "age_s": (now_s - t.last_s).max(0.0).round(),
                        "moves": moves(&t.label),
                    })
                })
                .collect(),
        )
    }
}

fn round(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// A friend is offered to the brain when seen within this long, seconds: how lately is lately
/// enough to set off is the brain's to say.
const VISIT_SEEN_S: f64 = 10.0;
/// Looks somebody must have been found in, one after another ([`Thing::run`]), before the duck
/// walks up to them: one look that says person, after a person was about a minute ago, is not
/// somebody there now.
const VISIT_LOOKS: u32 = 3;
/// While a visit is on, the friend is whoever of that kind the memory has within this of where
/// the brain last had them, metres: a person walks faster than the camera's looks follow.
const VISIT_FOLLOW_M: f64 = 2.5;

/// Whom the duck walks up to and greets (`--greet`).
#[derive(Debug, Clone, PartialEq)]
pub struct Greeting {
    /// The detector's names for them.
    pub kinds: Vec<String>,
    /// A kind that has had a visit gets no other for this long, seconds.
    pub again_s: f64,
    /// The least score the detector must have given them in this sighting.
    pub min_score: f32,
}

/// `main.rs`'s side of a greeting: whom to offer the brain each tick, and whom it took. The
/// brain (`brain.rs`) decides whether and when to go; this decides who is worth going to.
#[derive(Debug)]
pub struct Visits {
    options: Greeting,
    /// The kind of friend the brain is on a visit to.
    visiting: Option<String>,
    /// The kind last offered while it was on none.
    offered: Option<String>,
    /// When each kind's last visit began.
    visited: std::collections::HashMap<String, std::time::Instant>,
}

impl Visits {
    pub fn new(options: Greeting) -> Self {
        Self {
            options,
            visiting: None,
            offered: None,
            visited: std::collections::HashMap::new(),
        }
    }

    /// Whom to offer the brain this tick, before its step. `on_visit` is where the brain last
    /// had whoever it is walking up to or greeting, `None` when it is on no visit; `here` is the
    /// duck, in the map.
    ///
    /// On a visit, the one being visited, wherever the memory now has them. Otherwise the
    /// nearest of a kind that is wanted and has had no visit lately, and surer than what earns
    /// a remark: a word about a person who is not there costs nothing, a walk across the room
    /// to nobody does.
    pub fn offer<'a>(
        &mut self,
        memory: &'a Memory,
        on_visit: Option<[f64; 2]>,
        here: [f64; 2],
        now_s: f64,
        tick: std::time::Instant,
    ) -> Option<&'a Thing> {
        if on_visit.is_none() {
            self.visiting = None;
        }
        if let (Some(label), Some(at)) = (self.visiting.as_deref(), on_visit) {
            return memory.nearest(label, at, VISIT_FOLLOW_M);
        }
        let again = std::time::Duration::from_secs_f64(self.options.again_s.max(0.0));
        let due = memory.newest_near(
            |thing| {
                thing.run >= VISIT_LOOKS
                    && thing.run_score >= self.options.min_score
                    && self.options.kinds.contains(&thing.label)
                    && self
                        .visited
                        .get(&thing.label)
                        .is_none_or(|at| tick.duration_since(*at) >= again)
            },
            here,
            now_s,
            VISIT_SEEN_S,
        );
        self.offered = due.map(|thing| thing.label.clone());
        due
    }

    /// After the brain's step: whether it is now on a visit. The kind of friend a visit has
    /// just begun with, the once; that kind then has had its visit.
    pub fn taken(&mut self, on_visit: bool, tick: std::time::Instant) -> Option<&str> {
        if !on_visit {
            self.visiting = None;
            return None;
        }
        if self.visiting.is_some() {
            return None;
        }
        self.visiting = self.offered.take();
        let who = self.visiting.as_deref()?;
        self.visited.insert(who.to_owned(), tick);
        Some(who)
    }

    /// The kind of friend the brain is on a visit to.
    pub fn who(&self) -> Option<&str> {
        self.visiting.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use duck_ipc_proto as proto;

    /// A camera 0.25 m up, 0.05 m ahead of the trunk's origin, looking level along the trunk's
    /// x: cv2's x is the trunk's right, y is down, z is ahead.
    fn level_eye(pose: [f64; 3], gravity: [f64; 3]) -> Eye {
        Eye::from_parts(
            [0.05, 0.0, 0.05],
            [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
            gravity,
            0.20,
            pose,
        )
        .expect("gravity is there")
    }

    fn near(a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
        (a[0] - b[0]).hypot(a[1] - b[1]) <= tol
    }

    fn sighting(label: &str, ray: [f64; 2], foot_ray: [f64; 2]) -> Sighting {
        Sighting {
            label: label.to_owned(),
            score: 0.8,
            ray,
            foot_ray,
            clipped: false,
        }
    }

    #[test]
    fn a_ray_that_looks_down_lands_on_the_floor_ahead() {
        let eye = level_eye([0.0, 0.0, 0.0], [0.0, 0.0, -9.81]);
        assert!((eye.height - 0.25).abs() < 1e-9);
        // 0.25 m up and a ray 0.25 down in one ahead: one metre from the camera.
        let (at, range) = eye.on_floor([0.0, 0.25], 4.0).expect("it comes down");
        assert!(near(at, [1.05, 0.0], 1e-9), "{at:?}");
        assert!((range - 1.0).abs() < 1e-9);
        // To the right in the picture is to the robot's right: negative y.
        let (at, _) = eye.on_floor([0.5, 0.25], 4.0).expect("it comes down");
        assert!(near(at, [1.05, -0.5], 1e-9), "{at:?}");
        // Level, and up: no floor that way. Far: not within reach.
        assert!(eye.on_floor([0.0, 0.0], 4.0).is_none());
        assert!(eye.on_floor([0.0, -0.3], 4.0).is_none());
        assert!(eye.on_floor([0.0, 0.05], 4.0).is_none());
    }

    #[test]
    fn how_far_a_thing_on_the_floor_is_needs_no_map() {
        let eye = level_eye([3.0, -2.0, 1.0], [0.0, 0.0, -9.81]);
        let options = Options::default();
        // A chair whose foot is 0.25 down in one ahead, from 0.25 m up: a metre off, wherever
        // the robot is and whichever way it faces.
        let chair = sighting("chair", [0.2, 0.0], [0.2, 0.25]);
        let range = floor_range(&chair, &eye, &options).expect("its foot is on the floor");
        assert!((range - 1.0 * 1.0f64.hypot(0.2)).abs() < 1e-9, "{range}");
        // A thing that hangs or stands on something has no foot on the floor to go by.
        let raised = RAISED[0];
        assert!(floor_range(&sighting(raised, [0.0, 0.0], [0.0, 0.25]), &eye, &options).is_none());
        // A foot at the horizon is no distance.
        assert!(floor_range(&sighting("chair", [0.0, -0.1], [0.0, 0.0]), &eye, &options).is_none());
    }

    #[test]
    fn the_place_turns_with_the_robot_and_levels_with_its_tilt() {
        // Facing odometry's +y, standing at (2, 1).
        let eye = level_eye([2.0, 1.0, std::f64::consts::FRAC_PI_2], [0.0, 0.0, -9.81]);
        let (at, _) = eye.on_floor([0.0, 0.25], 4.0).expect("it comes down");
        assert!(near(at, [2.0, 2.05], 1e-9), "{at:?}");
        assert!(
            (eye.bearing([0.0, 0.0]).expect("level") - std::f64::consts::FRAC_PI_2).abs() < 1e-9
        );

        // Trunk pitched 10° nose down: gravity leans toward the trunk's +x. A ray along the
        // camera's axis now looks 10° down, and lands where that says.
        let tilt = 10f64.to_radians();
        let eye = level_eye(
            [0.0, 0.0, 0.0],
            [9.81 * tilt.sin(), 0.0, -9.81 * tilt.cos()],
        );
        let (_, range) = eye.on_floor([0.0, 0.0], 4.0).expect("it looks down now");
        assert!((range - eye.height / tilt.tan()).abs() < 1e-6, "{range}");
    }

    #[test]
    fn the_robot_s_own_head_looks_where_the_picture_says() {
        // The real head chain, joints at zero, standing level: the bottom of the picture is the
        // floor ahead, its right is the robot's right, and the camera is in the head.
        let fk = kinematics::head::HeadFk::alpha();
        let at = Sample {
            t_ns: 0,
            head: [0.0; 4],
            gravity: [0.0, 0.0, -9.81],
            trunk_height_m: None,
            pose: [0.0; 3],
        };
        let eye = Eye::of(&fk, &at).expect("gravity is there");
        assert!(eye.height > 0.1 && eye.height < 0.5, "{}", eye.height);
        let (ahead, range) = eye.on_floor([0.0, 0.3], 4.0).expect("it comes down");
        assert!(ahead[0] > 0.2 && ahead[1].abs() < 0.1, "{ahead:?}");
        assert!(range > 0.2 && range < 2.5, "{range}");
        let (right, _) = eye.on_floor([0.3, 0.3], 4.0).expect("it comes down");
        assert!(right[1] < ahead[1] - 0.05, "{right:?} against {ahead:?}");
        // The head turned to the left looks to the left.
        let turned = Sample {
            head: [0.0, 0.0, 0.5, 0.0],
            ..at
        };
        let bearing = Eye::of(&fk, &turned)
            .and_then(|e| e.bearing([0.0, 0.0]))
            .expect("level");
        assert!((bearing - 0.5).abs() < 0.05, "{bearing}");
        eprintln!(
            "eye {:.3} m up, the picture's [0, 0.3] is {range:.2} m off",
            eye.height
        );
    }

    /// A map 4 m square with a wall along x = 3.
    fn walled() -> Grid {
        let (w, h) = (80usize, 80usize);
        let mut cells = vec![b'.'; w * h];
        for j in 0..h {
            cells[j * w + 60] = b'#';
        }
        Grid::of(&proto::MapGridResult {
            res_m: 0.05,
            origin: [0.0, 0.0],
            width: w as u32,
            height: h as u32,
            cells: String::from_utf8(cells).expect("ascii"),
            ..Default::default()
        })
        .expect("a grid")
    }

    #[test]
    fn a_dog_is_where_its_feet_are_and_a_television_is_at_the_wall_behind_it() {
        let o = Options::default();
        let grid = walled();
        let eye = level_eye([1.0, 2.0, 0.0], [0.0, 0.0, -9.81]);
        let dog = sighting("dog", [0.0, 0.1], [0.0, 0.25]);
        let placed = place(&dog, &eye, map::IDENTITY, Some(&grid), &o).expect("placed");
        assert_eq!(placed.by, By::Feet);
        assert!(near(placed.at, [2.05, 2.0], 1e-6), "{:?}", placed.at);

        // The television's box ends well above the floor: its "foot" would land far too near or
        // nowhere. It goes on the wall the map has that way.
        let tv = sighting("tv", [0.0, -0.1], [0.0, 0.0]);
        let placed = place(&tv, &eye, map::IDENTITY, Some(&grid), &o).expect("placed");
        assert_eq!(placed.by, By::Map);
        assert!((placed.at[0] - 3.0).abs() < 0.08, "{:?}", placed.at);
        // With no map there is nowhere to put it.
        assert!(place(&tv, &eye, map::IDENTITY, None, &o).is_none());

        // A person whose feet are below the picture is no further than the wall behind them.
        let mut person = sighting("person", [0.0, -0.2], [0.0, 0.07]);
        person.clipped = true;
        let placed = place(&person, &eye, map::IDENTITY, Some(&grid), &o).expect("placed");
        assert_eq!(placed.by, By::Map);
        person.foot_ray = [0.0, 0.5];
        let placed = place(&person, &eye, map::IDENTITY, Some(&grid), &o).expect("placed");
        assert_eq!(placed.by, By::Feet);

        // The map's frame is not odometry's: turned a quarter and moved, the place goes with it.
        let to_map = [5.0, 0.0, std::f64::consts::FRAC_PI_2];
        let placed = place(&dog, &eye, to_map, None, &o).expect("placed");
        assert!(near(placed.at, [3.0, 2.05], 1e-6), "{:?}", placed.at);
    }

    #[test]
    fn sightings_of_one_chair_are_one_chair_and_a_chair_across_the_room_is_another() {
        let mut m = Memory::new(Options::default());
        assert_eq!(m.saw("chair", [2.0, 1.0], 1.5, 0.6, 0.0), Met::New);
        // Once is not enough to show it.
        assert_eq!(m.known().count(), 0);
        assert_eq!(m.saw("chair", [2.2, 1.1], 1.5, 0.7, 0.3), Met::Same);
        assert_eq!(m.saw("chair", [4.5, 1.0], 1.5, 0.6, 0.6), Met::New);
        assert_eq!(m.saw("chair", [4.5, 1.0], 1.5, 0.6, 0.9), Met::Same);
        // A couch where the chair is is not the chair.
        assert_eq!(m.saw("couch", [2.1, 1.0], 1.5, 0.6, 1.0), Met::New);
        let chairs: Vec<_> = m.known().filter(|t| t.label == "chair").collect();
        assert_eq!(chairs.len(), 2);
        assert!(near(chairs[0].at, [2.1, 1.05], 0.11), "{:?}", chairs[0].at);
        assert_eq!(chairs[0].seen, 2);
        assert!((chairs[0].score - 0.7).abs() < 1e-6);
    }

    #[test]
    fn a_near_sighting_counts_for_more_than_a_far_one() {
        let mut m = Memory::new(Options::default());
        m.saw("potted plant", [2.0, 0.0], 3.5, 0.6, 0.0);
        m.saw("potted plant", [2.6, 0.0], 0.6, 0.6, 1.0);
        let plant = m.known().next().expect("known");
        assert!(plant.at[0] > 2.5, "{:?}", plant.at);
    }

    #[test]
    fn a_thing_met_again_after_a_while_is_still_there_and_a_dog_elsewhere_has_moved() {
        let mut m = Memory::new(Options::default());
        m.saw("couch", [1.0, 1.0], 1.0, 0.6, 0.0);
        m.saw("couch", [1.0, 1.0], 1.0, 0.6, 0.3);
        assert_eq!(m.saw("couch", [1.0, 1.0], 1.0, 0.6, 30.0), Met::Same);
        assert_eq!(
            m.saw("couch", [1.1, 1.0], 1.0, 0.6, 200.0),
            Met::Again { away_s: 170.0 }
        );

        m.saw("dog", [3.0, 1.0], 1.0, 0.6, 0.0);
        m.saw("dog", [3.0, 1.0], 1.0, 0.6, 0.3);
        assert_eq!(
            m.saw("dog", [0.5, 3.0], 1.0, 0.6, 40.0),
            Met::Moved { from: [3.0, 1.0] }
        );
        assert_eq!(m.known().filter(|t| t.label == "dog").count(), 1);
        // A dog walking is one dog, and is where it was last seen.
        m.saw("dog", [0.9, 3.0], 1.0, 0.6, 40.3);
        let dog = m.known().find(|t| t.label == "dog").expect("known");
        assert!(dog.at[0] > 0.65, "{:?}", dog.at);
    }

    #[test]
    fn what_was_seen_once_is_forgotten_and_so_is_a_cat_that_left() {
        let mut m = Memory::new(Options::default());
        m.saw("vase", [1.0, 1.0], 1.0, 0.5, 0.0);
        m.saw("cat", [2.0, 1.0], 1.0, 0.6, 0.0);
        m.saw("cat", [2.0, 1.0], 1.0, 0.6, 0.3);
        m.saw("couch", [3.0, 1.0], 1.0, 0.6, 0.0);
        m.saw("couch", [3.0, 1.0], 1.0, 0.6, 0.3);
        m.tidy(30.0);
        assert!(!m.is_empty());
        m.tidy(90.0);
        // The vase was a mistake; the cat is still about.
        assert_eq!(m.known().count(), 2);
        m.tidy(400.0);
        let left: Vec<_> = m.known().map(|t| t.label.as_str()).collect();
        assert_eq!(left, ["couch"]);
    }

    #[test]
    fn what_is_kept_comes_back_and_no_more_than_the_most() {
        let mut m = Memory::new(Options {
            most: 3,
            ..Options::default()
        });
        for i in 0..5 {
            let at = [f64::from(i) * 2.0, 0.0];
            for look in 0..=i {
                m.saw("chair", at, 1.0, 0.6, f64::from(look));
            }
        }
        m.tidy(10.0);
        // The three seen most are kept (the first was seen once and is not known at all).
        let seen: Vec<_> = m.known().map(|t| t.seen).collect();
        assert_eq!(seen, [5, 4, 3]);

        let saved = m.saved(10.0, 12);
        let text = serde_json::to_string(&saved).expect("it serialises");
        let back: Saved = serde_json::from_str(&text).expect("and comes back");
        assert_eq!(back.keyframes, 12);
        let mut again = Memory::new(Options::default());
        again.restore(back, 20.0);
        assert_eq!(again.known().count(), 3);
        let status = again.status(20.0);
        assert_eq!(status[0]["label"], "chair");
        assert_eq!(status[0]["moves"], false);
    }

    /// Somebody to walk up to is of a kind that is wanted, taken as there, seen lately, and the
    /// nearest such; and on a visit the one being visited is whoever of that kind is near where
    /// they were.
    #[test]
    fn whom_to_greet_is_the_nearest_of_those_seen_lately() {
        let mut m = Memory::new(Options::default());
        for look in 0..3 {
            let t = f64::from(look) * 0.25;
            m.saw("person", [3.0, 0.0], 2.0, 0.8, t);
            m.saw("cat", [1.0, 0.5], 1.0, 0.7, t);
            m.saw("chair", [0.5, 0.0], 0.5, 0.9, t);
        }
        // One look at a dog is not yet a dog.
        m.saw("dog", [0.3, 0.0], 0.3, 0.9, 0.5);
        let friends = |t: &Thing| ["person", "cat", "dog"].contains(&t.label.as_str());
        let near = m.newest_near(friends, [0.0, 0.0], 1.0, 10.0).unwrap();
        assert_eq!(near.label, "cat");
        // The surer of the two, when a cat at 0.7 is not sure enough.
        let sure = m
            .newest_near(|t| friends(t) && t.score >= 0.75, [0.0, 0.0], 1.0, 10.0)
            .unwrap();
        assert_eq!(sure.label, "person");
        // A minute on, nobody has been seen lately.
        assert!(m.newest_near(friends, [0.0, 0.0], 60.0, 10.0).is_none());

        // The person walks off a metre: still the person being visited. Three metres: not.
        m.saw("person", [3.9, 0.3], 2.0, 0.8, 2.0);
        assert!(m.nearest("person", [3.0, 0.0], 2.5).is_some());
        assert!(m.nearest("person", [0.0, 3.0], 2.5).is_none());
        assert!(m.nearest("dog", [0.3, 0.0], 2.5).is_none());
    }

    /// The brain is offered the nearest friend that is sure enough and due a visit; the one it
    /// takes is the one it is offered for as long as the visit lasts, wherever they go; and
    /// that kind is then left alone for a while, though another kind is not.
    #[test]
    fn a_kind_that_has_had_its_visit_is_left_alone_and_another_is_not() {
        use std::time::{Duration, Instant};
        let mut m = Memory::new(Options::default());
        let see = |m: &mut Memory, t: f64| {
            m.saw("person", [2.0, 0.0], 2.0, 0.8, t);
            m.saw("cat", [3.0, 1.0], 3.0, 0.7, t);
            // A dog the detector is not sure of, and a chair, which nobody greets.
            m.saw("dog", [0.5, 0.0], 0.5, 0.55, t);
            m.saw("chair", [0.4, 0.3], 0.5, 0.9, t);
        };
        let mut visits = Visits::new(Greeting {
            kinds: vec!["person".into(), "cat".into(), "dog".into()],
            again_s: 180.0,
            min_score: 0.6,
        });
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        let here = [0.0, 0.0];
        see(&mut m, 0.0);
        see(&mut m, 0.25);
        assert!(
            visits.offer(&m, None, here, 0.25, at(0.25)).is_none(),
            "two looks are not yet enough to walk over for"
        );
        see(&mut m, 0.5);
        let offered = visits.offer(&m, None, here, 0.5, at(0.5)).unwrap();
        assert_eq!(offered.label, "person");
        // The brain does not take it this tick: nobody has been visited.
        assert_eq!(visits.taken(false, at(0.5)), None);
        assert_eq!(visits.who(), None);
        // Now it does.
        let offered = visits.offer(&m, None, here, 0.5, at(0.52)).unwrap().at;
        assert_eq!(visits.taken(true, at(0.52)), Some("person"));
        assert_eq!(visits.taken(true, at(0.54)), None, "told once");
        assert_eq!(visits.who(), Some("person"));
        // On the visit the person walks a metre off and is still who is offered, cat or no cat.
        m.saw("person", [2.9, -0.4], 2.0, 0.8, 1.0);
        let followed = visits.offer(&m, Some(offered), here, 1.0, at(1.0)).unwrap();
        assert_eq!(followed.label, "person");
        assert!(followed.at[0] > 2.3);
        // The visit over, the person has had theirs: the cat is next, and after the cat nobody.
        assert_eq!(visits.taken(false, at(10.0)), None);
        // One look that finds them again, long after, is not them there now: three running are.
        see(&mut m, 39.5);
        assert!(
            visits.offer(&m, None, here, 39.5, at(39.5)).is_none(),
            "a single look, though they were looked at thrice before"
        );
        see(&mut m, 39.75);
        see(&mut m, 40.0);
        let next = visits.offer(&m, None, here, 40.0, at(40.0)).unwrap();
        assert_eq!(next.label, "cat");
        assert_eq!(visits.taken(true, at(40.0)), Some("cat"));
        visits.taken(false, at(50.0));
        for look in 0..3 {
            see(&mut m, 59.5 + 0.25 * f64::from(look));
        }
        assert!(visits.offer(&m, None, here, 60.0, at(60.0)).is_none());
        // Three minutes after the person's visit began, they are due another.
        for look in 0..3 {
            see(&mut m, 180.5 + 0.25 * f64::from(look));
        }
        let again = visits.offer(&m, None, here, 181.0, at(181.0)).unwrap();
        assert_eq!(again.label, "person");
        // A brain reset in the middle of a visit (the pad took over) leaves nobody visited.
        assert_eq!(visits.taken(true, at(181.0)), Some("person"));
        visits.offer(&m, None, here, 182.0, at(182.0));
        assert_eq!(visits.who(), None);
    }
}
