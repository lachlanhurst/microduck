//! What the head ToF says is in the way. `docs/design/autonomous.md` §5 is the reasoning; this
//! is the mechanism.
//!
//! The runtime's avoidance was built for a sensor arriving at about 1 Hz and was unreliable. Its
//! failures, each answered here:
//!
//! - **The floor read as a wall when the trunk pitched.** Its floor rule had no IMU and a constant
//!   trunk height. Here [`kinematics::tof::Reprojector`] levels every beam by the measured gravity,
//!   at odometry's trunk height.
//! - **Phantom stalls.** Only statuses 5 and 9 counted as *observed*, so a dark or moving target
//!   past ~30 cm (4, 13) left the path unobserved and the duck stood waiting for data. Here 255 is
//!   *observed clear*, the theremin's wider set is a range, and everything else is unknown.
//! - **"Clear" overwrote "remembered".** One frame that failed to see a chair leg again dropped it.
//!   Here a confirmed hit lives in the odometry frame for [`STALE_S`] whatever later frames say,
//!   and it is re-expressed in the current body frame every tick, so it keeps getting closer as the
//!   duck walks at it.
//! - **Single noisy zones.** A hit counts only with a second hit within [`CONFIRM_M`] of it, in
//!   the same frame or the one before. At 15 Hz that costs one frame at most.
//!
//! Pure: frames and states in, a summary out, no sockets — the tests drive it with synthetic
//! frames.

use std::collections::VecDeque;

use duck_ipc_proto as proto;
use kinematics::tof::{Posture, Reprojector, Zone};

/// Walking at a remembered obstacle closer than this, measured from the beak, stops the duck and
/// turns it away. Practically beak distance: bolder reads better.
pub const STOP_M: f64 = 0.15;
/// Closer than this, slow down and steer away. At the pad's 0.3 m/s that is a second and a half
/// of warning, and the room still has to let the duck walk right up to things before it turns —
/// a wider envelope is what pens a duck in a furnished room.
pub const REACT_M: f64 = 0.45;
/// The path ahead counts as freshly seen for this long after the last frame that covered it.
/// Sized so an ordinary wander glance (the head away for up to ~0.8 s) does not de-rate the walk.
pub const FRESH_S: f64 = 0.9;
/// Past this, the path is unobserved: the duck may turn but not advance. Also how long a
/// confirmed hit is remembered.
pub const STALE_S: f64 = 1.5;

/// Trunk origin to the tip of the beak, metres. Avoidance thresholds mean the gap to the *front*
/// of the robot: without this a 0.15 m stop is behind the beak, and contact happens before it can
/// fire (the runtime's walked-into-the-wall bug).
pub const BEAK_M: f64 = 0.18;
/// Half the width of the corridor the body sweeps: the duck's half-width plus a margin.
pub const HALF_WIDTH_M: f64 = 0.12;
/// Returns higher than this above the floor are not in the way: the duck walks under tables.
pub const MAX_HEIGHT_M: f64 = 0.35;
/// Returns farther than this, horizontally from the sensor, are dropped. Avoidance never needs
/// them, and the long ranges are where an 8×8 sensor is noisiest.
pub const MAX_RANGE_M: f64 = 1.5;
/// A hit needs a neighbour this close (in the same frame or the previous one) to be believed.
pub const CONFIRM_M: f64 = 0.08;
/// Beams within this azimuth of straight ahead, in the trunk frame, observe the walking path.
const FORWARD_AZ_RAD: f64 = 0.3;
/// The path observation is discarded once the duck has turned or moved this much since it was
/// made: "ahead" no longer means what was seen. The prototype's numbers.
const TURNED_RAD: f64 = 0.45;
const MOVED_M: f64 = 0.5;

/// ST status bytes whose distance is believed: the theremin's set (`[theremin] statuses`).
/// ST documents only 5 and 9 as valid, and past ~30 cm a dark or moving target comes back 4 or 13
/// with a distance that is fine. The confirmation rule is what keeps the extra noise out.
pub const TRUSTED: [u8; 7] = [4, 5, 6, 9, 10, 12, 13];
/// "No target": the beam saw nothing in range. That is *observed clear*, not unknown.
const NO_TARGET: u8 = 255;

/// A second reading of what is floor, for a robot whose sensor does not sit quite where the
/// head's kinematics put it. [`Reprojector`]'s own rule calls a return an obstacle once it lands
/// more than 15 % of the sensor's height above the floor: about 3 cm. A sensor tipped down 3° more
/// than the kinematics say puts the floor 0.65 m ahead at 3.4 cm, and a distance that is really
/// along the optical axis adds up to another 2 cm in the corner zones — so the floor ahead comes
/// back as a low obstacle, and the duck stops for it. The mapper met the same sensor and settled
/// these numbers (`maploc::project::ProjectConfig`); its maps are what vouch for them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloorRule {
    /// The sensor tips down this much more than the head's kinematics say.
    pub pitch_offset_rad: f64,
    /// The sensor's distance is along its optical axis, not along each zone's beam.
    pub range_is_axial: bool,
    /// A return lower than `margin_m + margin_per_m × horizontal range` is the floor: pitch error
    /// grows into height error with range.
    pub margin_m: f64,
    pub margin_per_m: f64,
    /// Added to the height of a near return before it is judged: how far under zero this robot's
    /// floor reads. Dukki's reads 2 cm low within half a metre (the median over four recordings,
    /// walking, 2026-12-05 to 12-08: -1.8 to -2.6 cm), which on top of the margin left anything
    /// under 5 to 6 cm as floor, and the duck walked into what stood 4 or 5 cm high.
    pub offset_m: f64,
    /// The offset is for returns within this of the sensor along the floor, and fades to nothing
    /// over the next 0.1 m. Near, the floor reads tightly (walking, 0.25 to 0.35 m: 99 in 100
    /// under +1 cm); further off the top rows graze it and read it centimetres high, and raising
    /// those too stops the walk for the floor (57 of 67 added stops in a 20 minute run).
    pub offset_within_m: f64,
}

impl FloorRule {
    /// The head's kinematics taken at their word, with the mapper's margins.
    pub fn plain() -> Self {
        Self {
            pitch_offset_rad: 0.0,
            range_is_axial: false,
            ..Self::mapper()
        }
    }

    /// The mapper's reading: `maploc::project::ProjectConfig`'s defaults.
    pub fn mapper() -> Self {
        Self {
            pitch_offset_rad: 3f64.to_radians(),
            range_is_axial: true,
            margin_m: 0.03,
            margin_per_m: 0.03,
            offset_m: 0.0,
            offset_within_m: 0.35,
        }
    }

    /// Whether the return `raw_m` of the zone looking along `beam` (the sensor's frame) is the
    /// floor. `sensor` is the sensor in the trunk frame, `gravity` the measured one in the same
    /// frame, `trunk_height_m` the trunk's height above the floor.
    pub fn is_floor(
        &self,
        sensor: &kinematics::Pose,
        beam: [f64; 3],
        raw_m: f64,
        gravity: [f64; 3],
        trunk_height_m: f64,
    ) -> bool {
        let (height, horizontal) = self.reading(sensor, beam, raw_m, gravity, trunk_height_m);
        let near = ((self.offset_within_m + 0.1 - horizontal) / 0.1).clamp(0.0, 1.0);
        height + near * self.offset_m < self.margin_m + self.margin_per_m * horizontal
    }

    /// Where this rule puts the same return: its height above the floor and its distance from
    /// the sensor along the floor, metres.
    pub fn reading(
        &self,
        sensor: &kinematics::Pose,
        beam: [f64; 3],
        raw_m: f64,
        gravity: [f64; 3],
        trunk_height_m: f64,
    ) -> (f64, f64) {
        let norm =
            (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]).sqrt();
        let up = if norm > 1e-6 {
            [-gravity[0] / norm, -gravity[1] / norm, -gravity[2] / norm]
        } else {
            [0.0, 0.0, 1.0]
        };
        let along_up = |v: [f64; 3]| v[0] * up[0] + v[1] * up[1] + v[2] * up[2];
        let quat =
            sensor.quat * kinematics::Quat::from_axis_angle([0.0, 1.0, 0.0], self.pitch_offset_rad);
        let r = if self.range_is_axial && beam[0] > 1e-6 {
            raw_m / beam[0]
        } else {
            raw_m
        };
        let rise = r * along_up(quat.rotate(beam));
        let height = trunk_height_m + along_up(sensor.pos) + rise;
        (height, (r * r - rise * rise).max(0.0).sqrt())
    }
}

/// Which returns may be an obstacle, by the sensor's own word on them. [`TRUSTED`] and the
/// neighbour rule let through the weak, noisy returns an 8×8 sensor gives off a floor it looks
/// along: a top row that grazes the floor a metre off comes back short, a few centimetres to a
/// few tens above the floor half a metre ahead, two or three zones together and frame after
/// frame, and each one stops a walk across an empty room. They are told from a wall by the
/// sensor's sigma (a wall's is a millimetre or two, theirs ten or twenty) and by its status.
/// Only what is taken for an obstacle is gated: a return the rule turns away still says the
/// beam was looked along.
#[derive(Debug, Clone, PartialEq)]
pub struct Quality {
    /// Statuses whose range may be an obstacle.
    pub statuses: Vec<u8>,
    /// A range the sensor gives a sigma above this, millimetres, is not one. Zero is no such
    /// limit; it applies only to frames that carry sigma (`tofd` built with `quality`).
    pub max_sigma_mm: f64,
    /// A range from a return weaker than this, kcps per SPAD, is not one. Zero is no such limit.
    pub min_signal_kcps: f64,
}

impl Quality {
    fn passes(&self, frame: &proto::TofFrame, i: usize, n: usize) -> bool {
        self.statuses.contains(&frame.status[i])
            && (self.max_sigma_mm <= 0.0
                || frame.sigma_mm.len() != n
                || f64::from(frame.sigma_mm[i]) <= self.max_sigma_mm)
            && (self.min_signal_kcps <= 0.0
                || frame.signal_kcps.len() != n
                || f64::from(frame.signal_kcps[i]) >= self.min_signal_kcps)
    }
}

/// Where the floor stops: the top of a stair, the edge of a step or a table. Nothing in the gate
/// knew of one: a beam that comes back with nothing is "observed clear", and a return below the
/// floor is the floor. A flight of stairs going down is steeper than most of the sensor's beams,
/// so past the edge they come back with nothing at all, or from the floor below; only the
/// steepest land on the first tread, and only from a step away. So the sign of a drop is not a
/// thing seen but the floor missing: a beam that the head's own geometry says reaches the floor
/// within [`DropRule::within_m`], and that comes back with nothing, or from more than
/// [`DropRule::below_m`] under the floor. Measured at the top of a flight of stairs from 0.4 m
/// (Dukki, 2026-12-07, seated, head level): the bottom row read the landing, and every row above
/// it the far side of the stairwell, 2.8 m off and 0.4 to 1 m under the floor, with sigmas of 7 to
/// 23 mm. On the same robot's flat floor returns read up to 0.25 m under it beside walls, so the
/// depth that tells the two apart is a deep one (0.4 m), and what lies between that and the floor
/// is neither a drop nor floor.
///
/// Where the edge is, is known only from one side: no nearer than the furthest floor seen along
/// the same column of the sensor, short of the missing beam. That is where the hazard is put —
/// and with no floor seen short of it at all, at the beak, since the edge may be anywhere up to
/// it. A drop is believed with a neighbour in the same frame and another in the frame before.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropRule {
    /// A return this far under the floor is not the floor, metres.
    pub below_m: f64,
    /// Only beams that would reach the floor within this distance of the sensor, along the
    /// floor, are asked for it. Further off, a degree of the head's pitch is centimetres of
    /// height, and a floor seen at a glancing angle sends little back.
    pub within_m: f64,
    /// No drop is read from a frame taken with the head pitching faster than this, rad/s: the
    /// frame is a measurement over tens of milliseconds, and the floor is then not where the
    /// head's angle at one instant puts it. Zero is no such limit.
    pub max_pitch_rate: f64,
    /// Floor missing further off than `within_m`, out to this, stops nothing: it is a warning
    /// ([`Model::drop_caution`]), on which the brain slows and bears away. Looked for as a stop,
    /// floor this far off stopped the duck for nothing every few minutes; as a warning the cost
    /// of being wrong is a second or two of walking slower.
    pub far_m: f64,
}

impl DropRule {
    pub fn new(below_m: f64) -> Self {
        Self {
            below_m,
            within_m: DROP_WITHIN_M,
            max_pitch_rate: DROP_PITCH_RATE,
            far_m: DROP_FAR_M,
        }
    }
}

/// [`DropRule::within_m`] and [`DropRule::max_pitch_rate`] unless said otherwise.
pub const DROP_WITHIN_M: f64 = 0.6;
pub const DROP_PITCH_RATE: f64 = 0.5;
pub const DROP_FAR_M: f64 = 1.0;
/// Half the width of the strip in which a drop stops the duck: wider than the body's own
/// ([`HALF_WIDTH_M`]), since an edge is not walked along at arm's length the way a wall is, and a
/// duck coming at one at an angle has a foot nearer it than its beak.
pub const DROP_HALF_WIDTH_M: f64 = 0.25;
/// A warning looks this far to either side of the way ahead.
const DROP_CAUTION_HALF_WIDTH_M: f64 = 0.35;
/// A return this far under the floor at most is still the floor, for knowing how far the floor
/// has been seen to go: walking, one in a hundred floor returns reads 6 to 8 cm low.
const DROP_FLOOR_BAND_M: f64 = 0.08;
/// A missing-floor beam is believed with another within this of it in the frame before, metres,
/// measured where the two would have met the floor.
const DROP_CONFIRM_M: f64 = 0.15;

/// The brain's view of the path ahead, in the current body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obstacle {
    /// Gap from the beak to the nearest remembered hit in the walking corridor, metres;
    /// infinity when the corridor is clear.
    pub ahead_m: f64,
    /// Which way to turn to get away: +1 left, −1 right. Toward the clearer side.
    pub away: f64,
    /// Seconds since the walking path was last observed.
    pub age_s: f64,
}

/// What a frame is paired with: the robot at (nearly) the frame's instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// `CLOCK_MONOTONIC`, nanoseconds — the same clock as `TofFrame::t_ns`.
    pub t_ns: u64,
    /// `[neck_pitch, head_pitch, head_yaw, head_roll]`, measured.
    pub head: [f64; 4],
    pub gravity: [f64; 3],
    pub trunk_height_m: Option<f64>,
    /// Odometry `[x, y, yaw]`.
    pub pose: [f64; 3],
}

impl Sample {
    pub fn of(state: &proto::RobotState) -> Self {
        let joint = |name: &str| {
            proto::JOINT_NAMES
                .iter()
                .position(|n| *n == name)
                .and_then(|i| state.joints.get(i).copied())
                .unwrap_or(0.0)
        };
        Self {
            t_ns: state.t_ns,
            head: [
                joint("neck_pitch"),
                joint("head_pitch"),
                joint("head_yaw"),
                joint("head_roll"),
            ],
            gravity: state.safety.gravity,
            // Zero is "no estimate" (an unconverged estimator), not a buried trunk.
            trunk_height_m: (state.odom.position[2] > 0.02).then_some(state.odom.position[2]),
            pose: [
                state.odom.position[0],
                state.odom.position[1],
                state.odom.yaw,
            ],
        }
    }
}

/// The last second of samples, to pair each frame with the one nearest its capture. The latest
/// state is up to 66 ms off a 15 Hz frame, and during a head glance that is a lot of yaw.
pub struct History(VecDeque<Sample>);

impl Default for History {
    fn default() -> Self {
        Self(VecDeque::with_capacity(HISTORY))
    }
}

/// A second at 50 Hz.
const HISTORY: usize = 50;

impl History {
    pub fn push(&mut self, sample: Sample) {
        if self.0.len() == HISTORY {
            self.0.pop_front();
        }
        self.0.push_back(sample);
    }

    pub fn nearest(&self, t_ns: u64) -> Option<Sample> {
        self.0.iter().min_by_key(|s| s.t_ns.abs_diff(t_ns)).copied()
    }
}

/// A confirmed hit, in the odometry frame.
#[derive(Debug, Clone, Copy)]
struct Hazard {
    xy: [f64; 2],
    t_s: f64,
    /// Not a thing in the way but the floor ending.
    drop: bool,
}

/// Where the path was last observed from.
#[derive(Debug, Clone, Copy)]
struct Seen {
    t_s: f64,
    pose: [f64; 3],
}

pub struct Model {
    reprojector: Reprojector,
    /// A second opinion on what is floor; `None` is the reprojector's word alone.
    pub floor: Option<FloorRule>,
    /// Which returns may be an obstacle; `None` is every [`TRUSTED`] one.
    pub quality: Option<Quality>,
    /// Stop where the floor is missing; `None` is the gate as shipped, which knows no drops.
    pub drops: Option<DropRule>,
    /// Last frame's missing-floor beams, where each would have met the floor (odometry frame).
    previous_missing: Vec<[f64; 2]>,
    /// The same for the beams that only warn, and the warnings themselves.
    previous_far: Vec<[f64; 2]>,
    far_drops: Vec<Hazard>,
    /// The head's pitch (neck and head together) at the last frame, and when.
    last_pitch: Option<(f64, f64)>,
    hazards: Vec<Hazard>,
    /// The previous frame's hits, `[x, y, height]` in the odometry frame, for confirmation.
    previous: Vec<[f64; 3]>,
    seen: Option<Seen>,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            reprojector: Reprojector::alpha(),
            floor: None,
            quality: None,
            drops: None,
            previous_missing: Vec::new(),
            previous_far: Vec::new(),
            far_drops: Vec::new(),
            last_pitch: None,
            hazards: Vec::new(),
            previous: Vec::new(),
            seen: None,
        }
    }
}

fn secs(t_ns: u64) -> f64 {
    t_ns as f64 * 1e-9
}

/// Body frame → odometry frame.
fn to_world(pose: [f64; 3], body: [f64; 2]) -> [f64; 2] {
    let (s, c) = pose[2].sin_cos();
    [
        pose[0] + c * body[0] - s * body[1],
        pose[1] + s * body[0] + c * body[1],
    ]
}

/// Odometry frame → body frame.
fn to_body(pose: [f64; 3], world: [f64; 2]) -> [f64; 2] {
    let (s, c) = pose[2].sin_cos();
    let (dx, dy) = (world[0] - pose[0], world[1] - pose[1]);
    [c * dx + s * dy, -s * dx + c * dy]
}

impl Model {
    /// Fold one frame in, seen from `at`.
    pub fn observe(&mut self, frame: &proto::TofFrame, at: &Sample) {
        let n = frame.distance_mm.len().min(frame.status.len());
        if n != kinematics::tof::ROWS * kinematics::tof::COLS {
            return;
        }
        let mut ranges = [None; kinematics::tof::ROWS * kinematics::tof::COLS];
        for (i, slot) in ranges.iter_mut().enumerate() {
            let mm = frame.distance_mm[i];
            if TRUSTED.contains(&frame.status[i]) && mm > 0 {
                *slot = Some(f64::from(mm) / 1000.0);
            }
        }
        let posture = Posture {
            gravity: at.gravity,
            trunk_height_m: at.trunk_height_m,
        };
        let zones = self.reprojector.project(&ranges, at.head, &posture);
        let sensor = self.reprojector.sensor_in_trunk(at.head);
        let t_s = secs(frame.t_ns);

        let mut forward = 0usize;
        let mut hits: Vec<[f64; 3]> = Vec::new();
        for (i, zone) in zones.iter().enumerate() {
            let dir = sensor.quat.rotate(self.reprojector.beams()[i]);
            let ahead = dir[0] > 0.0 && dir[1].atan2(dir[0]).abs() < FORWARD_AZ_RAD;
            // Observed means the beam came back with something to say: a range, the floor, or
            // a confident "nothing there". A failed status says nothing either way.
            let observed = !matches!(zone, Zone::Empty) || frame.status[i] == NO_TARGET;
            if ahead && observed {
                forward += 1;
            }
            if let Zone::Hit {
                point,
                range,
                height,
            } = *zone
                && height <= MAX_HEIGHT_M
                && range <= MAX_RANGE_M
                && self.quality.as_ref().is_none_or(|q| q.passes(frame, i, n))
                && !self.floor.is_some_and(|rule| {
                    ranges[i].is_some_and(|raw| {
                        rule.is_floor(
                            &sensor,
                            self.reprojector.beams()[i],
                            raw,
                            at.gravity,
                            at.trunk_height_m
                                .unwrap_or_else(|| kinematics::Model::alpha().trunk_height_m()),
                        )
                    })
                })
            {
                let xy = to_world(at.pose, [point[0], point[1]]);
                hits.push([xy[0], xy[1], height]);
            }
        }
        // Two beams, so one stray zone sweeping past the axis during a glance does not refresh a
        // path the head is not really looking at.
        if forward >= 2 {
            self.seen = Some(Seen { t_s, pose: at.pose });
        }

        let close = |a: &[f64; 3], b: &[f64; 3]| {
            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= CONFIRM_M
        };
        for (i, hit) in hits.iter().enumerate() {
            let confirmed = hits
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && close(hit, other))
                || self.previous.iter().any(|other| close(hit, other));
            if confirmed {
                self.hazards.push(Hazard {
                    xy: [hit[0], hit[1]],
                    t_s,
                    drop: false,
                });
            }
        }
        self.previous = hits;
        if let Some(rule) = self.drops {
            self.observe_drops(rule, frame, at, &sensor, t_s);
        }
        self.hazards.retain(|h| t_s - h.t_s <= STALE_S);
    }

    /// Fold one frame's missing floor in ([`DropRule`]).
    fn observe_drops(
        &mut self,
        rule: DropRule,
        frame: &proto::TofFrame,
        at: &Sample,
        sensor: &kinematics::Pose,
        t_s: f64,
    ) {
        use kinematics::tof::{COLS, ROWS};
        const N: usize = ROWS * COLS;
        let pitch = at.head[0] + at.head[1];
        let pitch_rate = self
            .last_pitch
            .filter(|(_, then)| t_s > *then)
            .map_or(0.0, |(was, then)| ((pitch - was) / (t_s - then)).abs());
        self.last_pitch = Some((pitch, t_s));
        self.far_drops.retain(|h| t_s - h.t_s <= STALE_S);
        if rule.max_pitch_rate > 0.0 && pitch_rate > rule.max_pitch_rate {
            self.previous_missing.clear();
            self.previous_far.clear();
            return;
        }
        let floor = self.floor.unwrap_or_else(FloorRule::plain);
        let g = at.gravity;
        let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        let up = if norm > 1e-6 {
            [-g[0] / norm, -g[1] / norm, -g[2] / norm]
        } else {
            [0.0, 0.0, 1.0]
        };
        let along_up = |v: [f64; 3]| v[0] * up[0] + v[1] * up[1] + v[2] * up[2];
        let quat = sensor.quat
            * kinematics::Quat::from_axis_angle([0.0, 1.0, 0.0], floor.pitch_offset_rad);
        let trunk_height = at
            .trunk_height_m
            .unwrap_or_else(|| kinematics::Model::alpha().trunk_height_m());
        let height = trunk_height + along_up(sensor.pos);
        if height <= 0.02 {
            return;
        }

        #[derive(Clone, Copy, PartialEq)]
        enum Beam {
            /// Not asked for the floor, or it said nothing to go by.
            Unasked,
            /// The floor, this far from the sensor along it.
            Floor(f64),
            Missing,
        }
        let mut beams = [Beam::Unasked; N];
        // Where each asked beam would meet the floor: metres from the sensor along the floor,
        // and the place itself in the trunk frame.
        let mut meets = [(0.0f64, [0.0f64; 2]); N];
        for i in 0..N {
            let beam = self.reprojector.beams()[i];
            let dir = quat.rotate(beam);
            let fall = -along_up(dir);
            if fall <= 0.05 {
                continue;
            }
            let reach = height / fall;
            let level = (1.0 - fall * fall).max(0.0).sqrt();
            if reach * level > rule.within_m.max(rule.far_m) {
                continue;
            }
            meets[i] = (
                reach * level,
                [
                    sensor.pos[0] + reach * dir[0],
                    sensor.pos[1] + reach * dir[1],
                ],
            );
            let (status, mm) = (frame.status[i], frame.distance_mm[i]);
            // The sensor's word on the range, not its sigma: the limit on sigma is for telling a
            // wall from the floor a few centimetres under it, and it throws out every return
            // from the far side of a stairwell (10 to 20 mm at 2.8 m, where a near wall's is 1 or
            // 2). A range that puts the return well under the floor does so whatever its sigma;
            // three sigmas are added to the depth asked instead.
            let valid = mm > 0
                && match &self.quality {
                    Some(q) => q.statuses.contains(&status),
                    None => TRUSTED.contains(&status),
                };
            beams[i] = if valid {
                let mut r = f64::from(mm) / 1000.0;
                let mut sigma = frame
                    .sigma_mm
                    .get(i)
                    .map_or(0.0, |s| f64::from(*s) / 1000.0);
                if floor.range_is_axial && beam[0] > 1e-6 {
                    r /= beam[0];
                    sigma /= beam[0];
                }
                let h = height - r * fall;
                if h < -(rule.below_m + 3.0 * sigma * fall) {
                    Beam::Missing
                } else if h >= -DROP_FLOOR_BAND_M
                    && h < floor.margin_m + floor.margin_per_m * r * level
                {
                    Beam::Floor(r * level)
                } else {
                    // Something stands in the beam, or the return is under the floor but not by
                    // enough to say (a tread a step down, a floor that shines a wall back): what
                    // the floor does there is not seen, and it is not floor either.
                    Beam::Unasked
                }
            } else if status == NO_TARGET {
                Beam::Missing
            } else {
                Beam::Unasked
            };
        }

        let (mut missing, mut far): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (Vec::new(), Vec::new());
        // A beam asked for floor further off than `within_m` only warns.
        let warns = |i: usize| meets[i].0 > rule.within_m;
        for i in 0..N {
            if beams[i] != Beam::Missing {
                continue;
            }
            let (row, col) = (i / COLS, i % COLS);
            // A beam that stops is borne out by beams that stop; one that warns, by any.
            let also = |j: usize| beams[j] == Beam::Missing && (warns(i) || !warns(j));
            let neighbour = (row > 0 && also(i - COLS))
                || (row + 1 < ROWS && also(i + COLS))
                || (col > 0 && also(i - 1))
                || (col + 1 < COLS && also(i + 1));
            if !neighbour {
                continue;
            }
            let (reach, meet) = meets[i];
            let meet_world = to_world(at.pose, meet);
            let (now, before) = if warns(i) {
                (&mut far, &self.previous_far)
            } else {
                (&mut missing, &self.previous_missing)
            };
            now.push(meet_world);
            let again = before
                .iter()
                .any(|p| (p[0] - meet_world[0]).hypot(p[1] - meet_world[1]) <= DROP_CONFIRM_M);
            if !again {
                continue;
            }
            // The edge is no nearer than the furthest floor this column saw short of the beam.
            let near = (0..ROWS)
                .filter_map(|r| match beams[r * COLS + col] {
                    Beam::Floor(d) if meets[r * COLS + col].0 < reach => Some(d),
                    _ => None,
                })
                .fold(0.0, f64::max);
            let along = [meet[0] - sensor.pos[0], meet[1] - sensor.pos[1]];
            let scale = if reach > 1e-6 { near / reach } else { 0.0 };
            let mut xy = [
                sensor.pos[0] + scale * along[0],
                sensor.pos[1] + scale * along[1],
            ];
            if warns(i) {
                // A warning with no floor seen short of it says only where floor was looked for.
                if near <= 0.0 {
                    xy = meet;
                }
                self.far_drops.push(Hazard {
                    xy: to_world(at.pose, xy),
                    t_s,
                    drop: true,
                });
                continue;
            }
            // No nearer than the beak: nearer is under the duck, and it is standing there.
            let d = xy[0].hypot(xy[1]);
            let towards = meet[0].hypot(meet[1]).max(1e-6);
            if d < BEAK_M || xy[0] <= 0.0 {
                xy = [meet[0] * BEAK_M / towards, meet[1] * BEAK_M / towards];
            }
            self.hazards.push(Hazard {
                xy: to_world(at.pose, xy),
                t_s,
                drop: true,
            });
        }
        self.previous_missing = missing;
        self.previous_far = far;
    }

    /// A drop, or the warning of one, remembered ahead inside `within_m` of the beak and within
    /// [`DROP_CAUTION_HALF_WIDTH_M`] of the way: `Some`, with the way to bear to keep off it (+1
    /// left, −1 right, 0 when it lies square across the way). The brain slows on it.
    pub fn drop_caution(&self, at: &Sample, within_m: f64) -> Option<f64> {
        let now = secs(at.t_ns);
        let (mut n, mut side) = (0usize, 0.0f64);
        for h in self
            .hazards
            .iter()
            .filter(|h| h.drop)
            .chain(&self.far_drops)
        {
            let [x, y] = to_body(at.pose, h.xy);
            if now - h.t_s <= STALE_S
                && x > 0.0
                && y.abs() < DROP_CAUTION_HALF_WIDTH_M
                && x - BEAK_M < within_m
            {
                n += 1;
                side += y;
            }
        }
        (n > 0).then(|| {
            let mean = side / n as f64;
            if mean.abs() < 0.03 {
                0.0
            } else {
                -mean.signum()
            }
        })
    }

    /// What is remembered just now: each hazard in the odometry frame, and whether it is a drop.
    pub fn hazards(&self, at: &Sample) -> Vec<([f64; 2], bool)> {
        let now = secs(at.t_ns);
        self.hazards
            .iter()
            .chain(&self.far_drops)
            .filter(|h| now - h.t_s <= STALE_S)
            .map(|h| (h.xy, h.drop))
            .collect()
    }

    /// Whether what is nearest in the walking corridor, inside `within_m` of the beak, is a drop.
    pub fn drop_ahead(&self, at: &Sample, within_m: f64) -> bool {
        let now = secs(at.t_ns);
        self.hazards
            .iter()
            .filter(|h| now - h.t_s <= STALE_S)
            .filter_map(|h| {
                let [x, y] = to_body(at.pose, h.xy);
                let half_width = if h.drop {
                    DROP_HALF_WIDTH_M
                } else {
                    HALF_WIDTH_M
                };
                (x > 0.0 && y.abs() < half_width && x - BEAK_M < within_m).then_some((x, h.drop))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .is_some_and(|(_, drop)| drop)
    }

    /// The path ahead from `at`, now. `None` until the path has been observed at all.
    pub fn summary(&self, at: &Sample) -> Option<Obstacle> {
        let seen = self.seen?;
        let now = secs(at.t_ns);
        let turned = crate::brain::wrap_angle(at.pose[2] - seen.pose[2]).abs() > TURNED_RAD;
        let moved = (at.pose[0] - seen.pose[0]).hypot(at.pose[1] - seen.pose[1]) > MOVED_M;
        let age_s = if turned || moved {
            f64::INFINITY
        } else {
            (now - seen.t_s).max(0.0)
        };

        let mut ahead_m = f64::INFINITY;
        // The nearest hazard on each side within a wider fan, to know which way is clearer.
        let (mut left, mut right) = (f64::INFINITY, f64::INFINITY);
        for h in self.hazards.iter().filter(|h| now - h.t_s <= STALE_S) {
            let [x, y] = to_body(at.pose, h.xy);
            if x <= 0.0 {
                continue;
            }
            let half_width = if h.drop {
                DROP_HALF_WIDTH_M
            } else {
                HALF_WIDTH_M
            };
            if y.abs() < half_width {
                ahead_m = ahead_m.min((x - BEAK_M).max(0.0));
            }
            let d = x.hypot(y);
            if y >= 0.0 {
                left = left.min(d);
            } else {
                right = right.min(d);
            }
        }
        Some(Obstacle {
            ahead_m,
            away: if left >= right { 1.0 } else { -1.0 },
            age_s,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upright(t_ns: u64, pose: [f64; 3]) -> Sample {
        Sample {
            t_ns,
            head: [0.0; 4],
            gravity: [0.0, 0.0, -1.0],
            trunk_height_m: None,
            pose,
        }
    }

    /// A frame where every zone says `status` at `mm`.
    fn frame(t_ns: u64, mm: i16, status: u8) -> proto::TofFrame {
        proto::TofFrame {
            seq: 0,
            at_us: 0,
            t_ns,
            rows: 8,
            cols: 8,
            distance_mm: vec![mm; 64],
            status: vec![status; 64],
            ..Default::default()
        }
    }

    /// A frame of "no target" everywhere except a block of zones on the optical axis returning
    /// `mm` with a valid status — a wall patch or a chair back straight ahead.
    fn wall_ahead(t_ns: u64, mm: i16) -> proto::TofFrame {
        let mut f = frame(t_ns, 0, NO_TARGET);
        for row in 2..5 {
            for col in 3..5 {
                f.distance_mm[row * 8 + col] = mm;
                f.status[row * 8 + col] = 5;
            }
        }
        f
    }

    const MS: u64 = 1_000_000;

    /// Looking down at the floor as the duck does walking: flat floor out to `edge_m` from the
    /// sensor, along the floor, and past it `past` — nothing coming back, or a surface so many
    /// metres under the floor. Drawn with the model's own geometry, the head's kinematics taken
    /// at their word.
    fn floor_to(model: &Model, at: &Sample, edge_m: f64, past: Option<f64>) -> proto::TofFrame {
        let sensor = model.reprojector.sensor_in_trunk(at.head);
        let height = kinematics::Model::alpha().trunk_height_m() + sensor.pos[2];
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        for (i, beam) in model.reprojector.beams().iter().enumerate() {
            let fall = -sensor.quat.rotate(*beam)[2];
            if fall <= 0.0 {
                continue;
            }
            let reach = height / fall;
            let level = (1.0 - fall * fall).sqrt();
            let range = if reach * level <= edge_m {
                Some(reach)
            } else {
                past.map(|under| (height + under) / fall)
            };
            if let Some(r) = range.filter(|r| *r < 3.0) {
                f.distance_mm[i] = (r * 1000.0) as i16;
                f.status[i] = 5;
            }
        }
        f
    }

    fn looking_down(t_ns: u64, pose: [f64; 3]) -> Sample {
        Sample {
            head: [0.0, 0.5, 0.0, 0.0],
            ..upright(t_ns, pose)
        }
    }

    fn with_drops() -> Model {
        Model {
            drops: Some(DropRule::new(0.12)),
            ..Model::default()
        }
    }

    /// Flat floor as far as the sensor sees is no drop, frame after frame.
    #[test]
    fn flat_floor_is_no_drop() {
        let mut model = with_drops();
        for k in 0..5 {
            let at = looking_down((1000 + 66 * k) * MS, [0.0; 3]);
            let f = floor_to(&model, &at, 10.0, None);
            // The test is of a head that does look at the floor near it.
            assert!(f.status.iter().filter(|s| **s == 5).count() >= 16);
            model.observe(&f, &at);
            assert_eq!(model.summary(&at).unwrap().ahead_m, f64::INFINITY);
            assert!(!model.drop_ahead(&at, 1.0));
        }
    }

    /// The floor ending 0.3 m ahead of the sensor, with nothing coming back from past the edge
    /// (a flight of stairs going down) or a surface well under the floor (a step, a table's
    /// edge): the second frame puts a hazard in the corridor, no further off than the edge.
    #[test]
    fn missing_floor_ahead_is_a_drop() {
        for past in [None, Some(0.18), Some(0.7)] {
            let mut model = with_drops();
            let at = looking_down(1000 * MS, [0.0; 3]);
            model.observe(&floor_to(&model, &at, 0.3, past), &at);
            assert_eq!(
                model.summary(&at).unwrap().ahead_m,
                f64::INFINITY,
                "one frame was believed"
            );
            let at = looking_down(1066 * MS, [0.0; 3]);
            model.observe(&floor_to(&model, &at, 0.3, past), &at);
            let o = model.summary(&at).unwrap();
            let sensor_x = model.reprojector.sensor_in_trunk(at.head).pos[0];
            assert!(
                o.ahead_m <= sensor_x + 0.3 - BEAK_M + 1e-6,
                "{past:?}: the hazard is {:.2} m past the beak, the edge {:.2}",
                o.ahead_m,
                sensor_x + 0.3 - BEAK_M
            );
            assert!(model.drop_ahead(&at, 1.0), "{past:?}: not known for a drop");
            // The same frames to a gate that knows no drops: clear floor.
            let mut shipped = Model::default();
            for t in [1000, 1066] {
                let at = looking_down(t * MS, [0.0; 3]);
                shipped.observe(&floor_to(&shipped, &at, 0.3, past), &at);
            }
            assert_eq!(shipped.summary(&at).unwrap().ahead_m, f64::INFINITY);
        }
    }

    /// A flight of stairs: floor to the edge, the first tread a step down just past it, and past
    /// that the far side of the stairwell, deep under the floor and noisy. The tread is neither
    /// a drop nor floor, so the hazard is still no further off than the edge; and the far
    /// returns count although their sigma would not pass for an obstacle's.
    #[test]
    fn a_tread_past_the_edge_is_not_floor_and_a_noisy_far_return_is_a_drop() {
        let mut model = Model {
            drops: Some(DropRule::new(0.4)),
            quality: Some(Quality {
                statuses: vec![5, 9],
                max_sigma_mm: 5.0,
                min_signal_kcps: 0.0,
            }),
            ..Model::default()
        };
        let stairs = |model: &Model, at: &Sample| {
            let near = floor_to(model, at, 0.3, Some(0.18));
            let tread = floor_to(model, at, 0.42, Some(0.18));
            let far = floor_to(model, at, 0.42, Some(0.8));
            let mut f = near.clone();
            for i in 0..64 {
                if tread.distance_mm[i] != far.distance_mm[i] {
                    // Past the tread: the far side.
                    f.distance_mm[i] = far.distance_mm[i];
                }
            }
            f.sigma_mm = (0..64)
                .map(|i| {
                    if f.distance_mm[i] == far.distance_mm[i] {
                        15
                    } else {
                        2
                    }
                })
                .collect();
            f
        };
        for t in [1000, 1066] {
            let at = looking_down(t * MS, [0.0; 3]);
            let f = stairs(&model, &at);
            model.observe(&f, &at);
        }
        let at = looking_down(1066 * MS, [0.0; 3]);
        let o = model.summary(&at).unwrap();
        let sensor_x = model.reprojector.sensor_in_trunk(at.head).pos[0];
        assert!(model.drop_ahead(&at, 1.0), "the stairwell was not a drop");
        assert!(
            o.ahead_m <= sensor_x + 0.3 - BEAK_M + 1e-6,
            "the hazard is {:.2} m past the beak, the edge {:.2}",
            o.ahead_m,
            sensor_x + 0.3 - BEAK_M
        );
    }

    /// Floor wherever `floor` says of the place a beam would meet it (in the trunk frame, and its
    /// distance from the sensor), and nothing coming back from anywhere else.
    fn floor_by(
        model: &Model,
        at: &Sample,
        floor: impl Fn([f64; 2], f64) -> bool,
    ) -> proto::TofFrame {
        let sensor = model.reprojector.sensor_in_trunk(at.head);
        let height = kinematics::Model::alpha().trunk_height_m() + sensor.pos[2];
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        for (i, beam) in model.reprojector.beams().iter().enumerate() {
            let dir = sensor.quat.rotate(*beam);
            let fall = -dir[2];
            if fall <= 0.0 {
                continue;
            }
            let reach = height / fall;
            let meet = [
                sensor.pos[0] + reach * dir[0],
                sensor.pos[1] + reach * dir[1],
            ];
            if reach < 3.0 && floor(meet, reach * (1.0 - fall * fall).sqrt()) {
                f.distance_mm[i] = (reach * 1000.0) as i16;
                f.status[i] = 5;
            }
        }
        f
    }

    /// Floor missing further off than the rule stops for is a warning: nothing in the way, but
    /// the brain is told, and told which way the floor still is.
    #[test]
    fn floor_missing_further_off_warns_and_says_which_way_to_bear() {
        // Square across the way, 0.75 m off.
        let mut model = with_drops();
        for t in [1000, 1066] {
            let at = looking_down(t * MS, [0.0; 3]);
            let f = floor_by(&model, &at, |_, d| d <= 0.75);
            model.observe(&f, &at);
        }
        let at = looking_down(1066 * MS, [0.0; 3]);
        assert_eq!(model.summary(&at).unwrap().ahead_m, f64::INFINITY);
        assert_eq!(model.drop_caution(&at, 0.8), Some(0.0));
        assert_eq!(
            model.drop_caution(&at, 0.2),
            None,
            "warned of what is far off"
        );
        // The same edge with nothing asked beyond the stopping distance: no warning.
        let mut near_only = Model {
            drops: Some(DropRule {
                far_m: 0.0,
                ..DropRule::new(0.12)
            }),
            ..Model::default()
        };
        for t in [1000, 1066] {
            let at = looking_down(t * MS, [0.0; 3]);
            let f = floor_by(&near_only, &at, |_, d| d <= 0.75);
            near_only.observe(&f, &at);
        }
        assert_eq!(near_only.drop_caution(&at, 0.8), None);
        // An edge running away to the left of the way ahead: bear right.
        let mut model = with_drops();
        for t in [1000, 1066] {
            let at = looking_down(t * MS, [0.0; 3]);
            let f = floor_by(&model, &at, |meet, d| d <= 0.3 || meet[1] < 0.05);
            model.observe(&f, &at);
        }
        assert_eq!(model.drop_caution(&at, 0.8), Some(-1.0));
    }

    /// An edge off to one side, outside the strip the body sweeps, still stops the duck: a
    /// drop's strip is wider than a wall's.
    #[test]
    fn a_drop_beside_the_way_stops_the_duck_where_a_wall_there_would_not() {
        let mut model = with_drops();
        let glancing = |t: u64| Sample {
            head: [0.0, 0.5, 0.35, 0.0],
            ..upright(t * MS, [0.0; 3])
        };
        for t in [1000, 1066] {
            let at = glancing(t);
            let f = floor_by(&model, &at, |meet, d| d <= 0.3 || meet[1] < 0.16);
            model.observe(&f, &at);
        }
        let at = glancing(1066);
        let beside: Vec<f64> = model
            .hazards(&at)
            .iter()
            .map(|(p, _)| to_body(at.pose, *p)[1])
            .collect();
        assert!(!beside.is_empty());
        assert!(
            beside.iter().all(|y| *y > HALF_WIDTH_M),
            "a hazard in the body's own strip: {beside:?}"
        );
        assert!(model.summary(&at).unwrap().ahead_m.is_finite());
        assert!(model.drop_ahead(&at, 1.0));
    }

    /// With no floor seen short of the missing beams, the edge may be anywhere up to the beak:
    /// the hazard is at the beak.
    #[test]
    fn a_drop_with_no_floor_seen_before_it_is_at_the_beak() {
        let mut model = with_drops();
        for t in [1000, 1066] {
            let at = looking_down(t * MS, [0.0; 3]);
            model.observe(&floor_to(&model, &at, 0.05, None), &at);
        }
        let at = looking_down(1066 * MS, [0.0; 3]);
        assert!(model.summary(&at).unwrap().ahead_m < 0.02);
    }

    /// A frame taken with the head nodding says nothing of drops.
    #[test]
    fn a_nodding_head_reads_no_drop() {
        let mut model = with_drops();
        for (k, t) in [1000u64, 1066, 1132].into_iter().enumerate() {
            let mut at = looking_down(t * MS, [0.0; 3]);
            at.head[1] += 0.1 * k as f64;
            model.observe(&floor_to(&model, &at, 0.3, None), &at);
            assert!(!model.drop_ahead(&at, 1.0));
        }
    }

    #[test]
    fn nothing_seen_is_no_summary() {
        let model = Model::default();
        assert_eq!(model.summary(&upright(0, [0.0; 3])), None);
    }

    /// 255 everywhere is a clear path, freshly seen — not "unknown", which is what stalled the
    /// runtime's duck in front of nothing.
    #[test]
    fn no_target_is_a_clear_path() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&frame(at.t_ns, 0, NO_TARGET), &at);
        let o = model.summary(&at).unwrap();
        assert_eq!(o.ahead_m, f64::INFINITY);
        assert!(o.age_s < 1e-9);
    }

    /// Failed statuses say nothing: they must neither refresh the path nor put a wall in it.
    #[test]
    fn failed_statuses_are_unknown_not_clear() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&frame(at.t_ns, 500, 2), &at);
        assert_eq!(model.summary(&at), None);
    }

    /// A wall half a metre ahead is in the corridor, measured from the beak.
    #[test]
    fn a_wall_ahead_is_measured_from_the_beak() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&wall_ahead(at.t_ns, 500), &at);
        let o = model.summary(&at).unwrap();
        assert!(
            (0.15..0.45).contains(&o.ahead_m),
            "ahead {} for a wall ~0.5 m from the head",
            o.ahead_m
        );
    }

    /// One noisy zone on its own stops nothing.
    #[test]
    fn a_lone_zone_is_not_believed() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        f.distance_mm[3 * 8 + 3] = 400;
        f.status[3 * 8 + 3] = 5;
        model.observe(&f, &at);
        assert_eq!(model.summary(&at).unwrap().ahead_m, f64::INFINITY);
    }

    /// A remembered wall gets closer as the duck walks at it, with no new frame — and a later
    /// frame that fails to see it again does not erase it.
    #[test]
    fn a_remembered_wall_gets_closer_and_survives_a_miss() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&wall_ahead(at.t_ns, 600), &at);
        let first = model.summary(&at).unwrap().ahead_m;

        let later = upright(1300 * MS, [0.2, 0.0, 0.0]);
        model.observe(&frame(later.t_ns, 0, NO_TARGET), &later);
        let closer = model.summary(&later).unwrap().ahead_m;
        assert!(
            (first - closer - 0.2).abs() < 0.02,
            "first {first}, after 0.2 m {closer}"
        );

        // And forgotten once it has gone unseen for longer than STALE_S.
        let much_later = upright(1000 * MS + 1600 * MS, [0.2, 0.0, 0.0]);
        model.observe(&frame(much_later.t_ns, 0, NO_TARGET), &much_later);
        assert_eq!(model.summary(&much_later).unwrap().ahead_m, f64::INFINITY);
    }

    /// Turning away invalidates what "ahead" was observed to be.
    #[test]
    fn turning_makes_the_path_unobserved() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&frame(at.t_ns, 0, NO_TARGET), &at);
        let turned = upright(1100 * MS, [0.0, 0.0, 0.8]);
        assert_eq!(model.summary(&turned).unwrap().age_s, f64::INFINITY);
    }

    /// The head looking hard to one side is not looking at the path.
    #[test]
    fn a_head_turned_away_does_not_refresh_the_path() {
        let mut model = Model::default();
        let mut at = upright(1000 * MS, [0.0; 3]);
        at.head[2] = 1.0;
        model.observe(&frame(at.t_ns, 0, NO_TARGET), &at);
        assert_eq!(model.summary(&at), None);
    }

    /// Something to the right means turn left.
    #[test]
    fn the_clear_side_is_away_from_the_obstacle() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        // Columns 6 and 7 are the sensor's right (column 0 is its left).
        for row in 3..5 {
            for col in 6..8 {
                f.distance_mm[row * 8 + col] = 400;
                f.status[row * 8 + col] = 5;
            }
        }
        model.observe(&f, &at);
        assert_eq!(model.summary(&at).unwrap().away, 1.0);
    }

    /// A wall patch straight ahead whose returns the sensor itself calls poor — a sigma of
    /// centimetres, as the floor gives a row that grazes it — is no obstacle to a model told to
    /// ask; the same patch with a wall's millimetre of sigma is, and so is the poor one to the
    /// model as shipped, and to a frame from a `tofd` that reports no sigma at all.
    #[test]
    fn a_return_the_sensor_calls_poor_is_no_obstacle_when_asked() {
        let at = upright(1000 * MS, [0.0; 3]);
        let patch = |sigma: Option<u16>, status: u8| {
            let mut f = wall_ahead(at.t_ns, 400);
            for st in f.status.iter_mut().filter(|st| **st == 5) {
                *st = status;
            }
            if let Some(sigma) = sigma {
                f.sigma_mm = vec![sigma; 64];
                f.signal_kcps = vec![40; 64];
            }
            f
        };
        let asked = || Model {
            quality: Some(Quality {
                statuses: vec![5, 9],
                max_sigma_mm: 5.0,
                min_signal_kcps: 0.0,
            }),
            ..Model::default()
        };
        let ahead = |mut model: Model, f: &proto::TofFrame| {
            model.observe(f, &at);
            model.summary(&at).unwrap().ahead_m
        };

        assert!(ahead(Model::default(), &patch(Some(15), 5)) < 0.3);
        assert_eq!(ahead(asked(), &patch(Some(15), 5)), f64::INFINITY);
        assert!(ahead(asked(), &patch(Some(2), 5)) < 0.3);
        assert!(ahead(asked(), &patch(None, 5)) < 0.3, "no sigma, no gate");
        // A status ST does not call valid, however sure the sensor is of the range.
        assert!(ahead(Model::default(), &patch(Some(2), 4)) < 0.3);
        assert_eq!(ahead(asked(), &patch(Some(2), 4)), f64::INFINITY);
        // The beam was still looked along: the path counts as seen.
        let mut model = asked();
        model.observe(&patch(Some(15), 5), &at);
        assert!(model.summary(&at).unwrap().age_s < FRESH_S);
    }

    /// What a sensor sees of a flat floor, and of a wall across it `wall_m` ahead of the trunk if
    /// there is one, when it sits `tip` further down than the head's kinematics say and reports
    /// its distance along the optical axis — as Dukki's does.
    fn tipped_view(at: &Sample, tip: f64, wall_m: Option<f64>) -> proto::TofFrame {
        let reprojector = Reprojector::alpha();
        let sensor = reprojector.sensor_in_trunk(at.head);
        let quat = sensor.quat * kinematics::Quat::from_axis_angle([0.0, 1.0, 0.0], tip);
        let height = sensor.pos[2] + at.trunk_height_m.unwrap();
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        for (i, beam) in reprojector.beams().iter().enumerate() {
            let d = quat.rotate(*beam);
            let to_floor = if d[2] < -1e-3 {
                height / -d[2]
            } else {
                f64::INFINITY
            };
            let to_wall = wall_m.map_or(f64::INFINITY, |x| (x - sensor.pos[0]) / d[0]);
            let r = to_floor.min(to_wall);
            if r < 1.4 {
                f.distance_mm[i] = (1000.0 * r * beam[0]).round() as i16;
                f.status[i] = 5;
            }
        }
        f
    }

    /// The floor ahead of a sensor tipped 3° down reads as low obstacles a stride away, and the
    /// duck stops for them; with the mapper's reading of the floor it does not — and a wall is
    /// still a wall.
    #[test]
    fn the_floor_is_floor_to_a_sensor_tipped_down_when_read_as_the_mapper_reads_it() {
        let tip = 3f64.to_radians();
        let mut at = upright(1000 * MS, [0.0; 3]);
        at.trunk_height_m = Some(0.12);
        let floor = tipped_view(&at, tip, None);

        let mut shipped = Model::default();
        shipped.observe(&floor, &at);
        assert!(
            !shipped.hazards.is_empty(),
            "the phenomenon: bare floor leaves hazards in the shipped model"
        );

        let mut ruled = Model {
            floor: Some(FloorRule::mapper()),
            ..Model::default()
        };
        ruled.observe(&floor, &at);
        assert!(
            ruled.hazards.is_empty(),
            "{} hazards on bare floor",
            ruled.hazards.len()
        );
        assert_eq!(ruled.summary(&at).unwrap().ahead_m, f64::INFINITY);

        let wall = tipped_view(&at, tip, Some(0.6));
        let mut ruled = Model {
            floor: Some(FloorRule::mapper()),
            ..Model::default()
        };
        ruled.observe(&wall, &at);
        let ahead = ruled.summary(&at).unwrap().ahead_m;
        assert!(
            (ahead - (0.6 - BEAK_M)).abs() < 0.06,
            "a wall 0.6 m ahead reads {ahead:.2} m from the beak"
        );
    }

    /// What a sensor tipped `tip` down and standing `low_m` higher over the floor than the
    /// kinematics say sees of a step `step_m` high whose front is `front_m` ahead of the trunk.
    fn low_step_view(
        at: &Sample,
        tip: f64,
        low_m: f64,
        step_m: f64,
        front_m: f64,
    ) -> proto::TofFrame {
        let reprojector = Reprojector::alpha();
        let sensor = reprojector.sensor_in_trunk(at.head);
        let quat = sensor.quat * kinematics::Quat::from_axis_angle([0.0, 1.0, 0.0], tip);
        let height = sensor.pos[2] + at.trunk_height_m.unwrap() + low_m;
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        for (i, beam) in reprojector.beams().iter().enumerate() {
            let d = quat.rotate(*beam);
            if d[2] > -1e-3 {
                continue;
            }
            let to_floor = height / -d[2];
            let to_top = (height - step_m) / -d[2];
            let to_front = (front_m - sensor.pos[0]) / d[0];
            let r = if sensor.pos[0] + to_top * d[0] >= front_m {
                to_top
            } else if to_front < to_floor {
                to_front
            } else {
                to_floor
            };
            if r < 1.4 {
                f.distance_mm[i] = (1000.0 * r * beam[0]).round() as i16;
                f.status[i] = 5;
            }
        }
        f
    }

    /// Dukki's floor reads 2 cm under zero, so with the mapper's margin on top a step 4.5 cm
    /// high a stride ahead was floor, and the duck walked into it. With the offset it is a hit;
    /// the bare floor still is not, near or far.
    #[test]
    fn a_low_step_is_seen_once_the_floor_reads_at_zero() {
        let tip = 3f64.to_radians();
        let mut at = looking_down(1000 * MS, [0.0; 3]);
        at.trunk_height_m = Some(0.12);
        let step = low_step_view(&at, tip, 0.02, 0.045, 0.32);
        let bare = low_step_view(&at, tip, 0.02, 0.0, 0.32);
        let with = |offset_m: f64| Model {
            floor: Some(FloorRule {
                offset_m,
                ..FloorRule::mapper()
            }),
            ..Model::default()
        };

        let mut as_it_was = with(0.0);
        as_it_was.observe(&step, &at);
        assert!(
            as_it_was.hazards.is_empty(),
            "the phenomenon: a 4.5 cm step is floor to a floor that reads 2 cm low"
        );

        let mut corrected = with(0.02);
        corrected.observe(&step, &at);
        let ahead = corrected.summary(&at).unwrap().ahead_m;
        assert!(
            ahead < 0.32 - BEAK_M + 0.12,
            "the step 0.32 m ahead reads {ahead:.2} m from the beak"
        );

        let mut corrected = with(0.02);
        corrected.observe(&bare, &at);
        assert!(
            corrected.hazards.is_empty(),
            "{} hazards on bare floor",
            corrected.hazards.len()
        );
    }

    #[test]
    fn frames_pair_with_the_nearest_sample() {
        let mut history = History::default();
        for k in 0..60u64 {
            history.push(upright(k * 20 * MS, [k as f64, 0.0, 0.0]));
        }
        let nearest = history.nearest(41 * 20 * MS + 3 * MS).unwrap();
        assert_eq!(nearest.pose[0], 41.0);
    }
}
