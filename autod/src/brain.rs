//! The behaviour: a randomised state machine on an energy model.
//!
//! Ported from the runtime's `autonomous.rs` (`docs/design/autonomous.md` §4), minus Held,
//! Startle and Preen, and with Wander walking to goal points in the odometry frame rather than
//! holding random headings. Chasing a laser dot and playing with the ball are `robotd`'s to drive
//! (`laser.rs`, `soccer.rs`); here is only when the duck feels like it, and when it has had enough. **Pure decision-making**: it never touches a socket. Every tick it
//! takes a [`World`] and returns a [`Step`] of targets and one-shot events, and `main.rs` turns
//! those into intents. That is what lets the soak test below run ten minutes of duck in a
//! millisecond.
//!
//! The goal is believability. It should spend most of its time *not* walking, and never move in
//! straight mechanical lines.
//!
//! **Head pitch is "positive = look up"** here, the runtime's v1.5 convention. The alpha's
//! `+head_pitch` looks down, and `main.rs` flips it on the way out.

use crate::map::{self, Grid, Se2};
use crate::obstacle::{FRESH_S, Obstacle, REACT_M, STALE_S, STOP_M};
use crate::plan::{Field, Route};

/// What the microphone heard this tick, already cleared of the duck's own voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Heard {
    /// A sharp transient: a clap, a bang.
    Noise,
    /// Someone talking to the duck.
    Voice,
}

/// A voice-bank tag, as `robot.sound` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sound {
    Chirp,
    Coo,
}

/// Something the duck has a word to say about. `main.rs` asks `sayd` for one of that occasion's
/// phrases (`say/phrases.txt`); the brain only decides when. Off unless [`Options::speak`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Remark {
    /// Switched on and up: the first thing it says.
    Hello,
    /// The floor ends ahead, at an edge not met before.
    Edge,
    /// Stopped three times running with nowhere to go.
    BoxedIn,
    /// Something in the way ended a walk.
    Blocked,
    /// The map has lost where the duck is.
    Lost,
    /// The map has found it again.
    Found,
    /// Somebody spoke to it.
    Voice,
    /// A hand on its head.
    Petted,
    /// Setting off on a walk.
    Explore,
    /// Running low on energy.
    Tired,
    /// Nothing in particular, standing about.
    Idle,
    /// Stopping to look around.
    Survey,
    /// Nothing in particular, whatever it is doing: it has been quiet too long
    /// ([`Options::muse_s`]).
    Musing,
    /// Setting off towards somebody it has seen ([`Options::greet`]). `main.rs` knows who.
    Approach,
    /// Standing in front of them.
    Greet,
    /// Arrived, and nobody is there any more.
    Missed,
}

impl Remark {
    /// The occasion's name in the phrases file.
    pub fn occasion(self) -> &'static str {
        match self {
            Remark::Hello => "hello",
            Remark::Edge => "edge",
            Remark::BoxedIn => "boxed_in",
            Remark::Blocked => "blocked",
            Remark::Lost => "lost",
            Remark::Found => "found",
            Remark::Voice => "voice",
            Remark::Petted => "petted",
            Remark::Explore => "explore",
            Remark::Tired => "tired",
            Remark::Idle => "idle",
            Remark::Survey => "survey",
            Remark::Musing => "musing",
            Remark::Approach => "approach",
            Remark::Greet => "greet",
            Remark::Missed => "missed",
        }
    }
}

/// The least time between two remarks, seconds. A duck that comments on everything is a radio.
const REMARK_GAP_S: f64 = 12.0;
/// The edge of a stair is said whatever was said just before it, but not again for this long:
/// turning away along an edge marks it in several places, and one remark covers them.
const EDGE_REMARK_GAP_S: f64 = 30.0;
/// Standing about, the wait for the next idle remark is drawn from this, seconds.
const IDLE_REMARK_S: (f64, f64) = (50.0, 160.0);
/// Below this energy the duck says it is tired, once, until it is back above
/// [`RESTED_ENERGY`].
const TIRED_ENERGY: f64 = 0.25;
const RESTED_ENERGY: f64 = 0.5;

/// Laser tracking, as `robot.state` reports it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Laser {
    /// Tracking is switched on.
    pub on: bool,
    /// A dot is being followed (seen, or remembered for `[laser] memory_ms`).
    pub dot: bool,
}

/// Autonomous soccer, as `robot.state` reports it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ball {
    /// Autonomous soccer is switched on.
    pub on: bool,
    /// A ball is being played with (seen, or remembered).
    pub seen: bool,
    /// Kicks started since autonomous soccer was switched on.
    pub kicks: u32,
}

/// What `mapd` says about where the robot is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MapFix {
    /// No map: `mapd` is not running, not mapping, or not answering. The brain walks on odometry
    /// alone, as it did before there was a map.
    Off,
    /// The map does not know where the robot is: it was carried, fell, has just booted, or what
    /// it sees stopped matching.
    Lost,
    /// The map is checking the robot is where it was (`sat`: it stood up from a sit, which a
    /// carry while seated would look like too; `bumped`): it searches nearby, and a stop or two
    /// settles it. One survey, then life as usual — a duck that sat by itself must not spend a
    /// minute and a half looking around as if it had been carried off.
    Unsure,
    /// Where the odometry frame sits in the map (see [`map::offset`]).
    Known(Se2),
}

/// Somebody to walk up to and greet ([`Options::greet`]): a person or a pet the camera has
/// found, where the memory of things (`things.rs`) has it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Friend {
    /// Where it stands, in the map's frame.
    pub at: [f64; 2],
    /// Seconds since the camera last found it there.
    pub age_s: f64,
    /// Somebody to look up at (a person), not across at (a cat).
    pub tall: bool,
}

/// Everything the brain reads, once a tick.
#[derive(Debug, Clone, Copy)]
pub struct World {
    /// Something else owns the robot right now: a skill or a sit transition is running, or the
    /// robot is down. The brain holds still and its clock stops.
    pub busy: bool,
    pub petting: bool,
    pub heard: Option<Heard>,
    /// A ground-pick policy is loaded.
    pub can_ground_pick: bool,
    /// A sit/stand policy is loaded, so naps are possible.
    pub can_sit_stand: bool,
    /// The robot is seated.
    pub sitting: bool,
    /// What the head ToF says is ahead. `None` when there is no ToF at all, and the duck then
    /// never walks: freshness can never be met.
    pub obstacle: Option<Obstacle>,
    /// What is nearest ahead, inside the stop distance, is not a thing in the way but the floor
    /// ending (`obstacle::DropRule`). Where that stops the duck is never walked to again.
    pub drop_ahead: bool,
    /// The floor looks to end somewhere ahead, inside [`DROP_CAUTION_M`] (`Model::drop_caution`):
    /// which way to bear to keep off it, +1 left, −1 right, 0 for neither. The walk slows to
    /// [`DROP_CAUTION_VX`] and bears that way, so that what stops the duck at the edge is not a
    /// stop from full pace, and an edge come at from an angle is turned from before it is met.
    pub drop_caution: Option<f64>,
    /// Odometry `[x, y, yaw]`, for the novelty grid and wander headings.
    pub pose: [f64; 3],
    pub laser: Laser,
    pub ball: Ball,
    pub map: MapFix,
    /// Somebody to greet, if the camera has found anybody: the one being visited while a visit
    /// is on, and otherwise whoever is due one. `None` on a robot that greets nobody.
    pub friend: Option<Friend>,
}

/// What the brain is about, for somebody watching (`autod --status-socket`). Places are in the
/// brain's frame: the map's once the map has known where the duck is, odometry's until then.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Status {
    pub state: String,
    pub energy: f64,
    /// `known`, `lost`, `unsure` or `off`: the map's word on where the duck is.
    pub fix: &'static str,
    pub in_map: bool,
    pub pose: [f64; 3],
    /// A walk's way on from here: the corner it is making for first, its goal last.
    pub route: Vec<[f64; 2]>,
    /// Whether that way was planned over the map, or is a straight line.
    pub planned: bool,
    /// A turn towards the next corner under way: `walked` or `spot`.
    pub turn: Option<&'static str>,
    pub stops: Vec<StopMark>,
    /// Goals of routes an obstacle ended, not goals again for a while.
    pub failed: Vec<[f64; 2]>,
    /// Where the somebody being walked up to or greeted is.
    pub visit: Option<[f64; 2]>,
}

/// Where the duck was stopped, and is keeping off.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StopMark {
    pub at: [f64; 2],
    /// Seconds since; `None` for a drop, which is not forgotten.
    pub age_s: Option<f64>,
    pub drop: bool,
}

/// One tick's output. Targets are smoothed by `robotd` (and by `head_alpha`); events are edges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// `[vx, vy, vyaw]`, m/s and rad/s.
    pub cmd: [f64; 3],
    /// `[neck_pitch, head_pitch, head_yaw, head_roll]`, radians, head pitch positive up.
    pub head: [f64; 4],
    /// The per-tick EMA rate this head target wants (see `robot.head`'s `alpha`).
    pub head_alpha: f64,
    /// Body pose `[z, pitch, roll]`, meaningful while `body_active`.
    pub body: [f64; 3],
    pub body_active: bool,
    /// Mouth opening, 0..1.
    pub mouth: f64,
    pub sound: Option<Sound>,
    /// A word to say, this tick. `None` on a robot that does not speak.
    pub remark: Option<Remark>,
    pub ground_pick: bool,
    /// `robot.do sit_toggle`: sit down when standing, stand up when seated.
    pub sit_toggle: bool,
    /// The wheee ride plays while this is held (zoomies).
    pub wheee: bool,
    /// Laser tracking should be switched on: a level, which `main.rs` holds `robotd` to.
    pub laser: bool,
    /// Autonomous soccer should be switched on: a level, likewise.
    pub soccer: bool,
    /// `robotd` is driving — a dot or the ball — so the legs and the head are not the brain's:
    /// `cmd` and `head` are zero, and `main.rs` sends them as zero, which `robotd` reads as nobody
    /// asking.
    pub hands_off: bool,
}

/// What the obstacle gate did to a walking command, one tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// Fresh data, nothing close: as asked.
    Clear,
    /// The path was seen a while ago: half speed.
    Aging,
    /// The path is unseen: no advancing at all.
    Unseen,
    /// Something within `REACT_M`: slowed and steering away.
    Reacting,
    /// Something within `STOP_M`: stopped, turning away.
    Stopped,
}

/// One wander bout, for the line logged when it ends. Its job is to say *why* a duck did not get
/// far: a duck that sat at its start because the ToF never saw the path reads very differently
/// here from one that kept turning back.
#[derive(Debug, Clone, Copy, Default)]
struct Bout {
    start: [f64; 3],
    goal: [f64; 2],
    reached: bool,
    /// Metres walked by odometry — against the net displacement, how much the duck strayed off
    /// the straight line — and metres the commands asked for, which against the walked metres is
    /// how well the gait tracks the twist.
    path_m: f64,
    asked_m: f64,
    /// The closest it has been to the goal, and when (bout time) it last got meaningfully closer.
    best_left_m: f64,
    progress_at: f64,
    /// Seconds the duck wanted to walk and the gate said: as asked / half speed / not at all /
    /// slowed for something close.
    clear_s: f64,
    aging_s: f64,
    unseen_s: f64,
    reacting_s: f64,
    stopped: bool,
}

impl Bout {
    fn starting(pose: [f64; 3], goal: [f64; 2]) -> Self {
        Self {
            start: pose,
            goal,
            best_left_m: (goal[0] - pose[0]).hypot(goal[1] - pose[1]),
            ..Self::default()
        }
    }

    fn count(&mut self, gate: Gate, dt: f64) {
        match gate {
            Gate::Clear => self.clear_s += dt,
            Gate::Aging => self.aging_s += dt,
            Gate::Unseen => self.unseen_s += dt,
            Gate::Reacting => self.reacting_s += dt,
            Gate::Stopped => self.stopped = true,
        }
    }

    fn log(&self, pose: [f64; 3]) {
        let goal_m = (self.goal[0] - self.start[0]).hypot(self.goal[1] - self.start[1]);
        tracing::info!(
            covered_m = format!(
                "{:.2}",
                (pose[0] - self.start[0]).hypot(pose[1] - self.start[1])
            ),
            goal_m = format!("{goal_m:.2}"),
            left_m = format!(
                "{:.2}",
                (self.goal[0] - pose[0]).hypot(self.goal[1] - pose[1])
            ),
            reached = self.reached,
            path_m = format!("{:.2}", self.path_m),
            asked_m = format!("{:.2}", self.asked_m),
            clear_s = format!("{:.1}", self.clear_s),
            aging_s = format!("{:.1}", self.aging_s),
            unseen_s = format!("{:.1}", self.unseen_s),
            reacting_s = format!("{:.1}", self.reacting_s),
            stopped = self.stopped,
            "wander bout over"
        );
    }
}

/// Default (calm) head smoothing. Soft, so stepwise glance targets round off into animal motion.
const CALM_HEAD_ALPHA: f64 = 0.15;

/// Mouth-open animation length for one quack.
const QUACK_ANIM_S: f64 = 0.45;

/// Wander goals: how far away they are picked, metres. Far enough that a bout crosses a room
/// rather than shuffling, near enough that odometry — believed perfect until there is SLAM — has
/// not drifted much by the time the duck gets there.
const GOAL_DISTANCES: [f64; 3] = [1.0, 2.0, 3.0];
/// Directions tried per goal pick.
const GOAL_DIRECTIONS: usize = 16;
/// A goal this close is reached.
const GOAL_REACHED_M: f64 = 0.25;
/// A bout gives up on its goal after this long without getting `GOAL_PROGRESS_M` closer — a timer
/// from the distance and the commanded speed ended bouts short, because the gait does not walk
/// as fast as it is asked to, and by a margin that differs between the twin and a robot.
const GOAL_PATIENCE_S: f64 = 8.0;
const GOAL_PROGRESS_M: f64 = 0.1;
/// Even making progress, a bout ends after this: a goal it is still crawling toward is a duck
/// that should stop and look around anyway.
const BOUT_MAX_S: f64 = 90.0;
/// Inside this, the duck slows toward the goal instead of overshooting it.
const GOAL_SLOW_M: f64 = 0.4;
/// Where an obstacle stopped the duck is remembered this long (s, behaviour clock), and a goal
/// whose path passes within `BLOCKED_M` of it is not picked again — or the next goal is the same
/// wall from the same side.
const BLOCKED_S: f64 = 300.0;
const BLOCKED_M: f64 = 0.4;

/// The slowest forward command the gait actually walks at, m/s. Below it the walking policy
/// stands still with its label still saying `walk` — measured on the twin: legs at rest under
/// ~0.12 m/s, and a gait that would not *start* from a standstill at 0.14. Everything that scales
/// the walking speed down (aging ToF data, closing on an obstacle, arriving at a goal) used to land
/// there, which is a duck that stops for no visible reason and gives up on its goal.
const MIN_WALK_VX: f64 = 0.15;
/// A walk starts with this long at full speed, which is what gets the gait going.
pub const START_KICK_S: f64 = 0.6;

/// Novelty grid cell size (metres). Coarse on purpose: "have I hung around this half-metre
/// patch" is the right granularity for boredom.
const CELL_M: f64 = 0.5;

/// How long a ground pick may go unacknowledged before the brain decides it was refused.
/// `robotd` takes it up on the next tick, and the state stream says so a tick later, so a pick
/// that was going to run is visibly busy well inside this.
const PICK_ACK_S: f64 = 1.5;

/// Below this energy the duck stops chasing the dot (laser tracking off) and rests; above
/// `LASER_RESTED_E` it plays again. The gap is what keeps it from flicking on and off.
const LASER_TIRED_E: f64 = 0.2;
const LASER_RESTED_E: f64 = 0.45;
/// A chase ends once no dot has been followed for this long: whoever held the laser stopped.
const LASER_LOST_S: f64 = 2.0;

/// Ball play needs this much energy to start, and ends below `BALL_TIRED_E`.
const BALL_MIN_E: f64 = 0.35;
const BALL_TIRED_E: f64 = 0.2;
/// How long to look for a ball before deciding there is none around.
const BALL_SEARCH_S: f64 = 20.0;
/// A ball not seen for this long, once found, has rolled away for good — or been picked up.
const BALL_LOST_S: f64 = 15.0;
/// After a search that found nothing, how long before looking again; doubled for every miss in
/// a row, up to `BALL_RETRY_MAX_S`. A room with no ball in it stops costing a spin every minute.
const BALL_RETRY_S: f64 = 180.0;
const BALL_RETRY_MAX_S: f64 = 1800.0;
/// Seconds of play that make the duck fully bored of the ball. Boredom shortens the next game and
/// makes one less likely; it wears off over `BALL_FORGET_S`.
const BALL_BORED_S: f64 = 300.0;
const BALL_FORGET_S: f64 = 1200.0;

/// A survey: standing still with the head sweeping side to side, so the map gets a wide view of
/// this place (`mapping-design.md` §2: the map grows only where the robot stops and looks).
const SURVEY_S: (f64, f64) = (4.0, 6.0);
const SURVEY_YAW: f64 = 0.9;
/// With [`Options::survey_stops`]: a stand this far from the last survey, or turned this far from
/// it, is a new place to the map, and is surveyed.
/// With [`Options::clear_turns`]: the way ahead must read clear for this long before the turn
/// ends, so one frame between two chair legs is not an opening.
const CLEAR_HOLD_S: f64 = 0.3;
/// With [`Options::clear_turns`]: a walk cut short goes on after the turn while it has more than
/// this left of what it set out to cover, and for at most this many turns.
const OUTING_LEFT_M: f64 = 0.3;
const OUTING_TURNS: u8 = 8;
/// With [`Options::plan`]: a corner of a route counts as passed this close to it.
const WAYPOINT_M: f64 = 0.2;
/// Goals nearer than this, as the crow flies, are not worth a walk; and a goal further than
/// `PLAN_FAR_M` by its route earns nothing more for being further — a walk of a metre and a half
/// and a look around maps a room better than one long walk across it.
const PLAN_MIN_M: f64 = 0.4;
const PLAN_FAR_M: f64 = 1.5;
/// Where an obstacle stopped the duck, the floor this far round is shut to routes.
const PLAN_SHUT_M: f64 = 0.2;
/// An obstacle stop on a route is answered with a new route this many times in one walk.
const MAX_REPLANS: u8 = 3;
/// A goal whose route an obstacle ended, and the floor this far round it, is not a goal again for
/// as long as the obstacle is remembered: the way there is not what the map says it is.
const PLAN_FAILED_M: f64 = 0.4;
/// How long the planner keeps off the ground where an obstacle stopped the duck, and off the
/// goals of routes that failed. Much shorter than [`BLOCKED_S`]: a wall the map holds shuts the
/// way by itself, so what this remembers is what the map does not — a person's feet, a misread —
/// and in a small room a few minutes of those close every way out (Dukki, 2026-12-07: 31 stops
/// in three and a half minutes left the flood four cells of a map with 5 m² of floor).
const PLAN_SHUT_S: f64 = 60.0;
/// On a route, an obstacle inside the stop distance while the next corner is further than this
/// off the nose is not on the way: the duck turns to the corner on the spot and judges what is
/// ahead of it then.
const ROUTE_FACING_RAD: f64 = 0.3;
/// With `survey_stops`, a walk an obstacle ended is followed by a survey when the last one was at
/// least this long ago (and the duck has moved since): what stopped it is news for the map.
const SURVEY_GAP_S: f64 = 15.0;
/// Under this energy a keen duck ([`Options::keen`]) rests like any other.
const KEEN_MIN_E: f64 = 0.25;
/// With [`Options::walk_turns`]: the most a turn is walked at (m/s). At nine tenths of a 1 rad/s
/// turn that is a circle of 0.28 m radius.
const ARC_VX: f64 = 0.25;
/// The ground a walked turn crosses must be floor the map has seen clear for this far to either
/// side of it. Wider than the body: a gait that turns slower than it is asked walks a wider circle.
const ARC_ROOM_M: f64 = 0.3;
/// A walked turn is checked this much further round than the goal's bearing: the duck is not where
/// it was when its nose comes onto the goal.
const ARC_OVER_RAD: f64 = 0.3;
/// The goal must be this much further off than the circle walked is wide, or the duck walks round
/// it and never comes to face it.
const ARC_GOAL_M: f64 = 0.1;
/// A drop, or the warning of one, this far ahead of the beak slows the walk to
/// [`DROP_CAUTION_VX`] and bears it away at [`DROP_STEER`] rad/s.
pub const DROP_CAUTION_M: f64 = 0.8;
const DROP_CAUTION_VX: f64 = 0.2;
const DROP_STEER: f64 = 0.8;
/// Stopped by a drop while standing or turning this near a place already marked as one, the
/// duck is at the same edge and marks nothing more.
const DROP_MARKED_NEAR_M: f64 = 0.5;
/// A place marked as where the floor ends warns as the sensor's own warning does
/// ([`World::drop_caution`]) when it is this near the way ahead, to either side, and inside
/// [`DROP_CAUTION_M`] of the beak.
const MARKED_CAUTION_HALF_M: f64 = 0.35;
/// And stops the duck, as a drop the sensor reads does, this far short of the mark: the mark is a
/// tenth of a metre past where the beak was when the sensor stopped it, so the duck stops a fifth
/// of a metre further back than it did then. The sensor's stop is only as early as the edge came
/// into its view: at the top of a flight of stairs, 17/12/2026, an edge marked 42 s before and
/// 0.34 m along was come at round the end of a wall, seen 0.4 s before the beak was on it, and
/// walked over.
const MARKED_STOP_M: f64 = 0.3;
/// No side glance while the walk turns faster than this, rad/s: the ground it is turning onto is
/// ground the depth sensor has not seen, and the head belongs on it.
const GLANCE_MAX_WZ: f64 = 0.3;
/// Walking, the head looks at where the duck will be this far on, so the depth sensor is on the
/// ground the feet are about to cross.
const LOOK_AHEAD_M: f64 = 0.4;
/// What a walking gait makes of a turn asked for: nothing below the first, and above it this
/// much of the rest. Measured on Dukki, 07/12/2026, walking at 0.25 to 0.5 m/s: asked 0.2, 0.4
/// and 0.6 rad/s, it turned at 0.06, 0.17 and 0.37.
const WALK_TURN_SLACK: f64 = 0.25;
const WALK_TURN_GAIN: f64 = 1.1;
/// Further than this off the goal's bearing, the turn comes first: on the spot, or walked.
const TURN_FIRST_RAD: f64 = 0.7;
const SURVEY_MOVED_M: f64 = 0.3;
const SURVEY_TURNED_RAD: f64 = 1.0;
/// Lost, the duck stays put and surveys — turning a little between surveys — rather than walking
/// off and making the search harder. For this long at most: a map that never recognises the place
/// is not a reason to stop living, and stops made while lost still become an island the map can
/// join later.
const LOST_PATIENCE_S: f64 = 90.0;
/// A friend is walked up to from no further than this, metres as the crow flies, and by no
/// longer a way than [`VISIT_ROUTE_MAX_M`]: the duck says hello to who is in the room, and does
/// not cross the house for it.
const VISIT_MAX_M: f64 = 3.0;
const VISIT_ROUTE_MAX_M: f64 = 5.0;
/// Seen this lately, a friend is there now: reason enough to drop a walk or a look around for.
const VISIT_FRESH_S: f64 = 2.0;
/// Seen this lately, it is still worth setting off for when the duck was about to pick
/// something to do anyway: a survey sweeps the head past somebody and is over seconds later.
const VISIT_RECENT_S: f64 = 6.0;
/// Arrived, and not seen for this long: nobody is there.
const VISIT_GONE_S: f64 = 8.0;
/// The floor to greet somebody from is looked for from a little inside the stand-off to this
/// far outside it, metres.
const VISIT_SPOT_M: f64 = 0.4;
/// A wall of the map's this near where somebody is may be them, and does not hide them.
const VISIT_SELF_M: f64 = 0.3;
/// A friend who has moved this far from where the way was set for is walked to afresh, at most
/// every [`VISIT_REAIM_S`]: where the camera puts somebody wanders by a hand's width or two.
const VISIT_MOVED_M: f64 = 0.35;
const VISIT_REAIM_S: f64 = 1.5;
/// Within this of the stand-off from them, the duck has arrived, wherever the way was leading;
/// and within [`VISIT_GOAL_M`] of the end of the way, wherever they are.
const VISIT_REACHED_M: f64 = 0.1;
const VISIT_GOAL_M: f64 = 0.12;
/// Something in the way this near where the friend is, towards it, and within
/// [`VISIT_THEM_M`] of as far off as the friend is, is the friend: the camera puts somebody a
/// hand's width or two out, and legs have a width of their own.
const VISIT_NEAR_M: f64 = 1.0;
const VISIT_THEM_M: f64 = 0.45;
const VISIT_TOWARDS_RAD: f64 = 0.6;
/// The longest a walk up to somebody lasts, seconds.
const VISIT_MAX_S: f64 = 40.0;
/// After a visit, none for this long: a duck that greets the same legs every ten seconds is a
/// nuisance. Which friend is due a visit at all is `main.rs`'s to say.
const VISIT_GAP_S: f64 = 30.0;
/// A way to a friend that was not found is not looked for again for this long.
const VISIT_RETRY_S: f64 = 4.0;
/// Too tired to go visiting below this.
const VISIT_MIN_E: f64 = 0.2;
/// A greeting lasts this long, seconds; a look round for somebody who has gone, [`MISSED_S`].
const GREET_S: (f64, f64) = (4.0, 6.0);
const MISSED_S: f64 = 3.5;
/// Further off to one side than this, the body turns to face who it greets; the head does the
/// rest.
const GREET_FACING_RAD: f64 = 0.5;
/// Goals keep this far from a wall the map knows, along the whole path.
const MAP_WALL_M: f64 = 0.15;
/// How far around a goal counts towards "what is there to discover", and how much that weighs
/// against the novelty grid's dwell.
const DISCOVER_M: f64 = 0.5;
const DISCOVER_WEIGHT: f64 = 1.0;

/// Walking backwards, by odometry: forward speed below this (m/s, smoothed over `BACK_TAU`). The
/// brain never asks for it — the head ToF looks ahead only, and nothing sees behind — so backing up
/// is something else moving the robot: autonomous soccer lining up a kick, or the gait stepping to
/// keep its balance under a body pose.
const BACK_V: f64 = -0.04;
const BACK_TAU: f64 = 0.4;
/// Backing up with a wall the map knows (or a spot where the ToF stopped the duck) this close
/// behind is stopped at once: whatever was moving the robot is ended, and it steps away.
const REAR_M: f64 = 0.35;
/// No body pose that leans the robot (Stretch, Dance) with a wall this close behind.
const REAR_POSE_M: f64 = 0.40;
/// How long the step away from a wall behind lasts.
const BRACE_S: f64 = 1.0;
/// The walking policy drifts backwards when it turns in place. With a wall this close behind, a
/// turn creeps forward instead of pivoting, when the way ahead is clear.
const CREEP_REAR_M: f64 = 0.45;

/// Wrap an angle to (-π, π].
pub fn wrap_angle(a: f64) -> f64 {
    (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// xorshift64. Good enough for behaviour randomness, no crate needed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    /// Uniform in [-a, a].
    fn sym(&mut self, a: f64) -> f64 {
        self.range(-a, a)
    }
}

/// What a robot can leave out of the brain, or ask more of it. The default is the brain as it has
/// always been; `autod`'s arguments set these (`docs/design/autonomous.md` §7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Pose the body: Stretch, Ruffle and Dance, and the sway of Petted. Off, those three states
    /// are never entered and no body pose is asked for — for a robot whose standing network was
    /// not trained to take one.
    pub body_pose: bool,
    /// Go looking for the ball. Off, autonomous soccer is never switched on.
    pub ball: bool,
    /// Chase a laser dot. Off, laser tracking is kept off.
    pub laser: bool,
    /// Survey wherever the duck comes to a stand having moved [`SURVEY_MOVED_M`] or turned
    /// [`SURVEY_TURNED_RAD`] since its last survey — not only at a goal it reached. For a mapper
    /// that needs the wide view at every stop to believe it.
    pub survey_stops: bool,
    /// Lost, the turn between two surveys goes on until odometry has turned this far, always the
    /// same way round. Zero is the turn as shipped: a second or two, either way. For a mapper
    /// that wants the confirming stop turned at least so far from the first.
    pub lost_turn_rad: f64,
    /// Stopped by an obstacle, turn until the way ahead reads clear — the head looking where the
    /// body points, so that it can — and, if the duck then walks, walk that way. And a walk an
    /// obstacle cut short goes on after the turn until it has covered the ground it set out to
    /// (its goal's distance, by the path walked), so that a small room gets as much walking as a
    /// large one. As shipped the turn lasts a second or two whatever is ahead at the end of it,
    /// the next goal is picked without a look, and a walk ends at the first wall. For a room
    /// where a wall is never far: there the shipped turn ends facing another wall as often as
    /// not, and the duck spends its bouts turning.
    pub clear_turns: bool,
    /// Walk to goals by a route over the map's grid: any floor the map has seen clear that the
    /// body can reach is a goal, and the way there goes round what the map knows is in the way
    /// (`plan.rs`). Without a map that knows where the duck is, and whenever no route is found,
    /// the brain's own straight-line goals are used. As shipped, goals are always straight lines.
    pub plan: bool,
    /// Sit down for a nap. Off, the duck never sits itself down — for a robot whose map loses it
    /// at every sit. A robot somebody else sat down is still stood back up.
    pub nap: bool,
    /// The obstacle gate's two distances, from the beak: inside `react_m` the duck slows and
    /// steers away, inside `stop_m` it stops and turns. As shipped, [`REACT_M`] and [`STOP_M`].
    pub react_m: f64,
    pub stop_m: f64,
    /// How long every start from standing is at full speed, whatever the gate says. As shipped,
    /// [`START_KICK_S`], for a gait that does not start at a low command.
    pub start_kick_s: f64,
    /// How often, from 0 to 1, a walk that has ended, or the survey after it, is followed
    /// straight away by another walk, before the pick of what comes next gets its say. As
    /// shipped, 0: four walks in ten lead to another, and the rest of the time goes on looking
    /// about and standing. For a robot that is out to see the rest of the house. A tired duck
    /// (under [`KEEN_MIN_E`]) rests first all the same.
    pub keen: f64,
    /// On clear ground the duck asks for at least this share (0 to 1) of its top speed, however
    /// tired. As shipped, 0: each stretch is walked at 60 to 100 % of the top speed, less up to a
    /// third as its energy runs down, so a duck that never naps ambles at half its speed for good.
    pub pace: f64,
    /// A turn of more than [`TURN_FIRST_RAD`] towards the goal is made walking, on a circle, where
    /// the map has seen the floor it crosses clear and nothing is near ahead. As shipped every such
    /// turn is made on the spot, which stops the gait at every corner of a route.
    pub walk_turns: bool,
    /// Say things: the brain raises a [`Remark`] where it has a word for what is happening. As
    /// shipped it has none, and quacks.
    pub speak: bool,
    /// How much it has to say, for a duck that speaks: the chance of each remark is multiplied
    /// by this and the waits between remarks divided by it. 1 is the brain as written (a remark
    /// every half minute or so on a walk); 2 has it talk about twice as often.
    pub talk: f64,
    /// The longest the duck goes without saying anything, seconds, for a duck that speaks: after
    /// a silence of this to twice this it says something about nothing in particular
    /// ([`Remark::Musing`]), whatever it is doing, a nap apart. 0, as shipped: it speaks only
    /// when there is an occasion.
    pub muse_s: f64,
    /// Walk up to somebody the camera has found ([`World::friend`]) and greet them: a word on
    /// setting off, a walk to [`Options::greet_m`] short of them, and a greeting there, looking
    /// up at a person. Only with a map that knows where the duck is, which is what the friend's
    /// place is in. As shipped the brain knows nobody.
    pub greet: bool,
    /// How far from somebody the duck stops to greet them, metres, from the middle of its body
    /// to where the camera puts them.
    pub greet_m: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            body_pose: true,
            ball: true,
            laser: true,
            survey_stops: false,
            lost_turn_rad: 0.0,
            clear_turns: false,
            plan: false,
            nap: true,
            react_m: REACT_M,
            stop_m: STOP_M,
            start_kick_s: START_KICK_S,
            keen: 0.0,
            pace: 0.0,
            walk_turns: false,
            speak: false,
            talk: 1.0,
            muse_s: 0.0,
            greet: false,
            greet_m: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum State {
    /// Stand still, head mostly neutral with tiny slow drifts.
    Chill,
    /// Stand still, actively glance in random directions.
    LookAround,
    /// Walk to a goal point in the odometry frame, picked toward space not yet visited.
    Wander,
    /// Rotate in place, usually to pick a new direction.
    TurnInPlace,
    /// A short burst of full-speed scampering with jerky heading changes. Only entered with
    /// fresh, clear ToF data ahead.
    Zoomies,
    /// Crane the head up, lean back, yawn, coo, then a head shake.
    Stretch,
    /// A quick full-body shiver, shaking the feathers back into place.
    Ruffle,
    /// A body-pose groove on the standing gait, the head grooving along.
    Dance,
    /// Inhale, hitch, a violent CHOO with a chirp, ring-down, dazed look around.
    Sneeze,
    /// Run the ground-pick policy and wait for it to finish.
    GroundPick,
    /// Sit, and either doze (head sinking, snapping back awake, dream twitches) or relax seated.
    /// Ends by standing up, usually into a Stretch.
    Nap,
    /// Being petted: melt into the hand, an excited wiggle, or a sleepy melt that can end in a
    /// nap. Exits a moment after the hand leaves.
    Petted,
    /// Chasing a laser dot. `robotd` drives the head and legs; the brain stands aside, quacks,
    /// and gets tired faster than walking.
    Laser,
    /// Playing with the ball: autonomous soccer on, `robotd` driving. Ends when there is no ball
    /// around, when it got away, or when the duck has had enough.
    BallPlay,
    /// Stand still and sweep the head side to side: a wide look at this place, for the map.
    Survey,
    /// Backing into a wall: everything stopped, body pose off, and a short step forward if the way
    /// ahead is clear.
    Brace,
    /// Walking up to somebody the camera has found: a walk like Wander's, to a spot short of
    /// them, the head on the way there.
    Approach,
    /// In front of them: facing them, looking up at a person, a word of greeting. Or, when
    /// nobody is there after all, a look to both sides for them.
    Greet,
}

/// A way to somebody: over the map's seen floor, or the straight line where the map has none.
enum Way {
    Route(Route),
    Straight([f64; 2]),
}

pub struct Brain {
    rng: Rng,
    /// Dice for the remarks alone: whether the duck speaks changes nothing else it does, so a
    /// run with and without a voice is the same walk.
    say_rng: Rng,
    /// The remark raised this tick, taken by [`Brain::step`]'s output.
    remark: Option<Remark>,
    /// Seconds until another remark may be made, and until the floor ending may be remarked on
    /// again.
    remark_cool: f64,
    edge_remark_cool: f64,
    /// Seconds of standing about until the next idle remark.
    idle_remark_in: f64,
    /// Seconds of silence left before a musing ([`Options::muse_s`]); `None` until the first
    /// remark sets it.
    muse_in: Option<f64>,
    greeted: bool,
    said_tired: bool,
    state: State,
    /// Time in the current state (s).
    t_state: f64,
    /// The current state ends when `t_state` reaches this.
    state_dur: f64,
    /// Countdown to the next intra-state retarget (a head glance, a heading change).
    retarget_in: f64,
    /// Persistent targets, re-rolled on retargets so motion is piecewise smooth.
    cmd: [f64; 3],
    head: [f64; 4],
    /// TurnInPlace direction and rate (rad/s, signed).
    turn_rate: f64,
    /// Countdown to the next spontaneous quack (s).
    next_quack_in: f64,
    /// Time since the current quack started; past `QUACK_ANIM_S` means idle.
    quack_t: f64,
    /// Quacks left in the current burst, and the countdown to the next one.
    quacks_left: u32,
    burst_gap_in: f64,
    /// GroundPick: the request went out; and whether the robot has been seen busy with it since.
    pick_pending: bool,
    pick_seen_busy: bool,
    /// Walking speed cap (m/s) and turning cap (rad/s): the pad's.
    max_speed: f64,
    max_turn: f64,
    /// Wander: base forward speed and current yaw command.
    wander_vx: f64,
    /// How long the current stretch of walking forward has lasted, for the start kick.
    walking_s: f64,
    wander_wz: f64,
    /// The turn towards the goal now under way, if one is: walked (`true`) or on the spot. Settled
    /// when the turn starts; a walked turn that meets something goes on on the spot.
    turn_walked: Option<bool>,
    /// Where this bout is going, in the odometry frame. Odometry is believed perfect: there is no
    /// SLAM yet, and a goal a few metres off is reached before drift matters.
    goal: Option<[f64; 2]>,
    /// Where obstacles stopped the duck, `(point, clock)`, so goals avoid them.
    blocked: Vec<([f64; 2], f64)>,
    /// This tick's [`World::drop_ahead`] and [`World::drop_caution`].
    drop_ahead: bool,
    drop_caution: Option<f64>,
    /// What this bout did, for the line logged when it ends.
    bout: Bout,
    /// Wander glances: true while a brief side glance is held, and the countdown to toggling.
    glancing: bool,
    glance_in: f64,
    /// Nap: doze vs seated-relax flavour, the sit/stand requests sent, the doze droop phase
    /// (below zero is an awake pause between sinks).
    nap_doze: bool,
    nap_sit_sent: bool,
    nap_stand_sent: bool,
    /// A dot woke the duck: once standing, it chases rather than stretches.
    nap_woken: bool,
    droop: f64,
    /// Dream twitches, the sneeze's CHOO latch.
    twitch_in: f64,
    twitch_t: f64,
    sneeze_fired: bool,
    /// Energy, 0..1. Zoomies and walking burn it, chilling and naps restore it, and it shapes the
    /// transition weights, the walking speed and how chatty the duck is — so behaviours arrive in
    /// believable rhythms (a playful burst, a tired lull, a nap, refreshed) rather than uniform
    /// dice rolls.
    energy: f64,
    /// Frustration: each avoidance hard stop adds one, decaying over ~12 s. Three while hot means
    /// boxed in, and the duck breaks out.
    stop_heat: f64,
    /// Answering a voice: the pending reply countdown (≤ 0 is none), its cooldown, and the
    /// listening pose's deadline on the behaviour clock.
    reply_in: f64,
    reply_cool: f64,
    perk_until: f64,
    /// Petted: flavour (0 melt, 1 wiggle, 2 sleepy), when the hand was last felt, next coo.
    pet_flavor: u8,
    pet_last_felt: f64,
    pet_coo_in: f64,
    /// Monotonic behaviour clock: the sum of non-busy dt.
    clock: f64,
    /// Novelty grid: dwell seconds per `CELL_M` cell (odometry frame), decayed over ~15 min.
    visits: std::collections::HashMap<(i32, i32), f32>,
    last_pose: [f64; 3],
    decay_tick: u64,
    /// Too tired for the laser: tracking stays off until energy is back above `LASER_RESTED_E`.
    laser_tired: bool,
    /// Laser: when (state time) a dot was last followed.
    laser_seen_at: f64,
    /// Ball: 0..1, how much of the ball the duck has had lately.
    ball_boredom: f64,
    /// Ball: no new game before this, on the behaviour clock.
    ball_next_try: f64,
    /// Ball: searches in a row that found nothing.
    ball_misses: u32,
    /// This game: when (state time) the ball was last seen, the kick counter it started from, how
    /// many kicks will do, and how long it may last.
    ball_seen_at: Option<f64>,
    ball_kicks_from: Option<u32>,
    ball_kick_goal: u32,
    ball_play_s: f64,
    /// The brain's frame: the map's once `mapd` has had a fix this session, odometry's until then.
    /// `offset` carries odometry into it (identity in odometry's). The novelty grid, goals and
    /// where the way was shut are all kept in it, so they line up with the map and outlive a
    /// reboot with it.
    in_map: bool,
    offset: Se2,
    /// What `mapd` said this tick.
    fix: MapFix,
    /// When (behaviour clock) the map last went lost, while it is.
    lost_since: Option<f64>,
    /// The map's grid, the newest `main.rs` fetched; read in the brain's frame once `in_map`.
    grid: Option<std::sync::Arc<Grid>>,
    /// Visits saved from an earlier boot, in the map's frame, waiting for the first fix.
    saved_visits: Vec<((i32, i32), f32)>,
    /// The wander bout just ended at its goal: survey there.
    survey_next: bool,
    /// Forward speed by odometry, smoothed (m/s, negative is backwards), from the pose of the last
    /// tick the brain saw; and whether this stretch of backing up has been logged.
    back_prev: Option<[f64; 3]>,
    back_v: f64,
    backing_logged: bool,
    /// Last tick's body pose was active — for the log line that says why the duck backed up.
    was_posing: bool,
    /// What this robot leaves out or asks for. `autod` sets it once, before the first step.
    pub options: Options,
    /// Where (odometry) the duck last surveyed, for [`Options::survey_stops`].
    surveyed_at: Option<[f64; 3]>,
    /// When, on the brain's clock.
    surveyed_clock: f64,
    /// A lost duck's turn between surveys, by [`Options::lost_turn_rad`]: how much of it is left,
    /// and which way round every such turn goes while this spell of being lost lasts.
    turn_left: Option<f64>,
    lost_side: f64,
    /// A turn away from an obstacle, by [`Options::clear_turns`]: how far it has turned, and for
    /// how long the way ahead has now read clear.
    seek: Option<(f64, f64)>,
    /// That turn found clear floor: a walk that starts now goes straight ahead.
    goal_ahead: bool,
    /// The walk under way, by [`Options::clear_turns`]: how much of the ground it set out to
    /// cover is left, and how many times an obstacle has turned it.
    outing_m: f64,
    outing_turns: u8,
    /// The corners still to come of the route being walked, after `goal`; whether this walk is
    /// on a route at all; and how many times an obstacle has made it plan again.
    route: Vec<[f64; 2]>,
    planned: bool,
    replans: u8,
    /// Goals of routes an obstacle ended, `(point, clock)`: not planned to again for a while.
    failed: Vec<([f64; 2], f64)>,
    /// The nap about to be entered is somebody else's sit, adopted: allowed even with naps off.
    adopting: bool,
    /// Who the duck is walking up to or greeting, as last heard of (their place is the map's).
    visit: Option<Friend>,
    /// Where they were when the way there was last settled, and when that was.
    visit_aimed: [f64; 2],
    visit_aim_at: f64,
    /// No new visit before this, and when a way to somebody was last looked for and not found,
    /// both on the behaviour clock.
    visit_next: f64,
    visit_tried: f64,
    /// This greeting found nobody there.
    greet_missed: bool,
}

impl Brain {
    pub fn new(max_speed: f64, max_turn: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let next_quack_in = rng.range(4.0, 12.0);
        let mut say_rng = Rng::new(seed ^ 0x5a17_5a17_5a17_5a17);
        let idle_remark_in = say_rng.range(IDLE_REMARK_S.0, IDLE_REMARK_S.1);
        Self {
            rng,
            say_rng,
            remark: None,
            remark_cool: 0.0,
            edge_remark_cool: 0.0,
            idle_remark_in,
            muse_in: None,
            greeted: false,
            said_tired: false,
            state: State::Chill,
            t_state: 0.0,
            state_dur: 3.0,
            retarget_in: 0.0,
            cmd: [0.0; 3],
            head: [0.0; 4],
            turn_rate: 0.0,
            next_quack_in,
            quack_t: QUACK_ANIM_S + 1.0,
            quacks_left: 0,
            burst_gap_in: 0.0,
            pick_pending: false,
            pick_seen_busy: false,
            max_speed: max_speed.max(0.0),
            max_turn: max_turn.max(0.0),
            wander_vx: 0.0,
            walking_s: 0.0,
            wander_wz: 0.0,
            turn_walked: None,
            goal: None,
            blocked: Vec::new(),
            drop_ahead: false,
            drop_caution: None,
            bout: Bout::default(),
            glancing: false,
            glance_in: 0.0,
            nap_doze: false,
            nap_sit_sent: false,
            nap_stand_sent: false,
            nap_woken: false,
            droop: 0.0,
            twitch_in: 8.0,
            twitch_t: 1.0,
            sneeze_fired: false,
            energy: 0.8,
            stop_heat: 0.0,
            reply_in: -1.0,
            reply_cool: 0.0,
            perk_until: -1.0,
            pet_flavor: 0,
            pet_last_felt: -100.0,
            pet_coo_in: 0.0,
            clock: 0.0,
            visits: std::collections::HashMap::new(),
            last_pose: [0.0; 3],
            decay_tick: 0,
            laser_tired: false,
            laser_seen_at: 0.0,
            ball_boredom: 0.0,
            // Not in the first minute: a duck just switched on looks around first.
            ball_next_try: 60.0,
            ball_misses: 0,
            ball_seen_at: None,
            ball_kicks_from: None,
            ball_kick_goal: 0,
            ball_play_s: 0.0,
            in_map: false,
            offset: map::IDENTITY,
            fix: MapFix::Off,
            lost_since: None,
            grid: None,
            saved_visits: Vec::new(),
            survey_next: false,
            back_prev: None,
            back_v: 0.0,
            backing_logged: false,
            was_posing: false,
            options: Options::default(),
            surveyed_at: None,
            surveyed_clock: f64::NEG_INFINITY,
            turn_left: None,
            lost_side: 1.0,
            seek: None,
            goal_ahead: false,
            outing_m: 0.0,
            outing_turns: 0,
            route: Vec::new(),
            planned: false,
            replans: 0,
            failed: Vec::new(),
            adopting: false,
            visit: None,
            visit_aimed: [0.0; 2],
            visit_aim_at: 0.0,
            visit_next: 0.0,
            visit_tried: f64::NEG_INFINITY,
            greet_missed: false,
        }
    }

    /// A turn's forward speed: zero, except with a wall close behind and clear floor ahead, where
    /// the slowest walk keeps the policy's backward drift off the wall.
    fn creep(&mut self, obstacle: &Option<Obstacle>, dt: f64) -> f64 {
        let react = self.options.react_m;
        let clear = obstacle.is_some_and(|o| o.age_s <= FRESH_S && o.ahead_m > react);
        if clear && self.wall_behind(CREEP_REAR_M) {
            self.walkable(MIN_WALK_VX.min(self.max_speed), dt)
        } else {
            0.0
        }
    }

    /// A wall the map knows, or a spot where the ToF stopped the duck, within `d` behind it. Never
    /// without the map's grid: nothing else knows what is behind.
    fn wall_behind(&self, d: f64) -> bool {
        let Some(grid) = self.grid.as_ref().filter(|g| self.in_map && g.has_floor()) else {
            return false;
        };
        let [x, y, yaw] = self.here();
        let (s, c) = yaw.sin_cos();
        let mut r = 0.10;
        while r <= d + 1e-9 {
            let p = [x - r * c, y - r * s];
            if grid.wall_near(p, 0.08)
                || self
                    .blocked
                    .iter()
                    .any(|(b, _)| (b[0] - p[0]).hypot(b[1] - p[1]) < 0.15)
            {
                return true;
            }
            r += 0.05;
        }
        false
    }

    /// What the brain is about, for somebody watching.
    pub fn status(&self) -> Status {
        let walking = self.walking_to_goal();
        Status {
            state: format!("{:?}", self.state),
            energy: self.energy,
            fix: match self.fix {
                MapFix::Known(_) => "known",
                MapFix::Lost => "lost",
                MapFix::Unsure => "unsure",
                MapFix::Off => "off",
            },
            in_map: self.in_map,
            pose: self.here(),
            route: self
                .goal
                .filter(|_| walking)
                .into_iter()
                .chain(self.route.iter().copied().filter(|_| walking))
                .collect(),
            planned: self.planned,
            turn: self
                .turn_walked
                .filter(|_| walking)
                .map(|walked| if walked { "walked" } else { "spot" }),
            stops: self
                .blocked
                .iter()
                .map(|(at, t)| StopMark {
                    at: *at,
                    age_s: t.is_finite().then(|| self.clock - t),
                    drop: t.is_infinite(),
                })
                .collect(),
            failed: self.failed.iter().map(|(p, _)| *p).collect(),
            visit: self.visit.map(|friend| friend.at),
        }
    }

    /// Where the somebody being walked up to or greeted was last heard to be, in the map.
    pub fn visiting(&self) -> Option<[f64; 2]> {
        self.visit.map(|friend| friend.at)
    }

    /// On a walk to a goal: its own (Wander) or somebody's (Approach).
    fn walking_to_goal(&self) -> bool {
        matches!(self.state, State::Wander | State::Approach)
    }

    /// A place in odometry's frame, in the brain's.
    pub fn in_frame(&self, odom: [f64; 2]) -> [f64; 2] {
        map::apply(self.offset, odom)
    }

    /// The newest grid from `mapd`.
    pub fn set_grid(&mut self, grid: std::sync::Arc<Grid>) {
        self.grid = Some(grid);
    }

    /// The novelty grid, for keeping across a reboot — only once it is in the map's frame, since
    /// odometry's frame means nothing after a restart.
    pub fn visits_in_map(&self) -> Option<Vec<((i32, i32), f32)>> {
        self.in_map
            .then(|| self.visits.iter().map(|(k, v)| (*k, *v)).collect())
    }

    /// Visits kept from before, in the map's frame. Merged at the first fix this session.
    pub fn restore_visits(&mut self, visits: Vec<((i32, i32), f32)>) {
        if self.in_map {
            self.merge_visits(visits);
        } else {
            self.saved_visits = visits;
        }
    }

    fn merge_visits(&mut self, visits: Vec<((i32, i32), f32)>) {
        for (cell, w) in visits {
            let slot = self.visits.entry(cell).or_insert(0.0);
            *slot = slot.max(w);
        }
    }

    /// The robot's pose in the brain's frame.
    fn here(&self) -> [f64; 3] {
        map::apply_pose(self.offset, self.last_pose)
    }

    /// The world as it was given, and with it what the duck remembers of where the floor ends
    /// (the marks of [`Remark::Edge`], kept for good): a mark near the way ahead is a warning,
    /// and one just ahead is a drop ahead, whatever the sensor makes of the place this time. It
    /// read the place as a drop once; a second reading waits on the head being turned to it.
    fn with_marked_drops(&self, mut world: World) -> World {
        let [x, y, yaw] = self.here();
        let (sin, cos) = yaw.sin_cos();
        let (mut warned, mut side) = (0usize, 0.0f64);
        let mut nearest: Option<(f64, f64)> = None;
        for (mark, kept) in &self.blocked {
            if !kept.is_infinite() {
                continue;
            }
            let (dx, dy) = (mark[0] - x, mark[1] - y);
            let (ahead, left) = (cos * dx + sin * dy, cos * dy - sin * dx);
            let gap = ahead - crate::obstacle::BEAK_M;
            if ahead <= 0.0 {
                continue;
            }
            if left.abs() < MARKED_CAUTION_HALF_M && gap < DROP_CAUTION_M {
                warned += 1;
                side += left;
            }
            if left.abs() < crate::obstacle::DROP_HALF_WIDTH_M
                && gap < MARKED_STOP_M
                && nearest.is_none_or(|(nearer, _)| gap < nearer)
            {
                nearest = Some((gap, left));
            }
        }
        if warned > 0 && world.drop_caution.is_none() {
            let mean = side / warned as f64;
            world.drop_caution = Some(if mean.abs() < 0.03 {
                0.0
            } else {
                -mean.signum()
            });
        }
        // Not over something the sensor is already stopping the duck for.
        if let (Some((_, left)), Some(o)) = (nearest, world.obstacle.as_mut())
            && o.ahead_m >= self.options.stop_m
        {
            o.ahead_m = 0.0;
            o.away = if left > 0.0 { -1.0 } else { 1.0 };
            world.drop_ahead = true;
        }
        world
    }

    /// Lost, and still patient about it: survey in place rather than walk.
    fn lost_mode(&self) -> bool {
        self.lost_since
            .is_some_and(|since| self.clock - since < LOST_PATIENCE_S)
    }

    /// Take this tick's map fix. The first fix moves everything kept in odometry's frame into the
    /// map's; later ones follow the map's corrections.
    fn take_fix(&mut self, fix: MapFix) {
        match fix {
            MapFix::Known(t) => {
                if !self.in_map {
                    let carry = |p: [f64; 2]| map::apply(t, p);
                    let old = std::mem::take(&mut self.visits);
                    for ((i, j), w) in old {
                        let c =
                            carry([(f64::from(i) + 0.5) * CELL_M, (f64::from(j) + 0.5) * CELL_M]);
                        let slot = self.visits.entry(Self::cell_of(c[0], c[1])).or_insert(0.0);
                        *slot = slot.max(w);
                    }
                    for (p, _) in &mut self.blocked {
                        *p = carry(*p);
                    }
                    if let Some(goal) = self.goal.as_mut() {
                        *goal = carry(*goal);
                    }
                    self.bout.start = map::apply_pose(t, self.bout.start);
                    self.bout.goal = carry(self.bout.goal);
                    let saved = std::mem::take(&mut self.saved_visits);
                    self.merge_visits(saved);
                    self.in_map = true;
                    tracing::info!("the map knows where the duck is — exploring in its frame");
                } else if self.lost_since.is_some() {
                    tracing::info!("found in the map again");
                    self.remark(Remark::Found, 1.0);
                }
                self.offset = t;
                self.lost_since = None;
            }
            MapFix::Lost => {
                if self.lost_since.is_none() {
                    tracing::info!("lost in the map — surveying where it stands");
                    self.remark(Remark::Lost, 1.0);
                    self.lost_since = Some(self.clock);
                    self.lost_side = if self.rng.chance(0.5) { 1.0 } else { -1.0 };
                }
            }
            MapFix::Unsure => {
                if self.fix != MapFix::Unsure {
                    tracing::info!("the map is checking where the duck is — one survey");
                    self.survey_next = true;
                }
                self.lost_since = None;
            }
            // Gone away: carry on with the last offset, as if lost forever but without waiting.
            MapFix::Off => self.lost_since = None,
        }
        self.fix = fix;
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// Back to a fresh Chill with every latch cleared, after the pad has been driving. The
    /// novelty grid and the energy survive: those are memories, not session state.
    pub fn reset(&mut self) {
        self.enter(State::Chill);
        self.pick_pending = false;
        self.pick_seen_busy = false;
        self.nap_sit_sent = false;
        self.nap_stand_sent = false;
        self.droop = 0.0;
        self.reply_in = -1.0;
        self.perk_until = -1.0;
        self.back_prev = None;
        self.back_v = 0.0;
    }

    /// Advance by `dt` seconds.
    pub fn step(&mut self, dt: f64, world: &World) -> Step {
        self.drop_ahead = world.drop_ahead;
        self.drop_caution = world.drop_caution;
        let mut sound: Option<Sound> = None;
        let mut ground_pick = false;
        let mut sit_toggle = false;
        let mut head_alpha = CALM_HEAD_ALPHA;
        // Extra mouth opening beyond the quack envelope (a yawn, the sneeze's inhale),
        // merged with the quack in the output.
        let mut mouth_extra = 0.0f64;
        let mut body = [0.0f64; 3];
        let mut body_active = false;
        let two_pi = std::f64::consts::TAU;

        // The quack's animation clock always runs: a quack may straddle a state change.
        self.quack_t += dt;

        if world.busy {
            // A skill moving the robot is not walking backwards; the speed restarts after it.
            self.back_prev = None;
            // Somebody else is driving — our own ground pick included. Freeze, neutral.
            if self.pick_pending {
                self.pick_seen_busy = true;
            }
            return Step {
                cmd: [0.0; 3],
                head: [0.0; 4],
                head_alpha: CALM_HEAD_ALPHA,
                body: [0.0; 3],
                body_active: false,
                mouth: self.mouth_now(),
                sound: None,
                remark: None,
                ground_pick: false,
                sit_toggle: false,
                wheee: false,
                // Held as they are: a skill running is no reason to switch the camera's work.
                laser: self.wants_laser(),
                soccer: self.state == State::BallPlay,
                hands_off: false,
            };
        }

        // A word now and then, for a robot that speaks (`Options::speak`; `remark` is where the
        // others are told apart). The greeting is the first tick the duck is its own.
        self.remark_cool -= dt;
        self.edge_remark_cool -= dt;
        if !self.greeted {
            self.greeted = true;
            self.remark(Remark::Hello, 1.0);
        }
        if self.energy > RESTED_ENERGY {
            self.said_tired = false;
        } else if self.energy < TIRED_ENERGY && !self.said_tired {
            self.said_tired = true;
            self.remark(Remark::Tired, 1.0);
        }
        if self.options.speak && self.options.muse_s > 0.0 && self.state != State::Nap {
            let left = self.muse_in.map_or(0.0, |left| left - dt);
            self.muse_in = Some(left);
            if left <= 0.0 {
                // Said, and the wait drawn afresh in `remark`; or not, and asked again shortly.
                self.remark(Remark::Musing, 1.0);
                if self.muse_in.is_some_and(|left| left <= 0.0) {
                    self.muse_in = Some(1.0);
                }
            }
        }
        if matches!(self.state, State::Chill | State::LookAround) {
            self.idle_remark_in -= dt;
            if self.idle_remark_in <= 0.0 {
                self.idle_remark_in =
                    self.say_rng.range(IDLE_REMARK_S.0, IDLE_REMARK_S.1) / self.talk();
                self.remark(Remark::Idle, 1.0);
            }
        }

        // Seated without having asked to be: someone sat the robot down from the pad and walked
        // away. Adopt it as a nap, so the brain stands it back up eventually instead of animating
        // a seated duck forever as if it were standing.
        if world.sitting && self.state != State::Nap {
            self.adopting = true;
            self.enter(State::Nap);
            self.nap_sit_sent = true;
        }

        self.t_state += dt;
        self.retarget_in -= dt;
        self.clock += dt;
        self.stop_heat = (self.stop_heat - dt / 12.0).max(0.0);

        // Energy: motion burns, rest restores. Continuous wandering drains a fresh duck in about
        // a minute and a half; a nap refills most of it.
        let de = match self.state {
            State::Zoomies => -dt / 25.0,
            State::Wander | State::Approach => -dt / 110.0,
            State::TurnInPlace => -dt / 70.0,
            State::Nap => dt / 40.0,
            State::Petted => dt / 60.0,
            State::Dance => -dt / 45.0,
            // A duck that may not nap rests on its feet, or it is tired for good.
            State::Chill if !self.options.nap => dt / 40.0,
            State::Chill => dt / 120.0,
            // Chasing is running: twice the cost of a walk, so a long laser session ends in a nap.
            State::Laser => -dt / 50.0,
            State::BallPlay => -dt / 70.0,
            _ => dt / 240.0,
        };
        self.energy = (self.energy + de).clamp(0.05, 1.0);
        if self.energy < LASER_TIRED_E {
            self.laser_tired = true;
        } else if self.energy > LASER_RESTED_E {
            self.laser_tired = false;
        }
        // Boredom of the ball wears off while not playing.
        if self.state != State::BallPlay {
            self.ball_boredom = (self.ball_boredom - dt / BALL_FORGET_S).max(0.0);
        }

        // Novelty grid: dwell time in the current cell, capped so old haunts are not infinitely
        // repulsive, and decayed slowly so places become fresh again.
        if self.walking_to_goal() {
            let stepped =
                (world.pose[0] - self.last_pose[0]).hypot(world.pose[1] - self.last_pose[1]);
            self.bout.path_m += stepped;
            self.outing_m -= stepped;
            self.bout.asked_m += self.cmd[0] * dt;
        }
        if world.sitting || self.state == State::Nap {
            // Sitting down carries the trunk back over its heels, and standing up brings it
            // forward again: that is not walking backwards, and a seated duck has nowhere to
            // step away to. (On Dukki, by a wall, every tick of the sit braced, and the brace
            // was at once taken for somebody having sat the robot down: a new nap, again and
            // again.) The speed restarts once it is back on its feet.
            self.back_prev = None;
            self.back_v = 0.0;
        } else {
            if let Some(prev) = self.back_prev {
                let (dx, dy) = (world.pose[0] - prev[0], world.pose[1] - prev[1]);
                let forward = (dx * world.pose[2].cos() + dy * world.pose[2].sin()) / dt.max(1e-3);
                self.back_v += (dt / BACK_TAU).min(1.0) * (forward - self.back_v);
            }
            self.back_prev = Some(world.pose);
        }
        let turned = wrap_angle(world.pose[2] - self.last_pose[2]);
        self.last_pose = world.pose;
        self.take_fix(world.map);
        // What is remembered of where the floor ends counts with what the sensor says of it now.
        let marked = self.with_marked_drops(*world);
        let world = &marked;
        self.drop_ahead = world.drop_ahead;
        self.drop_caution = world.drop_caution;
        // Backing up: said once per stretch, with what was moving the robot, and stopped at once
        // with a wall behind.
        let backing = self.back_v < BACK_V;
        if backing && !self.backing_logged {
            self.backing_logged = true;
            tracing::warn!(
                state = ?self.state,
                speed = format!("{:.2}", self.back_v),
                asked = ?self.cmd,
                body_pose = self.was_posing,
                ball = world.ball.on,
                "walking backwards"
            );
        } else if self.back_v > BACK_V / 2.0 {
            self.backing_logged = false;
        }
        if backing && self.state != State::Brace && self.wall_behind(REAR_M) {
            tracing::warn!(state = ?self.state, "backing into a wall — stopping, stepping away");
            self.enter(State::Brace);
        }
        // Not while lost: where the robot is in the map is exactly what is not known.
        if !matches!(self.fix, MapFix::Lost | MapFix::Unsure) {
            let [x, y, _] = self.here();
            let w = self.visits.entry(Self::cell_of(x, y)).or_insert(0.0);
            *w = (*w + dt as f32).min(60.0);
        }
        // Lost while walking: stop and look instead.
        if self.lost_mode()
            && matches!(self.state, State::Wander | State::Zoomies | State::Approach)
        {
            self.enter(State::Survey);
        }
        self.decay_tick += 1;
        if self.decay_tick.is_multiple_of(1500) {
            self.visits.retain(|_, w| {
                *w *= 0.97;
                *w > 0.05
            });
        }

        // Spontaneous quacks, whatever it is doing — ducks do not wait politely. Each is a burst:
        // usually one, sometimes two to four in quick succession.
        self.next_quack_in -= dt;
        if self.next_quack_in <= 0.0 {
            // Energetic ducks are chattier; tired ones pipe down.
            self.next_quack_in = self.rng.range(6.0, 20.0) * (1.8 - self.energy);
            self.start_quack_burst();
            sound = Some(Sound::Chirp);
        } else if self.quacks_left > 0 {
            self.burst_gap_in -= dt;
            if self.burst_gap_in <= 0.0 {
                self.quacks_left -= 1;
                self.quack_t = 0.0;
                self.burst_gap_in = self.rng.range(0.30, 0.45);
                sound = Some(Sound::Chirp);
            }
        }

        // Sounds. A voice gets an attentive perk and a quacked answer after a beat. A noise only
        // stirs a dozing duck — the runtime's noise startle went with the rest of Startle.
        self.reply_cool -= dt;
        let dozing = self.state == State::Nap && self.nap_doze;
        match world.heard {
            Some(Heard::Noise) if dozing => {
                // Stirred, not woken: the head pops up for a beat, then the doze resumes.
                self.droop = -0.6;
                self.twitch_t = 0.0;
            }
            Some(Heard::Voice)
                if self.reply_cool <= 0.0 && self.state != State::Petted && !dozing =>
            {
                // Listen first, answer after a polite beat.
                self.reply_in = self.rng.range(0.35, 0.8);
                self.reply_cool = 4.0;
                self.perk_until = self.clock + 1.4;
            }
            _ => {}
        }
        if self.reply_in > 0.0 {
            self.reply_in -= dt;
            if self.reply_in <= 0.0 {
                self.reply_in = -1.0;
                tracing::info!("answering");
                self.start_quack_burst();
                sound = Some(Sound::Chirp);
                self.remark(Remark::Voice, 0.5);
            }
        }

        // Petting, the best interrupt there is. A nap handles its own (a hand must not end a
        // seated nap).
        if world.petting && !matches!(self.state, State::Petted | State::Nap) {
            // Flavour by mood: tired → sleepy melt; fresh → often an excited wiggle.
            self.pet_flavor = if self.energy < 0.4 {
                2
            } else if self.energy > 0.65 && self.rng.chance(0.5) {
                1
            } else {
                0
            };
            tracing::info!(flavor = self.pet_flavor, "being petted");
            self.remark(Remark::Petted, 0.5);
            // `robotd` coos by itself when petting starts, so the first coo here waits a while
            // rather than doubling it.
            self.pet_coo_in = 3.0;
            self.enter(State::Petted);
        }

        // A dot on the floor is the second-best interrupt: whatever the duck was doing, it goes.
        // Not from a nap, a pick, a petting or the ball — the laser is off for those anyway, and
        // a dot still remembered from before is not a reason to jump.
        if world.laser.dot
            && self.wants_laser()
            && matches!(
                self.state,
                State::Chill
                    | State::LookAround
                    | State::Wander
                    | State::TurnInPlace
                    | State::Zoomies
                    | State::Stretch
                    | State::Ruffle
                    | State::Dance
                    | State::Sneeze
                    | State::Approach
                    | State::Greet
            )
        {
            tracing::info!(energy = self.energy, "a dot! chasing it");
            self.enter(State::Laser);
            self.start_quack_burst();
            sound = Some(Sound::Chirp);
        }

        // Somebody to greet. While a visit is on, the newest word on where they are, or with
        // none a count of how long it has been; otherwise somebody seen this moment is reason
        // to drop a walk or a look around and go over.
        if matches!(self.state, State::Approach | State::Greet) {
            match world.friend {
                Some(friend) => self.visit = Some(friend),
                None => {
                    if let Some(friend) = self.visit.as_mut() {
                        friend.age_s += dt;
                    }
                }
            }
        } else if let Some(friend) = world.friend
            && matches!(self.state, State::Chill | State::LookAround | State::Wander)
            && !world.petting
            && self.visit_wanted(&friend, VISIT_FRESH_S)
        {
            self.begin_visit(friend);
        }
        if self.state == State::Approach {
            self.visit_step(world);
        }
        // The walk up to somebody reached the spot it was making for.
        let mut greet_now = false;

        match self.state {
            State::Chill => {
                self.cmd = [0.0; 3];
                // A barely-open breathing mouth reads as alive at rest.
                mouth_extra = (0.03 + 0.03 * (two_pi * 0.45 * self.t_state).sin()).max(0.0);
                if self.retarget_in <= 0.0 {
                    self.retarget_in = self.rng.range(1.2, 3.0);
                    // Even at rest the head keeps living: lazy but visible drifts, with the
                    // occasional head cock.
                    self.head = [
                        self.rng.sym(0.10),
                        self.rng.sym(0.20),
                        self.rng.sym(0.40),
                        if self.rng.chance(0.30) {
                            self.rng.sym(0.25)
                        } else {
                            0.0
                        },
                    ];
                }
            }
            State::LookAround => {
                self.cmd = [0.0; 3];
                if self.retarget_in <= 0.0 {
                    self.retarget_in = self.rng.range(0.7, 1.8);
                    // Big cartoonish glances: whip the head around, dip or crane it, and cock it
                    // sideways more often than not.
                    self.head = [
                        self.rng.sym(0.15),
                        self.rng.range(-0.55, 0.30),
                        self.rng.sym(1.1),
                        if self.rng.chance(0.60) {
                            self.rng.sym(0.50)
                        } else {
                            0.0
                        },
                    ];
                }
            }
            State::Wander | State::Approach => {
                let approaching = self.state == State::Approach;
                if self.retarget_in <= 0.0 {
                    self.retarget_in = self.rng.range(1.2, 3.0);
                    // Tired ducks amble; fresh ones trot.
                    let pep = 0.65 + 0.35 * self.energy;
                    self.wander_vx = (self.rng.range(0.6 * self.max_speed, self.max_speed) * pep)
                        .max(self.options.pace * self.max_speed);
                }
                let goal = match self.goal {
                    Some(goal) => goal,
                    None => {
                        let goal = self.pick_goal();
                        self.goal = Some(goal);
                        goal
                    }
                };
                let here = self.here();
                // On a route: past this corner, on to the next.
                let mut goal = goal;
                while !self.route.is_empty()
                    && (goal[0] - here[0]).hypot(goal[1] - here[1]) < WAYPOINT_M
                {
                    goal = self.route.remove(0);
                    self.goal = Some(goal);
                    self.turn_walked = None;
                    self.bout.best_left_m = (goal[0] - here[0]).hypot(goal[1] - here[1]);
                    self.bout.progress_at = self.t_state;
                }
                let last_leg = self.route.is_empty();
                let (dx, dy) = (goal[0] - here[0], goal[1] - here[1]);
                let distance = dx.hypot(dy);
                if distance < self.bout.best_left_m - GOAL_PROGRESS_M {
                    self.bout.best_left_m = distance;
                    self.bout.progress_at = self.t_state;
                }
                // A walk that walls have turned has no one goal to arrive at: it has arrived when
                // it has covered the ground it set out to.
                let covered = !approaching
                    && self.options.clear_turns
                    && !self.planned
                    && self.outing_m <= 0.0;
                // A walk up to somebody ends by how near they are (`visit_step`), a little before
                // this; its goal is only where to stand when it could not be picked that near.
                let reached_m = if approaching {
                    VISIT_GOAL_M
                } else {
                    GOAL_REACHED_M
                };
                if (distance < reached_m && last_leg) || covered {
                    self.bout.reached = true;
                    if approaching {
                        greet_now = true;
                    } else {
                        self.survey_next = self.fix != MapFix::Off;
                        // The bout is over; the transition below picks what comes next.
                        self.t_state = self.state_dur;
                    }
                } else if self.t_state - self.bout.progress_at > GOAL_PATIENCE_S {
                    tracing::info!(left_m = distance, "no closer to the goal — giving up on it");
                    self.t_state = self.state_dur;
                }
                let heading_delta = wrap_angle(dy.atan2(dx) - here[2]);
                // On a route, what is inside the stop distance but not towards the next corner
                // is not in the way (after a replan it is the very thing the new route goes
                // round): turn to the corner first.
                let stop_m = self.options.stop_m;
                let off_leg = self.planned
                    && heading_delta.abs() > ROUTE_FACING_RAD
                    && world
                        .obstacle
                        .is_some_and(|o| o.age_s <= STALE_S && o.ahead_m < stop_m);
                // Far off the goal's bearing the turn comes first. In open floor it is walked;
                // anywhere else, and once a walked turn has met something, it is made on the spot.
                let far_off = heading_delta.abs() > TURN_FIRST_RAD;
                let react_m = self.options.react_m;
                let pressed = self.drop_caution.is_some()
                    || world
                        .obstacle
                        .is_some_and(|o| o.age_s <= STALE_S && o.ahead_m < react_m);
                let arc_vx = (far_off && !off_leg && !pressed && self.turn_walked != Some(false))
                    .then(|| self.arc_vx(heading_delta, distance))
                    .flatten();
                self.turn_walked = far_off.then_some(arc_vx.is_some());
                let pivoting = (far_off && arc_vx.is_none()) || off_leg;
                self.wander_wz = if far_off || off_leg {
                    // Far off the goal's bearing: turn first, walk after. Crawling the turn at
                    // the walking yaw clamp wasted seconds at the start of every bout.
                    0.9 * self.max_turn * heading_delta.signum()
                } else {
                    (1.2 * heading_delta).clamp(-0.6, 0.6)
                };
                // Rubbernecking, but brief: short side glances that snap back to looking into
                // the turn, so the head-mounted ToF keeps re-observing the walking corridor.
                // Warned that the floor may end ahead, no glances: the head stays on the way. Nor
                // on the way to somebody, who is where the way leads and whom the camera in that
                // head is keeping an eye on. Nor with something inside the reaction distance or
                // the walk turning: the duck is then walking onto ground the sensor has not seen,
                // and a glance takes its 45 degrees off that ground for half a second and more
                // (at the stair, 17/12/2026: a glance left while the duck turned right round the
                // end of a wall, and the stairwell behind the wall came into view 0.4 s before
                // the beak was over it).
                let cautioned = self.drop_caution.is_some();
                let steering = pressed || far_off || self.wander_wz.abs() > GLANCE_MAX_WZ;
                self.glance_in -= dt;
                if cautioned || approaching || steering {
                    if self.glancing {
                        self.glancing = false;
                        self.glance_in = self.rng.range(1.5, 3.5);
                        self.head = [0.0, -0.05, 0.0, 0.0];
                    }
                } else if self.glance_in <= 0.0 {
                    self.glancing = !self.glancing;
                    if self.glancing {
                        self.glance_in = self.rng.range(0.4, 0.8);
                        self.head = [
                            0.0,
                            self.rng.range(-0.25, 0.10),
                            self.rng.sym(0.9),
                            if self.rng.chance(0.3) {
                                self.rng.sym(0.30)
                            } else {
                                0.0
                            },
                        ];
                    } else {
                        self.glance_in = self.rng.range(1.5, 3.5);
                        self.head = [
                            0.0,
                            self.rng.range(-0.15, 0.05),
                            (0.9 * self.wander_wz).clamp(-0.5, 0.5),
                            0.0,
                        ];
                    }
                }
                // Slow into the goal rather than overshoot it and circle back.
                let approach = if last_leg {
                    (distance / GOAL_SLOW_M).clamp(0.3, 1.0)
                } else {
                    1.0
                };
                let base_vx = if off_leg {
                    0.0
                } else if let Some(vx) = arc_vx {
                    vx
                } else if pivoting {
                    self.creep(&world.obstacle, dt)
                } else if self.planned {
                    // On a route the line matters: off the corner's bearing, slower, so the turn
                    // is made in less ground than a corridor is wide.
                    self.wander_vx * approach * (1.0 - 0.6 * heading_delta.abs() / 0.7).max(0.4)
                } else {
                    self.wander_vx * approach
                };
                // Turning on the spot towards the goal walks into nothing: in a small room, where
                // some wall is always inside the stop distance of a beak swinging past it, that
                // must not count as being stopped by an obstacle (as shipped it does, and the
                // walk is over before its first step).
                let turning_only =
                    pivoting && base_vx <= 0.0 && (self.options.clear_turns || self.options.plan);
                let (vx, wz, gate) = if turning_only {
                    (0.0, self.wander_wz, Gate::Clear)
                } else {
                    self.apply_obstacle_gate(base_vx, self.wander_wz, &world.obstacle)
                };
                if base_vx > 0.0 {
                    self.bout.count(gate, dt);
                }
                let vx = self.walkable(vx, dt);
                self.cmd = [vx, 0.0, wz];
                // Between glances the head is on where the feet are going, tick by tick. Set
                // once per glance, it kept the look of the pivot before a walk: at the stair,
                // 08/12/2026, the duck walked at 0.4 m/s with its head 28 degrees to the left,
                // which puts straight ahead outside the depth sensor's view.
                if !self.glancing {
                    self.head[2] = if cautioned {
                        0.0
                    } else if vx > 0.02 {
                        let turning =
                            wz.signum() * WALK_TURN_GAIN * (wz.abs() - WALK_TURN_SLACK).max(0.0);
                        (turning * LOOK_AHEAD_M / (2.0 * vx)).clamp(-0.5, 0.5)
                    } else {
                        (0.9 * wz).clamp(-0.5, 0.5)
                    };
                }
            }
            State::TurnInPlace => {
                let vx = self.creep(&world.obstacle, dt);
                self.cmd = [vx, 0.0, self.turn_rate];
                // Lead the turn with the whole head, as if it cannot wait to see what is there.
                let side = self.turn_rate.signum();
                self.head = [0.0, 0.10, 0.7 * side, 0.15 * side];
                // A lost duck's turn ends when odometry says it has turned far enough, not on the
                // clock: the gait takes its time to start turning.
                if let Some(left) = self.turn_left {
                    let left = left - turned * side;
                    if left <= 0.0 {
                        self.turn_left = None;
                        self.t_state = self.state_dur;
                    } else {
                        self.turn_left = Some(left);
                    }
                }
                // Turning away from an obstacle until there is somewhere to go. The head looks
                // where the body points: led into the turn, it never sees the path the body
                // will walk, and the way ahead stays unobserved for the whole turn.
                if let Some((gone, clear_s)) = self.seek {
                    self.head = [0.0, -0.05, 0.0, 0.0];
                    let gone = gone + turned.abs();
                    let react = self.options.react_m;
                    let clear = world
                        .obstacle
                        .is_some_and(|o| o.age_s <= FRESH_S && o.ahead_m > react);
                    let clear_s = if clear { clear_s + dt } else { 0.0 };
                    if clear_s >= CLEAR_HOLD_S {
                        self.seek = None;
                        self.goal_ahead = true;
                        self.t_state = self.state_dur;
                    } else if gone >= std::f64::consts::TAU {
                        tracing::info!("turned right round and nowhere is clear");
                        self.seek = None;
                        self.t_state = self.state_dur;
                    } else {
                        self.seek = Some((gone, clear_s));
                    }
                }
            }
            State::Zoomies => {
                // Excited scamper: full speed, quick jerky heading changes, head low and locked
                // forward as if chasing something.
                if self.retarget_in <= 0.0 {
                    self.retarget_in = self.rng.range(0.5, 1.1);
                    let target = self.pick_heading(1.0);
                    let delta = wrap_angle(target - self.here()[2]);
                    self.wander_wz = (delta + self.rng.sym(0.3)).clamp(-0.7, 0.7);
                    self.head = [
                        0.0,
                        self.rng.range(-0.10, 0.10),
                        (0.5 * self.wander_wz).clamp(-0.35, 0.35),
                        self.rng.sym(0.15),
                    ];
                }
                let (vx, wz, _) =
                    self.apply_obstacle_gate(self.max_speed, self.wander_wz, &world.obstacle);
                let vx = self.walkable(vx, dt);
                self.cmd = [vx, 0.0, wz];
            }
            State::Stretch => {
                // Rise → climax (full extension, yawning, one contented coo) → release → a quick
                // head shake to gather itself before moving on.
                self.cmd = [0.0; 3];
                let t = self.t_state;
                let rise_end = 1.4;
                let release_start = self.state_dur - 2.2;
                let shake_start = self.state_dur - 1.2;
                let env = if t < release_start {
                    (t / rise_end).min(1.0)
                } else {
                    (1.0 - (t - release_start)).clamp(0.0, 1.0)
                };
                let climax = rise_end + 0.2;
                if t - dt < climax && t >= climax {
                    sound = Some(Sound::Coo);
                }
                // z barely registers physically, so the stretch is sold with the angles: a hard
                // lean back plus a slow roll sway.
                body = [
                    env * 0.010,
                    env * -0.20,
                    env * 0.10 * (two_pi * 0.35 * t).sin(),
                ];
                body_active = t < self.state_dur;
                if t < shake_start {
                    self.head = [
                        env * 0.30,
                        env * 0.70,
                        env * 0.12 * (two_pi * 0.3 * t).sin(),
                        env * 0.15 * (two_pi * 0.25 * t + 1.0).sin(),
                    ];
                } else {
                    // Gather-up shake, cat-after-a-yawn style: fast decaying whips with the head
                    // dipped. The rate is cranked so the 3.5 Hz whip arrives at full amplitude.
                    head_alpha = 0.8;
                    let ts = t - shake_start;
                    let decay = (1.0 - ts / 1.2).clamp(0.0, 1.0);
                    self.head = [
                        -0.10 * decay,
                        -0.30 * decay,
                        0.55 * decay * (two_pi * 3.5 * ts).sin(),
                        0.20 * decay * (two_pi * 3.5 * ts + 1.2).sin(),
                    ];
                }
                mouth_extra = ((t - 0.8) / 0.6).clamp(0.0, 1.0) * env * 0.5;
            }
            State::Ruffle => {
                // A ~4.5 Hz whole-body shiver: body roll plus a counter-phased head wag, head
                // dipped. Silent — it is grooming, not talking. Near-direct rate: the point is a
                // fast blur of a shake.
                self.cmd = [0.0; 3];
                head_alpha = 0.85;
                let t = self.t_state;
                let env = (t / 0.15).min(1.0) * ((self.state_dur - t) / 0.4).clamp(0.0, 1.0);
                let w = two_pi * 4.5 * t;
                body = [-0.005 * env, 0.0, 0.13 * env * w.sin()];
                body_active = t < self.state_dur;
                self.head = [
                    -0.08 * env,
                    -0.15 * env,
                    0.45 * env * (w + 0.9).sin(),
                    0.25 * env * (w + 2.2).sin(),
                ];
            }
            State::Dance => {
                self.cmd = [0.0; 3];
                let t = self.t_state;
                // Fade in over 0.5 s and out over the last second, so the body pose is back at
                // neutral before the mode ends.
                let env = (t / 0.5).min(1.0) * ((self.state_dur - t) / 1.0).clamp(0.0, 1.0);
                body = [
                    env * (-0.006 + 0.010 * (two_pi * 1.1 * t).sin()),
                    env * 0.07 * (two_pi * 0.55 * t).sin(),
                    env * 0.12 * (two_pi * 1.1 * t + 1.0).sin(),
                ];
                body_active = t < self.state_dur;
                // The head grooves along, hard — half the dance is the head.
                head_alpha = 0.30;
                self.head = [
                    0.0,
                    env * 0.18 * (two_pi * 0.55 * t).sin(),
                    env * 0.35 * (two_pi * 0.55 * t + 0.7).sin(),
                    env * 0.45 * (two_pi * 1.1 * t + 1.0).sin(),
                ];
            }
            State::Sneeze => {
                self.cmd = [0.0; 3];
                let t = self.t_state;
                if t < 0.75 {
                    // The inhale: head cranes up and back, mouth opening.
                    let r = (t / 0.75).powf(1.4);
                    self.head = [0.15 * r, 0.55 * r, 0.0, 0.0];
                    mouth_extra = 0.4 * r;
                } else if t < 0.85 {
                    // The hitch, frozen at the top.
                    head_alpha = 0.1;
                    mouth_extra = 0.45;
                } else {
                    if !self.sneeze_fired {
                        self.sneeze_fired = true;
                        self.quack_t = 0.0;
                        sound = Some(Sound::Chirp);
                    }
                    let ts = t - 0.85;
                    if ts < 0.5 {
                        // CHOO: a violent head-down whip with a ring-down wobble.
                        head_alpha = 0.9;
                        let ring = (two_pi * 5.0 * ts).sin() * (1.0 - ts / 0.5);
                        self.head = [-0.10, -0.65 * (1.0 - ts / 0.5), 0.25 * ring, 0.20 * ring];
                        mouth_extra = (0.5 - ts).max(0.0);
                    } else {
                        // Dazed: a slow "...what was that" look around.
                        head_alpha = 0.12;
                        let td = ts - 0.5;
                        self.head = [0.0, 0.05, 0.5 * (two_pi * 0.35 * td).sin(), 0.0];
                    }
                }
            }
            State::Nap => {
                self.cmd = [0.0; 3];
                let t = self.t_state;
                if !self.nap_sit_sent {
                    self.nap_sit_sent = true;
                    sit_toggle = true;
                } else if t > 1.5 && !world.sitting && !self.nap_stand_sent {
                    // The sit never engaged (refused robot-side, or the stand-up already
                    // happened under us): give up on the nap.
                    self.enter(State::Chill);
                } else if world.laser.dot && world.sitting && !self.nap_stand_sent {
                    // A dot! Up at once — no stretch, no yawn — and after it. Laser tracking is
                    // on through a nap for exactly this, unless the duck is napping off a chase
                    // (`laser_tired`), which no dot interrupts.
                    tracing::info!(energy = self.energy, "a dot — waking up to chase it");
                    self.nap_woken = true;
                    self.nap_stand_sent = true;
                    self.state_dur = t;
                    self.head = [0.0; 4];
                    sit_toggle = true;
                    self.start_quack_burst();
                    sound = Some(Sound::Chirp);
                } else if t < self.state_dur {
                    if t < 2.0 {
                        // Settling into the sit.
                        self.head = [0.0; 4];
                    } else if world.petting {
                        // A hand! Rise into it and coo softly, without ending the nap.
                        head_alpha = 0.2;
                        self.head = [
                            0.05,
                            0.35 + 0.06 * (two_pi * 0.5 * t).sin(),
                            0.0,
                            0.15 * (two_pi * 0.3 * t).sin(),
                        ];
                        mouth_extra = (0.08 + 0.05 * (two_pi * 0.8 * t).sin()).max(0.0);
                        self.pet_coo_in -= dt;
                        if self.pet_coo_in <= 0.0 {
                            self.pet_coo_in = self.rng.range(4.0, 7.0);
                            sound = Some(Sound::Coo);
                        }
                    } else if self.nap_doze {
                        // The head sinks with accelerating droop, snaps back up ("I'm awake!"),
                        // holds a beat, sinks again.
                        self.droop += dt / 5.0;
                        if self.droop >= 1.0 {
                            self.droop = self.rng.range(-0.5, -0.1);
                        }
                        let sink = self.droop.max(0.0).powf(1.6);
                        self.head = [
                            -0.10 * sink,
                            -0.55 * sink,
                            0.06 * (two_pi * 0.11 * t).sin(),
                            0.20 * sink,
                        ];
                        // Dream twitches, occasionally with a muffled half-quack. People watching
                        // a sleeping duck wait for exactly this.
                        self.twitch_in -= dt;
                        if self.twitch_in <= 0.0 {
                            self.twitch_in = self.rng.range(6.0, 14.0);
                            self.twitch_t = 0.0;
                            if self.rng.chance(0.3) {
                                self.quack_t = 0.0;
                                sound = Some(Sound::Chirp);
                            }
                        }
                        self.twitch_t += dt;
                        if self.twitch_t < 0.35 {
                            let tw =
                                (two_pi * 9.0 * self.twitch_t).sin() * (1.0 - self.twitch_t / 0.35);
                            self.head[2] += 0.12 * tw;
                            self.head[3] += 0.10 * tw;
                            head_alpha = 0.5;
                        }
                    } else {
                        // Seated relax: a soft slow look-around, the spontaneous quacks still
                        // running.
                        if self.retarget_in <= 0.0 {
                            self.retarget_in = self.rng.range(1.6, 3.2);
                            self.head = [
                                self.rng.sym(0.10),
                                self.rng.range(-0.15, 0.35),
                                self.rng.sym(0.8),
                                if self.rng.chance(0.4) {
                                    self.rng.sym(0.35)
                                } else {
                                    0.0
                                },
                            ];
                        }
                    }
                } else if !self.nap_stand_sent {
                    self.nap_stand_sent = true;
                    self.head = [0.0; 4];
                    sit_toggle = true;
                } else if !world.sitting && self.nap_woken {
                    // Woken by a dot: straight after it, or looking for it if it has gone.
                    let next = if world.laser.dot && self.wants_laser_standing() {
                        State::Laser
                    } else {
                        State::LookAround
                    };
                    self.enter(next);
                } else if !world.sitting {
                    // Back on two feet: usually a big wake-up stretch.
                    let next = if self.rng.chance(0.65) {
                        State::Stretch
                    } else {
                        State::LookAround
                    };
                    self.enter(next);
                } else if t > self.state_dur + 5.0 {
                    // Still seated long after asking to stand: the request was refused. Ask
                    // again rather than sit here forever.
                    self.nap_stand_sent = false;
                    self.t_state = self.state_dur;
                }
            }
            State::Petted => {
                // Body pose carries the sway, the head does the nuzzling, coos punctuate.
                self.cmd = [0.0; 3];
                let t = self.t_state;
                if world.petting {
                    self.pet_last_felt = self.clock;
                }
                let linger = self.clock - self.pet_last_felt;
                if linger > 1.2 {
                    // The hand is gone for good: exit befitting the mood.
                    let r = self.rng.unit();
                    if self.pet_flavor == 2 && world.can_sit_stand && !world.sitting && r < 0.6 {
                        tracing::info!("petted to sleep");
                        self.enter(State::Nap);
                        self.nap_doze = true;
                    } else if r < 0.40 {
                        self.enter(State::Ruffle)
                    } else if r < 0.55 {
                        self.enter(State::Stretch)
                    } else if r < 0.85 {
                        self.enter(State::LookAround)
                    } else {
                        self.enter(State::Chill)
                    }
                } else if !world.petting {
                    // Linger: head up, searching. "Where did the hand go?"
                    head_alpha = 0.3;
                    self.head = [0.10, 0.55, 0.25 * (two_pi * 0.8 * t).sin(), 0.0];
                    body_active = true;
                } else {
                    body_active = true;
                    let env = (t / 0.6).min(1.0);
                    self.pet_coo_in -= dt;
                    match self.pet_flavor {
                        1 => {
                            // Excited wiggle, the tail-wag equivalent: fast body-roll wag, bouncy
                            // head, happy chirps.
                            head_alpha = 0.35;
                            let w = (two_pi * 1.6 * t).sin();
                            self.head = [
                                0.05,
                                env * (0.35 + 0.06 * w),
                                env * 0.20 * (two_pi * 0.8 * t).sin(),
                                env * 0.35 * w,
                            ];
                            body = [-0.004 * env, 0.0, 0.12 * env * w];
                            mouth_extra = (0.18 + 0.08 * (two_pi * 1.2 * t).sin()).max(0.0);
                            if self.pet_coo_in <= 0.0 {
                                self.pet_coo_in = self.rng.range(3.0, 5.0);
                                self.start_quack_burst();
                                sound = Some(Sound::Chirp);
                            }
                        }
                        2 => {
                            // Sleepy melt: leans into the hand, then comfort slowly wins and the
                            // head drifts down over ~25 s.
                            head_alpha = 0.12;
                            let sink = (t / 25.0).min(1.0);
                            self.head = [
                                0.08 * env,
                                env * (0.45 * (1.0 - sink) - 0.35 * sink)
                                    + 0.05 * (two_pi * 0.35 * t).sin(),
                                0.10 * (two_pi * 0.20 * t).sin(),
                                env * (0.15 + 0.20 * sink),
                            ];
                            body = [-0.010 * env, 0.0, 0.06 * env * (two_pi * 0.30 * t).sin()];
                            mouth_extra = (0.08 + 0.05 * (two_pi * 0.8 * t).sin()).max(0.0);
                            if self.pet_coo_in <= 0.0 {
                                self.pet_coo_in = self.rng.range(6.0, 9.0);
                                sound = Some(Sound::Coo);
                            }
                        }
                        _ => {
                            // Melt-in: a slow lean into the hand, nuzzling, contented breathing.
                            head_alpha = 0.2;
                            let lean = 0.45 + 0.08 * (two_pi * 0.5 * t).sin();
                            self.head = [
                                env * 0.12 * (two_pi * 0.4 * t).sin(),
                                env * lean,
                                env * 0.15 * (two_pi * 0.22 * t).sin(),
                                env * 0.30 * (two_pi * 0.30 * t).sin(),
                            ];
                            body = [
                                env * (-0.006 + 0.005 * (two_pi * 0.35 * t).sin()),
                                0.0,
                                env * 0.10 * (two_pi * 0.40 * t).sin(),
                            ];
                            mouth_extra = (0.12 + 0.07 * (two_pi * 1.0 * t).sin()).max(0.0);
                            if self.pet_coo_in <= 0.0 {
                                self.pet_coo_in = self.rng.range(3.5, 6.0);
                                sound = Some(Sound::Coo);
                            }
                        }
                    }
                }
            }
            State::Brace => {
                self.head = [0.0; 4];
                // Forward only onto floor the ToF has just seen clear; otherwise stand.
                let react = self.options.react_m;
                let clear = world
                    .obstacle
                    .is_some_and(|o| o.age_s <= FRESH_S && o.ahead_m > react);
                let vx = if clear {
                    self.walkable(MIN_WALK_VX.min(self.max_speed), dt)
                } else {
                    0.0
                };
                self.cmd = [vx, 0.0, 0.0];
            }
            State::Greet => {
                let t = self.t_state;
                let here = self.here();
                // Which way they are from where the body points.
                let off = self.visit.map_or(0.0, |friend| {
                    wrap_angle((friend.at[1] - here[1]).atan2(friend.at[0] - here[0]) - here[2])
                });
                // The body turns to face them when they are well off to one side; the head does
                // the rest, and leads.
                let wz = if off.abs() > GREET_FACING_RAD {
                    0.7 * self.max_turn * off.signum()
                } else {
                    0.0
                };
                self.cmd = [0.0, 0.0, wz];
                if self.greet_missed {
                    // Nobody. A slow look to both sides for them.
                    self.head = [0.0, 0.10, 0.8 * (two_pi * t / MISSED_S).sin(), 0.0];
                } else {
                    // Up at a person, across at a cat, with the head cocked from side to side.
                    head_alpha = 0.3;
                    let up = if self.visit.is_some_and(|friend| friend.tall) {
                        0.45
                    } else {
                        0.05
                    };
                    self.head = [
                        0.05,
                        up,
                        off.clamp(-0.8, 0.8),
                        0.25 * (two_pi * 0.8 * t).sin(),
                    ];
                }
            }
            State::Survey => {
                self.cmd = [0.0; 3];
                // One slow sweep, left then right then back, over the survey: the ToF's 45° wedge
                // swept across ~150°, the head level so its rows stay on the floor and the walls.
                let phase = std::f64::consts::TAU * self.t_state / self.state_dur;
                self.head = [0.0, -0.05, SURVEY_YAW * phase.sin(), 0.0];
                mouth_extra = 0.0;
            }
            State::Laser => {
                self.cmd = [0.0; 3];
                self.head = [0.0; 4];
                if world.laser.dot {
                    self.laser_seen_at = self.t_state;
                }
                if self.laser_tired {
                    tracing::info!(energy = self.energy, "too tired to chase — resting");
                    let can_nap = world.can_sit_stand && !world.sitting;
                    self.enter(if can_nap { State::Nap } else { State::Chill });
                } else if self.t_state - self.laser_seen_at > LASER_LOST_S {
                    // Gone: look around for where it went.
                    self.enter(State::LookAround);
                }
            }
            State::BallPlay => {
                self.cmd = [0.0; 3];
                self.head = [0.0; 4];
                if world.ball.on && self.ball_kicks_from.is_none() {
                    self.ball_kicks_from = Some(world.ball.kicks);
                }
                if world.ball.seen {
                    if self.ball_seen_at.is_none() {
                        tracing::info!("found the ball");
                        self.ball_misses = 0;
                        self.start_quack_burst();
                        sound = Some(Sound::Chirp);
                    }
                    self.ball_seen_at = Some(self.t_state);
                }
                let kicks = world
                    .ball
                    .kicks
                    .saturating_sub(self.ball_kicks_from.unwrap_or(world.ball.kicks));
                match self.ball_seen_at {
                    None => {
                        self.ball_boredom = (self.ball_boredom + 0.5 * dt / BALL_BORED_S).min(1.0);
                        if self.t_state > BALL_SEARCH_S {
                            self.ball_misses += 1;
                            let wait = (BALL_RETRY_S * f64::from(1u32 << self.ball_misses.min(5))
                                / 2.0)
                                .min(BALL_RETRY_MAX_S);
                            tracing::info!(
                                misses = self.ball_misses,
                                retry_s = wait,
                                "no ball around — maybe later"
                            );
                            self.ball_next_try = self.clock + wait;
                            self.enter(State::LookAround);
                        }
                    }
                    Some(seen_at) => {
                        self.ball_boredom = (self.ball_boredom + dt / BALL_BORED_S).min(1.0);
                        let done = if self.t_state - seen_at > BALL_LOST_S {
                            Some("the ball got away")
                        } else if kicks >= self.ball_kick_goal {
                            Some("enough kicks")
                        } else if self.t_state > self.ball_play_s {
                            Some("bored of the ball")
                        } else if self.energy < BALL_TIRED_E {
                            Some("too tired to play")
                        } else {
                            None
                        };
                        if let Some(why) = done {
                            let rest = self.rng.range(240.0, 480.0) * (1.0 + self.ball_boredom);
                            tracing::info!(
                                why,
                                kicks,
                                boredom = self.ball_boredom,
                                retry_s = rest,
                                "done with the ball"
                            );
                            self.ball_next_try = self.clock + rest;
                            self.start_quack_burst();
                            sound = Some(Sound::Chirp);
                            self.enter(State::Ruffle);
                        }
                    }
                }
            }
            State::GroundPick => {
                self.cmd = [0.0; 3];
                self.head = [0.0; 4];
                if !self.pick_pending {
                    if world.can_ground_pick {
                        self.pick_pending = true;
                        self.pick_seen_busy = false;
                        ground_pick = true;
                    } else {
                        self.enter(State::Chill);
                    }
                } else if self.pick_seen_busy {
                    // The pick ran and the robot is ours again: a happy quack and move on.
                    self.pick_pending = false;
                    self.start_quack_burst();
                    sound = Some(Sound::Chirp);
                    self.enter(State::Chill);
                } else if self.t_state > PICK_ACK_S {
                    // Never went busy: the robot refused it. Move on quietly.
                    self.pick_pending = false;
                    self.enter(State::Chill);
                }
            }
        }

        if greet_now && self.state == State::Approach {
            self.enter(State::Greet);
            self.cmd = [0.0; 3];
        }

        // Listening: while a reply is brewing (or just delivered), hold an attentive head-up pose.
        if matches!(self.state, State::Chill | State::LookAround) && self.clock < self.perk_until {
            self.head = [0.05, 0.35, 0.0, 0.0];
            head_alpha = 0.3;
        }

        // The current state's time is up (GroundPick and Nap manage their own exits).
        let time_up = self.t_state >= self.state_dur
            && !matches!(
                self.state,
                State::GroundPick | State::Nap | State::Laser | State::BallPlay
            );
        // About to pick something to do, with somebody seen a moment ago: go over to them. Not
        // straight from a visit, nor with a survey owed to the map.
        let visiting = time_up
            && !matches!(self.state, State::Approach | State::Greet)
            && !self.survey_next
            && !world.petting
            && match world.friend {
                Some(friend) if self.visit_wanted(&friend, VISIT_RECENT_S) => {
                    self.begin_visit(friend)
                }
                _ => false,
            };
        if time_up && !visiting {
            let can_zoom = world
                .obstacle
                .is_some_and(|o| o.age_s <= FRESH_S && o.ahead_m > 1.2);
            let can_nap = self.options.nap && world.can_sit_stand && !world.sitting;
            let can_ball =
                self.options.ball && self.clock >= self.ball_next_try && self.energy > BALL_MIN_E;
            let lost = self.lost_mode();
            let next = if std::mem::take(&mut self.survey_next) {
                State::Survey
            } else if lost {
                // Lost: survey, turn a little, survey again — never walk off.
                if self.state == State::Survey {
                    State::TurnInPlace
                } else {
                    State::Survey
                }
            } else if self.goal_ahead
                && self.outing_m > OUTING_LEFT_M
                && self.outing_turns < OUTING_TURNS
            {
                // Turned away from a wall onto clear floor, with ground still to cover: on it goes.
                self.outing_turns += 1;
                State::Wander
            } else {
                self.pick_next_state(world.can_ground_pick, can_zoom, can_nap, can_ball)
            };
            // Coming to a stand somewhere new: the wide look first, then whatever it was.
            let next = if self.options.survey_stops
                && self.fix != MapFix::Off
                && self.moved_since_survey()
                && !matches!(
                    next,
                    State::Wander
                        | State::TurnInPlace
                        | State::Zoomies
                        | State::Survey
                        | State::Brace
                        | State::Laser
                        | State::BallPlay
                ) {
                State::Survey
            } else {
                next
            };
            self.enter(next);
            if lost && next == State::TurnInPlace && self.options.lost_turn_rad > 0.0 {
                // Far enough that the next survey is a different look to the map, and always the
                // same way round, so the looks add up to the whole place. The clock is only the
                // limit for a gait that will not turn.
                let rate = self.turn_rate.abs().max(0.1);
                self.turn_rate = rate * self.lost_side;
                self.turn_left = Some(self.options.lost_turn_rad);
                self.state_dur = 2.0 * self.options.lost_turn_rad / rate + 2.0;
            }
        }

        let body_active = body_active && self.options.body_pose;
        self.was_posing = body_active;
        Step {
            cmd: self.cmd,
            head: self.head_out(),
            head_alpha,
            body,
            body_active,
            mouth: mouth_extra.max(self.mouth_now()).clamp(0.0, 1.0),
            sound,
            remark: self.remark.take(),
            ground_pick,
            sit_toggle,
            wheee: self.state == State::Zoomies,
            laser: self.wants_laser(),
            soccer: self.state == State::BallPlay,
            hands_off: matches!(self.state, State::Laser | State::BallPlay),
        }
    }

    /// Laser tracking is on whenever the duck could chase: not too tired, not being petted (a dot
    /// would walk it out from under the hand), and not playing with the ball, which `robotd` would
    /// not run beside it anyway. On through a nap, so a dot can wake it — unless the nap is the
    /// rest after a chase, which `laser_tired` already keeps the laser off for.
    fn wants_laser(&self) -> bool {
        self.options.laser
            && !self.laser_tired
            && !matches!(
                self.state,
                State::Petted | State::BallPlay | State::GroundPick
            )
    }

    /// Whether a duck now standing up would chase: `wants_laser` without the state it is leaving.
    fn wants_laser_standing(&self) -> bool {
        self.options.laser && !self.laser_tired
    }

    /// The duck stands somewhere the map has not had a survey from: never surveyed yet, or
    /// [`SURVEY_MOVED_M`] or [`SURVEY_TURNED_RAD`] from where it last did, by odometry.
    fn moved_since_survey(&self) -> bool {
        self.surveyed_at.is_none_or(|at| {
            (self.last_pose[0] - at[0]).hypot(self.last_pose[1] - at[1]) > SURVEY_MOVED_M
                || wrap_angle(self.last_pose[2] - at[2]).abs() > SURVEY_TURNED_RAD
        })
    }

    /// The head target with its animation overlays: each quack throws the head up with the open
    /// mouth, and walking gets a duck-like rhythmic bob.
    fn head_out(&self) -> [f64; 4] {
        let mut h = self.head;
        h[1] += 0.35 * self.mouth_now();
        if matches!(self.state, State::Wander | State::Zoomies | State::Approach)
            && self.cmd[0] > 0.02
        {
            h[1] += 0.12 * (std::f64::consts::TAU * 2.2 * self.t_state).sin();
        }
        h
    }

    fn cell_of(x: f64, y: f64) -> (i32, i32) {
        ((x / CELL_M).floor() as i32, (y / CELL_M).floor() as i32)
    }

    fn visit_at(&self, x: f64, y: f64) -> f32 {
        self.visits
            .get(&Self::cell_of(x, y))
            .copied()
            .unwrap_or(0.0)
    }

    /// A world heading biased toward the least-visited space: candidate headings within
    /// ±`spread` of the current yaw, scored by dwell time along a short ray (near cells weigh
    /// more), with jitter so ties break randomly. Fresh space scores zero and wins.
    fn pick_heading(&mut self, spread: f64) -> f64 {
        let [x, y, yaw] = self.here();
        let mut best = (f64::MAX, yaw);
        for k in 0..9 {
            let h = yaw + spread * (k as f64 - 4.0) / 4.0;
            let mut score = 0.0f64;
            for d in [0.7, 1.5, 2.5] {
                let w = self.visit_at(x + d * h.cos(), y + d * h.sin());
                score += w as f64 * (1.7 - 0.4 * d);
            }
            score += self.rng.range(0.0, 0.5);
            if score < best.0 {
                best = (score, h);
            }
        }
        best.1
    }

    /// A goal for the next wander bout, in the brain's frame: the candidate point (in
    /// `GOAL_DIRECTIONS` directions at `GOAL_DISTANCES`) whose straight path crosses the least
    /// visited ground, keeps clear of where obstacles stopped the duck, and is far rather than
    /// near — with a small cost for turning, and jitter so ties break randomly. With the map's
    /// grid, a path that passes a known wall is shut too, and a goal with unseen floor around it
    /// is worth more: the duck goes where there is something to discover.
    /// A route over the map's grid to the best floor the duck can reach: little visited, near
    /// floor nobody has seen, about a metre and a half's walk away. `None` without the option,
    /// without a map that knows where the duck is, or when nothing is reachable.
    fn plan_route(&mut self, heed_all: bool) -> Option<Route> {
        if !self.options.plan || !self.in_map || !matches!(self.fix, MapFix::Known(_)) {
            return None;
        }
        let grid = self.grid.clone().filter(|g| g.has_floor())?;
        let now = self.clock;
        self.blocked.retain(|(_, at)| now - at <= BLOCKED_S);
        self.failed.retain(|(_, at)| now - at <= PLAN_SHUT_S);
        let shut: Vec<[f64; 2]> = self
            .blocked
            .iter()
            .filter(|(_, at)| now - at <= PLAN_SHUT_S)
            .map(|(p, _)| *p)
            .collect();
        let found = match self.route_to_best(&grid, &shut, true) {
            // Shut in by what stopped the duck lately, with a map that says there is a way out:
            // the map's word against a memory of stops, and standing in a pocket for a minute
            // serves nobody. Not for a replan, which is asked the moment an obstacle stops the
            // duck: that one must go round it.
            Err(why) if !heed_all && !(shut.is_empty() && self.failed.is_empty()) => {
                tracing::info!(
                    why,
                    stops = shut.len(),
                    "no route round the last stops — planning without them"
                );
                // Where the floor ends stays shut whatever else is forgiven.
                let drops: Vec<[f64; 2]> = self
                    .blocked
                    .iter()
                    .filter(|(_, at)| at.is_infinite())
                    .map(|(p, _)| *p)
                    .collect();
                self.route_to_best(&grid, &drops, false)
            }
            other => other,
        };
        match found {
            Ok((route, reachable)) => {
                tracing::info!(
                    length_m = format!("{:.2}", route.length_m),
                    legs = route.waypoints.len(),
                    reachable,
                    "route planned"
                );
                Some(route)
            }
            Err(why) => {
                tracing::info!(why, "no route");
                None
            }
        }
    }

    /// The route to the best goal the flood reaches, and how many cells it reached; or why not.
    fn route_to_best(
        &mut self,
        grid: &Grid,
        shut: &[[f64; 2]],
        heed_failed: bool,
    ) -> Result<(Route, usize), &'static str> {
        let [x, y, yaw] = self.here();
        let field = Field::flood(grid, [x, y], shut, PLAN_SHUT_M)
            .ok_or("no floor the duck fits on near where it stands")?;
        // Goals on a lattice of about 15 cm: neighbours a cell apart are the same goal.
        let every = ((0.15 / grid.res()).round() as usize).max(1);
        let mut best: Option<(f64, usize)> = None;
        for (k, p) in field.reached() {
            let Some((i, j)) = grid.index_of(p) else {
                continue;
            };
            if i % every != 0
                || j % every != 0
                || (p[0] - x).hypot(p[1] - y) < PLAN_MIN_M
                || (heed_failed
                    && self
                        .failed
                        .iter()
                        .any(|(f, _)| (f[0] - p[0]).hypot(f[1] - p[1]) < PLAN_FAILED_M))
            {
                continue;
            }
            let walk = field.walk_m(k);
            let dwell = f64::from(self.visit_at(p[0], p[1]));
            let discover = grid.unknown_near(p, DISCOVER_M);
            let turn = wrap_angle((p[1] - y).atan2(p[0] - x) - yaw).abs() / std::f64::consts::PI;
            let score = dwell - 0.5 * walk.min(PLAN_FAR_M)
                + 0.15 * (walk - PLAN_FAR_M).max(0.0)
                + 0.6 * turn
                - 1.5 * DISCOVER_WEIGHT * discover
                + self.rng.range(0.0, 0.5);
            if best.is_none_or(|(s, _)| score < s) {
                best = Some((score, k));
            }
        }
        let (_, goal) = best.ok_or("nowhere to go within reach")?;
        let route = field
            .route(goal)
            .ok_or("no way to the goal on the floor the duck fits on")?;
        Ok((route, field.len()))
    }

    /// Start walking `route`: its first corner is the goal, the rest wait their turn.
    fn begin_route(&mut self, route: Route) {
        let here = self.here();
        let mut corners = route.waypoints;
        let last = *corners.last().unwrap_or(&[here[0], here[1]]);
        let first = if corners.is_empty() {
            last
        } else {
            corners.remove(0)
        };
        self.goal = Some(first);
        self.turn_walked = None;
        self.route = corners;
        self.planned = true;
        self.bout = Bout::starting(here, last);
        self.bout.best_left_m = (first[0] - here[0]).hypot(first[1] - here[1]);
        // A route planned in the middle of a walk starts its patience now, not when the walk did.
        self.bout.progress_at = self.t_state;
        self.outing_m = route.length_m;
        self.outing_turns = 0;
    }

    /// With [`Options::walk_turns`]: the forward speed at which to walk a turn of `heading_delta`
    /// towards a goal `distance` away, or `None` where the turn is to be made on the spot — no
    /// map, a goal too near to come round to, or ground on the way round that the map has not
    /// seen clear.
    fn arc_vx(&self, heading_delta: f64, distance: f64) -> Option<f64> {
        if !self.options.walk_turns {
            return None;
        }
        let grid = self
            .grid
            .as_ref()
            .filter(|g| self.in_map && g.has_floor())?;
        let rate = 0.9 * self.max_turn;
        if rate <= 0.0 {
            return None;
        }
        let turn = heading_delta.abs().min(std::f64::consts::PI);
        // A goal inside the circle walked is never faced: the circle is at most as wide as leaves
        // the goal outside it, and walked no slower than the gait walks.
        let widest = (distance - ARC_GOAL_M) / (2.0 * turn.min(std::f64::consts::FRAC_PI_2).sin());
        let vx = (rate * widest).min(ARC_VX).min(self.max_speed);
        if vx < MIN_WALK_VX {
            return None;
        }
        let radius = vx / rate;
        let [x, y, yaw] = self.here();
        let (s, c) = yaw.sin_cos();
        let side = heading_delta.signum();
        let round = turn + ARC_OVER_RAD;
        let steps = (round * radius / 0.08).ceil().max(1.0) as usize;
        (1..=steps)
            .all(|k| {
                let a = round * k as f64 / steps as f64;
                let (fwd, left) = (radius * a.sin(), side * radius * (1.0 - a.cos()));
                let p = [x + fwd * c - left * s, y + fwd * s + left * c];
                grid.all_floor(p, ARC_ROOM_M)
                    && !self
                        .blocked
                        .iter()
                        .any(|(b, _)| (b[0] - p[0]).hypot(b[1] - p[1]) < ARC_ROOM_M)
            })
            .then_some(vx)
    }

    fn pick_goal(&mut self) -> [f64; 2] {
        let offset = self.rng.range(0.0, std::f64::consts::TAU);
        let headings: Vec<f64> = (0..GOAL_DIRECTIONS)
            .map(|k| offset + std::f64::consts::TAU * k as f64 / GOAL_DIRECTIONS as f64)
            .collect();
        self.pick_goal_among(&headings)
    }

    /// The best goal along one of `headings`, at 1, 2 or 3 m.
    fn pick_goal_among(&mut self, headings: &[f64]) -> [f64; 2] {
        let [x, y, yaw] = self.here();
        let grid = self.grid.clone().filter(|g| self.in_map && g.has_floor());
        let now = self.clock;
        self.blocked.retain(|(_, at)| now - at <= BLOCKED_S);
        let mut best = (f64::MAX, [x + yaw.cos(), y + yaw.sin()]);
        for &heading in headings {
            let (s, c) = heading.sin_cos();
            for d in GOAL_DISTANCES {
                // Dwell along the path, sampled every quarter metre: the duck walks the whole of
                // it, so the whole of it is what is new or not.
                let steps = (d / 0.25) as usize;
                let mut dwell = 0.0f64;
                let mut shut = false;
                for i in 1..=steps {
                    let r = d * i as f64 / steps as f64;
                    let (px, py) = (x + r * c, y + r * s);
                    dwell += f64::from(self.visit_at(px, py));
                    shut |= self
                        .blocked
                        .iter()
                        .any(|(b, _)| (b[0] - px).hypot(b[1] - py) < BLOCKED_M);
                    shut |= grid
                        .as_ref()
                        .is_some_and(|g| g.wall_near([px, py], MAP_WALL_M));
                }
                let end = [x + d * c, y + d * s];
                let discover = grid
                    .as_ref()
                    .map_or(0.0, |g| g.unknown_near(end, DISCOVER_M));
                let turn = wrap_angle(heading - yaw).abs() / std::f64::consts::PI;
                let score = dwell / steps as f64 + if shut { 100.0 } else { 0.0 } - 0.5 * d
                    + 0.6 * turn
                    - DISCOVER_WEIGHT * discover
                    + self.rng.range(0.0, 0.5);
                if score < best.0 {
                    best = (score, [x + d * c, y + d * s]);
                }
            }
        }
        best.1
    }

    /// A forward command the gait will act on: zero, or at least `MIN_WALK_VX`, and full speed for
    /// the first `START_KICK_S` of a walk.
    fn walkable(&mut self, vx: f64, dt: f64) -> f64 {
        // `self.cmd` is still last tick's here. Whatever stopped the walk — a pivot, a gate, or a
        // whole other state — the next forward command is a start, and gets the kick.
        if vx <= 0.01 || self.cmd[0] <= 0.01 {
            self.walking_s = 0.0;
        }
        if vx <= 0.01 {
            return 0.0;
        }
        self.walking_s += dt;
        if self.walking_s < self.options.start_kick_s {
            self.max_speed
        } else {
            vx.max(MIN_WALK_VX.min(self.max_speed))
        }
    }

    /// The freshness/steer/stop gate on a walking command, and what it did. On a hard stop it
    /// also switches to TurnInPlace, away from the obstacle, so callers use the returned command
    /// as is.
    fn apply_obstacle_gate(
        &mut self,
        mut vx: f64,
        wz: f64,
        obstacle: &Option<Obstacle>,
    ) -> (f64, f64, Gate) {
        match obstacle.filter(|o| o.age_s <= STALE_S) {
            None => {
                // The walking direction is unobserved (never seen, too old, or we turned since):
                // do not advance, but KEEP TURNING. Turning in place is collision-safe, and
                // zeroing the turn too froze the duck mid-pivot until the next forward frame.
                (0.0, wz, Gate::Unseen)
            }
            Some(o) => {
                let aging = o.age_s > FRESH_S;
                if aging {
                    vx *= 0.5;
                }
                let away = o.away;
                let (stop_m, react_m) = (self.options.stop_m, self.options.react_m);
                if o.ahead_m < stop_m {
                    tracing::info!(ahead_m = o.ahead_m, "obstacle ahead — turning away");
                    if self.walking_to_goal() {
                        // Remember where the way was shut, so the next goal is not behind the same
                        // wall. Just past the beak, along the heading the duck was walking.
                        let [x, y, yaw] = self.here();
                        let reach = crate::obstacle::BEAK_M + o.ahead_m + 0.1;
                        let shut = [x + reach * yaw.cos(), y + reach * yaw.sin()];
                        // A wall the duck was stopped by is forgotten in minutes, since the map
                        // has it or it has gone. Where the floor ends is not forgotten: the map
                        // shows nothing there, which is what an unexplored room looks like.
                        // One mark for an edge the duck stands at: turning away from it, the
                        // edge is still inside the stop distance of a beak swinging past, and
                        // each such stop would shut a place further along the floor beside it
                        // (at the stair, 08/12/2026: two more marks in the turn away, 0.24 and
                        // 0.40 m back from the edge). A walk into an edge is always marked.
                        let walking = self.cmd[0] > 0.01;
                        let marked = self.blocked.iter().any(|(b, t)| {
                            t.is_infinite()
                                && ((b[0] - shut[0]).hypot(b[1] - shut[1]) < 0.15
                                    || (!walking
                                        && (b[0] - x).hypot(b[1] - y) < DROP_MARKED_NEAR_M))
                        });
                        if !self.drop_ahead {
                            self.blocked.push((shut, self.clock));
                            self.remark(Remark::Blocked, 0.15);
                        } else if !marked {
                            self.remark(Remark::Edge, 1.0);
                            tracing::warn!(
                                x = format!("{:.2}", shut[0]),
                                y = format!("{:.2}", shut[1]),
                                "the floor ends ahead — keeping off it for good"
                            );
                            self.blocked.push((shut, f64::INFINITY));
                        }
                        if self.state == State::Approach {
                            // Something between the duck and whom it is walking up to (near
                            // them, it would have been taken for them): round it, where the
                            // map shows a way round, and otherwise the visit is off.
                            if self.replans < MAX_REPLANS
                                && let Some(friend) = self.visit
                                && let Some(way) = self.visit_way(friend.at)
                            {
                                self.replans += 1;
                                self.bout.log(self.here());
                                self.take_way(way);
                                self.visit_aimed = friend.at;
                                self.visit_aim_at = self.clock;
                                return (0.0, 0.0, Gate::Stopped);
                            }
                            tracing::info!("no way round to whom the duck was walking up to");
                        } else {
                            // On a route, something the map did not know is in the way: now it
                            // is known, plan round it and walk on, rather than turn and start
                            // again. Not to where this route was going: the map is wrong about
                            // the way.
                            if self.planned {
                                self.failed.push((self.bout.goal, self.clock));
                            }
                            if self.planned
                                && self.replans < MAX_REPLANS
                                && let Some(route) = self.plan_route(true)
                            {
                                self.replans += 1;
                                self.bout.log(self.here());
                                self.begin_route(route);
                                return (0.0, 0.0, Gate::Stopped);
                            }
                        }
                    }
                    if self.walking_to_goal()
                        && self.options.survey_stops
                        && self.fix != MapFix::Off
                        && self.moved_since_survey()
                        && self.clock - self.surveyed_clock >= SURVEY_GAP_S
                    {
                        // Stopped somewhere the map has no look from: look, and the map and the
                        // next plan have what stopped the duck.
                        self.enter(State::Survey);
                        return (0.0, 0.0, Gate::Stopped);
                    }
                    self.enter(State::TurnInPlace);
                    self.turn_rate = self.turn_rate.abs() * away;
                    // Three hard stops while the heat is up means boxed in: an annoyed quack
                    // burst and a decisive spin-out instead of more polite nudging.
                    self.stop_heat += 1.0;
                    if self.stop_heat >= 3.0 {
                        self.stop_heat = 0.0;
                        tracing::info!("boxed in — breaking out");
                        self.remark(Remark::BoxedIn, 1.0);
                        self.start_quack_burst();
                        self.burst_gap_in = 0.0;
                        self.quacks_left = self.quacks_left.max(2);
                        self.turn_rate = self.max_turn * away;
                        self.state_dur = self.state_dur.max(1.8);
                    }
                    if self.options.clear_turns {
                        // Until the way ahead is clear, or right round once; the clock is only
                        // the limit for a gait that will not turn.
                        self.seek = Some((0.0, 0.0));
                        let rate = self.turn_rate.abs().max(0.1);
                        self.state_dur = 1.5 * std::f64::consts::TAU / rate + 2.0;
                    }
                    (0.0, self.turn_rate, Gate::Stopped)
                } else {
                    // The floor looks to end ahead: slower, and bearing off it, whatever else.
                    // Away at a rate the gait answers, and over whatever turn the route asked
                    // for: added to it, a route turning into the edge cancelled the bearing away.
                    let (vx, wz) = match self.drop_caution {
                        Some(steer) if steer != 0.0 => {
                            (vx.min(DROP_CAUTION_VX), steer * DROP_STEER.max(wz * steer))
                        }
                        Some(_) => (vx.min(DROP_CAUTION_VX), wz),
                        None => (vx, wz),
                    };
                    if o.ahead_m < react_m {
                        let closeness =
                            ((react_m - o.ahead_m) / (react_m - stop_m).max(0.01)).clamp(0.0, 1.0);
                        (
                            vx * (1.0 - 0.8 * closeness),
                            wz + away * 0.6 * closeness,
                            Gate::Reacting,
                        )
                    } else if aging {
                        (vx, wz, Gate::Aging)
                    } else {
                        (vx, wz, Gate::Clear)
                    }
                }
            }
        }
    }

    /// Whether to go and greet `friend`, last seen no longer ago than `fresh_s`: only with a map
    /// that knows where the duck is (the friend's place is the map's), not too soon after the
    /// last visit, not too tired, not by a drop, and not across the house.
    fn visit_wanted(&self, friend: &Friend, fresh_s: f64) -> bool {
        if !self.options.greet
            || friend.age_s > fresh_s
            || !self.in_map
            || !matches!(self.fix, MapFix::Known(_))
            || self.lost_mode()
            || self.clock < self.visit_next
            || self.clock - self.visit_tried < VISIT_RETRY_S
            || self.energy <= VISIT_MIN_E
            || self.drop_caution.is_some()
        {
            return false;
        }
        let here = self.here();
        (friend.at[0] - here[0]).hypot(friend.at[1] - here[1]) <= VISIT_MAX_M
    }

    /// Set off towards `friend`, with a word about it; or greet them from here, when they are
    /// within reach already (they came to the duck). False when there is no way to them.
    fn begin_visit(&mut self, friend: Friend) -> bool {
        let here = self.here();
        let away = (friend.at[0] - here[0]).hypot(friend.at[1] - here[1]);
        if away <= self.options.greet_m + GOAL_REACHED_M {
            tracing::info!(
                away_m = format!("{away:.2}"),
                "somebody right here — greeting them"
            );
            self.visit = Some(friend);
            self.enter(State::Greet);
            return true;
        }
        let Some(way) = self.visit_way(friend.at) else {
            tracing::info!(
                away_m = format!("{away:.2}"),
                "somebody to greet, and no way to them"
            );
            self.visit_tried = self.clock;
            return false;
        };
        tracing::info!(
            away_m = format!("{away:.2}"),
            x = format!("{:.2}", friend.at[0]),
            y = format!("{:.2}", friend.at[1]),
            by_map = matches!(way, Way::Route(_)),
            "somebody to greet — walking up to them"
        );
        self.enter(State::Approach);
        self.take_way(way);
        self.visit = Some(friend);
        self.visit_aimed = friend.at;
        self.visit_aim_at = self.clock;
        self.say(Remark::Approach);
        true
    }

    /// The way to somewhere to greet somebody at `friend` from. With [`Options::plan`], a route
    /// to the floor the map has seen clear that is [`Options::greet_m`] from them or a little
    /// more, with nothing the map knows between it and them, and the shortest walk from here:
    /// round the end of a couch to the side its sitter's feet are on. Otherwise, and where the
    /// map has no such floor (a person in the middle of a room often stands on floor it has not
    /// seen), the straight line to a spot that far short of them, unless the map has a wall on
    /// it or the duck was lately stopped on it.
    fn visit_way(&mut self, friend: [f64; 2]) -> Option<Way> {
        let [x, y, _] = self.here();
        let away = (friend[0] - x).hypot(friend[1] - y).max(1e-6);
        let stand = self.options.greet_m;
        let spot = [
            friend[0] + stand * (x - friend[0]) / away,
            friend[1] + stand * (y - friend[1]) / away,
        ];
        let now = self.clock;
        self.blocked.retain(|(_, at)| now - at <= BLOCKED_S);
        let grid = self.grid.clone().filter(|g| g.has_floor());
        if self.options.plan
            && let Some(grid) = grid.as_ref()
        {
            let shut: Vec<[f64; 2]> = self
                .blocked
                .iter()
                .filter(|(_, at)| now - at <= PLAN_SHUT_S)
                .map(|(p, _)| *p)
                .collect();
            // In plain view of them: no wall of the map's on the line, up to the last of it,
            // where they may be one themselves (somebody who stood there through a survey, or
            // sits on the couch the map has).
            let in_view = |p: [f64; 2]| {
                let d = (friend[0] - p[0]).hypot(friend[1] - p[1]);
                let steps = (d / (0.5 * grid.res())).ceil().max(1.0) as usize;
                (0..=steps).all(|i| {
                    let t = i as f64 / steps as f64;
                    d * (1.0 - t) < VISIT_SELF_M
                        || grid.at([p[0] + t * (friend[0] - p[0]), p[1] + t * (friend[1] - p[1])])
                            != map::Cell::Wall
                })
            };
            let route = Field::flood(grid, [x, y], &shut, PLAN_SHUT_M).and_then(|field| {
                field
                    .reached()
                    .filter_map(|(k, p)| {
                        let off = (p[0] - friend[0]).hypot(p[1] - friend[1]) - stand;
                        (-0.1..=VISIT_SPOT_M)
                            .contains(&off)
                            .then(|| (field.walk_m(k) + 2.0 * off.abs(), k, p))
                    })
                    .filter(|(_, _, p)| in_view(*p))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .and_then(|(_, k, _)| field.route(k))
            });
            if let Some(route) = route.filter(|route| route.length_m <= VISIT_ROUTE_MAX_M) {
                return Some(Way::Route(route));
            }
        }
        let steps = (away / 0.1).ceil().max(1.0) as usize;
        let open = (1..=steps).all(|i| {
            let t = i as f64 / steps as f64;
            let p = [x + t * (spot[0] - x), y + t * (spot[1] - y)];
            !grid.as_ref().is_some_and(|g| g.wall_near(p, MAP_WALL_M))
                && !self
                    .blocked
                    .iter()
                    .any(|(b, _)| (b[0] - p[0]).hypot(b[1] - p[1]) < BLOCKED_M)
        });
        open.then_some(Way::Straight(spot))
    }

    /// Walk `way`, from here.
    fn take_way(&mut self, way: Way) {
        match way {
            Way::Route(route) => self.begin_route(route),
            Way::Straight(spot) => {
                let here = self.here();
                self.goal = Some(spot);
                self.route.clear();
                self.planned = false;
                self.turn_walked = None;
                self.bout = Bout::starting(here, spot);
                self.bout.progress_at = self.t_state;
            }
        }
    }

    /// A tick of walking up to somebody, before the walk itself: arrived, when they are within
    /// the stand-off or what the sensor has ahead is where they are; and the way set afresh
    /// when they have moved.
    fn visit_step(&mut self, world: &World) {
        let Some(friend) = self.visit else {
            self.enter(State::LookAround);
            return;
        };
        let here = self.here();
        let (dx, dy) = (friend.at[0] - here[0], friend.at[1] - here[1]);
        let away = dx.hypot(dy);
        let towards = wrap_angle(dy.atan2(dx) - here[2]).abs() < VISIT_TOWARDS_RAD;
        let react_m = self.options.react_m;
        // What the sensor has ahead is them when it is about as far off as they are: the jamb of
        // the door they stand beyond is not.
        let them = world.obstacle.is_some_and(|o| {
            o.age_s <= STALE_S
                && o.ahead_m < react_m
                && (o.ahead_m + crate::obstacle::BEAK_M - away).abs() <= VISIT_THEM_M
        });
        if away <= self.options.greet_m + VISIT_REACHED_M
            || (them && towards && away <= VISIT_NEAR_M)
        {
            self.bout.reached = true;
            self.enter(State::Greet);
            return;
        }
        let moved = (friend.at[0] - self.visit_aimed[0]).hypot(friend.at[1] - self.visit_aimed[1]);
        if moved > VISIT_MOVED_M && self.clock - self.visit_aim_at >= VISIT_REAIM_S {
            self.visit_aim_at = self.clock;
            if away > VISIT_MAX_M + 1.0 {
                tracing::info!(
                    away_m = format!("{away:.2}"),
                    "they have gone too far to follow"
                );
                self.enter(State::LookAround);
            } else if let Some(way) = self.visit_way(friend.at) {
                self.take_way(way);
                self.visit_aimed = friend.at;
            }
        }
    }

    /// A word that is said whenever its occasion comes, whatever was said before it: setting
    /// off to somebody and greeting them are paced by the visits, not by the gap between remarks.
    fn say(&mut self, what: Remark) {
        if !self.options.speak {
            return;
        }
        self.remark = Some(what);
        self.remark_cool = REMARK_GAP_S / self.talk();
        self.quiet_from_now();
    }

    /// Have a word to say about `what`, `chance` of the times, if the last remark was long enough
    /// ago.
    fn remark(&mut self, what: Remark, chance: f64) {
        if !self.options.speak || self.remark.is_some() {
            return;
        }
        let cool = if what == Remark::Edge {
            self.edge_remark_cool
        } else {
            self.remark_cool
        };
        let chance = chance * self.talk();
        if cool > 0.0 || (chance < 1.0 && !self.say_rng.chance(chance)) {
            return;
        }
        if what == Remark::Edge {
            self.edge_remark_cool = EDGE_REMARK_GAP_S;
        }
        self.remark = Some(what);
        self.remark_cool = REMARK_GAP_S / self.talk();
        self.quiet_from_now();
    }

    /// Something was just said: the silence a musing waits out starts again.
    fn quiet_from_now(&mut self) {
        let muse = self.options.muse_s;
        if muse > 0.0 {
            self.muse_in = Some(self.say_rng.range(muse, 2.0 * muse));
        }
    }

    /// The duck said something the brain did not raise (what its camera saw): the brain's own
    /// remarks keep their distance from it as from one another.
    pub fn spoke(&mut self) {
        if self.options.speak {
            self.remark_cool = self.remark_cool.max(REMARK_GAP_S / self.talk());
            self.quiet_from_now();
        }
    }

    /// [`Options::talk`], kept to what makes sense: a tenth as talkative to ten times.
    fn talk(&self) -> f64 {
        if self.options.talk.is_finite() {
            self.options.talk.clamp(0.1, 10.0)
        } else {
            1.0
        }
    }

    /// Start a quack burst; the first quack is the caller's to emit. One quack 45% of the time,
    /// two 30%, three 18%, four 7%.
    fn start_quack_burst(&mut self) {
        let r = self.rng.unit();
        let count: u32 = if r < 0.45 {
            1
        } else if r < 0.75 {
            2
        } else if r < 0.93 {
            3
        } else {
            4
        };
        self.quack_t = 0.0;
        self.quacks_left = count - 1;
        self.burst_gap_in = self.rng.range(0.30, 0.45);
    }

    /// The quack's mouth: a half-sine over `QUACK_ANIM_S`.
    fn mouth_now(&self) -> f64 {
        if self.quack_t < QUACK_ANIM_S {
            (std::f64::consts::PI * self.quack_t / QUACK_ANIM_S).sin()
        } else {
            0.0
        }
    }

    fn enter(&mut self, next: State) {
        if self.walking_to_goal() {
            self.bout.log(self.here());
        }
        // A visit over, however it ended: none for a while.
        if matches!(self.state, State::Approach | State::Greet)
            && !matches!(next, State::Approach | State::Greet)
        {
            self.visit = None;
            self.visit_next = self.clock + VISIT_GAP_S;
        }
        // A robot that does not pose its body looks around instead.
        let next = if !self.options.body_pose
            && matches!(next, State::Stretch | State::Ruffle | State::Dance)
        {
            State::LookAround
        } else {
            next
        };
        // A robot that does not nap chills instead — unless the sit is somebody else's.
        let adopting = std::mem::take(&mut self.adopting);
        let next = if next == State::Nap && !self.options.nap && !adopting {
            State::Chill
        } else {
            next
        };
        self.turn_left = None;
        self.turn_walked = None;
        self.seek = None;
        self.route.clear();
        self.planned = false;
        self.replans = 0;
        let ahead = std::mem::take(&mut self.goal_ahead);
        if next == State::Survey {
            self.surveyed_at = Some(self.last_pose);
            self.surveyed_clock = self.clock;
            self.remark(Remark::Survey, 0.2);
        }
        self.state = next;
        self.t_state = 0.0;
        self.retarget_in = 0.0;
        if next != State::GroundPick {
            self.pick_pending = false;
        }
        self.state_dur = match next {
            State::Chill => self.rng.range(3.0, 7.0),
            State::LookAround => self.rng.range(3.5, 7.0),
            State::Wander => {
                // Start "glancing" with an expired timer, so the first tick flips to the
                // forward-looking pose at once.
                self.glancing = true;
                self.glance_in = 0.0;
                if let Some(route) = self.plan_route(false) {
                    // The map knows a way to somewhere worth going: walk it.
                    self.begin_route(route);
                } else {
                    let goal = if ahead {
                        // Just turned to face clear floor: that is the way to go.
                        let yaw = self.here()[2];
                        self.pick_goal_among(&[yaw])
                    } else {
                        self.pick_goal()
                    };
                    self.goal = Some(goal);
                    self.bout = Bout::starting(self.here(), goal);
                    if !(ahead && self.outing_m > OUTING_LEFT_M) {
                        // A new walk: this much ground to cover, however the walls turn it.
                        self.outing_m = self.bout.best_left_m;
                        self.outing_turns = 0;
                    }
                }
                // Ends on arrival, or when it stops getting closer (see `GOAL_PATIENCE_S`).
                BOUT_MAX_S
            }
            State::TurnInPlace => {
                // Near the policy's top yaw rate: snappy turns read better than slow ones.
                // Usually aimed at the least-visited direction; sometimes a spin on a whim.
                let rate = self.rng.range(0.8, 1.0) * self.max_turn;
                self.turn_rate = rate * if self.rng.chance(0.5) { 1.0 } else { -1.0 };
                let mut dur = self.rng.range(0.8, 2.0);
                if self.rng.chance(0.7) {
                    let target = self.pick_heading(std::f64::consts::PI);
                    let delta = wrap_angle(target - self.here()[2]);
                    if delta.abs() > 0.3 {
                        self.turn_rate = rate * delta.signum();
                        dur = (delta.abs() / rate.max(1e-3)).clamp(0.5, 2.2);
                    }
                }
                dur
            }
            State::Zoomies => {
                self.energy = (self.energy - 0.08).max(0.05);
                let dur = self.rng.range(2.5, 5.0);
                // The wheee ride is the zoomies' soundtrack, and a quack would cut it off (one
                // sound at a time), so quacks wait.
                self.next_quack_in = self.next_quack_in.max(dur + 1.0);
                dur
            }
            State::Stretch => self.rng.range(5.5, 6.5),
            State::Ruffle => self.rng.range(1.4, 2.0),
            State::Dance => {
                // It kicks off with an excited chirp.
                self.next_quack_in = self.next_quack_in.min(0.5);
                self.rng.range(5.0, 8.0)
            }
            State::Sneeze => {
                self.sneeze_fired = false;
                self.rng.range(2.6, 3.2)
            }
            // Petted exits when the hand leaves; the cap is a safety net for a stuck flag.
            State::Petted => 90.0,
            State::Nap => {
                self.nap_doze = self.rng.chance(0.55);
                self.nap_sit_sent = false;
                self.nap_stand_sent = false;
                self.nap_woken = false;
                self.droop = -0.3;
                let dur = if self.nap_doze {
                    self.rng.range(20.0, 40.0)
                } else {
                    self.rng.range(12.0, 25.0)
                };
                // Dozing ducks do not quack; the relaxed flavour keeps them.
                if self.nap_doze {
                    self.next_quack_in = self.next_quack_in.max(dur + 2.0);
                }
                dur
            }
            // Effectively "until the pick completes".
            State::GroundPick => 60.0,
            // Both end by themselves (see `step`); the cap is a safety net.
            State::Laser => {
                self.laser_seen_at = 0.0;
                600.0
            }
            State::Survey => self.rng.range(SURVEY_S.0, SURVEY_S.1),
            State::Brace => BRACE_S,
            State::Approach => {
                // No glances on the way: the head starts, and stays, on where the feet are going.
                self.glancing = false;
                self.head = [0.0, -0.05, 0.0, 0.0];
                VISIT_MAX_S
            }
            State::Greet => {
                self.greet_missed = self.visit.is_none_or(|friend| friend.age_s > VISIT_GONE_S);
                if self.greet_missed {
                    tracing::info!("nobody here after all");
                    self.say(Remark::Missed);
                    MISSED_S
                } else {
                    self.say(Remark::Greet);
                    // And a happy quack, for a duck with no words: `main.rs` drops a quack
                    // that would fall on a sentence.
                    self.next_quack_in = self.next_quack_in.min(0.3);
                    self.rng.range(GREET_S.0, GREET_S.1)
                }
            }
            State::BallPlay => {
                self.ball_seen_at = None;
                self.ball_kicks_from = None;
                self.ball_kick_goal = self.rng.range(3.0, 9.0) as u32;
                self.ball_play_s = self.rng.range(60.0, 180.0) * (1.0 - 0.7 * self.ball_boredom);
                self.ball_play_s + BALL_SEARCH_S + BALL_LOST_S
            }
        };
        if next == State::Wander {
            self.remark(Remark::Explore, 0.12);
        }
        tracing::info!(state = ?next, dur_s = self.state_dur, energy = self.energy, "→");
    }

    /// The next state, conditioned on where we are coming from. Wander chains into turns, more
    /// wandering or zoomies so exploration reads as purposeful; picks and stretches only start
    /// from standing, never mid-stride.
    fn pick_next_state(
        &mut self,
        can_ground_pick: bool,
        can_zoom: bool,
        can_nap: bool,
        can_ball: bool,
    ) -> State {
        if self.options.keen > 0.0
            && matches!(self.state, State::Wander | State::Survey)
            && self.energy > KEEN_MIN_E
            && self.rng.chance(self.options.keen)
        {
            return State::Wander;
        }
        let r = self.rng.unit();
        match self.state {
            State::Wander => {
                // Keep exploring more often than settling; a walk often ends with a shake.
                if r < 0.20 {
                    // A route sets its own heading: a turn first is a turn for nothing.
                    if self.options.plan {
                        State::Wander
                    } else {
                        State::TurnInPlace
                    }
                } else if r < 0.30 && can_zoom {
                    State::Zoomies
                } else if r < 0.50 {
                    State::Wander
                } else if r < 0.58 {
                    State::Ruffle
                } else if r < 0.80 {
                    State::LookAround
                } else {
                    State::Chill
                }
            }
            State::TurnInPlace => {
                // A turn is usually a prelude to going somewhere.
                if r < 0.55 {
                    State::Wander
                } else if r < 0.80 {
                    State::LookAround
                } else {
                    State::Chill
                }
            }
            // Catch its breath after zoomies.
            State::Zoomies => {
                if r < 0.5 {
                    State::Chill
                } else {
                    State::LookAround
                }
            }
            // Feathers back in place: look around, settle, or go somewhere.
            State::Ruffle => {
                if r < 0.40 {
                    State::LookAround
                } else if r < 0.70 {
                    State::Chill
                } else {
                    State::Wander
                }
            }
            // Shake it off after a sneeze, usually.
            State::Sneeze => {
                if r < 0.35 {
                    State::Ruffle
                } else if r < 0.70 {
                    State::LookAround
                } else {
                    State::Chill
                }
            }
            // Standing states: anything goes, but ENERGY shapes the pool. A fresh duck wants to
            // go; a tired one parks, grooms, naps.
            _ => {
                let e = self.energy;
                let lean_ok = !self.wall_behind(REAR_POSE_M);
                let weights: [(State, f64); 10] = [
                    (State::Wander, 0.16 + 0.28 * e),
                    (State::TurnInPlace, 0.06),
                    (State::Zoomies, if can_zoom && e > 0.5 { 0.07 } else { 0.0 }),
                    (
                        State::Nap,
                        if can_nap {
                            0.03 + 0.11 * (1.0 - e)
                        } else {
                            0.0
                        },
                    ),
                    // Both lean the body, and the gait may step back to hold it: never with a wall
                    // close behind.
                    (State::Stretch, if lean_ok { 0.05 } else { 0.0 }),
                    (State::GroundPick, if can_ground_pick { 0.05 } else { 0.0 }),
                    (State::Ruffle, 0.06),
                    (State::Dance, if e > 0.4 && lean_ok { 0.05 } else { 0.0 }),
                    (State::Sneeze, 0.03),
                    // A fresh, unbored duck goes looking for the ball fairly often; a bored one
                    // hardly ever.
                    (
                        State::BallPlay,
                        if can_ball {
                            0.08 * (1.0 - self.ball_boredom) * self.energy
                        } else {
                            0.0
                        },
                    ),
                ];
                let look = (State::LookAround, 0.12 + 0.06 * (1.0 - e));
                let total: f64 = weights.iter().map(|(_, w)| w).sum::<f64>() + look.1 + 0.10;
                let mut x = r * total;
                for (state, w) in weights.into_iter().chain([look]) {
                    if x < w {
                        return state;
                    }
                    x -= w;
                }
                State::Chill
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_SPEED: f64 = 0.3;
    const MAX_TURN: f64 = 1.5;

    fn clear_ahead() -> Option<Obstacle> {
        Some(Obstacle {
            ahead_m: f64::INFINITY,
            away: 1.0,
            age_s: 0.0,
        })
    }

    fn world(pose: [f64; 3]) -> World {
        World {
            busy: false,
            petting: false,
            heard: None,
            can_ground_pick: true,
            can_sit_stand: true,
            sitting: false,
            obstacle: clear_ahead(),
            drop_ahead: false,
            drop_caution: None,
            pose,
            laser: Laser::default(),
            ball: Ball::default(),
            map: MapFix::Off,
            friend: None,
        }
    }

    /// A fake robot around the brain: integrates the twist into a pose (the wander pivot needs
    /// yaw feedback to complete, the novelty grid needs real displacement), runs a 4 s ground
    /// pick and a 2 s sit transition, both busy, as `robotd` does.
    struct Bench {
        brain: Brain,
        pose: [f64; 3],
        busy_ticks: u32,
        sitting: bool,
        sit_flip_pending: bool,
    }

    impl Bench {
        fn new(seed: u64) -> Self {
            Self {
                brain: Brain::new(MAX_SPEED, MAX_TURN, seed),
                pose: [0.0; 3],
                busy_ticks: 0,
                sitting: false,
                sit_flip_pending: false,
            }
        }

        fn tick(&mut self, world_fn: impl Fn(&mut World)) -> Step {
            let dt = 0.02;
            let busy = self.busy_ticks > 0;
            if self.busy_ticks > 0 {
                self.busy_ticks -= 1;
                if self.busy_ticks == 0 && self.sit_flip_pending {
                    self.sitting = !self.sitting;
                    self.sit_flip_pending = false;
                }
            }
            let mut w = world(self.pose);
            w.busy = busy;
            w.sitting = self.sitting;
            world_fn(&mut w);
            let out = self.brain.step(dt, &w);
            self.pose[2] = wrap_angle(self.pose[2] + out.cmd[2] * dt);
            self.pose[0] += out.cmd[0] * self.pose[2].cos() * dt;
            self.pose[1] += out.cmd[0] * self.pose[2].sin() * dt;
            if out.ground_pick && !busy {
                self.busy_ticks = 200;
            }
            if out.sit_toggle && !busy {
                self.busy_ticks = 100;
                self.sit_flip_pending = true;
            }
            out
        }
    }

    /// A duck that speaks is the same duck: with the same dice and the same world, every command
    /// of ten minutes is the one a silent duck gives. And what it says is paced: a greeting
    /// first, then never two remarks within [`REMARK_GAP_S`], and something now and then.
    #[test]
    fn a_duck_that_speaks_walks_as_a_silent_one_and_does_not_chatter() {
        let mut silent = Bench::new(0x5eed);
        let mut talker = Bench::new(0x5eed);
        talker.brain.options.speak = true;
        let mut said: Vec<(f64, Remark)> = Vec::new();
        for tick in 0..(10 * 60 * 50) {
            let quiet = silent.tick(|_| {});
            let spoken = talker.tick(|_| {});
            assert_eq!(quiet.remark, None, "a duck with no words said something");
            assert_eq!(
                Step {
                    remark: None,
                    ..spoken
                },
                quiet,
                "speaking changed what the duck did at tick {tick}"
            );
            if let Some(remark) = spoken.remark {
                said.push((f64::from(tick) * 0.02, remark));
            }
        }
        assert_eq!(
            said.first().map(|(t, r)| (*t, *r)),
            Some((0.0, Remark::Hello))
        );
        assert_eq!(said.iter().filter(|(_, r)| *r == Remark::Hello).count(), 1);
        for pair in said.windows(2) {
            assert!(
                pair[1].0 - pair[0].0 >= REMARK_GAP_S - 0.03,
                "{:?} too soon after {:?}",
                pair[1],
                pair[0]
            );
        }
        assert!(
            (4..=50).contains(&said.len()),
            "ten minutes of duck said {} things: {said:?}",
            said.len()
        );
    }

    /// A talkative duck ([`Options::talk`]) is still the same duck on its feet: it says more,
    /// its remarks closer together by as much, and walks the silent duck's course.
    #[test]
    fn a_talkative_duck_says_more_and_walks_the_same() {
        let count = |talk: f64| {
            let mut silent = Bench::new(0x5eed);
            let mut talker = Bench::new(0x5eed);
            talker.brain.options.speak = true;
            talker.brain.options.talk = talk;
            let mut said: Vec<f64> = Vec::new();
            for tick in 0..(10 * 60 * 50) {
                let quiet = silent.tick(|_| {});
                let spoken = talker.tick(|_| {});
                assert_eq!(
                    Step {
                        remark: None,
                        ..spoken
                    },
                    quiet,
                    "talking changed what the duck did at tick {tick}"
                );
                if spoken.remark.is_some() {
                    said.push(f64::from(tick) * 0.02);
                }
            }
            for pair in said.windows(2) {
                assert!(
                    pair[1] - pair[0] >= REMARK_GAP_S / talk - 0.03,
                    "at talk {talk}: {} too soon after {}",
                    pair[1],
                    pair[0]
                );
            }
            said.len()
        };
        let (as_written, talkative) = (count(1.0), count(3.0));
        // And one that muses is never quiet for longer than twice its wait, awake.
        let mut silent = Bench::new(0x5eed);
        let mut muser = Bench::new(0x5eed);
        muser.brain.options.speak = true;
        muser.brain.options.nap = false;
        silent.brain.options.nap = false;
        muser.brain.options.muse_s = 15.0;
        let (mut last, mut longest, mut musings) = (0.0, 0.0f64, 0);
        for tick in 0..(10 * 60 * 50) {
            let quiet = silent.tick(|_| {});
            let spoken = muser.tick(|_| {});
            assert_eq!(
                Step {
                    remark: None,
                    ..spoken
                },
                quiet,
                "musing changed what the duck did at tick {tick}"
            );
            if let Some(remark) = spoken.remark {
                let t = f64::from(tick) * 0.02;
                longest = longest.max(t - last);
                last = t;
                musings += usize::from(remark == Remark::Musing);
            }
        }
        assert!(longest <= 30.1, "quiet for {longest} s");
        assert!(musings >= 5, "{musings} musings in ten minutes");
        assert!(
            talkative >= as_written * 3 / 2,
            "at talk 3 the duck said {talkative} things, at 1 {as_written}"
        );
    }

    /// The edge of a stair is said at once, whatever was said just before, and once: standing
    /// at the edge it has marked, the duck does not go on about it.
    #[test]
    fn the_floor_ending_is_remarked_on_once_and_at_once() {
        let mut bench = Bench::new(7);
        bench.brain.options.speak = true;
        let hello = bench.tick(|_| {});
        assert_eq!(hello.remark, Some(Remark::Hello));
        // Walking, with the floor ending inside the stop distance.
        bench.brain.enter(State::Wander);
        let mut edges = 0;
        for _ in 0..(20 * 50) {
            if bench.brain.state() != State::Wander {
                bench.brain.enter(State::Wander);
            }
            let out = bench.tick(|w| {
                w.drop_ahead = true;
                w.obstacle = Some(Obstacle {
                    ahead_m: 0.05,
                    away: 1.0,
                    age_s: 0.0,
                });
            });
            edges += usize::from(out.remark == Some(Remark::Edge));
            assert_ne!(out.remark, Some(Remark::Blocked));
        }
        assert_eq!(edges, 1);
    }

    /// Ten minutes at 50 Hz: everything stays in range, and the duck actually does things —
    /// walks, stands still more than it walks, picks, naps and stands back up.
    #[test]
    fn ten_minutes_of_duck_stay_in_bounds_and_do_things() {
        let mut bench = Bench::new(0x5eed);
        let (mut walk, mut still, mut picks, mut naps, mut quacks) = (0, 0, 0, 0, 0);
        let mut seen = std::collections::HashSet::new();
        let mut farthest = 0.0f64;
        for _ in 0..(10 * 60 * 50) {
            let out = bench.tick(|_| {});
            seen.insert(bench.brain.state());
            farthest = farthest.max(bench.pose[0].hypot(bench.pose[1]));
            assert!(
                (0.0..=MAX_SPEED + 1e-9).contains(&out.cmd[0]),
                "vx out of range: {}",
                out.cmd[0]
            );
            assert!(out.cmd[1] == 0.0, "the brain never strafes");
            assert!(
                out.cmd[2].abs() <= MAX_TURN + 0.6 + 1e-9,
                "wz: {}",
                out.cmd[2]
            );
            assert!((0.0..=1.0).contains(&out.mouth), "mouth: {}", out.mouth);
            assert!((0.0..=1.0).contains(&out.head_alpha));
            for h in out.head {
                assert!(h.abs() <= 1.5, "head target out of range: {h}");
            }
            assert!(out.body[0].abs() <= 0.025 && out.body[1].abs() <= 0.2618);
            assert!(out.body[2].abs() <= 0.2618);
            if out.cmd[0] > 0.01 {
                walk += 1;
            } else {
                still += 1;
            }
            picks += usize::from(out.ground_pick);
            naps += usize::from(out.sit_toggle && !bench.sitting);
            quacks += usize::from(out.sound == Some(Sound::Chirp));
        }
        // The runtime's bounds: wandering is deliberately dominant, so ask only that the duck walks
        // a good deal and still spends real time standing around being a duck.
        assert!(walk > 60 * 50, "barely walked: {walk} ticks");
        assert!(
            still > 60 * 50,
            "basically never stood still: {still} ticks"
        );
        // On a robot the random-heading wander stayed within half a metre of where it started.
        // Walking to goal points is what makes it range.
        assert!(
            farthest > 2.0,
            "never got far from the start: {farthest:.2} m"
        );
        assert!(picks > 0, "never pecked");
        assert!(naps > 0, "never napped");
        assert!(quacks >= 20, "too quiet: {quacks}");
        assert!(
            !bench.sitting || bench.brain.state() == State::Nap,
            "stuck seated"
        );
        for state in [
            State::Wander,
            State::TurnInPlace,
            State::LookAround,
            State::Chill,
        ] {
            assert!(seen.contains(&state), "never entered {state:?}");
        }
    }

    /// With odometry believed, a wander bout walks to its goal and stops there — not short of it
    /// on the timer, not past it.
    #[test]
    fn a_wander_bout_walks_to_its_goal() {
        let mut bench = Bench::new(21);
        bench.brain.next_quack_in = 1e9;
        bench.brain.enter(State::Wander);
        let goal = bench.brain.goal.expect("a goal on entry");
        let start = goal[0].hypot(goal[1]);
        assert!(start >= 1.0, "a goal worth walking to: {start:.2} m");
        let mut closest = f64::MAX;
        while bench.brain.state() == State::Wander {
            bench.tick(|_| {});
            closest = closest.min((goal[0] - bench.pose[0]).hypot(goal[1] - bench.pose[1]));
        }
        assert!(closest < GOAL_REACHED_M, "ended {closest:.2} m short");
        assert!(bench.brain.bout.reached);
    }

    /// Where an obstacle stopped the duck, the next goal does not lead back.
    #[test]
    fn a_goal_avoids_where_the_way_was_shut() {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 9);
        // A wall a little ahead in every direction but one: +y.
        for k in 0..16 {
            let a = std::f64::consts::TAU * k as f64 / 16.0;
            if (a - std::f64::consts::FRAC_PI_2).abs() > 1.0 {
                brain.blocked.push(([0.5 * a.cos(), 0.5 * a.sin()], 0.0));
            }
        }
        for _ in 0..20 {
            let goal = brain.pick_goal();
            assert!(goal[1] > 0.5, "goal {goal:?} goes through the wall");
        }
    }

    /// Every start from a standstill gets the kick, whatever stopped the duck before — the twin's
    /// gait does not get going below 0.25 m/s, and a bout that began after Chill used to inherit
    /// the last walk's timer and start at 0.2, standing still with `walk` on its label.
    #[test]
    fn every_walk_starts_with_a_kick() {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 1);
        brain.cmd = [0.2, 0.0, 0.0];
        brain.walking_s = 10.0;
        assert_eq!(brain.walkable(0.2, 0.02), 0.2, "mid-walk: as asked");
        brain.cmd = [0.0; 3];
        assert_eq!(brain.walkable(0.2, 0.02), MAX_SPEED, "a start: the kick");
        brain.cmd = [0.3, 0.0, 0.0];
        for _ in 0..40 {
            brain.walkable(0.2, 0.02);
        }
        assert_eq!(
            brain.walkable(0.05, 0.02),
            MIN_WALK_VX,
            "never below what the gait walks at"
        );
    }

    /// No ToF at all must mean no walking — turning is fine, advancing blind is not.
    #[test]
    fn without_a_tof_the_duck_never_advances() {
        let mut bench = Bench::new(7);
        for _ in 0..(5 * 60 * 50) {
            let out = bench.tick(|w| w.obstacle = None);
            assert_eq!(
                out.cmd[0],
                0.0,
                "advanced blind in {:?}",
                bench.brain.state()
            );
        }
    }

    /// Something at beak distance ahead stops the walk and turns the duck away from it, toward
    /// the side the obstacle model said was clearer.
    #[test]
    fn an_obstacle_at_the_beak_turns_the_duck_away() {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 3);
        brain.enter(State::Wander);
        let mut w = world([0.0; 3]);
        w.obstacle = Some(Obstacle {
            ahead_m: 0.10,
            away: -1.0,
            age_s: 0.0,
        });
        let out = brain.step(0.02, &w);
        assert_eq!(out.cmd[0], 0.0);
        assert!(out.cmd[2] < 0.0, "should turn right, got {}", out.cmd[2]);
        assert_eq!(brain.state(), State::TurnInPlace);
    }

    /// The robot answers the next tick; the state stream says so the tick after. A pick that has
    /// not gone busy yet has not finished — the runtime read "idle" there as "done" in-process,
    /// where there was no round trip to wait for.
    #[test]
    fn a_ground_pick_is_finished_only_after_it_ran() {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 11);
        brain.enter(State::GroundPick);
        let w = world([0.0; 3]);
        assert!(brain.step(0.02, &w).ground_pick, "asks once");
        let out = brain.step(0.02, &w);
        assert!(!out.ground_pick);
        assert_eq!(
            brain.state(),
            State::GroundPick,
            "not running yet is not done"
        );
        let mut busy = w;
        busy.busy = true;
        brain.step(0.02, &busy);
        brain.step(0.02, &w);
        assert_eq!(brain.state(), State::Chill, "ran, and is over");
    }

    /// Seated by someone else (the pad's D-pad down, then the pad let go): the brain adopts it as
    /// a nap and stands the robot back up in the end, rather than never asking.
    #[test]
    fn a_robot_left_seated_is_eventually_stood_up() {
        let mut bench = Bench::new(5);
        bench.sitting = true;
        let mut stood = false;
        for _ in 0..(60 * 50) {
            let out = bench.tick(|_| {});
            if out.sit_toggle && bench.sitting {
                stood = true;
                break;
            }
        }
        assert!(stood, "never asked to stand up");
    }

    /// A voice gets an answer, after a beat.
    #[test]
    fn a_voice_is_answered() {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 13);
        // Silence the spontaneous quacks so the only chirp is the answer.
        brain.next_quack_in = 1e9;
        let mut w = world([0.0; 3]);
        w.heard = Some(Heard::Voice);
        brain.step(0.02, &w);
        w.heard = None;
        let answered = (0..100).any(|_| brain.step(0.02, &w).sound == Some(Sound::Chirp));
        assert!(answered);
    }

    /// A dot interrupts a wandering duck: laser on, hands off so `robotd` has the legs and head,
    /// and a chase that ends a couple of seconds after the dot goes.
    #[test]
    fn a_dot_is_chased_and_let_go_of() {
        let mut bench = Bench::new(3);
        bench.brain.enter(State::Wander);
        let out = bench.tick(|_| {});
        assert!(out.laser, "the laser is on while the duck could chase");
        let out = bench.tick(|w| {
            w.laser = Laser {
                on: true,
                dot: true,
            }
        });
        assert_eq!(bench.brain.state(), State::Laser);
        assert!(out.hands_off && out.cmd == [0.0; 3] && out.head == [0.0; 4]);
        for _ in 0..50 * 5 {
            bench.tick(|w| {
                w.laser = Laser {
                    on: true,
                    dot: true,
                }
            });
        }
        assert_eq!(
            bench.brain.state(),
            State::Laser,
            "still chasing a dot in sight"
        );
        for _ in 0..(50.0 * (LASER_LOST_S + 0.5)) as usize {
            bench.tick(|w| {
                w.laser = Laser {
                    on: true,
                    dot: false,
                }
            });
        }
        assert_eq!(
            bench.brain.state(),
            State::LookAround,
            "looking for where it went"
        );
    }

    /// Chasing tires the duck faster than walking. Tired, it switches the laser off and rests, and
    /// switches it back on only once it has rested.
    #[test]
    fn a_tired_duck_stops_chasing_and_plays_again_once_rested() {
        let mut bench = Bench::new(4);
        bench.brain.energy = 0.5;
        bench.brain.enter(State::Laser);
        let mut chased_s = 0.0;
        while bench.brain.state() == State::Laser {
            bench.tick(|w| {
                w.laser = Laser {
                    on: true,
                    dot: true,
                }
            });
            chased_s += 0.02;
            assert!(chased_s < 60.0, "never tired of the dot");
        }
        // From 0.5 to the tired line at one unit per 50 s.
        assert!(
            (10.0..20.0).contains(&chased_s),
            "tired after {chased_s:.1} s"
        );
        assert_eq!(bench.brain.state(), State::Nap);
        let out = bench.tick(|w| {
            w.laser = Laser {
                on: true,
                dot: true,
            }
        });
        assert!(!out.laser, "the laser goes off for a nap after a chase");
        assert_ne!(
            bench.brain.state(),
            State::Laser,
            "a dot does not wake a napping duck"
        );
        // Rested and standing again (the bench's sit is cut short: a busy tick moves no energy).
        bench.busy_ticks = 0;
        bench.sit_flip_pending = false;
        bench.sitting = false;
        bench.brain.energy = LASER_RESTED_E + 0.05;
        bench.brain.enter(State::Chill);
        assert!(bench.tick(|_| {}).laser, "rested: the laser is back on");
    }

    /// A ball game with no ball around gives up after the search, and does not try again for a
    /// while — longer after every miss in a row.
    #[test]
    fn no_ball_around_backs_off() {
        let mut bench = Bench::new(5);
        bench.brain.enter(State::BallPlay);
        let out = bench.tick(|w| w.ball.on = true);
        assert!(out.soccer && !out.laser && out.hands_off);
        for _ in 0..(50.0 * (BALL_SEARCH_S + 1.0)) as usize {
            bench.tick(|w| w.ball.on = true);
        }
        assert_eq!(bench.brain.state(), State::LookAround);
        let first = bench.brain.ball_next_try - bench.brain.clock;
        assert!(
            (BALL_RETRY_S - 1.0..=BALL_RETRY_S).contains(&first),
            "{first}"
        );
        bench.brain.enter(State::BallPlay);
        for _ in 0..(50.0 * (BALL_SEARCH_S + 1.0)) as usize {
            bench.tick(|w| w.ball.on = true);
        }
        let second = bench.brain.ball_next_try - bench.brain.clock;
        assert!(
            second > 1.9 * first,
            "the second miss waits longer: {second} vs {first}"
        );
    }

    /// A game ends on enough kicks, with a cooldown before the next one, and leaves the duck a
    /// little bored of the ball.
    #[test]
    fn a_game_ends_and_the_ball_waits() {
        let mut bench = Bench::new(6);
        bench.brain.energy = 0.9;
        bench.brain.enter(State::BallPlay);
        let goal = bench.brain.ball_kick_goal;
        assert!((3..=8).contains(&goal));
        let mut kicks = 0;
        for i in 0..50 * 120 {
            if bench.brain.state() != State::BallPlay {
                break;
            }
            if i % (50 * 5) == 0 && i > 0 {
                kicks += 1;
            }
            let out = bench.tick(|w| {
                w.ball = Ball {
                    on: true,
                    seen: true,
                    kicks,
                }
            });
            if bench.brain.state() == State::BallPlay {
                assert!(out.soccer && out.hands_off);
            }
        }
        assert_ne!(bench.brain.state(), State::BallPlay, "the game ended");
        assert!(bench.brain.ball_boredom > 0.0);
        assert!(bench.brain.ball_next_try - bench.brain.clock >= 240.0);
        assert!(!bench.tick(|_| {}).soccer, "and soccer goes off");
    }

    /// Bored of the ball, the duck almost never picks it: the weight falls with boredom.
    #[test]
    fn a_bored_duck_rarely_picks_the_ball() {
        let count = |boredom: f64| {
            let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 7);
            brain.energy = 0.9;
            brain.ball_boredom = boredom;
            (0..20_000)
                .filter(|_| brain.pick_next_state(true, true, true, true) == State::BallPlay)
                .count()
        };
        let (fresh, bored) = (count(0.0), count(0.95));
        assert!(fresh > 500, "a fresh duck plays: {fresh}");
        assert!(bored * 10 < fresh, "a bored one hardly: {bored} vs {fresh}");
    }

    /// The first fix carries what was kept in odometry's frame into the map's: a place the duck
    /// dwelt in before the map knew it is the same place after.
    #[test]
    fn the_first_fix_moves_the_novelty_grid_into_the_map() {
        let mut bench = Bench::new(8);
        bench.brain.enter(State::Chill);
        for _ in 0..50 * 5 {
            bench.tick(|_| {});
        }
        assert!(bench.brain.visit_at(0.1, 0.1) > 4.0, "dwelt at the start");
        // The odometry origin sits at (10, -3) in the map, turned a quarter.
        let t = [10.0, -3.0, std::f64::consts::FRAC_PI_2];
        bench.tick(|w| w.map = MapFix::Known(t));
        assert!(bench.brain.in_map);
        let here = map::apply(t, [0.1, 0.1]);
        assert!(
            bench.brain.visit_at(here[0], here[1]) > 4.0,
            "the dwell moved with it"
        );
        assert!(
            bench.brain.visit_at(0.1, 0.1) < 1.0,
            "and left odometry's origin"
        );
        assert!(bench.brain.visits_in_map().is_some());
    }

    /// With a map, a wander bout that reaches its goal ends in a survey: standing still, the head
    /// sweeping both ways.
    #[test]
    fn a_goal_reached_is_surveyed() {
        let mut bench = Bench::new(9);
        bench.brain.next_quack_in = 1e9;
        let fix = |w: &mut World| w.map = MapFix::Known(map::IDENTITY);
        bench.tick(fix);
        bench.brain.enter(State::Wander);
        let mut ticks = 0;
        while bench.brain.state() == State::Wander {
            bench.tick(fix);
            ticks += 1;
            assert!(ticks < 50 * 60, "never arrived");
        }
        assert!(bench.brain.bout.reached, "the bout ended at its goal");
        assert_eq!(bench.brain.state(), State::Survey);
        let (mut left, mut right) = (false, false);
        while bench.brain.state() == State::Survey {
            let out = bench.tick(fix);
            assert_eq!(out.cmd, [0.0; 3], "a survey stands still");
            left |= out.head[2] > 0.5;
            right |= out.head[2] < -0.5;
        }
        assert!(left && right, "the head swept both ways");
    }

    /// Lost, the duck does not walk off: it surveys and turns, for a while — then lives again.
    #[test]
    fn a_lost_duck_surveys_in_place_then_gives_up_waiting() {
        let mut bench = Bench::new(10);
        bench.brain.energy = 1.0;
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        bench.brain.enter(State::Wander);
        bench.tick(|w| w.map = MapFix::Lost);
        assert_eq!(
            bench.brain.state(),
            State::Survey,
            "stopped walking at once"
        );
        let start = bench.pose;
        let mut surveys = 0;
        let mut last = State::Survey;
        for _ in 0..(50.0 * (LOST_PATIENCE_S - 5.0)) as usize {
            bench.tick(|w| w.map = MapFix::Lost);
            let state = bench.brain.state();
            assert!(
                !matches!(state, State::Wander | State::Zoomies),
                "walked while lost"
            );
            if state == State::Survey && last != State::Survey {
                surveys += 1;
            }
            last = state;
        }
        assert!(surveys >= 5, "surveyed {surveys} times");
        let moved = (bench.pose[0] - start[0]).hypot(bench.pose[1] - start[1]);
        assert!(moved < 0.3, "stayed where it was lost: {moved:.2} m");
        let mut walked = false;
        for _ in 0..50 * 120 {
            bench.tick(|w| w.map = MapFix::Lost);
            walked |= bench.brain.state() == State::Wander;
        }
        assert!(walked, "past its patience, the duck walks again");
    }

    /// A robot that does not pose its body, look for the ball or chase a dot never does: ten
    /// minutes without a body pose, a Stretch, a Ruffle, a Dance, a ball game or the laser — and
    /// it still walks, naps and looks around.
    #[test]
    fn what_a_robot_leaves_out_stays_out() {
        let mut bench = Bench::new(0x5eed);
        bench.brain.options = Options {
            body_pose: false,
            ball: false,
            laser: false,
            ..Options::default()
        };
        let mut seen = std::collections::HashSet::new();
        for _ in 0..(10 * 60 * 50) {
            // A dot in view the whole time: it is not chased.
            let out = bench.tick(|w| {
                w.laser = Laser {
                    on: true,
                    dot: true,
                }
            });
            seen.insert(bench.brain.state());
            assert!(!out.body_active, "posed its body");
            assert!(!out.soccer, "asked for the ball");
            assert!(!out.laser, "asked for the laser");
        }
        for state in [
            State::Stretch,
            State::Ruffle,
            State::Dance,
            State::BallPlay,
            State::Laser,
        ] {
            assert!(!seen.contains(&state), "entered {state:?}");
        }
        for state in [State::Wander, State::LookAround, State::Chill, State::Nap] {
            assert!(seen.contains(&state), "never entered {state:?}");
        }
        // Petted keeps its head and loses its sway.
        bench.brain.enter(State::Chill);
        let mut petted = false;
        for _ in 0..200 {
            let out = bench.tick(|w| w.petting = true);
            petted |= bench.brain.state() == State::Petted;
            assert!(!out.body_active, "posed its body while petted");
        }
        assert!(petted, "a hand is still felt");
    }

    /// Asked to survey every stop, the duck never settles into standing somewhere new without the
    /// wide look first — whether the bout reached its goal or gave up on it — and does not survey
    /// the same spot twice.
    #[test]
    fn every_new_stand_is_surveyed_when_asked() {
        let standing = |s: State| {
            matches!(
                s,
                State::Chill
                    | State::LookAround
                    | State::Sneeze
                    | State::Nap
                    | State::GroundPick
                    | State::Stretch
                    | State::Ruffle
                    | State::Dance
            )
        };
        let fix = |w: &mut World| w.map = MapFix::Known(map::IDENTITY);
        let run = |ask: bool| {
            let mut bench = Bench::new(77);
            bench.brain.options.survey_stops = ask;
            let mut surveyed: Option<[f64; 3]> = None;
            let (mut surveys, mut unsurveyed) = (0, 0);
            let mut last = bench.brain.state();
            for _ in 0..(10 * 60 * 50) {
                bench.tick(fix);
                let state = bench.brain.state();
                if state != last {
                    let far = surveyed.is_none_or(|at| {
                        (bench.pose[0] - at[0]).hypot(bench.pose[1] - at[1]) > SURVEY_MOVED_M + 0.05
                            || wrap_angle(bench.pose[2] - at[2]).abs() > SURVEY_TURNED_RAD + 0.1
                    });
                    if state == State::Survey {
                        if ask {
                            assert!(far || bench.brain.bout.reached, "surveyed one spot twice");
                        }
                        surveyed = Some(bench.pose);
                        surveys += 1;
                    } else if standing(state) && far {
                        unsurveyed += 1;
                    }
                }
                last = state;
            }
            (surveys, unsurveyed)
        };
        let (surveys, unsurveyed) = run(true);
        assert_eq!(unsurveyed, 0, "stood somewhere new without a survey");
        let (shipped, shipped_unsurveyed) = run(false);
        assert!(
            shipped_unsurveyed > 0,
            "as shipped, some stands go unsurveyed"
        );
        assert!(surveys > shipped, "{surveys} surveys against {shipped}");
    }

    /// Lost, with a turn asked for: every turn between two surveys goes that far by odometry, all
    /// the same way round, even when the gait is slow to start turning — and the duck still stays
    /// where it was lost.
    #[test]
    fn a_lost_duck_turns_as_far_as_asked_between_surveys() {
        const ASKED: f64 = 1.2;
        let mut bench = Bench::new(10);
        bench.brain.options.lost_turn_rad = ASKED;
        bench.brain.energy = 1.0;
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        bench.brain.enter(State::Wander);
        bench.tick(|w| w.map = MapFix::Lost);
        assert_eq!(bench.brain.state(), State::Survey);
        let start = bench.pose;
        // A gait that turns at 60 % of what is asked: the clock alone would stop short.
        let mut yaw = 0.0f64;
        let mut at_survey: Option<f64> = None;
        let mut turns: Vec<f64> = Vec::new();
        let mut last = State::Survey;
        for _ in 0..(50.0 * (LOST_PATIENCE_S - 5.0)) as usize {
            let before = bench.pose[2];
            let out = bench.tick(|w| w.map = MapFix::Lost);
            // Take back 40 % of the turn the bench integrated.
            bench.pose[2] = wrap_angle(bench.pose[2] - 0.4 * out.cmd[2] * 0.02);
            yaw += wrap_angle(bench.pose[2] - before);
            let state = bench.brain.state();
            if state == State::Survey && last != State::Survey {
                if let Some(from) = at_survey {
                    turns.push(yaw - from);
                }
                at_survey = Some(yaw);
            } else if at_survey.is_none() && state == State::TurnInPlace {
                at_survey = Some(yaw);
            }
            last = state;
        }
        assert!(turns.len() >= 4, "{} turns", turns.len());
        for t in &turns {
            assert!(t.abs() >= ASKED - 0.02, "turned only {t:.2} rad");
            assert!(t.abs() < ASKED + 0.3, "turned {t:.2} rad");
            assert!(t.signum() == turns[0].signum(), "turned back the other way");
        }
        let moved = (bench.pose[0] - start[0]).hypot(bench.pose[1] - start[1]);
        assert!(moved < 0.3, "stayed where it was lost: {moved:.2} m");
    }

    /// With a grid, goals keep off the walls it knows, and lean to where there is floor nobody has
    /// seen.
    #[test]
    fn goals_keep_off_known_walls_and_go_where_the_map_is_blank() {
        // 0.1 m cells, 8 m square, the robot in the middle. A wall runs north-south 1 m east of
        // it; west of it is all unknown; the rest is seen floor.
        let n = 80;
        let rows: Vec<String> = (0..n)
            .map(|_| {
                (0..n)
                    .map(|i| match i {
                        50 => '#',
                        0..30 => '?',
                        _ => '.',
                    })
                    .collect()
            })
            .collect();
        let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
        let grid = map::tests::grid(&rows, 0.1);
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 11);
        let mut w = world([4.0, 4.0, 0.0]);
        w.map = MapFix::Known(map::IDENTITY);
        brain.step(0.02, &w);
        brain.set_grid(std::sync::Arc::new(grid));
        let mut west = 0;
        for _ in 0..200 {
            let g = brain.pick_goal();
            assert!(g[0] < 4.9, "a goal through or past the wall: {g:?}");
            west += usize::from(g[0] < 3.5);
        }
        assert!(
            west > 120,
            "the blank side wins most of the time: {west}/200"
        );
    }

    /// A dot wakes a napping duck — up at once, and after it once standing. A nap that is the rest
    /// after a chase is the exception: the laser is off for it, so nothing is seen.
    #[test]
    fn a_dot_wakes_a_napping_duck() {
        let mut bench = Bench::new(12);
        bench.brain.energy = 0.5;
        bench.brain.next_quack_in = 1e9;
        bench.brain.enter(State::Nap);
        // Sit down, and doze a few seconds.
        for _ in 0..50 * 5 {
            bench.tick(|_| {});
        }
        assert!(bench.sitting && bench.brain.state() == State::Nap);
        let out = bench.tick(|_| {});
        assert!(out.laser, "the laser stays on through an ordinary nap");
        let out = bench.tick(|w| {
            w.laser = Laser {
                on: true,
                dot: true,
            }
        });
        assert!(out.sit_toggle, "up at once");
        let mut chased = false;
        for _ in 0..50 * 5 {
            bench.tick(|w| {
                w.laser = Laser {
                    on: true,
                    dot: true,
                }
            });
            chased |= bench.brain.state() == State::Laser;
        }
        assert!(chased, "standing, it went after the dot");
        assert!(!bench.sitting);
    }

    /// A grid with a wall along x = 0 (one 10 cm column), seen floor east of it: a duck at x > 0
    /// facing +x has the wall behind it.
    fn wall_to_the_west() -> std::sync::Arc<Grid> {
        let rows: Vec<String> = (0..40)
            .map(|_| (0..40).map(|i| if i == 0 { '#' } else { '.' }).collect())
            .collect();
        let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
        std::sync::Arc::new(map::tests::grid(&rows, 0.1))
    }

    /// A brain in the map, standing at `x` facing away from the wall to the west.
    fn by_the_wall(x: f64) -> (Brain, World) {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 13);
        let mut w = world([x, 2.0, 0.0]);
        w.map = MapFix::Known(map::IDENTITY);
        brain.step(0.02, &w);
        brain.set_grid(wall_to_the_west());
        brain.enter(State::Chill);
        (brain, w)
    }

    /// Drifting backwards towards a wall the map knows stops at once: whatever it was doing, the
    /// duck braces and steps forward onto floor the ToF sees clear — and never commands reverse.
    #[test]
    fn backing_into_a_known_wall_is_stopped() {
        let (mut brain, mut w) = by_the_wall(1.0);
        brain.enter(State::TurnInPlace);
        let mut braced_at = None;
        for i in 0..500 {
            // The gait drifting back at 10 cm/s, whatever was asked.
            w.pose[0] = 1.0 - 0.1 * 0.02 * f64::from(i);
            let out = brain.step(0.02, &w);
            assert!(out.cmd[0] >= 0.0, "never asks for reverse");
            if brain.state() == State::Brace {
                braced_at = Some(w.pose[0]);
                assert!(out.cmd[0] > 0.0, "steps forward onto clear floor");
                break;
            }
        }
        let at = braced_at.expect("braced before the wall");
        assert!(at > 0.1 + 0.2, "with room to spare: stopped at x = {at:.2}");
    }

    /// A duck in a square pen, `half` metres from the middle to each wall: the obstacle summary is
    /// a ray from the trunk along its heading, as the model would give it — and only while the
    /// head is looking roughly where the body points, as on the robot, where a head led 0.7 rad
    /// into a turn sees nothing of the path ahead.
    struct Pen {
        bench: Bench,
        half: f64,
        head_yaw: f64,
        /// When the way ahead was last observed, and the heading it was observed at.
        seen: Option<(f64, f64)>,
        t: f64,
        walked: f64,
        /// Wander bouts, and those that ended without a step.
        bouts: usize,
        stillborn: usize,
        bout_from: Option<[f64; 3]>,
        walking_ticks: usize,
        ticks: usize,
        /// Ticks spent walking forward with the beak already at the wall.
        into_wall: usize,
    }

    impl Pen {
        fn new(seed: u64, half: f64, options: Options) -> Self {
            let mut bench = Bench::new(seed);
            bench.brain.options = options;
            Self {
                bench,
                half,
                head_yaw: 0.0,
                seen: None,
                t: 0.0,
                walked: 0.0,
                bouts: 0,
                stillborn: 0,
                bout_from: None,
                walking_ticks: 0,
                ticks: 0,
                into_wall: 0,
            }
        }

        /// Trunk to the wall along `heading`, metres.
        fn ray(&self, heading: f64) -> f64 {
            self.ray_from(0.0, heading)
        }

        /// To the wall along `heading`, from a point `side` metres to the trunk's left. Nothing,
        /// from a point already through the wall.
        fn ray_from(&self, side: f64, heading: f64) -> f64 {
            let yaw = self.bench.pose[2];
            let x = self.bench.pose[0] - side * yaw.sin();
            let y = self.bench.pose[1] + side * yaw.cos();
            if x.abs() >= self.half || y.abs() >= self.half {
                return 0.0;
            }
            let (s, c) = heading.sin_cos();
            let along = |p: f64, d: f64| {
                if d > 1e-9 {
                    (self.half - p) / d
                } else if d < -1e-9 {
                    (-self.half - p) / d
                } else {
                    f64::INFINITY
                }
            };
            along(x, c).min(along(y, s))
        }

        fn tick(&mut self) {
            let yaw = self.bench.pose[2];
            // The 45° wedge reaches the walking corridor only with the head within about half a
            // radian of straight ahead.
            if self.head_yaw.abs() < 0.5 {
                self.seen = Some((self.t, yaw));
            }
            // The corridor the body sweeps: the nearest wall along its middle and its two edges.
            let half_width = crate::obstacle::HALF_WIDTH_M;
            let corridor = self
                .ray(yaw)
                .min(self.ray_from(half_width, yaw))
                .min(self.ray_from(-half_width, yaw));
            let obstacle = self.seen.map(|(at, from)| Obstacle {
                ahead_m: (corridor - crate::obstacle::BEAK_M).max(0.0),
                away: if self.ray(yaw + 0.6) >= self.ray(yaw - 0.6) {
                    1.0
                } else {
                    -1.0
                },
                age_s: if wrap_angle(yaw - from).abs() > 0.45 {
                    f64::INFINITY
                } else {
                    self.t - at
                },
            });
            let before = self.bench.pose;
            let was = self.bench.brain.state();
            let out = self.bench.tick(|w| w.obstacle = obstacle);
            self.head_yaw += 0.3 * (out.head[2] - self.head_yaw);
            self.t += 0.02;
            self.ticks += 1;
            let [x, y, _] = self.bench.pose;
            // Walking forward with the beak at the wall: the gate let it through.
            self.into_wall += usize::from(
                out.cmd[0] > 0.01 && self.ray(self.bench.pose[2]) < crate::obstacle::BEAK_M - 0.02,
            );
            self.walked += (x - before[0]).hypot(y - before[1]);
            self.walking_ticks += usize::from(out.cmd[0] > 0.01);
            let now = self.bench.brain.state();
            if now == State::Wander && was != State::Wander {
                self.bouts += 1;
                self.bout_from = Some(before);
            } else if now != State::Wander
                && was == State::Wander
                && let Some(from) = self.bout_from.take()
            {
                self.stillborn += usize::from((x - from[0]).hypot(y - from[1]) < 0.05);
            }
        }
    }

    /// A pen 1.4 m across, ten minutes. As shipped, the turn away from a wall is a second or two
    /// with the head leading it, a third of the walks end before a step, and every walk ends at
    /// its first wall: the duck walks a tenth of the time. Asked to turn until the way is clear,
    /// it walks off down clear floor nearly every time and carries on until it has covered what
    /// it set out to: several times the ground, and never with its beak at the wall.
    #[test]
    fn in_a_small_room_turning_until_clear_gets_the_duck_walking() {
        let run = |clear_turns: bool| {
            let mut pen = Pen::new(
                0xd0c,
                0.7,
                Options {
                    clear_turns,
                    ..Options::default()
                },
            );
            for _ in 0..(10 * 60 * 50) {
                pen.tick();
            }
            eprintln!(
                "clear turns {clear_turns}: {} bouts, {} without a step, walked {:.1} m, walking {:.0} % of the time, {} ticks walking into a wall",
                pen.bouts,
                pen.stillborn,
                pen.walked,
                100.0 * pen.walking_ticks as f64 / pen.ticks as f64,
                pen.into_wall
            );
            assert_eq!(pen.into_wall, 0, "walked on with its beak at the wall");
            pen
        };
        let shipped = run(false);
        let asked = run(true);
        assert!(shipped.bouts > 20 && asked.bouts > 20);
        let share = |p: &Pen| p.stillborn as f64 / p.bouts as f64;
        assert!(
            share(&asked) < 0.5 * share(&shipped),
            "bouts without a step: {:.0} % against {:.0} %",
            100.0 * share(&asked),
            100.0 * share(&shipped)
        );
        assert!(
            asked.walked > 2.0 * shipped.walked,
            "walked {:.1} m against {:.1} m",
            asked.walked,
            shipped.walked
        );
    }

    /// A duck in rooms drawn as a grid: a corridor 0.7 m wide and 4.4 m long with three rooms off
    /// it through 0.6 m doorways — the kind of place Dukki's first runs on its own were in. The
    /// map starts empty and grows as `mapd`'s does: by what the sensor's 45° wedge sees, out to
    /// 2.5 m, wherever the head points while the duck stands still, and by the floor walked on.
    /// So a survey maps a wide fan, a glance a narrow one, and a walk nothing but its own track.
    /// The obstacle summary is three rays over the drawing, seen only while the head looks
    /// roughly ahead, as in [`Pen`].
    struct Rooms {
        bench: Bench,
        /// The rooms as they are.
        grid: std::sync::Arc<Grid>,
        /// What the map has of them so far, as the bytes of a grid, and whether it has grown
        /// since the brain was last handed it.
        known: Vec<u8>,
        grown: bool,
        head_yaw: f64,
        seen: Option<(f64, f64)>,
        t: f64,
        walked: f64,
        stops: usize,
        /// Which of the four spaces the duck has stood in: corridor, lower right, upper right,
        /// left.
        been: [bool; 4],
        into_wall: usize,
        /// Walks that arrived where they were going.
        reached: usize,
        /// Seconds of a walk spent going forward, and turning on the spot.
        walking_s: f64,
        pivoting_s: f64,
        /// Stops for nothing, per second of walking: the floor ahead read as a low obstacle, a
        /// person's foot gone the next moment. Zero is a sensor that only ever sees the walls.
        phantoms_per_s: f64,
        phantom_until: f64,
        dice: Rng,
        /// Who stands in the rooms, legs 0.12 m in radius: seen by the sensor and drawn into
        /// the map like any other thing in the way.
        people: Vec<[f64; 2]>,
        /// Whom the brain is offered to greet, this tick.
        friend: Option<Friend>,
    }

    impl Rooms {
        const RES: f64 = 0.1;

        fn drawing() -> Grid {
            let (w, h) = (40usize, 48usize);
            let mut cells = vec![b'#'; w * h];
            let mut carve = |i0: usize, i1: usize, j0: usize, j1: usize| {
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        cells[j * w + i] = b'.';
                    }
                }
            };
            carve(16, 22, 2, 45); // the corridor
            carve(24, 37, 2, 15); // lower right
            carve(23, 23, 6, 11); // its doorway
            carve(24, 37, 28, 43); // upper right
            carve(23, 23, 33, 38);
            carve(2, 14, 14, 30); // left
            carve(15, 15, 19, 24);
            let rows: Vec<String> = cells
                .chunks(w)
                .map(|r| String::from_utf8(r.to_vec()).unwrap())
                .collect();
            let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
            map::tests::grid(&rows, Self::RES)
        }

        /// `speeds` are the brain's top walking and turning speeds: the tests' own, or a robot's.
        fn new(seed: u64, options: Options, speeds: (f64, f64)) -> Self {
            let mut bench = Bench::new(seed);
            bench.brain = Brain::new(speeds.0, speeds.1, seed);
            bench.brain.options = options;
            bench.pose = [1.95, 2.35, std::f64::consts::FRAC_PI_2];
            let grid = std::sync::Arc::new(Self::drawing());
            let (w, h) = grid.size();
            let mut rooms = Self {
                bench,
                grid,
                known: vec![b'?'; w * h],
                grown: false,
                head_yaw: 0.0,
                seen: None,
                t: 0.0,
                walked: 0.0,
                stops: 0,
                been: [false; 4],
                into_wall: 0,
                reached: 0,
                walking_s: 0.0,
                pivoting_s: 0.0,
                phantoms_per_s: 0.0,
                phantom_until: 0.0,
                dice: Rng::new(seed ^ 0x9e37_79b9),
                people: Vec::new(),
                friend: None,
            };
            rooms.look();
            rooms
        }

        /// What the sensor adds to the map this instant: every cell a ray of its wedge reaches
        /// within 2.5 m, and the wall that ends each ray.
        fn look(&mut self) {
            let [x, y, yaw] = self.bench.pose;
            let (w, _) = self.grid.size();
            for step in -7..=7 {
                let bearing = yaw + self.head_yaw + (3.0 * f64::from(step)).to_radians();
                let (s, c) = bearing.sin_cos();
                let mut r = 0.0;
                while r < 2.5 {
                    let p = [x + r * c, y + r * s];
                    let Some((i, j)) = self.grid.index_of(p) else {
                        break;
                    };
                    let wall = self.grid.cell(i, j) != map::Cell::Free || self.somebody(p);
                    let seen = if wall { b'#' } else { b'.' };
                    self.grown |= self.known[j * w + i] != seen;
                    self.known[j * w + i] = seen;
                    if wall {
                        break;
                    }
                    r += 0.03;
                }
            }
        }

        /// The share of the rooms' floor the map has seen.
        fn mapped(&self) -> f64 {
            let (w, h) = self.grid.size();
            let floor = (0..w * h)
                .filter(|k| self.grid.cell(k % w, k / w) == map::Cell::Free)
                .count();
            self.known.iter().filter(|&&c| c == b'.').count() as f64 / floor as f64
        }

        /// Somebody's legs are at `p`.
        fn somebody(&self, p: [f64; 2]) -> bool {
            self.people
                .iter()
                .any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) < 0.12)
        }

        /// To the first wall, or legs, along `heading` from a point `side` metres to the
        /// trunk's left.
        fn ray(&self, side: f64, heading: f64) -> f64 {
            let yaw = self.bench.pose[2];
            let x = self.bench.pose[0] - side * yaw.sin();
            let y = self.bench.pose[1] + side * yaw.cos();
            let (s, c) = heading.sin_cos();
            let mut r = 0.0;
            while r < 4.0 {
                let p = [x + r * c, y + r * s];
                if self.grid.at(p) != map::Cell::Free || self.somebody(p) {
                    return r;
                }
                r += 0.02;
            }
            r
        }

        fn tick(&mut self) {
            let yaw = self.bench.pose[2];
            if self.head_yaw.abs() < 0.5 {
                self.seen = Some((self.t, yaw));
            }
            let half_width = crate::obstacle::HALF_WIDTH_M;
            let corridor = self
                .ray(0.0, yaw)
                .min(self.ray(half_width, yaw))
                .min(self.ray(-half_width, yaw));
            if self.bench.brain.cmd[0] > 0.01
                && self.t >= self.phantom_until
                && self.dice.chance(self.phantoms_per_s * 0.02)
            {
                self.phantom_until = self.t + 0.6;
            }
            let phantom = self.t < self.phantom_until;
            let obstacle = self.seen.map(|(at, from)| Obstacle {
                ahead_m: if phantom {
                    0.08
                } else {
                    (corridor - crate::obstacle::BEAK_M).max(0.0)
                },
                away: if self.ray(0.0, yaw + 0.6) >= self.ray(0.0, yaw - 0.6) {
                    1.0
                } else {
                    -1.0
                },
                age_s: if wrap_angle(yaw - from).abs() > 0.45 {
                    f64::INFINITY
                } else {
                    self.t - at
                },
            });
            // The floor under the duck is floor, as `mapd` has it; and the brain gets the map
            // when it has grown, as `main.rs` hands it over.
            let (w, _) = self.grid.size();
            if let Some((i, j)) = self.grid.index_of([self.bench.pose[0], self.bench.pose[1]]) {
                self.grown |= self.known[j * w + i] != b'.';
                self.known[j * w + i] = b'.';
            }
            if std::mem::take(&mut self.grown) {
                let rows: Vec<String> = self
                    .known
                    .chunks(w)
                    .map(|r| String::from_utf8(r.to_vec()).unwrap())
                    .collect();
                let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
                self.bench
                    .brain
                    .set_grid(std::sync::Arc::new(map::tests::grid(&rows, Self::RES)));
            }
            let before = self.bench.pose;
            let was = self.bench.brain.state();
            let friend = self.friend;
            let out = self.bench.tick(|w| {
                w.obstacle = obstacle;
                w.map = MapFix::Known(map::IDENTITY);
                w.friend = friend;
            });
            self.reached += usize::from(
                was == State::Wander
                    && self.bench.brain.state() != State::Wander
                    && self.bench.brain.bout.reached,
            );
            if was == State::Wander {
                if out.cmd[0] > 0.01 {
                    self.walking_s += 0.02;
                } else if out.cmd[2].abs() > 0.01 {
                    self.pivoting_s += 0.02;
                }
            }
            self.head_yaw += 0.3 * (out.head[2] - self.head_yaw);
            self.t += 0.02;
            // Standing still, what the head is pointed at goes into the map.
            if out.cmd == [0.0; 3] {
                self.look();
            }
            let [x, y, _] = self.bench.pose;
            self.walked += (x - before[0]).hypot(y - before[1]);
            self.into_wall += usize::from(
                out.cmd[0] > 0.01
                    && self.ray(0.0, self.bench.pose[2]) < crate::obstacle::BEAK_M - 0.02,
            );
            self.stops += usize::from(
                was == State::Wander
                    && matches!(self.bench.brain.state(), State::TurnInPlace | State::Survey)
                    && !self.bench.brain.bout.reached,
            );
            let space = if (1.6..2.3).contains(&x) {
                0
            } else if x >= 2.4 && y < 1.6 {
                1
            } else if x >= 2.4 {
                2
            } else {
                3
            };
            self.been[space] = true;
        }
    }

    /// Ten minutes in the corridor and its rooms, the map growing from what each survey sees. On
    /// straight-line goals most walks end at a wall and the duck sees half the place; on routes
    /// over the map nearly every walk arrives, it walks into every room, and the map has most
    /// of the floor.
    #[test]
    fn routes_over_the_map_take_the_duck_into_every_room() {
        let run = |name: &str, seed: u64, options: Options| {
            let mut rooms = Rooms::new(seed, options, (MAX_SPEED, MAX_TURN));
            for _ in 0..(10 * 60 * 50) {
                rooms.tick();
            }
            eprintln!(
                "{name}: walked {:.1} m, {} walks arrived, {} ended by an obstacle, spaces {:?}, {:.0} % of the floor mapped",
                rooms.walked,
                rooms.reached,
                rooms.stops,
                rooms.been,
                100.0 * rooms.mapped()
            );
            assert_eq!(
                rooms.into_wall, 0,
                "{name}: walked on with its beak at the wall"
            );
            rooms
        };
        // As shipped the ten minutes vary a good deal with the seed: the mean of six is what the
        // routes are held against.
        let shipped: Vec<Rooms> = (1..=6)
            .map(|seed| run("as shipped", seed * 7919, Options::default()))
            .collect();
        let shipped_mapped = shipped.iter().map(Rooms::mapped).sum::<f64>() / 6.0;
        let shipped_stops = shipped.iter().map(|r| r.stops).sum::<usize>() / 6;
        let routed = run(
            "on routes",
            0xd0c,
            Options {
                survey_stops: true,
                clear_turns: true,
                plan: true,
                nap: false,
                react_m: 0.35,
                stop_m: 0.10,
                start_kick_s: 0.0,
                ..Options::default()
            },
        );
        assert_eq!(routed.been, [true; 4], "a room never visited");
        assert!(
            routed.mapped() > 0.85,
            "{:.0} % mapped",
            100.0 * routed.mapped()
        );
        assert!(
            routed.mapped() > shipped_mapped + 0.15,
            "{:.0} % as shipped",
            100.0 * shipped_mapped
        );
        assert!(routed.reached >= 15, "{} walks arrived", routed.reached);
        assert!(
            4 * routed.stops < shipped_stops,
            "{} walks ended by an obstacle, against {} as shipped",
            routed.stops,
            shipped_stops
        );
    }

    /// A sensor that now and then stops the duck for nothing — the floor read as a low obstacle,
    /// someone's foot — must not shut it in: each such stop is remembered as ground to keep off,
    /// and with enough of them remembered for long enough no way out of a small place is left
    /// (Dukki, 2026-12-07). With a stop for nothing every ten seconds of walking the duck still
    /// gets about and maps the place.
    #[test]
    fn stops_for_nothing_do_not_shut_the_duck_in() {
        let options = Options {
            survey_stops: true,
            clear_turns: true,
            plan: true,
            nap: false,
            react_m: 0.35,
            stop_m: 0.10,
            start_kick_s: 0.0,
            ..Options::default()
        };
        // One room's luck is not the measure: every seed gets about, and together they map it.
        let seeds = [0xd0c, 7, 13, 21, 34];
        let mut mapped = 0.0;
        for seed in seeds {
            let mut rooms = Rooms::new(seed, options, (MAX_SPEED, MAX_TURN));
            rooms.phantoms_per_s = 0.1;
            for _ in 0..(10 * 60 * 50) {
                rooms.tick();
            }
            eprintln!(
                "seed {seed}: walked {:.1} m, {} walks arrived, {} ended by an obstacle, spaces {:?}, {:.0} % mapped",
                rooms.walked,
                rooms.reached,
                rooms.stops,
                rooms.been,
                100.0 * rooms.mapped()
            );
            assert!(
                rooms.been.iter().filter(|b| **b).count() >= 3,
                "seed {seed}: stayed in {:?}",
                rooms.been
            );
            // A duck shut in maps a third of the place; one seed's luck moves this by tens of
            // points, so the bar for each is low and the bar for all of them is the measure.
            assert!(
                rooms.mapped() > 0.6,
                "seed {seed}: {:.0} % mapped",
                100.0 * rooms.mapped()
            );
            mapped += rooms.mapped() / seeds.len() as f64;
        }
        assert!(mapped > 0.85, "{:.0} % mapped", 100.0 * mapped);
    }

    /// An open room four metres square, in the map's frame, and a duck in the middle of it that
    /// knows where it is.
    fn in_an_open_room(seed: u64, options: Options) -> Bench {
        let rows: Vec<String> = (0..40)
            .map(|j| {
                (0..40)
                    .map(|i| {
                        if i == 0 || j == 0 || i == 39 || j == 39 {
                            '#'
                        } else {
                            '.'
                        }
                    })
                    .collect()
            })
            .collect();
        let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
        let mut bench = Bench::new(seed);
        bench.brain.options = options;
        bench.brain.next_quack_in = 1e9;
        bench.pose = [2.0, 2.0, 0.0];
        bench
            .brain
            .set_grid(std::sync::Arc::new(map::tests::grid(&rows, 0.1)));
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        bench
    }

    /// Ringed by the memory of stops, with a map that shows floor all round: a replan, asked
    /// with the obstacle still in front of the beak, finds no way; the next walk goes by the map.
    /// And a minute on, the stops no longer shut anything.
    #[test]
    fn shut_in_by_remembered_stops_the_next_walk_goes_by_the_map() {
        let mut bench = in_an_open_room(
            5,
            Options {
                plan: true,
                ..Options::default()
            },
        );
        let now = bench.brain.clock;
        for k in 0..12 {
            let a = std::f64::consts::TAU * f64::from(k) / 12.0;
            bench
                .brain
                .blocked
                .push(([2.0 + 0.3 * a.cos(), 2.0 + 0.3 * a.sin()], now));
        }
        assert!(
            bench.brain.plan_route(true).is_none(),
            "a way through a stop"
        );
        let route = bench.brain.plan_route(false).expect("the map's way out");
        assert!(route.length_m >= PLAN_MIN_M);

        bench.brain.clock += PLAN_SHUT_S + 1.0;
        assert!(
            bench.brain.plan_route(true).is_some(),
            "stops a minute old still shut the way"
        );
    }

    /// On a route, an obstacle at the beak with the next corner off to one side is turned from
    /// on the spot, not stopped for: no ground is shut, the walk is not over. Square on to the
    /// corner, it is an obstacle on the route.
    #[test]
    fn on_a_route_an_obstacle_off_the_way_is_turned_from() {
        let at_the_beak = |w: &mut World| {
            w.map = MapFix::Known(map::IDENTITY);
            w.obstacle = Some(Obstacle {
                ahead_m: 0.05,
                away: -1.0,
                age_s: 0.0,
            });
        };
        let mut bench = in_an_open_room(
            6,
            Options {
                plan: true,
                clear_turns: true,
                ..Options::default()
            },
        );
        bench.brain.enter(State::Wander);
        assert!(bench.brain.planned, "no route in an open room");
        // The next corner: a metre off, 0.6 rad to the left.
        let corner = |bench: &Bench, off: f64| {
            let [x, y, yaw] = bench.pose;
            [x + (yaw + off).cos(), y + (yaw + off).sin()]
        };
        bench.brain.route.clear();
        bench.brain.goal = Some(corner(&bench, 0.6));
        let shut = bench.brain.blocked.len();
        for _ in 0..5 {
            let out = bench.tick(at_the_beak);
            assert_eq!(bench.brain.state(), State::Wander);
            assert_eq!(out.cmd[0], 0.0, "walked at what is at its beak");
            assert!(out.cmd[2] > 0.5, "not turning to the corner: {:?}", out.cmd);
        }
        assert_eq!(
            bench.brain.blocked.len(),
            shut,
            "shut ground it never walked at"
        );

        bench.brain.route.clear();
        bench.brain.goal = Some(corner(&bench, 0.0));
        bench.tick(at_the_beak);
        assert_eq!(bench.brain.blocked.len(), shut + 1, "walked on into it");
    }

    /// A route planned round an obstacle late in a walk is a new walk to be patient with: it is
    /// not given up on at once because the walk it replaces had been going a while.
    #[test]
    fn a_route_planned_mid_walk_is_not_given_up_on_at_once() {
        let mut bench = in_an_open_room(
            6,
            Options {
                plan: true,
                clear_turns: true,
                ..Options::default()
            },
        );
        bench.brain.enter(State::Wander);
        assert!(bench.brain.planned, "no route in an open room");
        // Well into the walk, square on to the next corner, something the map did not hold.
        bench.brain.t_state = GOAL_PATIENCE_S + 5.0;
        bench.brain.bout.progress_at = bench.brain.t_state;
        let [x, y, yaw] = bench.pose;
        bench.brain.route.clear();
        bench.brain.goal = Some([x + yaw.cos(), y + yaw.sin()]);
        bench.tick(|w| {
            w.map = MapFix::Known(map::IDENTITY);
            w.obstacle = Some(Obstacle {
                ahead_m: 0.05,
                away: -1.0,
                age_s: 0.0,
            });
        });
        assert_eq!(bench.brain.replans, 1, "did not plan round it");
        for _ in 0..10 {
            bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
            assert_eq!(bench.brain.state(), State::Wander, "gave the new route up");
            assert!(bench.brain.planned);
        }
    }

    /// A walk in the open room at Dukki's speeds, from `pose` to `goal`: the forward command of
    /// its first tick, the ticks any forward command was zero, and how far from `goal` it ended.
    fn walk_to(options: Options, pose: [f64; 3], goal: [f64; 2]) -> (f64, usize, f64) {
        let mut bench = in_an_open_room(9, options);
        bench.brain.max_speed = 0.5;
        bench.brain.max_turn = 1.0;
        bench.pose = pose;
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        bench.brain.enter(State::Wander);
        bench.brain.route.clear();
        bench.brain.goal = Some(goal);
        bench.brain.bout = Bout::starting(pose, goal);
        let (mut first, mut standing) = (None, 0);
        for _ in 0..(20 * 50) {
            let out = bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
            if bench.brain.state() != State::Wander {
                break;
            }
            first.get_or_insert(out.cmd[0]);
            standing += usize::from(out.cmd[0] <= 0.0);
        }
        let left = (goal[0] - bench.pose[0]).hypot(goal[1] - bench.pose[1]);
        (first.unwrap_or(0.0), standing, left)
    }

    /// Asked to walk its turns, a duck in the middle of open floor turns to a goal behind it
    /// walking, and arrives; by a wall, or with the goal a step away, it turns on the spot as
    /// it always has. Not asked, every such turn is on the spot.
    #[test]
    fn in_open_floor_a_turn_is_walked() {
        let walked = Options {
            plan: true,
            clear_turns: true,
            start_kick_s: 0.0,
            walk_turns: true,
            ..Options::default()
        };
        let shipped = Options {
            walk_turns: false,
            ..walked
        };
        // The middle of the room, the goal a metre and a half off, behind and to the left.
        let (first, standing, left) = walk_to(walked, [2.0, 2.0, 0.0], [0.9, 3.0]);
        assert!(first >= MIN_WALK_VX, "the turn began on the spot");
        assert_eq!(standing, 0, "stood during a walked turn");
        assert!(
            left < GOAL_REACHED_M + 0.05,
            "ended {left:.2} m from the goal"
        );
        let (first, standing, left) = walk_to(shipped, [2.0, 2.0, 0.0], [0.9, 3.0]);
        assert!(first <= 0.0 && standing > 20, "the shipped turn walked");
        assert!(
            left < GOAL_REACHED_M + 0.05,
            "ended {left:.2} m from the goal"
        );
        // Square on to a wall 0.35 m ahead, the goal along it to the left: the circle would
        // cross ground too near the wall.
        let (first, standing, left) = walk_to(walked, [3.45, 2.0, 0.0], [3.45, 3.2]);
        assert!(first <= 0.0 && standing > 20, "walked a turn by a wall");
        assert!(
            left < GOAL_REACHED_M + 0.05,
            "ended {left:.2} m from the goal"
        );
        // A goal 0.3 m off to the side is inside any circle the gait can walk.
        let (first, _, left) = walk_to(walked, [2.0, 2.0, 0.0], [2.0, 2.3]);
        assert!(first <= 0.0, "walked round a goal a step away");
        assert!(
            left < GOAL_REACHED_M + 0.05,
            "ended {left:.2} m from the goal"
        );
    }

    /// Warned that the floor ends ahead and to the left, a duck walking at full pace on clear
    /// ground slows to a walk it can stop from and bears right; and it does not walk a turn.
    #[test]
    fn a_warning_of_a_drop_slows_the_walk_and_bears_away() {
        let options = Options {
            pace: 1.0,
            walk_turns: true,
            start_kick_s: 0.0,
            ..Options::default()
        };
        let walk = |caution: Option<f64>, goal: [f64; 2]| {
            let mut bench = in_an_open_room(11, options);
            bench.brain.max_speed = 0.5;
            bench.brain.max_turn = 1.0;
            bench.brain.enter(State::Wander);
            bench.brain.route.clear();
            bench.brain.goal = Some(goal);
            bench.brain.bout = Bout::starting(bench.pose, goal);
            bench
                .tick(|w| {
                    w.map = MapFix::Known(map::IDENTITY);
                    w.drop_caution = caution;
                })
                .cmd
        };
        // The goal a metre and a half straight ahead.
        let free = walk(None, [3.5, 2.0]);
        let warned = walk(Some(-1.0), [3.5, 2.0]);
        assert!(free[0] > 0.45, "not at pace on clear ground: {free:?}");
        assert!((warned[0] - DROP_CAUTION_VX).abs() < 1e-9, "{warned:?}");
        assert!((warned[2] + DROP_STEER).abs() < 1e-9, "{warned:?} {free:?}");
        // A goal off to the left, the side the floor ends on: the route's turn does not undo
        // the bearing away.
        let into = walk(Some(-1.0), [3.4, 2.5]);
        assert!(walk(None, [3.4, 2.5])[2] > 0.1);
        assert!((into[2] + DROP_STEER).abs() < 1e-9, "{into:?}");
        // Square across the way there is no side to bear to: slower, on the route's line.
        let square = walk(Some(0.0), [3.5, 2.0]);
        assert!((square[0] - DROP_CAUTION_VX).abs() < 1e-9, "{square:?}");
        assert!((square[2] - free[2]).abs() < 1e-9, "{square:?} {free:?}");
        // The goal behind and to the left, in open floor: walked as a turn, but not when warned.
        assert!(walk(None, [0.9, 3.0])[0] >= MIN_WALK_VX);
        assert!(walk(Some(0.0), [0.9, 3.0])[0] <= 0.0);
    }

    /// A walk that begins with a turn on the spot: once the duck walks, and between its side
    /// glances, the head is on the way ahead, not still on the turn. And warned that the floor
    /// may end ahead it does not glance at all.
    #[test]
    fn walking_the_head_is_on_the_way_ahead() {
        let options = Options {
            plan: true,
            clear_turns: true,
            start_kick_s: 0.0,
            ..Options::default()
        };
        let walk = |caution: Option<f64>| {
            let mut bench = in_an_open_room(9, options);
            bench.brain.max_speed = 0.5;
            bench.brain.max_turn = 1.0;
            let goal = [2.0, 3.6];
            bench.brain.enter(State::Wander);
            bench.brain.route.clear();
            bench.brain.goal = Some(goal);
            bench.brain.bout = Bout::starting(bench.pose, goal);
            let (mut led, mut ahead, mut glanced) = (0, 0, 0);
            for _ in 0..(20 * 50) {
                let out = bench.tick(|w| {
                    w.map = MapFix::Known(map::IDENTITY);
                    w.drop_caution = caution;
                });
                if bench.brain.state() != State::Wander {
                    break;
                }
                glanced += usize::from(bench.brain.glancing);
                if bench.brain.glancing {
                    continue;
                }
                if out.cmd[0] <= 0.0 && out.cmd[2] > 0.5 && caution.is_none() {
                    assert!(bench.brain.head[2] > 0.3, "{:?}", bench.brain.head);
                    led += 1;
                }
                if out.cmd[0] > 0.1 && out.cmd[2].abs() < WALK_TURN_SLACK {
                    assert!(bench.brain.head[2].abs() < 1e-9, "{:?}", bench.brain.head);
                    ahead += 1;
                }
                if caution.is_some() {
                    assert!(bench.brain.head[2].abs() < 1e-9, "{:?}", bench.brain.head);
                }
            }
            (led, ahead, glanced)
        };
        let (led, ahead, glanced) = walk(None);
        assert!(
            led > 10 && ahead > 20 && glanced > 0,
            "{led} {ahead} {glanced}"
        );
        let (_, ahead, glanced) = walk(Some(0.0));
        assert!(ahead > 20 && glanced == 0, "{ahead} {glanced}");
    }

    /// A side glance is for a walk straight on over ground the sensor has seen. Due one, a duck
    /// walking at its goal takes it; a duck turning towards a goal off to one side does not, and
    /// nor does one with something inside the reaction distance.
    #[test]
    fn no_side_glance_while_the_walk_turns_or_something_is_near() {
        let options = Options {
            pace: 1.0,
            start_kick_s: 0.0,
            ..Options::default()
        };
        let glances = |goal: [f64; 2], ahead_m: f64| {
            let mut bench = in_an_open_room(11, options);
            bench.brain.max_speed = 0.5;
            bench.brain.max_turn = 1.0;
            bench.brain.enter(State::Wander);
            bench.brain.route.clear();
            bench.brain.goal = Some(goal);
            bench.brain.bout = Bout::starting(bench.pose, goal);
            bench.brain.glancing = false;
            bench.brain.glance_in = 0.0;
            bench.tick(|w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.obstacle = Some(Obstacle {
                    ahead_m,
                    away: 1.0,
                    age_s: 0.0,
                });
            });
            bench.brain.glancing
        };
        assert!(glances([3.5, 2.0], f64::INFINITY));
        assert!(!glances([3.4, 2.6], f64::INFINITY), "glanced in a turn");
        assert!(!glances([3.5, 2.0], 0.25), "glanced with something near");
    }

    /// Where the floor ended is kept off for good: a wall that stopped the duck is forgotten in
    /// minutes, a drop is not, and it stays shut when the other stops are forgiven.
    #[test]
    fn where_the_floor_ends_is_never_forgotten() {
        let options = Options {
            plan: true,
            clear_turns: true,
            ..Options::default()
        };
        let stop = |drop: bool| {
            let mut bench = in_an_open_room(8, options);
            bench.brain.enter(State::Wander);
            let [x, y, yaw] = bench.pose;
            bench.brain.route.clear();
            bench.brain.goal = Some([x + yaw.cos(), y + yaw.sin()]);
            bench.tick(|w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.drop_ahead = drop;
                w.obstacle = Some(Obstacle {
                    ahead_m: 0.0,
                    away: 1.0,
                    age_s: 0.0,
                });
            });
            bench.brain.clock += BLOCKED_S + 100.0;
            bench.brain.enter(State::Chill);
            let _ = bench.brain.plan_route(false);
            bench.brain.blocked.clone()
        };
        assert!(stop(false).is_empty(), "a wall was remembered for good");
        let kept = stop(true);
        assert_eq!(kept.len(), 1, "{kept:?}");
        let (p, _) = kept[0];
        assert!(
            (p[0] - 2.28).abs() < 0.05 && (p[1] - 2.0).abs() < 0.05,
            "{p:?}"
        );

        // Stopped again by the same edge while turning away from it, nothing more is marked;
        // walked into, an edge is marked wherever the last mark is.
        let again = |walking: bool| {
            let mut bench = in_an_open_room(8, options);
            bench.brain.enter(State::Wander);
            let [x, y, _] = bench.pose;
            bench.brain.blocked.push(([x + 0.28, y], f64::INFINITY));
            bench.pose[2] = 1.3;
            bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
            bench.brain.enter(State::Wander);
            bench.brain.route.clear();
            bench.brain.goal = Some([x + 1.3f64.cos(), y + 1.3f64.sin()]);
            bench.brain.cmd = [if walking { 0.2 } else { 0.0 }, 0.0, 0.0];
            bench.tick(|w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.drop_ahead = true;
                w.obstacle = Some(Obstacle {
                    ahead_m: 0.0,
                    away: 1.0,
                    age_s: 0.0,
                });
            });
            let for_good = |(_, t): &&([f64; 2], f64)| t.is_infinite();
            bench.brain.blocked.iter().filter(for_good).count()
        };
        assert_eq!(
            again(false),
            1,
            "marked the floor beside the edge it stood at"
        );
        assert_eq!(again(true), 2, "walked into an edge and did not mark it");
    }

    /// A place marked as where the floor ends is not left to the sensor to find again. Walking
    /// at pace on ground the sensor reads as clear, with a mark ahead and to the left, the duck
    /// slows and bears right; with one just ahead it stops and turns from it, and marks nothing
    /// more; and a mark behind it is nothing to it.
    #[test]
    fn a_marked_drop_slows_and_stops_a_walk_the_sensor_reads_as_clear() {
        let options = Options {
            pace: 1.0,
            start_kick_s: 0.0,
            ..Options::default()
        };
        let walk = |mark: Option<[f64; 2]>| {
            let mut bench = in_an_open_room(11, options);
            bench.brain.max_speed = 0.5;
            bench.brain.max_turn = 1.0;
            let [x, y, _] = bench.pose;
            if let Some(m) = mark {
                bench
                    .brain
                    .blocked
                    .push(([x + m[0], y + m[1]], f64::INFINITY));
            }
            bench.brain.enter(State::Wander);
            bench.brain.route.clear();
            bench.brain.goal = Some([3.5, 2.0]);
            bench.brain.bout = Bout::starting(bench.pose, [3.5, 2.0]);
            let out = bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
            (out.cmd, bench.brain.state, bench.brain.blocked.len())
        };
        let (free, ..) = walk(None);
        assert!(free[0] > 0.45, "not at pace on clear ground: {free:?}");
        // 0.52 m past the beak and 0.2 m to the left of the way.
        let (warned, state, _) = walk(Some([0.7, 0.2]));
        assert_eq!(state, State::Wander);
        assert!((warned[0] - DROP_CAUTION_VX).abs() < 1e-9, "{warned:?}");
        assert!((warned[2] + DROP_STEER).abs() < 1e-9, "{warned:?}");
        // 0.22 m past the beak, a little to the left.
        let (stopped, state, marks) = walk(Some([0.4, 0.1]));
        assert_eq!(state, State::TurnInPlace);
        assert!(stopped[0] <= 0.0 && stopped[2] < 0.0, "{stopped:?}");
        assert_eq!(marks, 1, "the mark was marked again");
        let (behind, ..) = walk(Some([-0.3, 0.0]));
        assert_eq!(behind, free);
        // Too far to the side of the way to warn of.
        let (beside, ..) = walk(Some([0.7, 0.5]));
        assert_eq!(beside, free);
    }

    /// A pace asked for is a floor under the speed of a walk: a tired duck that would amble at
    /// half its speed walks at the pace, and a fresh one is not slowed.
    #[test]
    fn a_pace_keeps_a_tired_duck_walking_briskly() {
        let speeds = |pace: f64, energy: f64| {
            let mut bench = in_an_open_room(
                3,
                Options {
                    pace,
                    ..Options::default()
                },
            );
            let (mut low, mut high) = (f64::MAX, 0.0f64);
            for _ in 0..200 {
                bench.brain.energy = energy;
                bench.brain.enter(State::Wander);
                bench.brain.retarget_in = 0.0;
                bench.pose = [2.0, 2.0, 0.0];
                bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
                low = low.min(bench.brain.wander_vx);
                high = high.max(bench.brain.wander_vx);
            }
            (low, high)
        };
        let (low, high) = speeds(0.0, 0.05);
        assert!(
            low < 0.45 * MAX_SPEED && high < 0.7 * MAX_SPEED,
            "{low} {high}"
        );
        let (low, high) = speeds(0.8, 0.05);
        assert!(
            low >= 0.8 * MAX_SPEED - 1e-9 && high <= MAX_SPEED,
            "{low} {high}"
        );
        let (low, high) = speeds(0.8, 1.0);
        assert!(
            low >= 0.8 * MAX_SPEED - 1e-9 && high > 0.95 * MAX_SPEED,
            "{low} {high}"
        );
    }

    /// Asked to survey its stops, a duck an obstacle has stopped somewhere new looks round before
    /// it turns away — but not again a few seconds later.
    #[test]
    fn a_walk_an_obstacle_ended_is_followed_by_a_survey() {
        let at_the_beak = |w: &mut World| {
            w.map = MapFix::Known(map::IDENTITY);
            w.obstacle = Some(Obstacle {
                ahead_m: 0.05,
                away: -1.0,
                age_s: 0.0,
            });
        };
        let walk_into_it = |bench: &mut Bench| {
            bench.brain.enter(State::Wander);
            let [x, y, yaw] = bench.pose;
            bench.brain.goal = Some([x + yaw.cos(), y + yaw.sin()]);
            bench.brain.wander_vx = MAX_SPEED;
            bench.brain.retarget_in = 1e9;
            bench.tick(at_the_beak);
        };
        let mut bench = in_an_open_room(
            8,
            Options {
                survey_stops: true,
                clear_turns: true,
                ..Options::default()
            },
        );
        walk_into_it(&mut bench);
        assert_eq!(bench.brain.state(), State::Survey);
        // Somewhere else, moments later: no second look yet.
        bench.pose[0] += 0.5;
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        walk_into_it(&mut bench);
        assert_eq!(bench.brain.state(), State::TurnInPlace);
        // And a quarter of a minute on, again.
        bench.brain.clock += SURVEY_GAP_S;
        bench.pose[0] += 0.5;
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        walk_into_it(&mut bench);
        assert_eq!(bench.brain.state(), State::Survey);
    }

    /// Not a test: the rooms over several seeds, for tuning. `cargo test -p autod --release --
    /// --ignored rooms_survey --nocapture`.
    #[test]
    #[ignore = "a survey for tuning, not a check"]
    fn rooms_survey() {
        let dukki = Options {
            body_pose: false,
            ball: false,
            laser: false,
            survey_stops: true,
            lost_turn_rad: 1.2,
            clear_turns: true,
            plan: false,
            nap: false,
            react_m: 0.35,
            stop_m: 0.10,
            start_kick_s: 0.0,
            keen: 0.0,
            pace: 0.0,
            walk_turns: false,
            speak: false,
            talk: 1.0,
            muse_s: 0.0,
            greet: false,
            greet_m: 0.5,
        };
        // Dukki's pad speeds, which its brain walks at: faster and slower-turning than the tests'.
        let speeds = (0.5, 1.0);
        for (name, options) in [
            ("as shipped", Options::default()),
            ("dukki, bouncing", dukki),
            (
                "dukki, on routes",
                Options {
                    plan: true,
                    ..dukki
                },
            ),
            (
                "dukki, on routes, a stop for nothing every 10 s of walking",
                Options {
                    plan: true,
                    ..dukki
                },
            ),
            (
                "dukki, bouncing, a stop for nothing every 10 s of walking",
                dukki,
            ),
            (
                "dukki, on routes, keen 0.6",
                Options {
                    plan: true,
                    keen: 0.6,
                    ..dukki
                },
            ),
            (
                "dukki, on routes, keen 0.6, a stop for nothing every 10 s of walking",
                Options {
                    plan: true,
                    keen: 0.6,
                    ..dukki
                },
            ),
            (
                "dukki, on routes, keen 0.6, pace 0.9",
                Options {
                    plan: true,
                    keen: 0.6,
                    pace: 0.9,
                    ..dukki
                },
            ),
            (
                "dukki, on routes, keen 0.6, pace 0.9, turns walked",
                Options {
                    plan: true,
                    keen: 0.6,
                    pace: 0.9,
                    walk_turns: true,
                    ..dukki
                },
            ),
            (
                "dukki, on routes, keen 0.6, pace 0.9, turns walked, a stop for nothing every 10 s of walking",
                Options {
                    plan: true,
                    keen: 0.6,
                    pace: 0.9,
                    walk_turns: true,
                    ..dukki
                },
            ),
        ] {
            let (mut walked, mut stops, mut mapped, mut spaces, mut reached) = (0.0, 0, 0.0, 0, 0);
            let (mut walking_s, mut pivoting_s, mut into_wall) = (0.0, 0.0, 0);
            let mut at5 = 0.0;
            let seeds: u64 = std::env::var("SEEDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);
            for seed in 1..=seeds {
                let mut rooms = Rooms::new(seed * 7919, options, speeds);
                if name.contains("for nothing") {
                    rooms.phantoms_per_s = 0.1;
                }
                for tick in 0..(10 * 60 * 50) {
                    rooms.tick();
                    if tick == 5 * 60 * 50 {
                        at5 += rooms.mapped();
                    }
                }
                reached += rooms.reached;
                walking_s += rooms.walking_s;
                pivoting_s += rooms.pivoting_s;
                into_wall += rooms.into_wall;
                walked += rooms.walked;
                stops += rooms.stops;
                mapped += rooms.mapped();
                spaces += rooms.been.iter().filter(|b| **b).count();
            }
            let n = seeds as f64;
            eprintln!(
                "{name}: walked {:.1} m ({:.0} s forward, {:.0} s turning on the spot, {} ticks at a wall), {:.1} walks arrived, {:.1} ended by an obstacle, mapped {:.0} % at 5 min and {:.0} % at 10, {:.1} of 4 spaces",
                walked / n,
                walking_s / n,
                pivoting_s / n,
                into_wall,
                reached as f64 / n,
                stops as f64 / n,
                100.0 * at5 / n,
                100.0 * mapped / n,
                spaces as f64 / n
            );
        }
    }

    /// Walled in on every side, the turn gives up after once round rather than spinning for good.
    #[test]
    fn nowhere_clear_ends_the_turn_after_once_round() {
        let mut bench = Bench::new(4);
        bench.brain.options.clear_turns = true;
        bench.brain.next_quack_in = 1e9;
        bench.brain.enter(State::Wander);
        let wall = Some(Obstacle {
            ahead_m: 0.05,
            away: 1.0,
            age_s: 0.0,
        });
        bench.tick(|w| w.obstacle = wall);
        assert_eq!(bench.brain.state(), State::TurnInPlace);
        let mut turned = 0.0;
        let mut ticks = 0;
        while bench.brain.state() == State::TurnInPlace {
            let before = bench.pose[2];
            let out = bench.tick(|w| w.obstacle = wall);
            assert_eq!(out.cmd[0], 0.0, "no advancing at a wall");
            assert!(
                out.head[2].abs() < 0.05,
                "the head looks where the body points"
            );
            turned += wrap_angle(bench.pose[2] - before).abs();
            ticks += 1;
            assert!(ticks < 50 * 30, "still turning after 30 s");
        }
        assert!(
            turned > std::f64::consts::TAU - 0.1 && turned < std::f64::consts::TAU + 0.3,
            "turned {turned:.2} rad"
        );
    }

    /// Sitting down by a wall moves the trunk back over its heels. That is not walking backwards:
    /// the nap goes on as one nap, with no brace and no second sit asked for.
    #[test]
    fn sitting_down_by_a_wall_is_not_backing_into_it() {
        let (mut brain, mut w) = by_the_wall(0.35);
        brain.next_quack_in = 1e9;
        brain.enter(State::Nap);
        let mut sits = 0;
        for i in 0..400 {
            // The sit: asked for at the first tick, the robot seated from then on, and the trunk
            // sliding 6 cm back over the first second of it.
            w.sitting = i > 0;
            w.pose[0] = 0.35 - 0.06 * (f64::from(i) * 0.02).min(1.0);
            let out = brain.step(0.02, &w);
            sits += usize::from(out.sit_toggle);
            assert_eq!(brain.state(), State::Nap, "tick {i}");
            assert_eq!(out.cmd, [0.0; 3], "a seated duck asks for no walking");
        }
        assert_eq!(sits, 1, "one nap, one sit");
    }

    /// Without a map nothing knows what is behind, so backing up is only logged.
    #[test]
    fn without_a_map_backing_up_is_only_logged() {
        let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 14);
        let mut w = world([1.0, 2.0, 0.0]);
        brain.enter(State::Chill);
        for i in 0..200 {
            w.pose[0] = 1.0 - 0.1 * 0.02 * f64::from(i);
            brain.step(0.02, &w);
            assert_ne!(brain.state(), State::Brace);
        }
        assert!(brain.backing_logged);
    }

    /// A keen duck goes from a walk, and from the survey after one, to the next walk as often
    /// as it was told to, where the brain as shipped does so four times in ten; a tired one
    /// picks like any other. And a duck on routes does not follow a walk with a turn on the spot.
    #[test]
    fn a_keen_duck_walks_on_and_a_route_needs_no_turn_first() {
        let share = |options: Options, from: State, energy: f64, of: State| {
            let mut brain = Brain::new(MAX_SPEED, MAX_TURN, 11);
            brain.options = options;
            let n = 4000;
            (0..n)
                .filter(|_| {
                    brain.state = from;
                    brain.energy = energy;
                    brain.pick_next_state(false, false, false, false) == of
                })
                .count() as f64
                / f64::from(n)
        };
        let keen = Options {
            keen: 0.6,
            ..Options::default()
        };
        for from in [State::Wander, State::Survey] {
            let shipped = share(Options::default(), from, 0.8, State::Wander);
            let asked = share(keen, from, 0.8, State::Wander);
            assert!(shipped < 0.5, "{from:?}: {shipped}");
            assert!(asked > 0.7, "{from:?}: {asked}");
            let tired = share(keen, from, 0.1, State::Wander);
            let tired_shipped = share(Options::default(), from, 0.1, State::Wander);
            assert!(
                (tired - tired_shipped).abs() < 0.05,
                "{tired} {tired_shipped}"
            );
        }
        // Standing about is not walking on: a keen duck that was looking round picks as before.
        let idle = share(keen, State::LookAround, 0.8, State::Wander);
        let idle_shipped = share(Options::default(), State::LookAround, 0.8, State::Wander);
        assert!((idle - idle_shipped).abs() < 0.05, "{idle} {idle_shipped}");

        let routes = Options {
            plan: true,
            ..Options::default()
        };
        assert!(share(Options::default(), State::Wander, 0.8, State::TurnInPlace) > 0.15);
        assert_eq!(share(routes, State::Wander, 0.8, State::TurnInPlace), 0.0);
    }

    /// With a wall close behind: no body pose that leans, and a turn creeps forward rather than
    /// pivoting where the policy would drift back into it.
    #[test]
    fn by_a_wall_no_leaning_and_turns_creep_forward() {
        let (mut brain, w) = by_the_wall(0.35);
        brain.energy = 0.9;
        for _ in 0..5000 {
            let next = brain.pick_next_state(true, true, true, false);
            assert!(!matches!(next, State::Stretch | State::Dance), "{next:?}");
        }
        brain.enter(State::TurnInPlace);
        let out = brain.step(0.02, &w);
        assert!(
            out.cmd[0] > 0.0 && out.cmd[2] != 0.0,
            "creeping turn: {:?}",
            out.cmd
        );

        // Far from it, a turn is a pivot again.
        let (mut brain, w) = by_the_wall(2.5);
        brain.enter(State::TurnInPlace);
        assert_eq!(brain.step(0.02, &w).cmd[0], 0.0);
    }

    /// The map checking the duck after it sat by itself is one survey, not the stay-put of a duck
    /// that was carried off.
    #[test]
    fn a_check_after_a_sit_is_one_survey() {
        let mut bench = Bench::new(15);
        bench.brain.energy = 1.0;
        bench.tick(|w| w.map = MapFix::Known(map::IDENTITY));
        bench.brain.enter(State::Chill);
        let mut surveys = 0;
        let mut walked = false;
        let mut last = bench.brain.state();
        for _ in 0..50 * 60 {
            bench.tick(|w| w.map = MapFix::Unsure);
            let state = bench.brain.state();
            surveys += usize::from(state == State::Survey && last != State::Survey);
            walked |= state == State::Wander;
            last = state;
        }
        assert!(!bench.brain.lost_mode());
        assert!(surveys >= 1, "surveyed to settle it");
        assert!(walked, "and got on with its life");
    }

    /// A duck that greets, as Dukki is set up to walk: routes over the map, speaking.
    fn greeter() -> Options {
        Options {
            greet: true,
            speak: true,
            plan: true,
            clear_turns: true,
            survey_stops: true,
            ..Options::default()
        }
    }

    fn person(at: [f64; 2]) -> Option<Friend> {
        Some(Friend {
            at,
            age_s: 0.0,
            tall: true,
        })
    }

    /// Somebody the camera finds is walked up to and greeted: a word on setting off, a walk
    /// that ends about the stand-off short of them, and there a word of greeting, standing
    /// still, facing them and looking up. Then they are left alone for a while.
    #[test]
    fn somebody_seen_is_walked_up_to_and_greeted() {
        let at = [3.4, 2.9];
        let mut bench = in_an_open_room(21, greeter());
        let seen = move |w: &mut World| {
            w.map = MapFix::Known(map::IDENTITY);
            w.friend = person(at);
        };
        let first = bench.tick(seen);
        assert_eq!(bench.brain.state(), State::Approach);
        assert_eq!(first.remark, Some(Remark::Approach));
        let mut ticks = 0;
        let mut said = Vec::new();
        while bench.brain.state() == State::Approach {
            let out = bench.tick(seen);
            said.extend(out.remark);
            assert!(out.head[2].abs() <= 0.5, "no side glances on the way over");
            ticks += 1;
            assert!(ticks < 50 * 30, "never arrived");
        }
        assert_eq!(bench.brain.state(), State::Greet);
        assert_eq!(said, [Remark::Greet], "one word, on arriving");
        let away = (at[0] - bench.pose[0]).hypot(at[1] - bench.pose[1]);
        eprintln!(
            "walked up in {:.1} s, stopped {away:.2} m from them",
            f64::from(ticks) * 0.02
        );
        assert!(
            (0.35..=0.7).contains(&away),
            "stopped {away:.2} m from them"
        );
        let mut up = false;
        while bench.brain.state() == State::Greet {
            let out = bench.tick(seen);
            assert_eq!(out.cmd[0], 0.0, "a greeting stands where it is");
            up |= out.head[1] > 0.3;
        }
        let facing =
            wrap_angle((at[1] - bench.pose[1]).atan2(at[0] - bench.pose[0]) - bench.pose[2]);
        assert!(
            facing.abs() < 0.9,
            "facing them, give or take the head: {facing:.2}"
        );
        assert!(up, "looked up at them");
        // Still there, still seen: not greeted again at once.
        for _ in 0..(50.0 * (VISIT_GAP_S - 2.0)) as usize {
            let out = bench.tick(seen);
            assert!(
                !matches!(bench.brain.state(), State::Approach | State::Greet),
                "greeted them again straight away"
            );
            assert!(!matches!(
                out.remark,
                Some(Remark::Approach | Remark::Greet | Remark::Missed)
            ));
        }
    }

    /// Something the sensor has ahead, near where they are and towards them, is them: the duck
    /// greets from there, and does not mark the place as shut or turn away from it.
    #[test]
    fn what_is_in_the_way_where_they_are_is_them() {
        let at = [3.6, 2.0];
        let mut bench = in_an_open_room(22, greeter());
        let mut ticks = 0;
        loop {
            let pose = bench.pose;
            bench.tick(move |w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.friend = person(at);
                // They stand 0.3 m nearer than the camera put them, as the sensor sees it
                // from the beak.
                let ahead = (at[0] - pose[0]) - 0.3 - crate::obstacle::BEAK_M;
                w.obstacle = Some(Obstacle {
                    ahead_m: ahead,
                    away: 1.0,
                    age_s: 0.0,
                });
            });
            if bench.brain.state() != State::Approach {
                break;
            }
            ticks += 1;
            assert!(ticks < 50 * 30, "never arrived");
        }
        assert_eq!(bench.brain.state(), State::Greet);
        assert!(bench.brain.blocked.is_empty(), "a friend is not a wall");
        let away = at[0] - bench.pose[0];
        eprintln!("something in the way: greeting from {away:.2} m");
        assert!(
            (0.8..=VISIT_NEAR_M).contains(&away),
            "stopped {away:.2} m off"
        );
    }

    /// Somebody not seen again on the way over, and gone by the time the duck gets there: it
    /// says so, and looks to both sides for them.
    #[test]
    fn nobody_there_on_arriving_is_looked_for() {
        let at = [0.6, 2.0];
        let mut bench = in_an_open_room(23, greeter());
        bench.pose = [3.4, 2.0, 0.0];
        bench.tick(move |w| {
            w.map = MapFix::Known(map::IDENTITY);
            w.friend = person(at);
        });
        assert_eq!(bench.brain.state(), State::Approach);
        let fix = |w: &mut World| w.map = MapFix::Known(map::IDENTITY);
        let mut said = Vec::new();
        let mut ticks = 0;
        while bench.brain.state() == State::Approach {
            said.extend(bench.tick(fix).remark);
            ticks += 1;
            assert!(ticks < 50 * 30, "never arrived");
        }
        assert!(
            f64::from(ticks) * 0.02 > VISIT_GONE_S,
            "a long enough walk for the test"
        );
        assert_eq!(bench.brain.state(), State::Greet);
        assert_eq!(said, [Remark::Missed]);
        let (mut left, mut right) = (false, false);
        while bench.brain.state() == State::Greet {
            let out = bench.tick(fix);
            left |= out.head[2] > 0.5;
            right |= out.head[2] < -0.5;
        }
        assert!(left && right, "looked both ways for them");
    }

    /// Somebody who comes up to the duck is greeted where it stands, with no word about going
    /// over.
    #[test]
    fn somebody_who_comes_up_to_the_duck_is_greeted_where_it_stands() {
        let mut bench = in_an_open_room(24, greeter());
        let out = bench.tick(|w| {
            w.map = MapFix::Known(map::IDENTITY);
            w.friend = person([2.0, 2.7]);
        });
        assert_eq!(bench.brain.state(), State::Greet);
        assert_eq!(out.remark, Some(Remark::Greet));
        let start = bench.pose;
        while bench.brain.state() == State::Greet {
            bench.tick(|w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.friend = person([2.0, 2.7]);
            });
        }
        assert!(
            (bench.pose[0] - start[0]).hypot(bench.pose[1] - start[1]) < 0.05,
            "it stayed where it was"
        );
        // They are to its left: it turned to face them.
        assert!(wrap_angle(std::f64::consts::FRAC_PI_2 - bench.pose[2]).abs() < 0.9);
    }

    /// With a wall the map knows between the duck and somebody, the way over goes round its end
    /// to floor they are in plain view of, and never through it.
    #[test]
    fn a_wall_between_is_walked_round() {
        // A wall across x = 3.0 m from the bottom of the room up to y = 2.5 m.
        let rows: Vec<String> = (0..40)
            .map(|j| {
                (0..40)
                    .map(|i| {
                        let edge = i == 0 || j == 0 || i == 39 || j == 39;
                        if edge || (i == 30 && j < 25) {
                            '#'
                        } else {
                            '.'
                        }
                    })
                    .collect()
            })
            .collect();
        let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
        let grid = std::sync::Arc::new(map::tests::grid(&rows, 0.1));
        let at = [3.55, 1.5];
        let mut bench = in_an_open_room(25, greeter());
        bench.brain.set_grid(std::sync::Arc::clone(&grid));
        bench.pose = [2.0, 1.5, 0.0];
        let seen = move |w: &mut World| {
            w.map = MapFix::Known(map::IDENTITY);
            w.friend = person(at);
        };
        bench.tick(seen);
        assert_eq!(bench.brain.state(), State::Approach);
        assert!(bench.brain.planned, "the way is the map's");
        let mut ticks = 0;
        while bench.brain.state() == State::Approach {
            bench.tick(seen);
            assert_ne!(
                grid.at([bench.pose[0], bench.pose[1]]),
                map::Cell::Wall,
                "walked through the wall"
            );
            ticks += 1;
            assert!(ticks < 50 * 40, "never arrived");
        }
        assert_eq!(bench.brain.state(), State::Greet);
        eprintln!(
            "round the wall in {:.1} s, to {:.2}, {:.2}",
            f64::from(ticks) * 0.02,
            bench.pose[0],
            bench.pose[1]
        );
        assert!(
            bench.pose[0] > 3.1,
            "on their side of the wall: {:?}",
            bench.pose
        );
        let away = (at[0] - bench.pose[0]).hypot(at[1] - bench.pose[1]);
        assert!((0.3..=1.2).contains(&away), "stopped {away:.2} m from them");
    }

    /// Behind a wall with no way round, nobody is walked up to, and the duck gets on with its
    /// life.
    #[test]
    fn with_no_way_to_them_nobody_is_walked_up_to() {
        // The wall right across the room.
        let rows: Vec<String> = (0..40)
            .map(|j| {
                (0..40)
                    .map(|i| {
                        let edge = i == 0 || j == 0 || i == 39 || j == 39;
                        if edge || i == 30 { '#' } else { '.' }
                    })
                    .collect()
            })
            .collect();
        let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
        let mut bench = in_an_open_room(26, greeter());
        bench
            .brain
            .set_grid(std::sync::Arc::new(map::tests::grid(&rows, 0.1)));
        let mut walked = false;
        for _ in 0..50 * 60 {
            let out = bench.tick(|w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.friend = person([3.55, 2.0]);
            });
            assert!(!matches!(
                bench.brain.state(),
                State::Approach | State::Greet
            ));
            assert!(!matches!(
                out.remark,
                Some(Remark::Approach | Remark::Greet)
            ));
            walked |= bench.brain.state() == State::Wander;
        }
        assert!(walked);
    }

    /// A duck that greets nobody is the duck as shipped whoever is about, and one that does is
    /// that same duck until somebody is.
    #[test]
    fn with_nobody_about_a_duck_that_greets_is_the_same_duck() {
        let plain = Options {
            greet: false,
            ..greeter()
        };
        let mut shipped = in_an_open_room(27, plain);
        let mut ignoring = in_an_open_room(27, plain);
        let mut alone = in_an_open_room(27, greeter());
        for tick in 0..(5 * 60 * 50) {
            let a = shipped.tick(|w| w.map = MapFix::Known(map::IDENTITY));
            let b = ignoring.tick(|w| {
                w.map = MapFix::Known(map::IDENTITY);
                w.friend = person([3.0, 3.0]);
            });
            let c = alone.tick(|w| w.map = MapFix::Known(map::IDENTITY));
            assert_eq!(
                a, b,
                "somebody about changed a duck that greets nobody, tick {tick}"
            );
            assert_eq!(
                a, c,
                "greeting changed a duck with nobody about, tick {tick}"
            );
        }
    }

    /// Lost in the map, where somebody is in it means nothing: nobody is walked up to.
    #[test]
    fn a_lost_duck_greets_nobody() {
        let mut bench = in_an_open_room(28, greeter());
        for _ in 0..50 * 20 {
            bench.tick(|w| {
                w.map = MapFix::Lost;
                w.friend = person([3.2, 2.4]);
            });
            assert!(!matches!(
                bench.brain.state(),
                State::Approach | State::Greet
            ));
        }
    }

    /// Ten minutes in the corridor and its rooms as Dukki walks them, with a person standing in
    /// one room and a cat sitting in another. The camera is a stand-in for the detector and the
    /// memory behind it: four looks a second, seven in ten of them finding whoever is within
    /// 3.5 m, in plain view and within 35° of where the head points, placed a hand's width or
    /// two out, taken as there from the second look, and each kind left alone for three minutes
    /// after a visit, as `main.rs` has it. The duck goes over and greets them, from where they
    /// can be seen and without walking into them, and still gets round the rooms.
    #[test]
    fn in_the_rooms_whoever_is_about_is_greeted() {
        struct Seen {
            at: [f64; 2],
            looks: u32,
            last: f64,
        }
        let people = [[3.2, 3.7], [0.8, 2.2]];
        let options = Options {
            body_pose: false,
            ball: false,
            laser: false,
            nap: false,
            react_m: 0.35,
            stop_m: 0.10,
            start_kick_s: 0.0,
            keen: 0.6,
            pace: 0.9,
            walk_turns: true,
            lost_turn_rad: 1.2,
            ..greeter()
        };
        let run = |seed: u64, greet: bool| {
            let mut rooms = Rooms::new(seed, Options { greet, ..options }, (0.5, 1.0));
            rooms.people = people.to_vec();
            let mut dice = Rng::new(seed ^ 0xcafe);
            let mut memory: [Option<Seen>; 2] = [None, None];
            let mut visited = [f64::NEG_INFINITY; 2];
            let mut visiting: Option<usize> = None;
            let mut offered: Option<usize> = None;
            let (mut greeted, mut missed) = ([0usize; 2], 0usize);
            let mut nearest = f64::INFINITY;
            for tick in 0..(10 * 60 * 50) {
                let [x, y, yaw] = rooms.bench.pose;
                if tick % 12 == 0 {
                    // A look.
                    for (who, place) in people.iter().enumerate() {
                        let (dx, dy) = (place[0] - x, place[1] - y);
                        let range = dx.hypot(dy);
                        let off = wrap_angle(dy.atan2(dx) - yaw - rooms.head_yaw);
                        let in_view = (0..40).all(|k| {
                            let t = f64::from(k) / 40.0;
                            rooms.grid.at([x + t * dx, y + t * dy]) == map::Cell::Free
                        });
                        if range > 3.5 || off.abs() > 0.6 || !in_view || !dice.chance(0.7) {
                            continue;
                        }
                        let out = 0.1 + 0.1 * range;
                        let found = [place[0] + dice.sym(out), place[1] + dice.sym(out)];
                        memory[who] = Some(match memory[who].take() {
                            Some(seen) => Seen {
                                at: [0.5 * (seen.at[0] + found[0]), 0.5 * (seen.at[1] + found[1])],
                                looks: seen.looks + 1,
                                last: rooms.t,
                            },
                            None => Seen {
                                at: found,
                                looks: 1,
                                last: rooms.t,
                            },
                        });
                    }
                }
                if !matches!(rooms.bench.brain.state(), State::Approach | State::Greet) {
                    visiting = None;
                }
                let known = |who: usize| memory[who].as_ref().filter(|seen| seen.looks >= 2);
                let whom = match visiting {
                    Some(who) => Some(who),
                    None => {
                        offered = (0..2)
                            .filter(|&who| rooms.t - visited[who] >= 180.0)
                            .filter(|&who| {
                                known(who).is_some_and(|seen| rooms.t - seen.last <= 10.0)
                            })
                            .min_by(|&a, &b| {
                                let d = |who: usize| {
                                    let at = known(who).unwrap().at;
                                    (at[0] - x).hypot(at[1] - y)
                                };
                                d(a).total_cmp(&d(b))
                            });
                        offered
                    }
                };
                rooms.friend = whom.and_then(known).map(|seen| Friend {
                    at: seen.at,
                    age_s: rooms.t - seen.last,
                    tall: whom == Some(0),
                });
                let was = rooms.bench.brain.state();
                rooms.tick();
                let now = rooms.bench.brain.state();
                if visiting.is_none() && matches!(now, State::Approach | State::Greet) {
                    visiting = offered.take();
                    if let Some(who) = visiting {
                        visited[who] = rooms.t;
                    }
                }
                let [x, y, _] = rooms.bench.pose;
                if matches!(was, State::Approach | State::Greet) {
                    for place in &people {
                        nearest = nearest.min((place[0] - x).hypot(place[1] - y));
                    }
                }
                if now == State::Greet && was != State::Greet {
                    if rooms.bench.brain.greet_missed {
                        missed += 1;
                        continue;
                    }
                    let who = visiting.expect("a greeting with nobody to greet");
                    let place = people[who];
                    let away = (place[0] - x).hypot(place[1] - y);
                    let in_view = (0..40).all(|k| {
                        let t = f64::from(k) / 40.0;
                        rooms
                            .grid
                            .at([x + t * (place[0] - x), y + t * (place[1] - y)])
                            == map::Cell::Free
                    });
                    eprintln!(
                        "  {:5.1} s: greeting {} from {away:.2} m",
                        rooms.t,
                        ["the person", "the cat"][who]
                    );
                    assert!(in_view, "greeted somebody through a wall");
                    assert!(away < 1.3, "greeted from {away:.2} m off");
                    greeted[who] += 1;
                }
            }
            eprintln!(
                "seed {seed}, greet {greet}: greeted the person {} times and the cat {}, {missed} found gone; never nearer than {nearest:.2} m on a visit; walked {:.1} m, spaces {:?}, {:.0} % of the floor mapped",
                greeted[0],
                greeted[1],
                rooms.walked,
                rooms.been,
                100.0 * rooms.mapped()
            );
            assert_eq!(rooms.into_wall, 0, "walked on with its beak at something");
            (greeted, missed, nearest, rooms)
        };
        for seed in [0xd0c, 7919, 104_729] {
            let (greeted, missed, nearest, with) = run(seed, true);
            let (_, _, _, without) = run(seed, false);
            assert!(
                greeted[0] >= 1 && greeted[1] >= 1,
                "seed {seed}: somebody was never greeted: {greeted:?}"
            );
            assert!(
                greeted[0] + greeted[1] <= 10,
                "seed {seed}: pestered them: {greeted:?}"
            );
            assert!(
                missed <= greeted[0] + greeted[1],
                "seed {seed}: mostly found nobody"
            );
            // Legs 0.12 m in radius and a beak 0.18 m ahead of the middle of the body.
            assert!(
                nearest > 0.30,
                "seed {seed}: walked into somebody ({nearest:.2} m)"
            );
            assert!(
                with.mapped() > without.mapped() - 0.2,
                "seed {seed}: greeting kept it from the rooms: {:.0} % mapped against {:.0} %",
                100.0 * with.mapped(),
                100.0 * without.mapped()
            );
        }
    }
}
