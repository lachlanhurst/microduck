//! The whole loop: state and depth in, keyframes, a pose graph and a pose in the map out.
//!
//! The service drives it from its sockets; the replay bench and the tests drive it from files and
//! a synthetic world. Nothing here does IO, so all three run the same decisions.
//!
//! # The cycle
//!
//! The robot walks; odometry carries the pose. It stops; after a moment of stillness a keyframe
//! opens and collects the frames of the stop (the head sweeping, ideally). It moves again; the
//! keyframe closes and is placed:
//!
//! 1. **Predicted** where odometry says, relative to the last keyframe.
//! 2. **Matched** against the map around that prediction, inside a window as wide as odometry's
//!    uncertainty since the last match. The match becomes an edge with its own covariance —
//!    only in the directions the scan actually pins (see [`crate::matcher`]).
//! 3. **Loop-checked** against parts of the map the robot left long ago, with a wide search.
//!    Accepted only when two consecutive stops agree on the same correction: every single-window
//!    acceptance path in the first maploc eventually false-positived through the keyhole.
//! 4. **Optimized**, and the map-from-odometry transform updated from the keyframe's new pose.
//!    Only the stop's neighbourhood is re-solved — its last few keyframes, everything older held
//!    still — so a stop costs the same whatever the size of the map. The whole graph is re-solved
//!    when an edge spans it (a loop closure, a relocalization) and every so many stops.
//!
//! A stop at a place the map already has twice — keyframes that stood there facing the same way —
//! is **covered**: its scan is not kept. Matched, its pose stays in the graph as a node without a
//! scan; unmatched, it is dropped and odometry carries on past it. The map then grows with the room
//! the robot has seen, not with the time it has spent in it.
//!
//! # Losing and finding itself
//!
//! Four things break odometry's chain: being picked up and carried (odometry's position is
//! meaningless while the feet are in the air; the gyro's heading still holds), a fall, a sit —
//! a seated robot can be carried without the pick-up detector seeing it — and a power cycle (a
//! fresh odometry frame with an arbitrary heading). After each the mapper is **lost**, with
//! whatever it still knows as a hint — a heading after a carry, a rough pose after a fall, the
//! pose it sat at, the pose it was switched off at after a reboot. Keyframes made while lost go into an
//! **island**: a piece of graph chained by odometry but not attached to the map. Each new one is
//! searched for in the map — with the last few stops of the island as one wider scan — and when
//! two consecutive stops agree, the island is joined to the map and tracking resumes.
//!
//! Tracking can also be lost without any of those: two consecutive stops that land on seen-clear
//! floor or nowhere near the walls the map predicts. Those stops are never added to the map; they
//! start the island instead.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::field::{Field, FieldConfig};
use crate::graph::{Edge, EdgeKind, Graph, GraphConfig, Mat3, OdometryNoise, info_in_frame};
use crate::grid::OccupancyGrid;
use crate::input::{Coverage, DepthFrame, History, StateSample};
use crate::keyframe::{Keyframe, KeyframeBuilder, KeyframeConfig};
use crate::matcher::{MatchConfig, MatchResult, Window, match_local, match_wide};
use crate::mcl::{Estimate, Mcl, MclConfig};
use crate::project::{ProjectConfig, Projected, Projector};
use crate::se2::{Pose2, wrap};

/// Depth frames taken while the robot moves, near a stop.
///
/// A stop's keyhole is 45° plus whatever the head turns; a turn on the spot swings that keyhole
/// through everything around the robot, and the frames of it are thrown away because the robot is
/// not standing. Odometry over a turn on the spot, or over the last step or two of a walk, is
/// good to a centimetre or two and a degree (measured on Dukki: 1.5–4.5 cm of slide and under 1°
/// a full turn), so those frames are rigid with the stop to about a cell. With this on, a stop's
/// keyframe also takes the frames from just before the robot stood still and from after it moved
/// off, for as long as it was within `radius_m` of where it stood. Off by default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MotionConfig {
    pub enabled: bool,
    /// How far from where it stood (odometry) the robot may have been when a frame was taken.
    pub radius_m: f64,
    /// How long before the stop began a frame may have been taken.
    pub max_lead_s: f64,
    /// How long after the robot moves off the keyframe stays open for it.
    pub max_trail_s: f64,
}

impl Default for MotionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            radius_m: 0.20,
            max_lead_s: 15.0,
            max_trail_s: 15.0,
        }
    }
}

/// A correction to contact odometry's position, measured on one robot.
///
/// Contact odometry assumes the foot it stands on does not move. On Dukki, at the speeds a pad
/// drives it, the same walls come out 10–15 % nearer after a walk toward them than odometry
/// predicts, and the robot ends to the right of where odometry puts it (dukki
/// `docs/mapping-study.md`): the feet skid. The error is steady enough to take most of it out
/// with two numbers, applied to each step of odometry in the robot's own frame before anything
/// else reads it. Heading is the gyro's and is left alone. The defaults change nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OdomCalConfig {
    /// The robot travels this many times the forward distance odometry reports.
    pub forward_scale: f64,
    /// Sideways drift per metre walked forward, metres, left positive.
    pub crab_per_m: f64,
}

impl Default for OdomCalConfig {
    fn default() -> Self {
        Self {
            forward_scale: 1.0,
            crab_per_m: 0.0,
        }
    }
}

/// Localising while walking, between the stops.
///
/// The mapper as it was knows where the robot is only at a stop: between two of them it carries
/// odometry, and a stop whose match is not believed is drawn where odometry puts it. With this on
/// a particle filter ([`crate::mcl`]) rides along: every depth frame taken on the walk weighs a few
/// hundred guesses against the map as it stands, and at the next stop the filter's place, not
/// odometry's, is where the match is looked for and what its correction is measured from. A stop
/// whose match is not believed is placed there too, held by an edge of its own
/// ([`EdgeKind::Walk`]). A believed stop puts the guesses back around itself.
///
/// The filter is trusted only so far: when it has taken the robot further from odometry's
/// prediction than a match would be allowed to (`trust` times that), the stop goes back to
/// odometry and the guesses are redrawn there. Off by default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WalkConfig {
    pub enabled: bool,
    /// Give the filter's place as the robot's pose between stops ([`Mapper::pose`]), not only as
    /// the next stop's starting guess.
    pub publish: bool,
    /// Weigh only the returns that stand [`ProjectConfig::tall_m`] or more over the floor (all of
    /// them when that is zero). A floor read as a low wall under a tilted head is never tall, and
    /// on Dukki's recordings the filter fed everything went wrong three times as often.
    pub tall_only: bool,
    /// How far from odometry's prediction the filter may put a stop, as a multiple of what a
    /// match may move one.
    pub trust: f64,
    /// Spread of the guesses redrawn around a believed stop.
    pub anchor_m: f64,
    pub anchor_rad: f64,
    /// The same when they are redrawn around a place nothing vouched for: odometry's, after the
    /// filter was not trusted, or a relocalization's.
    pub loose_m: f64,
    pub loose_rad: f64,
    /// The least spread the edge of a stop placed by the filter is given, whatever the guesses'
    /// own: a filter's spread says how much its guesses agree, not how right they are.
    pub edge_m: f64,
    pub edge_rad: f64,
    pub mcl: MclConfig,
}

impl Default for WalkConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            publish: true,
            tall_only: true,
            trust: 1.0,
            anchor_m: 0.03,
            anchor_rad: 0.035,
            loose_m: 0.08,
            loose_rad: 0.09,
            edge_m: 0.05,
            edge_rad: 0.05,
            mcl: MclConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MapperConfig {
    pub odom_cal: OdomCalConfig,
    pub walk: WalkConfig,
    pub motion: MotionConfig,
    pub project: ProjectConfig,
    pub keyframe: KeyframeConfig,
    pub field: FieldConfig,
    pub matcher: MatchConfig,
    pub graph: GraphConfig,
    pub odometry: OdometryNoise,
    /// How long before `t_ns` a depth frame's light was collected: the stamp is taken when the
    /// frame is read, after the integration and the poll.
    pub tof_latency_ms: f64,
    /// Stillness required before a stop opens a keyframe — the trunk settling after the last
    /// step.
    pub settle_s: f64,
    /// Odometry speeds below which the robot counts as standing.
    pub still_speed_mps: f64,
    pub still_turn_rps: f64,
    /// Keyframes within this of a prediction make up the map it is matched against.
    pub local_radius_m: f64,
    pub local_max_keyframes: usize,
    /// Tracking match window, bounds.
    pub track_min_xy_m: f64,
    pub track_max_xy_m: f64,
    pub track_min_yaw_rad: f64,
    pub track_max_yaw_rad: f64,
    /// A tracking match is believed when at least this share of its obstacles land within one σ
    /// of a mapped wall and at most `max_conflict` on seen-clear floor.
    pub min_hit_frac: f64,
    pub min_known_frac: f64,
    pub max_conflict: f64,
    pub min_match_points: usize,
    /// A stop contradicts the map when the map knows this much of where its obstacles land and
    /// they still miss.
    pub contradiction_known_frac: f64,
    pub contradiction_hit_frac: f64,
    /// A loop candidate must be at least this far back along the path walked.
    pub loop_min_path_m: f64,
    /// Loop search radius: grows with the path walked since the last correction.
    pub loop_base_m: f64,
    pub loop_per_m: f64,
    pub loop_max_m: f64,
    pub loop_half_yaw_rad: f64,
    /// Wide-search acceptance: the best pose must be this much more likely (log, tempered) than
    /// the best elsewhere, pin all three directions, and the scan must span this much of the
    /// circle.
    pub wide_min_margin: f64,
    pub wide_min_hit_frac: f64,
    pub wide_min_span_rad: f64,
    /// Two consecutive wide matches agree when their implied corrections differ by less than
    /// this.
    pub agree_m: f64,
    pub agree_rad: f64,
    /// ...and, when either of these is set, only when the two stops are different looks at the
    /// place: by odometry, this far apart or turned this far from each other. Zero, the default,
    /// asks for neither. A robot that stands longer than `keyframe.max_frames` makes two
    /// keyframes of one view, and the second agrees with whatever the first found — right or
    /// wrong — so without this a long stop while lost joins the map on one look (Dukki,
    /// 2026-12-06: a wrong join from a 20 s stop). A same-place candidate still waits for a stop
    /// elsewhere to confirm it.
    pub reloc_apart_m: f64,
    pub reloc_apart_rad: f64,
    /// How many stops must agree before a search of the whole map is believed, this stop
    /// included, each a different look by `reloc_apart_*`. Two is the mapper as shipped. One
    /// view of an indoor map is often not enough to say where it is — a corner and a length of
    /// wall fit several rooms — and two that agree can still both be wrong; three seldom are. It
    /// costs a stop. Searches around a place already known (after a sit, a fall, a reboot's
    /// first stop) keep to two: their window is what makes them safe.
    pub reloc_confirm_stops: usize,
    /// After a whole-map join, the join is on probation until this many later stops, each a
    /// different look, are believed against the map *as it was before the join* — the island's
    /// own stops cannot vouch for it. Zero, the default, is no probation: a join is final.
    pub reloc_probation_stops: usize,
    /// ...and it is undone when this many stops tell against it first: refused where the old
    /// map knows at least half of what they see (`contradiction_known_frac`), wanting to be
    /// more than [`PROBATION_OUT_M`] or [`PROBATION_OUT_RAD`] from where the join has them.
    pub reloc_probation_strikes: usize,
    /// ...or when this many stops have gone by and it is still not borne out. A right join
    /// is believed at about seven stops in ten (measured on Dukki's recordings, against a map
    /// of other standpoints), a wrong one at one or two, and mostly it is not contradicted
    /// either: it sits where the map knows little. So what undoes a wrong join is that nothing
    /// bears it out. The island comes back out of the map, the robot is lost again, and that
    /// place is not offered a second time. A right join walked straight off the map is undone
    /// too, and found again when the robot comes back.
    pub reloc_probation_patience: usize,
    /// After a carry, how far the gyro's heading is trusted.
    pub carry_yaw_tol_rad: f64,
    /// A pick-up shorter than this is not a carry. On the robot it is a stumble — the pick-up
    /// detector fires as a fall begins (measured: "picked up" for 0.36 s, then the limp fall) —
    /// and nobody carries a duck anywhere in under two seconds. It is searched for nearby.
    pub brief_pickup_s: f64,
    pub bumped_xy_tol_m: f64,
    pub bumped_yaw_tol_rad: f64,
    /// After a sit, how far the pose is trusted. Tight: a robot sat down and stood up is usually
    /// where it was, and the search is only there to catch the time it was carried while seated —
    /// which the pick-up detector, watching only while it walks or stands, never sees.
    pub sat_xy_tol_m: f64,
    pub sat_yaw_tol_rad: f64,
    /// A nearby search that has failed this many stops gives up its position and searches the
    /// whole map, keeping only the heading — the hint was wrong, or the map is too thin there.
    pub local_search_keyframes: usize,
    /// The heading tolerance of that whole-map fallback: wider than a carry's, because whatever
    /// made the hint wrong may have turned the robot too.
    pub fallback_yaw_tol_rad: f64,
    /// After a fall, how far the pose is trusted.
    pub fall_xy_tol_m: f64,
    pub fall_yaw_tol_rad: f64,
    /// After a reboot, how far the robot may have been moved while off before the search
    /// widens to the whole map.
    pub boot_xy_tol_m: f64,
    pub boot_yaw_tol_rad: f64,
    /// Stops chained into one scan for a wide search.
    pub composite_keyframes: usize,
    /// A wide match's position is pinned when its spread is under this, in its least-constrained
    /// direction. Absolute, not a fraction of the window: a whole-map window makes "40 % of the
    /// window" a metre.
    pub reloc_max_sigma_xy_m: f64,
    /// Its heading is pinned when the scan narrows it this far — or when the window was already
    /// this narrow from the gyro, which holds heading through a carry.
    pub reloc_max_sigma_yaw_rad: f64,
    pub reloc_yaw_prior_rad: f64,
    /// A tracking match moving the stop further than this from where odometry put it is not
    /// believed: odometry between two stops is good to a few centimetres and a degree or two
    /// (measured), and a narrow scan that fits 40 cm away is fitting the wrong wall.
    pub track_max_correction_m: f64,
    /// ...plus this much for every metre walked since a match last pinned the position. Zero, the
    /// default, is the fixed limit: right for odometry good to a few centimetres between stops,
    /// and a limit a robot whose odometry is off by a share of the distance walked (feet that
    /// skid) outruns on any long hop — after which nothing is believed again.
    pub track_correction_per_m: f64,
    /// Relocalization candidates an island keeps for a later stop to agree with.
    pub reloc_candidates: usize,
    pub track_max_correction_rad: f64,
    /// A stop re-solves this many of the newest keyframes, itself included; older ones are held.
    pub local_optimize_keyframes: usize,
    /// ...and the whole graph is re-solved every this many stops, whatever happened.
    pub full_optimize_every: usize,
    /// A stop is covered when keyframes of the map stood within this of where it is, facing within
    /// this, and saw about as much — and, for its pose to be kept, the match is this clean.
    pub cover_xy_m: f64,
    pub cover_yaw_rad: f64,
    pub cover_min_hit_frac: f64,
    pub cover_max_conflict: f64,
    /// ...and this many keyframes already cover it: the map keeps a second view of every place,
    /// so a stop is still matched against more than one scan of what it sees.
    pub cover_min_keyframes: usize,
    /// A map with fewer keyframes than this is not searched for when the robot is lost: there is
    /// too little of it to recognise, and the robot would stay lost for good. It starts over.
    pub min_map_keyframes: usize,
    /// An island this large, and at least twice the size of the map it cannot join, becomes the
    /// map: the robot is somewhere the map does not know.
    pub island_takeover_keyframes: usize,
    /// The line between two stops is drawn as floor the duck walked on only when the way it
    /// walked was no longer than this times the line, plus 0.1 m ([`Mapper::walked_straight`]).
    /// Zero draws every line, as the mapper always did: right for a brain that walks straight
    /// from stop to stop, wrong for one that walks a route round things between them.
    pub walked_straight: f64,
}

impl Default for MapperConfig {
    fn default() -> Self {
        Self {
            odom_cal: OdomCalConfig::default(),
            motion: MotionConfig::default(),
            project: ProjectConfig::default(),
            keyframe: KeyframeConfig::default(),
            field: FieldConfig::default(),
            matcher: MatchConfig::default(),
            graph: GraphConfig::default(),
            odometry: OdometryNoise::default(),
            // Measured (see ProjectConfig): returns land best 60 ms before their stamp.
            tof_latency_ms: 60.0,
            settle_s: 0.4,
            still_speed_mps: 0.03,
            still_turn_rps: 0.08,
            local_radius_m: 2.5,
            local_max_keyframes: 12,
            track_min_xy_m: 0.15,
            track_max_xy_m: 0.40,
            track_min_yaw_rad: 6f64.to_radians(),
            track_max_yaw_rad: 12f64.to_radians(),
            min_hit_frac: 0.5,
            min_known_frac: 0.3,
            max_conflict: 0.15,
            min_match_points: 15,
            contradiction_known_frac: 0.5,
            contradiction_hit_frac: 0.25,
            loop_min_path_m: 3.0,
            loop_base_m: 0.3,
            loop_per_m: 0.1,
            loop_max_m: 2.0,
            loop_half_yaw_rad: 8f64.to_radians(),
            wide_min_margin: 3.0,
            wide_min_hit_frac: 0.6,
            wide_min_span_rad: 60f64.to_radians(),
            // Two stops' relocalization candidates are a few seconds of odometry apart, good to a
            // few cm a stop; 0.15 m refused the one right join on the ground-truth set (0.19 m).
            agree_m: 0.25,
            agree_rad: 4f64.to_radians(),
            reloc_apart_m: 0.0,
            reloc_apart_rad: 0.0,
            reloc_confirm_stops: 2,
            reloc_probation_stops: 0,
            reloc_probation_strikes: 2,
            reloc_probation_patience: 6,
            carry_yaw_tol_rad: 8f64.to_radians(),
            // Measured on both ground-truth sessions: every bump was held 0.4 s and moved the
            // robot ≤ 39 cm, every carry 1.5–2.2 s and ≥ 1.2 m. At 2 s a quick 1.25 m carry passed
            // for a bump and the mapper tracked from the old place, 1.3 m off, for a minute.
            brief_pickup_s: 1.0,
            bumped_xy_tol_m: 0.5,
            bumped_yaw_tol_rad: 25f64.to_radians(),
            sat_xy_tol_m: 0.15,
            sat_yaw_tol_rad: 10f64.to_radians(),
            local_search_keyframes: 2,
            fallback_yaw_tol_rad: 8f64.to_radians(),
            fall_xy_tol_m: 0.5,
            fall_yaw_tol_rad: 20f64.to_radians(),
            boot_xy_tol_m: 0.3,
            boot_yaw_tol_rad: 15f64.to_radians(),
            composite_keyframes: 3,
            reloc_max_sigma_xy_m: 0.08,
            reloc_max_sigma_yaw_rad: 3f64.to_radians(),
            reloc_yaw_prior_rad: 10f64.to_radians(),
            walk: WalkConfig::default(),
            track_max_correction_m: 0.10,
            track_correction_per_m: 0.0,
            reloc_candidates: 3,
            track_max_correction_rad: 3f64.to_radians(),
            local_optimize_keyframes: 10,
            full_optimize_every: 50,
            cover_xy_m: 0.25,
            cover_yaw_rad: 20f64.to_radians(),
            // Stricter than a believed match (0.5, 0.15): a stop that sees something the map
            // does not explain — a moved chair, a door now open — is kept, and the map learns it.
            cover_min_hit_frac: 0.7,
            cover_max_conflict: 0.05,
            // One was not enough (measured in the synthetic room): skipping the second stop at the
            // start left the next stop one scan to match against, 12 cm off, and it was refused.
            cover_min_keyframes: 2,
            // Measured on the robot: a map wiped, one thin stop, then a sit — every stop after
            // was searched for in that one stop and refused, and the map never grew.
            min_map_keyframes: 3,
            island_takeover_keyframes: 12,
            walked_straight: 0.0,
        }
    }
}

/// Why the mapper does not know where it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LostCause {
    Boot,
    Carried,
    /// Picked up for a moment and put back — a stumble, a nudge, the start of a fall.
    Bumped,
    /// Sat down and stood up again. Probably where it was; possibly carried while seated, which
    /// nothing else reports.
    Sat,
    Fell,
    /// Stops stopped agreeing with the map.
    Contradiction,
}

/// What is still known while lost.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Hint {
    /// Nothing: search the whole map at every heading.
    None,
    /// The heading, as an offset from the odometry frame to the map: `map yaw = odom yaw + this`.
    Heading { odom_to_map_yaw: f64, tol: f64 },
    /// A pose in the map where the robot probably is, given in the odometry frame of the moment
    /// via `map_from_odom` (so a robot that walked a little while lost is still predicted).
    Pose {
        map_from_odom: Pose2,
        xy_tol: f64,
        yaw_tol: f64,
    },
    /// After a reboot: the map pose it was switched off at. The new odometry frame's relation to
    /// the map is unknown, so this applies to the first keyframe of the island only.
    Parked {
        pose: Pose2,
        xy_tol: f64,
        yaw_tol: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Loc {
    Tracking { map_from_odom: Pose2 },
    Lost { cause: LostCause, hint: Hint },
}

/// What happened, for logs and the bench.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Keyframe {
        id: u32,
        frames: u32,
        occ: usize,
        free: usize,
        /// The tracking match, when there was a map to match against.
        matched: Option<MatchSummary>,
    },
    /// A stop that was too short to keep.
    Discarded {
        frames: u32,
    },
    /// A stop at a place the map already covers: its scan is not kept. `by` is the nearest keyframe
    /// that covers it. With a believed match the stop is still a node of the graph, without a scan;
    /// without one it is dropped.
    Covered {
        by: usize,
        frames: u32,
        matched: Option<MatchSummary>,
    },
    LoopClosed {
        from: usize,
        to: usize,
        correction: Pose2,
    },
    /// Picked up for a moment and put back near where it was: still tracking, and the next stop
    /// is matched in a window this wide instead of the usual one.
    Bumped {
        xy_tol: f64,
        yaw_tol: f64,
    },
    Lost {
        cause: LostCause,
    },
    Relocalized {
        node: usize,
        pose: Pose2,
        after_keyframes: usize,
    },
    /// A whole-map join came through its probation: `stops` later stops were believed against
    /// the map as it was before it.
    RelocalizationConfirmed {
        node: usize,
        stops: usize,
    },
    /// A whole-map join did not: the stops after it were refused where the old map knows what
    /// they should see. The island is out of the map again and the robot is lost.
    RelocalizationUndone {
        node: usize,
        /// Stops since the join, and those of them believed and those that told against it.
        stops: usize,
        believed: usize,
        refused: usize,
    },
    /// The map was replaced: too young to be searched for when the robot went lost, or outgrown
    /// by the island the robot built since. `kept` keyframes of the island start the new map.
    MapRestarted {
        dropped: usize,
        kept: usize,
    },
    /// [`WalkConfig`]: where the filter had the robot as a stop began, against odometry's
    /// prediction of it (`moved`, in odometry's frame of the stop), and whether the stop took it.
    Walked {
        moved: Pose2,
        spread_m: f64,
        spread_rad: f64,
        /// The filter's own running estimate of the odometry's forward scale.
        scale: f64,
        used: bool,
    },
    /// An edge the optimized graph refused, removed.
    EdgeRejected {
        kind: EdgeKind,
        from: usize,
        to: usize,
    },
    /// A relocalization search, and how it went: where it looked, what it found, and which gate
    /// refused it if one did. Logged every time — a robot that stays lost must say why.
    Searched {
        node: usize,
        /// `nearby`, `heading`, `parked` or `anywhere`.
        scope: &'static str,
        half_xy: f64,
        half_yaw: f64,
        found: Option<Pose2>,
        outcome: String,
    },
}

/// How a tracking match went, believed or not.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchSummary {
    pub accepted: bool,
    pub rank: usize,
    /// The matched pose relative to odometry's prediction.
    pub correction: Pose2,
    pub hit_frac: f64,
    pub known_frac: f64,
    pub conflict_frac: f64,
    pub n_points: usize,
    /// Spread of the match, per direction: metres, metres, degrees.
    pub sigma: [f64; 3],
}

/// A whole-map join that later stops have yet to bear out.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Probation {
    /// The joined island's first node: it and every node after it are what is on trial, and
    /// what a stop on probation is *not* matched against.
    first: usize,
    /// The map-from-odometry transform the join put the island at.
    implied: Pose2,
    /// The odometry pose of the last stop that counted, so the next is a different look.
    last: Pose2,
    /// Stops counted since the join, and those of them believed against the old map and
    /// those that told against the join.
    stops: usize,
    believed: usize,
    refused: usize,
}

/// A wide match waiting for the next stop to agree with it.
#[derive(Debug, Clone)]
struct Pending {
    node: usize,
    m: MatchResult,
    /// The map-from-odometry transform the match implies.
    implied: Pose2,
    ref_node: usize,
}

/// What the mapper saves: everything needed to resume after a reboot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub version: u32,
    pub keyframes: Vec<Keyframe>,
    pub graph: Graph,
    pub island: Vec<u32>,
    /// The map pose at the last moment it was known, for the boot hint.
    pub last_pose: Option<Pose2>,
}

pub const SESSION_VERSION: u32 = 1;

/// [`Mapper::walked`] counts the trunk's way in steps this long.
const WALKED_STEP_M: f64 = 0.05;
/// What a walk between two stops may be longer than `walked_straight` times the line between
/// them and still be drawn as walked floor ([`Mapper::walked_straight`]).
const WALKED_SLACK_M: f64 = 0.1;

/// A stop on probation tells against the join when the old map wants it this far from where
/// the join has it. Measured on Dukki's recordings: refused stops after a right join want a
/// median 0.10 m (three in four under 0.17 m) and 6°; after a wrong one, 0.41 m and 12°.
pub const PROBATION_OUT_M: f64 = 0.25;
pub const PROBATION_OUT_RAD: f64 = 0.14;

pub struct Mapper {
    cfg: MapperConfig,
    projector: Projector,
    history: History,
    pending_frames: VecDeque<DepthFrame>,
    builder: Option<KeyframeBuilder>,
    builder_path: f64,
    builder_turn: f64,
    builder_walked: f64,
    still_since: Option<u64>,
    /// [`OdomCalConfig`]: the last raw odometry pose and the corrected one.
    cal: Option<(Pose2, Pose2)>,
    /// The robot has moved off and the keyframe is still open for the frames of its leaving
    /// ([`MotionConfig`]), since when.
    trailing: Option<u64>,
    /// Frames taken while moving with no keyframe open, with where the trunk was: the next stop
    /// takes the ones taken near it.
    motion_buf: VecDeque<(Projected, [f64; 2])>,

    keyframes: Vec<Keyframe>,
    graph: Graph,
    /// Per node: which piece of graph it belongs to. The map is the island of node 0.
    island: Vec<u32>,
    next_island: u32,
    /// Cumulative odometry path and turn at each node — loop candidates must be far back along
    /// the walk, and odometry edges are weighted by what was walked.
    path_at: Vec<f64>,
    turn_at: Vec<f64>,
    /// The same for [`Mapper::walked`]; not a number for a node loaded from a saved map.
    walked_at: Vec<f64>,

    loc: Loc,
    /// The node the next keyframe chains to by odometry, if the chain is unbroken.
    chain: Option<usize>,
    /// Stops placed since the whole graph was last re-solved.
    since_full: usize,
    path: f64,
    turn: f64,
    /// The path again, counted in steps of [`WALKED_STEP_M`] from where the last step ended, so
    /// that the trunk's sway and a turn on the spot add nothing: `path` grows 0.4 m over a
    /// pivot and two to three times the way walked over a walk.
    walked: f64,
    walked_from: Option<[f64; 2]>,
    last_odom: Option<StateSample>,
    /// Path walked since a match last pinned the pose, for the tracking window.
    path_since_match: f64,
    /// Turn and time since a match last pinned the heading, for the tracking window's yaw.
    turn_since_yaw: f64,
    t_yaw_ns: u64,
    /// Path walked since a loop closure or relocalization, for the loop window.
    path_since_anchor: f64,
    contradictions: u32,
    /// A stop that contradicted the map, held out until the next one decides.
    suspect: Option<Keyframe>,
    pending_loop: Option<Pending>,
    /// The island's latest relocalization candidates, newest last — a few, so one wrong
    /// candidate between two right ones does not stop them agreeing.
    pending_reloc: Vec<Pending>,
    /// The whole-map join on probation, if one is.
    probation: Option<Probation>,
    /// Where this island was joined before and the join undone, as map-from-odometry
    /// transforms: not offered again while the island lasts.
    refuted: Vec<Pose2>,
    lost_keyframes: usize,
    last_pose: Option<Pose2>,
    flags: (bool, bool),
    /// Seated at the last state tick.
    sitting: bool,
    /// When the current pick-up began, and the map-from-odometry transform from before it.
    pickup_since: Option<u64>,
    broke_from: Option<Pose2>,
    /// After a bump: the next tracking match's window, wider than odometry alone would want.
    widen: Option<(f64, f64)>,
    /// [`WalkConfig`]: the filter, the map it weighs against, where it had the robot when the
    /// open keyframe began, and what the stop just placed wants done with the guesses.
    walk: Option<Mcl>,
    walk_field: Option<Field>,
    walk_open: Option<Estimate>,
    walk_next: WalkNext,
    events: Vec<Event>,
}

/// What a placed stop wants done with the walk filter's guesses.
#[derive(Debug, Clone, Copy, PartialEq)]
enum WalkNext {
    /// Nothing: the stop took the filter's place, or said nothing about where the robot is.
    Keep,
    /// Redraw them closely around the robot: the stop's match was believed.
    Tight,
    /// Redraw them loosely around the robot.
    Loose,
}

impl Mapper {
    pub fn new(cfg: MapperConfig) -> Self {
        Self {
            projector: Projector::new(cfg.project.clone()),
            cfg,
            history: History::default(),
            pending_frames: VecDeque::new(),
            builder: None,
            builder_path: 0.0,
            builder_turn: 0.0,
            builder_walked: 0.0,
            still_since: None,
            cal: None,
            trailing: None,
            motion_buf: VecDeque::new(),
            keyframes: Vec::new(),
            graph: Graph::default(),
            island: Vec::new(),
            next_island: 1,
            path_at: Vec::new(),
            turn_at: Vec::new(),
            walked_at: Vec::new(),
            loc: Loc::Tracking {
                map_from_odom: Pose2::IDENTITY,
            },
            chain: None,
            since_full: 0,
            path: 0.0,
            turn: 0.0,
            walked: 0.0,
            walked_from: None,
            last_odom: None,
            path_since_match: 0.0,
            turn_since_yaw: 0.0,
            t_yaw_ns: 0,
            path_since_anchor: 0.0,
            contradictions: 0,
            suspect: None,
            pending_loop: None,
            pending_reloc: Vec::new(),
            probation: None,
            refuted: Vec::new(),
            lost_keyframes: 0,
            last_pose: None,
            flags: (false, false),
            sitting: false,
            pickup_since: None,
            broke_from: None,
            widen: None,
            walk: None,
            walk_field: None,
            walk_open: None,
            walk_next: WalkNext::Loose,
            events: Vec::new(),
        }
    }

    /// Resume a saved map. The robot was off, so it does not know where it is until a stop or
    /// two confirm it — first where it was switched off, then anywhere.
    pub fn resume(cfg: MapperConfig, s: Session) -> Self {
        let mut m = Self::new(cfg);
        m.next_island = s.island.iter().copied().max().unwrap_or(0) + 1;
        m.keyframes = s.keyframes;
        m.graph = s.graph;
        m.island = s.island;
        // Saved nodes are as far back along the walk as anything can be: every one of them is a
        // loop candidate for this session's stops.
        m.path_at = vec![f64::NEG_INFINITY; m.keyframes.len()];
        m.turn_at = vec![0.0; m.keyframes.len()];
        m.walked_at = vec![f64::NAN; m.keyframes.len()];
        m.last_pose = s.last_pose;
        if !m.keyframes.is_empty() {
            let hint = match s.last_pose {
                Some(pose) => Hint::Parked {
                    pose,
                    xy_tol: m.cfg.boot_xy_tol_m,
                    yaw_tol: m.cfg.boot_yaw_tol_rad,
                },
                None => Hint::None,
            };
            m.loc = Loc::Lost {
                cause: LostCause::Boot,
                hint,
            };
        }
        m
    }

    pub fn session(&self) -> Session {
        Session {
            version: SESSION_VERSION,
            keyframes: self.keyframes.clone(),
            graph: self.graph.clone(),
            island: self.island.clone(),
            last_pose: self.pose().or(self.last_pose),
        }
    }

    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    pub fn keyframes(&self) -> &[Keyframe] {
        &self.keyframes
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Keyframes of the map proper (not of an island), with their poses.
    pub fn map_keyframes(&self) -> impl Iterator<Item = (Pose2, &Keyframe)> + '_ {
        let main = self.island.first().copied();
        self.keyframes
            .iter()
            .enumerate()
            .filter(move |(i, _)| Some(self.island[*i]) == main)
            .map(|(i, k)| (self.graph.nodes[i], k))
    }

    /// The map, rendered at `res` metres per cell.
    pub fn grid(&self, res: f64) -> Option<OccupancyGrid> {
        let kfs: Vec<_> = self.map_keyframes().collect();
        let main = self.main_island();
        let path: Vec<[Pose2; 2]> = self
            .graph
            .edges
            .iter()
            .filter(|e| {
                e.kind == EdgeKind::Odometry
                    && self.island[e.from] == main
                    && self.island[e.to] == main
                    && self.walked_straight(e.from, e.to)
            })
            .map(|e| [self.graph.nodes[e.from], self.graph.nodes[e.to]])
            .collect();
        OccupancyGrid::render(&kfs, &path, res, self.cfg.keyframe.footprint_m)
    }

    /// Whether the duck went from one stop to the other near enough along the line between them
    /// for the line to be drawn as floor it walked on. A brain that walks a planned route goes
    /// round things between two stops, and the line then runs through what it went round: on
    /// Dukki (2026-12-08, 61 walks between stops) 35 strayed more than 0.10 m from the line, up
    /// to 1.6 m, and the lines wiped 108 cells of wall that the stops had seen, 91 of them from
    /// two stops or more, none of them under the track really walked. Asking that the way walked
    /// be no more than a tenth over the line, and 0.1 m (`walked_straight` 1.1), kept 28 walks,
    /// all within 0.15 m of it. A walk whose length is not known (a map loaded from a file)
    /// then draws nothing.
    fn walked_straight(&self, from: usize, to: usize) -> bool {
        if self.cfg.walked_straight <= 0.0 {
            return true;
        }
        let line = self.keyframes[from].odom.dist(self.keyframes[to].odom);
        let walked = self.walked_at[to] - self.walked_at[from];
        walked.is_finite() && walked <= self.cfg.walked_straight * line + WALKED_SLACK_M
    }

    /// Stops in the map proper, and stops kept apart in islands.
    pub fn counts(&self) -> (usize, usize) {
        let main = self.main_island();
        let in_map = self.island.iter().filter(|&&i| i == main).count();
        (in_map, self.island.len() - in_map)
    }

    /// The robot's pose in the map now, when it knows it.
    pub fn pose(&self) -> Option<Pose2> {
        self.walk_pose().or_else(|| self.carried_pose())
    }

    /// [`WalkConfig`]: where the walk filter has the robot, while that is no further from where
    /// odometry carries the last stop than a match at the next stop would be allowed to be.
    pub fn walk_pose(&self) -> Option<Pose2> {
        let c = &self.cfg.walk;
        if !(c.enabled && c.publish) || self.walk_field.is_none() || self.widen.is_some() {
            return None;
        }
        let (e, by_odometry) = (self.walk.as_ref()?.estimate(), self.carried_pose()?);
        let d = by_odometry.between(e.pose);
        let limit_m = self.cfg.track_max_correction_m
            + self.cfg.track_correction_per_m * self.path_since_match;
        (d.x.hypot(d.y) <= c.trust * limit_m
            && d.yaw.abs() <= c.trust * self.cfg.track_max_correction_rad)
            .then_some(e.pose)
    }

    /// Where odometry carries the last stop's place.
    fn carried_pose(&self) -> Option<Pose2> {
        match self.loc {
            Loc::Tracking { map_from_odom } => self
                .history
                .latest()
                .map(|s| map_from_odom.compose(s.odom_pose())),
            Loc::Lost { .. } => None,
        }
    }

    pub fn lost(&self) -> Option<LostCause> {
        match self.loc {
            Loc::Lost { cause, .. } => Some(cause),
            Loc::Tracking { .. } => None,
        }
    }

    /// Whether a stop is being collected right now — when a head sweep is worth doing.
    pub fn collecting(&self) -> bool {
        self.builder.is_some() && self.trailing.is_none()
    }

    /// Odometry as the mapper reads it: each step re-scaled by [`OdomCalConfig`].
    fn calibrated(&mut self, mut s: StateSample) -> StateSample {
        let c = &self.cfg.odom_cal;
        if c.forward_scale == 1.0 && c.crab_per_m == 0.0 {
            return s;
        }
        let raw = s.odom_pose();
        let pose = match self.cal {
            Some((prev_raw, prev)) => {
                let d = prev_raw.between(raw);
                // A jump is a restarted daemon or a carry, not a step: carry on from where it lands.
                if d.x.hypot(d.y) > 0.2 {
                    Pose2::new(prev.x, prev.y, raw.yaw)
                } else {
                    let step = Pose2::new(d.x * c.forward_scale, d.y + c.crab_per_m * d.x, d.yaw);
                    let p = prev.compose(step);
                    Pose2::new(p.x, p.y, raw.yaw)
                }
            }
            None => raw,
        };
        self.cal = Some((raw, pose));
        s.trunk_pos[0] = pose.x;
        s.trunk_pos[1] = pose.y;
        s
    }

    pub fn on_state(&mut self, s: StateSample) {
        let s = self.calibrated(s);
        if let Some(prev) = self.last_odom
            && s.t_ns > prev.t_ns
        {
            let d = (s.trunk_pos[0] - prev.trunk_pos[0]).hypot(s.trunk_pos[1] - prev.trunk_pos[1]);
            let a = wrap(s.odom_yaw - prev.odom_yaw).abs();
            if !s.activity.picked_up {
                let here = [s.trunk_pos[0], s.trunk_pos[1]];
                let from = *self.walked_from.get_or_insert(here);
                let step = (here[0] - from[0]).hypot(here[1] - from[1]);
                if step >= WALKED_STEP_M {
                    self.walked += step;
                    self.walked_from = Some(here);
                }
                self.path += d;
                self.turn += a;
                self.path_since_match += d;
                self.turn_since_yaw += a;
                self.path_since_anchor += d;
            }
        }
        self.last_odom = Some(s);
        self.history.push(s);
        self.walk_step(s);
        self.drain_frames();

        let act = s.activity;
        // Carries and falls end the chain the moment they begin.
        if act.picked_up && !self.flags.0 {
            self.pickup_since = Some(s.t_ns);
            self.break_chain(LostCause::Carried);
        }
        if !act.picked_up && self.flags.0 {
            self.put_down(s.t_ns);
        }
        if act.fallen && !self.flags.1 {
            self.break_chain(LostCause::Fell);
            self.fell_while_lost();
        }
        self.flags = (act.picked_up, act.fallen);
        // Standing up ends the chain too. A seated robot can be carried anywhere without the
        // pick-up detector noticing — it watches only the walking and standing networks — so the
        // sit itself is the marker, as it was in the first maploc. Unmoved, the next two stops
        // confirm it where it was.
        if self.sitting && !act.sitting {
            self.break_chain(LostCause::Sat);
        }
        self.sitting = act.sitting;

        let calm = !(act.commanded || act.sitting || act.fallen || act.picked_up || act.unpowered);
        let slow = self
            .history
            .recent_speed(500_000_000)
            .is_some_and(|(v, w)| v < self.cfg.still_speed_mps && w < self.cfg.still_turn_rps);
        if calm && slow {
            let since = *self.still_since.get_or_insert(s.t_ns);
            if (s.t_ns - since) as f64 * 1e-9 >= self.cfg.settle_s {
                if self.builder.is_none() {
                    self.open(s);
                } else {
                    // Standing again where the open keyframe stood: the same stop, carried on.
                    self.trailing = None;
                }
            }
        } else {
            self.still_since = None;
            if let Some(b) = self.builder.as_ref() {
                // Walking or turning, and nothing worse: the keyframe stays open while the robot
                // is still near where it stood.
                let moving_only = !(act.sitting || act.fallen || act.picked_up || act.unpowered);
                let since = *self.trailing.get_or_insert(s.t_ns);
                let o = b.odom();
                let near = (s.trunk_pos[0] - o.x).hypot(s.trunk_pos[1] - o.y)
                    <= self.cfg.motion.radius_m
                    && (s.t_ns - since) as f64 * 1e-9 <= self.cfg.motion.max_trail_s;
                if !(self.cfg.motion.enabled && moving_only && near) {
                    self.close();
                }
            }
        }
        if self.builder.as_ref().is_some_and(KeyframeBuilder::is_full) {
            self.close();
            self.open(s);
        }
    }

    pub fn on_depth(&mut self, f: DepthFrame) {
        self.pending_frames.push_back(f);
        // Bounded: a depth stream with no state stream must not grow without end.
        while self.pending_frames.len() > 64 {
            self.pending_frames.pop_front();
        }
        self.drain_frames();
    }

    fn drain_frames(&mut self) {
        let lat = (self.cfg.tof_latency_ms * 1e6) as u64;
        while let Some(f) = self.pending_frames.front() {
            let t = f.t_ns.saturating_sub(lat);
            match self.history.covers(t) {
                Coverage::Later => return,
                Coverage::Never => {
                    self.pending_frames.pop_front();
                }
                Coverage::Now => {
                    let f = self.pending_frames.pop_front().expect("front exists");
                    let Some(state) = self.history.at(t) else {
                        continue;
                    };
                    self.walk_weigh(&f, &state);
                    let motion = self.cfg.motion.enabled;
                    match self.builder.as_mut() {
                        Some(b) if t >= b.t_start_ns() && self.trailing.is_none() => {
                            let mut p = self.projector.project(&f, &state);
                            p.t_ns = t;
                            b.add(&p);
                        }
                        Some(b) if motion => {
                            let mut p = self.projector.project(&f, &state);
                            p.t_ns = t;
                            b.add_motion(&p);
                        }
                        None if motion => {
                            let a = state.activity;
                            if a.sitting || a.fallen || a.picked_up || a.unpowered {
                                continue;
                            }
                            let mut p = self.projector.project(&f, &state);
                            p.t_ns = t;
                            self.motion_buf
                                .push_back((p, [state.trunk_pos[0], state.trunk_pos[1]]));
                            let horizon = (self.cfg.motion.max_lead_s * 1e9) as u64;
                            while self
                                .motion_buf
                                .front()
                                .is_some_and(|(q, _)| t.saturating_sub(q.t_ns) > horizon)
                            {
                                self.motion_buf.pop_front();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn open(&mut self, s: StateSample) {
        let mut b = KeyframeBuilder::new(self.cfg.keyframe.clone(), s.odom_pose(), s.t_ns);
        // The frames of the robot's arrival: the turn on the spot it stopped out of, the last
        // step of the walk.
        let horizon = (self.cfg.motion.max_lead_s * 1e9) as u64;
        for (p, at) in self.motion_buf.drain(..) {
            if (at[0] - s.trunk_pos[0]).hypot(at[1] - s.trunk_pos[1]) <= self.cfg.motion.radius_m
                && s.t_ns.saturating_sub(p.t_ns) <= horizon
            {
                b.add_motion(&p);
            }
        }
        self.trailing = None;
        self.builder = Some(b);
        self.walk_open = match (&self.walk, self.loc) {
            (Some(w), Loc::Tracking { .. }) => Some(w.estimate()),
            _ => None,
        };
        self.builder_path = self.path;
        self.builder_turn = self.turn;
        self.builder_walked = self.walked;
    }

    fn close(&mut self) {
        self.trailing = None;
        let Some(b) = self.builder.take() else {
            return;
        };
        let frames = b.n_frames();
        match b.finish(self.keyframes.len() as u32) {
            Some(kf) => {
                self.walk_next = WalkNext::Loose;
                self.place(kf);
                self.walk_after_stop();
            }
            None => self.events.push(Event::Discarded { frames }),
        }
    }

    /// [`WalkConfig`]: carry the guesses along with odometry. A robot that is lost has no map
    /// frame to guess in; when it is found the guesses are redrawn around where it was found.
    fn walk_step(&mut self, s: StateSample) {
        if !self.cfg.walk.enabled {
            return;
        }
        let a = s.activity;
        let (Loc::Tracking { map_from_odom }, false) = (
            self.loc,
            a.picked_up || a.fallen || a.sitting || a.unpowered,
        ) else {
            self.walk_next = WalkNext::Loose;
            if let Some(w) = self.walk.as_mut() {
                // Keep its odometry current, so that the carry is not taken for a walk.
                w.step(s.odom_pose(), s.t_ns);
            }
            self.walk_field = None;
            return;
        };
        if self.keyframes.is_empty() {
            return;
        }
        let here = map_from_odom.compose(s.odom_pose());
        let c = &self.cfg.walk;
        match self.walk.as_mut() {
            None => {
                let mut w = Mcl::new(c.mcl.clone(), here, c.loose_m, c.loose_rad, 0x6475_6b6b);
                w.step(s.odom_pose(), s.t_ns);
                self.walk = Some(w);
                self.walk_next = WalkNext::Keep;
            }
            Some(w) => {
                w.step(s.odom_pose(), s.t_ns);
                if self.walk_field.is_none() {
                    // Tracking again after being lost, bumped or switched off.
                    let (m, r) = self.widen.unwrap_or((c.loose_m, c.loose_rad));
                    w.anchor(here, m.max(c.loose_m), r.max(c.loose_rad));
                }
            }
        }
        if self.walk_field.is_none() {
            self.walk_field = self.walk_map();
        }
    }

    /// The map the filter weighs against: every stop of the map proper, but for those of a join
    /// still on probation.
    fn walk_map(&self) -> Option<Field> {
        let main = self.main_island();
        let on_trial = self.probation.map(|p| p.first);
        let nodes: Vec<usize> = (0..self.keyframes.len())
            .filter(|&i| {
                self.island[i] == main
                    && !self.keyframes[i].occ.is_empty()
                    && on_trial.is_none_or(|first| i < first)
            })
            .collect();
        self.field_of(&nodes)
    }

    /// One depth frame, taken with the robot in `state`, against the map.
    fn walk_weigh(&mut self, f: &DepthFrame, state: &StateSample) {
        let (Some(w), Some(field), Some(now), Loc::Tracking { .. }) = (
            self.walk.as_mut(),
            self.walk_field.as_ref(),
            self.last_odom,
            self.loc,
        ) else {
            return;
        };
        let a = state.activity;
        if a.sitting || a.fallen || a.picked_up || a.unpowered {
            return;
        }
        let p = self.projector.project(f, state);
        let seen = if self.cfg.walk.tall_only && self.cfg.project.tall_m > 0.0 {
            &p.tall
        } else {
            &p.hits
        };
        // The returns are in odometry's frame; the guesses are where the trunk is now.
        let back = now.odom_pose().inverse();
        let returns: Vec<[f64; 2]> = seen.iter().map(|&q| back.apply(q)).collect();
        w.weigh(field, &returns);
    }

    /// A stop has been placed: the map has changed, and the stop may have said where the robot is.
    fn walk_after_stop(&mut self) {
        if !self.cfg.walk.enabled {
            return;
        }
        let (Loc::Tracking { map_from_odom }, Some(now)) = (self.loc, self.last_odom) else {
            self.walk_field = None;
            return;
        };
        self.walk_field = self.walk_map();
        let c = &self.cfg.walk;
        let here = map_from_odom.compose(now.odom_pose());
        if let Some(w) = self.walk.as_mut() {
            match self.walk_next {
                WalkNext::Keep => {}
                WalkNext::Tight => w.anchor(here, c.anchor_m, c.anchor_rad),
                WalkNext::Loose => w.anchor(here, c.loose_m, c.loose_rad),
            }
        }
        self.walk_next = WalkNext::Keep;
    }

    /// Put back down. A brief pick-up was a bump, not a carry: look nearby rather than
    /// everywhere.
    fn put_down(&mut self, t_ns: u64) {
        let held_s = self
            .pickup_since
            .take()
            .map_or(f64::INFINITY, |t0| t_ns.saturating_sub(t0) as f64 * 1e-9);
        if let (
            Loc::Lost {
                cause: LostCause::Carried,
                ..
            },
            Some(map_from_odom),
        ) = (self.loc, self.broke_from)
            && held_s < self.cfg.brief_pickup_s
            && self.lost_keyframes == 0
        {
            // Measured on the ground-truth set: brief pick-ups put the robot back within ~40 cm
            // and a few degrees, while odometry's heading held. Going lost over one asked for a
            // relocalization the narrow ToF rarely gets; staying on track and widening the next
            // match keeps the map, and odometry carries on if that match is not convincing.
            self.loc = Loc::Tracking { map_from_odom };
            self.widen = Some((self.cfg.bumped_xy_tol_m, self.cfg.bumped_yaw_tol_rad));
            self.events.push(Event::Bumped {
                xy_tol: self.cfg.bumped_xy_tol_m,
                yaw_tol: self.cfg.bumped_yaw_tol_rad,
            });
        }
    }

    /// A fall while already lost: the robot may have slid and turned further than the hint
    /// allows — widen a nearby search to a fall's tolerances.
    fn fell_while_lost(&mut self) {
        if let Loc::Lost {
            cause,
            hint:
                Hint::Pose {
                    map_from_odom,
                    xy_tol,
                    yaw_tol,
                },
        } = self.loc
        {
            self.loc = Loc::Lost {
                cause,
                hint: Hint::Pose {
                    map_from_odom,
                    xy_tol: xy_tol.max(self.cfg.fall_xy_tol_m),
                    yaw_tol: yaw_tol.max(self.cfg.fall_yaw_tol_rad),
                },
            };
        }
    }

    fn break_chain(&mut self, cause: LostCause) {
        // A join still on probation: the stops that would have borne it out end here, since what
        // comes next is another odometry frame. One that a later stop has already borne out, with
        // none against it, is kept — a robot that sits down for a nap a few seconds after finding
        // itself has not become wrong about where it is. One that nothing has borne out yet is not
        // kept on trust: out it comes, and the search starts again from nothing.
        match self.probation {
            Some(p) if p.believed >= 1 && p.refused == 0 => {
                self.probation = None;
                self.events.push(Event::RelocalizationConfirmed {
                    node: self.keyframes.len(),
                    stops: p.stops,
                });
            }
            _ => self.undo_join(),
        }
        self.refuted.clear();
        self.builder = None;
        self.trailing = None;
        self.motion_buf.clear();
        self.still_since = None;
        self.chain = None;
        self.suspect = None;
        self.pending_loop = None;
        self.pending_reloc.clear();
        if let Loc::Tracking { map_from_odom } = self.loc {
            self.last_pose = self.pose().or(self.last_pose);
            self.broke_from = Some(map_from_odom);
            let hint = match cause {
                LostCause::Carried => Hint::Heading {
                    odom_to_map_yaw: map_from_odom.yaw,
                    tol: self.cfg.carry_yaw_tol_rad,
                },
                LostCause::Fell => Hint::Pose {
                    map_from_odom,
                    xy_tol: self.cfg.fall_xy_tol_m,
                    yaw_tol: self.cfg.fall_yaw_tol_rad,
                },
                LostCause::Sat => Hint::Pose {
                    map_from_odom,
                    xy_tol: self.cfg.sat_xy_tol_m,
                    yaw_tol: self.cfg.sat_yaw_tol_rad,
                },
                LostCause::Boot | LostCause::Contradiction | LostCause::Bumped => Hint::None,
            };
            if self.keyframes.is_empty() {
                // Nothing mapped yet: there is nothing to be lost from. Start over wherever it
                // is put down.
                return;
            }
            // The searches to come match against the map: let it be the whole graph's best
            // estimate, not one whose old keyframes waited for the next full solve.
            if self.since_full > 0 {
                self.optimize();
            }
            self.loc = Loc::Lost { cause, hint };
            self.lost_keyframes = 0;
            self.events.push(Event::Lost { cause });
        }
    }

    fn add_node(&mut self, kf: Keyframe, pose: Pose2, island: u32, fixed: bool) -> usize {
        let id = self.graph.add_node(pose, fixed);
        debug_assert_eq!(id, self.keyframes.len());
        let mut kf = kf;
        kf.id = id as u32;
        self.keyframes.push(kf);
        self.island.push(island);
        self.path_at.push(self.builder_path);
        self.turn_at.push(self.builder_turn);
        self.walked_at.push(self.builder_walked);
        id
    }

    fn odometry_edge(&mut self, from: usize, to: usize) {
        let a = self.keyframes[from].odom;
        let b = self.keyframes[to].odom;
        let z = a.between(b);
        let path = (self.path_at[to] - self.path_at[from]).max(z.x.hypot(z.y));
        let turn = self.turn_at[to] - self.turn_at[from];
        let dt = (self.keyframes[to]
            .t_start_ns
            .saturating_sub(self.keyframes[from].t_end_ns)) as f64
            * 1e-9;
        let info = self.cfg.odometry.info(z, path, turn.max(z.yaw.abs()), dt);
        self.graph.add_edge(Edge {
            from,
            to,
            z,
            info,
            kind: EdgeKind::Odometry,
        });
    }

    /// Nodes of `island` near `at`, nearest first, excluding `skip`.
    fn nearby(
        &self,
        island: u32,
        at: Pose2,
        radius: f64,
        max: usize,
        skip: &dyn Fn(usize) -> bool,
    ) -> Vec<usize> {
        let mut v: Vec<(f64, usize)> = (0..self.keyframes.len())
            .filter(|&i| self.island[i] == island && !skip(i) && !self.keyframes[i].occ.is_empty())
            .map(|i| (self.graph.nodes[i].dist(at), i))
            .filter(|&(d, _)| d <= radius)
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        v.truncate(max);
        v.into_iter().map(|(_, i)| i).collect()
    }

    fn field_of(&self, nodes: &[usize]) -> Option<Field> {
        let set: Vec<(Pose2, &Keyframe)> = nodes
            .iter()
            .map(|&i| (self.graph.nodes[i], &self.keyframes[i]))
            .collect();
        Field::build(&self.cfg.field, &set, 0.5)
    }

    fn main_island(&self) -> u32 {
        self.island.first().copied().unwrap_or(0)
    }

    /// Place a finished keyframe.
    fn place(&mut self, kf: Keyframe) {
        let (frames, occ, free) = (kf.n_frames, kf.occ.len(), kf.free.len());
        let id = self.keyframes.len() as u32;
        match self.loc {
            Loc::Tracking { map_from_odom } => {
                if self.keyframes.is_empty() {
                    // The first stop ever: the map's origin.
                    let pose = map_from_odom.compose(kf.odom);
                    let n = self.add_node(kf, pose, 0, true);
                    self.chain = Some(n);
                    self.events.push(Event::Keyframe {
                        id,
                        frames,
                        occ,
                        free,
                        matched: None,
                    });
                    return;
                }
                self.track(kf, map_from_odom);
            }
            Loc::Lost { cause, hint } => self.search(kf, cause, hint),
        }
    }

    fn track(&mut self, kf: Keyframe, map_from_odom: Pose2) {
        let (frames, occ, free) = (kf.n_frames, kf.occ.len(), kf.free.len());
        let by_odometry = map_from_odom.compose(kf.odom);
        // How far a believed match may move the stop. On probation that is at least as far as a
        // join can be out by its own making — two stops' places agreeing to `agree_m` and a
        // search that steps 2° — or a right join a few degrees out is refused at every stop
        // after it (measured: four in a row wanting 6° with nine tenths of the scan on walls).
        let (mut limit_m, mut limit_rad) = (
            self.cfg.track_max_correction_m
                + self.cfg.track_correction_per_m * self.path_since_match,
            self.cfg.track_max_correction_rad,
        );
        if self.probation.is_some() {
            limit_m = limit_m.max(PROBATION_OUT_M);
            limit_rad = limit_rad.max(PROBATION_OUT_RAD);
        }
        // Where the walk filter had the robot when the stop began, if it is to be trusted.
        self.walk_next = WalkNext::Keep;
        let walked = self.walk_open.take().filter(|_| self.widen.is_none());
        let by_walk = walked.filter(|e| {
            let c = by_odometry.between(e.pose);
            c.x.hypot(c.y) <= self.cfg.walk.trust * limit_m
                && c.yaw.abs() <= self.cfg.walk.trust * limit_rad
        });
        if let Some(e) = walked {
            self.events.push(Event::Walked {
                moved: by_odometry.between(e.pose),
                spread_m: e.spread_m,
                spread_rad: e.spread_rad,
                scale: e.scale,
                used: by_walk.is_some(),
            });
            if by_walk.is_none() {
                self.walk_next = WalkNext::Loose;
            }
        }
        let predicted = by_walk.map_or(by_odometry, |e| e.pose);
        let main = self.main_island();

        // The map around the prediction, and where in it this stop fits. On probation after a
        // whole-map join, that is the map as it was before the join: the island's own stops sit
        // wherever the join put them and would agree with it, right or wrong.
        let on_trial = self.probation.map(|p| p.first);
        let local = self.nearby(
            main,
            predicted,
            self.cfg.local_radius_m,
            self.cfg.local_max_keyframes,
            &|i| on_trial.is_some_and(|first| i >= first),
        );
        // A window three odometry-σ wide since the last match that pinned each direction —
        // never narrower than a few times the precision a match can reach, or a flat direction
        // and a pinned one spread alike and the matcher cannot tell them apart.
        let noise = &self.cfg.odometry;
        let sxy =
            noise.base_xy_m + noise.along_per_m.max(noise.across_per_m) * self.path_since_match;
        let dt_yaw = if self.t_yaw_ns == 0 {
            0.0
        } else {
            kf.t_start_ns.saturating_sub(self.t_yaw_ns) as f64 * 1e-9
        };
        let syaw =
            noise.base_yaw_rad + noise.yaw_per_rad * self.turn_since_yaw + noise.yaw_per_s * dt_yaw;
        let (wxy, wyaw) = self.widen.take().unwrap_or((0.0, 0.0));
        let win = Window {
            center: predicted,
            half_xy: (3.0 * sxy)
                .clamp(self.cfg.track_min_xy_m, self.cfg.track_max_xy_m)
                .max(wxy),
            half_yaw: (3.0 * syaw)
                .clamp(self.cfg.track_min_yaw_rad, self.cfg.track_max_yaw_rad)
                .max(wyaw),
            step_yaw: 1f64.to_radians(),
        };
        let m = self
            .field_of(&local)
            .and_then(|f| match_local(&f, &kf, win, &self.cfg.matcher).map(|m| (m, f)));

        let good = m.as_ref().is_some_and(|(m, _)| {
            m.n_points >= self.cfg.min_match_points
                && m.known_frac >= self.cfg.min_known_frac
                && m.hit_frac >= self.cfg.min_hit_frac
                && m.conflict_frac <= self.cfg.max_conflict
                && m.rank > 0
                && {
                    let c = predicted.between(m.pose);
                    c.x.hypot(c.y) <= limit_m && c.yaw.abs() <= limit_rad
                }
        });
        let contradicts = m.as_ref().is_some_and(|(m, _)| {
            m.n_points >= self.cfg.min_match_points
                && m.known_frac >= self.cfg.contradiction_known_frac
                && (m.hit_frac < self.cfg.contradiction_hit_frac
                    || m.conflict_frac > 2.0 * self.cfg.max_conflict)
        });

        // Probation: each stop that is a different look from the last one counted bears the
        // join out (believed against the old map), tells against it (the old map knows the
        // place and wants the stop well away from where the join has it), or says neither.
        if let Some(mut p) = self.probation
            && self.apart_poses(p.last, kf.odom)
        {
            let against = m.as_ref().is_some_and(|(m, _)| {
                let c = predicted.between(m.pose);
                m.n_points >= self.cfg.min_match_points
                    && m.known_frac >= self.cfg.contradiction_known_frac
                    && (c.x.hypot(c.y) > PROBATION_OUT_M || c.yaw.abs() > PROBATION_OUT_RAD)
            });
            p.last = kf.odom;
            p.stops += 1;
            if good {
                p.believed += 1;
            } else if against {
                p.refused += 1;
            }
            self.probation = Some(p);
            if p.believed >= self.cfg.reloc_probation_stops {
                self.probation = None;
                self.refuted.clear();
                self.events.push(Event::RelocalizationConfirmed {
                    node: self.keyframes.len(),
                    stops: p.stops,
                });
            } else if p.refused >= self.cfg.reloc_probation_strikes.max(1)
                || p.stops >= self.cfg.reloc_probation_patience.max(1)
            {
                self.undo_join();
                self.walk_next = WalkNext::Loose;
                // Lost again: the stop held out as a suspect, if any, and this one carry the
                // island on.
                if let Some(prev) = self.suspect.take() {
                    self.search(prev, LostCause::Contradiction, self.hint());
                }
                self.search(kf, LostCause::Contradiction, self.hint());
                return;
            }
        }

        if contradicts {
            self.contradictions += 1;
            if self.contradictions >= 2 {
                // Two stops in a row disagree with the map: the pose is wrong, not the map.
                self.contradictions = 0;
                self.walk_next = WalkNext::Loose;
                self.last_pose = Some(predicted);
                if self.since_full > 0 {
                    self.optimize();
                }
                self.loc = Loc::Lost {
                    cause: LostCause::Contradiction,
                    hint: Hint::Pose {
                        map_from_odom,
                        xy_tol: 1.0,
                        yaw_tol: 0.3,
                    },
                };
                self.lost_keyframes = 0;
                self.chain = None;
                self.pending_loop = None;
                self.events.push(Event::Lost {
                    cause: LostCause::Contradiction,
                });
                // Both suspects start the island; neither touches the map.
                if let Some(prev) = self.suspect.take() {
                    self.search(prev, LostCause::Contradiction, self.hint());
                }
                self.search(kf, LostCause::Contradiction, self.hint());
                return;
            }
            self.suspect = Some(kf);
            return;
        }
        self.contradictions = 0;
        if let Some(prev) = self.suspect.take() {
            // One bad stop, then a good one: the first was a person in front of the sensor or a
            // moved chair. Keep it, chained, unmatched.
            let p = map_from_odom.compose(prev.odom);
            let n = self.add_node(prev, p, main, false);
            self.link(n);
            self.chain = Some(n);
        }

        let matched = m.as_ref().map(|(m, _)| MatchSummary {
            accepted: good,
            rank: m.rank,
            correction: predicted.between(m.pose),
            hit_frac: m.hit_frac,
            known_frac: m.known_frac,
            conflict_frac: m.conflict_frac,
            n_points: m.n_points,
            sigma: [
                m.cov[0][0].sqrt(),
                m.cov[1][1].sqrt(),
                m.cov[2][2].sqrt().to_degrees(),
            ],
        });
        // A believed stop at a place the map already has: its pose stays in the graph — the match
        // and the odometry through it, exactly as for any stop — but not its scan.
        let covered_by = match m.as_ref() {
            Some((mm, _))
                if good
                    && mm.rank == 3
                    && mm.hit_frac >= self.cfg.cover_min_hit_frac
                    && mm.conflict_frac <= self.cfg.cover_max_conflict =>
            {
                self.covering(main, mm.pose, &kf)
            }
            _ => None,
        };
        let mut kf = kf;
        if covered_by.is_some() {
            kf.occ.clear();
            kf.free.clear();
            kf.span_rad = 0.0;
        }
        // A stop whose match is not believed, where the map already has two views: its scan would
        // only be placed where odometry guesses. Odometry carries on past it.
        if !good
            && self.chain.is_some()
            && let Some(by) = self.covering(main, predicted, &kf)
        {
            self.events.push(Event::Covered {
                by,
                frames,
                matched,
            });
            return;
        }

        let before = self.chain;
        let node = self.add_node(kf, predicted, main, false);
        self.link(node);
        self.chain = Some(node);

        if let (true, Some((m, _))) = (good, m.as_ref()) {
            let r = local[0];
            let z = self.graph.nodes[r].between(m.pose);
            self.graph.add_edge(Edge {
                from: r,
                to: node,
                z,
                info: info_in_frame(&m.info, m.pose.yaw),
                kind: EdgeKind::Match,
            });
            self.note_pinned(&m.info, self.keyframes[node].t_end_ns);
            self.walk_next = WalkNext::Tight;
        } else if let (Some(e), Some(r)) = (by_walk, local.first().copied().or(before)) {
            // Not matched, or not believed: what the walk there saw holds the stop where the
            // filter put it, against the odometry that would have put it elsewhere.
            let c = &self.cfg.walk;
            let (sm, sr) = (e.spread_m.max(c.edge_m), e.spread_rad.max(c.edge_rad));
            let info = [
                [1.0 / (sm * sm), 0.0, 0.0],
                [0.0, 1.0 / (sm * sm), 0.0],
                [0.0, 0.0, 1.0 / (sr * sr)],
            ];
            self.graph.add_edge(Edge {
                from: r,
                to: node,
                z: self.graph.nodes[r].between(e.pose),
                info,
                kind: EdgeKind::Walk,
            });
        }
        match covered_by {
            Some(by) => self.events.push(Event::Covered {
                by,
                frames,
                matched,
            }),
            None => self.events.push(Event::Keyframe {
                id: node as u32,
                frames,
                occ,
                free,
                matched,
            }),
        }

        if covered_by.is_none() && self.try_loop(node, &local) {
            self.optimize();
        } else {
            self.optimize_near(node);
        }
        if let Loc::Tracking { .. } = self.loc {
            self.loc = Loc::Tracking {
                map_from_odom: self.graph.nodes[node].compose(self.keyframes[node].odom.inverse()),
            };
        }
    }

    /// Start the map over from `keep` (keyframes of one island, in order; none for an empty map),
    /// tracking from where the robot is. Island poses live in the odometry frame, so the new map's
    /// frame is the odometry frame.
    fn restart_with(&mut self, keep: &[usize]) {
        let dropped = self.keyframes.len() - keep.len();
        let mut new_of = vec![usize::MAX; self.keyframes.len()];
        for (k, &i) in keep.iter().enumerate() {
            new_of[i] = k;
        }
        let keyframes: Vec<Keyframe> = keep
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let mut kf = self.keyframes[i].clone();
                kf.id = k as u32;
                kf
            })
            .collect();
        let mut graph = Graph::default();
        for (k, &i) in keep.iter().enumerate() {
            graph.add_node(self.graph.nodes[i], k == 0);
        }
        for e in &self.graph.edges {
            if new_of[e.from] != usize::MAX && new_of[e.to] != usize::MAX {
                let mut e = e.clone();
                e.from = new_of[e.from];
                e.to = new_of[e.to];
                graph.add_edge(e);
            }
        }
        self.path_at = keep.iter().map(|&i| self.path_at[i]).collect();
        self.turn_at = keep.iter().map(|&i| self.turn_at[i]).collect();
        self.walked_at = keep.iter().map(|&i| self.walked_at[i]).collect();
        self.island = vec![0; keep.len()];
        self.next_island = 1;
        self.keyframes = keyframes;
        self.graph = graph;
        self.chain = self
            .chain
            .and_then(|c| (new_of[c] != usize::MAX).then_some(new_of[c]));
        self.suspect = None;
        self.pending_loop = None;
        self.pending_reloc.clear();
        self.probation = None;
        self.refuted.clear();
        self.contradictions = 0;
        self.lost_keyframes = 0;
        self.since_full = 0;
        self.loc = Loc::Tracking {
            map_from_odom: Pose2::IDENTITY,
        };
        self.events.push(Event::MapRestarted {
            dropped,
            kept: keep.len(),
        });
    }

    fn hint(&self) -> Hint {
        match self.loc {
            Loc::Lost { hint, .. } => hint,
            Loc::Tracking { .. } => Hint::None,
        }
    }

    /// The stop and the few before it in the same island, as one scan in its frame.
    fn composite(&self, node: usize) -> Keyframe {
        let isl = self.island[node];
        let base = self.graph.nodes[node];
        let others: Vec<(Pose2, &Keyframe)> = (0..node)
            .rev()
            .filter(|&i| self.island[i] == isl)
            .take(self.cfg.composite_keyframes.saturating_sub(1))
            .map(|i| (base.between(self.graph.nodes[i]), &self.keyframes[i]))
            .collect();
        self.keyframes[node].composite(&others)
    }

    fn wide_ok(&self, m: &MatchResult, margin: f64, span: f64, half_yaw: f64) -> bool {
        self.wide_refusal(m, margin, span, half_yaw).is_none()
    }

    /// The first gate a wide match fails, said with its numbers — `None` when it passes them all.
    fn wide_refusal(
        &self,
        m: &MatchResult,
        margin: f64,
        span: f64,
        half_yaw: f64,
    ) -> Option<String> {
        let c = &self.cfg;
        if span < c.wide_min_span_rad {
            return Some(format!(
                "the stops see too little: {:.0}° < {:.0}°",
                span.to_degrees(),
                c.wide_min_span_rad.to_degrees()
            ));
        }
        if m.n_points < c.min_match_points {
            return Some(format!(
                "too few obstacles: {} < {}",
                m.n_points, c.min_match_points
            ));
        }
        // Pinned in absolute terms. Measured on the ground-truth set: a whole-map search after a
        // carry found the right place to a few centimetres, and was refused because the scan
        // alone did not narrow the heading to 40 % of a ±30° window — a heading the gyro had kept.
        let (xy_vals, _) = crate::matcher::eigen_sym3([
            [m.cov[0][0], m.cov[0][1], 0.0],
            [m.cov[1][0], m.cov[1][1], 0.0],
            [0.0, 0.0, 0.0],
        ]);
        let sxy = xy_vals.iter().cloned().fold(0.0, f64::max).sqrt();
        if sxy > c.reloc_max_sigma_xy_m {
            return Some(format!("position not pinned: ±{:.0} cm", 100.0 * sxy));
        }
        let syaw = m.cov[2][2].sqrt();
        if syaw > c.reloc_max_sigma_yaw_rad && half_yaw > c.reloc_yaw_prior_rad {
            return Some(format!(
                "heading not pinned: ±{:.1}° in a ±{:.0}° window",
                syaw.to_degrees(),
                half_yaw.to_degrees()
            ));
        }
        if m.hit_frac < c.wide_min_hit_frac {
            return Some(format!(
                "fits poorly: {:.0}% on walls < {:.0}%",
                100.0 * m.hit_frac,
                100.0 * c.wide_min_hit_frac
            ));
        }
        if m.known_frac < c.min_known_frac {
            return Some(format!(
                "mostly off the map: {:.0}% known",
                100.0 * m.known_frac
            ));
        }
        if m.conflict_frac > c.max_conflict {
            return Some(format!(
                "contradicts seen floor: {:.0}%",
                100.0 * m.conflict_frac
            ));
        }
        if margin < c.wide_min_margin {
            return Some(format!(
                "ambiguous: margin {margin:.1} < {:.1}",
                c.wide_min_margin
            ));
        }
        None
    }

    fn agrees(&self, a: Pose2, b: Pose2) -> bool {
        a.dist(b) <= self.cfg.agree_m && wrap(a.yaw - b.yaw).abs() <= self.cfg.agree_rad
    }

    /// Whether two stops of one island are different looks at the place, as far as
    /// `reloc_apart_*` asks: far enough apart, or turned far enough from each other, by the
    /// odometry they share. Always, when neither is set.
    fn apart(&self, a: usize, b: usize) -> bool {
        self.apart_poses(self.keyframes[a].odom, self.keyframes[b].odom)
    }

    /// The same, for two odometry poses.
    fn apart_poses(&self, pa: Pose2, pb: Pose2) -> bool {
        let c = &self.cfg;
        if c.reloc_apart_m <= 0.0 && c.reloc_apart_rad <= 0.0 {
            return true;
        }
        (c.reloc_apart_m > 0.0 && pa.dist(pb) >= c.reloc_apart_m)
            || (c.reloc_apart_rad > 0.0 && wrap(pa.yaw - pb.yaw).abs() >= c.reloc_apart_rad)
    }

    /// Take a join that is on probation back out of the map: the island's nodes return to
    /// their own (odometry) frame as a piece of their own, every edge between them and the map
    /// goes, and the robot is lost. Where the join put the island is remembered, so the same
    /// answer is not taken twice. Nothing to do when no join is on probation.
    fn undo_join(&mut self) {
        let Some(p) = self.probation.take() else {
            return;
        };
        self.graph
            .edges
            .retain(|e| (e.from >= p.first) == (e.to >= p.first));
        for i in p.first..self.keyframes.len() {
            self.graph.nodes[i] = self.keyframes[i].odom;
            self.graph.fixed[i] = false;
        }
        self.pending_reloc.clear();
        self.pending_loop = None;
        self.contradictions = 0;
        self.refuted.push(p.implied);
        // Names the piece an island again, holds its oldest node, and says the robot is lost.
        self.repair_components();
        self.lost_keyframes = self.keyframes.len() - p.first;
        self.events.push(Event::RelocalizationUndone {
            node: self.keyframes.len().saturating_sub(1),
            stops: p.stops,
            believed: p.believed,
            refused: p.refused,
        });
    }

    /// True when it closed a loop.
    fn try_loop(&mut self, node: usize, local: &[usize]) -> bool {
        let main = self.main_island();
        let here = self.path_at[node];
        let min_gap = self.cfg.loop_min_path_m;
        let radius = (self.cfg.loop_base_m + self.cfg.loop_per_m * self.path_since_anchor)
            .min(self.cfg.loop_max_m);
        let predicted = self.graph.nodes[node];
        let far_back =
            |i: usize| here - self.path_at[i] < min_gap || i == node || local.contains(&i);
        let cands = self.nearby(main, predicted, radius + 1.5, 24, &far_back);
        if cands.is_empty() {
            self.pending_loop = None;
            return false;
        }
        let Some(field) = self.field_of(&cands) else {
            return false;
        };
        let scan = self.composite(node);
        let win = Window {
            center: predicted,
            half_xy: radius,
            half_yaw: self.cfg.loop_half_yaw_rad,
            step_yaw: 2f64.to_radians(),
        };
        let Some(w) = match_wide(&field, &scan, win, &self.cfg.matcher) else {
            return false;
        };
        if !self.wide_ok(&w.best, w.margin, scan.span_rad, self.cfg.loop_half_yaw_rad) {
            self.pending_loop = None;
            return false;
        }
        let implied = w.best.pose.compose(self.keyframes[node].odom.inverse());
        let ref_node = cands[0];
        let this = Pending {
            node,
            m: w.best,
            implied,
            ref_node,
        };
        match self.pending_loop.take() {
            Some(prev) if self.agrees(prev.implied, implied) => {
                for p in [&prev, &this] {
                    let z = self.graph.nodes[p.ref_node].between(p.m.pose);
                    self.graph.add_edge(Edge {
                        from: p.ref_node,
                        to: p.node,
                        z,
                        info: info_in_frame(&p.m.info, p.m.pose.yaw),
                        kind: EdgeKind::Loop,
                    });
                }
                self.path_since_anchor = 0.0;
                self.events.push(Event::LoopClosed {
                    from: ref_node,
                    to: node,
                    correction: self.graph.nodes[node].between(this.m.pose),
                });
                true
            }
            _ => {
                self.pending_loop = Some(this);
                false
            }
        }
    }

    /// Re-solve the whole graph.
    fn optimize(&mut self) {
        self.since_full = 0;
        self.optimize_from(0);
    }

    /// Re-solve the newest keyframes up to `node`, holding the rest — or the whole graph, when
    /// it has not been for `full_optimize_every` stops.
    fn optimize_near(&mut self, node: usize) {
        self.since_full += 1;
        if self.since_full >= self.cfg.full_optimize_every {
            self.optimize();
            return;
        }
        let k = self.cfg.local_optimize_keyframes.max(1);
        self.optimize_from((node + 1).saturating_sub(k));
    }

    /// Optimize the nodes from `first` on.
    fn optimize_from(&mut self, first: usize) {
        let Some(r) = self.graph.optimize_only(&self.cfg.graph, |i| i >= first) else {
            return;
        };
        if r.outliers.is_empty() {
            return;
        }
        for &i in r.outliers.iter().rev() {
            let e = self.graph.edges.remove(i);
            self.events.push(Event::EdgeRejected {
                kind: e.kind,
                from: e.from,
                to: e.to,
            });
        }
        self.repair_components();
        self.graph.optimize_only(&self.cfg.graph, |i| i >= first);
    }

    /// Chain a new node to the last one by odometry, if the chain is unbroken.
    fn link(&mut self, node: usize) {
        if let Some(c) = self.chain {
            self.odometry_edge(c, node);
        }
    }

    /// Restart each direction's uncertainty that a match pinned: both translation directions for
    /// the position, the heading for the yaw.
    fn note_pinned(&mut self, info: &Mat3, t_end_ns: u64) {
        let (xy_vals, _) = crate::matcher::eigen_sym3([
            [info[0][0], info[0][1], 0.0],
            [info[1][0], info[1][1], 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let pinned_xy = 1.0 / (2.0 * self.cfg.track_min_xy_m / 3.0).powi(2);
        if xy_vals[0].min(xy_vals[1]) > pinned_xy {
            self.path_since_match = 0.0;
        }
        if info[2][2] > 1.0 / (self.cfg.track_min_yaw_rad / 3.0).powi(2) {
            self.turn_since_yaw = 0.0;
            self.t_yaw_ns = t_end_ns;
        }
    }

    /// The map keyframe that already covers a stop matched at `at`, if one does: it stood close,
    /// facing the same way, and saw at least about as much.
    fn covering(&self, main: u32, at: Pose2, kf: &Keyframe) -> Option<usize> {
        let mut by: Vec<(f64, usize)> = (0..self.keyframes.len())
            .filter(|&i| self.island[i] == main && !self.keyframes[i].occ.is_empty())
            .filter(|&i| {
                let p = self.graph.nodes[i];
                let k = &self.keyframes[i];
                p.dist(at) <= self.cfg.cover_xy_m
                    && wrap(p.yaw - at.yaw).abs() <= self.cfg.cover_yaw_rad
                    && k.span_rad >= 0.8 * kf.span_rad
                    && k.occ.len() >= kf.occ.len() / 2
            })
            .map(|i| (self.graph.nodes[i].dist(at), i))
            .collect();
        if by.len() < self.cfg.cover_min_keyframes.max(1) {
            return None;
        }
        // They must have seen about as much as this stop (a fifth less is scan-to-scan noise): a
        // stop that sees clearly more than the map has there is kept.
        let seen: usize = by
            .iter()
            .map(|&(_, i)| self.keyframes[i].occ.len())
            .max()
            .unwrap_or(0);
        if 5 * seen < 4 * kf.occ.len() {
            return None;
        }
        by.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(by[0].1)
    }

    /// After edges are removed, make every connected piece of the graph an island with its own
    /// fixed node again. A piece with no fixed node has no position — the solver's system is
    /// singular there — and a piece no longer connected to node 0 is no longer the map. If the
    /// robot's own chain fell off the map, it is lost.
    fn repair_components(&mut self) {
        let n = self.keyframes.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for e in &self.graph.edges {
            let (a, b) = (root(&mut parent, e.from), root(&mut parent, e.to));
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        }
        let main_root = root(&mut parent, 0);
        let main = self.main_island();
        let mut seen: Vec<Option<u32>> = vec![None; n];
        for i in 0..n {
            let r = root(&mut parent, i);
            if r == main_root {
                if self.island[i] != main {
                    self.island[i] = main;
                }
                continue;
            }
            let isl = match seen[r] {
                Some(isl) => isl,
                None => {
                    let isl = if self.island[r] == main {
                        let isl = self.next_island;
                        self.next_island += 1;
                        isl
                    } else {
                        self.island[r]
                    };
                    seen[r] = Some(isl);
                    // The piece's oldest node holds it still.
                    self.graph.fixed[r] = true;
                    isl
                }
            };
            self.island[i] = isl;
        }
        if let (Some(c), Loc::Tracking { .. }) = (self.chain, self.loc)
            && self.island[c] != main
        {
            self.loc = Loc::Lost {
                cause: LostCause::Contradiction,
                hint: Hint::None,
            };
            self.lost_keyframes = 0;
            self.events.push(Event::Lost {
                cause: LostCause::Contradiction,
            });
        }
    }

    /// A stop while lost: add it to the island, then look for the island in the map.
    fn search(&mut self, kf: Keyframe, cause: LostCause, hint: Hint) {
        if self.counts().0 < self.cfg.min_map_keyframes {
            // Too little mapped to be recognised: start over here, this stop first. Decided at
            // the first stop while lost, not when it went lost — a bump puts it back on track.
            self.restart_with(&[]);
            self.place(kf);
            return;
        }
        let (frames, occ, free) = (kf.n_frames, kf.occ.len(), kf.free.len());
        let isl = match self.chain {
            Some(c) => self.island[c],
            None => {
                let i = self.next_island;
                self.next_island += 1;
                i
            }
        };
        // Island poses live in the island's own frame, which is the odometry frame.
        let pose = kf.odom;
        let first_of_island = self.chain.is_none();
        let node = self.add_node(kf, pose, isl, first_of_island);
        if let Some(c) = self.chain {
            self.odometry_edge(c, node);
        }
        self.chain = Some(node);
        self.lost_keyframes += 1;
        let in_island = self.island.iter().filter(|&&i| i == isl).count();
        if in_island >= self.cfg.island_takeover_keyframes && in_island >= 2 * self.counts().0 {
            // Somewhere the map does not know, for long enough: this is the map now.
            let keep: Vec<usize> = (0..self.keyframes.len())
                .filter(|&i| self.island[i] == isl)
                .collect();
            self.restart_with(&keep);
            self.events.push(Event::Keyframe {
                id: self.chain.expect("the island's newest node") as u32,
                frames,
                occ,
                free,
                matched: None,
            });
            return;
        }
        self.events.push(Event::Keyframe {
            id: node as u32,
            frames,
            occ,
            free,
            matched: None,
        });

        let main = self.main_island();
        let scan = self.composite(node);
        let odom = self.keyframes[node].odom;
        // Where to look, from the hint.
        let all: Vec<usize> = (0..self.keyframes.len())
            .filter(|&i| self.island[i] == main && !self.keyframes[i].occ.is_empty())
            .collect();
        if all.is_empty() {
            return;
        }
        // A nearby hint is tried first, and when that stop refuses it, the whole map at the
        // hint's heading on the same stop: a robot sat down and carried across the room lost
        // two stops to nearby searches before (measured on the ground-truth kidnaps), and the
        // island's next pick-up ended it before the wide search confirmed. After
        // `local_search_keyframes` stops the nearby try is dropped.
        let hints = match hint {
            Hint::Pose { map_from_odom, .. } => {
                let wide = Hint::Heading {
                    odom_to_map_yaw: map_from_odom.yaw,
                    tol: self.cfg.fallback_yaw_tol_rad,
                };
                if self.lost_keyframes > self.cfg.local_search_keyframes {
                    vec![wide]
                } else {
                    vec![hint, wide]
                }
            }
            h => vec![h],
        };
        for h in hints {
            if self.search_once(node, isl, cause, h, &scan, odom, main, &all) {
                break;
            }
        }
    }

    /// One search of the map for `node`'s scan under one hint. True when it produced a candidate
    /// (or joined the map), false when it found nothing or a gate refused it.
    #[allow(clippy::too_many_arguments)]
    fn search_once(
        &mut self,
        node: usize,
        isl: u32,
        cause: LostCause,
        hint: Hint,
        scan: &Keyframe,
        odom: Pose2,
        main: u32,
        all: &[usize],
    ) -> bool {
        let scope = match hint {
            Hint::Pose { .. } => "nearby",
            Hint::Parked { .. } if self.lost_keyframes == 1 => "parked",
            Hint::Heading { .. } => "heading",
            _ => "anywhere",
        };
        let (center, half_xy, half_yaw, nodes) = match hint {
            Hint::Pose {
                map_from_odom,
                xy_tol,
                yaw_tol,
            } => {
                let c = map_from_odom.compose(odom);
                (
                    c,
                    xy_tol,
                    yaw_tol,
                    self.nearby(main, c, xy_tol + self.cfg.local_radius_m, 32, &|_| false),
                )
            }
            Hint::Parked {
                pose,
                xy_tol,
                yaw_tol,
            } if self.lost_keyframes == 1 => (
                pose,
                xy_tol,
                yaw_tol,
                self.nearby(main, pose, xy_tol + self.cfg.local_radius_m, 32, &|_| false),
            ),
            Hint::Heading {
                odom_to_map_yaw,
                tol,
            } => {
                let (c, half) = self.map_extent(all);
                (
                    Pose2::new(c[0], c[1], wrap(odom.yaw + odom_to_map_yaw)),
                    half,
                    tol,
                    all.to_vec(),
                )
            }
            Hint::Parked { .. } | Hint::None => {
                let (c, half) = self.map_extent(all);
                (
                    Pose2::new(c[0], c[1], 0.0),
                    half,
                    std::f64::consts::PI,
                    all.to_vec(),
                )
            }
        };
        let searched = |found: Option<Pose2>, outcome: String| Event::Searched {
            node,
            scope,
            half_xy,
            half_yaw,
            found,
            outcome,
        };
        let Some(field) = self.field_of(&nodes) else {
            self.events
                .push(searched(None, "no mapped obstacles near the hint".into()));
            return false;
        };
        let win = Window {
            center,
            half_xy,
            half_yaw,
            step_yaw: 2f64.to_radians(),
        };
        let Some(w) = match_wide(&field, scan, win, &self.cfg.matcher) else {
            self.events
                .push(searched(None, "this stop saw no obstacles".into()));
            return false;
        };
        // The hypotheses this stop offers. A clear answer is one. An answer refused only for
        // ambiguity is the best place and its rivals within the margin that pass every other
        // gate: the stop cannot choose, but a later stop that agrees with exactly one of them
        // can. (Measured on the ground-truth session: right answers refused as ambiguous at two
        // stops in a row, 30 s of being lost that their agreement would have ended.)
        let span = scan.span_rad;
        let refusal = self.wide_refusal(&w.best, w.margin, span, half_yaw);
        let mut hyps: Vec<MatchResult> = Vec::new();
        if refusal.is_none() {
            hyps.push(w.best.clone());
        } else if self
            .wide_refusal(&w.best, f64::INFINITY, span, half_yaw)
            .is_none()
        {
            hyps.push(w.best.clone());
            for (margin, r) in &w.rivals {
                if *margin < self.cfg.wide_min_margin
                    && self
                        .wide_refusal(r, f64::INFINITY, span, half_yaw)
                        .is_none()
                {
                    hyps.push(r.clone());
                }
            }
        }
        if hyps.is_empty() {
            let why = refusal.unwrap_or_default();
            self.events
                .push(searched(Some(w.best.pose), format!("refused — {why}")));
            // An undecided stop is not evidence against the candidates before it: they stay for
            // a later stop to confirm. A carry still clears them — the island ends there.
            // A parked hint only holds for the first stop after boot; fall back to the whole map.
            if let (Hint::Parked { .. }, LostCause::Boot) = (hint, cause) {
                self.loc = Loc::Lost {
                    cause,
                    hint: Hint::None,
                };
            }
            return false;
        }
        let offered = hyps.len();
        let these: Vec<Pending> = hyps
            .into_iter()
            .map(|m| Pending {
                node,
                implied: m.pose.compose(odom.inverse()),
                ref_node: self.nearby(main, m.pose, f64::INFINITY, 1, &|_| false)[0],
                m,
            })
            // Not where this island was joined before and the join undone.
            .filter(|p| !self.refuted.iter().any(|r| self.agrees(*r, p.implied)))
            .collect();
        if these.is_empty() {
            self.events.push(searched(
                Some(w.best.pose),
                format!(
                    "refused — {} it was joined at before, and the stops after did not bear it out",
                    if offered == 1 { "the place" } else { "places" }
                ),
            ));
            return false;
        }
        let found = Some(these[0].m.pose);
        // A search of the whole map asks for more agreement than one around a known place.
        let wide = matches!(scope, "anywhere" | "heading");
        let need = if wide {
            self.cfg.reloc_confirm_stops.max(2)
        } else {
            2
        };
        // Candidates from another island describe another odometry frame: drop them.
        self.pending_reloc.retain(|p| self.island[p.node] == isl);
        // For each of this stop's hypotheses, the earlier stops that back it, newest first:
        // they agree, and each is a different look from this stop and from the others.
        let mut backing: Vec<Vec<usize>> = vec![Vec::new(); these.len()];
        // An earlier stop that agrees but was made from this same place: one look, seen twice.
        let mut same_place = false;
        for (h, this) in these.iter().enumerate() {
            for (i, p) in self.pending_reloc.iter().enumerate().rev() {
                if p.node == node || !self.agrees(p.implied, this.implied) {
                    continue;
                }
                if !self.apart(p.node, node) {
                    same_place = true;
                } else if backing[h].iter().all(|&j| {
                    let other = self.pending_reloc[j].node;
                    other != p.node && self.apart(other, p.node)
                }) {
                    backing[h].push(i);
                }
            }
        }
        let hs: Vec<usize> = (0..these.len())
            .filter(|&h| !backing[h].is_empty())
            .collect();
        if hs.len() == 1 && backing[hs[0]].len() + 1 >= need {
            let h = hs[0];
            let newest = self.pending_reloc[backing[h][0]].node;
            // Out of the pending list highest index first, so the others stay where they are;
            // then oldest first for the join.
            let mut take = backing[h].clone();
            take.sort_unstable_by(|a, b| b.cmp(a));
            let mut matches: Vec<Pending> = take
                .into_iter()
                .map(|i| self.pending_reloc.remove(i))
                .collect();
            matches.reverse();
            let this = these.into_iter().nth(h).unwrap();
            let implied = this.implied;
            self.pending_reloc.clear();
            self.events.push(searched(
                Some(this.m.pose),
                if matches.len() == 1 {
                    format!(
                        "agrees with the stop {} back — joining the map",
                        node.saturating_sub(newest)
                    )
                } else {
                    format!(
                        "agrees with {} earlier stops — joining the map",
                        matches.len()
                    )
                },
            ));
            matches.push(this);
            self.join(isl, implied, &matches, wide);
        } else {
            let k = these.len();
            let margin = w.margin;
            let outcome = if hs.len() > 1 {
                format!(
                    "{} of its {k} places agree with earlier stops — still ambiguous",
                    hs.len()
                )
            } else if hs.len() == 1 {
                let have = backing[hs[0]].len() + 1;
                format!(
                    "{have} stops agree — {} more must before the map is joined",
                    need - have
                )
            } else if k > 1 {
                format!(
                    "ambiguous between {k} places (margin {margin:.1}) — a later stop must pick one"
                )
            } else if same_place {
                format!(
                    "candidate (margin {margin:.1}), as from this same place before — a stop somewhere else must agree"
                )
            } else {
                format!("candidate (margin {margin:.1}) — a later stop must agree")
            };
            self.events.push(searched(found, outcome));
            self.pending_reloc.extend(these);
            // Keep the hypotheses of the last few stops.
            let mut nodes: Vec<usize> = self.pending_reloc.iter().map(|p| p.node).collect();
            nodes.dedup();
            if nodes.len() > self.cfg.reloc_candidates {
                let oldest = nodes[nodes.len() - self.cfg.reloc_candidates];
                self.pending_reloc.retain(|p| p.node >= oldest);
            }
        }
        true
    }

    fn map_extent(&self, nodes: &[usize]) -> ([f64; 2], f64) {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for &i in nodes {
            let p = self.graph.nodes[i];
            lo = [lo[0].min(p.x), lo[1].min(p.y)];
            hi = [hi[0].max(p.x), hi[1].max(p.y)];
        }
        let half = 0.5 * (hi[0] - lo[0]).max(hi[1] - lo[1]) + 1.0;
        ([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])], half)
    }

    /// Attach an island to the map: move its nodes into the map frame, link the matched stops,
    /// and resume tracking from its newest stop.
    fn join(&mut self, isl: u32, map_from_island: Pose2, matches: &[Pending], wide: bool) {
        let main = self.main_island();
        let first = (0..self.keyframes.len())
            .find(|&i| self.island[i] == isl)
            .unwrap_or(0);
        for i in 0..self.keyframes.len() {
            if self.island[i] == isl {
                self.island[i] = main;
                self.graph.nodes[i] = map_from_island.compose(self.graph.nodes[i]);
                self.graph.fixed[i] = false;
            }
        }
        for p in matches {
            let z = self.graph.nodes[p.ref_node].between(p.m.pose);
            self.graph.add_edge(Edge {
                from: p.ref_node,
                to: p.node,
                z,
                info: info_in_frame(&p.m.info, p.m.pose.yaw),
                kind: EdgeKind::Relocalize,
            });
        }
        let node = matches.last().expect("two matches").node;
        self.optimize();
        if self.island[node] != main {
            // The optimized map refused the match edges: not relocalized after all. The island
            // is an island again, and an island's poses are its odometry's.
            let back = self.island[node];
            for i in first..self.keyframes.len() {
                if self.island[i] == back {
                    self.graph.nodes[i] = self.keyframes[i].odom;
                }
            }
            return;
        }
        let pose = self.graph.nodes[node];
        self.loc = Loc::Tracking {
            map_from_odom: pose.compose(self.keyframes[node].odom.inverse()),
        };
        // A join made on a search of the whole map is borne out by what comes after, or undone.
        self.probation = (wide && self.cfg.reloc_probation_stops > 0).then(|| Probation {
            first,
            implied: map_from_island,
            last: self.keyframes[node].odom,
            stops: 0,
            believed: 0,
            refused: 0,
        });
        self.path_since_match = 0.0;
        self.turn_since_yaw = 0.0;
        self.t_yaw_ns = self.keyframes[node].t_end_ns;
        self.path_since_anchor = 0.0;
        self.events.push(Event::Relocalized {
            node,
            pose,
            after_keyframes: self.lost_keyframes,
        });
        self.lost_keyframes = 0;
    }
}
