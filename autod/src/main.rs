//! `autod` — the autonomous brain, as an intent client.
//!
//! `docs/design/autonomous.md` is the design. In one paragraph: while `robotd`'s autonomy switch
//! is on (`robot.state.autonomous` — `[autonomous] enabled` at boot, `robot.autonomous` or an NFC
//! tag after), this stands the robot up with no pad, then reads `robot.state` and the head ToF and
//! sends ordinary intents, driven by a state machine (`brain.rs`) and an obstacle model
//! (`obstacle.rs`). It switches laser tracking and autonomous soccer on and off as the brain
//! wants, and stands aside while `robotd` drives the dot or the ball. It steps aside entirely
//! whenever `robot.state.move.source` says the pad is driving. Switched off, it touches nothing.
//!
//! Like `padd`, it holds no privileged access: it is a socket client in group `robot`, and the
//! deadman stops the robot within `[safety] deadman_ms` of this process dying.
//!
//! Three connections:
//!
//! - **commands** to `robotd`, answered requests and notifications, used by the tick loop alone;
//! - **state** from `robotd`, a `robot.subscribe` stream read by a thread of its own;
//! - **depth** from `tofd`, a `tof.stream` read by another, retried while `tofd` is down.
//!   A duck with no depth never advances: the brain only walks a path it has seen.
//!
//! A broken connection to `robotd` ends the process and systemd starts it again, as with `padd`.

mod brain;
mod getup;
mod map;
mod obstacle;
mod plan;
mod sight;
mod things;
mod voice;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::Parser;
use duck_ipc_proto as proto;

#[derive(Parser, Debug)]
#[command(name = "autod", about = "The robot's own brain", version)]
struct Args {
    /// `robotd`'s socket.
    #[arg(long, default_value = proto::socket::ROBOT)]
    socket: PathBuf,

    /// `tofd`'s socket.
    #[arg(long, default_value = proto::socket::TOF)]
    tof_socket: PathBuf,

    /// `mapd`'s socket. No `mapd`, or one not mapping, and the brain walks on odometry alone.
    #[arg(long, default_value = proto::socket::MAP)]
    map_socket: PathBuf,

    /// The robot's configuration, for `[pad_drive]`'s speeds.
    #[arg(long, default_value = robotd_params::DEFAULT_PATH)]
    config: PathBuf,

    /// Where "the robot was stood up on this boot" is remembered: the unit's `StateDirectory`.
    #[arg(long, default_value = "/var/lib/autod")]
    state_dir: PathBuf,

    /// Brain ticks per second. The control rate: a target sent faster is never read.
    #[arg(long, default_value_t = 50, value_parser = clap::value_parser!(u32).range(1..=200))]
    hz: u32,

    /// Never pose the body: no Stretch, Ruffle or Dance, and no `robot.pose` at all. For a robot
    /// whose standing network was not trained to take a body pose.
    #[arg(long)]
    no_body_pose: bool,

    /// Never go looking for the ball: autonomous soccer is not switched on.
    #[arg(long)]
    no_ball: bool,

    /// Never chase a laser dot: laser tracking is kept off.
    #[arg(long)]
    no_laser: bool,

    /// Survey (stand and sweep the head) wherever the duck comes to a stand somewhere new, not
    /// only at a goal it reached. For a mapper that believes a stop only with the wide view.
    #[arg(long)]
    survey_every_stop: bool,

    /// Lost in the map, turn this far (radians, by odometry) between two surveys, always the same
    /// way round. 0 is the turn as shipped. For a mapper that wants the stop confirming a place
    /// turned at least so far from the first (`mapd --set reloc_apart_rad`): give it some margin.
    #[arg(long, default_value_t = 0.0, value_parser = parse_turn)]
    lost_turn_rad: f64,

    /// Stopped by an obstacle, turn until the way ahead reads clear (or right round once), with
    /// the head looking ahead, and walk on that way. As shipped the turn lasts a second or two
    /// whatever is ahead at the end of it. For a room where a wall is never far.
    #[arg(long)]
    turn_until_clear: bool,

    /// Walk to goals by a route over the map's grid, round what the map knows is in the way, to
    /// floor it has seen clear; the brain's own straight-line goals only when there is no map or
    /// no route. The grid is then fetched finer and more often.
    #[arg(long)]
    plan_routes: bool,

    /// Never sit down for a nap. For a robot whose map loses it at every sit.
    #[arg(long)]
    no_nap: bool,

    /// Inside this distance of an obstacle, from the beak, slow down and steer away (metres).
    #[arg(long, default_value_t = obstacle::REACT_M, value_parser = parse_gap)]
    react_m: f64,

    /// Inside this distance of an obstacle, from the beak, stop and turn (metres). Under
    /// `--react-m`.
    #[arg(long, default_value_t = obstacle::STOP_M, value_parser = parse_gap)]
    stop_m: f64,

    /// Seconds of full speed at every start from standing, whatever is ahead. 0 for a gait that
    /// starts walking at a low command.
    #[arg(long, default_value_t = brain::START_KICK_S, value_parser = parse_kick)]
    start_kick_s: f64,

    /// Take as floor what the mapper takes as floor: the sensor 3° further down than the head's
    /// kinematics say, its distance along the optical axis, and a margin that grows with range.
    /// For a robot that stops for the floor ahead of it.
    #[arg(long)]
    floor_like_mapper: bool,

    /// With `--floor-like-mapper`: metres added to the height of a near return before it is
    /// judged, for a robot whose floor does not read at zero. Dukki's reads 0.02 low, so anything
    /// under 5 or 6 cm was floor to it.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    floor_offset_m: f64,

    /// How near the sensor, metres along the floor, a return must be for `--floor-offset-m`;
    /// it fades out over the next 0.1 m. Further off the floor reads too loosely to raise.
    #[arg(long, default_value_t = 0.35)]
    floor_offset_within_m: f64,

    /// Judge what is floor by the plane each depth frame shows, and call a near return an
    /// obstacle once it stands this many metres out of that plane; 0 is off. For a robot whose
    /// head does not always point where its joints say, so that no one `--floor-offset-m` suits
    /// it: the plane tilts and sinks with the head, and a low thing still stands out of it. A
    /// frame with no clean floor in it is judged as without this.
    #[arg(long, default_value_t = 0.0)]
    floor_plane_m: f64,

    /// With `--floor-plane-m`: how near the sensor, metres along the floor, "near" is.
    #[arg(long, default_value_t = obstacle::PLANE_WITHIN_M)]
    floor_plane_within_m: f64,

    /// With `--floor-plane-m`: the plane judges returns out to this, metres along the floor.
    #[arg(long, default_value_t = obstacle::PLANE_REACH_M)]
    floor_plane_reach_m: f64,

    /// With `--floor-plane-m`: past the near distance a return must stand this much further out
    /// of the plane per metre.
    #[arg(long, default_value_t = obstacle::PLANE_FAR_PER_M)]
    floor_plane_far_per_m: f64,

    /// Judge what is floor by the kinematics as the robot itself corrects them, and call a near
    /// return an obstacle once it stands this many metres above that floor; 0 is off. The
    /// correction is measured as the robot goes: which way is up to the depth sensor from the
    /// head's own IMU (`tofd`'s `head_imu.stream`), against the trunk's IMU and the head's
    /// joints; and how far the floor is from the sensor's own floor returns. Needs
    /// `--head-imu-mount`. Until both are measured, and whenever the head IMU is not heard
    /// from, a frame is judged as without this.
    #[arg(long, default_value_t = 0.0)]
    floor_derived_m: f64,

    /// With `--floor-derived-m`: how near the sensor, metres along the floor, "near" is.
    #[arg(long, default_value_t = obstacle::PLANE_WITHIN_M)]
    floor_derived_within_m: f64,

    /// With `--floor-derived-m`: past the near distance a return must stand this much higher
    /// per metre.
    #[arg(long, default_value_t = obstacle::PLANE_FAR_PER_M)]
    floor_derived_far_per_m: f64,

    /// With `--floor-derived-m`: a frame's own measure of the floor's distance is taken for that
    /// frame when it is within this of the slow one, metres; 0 is the slow one always. Keep it
    /// under `--floor-derived-m`.
    #[arg(long, default_value_t = obstacle::DERIVED_FRAME_M)]
    floor_derived_frame_m: f64,

    /// The head IMU's axes in the depth sensor's, a quaternion `w,x,y,z`: it turns the IMU's
    /// "up" into the sensor's frame as the kinematics have it. This robot's own, from its
    /// recordings (the floor's normal against the IMU's up, at rest over open floor).
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    head_imu_mount: Option<Vec<f64>>,

    /// The sensor statuses whose range may be an obstacle, comma separated. As shipped,
    /// 4,5,6,9,10,12,13; `5,9` is what ST calls valid. The floor and what counts as looked at
    /// are read as before.
    #[arg(long, value_delimiter = ',')]
    hit_statuses: Option<Vec<u8>>,

    /// A range the sensor gives a sigma above this, millimetres, is not an obstacle. 0 is no
    /// limit. Needs a `tofd` that reports sigma (its `quality` feature); without it, no limit.
    /// For a robot that stops for returns off the floor it is looking along.
    #[arg(long, default_value_t = 0.0, value_parser = parse_sigma)]
    hit_max_sigma_mm: f64,

    /// Pair each depth frame with the robot as it was this many milliseconds before the frame's
    /// stamp. A frame is a measurement over the tens of milliseconds before it is read out; a
    /// robot that nods as it steps reads the floor centimetres high when the two are paired at
    /// the stamp.
    #[arg(long, default_value_t = 0.0, value_parser = parse_lag)]
    frame_lag_ms: f64,

    /// How often, from 0 to 1, a walk or the survey after it is followed straight away by
    /// another walk, before the brain's own pick of what to do next. 0 is the brain as shipped.
    #[arg(long, default_value_t = 0.0, value_parser = parse_share)]
    keen: f64,

    /// On clear ground, walk at no less than this share (0 to 1) of the top speed, however
    /// tired. 0 is the brain as shipped: 60 to 100 % of the top speed, less a third as its
    /// energy runs down. For a robot that never naps, whose energy stays low for good.
    #[arg(long, default_value_t = 0.0, value_parser = parse_share)]
    pace: f64,

    /// Make a turn towards the next goal walking, on a circle, where the map has seen the
    /// floor it crosses clear and nothing is near ahead. As shipped every turn of more than
    /// 40° is made on the spot. Needs the map (`--plan-routes` fetches it fine enough).
    #[arg(long)]
    walk_turns: bool,

    /// Forget the map each time somebody switches the duck on: every outing starts a map of
    /// its own from where the duck stands, and nothing a wrong map remembers (a wall that was
    /// a door, an edge marked where the floor is whole) is carried into it. Not when the
    /// switch is already on as this process starts, which is a restart in the middle of an
    /// outing or `[autonomous] enabled` at boot. As shipped the map is kept until somebody
    /// wipes it (`robotctl map wipe`).
    #[arg(long)]
    fresh_map: bool,

    /// Stop where the floor is missing: a beam that should reach the floor within 0.6 m and
    /// comes back with nothing, or from more than this many metres under the floor. 0 is the
    /// gate as shipped, to which the top of a stair is clear floor. Where a drop stops the duck
    /// is kept off for the rest of the session.
    #[arg(long, default_value_t = 0.0, value_parser = parse_drop)]
    drop_m: f64,

    /// Say what the brain is about on this Unix socket: to whoever connects, a line of JSON
    /// four times a second (its state, where it is going and by what route, what stopped it,
    /// what the gate has in front of it). For watching, nothing is read from it. The unit has
    /// `/run/autod` to put it in.
    #[arg(long)]
    status_socket: Option<PathBuf>,

    /// Say things: where the brain has a word for what is happening (the floor ending, being
    /// lost, a hand on its head), `sayd` is asked for one of that occasion's phrases. While it
    /// talks `sayd` has the beak, and the quacks wait. For a robot with `sayd`; as shipped the
    /// duck quacks and has no words.
    #[arg(long)]
    speak: bool,

    /// `sayd`'s socket, for `--speak`; or `thinkd`'s (`/run/thinkd/think.sock`), which answers
    /// the same requests with words a language model writes and has `sayd` say them.
    #[arg(long, default_value = "/run/sayd/say.sock")]
    say_socket: PathBuf,

    /// How much the duck has to say (`--speak`): the chance of each of the brain's remarks is
    /// multiplied by this and the waits between them divided by it. 1 is the brain as written.
    #[arg(long, default_value_t = 1.0)]
    talk: f64,

    /// The longest the duck goes without a word, seconds (`--speak`): after a silence of this
    /// to twice this it says something about nothing in particular (the `musing` phrases).
    /// 0: it speaks only when there is an occasion.
    #[arg(long, default_value_t = 0.0)]
    muse_s: f64,

    /// Say what the camera sees: `mediad` is asked to look with its `things` detector, and a
    /// thing found in two looks running gets a word (`sayd`'s `saw` phrases, a dog's own where
    /// the phrase file has them). Needs `--speak`, and a robot whose `mediad` runs the `things`
    /// detector; where it does not, the duck sees nothing and says so once in the journal.
    #[arg(long, requires = "speak")]
    see: bool,

    /// `mediad`'s socket, for `--see`.
    #[arg(long, default_value = "/run/mediad/media.sock")]
    media_socket: PathBuf,

    /// Remember where the things the camera names are: each is put on the map (by the foot of
    /// its box on the floor, or the wall the map has behind it), kept from session to session in
    /// the state directory, and listed on the status socket for the dashboard's map. A thing
    /// met again where it was, or a dog somewhere new, gets a word of its own.
    #[arg(long, requires = "see")]
    remember: bool,

    /// How long before a look is heard its picture was taken, milliseconds (`--remember`): the
    /// camera's own delay and the detector's. The head is where it was then, not where it is now.
    #[arg(long, default_value_t = 150.0)]
    see_lag_ms: f64,

    /// Walk up to the people and pets the camera finds and greet them: a word on setting off
    /// (`sayd`'s `approach` phrases), a walk to `--greet-m` short of where the memory of things
    /// has them, by a route over the map where it shows one, and a greeting there (`greet`),
    /// looking up at a person. Somebody who is gone by then gets `missed`. Only while the map
    /// knows where the duck is, and from no further than three metres.
    #[arg(long, requires = "remember")]
    greet: bool,

    /// Whom to greet (`--greet`): the detector's names for them.
    #[arg(long, value_delimiter = ',', default_value = "person,cat,dog")]
    greet_things: Vec<String>,

    /// How far from somebody the duck stops to greet them, metres (`--greet`).
    #[arg(long, default_value_t = brain::Options::default().greet_m)]
    greet_m: f64,

    /// The same kind of friend is not walked up to again for this long, seconds (`--greet`):
    /// a person greeted is left alone for a while, though a cat may still get its turn.
    #[arg(long, default_value_t = 180.0)]
    greet_again_s: f64,

    /// The least score the detector must have given somebody before the duck walks up to them
    /// (`--greet`); they must also have been found in three looks.
    #[arg(long, default_value_t = 0.6)]
    greet_score: f32,

    /// Looks a second asked of `mediad` (`--see`).
    #[arg(long, default_value_t = sight::Options::default().hz)]
    see_hz: f64,

    /// Looks running a thing must be found in before it is spoken of (`--see`). 1 speaks of
    /// whatever one look finds, the things that are not there with it.
    #[arg(long, default_value_t = sight::Options::default().looks)]
    see_looks: u32,

    /// The least score a finding needs before it is spoken of (`--see`).
    #[arg(long, default_value_t = sight::Options::default().min_score)]
    see_score: f32,

    /// The least time before the same thing is spoken of again, seconds (`--see`).
    #[arg(long, default_value_t = sight::Options::default().again_s)]
    see_again_s: f64,

    /// The least time between two remarks on what is seen, and after any other remark, seconds
    /// (`--see`).
    #[arg(long, default_value_t = sight::Options::default().gap_s)]
    see_gap_s: f64,
}

/// The newest status line, for `--status-socket`.
static STATUS: Mutex<String> = Mutex::new(String::new());
const STATUS_EVERY: Duration = Duration::from_millis(250);

fn publish(line: String) {
    *STATUS.lock().unwrap_or_else(|p| p.into_inner()) = line;
}

/// Serve the status: every connection is sent the newest line four times a second until it
/// hangs up. A socket that cannot be made is logged and done without.
fn serve_status(path: PathBuf) {
    let _ = std::fs::remove_file(&path);
    let listener = match std::os::unix::net::UnixListener::bind(&path) {
        Ok(l) => l,
        Err(e) => {
            tracing::warn!(path = %path.display(), "no status socket: {e}");
            return;
        }
    };
    // Whoever may talk to the robot may watch its brain.
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o666));
    }
    std::thread::spawn(move || {
        for mut client in listener.incoming().flatten() {
            std::thread::spawn(move || {
                loop {
                    let mut line = STATUS.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    line.push('\n');
                    if client.write_all(line.as_bytes()).is_err() {
                        return;
                    }
                    std::thread::sleep(STATUS_EVERY);
                }
            });
        }
    });
}

/// How far under the floor a return is no longer the floor: off, or 5 to 50 cm.
fn parse_drop(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if v == 0.0 || (0.05..=0.5).contains(&v) => Ok(v),
        _ => Err("0, or a depth from 0.05 to 0.5 m".into()),
    }
}

/// A sigma limit: off, or up to a few centimetres.
fn parse_sigma(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if (0.0..=50.0).contains(&v) => Ok(v),
        _ => Err("a sigma from 0 (no limit) to 50 mm".into()),
    }
}

/// A frame's lag behind its stamp: none, or up to a few frames.
fn parse_lag(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if (0.0..=200.0).contains(&v) => Ok(v),
        _ => Err("a lag from 0 to 200 ms".into()),
    }
}

/// A share: 0 to 1.
fn parse_share(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if (0.0..=1.0).contains(&v) => Ok(v),
        _ => Err("a share from 0 to 1".into()),
    }
}

/// A distance from the beak to an obstacle: a few centimetres to a metre.
fn parse_gap(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if (0.02..=1.0).contains(&v) => Ok(v),
        Ok(v) => Err(format!("{v} is not between 0.02 and 1 m")),
        Err(e) => Err(e.to_string()),
    }
}

fn parse_kick(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if (0.0..=2.0).contains(&v) => Ok(v),
        Ok(v) => Err(format!("{v} is not between 0 and 2 s")),
        Err(e) => Err(e.to_string()),
    }
}

/// A turn between surveys: zero for none asked, or up to a whole turn.
fn parse_turn(raw: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(v) if (0.0..=std::f64::consts::TAU).contains(&v) => Ok(v),
        Ok(v) => Err(format!("{v} is not between 0 and a whole turn (6.28)")),
        Err(e) => Err(e.to_string()),
    }
}

/// The pad's twist must have been gone this long before the brain takes back over: a pad that is
/// still being driven heartbeats every 100 ms, and this rides over a radio hiccup.
const PAD_GRACE: Duration = Duration::from_secs(1);

/// The duck's own sounds come back through its microphone. A noise or a voice heard within this
/// long after the brain asked for a sound is its own, and is dropped — it must never answer itself.
const SELF_AUDIO: Duration = Duration::from_millis(1500);

/// How long to wait at boot for the robot to come up after `robot.enable`.
const STAND_UP: Duration = Duration::from_secs(20);

/// After a fall, what `autod` is doing about the get-up — `getup.rs` decides, this acts.
enum Recovery {
    Idle,
    /// The policy is working the robot upright; `since` is when the watch started.
    Watching {
        g: getup::Getup,
        since: Instant,
    },
    /// The policy cut by `autod`, the robot settling into its init pose until `until`.
    Cut {
        g: getup::Getup,
        since: Instant,
        until: Instant,
    },
}

/// A laser or soccer switch `robotd` did not take is asked again after this, not every tick.
const SWITCH_RETRY: Duration = Duration::from_secs(3);

/// `map.stream` says something four times a second; silence this long is no map.
const MAP_STALE: Duration = Duration::from_secs(2);
/// A map pose is paired with the odometry sample nearest its `t_ns`, if one is this close.
const MAP_PAIR_NS: u64 = 60_000_000;
/// How often the grid is fetched while the map knows where the robot is. A few milliseconds of
/// `mapd`'s time and tens of kilobytes; the room does not change faster than this.
const GRID_EVERY: Duration = Duration::from_secs(20);
/// The grid's cell size for the brain: goals are judged at 15 cm from a wall, so finer buys
/// nothing.
const GRID_RES_M: f64 = 0.1;
/// Planning routes, the grid is the way through the room, not a hint about it: finer, because at
/// 10 cm a wall shares its cell with the floor in front of it and is outvoted wherever more stops
/// saw the floor than the wall (on Dukki's first map, whole walls); and fresher, because every
/// stop adds floor to walk to.
const PLAN_GRID_EVERY: Duration = Duration::from_secs(3);
const PLAN_GRID_RES_M: f64 = 0.05;
/// How often the novelty grid is written to the state directory, while it is in the map's frame.
const VISITS_EVERY: Duration = Duration::from_secs(60);
/// How long what the memory made of a sighting stays the word for it.
const MET_FRESH: Duration = Duration::from_secs(5);
/// A word about a visit waits this long for the duck to finish what it is saying.
const HELD_FOR: Duration = Duration::from_secs(4);

fn main() -> std::process::ExitCode {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    duck_ipc_proto::log_startup_identity!("autod");

    let params = match robotd_params::Params::load(&args.config, false) {
        Ok(params) => params,
        Err(e) => {
            // The same file `robotd` refuses to start on, so there is no robot to drive either.
            tracing::error!(error = %e, "cannot read the configuration");
            return std::process::ExitCode::FAILURE;
        }
    };
    match run(&args, &params) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!(error = %e, "lost robotd");
            std::process::ExitCode::FAILURE
        }
    }
}

/// What the state thread last saw, and what the depth thread has made of the room.
#[derive(Default)]
struct Shared {
    history: obstacle::History,
    model: obstacle::Model,
    latest: Option<Latest>,
    /// The state stream ended: `robotd` is gone.
    lost: bool,
    /// The session is over (the duck was switched off): every stream thread hangs up.
    ended: bool,
    /// What `mapd` last said, and when.
    map: Option<(brain::MapFix, Instant)>,
    /// Stops in `mapd`'s map, as it last said.
    map_keyframes: Option<u32>,
    /// The newest grid, and a counter bumped with each, so the loop hands each one over once.
    grid: Option<(Arc<map::Grid>, u64)>,
}

/// The fields of a `robot.state` frame the tick loop reads.
#[derive(Debug, Clone)]
struct Latest {
    sample: obstacle::Sample,
    policy: String,
    fallen: bool,
    source: Option<String>,
    deadman: bool,
    hearing: Option<proto::HearingState>,
    /// `robotd`'s autonomy switch: whether this process should be doing anything at all.
    autonomous: bool,
    laser: brain::Laser,
    ball: brain::Ball,
    /// Soccer mode is on at all — by hand or playing by itself.
    soccer_mode: bool,
    /// When this `robotd` started, whole seconds of `CLOCK_MONOTONIC`: which `robotd` it is. A new
    /// one comes up with the robot limp, which nobody chose.
    robotd_started_s: i64,
}

/// What the robot has, from the subscribe ack.
#[derive(Debug, Clone, Copy)]
struct Abilities {
    ground_pick: bool,
    sit_stand: bool,
    /// The robot speaks v60: `robot.head` takes `alpha`.
    head_alpha: bool,
}

fn run(args: &Args, params: &robotd_params::Params) -> std::io::Result<()> {
    publish(r#"{"on":false}"#.into());
    if let Some(path) = args.status_socket.clone() {
        serve_status(path);
    }
    let mut commands = UnixStream::connect(&args.socket)?;
    let mut next_id = 1u64;

    let hello = proto::Call::Hello(proto::HelloParams {
        api_version: proto::API_VERSION,
        client: Some("autod".to_owned()),
    });
    let api = request(&mut commands, &mut next_id, &hello)?
        .and_then(|r| r.result_as::<proto::HelloResult>().ok())
        .map_or(0, |h| h.api_version);
    if api < 60 {
        // Logged and served, never refused: this robot cannot say who is driving, so the brain
        // cannot see a pad take over. Updating moves every daemon together.
        tracing::warn!(
            api,
            "robotd predates v60 — the pad's takeover is invisible to the brain on this robot"
        );
    }

    // `--floor-derived-m` is nothing without the mount it reads the head IMU through.
    let derived_mount = if args.floor_derived_m > 0.0 {
        match args.head_imu_mount.as_deref() {
            Some(&[w, x, y, z]) if (w * w + x * x + y * y + z * z).sqrt() > 0.5 => {
                Some(kinematics::Quat::new(w, x, y, z).normalized())
            }
            _ => {
                return Err(std::io::Error::other(
                    "--floor-derived-m needs --head-imu-mount w,x,y,z",
                ));
            }
        }
    } else {
        None
    };

    // Off, this process holds one connection and asks one question a second — no state stream,
    // no depth, no map: a duck nobody switched on pays nothing for the brain it is not using. On,
    // a session opens all three, and closes them when the duck is switched off again.
    let mut at_start = true;
    loop {
        let on_at_start = wait_until_on(&mut commands, &mut next_id)?;
        let first_sight = at_start && on_at_start;
        at_start = false;
        if args.fresh_map && !on_at_start {
            match wipe_map(&args.map_socket) {
                Ok(stops) => tracing::info!(
                    stops,
                    "switched on — the map is forgotten, and a new one starts here"
                ),
                Err(e) => tracing::warn!(
                    error = %e,
                    "the map could not be wiped — carrying on with the one there is"
                ),
            }
        }

        let shared = Arc::new(Mutex::new(Shared::default()));
        {
            let mut shared = shared.lock().unwrap_or_else(|p| p.into_inner());
            if args.floor_like_mapper {
                shared.model.floor = Some(obstacle::FloorRule {
                    offset_m: args.floor_offset_m,
                    offset_within_m: args.floor_offset_within_m,
                    ..obstacle::FloorRule::mapper()
                });
            }
            if args.floor_plane_m > 0.0 {
                shared.model.plane = Some(obstacle::PlaneRule {
                    above_m: args.floor_plane_m,
                    within_m: args.floor_plane_within_m,
                    reach_m: args.floor_plane_reach_m,
                    far_per_m: args.floor_plane_far_per_m,
                });
            }
            if let Some(mount) = derived_mount {
                shared.model.derived = Some(obstacle::DerivedRule {
                    above_m: args.floor_derived_m,
                    within_m: args.floor_derived_within_m,
                    far_per_m: args.floor_derived_far_per_m,
                    mount,
                    frame_m: args.floor_derived_frame_m,
                });
            }
            if args.drop_m > 0.0 {
                shared.model.drops = Some(obstacle::DropRule::new(args.drop_m));
            }
            if args.hit_statuses.is_some() || args.hit_max_sigma_mm > 0.0 {
                shared.model.quality = Some(obstacle::Quality {
                    statuses: args
                        .hit_statuses
                        .clone()
                        .unwrap_or_else(|| obstacle::TRUSTED.to_vec()),
                    max_sigma_mm: args.hit_max_sigma_mm,
                    min_signal_kcps: 0.0,
                });
            }
        }
        let abilities = subscribe(&args.socket, &shared, api >= 60)?;
        tracing::warn!(?abilities, "autonomous — the duck is on its own");
        spawn_depth(
            args.tof_socket.clone(),
            Arc::clone(&shared),
            Duration::from_secs_f64(args.frame_lag_ms / 1000.0),
        );
        if derived_mount.is_some() {
            spawn_head_imu(args.tof_socket.clone(), Arc::clone(&shared));
        }
        let (grid_res, grid_every) = if args.plan_routes {
            (PLAN_GRID_RES_M, PLAN_GRID_EVERY)
        } else {
            (GRID_RES_M, GRID_EVERY)
        };
        spawn_map(
            args.map_socket.clone(),
            Arc::clone(&shared),
            grid_res,
            grid_every,
        );
        let result = drive(
            args,
            params,
            &mut commands,
            &mut next_id,
            &shared,
            abilities,
            first_sight,
        );
        shared.lock().unwrap_or_else(|p| p.into_inner()).ended = true;
        publish(r#"{"on":false}"#.into());
        result?;
    }
}

/// How often a switched-off `autod` asks whether it has been switched on.
const OFF_POLL: Duration = Duration::from_secs(1);

/// Wait, asking `robot.mode` once a second, until the duck on its own is switched on. Says
/// whether it already was at the first ask — the switch on at boot, or under a restart, rather
/// than somebody switching it on now (§2 treats the two differently).
fn wait_until_on(commands: &mut UnixStream, next_id: &mut u64) -> std::io::Result<bool> {
    let mut first = true;
    loop {
        let on = request(commands, next_id, &proto::Call::RobotMode)?
            .and_then(|r| r.result_as::<proto::ModeResult>().ok())
            .is_some_and(|m| m.autonomous);
        if on {
            return Ok(first);
        }
        if first {
            tracing::info!(
                "the duck on its own is off — idle (robotctl autonomous on, or an \
                 autonomous_mode tag, switches it on)"
            );
        }
        first = false;
        std::thread::sleep(OFF_POLL);
    }
}

fn ended(shared: &Mutex<Shared>) -> bool {
    shared.lock().map(|s| s.ended).unwrap_or(true)
}

/// A line from a stream that may go quiet, or `None` once the session has ended. A read timeout
/// is only a chance to look at `ended`.
fn next_line(
    reader: &mut BufReader<UnixStream>,
    raw: &mut String,
    shared: &Mutex<Shared>,
) -> std::io::Result<Option<usize>> {
    loop {
        if ended(shared) {
            return Ok(None);
        }
        raw.clear();
        match reader.read_line(raw) {
            Ok(n) => return Ok(Some(n)),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(e) => return Err(e),
        }
    }
}

/// How long a stream read waits before looking at whether the session has ended.
const READ_WAKE: Duration = Duration::from_secs(1);

/// Open the state stream, and read it on a thread of its own from then on.
fn subscribe(
    socket: &Path,
    shared: &Arc<Mutex<Shared>>,
    head_alpha: bool,
) -> std::io::Result<Abilities> {
    let mut stream = UnixStream::connect(socket)?;
    let call = proto::Request::call(
        proto::Id::Number(1),
        &proto::Call::RobotSubscribe(proto::SubscribeParams { hz: None }),
    );
    let mut line = serde_json::to_vec(&call)?;
    line.push(b'\n');
    stream.write_all(&line)?;
    let mut reader = BufReader::new(stream);
    // The ack is the first line that is not a notification; a state frame can beat it.
    let ack = loop {
        let mut raw = String::new();
        if reader.read_line(&mut raw)? == 0 {
            return Err(std::io::Error::other("robotd closed the state stream"));
        }
        if let Ok(response) = serde_json::from_str::<proto::Response>(&raw)
            && response.id.is_some()
        {
            break response.result_as::<proto::SubscribeResult>().ok();
        }
    };
    let abilities = match ack {
        Some(ack) => Abilities {
            ground_pick: ack.ground_pick.is_some(),
            sit_stand: ack.sitstand.is_some(),
            head_alpha,
        },
        None => Abilities {
            ground_pick: false,
            sit_stand: false,
            head_alpha,
        },
    };

    let shared = Arc::clone(shared);
    std::thread::spawn(move || {
        let mut raw = String::new();
        loop {
            raw.clear();
            match reader.read_line(&mut raw) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            if ended(&shared) {
                return;
            }
            let Ok(request) = serde_json::from_str::<proto::Request>(&raw) else {
                continue;
            };
            let Some(state) = request.as_state() else {
                continue;
            };
            let latest = Latest {
                sample: obstacle::Sample::of(&state),
                policy: state.policy,
                fallen: state.safety.fallen,
                source: state.movement.source,
                deadman: state.movement.limited_by.iter().any(|l| l == "deadman"),
                hearing: state.hearing,
                autonomous: state.autonomous,
                laser: brain::Laser {
                    on: state.laser.is_some(),
                    dot: state.laser.as_ref().is_some_and(|l| l.target_m.is_some()),
                },
                ball: state.soccer.as_ref().filter(|s| s.autonomous).map_or_else(
                    brain::Ball::default,
                    |s| brain::Ball {
                        on: true,
                        seen: s.target_m.is_some(),
                        kicks: s.kicks,
                    },
                ),
                soccer_mode: state.soccer.is_some(),
                robotd_started_s: (state.t_ns as f64 / 1e9 - state.t).round() as i64,
            };
            let mut shared = shared.lock().unwrap_or_else(|p| p.into_inner());
            shared.history.push(latest.sample);
            shared.latest = Some(latest);
        }
        shared.lock().unwrap_or_else(|p| p.into_inner()).lost = true;
    });
    Ok(abilities)
}

/// Read depth frames into the obstacle model, forever. `tofd` being down is not fatal — the duck
/// simply stops advancing, because the path is never observed — and it is retried.
fn spawn_depth(socket: PathBuf, shared: Arc<Mutex<Shared>>, lag: Duration) {
    std::thread::spawn(move || {
        let mut warned = false;
        while !ended(&shared) {
            if let Err(e) = depth(&socket, &shared, lag) {
                if !warned {
                    tracing::warn!(
                        error = %e, socket = %socket.display(),
                        "no depth frames — the duck will look around but not walk until they come"
                    );
                    warned = true;
                }
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    });
}

fn depth(socket: &Path, shared: &Mutex<Shared>, lag: Duration) -> std::io::Result<()> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(READ_WAKE))?;
    let call = proto::Request::call(proto::Id::Number(1), &proto::Call::TofStream);
    let mut line = serde_json::to_vec(&call)?;
    line.push(b'\n');
    stream.write_all(&line)?;
    let mut reader = BufReader::new(stream);
    let mut raw = String::new();
    let mut announced = false;
    loop {
        match next_line(&mut reader, &mut raw, shared)? {
            None => return Ok(()),
            Some(0) => return Err(std::io::Error::other("tofd closed the depth stream")),
            Some(_) => {}
        }
        let Ok(request) = serde_json::from_str::<proto::Request>(&raw) else {
            // The ack, or a refusal: a sensor that is unavailable says so here.
            if let Ok(response) = serde_json::from_str::<proto::Response>(&raw)
                && let Ok(ack) = response.result_as::<proto::TofStreamResult>()
                && !ack.accepted
            {
                return Err(std::io::Error::other(format!(
                    "tofd refused the stream: {}",
                    ack.unavailable.unwrap_or_default()
                )));
            }
            continue;
        };
        let Some(frame) = request.as_tof_frame() else {
            continue;
        };
        if !announced {
            tracing::info!("depth frames arriving — obstacle avoidance on");
            announced = true;
        }
        let mut shared = shared.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(at) = shared
            .history
            .nearest(frame.t_ns.saturating_sub(lag.as_nanos() as u64))
        {
            shared.model.observe(&frame, &at);
        }
    }
}

/// Read the head IMU into the obstacle model, forever, for `--floor-derived-m`. Without it the
/// gate judges the floor as it does without that flag, so `tofd` being down, or a head with no
/// IMU, costs the correction and nothing else; it is retried.
fn spawn_head_imu(socket: PathBuf, shared: Arc<Mutex<Shared>>) {
    std::thread::spawn(move || {
        let mut warned = false;
        while !ended(&shared) {
            if let Err(e) = head_imu(&socket, &shared) {
                if !warned {
                    tracing::warn!(
                        error = %e, socket = %socket.display(),
                        "no head IMU — the floor is judged without its correction until it comes"
                    );
                    warned = true;
                }
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    });
}

/// How often what the floor correction has measured goes to the log.
const DERIVED_LOG_EVERY: Duration = Duration::from_secs(30);

fn head_imu(socket: &Path, shared: &Mutex<Shared>) -> std::io::Result<()> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(READ_WAKE))?;
    let call = proto::Request::call(proto::Id::Number(1), &proto::Call::HeadImuStream);
    let mut line = serde_json::to_vec(&call)?;
    line.push(b'\n');
    stream.write_all(&line)?;
    let mut reader = BufReader::new(stream);
    let mut raw = String::new();
    let mut logged: Option<Instant> = None;
    loop {
        match next_line(&mut reader, &mut raw, shared)? {
            None => return Ok(()),
            Some(0) => return Err(std::io::Error::other("tofd closed the head IMU stream")),
            Some(_) => {}
        }
        let Ok(request) = serde_json::from_str::<proto::Request>(&raw) else {
            // The ack: a head with no IMU says so here.
            if let Ok(response) = serde_json::from_str::<proto::Response>(&raw)
                && let Ok(ack) = response.result_as::<proto::HeadImuStreamResult>()
                && (!ack.accepted || ack.sensor.is_none())
            {
                return Err(std::io::Error::other(format!(
                    "tofd has no head IMU: {}",
                    ack.unavailable.unwrap_or_default()
                )));
            }
            continue;
        };
        let Some(frame) = request.as_head_imu_frame() else {
            continue;
        };
        let mut shared = shared.lock().unwrap_or_else(|p| p.into_inner());
        shared.model.head_imu(obstacle::HeadImu::of(&frame));
        if logged.is_none_or(|at| at.elapsed() >= DERIVED_LOG_EVERY)
            && let Some((tilt_deg, down_deg, height_m)) = shared.model.derived_floor()
        {
            tracing::info!(
                tilt_deg = format!("{tilt_deg:.1}"),
                down_deg = format!("{down_deg:+.1}"),
                height_mm = format!("{:+.0}", height_m * 1000.0),
                "the floor as measured: the depth sensor against where the joints put it"
            );
            logged = Some(Instant::now());
        }
    }
}

/// Ask `mapd` to forget its map (`--fresh-map`). Says how many stops it had.
fn wipe_map(socket: &Path) -> std::io::Result<u32> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let answer = request(&mut stream, &mut 1, &proto::Call::MapWipe)?
        .ok_or_else(|| std::io::Error::other("mapd's answer could not be read"))?;
    if let Some(error) = answer.error {
        return Err(std::io::Error::other(error.message));
    }
    let wiped: proto::MapWipeResult = answer.result_as().map_err(std::io::Error::other)?;
    Ok(wiped.keyframes)
}

/// Read `map.stream` into what the brain needs, forever, reconnecting while `mapd` is away; and
/// fetch the grid every [`GRID_EVERY`] while the map knows where the robot is.
fn spawn_map(socket: PathBuf, shared: Arc<Mutex<Shared>>, grid_res: f64, grid_every: Duration) {
    let stream_socket = socket.clone();
    let stream_shared = Arc::clone(&shared);
    std::thread::spawn(move || {
        let mut warned = false;
        while !ended(&stream_shared) {
            if let Err(e) = map_stream(&stream_socket, &stream_shared)
                && !warned
            {
                tracing::info!(error = %e, "no map — walking on odometry alone");
                warned = true;
            }
            std::thread::sleep(Duration::from_secs(5));
        }
    });
    std::thread::spawn(move || {
        let mut seq = 0u64;
        loop {
            std::thread::sleep(grid_every);
            if ended(&shared) {
                return;
            }
            let known = shared
                .lock()
                .map(|s| matches!(s.map, Some((brain::MapFix::Known(_), _))))
                .unwrap_or(false);
            if !known {
                continue;
            }
            match fetch_grid(&socket, grid_res) {
                Ok(Some(grid)) => {
                    seq += 1;
                    if let Ok(mut s) = shared.lock() {
                        s.grid = Some((Arc::new(grid), seq));
                    }
                }
                Ok(None) => {}
                Err(e) => tracing::debug!(error = %e, "no grid from mapd"),
            }
        }
    });
}

fn map_stream(socket: &Path, shared: &Mutex<Shared>) -> std::io::Result<()> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(READ_WAKE))?;
    stream.write_all(&line_of(&proto::Request::call(
        proto::Id::Number(1),
        &proto::Call::MapStream,
    ))?)?;
    let mut reader = BufReader::new(stream);
    let mut raw = String::new();
    loop {
        let read = next_line(&mut reader, &mut raw, shared)?;
        if read.is_none() {
            return Ok(());
        }
        if read == Some(0) {
            if let Ok(mut s) = shared.lock() {
                s.map = None;
            }
            return Err(std::io::Error::other("mapd closed the map stream"));
        }
        let Some(state) = serde_json::from_str::<proto::Request>(&raw)
            .ok()
            .and_then(|r| r.as_map_state())
        else {
            continue;
        };
        let mut s = shared.lock().unwrap_or_else(|p| p.into_inner());
        s.map_keyframes = Some(state.keyframes);
        let fix = match (state.pose, state.lost) {
            (Some(pose), _) => {
                // Paired with the odometry of the same instant; a pose that cannot be paired is
                // skipped rather than paired with the wrong one — the next comes in 250 ms.
                match s
                    .history
                    .nearest(state.t_ns)
                    .filter(|o| o.t_ns.abs_diff(state.t_ns) <= MAP_PAIR_NS)
                {
                    Some(odom) => {
                        brain::MapFix::Known(map::offset([pose.x, pose.y, pose.yaw], odom.pose))
                    }
                    None => continue,
                }
            }
            // A nearby search: the robot is most likely where it was.
            (None, Some(why)) if matches!(why.as_str(), "sat" | "bumped") => brain::MapFix::Unsure,
            (None, Some(_)) => brain::MapFix::Lost,
            // Neither a pose nor a reason: `mapd` is not mapping.
            (None, None) => brain::MapFix::Off,
        };
        s.map = Some((fix, Instant::now()));
    }
}

fn fetch_grid(socket: &Path, res_m: f64) -> std::io::Result<Option<map::Grid>> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut next_id = 1;
    let call = proto::Call::MapGrid(proto::MapGridParams { res_m: Some(res_m) });
    Ok(request(&mut stream, &mut next_id, &call)?
        .and_then(|r| r.result_as::<proto::MapGridResult>().ok())
        .and_then(|g| map::Grid::of(&g)))
}

/// The novelty grid as it is kept on disk: map-frame cells, and when it was written.
#[derive(serde::Serialize, serde::Deserialize)]
struct SavedVisits {
    saved_at: u64,
    cells: Vec<(i32, i32, f32)>,
}

fn unix_now_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn save_things(path: &Path, saved: &things::Saved) {
    let tmp = path.with_extension("tmp");
    let result = serde_json::to_vec(saved)
        .map_err(std::io::Error::other)
        .and_then(|bytes| std::fs::write(&tmp, bytes))
        .and_then(|()| std::fs::rename(&tmp, path));
    if let Err(e) = result {
        tracing::debug!(error = %e, path = %path.display(), "things not saved");
    }
}

fn load_things(path: &Path) -> Option<things::Saved> {
    let bytes = std::fs::read(path).ok()?;
    match serde_json::from_slice(&bytes) {
        Ok(saved) => Some(saved),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "unreadable things — starting afresh");
            None
        }
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn save_visits(path: &Path, visits: Vec<((i32, i32), f32)>) {
    let saved = SavedVisits {
        saved_at: unix_now(),
        cells: visits.into_iter().map(|((i, j), w)| (i, j, w)).collect(),
    };
    let tmp = path.with_extension("tmp");
    let result = serde_json::to_vec(&saved)
        .map_err(std::io::Error::other)
        .and_then(|bytes| std::fs::write(&tmp, bytes))
        .and_then(|()| std::fs::rename(&tmp, path));
    if let Err(e) = result {
        tracing::debug!(error = %e, path = %path.display(), "visits not saved");
    }
}

/// The novelty grid from an earlier run, faded by the time since — the same 3 % per 30 s the brain
/// fades it by while running, so a place visited yesterday is new again.
fn load_visits(path: &Path) -> Vec<((i32, i32), f32)> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    let Ok(saved) = serde_json::from_slice::<SavedVisits>(&bytes) else {
        tracing::warn!(path = %path.display(), "unreadable visits — starting afresh");
        return Vec::new();
    };
    let fade = 0.97f32.powf(unix_now().saturating_sub(saved.saved_at) as f32 / 30.0);
    saved
        .cells
        .into_iter()
        .map(|(i, j, w)| ((i, j), w * fade))
        .filter(|(_, w)| *w > 0.05)
        .collect()
}

fn latest(shared: &Mutex<Shared>) -> (Option<Latest>, bool) {
    let shared = shared.lock().unwrap_or_else(|p| p.into_inner());
    (shared.latest.clone(), shared.lost)
}

/// Driving labels: the policy is on and the robot is the brain's to move.
fn standing(policy: &str) -> bool {
    matches!(policy, "walk" | "stand")
}

/// Parked on the sitstand network. The loop labels a robot sat down by `sit_toggle` `sit` for as
/// long as it stays down (`rise` is the way back up, and busy); `seated` is the same network as the
/// driving state names it. Head and mouth stay live while seated, which is what the nap animates.
fn seated(policy: &str) -> bool {
    matches!(policy, "sit" | "seated")
}

/// Not driving at all: limp, homing, or the policy is off. The brain sends nothing — it never
/// re-enables what somebody else disabled.
fn off(policy: &str) -> bool {
    matches!(policy, "held" | "homing" | "limp_fall" | "limp_pose")
}

/// This boot's identity, from the kernel. `None` off Linux, where every start is a first one.
fn boot_id() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .ok()
        .map(|id| id.trim().to_owned())
}

/// Which `robotd` stood the robot up: the boot, and when that `robotd` started on it.
fn instance(boot: &str, robotd_started_s: i64) -> String {
    format!("{boot} {robotd_started_s}")
}

/// Whether the marker says this very `robotd`, on this boot, was already stood up. A `robotd` that
/// restarted since (an update) came back limp by itself, so it is not the same one: the robot did
/// not stop because somebody stopped it. A marker from before `robotd` was part of it matches
/// nothing, which stands up once.
fn stood_up_on(marker: &Path, boot: Option<&str>, robotd_started_s: i64) -> bool {
    let (Ok(recorded), Some(boot)) = (std::fs::read_to_string(marker), boot) else {
        return false;
    };
    let mut parts = recorded.split_whitespace();
    let same_boot = parts.next() == Some(boot);
    // Two seconds of slack: `t` and `t_ns` are read a few microseconds apart, and rounding.
    let same_robotd = parts
        .next()
        .and_then(|s| s.parse::<i64>().ok())
        .is_some_and(|s| s.abs_diff(robotd_started_s) <= 2);
    same_boot && same_robotd
}

/// Stand the robot up: `robot.enable`, then wait until it is driving. `Ok(false)` when
/// `robotd` would not.
fn stand_up(
    commands: &mut UnixStream,
    next_id: &mut u64,
    shared: &Mutex<Shared>,
    policy: &str,
) -> std::io::Result<bool> {
    if !off(policy) {
        return Ok(true);
    }
    tracing::warn!("standing up — no pad needed (robot.enable)");
    let call = proto::Call::RobotEnable(proto::EnableParams {
        on: true,
        toggle: false,
    });
    let accepted = request(commands, next_id, &call)?
        .and_then(|r| r.result_as::<proto::IntentResult>().ok())
        .is_some_and(|r| r.accepted);
    if !accepted {
        return Ok(false);
    }
    let deadline = Instant::now() + STAND_UP;
    while Instant::now() < deadline {
        let (state, lost) = latest(shared);
        if lost {
            return Err(std::io::Error::other("robotd closed the state stream"));
        }
        if state.as_ref().is_some_and(|s| !off(&s.policy)) {
            break;
        }
        // Switched off while it was coming up: stop waiting, the loop takes it from there.
        if state.is_some_and(|s| !s.autonomous) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(true)
}

/// The duck on its own was just switched on. Stands the robot up — except the first time this
/// process sees the switch on, with the same `robotd` it already stood the robot up with: that is
/// this unit alone restarting (a crash), and somebody may have stopped the robot since. A `robotd`
/// that restarted (an update restarts both) came back limp on its own, and is stood up again.
/// `docs/design/autonomous.md` §2.
fn switched_on(
    commands: &mut UnixStream,
    next_id: &mut u64,
    shared: &Mutex<Shared>,
    state_dir: &Path,
    state: &Latest,
    first_sight: bool,
) -> std::io::Result<()> {
    let marker = state_dir.join("started");
    let boot = boot_id();
    if first_sight && stood_up_on(&marker, boot.as_deref(), state.robotd_started_s) {
        tracing::warn!(
            policy = %state.policy,
            "already stood up with this robotd — leaving the policy as it is (Start on the pad, or \
             robotctl autonomous off then on, stands it up)"
        );
        return Ok(());
    }
    let mark = instance(boot.as_deref().unwrap_or_default(), state.robotd_started_s);
    // Not marked when refused: the next switch-on, or the next start of this unit, tries again.
    if stand_up(commands, next_id, shared, &state.policy)?
        && let Err(e) = std::fs::write(&marker, mark)
    {
        tracing::warn!(error = %e, path = %marker.display(), "cannot remember the stand-up");
    }
    Ok(())
}

/// Ask `robotd` for a switch, answered. A refusal is logged by [`request`].
fn switch(commands: &mut UnixStream, next_id: &mut u64, call: proto::Call) -> std::io::Result<()> {
    request(commands, next_id, &call).map(|_| ())
}

fn laser_switch(active: bool) -> proto::Call {
    proto::Call::RobotLaserTrack(proto::LaserTrackParams { active })
}

fn soccer_switch(on: bool) -> proto::Call {
    proto::Call::RobotSoccer(proto::SoccerParams {
        active: on,
        autonomous: on,
    })
}

/// The tick loop.
fn drive(
    args: &Args,
    params: &robotd_params::Params,
    commands: &mut UnixStream,
    next_id: &mut u64,
    shared: &Mutex<Shared>,
    abilities: Abilities,
    first_sight: bool,
) -> std::io::Result<()> {
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x5eed, |d| d.as_nanos() as u64);
    // The pad's full stick, so the duck on its own never goes faster — or slower — than the
    // person holding the pad could make it. Read once, like the rest of `[autonomous]`.
    let mut brain = brain::Brain::new(params.pad_drive.vx_max, params.pad_drive.vyaw_max, seed);
    brain.options = brain::Options {
        body_pose: !args.no_body_pose,
        ball: !args.no_ball,
        laser: !args.no_laser,
        survey_stops: args.survey_every_stop,
        lost_turn_rad: args.lost_turn_rad,
        clear_turns: args.turn_until_clear,
        plan: args.plan_routes,
        nap: !args.no_nap,
        react_m: args.react_m,
        stop_m: args.stop_m.min(args.react_m - 0.02),
        start_kick_s: args.start_kick_s,
        keen: args.keen,
        pace: args.pace,
        walk_turns: args.walk_turns,
        speak: args.speak,
        talk: args.talk,
        muse_s: args.muse_s.max(0.0),
        greet: args.greet,
        greet_m: args.greet_m.clamp(0.3, 1.5),
    };
    if brain.options != brain::Options::default() {
        tracing::info!(options = ?brain.options, "the brain, as this robot asks for it");
    }
    let period = Duration::from_secs_f64(1.0 / f64::from(args.hz));
    let mut last_tick = Instant::now();
    // The pad: when its twist was last live, and whether the brain is standing aside for it.
    let mut pad_at: Option<Instant> = None;
    let mut yielded = false;
    // What the microphone had counted, and until when what it hears is the duck itself.
    let mut heard_before: Option<proto::HearingState> = None;
    let mut quiet_until = Instant::now();
    let mut wheee_on = false;
    let mut posing = false;
    let mut idle_reason: Option<&'static str> = None;
    let mut frame: Vec<u8> = Vec::with_capacity(512);
    // `sayd`, on a robot that speaks.
    let mut voice = args
        .speak
        .then(|| voice::Voice::new(args.say_socket.clone()));
    // `mediad`'s detector, on a robot that says what it sees.
    let mut sight = args.see.then(|| {
        sight::Sight::new(
            args.media_socket.clone(),
            sight::Options {
                hz: args.see_hz,
                looks: args.see_looks,
                min_score: args.see_score,
                again_s: args.see_again_s,
                gap_s: args.see_gap_s,
            },
        )
    });
    // The autonomy switch as last seen; `None` before the first state frame.
    let mut was_on: Option<bool> = None;
    // Autonomous soccer was switched on by the brain, so it is the brain's to switch off. A game
    // somebody else started (the pad's D-pad down) is theirs, and the brain stands aside for it.
    let mut soccer_mine = false;
    let mut external_soccer = false;
    // When each switch was last asked for, so a refusal is not asked again fifty times a second.
    let mut laser_asked: Option<Instant> = None;
    let mut soccer_asked: Option<Instant> = None;
    // After a fall: watching the get-up, or resetting it. See [`Recovery`].
    let mut recovery = Recovery::Idle;
    // The map: the last grid handed to the brain, and the novelty grid kept across reboots.
    let mut grid_seq = 0u64;
    // The size of the map the remembered things were saved with, until it has been checked.
    let mut things_from: Option<u32> = None;
    let visits_path = args.state_dir.join("visits.json");
    let restored = load_visits(&visits_path);
    if !restored.is_empty() {
        tracing::info!(
            cells = restored.len(),
            "remembering where the duck has been"
        );
        brain.restore_visits(restored);
    }
    let mut visits_saved = Instant::now();
    // Where the things the camera names are, kept across sessions like the visits.
    let things_path = args.state_dir.join("things.json");
    let head = kinematics::head::HeadFk::alpha();
    let mut memory = args.remember.then(|| {
        let mut memory = things::Memory::new(things::Options::default());
        if let Some(saved) = load_things(&things_path) {
            // Whether it is still the same map is known once `mapd` has said how big its is.
            things_from = Some(saved.keyframes);
            memory.restore(saved, unix_now_s());
            tracing::info!(things = memory.known().count(), "remembering what is where");
        }
        memory
    });
    let mut map_stops: Option<u32> = None;
    let mut grid_now: Option<Arc<map::Grid>> = None;
    // What the memory made of a thing just seen, for the word said about it.
    let mut met: std::collections::HashMap<String, (&'static str, Instant)> =
        std::collections::HashMap::new();
    // Greeting (`--greet`): whom the brain is offered and whom it is visiting, and a word about
    // a visit waiting for the duck to finish what it is saying.
    let mut greeting = args.greet.then(|| {
        things::Visits::new(things::Greeting {
            kinds: args.greet_things.clone(),
            again_s: args.greet_again_s.max(0.0),
            min_score: args.greet_score,
        })
    });
    let mut held: Option<(brain::Remark, Option<String>, Instant)> = None;
    let mut status_at = Instant::now();
    let mut status_seq = 0u64;

    loop {
        let tick = Instant::now();
        let dt = tick.duration_since(last_tick).as_secs_f64().min(0.1);
        last_tick = tick;

        let (state, lost) = latest(shared);
        if lost {
            return Err(std::io::Error::other("robotd closed the state stream"));
        }
        let Some(state) = state else {
            std::thread::sleep(period);
            continue;
        };

        // What `sayd` has said since the last tick. The duck's words come back through its
        // microphone as its quacks do, for as long as they last.
        let speaking = voice.as_mut().is_some_and(|voice| {
            voice.poll(tick);
            voice.speaking(tick)
        });
        if speaking {
            quiet_until = quiet_until.max(tick + SELF_AUDIO);
        }
        // What `mediad` has seen since the last tick. Read every tick, the pad's and the
        // get-up's included, so its looks never pile up in the socket.
        if let Some(sight) = sight.as_mut() {
            sight.poll(tick);
            if speaking {
                sight.spoke(tick);
            }
        }

        // The microphone's counters move whether or not the brain is listening; keep up with them
        // so a backlog is never delivered as a burst of fresh events later.
        let heard = match (heard_before, state.hearing) {
            (Some(before), Some(now)) if tick >= quiet_until => {
                if now.noises != before.noises {
                    Some(brain::Heard::Noise)
                } else if now.voices != before.voices {
                    Some(brain::Heard::Voice)
                } else {
                    None
                }
            }
            _ => None,
        };
        heard_before = state.hearing;

        // The switch. Edges only: switched on stands the robot up, switched off stops it and
        // hands back the camera; in between, off is silence.
        if was_on.is_none() && state.ball.on {
            // A game already running when this process starts is most likely its own, from before
            // a restart — nobody would know to switch it off otherwise. Adopted, so the brain
            // (not in BallPlay) switches it off.
            soccer_mine = true;
        }
        if was_on != Some(state.autonomous) {
            if state.autonomous {
                tracing::warn!("the duck is on its own");
                switched_on(
                    commands,
                    next_id,
                    shared,
                    &args.state_dir,
                    &state,
                    first_sight && was_on.is_none(),
                )?;
                brain.reset();
            } else if was_on.is_some() {
                tracing::warn!("the duck on its own is switched off — standing still");
                for call in [
                    proto::Call::RobotMove(proto::MoveParams::default()),
                    proto::Call::RobotMouth(proto::MouthParams { open: 0.0 }),
                ] {
                    commands.write_all(&line_of(&proto::Request::notify(&call))?)?;
                }
                if posing {
                    let rest = proto::Call::RobotPose(proto::PoseParams {
                        active: false,
                        ..Default::default()
                    });
                    commands.write_all(&line_of(&proto::Request::notify(&rest))?)?;
                }
                if wheee_on {
                    let quiet = proto::Call::RobotSound(proto::SoundParams {
                        tag: proto::SoundTag::Wheee,
                        hold: Some(false),
                    });
                    commands.write_all(&line_of(&proto::Request::notify(&quiet))?)?;
                }
                commands.flush()?;
                // Kept for the next session, which starts a fresh brain.
                if let Some(visits) = brain.visits_in_map() {
                    save_visits(&visits_path, visits);
                }
                if let (Some(memory), Some(stops)) = (memory.as_ref(), map_stops) {
                    save_things(&things_path, &memory.saved(unix_now_s(), stops));
                }
                // The laser and the brain's ball game: `robotd` switches them off with the switch.
                // The session ends; the streams close.
                return Ok(());
            } else {
                // Switched off between the ask and the first frame.
                return Ok(());
            }
            was_on = Some(state.autonomous);
        }

        // The pad is driving: say nothing at all, so it has the head, mouth and voice too.
        let pad_live = state.source.as_deref() == Some("padd") && !state.deadman;
        if pad_live {
            pad_at = Some(tick);
        }
        if pad_at.is_some_and(|at| tick.duration_since(at) < PAD_GRACE) {
            if !yielded {
                tracing::warn!("the pad is driving — standing aside");
                yielded = true;
                // Whatever the get-up was, the pad's person has the robot now.
                recovery = Recovery::Idle;
                wheee_on = false;
                posing = false;
                // A game the brain started would take the legs back the moment the stick is
                // centred: the pad's person did not ask for it.
                if soccer_mine {
                    switch(commands, next_id, soccer_switch(false))?;
                    soccer_mine = false;
                }
            }
            sleep_rest(period, tick);
            continue;
        }
        if yielded {
            tracing::warn!("the pad let go — the duck takes back over");
            yielded = false;
            brain.reset();
        }
        // Somebody else's ball game — the pad's D-pad down — is theirs until it ends.
        if state.ball.on && !soccer_mine {
            if !external_soccer {
                tracing::warn!("playing soccer by somebody else's say — standing aside");
                external_soccer = true;
                wheee_on = false;
                posing = false;
            }
            sleep_rest(period, tick);
            continue;
        }
        if external_soccer {
            tracing::warn!("the game is over — the duck takes back over");
            external_soccer = false;
            brain.reset();
        }

        // Down after a fall, with the policy trying to get it up. Given `getup.rs`'s timeout,
        // then the policy cut so the robot settles into its init pose, then given back for a
        // second try; after that, torque off and a call for help. Before the `off` check below:
        // during the cut, the policy is off because `autod` turned it off.
        let secs = |since: Instant| tick.duration_since(since).as_secs_f64();
        recovery = match recovery {
            Recovery::Idle if state.fallen && standing(&state.policy) => {
                tracing::warn!("down — the policy is getting the duck up");
                Recovery::Watching {
                    g: getup::Getup::new(getup::Timing::default()),
                    since: tick,
                }
            }
            Recovery::Idle => Recovery::Idle,
            // Somebody else turned the policy off (Start, Select): theirs now.
            Recovery::Watching { .. } if matches!(state.policy.as_str(), "held" | "homing") => {
                tracing::warn!(policy = %state.policy, "the policy went off during the get-up — leaving it");
                Recovery::Idle
            }
            Recovery::Watching { mut g, since } => {
                // A robot going over again mid-try is down, whatever the label says.
                match g.tick(secs(since), state.fallen || !standing(&state.policy)) {
                    getup::Verdict::Waiting => Recovery::Watching { g, since },
                    getup::Verdict::GotUp {
                        seconds,
                        after_reset,
                    } => {
                        tracing::warn!(seconds, after_reset, "up again");
                        if let Some(voice) = voice.as_mut() {
                            voice.remark("got_up", tick);
                        }
                        brain.reset();
                        Recovery::Idle
                    }
                    getup::Verdict::Reset => {
                        tracing::warn!(
                            timeout_s = g.timing.timeout,
                            reset_s = g.timing.reset,
                            "still down — back to the init pose, then trying again"
                        );
                        let off = proto::Call::RobotEnable(proto::EnableParams {
                            on: false,
                            toggle: false,
                        });
                        switch(commands, next_id, off)?;
                        let until = tick + Duration::from_secs_f64(g.timing.reset);
                        Recovery::Cut { g, since, until }
                    }
                    getup::Verdict::GaveUp => {
                        tracing::warn!(
                            "still down after the reset — torque off; it needs a hand (Start on the \
                             pad once it is back on its feet)"
                        );
                        switch(commands, next_id, proto::Call::RobotRelax)?;
                        let ask = proto::Call::RobotSound(proto::SoundParams {
                            tag: proto::SoundTag::Inquire,
                            hold: None,
                        });
                        commands.write_all(&line_of(&proto::Request::notify(&ask))?)?;
                        commands.flush()?;
                        if let Some(voice) = voice.as_mut() {
                            voice.remark("help", tick);
                        }
                        Recovery::Idle
                    }
                }
            }
            Recovery::Cut { g, since, until } if tick < until => Recovery::Cut { g, since, until },
            Recovery::Cut { mut g, since, .. } => {
                let on = proto::Call::RobotEnable(proto::EnableParams {
                    on: true,
                    toggle: false,
                });
                switch(commands, next_id, on)?;
                g.resumed(secs(since));
                Recovery::Watching { g, since }
            }
        };
        if !matches!(recovery, Recovery::Idle) {
            sleep_rest(period, tick);
            continue;
        }

        if off(&state.policy) {
            if idle_reason != Some("off") {
                tracing::warn!(
                    policy = %state.policy,
                    "the policy is not driving — waiting (Start on the pad turns it on)"
                );
                idle_reason = Some("off");
            }
            sleep_rest(period, tick);
            continue;
        }
        idle_reason = None;

        let sitting = seated(&state.policy);
        let busy = state.fallen || !(standing(&state.policy) || sitting);
        let (obstacle, drop_ahead, drop_caution) = {
            let shared = shared.lock().unwrap_or_else(|p| p.into_inner());
            (
                shared.model.summary(&state.sample),
                shared.model.drop_ahead(&state.sample, args.stop_m),
                shared
                    .model
                    .drop_caution(&state.sample, brain::DROP_CAUTION_M),
            )
        };
        let fix = {
            let mut s = shared.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((grid, seq)) = s.grid.as_ref()
                && *seq != grid_seq
            {
                grid_seq = *seq;
                brain.set_grid(Arc::clone(grid));
                grid_now = Some(Arc::clone(grid));
            }
            if let (Some(memory), Some(stops)) = (memory.as_mut(), s.map_keyframes) {
                // A map that has shrunk to nothing, or is far smaller than the one the things
                // were saved with, is another map: nothing remembered is anywhere in it.
                let wiped = map_stops.is_some_and(|was| was > 1 && stops <= 1)
                    || things_from.take().is_some_and(|was| stops < was / 2);
                if wiped && !memory.is_empty() {
                    tracing::info!(stops, "the map is a new one — forgetting what was where");
                    memory.clear();
                }
                map_stops = Some(stops);
            }
            match s.map {
                Some((fix, at)) if tick.duration_since(at) < MAP_STALE => fix,
                Some(_) => {
                    s.map = None;
                    brain::MapFix::Off
                }
                None => brain::MapFix::Off,
            }
        };
        if tick.duration_since(visits_saved) >= VISITS_EVERY {
            visits_saved = tick;
            if let Some(visits) = brain.visits_in_map() {
                save_visits(&visits_path, visits);
            }
            if let (Some(memory), Some(stops)) = (memory.as_ref(), map_stops) {
                save_things(&things_path, &memory.saved(unix_now_s(), stops));
            }
        }
        // What the camera found since the last tick, put on the map: only while the duck knows
        // where it is, and never while it is down or being carried.
        if let (Some(memory), Some(sight)) = (memory.as_mut(), sight.as_mut()) {
            let looks = sight.take_looks();
            let lag = Duration::from_secs_f64(args.see_lag_ms.max(0.0) / 1000.0);
            // The robot as it was when a look was taken.
            let sample_at = |heard: Instant| {
                let ago = (tick.duration_since(heard) + lag).as_nanos() as u64;
                shared
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .history
                    .nearest(state.sample.t_ns.saturating_sub(ago))
                    .unwrap_or(state.sample)
            };
            // What the latest look had in view, for whoever writes the duck's words: which
            // way each thing is from where the body is heading (the head may be turned), and
            // how far, from where the foot of its box meets the floor. Neither needs the map,
            // so a duck that is lost in it still knows near from far; where the map can place
            // a thing (below), its range is the one kept.
            let mut in_view: Option<(Instant, Vec<voice::InView>)> =
                looks.last().map(|(heard, found)| {
                    let then = sample_at(*heard);
                    let eye = things::Eye::of(&head, &then);
                    let seen = found
                        .iter()
                        .filter(|seen| seen.score >= args.see_score)
                        .map(|seen| voice::InView {
                            label: seen.label.clone(),
                            distance_m: eye
                                .as_ref()
                                .and_then(|eye| things::floor_range(seen, eye, &memory.options)),
                            bearing_rad: eye
                                .as_ref()
                                .and_then(|eye| eye.bearing(seen.ray))
                                .map_or_else(
                                    // The ray's x is to the camera's right.
                                    || -seen.ray[0].atan(),
                                    |bearing| brain::wrap_angle(bearing - then.pose[2]),
                                ),
                        })
                        .collect();
                    (*heard, seen)
                });
            let latest = looks.len().saturating_sub(1);
            if let (brain::MapFix::Known(to_map), false) = (fix, busy || looks.is_empty()) {
                let now_s = unix_now_s();
                for (look, (heard, found)) in looks.into_iter().enumerate() {
                    let then = sample_at(heard);
                    let Some(eye) = things::Eye::of(&head, &then) else {
                        continue;
                    };
                    for seen in &found {
                        let Some(placed) =
                            things::place(seen, &eye, to_map, grid_now.as_deref(), &memory.options)
                        else {
                            continue;
                        };
                        if look == latest
                            && let Some((_, in_view)) = in_view.as_mut()
                            && let Some(one) =
                                in_view.iter_mut().find(|one| one.label == seen.label)
                        {
                            one.distance_m = Some(placed.range_m);
                        }
                        let how =
                            memory.saw(&seen.label, placed.at, placed.range_m, seen.score, now_s);
                        let occasion = match how {
                            things::Met::Again { .. } => Some("saw_again"),
                            things::Met::Moved { .. } => Some("saw_moved"),
                            things::Met::New | things::Met::Same => None,
                        };
                        if let Some(occasion) = occasion {
                            tracing::info!(
                                thing = %seen.label,
                                x = format!("{:.2}", placed.at[0]),
                                y = format!("{:.2}", placed.at[1]),
                                by = ?placed.by,
                                occasion,
                                "a remembered thing"
                            );
                            met.insert(seen.label.clone(), (occasion, tick));
                        }
                    }
                }
                memory.tidy(now_s);
            }
            if let (Some(voice), Some((heard, in_view))) = (voice.as_mut(), in_view) {
                voice.seeing(in_view, heard);
            }
        }
        // Somebody to greet: while the brain is on a visit, the one it is visiting, wherever
        // the memory now has them; otherwise whoever of a kind that is due one is nearest.
        let friend = match (greeting.as_mut(), memory.as_ref(), fix) {
            (Some(greeting), Some(memory), brain::MapFix::Known(to_map)) => {
                let now_s = unix_now_s();
                let here = map::apply(to_map, [state.sample.pose[0], state.sample.pose[1]]);
                greeting
                    .offer(memory, brain.visiting(), here, now_s, tick)
                    .map(|thing| brain::Friend {
                        at: thing.at,
                        age_s: (now_s - thing.last_s).max(0.0),
                        tall: thing.label == "person",
                    })
            }
            _ => None,
        };
        let world = brain::World {
            busy,
            petting: state.hearing.is_some_and(|h| h.petting),
            heard,
            can_ground_pick: abilities.ground_pick,
            can_sit_stand: abilities.sit_stand,
            sitting,
            obstacle,
            drop_ahead,
            drop_caution,
            pose: state.sample.pose,
            laser: state.laser,
            ball: state.ball,
            map: fix,
            friend,
        };
        let step = brain.step(dt, &world);
        if let Some(greeting) = greeting.as_mut()
            && let Some(who) = greeting.taken(brain.visiting().is_some(), tick)
        {
            tracing::info!(who, state = ?brain.state(), "a visit");
        }
        let visiting = greeting.as_ref().and_then(|greeting| greeting.who());
        if args.status_socket.is_some() && tick.duration_since(status_at) >= STATUS_EVERY {
            status_at = tick;
            status_seq += 1;
            let hazards: Vec<([f64; 2], bool)> = shared
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .model
                .hazards(&state.sample)
                .into_iter()
                .map(|(p, drop)| (brain.in_frame(p), drop))
                .collect();
            publish(
                serde_json::json!({
                    "on": true,
                    "seq": status_seq,
                    "brain": brain.status(),
                    "cmd": step.cmd,
                    "ahead_m": obstacle.map(|o| o.ahead_m),
                    "age_s": obstacle.map(|o| o.age_s),
                    "drop_ahead": drop_ahead,
                    "drop_caution": drop_caution,
                    "hazards": hazards,
                    "things": memory.as_ref().map(|m| m.status(unix_now_s())),
                    "visiting": visiting,
                })
                .to_string(),
            );
        }

        if busy {
            // Something else owns the robot. A head target now would yank it mid-skill.
            sleep_rest(period, tick);
            continue;
        }

        // The camera's two jobs, held to what the brain wants. Soccer first: switching it off is
        // what lets the laser come back on (`robotd` runs one at a time).
        let retry =
            |asked: Option<Instant>| asked.is_none_or(|at| tick.duration_since(at) > SWITCH_RETRY);
        if step.soccer && !state.ball.on && retry(soccer_asked) {
            tracing::info!("looking for the ball (autonomous soccer on)");
            switch(commands, next_id, soccer_switch(true))?;
            soccer_mine = true;
            soccer_asked = Some(tick);
        } else if !step.soccer && soccer_mine {
            if state.soccer_mode {
                switch(commands, next_id, soccer_switch(false))?;
            }
            soccer_mine = false;
        }
        if step.laser != state.laser.on && !step.soccer && retry(laser_asked) {
            tracing::info!(on = step.laser, "laser tracking");
            switch(commands, next_id, laser_switch(step.laser))?;
            laser_asked = Some(tick);
        }

        // One write for the tick's continuous intents: they describe one instant.
        frame.clear();
        let mut push = |call: &proto::Call| -> std::io::Result<()> {
            serde_json::to_writer(&mut frame, &proto::Request::notify(call))?;
            frame.push(b'\n');
            Ok(())
        };
        // While `robotd` chases the dot or the ball, the twist and the head go out as exact zeros:
        // `robotd` reads a zero twist and a centred head as nobody asking, and gives both to the
        // chase at once — where staying silent would leave the last nonzero command winning until
        // it went stale. The quack's head toss stays out of it for the same reason.
        let head = if step.hands_off { [0.0; 4] } else { step.head };
        push(&proto::Call::RobotMove(proto::MoveParams {
            vx: step.cmd[0],
            vy: step.cmd[1],
            vyaw: step.cmd[2],
        }))?;
        push(&proto::Call::RobotHead(proto::HeadParams {
            neck_pitch: head[0],
            // The brain's pitch is "positive = up"; the alpha's +head_pitch looks down.
            head_pitch: -head[1],
            head_yaw: head[2],
            head_roll: head[3],
            alpha: (abilities.head_alpha && !step.hands_off).then_some(step.head_alpha),
        }))?;
        // While `sayd` talks the beak is its own: two clients sending openings fifty times a
        // second each would have it chatter between them.
        if !speaking {
            push(&proto::Call::RobotMouth(proto::MouthParams {
                open: step.mouth,
            }))?;
        }
        // Body pose works on the velstand gait as well as on a standing network, so it goes out
        // whenever the brain poses, and once more with `active: false` when it stops.
        if step.body_active || posing {
            push(&proto::Call::RobotPose(proto::PoseParams {
                z: step.body[0],
                pitch: step.body[1],
                roll: step.body[2],
                active: step.body_active,
            }))?;
            posing = step.body_active;
        }
        // A quack over a sentence is noise; it is dropped, not kept for later.
        if let Some(sound) = step.sound.filter(|_| !speaking) {
            quiet_until = tick + SELF_AUDIO;
            push(&proto::Call::RobotSound(proto::SoundParams {
                tag: match sound {
                    brain::Sound::Chirp => proto::SoundTag::Chirp,
                    brain::Sound::Coo => proto::SoundTag::Coo,
                },
                hold: None,
            }))?;
        }
        if step.wheee || wheee_on {
            if step.wheee {
                quiet_until = tick + SELF_AUDIO;
            }
            push(&proto::Call::RobotSound(proto::SoundParams {
                tag: proto::SoundTag::Wheee,
                hold: Some(step.wheee),
            }))?;
            wheee_on = step.wheee;
        }
        commands.write_all(&frame)?;
        commands.flush()?;

        // A word about a visit is about somebody, and worth waiting a moment for: `sayd` says
        // one thing at a time, and the walk over is often shorter than the word it began with.
        let about_a_visit = |remark: &brain::Remark| {
            matches!(
                remark,
                brain::Remark::Approach | brain::Remark::Greet | brain::Remark::Missed
            )
        };
        if let Some(remark) = step.remark.filter(about_a_visit) {
            held = Some((remark, visiting.map(str::to_owned), tick));
        }
        if let (Some((remark, who, at)), Some(voice)) = (held.take(), voice.as_mut()) {
            if speaking && tick.duration_since(at) < HELD_FOR {
                held = Some((remark, who, at));
            } else if !speaking {
                voice.remark_about(remark.occasion(), who.as_deref(), tick);
                if let (Some(sight), Some(who)) = (sight.as_mut(), who.as_deref()) {
                    // Greeted, they are not also remarked on as something seen.
                    sight.mentioned(who, tick);
                }
            }
        } else if let (Some(remark), Some(voice)) =
            (step.remark.filter(|r| !about_a_visit(r)), voice.as_mut())
        {
            voice.remark(remark.occasion(), tick);
        } else if !speaking
            && visiting.is_none()
            && let (Some(sight), Some(voice)) = (sight.as_mut(), voice.as_mut())
            && let Some(thing) = sight.notice(tick)
        {
            // The brain had nothing to say this tick and nothing is being said: a word for
            // what the camera sees.
            // A thing the memory has just met again, or found moved, gets that word.
            let occasion = met
                .remove(&thing)
                .filter(|(_, at)| tick.duration_since(*at) < MET_FRESH)
                .map_or("saw", |(occasion, _)| occasion);
            voice.remark_about(occasion, Some(&thing), tick);
            brain.spoke();
        }
        if step.ground_pick {
            skill(commands, next_id, "ground_pick")?;
        }
        if step.sit_toggle {
            skill(commands, next_id, "sit_toggle")?;
        }

        sleep_rest(period, tick);
    }
}

/// One notification or request as the line it goes out as.
fn line_of(request: &proto::Request) -> std::io::Result<Vec<u8>> {
    let mut line = serde_json::to_vec(request)?;
    line.push(b'\n');
    Ok(line)
}

fn sleep_rest(period: Duration, tick: Instant) {
    if let Some(remaining) = period.checked_sub(tick.elapsed()) {
        std::thread::sleep(remaining);
    }
}

/// Ask for a skill, answered: a refusal is logged with its reason by [`request`].
fn skill(commands: &mut UnixStream, next_id: &mut u64, name: &str) -> std::io::Result<()> {
    let call = proto::Call::RobotDo(proto::DoParams {
        skill: name.to_owned(),
    });
    request(commands, next_id, &call).map(|_| ())
}

/// Send a request and read its answer, on a connection that carries nothing else.
fn request(
    stream: &mut UnixStream,
    next_id: &mut u64,
    call: &proto::Call,
) -> std::io::Result<Option<proto::Response>> {
    let id = proto::Id::Number(*next_id);
    *next_id += 1;
    let mut line = serde_json::to_vec(&proto::Request::call(id, call))?;
    line.push(b'\n');
    stream.write_all(&line)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut answer = String::new();
    if reader.read_line(&mut answer)? == 0 {
        return Err(std::io::Error::other("robotd closed the connection"));
    }
    match serde_json::from_str::<proto::Response>(&answer) {
        Ok(response) => {
            if let Some(error) = &response.error {
                tracing::warn!(code = error.code, message = %error.message, "refused");
            } else if let Ok(result) = response.result_as::<proto::IntentResult>()
                && !result.accepted
            {
                tracing::warn!(reason = ?result.reason, "not accepted");
            }
            Ok(Some(response))
        }
        Err(e) => {
            tracing::warn!(error = %e, raw = %answer.trim(), "unparsable answer");
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {

    /// `--fresh-map` asks `mapd` for exactly a wipe, and reports the stops it had.
    #[test]
    fn a_fresh_map_is_asked_of_mapd() {
        use std::io::{BufRead, Write};
        let path = std::env::temp_dir().join(format!("autod-wipe-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).expect("no socket");
        let mapd = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut asked = String::new();
            std::io::BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut asked)
                .unwrap();
            let request: proto::Request = serde_json::from_str(&asked).unwrap();
            let answer = proto::Response::ok(request.id, &proto::MapWipeResult { keyframes: 7 });
            let mut line = serde_json::to_vec(&answer).unwrap();
            line.push(b'\n');
            (&stream).write_all(&line).unwrap();
            request.method
        });
        assert_eq!(wipe_map(&path).unwrap(), 7);
        assert_eq!(mapd.join().unwrap(), proto::method::MAP_WIPE);
        let _ = std::fs::remove_file(&path);
        // No `mapd` at all is an error to report, not to stop for.
        assert!(wipe_map(&path).is_err());
    }

    /// Whoever connects to the status socket is sent the newest line, and the next one after it.
    #[test]
    fn the_status_socket_says_the_newest_line() {
        use std::io::BufRead;
        let path = std::env::temp_dir().join(format!("autod-status-{}.sock", std::process::id()));
        publish(r#"{"on":false}"#.into());
        serve_status(path.clone());
        let client = std::os::unix::net::UnixStream::connect(&path).expect("no socket");
        let mut lines = std::io::BufReader::new(client).lines();
        assert_eq!(lines.next().unwrap().unwrap(), r#"{"on":false}"#);
        publish(r#"{"on":true,"seq":1}"#.into());
        assert_eq!(lines.next().unwrap().unwrap(), r#"{"on":true,"seq":1}"#);
        let _ = std::fs::remove_file(path);
    }
    use super::*;

    /// The marker is per boot and per `robotd`: the same pair is remembered; a new boot, or a
    /// `robotd` restarted since (an update), stands up again; and a machine that cannot say which
    /// boot it is on stands up every time rather than never.
    #[test]
    fn standing_up_is_remembered_per_robotd() {
        let dir = std::env::temp_dir().join(format!("autod-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("started");
        assert!(!stood_up_on(&marker, Some("a"), 100), "no marker yet");
        std::fs::write(&marker, instance("a", 100)).unwrap();
        assert!(stood_up_on(&marker, Some("a"), 100));
        assert!(stood_up_on(&marker, Some("a"), 101), "rounding slack");
        assert!(
            !stood_up_on(&marker, Some("a"), 640),
            "robotd restarted: stands up again"
        );
        assert!(
            !stood_up_on(&marker, Some("b"), 100),
            "a new boot stands up again"
        );
        assert!(!stood_up_on(&marker, None, 100));
        std::fs::write(&marker, "a\n").unwrap();
        assert!(
            !stood_up_on(&marker, Some("a"), 100),
            "a marker from before robotd was in it matches nothing"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The labels the loop publishes, sorted into the three things the brain does about them.
    /// `held` is "no policy drove this tick" — the policy is off — and the brain must not treat it
    /// as busy-and-coming-back, or it would wait to drive a robot somebody switched off.
    #[test]
    fn policy_labels_sort_into_drive_wait_and_off() {
        for label in ["walk", "stand"] {
            assert!(standing(label) && !off(label), "{label}");
        }
        for label in ["held", "homing", "limp_fall", "limp_pose"] {
            assert!(off(label) && !standing(label), "{label}");
        }
        for label in ["ground_pick", "rise", "roulade", "roulade:unwind", "sit"] {
            assert!(!off(label) && !standing(label), "{label}");
        }
        // Seated is neither busy nor off: the nap runs there, and it must be able to stand back up.
        // The twin caught this one — reading `sit` as busy left a napping duck seated for good.
        assert!(seated("sit") && !seated("rise") && !seated("walk"));
    }
}
