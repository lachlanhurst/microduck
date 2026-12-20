//! `sayd`: Dukki's words. It makes them, keeps them, plays them, and moves the beak to them.
//!
//! Three threads share the work, so that none of it waits on another:
//!
//! - **The server** answers `say.text`, `say.remark` and `say.status` on
//!   `/run/sayd/say.sock`, one JSON-RPC request per line, and tells every client connected
//!   when speech starts and ends (`say.started`, and `say.done` with `said`: false for a
//!   sentence that was made too late to say, or could not be).
//! - **The maker** owns the network. A sentence not yet in the cache is made here, on the
//!   small cores at the lowest priority, and the network is let go of again when there has
//!   been nothing to make for a while: it is tens of megabytes that a robot mostly repeating
//!   itself does not need held.
//! - **The speaker** plays one wav at a time through `aplay` and sends `robotd` the beak's
//!   opening fifty times a second while it plays (`robot.mouth`, as the pad's trigger does),
//!   and a small sway of the head with it (`dukki.headSway`), and with `--body-roll`,
//!   `--body-pitch` or `--body-z` a slower shift of the body (`dukki.bodySway`). With `--first-part-s` a
//!   sentence that had to be made is handed over when its first part is made and played as
//!   the rest arrives ([`Stream`]).
//!
//! **Speech is never worth waiting for.** A sentence already made plays at once. One that is
//! not is made first, and said only if that took less than `within_s`: "whoa, a long way
//! down" five seconds after the edge is worse than silence. Either way it is in the cache
//! for next time. And while something is being said, anything else asked for is refused as
//! `busy`, not queued, for the same reason.
//!
//! **A turn is the one thing that is waited for.** Somebody writing what the duck says as it
//! is said (`thinkd`, with a language model) hands it over a piece at a time: `say.text` with
//! `more` set keeps the turn for the pieces to come, and each of those comes with `part` set.
//! The pieces of a turn are said in the order they came, each as soon as it is made however
//! long that took, since half a sentence is worse than a late one; nobody else is heard until
//! the turn is over, which it is when a piece without `more` has been said, at `say.end`, or
//! when its owner has gone quiet for a few seconds. `say.started` and `say.done` say whether
//! there is `more` to come, so that a listener does not take the gap between two pieces for
//! the end. `say.prepare` makes sentences to keep and says none of them: the openers such a
//! writer starts with, so that the first word of a turn is there at once.
//!
//! **Nothing here can hold up the walk.** `sayd` is a client of `robotd` like the pad, and
//! `robotd` moves the beak only while the joints are powered. The one thing it could take from the
//! control loop is processor time, which is why the maker is pinned to the small cores and
//! niced (`--make-cpus`, `--threads`).
//!
//! The methods are this daemon's own, for `expressd`'s reason: speech is Dukki's addition,
//! and the shared protocol stays as upstream has it.
//!
//! `sayd say "Hello"`, `sayd remark edge` and `sayd status` are a client for the same socket;
//! `sayd make` makes a sentence in this process, with no daemon, and times it.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command as Process, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use duck_ipc_proto as proto;
use say::audio::{self, Envelope, FRAME_S};
use say::kitten::{Config, Kitten};
use say::phrases::{self, Phrases};
use say::sway::{self, BodySway, Sway};
use say::text::Espeak;
use say::{SAMPLE_RATE, cache};
use serde::{Deserialize, Serialize};

const SOCKET: &str = "/run/sayd/say.sock";
const SOCKET_MODE: u32 = 0o660;
/// Whoever may drive the robot may have it speak, as with the other daemons' sockets.
const GROUP: &str = "robot";

/// `robotd`'s head sway on Dukki, outside the shared protocol: see `HEAD_SWAY` there.
const HEAD_SWAY: &str = "dukki.headSway";
/// And its body sway: see `BODY_SWAY` there.
const BODY_SWAY: &str = "dukki.bodySway";

const TEXT: &str = "say.text";
const REMARK: &str = "say.remark";
const STATUS: &str = "say.status";
const END: &str = "say.end";
const PREPARE: &str = "say.prepare";
const STARTED: &str = "say.started";
const DONE: &str = "say.done";

/// How long a client that has stopped reading may hold up a line meant for it.
const CLIENT_WRITE: Duration = Duration::from_millis(100);
/// How long after its sound should have ended a player is waited for before it is killed.
const PLAY_GRACE: Duration = Duration::from_secs(2);
/// How long a turn is kept for an owner who has sent nothing more and not ended it.
const TURN_IDLE: Duration = Duration::from_secs(4);

#[derive(Parser, Clone)]
#[command(about = "Dukki's speech: the daemon, and a client for it")]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// The model as the Hub serves it: config.json, the .onnx graph and voices.npz.
    #[arg(long, default_value = "/opt/robot/speech/kitten")]
    model_dir: PathBuf,
    /// Which of the model's voices, by name or id.
    #[arg(long, default_value = "Hugo")]
    voice: String,
    /// How fast it talks; 1 is the voice's own pace.
    #[arg(long, default_value_t = 1.0)]
    speed: f32,
    /// The loudest sample of every sentence, of full scale. The speaker's volume is ALSA's.
    #[arg(long, default_value_t = 0.9)]
    peak: f32,
    /// Threads the network runs on. On an RK3576's small cores a sentence is made at 0.4 of
    /// the speed it plays at on one thread, 0.7 on two and 1.0 on all four (a big core alone:
    /// 0.8). Two leaves half the small cores to everything else.
    #[arg(long, default_value_t = 2)]
    threads: usize,
    /// The processors a sentence is made on, as `0-3` or `0,1`: on an RK3576 the four small
    /// cores, leaving the big ones to the control loop. Empty for any.
    #[arg(long, default_value = "0-3")]
    make_cpus: String,
    /// The priority a sentence is made at, as a nice value: 19 gives way to everything. A
    /// duck whose words are written as it speaks (`thinkd`) needs them made at once, on the
    /// big cores (`--make-cpus 4-7 --threads 4`) and a little less politely.
    #[arg(long, default_value_t = 19)]
    make_nice: i32,
    /// Make only the frames of a sentence that have words in them, not the 0.7 s of silence
    /// the network puts in front: a sentence of a few words is ready about a quarter sooner.
    /// Needs `front.onnx` and `decoder.onnx` in `--model-dir`, and the words come out very
    /// slightly different (`say::kitten`).
    #[arg(long)]
    words_only: bool,
    /// Start saying a sentence that has to be made when this many seconds of its words are
    /// made, and make the rest while that plays: the wait for the first word no longer grows
    /// with the sentence. 0 makes the whole sentence first. Needs the two halves of the graph
    /// as `--words-only` does, which it implies; the joins between parts are faded, and a
    /// sentence said this way is kept whole for next time like any other.
    #[arg(long, default_value_t = 0.0)]
    first_part_s: f64,
    /// Where made sentences are kept.
    #[arg(long, default_value = "/var/cache/sayd")]
    cache: PathBuf,
    /// What to say on which occasion (`say.remark`). A file that is not there is no phrases.
    #[arg(long, default_value = "/etc/robot/phrases.txt")]
    phrases: PathBuf,
    /// The ALSA device `aplay` plays to.
    #[arg(long, default_value = "default")]
    device: String,
    /// The phonemizer.
    #[arg(long, default_value = "espeak-ng")]
    espeak: PathBuf,
    /// The beak's widest opening while talking, 0 to 1.
    #[arg(long, default_value_t = 0.8)]
    mouth_max: f64,
    /// How far ahead of the sound the beak is sent, milliseconds. The sound is late by the
    /// player's start and ALSA's buffer and the beak by its servo; where they do not cancel,
    /// this is the difference.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    mouth_lead_ms: f64,
    /// Talk with the beak shut.
    #[arg(long)]
    no_mouth: bool,
    /// How far the head rolls to either side while talking, radians; 0 for a still head. Sent
    /// to `robotd` as `dukki.headSway`, which adds it to wherever the head is looking.
    #[arg(long, default_value_t = 0.18)]
    head_roll: f64,
    /// How far the head turns to either side while talking, radians; 0 for none.
    #[arg(long, default_value_t = 0.08)]
    head_yaw: f64,
    /// How far the body leans to either side while talking, radians; 0 for a still body. A
    /// shift of posture on each beat of the voice, sent to `robotd` as `dukki.bodySway`, which
    /// shows it on a robot that is standing in place. It needs a walk network trained to follow a body pose
    /// (`DUKKI_BODY_POSE` in microduck_rl); another ignores it.
    #[arg(long, default_value_t = 0.0)]
    body_roll: f64,
    /// How far the body leans forward or back while talking, radians; 0 for none.
    #[arg(long, default_value_t = 0.0)]
    body_pitch: f64,
    /// How far the body crouches while talking, metres; 0 for none. It bobs: down to this on
    /// one beat and up again on a later one, no more often than about once a second. It needs
    /// a walk network that follows the height as well, and on Dukki that network does nothing
    /// with less than about 10 mm.
    #[arg(long, default_value_t = 0.0)]
    body_z: f64,
    /// How far the head is raised while the body moves, radians; 0 leaves the head to the walk
    /// network. Without it a duck that leans ends up looking at the floor: the network tips the
    /// head down with the trunk. Half of the body's lean forward is taken out as well.
    #[arg(long, default_value_t = 0.0)]
    body_head_lift: f64,
    /// A sentence that had to be made is still said if making it took no longer than this,
    /// seconds, unless the request says otherwise.
    #[arg(long, default_value_t = 3.0)]
    within_s: f64,
    /// Let go of the network after this long with nothing to make, seconds.
    #[arg(long, default_value_t = 20.0)]
    unload_after_s: f64,
    /// This daemon's socket (the client subcommands use it too).
    #[arg(long, default_value = SOCKET)]
    socket: PathBuf,
    /// robotd's socket, for the beak.
    #[arg(long, default_value = proto::socket::ROBOT)]
    robot_socket: PathBuf,
}

#[derive(Subcommand, Clone)]
enum Command {
    /// Ask the daemon to say something.
    Say {
        /// Come back only when it has been said (or will not be).
        #[arg(long)]
        wait: bool,
        /// Say it only if it can start within this many seconds.
        #[arg(long)]
        within_s: Option<f64>,
        text: Vec<String>,
    },
    /// Ask the daemon for one of the phrases of an occasion: `sayd remark saw thing=cat`.
    Remark {
        #[arg(long)]
        wait: bool,
        occasion: String,
        /// What the phrase's `{name}`s stand for, as `name=value`.
        with: Vec<String>,
    },
    /// What the daemon has and is doing.
    Status,
    /// Make a sentence here, without the daemon, and say how long it took.
    Make {
        /// Write the wav here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Make it this many times, for the timing.
        #[arg(long, default_value_t = 1)]
        times: usize,
        text: Vec<String>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct TextParams {
    text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    within_s: Option<f64>,
    /// A piece of the turn in progress: said after the pieces before it, though something is
    /// being said.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    part: bool,
    /// More of this turn is coming: nobody else is heard until it has.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    more: bool,
}

#[derive(Debug, Deserialize)]
struct PrepareParams {
    texts: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct RemarkParams {
    occasion: String,
    #[serde(default)]
    with: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    within_s: Option<f64>,
}

/// What became of a request to speak.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Asked {
    /// `speaking`: it was already made and is on its way out. `making`: it is being made, and
    /// is said if that is quick enough. `busy`: something else is being said, and this was
    /// dropped.
    state: String,
    text: String,
}

/// A sentence that is said while it is still being made: the maker adds to it a part at a
/// time and the speaker plays what there is.
struct Stream {
    flow: Mutex<Flow>,
    grew: Condvar,
}

#[derive(Default)]
struct Flow {
    samples: Vec<f32>,
    /// Seconds of it the maker knows are still to come.
    to_come_s: f64,
    /// Nothing more will be added, whether or not all of it was made.
    done: bool,
}

/// What the speaker is handed: a sentence in the cache, or one on its way.
struct Spoken {
    text: String,
    stream: Option<Arc<Stream>>,
}

impl Spoken {
    fn made(text: String) -> Self {
        Self { text, stream: None }
    }
}

/// A sentence to make.
struct Make {
    text: String,
    /// Say it when made, if made by then.
    speak_by: Option<Instant>,
    /// A piece of a turn: said when made, whenever that is.
    piece: bool,
}

/// What is being said a piece at a time. See the module's words on turns.
#[derive(Default)]
struct Turn {
    /// More pieces are expected.
    open: bool,
    /// Pieces taken and not yet handed to the speaker.
    pending: usize,
    /// When a piece last came or was last said.
    touched: Option<Instant>,
}

impl Turn {
    /// Whether the turn is still its owner's, letting go of one whose owner has gone quiet:
    /// nothing of it `sounding` or waiting to, and nothing new for a while.
    fn held(&mut self, sounding: bool) -> bool {
        if self.pending > 0 {
            return true;
        }
        if self.open && !sounding && self.touched.is_none_or(|at| at.elapsed() >= TURN_IDLE) {
            tracing::info!("a turn was left open; it is over");
            self.open = false;
        }
        self.open
    }
}

#[derive(Default)]
struct Counts {
    made: AtomicU64,
    said: AtomicU64,
    late: AtomicU64,
}

struct Shared {
    args: Args,
    config: Config,
    sound: cache::Sound,
    phrases: Phrases,
    to_make: Mutex<VecDeque<Make>>,
    make_ready: Condvar,
    /// What is waiting for the speaker: one sentence, or the pieces of a turn in order.
    to_speak: Mutex<VecDeque<Spoken>>,
    turn: Mutex<Turn>,
    speak_ready: Condvar,
    speaking: AtomicBool,
    /// A sentence is being made to be said: nothing else may be asked for meanwhile.
    awaited: AtomicBool,
    loaded: AtomicBool,
    /// Why the network cannot be used, once that is known.
    broken: Mutex<Option<String>>,
    clients: Mutex<Vec<(u64, Arc<Mutex<UnixStream>>)>>,
    /// Which ways of saying each occasion have had their turn, so the next is another.
    turns: Mutex<phrases::Turns>,
    dice: Mutex<u64>,
    counts: Counts,
}

impl Shared {
    /// Whether the network is used as its two halves.
    fn halves(&self) -> bool {
        self.args.words_only || self.args.first_part_s > 0.0
    }

    fn wav(&self, text: &str) -> PathBuf {
        cache::path(&self.args.cache, &self.sound, text)
    }

    fn busy(&self) -> bool {
        self.speaking.load(Ordering::Relaxed)
            || self.awaited.load(Ordering::Relaxed)
            || !self.to_speak.lock().unwrap().is_empty()
            || self.turn_held()
    }

    /// Whether a turn is in progress and still its owner's.
    fn turn_held(&self) -> bool {
        let sounding =
            self.speaking.load(Ordering::Relaxed) || !self.to_speak.lock().unwrap().is_empty();
        self.turn.lock().unwrap().held(sounding)
    }

    /// Whether what is being said has more to come: the gap after it is not the end.
    fn more(&self) -> bool {
        !self.to_speak.lock().unwrap().is_empty() || self.turn_held()
    }

    /// Xorshift: which phrase is said does not need better dice than these.
    fn roll(&self, sides: usize) -> usize {
        let mut s = self.dice.lock().unwrap();
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s % sides.max(1) as u64) as usize
    }

    /// Say `text`, now if it is made, soon if it can be made in time.
    fn ask(&self, text: &str, within_s: Option<f64>) -> Result<Asked, proto::Error> {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !text.chars().any(char::is_alphanumeric) {
            return Err(invalid("nothing to say".to_owned()));
        }
        let state = if self.busy() {
            "busy"
        } else if self.wav(&text).exists() {
            self.to_speak
                .lock()
                .unwrap()
                .push_back(Spoken::made(text.clone()));
            self.speak_ready.notify_one();
            "speaking"
        } else {
            if let Some(why) = self.broken.lock().unwrap().clone() {
                return Err(proto::Error::new(proto::code::INTERNAL_ERROR, why));
            }
            let within = within_s.unwrap_or(self.args.within_s).clamp(0.0, 60.0);
            self.awaited.store(true, Ordering::Relaxed);
            // Ahead of whatever is being made for later.
            self.to_make.lock().unwrap().push_front(Make {
                text: text.clone(),
                speak_by: Some(Instant::now() + Duration::from_secs_f64(within)),
                piece: false,
            });
            self.make_ready.notify_one();
            "making"
        };
        Ok(Asked {
            state: state.to_owned(),
            text,
        })
    }

    /// A piece of a turn: the first (`part` false, taken only if nothing is being said) or a
    /// later one. It goes through the maker whether or not it is already made, behind the
    /// pieces before it, which is what keeps them in order.
    fn piece(&self, text: &str, part: bool, more: bool) -> Result<Asked, proto::Error> {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !text.chars().any(char::is_alphanumeric) {
            return Err(invalid("nothing to say".to_owned()));
        }
        let asked = |state: &str| Asked {
            state: state.to_owned(),
            text: text.clone(),
        };
        let continues = part && self.turn_held();
        if !continues && self.busy() {
            return Ok(asked("busy"));
        }
        let made = self.wav(&text).exists();
        if !made && let Some(why) = self.broken.lock().unwrap().clone() {
            return Err(proto::Error::new(proto::code::INTERNAL_ERROR, why));
        }
        {
            let mut turn = self.turn.lock().unwrap();
            turn.open = more;
            turn.pending += 1;
            turn.touched = Some(Instant::now());
        }
        {
            let mut queue = self.to_make.lock().unwrap();
            let behind = queue
                .iter()
                .position(|job| !job.piece)
                .unwrap_or(queue.len());
            queue.insert(
                behind,
                Make {
                    text: text.clone(),
                    speak_by: None,
                    piece: true,
                },
            );
        }
        self.make_ready.notify_one();
        Ok(asked(if made { "speaking" } else { "making" }))
    }

    /// The turn's owner has no more to say. If its last piece has already been said, its
    /// `say.done` told everybody there was more to come: they are told now that there is not.
    fn end(&self) {
        let quiet = {
            let mut turn = self.turn.lock().unwrap();
            let was_open = std::mem::replace(&mut turn.open, false);
            turn.touched = Some(Instant::now());
            was_open && turn.pending == 0
        } && !self.speaking.load(Ordering::Relaxed)
            && self.to_speak.lock().unwrap().is_empty();
        if quiet {
            self.tell_clients(
                DONE,
                serde_json::json!({ "text": "", "said": true, "more": false }),
            );
        }
    }

    /// Make these to keep, behind everything that is to be said. Returns how many were not
    /// already made.
    fn prepare(&self, texts: &[String]) -> usize {
        let mut queue = self.to_make.lock().unwrap();
        let mut queued = 0;
        for text in texts {
            let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !text.chars().any(char::is_alphanumeric)
                || self.wav(&text).exists()
                || queue.iter().any(|job| job.text == text)
            {
                continue;
            }
            queue.push_back(Make {
                text,
                speak_by: None,
                piece: false,
            });
            queued += 1;
        }
        if queued > 0 {
            self.make_ready.notify_one();
        }
        queued
    }

    /// One of an occasion's phrases, not the one said last time if there is another.
    fn remark(&self, p: &RemarkParams) -> Result<Asked, proto::Error> {
        // A thing with lines of its own is spoken to in them (`saw_dog`); see `Phrases::about`.
        let (occasion, ways) = self
            .phrases
            .about(&p.occasion, p.with.get("thing").map(String::as_str));
        if ways.is_empty() {
            return Err(invalid(format!(
                "no phrases for {:?} in {}",
                p.occasion,
                self.args.phrases.display()
            )));
        }
        // One that has not had its turn this round, and of those one that is already made if
        // any is: a robot still making a long phrases file says what it has.
        let mut turns = self.turns.lock().unwrap();
        let waiting = turns.waiting(&occasion, ways.len());
        let made: Vec<usize> = waiting
            .iter()
            .copied()
            .filter(|way| {
                phrases::fill(&ways[*way], &p.with).is_ok_and(|text| self.wav(&text).exists())
            })
            .collect();
        let pool = if made.is_empty() { &waiting } else { &made };
        let pick = pool[self.roll(pool.len())];
        let text = phrases::fill(&ways[pick], &p.with).map_err(|e| invalid(e.to_string()))?;
        let asked = self.ask(&text, p.within_s)?;
        if asked.state != "busy" {
            turns.said(&occasion, pick);
        }
        Ok(asked)
    }

    fn tell_clients(&self, method: &str, params: serde_json::Value) {
        let line = format!(
            "{}\n",
            serde_json::json!({ "jsonrpc": "2.0", "method": method, "params": params })
        );
        let clients = self.clients.lock().unwrap().clone();
        for (_, client) in clients {
            // A client that is not reading is its own loss.
            let _ = client.lock().unwrap().write_all(line.as_bytes());
        }
    }
}

fn invalid(message: String) -> proto::Error {
    proto::Error::new(proto::code::INVALID_PARAMS, message)
}

// ── The maker ────────────────────────────────────────────────────────────────

/// Parse `0-3` or `0,2,5` into processor numbers.
fn cpus(list: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.trim().parse()?, b.trim().parse()?);
                if a > b {
                    bail!("{part}: a range goes upwards");
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse()?),
        }
    }
    Ok(out)
}

/// Put the calling thread on `cpus` at the lowest priority. Threads it starts afterwards (the
/// network's own, with `--threads` above one) inherit both.
#[cfg(target_os = "linux")]
fn step_aside(cpus: &[usize], nice: i32) {
    // SAFETY: plain system calls on the calling thread, with a mask built here.
    unsafe {
        if !cpus.is_empty() {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for cpu in cpus {
                libc::CPU_SET(*cpu, &mut set);
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), ?cpus, "the maker is not pinned");
            }
        }
        // On Linux a nice value is a thread's own; 0 with PRIO_PROCESS is the calling thread.
        if libc::setpriority(libc::PRIO_PROCESS, 0, nice.clamp(0, 19)) != 0 {
            tracing::warn!(error = %std::io::Error::last_os_error(), "the maker keeps its priority");
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn step_aside(_cpus: &[usize], _nice: i32) {}

/// `ort` panics where it should return an error (a missing or too-old runtime library), and a
/// panic here would end the maker for good. What it said is kept.
fn no_panic<T>(what: impl FnOnce() -> Result<T>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(what)) {
        Ok(result) => result,
        Err(panic) => {
            let detail = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "no message".to_owned());
            Err(anyhow!("the ONNX runtime panicked: {detail}"))
        }
    }
}

/// Make the job's text into its wav in the cache. With `--first-part-s`, a text that is to be
/// said is handed to the speaker as soon as its first part is made (unless that is already
/// too late for it), and the rest is added as it is made. Returns the seconds made and
/// whether the speaker has it.
fn make(shared: &Shared, kitten: &mut Kitten, job: &Make) -> Result<(f64, bool)> {
    let args = &shared.args;
    let voice = kitten.voice(&args.voice)?;
    let mut espeak = Espeak {
        program: args.espeak.clone(),
        ..Espeak::default()
    };
    let to_say = job.piece || job.speak_by.is_some();
    let mut handed: Option<Arc<Stream>> = None;
    let mut samples = if args.first_part_s > 0.0 && to_say && kitten.in_halves() {
        let mut late = false;
        let made = no_panic(|| {
            let mut heard = |part: &[f32], to_come_s: f64| {
                if late {
                    return;
                }
                let stream = match &handed {
                    Some(stream) => stream,
                    None if job.speak_by.is_some_and(|by| Instant::now() > by) => {
                        late = true;
                        return;
                    }
                    None => {
                        let stream = Arc::new(Stream {
                            flow: Mutex::default(),
                            grew: Condvar::new(),
                        });
                        shared.to_speak.lock().unwrap().push_back(Spoken {
                            text: job.text.clone(),
                            stream: Some(stream.clone()),
                        });
                        shared.speak_ready.notify_one();
                        handed.insert(stream)
                    }
                };
                let mut flow = stream.flow.lock().unwrap();
                flow.samples.extend_from_slice(part);
                flow.to_come_s = to_come_s;
                stream.grew.notify_all();
            };
            kitten.say_in_parts(
                &job.text,
                &voice,
                args.speed,
                args.peak,
                &mut espeak,
                args.first_part_s,
                &mut heard,
            )
        });
        // Whatever became of the rest, the speaker is not left waiting for it.
        if let Some(stream) = &handed {
            let mut flow = stream.flow.lock().unwrap();
            flow.done = true;
            flow.to_come_s = 0.0;
            stream.grew.notify_all();
        }
        match made {
            Ok(samples) => samples,
            Err(e) if handed.is_some() => {
                tracing::error!(
                    text = job.text,
                    error = format!("{e:#}"),
                    "cannot make the rest of this"
                );
                return Ok((0.0, true));
            }
            Err(e) => return Err(e),
        }
    } else {
        no_panic(|| kitten.say(&job.text, &voice, args.speed, args.peak, &mut espeak))?
    };
    // Kept as any sentence is: at the peak, whatever level its first part set.
    audio::level(&mut samples, args.peak);
    std::fs::create_dir_all(&args.cache).with_context(|| format!("{}", args.cache.display()))?;
    audio::write_wav(&shared.wav(&job.text), &samples)?;
    Ok((
        samples.len() as f64 / f64::from(SAMPLE_RATE),
        handed.is_some(),
    ))
}

fn maker(shared: Arc<Shared>) {
    match cpus(&shared.args.make_cpus) {
        Ok(cpus) => step_aside(&cpus, shared.args.make_nice),
        Err(e) => tracing::warn!(error = %e, "--make-cpus not understood; the maker is not pinned"),
    }
    let idle = Duration::from_secs_f64(shared.args.unload_after_s.max(0.0));
    let mut kitten: Option<Kitten> = None;
    loop {
        let job = {
            let mut queue = shared.to_make.lock().unwrap();
            loop {
                if let Some(job) = queue.pop_front() {
                    break job;
                }
                if kitten.is_some() {
                    let (q, timeout) = shared.make_ready.wait_timeout(queue, idle).unwrap();
                    queue = q;
                    if timeout.timed_out() && queue.is_empty() {
                        kitten = None;
                        shared.loaded.store(false, Ordering::Relaxed);
                        tracing::info!("nothing to make — the network is let go");
                    }
                } else {
                    queue = shared.make_ready.wait(queue).unwrap();
                }
            }
        };

        let began = Instant::now();
        let made = if shared.wav(&job.text).exists() {
            Ok(None)
        } else {
            (|| -> Result<Option<(f64, bool)>> {
                if kitten.is_none() {
                    let loading = Instant::now();
                    kitten = Some(no_panic(|| {
                        Kitten::open(&shared.config, shared.args.threads, shared.halves())
                    })?);
                    shared.loaded.store(true, Ordering::Relaxed);
                    tracing::info!(
                        model = shared.config.model,
                        ms = loading.elapsed().as_millis(),
                        "the network is loaded"
                    );
                }
                let kitten = kitten.as_mut().expect("loaded above");
                make(&shared, kitten, &job).map(Some)
            })()
        };
        // Already with the speaker, a part at a time.
        let handed = matches!(made, Ok(Some((_, true))));
        match &made {
            Ok(Some((audio_s, _))) => {
                shared.counts.made.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    text = job.text,
                    audio_s = format!("{audio_s:.2}"),
                    took_s = format!("{:.2}", began.elapsed().as_secs_f64()),
                    "made"
                );
            }
            Ok(None) => {}
            Err(e) => {
                tracing::error!(
                    text = job.text,
                    error = format!("{e:#}"),
                    "cannot make this"
                );
                if kitten.is_none() {
                    // The network itself will not load: nothing queued can be made either, and
                    // a retry per phrase would only say so forty times.
                    *shared.broken.lock().unwrap() = Some(format!("{e:#}"));
                    shared.to_make.lock().unwrap().clear();
                }
            }
        }
        if job.piece {
            // Handed to the speaker before it stops counting as pending, so that the turn is
            // never seen to be over between the two.
            if handed {
            } else if made.is_ok() {
                shared
                    .to_speak
                    .lock()
                    .unwrap()
                    .push_back(Spoken::made(job.text));
                shared.speak_ready.notify_one();
            } else {
                shared.tell_clients(DONE, serde_json::json!({ "text": job.text, "said": false }));
            }
            let mut turn = shared.turn.lock().unwrap();
            turn.pending = turn.pending.saturating_sub(1);
            turn.touched = Some(Instant::now());
        } else if let Some(by) = job.speak_by {
            if handed {
            } else if made.is_ok() && Instant::now() <= by {
                shared
                    .to_speak
                    .lock()
                    .unwrap()
                    .push_back(Spoken::made(job.text));
                shared.speak_ready.notify_one();
            } else {
                if made.is_ok() {
                    shared.counts.late.fetch_add(1, Ordering::Relaxed);
                    tracing::info!(text = job.text, "made too late to say; kept for next time");
                }
                // Whoever asked is waiting to hear how it ended.
                shared.tell_clients(DONE, serde_json::json!({ "text": job.text, "said": false }));
            }
            shared.awaited.store(false, Ordering::Relaxed);
        }
    }
}

// ── The speaker ──────────────────────────────────────────────────────────────

/// Whose turn the body is: each sentence that moves it takes the next number, and a body
/// still coming back from the sentence before gives way to it.
static BODY_TURN: AtomicU64 = AtomicU64::new(0);

/// Bring the body back to standing after a sentence that ended `ended` seconds into `body`'s
/// movement with the head at `head`, on a thread and a connection of its own: the next
/// sentence is not kept waiting for it, and takes the body from it if it starts first.
fn settle_body(socket: PathBuf, mut body: BodySway, ended: f64, head: f64, turn: u64) {
    body.release(ended);
    std::thread::spawn(move || {
        let mut beak = Beak {
            socket,
            stream: None,
        };
        let began = Instant::now();
        let frame = Duration::from_secs_f64(FRAME_S);
        let mut tick = 0u32;
        loop {
            if BODY_TURN.load(Ordering::Relaxed) != turn {
                return;
            }
            let t = began.elapsed().as_secs_f64();
            if t >= sway::BODY_BACK_S {
                beak.body([0.0; 3], 0.0);
                return;
            }
            beak.body(body.step(ended + t, 0.0), sway::settle_head(head, t));
            tick += 1;
            if let Some(rest) = (frame * tick).checked_sub(began.elapsed()) {
                std::thread::sleep(rest);
            }
        }
    });
}

/// `robotd`, for the beak. Connected when first needed and again after it has gone away.
struct Beak {
    socket: PathBuf,
    stream: Option<UnixStream>,
}

impl Beak {
    fn connect(&mut self) -> Result<&mut UnixStream> {
        if self.stream.is_none() {
            let mut stream = UnixStream::connect(&self.socket)?;
            stream.set_write_timeout(Some(CLIENT_WRITE))?;
            stream.set_read_timeout(Some(Duration::from_millis(500)))?;
            let hello = proto::Request::call(
                proto::Id::Number(1),
                &proto::Call::Hello(proto::HelloParams {
                    api_version: proto::API_VERSION,
                    client: Some("sayd".to_owned()),
                }),
            );
            stream.write_all(format!("{}\n", serde_json::to_string(&hello)?).as_bytes())?;
            let mut answer = String::new();
            BufReader::new(stream.try_clone()?).read_line(&mut answer)?;
            self.stream = Some(stream);
        }
        Ok(self.stream.as_mut().expect("connected above"))
    }

    /// Send one opening. A `robotd` that is not there is a duck that talks with its beak
    /// shut, not one that does not talk.
    fn open(&mut self, open: f64) {
        let call = proto::Call::RobotMouth(proto::MouthParams { open });
        self.send(serde_json::to_value(proto::Request::notify(&call)));
    }

    /// Send the head's sway, `[yaw, roll]` in radians: Dukki's own notification to its own
    /// `robotd`. Another `robotd` does not know the method and lets it pass.
    fn sway(&mut self, [yaw, roll]: [f64; 2]) {
        self.send(Ok(serde_json::json!({
            "jsonrpc": "2.0",
            "method": HEAD_SWAY,
            "params": { "yaw": yaw, "roll": roll },
        })));
    }

    /// Send the body's sway, `[z, roll, pitch]` in metres and radians, the same way, with what
    /// the head's pitch is to be moved by meanwhile, radians.
    fn body(&mut self, [z, roll, pitch]: [f64; 3], head: f64) {
        self.send(Ok(serde_json::json!({
            "jsonrpc": "2.0",
            "method": BODY_SWAY,
            "params": { "z": z, "roll": roll, "pitch": pitch, "head": head },
        })));
    }

    fn send(&mut self, message: serde_json::Result<serde_json::Value>) {
        let sent = self.connect().and_then(|stream| {
            let line = format!("{}\n", message?);
            Ok(stream.write_all(line.as_bytes())?)
        });
        if sent.is_err() {
            self.stream = None;
        }
    }
}

fn speak(shared: &Shared, beak: &mut Beak, spoken: &Spoken, more: bool) -> Result<()> {
    match &spoken.stream {
        Some(stream) => speak_stream(shared, beak, &spoken.text, stream, more),
        None => speak_made(shared, beak, &spoken.text, more),
    }
}

/// Let the player finish what it has been given, within reason: the sound is a little behind
/// the clock the beak went by.
fn finish(mut player: std::process::Child, device: &str) {
    let deadline = Instant::now() + PLAY_GRACE;
    loop {
        match player.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    tracing::warn!(%status, device, "aplay failed");
                }
                break;
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_secs_f64(FRAME_S));
            }
            _ => {
                let _ = player.kill();
                let _ = player.wait();
                tracing::warn!("aplay did not finish; killed");
                break;
            }
        }
    }
}

/// Say a sentence that is still being made: what there is of it goes to the player as it
/// comes, and the beak follows the loudness of what there is so far. Should the sound catch
/// up with the maker, the player falls silent until there is more and the beak waits with it.
fn speak_stream(
    shared: &Shared,
    beak: &mut Beak,
    text: &str,
    stream: &Stream,
    more: bool,
) -> Result<()> {
    let rate = f64::from(SAMPLE_RATE);
    let mut player = Process::new("aplay")
        .args(["-q", "-D", &shared.args.device])
        .args(["-t", "raw", "-f", "S16_LE", "-c", "1"])
        .args(["-r", &SAMPLE_RATE.to_string(), "--start-delay=1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("cannot run aplay")?;
    let mut pipe = player.stdin.take().context("aplay has no way in")?;
    let expected = {
        let flow = stream.flow.lock().unwrap();
        flow.samples.len() as f64 / rate + flow.to_come_s
    };
    tracing::info!(
        text,
        duration_s = format!("{expected:.2}"),
        "saying, as it is made"
    );
    shared.tell_clients(
        STARTED,
        serde_json::json!({ "text": text, "duration_s": expected, "more": more }),
    );
    let sway = Sway::new(
        shared.roll(usize::MAX) as u64,
        expected,
        shared.args.head_roll,
        shared.args.head_yaw,
    );
    let mut body = BodySway::new(
        shared.roll(usize::MAX) as u64,
        expected,
        shared.args.body_z,
        shared.args.body_roll,
        shared.args.body_pitch,
    );
    let body_turn = BODY_TURN.fetch_add(1, Ordering::Relaxed) + 1;
    let mut body_t = 0.0;
    let mut head_at = 0.0;
    let lead = shared.args.mouth_lead_ms / 1000.0;
    let frame = Duration::from_secs_f64(FRAME_S);
    let waited = std::thread::scope(|scope| {
        // The player takes sound only as fast as it plays it, so it is fed from a thread of
        // its own and the beak's clock is never held by a full pipe.
        scope.spawn(move || {
            let mut sent = 0;
            loop {
                let (part, done) = {
                    let mut flow = stream.flow.lock().unwrap();
                    while flow.samples.len() == sent && !flow.done {
                        flow = stream.grew.wait(flow).unwrap();
                    }
                    (flow.samples[sent..].to_vec(), flow.done)
                };
                sent += part.len();
                let bytes: Vec<u8> = part
                    .iter()
                    .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
                    .collect();
                if pipe.write_all(&bytes).is_err() || done {
                    break;
                }
            }
        });
        let began = Instant::now();
        let (mut envelope, mut seen) = (Envelope::of(&[], SAMPLE_RATE), 0);
        let (mut waited, mut tick) = (0.0f64, 0u32);
        loop {
            let done = {
                let flow = stream.flow.lock().unwrap();
                if flow.samples.len() != seen {
                    seen = flow.samples.len();
                    envelope = Envelope::of(&flow.samples, SAMPLE_RATE);
                }
                flow.done
            };
            let t = began.elapsed().as_secs_f64() - waited;
            let caught_up = t > seen as f64 / rate;
            if caught_up && done {
                break;
            }
            if caught_up {
                waited += FRAME_S;
            }
            if !shared.args.no_mouth {
                let open = if caught_up {
                    0.0
                } else {
                    envelope.at(t + lead)
                };
                beak.open(open * shared.args.mouth_max.clamp(0.0, 1.0));
            }
            if sway.moves() {
                beak.sway(sway.at(t));
            }
            if body.moves() {
                let voice = if caught_up {
                    0.0
                } else {
                    envelope.at(t + lead)
                };
                let body_at = body.step(t, voice);
                body_t = t;
                head_at = sway::head(shared.args.body_head_lift, t, body_at[2]);
                beak.body(body_at, head_at);
            }
            tick += 1;
            if let Some(rest) = (frame * tick).checked_sub(began.elapsed()) {
                std::thread::sleep(rest);
            }
        }
        waited
    });
    if !shared.args.no_mouth {
        beak.open(0.0);
    }
    if sway.moves() {
        beak.sway([0.0; 2]);
    }
    if body.moves() {
        settle_body(beak.socket.clone(), body, body_t, head_at, body_turn);
    }
    if waited > 0.0 {
        tracing::info!(
            text,
            waited_s = format!("{waited:.2}"),
            "the sound caught up with the maker"
        );
    }
    finish(player, &shared.args.device);
    shared.counts.said.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn speak_made(shared: &Shared, beak: &mut Beak, text: &str, more: bool) -> Result<()> {
    let wav = shared.wav(text);
    let envelope = Envelope::from_wav(&wav)?;
    let duration = envelope.duration_s();
    let player = Process::new("aplay")
        .args(["-q", "-D", &shared.args.device])
        .arg(&wav)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("cannot run aplay")?;
    tracing::info!(text, duration_s = format!("{duration:.2}"), "saying");
    shared.tell_clients(
        STARTED,
        serde_json::json!({ "text": text, "duration_s": duration, "more": more }),
    );

    let sway = Sway::new(
        shared.roll(usize::MAX) as u64,
        duration,
        shared.args.head_roll,
        shared.args.head_yaw,
    );
    let mut body = BodySway::new(
        shared.roll(usize::MAX) as u64,
        duration,
        shared.args.body_z,
        shared.args.body_roll,
        shared.args.body_pitch,
    );
    let body_turn = BODY_TURN.fetch_add(1, Ordering::Relaxed) + 1;
    let mut body_t = 0.0;
    let mut head_at = 0.0;
    let began = Instant::now();
    let lead = shared.args.mouth_lead_ms / 1000.0;
    let frame = Duration::from_secs_f64(FRAME_S);
    let mut tick = 0u32;
    loop {
        let t = began.elapsed().as_secs_f64();
        if t > duration {
            break;
        }
        if !shared.args.no_mouth {
            beak.open(envelope.at(t + lead) * shared.args.mouth_max.clamp(0.0, 1.0));
        }
        if sway.moves() {
            beak.sway(sway.at(t));
        }
        if body.moves() {
            let body_at = body.step(t, envelope.at(t + lead));
            body_t = t;
            head_at = sway::head(shared.args.body_head_lift, t, body_at[2]);
            beak.body(body_at, head_at);
        }
        tick += 1;
        if let Some(rest) = (frame * tick).checked_sub(began.elapsed()) {
            std::thread::sleep(rest);
        }
    }
    if !shared.args.no_mouth {
        beak.open(0.0);
    }
    if sway.moves() {
        beak.sway([0.0; 2]);
    }
    if body.moves() {
        settle_body(beak.socket.clone(), body, body_t, head_at, body_turn);
    }
    finish(player, &shared.args.device);
    shared.counts.said.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn speaker(shared: Arc<Shared>) {
    let mut beak = Beak {
        socket: shared.args.robot_socket.clone(),
        stream: None,
    };
    loop {
        let spoken = {
            let mut slot = shared.to_speak.lock().unwrap();
            loop {
                if let Some(spoken) = slot.pop_front() {
                    // Set under the lock, so that there is no moment with the slot empty and
                    // nothing being said in which a second sentence could be taken.
                    shared.speaking.store(true, Ordering::Relaxed);
                    break spoken;
                }
                slot = shared.speak_ready.wait(slot).unwrap();
            }
        };
        let text = spoken.text.clone();
        let said = speak(&shared, &mut beak, &spoken, shared.more());
        if let Err(e) = &said {
            tracing::error!(text, error = format!("{e:#}"), "cannot say this");
        }
        // The owner of a turn has its few seconds from the end of each piece.
        shared.turn.lock().unwrap().touched = Some(Instant::now());
        let more = shared.more();
        shared.speaking.store(false, Ordering::Relaxed);
        shared.tell_clients(
            DONE,
            serde_json::json!({ "text": text, "said": said.is_ok(), "more": more }),
        );
    }
}

// ── The server ───────────────────────────────────────────────────────────────

fn give_to_group(socket: &Path, group: &str) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let name = CString::new(group).map_err(std::io::Error::other)?;
    // SAFETY: as in expressd: `getgrnam` returns a pointer into storage it owns, read at once,
    // before any other thread of this process is started.
    let entry = unsafe { libc::getgrnam(name.as_ptr()) };
    if entry.is_null() {
        return Err(std::io::Error::other(format!(
            "no {group} group on this system"
        )));
    }
    // SAFETY: checked non-null above.
    let gid = unsafe { (*entry).gr_gid };
    let path = CString::new(socket.as_os_str().as_bytes()).map_err(std::io::Error::other)?;
    // SAFETY: a valid C string path; `-1` leaves the owner alone.
    if unsafe { libc::chown(path.as_ptr(), u32::MAX, gid) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn bind(socket: &Path) -> Result<UnixListener> {
    if let Some(parent) = socket.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if socket.exists() {
        let _ = std::fs::remove_file(socket);
    }
    let listener =
        UnixListener::bind(socket).with_context(|| format!("binding {}", socket.display()))?;
    std::fs::set_permissions(socket, std::fs::Permissions::from_mode(SOCKET_MODE))?;
    if let Err(e) = give_to_group(socket, GROUP) {
        tracing::warn!(error = %e, group = GROUP, "the say socket stays private to sayd");
    }
    tracing::info!(path = %socket.display(), "serving say.*");
    Ok(listener)
}

fn params<T: for<'de> Deserialize<'de>>(request: &proto::Request) -> Result<T, proto::Error> {
    serde_json::from_value(request.params.clone().unwrap_or(serde_json::json!({})))
        .map_err(|e| proto::Error::new(proto::code::INVALID_PARAMS, e.to_string()))
}

fn handle(request: &proto::Request, shared: &Shared) -> Result<serde_json::Value, proto::Error> {
    let done = |asked: Asked| Ok(serde_json::to_value(asked).unwrap_or_default());
    match request.method.as_str() {
        TEXT => {
            let p: TextParams = params(request)?;
            if p.part || p.more {
                done(shared.piece(&p.text, p.part, p.more)?)
            } else {
                done(shared.ask(&p.text, p.within_s)?)
            }
        }
        END => {
            shared.end();
            Ok(serde_json::json!({ "state": "ended" }))
        }
        PREPARE => {
            let p: PrepareParams = params(request)?;
            Ok(serde_json::json!({ "queued": shared.prepare(&p.texts), "of": p.texts.len() }))
        }
        REMARK => done(shared.remark(&params(request)?)?),
        STATUS => Ok(serde_json::json!({
            "speaking": shared.speaking.load(Ordering::Relaxed),
            "to_make": shared.to_make.lock().unwrap().len(),
            "loaded": shared.loaded.load(Ordering::Relaxed),
            "broken": *shared.broken.lock().unwrap(),
            "model": shared.config.model,
            "voice": shared.sound.voice,
            "speed": shared.args.speed,
            "cache": shared.args.cache,
            "kept": std::fs::read_dir(&shared.args.cache).map_or(0, |d| {
                d.flatten()
                    .filter(|e| e.path().extension().is_some_and(|x| x == "wav"))
                    .count()
            }),
            "occasions": shared.phrases.occasions().collect::<Vec<_>>(),
            "made": shared.counts.made.load(Ordering::Relaxed),
            "said": shared.counts.said.load(Ordering::Relaxed),
            "late": shared.counts.late.load(Ordering::Relaxed),
        })),
        other => Err(proto::Error::new(
            proto::code::METHOD_NOT_FOUND,
            format!("sayd has no {other}"),
        )),
    }
}

fn connection(stream: UnixStream, id: u64, shared: &Shared) -> Result<()> {
    let reader = BufReader::new(stream.try_clone()?);
    stream.set_write_timeout(Some(CLIENT_WRITE))?;
    let writer = Arc::new(Mutex::new(stream));
    shared.clients.lock().unwrap().push((id, writer.clone()));
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<proto::Request>(line.trim()) {
            Ok(request) => {
                let id = request.id.clone();
                match handle(&request, shared) {
                    Ok(result) => proto::Response::ok(id, &result),
                    Err(e) => proto::Response::err(id, e),
                }
            }
            Err(e) => proto::Response::err(
                None,
                proto::Error::new(proto::code::PARSE_ERROR, e.to_string()),
            ),
        };
        let mut out = serde_json::to_vec(&response)?;
        out.push(b'\n');
        writer.lock().unwrap().write_all(&out)?;
    }
    Ok(())
}

fn serve(args: Args) -> Result<()> {
    let config = Config::read(&args.model_dir)?;
    let phrases = if args.phrases.exists() {
        Phrases::load(&args.phrases)?
    } else {
        tracing::info!(path = %args.phrases.display(), "no phrases file: say.text only");
        Phrases::default()
    };
    let listener = bind(&args.socket)?;
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)
        | 1;
    let shared = Arc::new(Shared {
        sound: config.sound(&args.voice, args.speed),
        config,
        phrases,
        args,
        to_make: Mutex::default(),
        make_ready: Condvar::new(),
        to_speak: Mutex::default(),
        turn: Mutex::default(),
        speak_ready: Condvar::new(),
        speaking: AtomicBool::new(false),
        awaited: AtomicBool::new(false),
        loaded: AtomicBool::new(false),
        broken: Mutex::default(),
        clients: Mutex::default(),
        turns: Mutex::default(),
        dice: Mutex::new(seed),
        counts: Counts::default(),
    });
    tracing::info!(
        model = shared.config.model,
        voice = shared.sound.voice,
        cache = %shared.args.cache.display(),
        "sayd"
    );

    // Every phrase that needs nothing filled in is made before anybody asks for it, behind
    // whatever is asked for meanwhile.
    {
        let mut queue = shared.to_make.lock().unwrap();
        for phrase in shared.phrases.fixed() {
            if !shared.wav(phrase).exists() {
                queue.push_back(Make {
                    text: phrase.to_owned(),
                    speak_by: None,
                    piece: false,
                });
            }
        }
        if !queue.is_empty() {
            tracing::info!(phrases = queue.len(), "phrases to make");
        }
    }
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("maker".into())
            .spawn(move || maker(shared))?;
    }
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("speaker".into())
            .spawn(move || speaker(shared))?;
    }
    shared.make_ready.notify_one();

    let mut next = 0u64;
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                next += 1;
                let (id, shared) = (next, shared.clone());
                std::thread::spawn(move || {
                    if let Err(e) = connection(stream, id, &shared) {
                        tracing::debug!(error = %e, "say client ended");
                    }
                    shared.clients.lock().unwrap().retain(|(c, _)| *c != id);
                });
            }
            Err(e) => tracing::warn!(error = %e, "accept failed"),
        }
    }
    Ok(())
}

// ── The client ───────────────────────────────────────────────────────────────

fn client(socket: &Path, method: &str, params: serde_json::Value, wait: bool) -> Result<()> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to {} (is sayd running?)", socket.display()))?;
    let request =
        serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
    stream.write_all(format!("{request}\n").as_bytes())?;
    let mut said: Option<String> = None;
    for line in BufReader::new(stream).lines() {
        let line = line?;
        let value: serde_json::Value = serde_json::from_str(line.trim())?;
        if value.get("id").is_some_and(|id| !id.is_null()) {
            let response: proto::Response = serde_json::from_value(value)?;
            if let Some(e) = response.error {
                bail!("{}", e.message);
            }
            let result = response.result.unwrap_or_default();
            println!("{}", serde_json::to_string_pretty(&result)?);
            let state = result.get("state").and_then(|s| s.as_str()).unwrap_or("");
            if !wait || !matches!(state, "speaking" | "making") {
                return Ok(());
            }
            said = result
                .get("text")
                .and_then(|t| t.as_str())
                .map(str::to_owned);
        } else if value.get("method").and_then(|m| m.as_str()) == Some(DONE)
            && value.pointer("/params/text").and_then(|t| t.as_str()) == said.as_deref()
        {
            if value.pointer("/params/said") == Some(&serde_json::Value::Bool(false)) {
                println!("not said: made too late, or could not be played (journalctl -u sayd)");
            }
            return Ok(());
        }
    }
    Ok(())
}

/// Peak resident memory of this process, megabytes, where the kernel says.
fn peak_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

fn make_here(args: &Args, text: &str, out: Option<&Path>, times: usize) -> Result<()> {
    if let Ok(cpus) = cpus(&args.make_cpus) {
        step_aside(&cpus, args.make_nice);
    }
    let config = Config::read(&args.model_dir)?;
    let loading = Instant::now();
    let mut kitten = no_panic(|| {
        Kitten::open(
            &config,
            args.threads,
            args.words_only || args.first_part_s > 0.0,
        )
    })?;
    let load_s = loading.elapsed().as_secs_f64();
    let voice = kitten.voice(&args.voice)?;
    let mut espeak = Espeak {
        program: args.espeak.clone(),
        ..Espeak::default()
    };
    let mut samples = Vec::new();
    let mut took = Vec::new();
    // In parts: how long until the first part was made, and how much sound that was.
    let mut first = Vec::new();
    for _ in 0..times.max(1) {
        let began = Instant::now();
        samples = if args.first_part_s > 0.0 && kitten.in_halves() {
            let mut at = None;
            let mut heard = |part: &[f32], _: f64| {
                at.get_or_insert((began.elapsed().as_secs_f64(), part.len()));
            };
            let all = no_panic(|| {
                kitten.say_in_parts(
                    text,
                    &voice,
                    args.speed,
                    args.peak,
                    &mut espeak,
                    args.first_part_s,
                    &mut heard,
                )
            })?;
            first.extend(at);
            all
        } else {
            no_panic(|| kitten.say(text, &voice, args.speed, args.peak, &mut espeak))?
        };
        took.push(began.elapsed().as_secs_f64());
    }
    first.sort_by(|a, b| a.0.total_cmp(&b.0));
    let first = first.get(first.len() / 2).copied();
    let audio_s = samples.len() as f64 / f64::from(SAMPLE_RATE);
    took.sort_by(f64::total_cmp);
    let median = took[took.len() / 2];
    println!(
        "{}",
        serde_json::json!({
            "model": config.model,
            "voice": voice.id,
            "threads": args.threads,
            "words_only": kitten.in_halves(),
            "first_part_made_s": first.map(|(s, _)| (s * 1000.0).round() / 1000.0),
            "first_part_audio_s": first
                .map(|(_, n)| (n as f64 / f64::from(SAMPLE_RATE) * 1000.0).round() / 1000.0),
            "cpus": args.make_cpus,
            "load_s": (load_s * 1000.0).round() / 1000.0,
            "audio_s": (audio_s * 1000.0).round() / 1000.0,
            "best_s": (took[0] * 1000.0).round() / 1000.0,
            "median_s": (median * 1000.0).round() / 1000.0,
            "worst_s": (took[took.len() - 1] * 1000.0).round() / 1000.0,
            "times_real_time": ((audio_s / median) * 100.0).round() / 100.0,
            "peak_mb": peak_mb().map(|m| m.round()),
        })
    );
    if let Some(out) = out {
        audio::write_wav(out, &samples)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    match args.command.clone() {
        None => serve(args),
        Some(Command::Say {
            wait,
            within_s,
            text,
        }) => client(
            &args.socket,
            TEXT,
            serde_json::to_value(TextParams {
                text: text.join(" "),
                within_s,
                part: false,
                more: false,
            })?,
            wait,
        ),
        Some(Command::Remark {
            wait,
            occasion,
            with,
        }) => {
            let with = with
                .iter()
                .map(|pair| {
                    pair.split_once('=')
                        .map(|(k, v)| (k.to_owned(), v.to_owned()))
                        .with_context(|| format!("expected name=value, got {pair:?}"))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            client(
                &args.socket,
                REMARK,
                serde_json::to_value(RemarkParams {
                    occasion,
                    with,
                    within_s: None,
                })?,
                wait,
            )
        }
        Some(Command::Status) => client(&args.socket, STATUS, serde_json::json!({}), false),
        Some(Command::Make { out, times, text }) => {
            make_here(&args, &text.join(" "), out.as_deref(), times)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_of_processors_is_ranges_and_single_ones() {
        assert_eq!(cpus("0-3").unwrap(), [0, 1, 2, 3]);
        assert_eq!(cpus("0, 2,5-6").unwrap(), [0, 2, 5, 6]);
        assert!(cpus("").unwrap().is_empty());
        assert!(cpus("3-0").is_err());
        assert!(cpus("big").is_err());
    }

    #[test]
    fn a_turn_is_held_while_pieces_are_owed_or_sounding_and_let_go_when_its_owner_is_quiet() {
        let long_ago = Instant::now().checked_sub(TURN_IDLE * 2);
        let mut turn = Turn {
            open: true,
            pending: 0,
            touched: Some(Instant::now()),
        };
        assert!(turn.held(false));
        // A long piece being said is not its owner gone quiet.
        turn.touched = long_ago;
        assert!(turn.held(true));
        assert!(!turn.held(false));
        assert!(!turn.open, "a turn let go stays let go");
        // The last piece (no more to come) still to be made: held until it is handed over.
        let mut last = Turn {
            open: false,
            pending: 1,
            touched: long_ago,
        };
        assert!(last.held(false));
        last.pending = 0;
        assert!(!last.held(false));
    }

    #[test]
    fn a_piece_says_so_and_a_plain_sentence_does_not() {
        let plain: TextParams = serde_json::from_str(r#"{"text":"Hello."}"#).unwrap();
        assert!(!plain.part && !plain.more);
        let piece: TextParams =
            serde_json::from_str(r#"{"text":"Oh!","more":true,"sees":[]}"#).unwrap();
        assert!(piece.more && !piece.part);
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            serde_json::json!({ "text": "Hello." })
        );
    }
}
