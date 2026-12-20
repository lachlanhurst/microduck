//! `thinkd`: what Dukki says, written by a small language model as it is said.
//!
//! It sits between whoever wants a word said and `sayd`, and speaks `sayd`'s protocol on both
//! sides, so that `autod` needs to know nothing but a different socket
//! (`--say-socket /run/thinkd/think.sock`):
//!
//! - **`say.remark`** is the one request it answers itself. The occasion, the thing it is
//!   about and what the camera sees (`sees`, which `sayd` does not read) are made into a
//!   situation with what `thinkd` knows of the body and remembers of the day
//!   ([`think::mind`]), the model writes a reply to it on the NPU, and the reply is cut into
//!   pieces as it arrives ([`think::pieces`]) and handed to `sayd` a piece at a time as one
//!   turn. A reply that starts with an opener `sayd` already has as sound is heard a third of
//!   a second after it was asked for.
//! - **Everything else** (`say.text`, `say.status`) goes to `sayd` as it came, and `sayd`'s
//!   answer comes back.
//! - **What `sayd` announces** (`say.started`, `say.done`) is passed to every client, so that
//!   `autod` knows when the duck is talking as it did before.
//!
//! **The duck is never left without words because of this daemon.** A remark is passed on to
//! `sayd`, to be answered from the written phrases as before, whenever the model cannot
//! answer it: the model or its runtime is not there, the occasion is not one it was tuned on,
//! or the run failed. With `thinkd` itself away `autod` finds no socket and says nothing until
//! systemd has it back.
//!
//! **Nothing here can hold up the walk.** `thinkd` talks to `robotd` only to ask after the
//! battery and the motors every so often, and takes from the control loop nothing but
//! processor time: the model's own threads are kept to two of the big cores (`--cpus`), and
//! are busy for about a second a remark.
//!
//! **The eye shows the mood.** Each remark the model is asked for has a mood, and `expressd`
//! is asked to show it on the eye as the writing starts, so the colour changes a second before
//! the first word: [`think::eyes`] has the look for each. It is shown for `--eye-s` seconds and
//! then the eye goes back to the robot's state, unless another remark has come. An `expressd`
//! that is not there costs a line in the journal and nothing else.
//!
//! One remark at a time. While one is being written or said, another is answered `busy`, as
//! `sayd` answers.
//!
//! `thinkd remark saw thing=dog --wait` and `thinkd status` are a client for the socket, and
//! `thinkd look` shows the moods on the eye one after another, to see what each looks like.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use duck_ipc_proto as proto;
use serde_json::{Value, json};
use think::mind::{Asked, Mind};
use think::pieces::{Split, Splitter};
use think::rkllm::{self, Llm, Options};
use think::situation::{self, Doing, Mood, Readings};

const SOCKET: &str = "/run/thinkd/think.sock";
const SAY_SOCKET: &str = "/run/sayd/say.sock";
const SOCKET_MODE: u32 = 0o660;
/// Whoever may drive the robot may have it speak, as with `sayd`'s socket.
const GROUP: &str = "robot";

const REMARK: &str = "say.remark";
const TEXT: &str = "say.text";
const END: &str = "say.end";
const PREPARE: &str = "say.prepare";
const STARTED: &str = "say.started";
const DONE: &str = "say.done";
const STATUS: &str = "think.status";

/// How long a client or `sayd` that has stopped reading may hold up a line meant for it.
const WRITE: Duration = Duration::from_millis(100);
/// How long `sayd` has to say whether it takes the first piece of a turn. It answers in well
/// under a millisecond; this is for a `sayd` that has hung.
const TAKEN: Duration = Duration::from_millis(500);
/// How often a `sayd` that is not there is looked for.
const RETRY: Duration = Duration::from_secs(2);
/// After `sayd` says a piece has more to come, the next is taken to be on its way this long.
const BETWEEN: Duration = Duration::from_secs(4);
/// Kept busy this long past the end `sayd` gave for a piece, for the player's lag.
const TAIL: Duration = Duration::from_millis(300);

#[derive(Clone, Copy, ValueEnum)]
enum SplitArg {
    Whole,
    Sentence,
    Clause,
}

impl From<SplitArg> for Split {
    fn from(split: SplitArg) -> Self {
        match split {
            SplitArg::Whole => Split::Whole,
            SplitArg::Sentence => Split::Sentence,
            SplitArg::Clause => Split::Clause,
        }
    }
}

#[derive(Parser, Clone)]
#[command(about = "What Dukki says, written by a language model: the daemon, and a client for it")]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// The model, converted for this chip, tuned on the lines of `think/lines`.
    #[arg(long, default_value = "/opt/robot/llm/models/dukki.rkllm")]
    model: PathBuf,
    /// The RKLLM runtime, if not where `setup-llm.sh` puts it.
    #[arg(long)]
    lib: Option<PathBuf>,
    /// The openers the model starts its replies with, a line each (`think-data` writes the
    /// file). `sayd` is asked to have them ready as sound. A file that is not there is no
    /// openers: replies are still spoken, their first words later.
    #[arg(long, default_value = "/opt/robot/llm/openers.txt")]
    openers: PathBuf,
    /// The processors the model's own threads may use, as `4,5` or `4-5`. Two of the big
    /// cores: fewer and the runtime starves itself, all four and it spins on them.
    #[arg(long, default_value = "4,5")]
    cpus: String,
    /// Where a reply may be cut into pieces for the voice.
    #[arg(long, value_enum, default_value = "clause")]
    split: SplitArg,
    /// The most tokens of reply.
    #[arg(long, default_value_t = 64)]
    max_new: i32,
    /// The most tokens of prompt and reply together; what the model was converted with.
    #[arg(long, default_value_t = 1024)]
    max_context: i32,
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,
    #[arg(long, default_value_t = 40)]
    top_k: i32,
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    /// Leans the model away from words already in front of it, its own last replies among
    /// them.
    #[arg(long, default_value_t = 1.1)]
    repeat_penalty: f32,
    /// How many times a reply is written before one whose line was said lately is said
    /// anyway. 1: whatever comes first is said.
    #[arg(long, default_value_t = 2)]
    tries: u32,
    /// How often `robotd` is asked after the battery and the motors, seconds.
    #[arg(long, default_value_t = 20.0)]
    health_every_s: f64,
    /// This daemon's socket (the client subcommands use it too).
    #[arg(long, default_value = SOCKET)]
    socket: PathBuf,
    /// `sayd`'s socket.
    #[arg(long, default_value = SAY_SOCKET)]
    say_socket: PathBuf,
    /// `robotd`'s socket, for the battery and the motors.
    #[arg(long, default_value = proto::socket::ROBOT)]
    robot_socket: PathBuf,
    /// `expressd`'s socket, for the eye.
    #[arg(long, default_value = think::eyes::SOCKET)]
    eye_socket: PathBuf,
    /// How long the eye shows the mood of a remark, seconds from when it was asked for. With
    /// the duck talking every ten seconds or so the eye is then always in a mood while it is on
    /// its own, and back to showing standing and walking half a minute after it goes quiet.
    /// 0: the eye is left alone.
    #[arg(long, default_value_t = 30.0)]
    eye_s: f64,
}

#[derive(Subcommand, Clone)]
enum Command {
    /// Ask the daemon for a remark: `thinkd remark saw thing=dog --sees dog:0.9:0.5`.
    Remark {
        /// Come back only when it has been said (or will not be).
        #[arg(long)]
        wait: bool,
        /// What the camera has in view, as `label[:metres[:radians to the left]]`.
        #[arg(long)]
        sees: Vec<String>,
        occasion: String,
        /// What the remark is about, as `thing=dog`.
        with: Vec<String>,
    },
    /// What the daemon has and is doing.
    Status,
    /// Show a mood on the eye, or with none named each in turn: `thinkd look grumpy`.
    Look {
        /// One of the moods; none is all of them, one after another.
        mood: Option<String>,
        /// How long each is shown.
        #[arg(long, default_value_t = 4.0)]
        seconds: f64,
    },
}

// ── What is shared ───────────────────────────────────────────────────────────

/// Who an answer from `sayd` is for.
enum Route {
    /// A client's own request, passed on: the answer goes back under the client's id.
    Client {
        client: u64,
        id: Value,
    },
    /// The first piece of a turn: the writer is waiting to hear whether it was taken.
    Taken(mpsc::Sender<bool>),
    /// A remark the model could not answer, passed on after its client was told `thinking`:
    /// if `sayd` will not say it either, the clients are told nothing is coming.
    PassedOn,
    Nobody,
}

/// The model, as far as it has got.
#[derive(Clone, Debug, PartialEq)]
enum Model {
    Loading,
    Ready {
        load_s: f64,
    },
    /// Why it cannot be used.
    Broken(String),
}

#[derive(Default)]
struct Counts {
    asked: AtomicU64,
    written: AtomicU64,
    passed_on: AtomicU64,
    busy: AtomicU64,
    refused: AtomicU64,
    again: AtomicU64,
    failed: AtomicU64,
}

/// A remark to write.
struct Job {
    params: Value,
    asked: Asked,
    at: Instant,
}

struct Shared {
    args: Args,
    openers: Vec<String>,
    clients: Mutex<Vec<(u64, Arc<Mutex<UnixStream>>)>>,
    /// `sayd`, to write to; `None` while it is away.
    sayd: Mutex<Option<UnixStream>>,
    routes: Mutex<HashMap<u64, Route>>,
    next_id: AtomicU64,
    /// A remark is being written.
    writing: AtomicBool,
    /// `sayd` is speaking, or between two pieces, until about then.
    sounding: Mutex<Option<Instant>>,
    jobs: Mutex<mpsc::Sender<Job>>,
    /// What `robotd` last said of the battery, the motors and the head.
    body: Mutex<Readings>,
    model: Mutex<Model>,
    counts: Counts,
    /// The last remark written, for `think.status`.
    last: Mutex<Value>,
    /// The eye did not take the last mood: said once, until it takes one again.
    eye_away: AtomicBool,
}

impl Shared {
    /// Send `sayd` a request, its answer to go to `route`.
    fn to_sayd(&self, method: &str, params: &Value, route: Route) -> Result<()> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let line = format!(
            "{}\n",
            json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
        );
        let mut sayd = self.sayd.lock().unwrap();
        let Some(stream) = sayd.as_mut() else {
            bail!("sayd is not there");
        };
        self.routes.lock().unwrap().insert(id, route);
        if let Err(e) = stream.write_all(line.as_bytes()) {
            self.routes.lock().unwrap().remove(&id);
            *sayd = None;
            bail!("sayd went away: {e}");
        }
        Ok(())
    }

    fn tell(&self, client: u64, message: &Value) {
        let found = self
            .clients
            .lock()
            .unwrap()
            .iter()
            .find(|(id, _)| *id == client)
            .map(|(_, stream)| stream.clone());
        if let Some(stream) = found {
            // A client that is not reading is its own loss.
            let _ = stream
                .lock()
                .unwrap()
                .write_all(format!("{message}\n").as_bytes());
        }
    }

    fn tell_all(&self, message: &Value) {
        let line = format!("{message}\n");
        let clients = self.clients.lock().unwrap().clone();
        for (_, client) in clients {
            let _ = client.lock().unwrap().write_all(line.as_bytes());
        }
    }

    /// Nothing is coming of the remark the clients were told was on its way.
    fn nothing_said(&self) {
        self.tell_all(&json!({
            "jsonrpc": "2.0",
            "method": DONE,
            "params": { "text": "", "said": false, "more": false },
        }));
    }

    fn sounding(&self, now: Instant) -> bool {
        self.sounding
            .lock()
            .unwrap()
            .is_some_and(|until| now < until)
    }

    /// One piece of a turn to `sayd`. The first is waited on: `false` if `sayd` is saying
    /// something else and will not take it.
    fn piece(&self, text: &str, part: bool) -> Result<bool> {
        let params = json!({ "text": text, "part": part, "more": true });
        if part {
            self.to_sayd(TEXT, &params, Route::Nobody)?;
            return Ok(true);
        }
        let (tx, rx) = mpsc::channel();
        self.to_sayd(TEXT, &params, Route::Taken(tx))?;
        Ok(rx.recv_timeout(TAKEN).unwrap_or(false))
    }
}

// ── sayd's side ──────────────────────────────────────────────────────────────

/// What `sayd` made of a request to speak: taken, unless it answered an error or `busy`.
fn taken(answer: &Value) -> bool {
    answer.get("error").is_none_or(Value::is_null)
        && answer.pointer("/result/state").and_then(Value::as_str) != Some("busy")
}

fn from_sayd(shared: &Shared, message: Value) {
    let id = message.get("id").filter(|id| !id.is_null());
    if let Some(id) = id {
        let route = id
            .as_u64()
            .and_then(|id| shared.routes.lock().unwrap().remove(&id));
        match route {
            Some(Route::Client { client, id }) => {
                let mut message = message;
                message["id"] = id;
                shared.tell(client, &message);
            }
            Some(Route::Taken(waiting)) => {
                let _ = waiting.send(taken(&message));
            }
            Some(Route::PassedOn) => {
                if !taken(&message) {
                    tracing::info!(answer = %message, "sayd has nothing to say to it either");
                    shared.nothing_said();
                }
            }
            Some(Route::Nobody) | None => {}
        }
        return;
    }
    // Something `sayd` tells everybody: followed here, and passed to our clients as it came.
    let now = Instant::now();
    let more = message.pointer("/params/more").and_then(Value::as_bool) == Some(true);
    match message.get("method").and_then(Value::as_str) {
        Some(STARTED) => {
            let seconds = message
                .pointer("/params/duration_s")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                .clamp(0.0, 60.0);
            let gap = if more { BETWEEN } else { TAIL };
            *shared.sounding.lock().unwrap() = Some(now + Duration::from_secs_f64(seconds) + gap);
        }
        Some(DONE) => {
            *shared.sounding.lock().unwrap() = more.then_some(now + BETWEEN);
        }
        _ => {}
    }
    shared.tell_all(&message);
}

/// Keep a connection to `sayd`, and read what it says.
fn upstream(shared: &Shared) {
    let mut told = false;
    loop {
        match UnixStream::connect(&shared.args.say_socket) {
            Ok(stream) => {
                let reader = match stream.try_clone() {
                    Ok(reader) => reader,
                    Err(e) => {
                        tracing::warn!(error = %e, "cannot read from sayd");
                        std::thread::sleep(RETRY);
                        continue;
                    }
                };
                let _ = stream.set_write_timeout(Some(WRITE));
                *shared.sayd.lock().unwrap() = Some(stream);
                told = false;
                tracing::info!(socket = %shared.args.say_socket.display(), "sayd is there");
                if !shared.openers.is_empty()
                    && let Err(e) =
                        shared.to_sayd(PREPARE, &json!({ "texts": shared.openers }), Route::Nobody)
                {
                    tracing::warn!(error = %e, "the openers were not asked for");
                }
                for line in BufReader::new(reader).lines() {
                    let Ok(line) = line else { break };
                    if let Ok(message) = serde_json::from_str::<Value>(line.trim()) {
                        from_sayd(shared, message);
                    }
                }
                *shared.sayd.lock().unwrap() = None;
                // Whoever was waiting on an answer waits no longer.
                shared.routes.lock().unwrap().clear();
                *shared.sounding.lock().unwrap() = None;
                tracing::warn!("sayd went away");
            }
            Err(e) => {
                if !told {
                    tracing::warn!(error = %e, socket = %shared.args.say_socket.display(), "no sayd; looking for it");
                    told = true;
                }
            }
        }
        std::thread::sleep(RETRY);
    }
}

// ── The eye ──────────────────────────────────────────────────────────────────

/// Ask `expressd` to show a mood on the eye for `seconds`.
fn show(socket: &Path, mood: Mood, seconds: f64) -> Result<()> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to {}", socket.display()))?;
    stream.set_write_timeout(Some(WRITE))?;
    stream.set_read_timeout(Some(Duration::from_secs(1)))?;
    let request = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": think::eyes::SET,
        "params": think::eyes::set(mood, seconds),
    });
    stream.write_all(format!("{request}\n").as_bytes())?;
    let mut reply = String::new();
    BufReader::new(stream).read_line(&mut reply)?;
    let answer: Value = serde_json::from_str(reply.trim()).context("expressd's answer")?;
    if let Some(error) = answer.get("error").filter(|e| !e.is_null()) {
        bail!("expressd: {error}");
    }
    Ok(())
}

/// The mood of the remark being written, on the eye. Asked from a thread of its own: the
/// writer has a reply to write, and an `expressd` that has hung is not to hold up a word of it.
fn eye(shared: &Arc<Shared>, mood: Mood) {
    let seconds = shared.args.eye_s;
    if !seconds.is_finite() || seconds <= 0.0 {
        return;
    }
    let shared = shared.clone();
    let asked = std::thread::Builder::new()
        .name("eye".into())
        .spawn(move || match show(&shared.args.eye_socket, mood, seconds) {
            Ok(()) => {
                if shared.eye_away.swap(false, Ordering::Relaxed) {
                    tracing::info!("the eye takes the mood again");
                }
            }
            Err(e) => {
                if !shared.eye_away.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        error = format!("{e:#}"),
                        "the eye did not take the mood; the words are said all the same"
                    );
                }
            }
        });
    if let Err(e) = asked {
        tracing::debug!(error = %e, "no thread for the eye");
    }
}

// ── The body ─────────────────────────────────────────────────────────────────

/// Ask `robotd` how the robot is.
fn health(socket: &Path) -> Result<proto::HealthResult> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_write_timeout(Some(Duration::from_secs(1)))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let hello = proto::Request::call(
        proto::Id::Number(1),
        &proto::Call::Hello(proto::HelloParams {
            api_version: proto::API_VERSION,
            client: Some("thinkd".to_owned()),
        }),
    );
    let ask = proto::Request::call(proto::Id::Number(2), &proto::Call::RobotHealth);
    stream.write_all(
        format!(
            "{}\n{}\n",
            serde_json::to_string(&hello)?,
            serde_json::to_string(&ask)?
        )
        .as_bytes(),
    )?;
    // The answer to the hello comes first, and anything `robotd` announces may come between.
    for line in BufReader::new(stream).lines().take(200) {
        let line = line?;
        let Ok(response) = serde_json::from_str::<proto::Response>(line.trim()) else {
            continue;
        };
        if response.id != Some(proto::Id::Number(2)) {
            continue;
        }
        if let Some(error) = response.error {
            bail!("{}", error.message);
        }
        return Ok(serde_json::from_value(response.result.unwrap_or_default())?);
    }
    bail!("robotd did not answer")
}

/// The part of the readings that is the body's, from `robotd`'s health.
fn body_of(health: &proto::HealthResult) -> Readings {
    Readings {
        battery_percent: health.battery.as_ref().map(|b| b.percent as f32),
        motor_max_c: health.motors.as_ref().map(|m| m.max_c as f32),
        cpu_c: health.cpu_temp_c.map(|c| c as f32),
        ..Readings::default()
    }
}

fn body(shared: &Shared) {
    let every = Duration::from_secs_f64(shared.args.health_every_s.clamp(1.0, 3600.0));
    let mut missed = 0u32;
    loop {
        match health(&shared.args.robot_socket) {
            Ok(health) => {
                missed = 0;
                *shared.body.lock().unwrap() = body_of(&health);
            }
            Err(e) => {
                missed += 1;
                tracing::debug!(
                    error = format!("{e:#}"),
                    "robotd did not say how the robot is"
                );
                // What was read a minute ago is not how the robot is now.
                if missed == 3 {
                    *shared.body.lock().unwrap() = Readings::default();
                }
            }
        }
        std::thread::sleep(every);
    }
}

/// The hour of the day where the robot is.
fn hour_now() -> Option<u8> {
    // SAFETY: `localtime_r` fills in the struct it is given from a time that is ours.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut local: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut local).is_null() {
            return None;
        }
        u8::try_from(local.tm_hour).ok()
    }
}

fn unix_now_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ── The writer ───────────────────────────────────────────────────────────────

/// Parse `4,5` or `4-7` into processor numbers.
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

fn open(args: &Args) -> Result<Llm> {
    let options = Options {
        max_context: args.max_context,
        max_new_tokens: args.max_new,
        top_k: args.top_k,
        top_p: args.top_p,
        temperature: args.temperature,
        repeat_penalty: args.repeat_penalty,
        cpus: cpus(&args.cpus).context("--cpus")?,
        ..Options::default()
    };
    let mut llm = Llm::open(args.lib.as_deref(), &args.model, &options)?;
    // What the model was tuned with, written out, so that the file's own template (which
    // names another assistant) is never used.
    let (system, prefix, postfix) = rkllm::chatml(situation::SYSTEM, false);
    llm.set_chat_template(&system, &prefix, &postfix)?;
    Ok(llm)
}

/// How one writing of a reply ended.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Went {
    /// Its pieces went to `sayd`.
    Well,
    /// Its line was said lately: nothing of it was handed over (but an opener, at most).
    HeardLately,
    /// `sayd` is saying something else, or is not there.
    Refused,
}

/// One writing of a reply, its pieces going to `sayd` as the model writes them.
struct Writing<'a> {
    shared: &'a Shared,
    mind: &'a Mind,
    /// The pieces handed to `sayd` so far this remark, over every try.
    handed: &'a mut Vec<String>,
    /// A repeated line is said anyway.
    last_try: bool,
    /// The line (the first piece that is not an opener) has been looked at.
    line_seen: bool,
    went: Went,
    began: Instant,
    first_token_s: Option<f64>,
    first_piece_s: &'a mut Option<f64>,
    /// Everything the model wrote this try.
    wrote: String,
}

impl Writing<'_> {
    fn opener(&self, piece: &str) -> bool {
        self.shared.openers.iter().any(|opener| opener == piece)
    }

    fn piece(&mut self, piece: String) {
        if self.went != Went::Well {
            return;
        }
        if self.opener(&piece) {
            // One opener a remark, however many times it is written.
            if self.handed.iter().any(|said| self.opener(said)) {
                return;
            }
        } else if !self.line_seen {
            self.line_seen = true;
            if !self.last_try && self.mind.heard_lately(&piece) {
                self.went = Went::HeardLately;
                return;
            }
        }
        match self.shared.piece(&piece, !self.handed.is_empty()) {
            Ok(true) => {
                self.first_piece_s
                    .get_or_insert(self.began.elapsed().as_secs_f64());
                self.handed.push(piece);
            }
            Ok(false) => self.went = Went::Refused,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "a piece did not reach sayd");
                self.went = Went::Refused;
            }
        }
    }
}

fn round(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// Write the reply to one remark and hand it to `sayd`.
fn write(shared: &Arc<Shared>, llm: &mut Llm, mind: &mut Mind, job: &Job) {
    let pass_on = |why: &str| {
        shared.counts.passed_on.fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            occasion = job.asked.occasion,
            why,
            "passed on to sayd's phrases"
        );
        if shared
            .to_sayd(REMARK, &job.params, Route::PassedOn)
            .is_err()
        {
            shared.nothing_said();
        }
    };
    let readings = shared.body.lock().unwrap().clone();
    let Some(situation) = mind.situation(
        &job.asked,
        readings,
        hour_now(),
        unix_now_s(),
        Instant::now(),
    ) else {
        return pass_on("not an occasion the model knows");
    };
    let prompt = situation.prompt();
    let mood = situation.mood();
    eye(shared, mood);
    // Every time below is from when the remark was asked for.
    let began = job.at;
    let mut handed: Vec<String> = Vec::new();
    let mut first_piece_s = None;
    let mut first_token_s = None;
    let mut wrote = String::new();
    let mut tries = 0;
    let mut tokens_per_s = 0.0;
    let went = loop {
        tries += 1;
        let mut splitter = Splitter::new(shared.args.split.into()).openers(&shared.openers);
        let mut writing = Writing {
            shared,
            mind,
            handed: &mut handed,
            last_try: tries >= shared.args.tries.max(1),
            line_seen: false,
            went: Went::Well,
            began,
            first_token_s: None,
            first_piece_s: &mut first_piece_s,
            wrote: String::new(),
        };
        let ran = llm.run(&prompt, false, |text| {
            writing
                .first_token_s
                .get_or_insert(writing.began.elapsed().as_secs_f64());
            writing.wrote.push_str(text);
            for piece in splitter.push(text) {
                writing.piece(piece);
            }
        });
        match ran {
            Ok(perf) => {
                if let Some(piece) = splitter.finish() {
                    writing.piece(piece);
                }
                if perf.generate_ms > 0.0 {
                    tokens_per_s =
                        f64::from(perf.generate_tokens) * 1000.0 / f64::from(perf.generate_ms);
                }
            }
            Err(e) => {
                shared.counts.failed.fetch_add(1, Ordering::Relaxed);
                tracing::error!(error = format!("{e:#}"), "the model did not write a reply");
                if handed.is_empty() {
                    return pass_on("the run failed");
                }
                break Went::Well;
            }
        }
        first_token_s = first_token_s.or(writing.first_token_s);
        wrote = std::mem::take(&mut writing.wrote);
        match writing.went {
            Went::HeardLately => {
                shared.counts.again.fetch_add(1, Ordering::Relaxed);
                tracing::info!(wrote = wrote.trim(), "said lately; writing another");
            }
            went => break went,
        }
    };
    // The turn is over whatever became of it: `sayd` keeps it for nobody.
    if !handed.is_empty() {
        let _ = shared.to_sayd(END, &json!({}), Route::Nobody);
    }
    let reply = handed.join(" ");
    let lines: Vec<String> = handed
        .iter()
        .filter(|piece| !shared.openers.contains(piece))
        .cloned()
        .collect();
    let took = json!({
        "first_token_s": first_token_s.map(round),
        "first_piece_s": first_piece_s.map(round),
        "written_s": round(began.elapsed().as_secs_f64()),
        "tokens_per_s": (tokens_per_s * 10.0).round() / 10.0,
        "tries": tries,
    });
    if handed.is_empty() {
        if went == Went::Refused {
            shared.counts.refused.fetch_add(1, Ordering::Relaxed);
            tracing::info!(wrote = wrote.trim(), "sayd would not take it; nothing said");
            shared.nothing_said();
        } else {
            // The model wrote nothing that can be said.
            pass_on("an empty reply");
        }
    } else {
        shared.counts.written.fetch_add(1, Ordering::Relaxed);
        mind.said(&reply, &lines);
        tracing::info!(
            prompt = prompt.replace('\n', " | "),
            mood = mood.word(),
            reply,
            pieces = handed.len(),
            took = %took,
            "a remark"
        );
    }
    *shared.last.lock().unwrap() = json!({
        "occasion": job.asked.occasion,
        "mood": mood.word(),
        "prompt": prompt,
        "wrote": wrote.trim(),
        "said": handed,
        "took": took,
    });
}

fn writer(shared: &Arc<Shared>, jobs: &mpsc::Receiver<Job>) {
    let began = Instant::now();
    let mut llm = match open(&shared.args) {
        Ok(llm) => {
            let load_s = round(began.elapsed().as_secs_f64());
            tracing::info!(model = %shared.args.model.display(), load_s, "the model is loaded");
            *shared.model.lock().unwrap() = Model::Ready { load_s };
            llm
        }
        Err(e) => {
            let why = format!("{e:#}");
            tracing::error!(error = why, model = %shared.args.model.display(), "no model: every remark goes to sayd's phrases");
            *shared.model.lock().unwrap() = Model::Broken(why);
            // Nothing is sent here once the model is known to be broken.
            for _ in jobs {
                shared.writing.store(false, Ordering::Relaxed);
            }
            return;
        }
    };
    let mut mind = Mind::new(Instant::now());
    for job in jobs {
        write(shared, &mut llm, &mut mind, &job);
        shared.writing.store(false, Ordering::Relaxed);
    }
}

// ── The server ───────────────────────────────────────────────────────────────

fn give_to_group(socket: &Path, group: &str) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let name = CString::new(group).map_err(std::io::Error::other)?;
    // SAFETY: a NUL-terminated name; the entry is read before anything else calls getgrnam.
    let entry = unsafe { libc::getgrnam(name.as_ptr()) };
    if entry.is_null() {
        return Err(std::io::Error::other(format!(
            "no {group} group on this system"
        )));
    }
    // SAFETY: not null, checked above.
    let gid = unsafe { (*entry).gr_gid };
    let path = CString::new(socket.as_os_str().as_bytes()).map_err(std::io::Error::other)?;
    // SAFETY: a NUL-terminated path; -1 leaves the owner as it is.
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
        tracing::warn!(error = %e, group = GROUP, "the think socket stays private to thinkd");
    }
    tracing::info!(path = %socket.display(), "serving say.* and think.status");
    Ok(listener)
}

fn answer(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn refusal(id: &Value, code: i32, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn status(shared: &Shared) -> Value {
    let count = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let body = shared.body.lock().unwrap().clone();
    let model = shared.model.lock().unwrap().clone();
    json!({
        "model": shared.args.model,
        "state": match &model {
            Model::Loading => "loading".to_owned(),
            Model::Ready { .. } => "ready".to_owned(),
            Model::Broken(why) => format!("broken: {why}"),
        },
        "load_s": match model { Model::Ready { load_s } => Some(load_s), _ => None },
        "sayd": shared.sayd.lock().unwrap().is_some(),
        "openers": shared.openers.len(),
        "writing": shared.writing.load(Ordering::Relaxed),
        "sounding": shared.sounding(Instant::now()),
        "body": {
            "battery_percent": body.battery_percent,
            "motor_max_c": body.motor_max_c,
            "cpu_c": body.cpu_c,
            "notes": body.notes().iter().map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>(),
        },
        "asked": count(&shared.counts.asked),
        "written": count(&shared.counts.written),
        "passed_on": count(&shared.counts.passed_on),
        "busy": count(&shared.counts.busy),
        "refused": count(&shared.counts.refused),
        "written_again": count(&shared.counts.again),
        "failed": count(&shared.counts.failed),
        "last": *shared.last.lock().unwrap(),
    })
}

/// A request for a remark. `Some` is the answer; `None` means it went to `sayd`, whose answer
/// will come back by itself.
fn remark(shared: &Shared, client: u64, id: &Value, params: Value) -> Option<Value> {
    shared.counts.asked.fetch_add(1, Ordering::Relaxed);
    let Some(asked) = Asked::from_params(&params) else {
        return Some(refusal(
            id,
            proto::code::INVALID_PARAMS,
            "a remark needs an occasion",
        ));
    };
    let ready = matches!(*shared.model.lock().unwrap(), Model::Ready { .. });
    if !ready || Doing::from_occasion(&asked.occasion).is_none() {
        // The written phrases, as before there was a model.
        shared.counts.passed_on.fetch_add(1, Ordering::Relaxed);
        let route = Route::Client {
            client,
            id: id.clone(),
        };
        return match shared.to_sayd(REMARK, &params, route) {
            Ok(()) => None,
            Err(e) => Some(refusal(id, proto::code::INTERNAL_ERROR, &format!("{e:#}"))),
        };
    }
    let busy = || {
        shared.counts.busy.fetch_add(1, Ordering::Relaxed);
        Some(answer(id, json!({ "state": "busy", "text": "" })))
    };
    if shared.sounding(Instant::now()) || shared.sayd.lock().unwrap().is_none() {
        return busy();
    }
    if shared.writing.swap(true, Ordering::Relaxed) {
        return busy();
    }
    let job = Job {
        params,
        asked,
        at: Instant::now(),
    };
    if shared.jobs.lock().unwrap().send(job).is_err() {
        shared.writing.store(false, Ordering::Relaxed);
        return Some(refusal(
            id,
            proto::code::INTERNAL_ERROR,
            "the writer has gone",
        ));
    }
    Some(answer(id, json!({ "state": "thinking", "text": "" })))
}

fn connection(stream: UnixStream, client: u64, shared: &Shared) -> Result<()> {
    let reader = BufReader::new(stream.try_clone()?);
    stream.set_write_timeout(Some(WRITE))?;
    let writer = Arc::new(Mutex::new(stream));
    shared
        .clients
        .lock()
        .unwrap()
        .push((client, writer.clone()));
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(line.trim()) {
            Ok(request) => {
                let id = request.get("id").cloned().unwrap_or(Value::Null);
                let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
                match request.get("method").and_then(Value::as_str) {
                    Some(REMARK) => remark(shared, client, &id, params),
                    Some(STATUS) => Some(answer(&id, status(shared))),
                    Some(method) => {
                        let route = if id.is_null() {
                            Route::Nobody
                        } else {
                            Route::Client {
                                client,
                                id: id.clone(),
                            }
                        };
                        match shared.to_sayd(method, &params, route) {
                            Ok(()) => None,
                            Err(e) => {
                                Some(refusal(&id, proto::code::INTERNAL_ERROR, &format!("{e:#}")))
                            }
                        }
                    }
                    None => Some(refusal(&id, proto::code::INVALID_REQUEST, "no method")),
                }
            }
            Err(e) => Some(refusal(
                &Value::Null,
                proto::code::PARSE_ERROR,
                &e.to_string(),
            )),
        };
        if let Some(reply) = reply {
            writer
                .lock()
                .unwrap()
                .write_all(format!("{reply}\n").as_bytes())?;
        }
    }
    Ok(())
}

/// The openers file: a line each, blank lines and `#` comments left out.
fn read_openers(path: &Path) -> Vec<String> {
    match std::fs::read_to_string(path) {
        Ok(text) => text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_owned)
            .collect(),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "no openers: first words come later");
            Vec::new()
        }
    }
}

fn serve(args: Args) -> Result<()> {
    let listener = bind(&args.socket)?;
    let openers = read_openers(&args.openers);
    let (jobs, to_write) = mpsc::channel();
    let shared = Arc::new(Shared {
        openers,
        clients: Mutex::default(),
        sayd: Mutex::default(),
        routes: Mutex::default(),
        next_id: AtomicU64::new(1),
        writing: AtomicBool::new(false),
        sounding: Mutex::default(),
        jobs: Mutex::new(jobs),
        body: Mutex::default(),
        model: Mutex::new(Model::Loading),
        counts: Counts::default(),
        last: Mutex::new(Value::Null),
        eye_away: AtomicBool::new(false),
        args,
    });
    tracing::info!(
        model = %shared.args.model.display(),
        openers = shared.openers.len(),
        cpus = shared.args.cpus,
        "thinkd"
    );
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("writer".into())
            .spawn(move || writer(&shared, &to_write))?;
    }
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("sayd".into())
            .spawn(move || upstream(&shared))?;
    }
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("body".into())
            .spawn(move || body(&shared))?;
    }
    let mut next = 0u64;
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                next += 1;
                let (client, shared) = (next, shared.clone());
                std::thread::spawn(move || {
                    if let Err(e) = connection(stream, client, &shared) {
                        tracing::debug!(error = %e, "think client ended");
                    }
                    shared.clients.lock().unwrap().retain(|(c, _)| *c != client);
                });
            }
            Err(e) => tracing::warn!(error = %e, "accept failed"),
        }
    }
    Ok(())
}

// ── The client ───────────────────────────────────────────────────────────────

/// `label[:metres[:radians]]` as one of `sees`.
fn seen(text: &str) -> Result<Value> {
    let mut parts = text.split(':');
    let label = parts.next().unwrap_or_default().trim();
    if label.is_empty() {
        bail!("expected label[:metres[:radians]], got {text:?}");
    }
    let mut seen = json!({ "label": label });
    for key in ["distance_m", "bearing_rad"] {
        if let Some(number) = parts.next() {
            seen[key] = json!(
                number
                    .trim()
                    .parse::<f64>()
                    .with_context(|| format!("{text:?}"))?
            );
        }
    }
    Ok(seen)
}

fn client(socket: &Path, method: &str, params: &Value, wait: bool) -> Result<()> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting to {} (is thinkd running?)", socket.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let asked = Instant::now();
    let request = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
    stream.write_all(format!("{request}\n").as_bytes())?;
    for line in BufReader::new(stream).lines() {
        let line = line.context("nothing more from thinkd")?;
        let value: Value = serde_json::from_str(line.trim())?;
        if value.get("id").is_some_and(|id| !id.is_null()) {
            if let Some(message) = value.pointer("/error/message").and_then(Value::as_str) {
                bail!("{message}");
            }
            let result = value.get("result").cloned().unwrap_or_default();
            println!("{}", serde_json::to_string_pretty(&result)?);
            let state = result.get("state").and_then(Value::as_str).unwrap_or("");
            if !wait || !matches!(state, "thinking" | "speaking" | "making") {
                return Ok(());
            }
            continue;
        }
        let at = asked.elapsed().as_secs_f64();
        let text = value.pointer("/params/text").and_then(Value::as_str);
        let more = value.pointer("/params/more").and_then(Value::as_bool) == Some(true);
        match value.get("method").and_then(Value::as_str) {
            Some(STARTED) => println!("{at:6.2} s  {}", text.unwrap_or_default()),
            Some(DONE) => {
                if value.pointer("/params/said") == Some(&Value::Bool(false)) {
                    println!("{at:6.2} s  not said (journalctl -u thinkd -u sayd)");
                }
                if !more {
                    println!("{at:6.2} s  done");
                    return Ok(());
                }
            }
            _ => {}
        }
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
        Some(Command::Remark {
            wait,
            sees,
            occasion,
            with,
        }) => {
            let mut params = json!({ "occasion": occasion, "with": {} });
            for pair in &with {
                let (name, value) = pair
                    .split_once('=')
                    .with_context(|| format!("expected name=value, got {pair:?}"))?;
                params["with"][name] = json!(value);
            }
            if !sees.is_empty() {
                params["sees"] = Value::Array(
                    sees.iter()
                        .map(|text| seen(text))
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            client(&args.socket, REMARK, &params, wait)
        }
        Some(Command::Status) => client(&args.socket, STATUS, &json!({}), false),
        Some(Command::Look { mood, seconds }) => {
            let moods = match mood.as_deref() {
                None => Mood::ALL.to_vec(),
                Some(word) => vec![Mood::from_word(word).with_context(|| {
                    format!(
                        "no mood {word:?}; one of {}",
                        Mood::ALL.map(Mood::word).join(", ")
                    )
                })?],
            };
            let seconds = seconds.clamp(0.5, 600.0);
            let last = moods.len() - 1;
            for (i, mood) in moods.into_iter().enumerate() {
                let look = think::eyes::look(mood);
                let express::Rgb(r, g, b) = look.colour;
                println!(
                    "{:<12} {r:>3},{g:>3},{b:>3}  {:?} {} s",
                    mood.word(),
                    look.pattern,
                    look.period_s
                );
                show(&args.eye_socket, mood, seconds)?;
                // The last one is left to run out by itself.
                if i < last {
                    std::thread::sleep(Duration::from_secs_f64(seconds));
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_of_processors_is_ranges_and_single_ones() {
        assert_eq!(cpus("4,5").unwrap(), [4, 5]);
        assert_eq!(cpus("4-7").unwrap(), [4, 5, 6, 7]);
        assert!(cpus("7-4").is_err());
    }

    #[test]
    fn sayd_taking_a_piece_is_told_from_busy_and_from_an_error() {
        assert!(taken(
            &json!({ "id": 3, "result": { "state": "speaking", "text": "Oh!" } })
        ));
        assert!(taken(
            &json!({ "id": 3, "result": { "state": "making", "text": "A dog." } })
        ));
        assert!(!taken(
            &json!({ "id": 3, "result": { "state": "busy", "text": "Oh!" } })
        ));
        assert!(!taken(
            &json!({ "id": 3, "error": { "code": -32603, "message": "no network" } })
        ));
    }

    #[test]
    fn what_the_camera_sees_is_read_from_the_command_line() {
        assert_eq!(seen("dog").unwrap(), json!({ "label": "dog" }));
        assert_eq!(
            seen("potted plant:0.9:-0.5").unwrap(),
            json!({ "label": "potted plant", "distance_m": 0.9, "bearing_rad": -0.5 })
        );
        assert!(seen(":1").is_err());
        assert!(seen("dog:near").is_err());
    }

    #[test]
    fn the_body_is_read_from_robotds_health() {
        let health = proto::HealthResult {
            battery: Some(proto::Battery {
                volts: 21.4,
                percent: 18.0,
            }),
            cpu_temp_c: Some(77.0),
            ..proto::HealthResult::default()
        };
        let body = body_of(&health);
        assert_eq!(
            body.notes(),
            [("battery", "low"), ("head", "warm")],
            "motors not read are not remarked on"
        );
    }
}
