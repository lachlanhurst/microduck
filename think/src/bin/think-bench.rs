//! Times a small language model on the board's NPU, alone and with the voice.
//!
//! ```text
//! think-bench llm  --model M.rkllm            # the model alone: first token, tokens a second
//! think-bench talk --model M.rkllm            # a reply spoken as it is written: time to sound
//! think-bench talk --model DUKKI.rkllm --tuned --openers openers.txt
//! think-bench openers --openers openers.txt --wav-dir /tmp/openers   # each opener, to hear
//! ```
//!
//! `llm` runs each situation through the model and prints, a line of JSON a run, how long the
//! first token took, how fast the rest came, what the process cost in processor time and what
//! was said. `talk` does the same with the voice (`say`'s KittenTTS) making each piece of the
//! reply on its own processors while the model writes the next, and prints when sound could
//! have started and whether the voice kept up: a piece that is not ready when the one before
//! it has been said is a stall, and the stalls are added up. `--split whole` is the plain way
//! to compare against, the voice starting only when the reply is complete.
//!
//! `--tuned` is for a model tuned on the lines of `think/lines`: it is told what the tuning
//! told it and asked situations written by `think::situation`, as a daemon would write them.
//! `--openers` names the list of openers such a model starts its replies with
//! (`think-data` writes it). The voice makes every one of them before the timing starts, as a
//! daemon would have at boot, and a reply that starts with one has it to play at once:
//! `first_sound_s` is then the opener, `line_s` when the line after it starts, and
//! `opener_gap_s` the silence between the two.
//!
//! Sound is not played unless `--play`; the timings are of when each piece was ready, laid end
//! to end as a player would. `--wav-dir` keeps each reply as it would have sounded, stalls
//! included.
//!
//! Run it beside the daemons, as root or as anybody in the `render` group. What it does to the
//! control loop is read from `robotctl health` before and after, not from here.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use say::kitten::{Config, Kitten};
use say::text::Espeak;
use say::{SAMPLE_RATE, audio};
use serde_json::json;
use think::pieces::{Split, Splitter};
use think::rkllm::{self, Llm, Options};
use think::situation::{self, Doing, Mood, Readings, Seen, Situation};

/// What the model is told it is, unless `--system` says otherwise.
const SYSTEM: &str = "You are Dukki, a small cheerful duck robot who waddles around a house. \
You are told what you see and how you feel. Reply with one short thing to say out loud: \
at most twelve words, plain words only.";

/// What the model is asked, unless `--prompts` names a file: the robot's situation, as a
/// daemon would put it.
const SITUATIONS: [&str; 10] = [
    "sees: dog, near, left\ndoing: wandering\nmood: cheerful",
    "sees: person, far, ahead\ndoing: wandering\nmood: curious",
    "sees: potted plant, near, right\ndoing: exploring\nmood: cheerful",
    "sees: cat, near, ahead\ndoing: standing still\nmood: nervous",
    "sees: nothing\ndoing: wandering\nmood: bored\nbattery: low",
    "sees: couch, near, ahead\ndoing: blocked\nmood: grumpy",
    "sees: person, near, ahead\ndoing: greeting\nmood: cheerful",
    "sees: stairs, near, ahead\ndoing: stopped at an edge\nmood: nervous",
    "sees: cup, near, left\ndoing: exploring\nmood: tired\nmotors: warm",
    "sees: nothing\ndoing: just got up after a fall\nmood: embarrassed",
];

#[derive(Parser)]
#[command(about = "Time a small language model on the NPU, alone and with the voice")]
struct Cli {
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// The model alone.
    Llm(ModelArgs),
    /// A reply spoken as it is written.
    Talk(TalkArgs),
    /// Make every opener of a list into a wav, to hear how the voice says each.
    Openers(OpenerArgs),
}

#[derive(Args, Clone)]
struct OpenerArgs {
    /// The list, one opener a line.
    #[arg(long)]
    openers: PathBuf,
    /// Where the wavs go, named after what they say.
    #[arg(long)]
    wav_dir: PathBuf,
    #[arg(long, default_value = "/opt/robot/speech/kitten")]
    voice_dir: PathBuf,
    #[arg(long, default_value = "Hugo")]
    voice: String,
    #[arg(long, default_value_t = 2)]
    tts_threads: usize,
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// The model, a `.rkllm` file for this chip.
    #[arg(long)]
    model: PathBuf,
    /// The runtime library, if not where `setup-llm.sh` puts it.
    #[arg(long)]
    lib: Option<PathBuf>,
    #[arg(long, default_value_t = 1024)]
    max_context: i32,
    /// The most tokens of reply. 40 unless given, 64 for `--tuned`, whose replies run longer.
    #[arg(long)]
    max_new: Option<i32>,
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,
    #[arg(long, default_value_t = 40)]
    top_k: i32,
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    #[arg(long, default_value_t = 1.1)]
    repeat_penalty: f32,
    /// The processors for the model's threads, `0-3` or `4,5`. Empty leaves it to the runtime.
    #[arg(long, default_value = "")]
    cpus: String,
    /// Set every thread of the model to this nice value once it is loaded and after every
    /// run. The NPU's driver raises a thread that calls it to -19 and leaves it there.
    #[arg(long, allow_negative_numbers = true)]
    nice: Option<i32>,
    /// What the model is told it is. Empty for nothing.
    #[arg(long, default_value = SYSTEM)]
    system: String,
    /// The model is one tuned on `think/lines`: tell it what the tuning told it, whatever
    /// `--system` says, and ask it situations as `think::situation` writes them.
    #[arg(long)]
    tuned: bool,
    /// Leave the model's own chat template alone and put `--system` at the head of the
    /// message instead.
    #[arg(long)]
    own_template: bool,
    /// End the template with an empty block of thought (Qwen3's way of answering at once).
    #[arg(long)]
    empty_think: bool,
    /// Let a model that can think aloud do so.
    #[arg(long)]
    thinking: bool,
    /// Situations to ask about, one a line, with `\n` written out for a line break.
    #[arg(long)]
    prompts: Option<PathBuf>,
    /// How many times to go through the situations.
    #[arg(long, default_value_t = 1)]
    rounds: usize,
    /// Read the word embeddings into memory, not from the file as wanted.
    #[arg(long)]
    embed_in_memory: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum SplitArg {
    Whole,
    Sentence,
    Clause,
}

#[derive(Args, Clone)]
struct TalkArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Where the reply may be cut for the voice.
    #[arg(long, value_enum, default_value = "sentence")]
    split: SplitArg,
    /// The voice's model directory.
    #[arg(long, default_value = "/opt/robot/speech/kitten")]
    voice_dir: PathBuf,
    #[arg(long, default_value = "Hugo")]
    voice: String,
    /// The processors the voice is made on.
    #[arg(long, default_value = "4-7")]
    tts_cpus: String,
    #[arg(long, default_value_t = 2)]
    tts_threads: usize,
    /// The voice's nice value.
    #[arg(long, default_value_t = 5)]
    tts_nice: i32,
    /// Play the sound through `aplay` as it is made.
    #[arg(long)]
    play: bool,
    /// The ALSA device for `--play`.
    #[arg(long, default_value = "default")]
    device: String,
    /// Keep each reply here as a wav, as it would have sounded.
    #[arg(long)]
    wav_dir: Option<PathBuf>,
    /// The openers the voice makes ahead of time, one a line.
    #[arg(long)]
    openers: Option<PathBuf>,
}

impl ModelArgs {
    fn system(&self) -> &str {
        if self.tuned {
            situation::SYSTEM
        } else {
            &self.system
        }
    }

    fn max_new(&self) -> i32 {
        self.max_new.unwrap_or(if self.tuned { 64 } else { 40 })
    }
}

fn read_openers(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
    let openers: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect();
    if openers.is_empty() {
        bail!("{} has no openers", path.display());
    }
    Ok(openers)
}

/// Situations for a tuned model, when `--prompts` names none: a spread of what a walk about
/// the house brings up, the readings mostly ordinary.
fn tuned_situations() -> Vec<String> {
    let saw = |doing: Doing, label: &str, metres: f32, rad: f32| {
        let mut s = Situation::new(doing);
        s.about = Some(label.to_owned());
        s.sees = vec![Seen {
            label: label.to_owned(),
            distance_m: Some(metres),
            bearing_rad: Some(rad),
        }];
        s
    };
    let with = |mut s: Situation, mood: Mood, f: &dyn Fn(&mut Readings)| {
        s.mood = Some(mood);
        f(&mut s.readings);
        s.prompt()
    };
    let plain = |_: &mut Readings| {};
    vec![
        with(saw(Doing::Saw, "dog", 1.0, 0.5), Mood::Excited, &plain),
        with(Situation::new(Doing::Musing), Mood::Cheerful, &plain),
        with(
            saw(Doing::Saw, "potted plant", 0.9, -0.5),
            Mood::Curious,
            &plain,
        ),
        with(Situation::new(Doing::Blocked), Mood::Grumpy, &plain),
        with(Situation::new(Doing::Musing), Mood::Tired, &|r| {
            r.battery_percent = Some(18.0);
        }),
        with(
            saw(Doing::Greet, "person", 0.4, 0.0),
            Mood::Cheerful,
            &plain,
        ),
        with(Situation::new(Doing::Edge), Mood::Nervous, &plain),
        with(saw(Doing::Saw, "cup", 0.4, 0.4), Mood::Grumpy, &|r| {
            r.motor_max_c = Some(82.0);
        }),
        with(Situation::new(Doing::GotUp), Mood::Embarrassed, &plain),
        with(Situation::new(Doing::Explore), Mood::Curious, &|r| {
            r.new_place = true;
        }),
        with(Situation::new(Doing::Musing), Mood::Lonely, &|r| {
            r.since_person_s = Some(5000.0);
            r.hour = Some(23);
        }),
        with(saw(Doing::SawAgain, "couch", 2.0, 0.0), Mood::Bored, &plain),
    ]
}

// ── Processors, priorities and what a run cost ───────────────────────────────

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

/// Put the calling thread on `cpus`, at `nice` if given. Threads it starts afterwards inherit
/// both.
#[cfg(target_os = "linux")]
fn settle(cpus: &[usize], nice: Option<i32>) {
    // SAFETY: plain system calls on the calling thread, with a mask built here.
    unsafe {
        if !cpus.is_empty() {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for cpu in cpus {
                libc::CPU_SET(*cpu, &mut set);
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                eprintln!(
                    "not pinned to {cpus:?}: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        if let Some(nice) = nice
            && libc::setpriority(libc::PRIO_PROCESS, 0, nice) != 0
        {
            eprintln!("nice {nice} refused: {}", std::io::Error::last_os_error());
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn settle(_cpus: &[usize], _nice: Option<i32>) {}

/// Every thread of this process whose name is not in `spare`: its name, nice value and the
/// processor it last ran on.
fn threads(spare: &[&str]) -> Vec<(u32, String, i32, i32)> {
    let mut out = Vec::new();
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return out;
    };
    for task in tasks.flatten() {
        let Ok(tid) = task.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(task.path().join("stat")) else {
            continue;
        };
        // "tid (name) state ...": the name may hold spaces, so cut at the last bracket.
        let (Some(open), Some(close)) = (stat.find('('), stat.rfind(')')) else {
            continue;
        };
        let name = stat[open + 1..close].to_owned();
        let fields: Vec<&str> = stat[close + 1..].split_whitespace().collect();
        // After the name the state is field 3 of proc(5); nice is 19 and the processor 39.
        let nice = fields.get(16).and_then(|f| f.parse().ok()).unwrap_or(0);
        let cpu = fields.get(36).and_then(|f| f.parse().ok()).unwrap_or(-1);
        if !spare.contains(&name.as_str()) {
            out.push((tid, name, nice, cpu));
        }
    }
    out.sort();
    out
}

/// Set every thread but those named in `spare` to `nice`.
#[cfg(target_os = "linux")]
fn renice(nice: i32, spare: &[&str]) {
    for (tid, ..) in threads(spare) {
        // SAFETY: a plain system call; a thread that has gone is an error that does not matter.
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, tid, nice);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn renice(_nice: i32, _spare: &[&str]) {}

/// The thread nice values as a short text, `-19 x3, 0 x5`.
fn nice_summary(spare: &[&str]) -> String {
    let mut counts: std::collections::BTreeMap<i32, usize> = std::collections::BTreeMap::new();
    for (_, _, nice, _) in threads(spare) {
        *counts.entry(nice).or_default() += 1;
    }
    counts
        .iter()
        .map(|(nice, n)| format!("{nice} x{n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Processor time this process has used, seconds.
fn cpu_s() -> f64 {
    // SAFETY: the kernel fills in the struct.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0.0;
        }
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        seconds(usage.ru_utime) + seconds(usage.ru_stime)
    }
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (value * scale).round() / scale
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[sorted.len() / 2]
}

// ── The model ────────────────────────────────────────────────────────────────

fn situations(args: &ModelArgs) -> Result<Vec<String>> {
    let Some(path) = &args.prompts else {
        if args.tuned {
            return Ok(tuned_situations());
        }
        return Ok(SITUATIONS.iter().map(|s| (*s).to_owned()).collect());
    };
    let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.replace("\\n", "\n"))
        .collect();
    if lines.is_empty() {
        bail!("{} has no situations", path.display());
    }
    Ok(lines)
}

struct Model {
    llm: Llm,
    args: ModelArgs,
    load_s: f64,
}

impl Model {
    fn open(args: &ModelArgs) -> Result<Self> {
        let pinned = cpus(&args.cpus)?;
        settle(&pinned, None);
        let options = Options {
            max_context: args.max_context,
            max_new_tokens: args.max_new(),
            top_k: args.top_k,
            top_p: args.top_p,
            temperature: args.temperature,
            repeat_penalty: args.repeat_penalty,
            cpus: pinned,
            embed_flash: !args.embed_in_memory,
        };
        let began = Instant::now();
        let mut llm = Llm::open(args.lib.as_deref(), &args.model, &options)?;
        let load_s = began.elapsed().as_secs_f64();
        if !args.own_template {
            let (system, prefix, postfix) = rkllm::chatml(args.system(), args.empty_think);
            llm.set_chat_template(&system, &prefix, &postfix)?;
        }
        Ok(Self {
            llm,
            args: args.clone(),
            load_s,
        })
    }

    /// The message for a situation: the situation, under the system text when the model's own
    /// template is kept.
    fn message(&self, situation: &str) -> String {
        if self.args.own_template && !self.args.system().is_empty() {
            format!("{}\n\n{situation}", self.args.system())
        } else {
            situation.to_owned()
        }
    }
}

/// One run of the model, timed from outside and by the runtime.
struct Run {
    reply: String,
    first_token_s: Option<f64>,
    total_s: f64,
    cpu_s: f64,
    perf: rkllm::Perf,
}

impl Run {
    fn json(&self) -> serde_json::Value {
        let per_s = if self.perf.generate_ms > 0.0 {
            f64::from(self.perf.generate_tokens) / (f64::from(self.perf.generate_ms) / 1000.0)
        } else {
            0.0
        };
        json!({
            "reply": self.reply.trim(),
            "first_token_s": self.first_token_s.map(|s| round(s, 3)),
            "total_s": round(self.total_s, 3),
            "prompt_tokens": self.perf.prefill_tokens,
            "prefill_ms": round(f64::from(self.perf.prefill_ms), 1),
            "reply_tokens": self.perf.generate_tokens,
            "tokens_per_s": round(per_s, 1),
            "cpu_s": round(self.cpu_s, 3),
            "cores_busy": round(self.cpu_s / self.total_s.max(1e-9), 2),
            "peak_mb": round(f64::from(self.perf.memory_mb), 0),
        })
    }
}

/// Ask the model about `situation`, handing each token's text to `on_text` with the time since
/// the run began.
fn ask(
    model: &mut Model,
    situation: &str,
    mut on_text: impl FnMut(&str, Instant) + Send,
) -> Result<Run> {
    let message = model.message(situation);
    let mut reply = String::new();
    let mut first: Option<Instant> = None;
    let cpu_before = cpu_s();
    let began = Instant::now();
    let thinking = model.args.thinking;
    let perf = model.llm.run(&message, thinking, |text| {
        let now = Instant::now();
        first.get_or_insert(now);
        reply.push_str(text);
        on_text(text, now);
    })?;
    let total_s = began.elapsed().as_secs_f64();
    if let Some(nice) = model.args.nice {
        renice(nice, &[]);
    }
    Ok(Run {
        reply,
        first_token_s: first.map(|f| f.duration_since(began).as_secs_f64()),
        total_s,
        cpu_s: cpu_s() - cpu_before,
        perf,
    })
}

fn llm(args: &ModelArgs) -> Result<()> {
    let situations = situations(args)?;
    let mut model = Model::open(args)?;
    eprintln!(
        "loaded in {:.2} s; thread nice values: {}",
        model.load_s,
        nice_summary(&[])
    );
    if let Some(nice) = args.nice {
        renice(nice, &[]);
    }
    let (mut firsts, mut rates, mut totals, mut busy) = (vec![], vec![], vec![], vec![]);
    let mut peak = 0f64;
    for round_no in 0..args.rounds.max(1) {
        for (i, situation) in situations.iter().enumerate() {
            let run = ask(&mut model, situation, |_, _| {})?;
            let mut line = run.json();
            line["round"] = json!(round_no);
            line["situation"] = json!(i);
            println!("{line}");
            eprintln!("  {:>2}: {}", i, run.reply.trim().replace('\n', " / "));
            if let Some(first) = run.first_token_s {
                firsts.push(first);
            }
            if let Some(rate) = line["tokens_per_s"].as_f64() {
                rates.push(rate);
            }
            totals.push(run.total_s);
            busy.push(run.cpu_s / run.total_s.max(1e-9));
            peak = peak.max(f64::from(run.perf.memory_mb));
        }
    }
    println!(
        "{}",
        json!({
            "summary": "llm",
            "model": args.model.file_name().map(|n| n.to_string_lossy()),
            "cpus": args.cpus,
            "runs": totals.len(),
            "load_s": round(model.load_s, 2),
            "first_token_s_median": round(median(&firsts), 3),
            "tokens_per_s_median": round(median(&rates), 1),
            "total_s_median": round(median(&totals), 3),
            "total_s_worst": round(totals.iter().copied().fold(0.0, f64::max), 3),
            "cores_busy_median": round(median(&busy), 2),
            "peak_mb": round(peak, 0),
            "thread_nice_after": nice_summary(&[]),
        })
    );
    Ok(())
}

// ── The voice beside it ──────────────────────────────────────────────────────

/// One piece of a reply, made.
struct Made {
    text: String,
    /// When the piece was cut from the reply, when the voice started on it and when it was
    /// ready.
    asked: Instant,
    began: Instant,
    ready: Instant,
    samples: Vec<f32>,
    /// An opener, made ahead of time.
    cached: bool,
}

impl Made {
    fn audio_s(&self) -> f64 {
        self.samples.len() as f64 / f64::from(SAMPLE_RATE)
    }
}

/// The voice on its own thread and processors: pieces in, sound out, in order.
struct VoiceThread {
    pieces: mpsc::Sender<(Instant, String)>,
    made: mpsc::Receiver<Result<Made>>,
    load_s: f64,
    /// How long the openers took to make, and how long they are to hear, in all.
    openers_s: (f64, f64),
}

impl VoiceThread {
    fn start(
        args: &TalkArgs,
        openers: Vec<String>,
        player: Option<mpsc::Sender<Vec<f32>>>,
    ) -> Result<Self> {
        let (pieces, incoming) = mpsc::channel::<(Instant, String)>();
        let (outgoing, made) = mpsc::channel::<Result<Made>>();
        let (loaded_tx, loaded_rx) = mpsc::channel::<Result<(f64, (f64, f64))>>();
        let pinned = cpus(&args.tts_cpus)?;
        let (dir, voice_name, threads, nice) = (
            args.voice_dir.clone(),
            args.voice.clone(),
            args.tts_threads,
            args.tts_nice,
        );
        std::thread::Builder::new()
            .name("voice".into())
            .spawn(move || {
                // Before the network is opened, so that its threads are born here too.
                settle(&pinned, Some(nice));
                let mut espeak = Espeak::default();
                let began = Instant::now();
                let opened = (|| -> Result<_> {
                    let config = Config::read(&dir)?;
                    let mut kitten = Kitten::open(&config, threads, false)?;
                    let voice = kitten.voice(&voice_name)?;
                    // The first run of a graph is its slowest; a daemon would have had it.
                    kitten.say("Hello there.", &voice, 1.0, 0.9, &mut espeak)?;
                    let load_s = began.elapsed().as_secs_f64();
                    // The openers, as a daemon would have them from its cache.
                    let began = Instant::now();
                    let mut ready: HashMap<String, Vec<f32>> = HashMap::new();
                    for opener in &openers {
                        let samples = kitten.say(opener, &voice, 1.0, 0.9, &mut espeak)?;
                        ready.insert(opener.clone(), samples);
                    }
                    let audio_s =
                        ready.values().map(Vec::len).sum::<usize>() as f64 / f64::from(SAMPLE_RATE);
                    let made_s = began.elapsed().as_secs_f64();
                    Ok((kitten, voice, ready, load_s, (made_s, audio_s)))
                })();
                let (mut kitten, voice, ready) = match opened {
                    Ok((kitten, voice, ready, load_s, openers_s)) => {
                        let _ = loaded_tx.send(Ok((load_s, openers_s)));
                        (kitten, voice, ready)
                    }
                    Err(error) => {
                        let _ = loaded_tx.send(Err(error));
                        return;
                    }
                };
                for (asked, text) in incoming {
                    let began = Instant::now();
                    if let Some(samples) = ready.get(&text) {
                        if let Some(player) = &player {
                            let _ = player.send(samples.clone());
                        }
                        let made = Made {
                            text,
                            asked,
                            began,
                            ready: Instant::now(),
                            samples: samples.clone(),
                            cached: true,
                        };
                        if outgoing.send(Ok(made)).is_err() {
                            return;
                        }
                        continue;
                    }
                    let result = kitten
                        .say(&text, &voice, 1.0, 0.9, &mut espeak)
                        .map(|samples| {
                            if let Some(player) = &player {
                                let _ = player.send(samples.clone());
                            }
                            Made {
                                text,
                                asked,
                                began,
                                ready: Instant::now(),
                                samples,
                                cached: false,
                            }
                        });
                    if outgoing.send(result).is_err() {
                        return;
                    }
                }
            })
            .context("cannot start the voice's thread")?;
        let (load_s, openers_s) = loaded_rx
            .recv()
            .map_err(|_| anyhow!("the voice's thread ended before it had loaded"))??;
        Ok(Self {
            pieces,
            made,
            load_s,
            openers_s,
        })
    }
}

/// `aplay` fed raw samples as they are made.
fn player(device: &str) -> Result<mpsc::Sender<Vec<f32>>> {
    let mut child = Command::new("aplay")
        .args(["-q", "-t", "raw", "-f", "S16_LE", "-c", "1"])
        .args(["-r", &SAMPLE_RATE.to_string(), "-D", device])
        .stdin(Stdio::piped())
        .spawn()
        .context("cannot run aplay")?;
    let mut stdin = child.stdin.take().context("aplay has no stdin")?;
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    std::thread::Builder::new()
        .name("player".into())
        .spawn(move || {
            for samples in rx {
                let bytes: Vec<u8> = samples
                    .iter()
                    .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
                    .collect();
                if stdin.write_all(&bytes).is_err() {
                    break;
                }
            }
            drop(stdin);
            let _ = child.wait();
        })
        .context("cannot start the player's thread")?;
    Ok(tx)
}

/// The pieces laid end to end as a player would play them: when sound starts, how long it
/// stood waiting for a piece that was not ready, and when the last word ends. Seconds from
/// `origin`.
struct Timeline {
    first_sound_s: f64,
    stall_s: f64,
    end_s: f64,
    /// When the first piece that had to be made starts: the line after an opener, or the
    /// same as the first sound when there was none.
    line_s: f64,
    /// The silence after an opener before the line starts. Part of `stall_s`.
    opener_gap_s: f64,
    /// The reply as it would have sounded, the stalls as silence.
    samples: Vec<f32>,
}

fn timeline(origin: Instant, made: &[Made]) -> Option<Timeline> {
    let first = made.first()?;
    let first_sound_s = first.ready.duration_since(origin).as_secs_f64();
    let mut end_s = first_sound_s;
    let mut stall_s = 0.0;
    let mut samples = Vec::new();
    let (mut line_s, mut opener_gap_s) = (first_sound_s, 0.0);
    for (i, piece) in made.iter().enumerate() {
        let ready_s = piece.ready.duration_since(origin).as_secs_f64();
        if i == 1 && first.cached {
            line_s = ready_s.max(end_s);
            opener_gap_s = (ready_s - end_s).max(0.0);
        }
        if ready_s > end_s {
            let wait = ready_s - end_s;
            // The first piece waits for nothing but itself.
            if !samples.is_empty() {
                stall_s += wait;
                samples.extend(std::iter::repeat_n(
                    0.0,
                    (wait * f64::from(SAMPLE_RATE)) as usize,
                ));
            }
            end_s = ready_s;
        }
        end_s += piece.audio_s();
        samples.extend_from_slice(&piece.samples);
    }
    Some(Timeline {
        first_sound_s,
        stall_s,
        end_s,
        line_s,
        opener_gap_s,
        samples,
    })
}

fn talk(args: &TalkArgs) -> Result<()> {
    let split = match args.split {
        SplitArg::Whole => Split::Whole,
        SplitArg::Sentence => Split::Sentence,
        SplitArg::Clause => Split::Clause,
    };
    let situations = situations(&args.model)?;
    if let Some(dir) = &args.wav_dir {
        std::fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
    }
    let playing = if args.play {
        Some(player(&args.device)?)
    } else {
        None
    };
    // The voice first: its threads are pinned as they are born, and the model's must not be
    // born on the voice's processors.
    let openers = match &args.openers {
        Some(path) => read_openers(path)?,
        None => Vec::new(),
    };
    let voice = VoiceThread::start(args, openers.clone(), playing)?;
    if !openers.is_empty() {
        eprintln!(
            "{} openers made in {:.1} s, {:.1} s of sound",
            openers.len(),
            voice.openers_s.0,
            voice.openers_s.1
        );
    }
    // The names of the threads that are not the model's, for the nice values.
    let spare = ["voice", "player"];
    let mut model = Model::open(&args.model)?;
    eprintln!(
        "model loaded in {:.2} s, voice in {:.2} s; the model's thread nice values: {}",
        model.load_s,
        voice.load_s,
        nice_summary(&spare)
    );
    if let Some(nice) = args.model.nice {
        renice(nice, &spare);
    }
    let (mut sounds, mut stalls, mut ends, mut firsts, mut dones, mut rates) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut lines, mut gaps, mut opened) = (vec![], vec![], 0usize);
    let mut number = 0usize;
    for round_no in 0..args.model.rounds.max(1) {
        for (i, situation) in situations.iter().enumerate() {
            let origin = Instant::now();
            let mut splitter = Splitter::new(split).openers(&openers);
            let mut sent = 0usize;
            let pieces = voice.pieces.clone();
            let run = ask(&mut model, situation, |text, now| {
                for piece in splitter.push(text) {
                    sent += 1;
                    let _ = pieces.send((now, piece));
                }
            })?;
            if let Some(piece) = splitter.finish() {
                sent += 1;
                let _ = voice.pieces.send((Instant::now(), piece));
            }
            let mut made = Vec::new();
            for _ in 0..sent {
                made.push(
                    voice
                        .made
                        .recv()
                        .map_err(|_| anyhow!("the voice's thread has gone"))??,
                );
            }
            let seconds = |t: Instant| round(t.duration_since(origin).as_secs_f64(), 3);
            let mut line = run.json();
            line["round"] = json!(round_no);
            line["situation"] = json!(i);
            line["pieces"] = made
                .iter()
                .map(|m| {
                    json!({
                        "text": m.text,
                        "asked_s": seconds(m.asked),
                        "began_s": seconds(m.began),
                        "ready_s": seconds(m.ready),
                        "audio_s": round(m.audio_s(), 3),
                        "cached": m.cached,
                    })
                })
                .collect();
            if let Some(timeline) = timeline(origin, &made) {
                line["first_sound_s"] = json!(round(timeline.first_sound_s, 3));
                line["stall_s"] = json!(round(timeline.stall_s, 3));
                line["speech_end_s"] = json!(round(timeline.end_s, 3));
                line["line_s"] = json!(round(timeline.line_s, 3));
                if made[0].cached {
                    line["opener_gap_s"] = json!(round(timeline.opener_gap_s, 3));
                    gaps.push(timeline.opener_gap_s);
                    opened += 1;
                }
                lines.push(timeline.line_s);
                sounds.push(timeline.first_sound_s);
                stalls.push(timeline.stall_s);
                ends.push(timeline.end_s);
                eprintln!(
                    "  {:>2}: sound at {:.2} s (first token {:.2}, model done {:.2}), stalled {:.2} s: {}",
                    i,
                    timeline.first_sound_s,
                    run.first_token_s.unwrap_or(f64::NAN),
                    run.total_s,
                    timeline.stall_s,
                    made.iter()
                        .map(|m| m.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" | ")
                );
                if let Some(dir) = &args.wav_dir {
                    audio::write_wav(&dir.join(format!("{number:03}.wav")), &timeline.samples)?;
                }
                if args.play {
                    // Let it be heard out before the next is asked for.
                    let left = timeline.end_s - origin.elapsed().as_secs_f64();
                    std::thread::sleep(Duration::from_secs_f64(left.max(0.0) + 0.6));
                }
            } else {
                eprintln!("  {:>2}: nothing to say in {:?}", i, run.reply);
            }
            println!("{line}");
            if let Some(first) = run.first_token_s {
                firsts.push(first);
            }
            if let Some(rate) = line["tokens_per_s"].as_f64() {
                rates.push(rate);
            }
            dones.push(run.total_s);
            number += 1;
        }
    }
    println!(
        "{}",
        json!({
            "summary": "talk",
            "model": args.model.model.file_name().map(|n| n.to_string_lossy()),
            "split": match args.split { SplitArg::Whole => "whole", SplitArg::Sentence => "sentence", SplitArg::Clause => "clause" },
            "llm_cpus": args.model.cpus,
            "tts_cpus": args.tts_cpus,
            "tts_threads": args.tts_threads,
            "tts_nice": args.tts_nice,
            "runs": dones.len(),
            "spoken": sounds.len(),
            "first_token_s_median": round(median(&firsts), 3),
            "tokens_per_s_median": round(median(&rates), 1),
            "model_done_s_median": round(median(&dones), 3),
            "first_sound_s_median": round(median(&sounds), 3),
            "first_sound_s_worst": round(sounds.iter().copied().fold(0.0, f64::max), 3),
            "stall_s_median": round(median(&stalls), 3),
            "stall_s_worst": round(stalls.iter().copied().fold(0.0, f64::max), 3),
            "stalled_runs": stalls.iter().filter(|s| **s > 0.05).count(),
            "speech_end_s_median": round(median(&ends), 3),
            "openers": openers.len(),
            "opened_runs": opened,
            "line_s_median": round(median(&lines), 3),
            "line_s_worst": round(lines.iter().copied().fold(0.0, f64::max), 3),
            "opener_gap_s_median": if gaps.is_empty() { json!(null) } else { json!(round(median(&gaps), 3)) },
            "opener_gap_s_worst": if gaps.is_empty() { json!(null) } else { json!(round(gaps.iter().copied().fold(0.0, f64::max), 3)) },
            "thread_nice_after": nice_summary(&spare),
        })
    );
    Ok(())
}

/// Every opener as a wav, to be listened to: the voice does not say every noise as spelt.
fn openers(args: &OpenerArgs) -> Result<()> {
    let list = read_openers(&args.openers)?;
    std::fs::create_dir_all(&args.wav_dir)
        .with_context(|| format!("{}", args.wav_dir.display()))?;
    let config = Config::read(&args.voice_dir)?;
    let mut kitten = Kitten::open(&config, args.tts_threads, false)?;
    let voice = kitten.voice(&args.voice)?;
    let mut espeak = Espeak::default();
    let (mut total, began) = (0.0, Instant::now());
    for (i, opener) in list.iter().enumerate() {
        let samples = kitten.say(opener, &voice, 1.0, 0.9, &mut espeak)?;
        let seconds = samples.len() as f64 / f64::from(SAMPLE_RATE);
        total += seconds;
        let name: String = opener
            .chars()
            .filter_map(|c| match c {
                c if c.is_alphanumeric() => Some(c.to_ascii_lowercase()),
                ' ' | '-' => Some('-'),
                _ => None,
            })
            .collect();
        audio::write_wav(&args.wav_dir.join(format!("{i:03}-{name}.wav")), &samples)?;
        println!("{seconds:>5.2} s  {opener}");
    }
    eprintln!(
        "{} openers, {total:.1} s of sound, made in {:.1} s",
        list.len(),
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Mode::Llm(args) => llm(&args),
        Mode::Talk(args) => talk(&args),
        Mode::Openers(args) => openers(&args),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(origin: Instant, ready_s: f64, audio_s: f64) -> Made {
        let ready = origin + Duration::from_secs_f64(ready_s);
        Made {
            text: String::new(),
            asked: origin,
            began: origin,
            ready,
            samples: vec![0.1; (audio_s * f64::from(SAMPLE_RATE)) as usize],
            cached: false,
        }
    }

    #[test]
    fn an_opener_is_first_sound_and_the_line_comes_after_a_gap() {
        let origin = Instant::now();
        let mut opener = piece(origin, 0.3, 0.5);
        opener.cached = true;
        let made = [opener, piece(origin, 1.4, 2.0), piece(origin, 2.0, 1.0)];
        let timeline = timeline(origin, &made).unwrap();
        assert!((timeline.first_sound_s - 0.3).abs() < 1e-6);
        assert!((timeline.line_s - 1.4).abs() < 1e-3);
        assert!((timeline.opener_gap_s - 0.6).abs() < 1e-3);
        assert!((timeline.stall_s - 0.6).abs() < 1e-3);
        // With no opener the line is the first sound.
        let made = [piece(origin, 1.0, 2.0)];
        let plain = super::timeline(origin, &made).unwrap();
        assert!((plain.line_s - 1.0).abs() < 1e-6);
        assert!(plain.opener_gap_s.abs() < 1e-6);
    }

    #[test]
    fn the_tuned_situations_are_prompts() {
        let all = tuned_situations();
        assert_eq!(
            all[0],
            "doing: just spotted a dog\nsees: dog, near, left\nmood: excited"
        );
        assert!(all.iter().all(|s| s.starts_with("doing: ")));
        assert!(all.iter().any(|s| s.contains("\nbattery: low")));
    }

    #[test]
    fn a_piece_ready_in_time_does_not_stall() {
        let origin = Instant::now();
        let made = [piece(origin, 1.0, 2.0), piece(origin, 2.5, 1.0)];
        let timeline = timeline(origin, &made).unwrap();
        assert!((timeline.first_sound_s - 1.0).abs() < 1e-6);
        assert!(timeline.stall_s.abs() < 1e-6);
        assert!((timeline.end_s - 4.0).abs() < 1e-3);
    }

    #[test]
    fn a_late_piece_is_a_stall_and_a_silence() {
        let origin = Instant::now();
        let made = [piece(origin, 1.0, 1.0), piece(origin, 2.5, 1.0)];
        let timeline = timeline(origin, &made).unwrap();
        assert!((timeline.stall_s - 0.5).abs() < 1e-3);
        assert!((timeline.end_s - 3.5).abs() < 1e-3);
        let seconds = timeline.samples.len() as f64 / f64::from(SAMPLE_RATE);
        assert!((seconds - 2.5).abs() < 1e-2);
    }

    #[test]
    fn processor_lists() {
        assert_eq!(cpus("4-7").unwrap(), [4, 5, 6, 7]);
        assert_eq!(cpus("0, 2").unwrap(), [0, 2]);
        assert!(cpus("").unwrap().is_empty());
        assert!(cpus("3-1").is_err());
    }
}
