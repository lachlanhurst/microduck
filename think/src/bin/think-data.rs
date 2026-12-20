//! Makes the set a model is tuned on to talk like Dukki, from the lines of `think/lines`.
//!
//! ```text
//! think-data --lines think/lines --out /tmp/dukki-data
//! ```
//!
//! Thousands of times over it makes up a situation the robot could be in, has
//! [`think::situation`] write the prompt for it (the same code that writes the prompt on the
//! robot) and has [`think::lines`] put a reply together for it from the written lines. What
//! comes out, in `--out`:
//!
//! | file | what |
//! |---|---|
//! | `train.jsonl` | the training set: `system`, `prompt`, `reply`, and what the reply was made of |
//! | `eval.jsonl` | the same from lines kept out of training, for knowing when to stop |
//! | `situations.jsonl` | situations with no reply, for reading what the tuned model says |
//! | `prompts.txt` | the same, one a line with `\n` written out, for `think-bench --prompts` |
//! | `openers.txt` | every opener, one a line, for `think-bench --openers` |
//! | `report.txt` | counts, and where the lines are thin |
//!
//! The same seed gives the same files.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde_json::json;
use think::lines::{Book, Recipe, Rng};
use think::situation::{Doing, Readings, SYSTEM, Seen, Situation};

#[derive(Parser)]
#[command(about = "Make the set a model is tuned on to talk like Dukki")]
struct Cli {
    /// The folder of lines files.
    #[arg(long, default_value = "think/lines")]
    lines: PathBuf,
    /// Where to write.
    #[arg(long)]
    out: PathBuf,
    /// How many replies to train on.
    #[arg(long, default_value_t = 16000)]
    train: usize,
    /// How many, from lines kept out of training, to judge by.
    #[arg(long, default_value_t = 600)]
    eval: usize,
    /// How many situations with no reply.
    #[arg(long, default_value_t = 300)]
    situations: usize,
    /// The share of the lines kept out of training.
    #[arg(long, default_value_t = 0.07)]
    hold_out: f64,
    /// The share of replies that start with an opener, of those that may.
    #[arg(long, default_value_t = 0.4)]
    opener_share: f64,
    /// The share of replies with an aside, of those with a reading out of the ordinary.
    #[arg(long, default_value_t = 0.55)]
    extra_share: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

/// What the camera can name, and how often each is about the house.
const THINGS: [(&str, f64); 23] = [
    ("person", 6.0),
    ("cat", 2.5),
    ("dog", 2.5),
    ("potted plant", 1.2),
    ("chair", 1.5),
    ("couch", 1.2),
    ("bed", 0.8),
    ("dining table", 1.0),
    ("tv", 1.0),
    ("laptop", 0.8),
    ("book", 0.8),
    ("bottle", 0.8),
    ("cup", 0.8),
    ("backpack", 0.6),
    ("handbag", 0.4),
    ("suitcase", 0.4),
    ("sports ball", 0.8),
    ("teddy bear", 0.6),
    ("vase", 0.5),
    ("clock", 0.5),
    ("bicycle", 0.4),
    ("bird", 0.3),
    ("umbrella", 0.3),
];

/// How often each occasion comes up, roughly as `autod` raises them on a quiet evening: mostly
/// the duck filling a silence and naming what it sees.
const OCCASIONS: [(Doing, f64); 21] = [
    (Doing::Musing, 20.0),
    (Doing::Idle, 7.0),
    (Doing::Explore, 8.0),
    (Doing::Survey, 5.0),
    (Doing::Saw, 20.0),
    (Doing::SawAgain, 6.0),
    (Doing::SawMoved, 3.0),
    (Doing::Approach, 4.0),
    (Doing::Greet, 5.0),
    (Doing::Missed, 3.0),
    (Doing::Blocked, 6.0),
    (Doing::BoxedIn, 2.0),
    (Doing::Edge, 2.5),
    (Doing::Lost, 1.5),
    (Doing::Found, 1.5),
    (Doing::GotUp, 3.5),
    (Doing::Help, 1.0),
    (Doing::Petted, 2.5),
    (Doing::Voice, 2.0),
    (Doing::Tired, 2.0),
    (Doing::Hello, 2.5),
];

fn thing(rng: &mut Rng, among: &[&str]) -> String {
    let fitting: Vec<(&str, f64)> = THINGS
        .iter()
        .copied()
        .filter(|(label, _)| among.is_empty() || among.contains(label))
        .collect();
    let weights: Vec<f64> = fitting.iter().map(|(_, w)| *w).collect();
    fitting[rng.weighted(&weights)].0.to_owned()
}

fn seen(rng: &mut Rng, label: &str, nearest: f32, furthest: f32) -> Seen {
    // Nearer things are seen more often than far ones, and now and then the distance or the
    // side is not known.
    let spread = rng.unit() as f32;
    Seen {
        label: label.to_owned(),
        distance_m: rng
            .chance(0.88)
            .then_some(nearest + (furthest - nearest) * spread * spread),
        bearing_rad: rng.chance(0.92).then(|| rng.between(-0.8, 0.8)),
    }
}

/// A situation the robot could be in.
fn situation(rng: &mut Rng) -> Situation {
    let weights: Vec<f64> = OCCASIONS.iter().map(|(_, w)| *w).collect();
    let doing = OCCASIONS[rng.weighted(&weights)].0;
    let mut s = Situation::new(doing);
    s.seed = rng.draw();

    if doing.wants_a_thing() {
        let about = match doing {
            Doing::SawMoved => thing(rng, &["person", "cat", "dog", "sports ball"]),
            Doing::Approach | Doing::Greet | Doing::Missed => thing(rng, &["person", "cat", "dog"]),
            _ => thing(rng, &[]),
        };
        match doing {
            // Gone by the time it got there: not in sight.
            Doing::Missed => {}
            Doing::Approach => s.sees.push(seen(rng, &about, 0.7, 4.0)),
            Doing::Greet => s.sees.push(seen(rng, &about, 0.25, 1.0)),
            _ => s.sees.push(seen(rng, &about, 0.2, 4.5)),
        }
        s.about = Some(about);
    }
    let others = match (doing.wants_a_thing(), rng.unit()) {
        (true, u) if u < 0.6 => 0,
        (false, u) if u < 0.5 => 0,
        (_, u) if u < 0.85 => 1,
        _ => 2,
    };
    for _ in 0..others {
        let label = thing(rng, &[]);
        if s.sees.iter().any(|t| t.label == label) || s.about.as_deref() == Some(&label) {
            continue;
        }
        s.sees.push(seen(rng, &label, 0.3, 5.0));
    }

    let company = s.sees.iter().any(|t| t.label == "person")
        || s.about.as_deref() == Some("person")
        || matches!(doing, Doing::Petted | Doing::Voice);
    let band = |rng: &mut Rng, shares: [f64; 3], bands: [(f32, f32); 3]| {
        let (low, high) = bands[rng.weighted(&shares)];
        rng.between(low, high)
    };
    let battery_shares = if doing == Doing::Tired {
        [0.15, 0.6, 0.25]
    } else {
        [0.85, 0.1, 0.05]
    };
    s.readings = Readings {
        battery_percent: Some(band(
            rng,
            battery_shares,
            [(25.0, 100.0), (10.0, 24.9), (1.0, 9.9)],
        )),
        motor_max_c: Some(band(
            rng,
            [0.9, 0.07, 0.03],
            [(35.0, 71.9), (72.0, 79.9), (80.0, 88.0)],
        )),
        cpu_c: Some(band(
            rng,
            [0.92, 0.06, 0.02],
            [(40.0, 74.9), (75.0, 81.9), (82.0, 92.0)],
        )),
        hour: Some(match rng.weighted(&[0.8, 0.13, 0.07]) {
            0 => 8 + rng.below(14) as u8,
            1 => [22, 23, 0, 1, 2, 3, 4][rng.below(7)],
            _ => 5 + rng.below(3) as u8,
        }),
        since_person_s: Some(if company {
            rng.between(0.0, 60.0)
        } else {
            band(
                rng,
                [0.75, 0.17, 0.08],
                [(0.0, 599.0), (600.0, 3599.0), (3600.0, 30000.0)],
            )
        }),
        new_place: rng.chance(match doing {
            Doing::Explore | Doing::Survey | Doing::Musing | Doing::Lost => 0.1,
            _ => 0.04,
        }),
        recent_falls: match doing {
            Doing::GotUp | Doing::Help => 1 + [0, 0, 0, 0, 0, 1, 1, 2, 3][rng.below(9)],
            _ if rng.chance(0.04) => 2 + rng.below(2) as u32,
            _ => 0,
        },
    };
    s
}

/// What it said lately: some of the time nothing, else one or two replies. Half the time one
/// of them is a reply to this very situation, as it would be on a robot that has just said
/// something about the dog and is asked about the dog again: that is what teaches the model
/// to say something else, the reply that follows never being the one remembered.
fn remembered(
    rng: &mut Rng,
    lately: &[String],
    book: &Book,
    s: &Situation,
    recipe: &Recipe,
) -> Vec<String> {
    if lately.is_empty() || rng.chance(0.4) {
        return Vec::new();
    }
    let mut said = Vec::new();
    if rng.chance(0.4) {
        said.push(rng.pick(lately).clone());
    }
    if rng.chance(0.5) {
        // The lines it could have said before are the ones it knows: never a held-out one.
        let known = Recipe {
            held: false,
            ..*recipe
        };
        said.extend(book.compose(s, &known, rng).map(|made| made.reply));
    }
    if said.is_empty() {
        said.push(rng.pick(lately).clone());
    }
    said
}

fn words(text: &str) -> usize {
    text.split_whitespace().count()
}

fn percentile(sorted: &[usize], p: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[derive(Default)]
struct Tally {
    replies: usize,
    openers: usize,
    asides: usize,
    noted: usize,
    dukki: usize,
    lengths: Vec<usize>,
    distinct: BTreeSet<String>,
    by_occasion: BTreeMap<&'static str, usize>,
    by_opener: BTreeMap<String, usize>,
    line_uses: BTreeMap<usize, usize>,
    /// For an occasion and mood: how many situations, and the lines there were to choose among.
    pools: BTreeMap<(&'static str, &'static str), (usize, usize)>,
    unanswered: BTreeMap<(&'static str, &'static str), usize>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut book = Book::load(&cli.lines)?;
    book.hold_out(cli.hold_out, cli.seed);
    std::fs::create_dir_all(&cli.out).with_context(|| format!("{}", cli.out.display()))?;
    let create = |name: &str| -> Result<std::io::BufWriter<std::fs::File>> {
        let path = cli.out.join(name);
        Ok(std::io::BufWriter::new(
            std::fs::File::create(&path).with_context(|| format!("{}", path.display()))?,
        ))
    };

    let mut rng = Rng::new(cli.seed);
    let mut tally = Tally::default();
    let mut lately: Vec<String> = Vec::new();
    for (name, wanted, held) in [
        ("train.jsonl", cli.train, false),
        ("eval.jsonl", cli.eval, true),
    ] {
        let recipe = Recipe {
            opener_share: cli.opener_share,
            extra_share: cli.extra_share,
            held,
        };
        let mut file = create(name)?;
        let (mut written, mut tries) = (0, 0);
        while written < wanted {
            tries += 1;
            if tries > wanted * 200 + 1000 {
                bail!("{name}: too few lines fit; {written} of {wanted} written");
            }
            let mut s = situation(&mut rng);
            s.said = remembered(&mut rng, &lately, &book, &s, &recipe);
            let mood = s.mood().word();
            let Some(made) = book.compose(&s, &recipe, &mut rng) else {
                if !held {
                    *tally
                        .unanswered
                        .entry((s.doing.occasion(), mood))
                        .or_default() += 1;
                }
                continue;
            };
            // What it has just said is not what it says next, nor anything with the same
            // line in it.
            let core = |reply: &str| -> String {
                let reply = made.opener.as_deref().map_or(reply, |o| {
                    reply.strip_prefix(o).map_or(reply, str::trim_start)
                });
                reply.chars().take(24).collect()
            };
            let mine = core(&made.reply);
            if s.said.iter().any(|said| said.contains(mine.as_str())) {
                continue;
            }
            writeln!(
                file,
                "{}",
                json!({
                    "system": SYSTEM,
                    "prompt": s.prompt(),
                    "reply": made.reply,
                    "occasion": s.doing.occasion(),
                    "mood": mood,
                    "opener": made.opener,
                    "line": made.line,
                    "section": made.section,
                    "extra": made.extra,
                })
            )?;
            written += 1;
            if lately.len() < 64 {
                lately.push(made.reply.clone());
            } else {
                let at = rng.below(lately.len());
                lately[at] = made.reply.clone();
            }
            if held {
                continue;
            }
            tally.replies += 1;
            tally.openers += usize::from(made.opener.is_some());
            tally.asides += usize::from(made.extra.is_some());
            tally.noted += usize::from(!s.readings.notes().is_empty());
            tally.dukki += usize::from(made.reply.contains("Dukki"));
            tally.lengths.push(words(&made.reply));
            *tally.by_occasion.entry(s.doing.occasion()).or_default() += 1;
            if let Some(opener) = &made.opener {
                *tally.by_opener.entry(opener.clone()).or_default() += 1;
            }
            *tally.line_uses.entry(made.line).or_default() += 1;
            let pool = tally.pools.entry((s.doing.occasion(), mood)).or_default();
            pool.0 += 1;
            pool.1 += book.pool(&s, false);
            tally.distinct.insert(made.reply);
        }
        file.flush()?;
    }

    let mut situations = create("situations.jsonl")?;
    let mut prompts = create("prompts.txt")?;
    for _ in 0..cli.situations {
        let mut s = situation(&mut rng);
        s.said = remembered(&mut rng, &lately, &book, &s, &Recipe::default());
        let prompt = s.prompt();
        writeln!(
            situations,
            "{}",
            json!({
                "system": SYSTEM,
                "prompt": prompt,
                "occasion": s.doing.occasion(),
                "mood": s.mood().word(),
            })
        )?;
        writeln!(prompts, "{}", prompt.replace('\n', "\\n"))?;
    }
    situations.flush()?;
    prompts.flush()?;

    let openers = book.openers.all();
    std::fs::write(cli.out.join("openers.txt"), openers.join("\n") + "\n")?;

    let report = report(&book, &tally, openers.len());
    std::fs::write(cli.out.join("report.txt"), &report)?;
    print!("{report}");
    Ok(())
}

fn report(book: &Book, tally: &Tally, openers: usize) -> String {
    let mut out = String::new();
    let share = |n: usize, of: usize| 100.0 * n as f64 / of.max(1) as f64;
    let lines = book.sections.iter().filter(|s| !s.extra);
    let extras = book.sections.iter().filter(|s| s.extra);
    let count =
        |sections: &mut dyn Iterator<Item = &think::lines::Section>| -> (usize, usize, usize) {
            let mut totals = (0, 0, 0);
            for section in sections {
                totals.0 += section.lines.len();
                totals.1 += section.lines.iter().map(|l| l.ways.len()).sum::<usize>();
                totals.2 += section.lines.iter().filter(|l| l.held).count();
            }
            totals
        };
    let (written, ways, held) = count(&mut lines.clone());
    let (asides, aside_ways, _) = count(&mut extras.clone());
    let _ = writeln!(out, "written");
    let _ = writeln!(
        out,
        "  lines        {written:>6}  ({ways} with their choices made; {held} kept out of training)"
    );
    let _ = writeln!(
        out,
        "  asides       {asides:>6}  ({aside_ways} with their choices made)"
    );
    let _ = writeln!(out, "  openers      {openers:>6}");
    let _ = writeln!(out, "  sections     {:>6}", book.sections.len());

    let mut lengths = tally.lengths.clone();
    lengths.sort_unstable();
    let mean = lengths.iter().sum::<usize>() as f64 / lengths.len().max(1) as f64;
    let _ = writeln!(out, "\ntraining set");
    let _ = writeln!(
        out,
        "  replies      {:>6}  ({} different, {:.0} %)",
        tally.replies,
        tally.distinct.len(),
        share(tally.distinct.len(), tally.replies)
    );
    let _ = writeln!(
        out,
        "  with opener  {:>5.0} %   with an aside {:.0} % (of the {:.0} % with something to remark on: {:.0} %)",
        share(tally.openers, tally.replies),
        share(tally.asides, tally.replies),
        share(tally.noted, tally.replies),
        share(tally.asides, tally.noted),
    );
    let _ = writeln!(
        out,
        "  say \"Dukki\"  {:>5.1} %",
        share(tally.dukki, tally.replies)
    );
    let _ = writeln!(
        out,
        "  words        mean {mean:.1}, a tenth under {}, half under {}, a tenth over {}, longest {}",
        percentile(&lengths, 0.1),
        percentile(&lengths, 0.5),
        percentile(&lengths, 0.9),
        lengths.last().copied().unwrap_or(0)
    );
    let mut uses: Vec<usize> = tally.line_uses.values().copied().collect();
    uses.sort_unstable();
    let _ = writeln!(
        out,
        "  a line is used {} times at the middle, {} at the most; {} lines never",
        percentile(&uses, 0.5),
        uses.last().copied().unwrap_or(0),
        written - held - uses.len().min(written - held)
    );

    let _ = writeln!(
        out,
        "\nby occasion (share of replies, lines written for it)"
    );
    for doing in Doing::ALL {
        let name = doing.occasion();
        let lines: usize = book
            .sections
            .iter()
            .filter(|s| s.occasions.contains(&doing))
            .map(|s| s.lines.len())
            .sum();
        let _ = writeln!(
            out,
            "  {name:<10} {:>5.1} %  {lines:>4}",
            share(
                tally.by_occasion.get(name).copied().unwrap_or(0),
                tally.replies
            )
        );
    }

    let mut thin: Vec<(f64, &str, &str, usize)> = tally
        .pools
        .iter()
        .map(|((occasion, mood), (n, pool))| (*pool as f64 / *n as f64, *occasion, *mood, *n))
        .filter(|(mean, ..)| *mean < 25.0)
        .collect();
    thin.sort_by(|a, b| a.0.total_cmp(&b.0));
    let _ = writeln!(
        out,
        "\nthin spots: fewer than 25 lines to choose among (lines, occasion, mood, replies)"
    );
    for (mean, occasion, mood, n) in thin {
        let _ = writeln!(out, "  {mean:>5.1}  {occasion:<10} {mood:<12} {n:>5}");
    }
    if !tally.unanswered.is_empty() {
        let _ = writeln!(out, "\nno line at all (occasion, mood, situations)");
        for ((occasion, mood), n) in &tally.unanswered {
            let _ = writeln!(out, "  {occasion:<10} {mood:<12} {n:>5}");
        }
    }
    let mut openers: Vec<(&String, &usize)> = tally.by_opener.iter().collect();
    openers.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    let _ = writeln!(out, "\nopeners, the most used and the least");
    for (opener, n) in openers.iter().take(5).chain(openers.iter().rev().take(5)) {
        let _ = writeln!(out, "  {n:>5}  {opener}");
    }
    out
}
