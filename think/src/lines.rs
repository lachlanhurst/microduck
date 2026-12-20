//! The lines the model is tuned on, as they are written down, and one put together for a
//! situation.
//!
//! Nobody can write a line for every situation: there are twenty-one occasions, two dozen
//! things, eleven moods and a handful of readings that may each be out of the ordinary. So
//! what is written is parts, in the files of `think/lines`, and a reply is put together from
//! up to three of them:
//!
//! ```text
//! Oh!  A dog. A real one, with legs and everything.  Battery's low, mind, so keep it short.
//! ───  ───────────────────────────────────────────  ─────────────────────────────────────
//! opener           the line itself                        an aside (an "extra")
//! ```
//!
//! - The **line** is chosen among the sections of the lines files that fit the situation, the
//!   closer-fitting the likelier.
//! - The **opener** is one of a fixed list (`openers.txt`), a whole short utterance. The robot
//!   has every opener made into sound ahead of time, so it can be playing within a third of a
//!   second of the model starting to write, while the voice makes the rest. Most replies are
//!   given one so that the model learns to start that way.
//! - The **extra** is a remark on one reading that is out of the ordinary (a low battery, hot
//!   motors, the small hours), added to some of the replies whose line did not already turn
//!   on it. This is how the model comes to mention the battery when the battery is low, and
//!   not otherwise.
//!
//! A few thousand parts make hundreds of thousands of replies, which is what keeps a model of
//! this size from learning the lines by heart: it sees the same line with different openers,
//! asides and surroundings, and has to learn which part answers to which line of the prompt.
//!
//! # A lines file
//!
//! ```text
//! # a comment
//! @ saw thing=dog mood=excited,cheerful open=surprise,greet
//! A dog. A real one, with legs and everything.
//! [Hello|Hi there], dog. I'm Dukki. I'll be your duck today.
//! = Woof! Did I say that right?
//! ```
//!
//! `@` starts a section: the occasions it is for (`autod`'s names, with commas between), then
//! conditions, every one of which has to hold. `extra` in place of the occasions makes the
//! section's lines asides. The conditions:
//!
//! | condition | holds when |
//! |---|---|
//! | `thing=dog,cat` | the occasion is about one of these; `thing=*` for any thing, `thing=!person` for anything but |
//! | `sees=couch` | the occasion is not about a thing, and this is the first thing in sight; `sees=*` for anything |
//! | `mood=grumpy,bored` | the mood is one of these |
//! | `dist=close`, `side=left` | where that thing is, in the prompt's words |
//! | `battery=low`, `motors=hot`, `head=warm`, `time=late_at_night`, `alone=ages`, `place=new`, `falls=several_lately` | that line is in the prompt with those words (`_` for a space) |
//! | `open=surprise,think` | not a condition: the groups of opener that suit these lines; `open=none` for no opener. Without it the mood chooses |
//!
//! In a line, `[this|that]` is a choice as in sayd's phrases file, `{thing}` is the thing's
//! everyday name ("plant" for the detector's "potted plant"), `{a thing}` the same with its
//! article, and `{Thing}` and `{A thing}` the same with a capital. A line that starts with `=`
//! is said as written, never with an opener.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

use crate::pieces::speakable;
use crate::situation::{Doing, Mood, Readings, Situation, a};

/// A small generator of numbers that look random, the same on every machine for a given seed,
/// so that a training set can be made again exactly.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }

    pub fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number from 0 up to, not including, `n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.draw() % n.max(1) as u64) as usize
    }

    /// A number from 0 up to, not including, 1.
    pub fn unit(&mut self) -> f64 {
        (self.draw() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit() as f32
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    pub fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len())]
    }

    /// An index, each as likely as its weight.
    pub fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut at = self.unit() * total;
        for (i, w) in weights.iter().enumerate() {
            if at < *w {
                return i;
            }
            at -= w;
        }
        weights.len().saturating_sub(1)
    }
}

/// One line as written, and every way of making its choices.
#[derive(Debug, Clone)]
pub struct Line {
    /// Its number among all the lines of the book.
    pub id: usize,
    pub ways: Vec<String>,
    /// Said as written, never with an opener.
    pub bare: bool,
    /// Kept out of the training set, for judging the tuned model on lines it has not seen.
    pub held: bool,
}

#[derive(Debug, Clone)]
pub struct Section {
    /// The occasions it is for. Empty for a section of extras.
    pub occasions: Vec<Doing>,
    pub extra: bool,
    /// Every condition, as the name and the values any of which will do. `*` is any.
    pub conditions: Vec<(String, Vec<String>)>,
    /// The groups of opener that suit. `None`: the mood chooses. Empty: no opener.
    pub open: Option<Vec<String>>,
    pub lines: Vec<Line>,
    /// Where it was written, `file:line`.
    pub at: String,
}

impl Section {
    /// How closely the section fits, or `None` if a condition does not hold. A thing met by
    /// name counts one and one met by `*` a half, as does where it is; the mood and a reading
    /// out of the ordinary count one and a half, being what the reply most ought to show.
    pub fn fits(&self, s: &Situation) -> Option<f64> {
        if !self.extra && !self.occasions.contains(&s.doing) {
            return None;
        }
        let notes = s.readings.notes();
        // The thing the occasion is about, where it is in sight, or else the first thing.
        let subject = match &s.about {
            Some(about) => s.sees.iter().find(|t| t.label == *about),
            None => s.sees.first(),
        };
        let mut score = 0.0;
        for (name, values) in &self.conditions {
            // `*` is anything, and `!cat,!dog` anything but those: both count as loosely met.
            let but: Vec<&str> = values.iter().filter_map(|v| v.strip_prefix('!')).collect();
            let any = !but.is_empty() || values.iter().any(|v| v == "*");
            let has = |word: Option<&str>| match word {
                Some(word) if but.contains(&word) => None,
                Some(word) if any || values.iter().any(|v| v == word) => Some(()),
                _ => None,
            };
            let worth = match name.as_str() {
                "thing" => {
                    has(s.about.as_deref())?;
                    1.0
                }
                "sees" => {
                    if s.about.is_some() {
                        return None;
                    }
                    has(subject.map(|t| t.label.as_str()))?;
                    1.0
                }
                "mood" => {
                    has(Some(s.mood().word()))?;
                    1.5
                }
                "dist" => {
                    has(subject.and_then(|t| t.distance()))?;
                    0.5
                }
                "side" => {
                    has(subject.and_then(|t| t.side()))?;
                    0.5
                }
                note => {
                    has(notes.iter().find(|(n, _)| *n == note).map(|(_, w)| *w))?;
                    1.5
                }
            };
            score += if any { worth / 2.0 } else { worth };
        }
        Some(score)
    }

    fn turns_on(&self, name: &str) -> bool {
        self.conditions.iter().any(|(n, _)| n == name)
    }
}

/// The openers: whole short utterances a reply may start with, in groups by what they suit.
#[derive(Debug, Clone, Default)]
pub struct Openers {
    pub groups: BTreeMap<String, Vec<String>>,
    /// The groups that suit a mood, for a section that names none.
    pub moods: BTreeMap<String, Vec<String>>,
}

impl Openers {
    /// ```text
    /// [surprise]
    /// Oh!
    /// Well, well, well.
    ///
    /// mood curious: surprise, think
    /// ```
    pub fn parse(text: &str) -> Result<Self> {
        let mut out = Self::default();
        let mut group: Option<String> = None;
        for (number, line) in text.lines().enumerate() {
            let line = line.trim();
            let at = number + 1;
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                out.groups.entry(name.trim().to_owned()).or_default();
                group = Some(name.trim().to_owned());
            } else if let Some(rest) = line.strip_prefix("mood ") {
                let (mood, groups) = rest
                    .split_once(':')
                    .ok_or_else(|| anyhow!("line {at}: `mood <word>: <groups>`"))?;
                let mood = Mood::from_word(mood.trim())
                    .ok_or_else(|| anyhow!("line {at}: no mood `{}`", mood.trim()))?;
                let groups: Vec<String> = groups
                    .split(',')
                    .map(|g| g.trim().to_owned())
                    .filter(|g| !g.is_empty())
                    .collect();
                out.moods.insert(mood.word().to_owned(), groups);
            } else {
                let group = group
                    .as_ref()
                    .ok_or_else(|| anyhow!("line {at}: an opener before any [group]"))?;
                if !line.ends_with(['.', '!', '?']) {
                    bail!("line {at}: an opener is a whole utterance and ends in . ! or ?");
                }
                if speakable(line) != line {
                    bail!("line {at}: `{line}` has something the voice cannot say");
                }
                out.groups.get_mut(group).unwrap().push(line.to_owned());
            }
        }
        for (mood, groups) in &out.moods {
            for group in groups {
                if !out.groups.contains_key(group) {
                    bail!("mood {mood}: no group [{group}]");
                }
            }
        }
        for mood in Mood::ALL {
            if !out.moods.contains_key(mood.word()) {
                bail!("no `mood {}:` line", mood.word());
            }
        }
        Ok(out)
    }

    /// Every opener once, the longest first.
    pub fn all(&self) -> Vec<String> {
        let mut all: Vec<String> = self.groups.values().flatten().cloned().collect();
        all.sort();
        all.dedup();
        all.sort_by_key(|o| std::cmp::Reverse(o.len()));
        all
    }
}

/// How a reply is put together.
#[derive(Debug, Clone, Copy)]
pub struct Recipe {
    /// The share of replies given an opener, of those whose line may have one.
    pub opener_share: f64,
    /// The share of replies given an aside, of those with a reading out of the ordinary that
    /// the line did not turn on.
    pub extra_share: f64,
    /// Lines held out of training (`true`) or the rest (`false`).
    pub held: bool,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            opener_share: 0.4,
            extra_share: 0.55,
            held: false,
        }
    }
}

/// A reply, and what it was made of.
#[derive(Debug, Clone)]
pub struct Composed {
    pub reply: String,
    pub opener: Option<String>,
    /// The line's number, and where its section was written.
    pub line: usize,
    pub section: String,
    pub extra: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Book {
    pub sections: Vec<Section>,
    pub openers: Openers,
    /// How many lines there are, extras included.
    pub lines: usize,
}

const CONDITIONS: [&str; 5] = ["thing", "sees", "mood", "dist", "side"];

impl Book {
    /// Every `.txt` file of `dir`: `openers.txt` for the openers, the rest for lines.
    pub fn load(dir: &Path) -> Result<Self> {
        let openers_path = dir.join("openers.txt");
        let openers = Openers::parse(
            &std::fs::read_to_string(&openers_path)
                .with_context(|| format!("{}", openers_path.display()))?,
        )
        .with_context(|| format!("{}", openers_path.display()))?;
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .with_context(|| format!("{}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "txt") && *p != openers_path)
            .collect();
        paths.sort();
        let mut book = Self {
            sections: Vec::new(),
            openers,
            lines: 0,
        };
        for path in paths {
            let text =
                std::fs::read_to_string(&path).with_context(|| format!("{}", path.display()))?;
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            book.add(&name, &text)
                .with_context(|| format!("{}", path.display()))?;
        }
        if book.sections.is_empty() {
            bail!("{} has no lines", dir.display());
        }
        Ok(book)
    }

    /// The lines of one file, `name` for saying where they were.
    pub fn add(&mut self, name: &str, text: &str) -> Result<()> {
        for (number, line) in text.lines().enumerate() {
            let line = line.trim();
            let at = number + 1;
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(head) = line.strip_prefix('@') {
                let section = self
                    .head(head, &format!("{name}:{at}"))
                    .with_context(|| format!("line {at}"))?;
                self.sections.push(section);
                continue;
            }
            let section = self
                .sections
                .last_mut()
                .filter(|s| s.at.starts_with(&format!("{name}:")))
                .ok_or_else(|| anyhow!("line {at}: a line before any `@` section"))?;
            let (bare, text) = match line.strip_prefix('=') {
                Some(rest) => (true, rest.trim()),
                None => (false, line),
            };
            let ways = choices(text).with_context(|| format!("line {at}"))?;
            let fills = section.turns_on("thing") || section.turns_on("sees");
            for way in &ways {
                let filled = fill(way, "dog").with_context(|| format!("line {at}"))?;
                if filled != *way && !fills {
                    bail!("line {at}: a {{thing}} in a section with no thing= or sees=");
                }
                if speakable(&filled) != filled {
                    bail!("line {at}: `{filled}` has something the voice cannot say");
                }
                if !filled.ends_with(['.', '!', '?', '…']) {
                    bail!("line {at}: `{filled}` does not end in a full stop or the like");
                }
            }
            section.lines.push(Line {
                id: self.lines,
                ways,
                bare,
                held: false,
            });
            self.lines += 1;
        }
        Ok(())
    }

    fn head(&self, head: &str, at: &str) -> Result<Section> {
        let mut words = head.split_whitespace();
        let first = words.next().ok_or_else(|| anyhow!("`@` and nothing"))?;
        let extra = first == "extra";
        let mut occasions = Vec::new();
        if !extra {
            for name in first.split(',') {
                occasions.push(
                    Doing::from_occasion(name).ok_or_else(|| anyhow!("no occasion `{name}`"))?,
                );
            }
        }
        let mut conditions = Vec::new();
        let mut open = None;
        for word in words {
            let (name, values) = word
                .split_once('=')
                .ok_or_else(|| anyhow!("`{word}` is not `name=value`"))?;
            let values: Vec<String> = values.split(',').map(|v| v.replace('_', " ")).collect();
            if name == "open" {
                if values == ["none"] {
                    open = Some(Vec::new());
                    continue;
                }
                for group in &values {
                    if !self.openers.groups.contains_key(group) {
                        bail!("no opener group [{group}]");
                    }
                }
                open = Some(values);
                continue;
            }
            let note = Readings::NOTES.iter().find(|(n, _)| *n == name);
            if !CONDITIONS.contains(&name) && note.is_none() {
                bail!("no condition `{name}`");
            }
            let nots = values.iter().filter(|v| v.starts_with('!')).count();
            if nots != 0 && nots != values.len() {
                bail!("`{name}`: either the ones it is or the ones it is not");
            }
            for value in &values {
                let value = &value.trim_start_matches('!').to_owned();
                let known = match name {
                    "thing" | "sees" => true,
                    "mood" => Mood::from_word(value).is_some(),
                    "dist" => ["close", "near", "far"].contains(&value.as_str()),
                    "side" => ["left", "right", "ahead"].contains(&value.as_str()),
                    _ => note.is_some_and(|(_, words)| words.contains(&value.as_str())),
                };
                if !known {
                    bail!("`{name}` is never `{value}`");
                }
            }
            if name == "thing" && occasions.iter().any(|d| !d.wants_a_thing()) {
                bail!("thing= on an occasion that is not about a thing (sees= is the one)");
            }
            if name == "sees" && occasions.iter().any(|d| d.wants_a_thing()) {
                bail!("sees= on an occasion that is about a thing (thing= is the one)");
            }
            if extra && matches!(name, "thing" | "sees" | "dist" | "side") {
                bail!("an extra cannot turn on `{name}`");
            }
            conditions.push((name.to_owned(), values));
        }
        if extra && !conditions.iter().any(|(n, _)| n != "mood") {
            bail!("an extra has to turn on a reading");
        }
        Ok(Section {
            occasions,
            extra,
            conditions,
            open,
            lines: Vec::new(),
            at: at.to_owned(),
        })
    }

    /// Mark about `share` of the lines as held out of training, the same ones for a given
    /// seed. Extras are never held out.
    pub fn hold_out(&mut self, share: f64, seed: u64) {
        for section in self.sections.iter_mut().filter(|s| !s.extra) {
            // A section too small to spare one keeps them all.
            if section.lines.len() < 4 {
                continue;
            }
            for line in &mut section.lines {
                line.held =
                    Rng::new(seed ^ (line.id as u64).wrapping_mul(0x2545_F491)).unit() < share;
            }
        }
    }

    /// How many lines there are to choose among for the situation.
    pub fn pool(&self, s: &Situation, held: bool) -> usize {
        self.sections
            .iter()
            .filter(|sec| !sec.extra && sec.fits(s).is_some())
            .map(|sec| sec.lines.iter().filter(|l| l.held == held).count())
            .sum()
    }

    /// A reply for the situation, or `None` if no line fits it.
    pub fn compose(&self, s: &Situation, recipe: &Recipe, rng: &mut Rng) -> Option<Composed> {
        let usable = |section: &Section| {
            section
                .lines
                .iter()
                .filter(|l| section.extra || l.held == recipe.held)
                .count()
        };
        let choose = |rng: &mut Rng, extra: bool, must: Option<&str>| -> Option<&Section> {
            let fitting: Vec<(&Section, f64)> = self
                .sections
                .iter()
                .filter(|sec| sec.extra == extra && must.is_none_or(|name| sec.turns_on(name)))
                .filter_map(|sec| {
                    let count = usable(sec);
                    let score = sec.fits(s)?;
                    (count > 0).then(|| (sec, 3f64.powf(score) * (count as f64).sqrt()))
                })
                .collect();
            if fitting.is_empty() {
                return None;
            }
            let weights: Vec<f64> = fitting.iter().map(|(_, w)| *w).collect();
            Some(fitting[rng.weighted(&weights)].0)
        };
        let section = choose(rng, false, None)?;
        let lines: Vec<&Line> = section
            .lines
            .iter()
            .filter(|l| l.held == recipe.held)
            .collect();
        let line = *rng.pick(&lines);
        let thing = s
            .about
            .as_deref()
            .or(s.sees.first().map(|t| t.label.as_str()))
            .unwrap_or("thing");
        let core = fill(rng.pick(&line.ways), thing).ok()?;

        let mood = s.mood();
        let groups = match &section.open {
            Some(groups) => groups.as_slice(),
            None => self
                .openers
                .moods
                .get(mood.word())
                .map_or(&[][..], Vec::as_slice),
        };
        // "Oh! Oh good, ..." is a stammer: an opener that starts with the line's own first
        // word is left off.
        let first = |text: &str| -> String {
            text.chars()
                .take_while(|c| c.is_alphanumeric() || *c == '\'')
                .flat_map(char::to_lowercase)
                .collect()
        };
        let opener = (!line.bare && !groups.is_empty() && rng.chance(recipe.opener_share))
            .then(|| {
                let group = &self.openers.groups[rng.pick(groups)];
                (!group.is_empty()).then(|| rng.pick(group).clone())
            })
            .flatten()
            .filter(|opener| first(opener) != first(&core));

        // An aside on one reading the line did not already turn on, the pressing ones first.
        let open_notes: Vec<(&str, &str)> = s
            .readings
            .notes()
            .into_iter()
            .filter(|(name, _)| !section.turns_on(name))
            .collect();
        let mut extra = None;
        if !open_notes.is_empty() && rng.chance(recipe.extra_share) {
            let weights: Vec<f64> = open_notes.iter().map(|n| pressing(n.0, n.1)).collect();
            let (name, _) = open_notes[rng.weighted(&weights)];
            if let Some(asides) = choose(rng, true, Some(name)) {
                let aside = rng.pick(&asides.lines);
                extra = Some((aside.id, rng.pick(&aside.ways).clone()));
            }
        }

        let mut reply = String::new();
        for part in [
            opener.as_deref(),
            Some(core.as_str()),
            extra.as_ref().map(|(_, text)| text.as_str()),
        ]
        .into_iter()
        .flatten()
        {
            if !reply.is_empty() {
                reply.push(' ');
            }
            reply.push_str(part);
        }
        Some(Composed {
            reply,
            opener,
            line: line.id,
            section: section.at.clone(),
            extra: extra.map(|(id, _)| id),
        })
    }
}

/// How much a reading wants mentioning, beside the others.
fn pressing(name: &str, words: &str) -> f64 {
    match (name, words) {
        ("battery", "nearly flat") | ("motors", "hot") | ("head", "hot") => 4.0,
        ("falls", _) => 3.0,
        ("battery", _) => 2.5,
        ("place", _) => 2.0,
        _ => 1.0,
    }
}

/// What a thing is called out loud, where the detector's name is not it.
pub fn spoken(label: &str) -> &str {
    match label {
        "potted plant" => "plant",
        "dining table" => "table",
        "tv" => "TV",
        "sports ball" => "ball",
        "teddy bear" => "teddy",
        "cell phone" => "phone",
        other => other,
    }
}

/// `line` with `{thing}`, `{a thing}`, `{Thing}` and `{A thing}` filled in for `label`.
pub fn fill(line: &str, label: &str) -> Result<String> {
    let name = spoken(label);
    let capital = |text: &str| {
        let mut chars = text.chars();
        chars
            .next()
            .map(|c| c.to_uppercase().chain(chars).collect::<String>())
            .unwrap_or_default()
    };
    let mut out = String::new();
    let mut rest = line;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let end = rest[start..]
            .find('}')
            .ok_or_else(|| anyhow!("`{line}`: a {{ with no }}"))?
            + start;
        match &rest[start + 1..end] {
            "thing" => out.push_str(name),
            "a thing" => out.push_str(&a(name)),
            "Thing" => out.push_str(&capital(name)),
            "A thing" => out.push_str(&capital(&a(name))),
            other => bail!("`{line}`: nothing to put in {{{other}}}"),
        }
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Every way of making the `[this|that]` choices of `line`.
pub fn choices(line: &str) -> Result<Vec<String>> {
    let mut ways = vec![String::new()];
    let mut rest = line;
    while let Some(start) = rest.find('[') {
        let end = rest[start..]
            .find(']')
            .ok_or_else(|| anyhow!("`{line}`: a [ with no ]"))?
            + start;
        let head = &rest[..start];
        let options: Vec<&str> = rest[start + 1..end].split('|').collect();
        ways = ways
            .iter()
            .flat_map(|way| options.iter().map(move |o| format!("{way}{head}{o}")))
            .collect();
        if ways.len() > 64 {
            bail!("`{line}`: more than 64 ways");
        }
        rest = &rest[end + 1..];
    }
    if rest.contains(']') {
        bail!("`{line}`: a ] with no [");
    }
    for way in &mut ways {
        way.push_str(rest);
        *way = way.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    Ok(ways)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::situation::Seen;

    const OPENERS: &str = "\
[surprise]
Oh!
Well, well, well.
[think]
Hmm.
[grumble]
Typical.
mood cheerful: surprise
mood curious: surprise, think
mood excited: surprise
mood smug: think
mood bored: think
mood tired: grumble
mood sleepy: think
mood grumpy: grumble
mood nervous: surprise
mood embarrassed: grumble
mood lonely: think
";

    const LINES: &str = "\
@ saw thing=*
{A thing}. Noted.
@ saw thing=dog open=surprise
A dog. A real one.
= Woof! Did I say that right?
@ musing
I wonder what bread is like.
@ musing battery=low,nearly_flat open=none
Battery is getting low.
@ extra battery=low
Low battery, by the way.
@ extra time=late_at_night
It is late.
";

    fn book() -> Book {
        let mut book = Book {
            sections: Vec::new(),
            openers: Openers::parse(OPENERS).unwrap(),
            lines: 0,
        };
        book.add("test.txt", LINES).unwrap();
        book
    }

    fn saw(thing: &str) -> Situation {
        let mut s = Situation::new(Doing::Saw);
        s.about = Some(thing.into());
        s.sees = vec![Seen::named(thing)];
        s
    }

    #[test]
    fn choices_and_fills() {
        assert_eq!(
            choices("[Hi|Hey] [dog|puppy].").unwrap(),
            ["Hi dog.", "Hi puppy.", "Hey dog.", "Hey puppy."]
        );
        assert_eq!(choices("[Oh. |]Hello.").unwrap(), ["Oh. Hello.", "Hello."]);
        assert!(choices("[Oh").is_err());
        assert_eq!(
            fill("{A thing}. I like the {thing}.", "potted plant").unwrap(),
            "A plant. I like the plant."
        );
        assert_eq!(
            fill("Look, {a thing}.", "umbrella").unwrap(),
            "Look, an umbrella."
        );
        assert!(fill("{what}", "dog").is_err());
    }

    #[test]
    fn a_section_fits_when_every_condition_holds() {
        let book = book();
        let fits = |s: &Situation| -> Vec<Option<f64>> {
            book.sections.iter().map(|sec| sec.fits(s)).collect()
        };
        assert_eq!(
            fits(&saw("dog")),
            [Some(0.5), Some(1.0), None, None, None, None]
        );
        assert_eq!(fits(&saw("cup")), [Some(0.5), None, None, None, None, None]);
        let mut book = book.clone();
        book.add(
            "more.txt",
            "@ saw thing=!person,!cat\n{A thing}. It can stay.",
        )
        .unwrap();
        let but = book.sections.last().unwrap();
        assert_eq!(but.fits(&saw("cup")), Some(0.5));
        assert_eq!(but.fits(&saw("cat")), None);
        let mut low = Situation::new(Doing::Musing);
        low.readings.battery_percent = Some(20.0);
        assert_eq!(
            fits(&low),
            [None, None, Some(0.0), Some(1.5), Some(1.5), None]
        );
    }

    #[test]
    fn a_reply_is_opener_line_and_aside() {
        let book = book();
        let mut rng = Rng::new(7);
        let always = Recipe {
            opener_share: 1.0,
            extra_share: 1.0,
            held: false,
        };
        let mut s = saw("dog");
        s.readings.battery_percent = Some(20.0);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..200 {
            let made = book.compose(&s, &always, &mut rng).unwrap();
            assert!(
                made.reply.ends_with("Low battery, by the way."),
                "{}",
                made.reply
            );
            seen.insert(made.reply);
        }
        assert!(seen.contains("Woof! Did I say that right? Low battery, by the way."));
        assert!(seen.contains("Oh! A dog. A real one. Low battery, by the way."));
        assert!(seen.iter().any(|r| r.contains("A dog. Noted.")));
        // The tired mood of a low battery chooses the opener of the line that names no group.
        assert!(seen.contains("Typical. A dog. Noted. Low battery, by the way."));

        // A line that turns on the battery is not followed by an aside about it.
        let mut low = Situation::new(Doing::Musing);
        low.readings.battery_percent = Some(20.0);
        let mut both = (false, false);
        for _ in 0..200 {
            let made = book.compose(&low, &always, &mut rng).unwrap();
            match made.reply.as_str() {
                "Battery is getting low." => both.0 = true,
                "Typical. I wonder what bread is like. Low battery, by the way." => both.1 = true,
                other => panic!("{other}"),
            }
        }
        assert!(both.0 && both.1);
        assert!(
            book.compose(&Situation::new(Doing::Edge), &always, &mut rng)
                .is_none()
        );

        // An opener that starts as the line does is left off.
        let mut book = book.clone();
        book.add(
            "more.txt",
            "@ found open=surprise\nOh good, the map is back.",
        )
        .unwrap();
        let found = Situation::new(Doing::Found);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..50 {
            seen.insert(book.compose(&found, &always, &mut rng).unwrap().reply);
        }
        let seen: Vec<&str> = seen.iter().map(String::as_str).collect();
        assert_eq!(
            seen,
            [
                "Oh good, the map is back.",
                "Well, well, well. Oh good, the map is back."
            ]
        );
    }

    #[test]
    fn what_is_written_wrong_is_refused() {
        let add = |text: &str| book().add("more.txt", text);
        assert!(add("@ dancing\nLa.").is_err());
        assert!(add("@ saw thing=dog battery=empty\nLa.").is_err());
        assert!(add("@ musing thing=dog\nLa.").is_err());
        assert!(add("@ musing\nLook, {a thing}.").is_err());
        assert!(add("@ musing\nNo full stop").is_err());
        assert!(add("@ musing\nA *star*.").is_err());
        assert!(add("@ musing open=shouting\nLa.").is_err());
        assert!(add("@ extra mood=grumpy\nLa.").is_err());
        assert!(add("@ saw thing=dog,!cat\nLa.").is_err());
        assert!(add("La.").is_err());
        assert!(add("@ musing sees=*\nThat {thing} again.").is_ok());
    }

    #[test]
    fn held_out_lines_stay_out_of_training() {
        let mut book = book();
        let mut text = String::from("@ idle\n");
        for i in 0..200 {
            text.push_str(&format!("Line number {i}.\n"));
        }
        book.add("many.txt", &text).unwrap();
        book.hold_out(0.1, 1);
        let idle = book.sections.last().unwrap();
        let held = idle.lines.iter().filter(|l| l.held).count();
        assert!((8..=35).contains(&held), "{held}");
        let mut rng = Rng::new(3);
        let s = Situation::new(Doing::Idle);
        for held in [false, true] {
            let recipe = Recipe {
                held,
                ..Recipe::default()
            };
            for _ in 0..100 {
                let made = book.compose(&s, &recipe, &mut rng).unwrap();
                let line = idle.lines.iter().find(|l| l.id == made.line).unwrap();
                assert_eq!(line.held, held);
            }
        }
    }
}
