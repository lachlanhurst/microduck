//! What `thinkd` keeps in mind between one remark and the next, and how a request for a
//! remark becomes the [`Situation`] the model is asked about.
//!
//! `autod` says what has happened (an occasion, perhaps a thing, perhaps what the camera has
//! in view). The rest of a situation is not `autod`'s to know: how the battery and the motors
//! are comes from `robotd`'s health, the hour from the clock, and how long it has been since
//! anybody was about, how often the duck has fallen lately and what it said last are
//! remembered here.
//!
//! **A standing condition is not news every time.** A low battery, warm motors, a late hour
//! and an hour alone are true for a long while, and a model told so with every remark brings
//! them up in every remark. Each is passed on when it starts or changes, then no more often
//! than [`NOTE_EVERY`], and one at a time. The mood is still worked out from all of them: a
//! duck with a flat battery stays sleepy between the times it says why.
//!
//! It also remembers the lines of the last few replies, so that one about to be said again
//! can be caught before it is ([`Mind::heard_lately`]): a model tuned on a thousand lines
//! picks the same good one more often than anybody wants to hear it.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crate::situation::{Doing, Readings, Seen, Situation};

/// How long a fall counts as lately.
pub const FALLS_WINDOW: Duration = Duration::from_secs(600);
/// How many replies back `said` in the prompt reaches. The prompt clips each.
pub const SAID_KEPT: usize = 2;
/// How many lines back a line counts as heard lately.
pub const LINES_KEPT: usize = 40;
/// How long a mood lasts where nothing decides it, seconds.
pub const MOOD_S: u64 = 120;
/// The least time between two tellings of the same standing condition.
pub const NOTE_EVERY: Duration = Duration::from_secs(240);
/// The notes that are standing conditions, as [`Readings::notes`] names them. The others (a
/// new place, falls) are events and are told when they happen.
pub const STANDING: [&str; 5] = ["battery", "motors", "head", "time", "alone"];

/// What was asked for: `say.remark`'s parameters, with what `autod` adds for `thinkd`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Asked {
    pub occasion: String,
    /// What it is about (`with.thing`).
    pub thing: Option<String>,
    /// What the camera has in view, nearest first.
    pub sees: Vec<Seen>,
    /// The map has not seen this place before.
    pub new_place: bool,
}

impl Asked {
    /// Read `say.remark`'s parameters. `None` when there is no occasion in them.
    pub fn from_params(params: &serde_json::Value) -> Option<Self> {
        let occasion = params.get("occasion")?.as_str()?.to_owned();
        let thing = params
            .pointer("/with/thing")
            .and_then(|t| t.as_str())
            .map(str::to_owned);
        let number = |v: &serde_json::Value, key: &str| {
            v.get(key)
                .and_then(serde_json::Value::as_f64)
                .filter(|n| n.is_finite())
                .map(|n| n as f32)
        };
        let sees = params
            .get("sees")
            .and_then(|s| s.as_array())
            .map(|list| {
                list.iter()
                    .filter_map(|seen| {
                        Some(Seen {
                            label: seen.get("label")?.as_str()?.to_owned(),
                            distance_m: number(seen, "distance_m"),
                            bearing_rad: number(seen, "bearing_rad"),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            occasion,
            thing,
            sees,
            new_place: params.get("new_place").and_then(serde_json::Value::as_bool) == Some(true),
        })
    }
}

/// A line as it is compared: its letters and digits, lower case.
fn bare(line: &str) -> String {
    line.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

pub struct Mind {
    started: Instant,
    /// When a person was last seen or spoken of.
    person_at: Option<Instant>,
    falls: VecDeque<Instant>,
    /// The last replies, whole, oldest first.
    said: VecDeque<String>,
    /// The lines of the last replies, as [`bare`] has them.
    lines: VecDeque<String>,
    /// When each standing condition was last passed to the model, and in which word.
    told: HashMap<&'static str, (Instant, &'static str)>,
}

impl Mind {
    pub fn new(now: Instant) -> Self {
        Self {
            started: now,
            person_at: None,
            falls: VecDeque::new(),
            said: VecDeque::new(),
            lines: VecDeque::new(),
            told: HashMap::new(),
        }
    }

    /// Which standing condition of `readings` is to be told now, if any: one not told
    /// before or told in another word, or else the one told longest ago, if that is long
    /// enough.
    fn due(&self, readings: &Readings, now: Instant) -> Option<(&'static str, &'static str)> {
        readings
            .notes()
            .into_iter()
            .filter(|(key, _)| STANDING.contains(key))
            .filter(|(key, word)| match self.told.get(key) {
                None => true,
                Some((at, told)) => told != word || now.duration_since(*at) >= NOTE_EVERY,
            })
            .min_by_key(|(key, _)| self.told.get(key).map(|(at, _)| *at))
    }

    /// The situation to ask the model about, or `None` for an occasion the model was not
    /// tuned on. `readings` is what is known of the body (battery, motors, head); the rest of
    /// it is filled in here. `unix_s` and `hour` are the clock's.
    pub fn situation(
        &mut self,
        asked: &Asked,
        mut readings: Readings,
        hour: Option<u8>,
        unix_s: u64,
        now: Instant,
    ) -> Option<Situation> {
        let doing = Doing::from_occasion(&asked.occasion)?;
        let person = asked.thing.as_deref() == Some("person")
            || asked.sees.iter().any(|seen| seen.label == "person");
        if person {
            self.person_at = Some(now);
        }
        if doing == Doing::GotUp {
            self.falls.push_back(now);
        }
        while self
            .falls
            .front()
            .is_some_and(|at| now.duration_since(*at) > FALLS_WINDOW)
        {
            self.falls.pop_front();
        }
        readings.hour = hour;
        readings.since_person_s = Some(
            now.duration_since(self.person_at.unwrap_or(self.started))
                .as_secs_f32(),
        );
        readings.new_place = asked.new_place;
        readings.recent_falls = self.falls.len() as u32;

        // A mood that lasts a couple of minutes, and is not the same one for every occasion.
        let spell = unix_s / MOOD_S;
        let seed = spell
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(17)
            .wrapping_add(doing as u64);
        // The mood is of the whole of how things are; the model is told one standing
        // condition of it at most, and not the same one again for a while.
        let mood = {
            let mut whole = Situation::new(doing);
            whole.about = asked.thing.clone();
            whole.readings = readings.clone();
            whole.seed = seed;
            whole.mood()
        };
        let due = self.due(&readings, now);
        if let Some((key, word)) = due {
            self.told.insert(key, (now, word));
        }
        for key in STANDING {
            if due.is_some_and(|(told, _)| told == key) {
                continue;
            }
            match key {
                "battery" => readings.battery_percent = None,
                "motors" => readings.motor_max_c = None,
                "head" => readings.cpu_c = None,
                "time" => readings.hour = None,
                _ => readings.since_person_s = None,
            }
        }

        let mut situation = Situation::new(doing);
        situation.mood = Some(mood);
        situation.about = asked.thing.clone();
        situation.sees = asked.sees.clone();
        // What it is about is seen, whether or not the camera's list came with it.
        if let Some(thing) = asked.thing.as_deref().filter(|_| doing.wants_a_thing())
            && !situation.sees.iter().any(|seen| seen.label == thing)
        {
            situation.sees.insert(0, Seen::named(thing));
        }
        situation.readings = readings;
        situation.said = self.said.iter().cloned().collect();
        situation.seed = seed;
        Some(situation)
    }

    /// Whether this line was in one of the last replies.
    pub fn heard_lately(&self, line: &str) -> bool {
        let line = bare(line);
        !line.is_empty() && self.lines.contains(&line)
    }

    /// A reply has been said: its pieces, the opener left out of `lines`.
    pub fn said(&mut self, reply: &str, lines: &[String]) {
        let reply = reply.trim();
        if !reply.is_empty() {
            self.said.push_back(reply.to_owned());
            while self.said.len() > SAID_KEPT {
                self.said.pop_front();
            }
        }
        for line in lines {
            let line = bare(line);
            if !line.is_empty() {
                self.lines.push_back(line);
            }
        }
        while self.lines.len() > LINES_KEPT {
            self.lines.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::situation::Mood;

    fn asked(occasion: &str, thing: Option<&str>) -> Asked {
        Asked {
            occasion: occasion.to_owned(),
            thing: thing.map(str::to_owned),
            ..Asked::default()
        }
    }

    #[test]
    fn a_request_is_read_with_or_without_what_the_camera_sees() {
        let plain = Asked::from_params(&serde_json::json!({ "occasion": "edge" })).unwrap();
        assert_eq!(plain, asked("edge", None));
        let full = Asked::from_params(&serde_json::json!({
            "occasion": "saw",
            "with": { "thing": "dog" },
            "sees": [
                { "label": "dog", "distance_m": 0.9, "bearing_rad": 0.5 },
                { "label": "chair" },
                { "distance_m": 1.0 },
            ],
            "new_place": true,
        }))
        .unwrap();
        assert_eq!(full.thing.as_deref(), Some("dog"));
        assert_eq!(full.sees.len(), 2, "a sighting with no name is left out");
        assert_eq!(full.sees[0].distance(), Some("near"));
        assert_eq!(full.sees[0].side(), Some("left"));
        assert_eq!(full.sees[1], Seen::named("chair"));
        assert!(full.new_place);
        assert!(Asked::from_params(&serde_json::json!({ "with": {} })).is_none());
    }

    #[test]
    fn a_situation_has_the_thing_the_clock_and_what_was_said() {
        let t0 = Instant::now();
        let mut mind = Mind::new(t0);
        mind.said("Oh! A cup. Somebody write this down.", &[]);
        let readings = Readings {
            battery_percent: Some(20.0),
            ..Readings::default()
        };
        let s = mind
            .situation(
                &asked("saw", Some("dog")),
                readings,
                Some(23),
                1_000_000,
                t0,
            )
            .unwrap();
        let prompt = s.prompt();
        assert!(prompt.contains("doing: just spotted a dog"), "{prompt}");
        assert!(prompt.contains("sees: dog"), "{prompt}");
        assert!(prompt.contains("battery: low"), "{prompt}");
        assert!(
            !prompt.contains("time:"),
            "one standing condition at a time: {prompt}"
        );
        assert!(prompt.contains("said: Oh! A cup."), "{prompt}");
        assert!(!prompt.contains("alone:"), "{prompt}");
        assert!(
            mind.situation(&asked("nonsense", None), Readings::default(), None, 0, t0)
                .is_none()
        );
    }

    #[test]
    fn alone_is_counted_from_the_last_person_and_falls_over_ten_minutes() {
        let t0 = Instant::now();
        let mut mind = Mind::new(t0);
        let later = t0 + Duration::from_secs(700);
        let s = mind
            .situation(
                &asked("musing", None),
                Readings::default(),
                Some(12),
                0,
                later,
            )
            .unwrap();
        assert!(s.prompt().contains("alone: a while"), "{}", s.prompt());
        // Somebody turns up.
        let s = mind
            .situation(
                &asked("saw", Some("person")),
                Readings::default(),
                Some(12),
                0,
                later,
            )
            .unwrap();
        assert!(!s.prompt().contains("alone:"), "{}", s.prompt());
        let s = mind
            .situation(
                &asked("musing", None),
                Readings::default(),
                Some(12),
                0,
                later + Duration::from_secs(60),
            )
            .unwrap();
        assert!(!s.prompt().contains("alone:"), "{}", s.prompt());

        // Three falls in a few minutes, and then a quiet quarter of an hour.
        let mut mind = Mind::new(t0);
        let mut last = None;
        for minute in 0..3 {
            last = mind.situation(
                &asked("got_up", None),
                Readings::default(),
                Some(12),
                0,
                t0 + Duration::from_secs(60 * minute),
            );
        }
        let last = last.unwrap();
        assert_eq!(last.readings.recent_falls, 3);
        assert_eq!(last.mood(), Mood::Grumpy);
        let s = mind
            .situation(
                &asked("got_up", None),
                Readings::default(),
                Some(12),
                0,
                t0 + Duration::from_secs(60 * 20),
            )
            .unwrap();
        assert_eq!(s.readings.recent_falls, 1);
        assert_eq!(s.mood(), Mood::Embarrassed);
    }

    #[test]
    fn a_standing_condition_is_told_when_it_starts_and_then_only_now_and_then() {
        let t0 = Instant::now();
        let mut mind = Mind::new(t0);
        let low = Readings {
            battery_percent: Some(20.0),
            ..Readings::default()
        };
        let prompt = |mind: &mut Mind, readings: &Readings, hour: u8, after_s: u64| {
            mind.situation(
                &asked("musing", None),
                readings.clone(),
                Some(hour),
                0,
                t0 + Duration::from_secs(after_s),
            )
            .unwrap()
            .prompt()
        };
        // Low battery, late at night: the battery first, the hour with the next remark, and
        // then neither until four minutes have gone by.
        let first = prompt(&mut mind, &low, 23, 0);
        assert!(
            first.contains("battery: low") && !first.contains("time:"),
            "{first}"
        );
        let second = prompt(&mut mind, &low, 23, 12);
        assert!(
            second.contains("time: late at night") && !second.contains("battery:"),
            "{second}"
        );
        let third = prompt(&mut mind, &low, 23, 24);
        assert!(
            !third.contains("battery:") && !third.contains("time:"),
            "{third}"
        );
        let later = prompt(&mut mind, &low, 23, 250);
        assert!(
            later.contains("battery: low") && !later.contains("time:"),
            "{later}"
        );
        // A condition that gets worse is news at once.
        let flat = Readings {
            battery_percent: Some(5.0),
            ..Readings::default()
        };
        let worse = prompt(&mut mind, &flat, 12, 260);
        assert!(worse.contains("battery: nearly flat"), "{worse}");
        // The mood is of the whole, told or not.
        let s = mind
            .situation(
                &asked("musing", None),
                flat.clone(),
                Some(12),
                0,
                t0 + Duration::from_secs(270),
            )
            .unwrap();
        assert!(!s.prompt().contains("battery:"), "{}", s.prompt());
        assert_eq!(s.mood(), Mood::Sleepy);
    }

    #[test]
    fn a_line_said_lately_is_known_however_it_is_written() {
        let mut mind = Mind::new(Instant::now());
        assert!(!mind.heard_lately("I meant to do that."));
        mind.said(
            "Whoops. I meant to do that.",
            &["I meant to do that.".to_owned()],
        );
        assert!(mind.heard_lately("i meant to do that"));
        assert!(!mind.heard_lately("Whoops."));
        assert!(!mind.heard_lately("..."));
        for n in 0..LINES_KEPT {
            mind.said("x", &[format!("line {n}")]);
        }
        assert!(!mind.heard_lately("I meant to do that."));
        // Only the last two replies go into the prompt.
        assert_eq!(mind.said.len(), SAID_KEPT);
    }
}
