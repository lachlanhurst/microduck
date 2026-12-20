//! The robot's situation, as the few lines of text the model is given.
//!
//! A small model cannot be handed numbers: it does not know whether 61 °C is warm or 21 V is
//! low. So the numbers are turned into words here, by thresholds that can be read and tested,
//! and only what is out of the ordinary is said at all. A battery that is fine has no line.
//!
//! ```text
//! doing: just spotted a dog
//! sees: dog, near, left; chair, far, ahead
//! mood: excited
//! battery: low
//! said: Nice plant. / Hello there.
//! ```
//!
//! **The model is trained on exactly this text**: the same function writes the prompts of the
//! training set (`think-data`) and the prompts on the robot, so the two cannot drift. A change
//! to a word here is a change to the training set, and the model wants tuning again.
//!
//! The lines, in order: `doing` (why it is speaking, always), `sees` (what the camera has, if
//! anything), `mood` (always, one word, worked out by [`Situation::mood`] unless given), then
//! whichever of `battery`, `motors`, `head`, `time`, `alone`, `place` and `falls` is worth
//! mentioning, then `said`, the last thing or two it said, so that it says something else.

/// What the model is told it is, before any situation. Short: the tuning carries the rest.
///
/// Its name is left out on purpose. The model is sampled with a penalty on words already in
/// front of it, which keeps a reply from going round in circles and from saying again what
/// the `said:` line has; with "Dukki" here the penalty fell on its own name, and a model
/// whose lines said "Dukki" one time in thirty said it not once in three hundred replies.
pub const SYSTEM: &str = "You are a small duck robot. Say one thing out loud.";

/// Why the duck is speaking. These are `autod`'s occasions, by the names its phrases file uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Doing {
    Hello,
    Explore,
    Musing,
    Idle,
    Survey,
    Saw,
    SawAgain,
    SawMoved,
    Approach,
    Greet,
    Missed,
    Blocked,
    BoxedIn,
    Edge,
    Lost,
    Found,
    GotUp,
    Petted,
    Voice,
    Tired,
    Help,
}

impl Doing {
    pub const ALL: [Doing; 21] = [
        Doing::Hello,
        Doing::Explore,
        Doing::Musing,
        Doing::Idle,
        Doing::Survey,
        Doing::Saw,
        Doing::SawAgain,
        Doing::SawMoved,
        Doing::Approach,
        Doing::Greet,
        Doing::Missed,
        Doing::Blocked,
        Doing::BoxedIn,
        Doing::Edge,
        Doing::Lost,
        Doing::Found,
        Doing::GotUp,
        Doing::Petted,
        Doing::Voice,
        Doing::Tired,
        Doing::Help,
    ];

    /// The occasion's name, as `autod` and the phrases file have it.
    pub fn occasion(self) -> &'static str {
        match self {
            Doing::Hello => "hello",
            Doing::Explore => "explore",
            Doing::Musing => "musing",
            Doing::Idle => "idle",
            Doing::Survey => "survey",
            Doing::Saw => "saw",
            Doing::SawAgain => "saw_again",
            Doing::SawMoved => "saw_moved",
            Doing::Approach => "approach",
            Doing::Greet => "greet",
            Doing::Missed => "missed",
            Doing::Blocked => "blocked",
            Doing::BoxedIn => "boxed_in",
            Doing::Edge => "edge",
            Doing::Lost => "lost",
            Doing::Found => "found",
            Doing::GotUp => "got_up",
            Doing::Petted => "petted",
            Doing::Voice => "voice",
            Doing::Tired => "tired",
            Doing::Help => "help",
        }
    }

    pub fn from_occasion(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.occasion() == name)
    }

    /// Whether the occasion is about a thing, which then has to be named.
    pub fn wants_a_thing(self) -> bool {
        matches!(
            self,
            Doing::Saw
                | Doing::SawAgain
                | Doing::SawMoved
                | Doing::Approach
                | Doing::Greet
                | Doing::Missed
        )
    }

    /// The `doing:` line's words. `about` is the thing the occasion is about, where it has one.
    fn words(self, about: Option<&str>) -> String {
        let thing = about.unwrap_or("something");
        match self {
            Doing::Hello => "just woke up".to_owned(),
            Doing::Explore => "setting off on a walk".to_owned(),
            Doing::Musing => "pottering about".to_owned(),
            Doing::Idle => "standing about".to_owned(),
            Doing::Survey => "having a look around".to_owned(),
            Doing::Saw => format!("just spotted {}", a(thing)),
            Doing::SawAgain => format!("spotted the {thing} again"),
            Doing::SawMoved => format!("noticed the {thing} has moved"),
            Doing::Approach => format!("walking up to the {thing}"),
            Doing::Greet => format!("saying hello to the {thing}"),
            Doing::Missed => format!("walked over and the {thing} has gone"),
            Doing::Blocked => "blocked by something".to_owned(),
            Doing::BoxedIn => "boxed in, nowhere to go".to_owned(),
            Doing::Edge => "stopped at a drop".to_owned(),
            Doing::Lost => "lost".to_owned(),
            Doing::Found => "found its way again".to_owned(),
            Doing::GotUp => "just got up after a fall".to_owned(),
            Doing::Petted => "being petted".to_owned(),
            Doing::Voice => "heard a voice".to_owned(),
            Doing::Tired => "running out of energy".to_owned(),
            Doing::Help => "stuck and needs help".to_owned(),
        }
    }
}

/// `thing` with its article: "a dog", "an umbrella".
pub fn a(thing: &str) -> String {
    let vowel = thing
        .chars()
        .next()
        .is_some_and(|c| "aeiouAEIOU".contains(c));
    format!("{} {thing}", if vowel { "an" } else { "a" })
}

/// How the duck feels, in one word. The model takes its tone from this more surely than from
/// the readings behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mood {
    Cheerful,
    Curious,
    Excited,
    Smug,
    Bored,
    Tired,
    Sleepy,
    Grumpy,
    Nervous,
    Embarrassed,
    Lonely,
}

impl Mood {
    pub const ALL: [Mood; 11] = [
        Mood::Cheerful,
        Mood::Curious,
        Mood::Excited,
        Mood::Smug,
        Mood::Bored,
        Mood::Tired,
        Mood::Sleepy,
        Mood::Grumpy,
        Mood::Nervous,
        Mood::Embarrassed,
        Mood::Lonely,
    ];

    pub fn word(self) -> &'static str {
        match self {
            Mood::Cheerful => "cheerful",
            Mood::Curious => "curious",
            Mood::Excited => "excited",
            Mood::Smug => "smug",
            Mood::Bored => "bored",
            Mood::Tired => "tired",
            Mood::Sleepy => "sleepy",
            Mood::Grumpy => "grumpy",
            Mood::Nervous => "nervous",
            Mood::Embarrassed => "embarrassed",
            Mood::Lonely => "lonely",
        }
    }

    pub fn from_word(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.word() == word)
    }
}

/// Something the camera has.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    /// The detector's name for it: `dog`, `potted plant`.
    pub label: String,
    /// How far, metres, where known.
    pub distance_m: Option<f32>,
    /// Which way, radians, left positive, where known.
    pub bearing_rad: Option<f32>,
}

/// Nearer than this is `close`, metres.
pub const CLOSE_M: f32 = 0.5;
/// Nearer than this is `near`, and beyond it `far`.
pub const NEAR_M: f32 = 1.5;
/// Further to a side than this is `left` or `right`, radians; inside it is `ahead`.
pub const SIDE_RAD: f32 = 0.3;

impl Seen {
    pub fn named(label: &str) -> Self {
        Self {
            label: label.to_owned(),
            distance_m: None,
            bearing_rad: None,
        }
    }

    /// How far, in the prompt's word.
    pub fn distance(&self) -> Option<&'static str> {
        let m = self.distance_m?;
        Some(if m < CLOSE_M {
            "close"
        } else if m < NEAR_M {
            "near"
        } else {
            "far"
        })
    }

    /// Which way, in the prompt's word.
    pub fn side(&self) -> Option<&'static str> {
        let rad = self.bearing_rad?;
        Some(if rad > SIDE_RAD {
            "left"
        } else if rad < -SIDE_RAD {
            "right"
        } else {
            "ahead"
        })
    }

    fn words(&self) -> String {
        let mut out = self.label.clone();
        for word in [self.distance(), self.side()].into_iter().flatten() {
            out.push_str(", ");
            out.push_str(word);
        }
        out
    }
}

/// The numbers behind the lines that are only sometimes there. `None` is not known, and has
/// no line.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Readings {
    /// Battery, percent.
    pub battery_percent: Option<f32>,
    /// The hottest servo, °C.
    pub motor_max_c: Option<f32>,
    /// The processor in the head, °C.
    pub cpu_c: Option<f32>,
    /// The hour of the day, 0 to 23, local time.
    pub hour: Option<u8>,
    /// Seconds since it last saw a person.
    pub since_person_s: Option<f32>,
    /// Whether it is somewhere the map has not seen before.
    pub new_place: bool,
    /// Falls in the last ten minutes.
    pub recent_falls: u32,
}

/// Battery below this is `low`, percent.
pub const BATTERY_LOW: f32 = 25.0;
/// Below this, `nearly flat`.
pub const BATTERY_FLAT: f32 = 10.0;
/// The hottest servo from this is `warm`, °C. Switched on and standing still they settle at
/// 55 to 60, and the one in the beak, beside the processor, at 68 (16/12/2026): warm has to
/// be above what the robot is all evening, or it would never stop remarking on it.
pub const MOTORS_WARM_C: f32 = 72.0;
/// From this, `hot`. The servo's own driver trips at 90.
pub const MOTORS_HOT_C: f32 = 80.0;
/// The processor from this is `warm`, °C.
pub const HEAD_WARM_C: f32 = 75.0;
/// From this, `hot`.
pub const HEAD_HOT_C: f32 = 82.0;
/// No person for this long is `a while`, seconds.
pub const ALONE_WHILE_S: f32 = 600.0;
/// For this long, `ages`.
pub const ALONE_AGES_S: f32 = 3600.0;
/// This many falls in ten minutes is `several lately`.
pub const FALLS_SEVERAL: u32 = 2;

impl Readings {
    fn battery(&self) -> Option<&'static str> {
        let percent = self.battery_percent?;
        if percent < BATTERY_FLAT {
            Some("nearly flat")
        } else if percent < BATTERY_LOW {
            Some("low")
        } else {
            None
        }
    }

    fn motors(&self) -> Option<&'static str> {
        let c = self.motor_max_c?;
        if c >= MOTORS_HOT_C {
            Some("hot")
        } else if c >= MOTORS_WARM_C {
            Some("warm")
        } else {
            None
        }
    }

    fn head(&self) -> Option<&'static str> {
        let c = self.cpu_c?;
        if c >= HEAD_HOT_C {
            Some("hot")
        } else if c >= HEAD_WARM_C {
            Some("warm")
        } else {
            None
        }
    }

    fn time(&self) -> Option<&'static str> {
        match self.hour? {
            22..=23 | 0..=4 => Some("late at night"),
            5..=7 => Some("early morning"),
            _ => None,
        }
    }

    fn alone(&self) -> Option<&'static str> {
        let s = self.since_person_s?;
        if s >= ALONE_AGES_S {
            Some("ages")
        } else if s >= ALONE_WHILE_S {
            Some("a while")
        } else {
            None
        }
    }

    /// The lines worth saying, as the prompt has them: the line's name and its words.
    pub fn notes(&self) -> Vec<(&'static str, &'static str)> {
        [
            ("battery", self.battery()),
            ("motors", self.motors()),
            ("head", self.head()),
            ("time", self.time()),
            ("alone", self.alone()),
            ("place", self.new_place.then_some("new")),
            (
                "falls",
                (self.recent_falls >= FALLS_SEVERAL).then_some("several lately"),
            ),
        ]
        .into_iter()
        .filter_map(|(name, words)| words.map(|w| (name, w)))
        .collect()
    }

    /// Every word each of those lines can have, for whoever writes lines to go with them.
    pub const NOTES: [(&'static str, &'static [&'static str]); 7] = [
        ("battery", &["low", "nearly flat"]),
        ("motors", &["warm", "hot"]),
        ("head", &["warm", "hot"]),
        ("time", &["late at night", "early morning"]),
        ("alone", &["a while", "ages"]),
        ("place", &["new"]),
        ("falls", &["several lately"]),
    ];
}

/// The longest a remembered line may be in the `said:` line, characters: its first eight
/// words or so, which is enough to tell it from another and keeps the prompt short. Every
/// token of prompt is time before the first word of the reply.
const SAID_CHARS: usize = 48;
/// The most things on the `sees:` line.
const SEES_MOST: usize = 3;
/// The most remembered lines on the `said:` line.
const SAID_MOST: usize = 2;

/// Everything the model is told for one remark.
#[derive(Debug, Clone, PartialEq)]
pub struct Situation {
    pub doing: Doing,
    /// The thing the occasion is about (the dog just spotted), where it has one.
    pub about: Option<String>,
    /// What the camera has, the thing the occasion is about first.
    pub sees: Vec<Seen>,
    /// The mood, if the caller knows better than [`Situation::mood`].
    pub mood: Option<Mood>,
    pub readings: Readings,
    /// What it said last, the most recent last.
    pub said: Vec<String>,
    /// Breaks ties in the mood. Something that changes slowly, such as the minute, so that a
    /// mood lasts a while.
    pub seed: u64,
}

impl Situation {
    pub fn new(doing: Doing) -> Self {
        Self {
            doing,
            about: None,
            sees: Vec::new(),
            mood: None,
            readings: Readings::default(),
            said: Vec::new(),
            seed: 0,
        }
    }

    /// The mood given, or else worked out from what is going on. The first rule that fits
    /// wins: what has just happened outranks how the body is, which outranks the time of day.
    pub fn mood(&self) -> Mood {
        if let Some(mood) = self.mood {
            return mood;
        }
        let r = &self.readings;
        let pick = |moods: &[Mood]| moods[(self.seed % moods.len() as u64) as usize];
        let friend = self
            .about
            .as_deref()
            .is_some_and(|t| matches!(t, "person" | "cat" | "dog"));
        match self.doing {
            Doing::GotUp if r.recent_falls > FALLS_SEVERAL => return Mood::Grumpy,
            Doing::GotUp => return Mood::Embarrassed,
            Doing::Edge | Doing::Lost | Doing::Help => return Mood::Nervous,
            Doing::BoxedIn => return Mood::Grumpy,
            Doing::Found => return Mood::Smug,
            Doing::Tired => return Mood::Tired,
            _ => {}
        }
        if r.battery() == Some("nearly flat") {
            return Mood::Sleepy;
        }
        if r.motors() == Some("hot") || r.head() == Some("hot") {
            return Mood::Grumpy;
        }
        if r.battery() == Some("low") {
            return Mood::Tired;
        }
        match self.doing {
            Doing::Approach | Doing::Greet => return pick(&[Mood::Excited, Mood::Cheerful]),
            Doing::Petted => return pick(&[Mood::Cheerful, Mood::Smug]),
            Doing::Saw | Doing::SawAgain if friend => {
                return pick(&[Mood::Excited, Mood::Cheerful, Mood::Curious]);
            }
            Doing::Blocked => return pick(&[Mood::Grumpy, Mood::Curious, Mood::Cheerful]),
            Doing::Missed => return pick(&[Mood::Lonely, Mood::Grumpy, Mood::Curious]),
            Doing::Hello => return pick(&[Mood::Cheerful, Mood::Sleepy, Mood::Smug]),
            _ => {}
        }
        if r.time() == Some("late at night") && self.seed.is_multiple_of(2) {
            return Mood::Sleepy;
        }
        match r.alone() {
            Some("ages") => return Mood::Lonely,
            Some(_) => return pick(&[Mood::Bored, Mood::Lonely, Mood::Curious]),
            None => {}
        }
        match self.doing {
            Doing::Saw | Doing::SawAgain | Doing::SawMoved | Doing::Survey => {
                pick(&[Mood::Curious, Mood::Cheerful, Mood::Smug])
            }
            Doing::Musing | Doing::Idle => {
                pick(&[Mood::Cheerful, Mood::Bored, Mood::Smug, Mood::Curious])
            }
            _ => pick(&[Mood::Cheerful, Mood::Curious, Mood::Smug]),
        }
    }

    /// The text the model is given.
    pub fn prompt(&self) -> String {
        let mut lines = vec![format!(
            "doing: {}",
            self.doing.words(self.about.as_deref())
        )];
        if !self.sees.is_empty() {
            let things: Vec<String> = self.sees.iter().take(SEES_MOST).map(Seen::words).collect();
            lines.push(format!("sees: {}", things.join("; ")));
        }
        lines.push(format!("mood: {}", self.mood().word()));
        for (name, words) in self.readings.notes() {
            lines.push(format!("{name}: {words}"));
        }
        let said: Vec<String> = self
            .said
            .iter()
            .rev()
            .take(SAID_MOST)
            .rev()
            .map(|s| clip(s, SAID_CHARS))
            .filter(|s| !s.is_empty())
            .collect();
        if !said.is_empty() {
            lines.push(format!("said: {}", said.join(" / ")));
        }
        lines.join("\n")
    }
}

/// `text` on one line and no longer than `most` characters, cut at a word.
fn clip(text: &str, most: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= most {
        return text;
    }
    let mut out = String::new();
    for word in text.split(' ') {
        if out.chars().count() + word.chars().count() + 1 > most {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quiet_robot_has_two_lines() {
        let mut s = Situation::new(Doing::Musing);
        s.readings = Readings {
            battery_percent: Some(80.0),
            motor_max_c: Some(52.0),
            cpu_c: Some(60.0),
            hour: Some(14),
            since_person_s: Some(30.0),
            new_place: false,
            recent_falls: 0,
        };
        assert_eq!(s.prompt(), "doing: pottering about\nmood: cheerful");
    }

    #[test]
    fn the_whole_thing() {
        let mut s = Situation::new(Doing::Saw);
        s.about = Some("dog".into());
        s.sees = vec![
            Seen {
                label: "dog".into(),
                distance_m: Some(1.0),
                bearing_rad: Some(0.6),
            },
            Seen {
                label: "chair".into(),
                distance_m: Some(2.5),
                bearing_rad: Some(0.0),
            },
        ];
        s.readings = Readings {
            battery_percent: Some(20.0),
            motor_max_c: Some(74.0),
            cpu_c: Some(84.0),
            hour: Some(23),
            since_person_s: Some(4000.0),
            new_place: true,
            recent_falls: 2,
        };
        s.said = vec![
            "One.".into(),
            "Nice plant.".into(),
            "Hello  there.\n".into(),
        ];
        assert_eq!(
            s.prompt(),
            "doing: just spotted a dog\n\
             sees: dog, near, left; chair, far, ahead\n\
             mood: grumpy\n\
             battery: low\n\
             motors: warm\n\
             head: hot\n\
             time: late at night\n\
             alone: ages\n\
             place: new\n\
             falls: several lately\n\
             said: Nice plant. / Hello there."
        );
    }

    #[test]
    fn the_thresholds() {
        let battery = |p| Readings {
            battery_percent: Some(p),
            ..Readings::default()
        };
        assert_eq!(battery(25.0).battery(), None);
        assert_eq!(battery(24.9).battery(), Some("low"));
        assert_eq!(battery(9.9).battery(), Some("nearly flat"));
        let hour = |h| Readings {
            hour: Some(h),
            ..Readings::default()
        };
        assert_eq!(hour(21).time(), None);
        assert_eq!(hour(22).time(), Some("late at night"));
        assert_eq!(hour(3).time(), Some("late at night"));
        assert_eq!(hour(6).time(), Some("early morning"));
        assert_eq!(hour(8).time(), None);
        assert_eq!(Readings::default().battery(), None);
        assert_eq!(Seen::named("cup").words(), "cup");
        let at = |m, rad| Seen {
            label: "cup".into(),
            distance_m: Some(m),
            bearing_rad: Some(rad),
        };
        assert_eq!(at(0.3, -0.5).words(), "cup, close, right");
        assert_eq!(at(1.5, 0.3).words(), "cup, far, ahead");
    }

    #[test]
    fn moods_follow_what_happened() {
        let mood = |doing, f: &dyn Fn(&mut Situation)| {
            let mut s = Situation::new(doing);
            f(&mut s);
            s.mood()
        };
        assert_eq!(mood(Doing::GotUp, &|_| {}), Mood::Embarrassed);
        assert_eq!(
            mood(Doing::GotUp, &|s| s.readings.recent_falls = 3),
            Mood::Grumpy
        );
        assert_eq!(mood(Doing::Edge, &|_| {}), Mood::Nervous);
        assert_eq!(
            mood(Doing::Musing, &|s| s.readings.battery_percent = Some(5.0)),
            Mood::Sleepy
        );
        assert_eq!(
            mood(Doing::Musing, &|s| s.readings.battery_percent = Some(20.0)),
            Mood::Tired
        );
        assert_eq!(
            mood(Doing::Musing, &|s| s.readings.since_person_s = Some(7200.0)),
            Mood::Lonely
        );
        assert_eq!(
            mood(Doing::Musing, &|s| s.mood = Some(Mood::Smug)),
            Mood::Smug
        );
        // A given seed gives the same mood every time, and other seeds give others.
        let seeded = |seed| mood(Doing::Musing, &|s| s.seed = seed);
        assert_eq!(seeded(1), seeded(1));
        assert_ne!(seeded(0), seeded(1));
    }

    #[test]
    fn occasions_go_both_ways() {
        for doing in Doing::ALL {
            assert_eq!(Doing::from_occasion(doing.occasion()), Some(doing));
        }
        assert_eq!(Doing::from_occasion("dancing"), None);
        assert_eq!(a("umbrella"), "an umbrella");
        assert_eq!(a("potted plant"), "a potted plant");
    }

    #[test]
    fn a_long_line_is_clipped_at_a_word() {
        let long = "This is a rather long thing for a small duck to have said out loud in one go, frankly.";
        let clipped = clip(long, 48);
        assert!(clipped.chars().count() <= 48);
        assert!(long.starts_with(&clipped));
        assert!(!clipped.ends_with(' '));
    }
}
