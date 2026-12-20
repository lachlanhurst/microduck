//! What Dukki says, on which occasion.
//!
//! A text file, one line a phrase, `occasion: what to say`. Several lines for one occasion are
//! so many ways of saying it, and one is picked each time. `{thing}` in a phrase stands for
//! what the occasion is about (the cat), given by whoever raises it.
//!
//! ```text
//! # the floor ends
//! edge: Whoa. That is a long way down.
//! edge: Nope. Not going down there.
//! saw: Look, a {thing}!
//! ```
//!
//! `[this|that]` in a phrase is a choice, and the line stands for every way of choosing:
//! `[Hi|Hey] [dog|puppy].` is four phrases. A choice may be empty (`[Oh. |]Hello.`). `{a thing}`
//! is the thing with its article, "a dog" or "an umbrella".
//!
//! It is a file and not a table in the code so that what a robot says can be changed with an
//! editor, on the robot, by somebody who has never built the daemon.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Phrases {
    by_occasion: BTreeMap<String, Vec<String>>,
}

impl Phrases {
    pub fn parse(text: &str) -> Result<Self> {
        let mut by_occasion: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((occasion, phrase)) = line.split_once(':') else {
                bail!(
                    "line {}: expected `occasion: what to say`, got {line:?}",
                    n + 1
                );
            };
            let (occasion, phrase) = (occasion.trim(), phrase.trim());
            if occasion.is_empty()
                || !occasion
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            {
                bail!(
                    "line {}: an occasion is lower-case letters, digits and _, got {occasion:?}",
                    n + 1
                );
            }
            if phrase.is_empty() {
                bail!("line {}: nothing to say for {occasion}", n + 1);
            }
            let ways = by_occasion.entry(occasion.to_owned()).or_default();
            for way in choices(phrase).with_context(|| format!("line {}", n + 1))? {
                // The same words twice are one way of saying it.
                if !ways.contains(&way) {
                    ways.push(way);
                }
            }
        }
        Ok(Self { by_occasion })
    }

    pub fn load(path: &Path) -> Result<Self> {
        Self::parse(&std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?)
            .with_context(|| format!("{}", path.display()))
    }

    pub fn occasions(&self) -> impl Iterator<Item = &str> {
        self.by_occasion.keys().map(String::as_str)
    }

    /// The ways of saying an occasion, as written.
    pub fn of(&self, occasion: &str) -> &[String] {
        self.by_occasion.get(occasion).map_or(&[], Vec::as_slice)
    }

    /// The ways of saying an occasion about `thing`, and the occasion they are filed under: the
    /// thing's own lines (`saw_dog` for `saw` about a dog, `saw_potted_plant` about a potted
    /// plant) where the file has any, and the occasion's general ones where it has none. A dog
    /// gets "Woof!" and a suitcase gets "Look, a suitcase!".
    pub fn about(&self, occasion: &str, thing: Option<&str>) -> (String, &[String]) {
        if let Some(thing) = thing {
            let own = format!("{occasion}_{}", slug(thing));
            let ways = self.of(&own);
            if !ways.is_empty() {
                return (own, ways);
            }
        }
        (occasion.to_owned(), self.of(occasion))
    }

    /// Every phrase that can be said as it stands, with nothing to fill in: what can be made
    /// before anybody asks for it.
    ///
    /// In turns: every occasion's first, then every occasion's second, and so on, so that a
    /// robot part of the way through making a long file has something to say on each.
    pub fn fixed(&self) -> impl Iterator<Item = &str> {
        let most = self.by_occasion.values().map(Vec::len).max().unwrap_or(0);
        (0..most)
            .flat_map(move |n| {
                self.by_occasion
                    .values()
                    .filter_map(move |ways| ways.get(n))
            })
            .map(String::as_str)
            .filter(|p| !p.contains('{'))
    }
}

/// The most phrases one line may stand for: a line of choices multiplies quickly, and every
/// phrase is a sentence the robot has to make.
const CHOICES_MAX: usize = 64;

/// Every phrase a line of `[this|that]` choices stands for, in the order written.
fn choices(phrase: &str) -> Result<Vec<String>> {
    let mut out = vec![String::new()];
    let mut rest = phrase;
    while let Some(open) = rest.find('[') {
        let close = rest[open..]
            .find(']')
            .with_context(|| format!("unclosed [ in {phrase:?}"))?;
        let inside = &rest[open + 1..open + close];
        if inside.contains('[') {
            bail!("a choice inside a choice in {phrase:?}");
        }
        let alternatives: Vec<&str> = inside.split('|').collect();
        if out.len() * alternatives.len() > CHOICES_MAX {
            bail!("{phrase:?} stands for more than {CHOICES_MAX} phrases");
        }
        let before = &rest[..open];
        out = out
            .iter()
            .flat_map(|so_far| {
                alternatives
                    .iter()
                    .map(move |a| format!("{so_far}{before}{a}"))
            })
            .collect();
        rest = &rest[open + close + 1..];
    }
    if rest.contains(']') {
        bail!("] with no [ before it in {phrase:?}");
    }
    let out: Vec<String> = out
        .into_iter()
        .map(|p| {
            format!("{p}{rest}")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    if out.iter().any(|p| !p.chars().any(char::is_alphanumeric)) {
        bail!("{phrase:?} has a way of saying nothing");
    }
    Ok(out)
}

/// Whose turn it is: every way of saying an occasion is said once before any is said again, and
/// the last of one round is not the first of the next. A duck with twenty ways of greeting a
/// dog uses all twenty.
#[derive(Debug, Default)]
pub struct Turns {
    unsaid: HashMap<String, Vec<usize>>,
    last: HashMap<String, usize>,
}

impl Turns {
    /// The ways of `occasion`, of `ways` in all, that may be said next: those that have not had
    /// their turn this round, without the one said last where there is another.
    pub fn waiting(&mut self, occasion: &str, ways: usize) -> Vec<usize> {
        let last = self.last.get(occasion).copied();
        let unsaid = self.unsaid.entry(occasion.to_owned()).or_default();
        unsaid.retain(|way| *way < ways);
        if unsaid.is_empty() {
            *unsaid = (0..ways).collect();
        }
        let others: Vec<usize> = unsaid
            .iter()
            .copied()
            .filter(|way| Some(*way) != last)
            .collect();
        if others.is_empty() {
            unsaid.clone()
        } else {
            others
        }
    }

    /// `way` of `occasion` was said.
    pub fn said(&mut self, occasion: &str, way: usize) {
        if let Some(unsaid) = self.unsaid.get_mut(occasion) {
            unsaid.retain(|w| *w != way);
        }
        self.last.insert(occasion.to_owned(), way);
    }
}

/// A thing's name as an occasion spells it: lower case, and `_` for whatever is not a letter or
/// a digit (`potted plant` is `potted_plant`).
pub fn slug(thing: &str) -> String {
    thing
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// A phrase with its `{name}`s filled in. A name nothing was given for is an error: saying
/// "look, a thing" is worse than saying nothing. `{a name}` is the value with its article, by
/// its first letter: "a dog", "an umbrella".
pub fn fill(phrase: &str, with: &BTreeMap<String, String>) -> Result<String> {
    let mut out = String::new();
    let mut rest = phrase;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let close = rest[open..]
            .find('}')
            .with_context(|| format!("unclosed {{ in {phrase:?}"))?;
        let name = &rest[open + 1..open + close];
        let (article, name) = match name.strip_prefix("a ") {
            Some(name) => (true, name),
            None => (false, name),
        };
        let value = with
            .get(name)
            .with_context(|| format!("{phrase:?} needs {name:?}"))?;
        if article {
            let vowel = value
                .trim_start()
                .chars()
                .next()
                .is_some_and(|c| "aeiouAEIOU".contains(c));
            out.push_str(if vowel { "an " } else { "a " });
        }
        out.push_str(value);
        rest = &rest[open + close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_phrases_is_read_by_occasion() {
        let p = Phrases::parse(
            "# the floor ends\nedge: Whoa. That is a long way down.\n\nedge: Nope: not going there.\nsaw: Look, a {thing}!\n",
        )
        .unwrap();
        assert_eq!(p.occasions().collect::<Vec<_>>(), ["edge", "saw"]);
        // Only the first colon divides: a phrase may have its own.
        assert_eq!(p.of("edge")[1], "Nope: not going there.");
        assert!(p.of("nap").is_empty());
        assert_eq!(p.fixed().count(), 2);
    }

    #[test]
    fn a_line_that_is_not_a_phrase_is_an_error_with_its_number() {
        let err = Phrases::parse("edge: ok\njust words\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 2"), "{err}");
        assert!(Phrases::parse("Edge Case: no\n").is_err());
        assert!(Phrases::parse("edge:\n").is_err());
    }

    #[test]
    fn a_thing_with_lines_of_its_own_gets_them_and_any_other_the_general_ones() {
        let p = Phrases::parse(
            "saw: Look, a {thing}!\nsaw_dog: Woof!\nsaw_dog: Hi dog.\nsaw_potted_plant: Nice plant.\n",
        )
        .unwrap();
        let (occasion, ways) = p.about("saw", Some("dog"));
        assert_eq!((occasion.as_str(), ways.len()), ("saw_dog", 2));
        let (occasion, ways) = p.about("saw", Some("Potted Plant"));
        assert_eq!(
            (occasion.as_str(), ways),
            ("saw_potted_plant", &["Nice plant.".to_owned()][..])
        );
        let (occasion, ways) = p.about("saw", Some("suitcase"));
        assert_eq!(
            (occasion.as_str(), ways),
            ("saw", &["Look, a {thing}!".to_owned()][..])
        );
        assert_eq!(p.about("saw", None).0, "saw");
        assert!(p.about("edge", Some("dog")).1.is_empty());
    }

    #[test]
    fn a_line_of_choices_is_every_way_of_choosing() {
        let p = Phrases::parse(
            "saw_dog: [Hi|Hey] [dog|puppy].\nsaw_dog: Hi dog.\nidle: [Oh. |]Nice day[| for a walk].\nsaw: [Look|Ooh], {a thing}!\n",
        )
        .unwrap();
        // Four ways, and the line that repeats one of them adds nothing.
        assert_eq!(
            p.of("saw_dog"),
            ["Hi dog.", "Hi puppy.", "Hey dog.", "Hey puppy."]
        );
        assert_eq!(
            p.of("idle"),
            [
                "Oh. Nice day.",
                "Oh. Nice day for a walk.",
                "Nice day.",
                "Nice day for a walk."
            ]
        );
        assert_eq!(p.of("saw"), ["Look, {a thing}!", "Ooh, {a thing}!"]);
        // Made ahead of time in turns: each occasion's first before any occasion's second.
        assert_eq!(
            p.fixed().take(3).collect::<Vec<_>>(),
            ["Oh. Nice day.", "Hi dog.", "Oh. Nice day for a walk."]
        );
        assert_eq!(p.fixed().count(), 8);

        for bad in [
            "a: [Hi|Hey dog.",
            "a: Hi] dog.",
            "a: [Hi|[Yo|Hey]] dog.",
            "a: [|!]",
        ] {
            assert!(Phrases::parse(bad).is_err(), "{bad}");
        }
        let many = format!("a: {}", "[a|b|c] ".repeat(4));
        assert!(
            Phrases::parse(&many)
                .unwrap_err()
                .to_string()
                .contains("line 1")
        );
    }

    #[test]
    fn every_way_has_its_turn_before_any_has_a_second() {
        let mut turns = Turns::default();
        let mut said = Vec::new();
        for round in 0..5 {
            for _ in 0..4 {
                // Whoever picks takes any of those waiting: here, the last.
                let way = *turns.waiting("saw_dog", 4).last().unwrap();
                turns.said("saw_dog", way);
                said.push(way);
            }
            let mut this_round = said[round * 4..].to_vec();
            this_round.sort_unstable();
            assert_eq!(this_round, [0, 1, 2, 3]);
        }
        assert!(said.windows(2).all(|pair| pair[0] != pair[1]), "{said:?}");
        // One way is said again and again; another occasion has turns of its own.
        assert_eq!(turns.waiting("help", 1), [0]);
        turns.said("help", 0);
        assert_eq!(turns.waiting("help", 1), [0]);
        assert_eq!(turns.waiting("saw_cat", 2), [0, 1]);
    }

    /// The file the robot is given: it reads, every thing Dukki's detector is switched on for
    /// has lines of its own (so none waits to be made when first seen), and the whole of it is
    /// not more than the robot can make in an evening.
    #[test]
    fn the_shipped_phrases_read_and_cover_the_things_the_camera_names() {
        let p = Phrases::parse(include_str!("../phrases.txt")).unwrap();
        for thing in [
            "person",
            "cat",
            "dog",
            "potted plant",
            "chair",
            "couch",
            "bed",
            "dining table",
            "tv",
            "laptop",
            "book",
            "bottle",
            "cup",
            "backpack",
            "handbag",
            "suitcase",
            "sports ball",
            "teddy bear",
            "vase",
            "clock",
            "bicycle",
            "bird",
            "umbrella",
        ] {
            let (occasion, ways) = p.about("saw", Some(thing));
            assert_ne!(occasion, "saw", "{thing} has no lines of its own");
            assert!(ways.len() >= 3, "{thing} has only {} lines", ways.len());
            assert!(ways.iter().all(|w| !w.contains('{')), "{thing}: {ways:?}");
        }
        for occasion in [
            "hello", "edge", "boxed_in", "blocked", "lost", "found", "voice", "petted", "explore",
            "tired", "idle", "got_up", "help", "saw", "survey", "musing",
        ] {
            assert!(!p.of(occasion).is_empty(), "nothing to say for {occasion}");
        }
        let with = BTreeMap::from([("thing".to_owned(), "umbrella".to_owned())]);
        for way in p.of("saw") {
            fill(way, &with).unwrap();
        }
        // Whom the duck walks up to (autod --greet) has words ready for every part of a visit.
        for thing in ["person", "cat", "dog"] {
            for part in ["approach", "greet", "missed"] {
                let (occasion, ways) = p.about(part, Some(thing));
                assert_ne!(occasion, part, "{thing} has no {part} lines of its own");
                assert!(ways.len() >= 2 && ways.iter().all(|w| !w.contains('{')));
            }
        }
        let with = BTreeMap::from([("thing".to_owned(), "bird".to_owned())]);
        for part in ["approach", "greet", "missed"] {
            assert!(!p.of(part).is_empty(), "nothing general to say for {part}");
            for way in p.of(part) {
                fill(way, &with).unwrap();
            }
        }
        let fixed = p.fixed().count();
        assert!((200..=450).contains(&fixed), "{fixed} phrases to make");
    }

    #[test]
    fn a_thing_takes_its_article() {
        let with = |thing: &str| BTreeMap::from([("thing".to_owned(), thing.to_owned())]);
        assert_eq!(
            fill("Look, {a thing}!", &with("dog")).unwrap(),
            "Look, a dog!"
        );
        assert_eq!(
            fill("Look, {a thing}!", &with("umbrella")).unwrap(),
            "Look, an umbrella!"
        );
        assert!(fill("Look, {a colour}!", &with("dog")).is_err());
    }

    #[test]
    fn a_phrase_is_filled_or_refused() {
        let with = BTreeMap::from([("thing".to_owned(), "cat".to_owned())]);
        assert_eq!(
            fill("I'm going to see the {thing}!", &with).unwrap(),
            "I'm going to see the cat!"
        );
        assert_eq!(fill("Hello.", &with).unwrap(), "Hello.");
        assert!(fill("A {colour} {thing}.", &with).is_err());
        assert!(fill("A {thing.", &with).is_err());
    }
}
