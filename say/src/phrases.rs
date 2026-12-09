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
//! It is a file and not a table in the code so that what a robot says can be changed with an
//! editor, on the robot, by somebody who has never built the daemon.

use std::collections::BTreeMap;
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
            by_occasion
                .entry(occasion.to_owned())
                .or_default()
                .push(phrase.to_owned());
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

    /// Every phrase that can be said as it stands, with nothing to fill in: what can be made
    /// before anybody asks for it.
    pub fn fixed(&self) -> impl Iterator<Item = &str> {
        self.by_occasion
            .values()
            .flatten()
            .map(String::as_str)
            .filter(|p| !p.contains('{'))
    }
}

/// A phrase with its `{name}`s filled in. A name nothing was given for is an error: saying
/// "look, a thing" is worse than saying nothing.
pub fn fill(phrase: &str, with: &BTreeMap<String, String>) -> Result<String> {
    let mut out = String::new();
    let mut rest = phrase;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let close = rest[open..]
            .find('}')
            .with_context(|| format!("unclosed {{ in {phrase:?}"))?;
        let name = &rest[open + 1..open + close];
        out.push_str(
            with.get(name)
                .with_context(|| format!("{phrase:?} needs {name:?}"))?,
        );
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
