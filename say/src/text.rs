//! From a sentence to the network's token ids.
//!
//! KittenTTS 0.8 is a StyleTTS 2 descendant and reads **phonemes**, as `espeak-ng` writes them
//! in IPA with stress marks, one id per character from the fixed table below. Its Python
//! package gets them through `phonemizer`, which cuts the text at its punctuation, has
//! `espeak-ng` say each run of words by itself, and puts the punctuation back between the
//! runs. That is done here with the `espeak-ng` program itself (the board has it from Debian,
//! `setup-speech.sh`), one short run per call.
//!
//! Numbers, times and abbreviations are left to `espeak-ng`, which reads "3 o'clock" and
//! "3.5" well enough for a duck; the package's own text normaliser is not ported.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};

/// Punctuation the network was trained to hear as prosody: a pause, a rise, an end.
pub const MARKS: [char; 8] = [';', ':', ',', '.', '!', '?', '—', '…'];

const PAD: char = '$';
const PUNCTUATION: &str = ";:,.!?¡¿—…\"«»\u{201C}\u{201D} ";
const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const IPA: &str = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'\u{329}'ᵻ";

/// The id the package appends after the last phoneme (the table's `…`), before the closing pad.
const END: i64 = 10;

/// The most ids the network takes in one go. Its position table has 512 entries.
pub const MAX_TOKENS: usize = 510;

/// Character to id: its place in pad, punctuation, letters, IPA, in that order.
///
/// The apostrophe is in the IPA string twice, and the later place wins, as in the package's
/// dictionary.
fn table() -> &'static HashMap<char, i64> {
    static TABLE: OnceLock<HashMap<char, i64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::iter::once(PAD)
            .chain(PUNCTUATION.chars())
            .chain(LETTERS.chars())
            .chain(IPA.chars())
            .zip(0i64..)
            .collect()
    })
}

/// Something that turns a run of words into IPA.
pub trait Phonemizer {
    fn phonemes(&mut self, words: &str) -> Result<String>;
}

/// `espeak-ng`, run once per call.
pub struct Espeak {
    pub program: PathBuf,
    /// `en-us` is what the network was trained on.
    pub voice: String,
}

impl Default for Espeak {
    fn default() -> Self {
        Self {
            program: "espeak-ng".into(),
            voice: "en-us".to_owned(),
        }
    }
}

impl Phonemizer for Espeak {
    fn phonemes(&mut self, words: &str) -> Result<String> {
        // On stdin, so that no run of words can be read as an option. The newline matters:
        // without one espeak-ng 1.52 drops the last character ("cats" comes out as "cat").
        let mut child = Command::new(&self.program)
            .args(["-q", "--ipa", "-v", &self.voice, "--stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("cannot run {}", self.program.display()))?;
        child
            .stdin
            .take()
            .context("espeak-ng has no stdin")?
            .write_all(format!("{words}\n").as_bytes())?;
        let out = child.wait_with_output()?;
        if !out.status.success() {
            bail!("espeak-ng failed on {words:?}");
        }
        let text = String::from_utf8(out.stdout).context("espeak-ng did not write UTF-8")?;
        Ok(clean_ipa(&text))
    }
}

/// `espeak-ng`'s lines as one line: a long run comes back over several, and a word it takes
/// for another language is wrapped in a `(fr)` … `(en-us)` switch that is not a sound.
fn clean_ipa(raw: &str) -> String {
    let mut out = String::new();
    let mut depth = 0u32;
    for c in raw.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth > 0 => {}
            c => out.push(c),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A run of words to phonemize, or a mark to carry over as it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Words(String),
    Mark(char),
}

/// The text as sentences, each ending in a mark.
///
/// The network is given a sentence at a time, as the package does: its voices carry one style
/// row per length of text, and a sentence is the unit those were made for. A sentence with no
/// mark at its end gets a full stop, so that it ends as a statement and not in mid-air.
pub fn sentences(text: &str) -> Vec<String> {
    let text: String = text
        .chars()
        .filter_map(|c| match c {
            '\u{2018}' | '\u{2019}' => Some('\''),
            '"' | '\u{201C}' | '\u{201D}' | '«' | '»' => None,
            c if c.is_whitespace() => Some(' '),
            c => Some(c),
        })
        .collect();
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut current = String::new();
    for (i, &c) in chars.iter().enumerate() {
        current.push(c);
        let ends = matches!(c, '.' | '!' | '?' | '…');
        let next = chars.get(i + 1);
        if ends && next.is_none_or(|n| *n == ' ') {
            out.push(std::mem::take(&mut current));
        }
    }
    out.push(current);
    out.into_iter()
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|s| s.chars().any(char::is_alphanumeric))
        .map(|mut s| {
            if !s.ends_with(MARKS) {
                s.push('.');
            }
            s
        })
        .collect()
}

/// A sentence cut at its marks. A mark between two letters or digits ("3.5", "3:30") is part
/// of the word, and `espeak-ng` reads it.
pub fn pieces(sentence: &str) -> Vec<Piece> {
    let chars: Vec<char> = sentence.chars().collect();
    let mut out = Vec::new();
    let mut words = String::new();
    let flush = |words: &mut String, out: &mut Vec<Piece>| {
        let run = words.trim();
        if run.chars().any(char::is_alphanumeric) {
            out.push(Piece::Words(run.to_owned()));
        }
        words.clear();
    };
    for (i, &c) in chars.iter().enumerate() {
        let inside = i > 0
            && chars[i - 1].is_alphanumeric()
            && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric());
        if MARKS.contains(&c) && !inside {
            flush(&mut words, &mut out);
            out.push(Piece::Mark(c));
        } else {
            words.push(c);
        }
    }
    flush(&mut words, &mut out);
    out
}

/// What Python's `\w` takes: letters (the IPA stress and length marks are modifier letters),
/// digits and the underscore.
fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The package's `basic_english_tokenize`, joined back with spaces: every run of word
/// characters and every other character by itself, a space between each.
fn spaced(line: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut run = String::new();
    for c in line.chars() {
        if is_word(c) {
            run.push(c);
            continue;
        }
        if !run.is_empty() {
            tokens.push(std::mem::take(&mut run));
        }
        if !c.is_whitespace() {
            tokens.push(c.to_string());
        }
    }
    if !run.is_empty() {
        tokens.push(run);
    }
    tokens.join(" ")
}

/// One sentence as the line of phonemes and marks the network reads.
pub fn phoneme_line(sentence: &str, phonemizer: &mut dyn Phonemizer) -> Result<String> {
    let mut line = String::new();
    for piece in pieces(sentence) {
        if !line.is_empty() {
            line.push(' ');
        }
        match piece {
            Piece::Words(words) => line.push_str(&phonemizer.phonemes(&words)?),
            Piece::Mark(mark) => line.push(mark),
        }
    }
    Ok(spaced(&line))
}

/// The ids of a phoneme line: a pad, the characters the table knows, the end id, a pad. A
/// character the table does not know is dropped, as the package drops it.
pub fn tokens(line: &str) -> Vec<i64> {
    let table = table();
    let mut ids = vec![0];
    ids.extend(line.chars().filter_map(|c| table.get(&c).copied()));
    ids.push(END);
    ids.push(0);
    ids
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Says each word back in angle brackets, so a test can see what was asked.
    pub(crate) struct Echo;

    impl Phonemizer for Echo {
        fn phonemes(&mut self, words: &str) -> Result<String> {
            Ok(words.to_lowercase())
        }
    }

    #[test]
    fn the_table_is_the_packages() {
        // Places read off the package's own dictionary (KittenTTS 0.8, `TextCleaner`).
        let t = table();
        assert_eq!(
            1 + PUNCTUATION.chars().count() + LETTERS.chars().count() + IPA.chars().count(),
            178
        );
        for (c, id) in [
            ('$', 0),
            (';', 1),
            ('.', 4),
            ('…', 10),
            (' ', 16),
            ('A', 17),
            ('a', 43),
            ('z', 68),
            ('ɑ', 69),
            ('ə', 83),
            ('ɹ', 123),
            ('ʃ', 131),
            ('ˈ', 156),
            ('ˌ', 157),
            ('ː', 158),
            ('\u{329}', 175),
            ('\'', 176),
            ('ᵻ', 177),
        ] {
            assert_eq!(t[&c], id, "{c:?}");
        }
    }

    #[test]
    fn the_ids_of_a_line_are_the_packages() {
        // "Hello, I am Dukki." through the package, 09/12/2026.
        assert_eq!(
            tokens("həlˈoʊ , aɪɐm dˈʌki ."),
            [
                0, 50, 83, 54, 156, 57, 135, 16, 3, 16, 43, 102, 70, 55, 16, 46, 156, 138, 53, 51,
                16, 4, 10, 0
            ]
        );
    }

    #[test]
    fn text_is_cut_into_sentences_that_end() {
        assert_eq!(
            sentences("Whoa.  That is a long way down"),
            ["Whoa.", "That is a long way down."]
        );
        assert_eq!(
            sentences("It’s 3.5 metres! Really?"),
            ["It's 3.5 metres!", "Really?"]
        );
        assert_eq!(sentences("I like that chair,"), ["I like that chair,"]);
        assert!(sentences(" ... ").is_empty());
    }

    #[test]
    fn a_sentence_is_cut_at_its_marks_but_not_inside_a_word() {
        assert_eq!(
            pieces("Hi there, it's 3.5 or 3:30."),
            [
                Piece::Words("Hi there".into()),
                Piece::Mark(','),
                Piece::Words("it's 3.5 or 3:30".into()),
                Piece::Mark('.'),
            ]
        );
    }

    #[test]
    fn the_line_has_each_run_said_apart_and_the_marks_between() {
        let line = phoneme_line("Hi there, how are you?", &mut Echo).unwrap();
        assert_eq!(line, "hi there , how are you ?");
        // A syllabic mark is not a word character to the package, and stands apart.
        assert_eq!(spaced("bˈʌtn\u{329} ɪt"), "bˈʌtn \u{329} ɪt");
    }

    #[test]
    fn a_language_switch_is_not_a_sound() {
        assert_eq!(
            clean_ipa("(fr)bɔ̃ʒˈuʁ(en-us)\n lə  tʃˈɑː\n"),
            "bɔ̃ʒˈuʁ lə tʃˈɑː"
        );
    }
}
