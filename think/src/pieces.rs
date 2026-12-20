//! A reply cut into pieces to speak, while it is still arriving.
//!
//! The voice makes a whole run of words at a time and takes about as long to make it as to say
//! it. Waiting for the whole reply before starting costs the time the model takes to write it;
//! cutting at the first full stop, or the first comma, lets the voice start on the opening words
//! while the model writes the rest.
//!
//! A cut is made only at a mark that is followed by a space or a line end, which is how a mark
//! that ends something is told from one inside a number ("3.5") and how the run of marks in
//! "Oh..." stays in one piece. What is left when the reply ends comes out of
//! [`Splitter::finish`].
//!
//! # Openers
//!
//! The quickest piece is one that is already made. A model tuned on the lines of
//! `think/lines` starts most replies with one of a fixed list of openers ("Oh!", "Well, well,
//! well.", "Right then."), each a whole utterance, and the robot keeps every one of them as
//! sound. Given the list ([`Splitter::openers`]), the splitter cuts an opener off the front of
//! a reply as soon as it is sure of it, two or three tokens in, whatever the kind of cut
//! asked for; whoever speaks the pieces looks the first one up among the sounds it has, and
//! can be playing it while the voice makes the rest.

/// Where a reply may be cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Nowhere: the whole reply is one piece, made when the model has finished.
    Whole,
    /// After a sentence.
    Sentence,
    /// After a sentence, or at a comma or the like once the piece is long enough.
    Clause,
}

const SENTENCE_MARKS: [char; 4] = ['.', '!', '?', '…'];
const CLAUSE_MARKS: [char; 4] = [',', ';', ':', '—'];

/// The fewest words a piece cut at a comma may have. Shorter than this the voice makes a
/// one-word sound with a sentence's fall on it.
pub const MIN_CLAUSE_WORDS: usize = 3;

pub struct Splitter {
    split: Split,
    min_clause_words: usize,
    pending: String,
    openers: Vec<String>,
    /// Whether the front of the reply has been looked at for an opener, and settled.
    opened: bool,
}

/// What the front of a reply is, as far as it has arrived.
enum Front {
    /// An opener, ending at this byte.
    Opener(usize),
    /// Could still turn out to be an opener, or a longer one.
    Unsure,
    /// Not an opener.
    Plain,
}

impl Splitter {
    pub fn new(split: Split) -> Self {
        Self {
            split,
            min_clause_words: MIN_CLAUSE_WORDS,
            pending: String::new(),
            openers: Vec::new(),
            opened: true,
        }
    }

    pub fn min_clause_words(mut self, words: usize) -> Self {
        self.min_clause_words = words;
        self
    }

    /// The openers the speaker has ready as sound. A reply that starts with one has it cut
    /// off as a piece of its own, as written here.
    pub fn openers<S: AsRef<str>>(mut self, openers: impl IntoIterator<Item = S>) -> Self {
        self.openers = openers
            .into_iter()
            .map(|o| o.as_ref().trim().to_owned())
            .filter(|o| !o.is_empty())
            .collect();
        self.opened = self.openers.is_empty();
        self
    }

    /// More of the reply. Returns the pieces it completes, in order, ready to speak.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.pending.push_str(text);
        let mut out = Vec::new();
        if !self.opened {
            match self.front() {
                Front::Unsure => return out,
                Front::Plain => self.opened = true,
                Front::Opener(end) => {
                    let rest = self.pending.split_off(end);
                    let opener = std::mem::replace(&mut self.pending, rest);
                    out.push(opener.trim().to_owned());
                    self.opened = true;
                }
            }
        }
        if self.split == Split::Whole {
            return out;
        }
        while let Some(end) = self.cut() {
            let rest = self.pending.split_off(end);
            let piece = speakable(&std::mem::replace(&mut self.pending, rest));
            if !piece.is_empty() {
                out.push(piece);
            }
        }
        out
    }

    /// The reply has ended: what is left, if it has anything to say.
    pub fn finish(&mut self) -> Option<String> {
        let piece = speakable(&std::mem::take(&mut self.pending));
        (!piece.is_empty()).then_some(piece)
    }

    /// Whether the reply starts with an opener. It does once the opener is there in full with
    /// a gap after it, and no longer opener could still be on its way: "Oh." has to wait to
    /// see that it is not "Oh. My. Word.".
    fn front(&self) -> Front {
        let skipped = self.pending.len() - self.pending.trim_start().len();
        let text = &self.pending[skipped..];
        let mut found: Option<&str> = None;
        let mut unsure = false;
        for opener in &self.openers {
            match text.strip_prefix(opener.as_str()) {
                Some(after) if after.starts_with(char::is_whitespace) => {
                    if found.is_none_or(|f| opener.len() > f.len()) {
                        found = Some(opener);
                    }
                }
                // All of it has arrived, but not what follows.
                Some("") => unsure = true,
                Some(_) => {}
                None => unsure |= opener.starts_with(text),
            }
        }
        // A longer opener can only still be coming if what has arrived is the start of it,
        // which an opener followed by a gap and more is not unless the longer one has that
        // gap in it too.
        let longer = found.is_some_and(|f| {
            self.openers
                .iter()
                .any(|o| o.len() > f.len() && o.starts_with(text))
        });
        match found {
            Some(_) if longer => Front::Unsure,
            Some(opener) => Front::Opener(skipped + opener.len()),
            None if unsure => Front::Unsure,
            None => Front::Plain,
        }
    }

    /// The byte just past the first place the pending text may be cut.
    fn cut(&self) -> Option<usize> {
        let mut chars = self.pending.char_indices().peekable();
        while let Some((at, c)) = chars.next() {
            let next = chars.peek().map(|&(_, n)| n);
            if c == '\n' {
                if self.pending[..at].chars().any(char::is_alphanumeric) {
                    return Some(at + 1);
                }
                continue;
            }
            // A mark ends something only once what follows it is known to be a gap.
            if !next.is_some_and(char::is_whitespace) {
                continue;
            }
            let upto = at + c.len_utf8();
            let said = &self.pending[..upto];
            if SENTENCE_MARKS.contains(&c) && said.chars().any(char::is_alphanumeric) {
                return Some(upto);
            }
            if self.split == Split::Clause
                && CLAUSE_MARKS.contains(&c)
                && words(said) >= self.min_clause_words
            {
                return Some(upto);
            }
        }
        None
    }
}

fn words(text: &str) -> usize {
    text.split_whitespace()
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .count()
}

/// What of `text` the voice should be given: letters, digits, the marks it knows and the
/// apostrophe and hyphen inside words. A small model decorates its replies (asterisks, quotes,
/// emoji, a stray tag), and the phonemizer would read each of those out by name.
pub fn speakable(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        let keep = c.is_alphanumeric()
            || c == ' '
            || c == '\''
            || c == '-'
            || SENTENCE_MARKS.contains(&c)
            || CLAUSE_MARKS.contains(&c);
        if keep {
            out.push(c);
        } else if c == '\u{2019}' {
            out.push('\'');
        } else if c.is_whitespace() {
            out.push(' ');
        }
    }
    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if out.chars().any(char::is_alphanumeric) {
        out
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reply fed a few characters at a time, as tokens arrive.
    fn stream(split: Split, text: &str) -> Vec<String> {
        let mut splitter = Splitter::new(split);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(3) {
            out.extend(splitter.push(&chunk.iter().collect::<String>()));
        }
        out.extend(splitter.finish());
        out
    }

    #[test]
    fn whole_waits_for_the_end() {
        let mut splitter = Splitter::new(Split::Whole);
        assert!(splitter.push("Oh, a dog! Hello dog.").is_empty());
        assert_eq!(splitter.finish().as_deref(), Some("Oh, a dog! Hello dog."));
    }

    #[test]
    fn sentences_come_out_as_they_end() {
        assert_eq!(
            stream(Split::Sentence, "Oh, a dog! Hello there, dog. Want to play"),
            ["Oh, a dog!", "Hello there, dog.", "Want to play"]
        );
    }

    #[test]
    fn a_sentence_is_not_cut_before_its_mark_is_known_to_end_it() {
        let mut splitter = Splitter::new(Split::Sentence);
        assert!(splitter.push("It is 3.").is_empty());
        assert!(splitter.push("5 metres away.").is_empty());
        assert_eq!(splitter.push(" Far."), ["It is 3.5 metres away."]);
        assert_eq!(splitter.finish().as_deref(), Some("Far."));
    }

    #[test]
    fn a_run_of_marks_stays_together() {
        assert_eq!(
            stream(Split::Sentence, "Hmm... a plant. Nice!"),
            ["Hmm...", "a plant.", "Nice!"]
        );
    }

    #[test]
    fn clauses_are_cut_once_long_enough() {
        assert_eq!(
            stream(
                Split::Clause,
                "Oh, there is a dog over there, and it looks friendly. Hi!"
            ),
            [
                "Oh, there is a dog over there,",
                "and it looks friendly.",
                "Hi!"
            ]
        );
    }

    const OPENERS: [&str; 6] = [
        "Oh!",
        "Oh.",
        "Oh. My. Word.",
        "Well, well, well.",
        "Right then.",
        "Hello?",
    ];

    fn opened(split: Split, text: &str) -> Vec<String> {
        let mut splitter = Splitter::new(split).openers(OPENERS);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(2) {
            out.extend(splitter.push(&chunk.iter().collect::<String>()));
        }
        out.extend(splitter.finish());
        out
    }

    #[test]
    fn an_opener_is_a_piece_of_its_own() {
        assert_eq!(
            opened(
                Split::Sentence,
                "Well, well, well. A dog, and a big one. Hello!"
            ),
            ["Well, well, well.", "A dog, and a big one.", "Hello!"]
        );
        // Even when the rest is to be spoken whole.
        assert_eq!(
            opened(Split::Whole, " Oh! A dog. Hello, dog."),
            ["Oh!", "A dog. Hello, dog."]
        );
        // And as soon as the gap after it is seen, not at the end of the sentence after.
        let mut splitter = Splitter::new(Split::Whole).openers(OPENERS);
        assert!(splitter.push("Right").is_empty());
        assert!(splitter.push(" then.").is_empty());
        assert_eq!(splitter.push(" Off"), ["Right then."]);
    }

    #[test]
    fn the_longest_opener_wins_and_a_shorter_one_waits_for_it() {
        assert_eq!(
            opened(Split::Sentence, "Oh. My. Word. A dog."),
            ["Oh. My. Word.", "A dog."]
        );
        assert_eq!(opened(Split::Sentence, "Oh. My dog."), ["Oh.", "My dog."]);
        let mut splitter = Splitter::new(Split::Sentence).openers(OPENERS);
        assert!(splitter.push("Oh. My").is_empty());
        assert_eq!(splitter.push(" dog"), ["Oh."]);
    }

    #[test]
    fn a_reply_with_no_opener_is_cut_as_ever() {
        assert_eq!(
            opened(Split::Sentence, "Oh, a dog! Hello there. Want to play"),
            ["Oh, a dog!", "Hello there.", "Want to play"]
        );
        assert_eq!(
            opened(Split::Sentence, "Welcome home. Hello? Anyone?"),
            ["Welcome home.", "Hello?", "Anyone?"]
        );
        // An opener that is the whole reply comes out at the end.
        assert_eq!(opened(Split::Whole, "Hello?"), ["Hello?"]);
    }

    #[test]
    fn decoration_is_not_spoken() {
        assert_eq!(
            stream(
                Split::Sentence,
                "*quack* \"Hello!\" 🦆\nIt\u{2019}s a well-kept plant."
            ),
            ["quack Hello!", "It's a well-kept plant."]
        );
        assert_eq!(stream(Split::Sentence, "🦆 ... \n\n"), Vec::<String>::new());
    }
}
