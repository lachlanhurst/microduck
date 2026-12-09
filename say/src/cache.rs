//! Where a sentence's wav is kept.
//!
//! A sentence is made once: the network takes a good part of a second of a whole core for
//! each second of speech, and what a robot says it mostly says again. The file's name is the
//! sentence in plain letters, for somebody looking in the directory, and a hash of everything
//! that changes how it sounds, so that a new voice or speed is a new file.

use std::path::{Path, PathBuf};

/// Everything but the words that changes the sound.
#[derive(Debug, Clone, PartialEq)]
pub struct Sound {
    /// The model file's name, as `config.json` gives it.
    pub model: String,
    /// The voice's id in the voices file, not its alias.
    pub voice: String,
    /// The speed asked for, before the voice's own prior.
    pub speed: f32,
}

/// FNV-1a, 64 bits: a hash that is the same on every machine and in every release, which
/// `std`'s is not promised to be.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The wav for `text` in this sound.
pub fn path(dir: &Path, sound: &Sound, text: &str) -> PathBuf {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut slug = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
        } else if c == ' ' && !slug.ends_with('-') {
            slug.push('-');
        }
        if slug.len() >= 40 {
            break;
        }
    }
    let key = format!(
        "{}|{}|{:.3}|{}",
        sound.model, sound.voice, sound.speed, text
    );
    dir.join(format!(
        "{}-{:016x}.wav",
        slug.trim_matches('-'),
        fnv(key.as_bytes())
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hugo() -> Sound {
        Sound {
            model: "kitten_tts_nano_v0_8.onnx".into(),
            voice: "expr-voice-4-m".into(),
            speed: 1.0,
        }
    }

    #[test]
    fn the_name_reads_as_the_sentence_and_changes_with_the_sound() {
        let dir = Path::new("/var/cache/sayd");
        let a = path(dir, &hugo(), "I'm going to see the cat!");
        let name = a.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("im-going-to-see-the-cat-"), "{name}");
        // Spacing is not the sentence.
        assert_eq!(a, path(dir, &hugo(), "  I'm going  to see the cat! "));
        // Punctuation is: it changes how it is said.
        assert_ne!(a, path(dir, &hugo(), "I'm going to see the cat?"));
        let faster = Sound {
            speed: 1.2,
            ..hugo()
        };
        assert_ne!(a, path(dir, &faster, "I'm going to see the cat!"));
        // Pinned: a release that changed the hash would make every robot say everything anew.
        assert_eq!(
            name,
            format!(
                "im-going-to-see-the-cat-{:016x}.wav",
                fnv(b"kitten_tts_nano_v0_8.onnx|expr-voice-4-m|1.000|I'm going to see the cat!")
            )
        );
        assert_eq!(fnv(b"a"), 0xaf63dc4c8601ec8c);
    }
}
