//! Speech for Dukki: a sentence in, a wav out, and how far the beak is open while it plays.
//!
//! The pieces, in the order a sentence goes through them:
//!
//! - [`text`]: the sentence cut at its punctuation, each run of words turned into phonemes by
//!   `espeak-ng`, and the phonemes into the network's token ids.
//! - [`kitten`]: the network (KittenTTS 0.8, an ONNX graph) and its voices.
//! - [`audio`]: the silence cut off both ends, the level set, the wav written, and the
//!   loudness of a wav fifty times a second, which is what the beak follows.
//! - [`cache`]: where a sentence's wav is kept, so that a sentence is only ever made once.
//! - [`phrases`]: what Dukki says on which occasion.
//! - [`sway`]: how the head moves while it talks.
//!
//! `main.rs` is `sayd`, the daemon that owns the speaker's words and the beak while it talks,
//! and a client for it.
//!
//! **Everything in [`text`] and [`kitten`] has to agree with how the network was trained**, and
//! nothing checks that but the ear: a wrong symbol table or a wrong style row still makes sound.
//! The numbers follow KittenTTS's own `onnx_model.py` (Apache-2.0).

pub mod audio;
pub mod cache;
pub mod kitten;
pub mod npz;
pub mod phrases;
pub mod sway;
pub mod text;

/// The network's sample rate, hertz.
pub const SAMPLE_RATE: u32 = 24_000;
