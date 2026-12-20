//! The network: KittenTTS 0.8, as its model directory comes from the Hub.
//!
//! Three files: `config.json` (which graph, the voices' names and their speeds), the `.onnx`
//! graph and `voices.npz`. The graph takes the token ids of one sentence, one row of a voice's
//! style table and a speed, and returns the waveform at 24 kHz with the number of 25 ms frames
//! it gave each token.
//!
//! **The style row is chosen by the length of the sentence in characters**, as the package
//! does it: each voice is 400 rows, one per length, and a row that does not fit the length
//! makes speech at the wrong pace for it.
//!
//! **Words only.** The network puts about 0.7 s of silence in front of every sentence and some
//! behind, and making silence costs what making words does: for a sentence of two words, more
//! than half the wait. With the graph cut in two ([`FRONT`] and [`DECODER`], written by
//! `scripts/speech/voice_split.py` of the Dukki repository) the first half says how many
//! frames each token got, and the second, which is nine tenths of the work, is given only the
//! frames from the first word on. It evens out its levels over the stretch it is given, so the
//! words are not sample for sample what the whole graph makes: close, and a thing to hear
//! before it is switched on (`sayd --words-only`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;

use crate::audio;
use crate::npz::{self, Table};
use crate::text::{self, Phonemizer};
use crate::{SAMPLE_RATE, cache};

/// Silence put between two sentences of one utterance, seconds.
const BETWEEN_S: f64 = 0.18;

/// The graph up to its decoder: ids, style and speed to the frames, their pitch and loudness,
/// and the number of frames each token got.
pub const FRONT: &str = "front.onnx";
/// The decoder: frames, pitch and loudness to the waveform.
pub const DECODER: &str = "decoder.onnx";
/// The tensors the graph is cut at, by the names the 0.8 nano graph has for them: the frames
/// `[1, 128, T]`, two curves at two values a frame (which is pitch and which loudness is
/// nothing to this code) and the style the decoder takes `[1, 128]`.
const FRAMES: &str = "/MatMul_1_output_0";
const CURVES: [&str; 2] = ["/If_1_output_0", "/If_output_0"];
const DECODER_STYLE: &str = "/Unsqueeze_12_output_0";
/// Frames kept before the pad's run out. The first word starts 2 to 5 frames before that
/// (107 first sentences of the duck's, 18/12/2026); what the network makes earlier is a
/// breath at a fiftieth of the words' level, which [`audio::trim`] mostly cut anyway.
const LEAD_FRAMES: usize = 6;

/// The frames with words in them, of `count`, from the frames each token was `given`: from a
/// little before the pad in front runs out to where the end mark's and the pad's behind
/// begin. All of them when the numbers do not add up.
fn words(given: &[i64], count: usize) -> (usize, usize) {
    let frames = |n: &i64| usize::try_from(*n).unwrap_or(0);
    if given.len() < 4 || given.iter().map(frames).sum::<usize>() != count {
        return (0, count);
    }
    let from = frames(&given[0]).saturating_sub(LEAD_FRAMES);
    let to = count - given[given.len() - 2..].iter().map(frames).sum::<usize>();
    if from < to { (from, to) } else { (0, count) }
}

/// A frame of the network, seconds and samples.
const FRAME_S: f64 = 0.025;
const FRAME_SAMPLES: usize = 600;
/// Frames either side of a join that both parts make, faded from one to the other: a decoder
/// given a stretch by itself is least sure of its ends.
const LAP_FRAMES: usize = 2;
/// A part is sized to be made in this share of the time the sound already handed over has
/// left to play, so that the next is ready before it is wanted with a little to spare.
const KEEP_AHEAD: f64 = 0.8;
/// No part is shorter than this many frames, and a sentence's last frames fewer than this
/// are made with the part before them.
const SHORTEST_PART: usize = 8;
/// The level of a sentence made in parts is set by its first part, at this share of the
/// peak asked for. Of 107 first sentences of the duck's, half get no louder than their first
/// part and nine in ten no more than 1.2 times as loud; the most was 1.8.
const HEADROOM: f32 = 0.85;

/// How many frames the next part of a sentence has, when the sound handed over so far has
/// `unplayed_s` left to play and the decoder has been taking `per_frame_s` a frame. The
/// frames each side that a part shares with its neighbours are made too, and counted.
fn next_part(unplayed_s: f64, per_frame_s: f64) -> usize {
    let frames = KEEP_AHEAD * unplayed_s.max(0.0) / per_frame_s.max(1e-4);
    (frames as usize)
        .saturating_sub(2 * LAP_FRAMES)
        .max(SHORTEST_PART)
}

fn inputs<'a>(
    ids: &[i64],
    style: &[f32],
    speed: f32,
) -> Result<
    Vec<(
        std::borrow::Cow<'a, str>,
        ort::session::SessionInputValue<'a>,
    )>,
> {
    let input_ids = Tensor::from_array(([1usize, ids.len()], ids.to_vec().into_boxed_slice()))
        .context("building input_ids")?;
    let style = Tensor::from_array(([1usize, style.len()], style.to_vec().into_boxed_slice()))
        .context("building style")?;
    let speed =
        Tensor::from_array(([1usize], vec![speed].into_boxed_slice())).context("building speed")?;
    Ok(ort::inputs!["input_ids" => input_ids, "style" => style, "speed" => speed])
}

/// What the front half makes of one sentence: all the decoder needs, for any stretch of it.
struct Fronted {
    /// `channels` rows of `count` frames.
    frames: Vec<f32>,
    channels: usize,
    count: usize,
    curves: [Vec<f32>; 2],
    style: (Vec<i64>, Vec<f32>),
    /// The frames with words in them ([`words`]).
    from: usize,
    to: usize,
}

impl Fronted {
    fn of(front: &mut Session, ids: &[i64], style: &[f32], speed: f32) -> Result<Self> {
        let made = front
            .run(inputs(ids, style, speed)?)
            .map_err(|e| anyhow!("inference failed in the front half: {e}"))?;
        let floats = |name: &str| {
            made[name]
                .try_extract_tensor::<f32>()
                .with_context(|| format!("{name} is not f32"))
        };
        let (shape, frames) = floats(FRAMES)?;
        let &[_, channels, count] = &shape[..] else {
            bail!("the frames are {shape:?}, not [1, channels, frames]");
        };
        let (channels, count) = (channels as usize, count as usize);
        if count == 0 || frames.len() != channels * count {
            bail!("the front half made {} values for {shape:?}", frames.len());
        }
        let (_, given) = made["duration"]
            .try_extract_tensor::<i64>()
            .context("the durations are not i64")?;
        let (from, to) = words(given, count);
        let (style_shape, style) = floats(DECODER_STYLE)?;
        Ok(Self {
            frames: frames.to_vec(),
            channels,
            count,
            curves: [floats(CURVES[0])?.1.to_vec(), floats(CURVES[1])?.1.to_vec()],
            style: (style_shape.to_vec(), style.to_vec()),
            from,
            to,
        })
    }

    /// The sound of frames `from` to `to`.
    fn decode(&self, decoder: &mut Session, from: usize, to: usize) -> Result<Vec<f32>> {
        let (from, to) = (from.min(self.count), to.min(self.count));
        if from >= to {
            return Ok(Vec::new());
        }
        let mut kept = Vec::with_capacity(self.channels * (to - from));
        for row in self.frames.chunks(self.count) {
            kept.extend_from_slice(&row[from..to]);
        }
        let kept =
            Tensor::from_array(([1usize, self.channels, to - from], kept.into_boxed_slice()))
                .context("building the frames")?;
        let curve = |values: &[f32]| -> Result<Tensor<f32>> {
            let per = values.len() / self.count;
            let values = values[from * per..to * per].to_vec();
            Tensor::from_array(([1usize, values.len()], values.into_boxed_slice()))
                .context("building a curve")
        };
        let style = Tensor::from_array((
            self.style.0.clone(),
            self.style.1.clone().into_boxed_slice(),
        ))
        .context("building the decoder's style")?;
        let outputs = decoder
            .run(ort::inputs![
                FRAMES => kept,
                CURVES[0] => curve(&self.curves[0])?,
                CURVES[1] => curve(&self.curves[1])?,
                DECODER_STYLE => style
            ])
            .map_err(|e| anyhow!("inference failed in the decoder: {e}"))?;
        let (_, wave) = outputs["waveform"]
            .try_extract_tensor::<f32>()
            .context("the waveform is not f32")?;
        Ok(wave.to_vec())
    }
}

enum Graph {
    Whole(Session),
    Halves { front: Session, decoder: Session },
}

/// One voice of the model.
#[derive(Debug, Clone)]
pub struct Voice {
    /// Its id in the voices file, `expr-voice-4-m`.
    pub id: String,
    /// One style row per length of sentence.
    styles: Table,
    /// The model's own correction to the speed asked for: the voices do not all talk at the
    /// same pace at speed 1.
    prior: f32,
}

pub struct Kitten {
    graph: Graph,
    config: Config,
    voices: Vec<u8>,
}

fn string_map(config: &serde_json::Value, key: &str) -> Vec<(String, serde_json::Value)> {
    config
        .get(key)
        .and_then(|m| m.as_object())
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default()
}

/// What `config.json` says, without opening the graph: enough to name a sentence's file in
/// the cache, which is all that playing a sentence already made needs.
#[derive(Debug, Clone)]
pub struct Config {
    pub dir: PathBuf,
    pub model: String,
    voices_file: String,
    aliases: HashMap<String, String>,
    priors: HashMap<String, f32>,
}

impl Config {
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("{}", path.display()))?,
        )
        .with_context(|| format!("{}", path.display()))?;
        let name = |key: &str| {
            config
                .get(key)
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .with_context(|| format!("{} has no {key}", path.display()))
        };
        Ok(Self {
            dir: dir.to_owned(),
            model: name("model_file")?,
            voices_file: name("voices")?,
            aliases: string_map(&config, "voice_aliases")
                .into_iter()
                .filter_map(|(k, v)| Some((k.to_lowercase(), v.as_str()?.to_owned())))
                .collect(),
            priors: string_map(&config, "speed_priors")
                .into_iter()
                .filter_map(|(k, v)| Some((k, v.as_f64()? as f32)))
                .collect(),
        })
    }

    /// A voice's id from its name (`Hugo`, any case) or the id itself.
    pub fn voice_id(&self, name: &str) -> String {
        self.aliases
            .get(&name.to_lowercase())
            .cloned()
            .unwrap_or_else(|| name.to_owned())
    }

    /// The names a voice can be asked for by.
    pub fn voice_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.aliases.keys().cloned().collect();
        names.sort();
        names
    }

    /// What names this voice's sentences in the cache.
    pub fn sound(&self, voice: &str, speed: f32) -> cache::Sound {
        cache::Sound {
            model: self.model.clone(),
            voice: self.voice_id(voice),
            speed,
        }
    }
}

impl Kitten {
    /// Load the graph. This is the expensive part, a second or so and the model's size a few
    /// times over in memory, so `sayd` does it only when there is a sentence to make.
    ///
    /// `words_only` loads the two halves in place of the whole graph (see the module's notes),
    /// where they are there to load.
    pub fn open(config: &Config, threads: usize, words_only: bool) -> Result<Self> {
        let session = |file: &str| -> Result<Session> {
            let graph = config.dir.join(file);
            Session::builder()
                .context("ort session builder")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("ort optimisation level")?
                .with_intra_threads(threads.max(1))
                .context("ort threads")?
                .commit_from_file(&graph)
                .with_context(|| format!("cannot load {}", graph.display()))
        };
        // Asked for and not there (a robot set up before the graph was cut): the whole
        // graph says the same words, later.
        let halves = [FRONT, DECODER].map(|file| config.dir.join(file).is_file());
        let graph = if words_only && halves == [true; 2] {
            Graph::Halves {
                front: session(FRONT)?,
                decoder: session(DECODER)?,
            }
        } else {
            if words_only {
                tracing::warn!(
                    dir = %config.dir.display(),
                    "no {FRONT} and {DECODER} beside the model; every sentence is made whole"
                );
            }
            Graph::Whole(session(&config.model)?)
        };
        let voices = config.dir.join(&config.voices_file);
        Ok(Self {
            graph,
            config: config.clone(),
            voices: std::fs::read(&voices).with_context(|| format!("{}", voices.display()))?,
        })
    }

    /// Whether the graph is in its two halves, which [`Kitten::say_in_parts`] needs.
    pub fn in_halves(&self) -> bool {
        matches!(self.graph, Graph::Halves { .. })
    }

    pub fn voice(&self, name: &str) -> Result<Voice> {
        let id = self.config.voice_id(name);
        let styles = npz::table(&self.voices, &id).with_context(|| {
            format!(
                "no voice {name:?}; this model has {:?}",
                self.config.voice_names()
            )
        })?;
        Ok(Voice {
            prior: self.config.priors.get(&id).copied().unwrap_or(1.0),
            id,
            styles,
        })
    }

    /// One sentence's ids to its waveform, as the network gives it: silence at both ends, or
    /// from the halves a little of it.
    fn run(&mut self, ids: &[i64], style: &[f32], speed: f32) -> Result<Vec<f32>> {
        match &mut self.graph {
            Graph::Whole(session) => {
                let outputs = session
                    .run(inputs(ids, style, speed)?)
                    .map_err(|e| anyhow!("inference failed: {e}"))?;
                let (_, wave) = outputs["waveform"]
                    .try_extract_tensor::<f32>()
                    .context("the waveform is not f32")?;
                Ok(wave.to_vec())
            }
            Graph::Halves { front, decoder } => {
                let began = Instant::now();
                let fronted = Fronted::of(front, ids, style, speed)?;
                let front_ms = began.elapsed().as_millis();
                let wave = fronted.decode(decoder, fronted.from, fronted.to)?;
                tracing::debug!(
                    frames = fronted.count,
                    from = fronted.from,
                    to = fronted.to,
                    front_ms,
                    decoder_ms = began.elapsed().as_millis() - front_ms,
                    "made in halves"
                );
                Ok(wave)
            }
        }
    }

    /// As [`Kitten::say`], a part at a time, for a sentence that is played while it is made:
    /// `heard` is given each stretch of samples as soon as it is final, with the seconds of
    /// the sentence in hand still to come after it, and the whole comes back at the end.
    ///
    /// The first part of a sentence is `first_s` of its words. Each part after is as long as
    /// can be made before the sound already handed over has played ([`next_part`]), going by
    /// how long the decoder has been taking: on the robot a part is made in 0.4 to 0.5 of
    /// the time it plays for, so the parts grow. Two parts overlap by [`LAP_FRAMES`] each
    /// side of their join and are faded across it. The level is set by the first part
    /// ([`HEADROOM`]) and what is louder later is bent over ([`audio::limit`]).
    ///
    /// Only with the two halves of the graph (`words_only`).
    #[allow(clippy::too_many_arguments)]
    pub fn say_in_parts(
        &mut self,
        text: &str,
        voice: &Voice,
        speed: f32,
        peak: f32,
        phonemizer: &mut dyn Phonemizer,
        first_s: f64,
        heard: &mut dyn FnMut(&[f32], f64),
    ) -> Result<Vec<f32>> {
        let Graph::Halves { front, decoder } = &mut self.graph else {
            bail!("a sentence is made in parts only with the two halves of the graph");
        };
        let rate = f64::from(SAMPLE_RATE);
        let lap = LAP_FRAMES * FRAME_SAMPLES;
        let mut out: Vec<f32> = Vec::new();
        // When the first of it was handed over, which is when it started to play.
        let mut playing: Option<Instant> = None;
        for sentence in text::sentences(text) {
            let line = text::phoneme_line(&sentence, phonemizer)?;
            let ids = text::tokens(&line);
            if ids.len() > text::MAX_TOKENS {
                bail!(
                    "a sentence of {} phonemes is too long to say in one breath",
                    ids.len()
                );
            }
            tracing::debug!(sentence, line, "phonemes");
            let style = voice.styles.row(sentence.chars().count());
            let began = Instant::now();
            let fronted = Fronted::of(front, &ids, style, speed * voice.prior)?;
            let front_ms = began.elapsed().as_millis();
            if !out.is_empty() {
                let gap = vec![0.0; (BETWEEN_S * rate) as usize];
                heard(&gap, (fronted.to - fronted.from) as f64 * FRAME_S);
                out.extend(gap);
            }
            let (mut loudest, mut gain) = (0.0f32, None);
            // The end of the part before, not final until the next is faded into it.
            let mut held: Vec<f32> = Vec::new();
            let mut at = fronted.from;
            let mut size = ((first_s / FRAME_S).round() as usize).max(SHORTEST_PART);
            while at < fronted.to {
                let first = at == fronted.from;
                let mut end = fronted.to.min(at + size);
                if fronted.to - end < SHORTEST_PART {
                    end = fronted.to;
                }
                let last = end == fronted.to;
                let from = if first { at } else { at - LAP_FRAMES };
                let to = if last { end } else { end + LAP_FRAMES };
                let decoding = Instant::now();
                let part = fronted.decode(decoder, from, to)?;
                let per_frame_s = decoding.elapsed().as_secs_f64() / (to - from) as f64;
                let mut ready = held;
                let fade = ready.len().min(part.len());
                for (k, (old, new)) in ready.iter_mut().zip(&part).enumerate() {
                    let share = k as f32 / fade as f32;
                    *old = *old * (1.0 - share) + new * share;
                }
                ready.extend_from_slice(&part[fade..]);
                held = if last {
                    Vec::new()
                } else {
                    ready.split_off(ready.len().saturating_sub(2 * lap))
                };
                loudest = ready.iter().fold(loudest, |m, s| m.max(s.abs()));
                if first {
                    ready.drain(..audio::head(&ready, loudest));
                }
                if last {
                    ready.truncate(audio::tail(&ready, loudest));
                }
                if gain.is_none() && loudest > 1e-3 {
                    gain = Some(HEADROOM * peak / loudest);
                }
                let gain = gain.unwrap_or(1.0);
                for s in &mut ready {
                    *s = audio::limit(*s * gain, peak);
                }
                if first {
                    audio::fade_in(&mut ready);
                }
                if last {
                    audio::fade_out(&mut ready);
                }
                heard(&ready, (fronted.to - end) as f64 * FRAME_S);
                out.extend(ready);
                let unplayed_s = out.len() as f64 / rate
                    - playing
                        .get_or_insert_with(Instant::now)
                        .elapsed()
                        .as_secs_f64();
                tracing::debug!(
                    frames = to - from,
                    front_ms,
                    since_ms = began.elapsed().as_millis(),
                    per_frame_ms = format!("{:.1}", per_frame_s * 1000.0),
                    unplayed_s = format!("{unplayed_s:.2}"),
                    "a part made"
                );
                size = next_part(unplayed_s, per_frame_s);
                at = end;
            }
        }
        if out.is_empty() {
            bail!("nothing to say in {text:?}");
        }
        Ok(out)
    }

    /// Text to samples at [`SAMPLE_RATE`]: each sentence made by itself, the silence cut off
    /// its ends, a short gap between two, the whole at `peak`.
    pub fn say(
        &mut self,
        text: &str,
        voice: &Voice,
        speed: f32,
        peak: f32,
        phonemizer: &mut dyn Phonemizer,
    ) -> Result<Vec<f32>> {
        let mut out: Vec<f32> = Vec::new();
        for sentence in text::sentences(text) {
            let line = text::phoneme_line(&sentence, phonemizer)?;
            let ids = text::tokens(&line);
            if ids.len() > text::MAX_TOKENS {
                bail!(
                    "a sentence of {} phonemes is too long to say in one breath",
                    ids.len()
                );
            }
            tracing::debug!(sentence, line, "phonemes");
            let style = voice.styles.row(sentence.chars().count());
            let wave = self.run(&ids, style, speed * voice.prior)?;
            if !out.is_empty() {
                out.extend(std::iter::repeat_n(
                    0.0,
                    (BETWEEN_S * f64::from(SAMPLE_RATE)) as usize,
                ));
            }
            out.extend_from_slice(audio::trim(&wave));
        }
        if out.is_empty() {
            bail!("nothing to say in {text:?}");
        }
        audio::level(&mut out, peak);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_words_are_between_the_pads() {
        // Pad, three phonemes, a full stop, the end mark, pad: 29 + 30 + 4 + 2 frames.
        let given = [29, 10, 12, 8, 4, 1, 1];
        assert_eq!(words(&given, 65), (29 - LEAD_FRAMES, 63));
        // A pad shorter than the lead: from the start.
        assert_eq!(words(&[3, 10, 12, 1, 1], 27), (0, 25));
    }

    #[test]
    fn numbers_that_do_not_add_up_keep_every_frame() {
        assert_eq!(words(&[29, 10, 12, 8, 4, 1, 1], 70), (0, 70));
        assert_eq!(words(&[29, 1, 1], 31), (0, 31));
        assert_eq!(words(&[], 12), (0, 12));
        assert_eq!(words(&[40, -1, 1, 1], 41), (0, 41));
    }

    #[test]
    fn a_part_is_what_can_be_made_before_the_sound_runs_out() {
        // Half a second in hand at 10 ms a frame: 40 frames in 0.8 of it, 4 of them shared.
        assert_eq!(next_part(0.5, 0.010), 36);
        // A slower decoder, a shorter part.
        assert_eq!(next_part(0.5, 0.0125), 28);
        // Nothing in hand, or behind already: the shortest there is.
        assert_eq!(next_part(0.0, 0.010), SHORTEST_PART);
        assert_eq!(next_part(-0.3, 0.010), SHORTEST_PART);
    }
}
