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

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;

use crate::audio;
use crate::npz::{self, Table};
use crate::text::{self, Phonemizer};
use crate::{SAMPLE_RATE, cache};

/// Silence put between two sentences of one utterance, seconds.
const BETWEEN_S: f64 = 0.18;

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
    session: Session,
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
    pub fn open(config: &Config, threads: usize) -> Result<Self> {
        let graph = config.dir.join(&config.model);
        let session = Session::builder()
            .context("ort session builder")?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .context("ort optimisation level")?
            .with_intra_threads(threads.max(1))
            .context("ort threads")?
            .commit_from_file(&graph)
            .with_context(|| format!("cannot load {}", graph.display()))?;
        let voices = config.dir.join(&config.voices_file);
        Ok(Self {
            session,
            config: config.clone(),
            voices: std::fs::read(&voices).with_context(|| format!("{}", voices.display()))?,
        })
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

    /// One sentence's ids to its waveform, as the network gives it: silence at both ends.
    fn run(&mut self, ids: &[i64], style: &[f32], speed: f32) -> Result<Vec<f32>> {
        let input_ids = Tensor::from_array(([1usize, ids.len()], ids.to_vec().into_boxed_slice()))
            .context("building input_ids")?;
        let style = Tensor::from_array(([1usize, style.len()], style.to_vec().into_boxed_slice()))
            .context("building style")?;
        let speed = Tensor::from_array(([1usize], vec![speed].into_boxed_slice()))
            .context("building speed")?;
        let outputs = self
            .session
            .run(ort::inputs!["input_ids" => input_ids, "style" => style, "speed" => speed])
            .map_err(|e| anyhow!("inference failed: {e}"))?;
        let (_, wave) = outputs["waveform"]
            .try_extract_tensor::<f32>()
            .context("the waveform is not f32")?;
        Ok(wave.to_vec())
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
