//! What comes out of the network, made ready to play, and how loud it is as it plays.

use std::path::Path;

use anyhow::{Context, Result};

use crate::SAMPLE_RATE;

/// Below this share of the loudest sample, the ends of an utterance are silence. The network
/// puts about 0.45 s of it before the first sound and a varying amount after the last; the
/// package cuts a fixed 5000 samples off the end, which leaves the lead and sometimes cuts
/// into a last word that has no full stop after it.
const SILENCE: f32 = 0.02;
/// Kept before the first sound and after the last, seconds: an onset is not all above the
/// threshold, and a last consonant rings on below it.
const LEAD_S: f64 = 0.02;
const TAIL_S: f64 = 0.10;
/// Faded in and out over this long, so that a cut end does not click.
const FADE_S: f64 = 0.005;

/// One beak position per this many seconds: `robotd`'s tick.
pub const FRAME_S: f64 = 0.02;

fn samples_in(seconds: f64) -> usize {
    (seconds * f64::from(SAMPLE_RATE)).round() as usize
}

/// The utterance without the silence around it. All silence is nothing at all.
pub fn trim(samples: &[f32]) -> &[f32] {
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak <= 0.0 {
        return &[];
    }
    let loud = |s: &f32| s.abs() > SILENCE * peak;
    let (Some(first), Some(last)) = (
        samples.iter().position(loud),
        samples.iter().rposition(loud),
    ) else {
        return &[];
    };
    let from = first.saturating_sub(samples_in(LEAD_S));
    let to = (last + 1 + samples_in(TAIL_S)).min(samples.len());
    &samples[from..to]
}

/// Scale to `peak` at the loudest sample and fade the ends.
///
/// Every sentence at the same level: the network's own level wanders by a factor of 1.4
/// between sentences, and the speaker's volume is set once for all of them.
pub fn level(samples: &mut [f32], peak: f32) {
    let loudest = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if loudest > 0.0 {
        let gain = peak / loudest;
        for s in samples.iter_mut() {
            *s *= gain;
        }
    }
    let fade = samples_in(FADE_S).min(samples.len() / 2);
    let end = samples.len();
    for i in 0..fade {
        let k = i as f32 / fade as f32;
        samples[i] *= k;
        samples[end - 1 - i] *= k;
    }
}

/// Where the sound starts in the first stretch of an utterance that is played while the rest
/// of it is made, `loudest` being its loudest sample so far: the cut [`trim`] makes in front.
pub fn head(samples: &[f32], loudest: f32) -> usize {
    samples
        .iter()
        .position(|s| s.abs() > SILENCE * loudest)
        .map_or(0, |first| first.saturating_sub(samples_in(LEAD_S)))
}

/// Where the sound ends in the last stretch of such an utterance: the cut [`trim`] makes
/// behind. A stretch with no sound in it keeps the little that rings on.
pub fn tail(samples: &[f32], loudest: f32) -> usize {
    let after = samples
        .iter()
        .rposition(|s| s.abs() > SILENCE * loudest)
        .map_or(0, |last| last + 1);
    (after + samples_in(TAIL_S)).min(samples.len())
}

/// The fade [`level`] puts on an utterance's two ends, one end at a time.
pub fn fade_in(samples: &mut [f32]) {
    let fade = samples_in(FADE_S).min(samples.len());
    for (i, s) in samples.iter_mut().take(fade).enumerate() {
        *s *= i as f32 / fade as f32;
    }
}

pub fn fade_out(samples: &mut [f32]) {
    let fade = samples_in(FADE_S).min(samples.len());
    for (i, s) in samples.iter_mut().rev().take(fade).enumerate() {
        *s *= i as f32 / fade as f32;
    }
}

/// A sample kept under full scale: as it is up to `peak`, and bent over above it. An
/// utterance levelled by its first stretch can be louder later than that stretch was.
pub fn limit(sample: f32, peak: f32) -> f32 {
    let room = 1.0 - peak;
    let over = sample.abs() - peak;
    if over <= 0.0 {
        sample
    } else if room <= 0.0 {
        sample.signum() * peak
    } else {
        sample.signum() * (peak + room * (over / room).tanh())
    }
}

/// Write a mono 16-bit wav, under a temporary name first: a reader never sees half a file,
/// and a file in the cache is a whole one.
pub fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let part = path.with_extension("part");
    let mut writer =
        hound::WavWriter::create(&part, spec).with_context(|| format!("{}", part.display()))?;
    for s in samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)?;
    }
    writer.finalize()?;
    std::fs::rename(&part, path).with_context(|| format!("{}", path.display()))?;
    Ok(())
}

/// A wav's samples as floats, and its sample rate.
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("{}", path.display()))?;
    let spec = reader.spec();
    let samples = match spec.sample_format {
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 * scale))
                .collect::<Result<Vec<_>, _>>()?
        }
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
    };
    let channels = usize::from(spec.channels.max(1));
    let mono = samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    Ok((mono, spec.sample_rate))
}

/// How far the beak is open through an utterance, 0 to 1, one value per [`FRAME_S`].
///
/// A beak has no lips to shape, so it follows loudness: open on a vowel, shut in the gap
/// between words. The loudness of each frame is taken against the utterance's own loud
/// frames, so a quiet sentence moves the beak as far as a loud one.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    open: Vec<f32>,
}

/// A frame quieter than this share of the loud ones is a shut beak: the gaps between words
/// are not silent, and a beak that never shuts reads as a yawn.
const SHUT_BELOW: f32 = 0.12;
/// How much of the opening is left a frame after the sound stops. A beak that snaps shut
/// between two syllables chatters.
const RELEASE: f32 = 0.5;

impl Envelope {
    pub fn of(samples: &[f32], rate: u32) -> Self {
        let frame = ((FRAME_S * f64::from(rate)).round() as usize).max(1);
        let rms: Vec<f32> = samples
            .chunks(frame)
            .map(|c| (c.iter().map(|s| s * s).sum::<f32>() / c.len() as f32).sqrt())
            .collect();
        let mut sorted = rms.clone();
        sorted.sort_by(f32::total_cmp);
        // The loud frames: nine in ten are quieter.
        let loud = sorted
            .get(sorted.len() * 9 / 10)
            .copied()
            .unwrap_or(0.0)
            .max(1e-6);
        let mut open = Vec::with_capacity(rms.len() + 1);
        let mut held = 0.0f32;
        for r in rms {
            let level = (r / loud).min(1.0);
            let want = if level < SHUT_BELOW {
                0.0
            } else {
                level.powf(0.6)
            };
            held = want.max(held * RELEASE);
            open.push(if held < 0.03 { 0.0 } else { held });
        }
        // Shut at the end, whatever the last frame held.
        open.push(0.0);
        Self { open }
    }

    pub fn from_wav(path: &Path) -> Result<Self> {
        let (samples, rate) = read_wav(path)?;
        Ok(Self::of(&samples, rate))
    }

    /// How long the utterance plays, seconds.
    pub fn duration_s(&self) -> f64 {
        (self.open.len().saturating_sub(1)) as f64 * FRAME_S
    }

    /// The opening `t` seconds in. Shut before the start and after the end.
    pub fn at(&self, t: f64) -> f64 {
        if t < 0.0 {
            return 0.0;
        }
        let at = t / FRAME_S;
        let i = at.floor() as usize;
        let (Some(a), Some(b)) = (self.open.get(i), self.open.get(i + 1)) else {
            return 0.0;
        };
        let k = at - i as f64;
        f64::from(*a) * (1.0 - k) + f64::from(*b) * k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f64, amplitude: f32) -> Vec<f32> {
        (0..samples_in(seconds))
            .map(|i| amplitude * (i as f32 * 0.2).sin())
            .collect()
    }

    #[test]
    fn the_silence_around_an_utterance_is_cut_and_a_little_kept() {
        let mut samples = vec![0.0; samples_in(0.45)];
        samples.extend(tone(1.0, 0.8));
        samples.extend(vec![0.0; samples_in(0.5)]);
        let cut = trim(&samples);
        let seconds = cut.len() as f64 / f64::from(SAMPLE_RATE);
        assert!(
            (seconds - (1.0 + LEAD_S + TAIL_S)).abs() < 0.01,
            "{seconds}"
        );
        assert!(trim(&vec![0.0; 100]).is_empty());
    }

    #[test]
    fn every_utterance_leaves_at_the_same_level_with_soft_ends() {
        let mut samples = tone(0.5, 0.3);
        level(&mut samples, 0.9);
        let loudest = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!((loudest - 0.9).abs() < 0.01, "{loudest}");
        assert_eq!(samples[0], 0.0);
        assert!(samples.last().unwrap().abs() < 0.01);
    }

    #[test]
    fn the_beak_opens_on_the_words_and_shuts_between_and_after() {
        // Two words with a gap, then the tail.
        let mut samples = tone(0.4, 0.8);
        samples.extend(vec![0.0; samples_in(0.3)]);
        samples.extend(tone(0.4, 0.4));
        samples.extend(vec![0.0; samples_in(0.1)]);
        let e = Envelope::of(&samples, SAMPLE_RATE);
        assert!((e.duration_s() - 1.2).abs() < 0.03, "{}", e.duration_s());
        assert!(e.at(0.2) > 0.9, "first word {}", e.at(0.2));
        assert_eq!(e.at(0.65), 0.0, "the gap");
        // The quieter word still opens the beak most of the way.
        assert!(e.at(0.9) > 0.6, "second word {}", e.at(0.9));
        assert_eq!(e.at(1.19), 0.0);
        assert_eq!(e.at(-0.1), 0.0);
        assert_eq!(e.at(5.0), 0.0);
    }

    #[test]
    fn an_utterance_made_in_stretches_is_cut_where_the_whole_would_be() {
        let mut first = vec![0.0f32; samples_in(0.3)];
        first.extend(tone(0.2, 0.5));
        // A tone starts and ends at nothing, so within a few samples of its ends.
        let near = |at: usize, seconds: f64| at.abs_diff(samples_in(seconds)) < 8;
        assert!(near(head(&first, 0.5), 0.3 - LEAD_S));
        let mut last = tone(0.2, 0.5);
        last.extend(vec![0.0f32; samples_in(0.4)]);
        assert!(near(tail(&last, 0.5), 0.2 + TAIL_S));
        // Nothing but silence: all of a first stretch, a ring's worth of a last one.
        let quiet = vec![0.0f32; samples_in(0.5)];
        assert_eq!(head(&quiet, 0.5), 0);
        assert_eq!(tail(&quiet, 0.5), samples_in(TAIL_S));
    }

    #[test]
    fn the_limit_leaves_what_is_under_the_peak_and_keeps_the_rest_under_full_scale() {
        assert_eq!(limit(0.5, 0.9), 0.5);
        assert_eq!(limit(-0.9, 0.9), -0.9);
        for x in [0.95f32, 1.2, 3.0] {
            let y = limit(x, 0.9);
            assert!(y > 0.9 && y <= 1.0, "{x} -> {y}");
            assert_eq!(limit(-x, 0.9), -y);
        }
        assert_eq!(limit(2.0, 1.0), 1.0);
    }

    #[test]
    fn a_wav_written_is_the_wav_read() {
        let dir = std::env::temp_dir().join(format!("say-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.wav");
        let samples = tone(0.1, 0.5);
        write_wav(&path, &samples).unwrap();
        let (back, rate) = read_wav(&path).unwrap();
        assert_eq!(rate, SAMPLE_RATE);
        assert_eq!(back.len(), samples.len());
        assert!(back.iter().zip(&samples).all(|(a, b)| (a - b).abs() < 1e-3));
        assert!(!path.with_extension("part").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
