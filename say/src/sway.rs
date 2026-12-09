//! How the head moves while Dukki talks: a small roll and a smaller yaw, so that it is a duck
//! saying something and not a speaker with a beak.
//!
//! Each is one slow sine, eased in over the first words and out over the last, so the head
//! starts and ends where it was. Which way it tips first and how slowly are drawn per sentence:
//! the same tilt on every sentence would read as a mechanism.

use std::f64::consts::TAU;

/// How long the sway takes to come in, and to go out, seconds.
const EASE_IN_S: f64 = 0.3;
const EASE_OUT_S: f64 = 0.4;
/// The sines' rates, hertz, lowest and highest: a tilt and back in a second or two.
const ROLL_HZ: (f64, f64) = (0.55, 0.85);
const YAW_HZ: (f64, f64) = (0.3, 0.5);

/// One sentence's sway.
#[derive(Debug, Clone, Copy)]
pub struct Sway {
    duration_s: f64,
    /// Signed: which way it goes first.
    roll: f64,
    roll_hz: f64,
    yaw: f64,
    yaw_hz: f64,
}

impl Sway {
    /// A sway for a sentence `duration_s` long, at most `roll` and `yaw` radians either way.
    /// `seed` is the sentence's draw.
    pub fn new(seed: u64, duration_s: f64, roll: f64, yaw: f64) -> Self {
        let mut dice = Dice(seed);
        let mut side = |size: f64| if dice.unit() < 0.5 { -size } else { size };
        let (roll, yaw) = (side(roll.abs()), side(yaw.abs()));
        Self {
            duration_s: duration_s.max(0.0),
            roll,
            roll_hz: dice.between(ROLL_HZ),
            yaw,
            yaw_hz: dice.between(YAW_HZ),
        }
    }

    /// Whether there is anything to send.
    pub fn moves(&self) -> bool {
        self.roll != 0.0 || self.yaw != 0.0
    }

    /// `[yaw, roll]`, radians, `t` seconds into the sentence. Nothing before it or after.
    pub fn at(&self, t: f64) -> [f64; 2] {
        if !(0.0..self.duration_s).contains(&t) {
            return [0.0; 2];
        }
        let gain = smooth(t / EASE_IN_S) * smooth((self.duration_s - t) / EASE_OUT_S);
        [
            self.yaw * gain * (TAU * self.yaw_hz * t).sin(),
            self.roll * gain * (TAU * self.roll_hz * t).sin(),
        ]
    }
}

/// 0 to 1 with no corner at either end.
fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Splitmix: a seed in, a few even draws out.
struct Dice(u64);

impl Dice {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, (low, high): (f64, f64)) -> f64 {
        low + self.unit() * (high - low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_S: f64 = 0.02;

    fn frames(sway: &Sway, duration_s: f64) -> Vec<[f64; 2]> {
        (0..=(duration_s / FRAME_S) as usize + 5)
            .map(|i| sway.at(i as f64 * FRAME_S))
            .collect()
    }

    #[test]
    fn it_starts_and_ends_at_nothing_and_stays_inside_its_size() {
        for seed in 0..200 {
            for duration in [0.3, 1.2, 2.3, 6.0] {
                let sway = Sway::new(seed, duration, 0.09, 0.04);
                let all = frames(&sway, duration);
                assert_eq!(all[0], [0.0; 2]);
                assert_eq!(*all.last().unwrap(), [0.0; 2]);
                let end = sway.at(duration - FRAME_S);
                assert!(end[0].abs() < 0.002 && end[1].abs() < 0.004, "{end:?}");
                for [yaw, roll] in &all {
                    assert!(yaw.abs() <= 0.04 && roll.abs() <= 0.09);
                }
            }
        }
    }

    #[test]
    fn it_is_a_glide_from_frame_to_frame() {
        for seed in 0..200 {
            let sway = Sway::new(seed, 2.3, 0.09, 0.04);
            for pair in frames(&sway, 2.3).windows(2) {
                // Under 1 degree of roll and half a degree of yaw between two 20 ms frames.
                assert!((pair[1][1] - pair[0][1]).abs() < 0.0175, "{pair:?}");
                assert!((pair[1][0] - pair[0][0]).abs() < 0.0087, "{pair:?}");
            }
        }
    }

    #[test]
    fn a_sentence_of_ordinary_length_tips_the_head_most_of_the_way() {
        for seed in 0..200 {
            let sway = Sway::new(seed, 1.5, 0.09, 0.04);
            let roll = frames(&sway, 1.5)
                .iter()
                .map(|f| f[1].abs())
                .fold(0.0, f64::max);
            assert!(roll > 0.07, "seed {seed}: {roll}");
        }
    }

    #[test]
    fn sentences_do_not_all_tip_the_same_way() {
        let first = |seed| Sway::new(seed, 2.0, 0.09, 0.04).at(0.3)[1] > 0.0;
        let left = (0..200).filter(|s| first(*s)).count();
        assert!((60..140).contains(&left), "{left} of 200");
    }

    #[test]
    fn no_size_is_no_sway() {
        let sway = Sway::new(7, 2.0, 0.0, 0.0);
        assert!(!sway.moves());
        assert!(frames(&sway, 2.0).iter().all(|f| *f == [0.0; 2]));
        assert!(Sway::new(7, 2.0, 0.09, 0.0).moves());
    }
}
