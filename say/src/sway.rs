//! How the head moves while Dukki talks: a small roll and a smaller yaw, so that it is a duck
//! saying something and not a speaker with a beak.
//!
//! Each is one slow sine, eased in over the first words and out over the last, so the head
//! starts and ends where it was. Which way it tips first and how slowly are drawn per sentence:
//! the same tilt on every sentence would read as a mechanism.
//!
//! And how the body moves under it ([`BodySway`]): slower again, as the bigger part of anything
//! is. The beak follows the syllables and the head sways about once in a second or two; the body
//! shifts its weight from one foot to the other and bobs down and up, a new pose with each
//! phrase and each stressed syllable for as long as the sentence lasts, and comes back to
//! standing after the last word
//! ([`settle`]), slowly and its lean first: let go at once, the robot springs up out of a
//! crouch and its feet move.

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

/// The body moves in beats, and the beats are the voice's: a new pose when a phrase starts,
/// which is the voice coming back after a pause of [`BODY_PAUSE_S`], and inside a long phrase
/// on a loud syllable ([`BODY_LOUD`] of the beak's opening) once [`BODY_STRESS_AFTER_S`] has
/// gone by. No two beats are closer than [`BODY_BEAT_MIN_S`], and with no cue at all one comes
/// after [`BODY_BEAT_MAX_S`]. A pose held for a whole sentence read as stiff, and beats on a
/// clock of their own as slow and apart from what was being said (19/12/2026).
const BODY_PAUSE_S: f64 = 0.1;
const BODY_LOUD: f64 = 0.75;
const BODY_STRESS_AFTER_S: f64 = 0.8;
const BODY_BEAT_MIN_S: f64 = 0.45;
const BODY_BEAT_MAX_S: f64 = 1.4;

/// How the body gets from one pose to the next: each of its three movements is a weight on a
/// spring pulled towards where the beat wants it, so it starts fast, arrives soft, and carries
/// its speed from one beat into the next. `hz` is how quick the spring is and `damping` how
/// soon it stops: 1 never passes its mark, less goes a little past and comes back.
///
/// It was a glide of fixed length from a standstill to a standstill, the three together, and
/// then a hold; that matched the words and still looked like a machine taking up positions
/// (19/12/2026). The roll is the quickest and goes about a tenth past, the lean forward comes
/// behind it and the height last, so the three do not start and stop as one.
#[derive(Debug, Clone, Copy)]
struct Spring {
    hz: f64,
    damping: f64,
}
const BODY_ROLL_SPRING: Spring = Spring {
    hz: 1.4,
    damping: 0.6,
};
const BODY_PITCH_SPRING: Spring = Spring {
    hz: 1.1,
    damping: 0.8,
};
const BODY_HEIGHT_SPRING: Spring = Spring {
    hz: 1.0,
    damping: 1.0,
};
/// What the springs are pulled towards does not jump at a beat either: it goes over to the new
/// pose with this time constant, seconds, so the body's speed has no corner in it, as a
/// person's has none.
const BODY_AIM_S: f64 = 0.06;
/// A beat is a stroke and then a letting go: the lean it asked for eases back to a share of
/// itself (the first number) with a time constant in seconds (the second) until the next beat.
/// Nothing is held dead still while he talks. The roll lets go of half, quickly; the lean
/// forward of less and more slowly, being slower to arrive. The height is not eased: part of
/// a crouch is no crouch on the robot.
const BODY_ROLL_REST: (f64, f64) = (0.5, 0.6);
const BODY_PITCH_REST: (f64, f64) = (0.7, 0.9);
/// Under the beats the lean wanders, slowly and a little: two slow waves on the roll and the
/// pitch, this share of the size each at the most, at these rates in Hz (the pitch's a third
/// slower) and starting where the sentence's draw puts them. Between two beats the body is
/// still going somewhere.
const BODY_WANDER: f64 = 0.1;
const BODY_WANDER_HZ: (f64, f64) = (0.43, 0.31);
/// Coming up out of a crouch starts this long into the beat, seconds: the lean moves first and
/// the height after it. Let go of a crouch and a lean back at once, the robot springs up and
/// its feet move 3 to 4 cm; with the lean first they stay where they are (release test,
/// 19/12/2026, three of each).
const BODY_RISE_AFTER_S: f64 = 0.2;
/// The body goes down or comes up no more often than this, seconds: the robot takes most of a
/// second to get down, and a crouch asked for less is no crouch.
const BODY_BOB_MIN_S: f64 = 0.9;
/// A sentence shorter than this shifts the body less, in proportion: a word is a nod, not a lean.
const BODY_FULL_S: f64 = 1.0;
/// How much of the roll a beat asks for, lowest and highest: a beat that moves the weight to
/// the other foot, and one that leans again on the same foot. A new phrase moves the weight,
/// as a person shifts when they start on something new; a loud syllable inside a phrase is an
/// accent on the foot he is on, unless [`BODY_SAME_SIDE_MOST`] beats have been there already.
/// With every beat going to the other foot he wagged like a metronome. The stroke is already
/// easing off when the spring gets there, so the most of it is seen for a moment only.
const BODY_ROLL_SHIFT: (f64, f64) = (0.75, 1.0);
const BODY_ROLL_ACCENT: (f64, f64) = (0.6, 0.9);
const BODY_SAME_SIDE_MOST: u32 = 2;
/// How much of the pitch a beat asks for, standing up and in a crouch. Never back: a lean back
/// of 5 degrees sends the head 12 degrees further down (the neck swings forward as a
/// counterweight) where a lean forward of 8 sends it 4, and out of a crouch with a lean back is
/// where the feet moved (19/12/2026).
const BODY_PITCH_UP: (f64, f64) = (0.1, 0.7);
const BODY_PITCH_DOWN: (f64, f64) = (0.4, 1.0);
/// A crouch is all or nothing: the robot answers 20 mm asked with 13 and 10 mm asked with none
/// (crouch test, 19/12/2026). Half of all sentences start with one.
const BODY_DOWN_FIRST_ODDS: f64 = 0.5;

/// How long the body takes to come back to standing after a sentence, seconds: the lean from
/// the last word on, a fifth of it left after half a second, and the height no sooner than
/// [`BODY_BACK_RISE_AFTER_S`] and not until the lean is down to [`BODY_BACK_LEAN_LEFT`] radians
/// (a sentence that ends in the middle of a stroke leans on for a moment first). These are the
/// times of the release test (19/12/2026), slower than a beat: nothing is being said.
pub const BODY_BACK_S: f64 = 1.8;
const BODY_BACK_RISE_AFTER_S: f64 = 0.5;
const BODY_BACK_LEAN_LEFT: f64 = 0.035;
const BODY_BACK_LEAN_SPRING: Spring = Spring {
    hz: 0.9,
    damping: 1.0,
};
const BODY_BACK_HEIGHT_SPRING: Spring = Spring {
    hz: 0.75,
    damping: 1.0,
};
/// The head's way back, seconds, and its way up at the start of a sentence.
const BODY_HEAD_BACK_S: f64 = 0.7;
const BODY_HEAD_IN_S: f64 = 0.35;

/// The head is raised while the body moves, and by this share of the body's lean forward on
/// top: the walk network tips the head down with the trunk, 4 degrees for 8 of lean.
const BODY_HEAD_FOLLOW: f64 = 0.5;

/// What the head's pitch is moved by, radians (negative is up), `t` seconds into a sentence
/// whose body leans `pitch` forward: `lift` eased in at the start, and the lean's share.
/// No lift is no head: the body moves and the head is left to the walk network.
pub fn head(lift: f64, t: f64, pitch: f64) -> f64 {
    if lift == 0.0 {
        return 0.0;
    }
    -(lift.abs() * smooth(t / BODY_HEAD_IN_S) + BODY_HEAD_FOLLOW * pitch.max(0.0))
}

/// The head's offset `t` seconds after a sentence ended with it at `from`: back with the lean.
pub fn settle_head(from: f64, t: f64) -> f64 {
    from * smooth(1.0 - t / BODY_HEAD_BACK_S)
}

/// What set a beat off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cue {
    /// A phrase starting, or nothing to go by for too long.
    Phrase,
    /// A loud syllable inside a phrase.
    Stress,
}

/// One sentence's movement of the body: a new pose on every beat of the voice, from one foot
/// to the other and down and up, for as long as it is asked. It has no end of its own: a
/// sentence said as it is made is longer than was known when it started. Whoever steps it
/// lets it go when the sentence does ([`BodySway::release`]) and steps it on until it is back
/// ([`BodySway::back`]).
#[derive(Debug, Clone, Copy)]
pub struct BodySway {
    dice: Dice,
    /// The most a beat asks, already scaled for a short sentence: crouch depth [m] (positive),
    /// roll and pitch [rad], and the same before the scaling: nothing is ever given past it.
    most: [f64; 3],
    size: [f64; 3],
    /// Which side the body leans to, how many beats it has, and whether the body is down.
    side: f64,
    on_side: u32,
    down: bool,
    /// How many beats there have been, and when the last one and the last bob were.
    beats: u32,
    began: f64,
    bobbed: f64,
    /// What the last beat asked for, what the springs are pulled towards, where the body is,
    /// and how fast it is going.
    to: [f64; 3],
    aim: [f64; 3],
    now: [f64; 3],
    speed: [f64; 3],
    /// How long the voice has been quiet, the last time stepped, and when it was let go.
    quiet_s: f64,
    last_t: f64,
    released: Option<f64>,
    /// Where in their turn the two slow waves start.
    wander: [f64; 2],
    /// Once let go: the soonest the height may start back, and whether it has.
    rise_at: f64,
    rising_back: bool,
}

impl BodySway {
    /// The body's movement for a sentence about `duration_s` long (it sets the size, not when
    /// the movement ends), at most `z` metres down and `roll` and `pitch` radians either way.
    /// `seed` is the sentence's draw.
    pub fn new(seed: u64, duration_s: f64, z: f64, roll: f64, pitch: f64) -> Self {
        // Not the head's draws: the same seed must not tie the body's side to the head's.
        let mut dice = Dice(seed ^ 0x5bd1_e995_9e37_79b9);
        let length = smooth(duration_s.max(0.0) / BODY_FULL_S);
        // The first beat changes both: the body goes to this side, and may go down.
        let side = if dice.unit() < 0.5 { 1.0 } else { -1.0 };
        let down_first = dice.unit() < BODY_DOWN_FIRST_ODDS;
        let size = [z.abs(), roll.abs(), pitch.abs()];
        let wander = [dice.unit() * TAU, dice.unit() * TAU];
        Self {
            dice,
            wander,
            most: size.map(|s| s * length),
            size,
            side,
            on_side: 0,
            down: !down_first,
            beats: 0,
            began: 0.0,
            bobbed: f64::NEG_INFINITY,
            to: [0.0; 3],
            aim: [0.0; 3],
            now: [0.0; 3],
            speed: [0.0; 3],
            quiet_s: BODY_PAUSE_S,
            last_t: 0.0,
            released: None,
            rise_at: 0.0,
            rising_back: false,
        }
    }

    /// Whether there is anything to send.
    pub fn moves(&self) -> bool {
        self.most != [0.0; 3]
    }

    /// How many beats there have been.
    pub fn beats(&self) -> u32 {
        self.beats
    }

    /// The sentence is over, `t` seconds in: no more beats, and the body goes back to
    /// standing, the lean first and the height after it.
    pub fn release(&mut self, t: f64) {
        if self.released.is_some() {
            return;
        }
        self.released = Some(t);
        // A body already on its way up goes on up. One that is down waits for the lean, and
        // one still on its way down goes no further.
        self.rising_back = self.to[0] == 0.0 && t - self.bobbed >= BODY_RISE_AFTER_S;
        self.rise_at = t + BODY_BACK_RISE_AFTER_S;
        if !self.rising_back {
            self.aim[0] = self.now[0];
        }
    }

    /// Whether the body is back, `t` seconds in: from then on [`BodySway::step`] gives nothing.
    pub fn back(&self, t: f64) -> bool {
        self.released.is_some_and(|at| t - at >= BODY_BACK_S)
    }

    /// Whether the voice calls for a beat `t` seconds in, and what kind.
    fn due(&self, t: f64, voice: f64) -> Option<Cue> {
        let since = t - self.began;
        if self.beats == 0 {
            return (voice > 0.0 || t >= BODY_BEAT_MIN_S).then_some(Cue::Phrase);
        }
        if since >= BODY_BEAT_MAX_S {
            return Some(Cue::Phrase);
        }
        if since < BODY_BEAT_MIN_S {
            return None;
        }
        if voice > 0.0 && self.quiet_s >= BODY_PAUSE_S {
            Some(Cue::Phrase)
        } else if voice >= BODY_LOUD && since >= BODY_STRESS_AFTER_S {
            Some(Cue::Stress)
        } else {
            None
        }
    }

    /// A beat: where the body is asked to go next.
    fn beat(&mut self, t: f64, cue: Cue) {
        self.beats += 1;
        self.began = t;
        if t - self.bobbed >= BODY_BOB_MIN_S {
            self.down = !self.down;
            self.bobbed = t;
        }
        let shift = cue == Cue::Phrase || self.on_side >= BODY_SAME_SIDE_MOST;
        if shift {
            self.side = -self.side;
            self.on_side = 0;
        }
        self.on_side += 1;
        let roll = self.dice.between(if shift {
            BODY_ROLL_SHIFT
        } else {
            BODY_ROLL_ACCENT
        });
        let pitch = self.dice.between(if self.down {
            BODY_PITCH_DOWN
        } else {
            BODY_PITCH_UP
        });
        self.to = [
            if self.down { -self.most[0] } else { 0.0 },
            self.side * self.most[1] * roll,
            self.most[2] * pitch,
        ];
    }

    /// `[z, roll, pitch]`, metres and radians, `t` seconds into the sentence, with the voice at
    /// `voice` (the beak's opening, 0 shut to 1). To be called once a frame, `t` going forward.
    pub fn step(&mut self, t: f64, voice: f64) -> [f64; 3] {
        if t < 0.0 || !self.moves() || self.back(t) {
            return [0.0; 3];
        }
        if self.released.is_none()
            && let Some(cue) = self.due(t, voice)
        {
            self.beat(t, cue);
        }
        let dt = (t - self.last_t).max(0.0);
        self.last_t = t;
        self.quiet_s = if voice > 0.0 { 0.0 } else { self.quiet_s + dt };

        if self.released.is_some()
            && t >= self.rise_at
            && self.now[1].hypot(self.now[2]) <= BODY_BACK_LEAN_LEFT
        {
            self.rising_back = true;
        }
        let (wanted, springs) = match self.released {
            None => {
                let since = t - self.began;
                let held =
                    |(rest, relax_s): (f64, f64)| rest + (1.0 - rest) * (-since / relax_s).exp();
                // Going down starts with the beat; coming up waits for the lean.
                let rising = self.to[0] > self.aim[0];
                let height = if rising && t - self.bobbed < BODY_RISE_AFTER_S {
                    self.aim[0]
                } else {
                    self.to[0]
                };
                let wave = |axis: usize, hz: f64| {
                    self.most[axis]
                        * BODY_WANDER
                        * smooth(t / BODY_HEAD_IN_S)
                        * (TAU * hz * t + self.wander[axis - 1]).sin()
                };
                (
                    [
                        height,
                        self.to[1] * held(BODY_ROLL_REST) + wave(1, BODY_WANDER_HZ.0),
                        self.to[2] * held(BODY_PITCH_REST) + wave(2, BODY_WANDER_HZ.1),
                    ],
                    [BODY_HEIGHT_SPRING, BODY_ROLL_SPRING, BODY_PITCH_SPRING],
                )
            }
            Some(_) => (
                [if self.rising_back { 0.0 } else { self.aim[0] }, 0.0, 0.0],
                [
                    BODY_BACK_HEIGHT_SPRING,
                    BODY_BACK_LEAN_SPRING,
                    BODY_BACK_LEAN_SPRING,
                ],
            ),
        };
        // Small steps, so a late frame does not throw the springs.
        let steps = (dt / 0.005).ceil().clamp(1.0, 400.0);
        let h = dt / steps;
        let over = 1.0 - (-h / BODY_AIM_S).exp();
        for _ in 0..steps as usize {
            for axis in 0..3 {
                self.aim[axis] += (wanted[axis] - self.aim[axis]) * over;
                let omega = TAU * springs[axis].hz;
                let pull = omega * omega * (self.aim[axis] - self.now[axis])
                    - 2.0 * springs[axis].damping * omega * self.speed[axis];
                self.speed[axis] += h * pull;
                self.now[axis] += h * self.speed[axis];
            }
        }
        // Never past what was asked for the sentence, whatever the springs carry, and never
        // up or back.
        let limits = [
            (-self.size[0], 0.0),
            (-self.size[1], self.size[1]),
            (0.0, self.size[2]),
        ];
        for (axis, (low, high)) in limits.into_iter().enumerate() {
            let inside = self.now[axis].clamp(low, high);
            if inside != self.now[axis] {
                self.now[axis] = inside;
                self.speed[axis] = 0.0;
            }
        }
        self.now
    }
}

/// 0 to 1 with no corner at either end.
fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Splitmix: a seed in, a few even draws out.
#[derive(Debug, Clone, Copy)]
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

    /// A voice for the tests: phrases of `phrase_s` with pauses of `pause_s` between, at full
    /// loudness or at `level`.
    fn voice(t: f64, phrase_s: f64, pause_s: f64, level: f64) -> f64 {
        if t % (phrase_s + pause_s) < phrase_s {
            level
        } else {
            0.0
        }
    }

    /// The body's frames over `seconds` of that voice.
    fn body_frames(
        sway: &mut BodySway,
        seconds: f64,
        (phrase_s, pause_s, level): (f64, f64, f64),
    ) -> Vec<[f64; 3]> {
        (0..=(seconds / FRAME_S) as usize)
            .map(|i| {
                let t = i as f64 * FRAME_S;
                sway.step(t, voice(t, phrase_s, pause_s, level))
            })
            .collect()
    }

    /// 15 mm, 8 degrees, 8 degrees: what `sayd` is run with on the robot.
    const BODY: (f64, f64, f64) = (0.015, 0.14, 0.14);
    /// Talk in phrases of 1.1 s with a quarter of a second between, and talk with no pause.
    const PHRASES: (f64, f64, f64) = (1.1, 0.24, 0.6);
    const NO_PAUSE: (f64, f64, f64) = (100.0, 0.0, 1.0);

    #[test]
    fn the_body_starts_as_it_stood_and_stays_inside_its_size() {
        for seed in 0..200 {
            for duration in [0.3, 1.2, 2.3, 6.0] {
                let mut sway = BodySway::new(seed, duration, BODY.0, BODY.1, BODY.2);
                assert_eq!(sway.step(-0.1, 1.0), [0.0; 3]);
                let all = body_frames(&mut sway, duration, PHRASES);
                assert_eq!(all[0], [0.0; 3]);
                for [z, roll, pitch] in &all {
                    assert!((-BODY.0..=0.0).contains(z), "{z}");
                    assert!(roll.abs() <= BODY.1, "{roll}");
                    assert!((0.0..=BODY.2).contains(pitch), "{pitch}");
                }
            }
        }
    }

    /// Quick, and with no corner anywhere: neither where the body is nor how fast it is going
    /// jumps from one frame to the next, at a beat or between two.
    #[test]
    fn the_body_is_quick_and_never_jumps() {
        let (mut fastest, mut hardest) = (0.0f64, 0.0f64);
        for seed in 0..200 {
            for talk in [PHRASES, NO_PAUSE, (0.3, 0.12, 1.0)] {
                let mut sway = BodySway::new(seed, 2.3, BODY.0, BODY.1, BODY.2);
                let all = body_frames(&mut sway, 6.0, talk);
                for pair in all.windows(2) {
                    // From one side to the other: 1.4 degrees and 1 mm between two frames at
                    // the very most, 70 degrees and 50 mm a second, and `robotd` eases it again.
                    assert!((pair[1][1] - pair[0][1]).abs() < 0.0245, "{pair:?}");
                    assert!((pair[1][2] - pair[0][2]).abs() < 0.0245, "{pair:?}");
                    assert!((pair[1][0] - pair[0][0]).abs() < 0.001, "{pair:?}");
                    fastest = fastest.max((pair[1][1] - pair[0][1]).abs());
                }
                for three in all.windows(3) {
                    // Nor does the speed turn sharply: by a sixth of the fastest at most in a
                    // frame, at a beat as anywhere.
                    let turn = (three[2][1] - 2.0 * three[1][1] + three[0][1]).abs();
                    assert!(turn < 0.004, "seed {seed}: {turn} {three:?}");
                    hardest = hardest.max(turn);
                }
            }
        }
        // And it is quick: a shift to the other foot peaks at 30 degrees a second or more.
        assert!(fastest > 0.010, "{fastest}");
        assert!(hardest > 0.0, "{hardest}");
    }

    /// The beats are the voice's: each phrase that starts after a pause moves the weight to
    /// the other foot, within a third of a second.
    #[test]
    fn a_new_phrase_is_a_new_pose() {
        let (phrase_s, pause_s, _) = PHRASES;
        for seed in 0..200 {
            let mut sway = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            let all = body_frames(&mut sway, 6.0, PHRASES);
            let at = |t: f64| all[(t / FRAME_S).round() as usize];
            for phrase in 1..4 {
                let starts = phrase as f64 * (phrase_s + pause_s);
                let before = at(starts - 0.04)[1];
                let after = at(starts + 0.36)[1];
                assert!(
                    before * after < 0.0,
                    "seed {seed}, phrase {phrase}: {before} {after}"
                );
                assert!(after.abs() >= 0.45 * BODY.1, "{after}");
            }
        }
    }

    /// A beat is a stroke and a letting go: the lean passes its mark, comes back, and eases
    /// off until the next beat, and is never still meanwhile.
    #[test]
    fn a_beat_is_a_stroke_and_then_a_letting_go() {
        let (phrase_s, pause_s, _) = PHRASES;
        for seed in 0..200 {
            let mut sway = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            let all = body_frames(&mut sway, 6.0, PHRASES);
            for phrase in 1..4 {
                let starts = ((phrase as f64 * (phrase_s + pause_s)) / FRAME_S).round() as usize;
                let ends = starts + ((phrase_s + pause_s) / FRAME_S) as usize - 2;
                // Towards the foot this phrase goes to.
                let to = all[starts + 20][1].signum();
                let rolls: Vec<f64> = all[starts..ends].iter().map(|f| f[1] * to).collect();
                let most = rolls.iter().copied().fold(0.0, f64::max);
                let peak = rolls.iter().position(|r| *r == most).unwrap();
                assert!(
                    (5..25).contains(&peak),
                    "seed {seed}: the stroke peaks {peak} frames in"
                );
                let last = *rolls.last().unwrap();
                assert!(last < 0.9 * most, "seed {seed}: {last} of {most}");
                assert!(last > 0.3 * most, "seed {seed}: {last} of {most}");
                for pair in rolls[peak + 2..].windows(2) {
                    assert!(pair[1] != pair[0], "seed {seed}: held still");
                }
            }
        }
    }

    /// A phrase too long to wait for moves on its loud syllables, and talk with neither a pause
    /// nor a loud syllable still moves.
    #[test]
    fn talk_without_pauses_still_moves_the_body() {
        for seed in 0..200 {
            let mut loud = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            body_frames(&mut loud, 5.0, NO_PAUSE);
            assert!((5..=7).contains(&loud.beats()), "{}", loud.beats());
            let mut even = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            body_frames(&mut even, 5.0, (100.0, 0.0, 0.5));
            assert!((3..=4).contains(&even.beats()), "{}", even.beats());
            // And a stutter of short words does not shake it: no two beats closer than the least.
            let mut fast = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            body_frames(&mut fast, 5.0, (0.15, 0.12, 1.0));
            assert!(fast.beats() <= 12, "{}", fast.beats());
        }
    }

    /// A loud syllable inside a phrase is an accent on the foot he is on; the weight changes
    /// foot with a new phrase, and after two beats on one foot whatever the voice does. Not
    /// every beat is a change of foot.
    #[test]
    fn the_weight_does_not_change_foot_on_every_beat() {
        let (mut beats, mut changes) = (0u32, 0u32);
        for seed in 0..200 {
            let mut sway = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            let (mut had, mut side, mut on_side) = (0, 0.0, 0);
            for i in 0..=(8.0 / FRAME_S) as usize {
                sway.step(i as f64 * FRAME_S, 1.0);
                if sway.beats() != had {
                    had = sway.beats();
                    let now = sway.to[1].signum();
                    if now == side {
                        on_side += 1;
                    } else {
                        changes += 1;
                        on_side = 1;
                    }
                    side = now;
                    assert!(on_side <= BODY_SAME_SIDE_MOST, "seed {seed}");
                    beats += 1;
                }
            }
        }
        assert!(
            changes * 3 > beats && changes * 3 < beats * 2,
            "{changes} of {beats}"
        );
    }

    /// The crouch is all or nothing, leans forward more while it is down, and does not flutter.
    #[test]
    fn the_body_bobs_all_the_way_or_not_at_all() {
        let (mut down_first, mut bobs) = (0, 0);
        let (mut pitch_down, mut pitch_up) = ((0.0, 0u32), (0.0, 0u32));
        for seed in 0..400 {
            let mut sway = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            let all = body_frames(&mut sway, 6.0, (0.4, 0.15, 1.0));
            let mut last_turn = f64::NEG_INFINITY;
            let mut was_down = false;
            for (i, [z, _, pitch]) in all.iter().enumerate() {
                let t = i as f64 * FRAME_S;
                let down = *z < -0.5 * BODY.0;
                if down != was_down {
                    assert!(
                        t - last_turn > 0.5,
                        "seed {seed}: bobbed twice in {}",
                        t - last_turn
                    );
                    last_turn = t;
                    was_down = down;
                    bobs += 1;
                }
                if *z < -0.9 * BODY.0 {
                    pitch_down = (pitch_down.0 + pitch, pitch_down.1 + 1);
                } else if *z > -0.1 * BODY.0 {
                    pitch_up = (pitch_up.0 + pitch, pitch_up.1 + 1);
                }
            }
            assert!(
                all.iter().any(|f| f[0] < -0.9 * BODY.0),
                "seed {seed}: never down"
            );
            assert!(
                all.iter().skip(60).any(|f| f[0] > -0.1 * BODY.0),
                "seed {seed}: never up again"
            );
            down_first += usize::from(all[(0.6 / FRAME_S) as usize][0] < -0.5 * BODY.0);
        }
        assert!((140..260).contains(&down_first), "{down_first} of 400");
        assert!(bobs > 400 * 4, "{bobs}");
        let (down, up) = (
            pitch_down.0 / f64::from(pitch_down.1),
            pitch_up.0 / f64::from(pitch_up.1),
        );
        assert!(down > 1.5 * up, "{down} {up}");
    }

    /// Coming up out of a crouch the lean moves first: the height does not start up until a
    /// fifth of a second into the beat.
    #[test]
    fn the_body_rises_after_it_has_leaned() {
        let mut seen = 0;
        for seed in 0..200 {
            let mut sway = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
            let (mut had, mut beat_at, mut last, mut rising) = (0, 0.0, 0.0f64, false);
            for i in 0..=(6.0 / FRAME_S) as usize {
                let t = i as f64 * FRAME_S;
                let (phrase_s, pause_s, level) = PHRASES;
                let z = sway.step(t, voice(t, phrase_s, pause_s, level))[0];
                if sway.beats() != had {
                    had = sway.beats();
                    beat_at = t;
                }
                let up = z > last + 1e-9;
                if up && !rising {
                    assert!(
                        t - beat_at >= BODY_RISE_AFTER_S - 1e-9,
                        "seed {seed}: rose {} s into the beat",
                        t - beat_at
                    );
                    seen += 1;
                }
                rising = up;
                last = z;
            }
        }
        assert!(seen > 200, "{seen}");
    }

    #[test]
    fn a_word_shifts_the_body_less_than_a_sentence() {
        let most = |duration: f64| {
            (0..200)
                .map(|seed| {
                    let mut sway = BodySway::new(seed, duration, BODY.0, BODY.1, BODY.2);
                    body_frames(&mut sway, 2.5, PHRASES)
                        .iter()
                        .map(|f| f[1].abs().max(f[2].abs()))
                        .fold(0.0, f64::max)
                })
                .sum::<f64>()
                / 200.0
        };
        assert!(most(0.4) < 0.5 * most(2.5), "{} {}", most(0.4), most(2.5));
    }

    /// Let go at the end of a sentence, wherever it had got to and however fast it was going,
    /// the body comes back to standing: the lean first and the height after it, all the way.
    #[test]
    fn the_body_comes_back_to_standing_lean_first_and_all_the_way() {
        let mut seen = 0;
        for seed in 0..200 {
            for ends in [1.0, 1.37, 2.9] {
                let mut sway = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
                let from = *body_frames(&mut sway, ends, PHRASES).last().unwrap();
                let asked_down = sway.to[0] < 0.0;
                sway.release(ends);
                assert!(!sway.back(ends + 1.0));
                assert!(sway.back(ends + BODY_BACK_S + 1e-9));
                let back: Vec<[f64; 3]> = (1..=(BODY_BACK_S / FRAME_S) as usize + 2)
                    .map(|i| sway.step(ends + i as f64 * FRAME_S, 1.0))
                    .collect();
                assert_eq!(*back.last().unwrap(), [0.0; 3]);
                assert_eq!(sway.beats(), {
                    let mut again = BodySway::new(seed, 3.0, BODY.0, BODY.1, BODY.2);
                    body_frames(&mut again, ends, PHRASES);
                    again.beats()
                });
                // A body that was down stays down for half a second at least, and until the
                // lean has all but gone.
                let lean = |f: [f64; 3]| f[1].hypot(f[2]);
                if asked_down && from[0] < -0.9 * BODY.0 {
                    let lowest = back.iter().map(|f| f[0]).fold(0.0, f64::min);
                    let rose = back.iter().position(|f| f[0] > lowest + 0.0005).unwrap();
                    assert!(
                        rose as f64 * FRAME_S >= BODY_BACK_RISE_AFTER_S,
                        "seed {seed}: {rose}"
                    );
                    assert!(
                        lean(back[rose]) <= BODY_BACK_LEAN_LEFT,
                        "seed {seed}: {:?}",
                        back[rose]
                    );
                    assert!(lowest >= from[0] - 0.0005, "seed {seed}: {lowest} {from:?}");
                    seen += 1;
                }
                // The last frame before nothing is next to nothing, and it never jumps.
                let last = back[back.len() - 3];
                assert!(
                    last[0] > -0.1 * BODY.0 && lean(last) < 0.02 * BODY.1,
                    "{last:?}"
                );
                for pair in back.windows(2) {
                    assert!((pair[1][1] - pair[0][1]).abs() < 0.0245, "{pair:?}");
                    assert!((pair[1][0] - pair[0][0]).abs() < 0.001, "{pair:?}");
                }
            }
        }
        assert!(seen > 100, "{seen}");
    }

    #[test]
    fn the_head_is_raised_while_the_body_moves_and_more_as_it_leans_forward() {
        assert_eq!(head(0.0, 1.0, 0.1), 0.0, "no lift is no head");
        assert_eq!(head(0.15, 0.0, 0.0), 0.0);
        assert!((head(0.15, 2.0, 0.0) + 0.15).abs() < 1e-12);
        assert!((head(0.15, 2.0, 0.14) + 0.22).abs() < 1e-12);
        assert_eq!(
            head(0.15, 2.0, -0.1),
            head(0.15, 2.0, 0.0),
            "a lean back adds nothing"
        );
        assert_eq!(settle_head(-0.2, 0.0), -0.2);
        assert_eq!(settle_head(-0.2, 1.0), 0.0);
        assert!(settle_head(-0.2, 0.3) < 0.0 && settle_head(-0.2, 0.3) > -0.2);
    }

    #[test]
    fn no_size_is_no_body_sway() {
        let mut sway = BodySway::new(7, 2.0, 0.0, 0.0, 0.0);
        assert!(!sway.moves());
        assert!(
            body_frames(&mut sway, 2.0, PHRASES)
                .iter()
                .all(|f| *f == [0.0; 3])
        );
        assert!(BodySway::new(7, 2.0, 0.0, 0.07, 0.0).moves());
        assert_eq!(
            BodySway::new(7, 0.0, 0.008, 0.07, 0.06).step(1.0, 1.0),
            [0.0; 3]
        );
    }

    #[test]
    fn no_size_is_no_sway() {
        let sway = Sway::new(7, 2.0, 0.0, 0.0);
        assert!(!sway.moves());
        assert!(frames(&sway, 2.0).iter().all(|f| *f == [0.0; 2]));
        assert!(Sway::new(7, 2.0, 0.09, 0.0).moves());
    }
}
