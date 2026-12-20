//! The mood, on the eye.
//!
//! `thinkd` works out a mood for every remark it writes ([`crate::mind`]), and until now the
//! only place that mood showed was in the words. `expressd` has had a `mood` layer for the eye
//! from the start with nothing writing it. This is the table between the two: one look for
//! each mood, and the request that asks `expressd` to show it.
//!
//! One LED, so a mood is a colour and how it moves. Moods that are near each other share a
//! colour and differ in movement, so that the colour alone already says most of it:
//!
//! | Colour | Mood | Movement |
//! |---|---|---|
//! | yellow | cheerful | steady |
//! | yellow | excited | flashing |
//! | green | curious | breathing, quickly |
//! | lime | smug | steady |
//! | pink | embarrassed | steady: a blush |
//! | red-orange | grumpy | steady |
//! | orange | nervous | a flutter |
//! | amber | tired | breathing, slowly |
//! | dim amber | sleepy | breathing, very slowly |
//! | pale blue | lonely | breathing, slowly |
//! | dim grey-blue | bored | steady |
//!
//! The mood layer sits over what `expressd` shows of `robotd`'s state (standing, walking) and
//! under a fall, so a look here is kept clear of the looks that mean those: no steady blue or
//! cyan, no violet, no white, and nothing red that blinks. It is set with a time to live, so an
//! eye whose `thinkd` has gone quiet goes back to showing the state by itself.

use express::{Layer, Look, Pattern, Rgb};
use serde_json::{Value, json};

use crate::situation::Mood;

/// `expressd`'s socket.
pub const SOCKET: &str = "/run/expressd/express.sock";
/// The request that sets a layer.
pub const SET: &str = "express.set";

/// The eye for a mood.
pub fn look(mood: Mood) -> Look {
    let (colour, pattern, period_s) = match mood {
        Mood::Cheerful => (Rgb(255, 200, 0), Pattern::Solid, 2.0),
        Mood::Excited => (Rgb(255, 200, 0), Pattern::Blink, 0.4),
        Mood::Curious => (Rgb(0, 255, 80), Pattern::Breathe, 1.5),
        Mood::Smug => (Rgb(140, 255, 0), Pattern::Solid, 2.0),
        Mood::Embarrassed => (Rgb(255, 40, 120), Pattern::Solid, 2.0),
        Mood::Grumpy => (Rgb(255, 25, 0), Pattern::Solid, 2.0),
        // Never off, where a blink would be: red going on and off is a fall.
        Mood::Nervous => (Rgb(255, 90, 0), Pattern::Breathe, 0.6),
        Mood::Tired => (Rgb(255, 120, 0), Pattern::Breathe, 4.0),
        Mood::Sleepy => (Rgb(120, 50, 0), Pattern::Breathe, 6.0),
        Mood::Lonely => (Rgb(110, 150, 255), Pattern::Breathe, 5.0),
        Mood::Bored => (Rgb(70, 70, 110), Pattern::Solid, 2.0),
    };
    Look::new(colour, pattern, period_s)
}

/// `express.set`'s parameters for a mood shown for `seconds`.
pub fn set(mood: Mood, seconds: f64) -> Value {
    json!({ "layer": Layer::Mood, "eye": look(mood), "ttl_s": seconds })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mood_has_a_look_of_its_own() {
        for (i, a) in Mood::ALL.into_iter().enumerate() {
            for b in Mood::ALL.into_iter().skip(i + 1) {
                assert_ne!(look(a), look(b), "{} and {}", a.word(), b.word());
            }
        }
    }

    /// The eye's first job is the robot's state. No mood wears the colour of one, and none
    /// blinks in a colour that could be taken for a fall.
    #[test]
    fn no_mood_can_be_taken_for_a_state() {
        let states = [
            express::ASLEEP,
            express::LIMP,
            express::HOLDING,
            express::STANDING,
            express::WALKING,
            express::FALLEN,
            express::IDENTIFY,
        ];
        for mood in Mood::ALL {
            let look = look(mood);
            for state in states {
                assert_ne!(look.colour, state.colour, "{}", mood.word());
            }
            let Rgb(r, g, _) = look.colour;
            let reddish = r > 200 && g < 150;
            assert!(
                !(reddish && matches!(look.pattern, Pattern::Blink | Pattern::Pulse)),
                "{} goes on and off in red",
                mood.word()
            );
        }
    }

    /// The request as `expressd` reads it: the layer by name, the colour as three numbers.
    #[test]
    fn the_request_is_expressds() {
        assert_eq!(
            set(Mood::Curious, 30.0),
            json!({
                "layer": "mood",
                "eye": { "colour": [0, 255, 80], "pattern": "breathe", "period_s": 1.5 },
                "ttl_s": 30.0,
            })
        );
    }
}
