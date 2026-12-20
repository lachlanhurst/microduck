//! A small language model on the board's NPU, what it is told, and its words on their way to
//! the voice.
//!
//! - [`rkllm`]: Rockchip's RKLLM runtime, the functions of it this needs. A model is a `.rkllm`
//!   file converted for the chip; the runtime runs its layers on the NPU and hands back the
//!   reply a token at a time.
//! - [`situation`]: what the robot is doing, what it sees and how it is, turned into the few
//!   lines of text the model is given. Numbers become words here, by thresholds.
//! - [`lines`]: the lines a model is tuned on to talk like Dukki (the files of `think/lines`),
//!   and a reply put together from them for a situation.
//! - [`pieces`]: a reply cut, as it arrives, into pieces the voice can make one by one, so
//!   that the first words can be heard while the last are still being written; and an opener
//!   the robot already has as sound cut off the front of it.
//!
//! - [`mind`]: what is remembered between one remark and the next, and a request for a remark
//!   made into a situation with it.
//! - [`eyes`]: the look of the eye for each mood, which `thinkd` asks `expressd` to show.
//!
//! `think-data` makes a training set from the lines, with the prompts written by the code the
//! robot uses. `think-bench` times a model and the voice on the board. `thinkd` is the daemon:
//! it answers `autod`'s remarks with what the model writes, handed to `sayd` as it is written.

pub mod eyes;
pub mod lines;
pub mod mind;
pub mod pieces;
pub mod rkllm;
pub mod situation;
