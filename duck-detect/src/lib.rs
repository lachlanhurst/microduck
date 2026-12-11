//! Finding other Microducks in this Microduck's camera, on the NPU.
//!
//! The model is trained in [`duck_detector`](https://github.com/pollen-robotics/duck_detector) and
//! arrives here as an INT8 `.rknn`: one class, 320×320 in, 2100 candidate boxes out. This crate is
//! the three things between a camera frame and a bounding box — the letterbox, the runtime, and the
//! decode — plus `duck-bench`, which measures them on a real board.
//!
//! The sampler that turns a `UYVY` frame the right way up and shrinks it is not here: it is in
//! [`uyvy`], because `mediad` and `robotctl monitor` need the same arithmetic and must not link a
//! model runtime to get it.
//!
//! **Everything here has to agree with how the model was trained**, and nothing enforces that
//! across the two repositories except this comment and the numbers below:
//!
//! * frames are letterboxed, not stretched, into a square, padded with 114 grey;
//! * RGB, not BGR;
//! * the picture is the one `mediad` has already turned the right way up (`--rotate`, default 90°),
//!   because that is what the dataset was captured through.
//!
//! Get one of those wrong and the detector does not fail — it just gets quietly worse, which is the
//! failure mode this crate is most exposed to.

pub mod onnx;
pub mod rknn;

// Its own signatures speak in these: `letterbox_rgb` returns a [`Letterbox`] and `decode` takes
// one back. The samplers themselves are not re-exported — a consumer that wants pixels wants
// [`uyvy`], not a second name for it here.
pub use uyvy::{Letterbox, PAD};

/// What a one-class head emits per candidate: cx, cy, w, h, score.
#[cfg(test)]
const STRIDE: usize = 5;

/// The rows before the class scores: cx, cy, w, h.
const BOX_ROWS: usize = 4;

/// One detection, in the coordinates of the frame that went in — not of the letterbox.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub score: f32,
    /// Pixels, `x0 y0 x1 y1`, in the original frame.
    pub box_: [f32; 4],
    /// Which of the model's classes this is: its row among the head's class rows. Always 0 for a
    /// one-class model (the duck's, the person's).
    pub class: usize,
}

impl Detection {
    pub fn width(&self) -> f32 {
        self.box_[2] - self.box_[0]
    }

    pub fn height(&self) -> f32 {
        self.box_[3] - self.box_[1]
    }

    /// Where the duck is, across the frame: -1 hard left, 0 straight ahead, 1 hard right.
    ///
    /// The one number a behaviour actually wants — "turn towards it" needs a bearing, not a box.
    pub fn bearing(&self, frame_width: f32) -> f32 {
        let centre = (self.box_[0] + self.box_[2]) / 2.0;
        (centre / frame_width) * 2.0 - 1.0
    }
}

/// Scale to fit and pad to square, writing NHWC RGB bytes into `out`.
///
/// Nearest-neighbour on purpose: this runs per frame beside a 50 Hz control loop, the input is a
/// blurred 720×1280 photograph of a room, and a bilinear resize costs three times as much to move a
/// box by a pixel. If a measurement ever says the accuracy is worth it, the RGA can do it for free.
pub fn letterbox_rgb(
    frame: &[u8],
    width: usize,
    height: usize,
    size: usize,
    out: &mut Vec<u8>,
) -> Letterbox {
    let scale = (size as f32 / width as f32).min(size as f32 / height as f32);
    let fitted_w = ((width as f32 * scale).round() as usize).max(1).min(size);
    let fitted_h = ((height as f32 * scale).round() as usize).max(1).min(size);
    let pad_x = (size - fitted_w) / 2;
    let pad_y = (size - fitted_h) / 2;

    out.clear();
    out.resize(size * size * 3, PAD);
    for y in 0..fitted_h {
        // Nearest source row/column, computed from the fitted size so rounding cannot walk off the
        // end of the source on the last row.
        let source_y = (y * height) / fitted_h.max(1);
        for x in 0..fitted_w {
            let source_x = (x * width) / fitted_w.max(1);
            let source = (source_y * width + source_x) * 3;
            let target = ((y + pad_y) * size + (x + pad_x)) * 3;
            out[target..target + 3].copy_from_slice(&frame[source..source + 3]);
        }
    }

    Letterbox {
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
    }
}

/// Candidates over `threshold`, suppressed, and mapped back to the original frame.
///
/// **The head does not suppress anything.** 2100 candidates means one duck comes back as twenty
/// overlapping boxes, and every consumer of this crate would otherwise have to know that. The
/// threshold is a property of *this* model, quantised: an INT8 output tensor carries its own scale,
/// so a value that means 0.9 on the float model is not 0.9 here. Tune it against the board.
///
/// For a one-class head, `[1, 5, N]`. [`decode_classes`] is the same for a head with more.
pub fn decode(raw: &[f32], letterbox: Letterbox, threshold: f32, iou_limit: f32) -> Vec<Detection> {
    decode_classes(raw, 1, None, letterbox, threshold, iou_limit)
}

/// How many candidates a square input of `side` pixels has: strides 8, 16 and 32, so
/// `21 · side² / 1024` — 2100 at 320.
pub fn candidates_for(side: usize) -> usize {
    21 * side * side / 1024
}

/// How many class rows a head of `len` values has, for a square input of `side` pixels: 1 for the
/// duck's `[1, 5, N]`, 80 for a COCO model's `[1, 84, N]`. `None` when `len` is not a whole number
/// of rows over the box's four, which is some other model's output and not to be decoded.
pub fn class_rows(len: usize, side: usize) -> Option<usize> {
    let candidates = candidates_for(side);
    if candidates == 0 || len % candidates != 0 {
        return None;
    }
    (len / candidates)
        .checked_sub(BOX_ROWS)
        .filter(|rows| *rows > 0)
}

/// [`decode`] for a head with `classes` class rows: `[1, 4 + classes, N]`, planar like the
/// one-class head, the box rows first and then one row of scores per class.
///
/// A candidate is its best class. `wanted`, when given, is one flag per class row, and a class
/// whose flag is off is not read at all: a candidate whose best class is unwanted can still be
/// found as a wanted one that also clears the threshold.
///
/// **One box per thing, whatever the classes.** Suppression is across classes: a dog the model
/// half takes for a cat comes back once, as the better-scoring of the two, not as a dog and a cat
/// in the same place. What reads these names what it sees, and should name it once.
pub fn decode_classes(
    raw: &[f32],
    classes: usize,
    wanted: Option<&[bool]>,
    letterbox: Letterbox,
    threshold: f32,
    iou_limit: f32,
) -> Vec<Detection> {
    let classes = classes.max(1);
    let candidates = raw.len() / (BOX_ROWS + classes);
    if candidates == 0 {
        return Vec::new();
    }
    let unit = box_unit(raw, candidates);

    // The tensor is planar: all the cx values, then all the cy values, and so on, then each
    // class's scores — not `4 + classes` numbers per box. Reading it as interleaved gives boxes
    // that are almost plausible, which is the worst kind of wrong. So the best class of each
    // candidate is found a row at a time, which is also the order the memory is in.
    let mut best: Vec<(f32, usize)> = vec![(f32::MIN, 0); candidates];
    for class in 0..classes {
        if wanted.is_some_and(|wanted| !wanted.get(class).copied().unwrap_or(false)) {
            continue;
        }
        let row = &raw[(BOX_ROWS + class) * candidates..(BOX_ROWS + class + 1) * candidates];
        for (slot, score) in best.iter_mut().zip(row) {
            if *score > slot.0 {
                *slot = (*score, class);
            }
        }
    }

    let mut found: Vec<Detection> = Vec::new();
    for (index, (score, class)) in best.into_iter().enumerate() {
        if score < threshold {
            continue;
        }
        let cx = raw[index] * unit;
        let cy = raw[candidates + index] * unit;
        let w = raw[2 * candidates + index] * unit;
        let h = raw[3 * candidates + index] * unit;
        // Out of the letterbox, back into the frame the camera took.
        let unpad = |value: f32, pad: f32| (value - pad) / letterbox.scale;
        found.push(Detection {
            score,
            box_: [
                unpad(cx - w / 2.0, letterbox.pad_x),
                unpad(cy - h / 2.0, letterbox.pad_y),
                unpad(cx + w / 2.0, letterbox.pad_x),
                unpad(cy + h / 2.0, letterbox.pad_y),
            ],
            class,
        });
    }

    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::new();
    for detection in found {
        if kept
            .iter()
            .all(|other| iou(&detection.box_, &other.box_) < iou_limit)
        {
            kept.push(detection);
        }
    }
    kept
}

/// What one unit of the box rows is worth in input pixels: 1 for a model that emits pixels, the
/// input side for one that emits boxes as fractions of it.
///
/// **Why a model would emit fractions.** The head is one `[1, 5, N]` tensor, and INT8 gives a
/// tensor one scale. In pixels the box rows reach ~450, so a step is ~1.8 and every score under
/// ~0.9 rounds to zero: the quantised model drops most of the ducks the float one sees.
/// `duck_detector`'s `to_rknn.py` therefore divides the box rows by the input side before
/// quantising (from model v3), so boxes and scores share a 0..~1.4 range. The `.onnx` CPU fallback
/// stays in pixels.
///
/// **Told apart by the data, not a flag**, so every model on either side of that change decodes.
/// The candidates are anchored on a grid over the whole input, so a pixel model's largest `cx` is
/// near the input side (316 of 320) and a fractional one's is near 1. Nothing falls in between.
///
/// The side follows from the candidate count: strides 8, 16 and 32 give `N = 21 · side² / 1024`,
/// so 2100 candidates is 320.
fn box_unit(raw: &[f32], candidates: usize) -> f32 {
    let widest = raw[..candidates].iter().copied().fold(0.0_f32, f32::max);
    if widest > 4.0 {
        return 1.0;
    }
    ((candidates as f32) * 1024.0 / 21.0).sqrt().round()
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    let overlap = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - overlap;
    if union <= 0.0 { 0.0 } else { overlap / union }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tall frame fits inside the square with grey left and right, and nothing stretches.
    ///
    /// The Zero 3W's frame is portrait once its quarter turn is undone — 720×1280 — and getting the
    /// padding wrong moves every box by a constant nobody notices until the robot reaches for a
    /// duck that is not there.
    #[test]
    fn a_portrait_frame_is_padded_left_and_right() {
        // 4×8 red, into a 8×8 square: scale 1.0, 2 columns of padding each side.
        let frame = vec![255u8; 4 * 8 * 3];
        let mut out = Vec::new();
        let fit = letterbox_rgb(&frame, 4, 8, 8, &mut out);
        assert_eq!(out.len(), 8 * 8 * 3);
        assert_eq!((fit.scale, fit.pad_x, fit.pad_y), (1.0, 2.0, 0.0));
        // Left column is padding, middle is the frame.
        assert_eq!(&out[0..3], &[PAD, PAD, PAD]);
        assert_eq!(&out[2 * 3..2 * 3 + 3], &[255, 255, 255]);
        // And the last column is padding again.
        assert_eq!(&out[7 * 3..7 * 3 + 3], &[PAD, PAD, PAD]);
    }

    /// A wide frame fits with grey above and below — the beta boards' case: their camera is
    /// upright, so the frame stays 1280×720 landscape.
    #[test]
    fn a_landscape_frame_is_padded_above_and_below() {
        // 8×4 white, into an 8×8 square: scale 1.0, 2 rows of padding top and bottom.
        let frame = vec![255u8; 8 * 4 * 3];
        let mut out = Vec::new();
        let fit = letterbox_rgb(&frame, 8, 4, 8, &mut out);
        assert_eq!(out.len(), 8 * 8 * 3);
        assert_eq!((fit.scale, fit.pad_x, fit.pad_y), (1.0, 0.0, 2.0));
        // The first two rows are padding, the middle four the frame, the last two padding again.
        let row = |r: usize| &out[r * 8 * 3..r * 8 * 3 + 3];
        assert_eq!(row(0), &[PAD, PAD, PAD]);
        assert_eq!(row(1), &[PAD, PAD, PAD]);
        assert_eq!(row(2), &[255, 255, 255]);
        assert_eq!(row(5), &[255, 255, 255]);
        assert_eq!(row(6), &[PAD, PAD, PAD]);
        assert_eq!(row(7), &[PAD, PAD, PAD]);
    }

    /// The layout of the head, which is the thing most likely to be read wrong.
    ///
    /// `[1, 5, N]` is *planar*: every cx, then every cy. Read as five-per-box it produces boxes
    /// that are almost plausible — the worst kind of wrong, because it looks like a bad model
    /// rather than a bad reader.
    #[test]
    fn the_head_is_planar_not_interleaved() {
        // Two candidates. Planar: cx = [10, 100], cy = [20, 200], w = [4, 40], h = [6, 60],
        // score = [0.9, 0.1].
        let raw = vec![10.0, 100.0, 20.0, 200.0, 4.0, 40.0, 6.0, 60.0, 0.9, 0.1];
        let fit = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let found = decode(&raw, fit, 0.5, 0.5);
        assert_eq!(found.len(), 1, "only the first candidate is over 0.5");
        let detection = found[0];
        assert_eq!(detection.score, 0.9);
        assert_eq!(detection.box_, [8.0, 17.0, 12.0, 23.0]);
    }

    /// One duck, twenty boxes, one survivor — and the padding undone on the way out.
    #[test]
    fn overlapping_candidates_collapse_and_map_back_to_the_frame() {
        // Five near-identical candidates around (160, 160) in a letterbox that scaled by 0.25 and
        // padded 40px on the left — i.e. a 1280-wide frame squeezed into 320.
        let count = 5;
        let mut raw = vec![0.0f32; count * STRIDE];
        for index in 0..count {
            raw[index] = 160.0 + index as f32; // cx
            raw[count + index] = 160.0; // cy
            raw[2 * count + index] = 40.0; // w
            raw[3 * count + index] = 80.0; // h
            raw[4 * count + index] = 0.9 - index as f32 * 0.01; // score
        }
        let fit = Letterbox {
            scale: 0.25,
            pad_x: 40.0,
            pad_y: 0.0,
        };
        let found = decode(&raw, fit, 0.5, 0.5);
        assert_eq!(found.len(), 1, "the cluster is one duck");
        let detection = found[0];
        // (160 - 40 - 20) / 0.25 = 400, and the width is 40 / 0.25 = 160.
        assert_eq!(detection.box_[0], 400.0);
        assert_eq!(detection.width(), 160.0);
        assert_eq!(detection.height(), 320.0);
        // A duck at x 400..560 of a 1280-wide frame is left of centre.
        assert!(detection.bearing(1280.0) < 0.0);
    }

    /// Two ducks far apart are two ducks, however much the head repeats itself about each.
    #[test]
    fn two_ducks_stay_two() {
        let count = 4;
        let mut raw = vec![0.0f32; count * STRIDE];
        let centres = [50.0, 52.0, 250.0, 248.0];
        for (index, centre) in centres.iter().enumerate() {
            raw[index] = *centre;
            raw[count + index] = 160.0;
            raw[2 * count + index] = 30.0;
            raw[3 * count + index] = 60.0;
            raw[4 * count + index] = 0.8;
        }
        let fit = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        assert_eq!(decode(&raw, fit, 0.5, 0.5).len(), 2);
    }

    /// A model quantised with its boxes as fractions of the input decodes to the same pixels as
    /// the float model in pixels: the full 2100-candidate head, the anchor grid spanning the input.
    #[test]
    fn fractional_boxes_decode_to_the_same_pixels() {
        let candidates = 2100;
        let mut pixels = vec![0.0f32; candidates * STRIDE];
        for index in 0..candidates {
            // Anchor centres spread over the input, as the real grid's are.
            pixels[index] = (index % 40) as f32 * 8.0 + 4.0;
            pixels[candidates + index] = 160.0;
            pixels[2 * candidates + index] = 30.0;
            pixels[3 * candidates + index] = 60.0;
        }
        pixels[4 * candidates + 123] = 0.9; // one duck
        let mut fractions = pixels.clone();
        for value in &mut fractions[..4 * candidates] {
            *value /= 320.0;
        }
        assert_eq!(box_unit(&pixels, candidates), 1.0);
        assert_eq!(box_unit(&fractions, candidates), 320.0);

        let fit = Letterbox {
            scale: 0.25,
            pad_x: 0.0,
            pad_y: 70.0,
        };
        let from_pixels = decode(&pixels, fit, 0.5, 0.5);
        let from_fractions = decode(&fractions, fit, 0.5, 0.5);
        assert_eq!(from_pixels.len(), 1);
        assert_eq!(from_fractions.len(), 1);
        for (a, b) in from_pixels[0].box_.iter().zip(from_fractions[0].box_) {
            assert!((a - b).abs() < 1e-3, "{a} against {b}");
        }
    }
    /// A head with several classes: each candidate is its best class, an unwanted class is not
    /// read, and two classes on one thing are one box.
    #[test]
    fn a_head_with_classes_names_each_box_once() {
        // Three classes, four candidates. Planar: 4 box rows, then one score row per class.
        let count = 4;
        let classes = 3;
        let mut raw = vec![0.0f32; count * (4 + classes)];
        let centres = [50.0, 52.0, 250.0, 150.0];
        for (index, centre) in centres.iter().enumerate() {
            raw[index] = *centre;
            raw[count + index] = 160.0;
            raw[2 * count + index] = 30.0;
            raw[3 * count + index] = 60.0;
        }
        let score = |raw: &mut Vec<f32>, class: usize, index: usize, value: f32| {
            raw[(4 + class) * count + index] = value;
        };
        // One thing at 50: class 0 at 0.6 on one candidate, class 1 at 0.8 on its neighbour.
        score(&mut raw, 0, 0, 0.6);
        score(&mut raw, 1, 1, 0.8);
        // Another at 250, class 2; and one at 150 that is mostly class 1, a little class 0.
        score(&mut raw, 2, 2, 0.7);
        score(&mut raw, 1, 3, 0.9);
        score(&mut raw, 0, 3, 0.55);
        let fit = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };

        let all = decode_classes(&raw, classes, None, fit, 0.5, 0.5);
        let mut named: Vec<(usize, f32)> = all.iter().map(|d| (d.class, d.score)).collect();
        named.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        assert_eq!(
            named,
            vec![(1, 0.8), (1, 0.9), (2, 0.7)],
            "the thing at 50 is one box"
        );

        // Class 1 not wanted: the thing at 50 is found as class 0, and so is the one at 150.
        let some = decode_classes(&raw, classes, Some(&[true, false, true]), fit, 0.5, 0.5);
        let mut named: Vec<(usize, f32)> = some.iter().map(|d| (d.class, d.score)).collect();
        named.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        assert_eq!(named, vec![(0, 0.55), (0, 0.6), (2, 0.7)]);

        // A one-class head through the same code is `decode`: the first score row alone.
        assert_eq!(decode(&raw[..count * 5], fit, 0.5, 0.5).len(), 2);
    }

    /// The class rows are counted from the output's length and the input's side, so a model is
    /// checked against the names it is read with before a box is believed.
    #[test]
    fn the_class_rows_follow_from_the_length_and_the_side() {
        assert_eq!(candidates_for(320), 2100);
        assert_eq!(class_rows(5 * 2100, 320), Some(1));
        assert_eq!(class_rows(84 * 2100, 320), Some(80));
        assert_eq!(
            class_rows(84 * 2100 + 1, 320),
            None,
            "not a whole number of rows"
        );
        assert_eq!(class_rows(4 * 2100, 320), None, "boxes and no scores");
        assert_eq!(class_rows(1001, 224), None, "a classifier's output");
    }
}
