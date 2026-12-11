//! A detector's float `.onnx` over a folder of JPEGs, through this crate's own letterbox and
//! decode: what the robot's reader makes of a model, on any machine with ONNX Runtime.
//!
//! ```text
//! ORT_DYLIB_PATH=/path/to/libonnxruntime.dylib \
//!     cargo run --release -p duck-detect --example onnx_check -- MODEL.onnx FRAMES [THRESHOLD] [NAMES]
//! ```
//!
//! It answers one question `duck-bench` cannot off the board: does the decode agree with the
//! tool that built the model? `things_rknn.py` in the dukki repository counts what the float
//! model finds on a set of pictures (`check.json`); this counts the same pictures through the
//! Rust reader. The two letterbox differently (nearest neighbour here, bilinear there), so the
//! counts agree closely, not exactly.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use duck_detect::{class_rows, decode_classes, letterbox_rgb, onnx::Model};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(model), Some(frames)) = (args.next(), args.next()) else {
        bail!("usage: onnx_check MODEL.onnx FRAMES [THRESHOLD] [NAMES]");
    };
    let threshold: f32 = args.next().map(|t| t.parse()).transpose()?.unwrap_or(0.4);
    let names: Vec<String> = match args.next() {
        Some(path) => std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {path}"))?
            .lines()
            .map(str::to_owned)
            .collect(),
        None => Vec::new(),
    };

    let mut model = Model::open(&PathBuf::from(&model))?;
    let (height, width, _) = model.input;
    if width != height {
        bail!("a square model, please: this one is {width}×{height}");
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&frames)
        .with_context(|| format!("cannot read {frames}"))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|ext| ext == "jpg" || ext == "jpeg")
        })
        .collect();
    paths.sort();

    let (mut square, mut raw) = (Vec::new(), Vec::new());
    let mut by_class: Vec<usize> = Vec::new();
    let mut total = 0usize;
    for path in &paths {
        let image = image::open(path)
            .with_context(|| format!("cannot decode {}", path.display()))?
            .to_rgb8();
        let fit = letterbox_rgb(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            width,
            &mut square,
        );
        model.infer(&square, &mut raw)?;
        let Some(classes) = class_rows(raw.len(), width) else {
            bail!(
                "{} outputs is not a detector's head for a {width} px input",
                raw.len()
            );
        };
        by_class.resize(classes, 0);
        for found in decode_classes(&raw, classes, None, fit, threshold, 0.5) {
            by_class[found.class] += 1;
            total += 1;
        }
    }

    println!(
        "{} pictures, {total} detections at threshold {threshold}",
        paths.len()
    );
    let mut counted: Vec<(usize, usize)> = by_class
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, count)| *count > 0)
        .collect();
    counted.sort_by(|a, b| b.1.cmp(&a.1));
    for (class, count) in counted {
        let name = names
            .get(class)
            .cloned()
            .unwrap_or_else(|| format!("class {class}"));
        println!("  {name:16} {count:4}");
    }
    Ok(())
}
