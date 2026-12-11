//! Does the NPU runtime run a model on this board, and how fast?
//!
//! ```text
//! npu_check MODEL.rknn [RUNS]
//! ```
//!
//! The first question of `duck-bench`, on its own and for any model with one input and one output:
//! it loads `librknnrt.so` and the model, prints the runtime's and the driver's versions and the
//! shapes, then runs the model `RUNS` times (50) on a flat grey frame and prints how long a run
//! took. No frames and no decoding, so it says nothing about what the model sees: it is for a board
//! whose NPU has never run anything, where the model to hand is whatever was built for its chip
//! (Rockchip's `mobilenet_v1.rknn`, say), not a detector.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use duck_detect::rknn::Model;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        bail!("usage: npu_check MODEL.rknn [RUNS]");
    };
    let runs: usize = match args.next() {
        Some(n) => n.parse().context("RUNS is a count")?,
        None => 50,
    };

    let loading = Instant::now();
    let mut model = Model::open(Path::new(&path))?;
    let (height, width, channels) = model.input;
    println!(
        "runtime {} · driver {} · loaded in {:.0} ms",
        model.api_version,
        model.driver_version,
        loading.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "input {height}x{width}x{channels} · output {} floats",
        model.output_len
    );

    let frame = vec![114u8; height * width * channels];
    let mut out = Vec::with_capacity(model.output_len);
    let mut ms = Vec::with_capacity(runs);
    for _ in 0..runs.max(1) {
        let began = Instant::now();
        model.infer(&frame, &mut out)?;
        ms.push(began.elapsed().as_secs_f64() * 1e3);
    }
    let first = ms[0];
    ms.sort_by(f64::total_cmp);
    println!(
        "{} runs · first {first:.1} ms · fastest {:.1} · median {:.1} · slowest {:.1}",
        ms.len(),
        ms[0],
        ms[ms.len() / 2],
        ms[ms.len() - 1]
    );
    let (top, score) = out
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("the model answered with nothing")?;
    println!(
        "{} of {} outputs finite · largest is #{top} at {score:.3}",
        out.iter().filter(|v| v.is_finite()).count(),
        out.len()
    );
    Ok(())
}
