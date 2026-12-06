//! Re-run the contact odometry over a recorded `state.jsonl` (the mapping recorder's, or any
//! file of `{"params": robot.state}` lines) with other switch rules, beside what the robot
//! computed at the time.
//!
//! ```text
//! cargo run -p odometry --release --example odom_replay -- state.jsonl [margin,ticks ...] > odom.csv
//! ```
//!
//! A fourth number, `margin,ticks,shift_ms,1`, turns the crossing on (`Odometry::with_crossing`);
//! a fifth is the bridge's stance ticks (`Odometry::with_bridge`) and a sixth its gain, as in
//! `-0.010,2,0,0,4,1.25`.
//! A rule may carry a third number, `margin,ticks,shift_ms`: the IMU orientation is then taken
//! from that many milliseconds later than the joints (negative: earlier), interpolated — a probe
//! for a time skew between the two.
//!
//! One CSV row a sample: `t_ns`, the recorded position, then for each rule (the built-in one
//! first) x, y, z, the anchor foot, the two soles' heights and the two feet's world x, y.

use std::io::{BufRead, BufReader, Write};

use duck_ipc_proto::{JOINT_NAMES, RobotState};
use odometry::Odometry;
use serde::Deserialize;

#[derive(Deserialize)]
struct Line {
    params: RobotState,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: replay state.jsonl [margin,ticks ...]")?;
    let mut rules: Vec<(f64, u32, f64, bool, usize, f64)> = vec![(-0.010, 2, 0.0, false, 0, 1.0)];
    for a in args {
        let mut parts = a.split(',');
        let m = parts
            .next()
            .ok_or("a rule is margin,ticks[,shift_ms]")?
            .parse()?;
        let t = parts
            .next()
            .ok_or("a rule is margin,ticks[,shift_ms]")?
            .parse()?;
        let shift = parts.next().map_or(Ok(0.0), str::parse)?;
        let crossing = parts.next().is_some_and(|v| v == "1");
        let bridge = parts.next().map_or(Ok(0), str::parse)?;
        let gain = parts.next().map_or(Ok(1.0), str::parse)?;
        rules.push((m, t, shift, crossing, bridge, gain));
    }
    let mut odos: Vec<Odometry> = rules
        .iter()
        .map(|&(m, t, _, x, b, g)| {
            Odometry::alpha()
                .with_switch(m, t)
                .with_crossing(x)
                .with_bridge(b)
                .with_bridge_gain(g)
        })
        .collect();
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());
    write!(out, "t_ns,rx,ry,rz,ryaw")?;
    for k in 0..rules.len() {
        write!(
            out,
            ",x{k},y{k},z{k},foot{k},hl{k},hr{k},lx{k},ly{k},rx{k},ry{k}"
        )?;
    }
    writeln!(out)?;
    let mut samples: Vec<RobotState> = Vec::new();
    for line in BufReader::new(std::fs::File::open(path)?).lines() {
        let Ok(l) = serde_json::from_str::<Line>(&line?) else {
            continue;
        };
        if l.params.imu.is_some() && l.params.joints.len() == JOINT_NAMES.len() {
            samples.push(l.params);
        }
    }
    // The orientation at a time, between the two samples around it.
    let quat_at = |i: usize, shift_ms: f64| -> [f64; 4] {
        let t = samples[i].t_ns as f64 + shift_ms * 1e6;
        let mut j = i;
        while j + 1 < samples.len() && (samples[j + 1].t_ns as f64) <= t {
            j += 1;
        }
        while j > 0 && (samples[j].t_ns as f64) > t {
            j -= 1;
        }
        let a = samples[j].imu.expect("kept").quat;
        let Some(next) = samples.get(j + 1) else {
            return a;
        };
        let mut b = next.imu.expect("kept").quat;
        let span = (next.t_ns - samples[j].t_ns) as f64;
        let u = ((t - samples[j].t_ns as f64) / span).clamp(0.0, 1.0);
        if a.iter().zip(&b).map(|(p, q)| p * q).sum::<f64>() < 0.0 {
            b = b.map(|v| -v);
        }
        let mut q = [0.0; 4];
        for k in 0..4 {
            q[k] = a[k] + u * (b[k] - a[k]);
        }
        let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        q.map(|v| v / n)
    };
    for (i, s) in samples.iter().enumerate() {
        let mut joints = [0.0; JOINT_NAMES.len()];
        joints.copy_from_slice(&s.joints);
        write!(
            out,
            "{},{:.5},{:.5},{:.5},{:.5}",
            s.t_ns, s.odom.position[0], s.odom.position[1], s.odom.position[2], s.odom.yaw
        )?;
        for (o, rule) in odos.iter_mut().zip(&rules) {
            let quat = if rule.2 == 0.0 {
                s.imu.expect("kept").quat
            } else {
                quat_at(i, rule.2)
            };
            o.update(&joints, quat);
            let [x, y, z] = o.position();
            let h = o.sole_heights(quat);
            let f = o.foot_positions(quat);
            write!(
                out,
                ",{x:.5},{y:.5},{z:.5},{},{:.4},{:.4},{:.5},{:.5},{:.5},{:.5}",
                o.anchor_foot(),
                h[0],
                h[1],
                f[0][0],
                f[0][1],
                f[1][0],
                f[1][1]
            )?;
        }
        writeln!(out)?;
    }
    Ok(())
}
