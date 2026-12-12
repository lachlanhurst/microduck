//! Where the robot is on a map it already has, all the time: a particle filter.
//!
//! The mapper places the robot at a stop, by one scan match that is believed or refused, and
//! between stops it has odometry and nothing else. That is two weaknesses in one: a walk of a
//! metre arrives with whatever the odometry got wrong, and one match believed wrongly is the
//! pose from then on. This module is the other way of doing it. A few hundred guesses at the
//! pose are each walked along with odometry, each with its own draw of what odometry got wrong,
//! and every depth frame, walking or standing, weighs them by how well its returns land on the
//! map's walls ([`Field`]). Guesses that keep landing returns on mapped walls are copied; the
//! rest die out. No single frame decides anything: a wrong one lowers some weights, and the
//! next ones put them back.
//!
//! It tracks. It does not find a robot that could be anywhere (the mapper's wide search does
//! that), and it does not build the map.
//!
//! Each guess also carries its own figure for how far the robot really goes for a metre of
//! odometry ([`MclConfig::scale_sd`]). Contact odometry's error is mostly that one number,
//! steady over a run and different between walk policies (dukki `docs/mapping-study.md`
//! section 22: 5 to 10 % long), and guesses with the wrong figure walk off the walls and die. So
//! the filter measures it as it goes and nobody has to set it.

use crate::field::Field;
use crate::se2::{Pose2, wrap};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MclConfig {
    pub particles: usize,
    /// The robot goes this many times the forward distance odometry reports: the middle of what
    /// the guesses start with.
    pub forward_scale: f64,
    /// Spread of the guesses' own forward scale at the start; 0 and they all keep
    /// `forward_scale`.
    pub scale_sd: f64,
    /// How far a guess's scale wanders, per root metre walked: the error is steady, not fixed.
    pub scale_walk: f64,
    /// Odometry's random error along and across a step, metres per root metre walked.
    pub along_noise: f64,
    pub across_noise: f64,
    /// Heading error, radians per root metre walked and per root second: the gyro's drift is
    /// by time, a foot that twists on landing by distance.
    pub yaw_noise_m: f64,
    pub yaw_noise_s: f64,
    /// A frame's returns are not independent looks: 30 of them on one wall say little more than
    /// 5. A frame weighs as this many returns at their mean likelihood.
    pub frame_returns: f64,
    /// A frame with fewer returns than this says nothing.
    pub min_returns: usize,
    /// A frame whose returns land on nothing the map knows, for more than this share of them,
    /// says nothing either: off the map every guess scores alike but for chance.
    pub max_unknown_frac: f64,
    /// Standing still, every frame is the same look: only one in this many is used.
    pub still_every: u32,
    /// Odometry moved less than this since the last frame used: standing still.
    pub still_m: f64,
    pub still_rad: f64,
    /// Resample when the weights are worth fewer than this share of the guesses.
    pub resample_below: f64,
    /// Jitter given to each copy at a resample, so copies of one guess part.
    pub roughen_m: f64,
    pub roughen_rad: f64,
}

impl Default for MclConfig {
    fn default() -> Self {
        Self {
            particles: 400,
            forward_scale: 1.0,
            scale_sd: 0.06,
            scale_walk: 0.01,
            along_noise: 0.03,
            across_noise: 0.02,
            yaw_noise_m: 0.03,
            yaw_noise_s: 0.004,
            frame_returns: 3.0,
            min_returns: 4,
            max_unknown_frac: 0.7,
            still_every: 8,
            still_m: 0.01,
            still_rad: 0.02,
            resample_below: 0.5,
            roughen_m: 0.004,
            roughen_rad: 0.003,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    pub pose: Pose2,
    /// This guess's forward scale.
    pub scale: f64,
    pub w: f64,
}

/// What the filter makes of its guesses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub pose: Pose2,
    /// Spread of the guesses about it: position (root of the two variances summed), metres, and
    /// heading, radians.
    pub spread_m: f64,
    pub spread_rad: f64,
    pub scale: f64,
    pub scale_sd: f64,
}

/// What a depth frame did to the filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Weighed {
    /// Too few returns, or off the map.
    Nothing,
    /// The same look as the last one used.
    Still,
    /// Used: the share of the guesses the weights are worth afterwards, and whether they were
    /// resampled.
    Used { effective: f64, resampled: bool },
}

/// A small generator of its own: the filter's draws must be the same on the robot and in a
/// replay, and this crate has no other use for a dependency on one.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

#[derive(Debug, Clone)]
pub struct Mcl {
    cfg: MclConfig,
    particles: Vec<Particle>,
    rng: Rng,
    /// Odometry at the last step, and its clock.
    last: Option<(Pose2, u64)>,
    /// Odometry at the last frame used, and how many were passed over since.
    weighed_at: Option<Pose2>,
    passed_over: u32,
}

impl Mcl {
    /// Every guess at `pose`, spread by `sd_m` and `sd_rad`.
    pub fn new(cfg: MclConfig, pose: Pose2, sd_m: f64, sd_rad: f64, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let n = cfg.particles.max(1);
        let particles = (0..n)
            .map(|_| Particle {
                pose: Pose2::new(
                    pose.x + sd_m * rng.normal(),
                    pose.y + sd_m * rng.normal(),
                    wrap(pose.yaw + sd_rad * rng.normal()),
                ),
                scale: cfg.forward_scale + cfg.scale_sd * rng.normal(),
                w: 1.0 / n as f64,
            })
            .collect();
        Self {
            cfg,
            particles,
            rng,
            last: None,
            weighed_at: None,
            passed_over: 0,
        }
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Odometry has the robot at `odom` at `t_ns`: every guess takes the step since the last
    /// call, with its own draw of the step's error. A jump (a restarted daemon, a carry) is not
    /// a step and moves nothing.
    pub fn step(&mut self, odom: Pose2, t_ns: u64) {
        let Some((prev, prev_t)) = self.last.replace((odom, t_ns)) else {
            return;
        };
        let d = prev.between(odom);
        let dist = d.x.hypot(d.y);
        if dist > 0.2 {
            return;
        }
        let dt = t_ns.saturating_sub(prev_t) as f64 * 1e-9;
        if dist == 0.0 && d.yaw == 0.0 && dt == 0.0 {
            return;
        }
        let c = &self.cfg;
        let (root_m, root_s) = (dist.sqrt(), dt.min(1.0).sqrt());
        for p in &mut self.particles {
            if c.scale_walk > 0.0 && dist > 0.0 {
                p.scale += c.scale_walk * root_m * self.rng.normal();
            }
            let step = Pose2::new(
                d.x * p.scale + c.along_noise * root_m * self.rng.normal(),
                d.y + c.across_noise * root_m * self.rng.normal(),
                d.yaw
                    + c.yaw_noise_m * root_m * self.rng.normal()
                    + c.yaw_noise_s * root_s * self.rng.normal(),
            );
            p.pose = p.pose.compose(step);
        }
    }

    /// Spread every guess by this much more: after something odometry cannot have followed (a
    /// fall, a shove), short of being lost.
    pub fn disturb(&mut self, sd_m: f64, sd_rad: f64) {
        for p in &mut self.particles {
            p.pose = Pose2::new(
                p.pose.x + sd_m * self.rng.normal(),
                p.pose.y + sd_m * self.rng.normal(),
                wrap(p.pose.yaw + sd_rad * self.rng.normal()),
            );
        }
    }

    /// The robot is known to be at `pose`, give or take `sd_m` and `sd_rad`: a stop the mapper
    /// has just placed. Every guess is drawn again about it. Each keeps its own forward scale,
    /// which is what the filter has learnt about this robot and not about this place.
    pub fn anchor(&mut self, pose: Pose2, sd_m: f64, sd_rad: f64) {
        let w = 1.0 / self.particles.len() as f64;
        for p in &mut self.particles {
            p.pose = Pose2::new(
                pose.x + sd_m * self.rng.normal(),
                pose.y + sd_m * self.rng.normal(),
                wrap(pose.yaw + sd_rad * self.rng.normal()),
            );
            p.w = w;
        }
        self.weighed_at = None;
    }

    /// A depth frame's obstacle returns, in the trunk's frame as of the last [`Mcl::step`],
    /// weighed against the map.
    pub fn weigh(&mut self, field: &Field, returns: &[[f64; 2]]) -> Weighed {
        if returns.len() < self.cfg.min_returns {
            return Weighed::Nothing;
        }
        let odom = self.last.map(|(p, _)| p);
        if let (Some(at), Some(now)) = (self.weighed_at, odom) {
            let d = at.between(now);
            if d.x.hypot(d.y) < self.cfg.still_m && d.yaw.abs() < self.cfg.still_rad {
                self.passed_over += 1;
                if self.passed_over < self.cfg.still_every {
                    return Weighed::Still;
                }
            }
        }
        let n = returns.len() as f64;
        let mut lls = Vec::with_capacity(self.particles.len());
        let (mut best, mut best_unknown) = (f64::NEG_INFINITY, 1.0);
        for p in &self.particles {
            let (mut sum, mut unknown) = (0.0f64, 0usize);
            for &r in returns {
                let (i, j) = field.cell(p.pose.apply(r));
                match field.index(i, j) {
                    Some(c) => {
                        sum += f64::from(field.ll[c]);
                        unknown += usize::from(!field.known[c]);
                    }
                    None => {
                        sum += f64::from(field.ll_unknown);
                        unknown += 1;
                    }
                }
            }
            let ll = sum / n;
            if ll > best {
                (best, best_unknown) = (ll, unknown as f64 / n);
            }
            lls.push(ll);
        }
        // Where even the best guess has the frame off the map, the frame tells the guesses
        // apart by chance alone.
        if best_unknown > self.cfg.max_unknown_frac {
            return Weighed::Nothing;
        }
        self.weighed_at = odom;
        self.passed_over = 0;
        let mut total = 0.0;
        for (p, ll) in self.particles.iter_mut().zip(&lls) {
            p.w *= (self.cfg.frame_returns * (ll - best)).exp();
            total += p.w;
        }
        if total <= 0.0 || !total.is_finite() {
            let w = 1.0 / self.particles.len() as f64;
            self.particles.iter_mut().for_each(|p| p.w = w);
            return Weighed::Nothing;
        }
        let mut sq = 0.0;
        for p in &mut self.particles {
            p.w /= total;
            sq += p.w * p.w;
        }
        let effective = 1.0 / (sq * self.particles.len() as f64);
        let resampled = effective < self.cfg.resample_below;
        if resampled {
            self.resample();
        }
        Weighed::Used {
            effective,
            resampled,
        }
    }

    /// Low-variance resampling: one draw, then even strides through the weights, so a guess
    /// with weight w gets w·n copies give or take one.
    fn resample(&mut self) {
        let n = self.particles.len();
        let stride = 1.0 / n as f64;
        let mut at = self.rng.unit() * stride;
        let mut acc = self.particles[0].w;
        let mut i = 0;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            while at > acc && i + 1 < n {
                i += 1;
                acc += self.particles[i].w;
            }
            let mut p = self.particles[i];
            p.pose = Pose2::new(
                p.pose.x + self.cfg.roughen_m * self.rng.normal(),
                p.pose.y + self.cfg.roughen_m * self.rng.normal(),
                wrap(p.pose.yaw + self.cfg.roughen_rad * self.rng.normal()),
            );
            p.w = stride;
            out.push(p);
            at += stride;
        }
        self.particles = out;
    }

    pub fn estimate(&self) -> Estimate {
        let (mut x, mut y, mut s, mut c, mut scale) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for p in &self.particles {
            x += p.w * p.pose.x;
            y += p.w * p.pose.y;
            s += p.w * p.pose.yaw.sin();
            c += p.w * p.pose.yaw.cos();
            scale += p.w * p.scale;
        }
        let yaw = s.atan2(c);
        let (mut var_m, mut var_rad, mut var_scale) = (0.0, 0.0, 0.0);
        for p in &self.particles {
            var_m += p.w * ((p.pose.x - x).powi(2) + (p.pose.y - y).powi(2));
            var_rad += p.w * wrap(p.pose.yaw - yaw).powi(2);
            var_scale += p.w * (p.scale - scale).powi(2);
        }
        Estimate {
            pose: Pose2::new(x, y, yaw),
            spread_m: var_m.sqrt(),
            spread_rad: var_rad.sqrt(),
            scale,
            scale_sd: var_scale.sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::FieldConfig;
    use crate::keyframe::Keyframe;

    const RES: f64 = 0.025;

    /// A room 3 m by 2 m with its low corner at the origin, a pillar in it so that the walls are
    /// not all there is to see, and its floor seen clear.
    fn room() -> Field {
        let (w, h) = ((3.0 / RES) as i16, (2.0 / RES) as i16);
        let mut occ = Vec::new();
        let mut free = Vec::new();
        for i in 0..w {
            for j in 0..h {
                let wall = i == 0 || j == 0 || i == w - 1 || j == h - 1;
                let pillar = (56..60).contains(&i) && (48..52).contains(&j);
                if wall || pillar {
                    occ.push([i, j]);
                } else {
                    free.push([i, j]);
                }
            }
        }
        let kf = Keyframe {
            id: 0,
            odom: Pose2::IDENTITY,
            t_start_ns: 0,
            t_end_ns: 0,
            res_m: RES,
            occ,
            free,
            n_frames: 1,
            span_rad: std::f64::consts::TAU,
            tall: Vec::new(),
            open: Vec::new(),
        };
        Field::build(&FieldConfig::default(), &[(Pose2::IDENTITY, &kf)], 0.5).expect("walls")
    }

    /// What a sensor 45° wide sees from `at` in the room: where eight rays first meet something,
    /// in the robot's frame, out to 2 m.
    fn look(field: &Field, at: Pose2) -> Vec<[f64; 2]> {
        let mut out = Vec::new();
        for k in 0..8 {
            let a = (-22.5f64 + 45.0 * (f64::from(k) + 0.5) / 8.0).to_radians();
            let mut r = 0.1;
            while r < 2.0 {
                let local = [r * a.cos(), r * a.sin()];
                let (i, j) = field.cell(at.apply(local));
                if field.index(i, j).is_some_and(|c| field.occ[c]) {
                    out.push(local);
                    break;
                }
                r += RES / 2.0;
            }
        }
        out
    }

    /// Walk the true robot round the room in a square while odometry reads the forward distance
    /// `long` times too long and drifts in heading. Returns the worst distance from the truth at
    /// the end of a side, for the filter and for plain odometry laid on the map from the same
    /// start, and the filter's last estimate.
    fn walk(long: f64, drift_rad_s: f64, cfg: MclConfig) -> (f64, f64, Estimate) {
        let field = room();
        let start = Pose2::new(0.6, 0.5, 0.0);
        let (mut truth, mut odom) = (start, start);
        let mut mcl = Mcl::new(cfg, start, 0.02, 0.02, 7);
        let dt = 1.0 / 15.0;
        let mut t_ns = 0u64;
        mcl.step(odom, t_ns);
        let (mut worst, mut worst_odom) = (0.0f64, 0.0f64);
        // Four sides and four corners: forward at 0.3 m/s, then a quarter turn on the spot.
        for leg in 0..8 {
            let (v, w, secs) = if leg % 2 == 0 {
                (0.3, 0.0, if leg % 4 == 0 { 6.0 } else { 3.0 })
            } else {
                (0.0, 0.8, std::f64::consts::FRAC_PI_2 / 0.8)
            };
            let steps = (secs / dt) as usize;
            for _ in 0..steps {
                truth = truth.compose(Pose2::new(v * dt, 0.0, w * dt));
                odom = odom.compose(Pose2::new(v * dt * long, 0.0, w * dt + drift_rad_s * dt));
                t_ns += (dt * 1e9) as u64;
                mcl.step(odom, t_ns);
                mcl.weigh(&field, &look(&field, truth));
            }
            if leg % 2 == 0 {
                worst = worst.max(mcl.estimate().pose.dist(truth));
                worst_odom = worst_odom.max(odom.dist(truth));
            }
        }
        (worst, worst_odom, mcl.estimate())
    }

    #[test]
    fn where_the_map_says_nothing_it_goes_where_odometry_goes() {
        let cfg = MclConfig {
            forward_scale: 0.9,
            ..MclConfig::default()
        };
        let mut mcl = Mcl::new(cfg, Pose2::IDENTITY, 0.0, 0.0, 1);
        mcl.step(Pose2::IDENTITY, 0);
        for k in 1..=100u64 {
            mcl.step(Pose2::new(0.01 * k as f64, 0.0, 0.0), k * 20_000_000);
        }
        let e = mcl.estimate();
        // A metre of odometry at 0.9: 0.9 m, give or take the guesses' own scales.
        assert!((e.pose.x - 0.9).abs() < 0.02, "x {}", e.pose.x);
        assert!(e.pose.y.abs() < 0.02 && e.pose.yaw.abs() < 0.02);
        assert!(
            e.spread_m > 0.03,
            "and it knows less than it did: {}",
            e.spread_m
        );
    }

    #[test]
    fn walls_take_up_an_odometry_that_reads_long_and_drifts() {
        // 10 % long and 2° a minute, softJ's figures on Dukki; told nothing of either.
        let (mcl, odometry, est) = walk(1.10, 2.0f64.to_radians() / 60.0, MclConfig::default());
        assert!(odometry > 0.15, "odometry alone is well out: {odometry}");
        assert!(mcl < 0.06, "the filter is not: {mcl}");
        assert!(
            (est.scale - 1.0 / 1.10).abs() < 0.03,
            "and it has measured the scale: {}",
            est.scale
        );
    }

    #[test]
    fn a_good_odometry_is_not_made_worse() {
        let (mcl, _, est) = walk(1.0, 0.0, MclConfig::default());
        assert!(mcl < 0.05, "{mcl}");
        assert!((est.scale - 1.0).abs() < 0.03, "{}", est.scale);
    }

    #[test]
    fn one_wrong_frame_does_not_commit_it() {
        let field = room();
        // Standing a metre from the far wall, shuffling a little on the spot so that every
        // frame counts as a new look.
        let mut truth = Pose2::new(2.0, 1.0, 0.3);
        let mut mcl = Mcl::new(MclConfig::default(), truth, 0.03, 0.03, 3);
        let mut t = 0u64;
        mcl.step(truth, t);
        let mut frame = |mcl: &mut Mcl, off_by: f64| {
            truth = truth.compose(Pose2::new(0.0, 0.0, 0.03));
            t += 66_000_000;
            mcl.step(truth, t);
            // What the walls look like from `off_by` further round, handed over as this frame.
            let seen = look(&field, Pose2::new(truth.x, truth.y, truth.yaw + off_by));
            assert!(seen.len() >= 6, "the wall is in view");
            mcl.weigh(&field, &seen);
            wrap(mcl.estimate().pose.yaw - truth.yaw)
        };
        let mut before = 0.0;
        for _ in 0..10 {
            before = frame(&mut mcl, 0.0);
        }
        // One frame that says the heading is 10° out.
        let shaken = frame(&mut mcl, 0.17);
        let mut after = 0.0;
        for _ in 0..10 {
            after = frame(&mut mcl, 0.0);
        }
        assert!(before.abs() < 0.02, "settled: {before}");
        assert!(
            (shaken - before).abs() < 0.05,
            "one frame moved it {}",
            shaken - before
        );
        assert!(after.abs() < 0.02, "and it came back: {after}");
    }

    #[test]
    fn an_anchor_moves_the_guesses_and_keeps_what_they_learnt_of_the_scale() {
        let mut mcl = Mcl::new(MclConfig::default(), Pose2::IDENTITY, 0.02, 0.02, 11);
        let scales: Vec<f64> = mcl.particles().iter().map(|p| p.scale).collect();
        mcl.anchor(Pose2::new(2.0, 1.0, 1.0), 0.03, 0.03);
        let e = mcl.estimate();
        assert!(
            e.pose.dist(Pose2::new(2.0, 1.0, 1.0)) < 0.01,
            "{:?}",
            e.pose
        );
        assert!(
            (e.spread_m - 0.03 * 2f64.sqrt()).abs() < 0.01,
            "{}",
            e.spread_m
        );
        let after: Vec<f64> = mcl.particles().iter().map(|p| p.scale).collect();
        assert_eq!(scales, after);
    }

    #[test]
    fn standing_still_the_same_look_is_not_counted_over_and_over() {
        let field = room();
        let at = Pose2::new(2.0, 1.0, 0.0);
        let mut mcl = Mcl::new(MclConfig::default(), at, 0.05, 0.05, 5);
        mcl.step(at, 0);
        let returns = look(&field, at);
        assert!(returns.len() >= 6, "the wall is in view");
        let mut used = 0;
        for k in 1..=80u64 {
            mcl.step(at, k * 66_000_000);
            if matches!(mcl.weigh(&field, &returns), Weighed::Used { .. }) {
                used += 1;
            }
        }
        assert_eq!(used, 10, "one frame in eight");
    }

    #[test]
    fn off_the_map_a_frame_says_nothing() {
        let field = room();
        let at = Pose2::new(1.0, 1.0, 0.0);
        let mut mcl = Mcl::new(MclConfig::default(), at, 0.02, 0.02, 9);
        mcl.step(at, 0);
        // Returns 6 to 7 m off, outside the field altogether.
        let far: Vec<[f64; 2]> = (0..8).map(|k| [6.0 + 0.1 * f64::from(k), 0.0]).collect();
        assert_eq!(mcl.weigh(&field, &far), Weighed::Nothing);
        assert_eq!(mcl.weigh(&field, &far[..2]), Weighed::Nothing);
    }
}
