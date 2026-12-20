//! What the duck sees, for a robot that says so (`--see`): a client of `mediad`'s detector.
//!
//! `mediad` is asked to look through the camera a couple of times a second with its `things`
//! detector (`media.detect`) and answers each look with what it found. A thing found in two
//! looks running is taken as there, and [`Sight::notice`] hands the tick loop one thing to have
//! a word about: the one it has gone longest without mentioning, and none it mentioned a moment
//! ago. `sayd` has the words (`say.remark` with occasion `saw` and the thing's name).
//!
//! **Nothing here may hold up a tick.** The socket is non-blocking in both directions, a
//! `mediad` that is not there is looked for again every few seconds, and every failure is the
//! same failure: the duck sees nothing for now. The connection lasts as long as a session on
//! its own does, so `mediad` looks only while somebody wants to know.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use duck_ipc_proto as proto;

/// How often a `mediad` that is not answering is looked for.
const RETRY: Duration = Duration::from_secs(5);
/// Two looks further apart than this are not two looks running, and a look older than this is
/// not what is in front of the duck now.
const STALE: Duration = Duration::from_millis(1500);
/// A line that long without its end is not `mediad` talking.
const LINE_MAX: usize = 256 * 1024;

/// When a thing is taken as seen, and how often it is spoken of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Looks a second asked of `mediad`.
    pub hz: f64,
    /// The least score a finding needs to count.
    pub min_score: f32,
    /// Looks running a thing must be found in before it is taken as there.
    pub looks: u32,
    /// The least time before the same thing is spoken of again, seconds.
    pub again_s: f64,
    /// The least time between two remarks on what is seen, and after any other remark, seconds.
    pub gap_s: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            hz: 2.0,
            min_score: 0.5,
            looks: 2,
            again_s: 45.0,
            gap_s: 8.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Known {
    /// The look it was last found in, by number.
    look: u64,
    /// Looks running it has been found in, that one included.
    streak: u32,
    score: f32,
    said: Option<Instant>,
}

/// Which things are there, and which is due a word. No socket in it: this is what the tests
/// drive.
#[derive(Debug)]
pub struct Noticer {
    options: Options,
    known: HashMap<String, Known>,
    look: u64,
    looked: Option<Instant>,
    /// When anything was last said, by this or by anybody the tick loop told us of.
    spoke: Option<Instant>,
}

impl Noticer {
    pub fn new(options: Options) -> Self {
        Self {
            options,
            known: HashMap::new(),
            look: 0,
            looked: None,
            spoke: None,
        }
    }

    /// One look's findings, `(label, score)` each.
    pub fn looked<'a>(&mut self, found: impl IntoIterator<Item = (&'a str, f32)>, now: Instant) {
        let running = self
            .looked
            .is_some_and(|before| now.duration_since(before) <= STALE);
        let before = self.look;
        self.look += 1;
        self.looked = Some(now);
        for (label, score) in found {
            if score < self.options.min_score {
                continue;
            }
            let known = self.known.entry(label.to_owned()).or_insert(Known {
                look: 0,
                streak: 0,
                score,
                said: None,
            });
            if known.look == self.look {
                // A second one of the same kind in this look.
                known.score = known.score.max(score);
                continue;
            }
            known.streak = if running && known.look == before && before > 0 {
                known.streak + 1
            } else {
                1
            };
            known.look = self.look;
            known.score = score;
        }
    }

    /// Something else was said just now: what is seen waits its turn.
    pub fn spoke(&mut self, now: Instant) {
        self.spoke = Some(now);
    }

    /// `label` has just been spoken of by somebody else (the brain greeted it): it is not due
    /// a word of its own for a while.
    pub fn mentioned(&mut self, label: &str, now: Instant) {
        let score = self.options.min_score;
        self.known
            .entry(label.to_owned())
            .or_insert(Known {
                look: 0,
                streak: 0,
                score,
                said: None,
            })
            .said = Some(now);
        self.spoke = Some(now);
    }

    /// The thing to have a word about now, if there is one. Asking is taking: it is marked as
    /// spoken of.
    pub fn notice(&mut self, now: Instant) -> Option<String> {
        let gap = Duration::from_secs_f64(self.options.gap_s.max(0.0));
        let again = Duration::from_secs_f64(self.options.again_s.max(0.0));
        if self.spoke.is_some_and(|at| now.duration_since(at) < gap) {
            return None;
        }
        if !self
            .looked
            .is_some_and(|at| now.duration_since(at) <= STALE)
        {
            return None;
        }
        let (look, looks) = (self.look, self.options.looks.max(1));
        let (label, known) = self
            .known
            .iter_mut()
            .filter(|(_, k)| k.look == look && k.streak >= looks)
            .filter(|(_, k)| k.said.is_none_or(|at| now.duration_since(at) >= again))
            // Never spoken of first, then the longest unspoken of; between equals the surer, and
            // the name so that the choice does not hang on the map's order.
            .min_by(|(an, a), (bn, b)| {
                a.said
                    .cmp(&b.said)
                    .then(b.score.total_cmp(&a.score))
                    .then(an.cmp(bn))
            })?;
        known.said = Some(now);
        self.spoke = Some(now);
        Some(label.clone())
    }
}

pub struct Sight {
    socket: PathBuf,
    stream: Option<UnixStream>,
    tried: Option<Instant>,
    /// Bytes read and not yet a whole line.
    partial: Vec<u8>,
    noticer: Noticer,
    /// The detectors `mediad` said it could not run, told once.
    missing_told: bool,
    /// The looks not yet handed to [`crate::things`], oldest first: when each was heard, and
    /// what it found with a score that counts.
    looks: Vec<(Instant, Vec<crate::things::Sighting>)>,
}

/// Looks kept for whoever places them; they are taken every tick, so this is never reached
/// while anybody is taking.
const LOOKS_KEPT: usize = 8;

impl Sight {
    pub fn new(socket: PathBuf, options: Options) -> Self {
        Self {
            socket,
            stream: None,
            tried: None,
            partial: Vec::new(),
            noticer: Noticer::new(options),
            missing_told: false,
            looks: Vec::new(),
        }
    }

    fn connect(&mut self, now: Instant) {
        if self.stream.is_some() || self.tried.is_some_and(|at| now.duration_since(at) < RETRY) {
            return;
        }
        self.tried = Some(now);
        let hz = self.noticer.options.hz.clamp(0.2, 10.0);
        let ask = format!(
            "{}\n",
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "media.detect",
                "params": { "detectors": ["things"], "search_hz": hz, "track_hz": hz },
            })
        );
        // The request is a hundred bytes into an empty socket buffer: written before the socket
        // is made non-blocking, it cannot wait and cannot be cut short.
        match UnixStream::connect(&self.socket).and_then(|mut s| {
            s.write_all(ask.as_bytes())?;
            s.set_nonblocking(true)?;
            Ok(s)
        }) {
            Ok(stream) => {
                tracing::info!(socket = %self.socket.display(), hz, "mediad is there — the duck is looking");
                self.partial.clear();
                self.stream = Some(stream);
            }
            Err(e) => tracing::debug!(error = %e, socket = %self.socket.display(), "no mediad"),
        }
    }

    /// Read what `mediad` has seen since the last tick. Call every tick.
    pub fn poll(&mut self, now: Instant) {
        self.connect(now);
        let Some(stream) = self.stream.as_mut() else {
            return;
        };
        let mut buffer = [0u8; 4096];
        loop {
            match stream.read(&mut buffer) {
                Ok(0) => {
                    tracing::info!("mediad went away — the duck sees nothing for now");
                    self.stream = None;
                    break;
                }
                Ok(n) => self.partial.extend_from_slice(&buffer[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => {
                    self.stream = None;
                    break;
                }
            }
        }
        while let Some(end) = self.partial.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.partial.drain(..=end).collect();
            if let Ok(message) = serde_json::from_slice::<serde_json::Value>(&line) {
                self.heard(&message, now);
            }
        }
        if self.partial.len() > LINE_MAX {
            self.partial.clear();
            self.stream = None;
        }
    }

    fn heard(&mut self, message: &serde_json::Value, now: Instant) {
        if let Some(error) = message.get("error") {
            tracing::warn!(%error, "mediad will not look for things — the duck sees nothing");
            return;
        }
        if message.get("method").and_then(|m| m.as_str()) != Some("media.detected") {
            return;
        }
        let params = &message["params"];
        if let Some(missing) = params.get("missing").and_then(|m| m.as_array())
            && !missing.is_empty()
            && !self.missing_told
        {
            self.missing_told = true;
            tracing::warn!(?missing, "mediad has no such detector running");
        }
        let found = params
            .get("objects")
            .and_then(|o| o.as_array())
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter_map(|o| Some((o.get("label")?.as_str()?, o.get("score")?.as_f64()? as f32)));
        self.noticer.looked(found, now);
        // The same look with where each thing is in the picture, for a duck that remembers.
        let min_score = self.noticer.options.min_score;
        let placed = serde_json::from_value::<proto::ObjectsSeen>(params.clone())
            .map(|seen| seen.objects)
            .unwrap_or_default()
            .into_iter()
            .filter(|o| o.score >= min_score)
            .map(|o| crate::things::Sighting {
                label: o.label,
                score: o.score,
                ray: o.ray,
                foot_ray: o.foot_ray,
                clipped: o.clipped,
            })
            .collect();
        if self.looks.len() == LOOKS_KEPT {
            self.looks.remove(0);
        }
        self.looks.push((now, placed));
    }

    /// The looks heard since this was last called, oldest first.
    pub fn take_looks(&mut self) -> Vec<(Instant, Vec<crate::things::Sighting>)> {
        std::mem::take(&mut self.looks)
    }

    /// Something else was said just now.
    pub fn mentioned(&mut self, label: &str, now: Instant) {
        self.noticer.mentioned(label, now);
    }

    pub fn spoke(&mut self, now: Instant) {
        self.noticer.spoke(now);
    }

    /// The thing to have a word about now, if there is one.
    pub fn notice(&mut self, now: Instant) -> Option<String> {
        self.noticer.notice(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::os::unix::net::UnixListener;

    fn secs(t0: Instant, s: f64) -> Instant {
        t0 + Duration::from_secs_f64(s)
    }

    #[test]
    fn a_thing_is_spoken_of_after_two_looks_running_and_not_again_for_a_while() {
        let mut n = Noticer::new(Options::default());
        let t0 = Instant::now();
        n.looked([("dog", 0.7)], t0);
        assert_eq!(n.notice(t0), None, "one look is not enough");
        n.looked([("dog", 0.6)], secs(t0, 0.5));
        assert_eq!(n.notice(secs(t0, 0.5)).as_deref(), Some("dog"));
        // Still there, look after look: not a word until `again_s` has gone by.
        let mut said = Vec::new();
        for i in 2..200 {
            let t = secs(t0, f64::from(i) * 0.5);
            n.looked([("dog", 0.6)], t);
            if n.notice(t).is_some() {
                said.push(f64::from(i) * 0.5);
            }
        }
        assert_eq!(said, [45.5, 90.5]);
    }

    /// Somebody the brain has just greeted is not also remarked on as something seen: not at
    /// once, and not until the same thing may be spoken of again.
    #[test]
    fn whoever_was_just_greeted_is_not_also_remarked_on() {
        let mut n = Noticer::new(Options::default());
        let t0 = Instant::now();
        n.mentioned("person", t0);
        let mut said = Vec::new();
        for i in 0..120 {
            let t = secs(t0, f64::from(i) * 0.5);
            n.looked([("person", 0.8)], t);
            if n.notice(t).is_some() {
                said.push(f64::from(i) * 0.5);
            }
        }
        assert_eq!(said, [45.0]);
    }

    #[test]
    fn a_weak_or_a_passing_finding_is_not_spoken_of() {
        let mut n = Noticer::new(Options::default());
        let t0 = Instant::now();
        // Below the score, however often.
        for i in 0..6 {
            n.looked([("bird", 0.45)], secs(t0, f64::from(i) * 0.5));
            assert_eq!(n.notice(secs(t0, f64::from(i) * 0.5)), None);
        }
        // Found, missed, found: never two looks running.
        n.looked([("sports ball", 0.8)], secs(t0, 3.0));
        n.looked([], secs(t0, 3.5));
        n.looked([("sports ball", 0.8)], secs(t0, 4.0));
        assert_eq!(n.notice(secs(t0, 4.0)), None);
        // Two looks, with a pause between them in which `mediad` was not looking.
        n.looked([("sports ball", 0.8)], secs(t0, 9.0));
        assert_eq!(n.notice(secs(t0, 9.0)), None);
        n.looked([("sports ball", 0.8)], secs(t0, 9.5));
        assert_eq!(n.notice(secs(t0, 9.5)).as_deref(), Some("sports ball"));
    }

    #[test]
    fn remarks_keep_their_distance_and_take_turns() {
        let mut n = Noticer::new(Options::default());
        let t0 = Instant::now();
        let both = [("person", 0.9), ("potted plant", 0.6), ("person", 0.7)];
        n.looked(both, t0);
        n.looked(both, secs(t0, 0.5));
        // Neither spoken of yet: the surer first.
        assert_eq!(n.notice(secs(t0, 0.5)).as_deref(), Some("person"));
        // The other waits out the gap, then has its turn.
        let mut said = Vec::new();
        for i in 2..40 {
            let t = secs(t0, f64::from(i) * 0.5);
            n.looked(both, t);
            if let Some(thing) = n.notice(t) {
                said.push((f64::from(i) * 0.5, thing));
            }
        }
        assert_eq!(said, [(8.5, "potted plant".to_owned())]);
        // Somebody else's remark holds what is seen back as well.
        let t = secs(t0, 60.0);
        n.looked(both, t);
        n.looked(both, secs(t0, 60.5));
        n.spoke(secs(t0, 60.5));
        assert_eq!(n.notice(secs(t0, 61.0)), None);
        n.looked(both, secs(t0, 68.0));
        n.looked(both, secs(t0, 68.5));
        assert_eq!(n.notice(secs(t0, 68.5)).as_deref(), Some("person"));
    }

    #[test]
    fn a_look_that_is_old_is_not_what_is_there_now() {
        let mut n = Noticer::new(Options::default());
        let t0 = Instant::now();
        n.looked([("cat", 0.8)], t0);
        n.looked([("cat", 0.8)], secs(t0, 0.5));
        // `mediad` stopped answering before the duck got a word in.
        assert_eq!(n.notice(secs(t0, 5.0)), None);
    }

    fn socket(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("autod-sight-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("media.sock")
    }

    #[test]
    fn mediad_is_asked_to_look_and_its_looks_are_read() {
        let path = socket("looks");
        let listener = UnixListener::bind(&path).unwrap();
        let mut sight = Sight::new(path, Options::default());
        let t0 = Instant::now();
        sight.poll(t0);
        let (mut mediad, _) = listener.accept().unwrap();
        let mut asked = String::new();
        BufReader::new(mediad.try_clone().unwrap())
            .read_line(&mut asked)
            .unwrap();
        let asked: serde_json::Value = serde_json::from_str(&asked).unwrap();
        assert_eq!(asked["method"], "media.detect");
        assert_eq!(asked["params"]["detectors"][0], "things");
        assert_eq!(asked["params"]["search_hz"], 2.0);
        assert_eq!(asked["params"]["track_hz"], 2.0);

        let look = |score: f64| {
            format!(
                "{}\n",
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "method": "media.detected",
                    "params": {
                        "objects": [{ "label": "dog", "score": score, "box_px": [0, 0, 10, 10] }],
                        "frame": [1280, 720], "hz": 2.0, "took_ms": 10.0,
                    },
                })
            )
        };
        // The subscription's answer, one whole look, and half of the next.
        let second = look(0.7);
        let (head, tail) = second.split_at(40);
        mediad
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n")
            .unwrap();
        mediad.write_all(look(0.8).as_bytes()).unwrap();
        mediad.write_all(head.as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        sight.poll(t0);
        assert_eq!(sight.notice(t0), None);
        mediad.write_all(tail.as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let t1 = secs(t0, 0.5);
        sight.poll(t1);
        assert_eq!(sight.notice(t1).as_deref(), Some("dog"));

        // `mediad` gone: nothing seen, and looked for again later, not at once.
        drop(mediad);
        drop(listener);
        std::thread::sleep(Duration::from_millis(50));
        sight.poll(secs(t0, 1.0));
        assert!(sight.stream.is_none());
        sight.poll(secs(t0, 2.0));
        assert!(sight.stream.is_none());
    }

    #[test]
    fn no_mediad_is_nothing_seen_and_no_wait() {
        let mut sight = Sight::new(socket("absent"), Options::default());
        let t0 = Instant::now();
        sight.poll(t0);
        assert_eq!(sight.notice(t0), None);
    }

    #[test]
    fn each_look_is_kept_with_where_its_things_are_in_the_picture() {
        let mut sight = Sight::new(PathBuf::from("/nonexistent"), Options::default());
        let t0 = Instant::now();
        let look = serde_json::json!({
            "jsonrpc": "2.0", "method": "media.detected",
            "params": {
                "objects": [
                    { "label": "dog", "score": 0.8, "box_px": [100.0, 200.0, 300.0, 500.0],
                      "ray": [-0.2, 0.1], "foot_ray": [-0.2, 0.3] },
                    { "label": "person", "score": 0.9, "box_px": [600.0, 0.0, 900.0, 720.0],
                      "ray": [0.3, 0.0], "foot_ray": [0.3, 0.33], "clipped": true },
                    // Below the score that counts: not kept.
                    { "label": "cup", "score": 0.3, "box_px": [0.0, 0.0, 10.0, 10.0],
                      "ray": [0.0, 0.0], "foot_ray": [0.0, 0.0] },
                ],
                "frame": [1280, 720], "hz": 2.0, "took_ms": 10.0,
            },
        });
        sight.heard(&look, t0);
        let looks = sight.take_looks();
        assert_eq!(looks.len(), 1);
        let (at, found) = &looks[0];
        assert_eq!(*at, t0);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].label, "dog");
        assert_eq!(found[0].foot_ray, [-0.2, 0.3]);
        assert!(!found[0].clipped && found[1].clipped);
        // Taken once; and never more than a few kept for a taker that does not come.
        assert!(sight.take_looks().is_empty());
        for _ in 0..20 {
            sight.heard(&look, t0);
        }
        assert_eq!(sight.take_looks().len(), LOOKS_KEPT);
    }
}
