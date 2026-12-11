//! The duck's words: a client of `sayd`, for a robot that speaks (`--speak`).
//!
//! The brain raises a remark; this asks `sayd` for one of that occasion's phrases
//! (`say.remark`) and keeps track of when speech is coming out, which the tick loop needs for
//! three things. While `sayd` talks it moves the beak, so `autod` leaves the beak alone; the
//! quacks wait, since two sounds at once is noise; and what the microphone hears is the duck.
//!
//! **Nothing here may hold up a tick.** The socket is non-blocking in both directions, a
//! `sayd` that is not there is looked for again every few seconds, and every failure is the
//! same failure: the duck says nothing this time.

use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// How often a `sayd` that is not answering is looked for.
const RETRY: Duration = Duration::from_secs(5);
/// From asking until `sayd` says what became of it, speech is taken to be on its way. It is
/// also how long a sentence that had to be made, and was made too late to say, keeps the
/// quacks waiting: `sayd` gives up on one after three seconds.
const PENDING: Duration = Duration::from_secs(4);
/// Kept quiet after the sound should have ended: the player and ALSA run a little behind.
const TAIL: Duration = Duration::from_millis(300);

pub struct Voice {
    socket: PathBuf,
    stream: Option<UnixStream>,
    tried: Option<Instant>,
    /// Bytes read and not yet a whole line.
    partial: Vec<u8>,
    /// Speech is coming out, or about to, until then.
    until: Option<Instant>,
    next_id: u64,
}

impl Voice {
    pub fn new(socket: PathBuf) -> Self {
        Self {
            socket,
            stream: None,
            tried: None,
            partial: Vec::new(),
            until: None,
            next_id: 1,
        }
    }

    fn connect(&mut self, now: Instant) -> Option<&mut UnixStream> {
        if self.stream.is_none() {
            if self.tried.is_some_and(|at| now.duration_since(at) < RETRY) {
                return None;
            }
            self.tried = Some(now);
            match UnixStream::connect(&self.socket).and_then(|s| {
                s.set_nonblocking(true)?;
                Ok(s)
            }) {
                Ok(stream) => {
                    tracing::info!(socket = %self.socket.display(), "sayd is there — the duck has words");
                    self.partial.clear();
                    self.stream = Some(stream);
                }
                Err(e) => {
                    tracing::debug!(error = %e, socket = %self.socket.display(), "no sayd");
                    return None;
                }
            }
        }
        self.stream.as_mut()
    }

    /// Ask for one of `occasion`'s phrases. Whether it is said is `sayd`'s to decide.
    pub fn remark(&mut self, occasion: &str, now: Instant) {
        self.remark_about(occasion, None, now);
    }

    /// Ask for one of `occasion`'s phrases about `thing` (the dog the camera sees): `sayd` picks
    /// from the thing's own phrases where it has some, and puts its name into a general one
    /// where it has none.
    pub fn remark_about(&mut self, occasion: &str, thing: Option<&str>, now: Instant) {
        let id = self.next_id;
        self.next_id += 1;
        let Some(stream) = self.connect(now) else {
            return;
        };
        let mut params = serde_json::json!({ "occasion": occasion });
        if let Some(thing) = thing {
            params["with"] = serde_json::json!({ "thing": thing });
        }
        let line = format!(
            "{}\n",
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "say.remark",
                "params": params,
            })
        );
        match stream.write_all(line.as_bytes()) {
            Ok(()) => {
                tracing::info!(occasion, thing, "a word to say");
                self.until = Some(now + PENDING);
            }
            Err(e) => {
                tracing::debug!(error = %e, "sayd went away");
                self.stream = None;
            }
        }
    }

    /// Read what `sayd` has said since the last tick. Call every tick.
    pub fn poll(&mut self, now: Instant) {
        let Some(stream) = self.stream.as_mut() else {
            return;
        };
        let mut buffer = [0u8; 1024];
        loop {
            match stream.read(&mut buffer) {
                Ok(0) => {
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
    }

    fn heard(&mut self, message: &serde_json::Value, now: Instant) {
        match message.get("method").and_then(|m| m.as_str()) {
            Some("say.started") => {
                let seconds = message
                    .pointer("/params/duration_s")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(0.0)
                    .clamp(0.0, 60.0);
                self.until = Some(now + Duration::from_secs_f64(seconds) + TAIL);
            }
            Some("say.done") => self.until = Some(now + TAIL),
            Some(_) => {}
            // An answer to a request: only one that says nothing will be said changes anything.
            None => {
                let state = message.pointer("/result/state").and_then(|s| s.as_str());
                if message.get("error").is_some() {
                    tracing::debug!(%message, "sayd refused");
                    self.until = None;
                } else if state == Some("busy") {
                    // Somebody else's words are coming out; `say.started` told us about those,
                    // or they started before we connected and `say.done` will end them.
                    self.until = self.until.map(|u| u.min(now + PENDING));
                }
            }
        }
    }

    /// Speech is coming out, or was asked for and may be about to.
    pub fn speaking(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::os::unix::net::UnixListener;

    fn socket(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("autod-voice-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("say.sock")
    }

    #[test]
    fn a_remark_is_asked_for_and_speech_is_followed_to_its_end() {
        let path = socket("follow");
        let listener = UnixListener::bind(&path).unwrap();
        let mut voice = Voice::new(path);
        let t0 = Instant::now();
        assert!(!voice.speaking(t0));

        voice.remark("edge", t0);
        let (mut sayd, _) = listener.accept().unwrap();
        let mut asked = String::new();
        BufReader::new(sayd.try_clone().unwrap())
            .read_line(&mut asked)
            .unwrap();
        let asked: serde_json::Value = serde_json::from_str(&asked).unwrap();
        assert_eq!(asked["method"], "say.remark");
        assert_eq!(asked["params"]["occasion"], "edge");
        // Asked: on its way, as far as the tick loop is concerned.
        assert!(voice.speaking(t0 + Duration::from_secs(1)));

        sayd.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"state\":\"speaking\",\"text\":\"Whoa.\"}}\n").unwrap();
        sayd.write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"say.started\",\"params\":{\"text\":\"Whoa.\",\"duration_s\":0.8}}\n").unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let t1 = t0 + Duration::from_millis(100);
        voice.poll(t1);
        assert!(voice.speaking(t1 + Duration::from_millis(1000)));
        assert!(!voice.speaking(t1 + Duration::from_millis(1200)));

        // Half a line is not acted on until the rest arrives.
        sayd.write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"say.do")
            .unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let t2 = t1 + Duration::from_millis(500);
        voice.poll(t2);
        assert!(voice.speaking(t2 + Duration::from_millis(400)));
        sayd.write_all(b"ne\",\"params\":{\"text\":\"Whoa.\"}}\n")
            .unwrap();
        std::thread::sleep(Duration::from_millis(50));
        voice.poll(t2);
        assert!(!voice.speaking(t2 + Duration::from_millis(400)));
    }

    #[test]
    fn a_remark_about_a_thing_names_it() {
        let path = socket("about");
        let listener = UnixListener::bind(&path).unwrap();
        let mut voice = Voice::new(path);
        voice.remark_about("saw", Some("potted plant"), Instant::now());
        let (sayd, _) = listener.accept().unwrap();
        let mut asked = String::new();
        BufReader::new(sayd).read_line(&mut asked).unwrap();
        let asked: serde_json::Value = serde_json::from_str(&asked).unwrap();
        assert_eq!(asked["params"]["occasion"], "saw");
        assert_eq!(asked["params"]["with"]["thing"], "potted plant");
    }

    #[test]
    fn no_sayd_is_no_words_and_no_wait() {
        let mut voice = Voice::new(socket("absent"));
        let t0 = Instant::now();
        voice.remark("hello", t0);
        voice.poll(t0);
        assert!(!voice.speaking(t0));
        // Not looked for again at once.
        assert!(voice.connect(t0 + Duration::from_secs(1)).is_none());
    }

    #[test]
    fn a_refusal_ends_the_wait() {
        let path = socket("refused");
        let listener = UnixListener::bind(&path).unwrap();
        let mut voice = Voice::new(path);
        let t0 = Instant::now();
        voice.remark("nonsense", t0);
        let (mut sayd, _) = listener.accept().unwrap();
        sayd.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":-32602,\"message\":\"no phrases\"}}\n").unwrap();
        std::thread::sleep(Duration::from_millis(50));
        voice.poll(t0);
        assert!(!voice.speaking(t0));
    }
}
