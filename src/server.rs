// The OpenAI-compatible HTTP server. One thread owns the engine and lets it work on as many answers at once as it has slots; every
// connection has its own thread that reads the request, builds the prompt, passes the answer on as it is written and keeps the books.
use crate::board::{self, Board, Card};
use crate::grammar::{Begun, Rules, Words};
use crate::json::{q, J};
use crate::picture::Album;
use crate::prompt::{self, Answer, Memory, Piece, Start};
use crate::run::{Ask, End, Engine, Listener, Penalty, Sampling, Stats, Totals, Why};
use crate::source::Sources;
use crate::tok::{Tokenizer, EOS, THINK, THINK_END};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_BODY: usize = 256 << 20;
const MAX_CONNECTIONS: usize = 64;
/// How long a connection may stay open without a request.
const KEPT_OPEN: Duration = Duration::from_secs(120);
/// A request has to come in one go: from its first byte on its head has this long, and its body as long again and a second more for every 100 KB.
const AT_ONCE: Duration = if cfg!(test) { Duration::from_secs(1) } else { Duration::from_secs(30) };

/// A connection that has been silent for so long may be closed for another one. Shorter, it is probably just sending its request.
const SILENT: Duration = if cfg!(test) { Duration::from_millis(300) } else { Duration::from_secs(2) };

/// What the connections know about the engine, and what has been counted since the start.
#[derive(Default)]
struct Shared {
    name: String, // the model's, with its quantization
    hosts: Vec<String>, // names besides this PC's own that requests may carry
    ready: OnceLock<Ready>, // once the model is loaded
    words: OnceLock<Arc<Words>>,
    memory: Memory,
    as_sent: AtomicBool, // thoughts that a client leaves out stay out
    album: Album,
    sources: Sources,
    connections: AtomicUsize,
    silent: Mutex<VecDeque<(Arc<TcpStream>, Instant)>>, // those of them that are not being answered: no request yet, or not all of it. Longest first
    serial: AtomicU64,
    active: AtomicUsize, // requests
    waiting: AtomicUsize, // those of them for which no slot is free
    tokens: AtomicU64, // written, up to this moment; the others grow when a prompt is read or an answer done
    read_tokens: AtomicU64,
    read_us: AtomicU64,
    cached: AtomicU64,
    wrote_tokens: AtomicU64,
    wrote_us: AtomicU64,
    longest: AtomicU64,
    just_read: AtomicU64,
    just_wrote: AtomicU64,
    last: Mutex<Option<String>>,
    engine: Mutex<(Stats, Totals)>, // as it was after its last step
    answers: AtomicU64, // whose prompt was read
    board: Option<Board>, // None: no dashboard
}
struct Ready { tk: Arc<Tokenizer>, ctx: usize, /// pictures may be sent
    sees: bool, places: Vec<Place>, /// on the main card, on the helper, in all
    experts: [AtomicUsize; 3] }
/// A slot as /slots shows it: the answer it is working on, or its last one.
#[derive(Default)]
struct Place { phase: AtomicUsize, task: AtomicU64, prompt: AtomicUsize, cached: AtomicUsize, written: AtomicUsize }
const IDLE: usize = 0;
const READING: usize = 1;
const WRITING: usize = 2;
const NOWHERE: usize = usize::MAX;
impl Shared {
    /// Closes the connection that has kept a place for nothing the longest. False: all of them are being answered, or about to be.
    fn make_room(&self) -> bool {
        let mut all = self.silent.lock().unwrap();
        if all.front().is_none_or(|s| s.1.elapsed() < SILENT) { return false; }
        let _ = all.pop_front().unwrap().0.shutdown(Shutdown::Both);
        true
    }
    fn ctx(&self) -> usize { self.ready.get().map_or(0, |r| r.ctx) }
    fn sees(&self) -> bool { self.ready.get().is_some_and(|r| r.sees) }
    fn places(&self) -> &[Place] { self.ready.get().map_or(&[], |r| &r.places) }
    fn count(&self, phase: usize) -> usize { self.places().iter().filter(|p| p.phase.load(SeqCst) == phase).count() }
    fn model(&self) -> String {
        let ctx = self.ctx();
        format!("{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"redchonk\",\"context_length\":{ctx},\"max_model_len\":{ctx},\"meta\":{{\"n_ctx\":{ctx}}},\"architecture\":{{\"input_modalities\":[\"text\"{}],\"output_modalities\":[\"text\"]}}}}", q(&self.name), if self.sees() { ",\"image\"" } else { "" })
    }
    /// In llama.cpp's form.
    fn slots(&self) -> String {
        let one = |(i, p): (usize, &Place)| {
            // read while the engine's thread may be putting the next prompt here: a moment's mixture must not wrap around
            let (phase, prompt, cached) = (p.phase.load(SeqCst), p.prompt.load(SeqCst), p.cached.load(SeqCst));
            format!("{{\"id\":{i},\"id_task\":{},\"n_ctx\":{},\"is_processing\":{},\"n_prompt_tokens\":{prompt},\"n_prompt_tokens_processed\":{},\"n_prompt_tokens_cache\":{cached},\"next_token\":[{{\"has_next_token\":{},\"n_decoded\":{}}}]}}",
                p.task.load(SeqCst), self.ctx(), phase != IDLE, if phase == READING { 0 } else { prompt.saturating_sub(cached) }, phase != IDLE, p.written.load(SeqCst))
        };
        format!("[{}]", self.places().iter().enumerate().map(one).collect::<Vec<_>>().join(","))
    }
    /// Prometheus text, under llama.cpp's names what it has too: whoever watches turns the differences into rates.
    fn metrics(&self) -> String {
        let (s, all) = *self.engine.lock().unwrap();
        let (n, secs) = (|c: &AtomicU64| c.load(SeqCst).to_string(), |c: &AtomicU64| format!("{:.3}", c.load(SeqCst) as f64 / 1e6));
        [("prompt_tokens_total", "counter", "Prompt tokens processed.", n(&self.read_tokens)), ("prompt_seconds_total", "counter", "Seconds spent processing prompts.", secs(&self.read_us)),
            ("tokens_predicted_total", "counter", "Tokens generated.", n(&self.wrote_tokens)), ("tokens_predicted_seconds_total", "counter", "Seconds spent generating.", secs(&self.wrote_us)),
            ("prompt_tokens_cached_total", "counter", "Prompt tokens served from cache.", n(&self.cached)), ("n_tokens_max", "counter", "Longest conversation so far.", n(&self.longest)),
            ("spec_decode_num_draft_tokens_total", "counter", "Tokens guessed ahead.", s.guesses.to_string()), ("spec_decode_num_accepted_tokens_total", "counter", "Guessed tokens that came true.", s.right.to_string()),
            ("requests_processing", "gauge", "Requests in a slot.", (self.count(READING) + self.count(WRITING)).to_string()), ("requests_deferred", "gauge", "Requests waiting for a slot.", self.waiting.load(SeqCst).to_string())]
            .iter().map(|(name, kind, help, v)| format!("# HELP llamacpp:{name} {help}\n# TYPE llamacpp:{name} {kind}\nllamacpp:{name} {v}\n")).collect::<String>() + &Self::own_metrics(&s, &all)
    }
    /// For programs that watch the server, in the form that Strata has: whether it works, on what, and how long the last request was.
    fn status(&self) -> String {
        let busy = self.active.load(SeqCst) > 0;
        let phase = match (busy, self.count(WRITING)) { (_, 1..) => "decode", (true, _) => "prefill", _ => "idle" };
        format!("{{\"busy\":{busy},\"queued\":{},\"phase\":\"{phase}\",\"prompt_tokens\":{},\"generated\":{},\"model\":{}}}", self.waiting.load(SeqCst), self.just_read.load(SeqCst), self.just_wrote.load(SeqCst), q(&self.name))
    }
    /// What the dashboard asks for: counters since the start, and how it is now. No text.
    fn dashboard(&self, b: &Board) -> String {
        let (s, all) = *self.engine.lock().unwrap();
        let (n, secs) = (|c: &AtomicU64| c.load(SeqCst), |c: &AtomicU64| c.load(SeqCst) as f64 / 1e6);
        let slot = |p: &Place| format!("{{\"phase\":\"{}\",\"prompt\":{},\"written\":{}}}", ["idle", "reading", "writing"][p.phase.load(SeqCst)], p.prompt.load(SeqCst), p.written.load(SeqCst));
        format!("{{\"now\":{:.3},\"version\":\"{}\",\"model\":{},\"state\":\"{}\",\"ctx\":{},\"sees\":{},\"waiting\":{},\"slots\":[{}],\"experts\":{:?},\"used\":{:?},\"moved\":{:?},\"links\":{:?},\"guesses\":{:?},\"places\":{:?},\"stored\":{},\"last\":{},\
            \"totals\":{{\"tokens\":{},\"read\":{},\"read_s\":{:.3},\"cached\":{},\"wrote\":{},\"write_s\":{:.3},\"longest\":{},\"requests\":{}}}{}}}",
            now(), crate::VERSION, q(&self.name), if self.ctx() > 0 { "ok" } else { "loading" }, self.ctx(), self.sees(), self.waiting.load(SeqCst), self.places().iter().map(slot).collect::<Vec<_>>().join(","),
            [0, 1, 2].map(|i| self.ready.get().map_or(0, |r| r.experts[i].load(SeqCst))), [s.lookups - s.helper - s.cold, s.helper, s.cold], [all.swaps, all.lent], all.links, [s.right, s.guesses], all.places,
            if b.keeps() { format!("{:?}", [all.stored.0, all.stored.1]) } else { "null".into() }, self.last.lock().unwrap().as_deref().unwrap_or("null"),
            n(&self.tokens), n(&self.read_tokens), secs(&self.read_us), n(&self.cached), n(&self.wrote_tokens), secs(&self.wrote_us), n(&self.longest), n(&self.answers), b.json())
    }
    /// One more point of its graphs, in the order that `points` in board.html knows.
    fn point(&self, b: &Board) {
        let (s, all) = *self.engine.lock().unwrap();
        let [main, helper] = all.links;
        b.point(now(), &[self.tokens.load(SeqCst), main[0], main[1], helper[0], helper[1], all.swaps, all.lent, s.right, s.guesses]);
    }
    /// What llama.cpp has no names for, each number with its labels.
    fn own_metrics(s: &Stats, all: &Totals) -> String {
        let place = |which: usize| all.places.iter().enumerate().map(|(i, x)| (format!("position=\"{}\"", i + 1), x[which])).collect::<Vec<_>>();
        let named = |x: &[(&str, u64)]| x.iter().map(|(l, n)| (l.to_string(), *n)).collect::<Vec<_>>();
        let [main, helper] = all.links;
        [("guesses_tried_total", "Guesses by their place in the line, without those behind a wrong one.", place(0)), ("guesses_right_total", "Those of them that came true.", place(1)),
            ("experts_used_total", "Experts asked for while writing, by who calculated them.", named(&[("by=\"main\"", s.lookups - s.helper - s.cold), ("by=\"helper\"", s.helper), ("by=\"processor\"", s.cold)])),
            ("experts_moved_total", "Experts copied to the main card: to stay, in another's place, or for one chunk of a prompt.", named(&[("to=\"stay\"", all.swaps), ("to=\"chunk\"", all.lent)])),
            ("link_bytes_total", "Bytes between RAM and the cards.", named(&[("card=\"main\",way=\"in\"", main[0]), ("card=\"main\",way=\"out\"", main[1]), ("card=\"helper\",way=\"in\"", helper[0]), ("card=\"helper\",way=\"out\"", helper[1])]))]
            .iter().map(|(name, help, all)| format!("# HELP redchonk:{name} {help}\n# TYPE redchonk:{name} counter\n") + &all.iter().map(|(l, n)| format!("redchonk:{name}{{{l}}} {n}\n")).collect::<String>()).collect()
    }
}

struct Job { ask: Ask, /// where the listener learns its slot
    place: Arc<AtomicUsize> }
/// What the engine tells the connection that waits for it.
enum Event { Failed(String), Piece(Piece), Done(Report) }
/// What became of an answer.
#[derive(Default)]
struct Report { finish: &'static str, pictures: usize, prompt: usize, cached: usize, written: usize, thought: usize, read_ms: f64, write_ms: f64, stats: Stats, redrawn: usize, /// the prompt was read to its end
    read: bool, restored: Option<&'static str>, /// earlier answers that got back the thoughts the client had left out
    mended: usize, rules: Option<&'static str>, /// thoughts, text and calls of an answer the model ended itself, and its tokens
    said: Option<(Said, Vec<u32>)> }
type Said = (String, String, Vec<(String, String)>);
impl Report {
    fn usage(&self) -> String {
        format!("{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}", self.prompt, self.written, self.prompt + self.written, self.cached)
    }
    /// draft_n, draft_n_accepted: tokens guessed ahead and kept, by the draft model and from repeated text together.
    fn timings(&self) -> String {
        let rate = |n: usize, ms: f64| if ms > 0.0 { n as f64 / ms * 1000.0 } else { 0.0 };
        let read = self.prompt - self.cached;
        format!("{{\"cache_n\":{},\"prompt_n\":{read},\"prompt_ms\":{:.1},\"prompt_per_second\":{:.1},\"predicted_n\":{},\"predicted_ms\":{:.1},\"predicted_per_second\":{:.1},\"draft_n\":{},\"draft_n_accepted\":{}}}",
            self.cached, self.read_ms, rate(read, self.read_ms), self.written, self.write_ms, rate(self.written.saturating_sub(1), self.write_ms), self.stats.guesses, self.stats.right)
    }
    /// A line of the dashboard's table.
    fn json(&self) -> String {
        let s = &self.stats;
        format!("{{\"at\":{:.0},\"prompt\":{},\"cached\":{},\"from\":{},\"read_s\":{:.3},\"wrote\":{},\"speed\":{:.1},\"guesses\":[{},{}],\"on_cards\":{:.1},\"end\":{}}}", now(), self.prompt, self.cached,
            self.restored.map_or("null", |r| if r == "RAM" { "\"RAM\"" } else { "\"SSD\"" }), self.read_ms / 1e3, self.written, self.written.saturating_sub(1) as f64 / (self.write_ms / 1e3).max(1e-9), s.right, s.guesses,
            100.0 * (s.lookups - s.cold) as f64 / s.lookups.max(1) as f64, q(self.finish))
    }
    /// The line in the log. Programs that watch the server read it: "N% of experts in VRAM" is what both cards hold.
    fn line(&self) -> String {
        if !self.read { return format!("request cancelled before its prompt was read ({} tokens)", self.prompt); }
        let (s, n) = (&self.stats, self.written);
        let share = |x: u64| 100.0 * x as f64 / s.lookups.max(1) as f64;
        format!("read {} of {} tokens in {:.2} s, {} cached{}{}{} | wrote {n} at {:.1} tok/s, {:.2} per pass, {:.0}% of experts in VRAM ({:.0}% main card, {:.0}% helper), {:.0}% on the CPU{} | {}",
            self.prompt - self.cached, self.prompt, self.read_ms / 1000.0, self.cached, match self.restored { None => "", Some("RAM") => " (conversation restored)", Some(_) => " (conversation restored from the SSD)" }, match self.pictures { 0 => String::new(), 1 => ", 1 picture".into(), n => format!(", {n} pictures") },
            match self.mended { 0 => String::new(), n => format!(", thoughts put back into {n}") },
            n.saturating_sub(1) as f64 / (self.write_ms / 1000.0).max(1e-9), n as f64 / s.passes.max(1) as f64, share(s.lookups - s.cold), share(s.lookups - s.cold - s.helper), share(s.helper), share(s.cold),
            self.rules.map_or(String::new(), |r| format!(" | {r}, {} tokens redrawn", self.redrawn)), self.finish)
    }
}

/// Takes one answer from the engine, on its thread, where other conversations wait meanwhile: so it only counts and sends. Whatever could
/// block, such as the log, is left to the connection.
struct Teller { sh: Arc<Shared>, place: Arc<AtomicUsize>, tk: Arc<Tokenizer>, answer: Answer, start: Start, out: Vec<Piece>, over: bool, thinking: bool, wrote: Vec<u32>, said: Said, report: Report, to: Sender<Event>, cancel: Arc<AtomicBool> }
impl Teller {
    fn at(&self, f: impl FnOnce(&Place)) { if let Some(p) = self.sh.places().get(self.place.load(SeqCst)) { f(p); } }
    fn pass_on(&mut self) {
        for p in self.out.drain(..) {
            match &p { Piece::Think(t) => self.said.0 += t, Piece::Text(t) => self.said.1 += t, Piece::Begin(_) | Piece::More(_) => {} Piece::Call { name, args } => self.said.2.push((name.clone(), args.clone())) }
            if self.to.send(Event::Piece(p)).is_err() { self.cancel.store(true, SeqCst); }
        }
    }
}
impl Listener for Teller {
    fn read(&mut self, cached: usize, ms: f64, restored: Option<&'static str>) {
        let r = &mut self.report;
        (r.cached, r.read_ms, r.restored, r.read) = (cached, ms, restored, true);
        self.sh.read_tokens.fetch_add((r.prompt - cached) as u64, Relaxed); // together with their time, or a rate made of both would jump
        self.sh.read_us.fetch_add((ms * 1000.0) as u64, Relaxed);
        self.sh.cached.fetch_add(cached as u64, Relaxed);
        self.at(|p| { p.cached.store(cached, SeqCst); p.phase.store(WRITING, SeqCst); });
    }
    fn token(&mut self, t: u32) -> bool {
        match t { THINK => self.thinking = true, THINK_END => self.thinking = false, _ => self.report.thought += self.thinking as usize }
        self.sh.tokens.fetch_add(1, Relaxed);
        self.at(|p| { p.written.fetch_add(1, Relaxed); });
        self.over = !self.answer.token(t, self.tk.bytes(t), self.tk.is_special(t), &mut self.out);
        if t != EOS { self.wrote.push(t); }
        self.pass_on();
        !self.over
    }
    fn done(mut self: Box<Self>, end: End) {
        if !self.over && !matches!(end.why, Why::Failed(_)) { self.answer.finish(&mut self.out); self.pass_on(); }
        let (sh, r) = (&self.sh, &mut self.report);
        r.finish = match end.why { _ if self.over => if self.answer.calls > 0 { "tool_calls" } else { "stop" }, Why::Cancelled => "cancelled", _ => "length" };
        (r.written, r.write_ms, r.stats, r.redrawn) = (end.written, end.write_ms, end.stats, end.redrawn);
        if self.answer.ended && self.start == Start::Text { r.said = Some((std::mem::take(&mut self.said), std::mem::take(&mut self.wrote))); }
        for (c, n) in [(&sh.wrote_tokens, r.written as u64), (&sh.wrote_us, (r.write_ms * 1000.0) as u64)] { c.fetch_add(n, Relaxed); }
        if r.read {
            sh.longest.fetch_max((r.prompt + r.written) as u64, Relaxed);
            sh.just_read.store((r.prompt - r.cached) as u64, Relaxed);
            sh.just_wrote.store(r.written as u64, Relaxed);
        }
        self.at(|p| p.phase.store(IDLE, SeqCst));
        let _ = self.to.send(match end.why { Why::Failed(x) => Event::Failed(x), _ => Event::Done(std::mem::take(&mut self.report)) });
    }
}

/// Counts one up for as long as it lives.
struct Count<'a>(&'a AtomicUsize);
impl<'a> Count<'a> { fn new(c: &'a AtomicUsize) -> Count<'a> { c.fetch_add(1, SeqCst); Count(c) } }
impl Drop for Count<'_> { fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); } }
/// The place of a connection.
struct Seat(Arc<Shared>);
impl Seat { fn new(sh: &Arc<Shared>) -> Seat { sh.connections.fetch_add(1, SeqCst); Seat(sh.clone()) } }
impl Drop for Seat { fn drop(&mut self) { self.0.connections.fetch_sub(1, SeqCst); } }
/// As long as it lives, the connection may be closed to make room for another one.
struct Silent<'a>(&'a Shared, &'a Arc<TcpStream>);
impl<'a> Silent<'a> { fn new(sh: &'a Shared, s: &'a Arc<TcpStream>) -> Silent<'a> { sh.silent.lock().unwrap().push_back((s.clone(), Instant::now())); Silent(sh, s) } }
impl Drop for Silent<'_> { fn drop(&mut self) { self.0.silent.lock().unwrap().retain(|s| !Arc::ptr_eq(&s.0, self.1)); } }

pub struct Server { shared: Arc<Shared>, jobs: Receiver<Job>, /// the ports it listens on
    pub ports: Vec<u16> }

impl Server {
    /// Takes the ports. Requests that come in while the model is loading wait for it. `board`: with the dashboard.
    pub fn open(ports: &[u16], name: String, hosts: Vec<String>, bind: &str, board: bool) -> Result<Server, String> {
        let shared = Arc::new(Shared { name, hosts, board: board.then(Board::default), ..Shared::default() });
        let (tx, jobs) = channel();
        // 127.0.0.1 unless --bind says otherwise, so that only this PC gets in: there is no password
        let ip = bind.parse::<std::net::IpAddr>().map_err(|_| format!("--bind {bind}: this is not an IP address"))?;
        if !ip.is_loopback() { eprintln!("  warning: --bind {ip}: every device that reaches this address can use the model and read its answers; there is no password and no encryption"); }
        let mut open = vec![]; // all of them, before the first one answers
        for &p in ports { open.push(TcpListener::bind((ip, p)).map_err(|e| format!("port {p}: {e}"))?); }
        let ports = open.iter().map(|l| l.local_addr().map(|a| a.port()).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        for l in open {
            let (shared, tx) = (shared.clone(), tx.clone());
            std::thread::Builder::new().name("http accept".into()).spawn(move || for s in l.incoming() {
                let Ok(mut s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
                if shared.connections.load(SeqCst) >= MAX_CONNECTIONS && !shared.make_room() {
                    let _ = s.set_nonblocking(true).and_then(|_| reply(&mut s, None, 503, &fail("overloaded_error", "too many requests at once, try again later")));
                    continue; // dropping it closes it
                }
                let (seat, tx) = (Seat::new(&shared), tx.clone());
                let _ = std::thread::Builder::new().name("http".into()).spawn(move || { let _ = serve(s, &seat.0, &tx); });
            }).map_err(|e| e.to_string())?;
        }
        if board {
            let sh = shared.clone();
            std::thread::Builder::new().name("http board".into()).spawn(move || loop { std::thread::sleep(if let (Some(b), Some(_)) = (&sh.board, sh.ready.get()) { sh.point(b); board::EVERY } else { Duration::from_millis(100) }); }).map_err(|e| e.to_string())?;
        }
        Ok(Server { shared, jobs, ports })
    }
    /// What the dashboard shows besides the engine's numbers, see `Board::look_at`.
    pub fn look_at(&self, cards: Vec<Card>, drive: Option<&std::path::Path>, keeps: bool) { if let Some(b) = &self.shared.board { b.look_at(cards, drive, keeps); } }

    /// Chats are laid out just as they come, even if answers have lost their thoughts.
    pub fn as_sent(&self) { self.shared.as_sent.store(true, SeqCst); }

    /// Answers requests until the program is stopped.
    pub fn run(self, mut e: Box<dyn Engine>, tk: Tokenizer) {
        let (sh, n) = (&*self.shared, e.slots());
        let old = e.before();
        let answers: usize = old.iter().map(|c| sh.memory.relearn(&tk, c)).sum();
        if answers > 0 { println!("  {answers} answers in {} conversations from before are known again", old.len()); }
        let _ = sh.ready.set(Ready { tk: Arc::new(tk), ctx: e.max_ctx(), sees: e.sees(), places: (0..n).map(|_| Place::default()).collect(), experts: Default::default() });
        let ready = sh.ready.get().unwrap();
        // The engine does not say which slot it takes. /slots follows its rule: the conversation that goes on, if little of it would be lost,
        // else an empty or short one, else the one used longest ago. So here is the last prompt of each, and when that was.
        let mut held: Vec<(Vec<u32>, u64)> = vec![Default::default(); n];
        let known = |a: &[u32], b: &[u32]| { let n = a.iter().zip(b).take_while(|(x, y)| x == y).count(); if a.len() - n <= (a.len() / 4).max(1024) { n } else { 0 } };
        let (mut line, mut turn) = (VecDeque::<Job>::new(), 0);
        loop {
            let (main, helper, all) = e.experts();
            for (to, x) in ready.experts.iter().zip([main, helper, all]) { to.store(x, SeqCst); }
            *sh.engine.lock().unwrap() = e.stats();
            if e.busy() == 0 && line.is_empty() {
                let wait = if e.idle() { Duration::ZERO } else { Duration::from_millis(200) };
                match self.jobs.recv_timeout(wait) { Ok(j) => line.push_back(j), Err(RecvTimeoutError::Timeout) => {} Err(_) => return }
            }
            if STOP.load(SeqCst) {
                eprintln!("{} stopping: the cards finish what they have begun", clock());
                return; // the engine goes, and with it everything that is queued
            }
            line.extend(self.jobs.try_iter());
            // whoever left while waiting does not get a slot
            for _ in 0..line.len() {
                let j = line.pop_front().unwrap();
                if !j.ask.cancel.load(SeqCst) { line.push_back(j); continue; }
                sh.waiting.fetch_sub(1, SeqCst);
                j.ask.to.done(End { why: Why::Cancelled, written: 0, write_ms: 0.0, stats: Stats::default(), redrawn: 0 });
            }
            while e.busy() < n {
                let Some(j) = line.pop_front() else { break };
                sh.waiting.fetch_sub(1, SeqCst);
                let i = (0..n).rev().filter(|&i| ready.places[i].phase.load(SeqCst) == IDLE).max_by_key(|&i| (known(&held[i].0, &j.ask.ids), std::cmp::Reverse((held[i].0.len() >= 2048, held[i].1)))).unwrap_or(0);
                turn += 1;
                held[i] = (j.ask.ids.clone(), turn);
                let p = &ready.places[i];
                p.task.store(turn, SeqCst);
                for (to, x) in [(&p.prompt, j.ask.ids.len()), (&p.cached, 0), (&p.written, 0), (&p.phase, READING)] { to.store(x, SeqCst); }
                j.place.store(i, SeqCst);
                e.begin(j.ask);
            }
            if e.busy() > 0 { e.step(); }
        }
    }
}

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" { fn signal(which: i32, f: extern "C" fn(i32)) -> usize; fn _exit(code: i32) -> !; }
extern "C" fn told_to_stop(_: i32) { if STOP.swap(true, SeqCst) { unsafe { _exit(1) } } }
/// From now on SIGTERM and Ctrl+C let the engine end in order; the second one ends it at once. A process that dies while its kernels run can
/// take the driver with it.
pub fn stop_in_order() { for s in [15, 2] { unsafe { signal(s, told_to_stop) }; } }

fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }
fn clock() -> String { let s = now() as u64; format!("{:02}:{:02}:{:02}Z", s / 3600 % 24, s / 60 % 60, s % 60) }

// ---------------------------------------------------------------- HTTP
struct Request { method: String, /// without what follows a question mark
    path: String, origin: Option<String>, host: String, body: Vec<u8>, /// the connection stays open after the answer
    keep: bool }
impl Request { fn short(&self) -> &str { self.path.strip_prefix("/v1").unwrap_or(&self.path) } }

/// A connection that is read against the clock: whoever sends a byte now and then does not get more time.
struct Timed { s: Arc<TcpStream>, until: Instant }
impl Read for Timed {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() { return Err(std::io::ErrorKind::TimedOut.into()); }
        self.s.set_read_timeout(Some(left))?;
        (&*self.s).read(b)
    }
}
/// Why there is no request: the connection is gone, or what came deserves an error answer, with its kind and its words.
enum Bad { Gone(std::io::Error), Refused(u16, &'static str, String) }
fn refused<T>(code: u16, why: &str) -> Result<T, Bad> { Err(Bad::Refused(code, "invalid_request_error", why.into())) }
impl From<std::io::Error> for Bad {
    fn from(e: std::io::Error) -> Bad {
        if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) { Bad::Refused(408, "invalid_request_error", "the request took too long to arrive".into()) } else { Bad::Gone(e) }
    }
}
fn line(r: &mut impl BufRead, left: &mut usize) -> std::io::Result<String> {
    let mut b = vec![];
    r.by_ref().take(*left as u64).read_until(b'\n', &mut b)?;
    *left -= b.len();
    if !b.ends_with(b"\n") { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
    Ok(String::from_utf8_lossy(&b).trim_end().to_string())
}
/// The next request, and whether its body was left unread. Who may not ask, or asks for something that needs no body, gets the answer without
/// it: up to 256 MB would lie in RAM for nothing.
fn read_request(r: &mut BufReader<Timed>, hosts: &[String]) -> Result<(Request, bool), Bad> {
    r.get_mut().until = Instant::now() + AT_ONCE;
    let mut left = 64 << 10;
    let first = line(r, &mut left)?;
    let mut w = first.split(' ');
    let (method, at) = (w.next().unwrap_or("").to_string(), w.next().unwrap_or(""));
    let path = at.split_once('?').map_or(at, |x| x.0).to_string();
    let mut q = Request { method, path, origin: None, host: String::new(), body: vec![], keep: !first.ends_with("HTTP/1.0") };
    let (mut len, mut go_on) = (0usize, false);
    loop {
        let l = line(r, &mut left)?;
        if l.is_empty() { break; }
        let Some((k, v)) = l.split_once(':') else { return refused(400, "bad header") };
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-length" => match v.parse() { Ok(n) => len = n, Err(_) => return refused(400, "bad Content-Length") },
            "transfer-encoding" => return refused(411, "send the body with a Content-Length"),
            "connection" => if v.eq_ignore_ascii_case("close") { q.keep = false; },
            "expect" => go_on = true,
            "origin" => q.origin = Some(v.into()),
            "host" => q.host = v.into(),
            _ => {}
        }
    }
    welcome(&q.host, q.origin.as_deref(), hosts).map_err(|why| Bad::Refused(403, "forbidden", why))?;
    if len == 0 { return Ok((q, false)); }
    if q.method != "POST" || !matches!(q.short(), "/chat/completions" | "/responses") { q.keep = false; return Ok((q, true)); }
    if len > MAX_BODY { return refused(413, "the request is too large"); }
    if go_on { (&*r.get_mut().s).write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?; }
    r.get_mut().until = Instant::now() + AT_ONCE + Duration::from_secs(len as u64 / 100_000);
    r.by_ref().take(len as u64).read_to_end(&mut q.body)?;
    if q.body.len() < len { return Err(Bad::Gone(std::io::ErrorKind::UnexpectedEof.into())); }
    Ok((q, false))
}
/// Ends a connection on which more may be on its way. Closed at once, it would take the answer with it before the client has read that.
fn farewell(s: &TcpStream, r: &mut BufReader<Timed>) -> std::io::Result<()> {
    s.shutdown(Shutdown::Write)?;
    r.get_mut().until = Instant::now() + Duration::from_secs(2);
    let _ = std::io::copy(r, &mut std::io::sink());
    Ok(())
}
/// A host without scheme and port, in small letters.
fn bare(s: &str) -> String {
    let h = s.strip_prefix("http://").or(s.strip_prefix("https://")).unwrap_or(s);
    (if h.starts_with('[') { h.split_inclusive(']').next().unwrap_or("") } else { h.split(':').next().unwrap_or("") }).to_ascii_lowercase()
}
/// A web page must not reach the engine through the browser of this PC. Its requests carry its own Origin, except when it reads from
/// a name that is its own and was pointed at 127.0.0.1 afterwards (DNS rebinding): only the Host header gives that away, and every
/// connection comes from this PC. So names have to be known. An address is no such name, so it may stand in Host: a proxy on this PC,
/// such as llama-swap, passes on what its client called. `hosts`: names the user trusts (--hosts), for both headers. The dashboard's chat,
/// opened at an address of this PC, has that address in both.
fn welcome(host: &str, origin: Option<&str>, hosts: &[String]) -> Result<(), String> {
    let known = |h: &str| matches!(h, "127.0.0.1" | "localhost" | "[::1]") || hosts.iter().any(|x| x == h);
    let address = |h: &str| h.parse::<std::net::Ipv4Addr>().is_ok() || h.strip_prefix('[').and_then(|h| h.strip_suffix(']')).is_some_and(|h| h.parse::<std::net::Ipv6Addr>().is_ok());
    let h = bare(host);
    let own = origin.is_some_and(|o| o.strip_prefix("http://") == Some(host));
    let who = if !known(&h) && !address(&h) { h } else { match origin { Some(o) if !own && !known(&bare(o)) => bare(o), _ => return Ok(()) } };
    Err(format!("only programs on this PC may use this server; if '{who}' is a proxy of yours, start RedChonk with --hosts {who}"))
}
fn reason(code: u16) -> &'static str { match code { 200 => "OK", 204 => "No Content", 400 => "Bad Request", 403 => "Forbidden", 404 => "Not Found", 405 => "Method Not Allowed", 408 => "Request Timeout", 411 => "Length Required", 413 => "Content Too Large", 503 => "Service Unavailable", _ => "Error" } }
fn cors(q: Option<&Request>) -> String {
    q.and_then(|q| q.origin.as_ref()).map_or(String::new(), |o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"))
}
fn reply(s: &mut TcpStream, q: Option<&Request>, code: u16, body: &str) -> std::io::Result<()> { reply_as(s, q, code, "application/json", body) }
fn reply_as(s: &mut TcpStream, q: Option<&Request>, code: u16, kind: &str, body: &str) -> std::io::Result<()> {
    let keep = q.is_some_and(|q| q.keep);
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n{}Connection: {}\r\n\r\n{body}", reason(code), body.len(), cors(q), if keep { "keep-alive" } else { "close" }).as_bytes())
}
fn fail(kind: &str, msg: &str) -> String { format!("{{\"error\":{{\"message\":{},\"type\":{},\"code\":null,\"param\":null}}}}", q(msg), q(kind)) }

/// Has the other side closed the connection?
fn gone(s: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    if s.set_nonblocking(true).is_err() { return true; }
    let r = s.peek(&mut b);
    let back = s.set_nonblocking(false);
    back.is_err() || match r { Ok(n) => n == 0, Err(e) => e.kind() != std::io::ErrorKind::WouldBlock }
}

fn serve(mut s: TcpStream, sh: &Arc<Shared>, jobs: &Sender<Job>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let me = Arc::new(s.try_clone()?);
    let mut r = BufReader::new(Timed { s: me.clone(), until: Instant::now() });
    loop {
        let silent = Silent::new(sh, &me);
        r.get_mut().until = Instant::now() + KEPT_OPEN;
        if r.fill_buf()?.is_empty() { return Ok(()); }
        let (rq, unread) = match read_request(&mut r, &sh.hosts) {
            Ok(x) => x,
            Err(Bad::Gone(e)) => return Err(e),
            Err(Bad::Refused(code, kind, why)) => { reply(&mut s, None, code, &fail(kind, &why))?; return farewell(&s, &mut r); }
        };
        drop(silent);
        let path = rq.short();
        let ctx = sh.ctx();
        match (rq.method.as_str(), path) {
            ("GET", "/") if sh.board.is_some() => reply_as(&mut s, Some(&rq), 200, board::KIND, board::PAGE)?,
            ("GET", "/dashboard") if sh.board.is_some() => reply(&mut s, Some(&rq), 200, &sh.dashboard(sh.board.as_ref().unwrap()))?,
            ("OPTIONS", _) => reply(&mut s, Some(&rq), 204, "")?,
            ("GET", "/health") => {
                // llama.cpp contract: 503 with an error body while the model loads, so llama-swap keeps polling instead of
                // calling it ready at once. Progress is not reported: set healthCheckTimeout in llama-swap for slow loads.
                // The rest is the same either way, so that a launcher can tell a loading RedChonk from another program.
                // `arch` and `shim` are what opencode's engine-switch plugin looks for. No `vram_experts`: by that field a program
                // that also knows the old Pyroclast takes the engine for that, which had one slot, and never asks for /slots.
                let (code, status) = if ctx > 0 { (200, "\"ok\"") } else { (503, "\"loading\",\"message\":\"loading model\",\"error\":{\"message\":\"Loading model\",\"type\":\"server_error\"}") };
                let [main, helper, all] = [0, 1, 2].map(|i| sh.ready.get().map_or(0, |r| r.experts[i].load(SeqCst)));
                let b = format!("{{\"status\":{status},\"engine\":\"redchonk\",\"version\":\"{}\",\"model\":{},\"arch\":\"nemochonk\",\"shim\":\"nemochonk-tools\",\"tools\":true,\"vision\":{},\"max_ctx\":{ctx},\"slots\":{},\"main_experts\":{main},\"helper_experts\":{helper},\"total_experts\":{all}}}", crate::VERSION, q(&sh.name), sh.sees(), sh.places().len());
                reply(&mut s, Some(&rq), code, &b)?
            }
            ("GET", "/stats") => {
                let last = sh.last.lock().unwrap().clone().unwrap_or("null".into());
                let stored = sh.engine.lock().unwrap().1.stored;
                let b = format!("{{\"active\":{},\"decoding\":{},\"waiting\":{},\"tokens_total\":{},\"stored\":{},\"stored_bytes\":{},\"last\":{last},\"now\":{:.3}}}", sh.active.load(SeqCst), sh.count(WRITING), sh.waiting.load(SeqCst), sh.tokens.load(SeqCst), stored.0, stored.1, now());
                reply(&mut s, Some(&rq), 200, &b)?
            }
            ("GET", "/status") => reply(&mut s, Some(&rq), 200, &sh.status())?,
            ("GET", "/metrics") => reply_as(&mut s, Some(&rq), 200, "text/plain; version=0.0.4", &sh.metrics())?,
            ("GET", "/slots") => reply(&mut s, Some(&rq), 200, &sh.slots())?,
            ("GET", "/models") => reply(&mut s, Some(&rq), 200, &format!("{{\"object\":\"list\",\"data\":[{}]}}", sh.model()))?,
            ("GET", p) if p.strip_prefix("/models/").is_some_and(|id| id == sh.name) => reply(&mut s, Some(&rq), 200, &sh.model())?,
            ("GET", "/context") => reply(&mut s, Some(&rq), 200, &format!("{{\"model\":{},\"n_ctx\":{ctx},\"context_length\":{ctx}}}", q(&sh.name)))?,
            ("GET", "/props") => reply(&mut s, Some(&rq), 200, &format!("{{\"model_path\":{0},\"model_alias\":{0},\"total_slots\":{1},\"default_generation_settings\":{{\"n_ctx\":{ctx}}},\"modalities\":{{\"vision\":{2},\"audio\":false}}}}", q(&sh.name), sh.places().len(), sh.sees()))?,
            ("POST", "/chat/completions") => match chat(&mut s, &rq, sh, jobs, false)? { true => {} false => return Ok(()) },
            ("POST", "/responses") => match chat(&mut s, &rq, sh, jobs, true)? { true => {} false => return Ok(()) },
            (_, "/health" | "/stats" | "/status" | "/metrics" | "/slots" | "/models" | "/context" | "/props" | "/chat/completions" | "/responses") => reply(&mut s, Some(&rq), 405, &fail("invalid_request_error", "wrong method"))?,
            _ => reply(&mut s, Some(&rq), 404, &fail("not_found", "not found"))?,
        }
        if unread { return farewell(&s, &mut r); }
        if !rq.keep { return Ok(()); }
    }
}

fn number(b: &J, key: &str, d: f64, min: f64, max: f64) -> Result<f64, String> {
    let Some(v) = b.get(key) else { return Ok(d) };
    v.num().filter(|x| (min..=max).contains(x)).ok_or_else(|| format!("'{key}' must be a number from {min} to {max}"))
}

/// The JSON the answer has to be: None = free text, Some(None) = any object, Some(schema).
fn form(b: &J) -> Result<Option<Option<J>>, String> {
    if b.get("grammar").is_some() { return Err("'grammar' is not supported: use response_format with a json_schema".into()); }
    let Some(f) = b.get("response_format") else { return Ok(b.get("json_schema").map(|s| Some(s.clone()))) };
    match f.get("type").and_then(|t| t.str()) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(f.get("schema").cloned())),
        Some("json_schema") => f.get("json_schema").and_then(|s| s.get("schema")).or(f.get("schema")).map(|s| Some(Some(s.clone()))).ok_or_else(|| "response_format has no json_schema.schema".into()),
        t => Err(format!("response_format '{}' is unknown: use text, json_object or json_schema", t.unwrap_or(""))),
    }
}

/// How words are drawn: as the client says. What it leaves out is this server's choice, not what the makers of the model recommend.
fn sampling(b: &J) -> Result<Sampling, String> {
    // `repeat_penalty` is llama.cpp's name and looks back 64 tokens, `repetition_penalty` is vLLM's and looks at everything
    let all = b.get("repeat_penalty").is_none() && b.get("repetition_penalty").is_some();
    let back = number(b, "repeat_last_n", if all { -1.0 } else { 64.0 }, -1.0, 1e9)?;
    let penalty = Penalty {
        repeat: if back == 0.0 { 1.0 } else { number(b, if all { "repetition_penalty" } else { "repeat_penalty" }, 1.0, 0.1, 10.0)? as f32 },
        window: if back < 1.0 { 1 << 16 } else { (back as usize).min(1 << 16) },
        frequency: number(b, "frequency_penalty", 0.0, -2.0, 2.0)? as f32, presence: number(b, "presence_penalty", 0.0, -2.0, 2.0)? as f32,
    };
    let seed = b.get("seed").and_then(|s| s.num()).map(|s| s as i64 as u64);
    Ok(Sampling {
        temp: number(b, "temperature", 0.7, 0.0, 10.0)? as f32, top_p: number(b, "top_p", 0.95, 0.0, 1.0)?.max(1e-6) as f32,
        min_p: number(b, "min_p", 0.005, 0.0, 1.0)? as f32, top_k: number(b, "top_k", 0.0, -1.0, 1e9)?.max(0.0) as i32,
        seed: seed.unwrap_or_else(|| now().to_bits() ^ 0x5DEE_CE66_D1CE_4E5B), fixed: seed.is_some(), penalty,
    })
}

type Plan = (prompt::Prompt, Sampling, Vec<String>, usize, Option<Rules>);
fn plan(b: &J, tk: &Arc<Tokenizer>, sh: &Shared) -> Result<Plan, (&'static str, String)> {
    let bad = |e: String| ("invalid_request_error", e);
    if b.get("n").and_then(|n| n.num()).is_some_and(|n| n != 1.0) { return Err(bad("only n = 1 is supported".into())); }
    let form = form(b).map_err(bad)?;
    let sp = sampling(b).map_err(bad)?;
    let stops: Vec<String> = match b.get("stop") { Some(J::Str(s)) => vec![s.clone()], Some(J::Arr(a)) => a.iter().filter_map(|s| s.str()).map(|s| s.to_string()).collect(), _ => vec![] };
    let look = |url: &str| sh.album.get(url);
    let look: Option<prompt::Look> = if sh.sees() { Some(&look) } else { None };
    let as_sent = || prompt::build_with(b, tk, &sh.memory, look, false);
    let mut p = if sh.as_sent.load(SeqCst) { as_sent() } else { prompt::build(b, tk, &sh.memory, look) }.map_err(bad)?;
    // whoever left the thoughts out may count on a shorter chat
    if p.mended > 0 && p.ids.len() + 64 > sh.ctx() { p = as_sent().map_err(bad)?; }
    let words = || sh.words.get_or_init(|| Arc::new(Words::new(tk.clone()))).clone();
    // an answer that has to be a tool call is no JSON answer
    let rules = match form {
        Some(schema) if p.start == Start::Text => {
            if b.get("messages").and_then(|m| m.arr().last()).is_some_and(|m| m.get("role").and_then(|r| r.str()) == Some("assistant")) { return Err(bad("response_format cannot be combined with an answer that is already begun".into())); }
            Some(Rules::new(schema.as_ref(), words(), !p.ids.ends_with(&[THINK, THINK_END]), !p.tools.is_empty()).map_err(|e| bad(format!("response_format: {e}")))?)
        }
        _ => None,
    };
    // llama.cpp's names and meaning: 0 = no thoughts, -1 = no limit
    let budget = match b.get("reasoning_budget_tokens").or(b.get("thinking_budget_tokens")) {
        None => None,
        Some(v) => match v.num().filter(|n| n.fract() == 0.0 && *n >= -1.0) { Some(n) => (n >= 0.0).then_some(n as usize), None => return Err(bad("'reasoning_budget_tokens' must be a whole number, or -1 for no limit".into())) },
    };
    let rules = match (rules, budget) {
        (r, None) => r,
        (Some(r), Some(n)) => Some(r.budget(n)),
        (None, Some(n)) => Some(Rules::text(words()).map_err(bad)?.budget(n)),
    };
    let begun = match p.start { Start::Text => Begun::No, Start::ToolName => Begun::Name, Start::ToolArgs(_) => Begun::Args };
    let rules = if begun == Begun::No { rules } else { Some(match rules { Some(r) => r, None => Rules::text(words()).map_err(bad)? }.begun(begun)) };
    // room for at least a short answer; the wording is the one clients know from llama.cpp
    let ctx = sh.ctx();
    if p.ids.len() + 64 > ctx { return Err(("exceed_context_size_error", format!("request ({} tokens) exceeds the available context size ({ctx} tokens), try increasing it", p.ids.len()))); }
    let max = match b.get("max_completion_tokens").or(b.get("max_tokens")) { None => usize::MAX, Some(v) => v.num().filter(|&n| n >= 1.0).ok_or_else(|| bad("'max_tokens' must be at least 1".into()))? as usize };
    Ok((p, sp, stops.into_iter().filter(|s| !s.is_empty()).collect(), max, rules))
}

/// Returns whether the connection can be used again.
fn chat(s: &mut TcpStream, rq: &Request, sh: &Arc<Shared>, jobs: &Sender<Job>, responses: bool) -> std::io::Result<bool> {
    let _active = Count::new(&sh.active);
    let b = match std::str::from_utf8(&rq.body).map_err(|e| e.to_string()).and_then(J::parse) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &format!("bad JSON: {e}")))?; return Ok(rq.keep); } };
    let b = if !responses { b } else { match crate::responses::to_chat(&b) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &e))?; return Ok(rq.keep); } } };
    let tk = loop {
        if let Some(x) = sh.ready.get() { break &x.tk; }
        if gone(s) { return Ok(false); }
        std::thread::sleep(Duration::from_millis(100));
    };
    let (p, sp, stops, max, rules) = match plan(&b, tk, sh) { Ok(x) => x, Err((kind, e)) => { reply(s, Some(rq), 400, &fail(kind, &e))?; return Ok(rq.keep); } };
    let made = now() as u64;
    let key = format!("{made:x}-{}", sh.serial.fetch_add(1, SeqCst) + 1);
    let model = b.get("model").and_then(|m| m.str()).unwrap_or(&sh.name).to_string();
    let one_call = b.get("parallel_tool_calls") == Some(&J::Bool(false));
    let (cancel, place) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(NOWHERE)));
    let (to, rx) = channel();
    let teller = Teller { sh: sh.clone(), place: place.clone(), tk: tk.clone(), answer: Answer::new(&p.start, stops, one_call, p.tools), start: p.start, out: vec![], over: false, thinking: false, wrote: vec![], said: Said::default(),
        report: Report { prompt: p.ids.len(), pictures: p.pictures.len(), mended: p.mended, rules: rules.as_ref().map(|r| if r.free { "limited thought" } else { "JSON" }), ..Report::default() }, to, cancel: cancel.clone() };
    // without thoughts: the empty thought that starts this answer is not part of the chat afterwards
    let passing = if p.ids.ends_with(&[THINK, THINK_END]) { 2 } else { 0 };
    let ask = Ask { base: p.base, passing, max, sp, rules, sources: sh.sources.of(tk, &p.ids), cancel: cancel.clone(), to: Box::new(teller), ids: p.ids, pictures: p.pictures };
    sh.waiting.fetch_add(1, SeqCst);
    if jobs.send(Job { ask, place }).is_err() { sh.waiting.fetch_sub(1, SeqCst); reply(s, Some(rq), 500, &fail("engine_error", "the engine has stopped"))?; return Ok(false); }
    let mut events = Events { rx, sh, key: &key, trail: p.trail, seen: Instant::now(), over: false };
    let stream = b.get("stream").is_some_and(|x| x.is_true());
    let r = if responses { answer(s, rq, &mut events, &mut crate::responses::Writer::new(stream, &key, made, &model)) }
        else if stream { streamed(s, rq, &b, &mut events, &key, made, &model) } else { whole(s, rq, &mut events, &key, made, &model) };
    if !matches!(r, Ok(Some(_))) { cancel.store(true, SeqCst); } // the client left or cannot be written to
    events.settle();
    r.map(|k| k.unwrap_or(false))
}

/// The events of one answer. With the last one the connection keeps the books, before the client hears of it: its next request may
/// already contain the answer.
struct Events<'a> { rx: Receiver<Event>, sh: &'a Shared, /// of the request; the ids of its tool calls begin with it
    key: &'a str, trail: u64, seen: Instant, over: bool }
impl Events<'_> {
    /// The next event, or None if the client went away or the engine died.
    fn next(&mut self, s: &TcpStream) -> Option<Event> {
        loop {
            if self.seen.elapsed() > Duration::from_millis(250) { self.seen = Instant::now(); if gone(s) { return None; } }
            match self.rx.recv_timeout(Duration::from_millis(250)) { Ok(e) => return Some(self.book(e)), Err(RecvTimeoutError::Timeout) => {} Err(_) => return None }
        }
    }
    /// One that is there already.
    fn more(&mut self) -> Option<Event> { self.rx.try_recv().ok().map(|e| self.book(e)) }
    /// Waits until the engine has let go of the answer.
    fn settle(&mut self) { while !self.over { match self.rx.recv() { Ok(e) => { self.book(e); } Err(_) => return } } }
    fn book(&mut self, mut e: Event) -> Event {
        match &mut e {
            Event::Piece(_) => return e,
            Event::Failed(x) => println!("{} answer failed: {x}", clock()),
            Event::Done(r) => {
                if let Some((said, ids)) = r.said.take() { self.sh.memory.keep(&said.0, &said.1, &said.2, self.trail, Some(self.key), ids); }
                if r.read {
                    *self.sh.last.lock().unwrap() = Some(r.timings());
                    self.sh.answers.fetch_add(1, Relaxed);
                    if let Some(b) = &self.sh.board { b.request(r.json()); }
                }
                println!("{} {}", clock(), r.line());
            }
        }
        self.over = true;
        e
    }
}

fn call_json(index: Option<usize>, key: &str, n: usize, name: &str, args: &str) -> String {
    format!("{{{}\"id\":\"call_{key}-{n}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}", index.map_or(String::new(), |i| format!("\"index\":{i},")), q(name), q(args))
}

fn streamed(s: &mut TcpStream, rq: &Request, b: &J, ev: &mut Events, key: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n", cors(Some(rq))).as_bytes())?;
    let head = format!("{{\"id\":\"chatcmpl-redchonk{key}\",\"object\":\"chat.completion.chunk\",\"created\":{made},\"model\":{}", q(model));
    let chunk = |delta: &str, finish: &str, more: &str| format!("data: {head},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]{more}}}\n\n");
    s.write_all(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null", "").as_bytes())?;
    let mut n = 0;
    loop {
        let Some(mut e) = ev.next(s) else { return Ok(None) };
        // everything that is already there goes out in one write
        let mut o = String::new();
        loop {
            match e {
                Event::Piece(Piece::Think(t)) => o += &chunk(&format!("{{\"reasoning_content\":{}}}", q(&t)), "null", ""),
                Event::Piece(Piece::Text(t)) => o += &chunk(&format!("{{\"content\":{}}}", q(&t)), "null", ""),
                // a call in OpenAI's way: first its name, then its arguments as they are written
                Event::Piece(Piece::Begin(name)) => { o += &chunk(&format!("{{\"tool_calls\":[{}]}}", call_json(Some(n), key, n, &name, "")), "null", ""); n += 1; }
                Event::Piece(Piece::More(t)) => o += &chunk(&format!("{{\"tool_calls\":[{{\"index\":{},\"function\":{{\"arguments\":{}}}}}]}}", n - 1, q(&t)), "null", ""),
                Event::Piece(Piece::Call { .. }) => {} // all of it is out
                Event::Failed(x) => { s.write_all(format!("{o}data: {}\n\n", fail("engine_error", &x)).as_bytes())?; return Ok(Some(false)); }
                Event::Done(r) => {
                    o += &chunk("{}", &q(r.finish), &format!(",\"timings\":{}", r.timings()));
                    if b.get("stream_options").and_then(|x| x.get("include_usage")).is_some_and(|x| x.is_true()) { o += &format!("data: {head},\"choices\":[],\"usage\":{}}}\n\n", r.usage()); }
                    o += "data: [DONE]\n\n";
                    s.write_all(o.as_bytes())?;
                    return Ok(Some(false));
                }
            }
            match ev.more() { Some(x) => e = x, None => break }
        }
        s.write_all(o.as_bytes())?;
    }
}

/// The answer to a Responses API request, streamed or whole.
fn answer(s: &mut TcpStream, rq: &Request, ev: &mut Events, w: &mut crate::responses::Writer) -> std::io::Result<Option<bool>> {
    if w.stream { s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n{}", cors(Some(rq)), w.start()).as_bytes())?; }
    loop {
        let Some(mut e) = ev.next(s) else { return Ok(None) };
        let mut o = String::new();
        loop {
            match e {
                Event::Piece(p) => o += &w.piece(p),
                Event::Failed(x) if w.stream => { s.write_all((o + &w.failed(&x)).as_bytes())?; return Ok(Some(false)); }
                Event::Failed(x) => { reply(s, Some(rq), 500, &fail("engine_error", &x))?; return Ok(Some(rq.keep)); }
                Event::Done(r) => {
                    let end = w.finish(r.finish, r.prompt, r.cached, r.written, r.thought);
                    if w.stream { s.write_all((o + &end).as_bytes())?; return Ok(Some(false)); }
                    reply(s, Some(rq), 200, &end)?;
                    return Ok(Some(rq.keep));
                }
            }
            match ev.more() { Some(x) => e = x, None => break }
        }
        s.write_all(o.as_bytes())?;
    }
}

fn whole(s: &mut TcpStream, rq: &Request, ev: &mut Events, key: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    let (mut think, mut text, mut calls) = (String::new(), String::new(), vec![]);
    loop {
        match ev.next(s) {
            None => return Ok(None),
            Some(Event::Piece(Piece::Think(t))) => think += &t,
            Some(Event::Piece(Piece::Text(t))) => text += &t,
            Some(Event::Piece(Piece::Begin(_) | Piece::More(_))) => {}
            Some(Event::Piece(Piece::Call { name, args })) => calls.push(call_json(None, key, calls.len(), &name, &args)),
            Some(Event::Failed(x)) => { reply(s, Some(rq), 500, &fail("engine_error", &x))?; return Ok(Some(rq.keep)); }
            Some(Event::Done(r)) => {
                let mut m = format!("{{\"role\":\"assistant\",\"content\":{}", if text.is_empty() && !calls.is_empty() { "null".into() } else { q(&text) });
                if !think.is_empty() { m += &format!(",\"reasoning_content\":{}", q(&think)); }
                if !calls.is_empty() { m += &format!(",\"tool_calls\":[{}]", calls.join(",")); }
                reply(s, Some(rq), 200, &format!("{{\"id\":\"chatcmpl-redchonk{key}\",\"object\":\"chat.completion\",\"created\":{made},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{m}}},\"finish_reason\":\"{}\"}}],\"usage\":{},\"timings\":{}}}", q(model), r.finish, r.usage(), r.timings()))?;
                return Ok(Some(rq.keep));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::Fake;
    use crate::tok::{ARGS, CALLS, INST, INST_END};

    /// The answer a test wants stands in its question, with the control tokens by their names; after "!!" stands why the engine fails.
    fn script(ids: &[u32]) -> (Vec<u32>, Option<String>) {
        let tk = Tokenizer::tiny();
        let (from, to) = (ids.iter().rposition(|&t| t == INST).unwrap() + 1, ids.iter().rposition(|&t| t == INST_END).unwrap());
        let text = String::from_utf8(ids[from..to].iter().flat_map(|&t| tk.bytes(t).to_vec()).collect()).unwrap();
        let (text, fails) = text.split_once("!!").map_or((&text[..], None), |(t, why)| (t, Some(why.to_string())));
        let (mut out, mut rest) = (vec![], text);
        while !rest.is_empty() {
            let mark = [("[THINK]", THINK), ("[/THINK]", THINK_END), ("[TOOL_CALLS]", CALLS), ("[ARGS]", ARGS)].into_iter().find(|m| rest.starts_with(m.0));
            let n = mark.map_or_else(|| rest.chars().next().unwrap().len_utf8(), |m| m.0.len());
            out.extend(mark.map_or_else(|| tk.encode(&rest[..n]), |m| vec![m.1]));
            rest = &rest[n..];
        }
        (out, fails)
    }
    /// A server on a free port, with an engine that reads 50 tokens or writes one per slot in every step.
    fn up(slots: usize, pace: u64) -> u16 {
        let s = Server::open(&[0], "NemoChonk-Nano-Test".into(), vec![], "127.0.0.1", true).unwrap();
        let port = s.ports[0];
        std::thread::spawn(move || s.run(Box::new(Fake::new(slots, 20_000, 50, Duration::from_millis(pace), Box::new(|a| script(&a.ids)))), Tokenizer::tiny()));
        while get(port, "/health").0 != 200 { std::thread::sleep(Duration::from_millis(5)); }
        port
    }
    fn send(port: u16, method: &str, path: &str, body: &str) -> TcpStream {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        s.write_all(format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        s
    }
    fn rest(mut s: TcpStream) -> (u16, String) {
        let mut t = String::new();
        s.read_to_string(&mut t).unwrap();
        let (head, body) = t.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), body.into())
    }
    fn get(port: u16, path: &str) -> (u16, String) { rest(send(port, "GET", path, "")) }
    fn look(port: u16, path: &str) -> J { J::parse(&get(port, path).1).unwrap() }
    fn question(text: &str, more: &str) -> String { format!("{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}]{more}}}", q(text)) }
    fn ask(port: u16, text: &str, more: &str) -> (u16, J) { let (code, b) = rest(send(port, "POST", "/v1/chat/completions", &question(text, more))); (code, J::parse(&b).unwrap()) }
    fn at<'a>(j: &'a J, path: &str) -> &'a J { path.split('.').fold(j, |j, k| match k.parse::<usize>() { Ok(i) => &j.arr()[i], _ => j.get(k).unwrap_or(&J::Null) }) }
    fn num(j: &J, path: &str) -> f64 { at(j, path).num().unwrap_or_else(|| panic!("no number {path} in {}", j.python())) }
    fn text(j: &J, path: &str) -> String { at(j, path).str().unwrap_or_else(|| panic!("no text {path} in {}", j.python())).into() }
    /// Looks at the server until it is as wanted.
    fn wait(port: u16, path: &str, what: &str, f: impl Fn(&J) -> bool) -> J {
        for _ in 0..1000 { let j = look(port, path); if f(&j) { return j; } std::thread::sleep(Duration::from_millis(5)); }
        panic!("{what}: never, {}", look(port, path).python());
    }
    fn busy(j: &J) -> usize { j.arr().iter().filter(|s| at(s, "is_processing").is_true()).count() }
    fn metric(port: u16, name: &str) -> f64 { get(port, "/metrics").1.lines().find_map(|l| l.strip_prefix(&format!("llamacpp:{name} "))?.parse().ok()).unwrap_or_else(|| panic!("no {name}")) }
    /// The JSON of every event of a stream.
    fn events(s: &str) -> Vec<J> { s.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]").map(|l| J::parse(l).unwrap()).collect() }

    #[test]
    fn two_at_once_and_a_third_waits() {
        let port = up(2, 4);
        let stats = look(port, "/stats");
        assert_eq!((num(&stats, "active"), at(&stats, "last")), (0.0, &J::Null));
        let long = |c: char| send(port, "POST", "/v1/chat/completions", &question(&c.to_string().repeat(150), ",\"stream\":true"));
        let (a, b) = (long('a'), long('b'));
        let written = |j: &J| [0, 1].map(|i| num(j, &format!("{i}.next_token.0.n_decoded")));
        let one = written(&wait(port, "/slots", "both write", |j| written(j).iter().all(|&n| n > 3.0)));
        let c = std::thread::spawn(move || { let r = ask(port, "short", ""); (r, look(port, "/slots")) });
        wait(port, "/status", "the third waits", |j| num(j, "queued") == 1.0);
        assert_eq!((metric(port, "requests_processing"), metric(port, "requests_deferred")), (2.0, 1.0));
        // both go on, neither waits for the other
        let two = written(&wait(port, "/slots", "both go on", |j| (0..2).all(|i| written(j)[i] > one[i] + 5.0)));
        assert!(two.iter().all(|&n| n < 150.0), "{two:?}");
        let s = look(port, "/stats");
        assert_eq!((num(&s, "active"), num(&s, "decoding"), num(&s, "waiting")), (3.0, 2.0, 1.0));
        for (s, c) in [(a, "a"), (b, "b")] { assert_eq!(events(&rest(s).1).iter().filter_map(|e| at(e, "choices.0.delta.content").str()).collect::<String>(), c.repeat(150)); }
        let ((code, r), _) = c.join().unwrap();
        assert_eq!((code, text(&r, "choices.0.message.content")), (200, "short".into()));
        wait(port, "/stats", "idle", |j| num(j, "active") == 0.0 && num(j, "waiting") == 0.0);
        assert_eq!((metric(port, "requests_processing"), metric(port, "requests_deferred"), metric(port, "tokens_predicted_total")), (0.0, 0.0, 151.0 * 2.0 + 6.0));
        // the engine's own numbers follow its next look at the queue
        let own = |name: &str| get(port, "/metrics").1.lines().find_map(|l| l.strip_prefix(&format!("redchonk:{name} "))?.parse::<f64>().ok()).unwrap_or_else(|| panic!("no {name}"));
        for _ in 0..1000 { if own("experts_moved_total{to=\"stay\"}") == 924.0 { break; } std::thread::sleep(Duration::from_millis(5)); }
        assert_eq!((metric(port, "spec_decode_num_draft_tokens_total"), metric(port, "spec_decode_num_accepted_tokens_total")), (616.0, 308.0));
        assert_eq!(["guesses_tried_total{position=\"1\"}", "guesses_right_total{position=\"1\"}", "guesses_right_total{position=\"2\"}", "guesses_tried_total{position=\"7\"}"].map(own), [308.0, 308.0, 0.0, 0.0]);
        assert_eq!(["main", "helper", "processor"].map(|x| own(&format!("experts_used_total{{by=\"{x}\"}}"))), [2156.0, 616.0, 308.0]);
        assert_eq!([("main", "in"), ("main", "out"), ("helper", "in"), ("helper", "out")].map(|(c, w)| own(&format!("link_bytes_total{{card=\"{c}\",way=\"{w}\"}}"))), [308e3, 616e3, 92400.0, 123200.0]);
    }

    #[test]
    fn in_order_of_arrival() {
        let port = up(1, 2);
        let first = send(port, "POST", "/v1/chat/completions", &question(&"x".repeat(400), ""));
        wait(port, "/slots", "the first one is there", |j| busy(j) == 1);
        let mut all = vec![];
        for i in 0..4 {
            all.push(send(port, "POST", "/v1/chat/completions", &question(&format!("no. {i}"), "")));
            wait(port, "/status", "one more waits", |j| num(j, "queued") == (i + 1) as f64);
        }
        rest(first);
        let tasks: Vec<f64> = all.into_iter().enumerate().map(|(i, s)| { let r = J::parse(&rest(s).1).unwrap(); assert_eq!(text(&r, "choices.0.message.content"), format!("no. {i}")); num(&look(port, "/slots"), "0.id_task") }).collect();
        assert!(tasks.windows(2).all(|t| t[0] <= t[1]) && tasks[3] == 5.0, "{tasks:?}");
    }

    #[test]
    fn whoever_leaves_frees_the_slot() {
        let port = up(1, 2);
        // while the answer is written
        let s = send(port, "POST", "/v1/chat/completions", &question(&"x".repeat(9000), ",\"stream\":true"));
        wait(port, "/slots", "it writes", |j| num(j, "0.next_token.0.n_decoded") > 3.0);
        // one waits, and leaves before its turn
        let w = send(port, "POST", "/v1/chat/completions", &question("never", ""));
        wait(port, "/status", "one waits", |j| num(j, "queued") == 1.0);
        drop(w);
        wait(port, "/status", "it is gone", |j| num(j, "queued") == 0.0);
        assert_eq!(busy(&look(port, "/slots")), 1);
        drop(s);
        wait(port, "/slots", "the slot is free", |j| busy(j) == 0);
        // while the prompt is read
        let s = send(port, "POST", "/v1/chat/completions", &question(&"y".repeat(19_000), ""));
        wait(port, "/slots", "it reads", |j| busy(j) == 1 && num(j, "0.next_token.0.n_decoded") == 0.0);
        assert_eq!(text(&look(port, "/status"), "phase"), "prefill");
        drop(s);
        wait(port, "/stats", "idle", |j| num(j, "active") == 0.0);
        assert!(num(&look(port, "/slots"), "0.next_token.0.n_decoded") == 0.0 && metric(port, "tokens_predicted_total") < 4000.0);
        assert_eq!(text(&ask(port, "ok", "").1, "choices.0.message.content"), "ok");
    }

    /// What comes back on a connection until it is closed.
    fn hear(mut s: &TcpStream) -> String { let mut b = vec![]; let _ = s.read_to_end(&mut b); String::from_utf8(b).unwrap() }
    fn open(port: u16, begin: &str) -> TcpStream {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        s.write_all(begin.as_bytes()).unwrap();
        s
    }

    #[test]
    fn whoever_keeps_silent_keeps_nobody_out() {
        let port = up(1, 3);
        let chat = send(port, "POST", "/v1/chat/completions", &question(&"x".repeat(600), ""));
        wait(port, "/slots", "it writes", |j| num(j, "0.next_token.0.n_decoded") > 3.0);
        std::thread::sleep(SILENT); // until those that asked have gone
        // all places are taken, and nobody but the chat has said anything
        let all: Vec<TcpStream> = (1..MAX_CONNECTIONS).map(|_| open(port, "")).collect();
        std::thread::sleep(SILENT * 2);
        assert_eq!([get(port, "/health").0, get(port, "/health").0], [200; 2]);
        // one had to go, or two if the first question still had its place; the others may still ask, and the one being answered was left alone
        wait_for("one is closed", || all.iter().filter(|s| gone(s)).count(), |n| (1..=2).contains(n));
        let mut last = all.iter().rfind(|s| !gone(s)).unwrap();
        last.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        assert!(hear(last).starts_with("HTTP/1.1 200 OK"));
        assert_eq!(text(&J::parse(&rest(chat).1).unwrap(), "choices.0.message.content"), "x".repeat(600));
    }

    #[test]
    fn too_many_at_once() {
        let port = up(1, 5);
        let chat = || send(port, "POST", "/v1/chat/completions", &question(&"x".repeat(9000), ""));
        let mut all: Vec<TcpStream> = (1..MAX_CONNECTIONS).map(|_| chat()).collect();
        wait(port, "/stats", "all but one place are taken", |j| num(j, "active") == (MAX_CONNECTIONS - 1) as f64);
        std::thread::sleep(SILENT); // until the one that asked has gone
        all.push(chat());
        let answer = hear(&open(port, ""));
        assert!(answer.starts_with("HTTP/1.1 503") && answer.contains("too many requests at once"), "{answer}");
        // whoever is being answered keeps the place; and when they leave, there is room again
        assert!(all.iter().all(|s| !gone(s)));
        drop(all);
        wait_for("room again", || open(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"), |s| hear(s).starts_with("HTTP/1.1 200"));
    }
    fn wait_for<T>(what: &str, get: impl Fn() -> T, f: impl Fn(&T) -> bool) { for _ in 0..1000 { if f(&get()) { return; } std::thread::sleep(Duration::from_millis(5)); } panic!("{what}: never"); }

    #[test]
    fn a_request_comes_in_one_go() {
        let port = up(1, 0);
        let begun = Instant::now();
        let half = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n";
        let (head, body) = (open(port, half), open(port, &format!("{half}\r\n{{\"messages\"")));
        // a byte now and then does not help
        let mut drip = open(port, half);
        while begun.elapsed() < AT_ONCE * 5 && drip.write_all(b"X").is_ok() { std::thread::sleep(Duration::from_millis(100)); }
        assert!(begun.elapsed() < AT_ONCE * 5);
        for s in [head, body] { let a = hear(&s); assert!(a.starts_with("HTTP/1.1 408 Request Timeout") && a.contains("too long"), "{a}"); }
    }

    /// Nothing of the body has been sent here, so an answer shows that the server did not wait for it.
    #[test]
    fn refused_before_the_body_is_read() {
        let port = up(1, 0);
        let ask = |method: &str, path: &str, host: &str, len: usize| { let b = Instant::now(); let a = hear(&open(port, &format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nExpect: 100-continue\r\nContent-Length: {len}\r\n\r\n"))); assert!(b.elapsed() < AT_ONCE * 5); a.split(' ').nth(1).unwrap_or("").to_string() };
        assert_eq!(ask("POST", "/v1/chat/completions", "evil.example", 1000), "403");
        assert_eq!(ask("POST", "/v1/chat/completions", "localhost", MAX_BODY + 1), "413");
        assert_eq!((ask("POST", "/v1/embeddings", "localhost", 1000), ask("POST", "/slots", "localhost", 1000), ask("GET", "/health", "localhost", 5)), ("404".into(), "405".into(), "200".into()));
        // a client that sends all of it first still gets to read why
        let all = "x".repeat(8 << 20);
        let a = hear(&open(port, &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nContent-Length: {}\r\n\r\n{all}", all.len())));
        assert!(a.starts_with("HTTP/1.1 403") && a.contains("evil.example"), "{a}");
        // one that waits for the word to go on gets it
        let body = question("hi", "");
        let mut s = open(port, &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", body.len()));
        let mut b = [0; 25];
        s.read_exact(&mut b).unwrap();
        assert_eq!(&b, b"HTTP/1.1 100 Continue\r\n\r\n");
        s.write_all(body.as_bytes()).unwrap();
        assert!(hear(&s).starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn limits_and_stop_strings() {
        let port = up(2, 0);
        let (_, r) = ask(port, "one two END three", ",\"stop\":[\"END\"]");
        assert_eq!((text(&r, "choices.0.message.content"), text(&r, "choices.0.finish_reason")), ("one two ".into(), "stop".into()));
        // what could have become one comes after all
        let (_, r) = ask(port, "the EN", ",\"stop\":\"END\"");
        assert_eq!((text(&r, "choices.0.message.content"), text(&r, "choices.0.finish_reason")), ("the EN".into(), "stop".into()));
        let (_, r) = ask(port, "abcdef", ",\"max_tokens\":4");
        assert_eq!((text(&r, "choices.0.message.content"), text(&r, "choices.0.finish_reason"), num(&r, "usage.completion_tokens")), ("abcd".into(), "length".into(), 4.0));
        // a limit for the thoughts, and JSON whatever the model would like to write
        let (_, r) = ask(port, "[THINK]abcdef", ",\"reasoning_budget_tokens\":2,\"max_tokens\":7");
        assert_eq!((text(&r, "choices.0.message.reasoning_content"), text(&r, "choices.0.message.content")), ("ab".into(), "def".into()));
        let (_, r) = ask(port, "{\"a\": 5}", ",\"response_format\":{\"type\":\"json_object\"}");
        assert_eq!(text(&r, "choices.0.message.content"), "{\"a\": 5}");
        for (bad, why) in [("{\"messages\":[]}", "empty"), ("{", "bad JSON"), (&question(&"z".repeat(19_950), "")[..], "exceeds the available context size"),
            (r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}"#, "cannot be opened"),
            (r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}]}]}"#, "does not fetch links")] {
            let (code, b) = rest(send(port, "POST", "/v1/chat/completions", bad));
            assert!(code == 400 && b.contains(why), "{code} {b}");
        }
        assert_eq!(rest(send(port, "POST", "/v1/responses", r#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA"}]}]}"#)).0, 400);
    }

    #[test]
    fn pictures() {
        let port = up(2, 0);
        assert!(at(&look(port, "/health"), "vision").is_true() && at(&look(port, "/props"), "modalities.vision").is_true());
        assert_eq!(text(&look(port, "/v1/models"), "data.0.architecture.input_modalities.1"), "image");
        const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let chat = |more: &str| J::parse(&rest(send(port, "POST", "/v1/chat/completions", &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":[{more}{{\"type\":\"text\",\"text\":\"hello\"}}]}}]}}"))).1).unwrap();
        // one pixel is one token, and the end mark another
        let (with, without) = (chat(&format!("{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{PNG}\"}}}},")), chat(""));
        assert_eq!(num(&with, "usage.prompt_tokens"), num(&without, "usage.prompt_tokens") + 2.0);
        assert_eq!(text(&with, "choices.0.message.content"), "[IMG_END]hello");
        let (code, r) = rest(send(port, "POST", "/v1/responses", &format!("{{\"input\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"input_image\",\"image_url\":\"{PNG}\"}}]}}]}}")));
        assert!(code == 200 && r.contains("[IMG_END]"), "{r}");
    }

    #[test]
    fn streamed_thoughts_text_and_calls() {
        let port = up(2, 0);
        let answer = "[THINK]h[/THINK]Ok[TOOL_CALLS]ls[ARGS]{\"n\": 1}[TOOL_CALLS]ls[ARGS]";
        let tools = ",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ls\"}}]";
        let (code, b) = rest(send(port, "POST", "/v1/chat/completions", &question(answer, tools)));
        assert!(code == 200 && b.ends_with("data: [DONE]\n\n"));
        let e = events(&b);
        let id = text(&e[0], "id");
        let key = id.strip_prefix("chatcmpl-redchonk").unwrap();
        let (calls, e): (Vec<J>, Vec<J>) = e.into_iter().partition(|e| !at(e, "choices").arr().is_empty() && at(e, "choices.0.delta.tool_calls") != &J::Null);
        let deltas: Vec<String> = e.iter().filter(|e| !at(e, "choices").arr().is_empty()).map(|e| { assert_eq!((text(e, "id"), text(e, "object")), (id.clone(), "chat.completion.chunk".into())); at(e, "choices.0.delta").python() + " " + &at(e, "choices.0.finish_reason").python() }).collect();
        assert_eq!(deltas, [r#"{"role": "assistant", "content": ""} null"#, r#"{"reasoning_content": "h"} null"#, r#"{"content": "O"} null"#, r#"{"content": "k"} null"#,
            r#"{} "tool_calls""#]);
        let call = |e: &J| at(e, "choices.0.delta.tool_calls.0").python();
        let begin = |i: usize| format!(r#"{{"index": {i}, "id": "call_{key}-{i}", "type": "function", "function": {{"name": "ls", "arguments": ""}}}}"#);
        let more = |i: usize, t: &str| format!(r#"{{"index": {i}, "function": {{"arguments": {}}}}}"#, q(t));
        assert_eq!(calls.iter().map(call).collect::<Vec<_>>(), [begin(0), more(0, "{"), more(0, "\""), more(0, "n"), more(0, "\""), more(0, ":"), more(0, " 1"), more(0, "}"), begin(1), more(1, "{}")]);
        let (n, last) = (e.len(), e.last().unwrap());
        assert_eq!((num(last, "usage.completion_tokens"), num(&e[n - 2], "timings.predicted_n"), num(&e[n - 2], "timings.draft_n"), num(&e[n - 2], "timings.draft_n_accepted")), (22.0, 22.0, 44.0, 22.0));
        // the same through the Responses API
        let body = format!("{{\"input\":{},\"stream\":true,\"tools\":[{{\"type\":\"function\",\"name\":\"ls\"}}]}}", q(answer));
        let e = events(&rest(send(port, "POST", "/v1/responses", &body)).1);
        let mut kinds: Vec<String> = e.iter().map(|e| text(e, "type").trim_start_matches("response.").to_string()).collect();
        assert_eq!(e.iter().filter(|e| text(e, "type") == "response.function_call_arguments.delta").map(|e| text(e, "delta")).collect::<Vec<_>>().concat(), "{\"n\": 1}{}");
        kinds.dedup_by(|a, b| a == b && a.starts_with("function_call"));
        assert_eq!(kinds, ["created", "in_progress", "output_item.added", "reasoning_summary_part.added", "reasoning_summary_text.delta", "reasoning_summary_text.done", "reasoning_summary_part.done", "output_item.done",
            "output_item.added", "content_part.added", "output_text.delta", "output_text.delta", "output_text.done", "content_part.done", "output_item.done",
            "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done", "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done", "completed"]);
        assert_eq!(num(e.last().unwrap(), "response.usage.output_tokens_details.reasoning_tokens"), 1.0);
    }

    #[test]
    fn a_failure_reaches_the_client() {
        let port = up(1, 0);
        let (code, r) = ask(port, "abc!!the card fell off", "");
        assert_eq!((code, text(&r, "error.message"), text(&r, "error.type")), (500, "the card fell off".into(), "engine_error".into()));
        let e = events(&rest(send(port, "POST", "/v1/chat/completions", &question("abc!!the card fell off", ",\"stream\":true"))).1);
        assert_eq!((e.len(), text(e.last().unwrap(), "error.message")), (5, "the card fell off".into()));
        let e = events(&rest(send(port, "POST", "/v1/responses", "{\"input\":\"abc!!the card fell off\",\"stream\":true}")).1);
        assert_eq!((text(e.last().unwrap(), "type"), text(e.last().unwrap(), "response.error.message")), ("response.failed".into(), "the card fell off".into()));
        // and the slot goes on
        assert_eq!(text(&ask(port, "ok", "").1, "choices.0.message.content"), "ok");
    }

    #[test]
    fn chats_go_on_where_they_were() {
        let port = up(2, 2);
        // the spaces in the arguments are the model's own; the client sends them back without
        let first = "[THINK]hm[/THINK]Listing.[TOOL_CALLS]ls[ARGS]{\"n\":  1}";
        let tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ls\"}}]";
        // another chat has the first slot meanwhile
        let other = send(port, "POST", "/v1/chat/completions", &question(&"x".repeat(100), ""));
        wait(port, "/slots", "the other one is there", |j| busy(j) == 1);
        let (_, a) = ask(port, first, tools);
        let (p, w) = (num(&a, "usage.prompt_tokens"), num(&a, "usage.completion_tokens"));
        let b = J::parse(&rest(other).1).unwrap();
        let slots = look(port, "/slots");
        assert_eq!([0, 1].map(|i| num(&slots, &format!("{i}.n_prompt_tokens"))), [num(&b, "usage.prompt_tokens"), p]);
        let back = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":\"Listing.\",\"reasoning_content\":\"hm\",\"tool_calls\":[{{\"id\":\"1\",\"function\":{{\"name\":\"ls\",\"arguments\":\"{{\\\"n\\\":1}}\"}}}}]}},{{\"role\":\"tool\",\"tool_call_id\":\"1\",\"content\":\"a.txt\"}}]{tools}}}", q(first));
        let c = J::parse(&rest(send(port, "POST", "/v1/chat/completions", &back)).1).unwrap();
        assert_eq!(num(&c, "usage.prompt_tokens_details.cached_tokens"), p + w);
        // a client that leaves the thoughts out, and the id is one of its own: the same chat
        let lost = back.replace(",\"reasoning_content\":\"hm\"", "");
        let c = J::parse(&rest(send(port, "POST", "/v1/chat/completions", &lost)).1).unwrap();
        assert!(lost != back && num(&c, "usage.prompt_tokens_details.cached_tokens") >= p + w);
        let c = J::parse(&rest(send(port, "POST", "/v1/chat/completions", &lost.replacen('{', "{\"preserve_thinking\":false,", 1))).1).unwrap();
        assert!(num(&c, "usage.prompt_tokens_details.cached_tokens") <= p);
        let c = J::parse(&rest(send(port, "POST", "/v1/chat/completions", &back)).1).unwrap();
        // it went on in the slot it had
        assert_eq!(num(&look(port, "/slots"), "1.n_prompt_tokens"), num(&c, "usage.prompt_tokens"));
        // long chats with little in common do not push each other out
        let long = ["a", "b", "c"].map(|x| num(&ask(port, &format!("{}!!", x.repeat(3000)), ",\"max_tokens\":1").1, "usage.prompt_tokens"));
        let slots = look(port, "/slots");
        let mut shown = [0, 1].map(|i| num(&slots, &format!("{i}.n_prompt_tokens")));
        shown.sort_by(f64::total_cmp);
        assert_eq!((shown, num(&slots, "0.id_task") != num(&slots, "1.id_task")), ([long[1], long[2]], true));
    }

    /// Thoughts that would make a chat too long stay out. The server holds 20,000 tokens.
    #[test]
    fn put_back_only_if_it_fits() {
        let port = up(1, 0);
        let (_, a) = ask(port, &format!("[THINK]{}[/THINK]ok", "h".repeat(9_000)), "");
        assert_eq!(text(&a, "choices.0.message.content"), "ok");
        let next = |n: usize| { let (code, r) = rest(send(port, "POST", "/v1/chat/completions", &format!("{{\"max_tokens\":1,\"messages\":[{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":\"ok\"}},{{\"role\":\"user\",\"content\":\"{}\"}}]}}", q(&format!("[THINK]{}[/THINK]ok", "h".repeat(9_000))), "x".repeat(n)))); (code, num(&J::parse(&r).unwrap(), "usage.prompt_tokens")) };
        let (short, long) = (next(100), next(5_000));
        assert!(short.0 == 200 && short.1 > 18_000.0, "{short:?}");
        assert!(long.0 == 200 && long.1 < 15_000.0, "{long:?}");
    }

    #[test]
    fn what_watching_programs_ask_for() {
        let port = up(2, 0);
        let h = look(port, "/health");
        assert_eq!((text(&h, "status"), text(&h, "engine"), text(&h, "arch"), num(&h, "max_ctx"), num(&h, "slots")), ("ok".into(), "redchonk".into(), "nemochonk".into(), 20_000.0, 2.0));
        assert_eq!(["main_experts", "helper_experts", "total_experts"].map(|k| num(&h, k)), [5000.0, 3000.0, 14336.0]);
        assert_eq!(at(&h, "vram_experts"), &J::Null); // see `serve`
        let (_, r) = ask(port, "hello", "");
        let s = look(port, "/slots");
        assert_eq!((s.arr().len(), num(&s, "0.n_ctx"), num(&s, "0.n_prompt_tokens"), num(&s, "0.next_token.0.n_decoded"), num(&s, "1.n_prompt_tokens")), (2, 20_000.0, num(&r, "usage.prompt_tokens"), 6.0, 0.0));
        assert_eq!((num(&look(port, "/props"), "total_slots"), num(&look(port, "/props"), "default_generation_settings.n_ctx")), (2.0, 20_000.0));
        assert_eq!((text(&look(port, "/v1/models"), "data.0.id"), num(&look(port, "/v1/models/NemoChonk-Nano-Test"), "meta.n_ctx"), num(&look(port, "/v1/context"), "n_ctx")), ("NemoChonk-Nano-Test".into(), 20_000.0, 20_000.0));
        assert_eq!((metric(port, "prompt_tokens_total"), metric(port, "tokens_predicted_total"), metric(port, "n_tokens_max")), (num(&r, "usage.prompt_tokens"), 6.0, num(&r, "usage.total_tokens")));
        assert_eq!((num(&look(port, "/stats"), "last.predicted_n"), num(&look(port, "/status"), "generated")), (6.0, 6.0));
        assert_eq!((get(port, "/nothing").0, rest(send(port, "POST", "/slots", "")).0), (404, 405));
    }

    #[test]
    fn the_dashboard() {
        let port = up(2, 0);
        let (code, page) = get(port, "/");
        assert!(code == 200 && page.starts_with("<!doctype html>") && page.ends_with("</html>\n") && !page.contains("https://"));
        let mut head = String::new();
        send(port, "GET", "/", "").read_to_string(&mut head).unwrap();
        assert!(head.contains("\r\nContent-Type: text/html; charset=utf-8\r\n") && head.contains("default-src 'none'"));
        let (_, r) = ask(port, "a secret word", "");
        ask(port, "another one", ",\"max_tokens\":3");
        // the engine's own numbers follow its next look at the queue
        let d = wait(port, "/dashboard", "both are counted", |j| num(j, "guesses.1") == 34.0 && !at(j, "past").arr().is_empty());
        assert_eq!((text(&d, "state"), num(&d, "ctx"), num(&d, "waiting"), at(&d, "sees").is_true()), ("ok".into(), 20_000.0, 0.0, true));
        assert_eq!((num(&d, "totals.requests"), num(&d, "totals.tokens"), num(&d, "totals.wrote"), num(&d, "last.predicted_n")), (2.0, 17.0, 17.0, 3.0));
        assert_eq!((num(&d, "requests.0.wrote"), text(&d, "requests.0.end"), num(&d, "requests.1.prompt"), text(&d, "requests.1.end")), (3.0, "length".into(), num(&r, "usage.prompt_tokens"), "stop".into()));
        assert_eq!((num(&d, "requests.1.on_cards"), num(&d, "requests.1.guesses.0"), at(&d, "requests.1.from")), (90.0, 14.0, &J::Null));
        assert_eq!(([0, 1, 2].map(|i| num(&d, &format!("used.{i}"))), [0, 1, 2].map(|i| num(&d, &format!("experts.{i}")))), ([119.0, 34.0, 17.0], [5000.0, 3000.0, 14336.0]));
        assert_eq!((num(&d, "links.0.1"), num(&d, "moved.0"), num(&d, "places.0.0"), num(&d, "places.1.1")), (34000.0, 51.0, 17.0, 0.0));
        assert_eq!((at(&d, "slots").arr().len(), at(&d, "slots.0.phase").str(), at(&d, "stored"), at(&d, "past.0").arr().len()), (2, Some("idle"), &J::Null, 10));
        assert!(!d.python().contains("secret")); // numbers only
        // switched off
        let s = Server::open(&[0], "x".into(), vec![], "127.0.0.1", false).unwrap();
        assert_eq!((get(s.ports[0], "/").0, get(s.ports[0], "/dashboard").0, get(s.ports[0], "/stats").0), (404, 404, 200));
    }

    /// To look at the dashboard without a model: REDCHONK_SHOW=8092 cargo test --release show_the_dashboard -- --ignored
    /// (REDCHONK_SHOW=8092,0000:0b:00.0,0000:08:00.0 with the sensors of these cards). It writes what it is asked, at most 20 minutes.
    #[test]
    #[ignore]
    fn show_the_dashboard() {
        let show = std::env::var("REDCHONK_SHOW").expect("REDCHONK_SHOW is a port");
        let mut w = show.split(',');
        let s = Server::open(&[w.next().unwrap().parse().unwrap()], "NemoChonk-Nano-Test".into(), vec![], "127.0.0.1", true).unwrap();
        let cards: Vec<Card> = w.map(|pci| Card::new("AMD Radeon RX 7900 XTX", pci, 256.0)).collect();
        let mut e = Fake::new(2, 20_000, 50, Duration::from_millis(8), Box::new(|a| script(&a.ids)));
        e.helped = cards.len() != 1;
        s.look_at(cards, Some(std::path::Path::new("/")), true);
        std::thread::spawn(move || s.run(Box::new(e), Tokenizer::tiny()));
        std::thread::sleep(Duration::from_secs(1200));
    }

    #[test]
    fn requests_wait_while_the_model_loads() {
        let s = Server::open(&[0], "x".into(), vec![], "127.0.0.1", true).unwrap();
        let port = s.ports[0];
        assert_eq!((get(port, "/health").0, get(port, "/slots")), (503, (200, "[]".into())));
        let d = look(port, "/dashboard");
        assert_eq!((text(&d, "state"), num(&d, "ctx"), at(&d, "slots").arr().len(), at(&d, "past").arr().len()), ("loading".into(), 0.0, 0, 0));
        let r = std::thread::spawn(move || ask(port, "early", ""));
        wait(port, "/stats", "it is there", |j| num(j, "active") == 1.0);
        std::thread::spawn(move || s.run(Box::new(Fake::new(1, 1000, 50, Duration::ZERO, Box::new(|a| script(&a.ids)))), Tokenizer::tiny()));
        assert_eq!(text(&r.join().unwrap().1, "choices.0.message.content"), "early");
    }

    #[test]
    fn numbers_of_an_answer() {
        let stats = Stats { passes: 10, lookups: 1000, helper: 200, cold: 70, guesses: 12, right: 7 };
        let mut r = Report { finish: "stop", prompt: 100, cached: 40, written: 30, read: true, read_ms: 50.0, write_ms: 200.0, stats, ..Report::default() };
        for want in ["\"draft_n\":12", "\"draft_n_accepted\":7", "\"predicted_per_second\":145.0", "\"prompt_n\":60"] { assert!(r.timings().contains(want), "{want}: {}", r.timings()); }
        assert_eq!(r.line(), "read 60 of 100 tokens in 0.05 s, 40 cached | wrote 30 at 145.0 tok/s, 3.00 per pass, 93% of experts in VRAM (73% main card, 20% helper), 7% on the CPU | stop");
        (r.restored, r.rules, r.redrawn, r.finish) = (Some("RAM"), Some("JSON"), 4, "cancelled");
        assert!(r.line().contains("40 cached (conversation restored) | wrote") && r.line().ends_with(" | JSON, 4 tokens redrawn | cancelled"));
    }

    #[test]
    fn only_this_pc_and_trusted_names() {
        let mine = ["llm.lan".to_string()];
        let ok = |h: &str, o: Option<&str>| welcome(h, o, &mine).is_ok();
        for h in ["127.0.0.1:8083", "localhost", "LOCALHOST:8083", "[::1]:8083", "192.168.1.5:8080", "[fe80::1]:8080", "llm.lan:8080"] { assert!(ok(h, None), "{h}"); }
        for h in ["", "evil.example:8083", "127.0.0.1.evil.example", "localhost.evil.example", "1.2.3", "[evil]", "x.llm.lan"] { assert!(!ok(h, None), "{h}"); }
        for o in ["http://localhost:3000", "http://127.0.0.1", "https://llm.lan"] { assert!(ok("127.0.0.1:8083", Some(o)), "{o}"); }
        for o in ["https://evil.example", "null", "http://192.168.1.5:8080", "http://6.6.6.6"] { assert!(!ok("127.0.0.1:8083", Some(o)), "{o}"); }
        assert!(welcome("llm.lan", None, &[]).is_err());
        // the dashboard's own page, opened from another PC: only at an address, and only the same one
        assert!(ok("192.168.1.5:8082", Some("http://192.168.1.5:8082")) && ok("[fe80::1]:8082", Some("http://[fe80::1]:8082")));
        for (h, o) in [("192.168.1.5:8082", "http://192.168.1.5:8083"), ("192.168.1.5:8082", "http://192.168.1.6:8082"), ("192.168.1.5:8082", "https://192.168.1.5:8082"), ("evil.example:8082", "http://evil.example:8082")] { assert!(!ok(h, Some(o)), "{h} {o}"); }
    }
}
