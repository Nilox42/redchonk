// RedChonk: an inference engine for one model, NemoChonk Nano 95B A7B, on one or two Radeon RX 7900 XTX. See README.md.
mod board;
mod cpu;
mod crew;
mod disk;
mod drafter;
mod engine;
#[cfg(test)]
mod fake;
mod gguf;
mod grammar;
mod guess;
mod hip;
mod json;
mod mem;
mod nemochonk;
mod picture;
mod prompt;
mod responses;
mod run;
mod sample;
mod scope;
mod server;
mod source;
mod store;
mod tok;
mod unicode;

use prompt::{Answer, Memory, Piece, Start};
use run::{Ask, End, Engine, Listener, Penalty, Sampling, Stats, Why};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{atomic::AtomicBool, mpsc::{channel, Sender}, Arc};
use std::time::Instant;

/// From Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const USAGE: &str = "RedChonk - NemoChonk Nano 95B A7B on this PC, with one or two Radeon RX 7900 XTX

  redchonk serve [--port 8082] [--bind ADDR] [--hosts NAME,NAME]     OpenAI-compatible server
                 --port: one or more, with commas; --bind: 127.0.0.1 is this PC only (default), 0.0.0.0 the network
                 --hosts: names under which a proxy on this PC is reached
                 --dashboard none: without the page at http://127.0.0.1:8082/ that shows what the engine does and has a small chat
                 --thoughts as-sent: if a program leaves the model's earlier thoughts out of a chat, do not put them back
  redchonk chat [TEXT] [--file DOCUMENT] [--picture FILE] [--system TEXT] [--effort none|low|high|max] [--n 2048]
                 one answer, printed as it is written; without TEXT a conversation, line by line
  redchonk bench [--pp 2048,8192,32768] [--tg 300] [--rounds 2] [--text FILE]   speed of reading, of writing one answer, two and three at once
  redchonk check [--at 60,3000] [--n 12] [--text FILE]               do both ways through the model give the same answers?
  redchonk same [--at 900,5000] [--n 200] [--text FILE]              does guessing ahead leave the text unchanged?
  redchonk logits --ids FILE --out FILE [--from N]                   the scores after every token, to compare with other engines
                 all three also with --picture FILE, which then stands after the first 30 tokens
  redchonk lab                                                       experiments from standard input: see `lab` in src/trial.rs
  redchonk see PICTURE [--out FILE]                                  what the picture reader alone makes of a picture
  redchonk tokens TEXT | --file FILE [--n N]                         token ids
  redchonk prompt FILE...                                            the prompt made of a request (JSON)
  redchonk --version

Engine:   --model FILE (or REDCHONK_MODEL)  --draft FILE|none (DFlash2 draft model; without it the one beside the model)
          --eyes FILE|none (the picture reader, mmproj-*.gguf; without it the one beside the model)
          --ctx 409600 (longest conversation in tokens)  --slots 2 (conversations at once, 1 to 3)  --chunk 2048 (tokens of a prompt read at once)
          --reserve 0.5  --reserve-helper 0.3 (GiB left free on the main card and on the helper; 0.5 more on a card that also draws the desktop)  --park 8 (GiB of RAM for conversations set aside)
          --disk FOLDER|none  --disk-size 60 (GiB; there conversations of 8,192 tokens and more outlive the engine; without --disk they do not)
          --main PCI  --helper PCI|none (which cards; the main one is the one with the fastest link)  --threads N (default: the processor's cores)  --profile FILE (which experts are busy, kept between starts)
Sampling: --temp 0.7  --top-p 0.95  --min-p 0.005  --top-k 0  --seed N  --repeat 1.0  --window 64  --frequency 0  --presence 0";
const OPTIONS: [&str; 43] = ["dashboard", "thoughts", "disk", "disk-size", "eyes", "picture", "ids", "out", "from", "model", "draft", "ctx", "slots", "chunk", "reserve", "reserve-helper", "park", "main", "helper", "threads", "profile", "port", "bind", "hosts", "file", "system", "effort", "n", "pp", "tg", "rounds", "text", "at",
    "temp", "top-p", "min-p", "top-k", "seed", "repeat", "window", "frequency", "presence", "help"];

struct Args { pos: Vec<String>, opt: HashMap<String, String> }
impl Args {
    fn parse(mut it: impl Iterator<Item = String>) -> Result<Args, String> {
        let (mut pos, mut opt) = (vec![], HashMap::new());
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                Some("help") => return Err(USAGE.into()),
                Some(k) if !OPTIONS.contains(&k) => return Err(format!("--{k} is unknown: redchonk --help lists the options")),
                Some(k) => { let v = it.next().ok_or_else(|| format!("--{k} needs a value"))?; opt.insert(k.to_string(), v); }
                None => pos.push(a),
            }
        }
        Ok(Args { pos, opt })
    }
    fn str(&self, k: &str) -> Option<&str> { self.opt.get(k).map(|s| s.as_str()) }
    fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        match self.opt.get(k) { None => Ok(d), Some(v) => v.parse().map_err(|_| format!("--{k}: '{v}' is not a valid number")) }
    }
    fn list<T: std::str::FromStr>(&self, k: &str, d: &str) -> Result<Vec<T>, String> {
        self.str(k).unwrap_or(d).split(',').map(|v| v.trim().parse().map_err(|_| format!("--{k}: '{v}' is not a valid number"))).collect()
    }
    /// The picture in a file, if --picture names one.
    fn picture(&self) -> Result<Option<Arc<picture::Picture>>, String> {
        self.str("picture").map(|f| Ok(Arc::new(picture::Picture::new(1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)))).transpose()
    }
    /// Bytes, given in GiB.
    fn gib(&self, k: &str, d: f64) -> Result<f64, String> { self.num(k, d).and_then(|x| if x >= 0.0 && x < 1024.0 { Ok(x) } else { Err(format!("--{k}: {x} GiB make no sense")) }) }
    /// The text of a file, if the option names one.
    fn read(&self, k: &str) -> Result<Option<String>, String> { self.str(k).map(|f| std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))).transpose() }
    fn sampling(&self, temp: f32) -> Result<Sampling, String> {
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Ok(Sampling { temp: self.num("temp", temp)?, top_p: self.num("top-p", 0.95)?, min_p: self.num("min-p", 0.005)?, top_k: self.num("top-k", 0)?, seed: self.num("seed", seed)?, fixed: self.str("seed").is_some(),
            penalty: Penalty { repeat: self.num("repeat", 1.0)?, window: self.num("window", 64)?, frequency: self.num("frequency", 0.0)?, presence: self.num("presence", 0.0)? } })
    }
}

fn model_file(a: &Args) -> Result<PathBuf, String> {
    a.str("model").map(PathBuf::from).or_else(|| std::env::var_os("REDCHONK_MODEL").map(PathBuf::from)).ok_or_else(|| "which model file? Use --model FILE or set REDCHONK_MODEL".into())
}
/// The picture reader: --eyes, or the one in the model's folder.
fn eyes_file(a: &Args) -> Result<Option<PathBuf>, String> {
    Ok(match a.str("eyes") { Some("none") => None, Some(f) => Some(PathBuf::from(f)), None => { let m = model_file(a)?; gguf::eyes_near(if m.is_dir() { &m } else { m.parent().unwrap_or(&m) }) } })
}
fn tokenizer(a: &Args) -> Result<tok::Tokenizer, String> { tok::Tokenizer::load(&gguf::Gguf::open(&model_file(a)?)?) }

extern "C" { fn flock(fd: i32, how: i32) -> i32; fn _exit(code: i32) -> !; }
/// Two engines do not fit into the cards, and the second would take away what the first one still needs. The lock goes with the process.
fn only_one() -> Result<(), String> {
    use std::os::fd::IntoRawFd;
    let f = "/tmp/redchonk.lock";
    let fd = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(f).map_err(|e| format!("{f}: {e}"))?.into_raw_fd();
    if unsafe { flock(fd, 2 | 4) } == 0 { Ok(()) } else { Err("another RedChonk is running: only one fits into the cards. Stop it first.".into()) } // LOCK_EX | LOCK_NB
}

/// A card of which more is in use before the engine takes anything also draws a desktop. An idle card, and this program's own start, stay far below it.
const DESKTOP: usize = 320 << 20;
/// GiB to leave free on a card of which others hold so many bytes. What a desktop needs changes: 1.0 to 1.5 GiB were seen in one evening. Where it finds no
/// room, the driver moves memory of the card out to RAM, and the desktop and the engine stand still for minutes.
fn room(usual: f64, held: usize) -> f64 { if held > DESKTOP { usual + 0.5 } else { usual } }

/// The model's file, the draft model's, and the settings: all an engine needs. From here on the cards are in use.
fn open(a: &Args) -> Result<(&'static gguf::Gguf, Option<gguf::Gguf>, engine::Options), String> {
    cpu::check()?;
    only_one()?;
    let eyes = eyes_file(a)?;
    if eyes.is_some() { picture::prepare(); }
    let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&model_file(a)?)?)); // experts are read again if RAM fails
    let draft = match a.str("draft") { Some("none") => None, Some(f) => Some(gguf::Gguf::open(Path::new(f))?),
        // another engine's draft model may lie there too
        None => { let all = gguf::drafts_near(&g.dir); let fits = all.iter().filter_map(|f| gguf::Gguf::open(f).ok()).find(drafter::fits); if fits.is_none() && !all.is_empty() { eprintln!("no draft model beside the model is the one this engine knows (tools/draft_model.py makes it)"); } fits } };
    let slots = a.num("slots", 2usize)?;
    if !(1..=engine::MOST_SLOTS).contains(&slots) { return Err(format!("--slots {slots}: it is 1 to {}", engine::MOST_SLOTS)); }
    let mut opt = engine::Options {
        eyes,
        ctx: a.num("ctx", 409600)?, slots, chunk: a.num("chunk", 2048usize)?.clamp(256, 2048).next_multiple_of(128),
        reserve: a.gib("reserve", 0.5)?, reserve_helper: a.gib("reserve-helper", 0.3)?, park: (a.gib("park", 8.0)? * (1u64 << 30) as f64) as usize,
        threads: a.num("threads", cpu::cores().len())?.clamp(1, 64), profile: Some(a.str("profile").map_or_else(|| g.dir.join("redchonk.eprof"), PathBuf::from)), learn: false, disk: None,
    };
    hip::init(a.str("main"), a.str("helper"))?;
    let card = |c| { let g = hip::gpu(c); format!("{} at {} ({:.0} GiB)", g.name, g.pci, g.total as f64 / (1u64 << 30) as f64) };
    eprintln!("RedChonk {VERSION} on {}{}, processor with {} cores{}", card(hip::MAIN), if hip::helped() { format!(", helped by {}", card(hip::HELPER)) } else { String::new() }, cpu::cores().len(), if draft.is_none() { ", no draft model" } else { "" });
    for (c, name, option, free) in [(hip::MAIN, "main", "reserve", &mut opt.reserve), (hip::HELPER, "helper", "reserve-helper", &mut opt.reserve_helper)] {
        if a.str(option).is_some() || c == hip::HELPER && !hip::helped() { continue; }
        let held = hip::held(c);
        *free = room(*free, held);
        if held > DESKTOP { eprintln!("  other programs hold {:.1} GiB of the {name} card, such as the desktop: {:.1} GiB more stay free for them (--{option})", held as f64 / (1u64 << 30) as f64, *free); }
    }
    Ok((g, draft, opt))
}
/// `learn`: what it does counts for where the experts are at the next start.
fn load(a: &Args, learn: bool) -> Result<(Box<dyn Engine>, tok::Tokenizer), String> {
    let t = Instant::now();
    let (g, draft, mut opt) = open(a)?;
    opt.learn = learn;
    // the texts of tests are nobody's conversations
    if learn { opt.disk = a.str("disk").filter(|d| *d != "none").map(|d| Ok::<_, String>((PathBuf::from(d), (a.gib("disk-size", 60.0)? * (1u64 << 30) as f64) as usize))).transpose()?; }
    let tk = tok::Tokenizer::load(g)?;
    let mut e = engine::start(g, draft.as_ref(), opt)?;
    e.set_usual(tk.usual());
    let (main, helper, all) = e.experts();
    eprintln!("  ready after {:.1} s: {} conversation(s) of up to {} tokens at once; of {all} experts {main} are on the main card, {helper} on the helper", t.elapsed().as_secs_f32(), e.slots(), e.max_ctx());
    Ok((e, tk))
}

/// Tokens per pass, and who had the experts.
fn shares(s: &Stats, written: usize) -> String {
    let share = |x: u64| 100.0 * x as f64 / s.lookups.max(1) as f64;
    format!("{:.2} tokens per pass ({} of {} guesses right), experts: {:.1}% main card, {:.1}% helper, {:.1}% CPU", written as f64 / s.passes.max(1) as f64, s.right, s.guesses, share(s.lookups - s.helper - s.cold), share(s.helper), share(s.cold))
}

// ---------------------------------------------------------------- chat
/// Prints an answer as it is written, thoughts included, and keeps it.
struct Screen { tk: Arc<tok::Tokenizer>, read: (usize, f64), ids: Vec<u32>, to: Sender<(End, (usize, f64), Vec<u32>)> }
impl Listener for Screen {
    fn read(&mut self, cached: usize, ms: f64, _: Option<&'static str>) { self.read = (cached, ms); }
    fn token(&mut self, t: u32) -> bool {
        if t == tok::EOS { return false; }
        self.ids.push(t);
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(self.tk.bytes(t));
        let _ = o.flush();
        true
    }
    fn done(self: Box<Self>, end: End) { let _ = self.to.send((end, self.read, self.ids)); }
}

fn chat(a: &Args) -> Result<(), String> {
    let (first, document, pic) = (a.pos.get(1).cloned(), a.read("file")?, a.picture()?);
    let (sp, max, effort) = (a.sampling(0.7)?, a.num("n", 2048)?, a.str("effort").unwrap_or("low"));
    let (mut e, tk) = load(a, true)?;
    if pic.is_some() && !e.sees() { return Err("without the picture reader (--eyes) there is no --picture".into()); }
    let (tk, memory) = (Arc::new(tk), Memory::default());
    let look = |_: &str| pic.clone().ok_or("no picture".to_string());
    let said = |role: &str, t: &str| format!("{{\"role\":\"{role}\",\"content\":{}}}", json::q(t));
    let mut msgs: Vec<String> = a.str("system").map(|s| said("system", s)).into_iter().collect();
    let mut document = document.map_or(String::new(), |d| d + "\n\n");
    loop {
        let line = match &first { Some(t) => t.clone(), None => { eprint!("\n> "); let mut l = String::new(); if std::io::stdin().read_line(&mut l).map_err(|e| e.to_string())? == 0 { return Ok(()); } l.trim().to_string() } };
        if line.is_empty() { continue; }
        let text = std::mem::take(&mut document) + &line;
        msgs.push(if pic.is_some() && !msgs.iter().any(|m| m.contains("\"type\":\"image\"")) { format!("{{\"role\":\"user\",\"content\":[{{\"type\":\"image\",\"image\":\"\"}},{{\"type\":\"text\",\"text\":{}}}]}}", json::q(&text)) } else { said("user", &text) });
        let p = prompt::build(&json::J::parse(&format!("{{\"reasoning_effort\":{},\"messages\":[{}]}}", json::q(effort), msgs.join(",")))?, &tk, &memory, Some(&look))?;
        if p.ids.len() >= e.max_ctx() { return Err(format!("the conversation has {} tokens, more than --ctx allows", p.ids.len())); }
        let n = p.ids.len();
        let (to, end) = channel();
        e.begin(Ask { base: p.base, passing: if p.ids.ends_with(&[tok::THINK, tok::THINK_END]) { 2 } else { 0 }, ids: p.ids, pictures: p.pictures, max, sp, rules: None, sources: vec![], cancel: Arc::new(AtomicBool::new(false)), to: Box::new(Screen { tk: tk.clone(), read: (0, 0.0), ids: vec![], to }) });
        while e.busy() > 0 { e.step(); }
        let (end, (cached, ms), ids) = end.recv().map_err(|_| "the engine gave no answer")?;
        if let Why::Failed(x) = end.why { return Err(x); }
        eprintln!("\n\nread {} of {n} tokens in {:.2} s | wrote {} at {:.1} tok/s, {}", n - cached, ms / 1e3, end.written, end.written.saturating_sub(1) as f64 / (end.write_ms / 1e3).max(1e-9), shares(&end.stats, end.written));
        if first.is_some() { return Ok(()); }
        // the answer goes into the chat by what it says, and from the memory comes back as the tokens it was
        let (mut answer, mut pieces) = (Answer::new(&Start::Text, vec![], false, vec![]), vec![]);
        for &t in &ids { answer.token(t, tk.bytes(t), tk.is_special(t), &mut pieces); }
        answer.finish(&mut pieces);
        let (mut think, mut text) = (String::new(), String::new());
        for p in pieces { match p { Piece::Think(t) => think += &t, Piece::Text(t) => text += &t, Piece::Call { .. } => {} } }
        memory.add(prompt::meaning(&think, &text, std::iter::empty()), ids);
        msgs.push(format!("{{\"role\":\"assistant\",\"content\":{},\"reasoning_content\":{}}}", json::q(&text), json::q(&think)));
    }
}

// ---------------------------------------------------------------- bench
/// Notes when the tokens of one answer come.
struct Watch { i: usize, read_ms: f64, seen: Option<(Instant, Instant)>, to: Sender<(usize, Run)> }
struct Run { read_ms: f64, seen: Option<(Instant, Instant)>, end: End }
impl Listener for Watch {
    fn read(&mut self, _: usize, ms: f64, _: Option<&'static str>) { self.read_ms = ms; }
    fn token(&mut self, t: u32) -> bool { let now = Instant::now(); self.seen = Some((self.seen.map_or(now, |s| s.0), now)); t != tok::EOS }
    fn done(self: Box<Self>, end: End) { let _ = self.to.send((self.i, Run { read_ms: self.read_ms, seen: self.seen, end })); }
}
/// Answers these prompts at the same time.
fn together(e: &mut dyn Engine, prompts: Vec<Vec<u32>>, max: usize, sp: Sampling) -> Result<Vec<Run>, String> {
    let (to, runs) = channel();
    for (i, ids) in prompts.into_iter().enumerate() {
        e.begin(Ask { ids, pictures: vec![], base: 0, passing: 0, max, sp, rules: None, sources: vec![], cancel: Arc::new(AtomicBool::new(false)), to: Box::new(Watch { i, read_ms: 0.0, seen: None, to: to.clone() }) });
    }
    while e.busy() > 0 { e.step(); }
    drop(to);
    let mut all: Vec<(usize, Run)> = runs.iter().collect();
    all.sort_by_key(|r| r.0);
    all.into_iter().map(|(_, r)| if let Why::Failed(x) = r.end.why { Err(x) } else { Ok(r) }).collect()
}

const CHATS: [&str; 6] = ["Explain to a curious teenager why the sky is blue and sunsets are red, then write a short story about a lighthouse keeper.",
    "Write a complete, well commented Python module with an LRU cache class, a TTL cache class, and unit tests for both.",
    "What are the trade-offs between PostgreSQL and SQLite for a small web shop? Give a recommendation and a migration plan.",
    "Schreibe eine ausführliche Anleitung, wie man einen Gemüsegarten im ersten Jahr anlegt.",
    "Describe how a sailing ship of the 18th century was run on a long voyage: watches, food, navigation and discipline.",
    "Write a Rust program that reads a CSV file from standard input and prints the mean and the median of every numeric column. Explain each step."];

/// The prompt with question `i` of a fixed list.
pub fn question(tk: &tok::Tokenizer, i: usize) -> Result<Vec<u32>, String> { prompt::build(&json::J::parse(&format!("{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}", json::q(CHATS[i % CHATS.len()])))?, tk, &Memory::default(), None).map(|p| p.ids) }

fn bench(a: &Args) -> Result<(), String> {
    let (sizes, tg, rounds): (Vec<usize>, usize, usize) = (a.list("pp", "2048,8192,32768")?, a.num("tg", 300)?, a.num("rounds", 2)?);
    let mut sp = a.sampling(0.0)?;
    sp.seed = a.num("seed", 1)?;
    let text = a.read("text")?;
    let (mut e, tk) = load(a, false)?;
    // every prompt is another passage, or it would not be read but found in the cache
    let need = sizes.iter().sum::<usize>() * rounds;
    let ids = tk.encode(&text.unwrap_or_else(|| sample::text(need * 6)));
    if ids.len() < need { return Err(format!("the text has {} tokens, {need} are needed", ids.len())); }
    if let Some(n) = sizes.iter().find(|&&n| n == 0 || n + 1 >= e.max_ctx()) { return Err(format!("--pp {n} does not fit into a conversation of {} tokens", e.max_ctx())); }
    let mut at = 0;
    for round in 1..=rounds {
        for &n in &sizes {
            let r = together(&mut *e, vec![[&[tok::BOS][..], &ids[at..at + n]].concat()], 1, sp)?;
            at += n;
            println!("round {round}: read {n:6} tokens in {:7.3} s = {:6.0} tok/s", r[0].read_ms / 1e3, n as f64 / (r[0].read_ms / 1e3).max(1e-9));
        }
    }
    let question = |i: usize| question(&tk, i);
    for round in 0..rounds {
        for (chats, first) in [(1, 0), (2, 1), (3, 0)] {
            if chats > e.slots() { continue; }
            let runs = together(&mut *e, (0..chats).map(|i| question(round * 3 + first + i)).collect::<Result<_, _>>()?, tg, sp)?;
            for (i, r) in runs.iter().enumerate() { println!("round {}: {}: wrote {:4} tokens at {:6.1} tok/s, {}", round + 1, if chats == 1 { "alone      ".into() } else { format!("{chats} chats, {}", i + 1) }, r.end.written, r.end.written.saturating_sub(1) as f64 / (r.end.write_ms / 1e3).max(1e-9), shares(&r.end.stats, r.end.written)); }
            if chats > 1 {
                let seen = || runs.iter().filter_map(|r| r.seen);
                let secs = seen().map(|s| s.1).max().zip(seen().map(|s| s.0).min()).map_or(0.0, |(z, a)| (z - a).as_secs_f64());
                println!("round {}: {chats} chats in all: {:6.1} tok/s", round + 1, runs.iter().map(|r| r.end.written.saturating_sub(1)).sum::<usize>() as f64 / secs.max(1e-9));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- the engine's own tests
/// HOOK: `check` and `same` need more of the engine than run::Engine shows, so they are part of it. They print what they find.
fn trial(a: &Args, at: &str, n: usize, run: fn(engine::Trial) -> Result<(), String>) -> Result<(), String> {
    let (at, n, text) = (a.list("at", at)?, a.num("n", n)?, a.read("text")?.unwrap_or_else(|| sample::text(300_000)));
    let picture = a.picture()?;
    let (model, draft, opt) = open(a)?;
    let mut ids = vec![tok::BOS];
    ids.extend(tok::Tokenizer::load(model)?.encode(&text));
    run(engine::Trial { picture, model, draft: draft.as_ref(), opt, ids, at, n })
}

/// The scores after each token of --ids FILE from position --from on, to --out FILE: to compare with other engines.
fn logits(a: &Args) -> Result<(), String> {
    let ids = a.read("ids")?.ok_or("--ids FILE is needed")?.split([',', '\n', '\r', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().map_err(|_| format!("bad id {x}"))).collect::<Result<_, _>>()?;
    let picture = a.picture()?;
    let (model, draft, opt) = open(a)?;
    engine::logits(engine::Trial { picture, model, draft: draft.as_ref(), opt, ids, at: vec![a.num("from", 0)?], n: 0 }, a.str("out").ok_or("--out FILE is needed")?)
}

/// The picture reader alone. It needs up to 1.3 GiB of the main card, which a running engine does not leave.
fn see(a: &Args) -> Result<(), String> {
    only_one()?;
    let eyes = eyes_file(a)?.ok_or("there is no picture reader beside the model: use --eyes FILE")?;
    hip::init(a.str("main"), a.str("helper"))?;
    nemochonk::eyes::see(&eyes, a.pos.get(1).ok_or("see needs a file")?, a.str("out"))
}

/// What the server calls the model: its file's name without the part number.
fn served_name(a: &Args) -> Result<String, String> {
    let m = model_file(a)?;
    let m = if m.is_dir() { gguf::parts(&m)?.swap_remove(0) } else { m };
    let n = m.file_stem().map_or("model".into(), |n| n.to_string_lossy().into_owned());
    Ok(n.split_once("-00001-of-").map_or(n.clone(), |x| x.0.to_string()))
}

/// The cards in use, for the dashboard.
fn cards() -> Vec<board::Card> { [Some(hip::MAIN), hip::helped().then_some(hip::HELPER)].into_iter().flatten().map(|c| { let g = hip::gpu(c); board::Card::new(&g.name, &g.pci, g.way) }).collect() }

fn serve(a: &Args) -> Result<(), String> {
    let hosts = a.str("hosts").unwrap_or("").split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
    let bind = a.str("bind").unwrap_or("127.0.0.1");
    let board = match a.str("dashboard") { None | Some("on") => true, Some("none") => false, Some(x) => return Err(format!("--dashboard {x}: it is on or none")) };
    let as_sent = match a.str("thoughts") { None | Some("back") => false, Some("as-sent") => true, Some(x) => return Err(format!("--thoughts {x}: it is back or as-sent")) };
    let s = server::Server::open(&a.list::<u16>("port", "8082")?, served_name(a)?, hosts, bind, board)?;
    if as_sent { s.as_sent(); }
    if board { println!("dashboard: http://{}:{}/", if bind == "0.0.0.0" { "127.0.0.1" } else { bind }, s.ports[0]); } // it is there while the model loads, too
    // Without the engine nothing can be answered: if one of its threads fails, the whole program ends and says why.
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| { old(i); if !std::thread::current().name().is_some_and(|n| n.starts_with("http")) { std::process::exit(3); } }));
    let (e, tk) = load(a, true)?;
    server::stop_in_order();
    let (disk, model) = (a.str("disk").filter(|d| *d != "none").map(PathBuf::from), model_file(a)?);
    s.look_at(cards(), Some(disk.as_deref().unwrap_or(&model)), disk.is_some());
    for p in &s.ports { println!("listening on http://{bind}:{p}/v1"); }
    s.run(e, tk);
    Ok(())
}

fn main() {
    if std::env::args().nth(1).is_some_and(|a| matches!(a.as_str(), "--version" | "-V" | "version")) { return println!("redchonk {VERSION}"); }
    let r = Args::parse(std::env::args().skip(1)).and_then(|a| match a.pos.first().map(|s| s.as_str()) {
        Some("serve") => serve(&a),
        Some("chat") => chat(&a),
        Some("bench") => bench(&a),
        Some("check") => trial(&a, "1,60,1500,2040,2200,3000,5000", 12, engine::check),
        Some("same") => trial(&a, "900,5000", 200, engine::same),
        Some("logits") => logits(&a),
        Some("lab") => trial(&a, "0", 0, engine::lab),
        Some("see") => see(&a),
        Some("tokens") => {
            let text = match a.read("file")? { Some(t) => t, None => a.pos.get(1).ok_or("tokens needs a text or --file")?.clone() };
            println!("{}", tokenizer(&a)?.encode(&text).iter().take(a.num("n", usize::MAX)?).map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        Some("prompt") => {
            let (tk, album) = (tokenizer(&a)?, picture::Album::default());
            for f in &a.pos[1..] {
                let p = std::fs::read_to_string(f).map_err(|e| e.to_string()).and_then(|t| json::J::parse(&t)).and_then(|b| prompt::build(&b, &tk, &Memory::default(), Some(&|u: &str| album.get(u)))).map_err(|e| format!("{f}: {e}"))?;
                println!("{}", json::q(&String::from_utf8_lossy(&p.ids.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect::<Vec<u8>>())));
            }
            Ok(())
        }
        _ => Err(USAGE.into()),
    });
    if let Err(e) = r {
        eprintln!("{e}");
        std::io::stdout().flush().ok();
        unsafe { _exit(1) } // not `exit`: that takes HIP apart while the other threads may still be copying, and they crash in it
    }
    // The driver needs seconds to unmap this much RAM politely; the kernel does it at once when the process ends.
    std::io::stdout().flush().ok();
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(s: &str) -> Result<Args, String> { Args::parse(s.split_whitespace().map(str::to_owned)) }
    #[test]
    fn room_for_a_desktop() {
        assert_eq!((room(0.5, 100 << 20), room(0.5, 1100 << 20), room(0.3, 1100 << 20)), (0.5, 1.0, 0.8));
    }
    #[test]
    fn options() {
        let a = args("bench --pp 100,200 --park 1.5 --draft none").unwrap();
        assert_eq!((a.pos.as_slice(), a.list::<usize>("pp", "1").unwrap(), a.list::<usize>("at", "7,8").unwrap()), (&["bench".to_string()][..], vec![100, 200], vec![7, 8]));
        assert_eq!((a.gib("park", 2.0).unwrap(), a.gib("reserve", 0.5).unwrap(), a.str("draft")), (1.5, 0.5, Some("none")));
        for bad in ["serve --card 12", "serve --port", "--help"] { assert!(args(bad).is_err(), "{bad}"); }
        assert!(args("x --park -1").unwrap().gib("park", 2.0).is_err() && args("x --park NaN").unwrap().gib("park", 2.0).is_err() && args("x --pp 1,b").unwrap().list::<usize>("pp", "").is_err());
        for o in USAGE.split_whitespace().filter_map(|w| w.trim_start_matches('[').strip_prefix("--")) { let o = o.trim_end_matches([':', ']']); assert!(o == "version" || OPTIONS.contains(&o), "--{o}"); }
    }
    #[test]
    fn prompts_together() {
        let mut e = fake::Fake::new(2, 4096, 100, std::time::Duration::from_millis(1), Box::new(|a| (vec![1005; a.ids[0] as usize], None)));
        let runs = together(&mut e, vec![vec![5; 300], vec![50; 10]], 20, args("").unwrap().sampling(0.0).unwrap()).unwrap();
        // the first ends by itself (the end token counts), the second at the limit
        assert_eq!(runs.iter().map(|r| (r.end.written, r.end.why.clone())).collect::<Vec<_>>(), [(6, Why::Told), (20, Why::Length)]);
        assert!(runs[0].read_ms >= 3.0 && runs[0].seen.unwrap().0 > runs[1].seen.unwrap().0);
        assert!(shares(&runs[0].end.stats, 6).starts_with("1.00 tokens per pass (6 of 12 guesses right), experts: 70.0% main card, 20.0% helper, 10.0% CPU"));
        let mut e = fake::Fake::new(1, 4096, 100, std::time::Duration::ZERO, Box::new(|_| (vec![], Some("broken".into()))));
        assert_eq!(together(&mut e, vec![vec![5]], 20, args("").unwrap().sampling(0.0).unwrap()).err().unwrap(), "broken");
    }
}
