// The engine: up to two chats at once, on two cards and the processor.
//
// Writing: one pass at a time over up to 8 tokens of both chats: each chat's newest token and guesses at what follows it, from the draft
// model or from earlier text. The model draws its own token at every place, and a guess only counts if it is that very token, so guessing
// changes the speed and never the text.
// Reading: a prompt goes through the blocks in chunks of up to 2048 tokens. Two chunks are on their way at once, in two lanes: while the
// helper card calculates the experts of one, the main card goes on with the other. While one chat is read to and the other writes, they take
// turns, one block with experts against one pass, so that nobody ever waits for a whole prompt.
// Pictures: before the chunk with a picture's tokens is read, the picture reader (nemochonk/eyes.rs) works out what stands there instead of
// embeddings, in pieces of some milliseconds that take turns with the other chat in the same way.
//
// The main card's memory:  [second chat's context ->   experts, and a picture for the moment   <- first chat's context]
#[path = "trial.rs"]
mod trial;
use crate::cpu;
use crate::crew::{check as check_expert, until, Crew, Load};
use crate::disk::{self, Disk, Fetch, Point, Stored};
use crate::drafter::{Drafter, Head};
use crate::gguf::Gguf;
use crate::grammar::Rules;
use crate::guess::{pick, share, uniform, Hope, Lookup, Repeats};
use crate::hip::{self, Event, Ptr};
use crate::nemochonk::experts::{self as maths, L, SLOT};
use crate::nemochonk::eyes::{Eyes, Got, Sight};
use crate::nemochonk::helper_card::Helper;
use crate::nemochonk::main_card::*;
use crate::nemochonk::words::{Draw, EACH, SHARE};
use crate::nemochonk::model::{Ffn, Model, BLOCKS, EXPERTS, H, MOE, VOCAB};
use crate::picture::{stands_in, Picture};
use crate::run::{Ask, End, Listener, Sampling, Stats, Totals, Why};
use crate::store::{sum, Home, Kept, PIECE};
use crate::tok::IMG;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
pub use trial::{check, lab, logits, same, Trial};

/// `ctx`: tokens per conversation; `reserve`, `reserve_helper`: GiB left free on the cards; `park`: bytes of RAM for conversations set aside.
/// `eyes`: the picture reader's file. `profile`: which experts are busy; read at the start, and written only by an engine that is to `learn`: the texts
/// of tests must not decide where experts are when somebody works with it. `disk`: a folder on the SSD for conversations, and how many bytes it may hold.
pub struct Options { pub eyes: Option<PathBuf>, pub ctx: usize, pub slots: usize, pub chunk: usize, pub reserve: f64, pub reserve_helper: f64, pub park: usize, pub threads: usize, pub profile: Option<PathBuf>, pub learn: bool, pub disk: Option<(PathBuf, usize)> }

const ALL: usize = MOE * EXPERTS;
const STAGE: usize = 12; // experts per part of the staging area
const PARTS: usize = 2;
const SWAPS: usize = 8; // experts that change places together
const FEWEST: usize = 256; // expert slots that full contexts must leave
pub const MOST_SLOTS: usize = 3; // conversations at once
const MEMORY: f32 = 160.0; // tokens over which the use of experts is averaged to choose those on the main card
const LONG: f32 = 200_000.0; // the same to choose those on the helper card, at the next start
const LEAST: usize = 8192; // tokens that are worth a place on the SSD: fewer are read again in a second or two
const REST: Duration = Duration::from_secs(120); // a conversation that nobody has asked anything for so long is saved there
const WAITING: usize = 2 << 30; // bytes in RAM that the SSD has not taken yet, at most
const CLOSING: Duration = Duration::from_secs(75); // for saving at the end: systemd waits for 120 s
const MARKS: usize = 12; // recurrent states kept per chat to go back to
const QUESTION: usize = 64; // tokens at the end of a prompt that are the first to be others the next time
const LONGEST: usize = 16384; // tokens of a long chunk, at most
const SAVING: usize = 4096; // tokens that a state near a prompt's end must save from being read again: fewer are not worth 32 MB of RAM
const CPU_TASKS: usize = 16384; // routed pairs the processor may take in one layer of a chunk
const PATIENCE: f64 = 5.0; // seconds: longer than any wait inside a kernel
const SPARE: usize = 3 << 30; // bytes of RAM that conversations set aside leave to others
const GLANCE: f64 = 12.0; // milliseconds of work on a picture between two passes of the other chat
const SURE: f32 = 0.8; // earlier text that is right so often is asked before the draft model

/// How one card reads a long prompt that it has for itself: chunks of `t` tokens (0: like all others) in so many lanes, and the parts of their staging area.
/// Most of the time goes into bringing experts from RAM, and a chunk four times as long needs far less than four times as many.
#[derive(Clone, Copy, Debug)]
struct Long { t: usize, lanes: usize, parts: usize }
impl Long {
    const USUAL: Long = Long { t: LONGEST, lanes: 1, parts: 16 };
    /// Expert slots that it takes.
    fn slots(&self) -> usize { Room::bytes(self.t, self.lanes, self.parts * STAGE).div_ceil(SLOT) }
    /// Where: in the middle of what no context can ever reach. None: that is not enough, or it is not wanted.
    fn place(&self, middle: &std::ops::Range<usize>) -> Option<std::ops::Range<usize>> {
        let n = self.slots();
        let at = (middle.start + middle.end).saturating_sub(n) / 2;
        (self.t > 0 && middle.len() >= n + FEWEST / 2).then_some(at..at + n)
    }
}

// ---------------------------------------------------------------- which experts are where
const FREE: i32 = -1; // in Cache::slots: nobody
const GONE: i32 = -2; // under a chat's context or a picture
const TAKEN: i32 = -3; // somebody is moving in
/// The experts' places as this thread knows them; the card's table says the same once the queue has run.
struct Cache {
    /// expert -> slot on the main card, -1: only in RAM, -2 - s: at home in slot s of the helper card
    table: Vec<i32>,
    slots: Vec<i32>,
    heat: Vec<f32>,
    /// the use of every expert over a long time, for the next start
    long: Vec<f32>,
}
impl Cache {
    fn score(&self, e: usize) -> f32 { self.heat[e] + 0.15 * self.long[e] }
    /// All slots but the `gone` ones can hold experts from now on. Returns those that had to go.
    fn resize(&mut self, gone: impl Fn(usize) -> bool) -> Vec<usize> {
        let mut out = vec![];
        for s in 0..self.slots.len() {
            let v = self.slots[s];
            if !gone(s) { if v == GONE { self.slots[s] = FREE; } continue; }
            if v >= 0 { self.table[v as usize] = -1; out.push(v as usize); }
            self.slots[s] = GONE;
        }
        out
    }
    /// Who should move in where: the busiest that are only in RAM for the idlest on the main card, up to `n`.
    fn moves(&self, n: usize) -> Vec<(usize, usize)> {
        let mut want: Vec<(f32, usize)> = (0..self.table.len()).filter(|&e| self.table[e] == -1).map(|e| (self.score(e), e)).filter(|x| x.0 > 0.0).collect();
        let mut have: Vec<(f32, usize)> = self.slots.iter().enumerate().filter(|x| *x.1 >= FREE).map(|(s, &e)| (if e < 0 { -1.0 } else { self.score(e as usize) }, s)).collect();
        if want.len() > n { want.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0)); want.truncate(n); }
        if have.len() > n { have.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0)); have.truncate(n); }
        want.sort_by(|a, b| b.0.total_cmp(&a.0));
        have.sort_by(|a, b| a.0.total_cmp(&b.0));
        want.into_iter().zip(have).filter(|((hot, _), (cold, _))| *cold < 0.0 || *hot > cold * 1.25 + 0.008).map(|(w, h)| (w.1, h.1)).collect()
    }
    fn on_main(&self) -> usize { self.slots.iter().filter(|&&e| e >= 0).count() }
}
/// Contexts in blocks: where each block of each chat is, as a place in the arena, counted in blocks from its bottom. Whoever needs one gets the lowest
/// that is free. So contexts never get further up than all of them together need, and few experts have only a part of their place.
struct Rooms { of: Vec<Vec<usize>>, taken: Vec<bool> }
impl Rooms {
    /// `most`: blocks that all chats together can ever need.
    fn new(chats: usize, most: usize) -> Rooms { Rooms { of: vec![vec![]; chats], taken: vec![false; most] } }
    /// So many blocks for a chat. Returns which of its blocks are new.
    fn fit(&mut self, chat: usize, blocks: usize) -> std::ops::Range<usize> {
        let mine = &mut self.of[chat];
        while mine.len() > blocks { self.taken[mine.pop().unwrap()] = false; }
        let from = mine.len();
        while mine.len() < blocks { let i = self.taken.iter().position(|t| !t).expect("there are blocks for all chats"); self.taken[i] = true; mine.push(i); }
        from..blocks
    }
    /// Whether the place of expert slot `s` is needed.
    fn covers(&self, s: usize) -> bool { (s * SLOT / KV_BLOCK..=((s + 1) * SLOT - 1) / KV_BLOCK).any(|i| self.taken.get(i) == Some(&true)) }
}
enum Swap { /// their old experts have left the table; once this event has passed no kernel reads them any more
    Leaving(Event), Loading(Arc<AtomicBool>) }

// ---------------------------------------------------------------- conversations
/// A recurrent state to go back to, after `pos` tokens. `base`: other conversations are likely to branch off there. `tail`: shortly before the end of a
/// prompt, for another question behind the same texts; only in RAM, the SSD does not get it.
#[derive(Clone)]
struct Mark { pos: usize, state: Arc<Kept>, base: bool, tail: bool }
/// A conversation set aside in RAM, bit for bit: context in whole blocks, state, marks.
struct Parked { tokens: Vec<u32>, kv: Vec<Arc<Kept>>, state: Arc<Kept>, marks: Vec<Mark>, used: u64 }
impl Parked {
    fn bytes(&self) -> usize { self.kv.len() * KV_BLOCK + (1 + self.marks.len()) * STATE }
}
/// How many tokens of `ids` a conversation can keep: all of its own, or up to its newest mark (`marks`: after how many tokens) on the common part.
fn keeps(tokens: &[u32], marks: impl Iterator<Item = usize>, ids: &[u32]) -> usize {
    let same = common(tokens, ids).min(ids.len() - 1);
    if same == tokens.len() { same } else { marks.filter(|&p| p <= same).max().unwrap_or(0) }
}
fn places(marks: &[Mark]) -> impl Iterator<Item = usize> + '_ { marks.iter().map(|m| m.pos) }
fn points(marks: &[Point]) -> impl Iterator<Item = usize> + '_ { marks.iter().map(|m| m.pos) }
/// The marks that a conversation takes along when it leaves the card: the newest three, and those for other conversations.
fn worth(marks: &[Mark]) -> Vec<Mark> { let newest = marks.iter().rev().filter(|m| !m.tail).nth(2).map_or(0, |m| m.pos); marks.iter().filter(|m| m.base || m.tail || m.pos >= newest).cloned().collect() }
/// Whether a chunk that ends after `end` of a prompt's `all` tokens is one of the last two before its question, which has at least QUESTION tokens with
/// what the layout puts behind it. A longer question reaches back into the last chunk, so the one before counts, too. Not if a split comes later.
fn near_end(end: usize, all: usize, chunk: usize, splits: &[usize]) -> bool { (QUESTION..QUESTION + 2 * chunk).contains(&(all - end)) && !splits.iter().any(|&s| s > end && s + QUESTION <= all) }
fn common(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(a, b)| a == b).count() }

#[derive(Default)]
struct Chat { tokens: Vec<u32>, /// which of the states comes after `tokens`
    ring: usize, marks: Vec<Mark>, /// of context, in VRAM
    blocks: usize, used: u64, /// its last pass, and the one before
    wrote: (u64, u64), look: Lookup, job: Option<Job>, /// since when it rests, and `tokens.len()` and `used` when it was saved on the SSD
    rest: Option<Instant>, saved: (usize, u64) }
impl Chat { fn unsaved(&self) -> bool { self.job.is_none() && self.tokens.len() >= LEAST && self.saved != (self.tokens.len(), self.used) } }
/// Where the beginning of a new conversation comes from.
enum From { Nowhere, Parked(Parked), Disk(Coming), Chat(Twin) }
/// The beginning of another chat on the card: what `tokens` they have in common, and its marks up to there.
struct Twin { chat: usize, tokens: Vec<u32>, marks: Vec<Mark> }
/// A conversation on its way from the SSD: the blocks of its context come first, then the states of `marks`, then the one after its last token if
/// that is not a mark (`end`). `states`: those that are here, or None in the place of one that is damaged.
struct Coming { tokens: Vec<u32>, marks: Vec<Point>, end: bool, fetch: Fetch, states: Vec<Option<Arc<Kept>>>, begun: bool }
/// A resting conversation on its way to the SSD, one block per step. `of`: its `Chat::saved` afterwards.
struct Saving { chat: usize, of: (usize, u64), kv: Vec<u64> }
/// One conversation leaves the card, another comes, a block of context per step.
struct Move { out: Option<Parked>, from: From, keep: usize, block: usize }
impl Move {
    /// Something in RAM is damaged, or the other chat has begun with something else, and only the first `sound` tokens can still come from there: the
    /// conversation goes on from its newest mark up to there, and the rest of it is read again.
    fn shorten(&mut self, sound: usize) {
        let marks = match &mut self.from { From::Parked(p) => &mut p.marks, From::Chat(t) => &mut t.marks, From::Nowhere | From::Disk(_) => return };
        marks.retain(|m| m.pos <= sound);
        let Some(m) = marks.last().cloned() else { (self.from, self.keep) = (From::Nowhere, 0); return };
        self.keep = m.pos;
        match &mut self.from {
            From::Parked(p) => { p.state = m.state; p.tokens.truncate(m.pos); p.kv.truncate(m.pos.div_ceil(KV_POS)); }
            From::Chat(t) => t.tokens.truncate(m.pos),
            From::Nowhere | From::Disk(_) => {}
        }
    }
}
impl Move {
    /// Whether the chat's memory on the card is already neither what it was nor what it will be.
    fn half(&self) -> bool { self.out.is_none() && match &self.from { From::Nowhere => false, From::Disk(d) => d.begun, _ => true } }
}
enum Phase { Moving(Move), Reading, Writing }
struct Job {
    phase: Phase, ids: Vec<u32>, /// with the places where they begin
    pictures: Vec<(usize, Arc<Picture>)>, /// how many of them are read in chunks; the rest goes through the first pass
    want: usize, /// where to keep marks while reading
    splits: Vec<usize>, max: usize, sp: Sampling, rules: Option<Rules>, cancel: Arc<AtomicBool>, to: Box<dyn Listener>, repeats: Option<Repeats>,
    /// tokens that are certain and that the model has not seen
    feed: Vec<u32>, /// whether the draft model was asked for what follows them
    asked: Option<usize>, got: usize, begun: Instant, first: Instant, stats: Stats, redrawn: usize, cached: usize, /// from where: "RAM", "the SSD"
    restored: Option<&'static str> }
/// A chunk on its way: block `b` waits for its experts, which are known once its lane's Sign::Routed has reached `seq`. After the last block
/// with experts all of it is queued, and it is over once Sign::Over has reached `seq`.
struct Reading { c: Chunk, b: usize, seq: u32 }

pub struct RedChonk {
    main: Arc<Main>, helper: Option<Arc<Helper>>, drafter: Option<Drafter>, crew: Crew,
    cache: Cache, swap: Option<(Vec<(usize, usize)>, Swap)>, swap_ev: Event,
    chats: Vec<Chat>, /// None: two contexts at the two ends of the arena
    rooms: Option<Rooms>, parked: Vec<Parked>, turn: usize, /// page-locked, two pieces of a `Kept`
    desk: *mut u8, /// chunks between two blocks, and those that are queued to their end, the oldest first
    lanes: [Option<Reading>; LANES], ending: VecDeque<Reading>, /// the lane of the chunk that ended last
    last: usize,
    /// how long chunks are read; their memory while there are any; the slots that no context can ever reach
    long: Long, room: Option<Room>, middle: std::ops::Range<usize>,
    /// the picture that is being read, for which chat; the slots it takes from the experts, and where they always begin
    eyes: Option<Eyes>, sight: Option<(usize, Sight)>, hole: std::ops::Range<usize>, eyes_at: usize, /// what is queued for it, twice
    glances: [Event; 2],
    /// `savers`: how many conversations in RAM have gone to the SSD, each under a number of its own; the slots have the first ones
    disk: Option<Disk>, saving: Option<Saving>, savers: usize,
    opt: Options, usual: std::ops::Range<u32>, clock: u64, step: u64, /// parts of the words that the helper had in the last pass, see `Draw`
    far: usize, seq: u32, staged: u32,
    /// milliseconds of a pass, by its number of tokens; how often the draft model's guesses are right, by place and its own confidence
    pace: [f32; VT + 1], /// how often guesses count: the likeliest when they must not change the text, the likeliest otherwise, drawn ones
    trust: [[[f32; 10]; VT - 1]; 3],
    /// for experiments (REDCHONK_RECORD=FILE): tokens, inner states and guesses
    record: Option<std::io::BufWriter<std::fs::File>>,
    /// microseconds: one expert to the main card; the processor reads one expert; it calculates one token with it
    costs: (f64, f64, f64),
    cpu_part: Vec<f32>, cpu_lat: Vec<f32>,
    stats: Stats, totals: Totals, faults: usize, dead: Option<String>, unsaved: usize,
    /// for tests: experts keep their places, no guesses, contexts keep their room, pictures that texts may have
    still: bool, /// for tests: after so many passes beside a chunk a card "gives up"
    spoil: Option<usize>, plain: bool, most_lanes: usize, keep_room: bool, shown: Vec<Arc<Picture>>, timed: Option<Vec<(usize, f64, [f64; MOE], [f64; MOE], f64)>>,
}
unsafe impl Send for RedChonk {}

pub fn start(model: &'static Gguf, draft: Option<&Gguf>, opt: Options) -> Result<Box<dyn crate::run::Engine>, String> { Ok(Box::new(RedChonk::new(model, draft, opt)?)) }

fn manner(sp: &Sampling) -> Manner {
    Manner { mode: if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 { 2 } else { 0 }, top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p }
}

/// The scores after token `t` of the last pass, in which the helper had `far` parts of the words.
fn scores(main: &Main, helper: &Option<Arc<Helper>>, far: usize, t: usize) -> Vec<f32> {
    let mut v = vec![0f32; VOCAB];
    let (near, rest) = v.split_at_mut(VOCAB - far * EACH);
    main.words.read(&main.s, t, 0, near);
    if let (Some(h), true) = (helper, far > 0) { hip::with(hip::HELPER, || h.words.read(&h.s, t, near.len(), rest)); }
    v
}

// ---------------------------------------------------------------- the use of experts, kept between starts
const USAGE: &[u8; 8] = b"NILOXUSE";
/// For the first start, which knows nothing yet: for every expert 255 times the root of the share of words that choose it, counted in 50 answers about many
/// things in twelve languages. From Pyroclast (LICENSE-PYROCLAST-MIT).
static USUAL: &[u8; ALL] = include_bytes!("nemochonk/usage.bin");
fn usual() -> Vec<f32> { USUAL.iter().map(|&x| (x as f32 / 255.0).powi(2)).collect() }
fn read_usage(p: &std::path::Path) -> Option<Vec<f32>> {
    let b = std::fs::read(p).ok()?;
    if b.len() != 8 + ALL * 4 || &b[..8] != USAGE { return None; }
    Some(b[8..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn write_usage(p: &std::path::Path, v: &[f32]) -> std::io::Result<()> {
    let b: Vec<u8> = USAGE.iter().copied().chain(v.iter().flat_map(|x| x.to_le_bytes())).collect();
    if let Some(d) = p.parent() { std::fs::create_dir_all(d)?; }
    let new = p.with_extension("new");
    std::fs::write(&new, b)?;
    std::fs::rename(new, p)
}

impl RedChonk {
    pub fn new(file: &'static Gguf, draft: Option<&Gguf>, opt: Options) -> Result<RedChonk, String> {
        let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
        let bytes = |g: f64| (g * (1u64 << 30) as f64) as usize;
        if !(1..=MOST_SLOTS).contains(&opt.slots) { return Err(format!("--slots: 1 to {MOST_SLOTS}")); }
        let opt = Options { chunk: opt.chunk.clamp(128, CHUNK), ..opt };
        let t0 = Instant::now();
        let model = Model::load(file, opt.threads)?;
        let ctx = opt.ctx.min(model.ctx);
        // only one card alone reads long chunks: with two, little has to come from RAM
        let longest = if hip::helped() || opt.chunk < CHUNK { CHUNK } else { LONGEST };
        let post = Post::new(longest);
        let mut main = Main::new(model, post, opt.slots, ctx, STAGE * PARTS)?;
        let head = main.m.head;
        let eyes = opt.eyes.as_deref().and_then(|f| Eyes::usable(f).and_then(|g| Eyes::load(g, opt.threads)).map_err(|x| eprintln!("  no pictures: {x}")).ok());
        let drafter = draft.map(|d| Drafter::load(d, Head { w: head.w, s: head.s }, main.m.embed_dev, opt.slots, opt.threads)).transpose()?;
        main.open_arena(bytes(opt.reserve))?;
        let full = opt.slots * ctx.div_ceil(KV_POS) * KV_BLOCK;
        if main.arena_len < full + FEWEST * SLOT { return Err(format!("--ctx {ctx} with --slots {} needs {:.1} GiB of the main card for context, and {:.1} GiB are left for it and the experts. Lower --ctx, or close other programs that use the card.", opt.slots, gib(full), gib(main.arena_len))); }
        let helper = if hip::helped() { Some(Helper::new(post, bytes(opt.reserve_helper), ALL - 1, &main.s, &head)?) } else { None };

        // The busiest experts live on the helper card: it answers in a third of the time that the main card needs for a layer, while everything
        // the main card calculates itself makes every pass longer. The others are in RAM, and the main card holds as many of them as fit beside
        // the contexts, the busiest ones.
        let long = opt.profile.as_deref().and_then(read_usage).unwrap_or_else(usual);
        let mut best: Vec<usize> = (0..ALL).collect();
        best.sort_by(|&a, &b| long[b].total_cmp(&long[a]).then((a % EXPERTS).cmp(&(b % EXPERTS))));
        let away = helper.as_ref().map_or(0, |h| h.slots.min(ALL - 1));
        let on_helper = &best[..away];
        main.m.load_experts(file, opt.threads, on_helper, helper.as_ref().map_or(0, |h| h.arena))?;
        let n = main.arena_len / SLOT;
        // Up to two contexts lie at the two ends of the arena, where the card finds them without looking anything up. A third one has no end: then all lie
        // in blocks. (REDCHONK_BLOCKS=1: also with fewer, to compare.)
        let scattered = opt.slots > 2 || std::env::var_os("REDCHONK_BLOCKS").is_some();
        main.lay_out(scattered);
        // a picture lies where no chat's context can ever get, in the middle of what is left
        let (lo, hi, most) = (if scattered { full.div_ceil(SLOT) } else if opt.slots > 1 { (full / 2).div_ceil(SLOT) } else { 0 }, if scattered { n } else { (main.arena_len - full / opt.slots) / SLOT }, Eyes::most().div_ceil(SLOT));
        let eyes = eyes.filter(|_| { let fits = hi - lo >= most + FEWEST / 2; if !fits { eprintln!("  no pictures: with --ctx {ctx} and --slots {} there is no room for them on the main card", opt.slots); } fits });
        let eyes_at = (lo + hi).saturating_sub(most) / 2;
        let (middle, how) = (lo..hi.max(lo), if longest > CHUNK { Long::USUAL } else { Long { t: 0, ..Long::USUAL } });
        let lent = how.place(&middle).unwrap_or(0..0);
        let cache = Cache { table: (0..ALL).map(|e| match main.m.store.home(e) { Home::Ram(_) => -1, Home::Helper(s) => -2 - s as i32 }).collect(), slots: vec![FREE; n], heat: vec![0.0; ALL], long };
        let (main, helper) = (Arc::new(main), helper.map(Arc::new));
        let crew = Crew::new(main.clone(), helper.clone(), file, opt.threads);
        let disk = opt.disk.as_ref().and_then(|(dir, most)| disk::mark(file).and_then(|m| Disk::open(dir, *most, m)).map_err(|x| eprintln!("  no conversations on the SSD: {x}")).ok());
        if let Some(d) = &disk { let (n, b) = d.holds(); eprintln!("  {n} conversations on the SSD, {:.1} GiB", gib(b)); }
        let mut e = RedChonk {
            disk, saving: None, savers: 0, main, helper, drafter, crew, cache, swap: None, swap_ev: Event::new(), chats: (0..opt.slots).map(|_| Chat::default()).collect(), rooms: scattered.then(|| Rooms::new(opt.slots, full / KV_BLOCK)), parked: vec![], desk: hip::try_host_alloc(2 * PIECE, false)?, turn: 0, lanes: [const { None }; LANES], ending: VecDeque::new(), last: 0,
            long: how, room: None, middle, eyes, sight: None, hole: 0..0, eyes_at, glances: [Event::new(), Event::new()], opt: Options { ctx, ..opt }, usual: 0..VOCAB as u32, clock: 0, step: 0, far: 0, seq: 0, staged: 0, pace: std::array::from_fn(|t| 7.4 + 0.6 * t as f32), record: std::env::var_os("REDCHONK_RECORD").map(|f| std::fs::File::create(f).map(|f| std::io::BufWriter::with_capacity(8 << 20, f))).transpose().map_err(|e| format!("REDCHONK_RECORD: {e}"))?, trust: [std::array::from_fn(|_| std::array::from_fn(|b| 0.1 + 0.08 * b as f32)); 3],
            costs: (0.0, 0.0, 0.0), cpu_part: vec![0.0; CPU_TASKS * L], cpu_lat: vec![0.0; longest * L], stats: Stats::default(), totals: Totals::default(), faults: 0, dead: None, unsaved: 0, spoil: None, still: false, plain: false, most_lanes: LANES, keep_room: false, shown: vec![], timed: std::env::var_os("REDCHONK_TIMES").map(|_| vec![]),
        };
        let in_ram: Vec<usize> = (0..ALL).filter(|&x| e.main.m.store.in_ram(x)).collect();
        e.crew.pool.run(in_ram.len(), &|j| check_expert(&e.main, file, in_ram[j]));
        // the first experts of all on the main card, in slots where contexts come last: near the middle, or at the top
        let mut order: Vec<usize> = (0..n).collect();
        // and not where long chunks will lie: whoever is there has to leave for each of them
        order.sort_by_key(|&s| if lent.contains(&s) { n * 3 / 8 } else if scattered { n - s } else { s.abs_diff(n / 2) });
        let list: Vec<(usize, usize)> = best.iter().copied().filter(|&x| e.cache.table[x] == -1).zip(order).collect();
        e.fill(&list)?;
        e.main.push_table(&e.cache.table);
        e.time();
        let (a, b, _) = crate::run::Engine::experts(&e);
        eprintln!("  {a} experts on the main card, {b} on the helper card, {} only in RAM; {} chats of up to {ctx} tokens{}; {:.0} s", ALL - a - b, e.opt.slots, if let Some(d) = &e.drafter { format!("; draft model {:.1} GiB", gib(d.vram)) } else { "; no draft model".into() } + if e.eyes.is_some() { "; pictures" } else { "" }, t0.elapsed().as_secs_f64());
        Ok(e)
    }
    /// Puts experts into free slots at once.
    fn fill(&mut self, list: &[(usize, usize)]) -> Result<(), String> {
        let done = Arc::new(AtomicBool::new(false));
        self.crew.load(Load::Swap { list: list.iter().map(|&(e, s)| (e, self.slot(s))).collect(), done: done.clone() });
        if !until(300.0, || { std::thread::sleep(std::time::Duration::from_millis(1)); done.load(Acquire) }) { return Err("the main card does not take the experts".into()); }
        for &(e, s) in list { self.cache.slots[s] = e as i32; self.cache.table[e] = s as i32; }
        Ok(())
    }
    fn slot(&self, s: usize) -> Ptr { self.main.arena + (s * SLOT) as Ptr }
    /// What the ways of computing an expert of a prompt that is only in RAM cost on this PC.
    fn time(&mut self) {
        let any: Vec<usize> = (0..ALL).filter(|&e| self.main.m.store.in_ram(e)).collect();
        if any.len() < 512 { self.costs = (500.0, 300.0, 40.0); return; }
        let pcie = (0..3).map(|r| {
            let done = Arc::new(AtomicBool::new(false));
            let t = Instant::now();
            self.crew.load(Load::Swap { list: (0..STAGE).map(|i| (any[(r * STAGE + i) * 13 % any.len()], self.main.stage + (i * SLOT) as Ptr)).collect(), done: done.clone() });
            until(10.0, || done.load(Acquire));
            t.elapsed().as_secs_f64() * 1e6 / STAGE as f64
        }).fold(f64::MAX, f64::min);
        const N: usize = 48; // experts per run
        // like real inputs: small and of both signs
        let x: Vec<Vec<f32>> = (0..32).map(|t| (0..L).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let mut next = 0;
        let mut run = |tokens: usize| {
            next += N;
            let t = Instant::now();
            self.crew.pool.run(N, &|j| unsafe {
                thread_local! { static TMP: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((vec![], vec![])) }; }
                TMP.with(|v| {
                    let (tmp, out) = &mut *v.borrow_mut();
                    out.resize(32 * L, 0.0);
                    let (from, to): (Vec<_>, Vec<_>) = (0..tokens).map(|t| (x[t].as_ptr(), out.as_mut_ptr().add(t * L))).unzip();
                    maths::expert(self.main.m.store.at(any[(next + j) * 97 % any.len()]), &from, &to, tmp);
                });
            });
            t.elapsed().as_secs_f64() * 1e6 / N as f64
        };
        let mut best = |tokens: usize| (0..5).map(|_| run(tokens)).fold(f64::MAX, f64::min);
        let (one, many) = (best(1), best(32));
        self.costs = (pcie, one, many / 32.0);
        if std::env::var_os("REDCHONK_COSTS").is_some() { eprintln!("  timed: {pcie:.0} us to bring an expert to the main card; the processor takes {one:.0} us for one token of an expert, {many:.0} us for 32"); }
    }

    // ------------------------------------------------------------ experts change places
    /// Takes the exchange of experts one step further, without ever waiting: 1. the idle ones leave the card's table; 2. once the card is
    /// past that, the mover thread overwrites them; 3. once the new ones are there, the table gets them. `start`: a new round may begin.
    fn swaps(&mut self, start: bool) {
        match self.swap.take() {
            Some((list, Swap::Leaving(ev))) if ev.done() => {
                let done = Arc::new(AtomicBool::new(false));
                self.crew.load(Load::Swap { list: list.iter().map(|&(e, s)| (e, self.slot(s))).collect(), done: done.clone() });
                self.swap = Some((list, Swap::Loading(done)));
            }
            Some((list, Swap::Loading(done))) if done.load(Acquire) => {
                for &(e, s) in &list { self.cache.slots[s] = e as i32; self.cache.table[e] = s as i32; }
                self.main.change_table(&list.iter().map(|&(e, s)| (e, s as i32)).collect::<Vec<_>>());
                self.totals.swaps += list.len() as u64;
            }
            x => self.swap = x,
        }
        if self.swap.is_some() || !start || self.still { return; }
        let list = self.cache.moves(SWAPS);
        if list.is_empty() { return; }
        let mut out = vec![];
        for &(_, s) in &list {
            if self.cache.slots[s] >= 0 { let old = self.cache.slots[s] as usize; self.cache.table[old] = -1; out.push((old, -1)); }
            self.cache.slots[s] = TAKEN;
        }
        if !out.is_empty() { self.main.change_table(&out); }
        self.main.s.record(self.swap_ev);
        self.swap = Some((list, Swap::Leaving(self.swap_ev)));
    }
    /// Until nobody is moving.
    fn settle(&mut self) { while self.swap.is_some() { self.swaps(false); std::hint::spin_loop(); } }
    /// Room for `pos` positions of context of a chat: experts give way, or get the room back.
    fn fit(&mut self, chat: usize, pos: usize) {
        let blocks = pos.div_ceil(KV_POS);
        if blocks == self.chats[chat].blocks || self.keep_room && blocks < self.chats[chat].blocks { return; }
        self.settle();
        self.chats[chat].blocks = blocks;
        let new = self.rooms.as_mut().map_or(0..0, |r| r.fit(chat, blocks));
        self.make_room();
        if !new.is_empty() { self.main.place_blocks(chat, new.start, &new.clone().map(|b| self.block(chat, b)).collect::<Vec<_>>()); }
    }
    /// Block `b` of a chat's context on the card.
    fn block(&self, chat: usize, b: usize) -> Ptr { match &self.rooms { Some(r) => self.main.arena + (r.of[chat][b] * KV_BLOCK) as Ptr, None => self.main.kv_block(chat, b) } }
    /// The experts leave what the contexts and a picture need, and may have the rest.
    fn make_room(&mut self) {
        let hole = &self.hole;
        let out = if let Some(r) = &self.rooms { self.cache.resize(|s| hole.contains(&s) || r.covers(s)) } else {
            let (top, bottom) = (self.chats[0].blocks * KV_BLOCK, self.chats.get(1).map_or(0, |c| c.blocks) * KV_BLOCK);
            let free = bottom.div_ceil(SLOT)..(self.main.arena_len - top) / SLOT;
            self.cache.resize(|s| hole.contains(&s) || !free.contains(&s))
        };
        if !out.is_empty() { self.main.change_table(&out.iter().map(|&e| (e, -1)).collect::<Vec<_>>()); }
    }

    // ------------------------------------------------------------ conversations come and go
    /// Saves a chat's recurrent state, so that a later prompt can branch off here.
    fn mark(&mut self, chat: usize, base: bool, tail: bool) {
        let c = &self.chats[chat];
        let pos = c.tokens.len();
        if pos == 0 || c.marks.last().is_some_and(|m| m.pos >= pos) { return; }
        let state = Arc::new(self.take(self.main.state(chat, c.ring), STATE));
        let c = &mut self.chats[chat];
        c.marks.push(Mark { pos, state, base, tail });
        if c.marks.len() > MARKS {
            // drop the one whose loss leaves the smallest gap
            if c.marks.iter().filter(|m| m.base).count() > 4 { c.marks.iter_mut().find(|m| m.base).unwrap().base = false; }
            let i = (0..c.marks.len() - 1).filter(|&i| !c.marks[i].base).min_by_key(|&i| c.marks[i + 1].pos - if i == 0 { 0 } else { c.marks[i - 1].pos }).unwrap();
            c.marks.remove(i);
        }
    }
    /// Bytes from the main card, once it is through with everything before. They come through a little page-locked memory and get their checksums
    /// there: a checksum of what has already been in a bad cell would only confirm the damage. One half is filled while the other is emptied.
    fn take(&self, from: Ptr, n: usize) -> Kept {
        let (s, pieces) = (&self.main.s, n.div_ceil(PIECE));
        let mut k = Kept { bytes: Vec::with_capacity(n), sums: Vec::with_capacity(pieces) };
        let half = |i: usize| (unsafe { self.desk.add(i % 2 * PIECE) }, PIECE.min(n - i * PIECE));
        let fetch = |i: usize| if i < pieces { let (to, n) = half(i); s.copy_d2h(to, from + (i * PIECE) as Ptr, n); };
        s.sync();
        fetch(0);
        for i in 0..pieces {
            s.sync();
            fetch(i + 1);
            let (at, n) = half(i);
            k.sums.push(sum(at, n));
            k.bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(at, n) });
        }
        k
    }
    /// Back to the main card, unless it was damaged in RAM: then nothing is copied.
    fn put(&self, to: Ptr, k: &Kept) -> bool {
        if let Some(x) = k.damage() { eprintln!("MEMORY ERROR: a conversation's memory has changed in RAM, {x}. That part of it is read again."); return false; }
        self.main.s.sync();
        self.main.s.copy_h2d(to, k.bytes.as_ptr(), k.bytes.len());
        self.main.s.sync();
        true
    }
    /// Back to the newest mark that is not after `same`.
    fn go_back(&mut self, chat: usize, same: usize) {
        if self.chats[chat].tokens.len() <= same { return; }
        let to = self.main.state(chat, self.chats[chat].ring);
        self.chats[chat].marks.retain(|m| m.pos <= same);
        let n = loop {
            match self.chats[chat].marks.last().cloned() {
                Some(m) => if self.put(to, &m.state) { break m.pos } else { self.chats[chat].marks.pop(); },
                None => { self.main.s.zero(to, STATE); self.main.s.sync(); break 0 }
            }
        };
        self.chats[chat].tokens.truncate(n);
        if let Some(d) = &mut self.drafter { d.rewind(chat, n); }
    }
    fn clear(&mut self, chat: usize) {
        let c = &mut self.chats[chat];
        c.marks.clear();
        c.tokens.clear();
        let to = self.main.state(chat, c.ring);
        self.main.s.zero(to, STATE);
        self.main.s.sync();
        if let Some(d) = &mut self.drafter { d.forget(chat); }
    }
    /// Finds the best place for a new question, and what has to be moved for it.
    fn place(&mut self, ids: &[u32]) -> (usize, Move) {
        let idle: Vec<usize> = (0..self.chats.len()).filter(|&i| self.chats[i].job.is_none()).collect();
        let kept = |c: &Chat| keeps(&c.tokens, places(&c.marks), ids);
        // the best one on the SSD, and how much of it
        let stored = self.disk.as_ref().and_then(|d| d.look(|all| all.iter().enumerate().map(|(i, c)| (keeps(&c.tokens, points(&c.marks), ids), i)).max())).unwrap_or((0, 0));
        let none = |keep: usize| Move { out: None, from: From::Nowhere, keep, block: 0 };
        // The same conversation goes on, or little of another is lost. What could go on from a state near a prompt's end is another question behind the
        // same texts: it gets a place of its own, or two chats about the same files would push each other out with every question.
        let same = |c: &Chat| keeps(&c.tokens, c.marks.iter().filter(|m| !m.tail).map(|m| m.pos), ids);
        if let Some((keep, i)) = idle.iter().map(|&i| (same(&self.chats[i]), i)).max() {
            if keep > 0 && self.chats[i].tokens.len() - keep <= (self.chats[i].tokens.len() / 4).max(1024) {
                let keep = kept(&self.chats[i]);
                let better = self.parked.iter().map(|p| keeps(&p.tokens, places(&p.marks), ids)).max().unwrap_or(0).max(stored.0);
                if better <= keep + 1024 { return (i, none(keep)); }
            }
        }
        // otherwise the chat that is missed least makes room: an empty or short one, else the one used longest ago
        let chat = idle.iter().copied().min_by_key(|&i| { let c = &self.chats[i]; (c.tokens.len() >= 2048, c.used) }).expect("begin is only called with a free chat");
        let room = |p: &[Parked]| p.iter().map(|p| p.bytes()).sum::<usize>();
        // --park, but never the last of the RAM: with one card the experts alone take 45 GiB
        let park = crate::mem::available().map_or(self.opt.park, |free| self.opt.park.min((room(&self.parked) + free).saturating_sub(SPARE)));
        let c = &self.chats[chat];
        let mut out = None;
        if c.tokens.len() >= 2048 {
            let p = Parked { tokens: c.tokens.clone(), kv: vec![], state: Arc::default(), marks: worth(&c.marks), used: c.used };
            let need = c.tokens.len().div_ceil(KV_POS) * KV_BLOCK + p.bytes();
            if need <= park {
                // an earlier copy of the same conversation is of no more use
                self.parked.retain(|q| !p.tokens.starts_with(&q.tokens));
                while room(&self.parked) + need > park {
                    // but not the one that is asked for now
                    let i = (0..self.parked.len()).min_by_key(|&i| (keeps(&self.parked[i].tokens, places(&self.parked[i].marks), ids) > 1024, self.parked[i].used)).unwrap();
                    self.parked.remove(i);
                }
                out = Some(p);
            }
        }
        // where its beginning is already: in this chat, in another one, in RAM, on the SSD
        let here = kept(&self.chats[chat]);
        let mut from = (here, From::Nowhere);
        for i in (0..self.chats.len()).filter(|&i| i != chat) { let k = kept(&self.chats[i]).min(self.chats[i].tokens.len()); if k > from.0 { from = (k, From::Chat(Twin { chat: i, tokens: ids[..k].to_vec(), marks: self.chats[i].marks.iter().filter(|m| m.pos <= k).cloned().collect() })); } }
        if let Some((k, i)) = self.parked.iter().enumerate().map(|(i, p)| (keeps(&p.tokens, places(&p.marks), ids), i)).max() {
            if k > from.0 && k + 1024 >= stored.0 {
                let p = &mut self.parked[i];
                self.clock += 1;
                p.used = self.clock;
                let whole = k == p.tokens.len();
                let marks: Vec<Mark> = p.marks.iter().filter(|m| m.pos <= k).cloned().collect();
                let state = if whole { p.state.clone() } else { marks.last().unwrap().state.clone() };
                let q = Parked { tokens: p.tokens[..k].to_vec(), kv: p.kv[..k.div_ceil(KV_POS)].to_vec(), state, marks, used: 0 };
                if whole { self.parked.remove(i); }
                from = (k, From::Parked(q));
            }
        }
        if let Some(d) = self.disk.as_ref().filter(|_| stored.0 > from.0 + 1024) {
            let (k, i) = stored;
            // the writer may have deleted it since
            if let Some(c) = d.look(|all| all.get(i).filter(|c| keeps(&c.tokens, points(&c.marks), ids) == k).cloned()) {
                d.touch(i);
                let marks: Vec<Point> = c.marks.into_iter().filter(|m| m.pos <= k).collect();
                let end = k == c.tokens.len() && marks.last().is_none_or(|m| m.pos < k);
                let parts = c.kv[..k.div_ceil(KV_POS)].iter().copied().chain(marks.iter().map(|m| m.state)).chain(end.then_some(c.state)).collect();
                from = (k, From::Disk(Coming { tokens: c.tokens[..k].to_vec(), marks, end, fetch: d.fetch(parts), states: vec![], begun: false }));
            }
        }
        (chat, Move { out, from: from.1, keep: from.0, block: 0 })
    }
    /// One block of context further. True when the conversation is where it should be.
    fn move_on(&mut self, chat: usize, mv: &mut Move) -> bool {
        if let Some(p) = &mut mv.out {
            let blocks = p.tokens.len().div_ceil(KV_POS);
            if p.kv.len() < blocks { let v = self.take(self.block(chat, p.kv.len()), KV_BLOCK); p.kv.push(Arc::new(v)); return false; }
            p.state = Arc::new(self.take(self.main.state(chat, self.chats[chat].ring), STATE));
            let p = mv.out.take().unwrap();
            self.copy_to_disk(&p);
            self.parked.push(p);
            return false;
        }
        if matches!(mv.from, From::Disk(_)) { return self.from_disk(chat, mv); }
        match &mv.from {
            From::Nowhere => { if mv.keep == 0 { self.clear(chat); } else { self.go_back(chat, mv.keep); } true }
            from => {
                if mv.block == 0 { self.clear(chat); self.fit(chat, mv.keep); }
                let blocks = mv.keep.div_ceil(KV_POS);
                if mv.block < blocks {
                    let to = self.block(chat, mv.block);
                    match from {
                        From::Parked(p) => if !self.put(to, &p.kv[mv.block]) { mv.shorten(mv.block * KV_POS); return false; },
                        From::Chat(t) => {
                            // A question may have come for the other chat meanwhile. What its memory holds is what its tokens say, at any time: is it still this?
                            let (a, b) = (mv.block * KV_POS, ((mv.block + 1) * KV_POS).min(mv.keep));
                            if self.chats[t.chat].tokens.get(a..b) != t.tokens.get(a..b) { mv.shorten(a); return false; }
                            self.main.s.copy_d2d(to, self.block(t.chat, mv.block), KV_BLOCK);
                            self.main.s.sync();
                        }
                        From::Nowhere | From::Disk(_) => unreachable!(),
                    }
                    mv.block += 1;
                    return false;
                }
                let to = self.main.state(chat, self.chats[chat].ring);
                let (tokens, marks) = match from {
                    From::Parked(p) => { if !self.put(to, &p.state) { let sound = mv.keep - 1; mv.shorten(sound); return false; } (p.tokens.clone(), p.marks.clone()) }
                    From::Chat(t) => {
                        // the other chat may have moved on since: only its marks are sure to be there
                        let mut marks = t.marks.clone();
                        while marks.last().is_some_and(|m| !self.put(to, &m.state)) { marks.pop(); }
                        let Some(m) = marks.last() else { return true };
                        (t.tokens[..m.pos].to_vec(), marks)
                    }
                    From::Nowhere | From::Disk(_) => unreachable!(),
                };
                let c = &mut self.chats[chat];
                (c.tokens, c.marks) = (tokens, marks);
                true
            }
        }
    }
    /// `move_on` for a conversation from the SSD: takes the next part of it, if that is here already. Another chat goes on writing meanwhile.
    fn from_disk(&mut self, chat: usize, mv: &mut Move) -> bool {
        let alone = self.chats.iter().filter(|c| c.job.is_some()).count() < 2;
        let From::Disk(d) = &mut mv.from else { unreachable!() };
        let blocks = mv.keep.div_ceil(KV_POS);
        if mv.block < blocks || d.states.len() < d.marks.len() + d.end as usize {
            let Some(got) = d.fetch.next(if alone { Duration::from_millis(2) } else { Duration::ZERO }) else { return false };
            let got = got.map_err(|x| eprintln!("a part of a conversation on the SSD cannot be used: {x}. What it had is read again.")).ok();
            if !std::mem::replace(&mut d.begun, true) { self.clear(chat); self.fit(chat, mv.keep); }
            if mv.block >= blocks { d.states.push(got.map(Arc::new)); return false; }
            if got.is_some_and(|k| self.put(self.block(chat, mv.block), &k)) { mv.block += 1; return false; }
            // up to here everything is there: the conversation goes on from its newest mark before
            let sound = mv.block * KV_POS;
            d.marks.retain(|m| m.pos <= sound);
            mv.keep = d.marks.last().map_or(0, |m| m.pos);
            mv.block = mv.keep.div_ceil(KV_POS);
            d.end = false;
            if mv.keep == 0 { mv.from = From::Nowhere; } else { d.fetch = self.disk.as_ref().expect("it came from there").fetch(d.marks.iter().map(|m| m.state).collect()); }
            return false;
        }
        let end = if d.end { d.states.pop().unwrap() } else { None };
        let mut marks: Vec<Mark> = d.marks.iter().zip(&d.states).filter_map(|(m, s)| Some(Mark { pos: m.pos, state: s.clone()?, base: m.base, tail: false })).collect();
        let to = self.main.state(chat, self.chats[chat].ring);
        if !end.is_some_and(|s| self.put(to, &s)) {
            while marks.last().is_some_and(|m| !self.put(to, &m.state)) { marks.pop(); }
            let Some(m) = marks.last() else { (mv.from, mv.keep) = (From::Nowhere, 0); return false };
            d.tokens.truncate(m.pos);
        }
        let c = &mut self.chats[chat];
        (c.tokens, c.marks) = (std::mem::take(&mut d.tokens), marks);
        true
    }

    // ------------------------------------------------------------ conversations go to the SSD
    /// A conversation that was set aside in RAM goes there too, behind everybody's back: who knows how long the PC is on.
    fn copy_to_disk(&mut self, p: &Parked) {
        let Some(d) = &self.disk else { return };
        if p.tokens.len() < LEAST || !d.fits(p.bytes()) || d.queued() > WAITING || d.look(|all| all.iter().any(|c| c.tokens == p.tokens)) { return; }
        let who = self.chats.len() + self.savers;
        let part = |k: &Arc<Kept>| d.part(who, k.clone());
        let c = Stored { tokens: p.tokens.clone(), kv: p.kv.iter().map(part).collect(), marks: p.marks.iter().filter(|m| !m.tail).map(|m| Point { pos: m.pos, state: part(&m.state), base: m.base }).collect(), state: part(&p.state), used: SystemTime::now() };
        d.chat(who, c);
        self.savers += 1;
    }
    /// The next chat that should go there, if there is one that has rested for so long.
    fn begin_saving(&mut self, rest: Duration) -> bool {
        let Some(d) = &self.disk else { return false };
        let Some(i) = self.chats.iter().position(|c| c.unsaved() && c.rest.is_none_or(|t| t.elapsed() >= rest)) else { return false };
        let c = &mut self.chats[i];
        let of = (c.tokens.len(), c.used);
        if d.fits(c.tokens.len().div_ceil(KV_POS) * KV_BLOCK + MARKS * STATE) { self.saving = Some(Saving { chat: i, of, kv: vec![] }); } else { c.saved = of; }
        true
    }
    /// A block of the conversation that is being saved, or, after the last one, all that is left. If it has gone on meanwhile, its next rest will do.
    fn save_on(&mut self) {
        let (Some(mut x), Some(d)) = (self.saving.take(), &self.disk) else { return };
        let c = &self.chats[x.chat];
        if c.job.is_some() || (c.tokens.len(), c.used) != x.of { return; }
        if x.kv.len() < c.tokens.len().div_ceil(KV_POS) {
            x.kv.push(d.part(x.chat, Arc::new(self.take(self.block(x.chat, x.kv.len()), KV_BLOCK))));
            self.saving = Some(x);
            return;
        }
        let state = d.part(x.chat, Arc::new(self.take(self.main.state(x.chat, c.ring), STATE)));
        let marks = worth(&c.marks).iter().filter(|m| !m.tail).map(|m| Point { pos: m.pos, state: d.part(x.chat, m.state.clone()), base: m.base }).collect();
        d.chat(x.chat, Stored { tokens: c.tokens.clone(), kv: x.kv, state, marks, used: SystemTime::now() });
        self.chats[x.chat].saved = x.of;
    }
    /// The engine ends: what is on the card or in RAM and not on the SSD goes there now.
    fn save_all(&mut self) {
        let Some(d) = &self.disk else { return };
        let (t, before) = (Instant::now(), d.holds().1);
        d.hurry();
        for i in 0..self.chats.len() {
            let Some(j) = self.chats[i].job.take() else { continue };
            self.clock += 1;
            self.chats[i].used = self.clock;
            if matches!(&j.phase, Phase::Moving(m) if m.half()) { self.clear(i); }
        }
        self.saving = None;
        for p in std::mem::take(&mut self.parked) { while self.disk.as_ref().is_some_and(|d| d.queued() > WAITING) && t.elapsed() < CLOSING { std::thread::sleep(Duration::from_millis(5)); } self.copy_to_disk(&p); }
        while t.elapsed() < CLOSING && (self.saving.is_some() || self.begin_saving(Duration::ZERO)) {
            if self.disk.as_ref().is_some_and(|d| d.queued() > WAITING) { std::thread::sleep(Duration::from_millis(5)); } else { self.save_on(); }
        }
        let Some(d) = &mut self.disk else { return };
        let all = d.close(CLOSING.saturating_sub(t.elapsed()));
        let (n, bytes) = d.holds();
        eprintln!("{n} conversations are on the SSD ({:.1} GiB, {:.1} of them written now, in {:.1} s){}", bytes as f64 / (1u64 << 30) as f64, bytes.saturating_sub(before) as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f64(), if all { "" } else { "; the time was not enough for all" });
    }

    // ------------------------------------------------------------ pictures
    /// The next picture that has to be read before the next chunk of a chat's prompt.
    fn unseen(&self, chat: usize) -> Option<Arc<Picture>> {
        let (pos, t, _) = self.next_chunk(chat);
        self.chats[chat].job.as_ref()?.pictures.iter().find(|(at, p)| *at < pos + t && at + p.tokens() > pos && p.seen().is_none()).map(|x| x.1.clone())
    }
    /// Begins to read a picture for a chat. Experts give way for as long as that takes.
    fn look(&mut self, chat: usize, p: Arc<Picture>) {
        self.settle();
        self.hole = self.eyes_at..self.eyes_at + Eyes::room(&p).div_ceil(SLOT);
        self.make_room();
        self.sight = Some((chat, self.eyes.as_ref().expect("begin refuses pictures without eyes").look(p, self.slot(self.eyes_at), self.main.s)));
    }
    /// Takes the picture that is being read a little further. `alone`: no other chat waits for the card.
    fn glance(&mut self, alone: bool) -> Result<(), String> {
        let Some((chat, mut sight)) = self.sight.take() else { return Ok(()) };
        if sight.given_up() {
            if sight.over() { self.main.s.sync(); self.close(); } else { self.sight = Some((chat, sight)); }
            return Ok(());
        }
        let eyes = self.eyes.as_ref().unwrap();
        let got = sight.go(eyes, if alone { 3.0 * GLANCE } else { GLANCE });
        if got == Ok(Got::All) {
            let v = sight.result(eyes);
            sight.pic.set_seen(v);
            self.close();
            return Ok(());
        }
        self.sight = Some((chat, sight));
        if got? == Got::Some && alone {
            // no more than two such portions are queued, so that a cancel or another chat does not wait long
            self.main.s.record(self.glances[0]);
            self.main.s.hand_over();
            self.glances.swap(0, 1);
            self.glances[0].wait();
        }
        Ok(())
    }
    /// A picture or the long chunks are read, or nobody wants them any more: the experts get their room back.
    fn close(&mut self) {
        self.settle();
        self.hole = 0..0;
        self.make_room();
    }

    // ------------------------------------------------------------ reading a prompt
    /// The chunks of a chat that are on their way.
    fn under_way(&self, chat: usize) -> impl Iterator<Item = &Reading> { self.ending.iter().chain(self.lanes.iter().flatten()).filter(move |r| r.c.slot == chat) }
    fn reading(&self) -> bool { !self.ending.is_empty() || self.lanes.iter().any(|l| l.is_some()) }
    /// How far a chat is or will be read once these are over.
    fn ahead(&self, chat: usize) -> usize { self.under_way(chat).map(|r| r.c.pos + r.c.t).max().unwrap_or(self.chats[chat].tokens.len()) }
    /// Where the next chunk of a chat's prompt begins, how many tokens it has, and whether it is a long one.
    fn next_chunk(&self, chat: usize) -> (usize, usize, bool) {
        let (pos, j) = (self.ahead(chat), self.chats[chat].job.as_ref().unwrap());
        // a chunk also ends where a mark is wanted
        let split = j.splits.iter().copied().filter(|&s| s >= pos + 256 && s < j.want).min().unwrap_or(j.want);
        // Nobody else should have to wait for a long one. The end of a prompt is read as always: the draft model looks at its last tokens, and there
        // are states to go back to.
        let alone = self.sight.is_none() && self.chats.iter().filter(|c| c.job.is_some()).count() == 1;
        let whole = split.min(j.want.saturating_sub(KV_POS + QUESTION)).saturating_sub(pos) / CHUNK * CHUNK;
        if alone && self.long.t > 0 && whole >= 2 * CHUNK { return (pos, whole.min(self.long.t), true); }
        (pos, (split - pos).min(self.opt.chunk), false)
    }
    fn long_ones(&self) -> usize { self.lanes.iter().flatten().filter(|r| r.c.room.is_some()).count() }
    /// The experts lend the memory for long chunks.
    fn open_room(&mut self) {
        let Some(hole) = self.long.place(&self.middle) else { self.long.t = 0; return };
        self.settle();
        self.hole = hole;
        self.make_room();
        self.main.s.sync(); // what is queued may still read those who leave, and the thread that fills the staging area does not wait for it
        self.room = Some(Room::new(self.slot(self.hole.start), self.long.t, self.long.lanes, self.long.parts));
    }
    /// Starts the next chunk in a free lane; its pictures have been read.
    fn chunk(&mut self, lane: usize, chat: usize) {
        if self.next_chunk(chat).2 && self.room.is_none() { self.open_room(); } // without room `next_chunk` is another one
        let (pos, t, long) = self.next_chunk(chat);
        self.fit(chat, pos + t);
        let j = self.chats[chat].job.as_ref().unwrap();
        let taps = self.drafter.is_some() && j.want < pos + t + KV_POS;
        let ids = unsafe { std::slice::from_raw_parts_mut(self.main.post.desks[lane].ids as *mut u32, t) };
        for (to, &id) in ids.iter_mut().zip(&j.ids[pos..]) { *to = if stands_in(id) { IMG } else { id }; }
        let seen: Vec<(usize, &[f32])> = j.pictures.iter().filter(|(at, p)| *at < pos + t && at + p.tokens() > pos).map(|(at, p)| {
            let (from, to) = (pos.max(*at), (pos + t).min(at + p.tokens()));
            (from - pos, &p.seen().expect("read before the prompt")[(from - at) * H..(to - at) * H])
        }).collect();
        let ring = (self.chats[chat].ring + self.under_way(chat).count()) % RING;
        let mut c = Chunk::new(lane, chat, pos, t, ring, taps, self.room.filter(|_| long));
        self.main.chunk_begin(&c, &seen);
        self.seq = self.seq.wrapping_add(1);
        let b = self.main.chunk_go(&mut c, self.seq).unwrap();
        self.lanes[lane] = Some(Reading { c, b, seq: self.seq });
    }
    /// Computes the experts of the block that waits for them, and queues everything up to the next one.
    fn chunk_step(&mut self, mut r: Reading) -> Result<(), String> {
        let (post, t, l, main) = (self.main.post, r.c.t, r.c.lane, self.main.clone());
        let desk = &post.desks[l];
        if !until(PATIENCE, || post.sign(Sign::Routed(l)).load(Acquire) == r.seq || post.trouble().load(Relaxed) != 0) || post.trouble().load(Relaxed) != 0 { return Err("the main card does not get on with the prompt".into()); }
        let Ffn::Moe(q) = &main.m.blocks[r.b].ffn else { unreachable!() };
        let lay = q.mi * EXPERTS;
        // (token, rank) pairs by expert
        let route = unsafe { std::slice::from_raw_parts(desk.route as *const u32, t * KX) };
        let mut start = [0u32; EXPERTS + 1];
        for &e in route { start[e as usize + 1] += 1; }
        for e in 0..EXPERTS { start[e + 1] += start[e]; }
        let count = |e: usize| (start[e + 1] - start[e]) as usize;
        let (mut next, mut tasks) = (start, vec![0u32; t * KX]);
        for (i, &e) in route.iter().enumerate() { tasks[next[e as usize] as usize] = i as u32; next[e as usize] += 1; }
        let of = |e: usize| &tasks[start[e] as usize..start[e + 1] as usize];
        self.warm(lay, t, route, &count, r.c.pos + t == self.chats[r.c.slot].job.as_ref().map_or(0, |j| j.want));

        // who computes what
        let on = unsafe { std::slice::from_raw_parts_mut(desk.on as *mut u8, t * KX) };
        on.fill(1);
        let table = &self.cache.table[lay..lay + EXPERTS];
        let mut here: Vec<usize> = (0..EXPERTS).filter(|&e| table[e] >= 0 && count(e) > 0).collect();
        let far: Vec<usize> = (0..EXPERTS).filter(|&e| table[e] < -1 && count(e) > 0).collect();
        let mut cold: Vec<usize> = (0..EXPERTS).filter(|&e| table[e] == -1 && count(e) > 0).collect();
        here.sort_by_key(|&e| table[e]);
        // Those that are only in RAM: the processor takes the least used ones, the main card gets the rest, so that both finish together.
        cold.sort_by_key(|&e| count(e));
        let (pcie, read, per) = self.costs;
        let (mut n_cpu, mut us, mut taken) = (0, 0.0, 0);
        while n_cpu < cold.len() {
            let n = count(cold[n_cpu]);
            let more = us + read.max(n as f64 * per);
            if more > (cold.len() - n_cpu) as f64 * pcie || taken + n > CPU_TASKS { break; }
            (us, taken, n_cpu) = (more, taken + n, n_cpu + 1);
        }
        let stream = cold.split_off(n_cpu);
        for &e in &far { for &i in of(e) { on[i as usize] = 2; } }
        self.totals.lent += stream.len() as u64;

        let mut w = Lists::new(desk.groups[0], desk.tasks[0]);
        for &e in &here { w.add(of(e), self.slot(table[e] as usize)); }
        w.close();
        let resident = w.batches.len();
        let turns = r.c.room.map_or(PARTS, |r| r.parts);
        let mut parts = vec![]; // (experts, batches)
        for part in stream.chunks(STAGE) {
            // the parts of the staging area take turns, across blocks and lanes
            self.staged = self.staged.wrapping_add(1);
            let (from, at) = (w.batches.len(), self.staged as usize % turns * STAGE);
            let list: Vec<(usize, Ptr)> = part.iter().enumerate().map(|(j, &e)| (lay + e, r.c.room.map_or(main.stage + ((at + j) * SLOT) as Ptr, |r| r.staged(at + j)))).collect();
            for (&e, x) in part.iter().zip(&list) { w.add(of(e), x.1); }
            w.close();
            parts.push((list, self.staged, from..w.batches.len()));
        }
        main.chunk_lists(&r.c, w.ng, w.nt);
        for (g, t0) in &w.batches[..resident] { main.chunk_experts(&r.c, g.clone(), *t0); }
        main.s.hand_over();
        if !far.is_empty() {
            let h = self.helper.clone().unwrap();
            let mut f = Lists::new(desk.groups[1], desk.tasks[1]);
            for &e in &far { f.add(of(e), h.slot((-2 - table[e]) as usize)); }
            f.close();
            hip::with(hip::HELPER, || h.chunk(l, t, f.ng, f.nt, &f.batches, r.seq));
            hip::crossed(hip::HELPER, f.ng * 16 + f.nt * 4 + t * KX * 5, 0); // its lists; the rest are copies
        }
        for (list, n, batches) in parts {
            // a part of the staging area is free again once the card is through with the one that had it before
            self.crew.load(Load::Stage { list, after: n.wrapping_sub(turns as u32), ready: n });
            main.wait(Sign::StageIn, n, 4);
            for (g, t0) in &w.batches[batches] { main.chunk_experts(&r.c, g.clone(), *t0); }
            main.signal(Sign::StageOut, n);
        }
        for &e in &cold { for &i in of(e) { on[i as usize] = 0; } }
        // what the kernels fetch from RAM and put there themselves: see chunk_go, chunk_lists, chunk_merge and Helper::chunk
        let rows = |who: u8| on.chunks(KX).filter(|x| x.contains(&who)).count();
        hip::crossed(hip::MAIN, w.ng * 16 + w.nt * 4 + t * KX * 5 + ((if far.is_empty() { 0 } else { rows(2) }) + if cold.is_empty() { 0 } else { rows(0) }) * L * 4, t * (KX * 8 + L * 2));
        if !cold.is_empty() { main.wait(Sign::Cold(l), r.seq, 1); }
        if !far.is_empty() { main.wait(Sign::Far(l), r.seq, 2); }
        main.chunk_merge(&r.c, r.b);
        self.seq = self.seq.wrapping_add(1);
        let next = main.chunk_go(&mut r.c, self.seq);
        if next.is_none() {
            if let Some(d) = &mut self.drafter { if r.c.taps { d.remember(&main.s, r.c.slot, main.big_taps(l), r.c.pos, t); } }
            main.signal(Sign::Over, self.seq);
        }
        main.s.hand_over();
        if !cold.is_empty() { self.cpu_share(desk, t, lay, &cold, &of); post.sign(Sign::Cold(l)).store(r.seq, Release); }
        r.seq = self.seq;
        if let (None, true, Some(f)) = (next, r.c.taps, &mut self.record) {
            let j = self.chats[r.c.slot].job.as_ref().unwrap();
            let from = j.want.saturating_sub(4300).saturating_sub(r.c.pos).min(t);
            note(f, [1, r.c.slot as u32, (r.c.pos + from) as u32, (t - from) as u32].into_iter().chain(j.ids[r.c.pos + from..r.c.pos + t].iter().copied()));
            main.record(Some(l), from, t, f);
        }
        match next {
            Some(b) => { r.b = b; self.lanes[l] = Some(r); }
            None => self.ending.push_back(r),
        }
        Ok(())
    }
    /// Takes note of the chunks that are over. `wait`: there is nothing else to do until the next one is.
    fn chunks_over(&mut self, wait: bool) -> Result<(), String> {
        let post = self.main.post;
        let over = |seq: u32| post.sign(Sign::Over).load(Acquire).wrapping_sub(seq) as i32 >= 0;
        if let (true, Some(r)) = (wait, self.ending.front()) { if !until(PATIENCE, || over(r.seq)) { return Err("the main card does not come to the end of a chunk".into()); } }
        while self.ending.front().is_some_and(|r| over(r.seq)) {
            if post.trouble().load(Acquire) != 0 { return Err("a card gave up waiting in the middle of a prompt".into()); }
            let r = self.ending.pop_front().unwrap();
            self.last = r.c.lane;
            let c = &mut self.chats[r.c.slot];
            let Some(j) = &c.job else { continue };
            debug_assert_eq!(c.tokens.len(), r.c.pos);
            c.tokens.extend_from_slice(&j.ids[r.c.pos..r.c.pos + r.c.t]);
            c.ring = (c.ring + 1) % RING;
            let end = c.tokens.len();
            let split = j.splits.contains(&end);
            let tail = !split && end < j.want && near_end(end, j.ids.len(), self.opt.chunk, &j.splits) && c.marks.last().map_or(end >= SAVING, |m| m.tail || end >= m.pos + SAVING);
            if split || tail || end == j.want { self.mark(r.c.slot, split, tail); }
            let c = &mut self.chats[r.c.slot];
            c.look.follow(&c.tokens);
        }
        Ok(())
    }
    /// The use of a layer's experts in a chunk.
    fn warm(&mut self, lay: usize, t: usize, route: &[u32], count: &dyn Fn(usize) -> usize, last: bool) {
        let (keep, long) = ((1.0 - 1.0 / MEMORY).powi(t as i32), (1.0 - 1.0 / LONG).powi(t as i32));
        let c = &mut self.cache;
        for e in 0..EXPERTS {
            let share = count(e) as f32 / t as f32;
            c.heat[lay + e] = c.heat[lay + e] * keep + (1.0 - keep) * share;
            c.long[lay + e] = c.long[lay + e] * long + (1.0 - long) * share;
        }
        self.unsaved += t / MOE;
        if !last { return; }
        // What comes next resembles the end of the prompt more than its average.
        let d = 1.0 - 1.0 / 300.0f32;
        let mut w = 0.5 * (1.0 - d);
        for e in 0..EXPERTS { c.heat[lay + e] *= 0.5; }
        for x in (t.saturating_sub(2000)..t).rev() { for &e in &route[x * KX..(x + 1) * KX] { c.heat[lay + e as usize] += w; } w *= d; }
    }
    /// The processor's experts of a layer, the most used first.
    fn cpu_share<'a>(&mut self, desk: &Desk, t: usize, lay: usize, cold: &[usize], of: &(dyn Fn(usize) -> &'a [u32] + Sync)) {
        let mut at = vec![u32::MAX; t * KX]; // pair -> its output in cpu_part
        let mut n = 0u32;
        for &e in cold { for &i in of(e) { at[i as usize] = n; n += 1; } }
        let (hl, wts, hc, cl, cp) = (desk.lat, desk.wts, desk.cpu, self.cpu_lat.as_mut_ptr() as usize, self.cpu_part.as_mut_ptr() as usize);
        let (pool, store) = (&self.crew.pool, &self.main.m.store);
        pool.run(t.div_ceil(64), &|j| unsafe {
            let (a, b) = (j * 64, ((j + 1) * 64).min(t));
            cpu::half_to_f32((hl as *const u16).add(a * L), (cl as *mut f32).add(a * L), (b - a) * L);
        });
        pool.run(cold.len(), &|j| unsafe {
            thread_local! { static TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
            let e = cold[cold.len() - 1 - j];
            for part in of(e).chunks(32) {
                let x: Vec<*const f32> = part.iter().map(|&i| (cl as *const f32).add(i as usize / KX * L)).collect();
                let y: Vec<*mut f32> = part.iter().map(|&i| (cp as *mut f32).add(at[i as usize] as usize * L)).collect();
                TMP.with(|tmp| maths::expert(store.at(lay + e), &x, &y, &mut tmp.borrow_mut()));
            }
        });
        pool.run(t.div_ceil(32), &|j| unsafe {
            let mut sum = [0f32; L];
            for x in j * 32..((j + 1) * 32).min(t) {
                if at[x * KX..(x + 1) * KX].iter().all(|&n| n == u32::MAX) { continue; } // the card does not read this row
                sum.fill(0.0);
                for i in x * KX..(x + 1) * KX { if at[i] != u32::MAX { cpu::axpy(*(wts as *const f32).add(i), (cp as *const f32).add(at[i] as usize * L), sum.as_mut_ptr(), L); } }
                std::ptr::copy_nonoverlapping(sum.as_ptr(), (hc as *mut f32).add(x * L), L);
            }
        });
    }
    // ------------------------------------------------------------ writing
    /// Whose turn it is to write. A pass has room for two chats: of more, those that have waited longest.
    fn turns(&self) -> Vec<usize> { turns(self.chats.iter().enumerate().filter(|(_, c)| c.job.as_ref().is_some_and(|j| matches!(j.phase, Phase::Writing))).map(|(i, c)| (c.wrote, i)).collect()) }
    /// One pass for these chats, one or two.
    fn write(&mut self, who: &[usize]) -> Result<(), String> {
        let t0 = Instant::now();
        // guesses
        let sure: usize = who.iter().map(|&i| self.chats[i].job.as_ref().unwrap().feed.len()).sum();
        let waited = self.drafter.as_ref().filter(|_| who.iter().any(|&i| self.chats[i].job.as_ref().unwrap().asked.is_some())).map_or(Ok(()), |d| d.wait());
        if let Err(x) = &waited { eprintln!("draft model: {x}"); }
        // per chat: guesses with their chances, the earlier text's guesses, and what the draft model thought of its own if they are its
        let (mut lines, mut texts, mut drafted): (Vec<Vec<(u32, f32)>>, Vec<Vec<u32>>, Vec<Vec<f32>>) = (vec![], vec![], vec![]);
        let mut hopes: Vec<Vec<Hope>> = vec![]; // if they were drawn, see guess.rs
        for &i in who {
            let c = &mut self.chats[i];
            let j = c.job.as_ref().unwrap();
            let room = (VT - sure).min(j.max - j.got - 1).min((self.opt.ctx - 1).saturating_sub(c.tokens.len() + j.feed.len()));
            let text = if self.plain { vec![] } else { c.look.guess(room) }; // also judged when not used
            let odds = c.look.odds();
            let ask = j.asked.filter(|_| waited.is_ok());
            let (mut line, mut own, mut drawn) = (vec![], vec![], vec![]);
            if !text.is_empty() && (odds > SURE || ask.is_none() && odds > 0.4) { line = text.iter().map(|&t| (t, odds)).collect(); }
            else if let Some(k) = ask {
                if let Some(f) = &mut self.record { let (ids, scores) = self.drafter.as_ref().unwrap().picks(k); note(f, [3, i as u32, (c.tokens.len() + j.feed.len() - 1) as u32, 0].into_iter().chain(ids.iter().copied()).chain(scores.iter().map(|x| x.to_bits()))); }
                let d = self.drafter.as_ref().unwrap();
                if !j.sp.fixed && manner(&j.sp).mode == 0 {
                    let t = &self.trust;
                    for (p, (h, sure)) in d.hopes(k, room.min(VT - 1), &j.sp, c.tokens.len() + j.feed.len() - 1, |p, s| t[1][p][bin(s)] >= t[2][p][bin(s)]).into_iter().enumerate() {
                        line.push((h.guess, t[2 - h.sure as usize][p][bin(sure)]));
                        own.push(sure);
                        drawn.push(h);
                    }
                } else {
                    for (p, (t, sure)) in d.line(k, room.min(VT - 1)).into_iter().enumerate() { line.push((t, self.trust[0][p][bin(sure)])); own.push(sure); }
                }
            }
            lines.push(line);
            texts.push(text);
            drafted.push(own);
            hopes.push(drawn);
        }
        // `pace` begins before the draft model is waited for; between the end of a pass and that lie some 0.3 ms
        let n = share(VT, sure, &lines.iter().map(|l| l.iter().map(|x| x.1).collect()).collect::<Vec<_>>(), |n| self.pace[n] + 0.3, hopes.iter().any(|h| !h.is_empty()));
        for (l, n) in lines.iter_mut().zip(n) { l.truncate(n); }

        // the pass: each chat's certain tokens, then its guesses
        let (mut parts, mut rows, mut us, mut adjust, mut manners) = (vec![], 0, [0f32; VT], [(0, 1.0); VT], [manner(&self.chats[who[0]].job.as_ref().unwrap().sp); 2]);
        for (k, &i) in who.iter().enumerate() {
            let pos = self.chats[i].tokens.len();
            let n = self.chats[i].job.as_ref().unwrap().feed.len() + lines[k].len();
            self.fit(i, pos + n);
            let c = &mut self.chats[i];
            let j = c.job.as_mut().unwrap();
            for (t, id) in j.feed.iter().copied().chain(lines[k].iter().map(|x| x.0)).enumerate() { self.main.post.ids()[rows + t] = id; us[rows + t] = uniform(j.sp.seed, pos + t); }
            manners[k] = manner(&j.sp);
            if let Some(r) = &mut j.repeats {
                // for each place as if the guesses before it were right; if one is not, nothing drawn after it counts anyway
                for (g, t) in (j.feed.len() - 1..n).enumerate() {
                    if g > 0 { r.push(lines[k][g - 1].0); }
                    adjust[rows + t] = (r.list(self.main.post.adjust(rows + t)), j.sp.penalty.repeat);
                }
                for _ in &lines[k] { r.pop(); }
            }
            for (g, h) in hopes[k].iter().take(lines[k].len()).enumerate() { *self.main.post.hope(rows + j.feed.len() - 1 + g) = *h; }
            parts.push(Part { slot: i, pos, n, ring: c.ring });
            rows += n;
        }
        let ran = self.run(&parts, rows, manners, us, adjust);
        for t in 0..VT { self.main.post.hope(t).n = 0; }
        ran?;
        if !self.reading() && self.sight.is_none() { let ms = t0.elapsed().as_secs_f32() * 1e3; if ms < 60.0 { self.pace[rows] += 0.05 * (ms - self.pace[rows]); } }

        // what came out
        let mut at = 0;
        for (k, p) in parts.iter().enumerate() {
            let i = who[k];
            self.count(p, at);
            let main = self.main.clone();
            let c = &mut self.chats[i];
            c.wrote = (self.step, c.wrote.0);
            let j = c.job.as_mut().unwrap();
            if j.got == 0 { j.first = Instant::now(); }
            let (certain, guess) = (j.feed.len(), &lines[k]);
            let mut used = certain;
            let mut over = None;
            let mut news = vec![];
            for g in 0..=guess.len() {
                let row = certain - 1 + g;
                let o = main.post.out(at + row);
                let drawn = unsafe { if std::ptr::read_volatile(&o.overflow) != 0 { None } else { Some(std::ptr::read_volatile(&o.token)) } };
                let tok = match drawn {
                    Some(x) if j.rules.as_mut().is_none_or(|r| r.allows(x)) => x,
                    _ => {
                        // drawn again from all scores: the allowed tokens keep the chances they would have had alone
                        j.redrawn += 1;
                        let mut l = scores(&main, &self.helper, self.far, at + row);
                        if let Some(r) = &mut j.rules { r.mask(&mut l); }
                        pick(&l, &j.sp, uniform(if drawn.is_some() { j.sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C } else { j.sp.seed }, p.pos + row))
                    }
                };
                if let Some(r) = &mut j.rules { r.take(tok); }
                if let Some(r) = &mut j.repeats { r.push(tok); }
                j.got += 1;
                news.push(tok);
                c.look.push(tok);
                let right = guess.get(g).is_some_and(|x| x.0 == tok);
                if !j.to.token(tok) { over = Some(Why::Told); } else if j.got >= j.max || p.pos + used + 1 >= self.opt.ctx { over = Some(Why::Length); }
                if right { used += 1; } // the model has seen it already
                if over.is_some() || !right { break; }
            }
            c.tokens.extend_from_slice(&main.post.ids()[at..at + used]);
            c.ring = (c.ring + used) % RING;
            if let Some(f) = &mut self.record {
                note(f, [2, i as u32, p.pos as u32, used as u32, j.sp.seed as u32, j.sp.temp.to_bits(), (j.got - news.len()) as u32, news.len() as u32].into_iter().chain(main.post.ids()[at..at + used].iter().copied()).chain(news.iter().copied()));
                main.record(None, at, at + used, f);
            }
            if std::env::var_os("REDCHONK_GUESSES").is_some() { eprintln!("chat {i} at {}: guessed {:?} {:?}, came {news:?}", p.pos, guess, drafted[k]); }
            j.feed = vec![*news.last().unwrap()];
            j.stats.passes += 1;
            let right = used - certain;
            for s in [&mut j.stats, &mut self.stats] { s.guesses += guess.len() as u64; s.right += right as u64; }
            // those behind a wrong one were not tried: nobody knows what would have come in their place
            for (g, x) in self.totals.places.iter_mut().enumerate().take(guess.len().min(right + 1)) { x[0] += 1; x[1] += (g < right) as u64; }
            c.look.learn(&texts[k], &news);
            for (g, &sure) in drafted[k].iter().enumerate().take(guess.len()) {
                if g > right { break; }
                let mut learn = |kind: usize, x: f32| { let r = &mut self.trust[kind][g][bin(sure)]; *r += 0.03 * (x - *r); };
                let Some(h) = hopes[k].get(g) else { learn(0, (g < right) as u32 as f32); continue };
                // the card knows how likely either kind was to count, but nothing of the rules for JSON
                let o = main.post.out(at + certain - 1 + g);
                let (likeliest, drawn) = unsafe { (std::ptr::read_volatile(&o.likeliest), std::ptr::read_volatile(&o.drawn)) };
                if likeliest >= 0.0 && j.rules.is_none() { learn(1, likeliest); learn(2, drawn); } else { learn(2 - h.sure as usize, (g < right) as u32 as f32); }
                if std::env::var_os("REDCHONK_GUESSES").is_some() { eprintln!("place {g} sure {sure:.3} {} likeliest {likeliest:.4} drawn {drawn:.4}", if h.sure == 1 { "L" } else { "D" }); }
            }
            if let Some(d) = &mut self.drafter { d.rewind(i, p.pos + used); d.know(&news); }
            // a token that ended the answer and was seen already is part of the conversation
            if over.is_some() && certain - 1 + news.len() == used { j.feed.clear(); }
            if let Some(w) = over { self.finish(i, w); }
            at += p.n;
        }
        self.stats.passes += 1;
        self.ask(&self.turns());
        Ok(())
    }
    /// Asks the draft model what follows, for those chats whose earlier text does not say it well enough. Its last answer is gone then, also for others.
    fn ask(&mut self, who: &[usize]) {
        let mut asks = vec![];
        for j in self.chats.iter_mut().filter_map(|c| c.job.as_mut()) { j.asked = None; }
        for &i in who {
            let c = &mut self.chats[i];
            let j = c.job.as_mut().unwrap();
            if self.drafter.is_none() || self.plain || j.feed.len() != 1 || !c.look.guess(1).is_empty() && c.look.odds() > SURE { continue; }
            j.asked = Some(asks.len());
            asks.push((i, j.feed[0], c.tokens.len()));
        }
        if let (Some(d), false) = (&mut self.drafter, asks.is_empty()) { d.guess(&self.main.s, &asks); self.main.s.hand_over(); }
    }
    /// Runs a pass and waits for its tokens; once more if somebody on the way gave up waiting for somebody else.
    fn run(&mut self, parts: &[Part], rows: usize, manners: [Manner; 2], us: [f32; VT], adjust: [(usize, f32); VT]) -> Result<(), String> {
        for attempt in 0..2 {
            self.step += 1;
            let t0 = Instant::now();
            let (main, step) = (self.main.clone(), self.step);
            // while the other chat reads, the helper has its experts to calculate
            let d = Draw { n: rows, n0: parts[0].n, manner: manners, us, adjust, step, far: if self.helper.is_some() && !self.reading() { SHARE.load(Relaxed) } else { 0 } };
            self.far = d.far;
            self.crew.pass(&d);
            main.pass(parts, step, self.drafter.is_some());
            main.draw(&d);
            main.s.hand_over();
            if let Some(d) = &mut self.drafter { let mut at = 0; for p in parts { d.remember(&main.s, p.slot, main.small_taps() + (at * TAP) as Ptr, p.pos, p.n); at += p.n; } }
            main.s.hand_over();
            if self.reading() { if let Some(n) = &mut self.spoil { *n -= 1; if *n == 0 { self.spoil = None; main.post.trouble().store(2, Release); } } }
            self.swaps(attempt == 0);
            if self.timed.is_some() { self.watch(step, rows, t0); }
            else if let Some(nap) = std::time::Duration::from_secs_f32(self.pace[rows] * 0.6e-3).checked_sub(t0.elapsed()) { std::thread::sleep(nap); } // no pass is that quick, and a core that spins takes 6 W
            let there = until(PATIENCE, || (0..rows).all(|t| main.post.out(t).seq.load(Acquire) == step as u32 + 1)) && self.crew.over(PATIENCE);
            let trouble = main.post.trouble().load(Acquire);
            if there && trouble == 0 { return Ok(()); }
            let who = ["nobody said why", "the main card waited in vain for the processor", "the main card waited in vain for the helper card", "the helper card waited in vain for the main card", "the main card waited in vain for experts from RAM", "the helper card's queues waited in vain for each other"][trouble.min(5) as usize];
            eprintln!("pass {step}: {who}{}", if attempt == 0 { "; once more" } else { "" });
            // What a card missed may have been a chunk's. Its sums are wrong then, and once `recover` has cleared `trouble` nobody would know:
            // chunks on their way count as nothing, and their tokens are read again from the last sound place.
            let read = self.reading();
            self.lanes = [const { None }; LANES];
            self.ending.clear();
            self.recover()?;
            if read && self.faults > 3 { return Err("the cards gave up waiting again and again while one chat read and another wrote".into()); }
        }
        Err("the cards did not finish a pass, twice".into())
    }
    /// Notes when the layers of a pass get where: REDCHONK_TIMES=1.
    fn watch(&mut self, step: u64, rows: usize, t0: Instant) {
        let post = self.main.post;
        let queued = t0.elapsed().as_secs_f64() * 1e6;
        let (mut mail, mut far, mut end) = ([0f64; MOE], [0f64; MOE], 0f64);
        let mut left = 1;
        while left > 0 && t0.elapsed().as_secs_f64() < 1.0 {
            left = 0;
            let now = t0.elapsed().as_secs_f64() * 1e6;
            for mi in 0..MOE {
                let want = seq_of(step, mi);
                if mail[mi] == 0.0 { if (0..rows).all(|t| post.mail(mi, t).seq.load(Acquire) == want) { mail[mi] = now; } else { left += 1; } }
                if far[mi] == 0.0 && mail[mi] > 0.0 {
                    let flag = |t: usize| unsafe { std::sync::atomic::AtomicU32::from_ptr((post.far_flag_at(mi) + t * 64) as *mut u32) }.load(Acquire) == want;
                    if (0..rows).all(|t| post.mail(mi, t).n_far == 0 || flag(t)) { far[mi] = now; } else { left += 1; }
                }
            }
            if end == 0.0 { if (0..rows).all(|t| post.out(t).seq.load(Acquire) == step as u32 + 1) { end = now; } else { left += 1; } }
        }
        let Some(t) = &mut self.timed else { return };
        t.push((rows, queued, mail, far, end));
        if t.len() == 200 {
            for rows in 1..=VT {
                let of: Vec<_> = t.iter().filter(|x| x.0 == rows).collect();
                if of.len() < 5 { continue; }
                let mean = |f: &dyn Fn(&(usize, f64, [f64; MOE], [f64; MOE], f64)) -> f64| of.iter().map(|x| f(x)).sum::<f64>() / of.len() as f64;
                eprintln!("{rows} tokens ({} passes): queued after {:.0} us, first mail {:.0}, last mail {:.0}, drawn {:.0}; helper's answer after {:.0} us on average", of.len(), mean(&|x| x.1), mean(&|x| x.2[0]), mean(&|x| x.2[MOE - 1]), mean(&|x| x.4), mean(&|x| (0..MOE).map(|m| x.3[m] - x.2[m]).sum::<f64>() / MOE as f64));
                eprintln!("  layer by layer, us from mail to mail (to the helper's answer): {}", (0..MOE - 1).map(|m| format!("{:.0}({:.0})", mean(&|x| x.2[m + 1] - x.2[m]), mean(&|x| x.3[m] - x.2[m]))).collect::<Vec<_>>().join(" "));
            }
            t.clear();
        }
    }
    /// After somebody gave up: until everything that is queued has run, then as if nothing had happened.
    fn recover(&mut self) -> Result<(), String> {
        self.faults += 1;
        self.main.s.sync();
        if let Some(h) = &self.helper { hip::with(hip::HELPER, || h.sync()); }
        if !self.crew.over(30.0) { return Err("a thread of the engine hangs".into()); }
        self.main.post.trouble().store(0, Release);
        Ok(())
    }
    /// Reads from the mails of the last pass which experts its tokens used; `at` is the first of the chat's.
    fn count(&mut self, p: &Part, at: usize) {
        let (mut st, mut cold, mut far, mut either) = (Stats::default(), 0, 0, 0); // all but the first: rows
        let (keep, long) = ((1.0 - 1.0 / MEMORY).powi(p.n as i32), (1.0 - 1.0 / LONG).powi(p.n as i32));
        for h in &mut self.cache.heat { *h *= keep; }
        for h in &mut self.cache.long { *h *= long; }
        for mi in 0..MOE { for t in at..at + p.n {
            let m = self.main.post.mail(mi, t);
            for e in unsafe { std::ptr::read_volatile(&m.ids) } { let e = mi * EXPERTS + e as usize % EXPERTS; self.cache.heat[e] += 1.0 / MEMORY; self.cache.long[e] += 1.0 / LONG; }
            st.lookups += KX as u64;
            st.cold += m.n_cold as u64;
            st.helper += m.n_far as u64;
            cold += (m.n_cold > 0) as usize;
            far += (m.n_far > 0) as usize;
            either += (m.n_cold + m.n_far > 0) as usize;
        } }
        // the mails, whose inputs are only written if somebody needs them, and the sums that come back
        let (head, row) = (std::mem::offset_of!(Mail, lat), L * 4);
        hip::crossed(hip::MAIN, (cold + far) * row, MOE * p.n * head + either * row);
        if self.helper.is_some() { hip::crossed(hip::HELPER, MOE * p.n * head + far * row, far * row); }
        self.unsaved += p.n;
        let j = &mut self.chats[p.slot].job.as_mut().unwrap().stats;
        for s in [j, &mut self.stats] { s.lookups += st.lookups; s.cold += st.cold; s.helper += st.helper; }
    }
    fn finish(&mut self, chat: usize, why: Why) {
        self.clock += 1;
        let c = &mut self.chats[chat];
        c.used = self.clock;
        c.rest = Some(Instant::now());
        let Some(j) = c.job.take() else { return };
        if let Why::Failed(x) = &why { eprintln!("chat {chat}: {x}"); }
        // the last token may be known but not seen: the next prompt brings it again
        j.to.done(End { why, written: j.got, write_ms: if j.got > 0 { j.first.elapsed().as_secs_f64() * 1e3 } else { 0.0 }, stats: j.stats, redrawn: j.redrawn });
    }
    /// Everything that is going on ends with an error; the chats start afresh.
    fn fail(&mut self, x: String) {
        self.lanes = [const { None }; LANES];
        self.ending.clear();
        if let Some((_, s)) = &self.sight { s.give_up(); }
        let fatal = self.recover().is_err() || self.faults > 3;
        for i in 0..self.chats.len() { if self.chats[i].job.is_some() { self.finish(i, Why::Failed(x.clone())); if !fatal { self.clear(i); } } }
        if fatal { self.dead = Some(x); }
    }

    // ------------------------------------------------------------ one step of everything
    fn steps(&mut self) -> Result<(), String> {
        self.swaps(true);
        for i in 0..self.chats.len() {
            if self.chats[i].job.as_ref().is_some_and(|j| j.cancel.load(Relaxed)) {
                // what is queued of its chunks runs to its end, and nobody looks at it
                for l in &mut self.lanes { if l.as_ref().is_some_and(|r| r.c.slot == i) { *l = None; } }
                self.ending.retain(|r| r.c.slot != i);
                if self.room.is_some() { self.main.s.sync(); }
                if let Some((_, s)) = self.sight.as_ref().filter(|s| s.0 == i) { s.give_up(); }
                // half a conversation was moved: it counts as nothing
                let moving = matches!(&self.chats[i].job.as_ref().unwrap().phase, Phase::Moving(m) if m.half());
                self.finish(i, Why::Cancelled);
                if moving { self.clear(i); }
            }
        }
        let phase = |e: &RedChonk, i: usize| e.chats[i].job.as_ref().map(|j| match j.phase { Phase::Moving(_) => 0, Phase::Reading => 1, Phase::Writing => 2 });
        for i in 0..self.chats.len() {
            if phase(self, i) != Some(0) { continue; }
            let j = self.chats[i].job.as_mut().unwrap();
            let Phase::Moving(mut mv) = std::mem::replace(&mut j.phase, Phase::Reading) else { unreachable!() };
            if !self.move_on(i, &mut mv) { self.chats[i].job.as_mut().unwrap().phase = Phase::Moving(mv); continue; }
            let c = &mut self.chats[i];
            let have = c.tokens.len();
            c.look.follow(&c.tokens);
            let j = c.job.as_mut().unwrap();
            j.cached = have;
            j.restored = match mv.from { From::Parked(_) => Some("RAM"), From::Disk(_) => Some("the SSD"), _ => None };
            j.want = j.want.max(have);
            let end = j.want + 1;
            self.fit(i, end);
        }
        // whoever has read everything begins to write
        self.chunks_over(false)?;
        for i in 0..self.chats.len() {
            let c = &mut self.chats[i];
            let Some(j) = c.job.as_mut().filter(|j| matches!(j.phase, Phase::Reading) && c.tokens.len() >= j.want) else { continue };
            j.feed = j.ids[j.want..].to_vec();
            j.phase = Phase::Writing;
            j.to.read(j.cached, j.begun.elapsed().as_secs_f64() * 1e3, j.restored);
            for t in &j.feed { c.look.push(*t); }
            if j.max == 0 { self.finish(i, Why::Length); }
        }
        let who = self.turns();
        // new chunks, in turns if several chats read
        let most = if who.is_empty() { self.most_lanes } else { 1 };
        while self.lanes.iter().flatten().count() < most {
            let lane = self.lanes.iter().position(|l| l.is_none()).unwrap();
            let n = self.chats.len();
            let Some(i) = (1..=n).map(|k| (self.turn + k) % n).find(|&i| phase(self, i) == Some(1) && self.ahead(i) < self.chats[i].job.as_ref().unwrap().want && (self.sight.is_none() || self.unseen(i).is_none())) else { break };
            // as many long ones as there is room for; a picture needs the same place
            if self.next_chunk(i).2 && self.long_ones() >= self.long.lanes || self.room.is_some() && self.unseen(i).is_some() { break; }
            self.turn = i;
            match self.unseen(i) { None => self.chunk(lane, i), Some(p) => self.look(i, p) }
        }
        if self.room.is_some() && self.long_ones() == 0 && self.ending.iter().all(|r| r.c.room.is_none()) { self.room = None; self.close(); }
        self.glance(who.is_empty() && !self.reading())?;
        // a block of the chunk that has waited longest
        if let Some(l) = (0..LANES).filter(|&l| self.lanes[l].is_some()).max_by_key(|&l| self.seq.wrapping_sub(self.lanes[l].as_ref().unwrap().seq)) {
            let r = self.lanes[l].take().unwrap();
            self.chunk_step(r)?;
        } else if who.is_empty() && !self.ending.is_empty() { self.chunks_over(true)?; }
        if !who.is_empty() { self.write(&who)?; }
        Ok(())
    }
    fn save(&mut self) {
        let Some(p) = self.opt.profile.clone() else { return };
        self.unsaved = 0;
        if !self.opt.learn { return; }
        if let Err(x) = write_usage(&p, &self.cache.long) { eprintln!("{}: {x}", p.display()); }
    }
}
/// The one or two of these (last pass and the one before, chat) that have waited longest, in the order of the chats. Two were in the last pass
/// together: without the one before, the first of them would be in every pass.
fn turns(mut who: Vec<((u64, u64), usize)>) -> Vec<usize> {
    who.sort();
    who.truncate(2);
    let mut who: Vec<usize> = who.into_iter().map(|x| x.1).collect();
    who.sort();
    who
}
fn note(f: &mut impl std::io::Write, words: impl Iterator<Item = u32>) { for w in words { let _ = f.write_all(&w.to_le_bytes()); } }
fn bin(p: f32) -> usize { ((p * 10.0) as usize).min(9) }

/// Work lists for the experts of a chunk: groups of up to PER tokens of one expert, in batches whose activations fit into memory.
struct Lists { groups: *mut Group, tasks: *mut u32, ng: usize, nt: usize, g0: usize, t0: usize, batches: Vec<(std::ops::Range<usize>, usize)> }
impl Lists {
    fn new(groups: usize, tasks: usize) -> Lists { Lists { groups: groups as _, tasks: tasks as _, ng: 0, nt: 0, g0: 0, t0: 0, batches: vec![] } }
    fn add(&mut self, mut tasks: &[u32], expert: Ptr) {
        while !tasks.is_empty() {
            let room = TASKS - (self.nt - self.t0);
            if room == 0 { self.close(); continue; }
            let n = tasks.len().min(PER).min(room);
            unsafe {
                *self.groups.add(self.ng) = Group { expert, off: (self.nt - self.t0) as u32, cnt: n as u32 };
                std::ptr::copy_nonoverlapping(tasks.as_ptr(), self.tasks.add(self.nt), n);
            }
            (self.ng, self.nt) = (self.ng + 1, self.nt + n);
            tasks = &tasks[n..];
        }
    }
    fn close(&mut self) {
        if self.nt > self.t0 { self.batches.push((self.g0..self.ng, self.t0)); }
        (self.g0, self.t0) = (self.ng, self.nt);
    }
}

impl crate::run::Engine for RedChonk {
    fn slots(&self) -> usize { self.chats.len() }
    fn busy(&self) -> usize { self.chats.iter().filter(|c| c.job.is_some()).count() }
    fn begin(&mut self, a: Ask) {
        let now = Instant::now();
        let none = |why: Why| End { why, written: 0, write_ms: 0.0, stats: Stats::default(), redrawn: 0 };
        if let Some(x) = &self.dead { return a.to.done(none(Why::Failed(x.clone()))); }
        if a.ids.is_empty() || a.ids.len() >= self.opt.ctx { return a.to.done(none(Why::Failed(format!("the prompt has {} tokens, and a chat holds up to {}", a.ids.len(), self.opt.ctx)))); }
        // the last tokens go through a pass, which knows no pictures
        let blind = a.ids.iter().rev().take(a.passing.clamp(1, VT)).any(|&t| stands_in(t)) || a.ids.iter().filter(|&&t| stands_in(t)).count() != a.pictures.iter().map(|p| p.1.tokens()).sum::<usize>();
        if blind || !a.pictures.is_empty() && self.eyes.is_none() { return a.to.done(none(Why::Failed("this prompt has pictures where the engine cannot read them".into()))); }
        let (chat, mv) = self.place(&a.ids);
        if let Some(d) = &mut self.drafter {
            if d.crowded() { d.forget_tokens(); for c in &self.chats { d.know(&c.tokens); } }
            d.know(&a.ids);
        }
        // Where this prompt leaves a conversation that is known, the next one may well leave too: a mark there will serve it.
        let mut splits: Vec<usize> = if a.base >= 1024 { vec![a.base] } else { vec![] };
        let fork = self.parked.iter().map(|p| common(&p.tokens, &a.ids)).chain(self.chats.iter().map(|c| common(&c.tokens, &a.ids))).max().unwrap()
            .max(self.disk.as_ref().and_then(|d| d.look(|all| all.iter().map(|c| common(&c.tokens, &a.ids)).max())).unwrap_or(0));
        if fork >= 1024 && fork + 1024 < a.ids.len() && splits.iter().all(|s| s.abs_diff(fork) > 512) { splits.push(fork); }
        let want = a.ids.len() - a.passing.clamp(1, VT).min(a.ids.len());
        let repeats = Repeats::new(a.sp.penalty, self.usual.clone(), a.ids.clone());
        let c = &mut self.chats[chat];
        c.look.sources(a.sources);
        c.job = Some(Job { phase: Phase::Moving(mv), max: a.max.min(self.opt.ctx - a.ids.len()), ids: a.ids, pictures: a.pictures, want, splits, sp: a.sp, rules: a.rules, cancel: a.cancel, to: a.to, repeats, feed: vec![], asked: None, got: 0, begun: now, first: now, stats: Stats::default(), redrawn: 0, cached: 0, restored: None });
    }
    fn idle(&mut self) -> bool {
        if self.dead.is_some() || self.saving.is_none() && !self.begin_saving(REST) || self.disk.as_ref().is_some_and(|d| d.queued() > WAITING / 4) { return false; }
        hip::on(hip::MAIN);
        self.save_on();
        true
    }
    fn step(&mut self) {
        hip::on(hip::MAIN);
        if let Err(x) = self.steps() { self.fail(x); }
        if self.busy() == 0 && self.unsaved > 20_000 { self.save(); }
    }
    fn before(&self) -> Vec<Vec<u32>> {
        let mut all: Vec<_> = self.disk.as_ref().map_or(vec![], |d| d.look(|all| all.iter().map(|c| (c.used, c.tokens.clone())).collect()));
        all.sort_by_key(|c| c.0);
        all.into_iter().map(|c| c.1).collect()
    }
    fn set_usual(&mut self, usual: std::ops::Range<u32>) { self.usual = usual; }
    fn max_ctx(&self) -> usize { self.opt.ctx }
    fn sees(&self) -> bool { self.eyes.is_some() }
    fn stats(&self) -> (Stats, Totals) { (self.stats, Totals { links: hip::links(), stored: self.disk.as_ref().map_or((0, 0), |d| d.holds()), ..self.totals }) }
    fn experts(&self) -> (usize, usize, usize) { (self.cache.on_main(), self.cache.table.iter().filter(|&&t| t < -1).count(), ALL) }
}
impl Drop for RedChonk {
    fn drop(&mut self) {
        if self.unsaved > 0 { self.save(); }
        if self.dead.is_none() && !std::thread::panicking() { hip::on(hip::MAIN); self.save_all(); }
        if let Some((_, s)) = &self.sight { s.give_up(); until(5.0, || s.over()); }
        if self.dead.is_none() { self.settle(); }
        self.main.s.sync();
        if let Some(h) = &self.helper { hip::with(hip::HELPER, || h.sync()); }
    }
}
const _: () = assert!(TAPS[4] < BLOCKS);

#[cfg(test)]
mod tests {
    use super::*;
    fn mark(pos: usize) -> Mark { Mark { pos, state: Arc::default(), base: false, tail: false } }
    #[test] fn states_near_the_end_of_a_prompt() {
        let ends = |all: usize, splits: &[usize]| (1..).map(|i| i * 2048).take_while(|e| *e < all).filter(|&e| near_end(e, all, 2048, splits)).collect::<Vec<_>>();
        assert_eq!(ends(42_768, &[]), [38_912, 40_960]);
        assert_eq!(ends(40_960 + 63, &[]), [36_864, 38_912]); // the last one may already be within the question
        assert_eq!(ends(42_768, &[42_500]), [0; 0]); // a better one comes
        assert_eq!(ends(42_768, &[20_000, 42_760]), [38_912, 40_960]);
        assert_eq!(ends(60, &[]), [0; 0]);
    }
    #[test] fn what_a_conversation_takes_along() {
        let tail = |pos| Mark { tail: true, ..mark(pos) };
        let of = |m: &[Mark]| worth(m).iter().map(|m| m.pos).collect::<Vec<_>>();
        assert_eq!(of(&[mark(10), mark(20)]), [10, 20]);
        assert_eq!(of(&[Mark { base: true, ..mark(5) }, mark(10), tail(15), mark(20), mark(30), tail(35), mark(40)]), [5, 15, 20, 30, 35, 40]);
    }
    #[test] fn a_damaged_conversation_goes_on_from_a_mark() {
        let whole = |marks: &[usize]| Move { out: None, from: From::Parked(Parked { tokens: vec![1; 10_000], kv: vec![Arc::default(); 3], state: Arc::default(), marks: marks.iter().map(|&m| mark(m)).collect(), used: 0 }), keep: 10_000, block: 2 };
        let mut m = whole(&[3000, 8000, 9000]);
        m.shorten(2 * KV_POS);
        let From::Parked(p) = &m.from else { panic!() };
        assert_eq!((m.keep, p.tokens.len(), p.kv.len(), p.marks.len()), (8000, 8000, 2, 2));
        m.shorten(7999); // the state after 8000 was damaged, too
        assert_eq!(m.keep, 3000);
        m.shorten(0);
        assert!(m.keep == 0 && matches!(m.from, From::Nowhere));
    }
    #[test] fn a_conversation_keeps_what_it_can() {
        let ids: Vec<u32> = (0..100).collect();
        assert_eq!(keeps(&ids[..60], [].into_iter(), &ids), 60); // it goes on
        assert_eq!(keeps(&ids, places(&[mark(40), mark(90)]), &ids), 90); // the last token must be left to write from
        let mut other = ids[..70].to_vec();
        other[50] = 7;
        assert_eq!(keeps(&other, places(&[mark(20), mark(50), mark(60)]), &ids), 50);
        assert_eq!(keeps(&other, places(&[mark(60)]), &ids), 0);
    }
    #[test] fn experts_make_room_for_context() {
        let mut c = Cache { table: vec![-1; 12], slots: vec![FREE; 8], heat: vec![0.0; 12], long: vec![0.0; 12] };
        for e in 0..8 { c.table[e] = e as i32; c.slots[e] = e as i32; c.heat[e] = 0.1 * (e + 1) as f32; }
        c.table[11] = -5; // on the helper card: it never comes
        c.heat[11] = 9.0;
        assert_eq!(c.resize(|s| !(2..7).contains(&s)), vec![0, 1, 7]);
        assert_eq!((c.table[0], c.table[7], c.table[2], c.on_main()), (-1, -1, 2, 5));
        assert_eq!(c.resize(|s| s < 1), vec![]);
        assert_eq!((c.slots[0], c.slots[1], c.slots[7]), (GONE, FREE, FREE));
        // expert 7 is the busiest one outside, then 1, then 0: two free slots, and nobody inside is idle enough for 0
        let mut m = c.moves(8);
        m.sort();
        assert_eq!(m.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 7]);
        assert!(m.iter().all(|x| x.1 == 1 || x.1 == 7));
        c.heat[0] = 0.9;
        assert!(c.moves(8).contains(&(0, 1)) || c.moves(8).contains(&(0, 7)));
        // a picture between them, and gone again
        assert_eq!(c.resize(|s| s < 1 || (3..5).contains(&s)), vec![3, 4]);
        assert!(c.slots[3] == GONE && c.slots[4] == GONE && c.table[5] == 5 && c.moves(8).iter().all(|x| x.1 != 3 && x.1 != 4));
        assert_eq!((c.resize(|s| s < 1), c.slots[3]), (vec![], FREE));
    }
    #[test] fn contexts_in_blocks() {
        let mut r = Rooms::new(3, 12);
        assert_eq!((r.fit(0, 2), r.fit(1, 1), r.fit(2, 3), r.fit(0, 4)), (0..2, 0..1, 0..3, 2..4));
        assert_eq!(r.of, [vec![0, 1, 6, 7], vec![2], vec![3, 4, 5]]);
        assert_eq!((r.fit(2, 1), r.fit(1, 4), r.fit(1, 4)), (1..1, 1..4, 4..4)); // what one gives back the next one gets
        assert_eq!(r.of, [vec![0, 1, 6, 7], vec![2, 4, 5, 8], vec![3]]);
        // the slots of experts under them, and no others
        let under = |i: usize| (0..200).filter(|&s| s * SLOT < (i + 1) * KV_BLOCK && (s + 1) * SLOT > i * KV_BLOCK).collect::<Vec<_>>();
        r.fit(0, 0); r.fit(2, 0);
        let want: std::collections::BTreeSet<usize> = [2, 4, 5, 8].into_iter().flat_map(under).collect();
        assert_eq!((0..200).filter(|&s| r.covers(s)).collect::<Vec<_>>(), want.into_iter().collect::<Vec<_>>());
        // whatever happens, no block has two owners, and all chats at their longest fit
        let mut x = 1usize;
        for _ in 0..2000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            r.fit((x >> 33) % 3, (x >> 40) % 5);
            let mut all: Vec<usize> = r.of.concat();
            assert_eq!(all.len(), r.taken.iter().filter(|t| **t).count());
            all.sort(); all.dedup();
            assert_eq!(all.len(), r.of.iter().map(|c| c.len()).sum::<usize>());
        }
        for i in 0..3 { r.fit(i, 4); }
        assert!(r.taken.iter().all(|t| *t));
    }
    #[test] fn three_chats_write_in_turns() {
        assert_eq!((turns(vec![]), turns(vec![((9, 8), 1)]), turns(vec![((9, 8), 0), ((3, 2), 1)])), (vec![], vec![1], vec![0, 1]));
        let (mut last, mut passes) = ([(0u64, 0u64); 3], [0; 3]);
        for step in 1..=30 { for i in turns((0..3).map(|i| (last[i], i)).collect()) { assert!(step - last[i].0 <= 2); last[i] = (step, last[i].0); passes[i] += 1; } }
        assert_eq!(passes, [20; 3]);
        assert_eq!(turns(vec![((30, 29), 0), ((29, 28), 1), ((12, 11), 2)]), [1, 2]); // one that comes new is next
    }
    #[test] fn the_other_chat_gets_another_conversation() {
        let twin = |marks: &[usize]| Move { out: None, from: From::Chat(Twin { chat: 1, tokens: vec![1; 14_000], marks: marks.iter().map(|&m| mark(m)).collect() }), keep: 14_000, block: 2 };
        let mut m = twin(&[5000, 14_000]);
        m.shorten(2 * KV_POS);
        let From::Chat(t) = &m.from else { panic!() };
        assert_eq!((m.keep, t.tokens.len(), t.marks.len()), (5000, 5000, 1));
        let mut m = twin(&[14_000]);
        m.shorten(2 * KV_POS);
        assert!(m.keep == 0 && matches!(m.from, From::Nowhere));
    }
    #[test] fn lists_of_experts() {
        let (mut g, mut t) = (vec![Group { expert: 0, off: 0, cnt: 0 }; 2000], vec![0u32; CHUNK * KX]);
        let mut l = Lists::new(g.as_mut_ptr() as usize, t.as_mut_ptr() as usize);
        let tasks: Vec<u32> = (0..TASKS as u32 + 100).collect();
        l.add(&tasks[..70], 1);
        l.add(&tasks[70..], 2);
        l.close();
        assert_eq!(l.batches.len(), 2);
        assert_eq!((g[0].cnt, g[1].cnt, g[1].off, g[2].expert), (64, 6, 64, 2));
        assert_eq!(l.batches[1].1, TASKS);
        assert_eq!(t[..tasks.len()], tasks[..]);
        assert_eq!(l.batches.iter().flat_map(|b| b.0.clone()).map(|i| g[i].cnt as usize).sum::<usize>(), tasks.len());
    }
    #[test] fn usage_survives() {
        let p = std::env::temp_dir().join(format!("redchonk-usage-{}", std::process::id()));
        let v: Vec<f32> = (0..ALL).map(|i| i as f32 * 0.5).collect();
        write_usage(&p, &v).unwrap();
        assert_eq!(read_usage(&p), Some(v));
        std::fs::write(&p, b"something else").unwrap();
        assert_eq!(read_usage(&p), None);
        std::fs::remove_file(p).unwrap();
    }
}
