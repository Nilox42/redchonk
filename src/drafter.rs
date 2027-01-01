// The DFlash 2 draft model of NemoChonk Nano 95B: guesses the next 7 tokens of up to two conversations at once (kernels/drafter.cpp).
// It is the one by Red Hat, trained for this model: NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2 on Hugging Face.
//
// `remember` shows it what the big model had in mind at every token; `guess` runs a block, the last real token and blanks, through its three
// layers and leaves 32 candidates a place in RAM; `line` picks the likeliest. Its guesses can never change the text, only the speed.
// All matrices lie in VRAM; two tables with a row per token, of which a guess needs 32 rows a place, stay in page-locked RAM.
use crate::guess::Hope;
use crate::gguf::{Aligned, Gguf, Value, Q4_0, Q8_0};
use crate::hip::{self, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::nemochonk::main_card::TAPS;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const GUESSES: usize = 7;
/// Tokens of a conversation in one pass: the last real one, which already guesses the next, and blanks. A pass of the big model has room for 7 guesses.
pub const BLOCK: usize = 8;
pub const PICKS: usize = 32; // candidates for each place
const H: usize = 3072;
const VOCAB: usize = 262144;
const HEADS: usize = 24;
const DKEYS: usize = 4;
const HD: usize = 128;
const ATT: usize = HEADS * HD;
const KEYS: usize = DKEYS * HD; // numbers in the keys, and in the values, of one token
const MIDDLE: usize = 8192;
const LAYERS: usize = 3;
const KERNEL: usize = 2; // taps of a convolution
const CONV: usize = 2 * KERNEL * H / 16;
const RANK: usize = 256;
const WINDOW: usize = 2048;
const RING: usize = WINDOW + 128; // positions kept: what a rewind of up to 120 tokens needs is still there
const ROWS: usize = 32; // most tokens in a launch
const SPLIT: usize = 16; // DSPLIT in kernels/drafter.cpp
const MIDDLE_SCALE: f32 = 16.0; // 1 / MID there
const SEGS: usize = VOCAB / 8192;
/// Scores are taken this much flatter before they become chances. 1: as the selector gives them. Which number makes the chances true
/// has not been measured for this model.
const FLAT: f32 = 1.0;
/// As long as `wait` waits.
const PATIENCE: Duration = Duration::from_secs(2);

// ---------------------------------------------------------------- kernel arguments (same layout as in kernels/drafter.cpp)
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, stride: i32, parts: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr, list: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ListArgs { list: Ptr, host: Ptr, from: i32, to: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Start { table: Ptr, blank: Ptr, h: Ptr, wx: Ptr, x: Ptr, block: i32, ids: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy)] struct Conv { x: Ptr, dyns: Ptr, base: Ptr, o: Ptr, block: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Turn { y: Ptr, dyns: Ptr, base: Ptr, h: Ptr, wx: Ptr, x: Ptr, parts: i32, block: i32, pack: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { y: Ptr, wq: Ptr, wk: Ptr, turns: Ptr, k: [Ptr; 2], v: [Ptr; 2], q: Ptr, part: Ptr, dots: Ptr, x: Ptr, pos: [i32; 2], from: [i32; 2], block: i32, stride: i32, heads: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Pick { logits: Ptr, seg: Ptr, cand: Ptr, unary: Ptr, gate: Ptr, prev: Ptr, next: Ptr, host_ids: Ptr, host_scores: Ptr, ids: [u32; 2], list: Ptr, listed: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Flag { flag: Ptr, v: u32 }

macro_rules! kernels { ($($n:ident)*) => { struct Kernels { $($n: Kernel,)* } impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } } } }
kernels! { f_mul f_mul2 f_wide f_wide2 f_ffn f_ffn2 f_head f_start f_conv f_turn f_prep f_attn f_join f_top f_pick f_score f_flag f_list }

/// The big model's output matrix, in VRAM of the same card: int8 [VOCAB][H], then f16 scales [VOCAB][H / 32].
#[derive(Clone, Copy)]
pub struct Head { pub w: Ptr, pub s: Ptr }
/// A Q4_0 matrix of `rows` rows (a multiple of 128) of `k` weights in tiles, see kernels/drafter.cpp.
#[derive(Clone, Copy)]
struct Mat { w: Ptr, s: Ptr, k: usize, rows: usize }
struct Layer { norm: Ptr, conv: Mat, base: Ptr, qkv: Mat, q_norm: Ptr, k_norm: Ptr, out: Mat, ffn_norm: Ptr, ffn_conv: Mat, ffn_base: Ptr, pair: Mat, down: Mat, turns: bool }
struct Weights { layers: Vec<Layer>, fc: Mat, seen_norm: Ptr, norm: Ptr, gate: Mat, prev: Ptr, next: Ptr }
struct Scratch { h: Ptr, x: Ptr, x2: Ptr, y: Ptr, dyns: Ptr, mid: Ptr, q: Ptr, att: Ptr, part: Ptr, dots: Ptr, logits: Ptr, seg: Ptr, cand: Ptr, unary: Ptr, turns: Ptr, blank: Ptr }
/// What it knows of a conversation. `seen`: positions whose keys count; `top`: the end of all its rings were ever written to: what lies
/// RING before that is gone.
#[derive(Clone, Copy, Default)]
struct Slot { seen: (usize, usize), top: usize }
impl Slot {
    /// The first position that is still there: later ones have taken the places of those a ring's length before them.
    fn first(&self) -> usize { self.seen.0.max(self.top.saturating_sub(RING)) }
    fn rewind(&mut self, to: usize) {
        let to = self.seen.1.min(to);
        *self = Slot { seen: (self.first().min(to), to), top: to }; // what was overwritten stays lost, but no longer by positions that do not count
    }
    fn remember(&mut self, pos: usize, n: usize) {
        if pos > self.seen.1 || pos < self.seen.0 { *self = Slot { seen: (pos, pos), top: pos }; } else { self.rewind(pos); }
        (self.seen.1, self.top) = (pos + n, pos + n);
    }
}

/// The tokens the draft model may guess. The output matrix has a row for each of 262,144 tokens, 0.8 GiB, and to read it all took half of
/// the time of a guess. Texts use few of them: of German, English and code 1 to 2.5% of the tokens are neither among the first 65,536 nor
/// in a group of 16 of which one was there before. So the list begins with the former and grows by what the conversations bring.
struct Shortlist { known: Vec<bool>, /// groups of 16 that are not in `host` yet
    new: Vec<u32>, host: *mut u32, len: usize, fresh: bool }
impl Shortlist {
    const GROUP: usize = 16;
    const ALL: usize = VOCAB / Self::GROUP;
    const FIRST: usize = 65_536 / Self::GROUP;
    const MOST: usize = Self::ALL / 2;
    fn new(host: *mut u32) -> Shortlist { let mut l = Shortlist { known: vec![], new: vec![], host, len: 0, fresh: true }; l.forget(); l }
    /// Back to the beginning, from the next guess on.
    fn forget(&mut self) {
        self.known = (0..Self::ALL).map(|g| g < Self::FIRST).collect();
        self.new = (0..Self::FIRST as u32).collect();
        self.fresh = true;
    }
    fn know(&mut self, tokens: &[u32]) {
        for &t in tokens {
            let g = t as usize / Self::GROUP;
            if g < Self::ALL && !self.known[g] { self.known[g] = true; self.new.push(g as u32); }
        }
    }
    /// Writes what is new to the page-locked list. Returns its place there.
    fn take(&mut self) -> std::ops::Range<usize> {
        if self.fresh { (self.fresh, self.len) = (false, 0); }
        let from = self.len;
        for g in self.new.drain(..) { if self.len < Self::ALL { unsafe { *self.host.add(self.len) = g }; self.len += 1; } }
        from..self.len
    }
    fn crowded(&self) -> bool { (if self.fresh { 0 } else { self.len }) + self.new.len() > Self::MOST }
}

pub struct Drafter {
    w: Weights,
    k: Kernels,
    _module: Module,
    sc: Scratch,
    embed: Ptr,
    head: Head,
    kv: Vec<Vec<(Ptr, Ptr)>>, // by slot, then layer
    slots: Vec<Slot>,
    ids: *mut u32,    // [2 * GUESSES][PICKS], written by the GPU
    scores: *mut f32, // [2 * GUESSES][PICKS of the place before][PICKS]
    flag: *mut u32,
    seq: u32,
    block: usize,
    short: Shortlist,
    list: Ptr,
    pub vram: usize,
}
unsafe impl Send for Drafter {}

/// VRAM of the current card, counted; small pieces share a block.
struct Room { at: Ptr, left: usize, total: usize }
impl Room {
    fn get(&mut self, n: usize) -> Result<Ptr, String> {
        const SHARED: usize = 2 << 20;
        let n = n.next_multiple_of(256);
        let new = |n: usize| hip::try_malloc(n).map_err(|e| format!("not enough VRAM for the draft model: {e}"));
        if n >= SHARED / 2 { self.total += n; return new(n); }
        if n > self.left { (self.at, self.left) = (new(SHARED)?, SHARED); self.total += SHARED; }
        let p = self.at;
        self.at += n as Ptr;
        self.left -= n;
        Ok(p)
    }
}

/// Tiles t0 .. t1 of a matrix made of `parts`, tensors one under the other, or, for `pair`, 32 rows of each of two in turn.
struct Job { parts: Vec<(String, usize)>, pair: bool, to: Mat, t0: usize, t1: usize }
struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, room: Room, s: Stream }
const STAGE: usize = 5 << 20;

/// Row `r` of a matrix: (which part, its row there).
fn source(parts: &[(String, usize)], pair: bool, mut r: usize) -> (usize, usize) {
    if pair { return (r / 32 % 2, r / 64 * 32 + r % 32); }
    for (i, p) in parts.iter().enumerate() { if r < p.1 { return (i, r); } r -= p.1; }
    unreachable!()
}
/// Where the block of 32 weights `c` of row `r` lies, both counted from the beginning of the same tile.
fn block_at(k: usize, r: usize, c: usize) -> usize { (r / 128) * (k / 32) * 128 + c * 128 + r % 128 }

impl Loader<'_> {
    fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        if v.len() != n { return Err(format!("{name}: expected {n} values, found {}", v.len())); }
        let p = self.room.get(n * 4)?;
        self.s.copy_h2d(p, v.as_ptr() as _, n * 4);
        self.s.sync();
        Ok(p)
    }
    fn mat(&mut self, parts: &[(String, usize)], pair: bool, k: usize) -> Result<Mat, String> {
        for (name, rows) in parts {
            let t = self.g.tensor(name)?;
            if t.ty != Q4_0 || t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected Q4_0 {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
        }
        let rows: usize = parts.iter().map(|p| p.1).sum();
        assert!(rows % 128 == 0);
        let w = self.room.get(rows * k / 32 * 18)?;
        let to = Mat { w, s: w + (rows * k / 2) as Ptr, k, rows };
        let step = ((8 << 20) / (128 * k)).max(1);
        for t0 in (0..rows / 128).step_by(step) { self.jobs.push(Job { parts: parts.to_vec(), pair, to, t0, t1: (t0 + step).min(rows / 128) }); }
        Ok(to)
    }
    /// Loads all matrices named so far, several pieces at a time.
    fn run(&mut self, threads: usize) -> Result<(), String> {
        let (g, s, card) = (self.g, self.s, hip::current());
        let mut jobs = std::mem::take(&mut self.jobs);
        jobs.sort_by_key(|j| (g.tensor(&j.parts[0].0).map_or(0, |t| t.off), j.t0));
        let (next, err) = (AtomicUsize::new(0), Mutex::new(None));
        std::thread::scope(|sc| for _ in 0..threads.clamp(1, 8) {
            sc.spawn(|| {
                hip::on(card);
                let stage = hip::host_alloc(STAGE, false);
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) { if let Err(e) = run(g, j, &mut buf, stage, &s) { *err.lock().unwrap() = Some(e); break; } }
                hip::host_free(stage);
            });
        });
        err.into_inner().unwrap().map_or(Ok(()), Err)
    }
}
/// Reads one job's rows, puts them in order at `stage` and sends them to the card.
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream) -> Result<(), String> {
    let (k, first, rows) = (j.to.k, j.t0 * 128, (j.t1 - j.t0) * 128);
    let n = k * rows; // weights
    assert!(n / 32 * 18 <= STAGE);
    for i in 0..j.parts.len() {
        // rows of this part, in rising order without gaps
        let mine: Vec<(usize, usize)> = (0..rows).map(|r| (r, source(&j.parts, j.pair, first + r))).filter(|x| x.1 .0 == i).map(|x| (x.0, x.1 .1)).collect();
        let Some(&(_, from)) = mine.first() else { continue };
        let d = g.read(g.tensor(&j.parts[i].0)?, from * k, mine.len() * k, buf)?;
        for (at, (&(r, src), d)) in mine.iter().zip(d.chunks_exact(k / 32 * 18)).enumerate() {
            debug_assert_eq!(src, from + at);
            for (c, x) in d.chunks_exact(18).enumerate() {
                let b = block_at(k, r, c);
                unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), stage.add(n / 2 + b * 2), 2); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(b * 16), 16); }
            }
        }
    }
    s.copy_h2d(j.to.w + (first * k / 2) as Ptr, stage, n / 2);
    s.copy_h2d(j.to.s + (first * k / 16) as Ptr, unsafe { stage.add(n / 2) }, n / 16);
    s.sync();
    Ok(())
}

/// Whether this file is the draft model that `Drafter` can load, going by the blocks of the big model it looks at.
pub fn fits(g: &Gguf) -> bool { matches!(g.meta.get("dflash.target_layers"), Some(Value::Ints(t)) if t.iter().map(|&x| x as usize).eq(TAPS)) }

impl Drafter {
    /// Loads it to the current card. `embed`: the model's page-locked Q8_0 rows, already filled, 96 x 34 bytes each, as the GPU addresses
    /// them. `slots`: conversations it can remember.
    pub fn load(g: &Gguf, head: Head, embed: Ptr, slots: usize, threads: usize) -> Result<Drafter, String> {
        for (k, want) in [("block_count", LAYERS), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("attention.head_count", HEADS), ("attention.head_count_kv", DKEYS), ("attention.key_length", HD), ("rope.dimension_count", HD), ("attention.sliding_window", WINDOW), ("block_size", BLOCK), ("conv_kernel_size", KERNEL), ("conv_group_size", 16), ("selector_rank", RANK), ("selector_top_k", PICKS)] {
            let found = g.int(&format!("dflash.{k}"));
            if found != Some(want as i64) { return Err(format!("this draft model has {k} = {found:?}; only the DFlash 2 one for NemoChonk Nano 95B with {want} is supported")); }
        }
        let ints = |k: &str| match g.meta.get(&format!("dflash.{k}")) { Some(Value::Ints(t)) => t.iter().map(|&x| x as usize).collect(), _ => vec![] };
        let float = |k: &str| match g.meta.get(&format!("dflash.{k}")) { Some(Value::Float(x)) => *x, _ => 0.0 };
        if ints("target_layers") != TAPS || float("selector_unary_soft_cap") != 30.0 { return Err("this draft model is built in another way than expected".into()); }
        let turning = ints("attention.rope_pattern");
        if turning.len() != LAYERS || float("rope.freq_base") != 10000.0 || (float("attention.layer_norm_rms_epsilon") - 1e-5).abs() > 1e-8 { return Err("this draft model turns its positions or norms its numbers in an unknown way".into()); }
        let mask = g.int("tokenizer.ggml.mask_token_id").filter(|&m| (0..VOCAB as i64).contains(&m)).ok_or("the draft model names no blank token")? as u32;

        let module = Module::load(hip::drafter())?;
        let k = Kernels::new(&module);
        let mut l = Loader { g, jobs: vec![], room: Room { at: 0, left: 0, total: 0 }, s: Stream::new() };
        let mut layers = vec![];
        for (i, &turns) in turning.iter().enumerate() {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            layers.push(Layer {
                norm: l.floats(&n("attn_norm"), H)?, conv: l.mat(&[(n("attn_conv_proj"), CONV)], false, H)?, base: l.floats(&format!("blk.{i}.attn_conv_base"), 2 * KERNEL * H)?,
                qkv: l.mat(&[(n("attn_q"), ATT), (n("attn_k"), KEYS), (n("attn_v"), KEYS)], false, H)?,
                q_norm: l.floats(&n("attn_q_norm"), HD)?, k_norm: l.floats(&n("attn_k_norm"), HD)?, out: l.mat(&[(n("attn_output"), H)], false, ATT)?,
                ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_conv: l.mat(&[(n("ffn_conv_proj"), CONV)], false, H)?, ffn_base: l.floats(&format!("blk.{i}.ffn_conv_base"), 2 * KERNEL * H)?,
                pair: l.mat(&[(n("ffn_gate"), MIDDLE), (n("ffn_up"), MIDDLE)], true, H)?, down: l.mat(&[(n("ffn_down"), H)], false, MIDDLE)?, turns: turns != 0,
            });
        }
        let fc = l.mat(&[("fc.weight".into(), H)], false, TAPS.len() * H)?;
        let (seen_norm, norm) = (l.floats("enc.output_norm.weight", H)?, l.floats("output_norm.weight", H)?);
        let gate = l.mat(&[("selector_hidden.weight".into(), RANK)], false, H)?;
        l.run(threads)?;

        // the selector's tables: all numbers, then all scales
        const TABLE: usize = VOCAB * RANK / 32 * 34;
        let (p, tables) = mem::gpu_host((2 * TABLE).next_multiple_of(4096))?;
        let mut buf = Aligned::new();
        const STEP: usize = 16384;
        for (i, name) in ["selector_predecessor.weight", "selector_successor.weight"].iter().enumerate() {
            let t = g.tensor(name)?;
            if t.ty != Q8_0 || t.dims[0] != RANK || t.count() != VOCAB * RANK { return Err(format!("{name}: expected Q8_0 {RANK} x {VOCAB}, found type {} {:?}", t.ty, t.dims)); }
            for from in (0..VOCAB).step_by(STEP) {
                for (b, x) in g.read(t, from * RANK, STEP * RANK, &mut buf)?.chunks_exact(34).enumerate() {
                    let b = from * RANK / 32 + b;
                    unsafe { let to = p.add(i * TABLE); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), to.add(b * 32), 32); std::ptr::copy_nonoverlapping(x.as_ptr(), to.add(VOCAB * RANK + b * 2), 2); }
                }
            }
        }

        let (s, mut room) = (l.s, l.room);
        let mut kv = vec![];
        for _ in 0..slots {
            let mut one = vec![];
            for _ in 0..LAYERS { one.push((room.get(RING * KEYS * 2)?, room.get(RING * KEYS * 2)?)); }
            for &(k, v) in &one { s.zero(k, RING * KEYS * 2); s.zero(v, RING * KEYS * 2); } // f_attn reads places nobody wrote to
            kv.push(one);
        }
        let places = 2 * GUESSES;
        let list = room.get(Shortlist::ALL * 4)?;
        let sc = Scratch {
            h: room.get(ROWS * H * 4)?, x: room.get(ROWS * H * 2)?, x2: room.get(ROWS * H * 2)?, y: room.get(ROWS * (ATT + 2 * KEYS).max(DOWN * H) * 4)?, dyns: room.get(ROWS * CONV * 4)?, mid: room.get(ROWS * MIDDLE * 2)?,
            q: room.get(ROWS * ATT * 2)?, att: room.get(ROWS * ATT * 2)?, part: room.get(2 * SPLIT * HEADS * 16 * HD * 4)?, dots: room.get(2 * SPLIT * HEADS * 16 * 8)?,
            logits: room.get(places * VOCAB * 4)?, seg: room.get(places * SEGS * PICKS * 8)?, cand: room.get(places * PICKS * 4)?, unary: room.get(places * PICKS * 4)?, turns: room.get(HD / 2 * 8)?, blank: room.get(H * 4)?,
        };
        let turns: Vec<f64> = (0..HD / 2).map(|i| 10000f64.powf(-2.0 * i as f64 / HD as f64) / std::f64::consts::TAU).collect();
        s.copy_h2d(sc.turns, turns.as_ptr() as _, HD / 2 * 8);
        s.launch(k.f_start, (1, 1), 96, &Start { table: embed, blank: 0, h: sc.blank, wx: 0, x: 0, block: 1, ids: [mask; 2] });
        s.sync();
        Ok(Drafter {
            w: Weights { layers, fc, seen_norm, norm, gate, prev: tables, next: tables + TABLE as Ptr }, k, _module: module, sc, embed, head, kv, slots: vec![Slot::default(); slots],
            ids: hip::try_host_alloc((places * PICKS * 4).next_multiple_of(4096), true)? as _, scores: hip::try_host_alloc((places * PICKS * PICKS * 4).next_multiple_of(4096), true)? as _, flag: hip::try_host_alloc(4096, true)? as _,
            seq: 0, block: BLOCK, short: Shortlist::new(hip::try_host_alloc(Shortlist::ALL * 4, true)? as _), list, vram: room.total,
        })
    }

    /// y = W x for `n` tokens, up to ROWS; returns in how many parts y is.
    fn mul(&self, s: &Stream, m: &Mat, x: Ptr, y: Ptr, n: usize, scale: f32) -> i32 {
        let (one, wide) = (n <= 16, m.k > H);
        let (shares, parts) = if wide { (16, if m.k == MIDDLE { DOWN } else { 3 }) } else { (4, 1) };
        assert!(m.k / 32 % (shares * parts) == 0 && n <= ROWS, "columns would be left out");
        let k = match (wide, one) { (false, true) => self.k.f_mul, (false, false) => self.k.f_mul2, (true, true) => self.k.f_wide, (true, false) => self.k.f_wide2 };
        s.launch(k, ((m.rows / 32) as u32, parts as u32), 32 * shares as u32, &Mul { w: m.w, s: m.s, x, y, t: n as i32, k: m.k as i32, stride: m.rows as i32, parts: parts as i32, scale });
        parts as i32
    }
    /// For the conversations `of`: (slot, first position of its rows, first position that counts), `block` rows each.
    fn look(&self, layer: usize, of: &[(usize, usize, usize)], block: usize, heads: usize) -> Look {
        let (l, sc, two) = (&self.w.layers[layer], &self.sc, [of[0], of[of.len() - 1]]);
        Look { y: sc.y, wq: l.q_norm, wk: l.k_norm, turns: if l.turns { sc.turns } else { 0 }, k: two.map(|c| self.kv[c.0][layer].0), v: two.map(|c| self.kv[c.0][layer].1), q: sc.q, part: sc.part, dots: sc.dots, x: sc.att,
            pos: two.map(|c| c.1 as i32), from: two.map(|c| c.2 as i32), block: block as i32, stride: (heads * HD + 2 * KEYS) as i32, heads: heads as i32 }
    }

    /// Queues: keys and values of `n` tokens at positions `pos` .. of conversation `slot`, from `taps`: f16 [n][5][3072] in VRAM. It must
    /// always be the same stream, and `taps` must stay as they are until it is through. What was remembered at those positions and after
    /// them no longer counts; after a jump, nothing older does.
    pub fn remember(&mut self, s: &Stream, slot: usize, taps: Ptr, pos: usize, n: usize) {
        if n == 0 { return; }
        self.slots[slot].remember(pos, n);
        let sc = &self.sc;
        for at in (n.saturating_sub(RING)..n).step_by(ROWS) { // of more than fit only the last
            let t = (n - at).min(ROWS);
            let parts = self.mul(s, &self.w.fc, taps + (at * TAPS.len() * H * 2) as Ptr, sc.y, t, 1.0);
            s.launch(self.k.f_turn, (t as u32, 1), 96, &Turn { y: sc.y, dyns: 0, base: 0, h: 0, wx: self.w.seen_norm, x: sc.x, parts, block: ROWS as i32, pack: 0 });
            for (i, l) in self.w.layers.iter().enumerate() {
                // the last rows of the matrix alone: they begin with a tile
                let m = Mat { w: l.qkv.w + (ATT * H / 2) as Ptr, s: l.qkv.s + (ATT * H / 16) as Ptr, rows: 2 * KEYS, ..l.qkv };
                self.mul(s, &m, sc.x, sc.y, t, 1.0);
                s.launch(self.k.f_prep, (DKEYS as u32, t as u32), 128, &self.look(i, &[(slot, pos + at, 0)], ROWS, 0));
            }
        }
    }
    /// Nothing of this conversation is remembered any more.
    pub fn forget(&mut self, slot: usize) { self.slots[slot] = Slot::default(); }
    /// Positions from `to` on no longer count.
    pub fn rewind(&mut self, slot: usize, to: usize) { self.slots[slot].rewind(to); }

    /// These tokens may be guessed from now on.
    pub fn know(&mut self, tokens: &[u32]) { self.short.know(tokens); }
    /// Whether so many tokens are known that it is time to `forget_tokens` and begin again with those of the conversations there are.
    pub fn crowded(&self) -> bool { self.short.crowded() }
    pub fn forget_tokens(&mut self) { self.short.forget(); }
    /// Queues guesses for up to 2 conversations: (slot, last token, its position). That is the position after the last one remembered;
    /// if there is a gap between them, it guesses from the token alone.
    pub fn guess(&mut self, s: &Stream, asks: &[(usize, u32, usize)]) {
        assert!((1..=2).contains(&asks.len()) && (asks.len() < 2 || asks[0].0 != asks[1].0), "one or two different conversations");
        self.seq = self.seq.wrapping_add(1).max(1);
        let block = self.block;
        let of: Vec<(usize, usize, usize)> = asks.iter().map(|&(slot, _, pos)| {
            let c = &mut self.slots[slot];
            c.top = c.top.max(pos + block); // the block's own keys go there too
            (slot, pos, if c.seen.1 < pos { pos } else { c.first().min(pos) })
        }).collect();
        let (sc, k, w, rows, places) = (&self.sc, &self.k, &self.w, block * asks.len(), asks.len() * GUESSES);
        let (n, ids) = (rows as u32, [asks[0].1, asks[asks.len() - 1].1]);
        s.launch(k.f_start, (n, 1), 96, &Start { table: self.embed, blank: sc.blank, h: sc.h, wx: w.layers[0].norm, x: sc.x, block: block as i32, ids });
        for (i, l) in w.layers.iter().enumerate() {
            let mixed = |proj: &Mat, base: Ptr| {
                self.mul(s, proj, sc.x, sc.dyns, rows, 1.0);
                s.launch(k.f_conv, (n, 1), 96, &Conv { x: sc.x, dyns: sc.dyns, base, o: sc.x2, block: block as i32 });
            };
            let turn = |base: Ptr, wx: Ptr, parts: i32, pack: bool| s.launch(k.f_turn, (n, 1), 96, &Turn { y: sc.y, dyns: sc.dyns, base, h: sc.h, wx, x: sc.x, parts, block: block as i32, pack: pack as i32 });
            mixed(&l.conv, l.base);
            self.mul(s, &l.qkv, sc.x2, sc.y, rows, 1.0);
            let a = self.look(i, &of, block, HEADS);
            s.launch(k.f_prep, ((HEADS + DKEYS) as u32, n), 128, &a);
            s.launch(k.f_attn, ((DKEYS * SPLIT) as u32, asks.len() as u32), (32 * HEADS / DKEYS) as u32, &a);
            s.launch(k.f_join, (HEADS as u32, n), 128, &a);
            let parts = self.mul(s, &l.out, sc.att, sc.y, rows, 1.0);
            turn(l.base, l.ffn_norm, parts, false);
            mixed(&l.ffn_conv, l.ffn_base);
            s.launch(if rows <= 16 { k.f_ffn } else { k.f_ffn2 }, ((l.pair.rows / 64) as u32, 1), 512, &Mul { w: l.pair.w, s: l.pair.s, x: sc.x2, y: sc.mid, t: rows as i32, k: H as i32, stride: MIDDLE as i32, parts: 1, scale: 1.0 });
            let parts = self.mul(s, &l.down, sc.mid, sc.y, rows, MIDDLE_SCALE);
            let last = i + 1 == LAYERS;
            turn(l.ffn_base, if last { w.norm } else { w.layers[i + 1].norm }, parts, last);
        }
        // from here on only the places that are guessed, 7 of each conversation: never more than one operand
        // (the list in RAM may be written: every guess before this one has been waited for, or a whole pass after it)
        let new = self.short.take();
        let listed = self.short.len;
        if !new.is_empty() { s.launch(k.f_list, (new.len().div_ceil(32) as u32, 1), 32, &ListArgs { list: self.list, host: self.short.host as Ptr, from: new.start as i32, to: new.end as i32 }); }
        s.launch(k.f_head, (listed as u32, 1), 32, &HeadArgs { w: self.head.w, s: self.head.s, x: sc.x, y: sc.logits, list: self.list, t: places as i32 });
        self.mul(s, &w.gate, sc.x, sc.y, places, 1.0);
        let a = Pick { logits: sc.logits, seg: sc.seg, cand: sc.cand, unary: sc.unary, gate: sc.y, prev: w.prev, next: w.next, host_ids: self.ids as Ptr, host_scores: self.scores as Ptr, ids, list: self.list, listed: listed as i32 };
        s.launch(k.f_top, (listed.div_ceil(8192 / Shortlist::GROUP) as u32, places as u32), 256, &a);
        s.launch(k.f_pick, (places as u32, 1), 256, &a);
        s.launch(k.f_score, (places as u32, 1), 256, &a);
        s.launch(k.f_flag, (1, 1), 1, &Flag { flag: self.flag as Ptr, v: self.seq });
    }
    /// Whether the last guesses are there.
    pub fn ready(&self) -> bool { unsafe { AtomicU32::from_ptr(self.flag) }.load(Acquire) == self.seq }
    /// Until they are.
    pub fn wait(&self) -> Result<(), String> {
        let t = Instant::now();
        while !self.ready() {
            if t.elapsed() > PATIENCE { return Err("the card did not finish the draft model's guesses in time".into()); }
            std::hint::spin_loop();
        }
        Ok(())
    }
    /// The candidates of ask `i` for each place, likeliest first, and [place][candidate of the place before][candidate] scores.
    pub fn picks(&self, i: usize) -> (&[u32], &[f32]) {
        let (n, m) = (GUESSES * PICKS, GUESSES * PICKS * PICKS);
        unsafe { (std::slice::from_raw_parts(self.ids.add(i * n), n), std::slice::from_raw_parts(self.scores.add(i * m), m)) }
    }
    /// Guesses for ask `i` drawn by the rules `sp`, or the likeliest where `likeliest` says so, place by place, each after the one before it; the first is to be the successor of position `pos`.
    /// Each with the chance of the likeliest candidate at its place, which says nothing about the one that was drawn.
    pub fn hopes(&self, i: usize, most: usize, sp: &crate::run::Sampling, pos: usize, likeliest: impl Fn(usize, f32) -> bool) -> Vec<(Hope, f32)> {
        let (ids, scores) = self.picks(i);
        let mut before = 0;
        (0..most.min(GUESSES)).map_while(|p| {
            let (h, which, sure) = Hope::draw(&ids[p * PICKS..][..PICKS], &scores[(p * PICKS + before) * PICKS..][..PICKS], sp, sp.seed, pos + p, |sure| likeliest(p, sure))?;
            before = which;
            Some((h, sure))
        }).collect()
    }
    /// The likeliest line of guesses for ask `i` of the last `guess`, after `wait`: up to `most` tokens, each with the chance the selector
    /// gives it after the one before it. It takes the best candidate place by place, like the engine this draft model comes from.
    pub fn line(&self, i: usize, most: usize) -> Vec<(u32, f32)> {
        let (ids, scores) = self.picks(i);
        let mut before = 0;
        (0..most.min(GUESSES)).map(|p| {
            let row = &scores[(p * PICKS + before) * PICKS..][..PICKS];
            before = (0..PICKS).fold(0, |b, j| if row[j] > row[b] { j } else { b });
            (ids[p * PICKS + before], 1.0 / row.iter().map(|x| ((x - row[before]) * FLAT).exp()).sum::<f32>())
        }).collect()
    }
}
const DOWN: usize = 4; // groups that share the columns of the matrices with long rows; their 96 groups of rows alone would leave the GPU half idle

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn every_row_has_one_place() {
        let pair = vec![("gate".to_string(), MIDDLE), ("up".to_string(), MIDDLE)];
        let mut seen = vec![[false; 2]; MIDDLE];
        for r in 0..2 * MIDDLE { let (i, q) = source(&pair, true, r); assert!(!seen[q][i]); seen[q][i] = true; }
        let stack = vec![("q".to_string(), ATT), ("k".to_string(), KEYS), ("v".to_string(), KEYS)];
        assert_eq!(source(&stack, false, ATT + KEYS + 3), (2, 3));
        let mut b: Vec<usize> = (0..256).flat_map(|r| (0..H / 32).map(move |c| block_at(H, r, c))).collect();
        b.sort();
        assert!(b.iter().enumerate().all(|(i, &x)| i == x));
    }
    #[test] fn the_list_of_tokens_grows() {
        let mut host = vec![0u32; Shortlist::ALL];
        let mut l = Shortlist::new(host.as_mut_ptr());
        assert_eq!(l.take(), 0..Shortlist::FIRST);
        l.know(&[5, 70_000, 70_001, 200_000, 70_000]);
        assert_eq!(l.take(), Shortlist::FIRST..Shortlist::FIRST + 2);
        assert_eq!((host[17], host[Shortlist::FIRST], host[Shortlist::FIRST + 1]), (17, 70_000 / 16, 200_000 / 16));
        assert!(l.take().is_empty() && !l.crowded());
        l.know(&(0..VOCAB as u32).collect::<Vec<_>>());
        assert!(l.crowded());
        assert_eq!(l.take().end, Shortlist::ALL);
        l.forget();
        l.know(&[100_000]);
        assert_eq!((l.take(), host[Shortlist::FIRST]), (0..Shortlist::FIRST + 1, 100_000 / 16));
    }
    #[test] fn what_is_still_remembered() {
        let mut s = Slot::default();
        s.remember(0, 100);
        assert_eq!((s.first(), s.seen), (0, (0, 100)));
        s.remember(100, 2 * RING);
        assert_eq!(s.first(), 100 + RING);
        s.rewind(2 * RING);
        assert_eq!((s.first(), s.seen.1), (100 + RING, 2 * RING)); // the places of older ones were taken
        s.remember(2 * RING, 50);
        assert_eq!((s.first(), s.seen.1), (100 + RING, 2 * RING + 50));
        s.rewind(10); // nothing that old is left
        assert_eq!(s.seen, (10, 10));
        s.remember(3000, 5); // a jump
        assert_eq!((s.first(), s.seen), (3000, (3000, 3005)));
        // a new conversation after a long one starts afresh
        s = Slot::default();
        s.remember(0, 20);
        assert_eq!((s.first(), s.seen), (0, (0, 20)));
    }
}
