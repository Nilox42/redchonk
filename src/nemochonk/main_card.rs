// The main card: the buffers of its kernels, and the order in which a pass (writing) and a chunk (reading a prompt) launch them.
//
// A pass takes up to 8 tokens of up to two chats through all 40 blocks at once, so that both share every read of the weights. Only the
// recurrence and the attention look at a chat's own memory. Where experts are on the helper card or in RAM, `d_route` mails their inputs
// and `d_merge` waits, on the card, for the sums that come back; nothing else in a pass waits for anybody.
use crate::guess::Hope;
use super::experts::{I, L};
use super::model::*;
use super::words::{Draw, Words, FOUND, PEAK, SENT};
use crate::hip::{self, Kernel, Module, Ptr, Stream, MAIN};
use crate::mem::Vram;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

pub const KX: usize = 10; // experts of a token in one layer
/// Earlier tokens per group while writing, in the search and in the attention: a wave reads them one after another, so fewer mean less waiting. With
/// one token in a pass the search is better off with more, because every group fetches the queries. `lab` can change both.
pub static SEARCH_KEYS: [AtomicUsize; 2] = [AtomicUsize::new(32), AtomicUsize::new(64)];
pub static DOT_KEYS: AtomicUsize = AtomicUsize::new(8);
pub const VT: usize = 8; // most tokens in one pass
pub const RING: usize = 9; // recurrent states of a chat: one before and one after every token of a pass; the kernels know this number too
pub const KV_POS: usize = 4096;
pub const KV_LAYER: usize = KV_POS * 1280;
/// A chat's context grows by blocks of 4096 positions.
pub const KV_BLOCK: usize = 8 * KV_LAYER;
pub const TOPN: usize = 2048; // positions the attention looks at
pub const CHUNK: usize = 2048; // most tokens of a prompt that go through a mixer at once
pub const TASKS: usize = 10240; // routed (token, expert) pairs whose activations are in memory at once
pub const PER: usize = 64; // tokens of one expert per group of threads
const ABATCH: usize = 128; // prompt tokens per batch of attention
const MAIL: usize = 4096; // bytes per mail
const ADIM: usize = 4740;
const CONV_T: usize = 8; // tokens per group of p_conv
const CONV: usize = 16896 * 3 * 4;
const SSM: usize = 24 * 64 * 128 * 4;
pub const STATE: usize = 32 * (CONV + SSM);
pub const PENALIZED: usize = 1 << 16; // most tokens the penalties can cover
/// The blocks whose inputs the draft model looks at, as they are read from the streams, before their norm.
pub const TAPS: [usize; 5] = [33, 34, 35, 37, 38];
/// Bytes per token of what it gets.
pub const TAP: usize = 5 * H * 2;

#[repr(C)] #[derive(Clone, Copy)] struct Gemv { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Wide { st: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, wr: [f32; 3], rt: [f32; 3], r1: [f32; 3], r2: [f32; 3], eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, st: Ptr, done: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Router { gate: Ptr, dw: Ptr, ds: Ptr, x: Ptr, logits: Ptr, lat: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, bias: Ptr, lat: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct FfnA { pub arena: Ptr, pub route: Ptr, pub ex: Ptr, pub ey: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Merge { route: Ptr, part: Ptr, cold: Ptr, cpu: Ptr, far: Ptr, helper: Ptr, norm: Ptr, out: Ptr, trouble: Ptr, seq: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: Ptr, c: u64, s: u64, ring: i32, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gdp2 { g: GdpA, h: GdpA }
#[repr(C)] #[derive(Clone, Copy)] struct GdpBeside { g: GdpA, h: GdpA, f: FfnA, heads: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct OutFfn2 { f: FfnA, o: Gemv }
#[repr(C)] #[derive(Clone, Copy)] struct Between { done: Ptr, moe: i32, next: i32, w1: Wide, m: Merge, s1: Gemv, s2: Gemv, up: Gemv, w2: Wide, r: Router, c: RouteA, p: Gemv }
#[repr(C)] #[derive(Clone, Copy)] struct Scan { x: Ptr, kv: Ptr, iw: Ptr, score: Ptr, meta: Ptr, keys: Ptr, places: Ptr, out: Ptr, layer: i32, pos: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnA { x: Ptr, kv: Ptr, q: Ptr, iw: Ptr, nw: Ptr, nb: Ptr, y: Ptr, score: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Attn2 { a: AttnA, b: AttnA, n0: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PrepBeside { a: Attn2, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, out: Ptr, stride: i32, n0: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Best { v: Ptr, tops: Ptr, out: Ptr, stride: i32, n0: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Best2 { a: Best, b: Best, n0: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gemm { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gate { gate: Ptr, x: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] pub struct ExpertA { pub groups: Ptr, pub tasks: Ptr, pub lat: Ptr, pub inter: Ptr, pub part: Ptr }
#[repr(C)] #[derive(Clone, Copy)] pub struct Group { pub expert: Ptr, pub off: u32, pub cnt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMerge { wts: Ptr, on: Ptr, part: Ptr, cpu: Ptr, helper: Ptr, norm: Ptr, out: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGdp { x: Ptr, c: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, conv_in: Ptr, conv_out: Ptr, ssm_in: Ptr, ssm_out: Ptr, o: Ptr, t: i32, eps: f32, prep: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Tile { w: Ptr, s: Ptr, tw: Ptr, ts: Ptr, k: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Put { x: Ptr, st: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Tap { st: Ptr, out: Ptr, r: [f32; 3], which: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Table { table: Ptr, n: u32, pad: u32, idx: [u32; 32], val: [i32; 32] }
/// How a chat draws its tokens. mode: 0 the sorted nucleus, 1 the best one, 2 the whole vocabulary.
#[repr(C)] #[derive(Clone, Copy, PartialEq)] pub struct Manner { pub mode: i32, pub top_k: i32, pub inv_temp: f32, pub top_p: f32, pub min_p: f32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Flag { pub flag: Ptr, pub v: u32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Wait { pub flag: Ptr, pub trouble: Ptr, pub seq: u32, pub who: u32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Copy4k { pub dst: Ptr, pub src: Ptr }

/// One MoE layer of one token, as the main card reports it.
#[repr(C)] pub struct Mail { pub seq: AtomicU32, pub n_cold: u32, pub n_far: u32, pub batch: u32, pub ids: [u32; KX], pub wts: [f32; KX], pub slots: [i32; KX], pub lat: [f32; L] }
#[repr(C)] pub struct Out { pub seq: AtomicU32, pub token: u32, pub overflow: u32, pub max_logit: f32, /// the chances that the likeliest and a drawn guess count after this token; negative: not known
    pub likeliest: f32, pub drawn: f32 }

macro_rules! kernels { ($s:ident: $($n:ident)*) => { #[derive(Clone, Copy)] pub struct $s { $(pub $n: Kernel,)* } impl $s { pub fn new(m: &Module) -> $s { $s { $($n: m.get(stringify!($n)),)* } } } } }
/// Kernels that exist once per number of tokens in the pass; index with that number - 1.
macro_rules! per_tokens { ($s:ident: $($n:ident)*) => { #[derive(Clone, Copy)] pub struct $s { $(pub $n: [Kernel; VT],)* } impl $s { pub fn new(m: &Module) -> $s { let get = |n: &str| std::array::from_fn(|i| m.get(&format!("{n}_t{}", i + 1))); $s { $($n: get(stringify!($n)),)* } } } } }
pub(super) use {kernels, per_tokens};
kernels! { Kernels:
    d_wide p_wide d_embed d_table d_gdp d_attn_prep d_idx_norm d_dot d_soft d_val d_attn_sum d_best d_tap
    p_gemm p_gemm_act p_gate p_route p_expert1 p_expert2 p_merge p_conv p_gdp_blocks p_gdp_scan p_gdp_norm p_attn_prep p_idx_norm p_idx_tiles p_scan_some p_scan_from p_scan_all p_scan_pick p_scan_again p_scan_row p_dot_tiles t_row a_soft a_val p_attn_sum v_put d_tile
    d_copy d_flag d_wait
}
per_tokens! { Batched: d_gemv_768 d_gemv_1536 d_gemv_3072 d_gemv_3072_act d_gemv_4096 d_gemv_12288 d_idx_score d_gdp_beside d_prep_beside d_out1536_ffn2 d_out4096_ffn2 d_between }

/// Page-locked RAM that the processor and both cards read and write while kernels run. Everything is addressed the same way by all three.
#[derive(Clone, Copy)]
pub struct Post {
    base: usize,
    // writing
    mails: usize, cpu: usize, cold: usize, far: usize, far_flags: usize, outs: usize, trouble: usize, ids: usize, adjust: usize, hopes: usize, states: usize, peaks: usize, founds: usize,
    /// reading, per lane
    pub desks: [Desk; LANES],
    flags: usize,
}
/// Prompts are read in two lanes: while the helper calculates for the chunk in one, the main card goes on with the chunk in the other.
pub const LANES: usize = 2;
/// What the three share about the chunk in one lane.
#[derive(Clone, Copy, Default)]
pub struct Desk { pub ids: usize, pub route: usize, pub wts: usize, pub lat: usize, pub on: usize, pub cpu: usize, pub far: usize,
    /// lists of the main card and of the helper: groups, then tasks
    pub groups: [usize; 2], pub tasks: [usize; 2] }
/// Flags of prompts, each in a cache line of its own; those with a number once per lane.
#[derive(Clone, Copy)]
pub enum Sign { StageIn, StageOut, /// a whole chunk is through
    Over, Routed(usize), Cold(usize), Far(usize), /// the inputs of a chunk's experts are on the helper card
    There(usize), /// the helper has calculated them
    Summed(usize) }
impl Sign {
    const ALL: usize = 3 + 5 * LANES;
    fn place(self) -> usize { match self { Sign::StageIn => 0, Sign::StageOut => 1, Sign::Over => 2, Sign::Routed(l) => 3 + l, Sign::Cold(l) => 3 + LANES + l, Sign::Far(l) => 3 + 2 * LANES + l, Sign::There(l) => 3 + 3 * LANES + l, Sign::Summed(l) => 3 + 4 * LANES + l } }
}
/// Bytes of the list of groups for `t` tokens: no expert has more groups than tokens.
const fn list(t: usize) -> usize { ((t * KX + EXPERTS) * 16).next_multiple_of(4096) }
pub const LIST: usize = list(CHUNK);
impl Post {
    /// `most`: tokens of the longest chunk.
    pub fn new(most: usize) -> Post {
        let mut n = 0usize;
        let mut get = |bytes: usize| { let at = n; n += bytes.next_multiple_of(4096); at };
        let mut p = Post {
            base: 0, mails: get(MOE * VT * MAIL), cpu: get(MOE * VT * L * 4), cold: get(MOE * 64), far: get(MOE * VT * L * 4), far_flags: get(MOE * VT * 64), outs: get(VT * 64), trouble: get(64), ids: get(VT * 4), adjust: get(VT * PENALIZED * 8), hopes: get(VT * std::mem::size_of::<Hope>()), states: get(VT * SENT), peaks: get(2 * VT * PEAK), founds: get(VT * FOUND),
            desks: std::array::from_fn(|_| Desk { ids: get(most * 4), route: get(most * KX * 4), wts: get(most * KX * 4), lat: get(most * L * 2), on: get(most * KX), cpu: get(most * L * 4), far: get(CHUNK * L * 4),
                groups: [get(list(most)), get(LIST)], tasks: [get(most * KX * 4), get(CHUNK * KX * 4)] }),
            flags: get(Sign::ALL * 64),
        };
        p.base = hip::host_alloc(n, true) as usize;
        for d in &mut p.desks {
            for x in [&mut d.ids, &mut d.route, &mut d.wts, &mut d.lat, &mut d.on, &mut d.cpu, &mut d.far] { *x += p.base; }
            for x in d.groups.iter_mut().chain(&mut d.tasks) { *x += p.base; }
        }
        for t in 0..VT { *p.hope(t) = Hope::NONE; }
        p
    }
    pub fn mail_at(&self, mi: usize, t: usize) -> usize { self.base + self.mails + (mi * VT + t) * MAIL }
    pub fn mail(&self, mi: usize, t: usize) -> &'static Mail { unsafe { &*(self.mail_at(mi, t) as *const Mail) } }
    pub fn cpu_at(&self, mi: usize, t: usize) -> usize { self.base + self.cpu + (mi * VT + t) * L * 4 }
    pub fn far_at(&self, mi: usize) -> usize { self.base + self.far + mi * VT * L * 4 }
    pub fn far_flag_at(&self, mi: usize) -> usize { self.base + self.far_flags + mi * VT * 64 }
    fn cold_at(&self, mi: usize) -> usize { self.base + self.cold + mi * 64 }
    pub fn cold(&self, mi: usize) -> &'static AtomicU32 { unsafe { &*(self.cold_at(mi) as *const AtomicU32) } }
    pub fn out(&self, t: usize) -> &'static Out { unsafe { &*((self.base + self.outs + t * 64) as *const Out) } }
    pub fn trouble_at(&self) -> Ptr { (self.base + self.trouble) as Ptr }
    /// Who gave up waiting: 1 the main card for the processor, 2 the main card for the helper, 3 the helper for the main card; 0: nobody.
    pub fn trouble(&self) -> &'static AtomicU32 { unsafe { &*(self.trouble_at() as *const AtomicU32) } }
    pub fn ids(&self) -> &'static mut [u32] { unsafe { std::slice::from_raw_parts_mut((self.base + self.ids) as *mut u32, VT) } }
    pub fn adjust(&self, t: usize) -> &'static mut [[u32; 2]] { unsafe { std::slice::from_raw_parts_mut((self.base + self.adjust + t * PENALIZED * 8) as *mut [u32; 2], PENALIZED) } }
    /// What the draft model hoped for as the successor of token `t` of a pass.
    pub fn hope(&self, t: usize) -> &'static mut Hope { unsafe { &mut *((self.base + self.hopes) as *mut Hope).add(t) } }
    /// What the cards tell each other when they share the words (`Draw::far`): the last hidden states; the highest scores of card 0 or 1; the helper's finds.
    pub fn state_at(&self) -> Ptr { (self.base + self.states) as Ptr }
    pub fn peak_at(&self, card: usize) -> Ptr { (self.base + self.peaks + card * VT * PEAK) as Ptr }
    pub fn found_at(&self) -> Ptr { (self.base + self.founds) as Ptr }
    pub fn sign_at(&self, s: Sign) -> Ptr { (self.base + self.flags + s.place() * 64) as Ptr }
    pub fn sign(&self, s: Sign) -> &'static AtomicU32 { unsafe { &*(self.sign_at(s) as *const AtomicU32) } }
}

/// VRAM for a pass.
struct Small { st: Ptr, xa: Ptr, xr: Ptr, xs: Ptr, um: Ptr, us: Ptr, uu: Ptr, logits: Ptr, lat: Ptr, mid: Ptr, hid: Ptr, eh: Ptr, part: Ptr, proj: Ptr, o: Ptr, iq: Ptr, aq: Ptr, aiw: Ptr, route: Ptr, score: Ptr, list: Ptr, dots: Ptr, apart: Ptr, tops: Ptr, taps: Ptr, done: Ptr }
/// VRAM for a chunk of a prompt: what is only needed until the other lane has its turn.
struct Big { xa: Ptr, xr: Ptr, um: Ptr, uu: Ptr, logits: Ptr, inter: Ptr, proj: Ptr, conv: Ptr, o: Ptr, iq: Ptr, aq: Ptr, aiw: Ptr, list: Ptr, groups: Ptr, tasks: Ptr }
/// VRAM of each lane: the residual streams, the common expert's output, the experts' inputs and outputs, the draft model's view.
#[derive(Clone, Copy)]
struct Lane { st: Ptr, us: Ptr, lat: Ptr, part: Ptr, taps: Ptr }
/// Rows of a tile, see `q8_at` in kernels/gemv.h.
const ROWS: usize = 32;
/// Rows of a matrix with `k` columns that a group of threads multiplies with `t` tokens: `gemvt_rows` in kernels/gemv.h.
pub(super) fn rows(t: usize, k: usize) -> usize { if t > 4 { ROWS } else { match k { 768 => 16, 1536 => 8, _ => 4 } } }
/// Counters of the launches between two mixers: for each its own, and all of a pass.
const DONE_EACH: usize = 16;
const DONE: usize = 768;
const SCORES: usize = CHUNK * KX * L * 4; // bytes of `part`, which also holds the positions' scores: a lane's are gone before its next experts are calculated
const DOTS: usize = ABATCH * 16 * TOPN * 4;
const MANY: usize = 409600; // positions, KEPT candidates per token: the kernels know both numbers, too
const KEPT: usize = 6144;
const AGAIN: usize = 32; // tokens at a time that get all their scores after all
const _: () = assert!(AGAIN * MANY * 4 <= SCORES && ABATCH * (64 + KEPT * 8 + MANY / 16 * 4) <= DOTS + ABATCH * 32 * 4096 * 4);

/// The tokens of one chat in a pass: `n` of them from position `pos` on; its newest state is `ring`.
#[derive(Clone, Copy, Debug)]
pub struct Part { pub slot: usize, pub pos: usize, pub n: usize, pub ring: usize }
/// A chunk on its way through the blocks: `t` tokens from position `pos` on; `b` is the next block. A long one, of more than CHUNK tokens, has its `room`.
pub struct Chunk { pub lane: usize, pub slot: usize, pub pos: usize, pub t: usize, pub ring: usize, pub taps: bool, pub room: Option<Room>, b: usize, gdp: usize }
impl Chunk { pub fn new(lane: usize, slot: usize, pos: usize, t: usize, ring: usize, taps: bool, room: Option<Room>) -> Chunk { assert!(room.map_or(t <= CHUNK, |r| t <= r.t && !taps)); Chunk { lane, slot, pos, t, ring, taps, room, b: 0, gdp: 0 } } }
/// VRAM for long chunks, which the experts lend while a long prompt is read: for each lane what `Lane` has; for both what goes from one block to the
/// next, the lists, two recurrent states between the parts of a chunk, and a staging area.
#[derive(Clone, Copy, Debug)]
pub struct Room { at: Ptr, t: usize, lanes: usize, /// parts of the staging area
    pub parts: usize }
impl Room {
    const EACH: usize = 3 * H * 4 + H * 2 + L * 2 + KX * L * 4; // bytes of a lane per token
    fn shared(t: usize) -> usize { t * 2 * H * 2 + 2 * STATE + list(t) + t * KX * 4 + 4096 }
    /// `t`: tokens per lane, a multiple of CHUNK.
    pub fn bytes(t: usize, lanes: usize, staged: usize) -> usize { lanes * t * Self::EACH + Self::shared(t).next_multiple_of(4096) + staged * super::experts::SLOT }
    pub fn new(at: Ptr, t: usize, lanes: usize, parts: usize) -> Room { Room { at, t, lanes, parts } }
    fn lane(&self, l: usize) -> Lane { let (t, st) = (self.t, self.at + (l % self.lanes * self.t * Self::EACH) as Ptr); let us = at(st, t, 3 * H * 4); let lat = at(us, t, H * 2); Lane { st, us, lat, part: at(lat, t, L * 2), taps: 0 } }
    fn both(&self) -> Ptr { at(self.at, self.lanes * self.t, Self::EACH) }
    /// What a mixer gets, and the router.
    fn reads(&self) -> (Ptr, Ptr) { (self.both(), at(self.both(), self.t, H * 2)) }
    fn state(&self, i: usize) -> Ptr { at(at(self.both(), self.t, 2 * H * 2), i % 2, STATE) }
    fn lists(&self) -> (Ptr, Ptr) { let g = self.state(0) + 2 * STATE as Ptr; (g, g + list(self.t) as Ptr) }
    /// Place `i` of the staging area.
    pub fn staged(&self, i: usize) -> Ptr { at(self.both() + Self::shared(self.t).next_multiple_of(4096) as Ptr, i, super::experts::SLOT) }
}
/// A part of a chunk, as much as goes through a mixer at once: `t` tokens from position `pos` on, where theirs are of everything that the chunk has, and the
/// recurrent states before and after them.
#[derive(Clone, Copy)]
struct Span { t: usize, pos: usize, l: Lane, desk: Desk, xa: Ptr, xr: Ptr, from: Ptr, to: Ptr }

pub struct Main {
    pub m: Model, pub s: Stream, pub post: Post, pub k: Kernels, kt: Batched,
    pub words: Words, d: Small, c: Big, lanes: [Lane; LANES],
    pub arena: Ptr, pub arena_len: usize, table: Ptr,
    /// What tells the kernels where each chat's context is, see `kv_block` in nemochonk.cpp; the table of the blocks' addresses, `per` for each chat
    kv: Vec<Ptr>, blocks: Ptr, per: usize, state: Vec<Ptr>,
    pub stage: Ptr,
    /// for experiments: page-locked RAM; 0 without REDCHONK_RECORD
    heap: usize,
}
unsafe impl Send for Main {}
unsafe impl Sync for Main {}

pub(super) fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
pub(super) fn p(x: usize) -> Ptr { x as Ptr }
fn at(x: Ptr, n: usize, each: usize) -> Ptr { x + (n * each) as Ptr }

impl Main {
    /// After the model's other weights are loaded: everything but the arena for experts and context. `stage`: experts the staging area holds.
    pub fn new(m: Model, post: Post, slots: usize, ctx: usize, stage: usize) -> Result<Main, String> {
        hip::on(MAIN);
        let module = Module::load(hip::nemochonk())?;
        let (k, kt) = (Kernels::new(&module), Batched::new(&module));
        let (s, mut v) = (Stream::new(), Vram::default());
        let mut f = |n: usize| v.get(n);
        let (c, w) = (CHUNK, H * 4);
        let d = Small {
            st: f(VT * 3 * w), xa: f(VT * w), xr: f(VT * w), xs: f(VT * w), um: f(VT * w), us: f(VT * w), uu: f(VT * w), logits: f(VT * EXPERTS * 4), lat: f(VT * L * 4), mid: f(VT * L * 4), hid: f(VT * 12288 * 4), eh: f(VT * KX * I * 4), part: f(VT * KX * L * 4),
            proj: f(VT * GDIM * 4), o: f(VT * 4096 * 4), iq: f(VT * 512 * 4), aq: f(VT * 4096 * 4), aiw: f(VT * 16), route: f(VT * 128), score: f(VT * (ctx + VT) * 4), list: f(VT * TOPN * 4), dots: f(VT * 16 * TOPN * 4), apart: f(VT * 64 * 4096 * 4),
            tops: f(VT * ((ctx + VT) / 16 + 2) * 4), taps: f(VT * TAP), done: f(DONE * 4),
        };
        // One memory for both: `conv` belongs to the mixers, `aq` to the attention, and no block has both.
        let conv = f(c * 16896 * 2);
        const { assert!(16896 * 2 >= 4096 * 4) };
        let c = Big {
            xa: f(c * H * 2), xr: f(c * H * 2), um: f(c * H * 2), uu: f(c * H * 2), logits: f(c * EXPERTS * 4), inter: f((TASKS * I * 2).max(DOTS + ABATCH * 32 * 4096 * 4).max(c * 12288 * 2)),
            proj: f(c * GDIM * 2), conv, o: f(c * 4096 * 2), iq: f(c * 512 * 2), aq: conv, aiw: f(c * 16), list: f(ABATCH * TOPN * 4), groups: f(LIST), tasks: f(c * KX * 4 + 4096),
        };
        let lanes = std::array::from_fn(|_| Lane { st: f(CHUNK * 3 * w), us: f(CHUNK * H * 2), lat: f(CHUNK * L * 2), part: f(SCORES), taps: f(CHUNK * TAP) });
        let words = Words::new(&module, &mut v, m.head, 0, d.xa);
        std::mem::forget(module);
        let mut f = |n: usize| v.get(n);
        let state: Vec<Ptr> = (0..slots).map(|_| f(RING * STATE)).collect();
        for &x in &state { s.zero(x, RING * STATE); }
        // The matrices came row by row: into tiles, a few rows at a time and through the space for the logits.
        for m in m.mats() {
            let (bytes, n) = (m.k * ROWS, m.n.next_multiple_of(ROWS) / ROWS);
            let step = VT * VOCAB * 4 / (bytes / 32 * 34); // through the space for the words' scores
            for i in (0..n).step_by(step) {
                let (now, w, sc, from) = (step.min(n - i), at(m.w, i, bytes), at(m.s, i, bytes / 16), at(words.scores, step, bytes));
                s.copy_d2d(words.scores, w, now * bytes);
                s.copy_d2d(from, sc, now * bytes / 16);
                s.launch(k.d_tile, ((now * m.k / 128) as u32, 1), 32, &Tile { w: words.scores, s: from, tw: w, ts: sc, k: m.k as i32 });
            }
        }
        let (table, stage, per) = (f(MOE * EXPERTS * 4), f(stage * super::experts::SLOT), ctx.div_ceil(KV_POS));
        let blocks = f(slots * per * 8);
        let heap = if std::env::var_os("REDCHONK_RECORD").is_some() { hip::try_host_alloc(256 * TAP, false)? as usize } else { 0 };
        s.sync();
        Ok(Main { m, s, post, k, kt, words, d, c, lanes, arena: 0, arena_len: 0, table, kv: vec![], blocks, per, state, stage, heap })
    }
    /// For experiments: microseconds per launch of single kernels in a row, `t` tokens. Whatever they write is thrown away.
    pub fn time_kernels(&self, t: usize) {
        let (d, s, m) = (&self.d, &self.s, &self.m);
        const N: usize = 60;
        let time = |what: &str, bytes: usize, f: &dyn Fn()| {
            s.sync();
            f();
            s.sync();
            let us = (0..3).map(|_| { let t0 = std::time::Instant::now(); for _ in 0..N { f(); } s.sync(); t0.elapsed().as_secs_f64() * 1e6 / N as f64 }).fold(f64::MAX, f64::min);
            eprintln!("  {what:28} {us:8.2} us{}", if bytes > 0 { format!("  {:6.1} MB  {:5.0} GB/s", bytes as f64 / 1e6, bytes as f64 / us / 1e3) } else { String::new() });
        };
        time("nothing (d_stamp)", 0, &|| s.launch(self.k.d_table, (1, 1), 32, &Table { table: self.table, n: 0, pad: 0, idx: [0; 32], val: [0; 32] }));
        let g = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some(g) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(q) } else { None }).unwrap();
        let of = |m: &Mat| m.n * m.k / 32 * 34;
        for (what, m) in [("up 768 > 3072", &q.up), ("out 1536 > 3072", &g.out), ("s1 3072 > 4096", &q.s1), ("s2 4096 > 3072", &q.s2), ("proj 3072 > 18528", &g.proj), ("head 3072 > 262144", &m.head)] {
            time(what, of(m), &|| self.gemv(m, d.xa, if m.n > 20000 { self.words.scores } else { d.proj }, t));
        }
        let (r1, r2) = self.next_reads(1, d.xa, d.xr);
        time("wide", 0, &|| self.wide(self.k.d_wide, d.st, t, Some((d.um, 0, &m.blocks[0].awrite)), r1, r2));
        time("tap", 0, &|| self.tap(TAPS[0], d.st, d.taps, t));
    }
    /// For experiments: kernels from another code object with the same names and arguments.
    pub fn other_kernels(&mut self, code: &[u8]) -> Result<(), String> {
        let module = hip::with(MAIN, || Module::load(code))?;
        (self.k, self.kt) = (Kernels::new(&module), Batched::new(&module));
        self.words.other_kernels(&module);
        std::mem::forget(module);
        Ok(())
    }
    /// All the VRAM that is left but `reserve` bytes, for experts and context.
    pub fn open_arena(&mut self, reserve: usize) -> Result<(), String> {
        hip::on(MAIN);
        self.arena_len = hip::mem_info().0.saturating_sub(reserve) & !((2 << 20) - 1);
        self.arena = hip::try_malloc(self.arena_len).map_err(|e| format!("{e}: {:.1} GiB for experts and context", self.arena_len as f64 / (1u64 << 30) as f64))?;
        self.lay_out(false);
        Ok(())
    }
    /// Where contexts are from now on. Not `scattered`: the first chat's from the arena's top down, the second one's from its bottom up, and
    /// experts between them. `scattered`: each block of each chat where `place_blocks` says. Nobody may be using a context.
    pub fn lay_out(&mut self, scattered: bool) {
        self.kv = if scattered { (0..self.state.len()).map(|i| at(self.blocks, i * self.per, 8) | 2).collect() } else { vec![self.arena + self.arena_len as Ptr, self.arena | 1] };
    }
    /// Block `b` of a chat's context, if they are not scattered.
    pub fn kv_block(&self, slot: usize, b: usize) -> Ptr { if slot == 0 { self.kv[0] - ((b + 1) * KV_BLOCK) as Ptr } else { self.arena + (b * KV_BLOCK) as Ptr } }
    /// The blocks from `from` on of a chat's context are at these addresses, from the next launch on.
    pub fn place_blocks(&self, slot: usize, from: usize, to: &[Ptr]) {
        assert!(from + to.len() <= self.per);
        let halves: Vec<(usize, i32)> = to.iter().enumerate().flat_map(|(i, &p)| { let at = (slot * self.per + from + i) * 2; [(at, p as u32 as i32), (at + 1, (p >> 32) as i32)] }).collect();
        self.write_table(self.blocks, &halves);
    }
    pub fn state(&self, slot: usize, ring: usize) -> Ptr { self.state[slot] + (ring % RING * STATE) as Ptr }
    /// The draft model's view of the last pass and of the last chunk.
    pub fn small_taps(&self) -> Ptr { self.d.taps }
    pub fn big_taps(&self, lane: usize) -> Ptr { self.lanes[lane].taps }

    // ------------------------------------------------------------ which experts are where
    pub fn push_table(&self, all: &[i32]) { self.s.copy_h2d(self.table, all.as_ptr() as _, all.len() * 4); self.s.sync(); }
    /// From the next launch on. (expert, its slot number)
    pub fn change_table(&self, new: &[(usize, i32)]) { self.write_table(self.table, new); }
    fn write_table(&self, table: Ptr, new: &[(usize, i32)]) {
        for part in new.chunks(32) {
            let mut t = Table { table, n: part.len() as u32, pad: 0, idx: [0; 32], val: [0; 32] };
            for (i, &(e, v)) in part.iter().enumerate() { (t.idx[i], t.val[i]) = (e as u32, v); }
            self.s.launch(self.k.d_table, (1, 1), 32, &t);
        }
    }

    // ------------------------------------------------------------ writing
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let kt = &self.kt;
        let (k, th) = match m.k { 768 => (kt.d_gemv_768, 96), 1536 => (kt.d_gemv_1536, 96), 3072 => (kt.d_gemv_3072, 96), 4096 => (kt.d_gemv_4096, 128), 12288 => (kt.d_gemv_12288, 384), _ => unreachable!() };
        self.s.launch(k[t - 1], (groups(m.n, rows(t, m.k)), 1), th, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 });
    }
    fn mul(&self, m: &Mat, x: Ptr, y: Ptr) -> Gemv { Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 } }
    /// The same with the experts' activation.
    fn gemv_act(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) { self.s.launch(self.kt.d_gemv_3072_act[t - 1], (groups(m.n, rows(t, m.k)), 1), 96, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 }); }
    /// Updates the residual streams (if `up`), then makes up to two normalized reads of them.
    fn wide(&self, k: Kernel, st: Ptr, t: usize, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) {
        self.s.launch(k, (t as u32, 1), 256, &self.wide_args(st, up, o1, o2));
    }
    fn wide_args(&self, st: Ptr, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) -> Wide {
        let w = up.map_or(WriteOp::default(), |u| *u.2);
        let (a, b) = (o1.map_or(ReadOp::default(), |x| *x.1), o2.map_or(ReadOp::default(), |x| *x.1));
        Wide {
            st, u1: up.map_or(0, |u| u.0), u2: up.map_or(0, |u| u.1), n1: a.norm, o1: o1.map_or(0, |x| x.0), n2: b.norm, o2: o2.map_or(0, |x| x.0),
            wr: w.wr, rt: w.rt, r1: a.r, r2: b.r, eps: self.m.eps,
        }
    }
    /// What block `b` starts with: its mixer's input to `xa` and, for one with experts, the router's to `xr`. Past the end: the head's input.
    fn next_reads(&self, b: usize, xa: Ptr, xr: Ptr) -> (Option<(Ptr, &ReadOp)>, Option<(Ptr, &ReadOp)>) {
        let Some(x) = self.m.blocks.get(b) else { return (Some((xa, &self.m.head_read)), None) };
        (Some((xa, &x.aread)), if let Ffn::Moe(q) = &x.ffn { Some((xr, &q.read)) } else { None })
    }
    /// One pass over the tokens of up to two chats, whose ids are in `post.ids()`, the first part's first. Their final hidden states are in
    /// d.xa afterwards, the draft model's view in d.taps. `step` numbers the passes.
    pub fn pass(&self, parts: &[Part], step: u64, taps: bool) {
        let (m, k, kt, s, d) = (&self.m, &self.k, &self.kt, &self.s, &self.d);
        let n: usize = parts.iter().map(|x| x.n).sum();
        assert!(n >= 1 && n <= VT && parts.len() <= 2);
        let (first, eps, i, tn) = (parts[0].n, m.eps, n - 1, n as u32);
        let both = |f: &dyn Fn(&Part, usize) -> AttnA| { let a = f(&parts[0], 0); Attn2 { a, b: parts.get(1).map_or(a, |x| f(x, first)), n0: first as i32 } };
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: m.embed_dev, ids: p(self.post.ids().as_ptr() as usize), st: d.st, done: d.done });
        self.between(0, None, n, step);
        let mut gi = 0;
        // the routed experts' first layers run in the mixer's launches, see `beside` in nemochonk.cpp
        let beside = FfnA { arena: self.arena, route: d.route, ex: d.lat, ey: d.eh };
        for (b, blk) in m.blocks.iter().enumerate() {
            if matches!(b, 1 | 4 | 12 | 26) { s.hand_over(); } // the card gets the first blocks while the others are still being queued
            if taps { self.tap(b, d.st, d.taps, n); }
            let moe = matches!(blk.ffn, Ffn::Moe(_));
            let ffn2 = FfnA { arena: self.arena, route: d.route, ex: d.eh, ey: d.part };
            match &blk.mixer {
                Mixer::Gdp(g) => {
                    let of = |x: &Part, row: usize| GdpA { x: at(d.proj, row, GDIM * 4), conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: at(d.o, row, 1536 * 4), st: self.state[x.slot], c: (gi * CONV) as u64, s: (32 * CONV + gi * SSM) as u64, ring: x.ring as i32, t: x.n as i32, eps };
                    let g1 = of(&parts[0], 0);
                    let (h, heads) = (parts.get(1).map_or(g1, |x| of(x, first)), 24 * parts.len() as u32);
                    if moe { s.launch(kt.d_gdp_beside[i], (heads + tn * 80, 1), 256, &GdpBeside { g: g1, h, f: beside, heads: heads as i32 }); } else { s.launch(k.d_gdp, (heads, 1), 256, &Gdp2 { g: g1, h }); }
                    if moe { s.launch(kt.d_out1536_ffn2[i], (tn * 60 + groups(H, rows(n, 1536)), 1), 128, &OutFfn2 { f: ffn2, o: self.mul(&g.out, d.o, d.um) }); } else { self.gemv(&g.out, d.o, d.um, n); }
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    let of = |x: &Part, row: usize| AttnA {
                        x: at(d.proj, row, ADIM * 4), kv: self.kv[x.slot], q: at(d.aq, row, 4096 * 4), iw: at(d.aiw, row, 16), nw: a.kw, nb: a.kb, y: at(d.o, row, 4096 * 4), score: at(d.score, row * (parts[0].pos + first), 4), list: if x.pos + x.n > TOPN { at(d.list, row, TOPN * 4) } else { 0 },
                        dots: at(d.dots, row, 16 * TOPN * 4), part: at(d.apart, row, 64 * 4096 * 4), layer: a.layer as i32, pos: x.pos as i32, t: x.n as i32, chunk: 32, stride: (x.pos + x.n) as i32, eps: 1e-6,
                    };
                    let t = both(&of);
                    if moe { s.launch(kt.d_prep_beside[i], (tn + tn * 80, 1), 256, &PrepBeside { a: t, f: beside }); } else { s.launch(k.d_attn_prep, (tn, 1), 256, &t); }
                    let last = parts.iter().map(|x| x.pos + x.n).max().unwrap();
                    if last > TOPN {
                        s.launch(k.d_idx_norm, (tn, 1), 256, &AttnA { x: d.xa, nw: a.qw, nb: a.qb_b, y: d.us, ..t.a });
                        self.gemv(&a.qb, d.us, d.iq, n);
                        // the largest of every 16 scores: the second chat's behind the first one's
                        let lines = |x: &Part| (x.pos + x.n).div_ceil(16);
                        let tops = [d.tops, at(d.tops, first * lines(&parts[0]), 4)];
                        for (x, row, y, tops) in [(Some(&parts[0]), 0, t.a, tops[0]), (parts.get(1), first, t.b, tops[1])] {
                            let Some(x) = x.filter(|x| x.pos + x.n > TOPN) else { continue };
                            let keys = SEARCH_KEYS[(x.n > 1) as usize].load(Relaxed);
                            s.launch(kt.d_idx_score[x.n - 1], (groups(x.pos + x.n, keys), 1), 32, &AttnA { x: at(d.iq, row, 512 * 4), chunk: keys as i32, dots: tops, ..y });
                        }
                        let best = |x: &Part, row: usize, y: &AttnA, tops: Ptr| Best { v: y.score, tops, out: at(d.list, row, TOPN * 4), stride: y.stride, n0: x.pos as i32 + 1 };
                        let a = best(&parts[0], 0, &t.a, tops[0]);
                        s.launch(k.d_best, (tn, 1), 256, &Best2 { a, b: parts.get(1).map_or(a, |x| best(x, first, &t.b, tops[1])), n0: first as i32 });
                    }
                    let g = groups(last.min(TOPN), 32);
                    let few = DOT_KEYS.load(Relaxed);
                    s.launch(k.d_dot, (groups(last.min(TOPN), few), tn), 32, &Attn2 { a: AttnA { chunk: few as i32, ..t.a }, ..t });
                    s.launch(k.d_soft, (16, tn), 256, &t);
                    s.launch(k.d_val, (g, tn), 32, &t);
                    s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    if moe { s.launch(kt.d_out4096_ffn2[i], (tn * 60 + groups(H, rows(n, 4096)), 1), 128, &OutFfn2 { f: ffn2, o: self.mul(&a.out, d.o, d.um) }); } else { self.gemv(&a.out, d.o, d.um, n); }
                }
            }
            let out = match &blk.ffn {
                Ffn::None => (d.um, &blk.awrite),
                Ffn::Dense(up, down) => {
                    self.wide(k.d_wide, d.st, n, Some((d.um, 0, &blk.awrite)), Some((d.xr, &blk.fread)), None);
                    self.gemv_act(up, d.xr, d.hid, n);
                    self.gemv(down, d.hid, d.us, n);
                    (d.us, &blk.fwrite)
                }
                Ffn::Moe(_) => (d.us, &blk.fwrite),
            };
            self.between(b + 1, Some(out), n, step);
        }
    }
    /// Everything between the mixer of block `b - 1` and that of block `b`, in one launch, see "a block's end and the next one's beginning" in
    /// nemochonk.cpp: the experts' sum and the common expert if the one has any; `out`, its last output, to the residual streams; the choice of
    /// experts if the other has any, and its mixer's projection. Past the last block: the head's input.
    fn between(&self, b: usize, out: Option<(Ptr, &WriteOp)>, n: usize, step: u64) {
        let (m, d, tn, eps, none) = (&self.m, &self.d, n as u32, self.m.eps, Gemv { w: 0, s: 0, x: 0, y: 0, rows: 0 });
        let trouble = self.post.trouble_at();
        let mut a = Between { done: at(d.done, b, DONE_EACH * 4), moe: 0, next: 0, w1: Wide { st: d.st, u1: 0, u2: 0, n1: 0, o1: 0, n2: 0, o2: 0, wr: [0.0; 3], rt: [0.0; 3], r1: [0.0; 3], r2: [0.0; 3], eps },
            m: Merge { route: 0, part: 0, cold: 0, cpu: 0, far: 0, helper: 0, norm: 0, out: 0, trouble, seq: 0, eps }, s1: none, s2: none, up: none, w2: self.wide_args(d.st, out.map(|(x, w)| (x, 0, w)), None, None),
            r: Router { gate: 0, dw: 0, ds: 0, x: 0, logits: 0, lat: 0 }, c: RouteA { logits: 0, bias: 0, lat: 0, table: 0, route: 0, mail: 0, seq: 0, batch: 0 }, p: none };
        let mut g = tn;
        if let Some(blk) = b.checked_sub(1).map(|b| &m.blocks[b]) {
            if let Ffn::Moe(q) = &blk.ffn {
                a.moe = 1;
                // not into `xr`, which the same launch writes for the router: see `gemvt_many`
                a.w1 = self.wide_args(d.st, Some((d.um, 0, &blk.awrite)), Some((d.xs, &blk.fread)), None);
                a.m = Merge {
                    route: d.route, part: d.part, cold: p(self.post.cold_at(q.mi)), cpu: p(self.post.cpu_at(q.mi, 0)), far: p(self.post.far_flag_at(q.mi)), helper: p(self.post.far_at(q.mi)),
                    norm: q.norm, out: d.mid, trouble, seq: seq_of(step, q.mi), eps,
                };
                (a.s1, a.s2, a.up) = (self.mul(&q.s1, d.xs, d.hid), self.mul(&q.s2, d.hid, d.us), self.mul(&q.up, d.mid, d.uu));
                a.w2.u2 = d.uu;
                g += 2 * tn + groups(q.s1.n, rows(n, H)) + groups(H, rows(n, 4096)) + groups(H, rows(n, 768));
            }
        }
        let (r1, r2) = self.next_reads(b, d.xa, d.xr);
        let up = out.map(|(x, w)| (x, a.w2.u2, w));
        a.w2 = self.wide_args(d.st, up, r1, r2);
        if let Some(blk) = m.blocks.get(b) {
            let proj = match &blk.mixer { Mixer::Gdp(g) => &g.proj, Mixer::Attn(a) => &a.proj };
            (a.next, a.p) = (1, self.mul(proj, d.xa, d.proj));
            g += groups(proj.n, rows(n, H));
            if let Ffn::Moe(q) = &blk.ffn {
                a.next = 2;
                a.r = Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: d.xr, logits: d.logits, lat: d.lat };
                a.c = RouteA { logits: d.logits, bias: q.bias, lat: d.lat, table: at(self.table, q.mi, EXPERTS * 4), route: d.route, mail: p(self.post.mail_at(q.mi, 0)), seq: seq_of(step, q.mi), batch: tn };
                g += groups(EXPERTS, 4) + groups(L, rows(n, H)) + tn;
            }
        }
        self.s.launch(self.kt.d_between[n - 1], (g, 1), 128, &a);
    }
    /// Before block `b`: what its mixer reads goes to `out` if the draft model looks at it.
    fn tap(&self, b: usize, st: Ptr, out: Ptr, n: usize) {
        if let Some(w) = TAPS.iter().position(|&x| x == b) { self.s.launch(self.k.d_tap, (n as u32, 1), 256, &Tap { st, out, r: self.m.blocks[b].aread.r, which: w as i32 }); }
    }
    /// After a pass: the scores of the successors of its tokens, as far as they are this card's, and then the successors. See words.rs.
    pub fn draw(&self, d: &Draw) { self.words.head(&self.s, &self.post, d); self.words.draw(&self.s, &self.post, d); }

    // ------------------------------------------------------------ reading a prompt
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, act: bool) {
        let (g, rows) = hip::tiles(t, m.n);
        self.s.launch(if act { self.k.p_gemm_act } else { self.k.p_gemm }, g, 128, &Gemm { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, rows: rows as i32 });
    }
    /// The tokens are in the lane's desk. `seen`: what takes the place of the embeddings from some tokens of the chunk on, H values each.
    pub fn chunk_begin(&self, c: &Chunk, seen: &[(usize, &[f32])]) {
        let (s, l) = (&self.s, self.lane(c));
        s.launch(self.k.d_embed, (c.t as u32, 1), 96, &Embed { table: self.m.embed_dev, ids: p(self.post.desks[c.lane].ids), st: l.st, done: 0 });
        if !seen.is_empty() {
            // `part` is free until the first block; a copy could overtake the kernels before it, and the kernels the copy
            const { assert!(SCORES >= CHUNK * H * 4) };
            s.sync();
            for (i, v) in seen { s.copy_h2d(at(l.part, *i, H * 4), v.as_ptr() as _, v.len() * 4); }
            s.sync();
            for (i, v) in seen { s.launch(self.k.v_put, ((v.len() / H) as u32, 1), 256, &Put { x: at(l.part, *i, H * 4), st: at(l.st, *i, 3 * H * 4) }); }
        }
        for x in self.spans(c) {
            let (r1, r2) = self.next_reads(0, x.xa, x.xr);
            self.wide(self.k.p_wide, x.l.st, x.t, None, r1, r2);
        }
    }
    fn lane(&self, c: &Chunk) -> Lane { c.room.map_or(self.lanes[c.lane], |r| r.lane(c.lane)) }
    /// The parts of a chunk. All but long ones have only one.
    fn spans(&self, c: &Chunk) -> Vec<Span> {
        let (l, d, n) = (self.lane(c), self.post.desks[c.lane], c.t.div_ceil(CHUNK));
        let (xa, xr) = c.room.map_or((self.c.xa, self.c.xr), |r| r.reads());
        (0..n).map(|i| {
            let o = i * CHUNK;
            let state = |i: usize| if i == 0 { self.state(c.slot, c.ring) } else if i == n { self.state(c.slot, c.ring + 1) } else { c.room.unwrap().state(i) };
            Span {
                t: CHUNK.min(c.t - o), pos: c.pos + o, xa: at(xa, o, H * 2), xr: at(xr, o, H * 2), from: state(i), to: state(i + 1),
                l: Lane { st: at(l.st, o, 3 * H * 4), us: at(l.us, o, H * 2), lat: at(l.lat, o, L * 2), part: at(l.part, o, KX * L * 4), taps: l.taps },
                desk: Desk { ids: d.ids + o * 4, route: d.route + o * KX * 4, wts: d.wts + o * KX * 4, lat: d.lat + o * L * 2, on: d.on + o * KX, cpu: d.cpu + o * L * 4, ..d },
            }
        }).collect()
    }
    /// Goes on up to the next block with experts, which is returned: its experts are chosen, their inputs on the way to RAM (the lane's Sign::Routed
    /// gets `seq`), and everything else in it is queued but `chunk_merge`. None: the end; the draft model's view is in the lane's taps.
    pub fn chunk_go(&self, c: &mut Chunk, seq: u32) -> Option<usize> {
        let (k, s, x, spans) = (&self.k, &self.s, &self.c, self.spans(c));
        while c.b < BLOCKS {
            let (b, blk) = (c.b, &self.m.blocks[c.b]);
            c.b += 1;
            if c.taps { let l = self.lane(c); self.tap(b, l.st, l.taps, c.t); }
            if let Ffn::Moe(q) = &blk.ffn {
                for &Span { t, l, desk, xr, .. } in &spans {
                    s.launch(k.p_gate, (4, groups(t, 128)), 256, &Gate { gate: q.gate, x: xr, y: x.logits, t: t as i32 });
                    self.gemm(&q.down, xr, l.lat, t, false);
                    s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: x.logits, bias: q.bias, ids: p(desk.route), wts: p(desk.wts) });
                    s.launch(k.d_copy, (groups(t * L * 2, 4096), 1), 256, &Copy4k { dst: p(desk.lat), src: l.lat });
                }
                s.launch(k.d_flag, (1, 1), 1, &Flag { flag: self.post.sign_at(Sign::Routed(c.lane)), v: seq });
                s.hand_over();
            }
            for span in &spans {
                let &Span { t, l, xa, xr, from, to, .. } = span;
                match &blk.mixer {
                    Mixer::Gdp(g) => {
                        self.gemm(&g.proj, xa, x.proj, t, false);
                        let (cv, z) = ((c.gdp * CONV) as Ptr, (32 * CONV + c.gdp * SSM) as Ptr);
                        let a = PGdp { x: x.proj, c: x.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: from + cv, conv_out: to + cv, ssm_in: from + z, ssm_out: to + z, o: x.o, t: t as i32, eps: self.m.eps, prep: x.inter };
                        s.launch(k.p_conv, (66, groups(t, CONV_T)), 256, &a);
                        s.launch(k.p_gdp_blocks, (24, groups(t, 16)), 64, &a);
                        s.launch(k.p_gdp_scan, (24, 4), 128, &a);
                        s.launch(k.p_gdp_norm, (24, t as u32), 32, &a);
                        self.gemm(&g.out, x.o, x.um, t, false);
                    }
                    Mixer::Attn(a) => self.attention(a, c.slot, span),
                }
                let (r1, r2) = self.next_reads(b + 1, xa, xr);
                let mixed = Some((x.um, 0, &blk.awrite));
                match &blk.ffn {
                    Ffn::None => self.wide(k.p_wide, l.st, t, mixed, r1, r2),
                    Ffn::Dense(up, down) => {
                        self.wide(k.p_wide, l.st, t, mixed, Some((xr, &blk.fread)), None);
                        self.gemm(up, xr, x.inter, t, true);
                        self.gemm(down, x.inter, l.us, t, false);
                        self.wide(k.p_wide, l.st, t, Some((l.us, 0, &blk.fwrite)), r1, r2);
                    }
                    Ffn::Moe(q) => {
                        self.wide(k.p_wide, l.st, t, mixed, Some((xr, &blk.fread)), None);
                        self.gemm(&q.s1, xr, x.inter, t, true);
                        self.gemm(&q.s2, x.inter, l.us, t, false);
                        s.hand_over();
                    }
                }
            }
            if let Mixer::Gdp(_) = &blk.mixer { c.gdp += 1; }
            if let Ffn::Moe(_) = &blk.ffn { return Some(b); }
        }
        None
    }
    /// For experiments: rows `from` .. `to` of what the draft model sees, of the last pass or of a lane, as f16 [row][5][H], to `f`.
    pub fn record(&self, lane: Option<usize>, from: usize, to: usize, f: &mut impl std::io::Write) {
        let (taps, h) = (lane.map_or(self.d.taps, |l| self.lanes[l].taps), self.heap as *mut u8);
        for a in (from..to).step_by(256) {
            let n = (to - a).min(256);
            self.s.copy_d2h(h, at(taps, a, TAP), n * TAP);
            self.s.sync();
            let _ = f.write_all(unsafe { std::slice::from_raw_parts(h, n * TAP) });
        }
    }
    fn attention(&self, a: &Attn, slot: usize, c: &Span) {
        let (k, s, x, score, n) = (&self.k, &self.s, &self.c, c.l.part, c.t);
        self.gemm(&a.proj, c.xa, x.proj, n, false);
        let end = c.pos + n;
        let base = AttnA { x: x.proj, kv: self.kv[slot], q: x.aq, iw: x.aiw, nw: a.kw, nb: a.kb, y: x.o, score, list: 0, dots: x.inter, part: x.inter + DOTS as Ptr, layer: a.layer as i32, pos: c.pos as i32, t: n as i32, chunk: 64, stride: end as i32, eps: 1e-6 };
        s.launch(k.p_attn_prep, (n as u32, 1), 256, &base);
        if end > TOPN {
            s.launch(k.p_idx_norm, (n as u32, 1), 256, &AttnA { x: c.xa, nw: a.qw, nb: a.qb_b, y: x.um, ..base }); // um is free until the output
            self.gemm(&a.qb, x.um, x.iq, n, false);
        }
        // long contexts: only the scores that may count are kept, see p_scan_some; otherwise so many rows of all of them at a time as fit
        let few = end > 32768 && end <= MANY;
        let batch = if few || end <= TOPN { ABATCH } else { (ABATCH.min(SCORES / 4 / end) / 16 * 16).max(1) };
        for o in (0..n).step_by(batch) {
            let t = batch.min(n - o);
            let last = c.pos + o + t;
            let mut y = AttnA { q: at(x.aq, o, 4096 * 4), iw: at(x.aiw, o, 16), y: at(x.o, o, 4096 * 2), pos: (c.pos + o) as i32, t: t as i32, ..base };
            if last > TOPN {
                let all = Scan { x: at(x.iq, o, 1024), kv: y.kv, iw: y.iw, score, meta: 0, keys: 0, places: 0, out: x.list, layer: y.layer, pos: y.pos, t: y.t, stride: end as i32 };
                if few {
                    let meta = x.inter; // free until the dots
                    let keys = at(meta, ABATCH, 64);
                    let all = Scan { meta, keys, places: at(keys, ABATCH * KEPT, 4), ..all };
                    let some = Scan { score: at(keys, ABATCH * KEPT, 8), stride: (last / 256 * 16) as i32, ..all };
                    s.launch(k.p_scan_some, (groups(last / 256, 8), 1), 256, &some);
                    s.launch(k.p_scan_from, (t as u32, 1), 256, &some);
                    s.launch(k.p_scan_all, (groups(last, 128), 1), 256, &all);
                    s.launch(k.p_scan_pick, (t as u32, 1), 256, &all);
                    for i in (0..t).step_by(AGAIN) {
                        let few = Scan { x: at(all.x, i, 1024), iw: at(all.iw, i, 16), meta: at(meta, i, 64), out: at(all.out, i, TOPN * 4), pos: all.pos + i as i32, t: AGAIN.min(t - i) as i32, ..all };
                        s.launch(k.p_scan_again, (144, 1), 256, &few); // three groups for each pair of compute units
                        s.launch(k.p_scan_row, (few.t as u32, 1), 256, &few);
                    }
                } else {
                    s.launch(k.p_idx_tiles, (groups(last, 128), 1), 256, &all);
                    s.launch(k.t_row, (t as u32, 1), 256, &Top { v: score, out: x.list, stride: end as i32, n0: (c.pos + o + 1) as i32 });
                }
                y.list = x.list;
            }
            let g = (groups(last.min(TOPN), 64), t as u32);
            s.launch(k.p_dot_tiles, g, 32, &y);
            s.launch(k.a_soft, (16, t as u32), 256, &y);
            s.launch(k.a_val, g, 32, &y);
            s.launch(k.p_attn_sum, (16, t as u32), 256, &y);
        }
        self.gemm(&a.out, x.o, x.um, n, false);
    }
    /// The lists of this card's experts, from the lane's desk.
    pub fn chunk_lists(&self, c: &Chunk, groups_: usize, tasks: usize) {
        let (desk, to) = (&self.post.desks[c.lane], self.lists(c));
        for (dst, src, n) in [(to.0, desk.groups[0], groups_ * 16), (to.1, desk.tasks[0], tasks * 4)] { self.s.launch(self.k.d_copy, (groups(n, 4096), 1), 256, &Copy4k { dst, src: p(src) }); }
    }
    fn lists(&self, c: &Chunk) -> (Ptr, Ptr) { c.room.map_or((self.c.groups, self.c.tasks), |r| r.lists()) }
    /// Computes the groups `g` of the list, whose tasks begin at `t0`.
    pub fn chunk_experts(&self, c: &Chunk, g: std::ops::Range<usize>, t0: usize) {
        let (l, list) = (self.lane(c), self.lists(c));
        let a = ExpertA { groups: at(list.0, g.start, 16), tasks: at(list.1, t0, 4), lat: l.lat, inter: self.c.inter, part: l.part };
        self.s.launch(self.k.p_expert1, (16, g.len() as u32), 128, &a);
        self.s.launch(self.k.p_expert2, (3, g.len() as u32), 128, &a);
    }
    /// The card waits here until `sign` has reached `seq`.
    pub fn wait(&self, sign: Sign, seq: u32, who: u32) { self.s.launch(self.k.d_wait, (1, 1), 1, &Wait { flag: self.post.sign_at(sign), trouble: self.post.trouble_at(), seq, who }); }
    pub fn signal(&self, sign: Sign, seq: u32) { self.s.launch(self.k.d_flag, (1, 1), 1, &Flag { flag: self.post.sign_at(sign), v: seq }); }
    /// The end of block `b`: all its experts are summed, after `wait` for those that others computed.
    pub fn chunk_merge(&self, c: &Chunk, b: usize) {
        let (k, x) = (&self.k, &self.c);
        let Ffn::Moe(q) = &self.m.blocks[b].ffn else { unreachable!() };
        for Span { t, l, desk, xa, xr, .. } in self.spans(c) {
            self.s.launch(k.p_merge, (t as u32, 1), 256, &PMerge { wts: p(desk.wts), on: p(desk.on), part: l.part, cpu: p(desk.cpu), helper: p(desk.far), norm: q.norm, out: l.lat, eps: self.m.eps });
            self.gemm(&q.up, l.lat, x.uu, t, false);
            let (r1, r2) = self.next_reads(b + 1, xa, xr);
            self.wide(k.p_wide, l.st, t, Some((l.us, x.uu, &self.m.blocks[b].fwrite)), r1, r2);
        }
    }
    /// After a chunk, for checks: the scores after its token `i`, while its lane has not begun another, as a pass would calculate them from the same residual streams.
    pub fn chunk_scores(&self, lane: usize, i: usize) -> Vec<f32> {
        self.wide(self.k.d_wide, at(self.lanes[lane].st, i, 3 * H * 4), 1, None, Some((self.d.xa, &self.m.head_read)), None);
        self.words.alone(&self.s, 1);
        let mut v = vec![0f32; VOCAB];
        self.words.read(&self.s, 0, 0, &mut v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Nothing in the memory of long chunks lies on anything else, and all of it is in the room.
    #[test] fn room_for_long_chunks() {
        for (t, lanes, staged) in [(2 * CHUNK, 2, 48), (8192, 2, 96), (16384, 1, 192)] {
            let r = Room::new(1 << 20, t, lanes, staged / 12);
            let mut all = vec![];
            for l in 0..lanes { let x = r.lane(l); all.extend([(x.st, t * 3 * H * 4), (x.us, t * H * 2), (x.lat, t * L * 2), (x.part, t * KX * L * 4)]); }
            all.extend([(r.reads().0, t * H * 2), (r.reads().1, t * H * 2), (r.state(0), STATE), (r.state(1), STATE), (r.lists().0, list(t)), (r.lists().1, t * KX * 4 + 4096)]);
            all.extend((0..staged).map(|i| (r.staged(i), super::super::experts::SLOT)));
            assert_eq!(all[0].0, 1 << 20);
            for w in all.windows(2) { assert!(w[0].0 + w[0].1 as Ptr <= w[1].0, "{w:?}"); }
            assert!(all.iter().all(|x| x.0 % 256 == 0));
            let end = all.last().unwrap();
            assert_eq!(end.0 + end.1 as Ptr, (1 << 20) + Room::bytes(t, lanes, staged) as Ptr);
        }
    }
}

/// 1-based number of one MoE layer of one pass; never 0 before 5 years of writing.
pub fn seq_of(step: u64, mi: usize) -> u32 { (step * MOE as u64 + mi as u64 + 1) as u32 }
