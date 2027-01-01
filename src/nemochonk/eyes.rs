// The model's picture reader: a transformer of 30 layers in a file of its own, which turns every 28 x 28 pixels into the input of one token.
//
// Its 3.2 GiB stay in RAM, not page-locked and with checksums like the experts there. While a picture is read they stream through the main
// card, two layers at a time, so that they take room from the experts only for that long. All work is cut into pieces of a few
// milliseconds: between them another chat goes on writing.
use super::model::H;
use crate::gguf::{self, Aligned, Gguf, Value};
use crate::hip::{self, Event, Kernel, Module, Ptr, Stream, MAIN};
use crate::mem::big_host;
use crate::picture::{Picture, CELL, LONGEST, PATCH, PX};
use crate::store::{differences, repair, sum};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

const D: usize = 2048;
const F: usize = 6144;
const HEADS: usize = 16;
const HD: usize = 128;
const LAYERS: usize = 30;
const QUERIES: usize = 384; // patches per attention batch; the kernels know this number too
const SPLITS: usize = 3; // parts of what they look at: with 16 heads and 128 patches per group a batch has three groups for each pair of compute units
const MLP: usize = 2048; // patches per pass of the wide layers
const PXK: usize = PX.next_multiple_of(32); // a patch's values, filled up to whole steps of the matrix kernels

/// A layer's matrices, one after another in this order, then its two norms.
const MATS: [(&str, usize, usize); 7] = [("attn_q", D, D), ("attn_k", D, D), ("attn_v", D, D), ("attn_out", D, D), ("ffn_gate", D, F), ("ffn_up", D, F), ("ffn_down", F, D)];
const LAYER: usize = (4 * D * D + 3 * D * F) * 2 + 2 * D * 4;
/// What comes after the layers: the merger, the projector's two matrices, the merger's norm.
const TAIL: usize = (4 * D * D + D * H + H * H) * 2 + D * 4;
const PIECE: usize = 2 << 20; // bytes per checksum, and per copy
const PIECES: usize = LAYER.div_ceil(PIECE);
const _: () = assert!(LAYER % 4096 == 0 && TAIL % 4096 == 0 && TAIL <= LAYER);

// ---------------------------------------------------------------- the weights in RAM
/// The layers, then the tail as number LAYERS.
struct Weights { g: Gguf, base: *mut u8, sums: Vec<AtomicU64>, fixing: Mutex<()> }
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}
fn size(part: usize) -> usize { if part < LAYERS { LAYER } else { TAIL } }
fn bytes(v: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }

/// Values that are BF16 ones written out: exact, or an error.
fn exact(v: &[f32], name: &str) -> Result<Vec<u8>, String> {
    v.iter().map(|x| if x.to_bits() & 0xFFFF == 0 { Ok(((x.to_bits() >> 16) as u16).to_le_bytes()) } else { Err(format!("{name} has more precision than expected")) }).collect::<Result<Vec<_>, _>>().map(|v| v.concat())
}
fn floats(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> { g.floats(name).and_then(|v| if v.len() == n { Ok(v) } else { Err(format!("{name}: unexpected size")) }) }

impl Weights {
    /// Reads a part from the file.
    fn read(&self, part: usize) -> Result<Vec<u8>, String> {
        let (g, mut buf, mut out) = (&self.g, Aligned::new(), Vec::with_capacity(size(part)));
        let mut mat = |out: &mut Vec<u8>, name: &str, n: usize| -> Result<(), String> {
            let t = g.tensor(name)?;
            if t.ty != gguf::BF16 || t.count() != n { return Err(format!("{name}: expected {n} BF16 values; the picture reader has to be the BF16 file")); }
            out.extend_from_slice(g.read(t, 0, n, &mut buf)?);
            Ok(())
        };
        if part < LAYERS {
            for (n, k, r) in MATS { mat(&mut out, &format!("v.blk.{part}.{n}.weight"), k * r)?; }
            for i in 1..=2 { out.extend_from_slice(bytes(&floats(g, &format!("v.blk.{part}.ln{i}.weight"), D)?)); }
        } else {
            out.extend(exact(&floats(g, "mm.patch_merger.weight", 4 * D * D)?, "mm.patch_merger.weight")?);
            mat(&mut out, "mm.1.weight", D * H)?;
            mat(&mut out, "mm.2.weight", H * H)?;
            out.extend_from_slice(bytes(&floats(g, "mm.input_norm.weight", D)?));
        }
        assert_eq!(out.len(), size(part));
        Ok(out)
    }
    fn at(&self, part: usize, piece: usize) -> (*mut u8, usize) { (unsafe { self.base.add(part * LAYER + piece * PIECE) }, PIECE.min(size(part) - piece * PIECE)) }
    fn sum(&self, part: usize, piece: usize) -> &AtomicU64 { &self.sums[part * PIECES + piece] }
    /// Copies a piece to `to`; false if what arrived there is not what the file has although the RAM it comes from is sound.
    fn copy(&self, part: usize, piece: usize, to: *mut u8) -> Result<bool, String> {
        let ((from, n), want) = (self.at(part, piece), self.sum(part, piece).load(Relaxed));
        let good = || unsafe { std::ptr::copy_nonoverlapping(from, to, n); sum(to, n) == want };
        if good() { return Ok(true); }
        let _one = self.fixing.lock().unwrap();
        if sum(from, n) != want {
            let new = self.read(part)?;
            let (new, bad) = (&new[piece * PIECE..][..n], unsafe { std::slice::from_raw_parts(from, n) }.to_vec());
            eprintln!("MEMORY ERROR: the picture reader's part {part} has changed in RAM since it was loaded: {}", differences(&bad, new, from));
            if sum(new.as_ptr(), n) != want { return Err("the picture reader reads differently from the file every time: the drive or the RAM is faulty".into()); }
            let pages = repair(from, &bad, new)?;
            eprintln!("  repaired from the file; {pages} page(s) of RAM will not be used again until the engine ends");
        }
        Ok(good())
    }
}

// ---------------------------------------------------------------- the way to the card
enum Cargo { Part(usize), /// of a picture, PX values each
    Patches(Arc<Vec<f32>>) }
const ROWS: usize = PIECE / (PXK * 4);
/// Something the porters take to the card together, after an event of the card.
struct Load { what: Cargo, to: Ptr, after: Event, next: AtomicUsize, left: AtomicUsize, state: AtomicU32, quit: Arc<AtomicBool> }
const ON_ITS_WAY: u32 = 0;
const THERE: u32 = 1;
const LOST: u32 = 2;
impl Load {
    fn new(what: Cargo, to: Ptr, after: Event, quit: &Arc<AtomicBool>) -> Arc<Load> {
        let l = Load { what, to, after, next: AtomicUsize::new(0), left: AtomicUsize::new(0), state: AtomicU32::new(ON_ITS_WAY), quit: quit.clone() };
        l.left.store(l.pieces(), Relaxed);
        Arc::new(l)
    }
    fn pieces(&self) -> usize { match &self.what { Cargo::Part(p) => size(*p).div_ceil(PIECE), Cargo::Patches(v) => (v.len() / PX).div_ceil(ROWS) } }
    fn over(&self) -> bool { self.left.load(Acquire) == 0 }
}
const PORTERS: usize = 3;
/// Carries pieces through a small page-locked ring of its own.
fn porter(w: &Weights, loads: mpsc::Receiver<Arc<Load>>) {
    const RING: usize = 4;
    hip::on(MAIN);
    crate::cpu::modest();
    let (s, ring, passed, mut at) = (Stream::new(), hip::host_alloc(RING * PIECE, false), [(); RING].map(|_| Event::new()), 0);
    for l in loads {
        l.after.wait();
        let mut mine = 0;
        loop {
            let i = l.next.fetch_add(1, Relaxed);
            if i >= l.pieces() { break; }
            mine += 1;
            if l.quit.load(Relaxed) || l.state.load(Relaxed) == LOST { continue; }
            let mut done = Ok(false);
            for _ in 0..RING { // where a piece of the ring itself is faulty the next one may not be
                at = (at + 1) % RING;
                passed[at].wait();
                let p = unsafe { ring.add(at * PIECE) };
                let n = match &l.what {
                    Cargo::Part(part) => { done = w.copy(*part, i, p); w.at(*part, i).1 }
                    Cargo::Patches(v) => {
                        let rows = &v[i * ROWS * PX..((i + 1) * ROWS * PX).min(v.len())];
                        let out = unsafe { std::slice::from_raw_parts_mut(p as *mut f32, rows.len() / PX * PXK) };
                        for (o, r) in out.chunks_exact_mut(PXK).zip(rows.chunks_exact(PX)) { o[..PX].copy_from_slice(r); o[PX..].fill(0.0); }
                        done = Ok(true);
                        out.len() * 4
                    }
                };
                if done != Ok(false) { if done == Ok(true) { s.copy_h2d(l.to + (i * if matches!(l.what, Cargo::Part(_)) { PIECE } else { ROWS * PXK * 4 }) as Ptr, p, n); s.record(passed[at]); } break; }
            }
            match done { Ok(true) => {} Ok(false) => { eprintln!("MEMORY ERROR: page-locked RAM does not keep what is written to it"); l.state.store(LOST, Release); } Err(x) => { eprintln!("  {x}"); l.state.store(LOST, Release); } }
        }
        if mine == 0 { continue; }
        s.sync();
        if l.left.fetch_sub(mine, AcqRel) == mine { let _ = l.state.compare_exchange(ON_ITS_WAY, THERE, AcqRel, Relaxed); }
    }
}

// ---------------------------------------------------------------- the reader
#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, y: Ptr, n: i32, np: i32, gw: i32, v: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, dots: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, splits: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gated { a: Ptr, b: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }
super::main_card::kernels! { Kernels: v_norm v_gemm v_split v_look v_join v_gate v_fold }

pub struct Eyes { w: Arc<Weights>, porters: Vec<mpsc::Sender<Arc<Load>>>, k: Kernels, eps: f32, /// what stands between two rows of a picture
    stop: Vec<f32>, /// in VRAM for good: the first matrix, its norm, cosine and sine of every place
    first: Ptr, pre: Ptr, rot: Ptr, /// after the last work of the even layers, of the odd ones, and before the first
    ev: [Event; 3] }

impl Eyes {
    /// The reader in this file, checked, but not yet in RAM.
    pub fn usable(file: &Path) -> Result<Gguf, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        let kind = matches!(g.meta.get("clip.projector_type").or(g.meta.get("clip.vision.projector_type")), Some(Value::Str(s)) if s == b"pixtral");
        if !kind || (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim"), int("preproc_image_size")) != (LAYERS, D, F, HEADS, PATCH, 2, H, LONGEST) {
            return Err(format!("{} is not NemoChonk's picture reader", file.display()));
        }
        Ok(g)
    }
    pub fn load(g: Gguf, threads: usize) -> Result<Eyes, String> {
        hip::on(MAIN);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(Value::Float(f)) => *f as f32, _ => 1e-5 };
        let stop = floats(&g, "v.token_embd.img_break", H)?;
        // for each of the first layer's outputs the weights of a patch's values
        let first: Vec<f32> = floats(&g, "v.patch_embd.weight", PX * D)?.chunks_exact(PX).flat_map(|r| r.iter().copied().chain([0.0; PXK - PX])).collect();
        let first = exact(&first, "v.patch_embd.weight")?;
        let pre = floats(&g, "v.pre_ln.weight", D)?;
        // rows turn the first half of a head, columns the second
        let mut r = vec![0f32; LONGEST / PATCH * HD];
        for pos in 0..LONGEST / PATCH { for i in 0..HD / 2 {
            let f = 10000f64.powf(-2.0 * (i % 32) as f64 / 64.0 - if i >= 32 { 2.0 / 128.0 } else { 0.0 });
            (r[pos * HD + i * 2], r[pos * HD + i * 2 + 1]) = ((pos as f64 * f).cos() as f32, (pos as f64 * f).sin() as f32);
        } }
        let (s, at) = (Stream::new(), hip::try_malloc(first.len() + pre.len() * 4 + r.len() * 4)?);
        let (at_pre, at_rot) = (at + first.len() as Ptr, at + (first.len() + pre.len() * 4) as Ptr);
        for (to, v) in [(at, &first[..]), (at_pre, bytes(&pre)), (at_rot, bytes(&r))] { s.copy_h2d(to, v.as_ptr(), v.len()); s.sync(); }

        let w = Weights { g, base: big_host(LAYERS * LAYER + TAIL)?, sums: (0..(LAYERS + 1) * PIECES).map(|_| AtomicU64::new(0)).collect(), fixing: Mutex::new(()) };
        let (next, err) = (AtomicUsize::new(0), Mutex::new(None));
        std::thread::scope(|sc| for _ in 0..threads.min(4) { sc.spawn(|| loop {
            let part = next.fetch_add(1, Relaxed);
            if part > LAYERS || err.lock().unwrap().is_some() { break; }
            match w.read(part) {
                Ok(v) => for i in 0..v.len().div_ceil(PIECE) {
                    let ((to, n), from) = (w.at(part, i), v[i * PIECE..].as_ptr());
                    w.sum(part, i).store(sum(from, n), Relaxed);
                    unsafe { std::ptr::copy_nonoverlapping(from, to, n) };
                },
                Err(x) => *err.lock().unwrap() = Some(x),
            }
        }); });
        if let Some(x) = err.into_inner().unwrap() { return Err(x); }
        let module = Module::load(hip::nemochonk())?;
        let k = Kernels::new(&module);
        std::mem::forget(module);
        let w = Arc::new(w);
        let porters = (0..PORTERS).map(|i| {
            let (to, loads) = mpsc::channel();
            let w = w.clone();
            std::thread::Builder::new().name(format!("porter {i}")).spawn(move || porter(&w, loads)).unwrap();
            to
        }).collect();
        Ok(Eyes { w, porters, k, eps, stop, first: at, pre: at_pre, rot: at_rot, ev: [(); 3].map(|_| Event::new()) })
    }
    /// Where the bytes in RAM are no longer what was loaded.
    pub fn damage(&self) -> Vec<String> {
        let mut all = vec![];
        for p in 0..=LAYERS { for i in 0..size(p).div_ceil(PIECE) {
            let (at, n) = self.w.at(p, i);
            if sum(at, n) == self.w.sum(p, i).load(Relaxed) { continue; }
            let bad = unsafe { std::slice::from_raw_parts(at, n) }.to_vec();
            all.push(self.w.read(p).map_or_else(|x| x, |new| differences(&bad, &new[i * PIECE..][..n], at)));
        } }
        all
    }
    /// VRAM that reading this picture takes, and any picture at most.
    pub fn room(p: &Picture) -> usize { Rooms::new(0, p.gw * p.gh * 4).1 as usize }
    pub fn most() -> usize { let n = LONGEST / CELL; Rooms::new(0, n * n * 4).1 as usize }

    /// Starts to read a picture on the stream `s`, in the VRAM from `at` on, which is free as soon as the stream has got here.
    pub fn look(&self, pic: Arc<Picture>, at: Ptr, s: Stream) -> Sight {
        let (n, quit) = (pic.gw * pic.gh * 4, Arc::new(AtomicBool::new(false)));
        let m = Rooms::new(at, n).0;
        s.record(self.ev[2]);
        s.hand_over();
        let loads = [Load::new(Cargo::Part(0), m.w[0], self.ev[2], &quit), Load::new(Cargo::Part(1), m.w[1], self.ev[2], &quit), Load::new(Cargo::Patches(pic.patches()), m.q, self.ev[2], &quit)];
        for l in [&loads[2], &loads[0], &loads[1]] { self.send(l); }
        Sight { pic, m, n, np: n.next_multiple_of(32), s, loads, quit, begun: false, layer: 0, op: 0, since: Instant::now() }
    }
    fn send(&self, l: &Arc<Load>) { for p in &self.porters { p.send(l.clone()).expect("the picture reader's threads are gone"); } }
}

/// The working memory for one picture: two layers' weights, the patches' values between the layers, queries, keys and values (each as two f16 numbers), and
/// what an attention batch and a pass of the wide layers need.
#[derive(Clone, Copy)]
struct Rooms { w: [Ptr; 2], x: Ptr, h: Ptr, q: Ptr, k: Ptr, v: Ptr, ta: Ptr, tb: Ptr, s: Ptr, dots: Ptr, part: Ptr }
impl Rooms {
    /// For `n` patches from `at` on, and where it ends.
    fn new(at: Ptr, n: usize) -> (Rooms, Ptr) {
        let (np, mlp, all) = (n.next_multiple_of(32), n.min(MLP) * F * 4, n * D * 4);
        let mut at = at;
        let mut f = |n: usize| { let p = at; at += n.next_multiple_of(4096) as Ptr; p };
        let r = Rooms { w: [f(LAYER), f(LAYER)], x: f(all), h: f(all), q: f(all), k: f(all), v: f(np * D * 4), ta: f(all.max(mlp)), tb: f(mlp), s: f(mlp), dots: f(HEADS * QUERIES * SPLITS * 8), part: f(HEADS * QUERIES * SPLITS * HD * 4) };
        (r, at)
    }
}

#[derive(PartialEq, Clone, Copy, Debug)]
pub enum Got { /// nothing could be queued: weights are still on their way
    Nothing, Some, /// all of it: `result` may be called
    All }
/// A picture being read.
pub struct Sight { pub pic: Arc<Picture>, m: Rooms, n: usize, np: usize, s: Stream, /// what the even layers need, the odd ones, and the first step
    loads: [Arc<Load>; 3], quit: Arc<AtomicBool>, begun: bool, layer: usize, op: usize, since: Instant }
impl Sight {
    /// Nobody wants it any more. `over` says when its memory is free.
    pub fn give_up(&self) { self.quit.store(true, Relaxed); }
    pub fn given_up(&self) -> bool { self.quit.load(Relaxed) }
    /// Whether nothing is on its way to its memory any more.
    pub fn over(&self) -> bool { self.loads.iter().all(|l| l.over()) }
    /// Queues work for about `ms` milliseconds of the card.
    pub fn go(&mut self, e: &Eyes, ms: f64) -> Result<Got, String> {
        let mut used = 0.0;
        while used < ms {
            let l = if self.begun { &self.loads[self.layer % 2] } else { &self.loads[2] };
            match l.state.load(Acquire) {
                THERE => {}
                LOST => return Err("the picture reader's weights cannot be read".into()),
                _ => { if self.since.elapsed().as_secs_f64() > 10.0 { return Err("the picture reader's weights do not arrive".into()); } return Ok(if used > 0.0 { Got::Some } else { Got::Nothing }); }
            }
            used += self.next(e);
            self.since = Instant::now();
            if self.layer > LAYERS { return Ok(Got::All); }
        }
        Ok(Got::Some)
    }
    /// Queues the next piece of work; returns how many milliseconds it takes, roughly.
    fn next(&mut self, e: &Eyes) -> f64 {
        let (k, s, m, n) = (&e.k, self.s, self.m, self.n);
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, x: Ptr, y: Ptr| s.launch(k.v_norm, (n as u32, 1), 256, &Norm { x, w, y, n: D as i32, eps: e.eps });
        let mul = |t: usize, kk: usize, n: usize, a: Mul| { s.launch(k.v_gemm, (g(t, 128), g(n, 128)), 128, &Mul { t: t as i32, k: kk as i32, n: n as i32, ..a }); (t * kk) as f64 * n as f64 / GEMM };
        let m0 = Mul::default();
        if !self.begun {
            self.begun = true;
            s.zero(m.v, self.np * D * 4);
            let ms = mul(n, PXK, D, Mul { w: e.first, x: m.q, y: m.x, ..m0 });
            norm(e.pre, m.x, m.x);
            return ms + 1.0;
        }
        let w = m.w[self.layer % 2];
        if self.layer == LAYERS {
            // four patches become one, then the model's own width
            let cells = n / 4;
            norm(w + (TAIL - D * 4) as Ptr, m.x, m.h);
            s.launch(k.v_fold, (cells as u32, 1), 256, &Fold { x: m.h, y: m.q, gw: self.pic.gw as i32 * 2 });
            mul(cells, 4 * D, D, Mul { w, x: m.q, y: m.h, ..m0 });
            mul(cells, D, H, Mul { w: w + (4 * D * D * 2) as Ptr, x: m.h, y: m.q, gelu: 1, ..m0 });
            mul(cells, H, H, Mul { w: w + ((4 * D * D + D * H) * 2) as Ptr, x: m.q, y: m.x, ..m0 });
            self.layer += 1;
            return 1.0;
        }
        let mut at = w;
        let mat: [Ptr; 7] = MATS.map(|(_, a, b)| { let p = at; at += (a * b * 2) as Ptr; p });
        let (batches, op) = (n.div_ceil(QUERIES), self.op);
        self.op += 1;
        if op < 3 {
            if op == 0 { norm(at, m.x, m.h); }
            let ms = mul(n, D, D, Mul { w: mat[op], x: m.h, y: m.ta, ..m0 });
            s.launch(k.v_split, (n as u32, 1), 256, &Split { x: m.ta, rot: e.rot, y: [m.q, m.k, m.v][op], n: n as i32, np: self.np as i32, gw: self.pic.gw as i32 * 2, v: (op == 2) as i32 });
            return ms;
        }
        if op < 3 + batches {
            let q0 = (op - 3) * QUERIES;
            let cnt = QUERIES.min(n - q0);
            let a = Look { q: m.q, k: m.k, v: m.v, dots: m.dots, part: m.part, o: m.h, n: n as i32, np: self.np as i32, q0: q0 as i32, cnt: cnt as i32, splits: SPLITS as i32 };
            s.launch(k.v_look, ((HEADS * cnt.div_ceil(128)) as u32, SPLITS as u32), 256, &a);
            s.launch(k.v_join, (cnt as u32, HEADS as u32), 128, &a);
            return n as f64 / LOOK;
        }
        if op == 3 + batches {
            let ms = mul(n, D, D, Mul { w: mat[3], x: m.h, add: m.x, ..m0 });
            norm(at + (D * 4) as Ptr, m.x, m.h);
            return ms;
        }
        let o = (op - 4 - batches) * MLP;
        let (c, from, to) = (MLP.min(n - o), m.h + (o * D * 4) as Ptr, m.x + (o * D * 4) as Ptr);
        let mut ms = mul(c, D, F, Mul { w: mat[4], x: from, y: m.ta, ..m0 }) + mul(c, D, F, Mul { w: mat[5], x: from, y: m.tb, ..m0 });
        s.launch(k.v_gate, (g(c * F, 256), 1), 256, &Gated { a: m.ta, b: m.tb, y: m.s });
        ms += mul(c, F, D, Mul { w: mat[6], x: m.s, add: to, ..m0 });
        if o + MLP >= n {
            // the layer after the next may overwrite this one's weights as soon as the card is through with them
            let i = self.layer % 2;
            s.record(e.ev[i]);
            s.hand_over();
            if self.layer + 2 <= LAYERS { self.loads[i] = Load::new(Cargo::Part(self.layer + 2), m.w[i], e.ev[i], &self.quit); e.send(&self.loads[i]); }
            (self.layer, self.op) = (self.layer + 1, 0);
        }
        ms
    }
    /// What the model gets instead of token embeddings; waits for the card.
    pub fn result(&self, e: &Eyes) -> Vec<f32> {
        let (gw, gh) = (self.pic.gw, self.pic.gh);
        let mut v: Vec<f32> = Vec::with_capacity(self.pic.tokens() * H);
        unsafe { v.set_len(self.pic.tokens() * H) };
        // the rows arrive at the end and move up, one after the other, so that the breaks fit in between
        let from = (gh - 1) * H;
        self.s.sync();
        self.s.copy_d2h(v[from..].as_mut_ptr() as _, self.m.x, gw * gh * H * 4);
        self.s.sync();
        for y in 0..gh {
            let to = y * (gw + 1) * H;
            v.copy_within(from + y * gw * H..from + (y + 1) * gw * H, to);
            if y + 1 < gh { v[to + gw * H..to + (gw + 1) * H].copy_from_slice(&e.stop); }
        }
        v
    }
}
/// Multiplications per millisecond of v_gemm; patches a batch of attention looks at per millisecond. For cutting the work, not exact.
const GEMM: f64 = 2.1e10;
const LOOK: f64 = 6500.0;

/// `redchonk see FILE`: the picture reader alone.
pub fn see(reader: &Path, file: &str, out: Option<&str>) -> Result<(), String> {
    let save = |what: &str, v: &[f32]| match out { None => Ok(()), Some(o) => std::fs::write(format!("{o}.{what}"), bytes(v)).map_err(|e| format!("{o}.{what}: {e}")) };
    let (t, ms) = (Instant::now(), |t: Instant| t.elapsed().as_secs_f64() * 1e3);
    let img = crate::picture::open(&std::fs::read(file).map_err(|e| format!("{file}: {e}"))?)?;
    let opened = ms(t);
    let p = Picture::new(0, &img);
    println!("{} x {} pixels -> {} x {} cells, {} tokens; opened in {opened:.0} ms, cut up in {:.0} ms", img.w, img.h, p.gw, p.gh, p.tokens(), ms(t) - opened);
    save("patches", &p.patches())?;
    let t = Instant::now();
    let e = Eyes::load(Eyes::usable(reader)?, crate::cpu::cores().len())?;
    println!("reader loaded in {:.1} s; this picture needs {:.2} GiB of VRAM, the largest {:.2}", t.elapsed().as_secs_f64(), Eyes::room(&p) as f64 / (1u64 << 30) as f64, Eyes::most() as f64 / (1u64 << 30) as f64);
    let (at, s) = (hip::try_malloc(Eyes::room(&p))?, Stream::new());
    if let Some(file) = std::env::var_os("REDCHONK_TIMES") {
        // four layers only, each launch with its time
        crate::scope::begin();
        crate::scope::watch(true);
        let mut look = e.look(Arc::new(Picture::new(0, &img)), at, s);
        while look.layer < 4 { look.go(&e, 1.0)?; }
        s.sync();
        crate::scope::watch(false);
        look.give_up();
        while !look.over() { std::thread::yield_now(); }
        println!("{} notes", crate::scope::write(&file.to_string_lossy())?);
        return Ok(());
    }
    for part in [1e9, 1e9, 15.0] {
        let t = Instant::now();
        let mut look = e.look(Arc::new(Picture::new(0, &img)), at, s);
        let begun = ms(t);
        let t = Instant::now();
        let (mut steps, mut longest) = (0, 0f64);
        loop {
            let t = Instant::now();
            let got = look.go(&e, part)?;
            if part < 1e9 && got != Got::Nothing { s.sync(); steps += 1; longest = longest.max(ms(t)); }
            if got == Got::All { break; }
        }
        let v = look.result(&e);
        println!("read in {:.0} ms{} (and {begun:.0} to begin)", ms(t), if steps > 0 { format!(", in {steps} steps of at most {longest:.1} ms") } else { String::new() });
        save("seen", &v)?;
    }
    println!("weights in RAM: {}", if e.damage().is_empty() { "every byte as it was loaded" } else { "CHANGED since they were loaded" });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn room_for_a_picture() {
        let (r, end) = Rooms::new(4096, 4 * 23 * 18);
        let all = [r.w[0], r.w[1], r.x, r.h, r.q, r.k, r.v, r.ta, r.tb, r.s, r.dots, r.part, end];
        assert!(all.windows(2).all(|w| w[0] < w[1] && w[0] % 4096 == 0));
        assert!(r.k - r.q >= (4 * 23 * 18 * PXK * 4) as Ptr); // the patches come where the queries go later
        assert!(Eyes::most() < 1400 << 20, "{}", Eyes::most());
    }
    #[test] fn only_exact_values() {
        assert_eq!(exact(&[1.0, -2.5], "x").unwrap(), [0x80, 0x3F, 0x20, 0xC0]);
        assert!(exact(&[0.1], "x").is_err());
    }
}
