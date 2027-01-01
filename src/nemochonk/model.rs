// Loading NemoChonk: dense weights to the main card, each of the 14336 experts to its home (store.rs), and the plan of the 40 blocks.
use super::experts::{pack2, I, L, PIECES, SLOT, W_NIB, W_SCL};
use crate::gguf::{self, f32_to_f16, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream, MAIN};
pub use crate::mem::Vram;
use crate::mem::gpu_host;
use crate::store::{Home, Store};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub const BLOCKS: usize = 40;
pub const H: usize = 3072;
pub const VOCAB: usize = 262144;
pub const EXPERTS: usize = 512;
pub const MOE: usize = 28;
pub const DSA: [usize; 8] = [3, 7, 12, 17, 22, 27, 32, 36];
const NO_FFN: [usize; 8] = [2, 6, 11, 16, 21, 26, 31, 35];
const DENSE: [usize; 4] = [0, 1, 38, 39];
pub const GDIM: usize = 18528;
/// The keep16 cut: some quants (unsloth's) keep tensors this small at F32; mat() converts them instead of refusing.
const KEEP16: usize = 65_536;

/// A Q8 matrix in VRAM: int8 [n][k], then one f16 scale per 32 columns. The rows are filled up to a multiple of 32, and `Main::new` puts them
/// into tiles (`q8_at` in kernels/gemv.h).
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize }
impl Mat { fn room(n: usize, k: usize) -> usize { n.next_multiple_of(32) * k } }

/// A normalized read of the three residual streams.
#[derive(Clone, Copy, Default)]
pub struct ReadOp { pub r: [f32; 3], pub norm: Ptr }
/// An update of the three residual streams.
#[derive(Clone, Copy, Default)]
pub struct WriteOp { pub wr: [f32; 3], pub rt: [f32; 3] }

#[derive(Clone, Copy, Default)]
pub struct Gdp { pub proj: Mat, pub out: Mat, pub conv: Ptr, pub a: Ptr, pub dt: Ptr, pub norm: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Attn { pub layer: usize, pub proj: Mat, pub qb: Mat, pub out: Mat, pub kw: Ptr, pub kb: Ptr, pub qw: Ptr, pub qb_b: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Moe { pub mi: usize, pub gate: Ptr, pub bias: Ptr, pub down: Mat, pub up: Mat, pub s1: Mat, pub s2: Mat, pub norm: Ptr, pub read: ReadOp }

pub enum Mixer { Gdp(Gdp), Attn(Attn) }
pub enum Ffn { None, Dense(Mat, Mat), Moe(Moe) }
pub struct Block { pub mixer: Mixer, pub ffn: Ffn, pub aread: ReadOp, pub awrite: WriteOp, pub fread: ReadOp, pub fwrite: WriteOp }

pub struct Model {
    pub blocks: Vec<Block>,
    pub head: Mat,
    pub head_read: ReadOp,
    pub store: Store,         // where the experts are, by mi * 512 + e
    names: Vec<String>,       // of the experts' tensors, by mi * 2 + part
    pub embed_dev: Ptr,       // page-locked Q8_0 rows, 96 x 34 bytes each, as the cards address them
    pub eps: f32,
    pub ctx: usize,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

enum Job {
    /// rows of a Q8_0 tensor -> rows of a device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat, at: usize },
    Embed { from: usize, rows: usize },
}

struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream }
impl Loader<'_> {
    fn dev(&mut self, bytes: &[u8]) -> Ptr {
        let p = self.v.get(bytes.len());
        self.s.copy_h2d(p, bytes.as_ptr(), bytes.len());
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        Ok(self.dev(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }))
    }
    /// Stacks Q8_0 tensors with the same number of columns into one matrix.
    /// What the file holds as F16 or BF16 (MXFP4 files do that with all dense weights) becomes Q8_0 while loading, and small F32 tensors too.
    fn mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let n: usize = names.iter().map(|x| x.1).sum();
        let w = self.v.get(Mat::room(n, k) / 32 * 34);
        let m = Mat { w, s: w + Mat::room(n, k) as Ptr, k, n };
        let mut at = 0;
        for (name, rows) in names {
            let t = self.g.tensor(name)?;
            let here = t.ty == gguf::F32 && t.count() <= KEEP16; // all others in parts, by `run`
            if !here && !matches!(t.ty, gguf::Q8_0 | gguf::F16 | gguf::BF16) { return Err(format!("{name}: weights of type {} cannot be used here", t.ty)); }
            if (t.dims[0], t.count()) != (k, k * rows) { return Err(format!("{name}: {k} x {rows} expected, but the file has {:?}", t.dims)); }
            if here {
                let x = self.g.floats(name)?;
                let (q, d) = q8_0(&x);
                self.s.copy_h2d(m.w + (at * k) as Ptr, q.as_ptr(), q.len());
                self.s.copy_h2d(m.s + (at * k / 32 * 2) as Ptr, d.as_ptr(), d.len());
                self.s.sync();
            } else {
                let step = (8 << 20) / k;
                for from in (0..*rows).step_by(step) {
                    self.jobs.push(Job::Q8 { name: name.clone(), from, rows: step.min(rows - from), to: m, at: at + from });
                }
            }
            at += rows;
        }
        Ok(m)
    }
    fn attn(&mut self, b: usize, layer: usize) -> Result<Attn, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let proj = self.mat(&[(n("attn_q"), 4096), (n("attn_k"), 256), (n("attn_v"), 256), (n("indexer.attn_k"), 128), (n("indexer.proj"), 4)], H)?;
        Ok(Attn {
            layer, proj, qb: self.mat(&[(n("indexer.attn_q_b"), 512)], H)?, out: self.mat(&[(n("attn_output"), H)], 4096)?,
            kw: self.floats(&n("indexer.k_norm"))?, kb: self.floats(&format!("blk.{b}.indexer.k_norm.bias"))?,
            qw: self.floats(&n("indexer.q_norm"))?, qb_b: self.floats(&format!("blk.{b}.indexer.q_norm.bias"))?,
        })
    }
    fn moe(&mut self, b: usize, mi: usize) -> Result<Moe, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        // gate = hi + lo / 4096 with both halves f16: the FP32 router weights to ~23 bits, usable by the matrix units
        let gate = self.g.floats(&n("ffn_gate_inp"))?;
        let mut hl = vec![0u16; gate.len() * 2];
        for (i, &w) in gate.iter().enumerate() {
            hl[i] = f32_to_f16(w);
            hl[gate.len() + i] = f32_to_f16((w - gguf::f16_to_f32(hl[i])) * 4096.0);
        }
        let gate = self.dev(unsafe { std::slice::from_raw_parts(hl.as_ptr() as *const u8, hl.len() * 2) });
        let bias = if self.g.tensors.contains_key(&n("exp_probs_b")) { n("exp_probs_b") } else { format!("blk.{b}.exp_probs_b.bias") };
        let read = self.read(&n("hc_moe_read"), &n("ffn_pre_exp_norm"))?;
        Ok(Moe {
            mi, gate, bias: self.floats(&bias)?, down: self.mat(&[(n("ffn_latent_down"), 768)], H)?, up: self.mat(&[(n("ffn_latent_up"), H)], 768)?,
            s1: self.mat(&[(n("ffn_up_shexp"), 4096)], H)?, s2: self.mat(&[(n("ffn_down_shexp"), H)], 4096)?,
            norm: self.floats(&n("ffn_routed_norm"))?, read,
        })
    }
    /// The names of a block's two expert tensors.
    fn experts(&self, b: usize) -> Result<[String; 2], String> {
        let n = ["ffn_up_exps", "ffn_down_exps"].map(|t| format!("blk.{b}.{t}.weight"));
        for name in &n { let x = self.g.tensor(name)?; if x.ty != gguf::MXFP4 || x.count() != L * I * EXPERTS { return Err(format!("{name}: expected MXFP4 experts")); } }
        Ok(n)
    }
    fn vec3(&self, name: &str) -> Result<[f32; 3], String> { self.g.floats(name)?.try_into().map_err(|_| format!("{name}: expected 3 values")) }
    fn read(&mut self, r: &str, norm: &str) -> Result<ReadOp, String> { Ok(ReadOp { r: self.vec3(r)?, norm: self.floats(norm)? }) }
    fn write(&self, p: &str) -> Result<WriteOp, String> {
        let m = self.g.floats(&format!("{p}_mix.weight"))?;
        Ok(WriteOp { wr: self.vec3(&format!("{p}_write.weight"))?, rt: [m[0], m[4], m[8]] })
    }
}

/// Calls f(i, page-locked buffer, reading buffer) for every i < n on `threads` threads that use the main card, until one fails.
fn spread(n: usize, threads: usize, bytes: usize, f: &(dyn Fn(usize, *mut u8, &mut Aligned) -> Result<(), String> + Sync)) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|sc| for _ in 0..threads {
        sc.spawn(|| {
            hip::on(MAIN);
            let stage = hip::host_alloc(bytes, false);
            let mut buf = Aligned::new();
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= n || err.lock().unwrap().is_some() { break; }
                if let Err(e) = f(i, stage, &mut buf) { *err.lock().unwrap() = Some(e); break; }
            }
            hip::host_free(stage);
        });
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
}

impl Model {
    /// Every matrix in 8 bits.
    pub fn mats(&self) -> Vec<Mat> {
        let mut all = vec![self.head];
        for b in &self.blocks {
            match &b.mixer { Mixer::Gdp(g) => all.extend([g.proj, g.out]), Mixer::Attn(a) => all.extend([a.proj, a.qb, a.out]) }
            match &b.ffn { Ffn::None => {} Ffn::Dense(x, y) => all.extend([*x, *y]), Ffn::Moe(q) => all.extend([q.down, q.up, q.s1, q.s2]) }
        }
        all
    }
    /// Everything but the experts, to the main card.
    pub fn load(g: &Gguf, threads: usize) -> Result<Model, String> {
        hip::on(MAIN);
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"nemochonk" => {}
            a => return Err(format!("RedChonk only runs the nemochonk architecture, this file is {a:?}")),
        }
        for (k, want) in [("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", 10)] {
            if g.int(&format!("nemochonk.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("nemochonk.{k} is not {want}: only NemoChonk Nano 95B is supported")); }
        }
        if g.int("nemochonk.block_count").is_some_and(|v| v != BLOCKS as i64) { return Err(format!("nemochonk.block_count is not {BLOCKS}: only NemoChonk Nano 95B is supported")); }
        let mut l = Loader { g, jobs: vec![], v: Vram::default(), s: Stream::new() };
        let mut blocks = vec![];
        let (mut names, mut ai) = (vec![], 0);
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let aread = l.read(&n("hc_attn_read"), &n("attn_norm"))?;
            let awrite = l.write(&format!("blk.{b}.hc_attn"))?;
            let mixer = if DSA.contains(&b) {
                let a = l.attn(b, ai)?;
                ai += 1;
                Mixer::Attn(a)
            } else {
                let proj = l.mat(&[(n("attn_q"), 3072), (n("attn_k"), 9216), (n("attn_v"), 4608), (n("attn_gate"), 1536), (n("ssm_alpha"), 24), (n("ssm_beta"), 72)], H)?;
                let ssm_a = if g.tensors.contains_key(&n("ssm_a")) { n("ssm_a") } else { format!("blk.{b}.ssm_a") };
                Mixer::Gdp(Gdp {
                    proj, out: l.mat(&[(n("attn_output"), H)], 1536)?, conv: l.floats(&n("ssm_conv1d"))?, a: l.floats(&ssm_a)?,
                    dt: l.floats(&format!("blk.{b}.ssm_dt.bias"))?, norm: l.floats(&n("ssm_norm"))?,
                })
            };
            if NO_FFN.contains(&b) {
                blocks.push(Block { mixer, ffn: Ffn::None, aread, awrite, fread: aread, fwrite: awrite });
                continue;
            }
            let fread = l.read(&n("hc_ffn_read"), &n("ffn_norm"))?;
            let fwrite = l.write(&format!("blk.{b}.hc_ffn"))?;
            let ffn = if DENSE.contains(&b) {
                Ffn::Dense(l.mat(&[(n("ffn_up"), 12288)], H)?, l.mat(&[(n("ffn_down"), H)], 12288)?)
            } else {
                let m = l.moe(b, names.len() / 2)?;
                names.extend(l.experts(b)?);
                Ffn::Moe(m)
            };
            blocks.push(Block { mixer, ffn, aread, awrite, fread, fwrite });
        }
        let head = l.mat(&[("output.weight".into(), VOCAB)], H)?;
        let head_read = l.read("hc_head_read.weight", "output_norm.weight")?;
        let t = g.tensor("token_embd.weight")?;
        if !matches!(t.ty, gguf::Q8_0 | gguf::F16 | gguf::BF16 | gguf::F32) { return Err(format!("{}: weights of type {} cannot be used here", t.name, t.ty)); }
        if (t.dims[0], t.count()) != (H, H * VOCAB) { return Err(format!("{}: {H} x {VOCAB} expected, but the file has {:?}", t.name, t.dims)); }
        const WORDS: usize = 4096; // read at once
        l.jobs.extend((0..VOCAB / WORDS).map(|i| Job::Embed { from: i * WORDS, rows: WORDS }));

        let (embed, embed_dev) = gpu_host(VOCAB * 96 * 34)?;
        let (mut jobs, embed) = (std::mem::take(&mut l.jobs), embed as usize);
        // in the order of the file, so that the drive sees long runs
        jobs.sort_by_key(|j| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), *from), Job::Embed { from, .. } => ("token_embd.weight", *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) });
        let s = Stream::new();
        spread(jobs.len(), threads, 9 << 20, &|i, stage, buf| run(g, &jobs[i], buf, stage, &s, embed as *mut u8))?;
        let eps = match g.meta.get("nemochonk.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        let ctx = g.int("nemochonk.context_length").unwrap_or(1 << 20) as usize;
        Ok(Model { blocks, head, head_read, embed_dev, store: Store::none(), names, eps, ctx })
    }
    /// Loads every expert to its home: the ones of `on_helper` to the helper's slots, which begin at `slots`, the others to RAM.
    pub fn load_experts(&mut self, g: &Gguf, threads: usize, on_helper: &[usize], slots: Ptr) -> Result<(), String> {
        self.store = Store::new(SLOT, MOE * EXPERTS, on_helper)?;
        const TOGETHER: usize = 4; // experts read at once
        let to: Option<Vec<Stream>> = (!on_helper.is_empty()).then(|| hip::with(hip::HELPER, || (0..2).map(|_| Stream::new()).collect()));
        let me = &*self;
        spread(MOE * EXPERTS / TOGETHER, threads, TOGETHER * SLOT, &|i, stage, buf| {
            let (mi, e0) = (i * TOGETHER / EXPERTS, i * TOGETHER % EXPERTS);
            for which in 0..2 { me.read_part(g, mi, e0, TOGETHER, which, stage, buf)?; }
            for k in 0..TOGETHER {
                let (id, from) = (mi * EXPERTS + e0 + k, unsafe { stage.add(k * SLOT) });
                me.store.set_sum(id, from);
                match me.store.home(id) {
                    Home::Ram(_) => unsafe { std::ptr::copy_nonoverlapping(from, me.store.at(id), SLOT) },
                    Home::Helper(s) => hip::with(hip::HELPER, || to.as_ref().unwrap()[i % 2].copy_h2d(slots + (s * SLOT) as Ptr, from, SLOT)),
                }
            }
            if let Some(to) = &to { hip::with(hip::HELPER, || to[i % 2].sync()); }
            Ok(())
        })
    }
    /// Reads part `which` (0: first layer, 1: second) of `n` experts from `e0` on, each into its SLOT bytes of `to`.
    fn read_part(&self, g: &Gguf, mi: usize, e0: usize, n: usize, which: usize, to: *mut u8, buf: &mut Aligned) -> Result<(), String> {
        let d = g.read(g.tensor(&self.names[mi * 2 + which])?, e0 * L * I, n * L * I, buf)?;
        for (k, src) in d.chunks_exact(W_NIB + W_SCL).enumerate() {
            let dst = unsafe { to.add(k * SLOT + which * (W_NIB + W_SCL)) };
            unsafe { if which == 1 { pack2(src.as_ptr(), dst, 0..PIECES) } else { pack1(src, dst) } }
        }
        Ok(())
    }
    /// Reads one expert from the file again, to `to`.
    pub fn read_again(&self, g: &Gguf, id: usize, to: *mut u8) -> Result<(), String> {
        let mut buf = Aligned::new();
        for which in 0..2 { self.read_part(g, id / EXPERTS, id % EXPERTS, 1, which, to, &mut buf)?; }
        if self.store.same(id, to) { Ok(()) } else { Err(format!("expert {id} reads differently from the file every time: the drive or the RAM is faulty")) }
    }
}

/// 32 numbers in Q8_0: the unit as F16, and how many of it each number is. Counted in the unit after its rounding, because that is the one the card multiplies with.
fn eight_bits(v: &[f32]) -> (u16, [i8; 32]) {
    let unit = f32_to_f16(v.iter().map(|x| x.abs()).fold(0.0, f32::max) / 127.0);
    if unit == 0 { return (0, [0; 32]); }
    let per = 1.0 / gguf::f16_to_f32(unit);
    (unit, std::array::from_fn(|i| (v[i] * per).round().clamp(-127.0, 127.0) as i8))
}
/// Hands `put` the bytes `d` of a tensor in F32, F16 or BF16 as Q8_0, block by block: number of the block, unit, numbers.
fn as_eight(ty: u32, d: &[u8], mut put: impl FnMut(usize, [u8; 2], [i8; 32])) {
    let mut b = 0;
    for d in d.chunks(8192) { // in small parts, so that no thread needs RAM for all of them
        for v in gguf::numbers(ty, d).expect("checked when the jobs were made").chunks_exact(32) {
            let (unit, q) = eight_bits(v);
            put(b, unit.to_le_bytes(), q);
            b += 1;
        }
    }
}

fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, embed: *mut u8) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to, at } => {
            let (t, k) = (g.tensor(name)?, to.k);
            let (n, first) = (rows * k, at * k);
            let d = g.read(t, from * k, n, buf)?;
            let units = unsafe { stage.add(n) }; // behind the numbers
            let put = |b: usize, unit: *const u8, q: *const u8| unsafe {
                std::ptr::copy_nonoverlapping(q, stage.add(32 * b), 32);
                std::ptr::copy_nonoverlapping(unit, units.add(2 * b), 2);
            };
            if t.ty == gguf::Q8_0 { for (b, x) in d.chunks_exact(34).enumerate() { put(b, x.as_ptr(), x[2..].as_ptr()); } }
            else { as_eight(t.ty, d, |b, unit, q| put(b, unit.as_ptr(), q.as_ptr() as _)); }
            s.copy_h2d(to.w + first as Ptr, stage, n);
            s.copy_h2d(to.s + (first / 16) as Ptr, units, n / 16);
            s.sync();
        }
        Job::Embed { from, rows } => {
            let t = g.tensor("token_embd.weight")?;
            let d = g.read(t, from * H, rows * H, buf)?;
            let to = unsafe { embed.add(from * (H / 32 * 34)) }; // in RAM as Q8_0 has it in a file: unit, numbers, unit, numbers
            if t.ty == gguf::Q8_0 { unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), to, d.len()) } }
            else {
                as_eight(t.ty, d, |b, unit, q| unsafe {
                    std::ptr::copy_nonoverlapping(unit.as_ptr(), to.add(34 * b), 2);
                    std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, to.add(34 * b + 2), 32);
                });
            }
        }
    }
    Ok(())
}

/// W1: the scales go behind all the weights.
unsafe fn pack1(src: &[u8], dst: *mut u8) {
    for (b, x) in src.chunks_exact(17).enumerate() {
        *dst.add(W_NIB + b) = x[0];
        std::ptr::copy_nonoverlapping(x.as_ptr().add(1), dst.add(b * 16), 16);
    }
}

/// F32 values as Q8_0, the numbers and the units apart.
fn q8_0(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let (mut q, mut d) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len() / 32 * 2));
    for c in x.chunks_exact(32) {
        let (s, v) = eight_bits(c);
        d.extend(s.to_le_bytes());
        q.extend(v.map(|x| x as u8));
    }
    (q, d)
}

#[cfg(test)]
mod tests {
    use super::{as_eight, q8_0};
    use crate::gguf;

    #[test]
    fn f32_becomes_q8_0_blocks() {
        let mut x = vec![0.0f32; 64];
        x[0] = 1.0; x[1] = -2.0; x[2] = 0.5;
        let (q, d) = q8_0(&x);
        assert_eq!(q.len(), 64);
        assert_eq!(d.len(), 4); // two blocks, one f16 scale each
        let s = gguf::f16_to_f32(u16::from_le_bytes([d[0], d[1]]));
        assert!((s - 2.0 / 127.0).abs() < 0.001, "scale {s}");
        assert_eq!(q[1], (-127i8) as u8); // -2 rides the clamp: 2 is the block amax
        assert_eq!(q[3], 0);
        for (i, v) in x.iter().enumerate() {
            let back = (q[i] as i8) as f32 * s;
            assert!((back - *v).abs() <= s / 2.0 + 1e-6, "{i}: {v} -> {back}");
        }
        assert_eq!(&d[2..], &[0, 0]); // the all-zero block keeps a zero scale
        assert!(q[32..].iter().all(|&b| b == 0));
    }

    /// What the loader makes of a BF16, F16 or F32 tensor's bytes is what q8_0 makes of the same values.
    #[test]
    fn dense_weights_become_q8_0_however_they_are_stored() {
        // 8 significant digits, so that BF16, F16 and F32 all hold them exactly; the third block is zero
        let x: Vec<f32> = (0..96).map(|i| if i >= 64 { 0.0 } else { ((i * 37 % 255) as f32 - 127.0) / 256.0 }).collect();
        let bf16: Vec<u8> = x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let f16: Vec<u8> = x.iter().flat_map(|v| gguf::f32_to_f16(*v).to_le_bytes()).collect();
        let f32s: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (q, d) = q8_0(&x);
        for (ty, bytes) in [(gguf::BF16, bf16), (gguf::F16, f16), (gguf::F32, f32s)] {
            assert_eq!(gguf::numbers(ty, &bytes).unwrap(), x, "type {ty}");
            let (mut units, mut all) = (vec![], vec![]);
            as_eight(ty, &bytes, |b, unit, v| { assert_eq!(b * 32, all.len()); units.extend(unit); all.extend(v.map(|x| x as u8)); });
            assert_eq!((&all, &units), (&q, &d), "type {ty}");
        }
    }
}
