// The helper card: experts that live there and are computed there. Its link is slow (1.6 GB/s each way), so only their inputs and the sums
// of their outputs cross it: 3 KB each way per token and layer. At the end of a pass it also calculates a share of the words' scores, see words.rs.
use super::experts::{I, L, SLOT};
use super::main_card::{kernels, per_tokens, seq_of, Copy4k, ExpertA, FfnA, Flag, Post, Sign, Wait, CHUNK, KX, LANES, LIST, TASKS, VT};
use super::model::{Mat, H, MOE, VOCAB};
use super::words::{self, Draw, Words, FAR};
use crate::hip::{self, Kernel, Module, Ptr, Stream, HELPER};
use crate::mem::Vram;

#[repr(C)] #[derive(Clone, Copy)] struct Take { mail: Ptr, route: Ptr, lat: Ptr, trouble: Ptr, seq: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Sum { route: Ptr, part: Ptr, out: Ptr, flag: Ptr, seq: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PSum { wts: Ptr, on: Ptr, part: Ptr, out: Ptr }
kernels! { Kernels: h_take h_ffn2 h_sum h_psum p_expert1 p_expert2 d_copy d_flag d_wait }
per_tokens! { Batched: h_ffn1 }

pub struct Helper {
    pub s: Stream, /// inputs of prompts on their way in, sums on their way out, both while the card calculates
    into: Stream, out: Stream,
    post: Post, k: Kernels, kt: Batched,
    pub arena: Ptr, pub slots: usize, pub words: Words,
    route: Ptr, lat: Ptr, mid: Ptr, part: Ptr,
    p_inter: Ptr, p_part: Ptr, lanes: [Lane; LANES],
}
#[derive(Clone, Copy)]
struct Lane { lat: Ptr, out: Ptr, groups: Ptr, tasks: Ptr, on: Ptr, wts: Ptr }
unsafe impl Send for Helper {}
unsafe impl Sync for Helper {}

impl Helper {
    /// Takes all of the card but `reserve` bytes; at most `most` experts. `main`, `head`: where the words' matrix is on the main card, in tiles.
    pub fn new(post: Post, reserve: usize, most: usize, main: &Stream, head: &Mat) -> Result<Helper, String> {
        let h = hip::with(HELPER, || -> Result<Helper, String> {
            let module = Module::load(hip::nemochonk())?;
            let (k, kt) = (Kernels::new(&module), Batched::new(&module));
            let (s, into, out, mut v) = (Stream::new(), Stream::new(), Stream::new(), Vram::default());
            let mut f = |n: usize| v.get(n);
            let (v_x, route, lat, mid, part) = (f(VT * H * 4), f(VT * 128), f(VT * L * 4), f(VT * KX * I * 4), f(VT * KX * L * 4));
            let (p_inter, p_part) = (f(TASKS * I * 2), f(CHUNK * KX * L * 4));
            let lanes = std::array::from_fn(|_| Lane { lat: f(CHUNK * L * 2), out: f(CHUNK * L * 4), groups: f(LIST), tasks: f(CHUNK * KX * 4 + 4096), on: f(CHUNK * KX + 4096), wts: f(CHUNK * KX * 4 + 4096) });
            let n = FAR * words::EACH;
            let w = hip::try_malloc(n * H / 16 * 17).map_err(|e| format!("{e}: the words' matrix on the helper card"))?;
            let words = Words::new(&module, &mut v, Mat { w, s: w + (n * H) as Ptr, k: H, n }, VOCAB - n, v_x);
            std::mem::forget(module);
            let slots = (hip::mem_info().0.saturating_sub(reserve) / SLOT).min(most);
            if slots == 0 { return Err("the helper card has no room for experts: is another program using it?".into()); }
            let arena = hip::try_malloc(slots * SLOT).map_err(|e| format!("{e}: {slots} experts on the helper card"))?;
            Ok(Helper { s, into, out, post, k, kt, arena, slots, words, route, lat, mid, part, p_inter, p_part, lanes })
        })?;
        words::bring(main, head, &h.s, &h.words.head)?;
        Ok(h)
    }
    /// For experiments: kernels from another code object with the same names and arguments.
    pub fn other_kernels(&mut self, code: &[u8]) -> Result<(), String> {
        let module = hip::with(HELPER, || Module::load(code))?;
        (self.k, self.kt) = (Kernels::new(&module), Batched::new(&module));
        self.words.other_kernels(&module);
        std::mem::forget(module);
        Ok(())
    }
    pub fn slot(&self, s: usize) -> Ptr { self.arena + (s * SLOT) as Ptr }

    /// Queues this card's part of a pass over `n` tokens, which begins when the main card's first mail arrives.
    pub fn pass(&self, step: u64, n: usize) {
        let (s, k, tn) = (&self.s, &self.k, n as u32);
        for mi in 0..MOE {
            let seq = seq_of(step, mi);
            let f = FfnA { arena: self.arena, route: self.route, ex: self.lat, ey: self.mid };
            s.launch(k.h_take, (tn, 1), 32, &Take { mail: self.post.mail_at(mi, 0) as Ptr, route: self.route, lat: self.lat, trouble: self.post.trouble_at(), seq });
            s.launch(self.kt.h_ffn1[n - 1], (tn * 80, 1), 256, &f);
            s.launch(k.h_ffn2, (tn * 60, 1), 128, &FfnA { ex: self.mid, ey: self.part, ..f });
            s.launch(k.h_sum, (tn, 1), 256, &Sum { route: self.route, part: self.part, out: self.post.far_at(mi) as Ptr, flag: self.post.far_flag_at(mi) as Ptr, seq });
            if matches!(mi, 0 | 3 | 10) { s.hand_over(); }
        }
        s.hand_over();
    }
    /// This card's share of drawing the words after that pass.
    pub fn draw(&self, d: &Draw) { self.words.help(&self.s, &self.post, d, false); }
    /// This card's part of a layer of a prompt chunk of `t` tokens: `n` groups from the lane's desk, in `batches` (groups, first task), with
    /// `tasks` tasks. The inputs are in RAM by now. The sums go to the desk's `far`, then the lane's Sign::Far gets `seq`.
    /// The link is slow but goes both ways at once: inputs come in while the chunk before is calculated, and its sums go out meanwhile.
    pub fn chunk(&self, lane: usize, t: usize, n: usize, tasks: usize, batches: &[(std::ops::Range<usize>, usize)], seq: u32) {
        let (s, k, q, l) = (&self.s, &self.k, &self.post.desks[lane], &self.lanes[lane]);
        let signal = |s: &Stream, x: Sign| s.launch(k.d_flag, (1, 1), 1, &Flag { flag: self.post.sign_at(x), v: seq });
        let wait = |s: &Stream, x: Sign| s.launch(k.d_wait, (1, 1), 1, &Wait { flag: self.post.sign_at(x), trouble: self.post.trouble_at(), seq, who: 5 });
        self.into.copy_h2d(l.lat, q.lat as *const u8, t * L * 2);
        signal(&self.into, Sign::There(lane));
        self.into.hand_over();
        for (dst, src, bytes) in [(l.groups, q.groups[1], n * 16), (l.tasks, q.tasks[1], tasks * 4), (l.on, q.on, t * KX), (l.wts, q.wts, t * KX * 4)] {
            s.launch(k.d_copy, (bytes.div_ceil(4096) as u32, 1), 256, &Copy4k { dst, src: src as Ptr });
        }
        wait(s, Sign::There(lane));
        for (g, t0) in batches {
            let a = ExpertA { groups: l.groups + (g.start * 16) as Ptr, tasks: l.tasks + (t0 * 4) as Ptr, lat: l.lat, inter: self.p_inter, part: self.p_part };
            s.launch(k.p_expert1, (16, g.len() as u32), 128, &a);
            s.launch(k.p_expert2, (3, g.len() as u32), 128, &a);
        }
        s.launch(k.h_psum, (t as u32, 1), 256, &PSum { wts: l.wts, on: l.on, part: self.p_part, out: l.out });
        signal(s, Sign::Summed(lane));
        s.hand_over();
        wait(&self.out, Sign::Summed(lane));
        self.out.copy_d2h(q.far as *mut u8, l.out, t * L * 4);
        signal(&self.out, Sign::Far(lane));
        self.out.hand_over();
    }
    /// Until everything that is queued has run.
    pub fn sync(&self) { for s in [&self.into, &self.s, &self.out] { s.sync(); } }
}
