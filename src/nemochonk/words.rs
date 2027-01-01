// From the last hidden states of a pass to its next words, in kernels/sample.h. Nearly all of the work is one matrix, 262,144 words times 3072, and
// the helper card has nothing to do at that time: so it calculates the scores of the last words while the main card does the others. Its link is
// slow, and scores are 1 MB a token. So each card looks for the best of its own words, and the main card gets those and the sums it needs of the rest.
use super::main_card::{groups, kernels, p, per_tokens, rows, Manner, Post, VT};
use super::model::{Mat, H, VOCAB};
use crate::hip::{self, Kernel, Module, Ptr, Stream, HELPER};
use crate::mem::Vram;
use std::sync::atomic::AtomicUsize;

/// The words in `GROUPS` parts of 4096. As many of them, the last ones, lie on the helper card, too.
const GROUPS: usize = 64;
pub const FAR: usize = 30;
/// How many of them it calculates: the most was the best, see DESIGN.md. `lab` can change it.
pub static SHARE: AtomicUsize = AtomicUsize::new(30);
pub const EACH: usize = VOCAB / GROUPS;
const BEST: usize = 2048; // CAND in sample.h

#[repr(C)] #[derive(Clone, Copy)] struct HeadA { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32, stride: i32, out: Ptr, seq: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct StateA { from: Ptr, x: Ptr, trouble: Ptr, seq: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Adjust { logits: Ptr, list: Ptr, n: [i32; VT], rep: [f32; VT], from: u32, to: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct SampleA {
    logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, hope: Ptr, first: Manner, second: Manner, n0: i32, seq: u32, u: [f32; VT],
    tops: Ptr, kept: Ptr, mine: Ptr, theirs: Ptr, found: Ptr, trouble: Ptr, g0: i32, g1: i32,
}
/// What the cards leave for each other in RAM, per token: State, Peak and Found in the kernels.
pub const SENT: usize = 128 + H * 4;
pub const PEAK: usize = 64;
pub const FOUND: usize = 128 + 128 * 16 + BEST * 8;
kernels! { Kernels: s_adjust s_max s_gum s_sum s_pick h_state h_found }
per_tokens! { Batched: d_head }

/// What both cards have to know about a pass whose words are to be drawn.
#[derive(Clone, Copy)]
pub struct Draw {
    /// tokens, of which the first `n0` are drawn in the first manner
    pub n: usize, pub n0: usize, pub manner: [Manner; 2], pub us: [f32; VT],
    /// per token, how many entries of `post.adjust` count, and the divisor for repeated tokens
    pub adjust: [(usize, f32); VT],
    pub step: u64,
    /// parts of the words on the helper card, up to FAR; 0: the main card does all alone
    pub far: usize,
}
impl Draw { fn seq(&self) -> u32 { self.step as u32 + 1 } }

/// One card's share: the matrix from the row of word `from` on, and memory for the scores of all words.
pub struct Words { k: Kernels, kt: Batched, pub head: Mat, from: usize, x: Ptr, pub scores: Ptr, red: Ptr, list: Ptr, tops: Ptr, kept: Ptr, token: Ptr }
impl Words {
    /// `x`: the last hidden states; `head`: the rows from word `from` on.
    pub fn new(m: &Module, v: &mut Vram, head: Mat, from: usize, x: Ptr) -> Words {
        let mut f = |n: usize| v.get(n);
        Words { k: Kernels::new(m), kt: Batched::new(m), head, from, x, scores: f(VT * VOCAB * 4), red: f(VT * 2048), list: f(VT * BEST * 4), tops: f(VT * VOCAB / 16 * 4), kept: f(VT * 4), token: f(VT * 4) }
    }
    pub fn other_kernels(&mut self, m: &Module) { (self.k, self.kt) = (Kernels::new(m), Batched::new(m)); }
    /// The scores of words `from` .. `to`. `out`: where the states go for the other card.
    fn multiply(&self, s: &Stream, n: usize, to: usize, out: Ptr, seq: u32) {
        let m = &self.head;
        let more = if out != 0 { n as u32 } else { 0 };
        s.launch(self.kt.d_head[n - 1], (more + groups(to - self.from, rows(n, H)), 1), 96, &HeadA { w: m.w, s: m.s, x: self.x, y: self.scores + (self.from * 4) as Ptr, rows: (to - self.from) as i32, stride: VOCAB as i32, out, seq });
    }
    /// All words by this card, without anything after it.
    pub fn alone(&self, s: &Stream, n: usize) { self.multiply(s, n, VOCAB, 0, 0); }
    pub fn head(&self, s: &Stream, post: &Post, d: &Draw) { self.multiply(s, d.n, VOCAB - d.far * EACH, if d.far > 0 { post.state_at() } else { 0 }, d.seq()); }
    fn args(&self, post: &Post, d: &Draw, g: std::ops::Range<usize>, me: usize) -> SampleA {
        let shared = d.far > 0;
        SampleA {
            logits: self.scores, red: self.red, list: self.list, token: self.token, out: p(post.out(0) as *const _ as usize), hope: p(post.hope(0) as *const _ as usize), first: d.manner[0], second: d.manner[1], n0: d.n0 as i32, seq: d.seq(), u: d.us,
            tops: self.tops, kept: self.kept, mine: post.peak_at(me), theirs: if shared { post.peak_at(1 - me) } else { 0 }, found: if shared { post.found_at() } else { 0 }, trouble: post.trouble_at(), g0: g.start as i32, g1: g.end as i32,
        }
    }
    /// Penalties, then sums, and lists of the words that may be drawn.
    fn look(&self, s: &Stream, post: &Post, d: &Draw, a: &SampleA) {
        let (k, tn, g) = (&self.k, d.n as u32, (a.g1 - a.g0) as u32);
        let most = d.adjust.iter().map(|x| x.0).max().unwrap();
        if most > 0 { s.launch(k.s_adjust, (groups(most, 64), tn), 64, &Adjust { logits: self.scores, list: p(post.adjust(0).as_ptr() as usize), n: d.adjust.map(|x| x.0 as i32), rep: d.adjust.map(|x| x.1), from: a.g0 as u32 * EACH as u32, to: a.g1 as u32 * EACH as u32 }); }
        let any = |mode: i32| d.n0 > 0 && d.manner[0].mode == mode || d.n0 < d.n && d.manner[1].mode == mode;
        s.launch(k.s_max, (g, tn), 256, a);
        if any(0) { s.launch(k.s_sum, (g + 1, tn), 256, a); }
        if any(2) { s.launch(k.s_gum, (g, tn), 256, a); }
    }
    /// The main card, after `head`: draws a successor for each token. `post.hope` says what was guessed. The words arrive in `post.out`.
    pub fn draw(&self, s: &Stream, post: &Post, d: &Draw) {
        let a = self.args(post, d, 0..GROUPS - d.far, 0);
        self.look(s, post, d, &a);
        s.launch(self.k.s_pick, (1, d.n as u32), 256, &a);
    }
    /// The helper card's share. `given`: the scores are there already, for tests.
    pub fn help(&self, s: &Stream, post: &Post, d: &Draw, given: bool) {
        if d.far == 0 { return; }
        let g0 = GROUPS - d.far;
        // what lies on this card begins with the largest share
        let w = Words { head: Mat { w: self.head.w + ((g0 * EACH - self.from) * H) as Ptr, s: self.head.s + ((g0 * EACH - self.from) * H / 16) as Ptr, ..self.head }, from: g0 * EACH, ..*self };
        if !given {
            s.launch(self.k.h_state, (d.n as u32, 1), 96, &StateA { from: post.state_at(), x: self.x, trouble: post.trouble_at(), seq: d.seq() });
            w.multiply(s, d.n, VOCAB, 0, 0);
        }
        let a = self.args(post, d, g0..GROUPS, 1);
        self.look(s, post, d, &a);
        s.launch(self.k.h_found, (1, d.n as u32), 256, &a);
        s.hand_over();
    }
    /// For tests and for words that are drawn by hand: the scores of token `t`, those from word `from` on.
    pub fn read(&self, s: &Stream, t: usize, from: usize, to: &mut [f32]) {
        s.sync(); // a copy queued right after an event can overtake the kernels before it
        s.copy_d2h(to.as_mut_ptr() as _, self.scores + ((t * VOCAB + from) * 4) as Ptr, to.len() * 4);
        s.sync();
    }
    /// For tests: rows of scores to draw from.
    pub fn write(&self, s: &Stream, v: &[f32]) { s.sync(); s.copy_h2d(self.scores, v.as_ptr() as _, v.len() * 4); s.sync(); }
}

/// The last rows of the matrix, from the main card (stream `main`, whose card is the current one) to the helper (stream `s`). On the way they lie in
/// RAM, and the PC this was written on has a bad memory cell: so they come back through other memory and are compared.
pub fn bring(main: &Stream, all: &Mat, s: &Stream, to: &Mat) -> Result<(), String> {
    const STEP: usize = 32 << 20;
    let first = all.n - to.n;
    let (w, sc) = ((all.w + (first * H) as Ptr, to.w, to.n * H), (all.s + (first * H / 16) as Ptr, to.s, to.n * H / 16));
    for (from, to, bytes) in [w, sc] {
        for at in (0..bytes).step_by(STEP) {
            let (n, from, to) = (STEP.min(bytes - at), from + at as Ptr, to + at as Ptr);
            let mut kept = vec![]; // memory that was in use when something went wrong is not used again
            loop {
                let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
                main.copy_d2h(a.as_mut_ptr(), from, n);
                main.copy_d2h(b.as_mut_ptr(), from, n);
                main.sync();
                let same = a == b && hip::with(HELPER, || {
                    s.copy_h2d(to, a.as_ptr(), n);
                    s.sync();
                    a.fill(0);
                    s.copy_d2h(a.as_mut_ptr(), to, n);
                    s.sync();
                    a == b
                });
                if same { break; }
                eprintln!("  the words' matrix did not reach the helper card as it was; once more through other memory");
                kept.push((a, b));
                if kept.len() == 4 { return Err("the words' matrix does not reach the helper card as it is".into()); }
            }
        }
    }
    Ok(())
}
