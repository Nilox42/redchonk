// An engine without a model, to test everything around it: each step reads a chunk of every new prompt and writes one token of every
// answer, taken from a script.
use crate::run::{Ask, End, Engine, Stats, Totals, Why};
use crate::tok::EOS;
use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant};

/// The tokens to write (then the end token, again and again), and why the answer fails after them, if it does.
pub type Script = Box<dyn FnMut(&Ask) -> (Vec<u32>, Option<String>) + Send>;
#[derive(Default)]
struct Slot { held: Vec<u32>, work: Option<Work> }
struct Work { ask: Ask, text: Vec<u32>, fails: Option<String>, cached: usize, read: usize, begun: Instant, first: Instant, end: End }
pub struct Fake { slots: Vec<Slot>, ctx: usize, chunk: usize, pace: Duration, script: Script, stats: (Stats, Totals), /// as with two cards
    pub helped: bool }

impl Fake {
    /// `pace`: how long a step takes.
    pub fn new(slots: usize, ctx: usize, chunk: usize, pace: Duration, script: Script) -> Fake { Fake { slots: (0..slots).map(|_| Slot::default()).collect(), ctx, chunk, pace, script, stats: Default::default(), helped: true } }
}

impl Slot {
    /// Returns why the answer is over, if it is.
    fn step(&mut self, chunk: usize, ctx: usize, helped: bool, all: &mut (Stats, Totals)) -> Option<Why> {
        let w = self.work.as_mut()?;
        if w.ask.cancel.load(SeqCst) { return Some(Why::Cancelled); }
        if w.read < w.ask.ids.len() {
            w.read = (w.read + chunk).min(w.ask.ids.len());
            self.held = w.ask.ids[..w.read].to_vec();
            if w.read == w.ask.ids.len() { w.ask.to.read(w.cached, w.begun.elapsed().as_secs_f64() * 1e3, None); }
            return None;
        }
        let n = w.end.written;
        if n >= w.text.len() { if let Some(x) = w.fails.take() { return Some(Why::Failed(x)); } }
        let mut t = w.text.get(n).copied().unwrap_or(EOS);
        if let Some(r) = &mut w.ask.rules {
            if !r.allows(t) { w.end.redrawn += 1; t = (0..).find(|&t| r.allows(t)).unwrap(); }
            r.take(t);
        }
        if n == 0 { w.first = Instant::now(); }
        // ten experts per token: seven on the main card, two on the helper, one on the processor
        for s in [&mut w.end.stats, &mut all.0] { s.passes += 1; s.lookups += 10; s.helper += if helped { 2 } else { 0 }; s.cold += 1; s.guesses += 2; s.right += 1; }
        for g in 0..2 { all.1.places[g][0] += 1; }
        all.1.places[0][1] += 1;
        all.1.swaps += 3;
        for (n, x) in all.1.links.iter_mut().flatten().zip([1000, 2000, 300, 400]) { *n += x; }
        w.end.written += 1;
        w.end.write_ms = w.first.elapsed().as_secs_f64() * 1e3;
        self.held.push(t);
        if !w.ask.to.token(t) { return Some(Why::Told); }
        (w.end.written >= w.ask.max || self.held.len() >= ctx).then_some(Why::Length)
    }
}

impl Engine for Fake {
    fn slots(&self) -> usize { self.slots.len() }
    fn busy(&self) -> usize { self.slots.iter().filter(|s| s.work.is_some()).count() }
    fn begin(&mut self, a: Ask) {
        let known = |s: &Slot| s.held.iter().zip(&a.ids).take_while(|(x, y)| x == y).count().min(a.ids.len() - 1);
        let s = self.slots.iter_mut().rev().filter(|s| s.work.is_none()).max_by_key(|s| known(s)).expect("begin while every slot is busy");
        let (cached, now, (text, fails)) = (known(s), Instant::now(), (self.script)(&a));
        s.work = Some(Work { text, fails, cached, read: cached, begun: now, first: now, end: End { why: Why::Told, written: 0, write_ms: 0.0, stats: Stats::default(), redrawn: 0 }, ask: a });
    }
    fn step(&mut self) {
        std::thread::sleep(self.pace);
        for s in &mut self.slots {
            if let Some(why) = s.step(self.chunk, self.ctx, self.helped, &mut self.stats) { let w = s.work.take().unwrap(); w.ask.to.done(End { why, ..w.end }); }
        }
    }
    fn set_usual(&mut self, _: std::ops::Range<u32>) {}
    fn max_ctx(&self) -> usize { self.ctx }
    fn sees(&self) -> bool { true }
    fn stats(&self) -> (Stats, Totals) { self.stats }
    fn experts(&self) -> (usize, usize, usize) { (5000, if self.helped { 3000 } else { 0 }, 14336) }
}
