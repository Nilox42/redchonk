// What the engine works out about a chat's text on the processor: tokens that earlier text suggests, repetition penalties, and drawing a
// token by hand where the card cannot.
use crate::nemochonk::model::VOCAB;
use crate::run::{Penalty, Sampling};
use std::collections::HashMap;

/// What the penalties count. Control tokens are exempt: an answer must be able to end.
pub struct Repeats { p: Penalty, usual: std::ops::Range<u32>, text: Vec<u32>, near: HashMap<u32, u32>, said: HashMap<u32, u32> }
impl Repeats {
    pub fn new(p: Penalty, usual: std::ops::Range<u32>, text: Vec<u32>) -> Option<Repeats> {
        if p.repeat == 1.0 && p.frequency == 0.0 && p.presence == 0.0 { return None; }
        let mut r = Repeats { p, usual, near: HashMap::new(), said: HashMap::new(), text };
        for i in r.text.len().saturating_sub(p.window)..r.text.len() { *r.near.entry(r.text[i]).or_insert(0) += 1; }
        Some(r)
    }
    fn less(m: &mut HashMap<u32, u32>, t: u32) { if let Some(n) = m.get_mut(&t) { *n -= 1; if *n == 0 { m.remove(&t); } } }
    pub fn push(&mut self, t: u32) {
        self.text.push(t);
        *self.said.entry(t).or_insert(0) += 1;
        *self.near.entry(t).or_insert(0) += 1;
        if self.text.len() > self.p.window { Self::less(&mut self.near, self.text[self.text.len() - 1 - self.p.window]); }
    }
    pub fn pop(&mut self) {
        let t = self.text.pop().unwrap();
        Self::less(&mut self.said, t);
        Self::less(&mut self.near, t);
        if self.text.len() >= self.p.window { *self.near.entry(self.text[self.text.len() - self.p.window]).or_insert(0) += 1; }
    }
    /// Entries for the kernel s_adjust; every token at most once.
    pub fn list(&self, out: &mut [[u32; 2]]) -> usize {
        let usual = |t: u32| self.usual.contains(&t);
        let less = |n: u32| self.p.frequency * n as f32 + self.p.presence;
        let said = self.said.iter().filter(|x| usual(*x.0)).map(|(&t, &n)| [t | if self.p.repeat != 1.0 && self.near.contains_key(&t) { 1 << 31 } else { 0 }, less(n).to_bits()]);
        let near = self.near.keys().filter(|t| self.p.repeat != 1.0 && usual(**t) && !self.said.contains_key(t)).map(|&t| [t | 1 << 31, 0]);
        let mut n = 0;
        for (o, e) in out.iter_mut().zip(said.chain(near)) { *o = e; n += 1; }
        n
    }
}

/// Sampling on the CPU from full logits: for nuclei wider than 2048 tokens and for answers with rules.
pub fn pick(lg: &[f32], sp: &Sampling, u: f32) -> u32 {
    let m = lg.iter().copied().fold(f32::MIN, f32::max);
    if sp.temp <= 0.0 { return lg.iter().position(|&x| x == m).unwrap_or(0) as u32; }
    let mut v: Vec<(f32, u32)> = lg.iter().enumerate().filter(|x| *x.1 > f32::NEG_INFINITY).map(|(i, &x)| (((x - m) / sp.temp).exp(), i as u32)).collect();
    // every logit NaN or -inf: a wrong computation upstream of here; say so instead of taking the whole server down
    if v.is_empty() { eprintln!("pick: no token has a finite score (NaN logits?); taking the first one"); return 0; }
    v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let z: f64 = v.iter().map(|x| x.0 as f64).sum();
    let mut cum = 0f64;
    let mut n = 0;
    while n < v.len() && v[n].0 >= sp.min_p && !(sp.top_k > 0 && n >= sp.top_k as usize) { cum += v[n].0 as f64; n += 1; if cum >= sp.top_p as f64 * z { break; } }
    let mut r = u as f64 * cum;
    for x in &v[..n.max(1)] { r -= x.0 as f64; if r < 0.0 { return x.1; } }
    v[n.max(1) - 1].1
}

/// A random number for every position, so that the text does not depend on how it was cut into passes.
pub fn uniform(seed: u64, pos: usize) -> f32 {
    let mut x = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((pos as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((x ^ (x >> 31)) >> 40) as f32 + 0.5) / 16777216.0
}

// ---------------------------------------------------------------- guesses that are drawn
// With a guess that is simply the likeliest token, the word that is drawn must happen to be the same. Rejection sampling gets more guesses
// through: the guess g is drawn from the draft model's chances q, and counts with the chance p(g) / q(g), at most 1, where p are the model's own.
// If it does not count, the word is drawn from max(0, p - q). Every token then comes with exactly the chance p, as if there were no draft model.
//
// A guess need not be drawn: the likeliest token is one drawn with the chance 1, and the same rule holds for it. At every place the engine takes the
// kind that has counted more often where the draft model was as sure as here (`trust` in engine.rs). Measured, that is no better than always drawing.
//
// That holds only if nobody looks at a guess before deciding whether it goes along: `share` may know the chances at a place and the guesses before
// it, not the guess itself nor anything that follows from it. Else those tokens would come more often that make a guess look good.
//
// The words depend on what the draft model thought, so the seed alone does not fix them any more. Requests with a seed (`Sampling::fixed`) and
// those that draw from the whole vocabulary keep the other way.
pub const HOPES: usize = 32;
/// Same layout as in kernels/sample.h. The candidates come best first.
#[repr(C)] #[derive(Clone, Copy)]
pub struct Hope { pub n: u32, pub guess: u32, /// decides whether the guess counts
    pub u: f32, /// 1: the guess was not drawn, it is simply the likeliest
    pub sure: u32, pub ids: [u32; HOPES], pub q: [f32; HOPES] }
/// Seeds of the random numbers for guesses, and for whether they count: apart from those that draw the words.
pub const GUESSING: u64 = 0x5851_F42D_4C95_7F2D;
pub const COUNTING: u64 = 0x1405_7B7E_F767_814F;
impl Hope {
    pub const NONE: Hope = Hope { n: 0, guess: 0, u: 0.0, sure: 0, ids: [u32::MAX; HOPES], q: [0.0; HOPES] };
    /// Draws a guess among the candidates `ids` by the rules for the answer's words: the more alike p and q are, the more guesses count. Or takes
    /// the likeliest, if `likeliest` says so when it hears how likely that is. Also which candidate it is, and the chance of the likeliest one. None if the scores are no numbers.
    pub fn draw(ids: &[u32], scores: &[f32], sp: &Sampling, seed: u64, pos: usize, likeliest: impl Fn(f32) -> bool) -> Option<(Hope, usize, f32)> {
        let m = scores.iter().copied().fold(f32::MIN, f32::max);
        let mut v: Vec<(f32, usize)> = scores.iter().enumerate().map(|(i, &s)| (((s - m) / sp.temp).exp(), i)).collect();
        v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let all: f32 = v.iter().map(|x| x.0).sum();
        if !all.is_finite() || all <= 0.0 { return None; }
        let (mut n, mut cum) = (0, 0.0);
        while n < v.len() && v[n].0 >= sp.min_p && !(sp.top_k > 0 && n >= sp.top_k as usize) { cum += v[n].0; n += 1; if cum >= sp.top_p * all { break; } }
        if n == 0 { (n, cum) = (1, v[0].0); }
        let mut h = Hope { n: n as u32, u: uniform(seed ^ COUNTING, pos), ..Hope::NONE };
        for (k, x) in v[..n].iter().enumerate() { (h.ids[k], h.q[k]) = (ids[x.1], x.0 / cum); }
        h.sure = likeliest(h.q[0]) as u32;
        let (mut r, mut at) = (if h.sure == 1 { 0.0 } else { uniform(seed ^ GUESSING, pos) }, n - 1);
        for (k, q) in h.q[..n].iter().enumerate() { r -= q; if r < 0.0 { at = k; break; } }
        h.guess = h.ids[at];
        Some((h, v[at].1, h.q[0]))
    }
}
/// What the kernel s_pick makes of a hope. `best`: the tokens that may come and their weights; `u` draws among them if the guess does not count.
#[cfg(test)] pub fn settle(best: &[(f32, u32)], h: &Hope, u: f32) -> u32 {
    let cum: f32 = best.iter().map(|x| x.0).sum();
    let q = |t: u32| h.ids[..h.n as usize].iter().position(|&x| x == t).map_or(0.0, |k| if h.sure == 1 { (t == h.guess) as u32 as f32 } else { h.q[k] });
    if h.n > 0 { if let Some(x) = best.iter().find(|x| x.1 == h.guess) { if h.u * q(x.1) * cum < x.0 { return x.1; } } }
    let more = |x: &(f32, u32)| x.0 - q(x.1) * cum;
    let mut r = u * best.iter().map(|x| more(x).max(0.0)).sum::<f32>();
    let mut last = best[0].1;
    for x in best { if more(x) > 0.0 { last = x.1; r -= more(x); if r < 0.0 { break; } } }
    last
}
/// How many of their guesses the chats get into a pass that has room for `room` tokens, `sure` of them certain ones: as many as bring the most tokens
/// per time. `odds`: per chat, how likely each guess is right if those before it are; `pace(n)`: milliseconds from one pass to the next with n
/// tokens. `drawn`: some guesses were drawn. Then every guess is judged in turn and stays once it is in: what is known of later ones follows from its
/// token. They count as likely as this one, for a pass with 5 or 7 tokens costs a little more at once, and only the guesses after that make up for it.
pub fn share(room: usize, sure: usize, odds: &[Vec<f32>], pace: impl Fn(usize) -> f32, drawn: bool) -> Vec<usize> {
    let mut n = vec![0; odds.len()];
    let mut all: Vec<f32> = vec![1.0; odds.len()]; // the chance that a chat gets as far as its next guess
    let mut gain = odds.len() as f32;
    let mut best = (gain / pace(sure), n.clone());
    for rows in sure + 1..=room {
        let Some((c, i)) = (0..odds.len()).filter_map(|i| odds[i].get(n[i]).map(|p| (all[i] * p, i))).max_by(|a, b| a.0.total_cmp(&b.0)) else { break };
        if drawn {
            let (now, odds) = (gain / pace(rows - 1), odds[i][n[i]]);
            let (mut then, mut more) = (gain, c);
            if !(rows..=room).any(|r| { then += more; more *= odds; then / pace(r) > now }) { break; }
        }
        all[i] = c;
        n[i] += 1;
        gain += c;
        let rate = gain / pace(rows);
        if rate > best.0 || drawn { best = (rate, n.clone()); }
    }
    best.1
}

// ---------------------------------------------------------------- guesses from earlier text
/// Text, and where every run of three tokens in it occurred last.
#[derive(Default)]
struct Runs { text: Vec<u32>, head: HashMap<[u32; 3], u32>, prev: Vec<u32> }
impl Runs {
    fn push(&mut self, t: u32) {
        self.text.push(t);
        let n = self.text.len();
        let link = if n >= 3 { self.head.insert([self.text[n - 3], self.text[n - 2], t], n as u32).unwrap_or(0) } else { 0 };
        self.prev.push(link); // end of the previous occurrence of the last three tokens
    }
    /// (end of the place that matches the end of `h` best, its length), beginning at `at`; the longest, then the latest.
    fn best(&self, mut at: usize, h: &[u32]) -> Option<(usize, usize)> {
        let mut best = None;
        for _ in 0..24 {
            if at == 0 { break; }
            let len = (0..at.min(40).min(h.len())).take_while(|&i| self.text[at - 1 - i] == h[h.len() - 1 - i]).count();
            if best.is_none_or(|b: (usize, usize)| len > b.1) { best = Some((at, len)); }
            at = self.prev[at - 1] as usize;
        }
        best
    }
}
impl Runs {
    /// The text is `all` from now on. What is known of it stays if it only got longer, else everything begins anew.
    fn grow(&mut self, all: &[u32]) {
        if !all.starts_with(&self.text) { *self = Runs::default(); }
        for &t in &all[self.text.len()..] { self.push(t); }
    }
}
/// Finds where the last few tokens occurred before and proposes what followed. Free to ask, often right in code, quotes,
/// edits and tables. Keeps track of how often guesses come true, by length of the match, and only proposes those that pay.
/// `said` is the chat, `ready` its files the way the model would write them (source.rs); each has four rates of its own.
#[derive(Default)]
pub struct Lookup { said: Runs, ready: Runs, pub rate: [f32; 8], pub class: usize }
impl Lookup {
    /// The chat's text is this now: what is known of it already stays.
    pub fn follow(&mut self, tokens: &[u32]) {
        self.said.grow(tokens);
        if self.rate[3] == 0.0 { self.rate = [0.35, 0.5, 0.7, 0.85, 0.35, 0.5, 0.7, 0.85]; }
    }
    /// The texts to copy from in the next answer besides the chat itself. No guess goes past the end of one: u32::MAX is no word.
    pub fn sources(&mut self, all: Vec<Vec<u32>>) {
        let all: Vec<u32> = all.into_iter().flat_map(|s| s.into_iter().chain([u32::MAX])).collect();
        self.ready.grow(&all);
    }
    pub fn push(&mut self, t: u32) { self.said.push(t); }
    /// (whether in the prepared text, end of the best earlier match, its length).
    fn find(&self) -> Option<(bool, usize, usize)> {
        let h = &self.said.text;
        let a = self.said.best(*self.said.prev.last()? as usize, h);
        let n = h.len();
        let b = if n >= 3 { self.ready.head.get(&h[n - 3..]).and_then(|&at| self.ready.best(at as usize, h)) } else { None };
        match (a, b) { (Some(a), Some(b)) if a.1 >= b.1 => Some((false, a.0, a.1)), (_, Some(b)) => Some((true, b.0, b.1)), (a, None) => a.map(|a| (false, a.0, a.1)) }
    }
    fn class_of(ready: bool, len: usize) -> usize { ready as usize * 4 + match len { 0..=4 => 0, 5..=8 => 1, 9..=20 => 2, _ => 3 } }
    /// How often the next guess comes true, going by the ones like it before.
    pub fn odds(&self) -> f32 { self.rate[self.class] }
    /// Up to `most` tokens that followed the best earlier match. `class` says which rate applies.
    pub fn guess(&mut self, most: usize) -> Vec<u32> {
        let Some((ready, at, len)) = self.find() else { return vec![] };
        self.class = Self::class_of(ready, len);
        // each further token only as long as the chance that all before it are right pays for its work
        let (mut n, mut all) = (0, self.rate[self.class]);
        while n < most && (n < 3 || all > 0.35) { n += 1; all *= self.rate[self.class]; }
        let from = if ready { &self.ready.text } else { &self.said.text };
        from[at..(at + n).min(from.len())].iter().copied().take_while(|&t| (t as usize) < VOCAB).collect()
    }
    /// `news`: the tokens that really came next.
    pub fn learn(&mut self, guess: &[u32], news: &[u32]) {
        let r = &mut self.rate[self.class];
        for (g, t) in guess.iter().zip(news) { *r += 0.06 * ((g == t) as u32 as f32 - *r); if g != t { break; } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lists(r: &Repeats) -> Vec<[u32; 2]> { let mut v = vec![[0; 2]; 100]; let n = r.list(&mut v); v.truncate(n); v.sort(); v }
    /// Texts of three words from a model of six words, written as the engine does it: guesses from a draft model that is often wrong, as many as pay,
    /// passes, the words that count. Every text must come as often as the model alone would write it.
    #[test] fn guesses_do_not_skew_the_words() {
        const V: usize = 6;
        let table = |s: u64, sharp: f32| -> Vec<Vec<f32>> { (0..V).map(|a| (0..V).map(|b| sharp * uniform(s, a * V + b)).collect()).collect() };
        let (model, own) = (table(1, 4.0), table(2, 3.0));
        let draft: Vec<Vec<f32>> = (0..V).map(|a| (0..V).map(|b| 0.7 * model[a][b] + own[a][b]).collect()).collect(); // scores
        let sp = Sampling { temp: 0.8, top_p: 0.97, min_p: 0.02, top_k: 0, seed: 0, fixed: false, penalty: Penalty::default() };
        let ids: Vec<u32> = (0..V as u32).collect();
        // the words that may follow each, best first, with their weights
        let next: Vec<Vec<(f32, u32)>> = model.iter().map(|r| {
            let m = r.iter().copied().fold(f32::MIN, f32::max);
            let mut v: Vec<(f32, u32)> = r.iter().zip(&ids).map(|(x, &i)| (((x - m) / 0.8).exp(), i)).collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (all, mut cum) = (v.iter().map(|x| x.0).sum::<f32>(), 0.0);
            let n = v.iter().take_while(|x| { let go = cum < 0.97 * all && x.0 >= 0.02; cum += x.0; go }).count();
            v.truncate(n);
            v
        }).collect();
        let runs = 600_000u64;
        let try_all = |drawn: bool| -> (f64, f64, f64) {
            let (mut seen, mut passes, mut words) = (vec![0u32; V * V * V], 0, 0);
            for run in 0..runs {
                let seed = run.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 99;
                let mut text = vec![0u32];
                while text.len() < 4 {
                    let pos = text.len() - 1;
                    let (mut line, mut odds, mut before) = (vec![], vec![], text[pos] as usize);
                    for p in 0..5 {
                        let (h, which, sure) = Hope::draw(&ids, &draft[before], &sp, seed, pos + p, |sure| sure > 0.6).unwrap();
                        line.push(h);
                        // the wrong way looks at the guess: whether it is the likeliest one
                        odds.push(if drawn { sure } else if h.guess == h.ids[0] { 0.95 } else { 0.05 });
                        before = which;
                    }
                    let n = share(6, 1, &[odds], |n| 5.0 + 1.2 * n as f32 + if n > 3 { 1.0 } else { 0.0 }, true)[0];
                    passes += 1;
                    for r in 0..=n {
                        let hope = if r < n { line[r] } else { Hope::NONE };
                        let t = settle(&next[*text.last().unwrap() as usize], &hope, uniform(seed, pos + r));
                        text.push(t);
                        words += 1;
                        if r == n || t != hope.guess { break; }
                    }
                }
                seen[text[1] as usize * V * V + text[2] as usize * V + text[3] as usize] += 1;
            }
            let chance = |a: usize, b: u32| next[a].iter().find(|x| x.1 == b).map_or(0.0, |x| x.0 as f64 / next[a].iter().map(|x| x.0 as f64).sum::<f64>());
            let (mut chi, mut cells) = (0.0, 0.0);
            for (i, &s) in seen.iter().enumerate() {
                let (a, b, c) = (i / V / V, i / V % V, i % V);
                let want = chance(0, a as u32) * chance(a, b as u32) * chance(b, c as u32) * runs as f64;
                if want == 0.0 { assert_eq!(s, 0); continue; }
                chi += (s as f64 - want).powi(2) / want;
                cells += 1.0;
            }
            (chi, cells - 1.0, words as f64 / passes as f64)
        };
        let (chi, free, words) = try_all(true);
        assert!((chi - free) / (2.0 * free).sqrt() < 4.0, "chi squared {chi:.0} with {free} degrees of freedom");
        assert!(words > 1.4, "only {words} words per pass: the guesses were hardly tried");
        let (chi, free, _) = try_all(false);
        assert!((chi - free) / (2.0 * free).sqrt() > 20.0, "the test does not notice skewed words: chi squared {chi:.0} with {free}");
    }
    #[test] fn as_many_guesses_as_pay() {
        let pace = |n: usize| 10.0 + 0.7 * n as f32 + if n > 4 { 1.0 } else { 0.0 };
        for drawn in [false, true] {
            assert_eq!(share(8, 1, &[vec![0.9; 7]], pace, drawn), [7]); // over the step
            assert_eq!(share(8, 1, &[vec![0.03; 7]], pace, drawn), [0]);
            assert_eq!(share(8, 2, &[vec![0.9, 0.9, 0.01], vec![0.8, 0.02]], pace, drawn), [2, 1]);
            assert_eq!(share(8, 1, &[vec![]], pace, drawn), [0]);
        }
        // a guess that was drawn stays, whatever became known after it
        assert_eq!((share(8, 1, &[vec![0.5, 0.5, 0.3, 0.0]], |n| [0.0, 10.0, 10.5, 11.0, 13.0, 13.1, 13.2, 13.3, 13.4][n], true)[0] >= 2, share(8, 1, &[vec![0.9, 0.0]], pace, true)), (true, vec![1]));
    }
    #[test] fn copies_from_prepared_text() {
        let mut l = Lookup::default();
        l.sources(vec![vec![5, 6, 7, 8, 9, 10], vec![20, 21, 22, 23]]);
        l.follow(&[1, 2, 5, 6, 7]);
        assert_eq!(l.guess(3), [8, 9, 10]);
        assert_eq!(l.class, 4);
        l.push(8); l.push(9);
        assert_eq!(l.guess(3), [10]); // not into the next text
        // the same texts and one more: what is there stays, and is found as before
        l.sources(vec![vec![5, 6, 7, 8, 9, 10], vec![20, 21, 22, 23], vec![30, 31, 32, 33]]);
        assert_eq!(l.ready.text.len(), 7 + 5 + 5);
        for t in [30, 31, 32] { l.push(t); }
        assert_eq!(l.guess(3), [33]);
        l.sources(vec![]);
        assert!(l.guess(3).is_empty() && l.ready.text.is_empty());
        // the chat itself wins if it matches as well
        l.follow(&[5, 6, 7, 40, 41, 42, 5, 6, 7]);
        l.sources(vec![vec![5, 6, 7, 8]]);
        assert_eq!(l.guess(1), [40]);
    }
    #[test] fn penalties_follow_the_text() {
        let p = Penalty { repeat: 1.2, window: 3, frequency: 0.5, presence: 0.25 };
        assert!(Repeats::new(Penalty::default(), 1000..9000, vec![5000]).is_none());
        let mut r = Repeats::new(p, 1000..9000, vec![5000, 5001, 5002, 4]).unwrap();
        let near = |t: u32| t | 1 << 31;
        assert_eq!(lists(&r), vec![[near(5001), 0], [near(5002), 0]]); // 4 is a control token, 5000 too long ago
        let start = lists(&r);
        for t in [6000, 6000, 5002] { r.push(t); }
        assert_eq!(lists(&r), vec![[near(5002), 0.75f32.to_bits()], [near(6000), 1.25f32.to_bits()]]);
        r.push(7000); r.push(7001);
        assert_eq!(lists(&r), vec![[6000, 1.25f32.to_bits()], [near(5002), 0.75f32.to_bits()], [near(7000), 0.75f32.to_bits()], [near(7001), 0.75f32.to_bits()]]);
        for _ in 0..5 { r.pop(); }
        assert_eq!(lists(&r), start);
    }
    #[test] fn no_finite_score_does_not_panic() {
        for l in [[f32::NAN; 8], [f32::NEG_INFINITY; 8]] { assert_eq!(pick(&l, &Sampling { temp: 0.7, top_p: 0.95, min_p: 0.0, top_k: 0, seed: 0, fixed: true, penalty: Penalty::default() }, 0.5), 0); }
    }
    #[test] fn forbidden_tokens_are_never_picked() {
        let mut l = vec![f32::NEG_INFINITY; 50];
        (l[7], l[9]) = (1.0, 0.5);
        for (temp, top_p) in [(0.0, 1.0), (1.0, 1.0), (0.7, 0.95)] {
            for u in [0.0, 0.3, 0.6, 0.999_999_9, 1.0] {
                let t = pick(&l, &Sampling { temp, top_p, min_p: 0.0, top_k: 0, seed: 0, fixed: true, penalty: Penalty::default() }, u);
                assert!(t == 7 || (t == 9 && temp > 0.0), "{t}");
            }
        }
    }
}
