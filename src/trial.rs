// The engine's tests of itself on the real model: commands `check`, `same` and `logits`.
use super::*;
use std::io::Write;

/// The text in `ids`, from the positions `at` on, `n` tokens each. `picture`: one that stands after the first 30 tokens.
pub struct Trial<'a> { pub picture: Option<Arc<Picture>>, pub model: &'static Gguf, pub draft: Option<&'a Gguf>, pub opt: Options, pub ids: Vec<u32>, pub at: Vec<usize>, pub n: usize }

/// The same without the engine, for several tests on one that is loaded already.
struct What { picture: Option<Arc<Picture>>, ids: Vec<u32>, at: Vec<usize>, n: usize }

struct Collect(Arc<std::sync::Mutex<(Vec<u32>, Option<End>)>>);
impl Listener for Collect {
    fn read(&mut self, _: usize, _: f64, _: Option<&'static str>) {}
    fn token(&mut self, t: u32) -> bool { self.0.lock().unwrap().0.push(t); true }
    fn done(self: Box<Self>, end: End) { self.0.lock().unwrap().1 = Some(end); }
}
type Got = Arc<std::sync::Mutex<(Vec<u32>, Option<End>)>>;
const GREEDY: Sampling = Sampling { temp: 0.0, top_p: 1.0, min_p: 0.0, top_k: 0, seed: 7, fixed: true, penalty: crate::run::Penalty { repeat: 1.0, window: 64, frequency: 0.0, presence: 0.0 } };

/// KL divergence of two rows of scores, and whether both prefer the same token.
fn kl(a: &[f32], b: &[f32]) -> (f64, bool) {
    let soft = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        x.iter().map(|&v| v as f64 - m - z).collect::<Vec<f64>>()
    };
    let best = |x: &[f32]| (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j]));
    let (p, q) = (soft(a), soft(b));
    (p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum(), best(a) == best(b))
}
type Rows = Vec<Vec<f32>>;
fn far(a: &Rows, b: &Rows) -> String {
    let k: Vec<(f64, bool)> = a.iter().zip(b).map(|(a, b)| kl(a, b)).collect();
    format!("KL {:.1e} on average, {:.1e} at most, {}/{} prefer the same token", k.iter().map(|x| x.0).sum::<f64>() / k.len() as f64, k.iter().map(|x| x.0).fold(0.0, f64::max), k.iter().filter(|x| x.1).count(), k.len())
}
fn bits(a: &Rows, b: &Rows) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())) }

/// Puts the picture where it belongs.
fn show(ids: &mut Vec<u32>, p: &Option<Arc<Picture>>) { if let Some(p) = p { let at = ids.len().min(30); ids.splice(at..at, p.ids()); } }

impl RedChonk {
    /// Every place in a text where one of the pictures of this trial begins. The text may end within the picture.
    fn pictures_in(&self, ids: &[u32]) -> Vec<(usize, Arc<Picture>)> {
        self.shown.iter().flat_map(|p| { let first = p.ids().next().unwrap(); ids.iter().enumerate().filter(move |x| *x.1 == first).map(|x| (x.0, p.clone())) }).collect()
    }
    /// Gives chat `i` something to do: the first `keep` tokens of `ids` are known to it.
    fn job(&mut self, i: usize, ids: &[u32], keep: usize, max: usize, sp: Sampling) -> Got {
        let got = Got::default();
        let (now, pictures) = (Instant::now(), self.pictures_in(ids));
        if let Some(d) = &mut self.drafter { d.know(ids); }
        self.chats[i].job = Some(Job { pictures, phase: Phase::Moving(Move { out: None, from: From::Nowhere, keep, block: 0 }), ids: ids.to_vec(), want: ids.len() - 1, splits: vec![], max, sp, rules: None, cancel: Arc::new(AtomicBool::new(false)), to: Box::new(Collect(got.clone())), repeats: Repeats::new(sp.penalty, self.usual.clone(), ids.to_vec()), feed: vec![], asked: None, got: 0, begun: now, first: now, stats: Stats::default(), redrawn: 0, cached: 0, restored: None });
        got
    }
    fn all_done(&mut self) -> Result<(), String> {
        while self.chats.iter().any(|c| c.job.is_some()) { self.steps()?; }
        Ok(())
    }
    /// Chat `i` knows the text `ids` and nothing else.
    fn teach(&mut self, i: usize, ids: &[u32], keep: usize) -> Result<(), String> {
        if ids.is_empty() { self.clear(i); return Ok(()); }
        self.job(i, &[ids, &[0]].concat(), keep, 0, GREEDY);
        self.all_done()
    }
    /// Chats read on, each its own text, so many tokens per pass. The scores after every token, per chat.
    fn walk(&mut self, texts: &[(usize, &[u32], usize)]) -> Result<Vec<Rows>, String> {
        let mut out: Vec<Rows> = vec![vec![]; texts.len()];
        let mut done = vec![0; texts.len()];
        loop {
            let (mut parts, mut whose, mut rows) = (vec![], vec![], 0);
            for (k, &(i, ids, per)) in texts.iter().enumerate() {
                let n = per.min(ids.len() - done[k]);
                if n == 0 { continue; }
                let pos = self.chats[i].tokens.len();
                self.fit(i, pos + n);
                if ids[done[k]..done[k] + n].iter().any(|&t| stands_in(t)) { return Err("a picture cannot be walked through token by token: choose a place behind it".into()); }
                self.main.post.ids()[rows..rows + n].copy_from_slice(&ids[done[k]..done[k] + n]);
                parts.push(Part { slot: i, pos, n, ring: self.chats[i].ring });
                whose.push(k);
                rows += n;
            }
            if parts.is_empty() { return Ok(out); }
            self.run(&parts, rows, [manner(&GREEDY); 2], [0.5; VT], [(0, 1.0); VT])?;
            let mut at = 0;
            for (p, &k) in parts.iter().zip(&whose) {
                for t in 0..p.n { out[k].push(scores(&self.main, &self.helper, self.far, at + t)); }
                let c = &mut self.chats[p.slot];
                c.tokens.extend_from_slice(&texts[k].1[done[k]..done[k] + p.n]);
                c.ring = (c.ring + p.n) % RING;
                done[k] += p.n;
                at += p.n;
            }
        }
    }
    /// The scores of the last chunk's tokens from position `from` on.
    fn chunk_rows(&self, end: usize, from: usize, first: usize) -> Rows { (from..end).map(|p| self.main.chunk_scores(self.last, p - first)).collect() }
    /// Whether drawing for all rows at once gives what drawing for one at a time does, in every manner and in two at once.
    fn check_drawing(&mut self) -> Result<String, String> {
        let mut x = 1u64;
        let mut rnd = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 40) as f32 / 16777216.0 };
        let rows: Vec<f32> = (0..VT * VOCAB).map(|_| { let r = rnd(); 24.0 * r.powi(9) - 8.0 * rnd() }).collect();
        let kinds: Vec<Manner> = [(0.7, 0.95, 0, 0.005), (1.0, 0.9, 40, 0.005), (0.0, 1.0, 0, 0.0), (1.0, 1.0, 0, 0.005), (0.7, 0.95, 0, 0.0), (3.0, 0.9, 0, 0.001)].iter().map(|&(temp, top_p, top_k, min_p)| manner(&Sampling { temp, top_p, top_k, min_p, ..GREEDY })).collect();
        let (main, helper) = (self.main.clone(), self.helper.clone());
        // with this card alone, and shared with the helper
        let shares: &[usize] = if helper.is_some() { &[0, crate::nemochonk::words::FAR, 17] } else { &[0] };
        let set = |rows: &[f32]| { main.words.write(&main.s, rows); if let Some(h) = &helper { hip::with(hip::HELPER, || h.words.write(&h.s, rows)); } };
        let both = |d: &Draw| {
            if let Some(h) = &helper { hip::with(hip::HELPER, || h.words.help(&h.s, &main.post, d, true)); }
            main.words.draw(&main.s, &main.post, d);
            main.s.sync();
        };
        let mut tokens = std::collections::HashSet::new();
        for (i, &a) in kinds.iter().enumerate() { for (j, &b) in kinds.iter().enumerate() { for n0 in [1, 3, VT] {
            let us: [f32; VT] = std::array::from_fn(|_| rnd());
            let mut draw = |rows: &[f32], n: usize, n0: usize, m: [Manner; 2], us: [f32; VT], far: usize| {
                set(rows);
                self.step += 1;
                both(&Draw { n, n0, manner: m, us, adjust: [(0, 1.0); VT], step: self.step, far });
                (0..n).map(|t| { let o = main.post.out(t); (o.token, o.overflow, o.max_logit.to_bits()) }).collect::<Vec<_>>()
            };
            let all = draw(&rows, VT, n0, [a, b], us, 0);
            for &far in &shares[1..] {
                let same = draw(&rows, VT, n0, [a, b], us, far);
                if same != all { return Err(format!("drawing WRONG: manners {i} and {j}, {n0} rows of the first: {all:?} alone, {same:?} with {far} parts on the helper")); }
            }
            for t in 0..VT {
                let one = draw(&rows[t * VOCAB..(t + 1) * VOCAB], 1, 1, [if t < n0 { a } else { b }; 2], [us[t]; VT], 0);
                if one[0] != all[t] { return Err(format!("drawing WRONG: row {t}, manner {i}, {n0} rows of it: {:?} at once, {:?} alone", all[t], one[0])); }
                tokens.insert(one[0].0);
            }
        } } }
        // With guesses that are drawn from other chances every token must still come as often as without them.
        let sp = Sampling { temp: 0.7, top_p: 0.95, min_p: 0.005, fixed: false, ..GREEDY };
        let mut rows = vec![-20.0f32; VT * VOCAB];
        let mut hoped = vec![]; // per row: candidates and what the draft model thinks of them
        for t in 0..VT {
            let some: Vec<u32> = (0..24).map(|i| (i * 10007 + 1 + (rnd() * 9999.0) as usize) as u32).collect();
            for &i in &some { rows[t * VOCAB + i as usize] = 3.0 * rnd(); }
            // two thirds of the candidates may come at all
            let ids: Vec<u32> = (0..32).map(|k| if k < 16 { some[k] } else { 250_000 + k as u32 }).collect();
            let scores: Vec<f32> = ids.iter().map(|&i| 0.6 * rows[t * VOCAB + i as usize].max(0.0) + 1.5 * rnd()).collect();
            hoped.push((ids, scores));
        }
        set(&rows);
        let (runs, mut right) = (4000, 0);
        let mut seen = vec![std::collections::HashMap::<u32, u32>::new(); VT];
        for run in 0..runs {
            let mut us = [0f32; VT];
            for t in 0..VT {
                let (h, _, _) = Hope::draw(&hoped[t].0, &hoped[t].1, &sp, run * 8 + t as u64 + 1_000_003, 5, |_| t % 2 == 0).unwrap(); // both kinds of guesses
                us[t] = uniform(run * 8 + t as u64 + 1_000_003, 5);
                *main.post.hope(t) = if t == VT - 1 { Hope::NONE } else { h }; // the last row without, as in a pass
            }
            self.step += 1;
            both(&Draw { n: VT, n0: VT, manner: [manner(&sp); 2], us, adjust: [(0, 1.0); VT], step: self.step, far: shares[run as usize % shares.len()] });
            for (t, s) in seen.iter_mut().enumerate() { let o = main.post.out(t); *s.entry(o.token).or_insert(0) += 1; right += (t < VT - 1 && o.token == main.post.hope(t).guess) as u32; }
        }
        let hopes: Vec<Hope> = (0..VT).map(|t| *main.post.hope(t)).collect();
        for t in 0..VT { *main.post.hope(t) = Hope::NONE; }
        let (mut chi, mut free) = (0.0, 0.0);
        for (t, s) in seen.iter().enumerate() {
            let row = &rows[t * VOCAB..(t + 1) * VOCAB];
            let m = row.iter().copied().fold(f32::MIN, f32::max);
            let mut v: Vec<(f64, u32)> = row.iter().enumerate().map(|(i, &x)| (((x - m) as f64 / 0.7).exp(), i as u32)).collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (all, mut cum, mut n) = (v.iter().map(|x| x.0).sum::<f64>(), 0.0, 0);
            while v[n].0 >= 0.005 { cum += v[n].0; n += 1; if cum >= 0.95 * all { break; } }
            for x in &v[..n] { let want = x.0 / cum * runs as f64; chi += (*s.get(&x.1).unwrap_or(&0) as f64 - want).powi(2) / want; }
            free += n as f64 - 1.0;
            let (h, o) = (&hopes[t], main.post.out(t));
            if h.n > 0 {
                let p = |i: u32| v[..n].iter().find(|x| x.1 == i).map_or(0.0, |x| x.0 / cum);
                let alike: f64 = (0..h.n as usize).map(|k| p(h.ids[k]).min(h.q[k] as f64)).sum();
                if (alike - o.drawn as f64).abs() + (p(h.ids[0]) - o.likeliest as f64).abs() > 1e-4 { return Err(format!("drawing WRONG: row {t} says guesses count with {} and {}, but it is {} and {alike}", o.likeliest, o.drawn, p(h.ids[0]))); }
            }
            if s.keys().any(|k| !v[..n].iter().any(|x| x.1 == *k)) { return Err(format!("drawing WRONG: row {t} gave a token that must not come")); }
        }
        let off = (chi - free) / (2.0 * free).sqrt();
        if off > 5.0 { return Err(format!("drawing WRONG: with guesses the tokens come with other chances: chi squared {chi:.0} with {free} degrees of freedom")); }
        Ok(format!("drawing: 8 rows at once like one at a time ({} different tokens); with guesses, {:.0}% of them right, every token as often as it should: chi squared {chi:.0} with {free} degrees of freedom", tokens.len(), right as f64 / runs as f64 / (VT - 1) as f64 * 100.0))
    }
}

/// Do all ways through the model give the same answers?
pub fn check(t: Trial) -> Result<(), String> { checks(&mut RedChonk::new(t.model, t.draft, t.opt)?, What { picture: t.picture, ids: t.ids, at: t.at, n: t.n }) }
fn checks(e: &mut RedChonk, mut t: What) -> Result<(), String> {
    show(&mut t.ids, &t.picture);
    let behind = t.picture.as_ref().map_or(0, |p| p.tokens() + 30);
    e.shown.extend(t.picture);
    e.still = true;
    let ids = |from: usize, n: usize| -> Vec<u32> { t.ids.iter().copied().cycle().skip(from).take(n).collect() };
    let n = t.n.max(2);
    let mut wrong = 0;
    let mut say = |good: bool, x: String| { if !good { wrong += 1; } println!("  {}{x}", if good { "" } else { "WRONG: " }); };
    for &p in &t.at {
        println!("after {p} tokens, {n} more:");
        let text = ids(0, p + n);
        // All contexts get their room first: experts that have to go are computed elsewhere, which rounds differently. They get it in turns, so that
        // none is in one piece if they lie in blocks.
        let q = (p / 2 + 700) % 4000 + 1;
        let most = p.max(q) + n;
        for end in (KV_POS..most + KV_POS).step_by(KV_POS) { for i in (0..e.chats.len()).rev() { e.fit(i, end.min(if i == 0 { p + n } else { most })); } }
        e.teach(0, &text[..p], 0)?;
        let one = e.walk(&[(0, &text[p..], 1)])?.remove(0);
        for per in [2, 3, 5, VT] {
            e.go_back(0, p);
            let many = e.walk(&[(0, &text[p..], per)])?.remove(0);
            say(bits(&one, &many), format!("{per} tokens per pass like one at a time: {}", if bits(&one, &many) { "the same bits".into() } else { far(&one, &many) }));
        }
        for i in 1..e.chats.len() {
            // another text at another place beside it
            let other = ids(behind + 1000 * i, q + n);
            e.teach(i, &other[..q], 0)?;
            let alone = e.walk(&[(i, &other[q..], 1)])?.remove(0);
            for (a, b) in [(1, 1), (1, 4), (5, 3), (3, 1)] {
                e.go_back(0, p);
                e.go_back(i, q);
                let two = e.walk(&[(0, &text[p..], a), (i, &other[q..], b)])?;
                let good = bits(&one, &two[0]) && bits(&alone, &two[1]);
                say(good, format!("{a} tokens beside {b} of chat {i} like each alone: {}", if good { "the same bits".into() } else { format!("{}; {}", far(&one, &two[0]), far(&alone, &two[1])) }));
            }
        }
        for i in 1..e.chats.len() {
            // another chat's memory lies elsewhere, and without blocks it grows the other way
            e.keep_room = true;
            e.teach(i, &text[..p], 0)?;
            let there = e.walk(&[(i, &text[p..], 1)])?.remove(0);
            e.keep_room = false;
            say(bits(&one, &there), format!("the same text as chat {i}: {}", if bits(&one, &there) { "the same bits".into() } else { far(&one, &there) }));
        }
        // a chat begins with what another one has, once in peace and once while that one gets a new text after three blocks
        for lost in [false, true] {
            let i = e.chats.len() - 1;
            if i == 0 || p <= 3 * KV_POS { break; }
            e.keep_room = true;
            e.teach(0, &text[..p / 2], 0)?; // leaves a mark there
            e.teach(0, &text[..p], p / 2)?;
            let mut mv = Move { out: None, from: From::Chat(Twin { chat: 0, tokens: text[..p].to_vec(), marks: e.chats[0].marks.clone() }), keep: p, block: 0 };
            for _ in 0..3 { e.move_on(i, &mut mv); }
            if lost { let new = ids(behind + 5000, p); e.teach(0, &new, 0)?; }
            while !e.move_on(i, &mut mv) {}
            let have = e.chats[i].tokens.len();
            if lost { e.teach(i, &text[..p], have)?; }
            let after = e.walk(&[(i, &text[p..], 1)])?.remove(0);
            e.keep_room = false;
            if lost { say(have == if p / 2 <= 3 * KV_POS { p / 2 } else { 0 } && after.iter().zip(&one).all(|(a, b)| kl(a, b).0 < 0.02), format!("begun with what chat 0 had until it got another text, {have} tokens kept, the others read again: {}", far(&one, &after))); }
            else { say(have == p && after.iter().zip(&one).all(|(a, b)| kl(a, b).0 < 0.02), format!("begun with what chat 0 has: {}", if bits(&one, &after) { "the same bits".into() } else { far(&one, &after) })); }
        }
        // another question behind the same text: only the end is read again, and the first conversation stays as it is
        if p > SAVING + QUESTION + e.opt.chunk && e.chats.len() > 1 {
            e.keep_room = true;
            for i in 1..e.chats.len() { e.clear(i); }
            e.teach(0, &text[..p], 0)?;
            let other = [&text[..p - QUESTION], &ids(behind + 9000, 300)].concat();
            let state = |e: &RedChonk, i: usize| e.take(e.main.state(i, e.chats[i].ring), STATE).bytes;
            let (chat, mut mv) = e.place(&other);
            while !e.move_on(chat, &mut mv) {}
            let have = e.chats[chat].tokens.len();
            e.teach(chat, &other, have)?;
            let first = have + (other.len() - have - 1) / e.opt.chunk * e.opt.chunk;
            let (a, x) = (e.chunk_rows(other.len(), other.len() - 2, first), state(e, chat));
            e.teach(chat, &other, 0)?;
            let (b, y) = (e.chunk_rows(other.len(), other.len() - 2, first), state(e, chat));
            e.keep_room = false;
            let good = chat != 0 && e.chats[0].tokens.len() == p && (p - QUESTION).checked_sub(have).is_some_and(|x| x <= 2 * e.opt.chunk) && bits(&a, &b) && x == y;
            say(good, format!("another question behind the same text, as chat {chat}, {} of {} tokens read: {}", other.len() - have, other.len(), if bits(&a, &b) && x == y { "the same bits as read from the beginning".into() } else { far(&a, &b) }));
        }
        // set aside in RAM and back, once unharmed and once with a bit that has changed there
        for harm in [false, true] {
            e.keep_room = true;
            e.teach(0, &text[..p], 0)?;
            let c = &e.chats[0];
            let mut mv = Move { out: Some(Parked { tokens: c.tokens.clone(), kv: vec![], state: Arc::default(), marks: c.marks.clone(), used: 0 }), from: From::Nowhere, keep: p, block: 0 };
            while !e.move_on(0, &mut mv) {}
            let mut back = e.parked.pop().ok_or("the conversation did not reach RAM")?;
            let last = back.kv.len() - 1;
            if harm { Arc::get_mut(&mut back.kv[last]).unwrap().bytes[4242] ^= 4; }
            let mut mv = Move { out: None, from: From::Parked(back), keep: p, block: 0 };
            while !e.move_on(0, &mut mv) {}
            let have = e.chats[0].tokens.len();
            if harm { e.teach(0, &text[..p], have)?; }
            let after = e.walk(&[(0, &text[p..], 1)])?.remove(0);
            e.keep_room = false;
            if harm { say(have <= last * KV_POS && after.iter().zip(&one).all(|(a, b)| kl(a, b).0 < 0.02), format!("damaged in RAM, {have} tokens kept, the others read again: {}", far(&one, &after))); }
            else { say(have == p && bits(&one, &after), format!("set aside in RAM and back: {}", if bits(&one, &after) { "the same bits".into() } else { far(&one, &after) })); }
        }
        // saved on the SSD and back after a new start of that part, once unharmed and once with a bit that has changed on the drive
        for harm in [false, true] {
            if p <= 1100 { break; } // so little is not worth fetching
            let dir = std::env::temp_dir().join(format!("redchonk-check-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            e.keep_room = true;
            e.teach(0, &text[..p], 0)?;
            e.disk = Some(Disk::open(&dir, 64 << 30, 1)?);
            let t0 = Instant::now();
            e.saving = Some(Saving { chat: 0, of: (p, 0), kv: vec![] });
            e.chats[0].used = 0;
            while e.saving.is_some() { e.save_on(); }
            let taken = t0.elapsed().as_secs_f64();
            e.disk.as_ref().unwrap().hurry();
            if !e.disk.as_mut().unwrap().close(Duration::from_secs(100)) { return Err("the SSD did not take the conversation in time".into()); }
            let written = t0.elapsed().as_secs_f64();
            e.disk = Some(Disk::open(&dir, 64 << 30, 1)?);
            let last = e.disk.as_ref().unwrap().look(|c| c.first().and_then(|c| c.kv.last().copied())).ok_or("the conversation did not reach the SSD")?;
            if harm {
                use std::os::unix::fs::FileExt;
                let f = std::fs::OpenOptions::new().read(true).write(true).open(dir.join(format!("{last:016x}.part"))).map_err(|x| x.to_string())?;
                let mut b = [0u8];
                f.read_exact_at(&mut b, 9_000_000).and_then(|_| f.write_all_at(&[b[0] ^ 4], 9_000_000)).map_err(|x| x.to_string())?;
            }
            for i in 0..e.chats.len() { e.clear(i); }
            let t0 = Instant::now();
            let (chat, mut mv) = e.place(&text);
            while !e.move_on(chat, &mut mv) {}
            let back = t0.elapsed().as_secs_f64();
            let (have, bytes) = (e.chats[chat].tokens.len(), e.disk.as_ref().unwrap().holds().1 as f64 / 1e9);
            e.disk = None;
            let _ = std::fs::remove_dir_all(&dir);
            if harm { e.teach(chat, &text[..p], have)?; }
            let after = e.walk(&[(chat, &text[p..], 1)])?.remove(0);
            e.keep_room = false;
            if harm { say(have <= (p - 1) / KV_POS * KV_POS && after.iter().zip(&one).all(|(a, b)| kl(a, b).0 < 0.02), format!("damaged on the SSD, {have} tokens kept, the others read again: {}", far(&one, &after))); }
            else { say(have == p && bits(&one, &after), format!("saved on the SSD ({bytes:.2} GB, taken from the card in {taken:.2} s, written after {written:.2} s) and back in {back:.2} s: {}", if bits(&one, &after) { "the same bits".into() } else { far(&one, &after) })); }
        }
        // read as a prompt from the same state, and the whole text at once
        e.go_back(0, p);
        e.teach(0, &text, p)?;
        let on = e.chunk_rows(p + n, p, p);
        say(on.iter().zip(&one).all(|(a, b)| kl(a, b).0 < 0.02), format!("read as a prompt: {}", far(&one, &on)));
        e.teach(0, &text, 0)?;
        let first = (p + n - 1) / e.opt.chunk * e.opt.chunk;
        let from = p.max(first);
        let whole = e.chunk_rows(p + n, from, first);
        say(whole.iter().zip(&one[from - p..]).all(|(a, b)| kl(a, b).0 < 0.05), format!("read in one go: {}", far(&one[from - p..].to_vec(), &whole)));
        if text.len() > e.opt.chunk {
            // one chunk after the other instead of two at once
            let state = |e: &RedChonk| e.take(e.main.state(0, e.chats[0].ring), STATE).bytes;
            let two = state(&e);
            e.most_lanes = 1;
            e.teach(0, &text, 0)?;
            e.most_lanes = LANES;
            let good = bits(&whole, &e.chunk_rows(p + n, from, first)) && two == state(&e);
            say(good, format!("two chunks at once like one after the other: {}", if good { "the same bits" } else { "other scores or another state" }));
        }
        if e.long.t > 0 && text.len() >= 2 * CHUNK + KV_POS + QUESTION {
            // read in long chunks up to now; the same in short ones
            let state = |e: &RedChonk| e.take(e.main.state(0, e.chats[0].ring), STATE).bytes;
            let (long, lent) = (state(&e), e.totals.lent);
            let how = std::mem::replace(&mut e.long.t, 0);
            e.teach(0, &text, 0)?;
            let short = e.totals.lent - lent;
            let good = bits(&whole, &e.chunk_rows(p + n, from, first)) && long == state(&e);
            e.long.t = how;
            e.teach(0, &text, 0)?;
            say(good && long == state(&e), format!("chunks of {how} tokens like those of {CHUNK}: {}, {} experts copied instead of {short}", if good { "the same bits" } else { "other scores or another state" }, e.totals.lent - lent - short));
        }
        // Who reads the prompt: the experts that are only in RAM go to the processor, or all of them to the main card. The start measures who is
        // quicker, and experts move, so a server reads the same prompt now this way, now that way. What comes after it, one token at a time:
        let costs = e.costs;
        let mut after = vec![];
        for pcie in [f64::MAX, 0.0] {
            e.costs.0 = pcie;
            e.teach(0, &text[..p], 0)?;
            after.push(e.walk(&[(0, &text[p..], 1)])?.remove(0));
        }
        e.costs = costs;
        say(after[0].iter().zip(&after[1]).all(|(a, b)| kl(a, b).0 < 0.02), format!("after the processor had a share in the prompt, or none: {}", far(&after[0], &after[1])));
        // the processor instead of the main card
        e.teach(0, &text[..p], 0)?;
        let table = e.cache.table.clone();
        e.main.push_table(&table.iter().map(|&v| v.min(-1)).collect::<Vec<_>>());
        let cpu = e.walk(&[(0, &text[p..], 3)]);
        e.main.push_table(&table);
        let cpu = cpu?.remove(0);
        say(cpu.iter().zip(&one).all(|(a, b)| kl(a, b).0 < 0.02), format!("the processor instead of the main card: {}", far(&one, &cpu)));
    }
    match e.check_drawing() { Ok(x) => println!("{x}"), Err(x) => { wrong += 1; println!("{x}"); } }
    let bad = (0..ALL).filter(|&x| e.main.m.store.in_ram(x) && !e.main.m.store.sound(x)).count();
    println!("experts in RAM: {}", if bad == 0 { "every byte as it was loaded".into() } else { wrong += 1; format!("{bad} HAVE CHANGED since they were loaded") });
    if let Some(x) = &e.eyes { let bad = x.damage(); wrong += bad.len() as i32; println!("picture reader in RAM: {}", if bad.is_empty() { "every byte as it was loaded".into() } else { format!("HAS CHANGED since it was loaded (repaired when a picture needs it): {}", bad.join("; ")) }); }
    if wrong > 0 { Err(format!("{wrong} checks failed")) } else { println!("all is well"); Ok(()) }
}

/// Do guesses, and another chat beside it, leave the text of a chat unchanged?
pub fn same(t: Trial) -> Result<(), String> { sames(&mut RedChonk::new(t.model, t.draft, t.opt)?, What { picture: t.picture, ids: t.ids, at: t.at, n: t.n }) }
fn sames(e: &mut RedChonk, t: What) -> Result<(), String> {
    e.shown.extend(t.picture.clone());
    e.still = true;
    let mut wrong = 0;
    for &p in &t.at {
        let mut ids: Vec<u32> = t.ids.iter().copied().take(1).chain(t.ids.iter().copied().cycle().skip(p).take(p)).collect();
        show(&mut ids, &t.picture);
        let p = ids.len() - 1;
        let others: Vec<Vec<u32>> = (1..e.chats.len()).map(|i| t.ids.iter().copied().cycle().skip((2 * i + 1) * p).take(p / 2 + 500).collect()).collect();
        e.teach(0, &ids[..p], 0)?;
        for (i, x) in others.iter().enumerate() { e.teach(i + 1, &x[..x.len() - 1], 0)?; }
        for temp in [0.0, 0.7, 1.0] {
            let sp = Sampling { temp, top_p: if temp == 1.0 { 1.0 } else { 0.95 }, min_p: 0.005, ..GREEDY };
            let mut runs: Vec<(Vec<u32>, End)> = vec![];
            for way in 0..3 + others.len() {
                e.plain = way < 2;
                e.chats[0].look = Lookup::default();
                let a = e.job(0, &ids, p, t.n, sp);
                for (i, x) in others.iter().enumerate().take(way.saturating_sub(2)) { e.job(i + 1, x, x.len() - 1, t.n, sp); }
                e.all_done()?;
                let (text, end) = std::mem::take(&mut *a.lock().unwrap());
                runs.push((text, end.unwrap()));
            }
            let eq = |y: &[u32]| runs[0].0.iter().zip(y).take_while(|(a, b)| a == b).count();
            let speed = |i: usize| { let e: &End = &runs[i].1; e.written.saturating_sub(1) as f64 / (e.write_ms / 1e3) };
            let mark = runs[0].0.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01B3)); // to compare two builds
            let n = runs[0].0.len();
            if runs.iter().any(|r| r.0 != runs[0].0) { wrong += 1; print!("DIFFERENT: "); }
            println!("prompt {p}, temperature {temp}, text {:08x}: control {}/{n}, with guesses {}/{n}{} identical ({} passes, {} of {} guesses right, {:.0} instead of {:.0} tok/s)",
                mark as u32, eq(&runs[1].0), eq(&runs[2].0), (1..=others.len()).map(|i| format!(", beside {i} other{} {}/{n}", if i > 1 { "s" } else { "" }, eq(&runs[2 + i].0))).collect::<String>(), runs[2].1.stats.passes, runs[2].1.stats.right, runs[2].1.stats.guesses, speed(2), speed(1));
        }
    }
    if wrong > 0 { Err(format!("{wrong} texts differ")) } else { Ok(()) }
}

/// Writes the scores after each of the tokens at[0].. of the text to FILE.decode (one token at a time) and FILE.prefill (read as a prompt).
pub fn logits(mut t: Trial, out: &str) -> Result<(), String> {
    let mut e = RedChonk::new(t.model, t.draft, t.opt)?;
    show(&mut t.ids, &t.picture);
    e.shown.extend(t.picture);
    e.still = true;
    let from = t.at.first().copied().unwrap_or(0);
    let save = |name: &str, rows: &Rows| -> Result<(), String> {
        let f = format!("{out}.{name}");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&f).map_err(|x| format!("{f}: {x}"))?);
        for r in rows { w.write_all(unsafe { std::slice::from_raw_parts(r.as_ptr() as *const u8, r.len() * 4) }).map_err(|x| format!("{f}: {x}"))?; }
        println!("{} rows of {VOCAB} scores in {f}", rows.len());
        Ok(())
    };
    e.teach(0, &t.ids[..from], 0)?;
    let rows = e.walk(&[(0, &t.ids[from..], 1)])?.remove(0);
    save("decode", &rows)?;
    let (mut rows, chunk) = (vec![], e.opt.chunk);
    e.clear(0);
    for first in (0..t.ids.len()).step_by(chunk) {
        let end = (first + chunk).min(t.ids.len());
        e.teach(0, &t.ids[..end], first)?;
        if end > from { rows.extend(e.chunk_rows(end, from.max(first), first)); }
    }
    save("prefill", &rows)
}

/// Experiments on the loaded engine, one per line of standard input, each on a part of the text that was not read before:
///   read N             a prompt of N tokens
///   write C N          C chats write N tokens each, at temperature 0
///   both N M           one chat reads N tokens while the other writes M
///   watch FILE         the next experiment leaves a timeline in FILE, for tools/times.py
///   ask C N Q          C chats answer N tokens each to the questions number Q, Q + 1 of a fixed list
///   pass T N           N passes over T tokens each of a known text, without guesses; experts keep their places
///   times T            how long single kernels take, each launched 60 times in a row
///   tokens all|few     whether the draft model looks at the whole vocabulary
///   from N             the next experiment takes the text from token N on: twice the same text
///   dots N, search N   earlier tokens per group of a pass, in the attention and in its search
///   check AT,.. N      the command `check` on the loaded engine; same AT,.. N likewise
///   rule R T S         how the next experiments draw: R seed (the seed alone fixes the text) or free (drawn guesses), temperature T, seed S
///   fair N M Q         N answers of M tokens to question Q under either rule: do the same words come equally often?
///   fault N            in the next one, after N passes beside a chunk, a card "gives up waiting": the bits must be the same nevertheless
///   layout ends|blocks where contexts lie: two at the ends of the arena, or all in blocks. Everything known is forgotten
///   sort [N]           the busiest experts, N of them, on the main card, and no others: before comparing two layouts
///   lanes N            chunks of a prompt on their way at once
///   kernels FILE       the kernels of both cards from FILE.co, compiled from the same sources with other maths
///   serve PORT FOLDER  the tested engine becomes a server until SIGTERM comes, without loading the model again; chats go to FOLDER, if there is one
///   quit
pub fn lab(t: Trial) -> Result<(), String> {
    use crate::scope;
    let mut e = RedChonk::new(t.model, t.draft, t.opt)?;
    scope::begin();
    let tk = crate::tok::Tokenizer::load(t.model)?;
    let at = std::cell::Cell::new(1);
    let next = |n: usize| -> Vec<u32> { let v = t.ids.iter().copied().take(1).chain(t.ids.iter().copied().cycle().skip(at.get()).take(n)).collect(); at.set(at.get() + n); v };
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut watch: Option<String> = None;
    let mut sp = GREEDY;
    let mut deep: Vec<u32> = vec![]; // what `pass` and `read` go on from
    println!("ready");
    for line in std::io::stdin().lines() {
        let line = line.map_err(|x| x.to_string())?;
        let w: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| w.get(i).and_then(|x| x.parse::<usize>().ok()).ok_or(format!("{line}: a number is missing"));
        match w.first().copied() {
            Some("quit") => break,
            Some("serve") => {
                (e.still, e.plain, e.keep_room) = (false, false, false);
                for i in 0..e.chats.len() { e.clear(i); }
                e.time();
                crate::run::Engine::set_usual(&mut e, tk.usual());
                if let Some(dir) = w.get(2) { e.disk = Some(Disk::open(std::path::Path::new(dir), 60 << 30, crate::disk::mark(t.model)?)?); }
                let s = crate::server::Server::open(&[num(1)? as u16], "lab".into(), Default::default(), "127.0.0.1", true)?;
                s.look_at(crate::cards(), None, w.get(2).is_some());
                crate::server::stop_in_order();
                println!("{line}");
                s.run(Box::new(e), tk);
                return Ok(());
            }
            Some("watch") => { watch = w.get(1).map(|x| x.to_string()); continue; }
            // every expert stays where it is and the processor has no share in prompts: then two builds must give the same bits
            Some("fixed") => { e.still = true; e.costs.0 = 0.0; println!("{line}"); continue; }
            Some("deep") => {
                deep = if num(1)? > 0 { next(num(1)? - 1) } else { vec![] };
                let t0 = Instant::now();
                e.teach(0, &deep, 0)?;
                if !deep.is_empty() { e.mark(0, true, false); }
                println!("{line}: {:.0} ms, {} experts on the main card", ms(t0), e.cache.on_main());
                continue;
            }
            Some("pass") => {
                let (t, n) = (num(1)?, num(2)?);
                let temp = w.get(3).and_then(|x| x.parse().ok()).unwrap_or(0.0);
                let how = manner(&Sampling { temp, top_p: 0.95, min_p: 0.005, ..GREEDY });
                let mut seen = 0xcbf29ce484222325u64; // of all words drawn and the highest scores
                let x = if deep.is_empty() { crate::question(&tk, 1)? } else { deep.clone() };
                let text: Vec<u32> = x.iter().chain(&next(t * n + 1)[1..]).copied().collect();
                e.still = true;
                e.settle();
                if deep.is_empty() { e.clear(0); }
                e.teach(0, &text[..x.len()], deep.len())?;
                let mut ms = vec![];
                scope::watch(watch.is_some());
                for i in 0..n {
                    let (pos, ring) = (e.chats[0].tokens.len(), e.chats[0].ring);
                    e.main.post.ids()[..t].copy_from_slice(&text[x.len() + i * t..][..t]);
                    let t0 = Instant::now();
                    e.run(&[Part { slot: 0, pos, n: t, ring }], t, [how; 2], std::array::from_fn(|k| ((i * 8 + k) as f32 * 0.618034).fract()), [(0, 1.0); VT])?;
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    for k in 0..t { let o = e.main.post.out(k); for x in [o.token, o.max_logit.to_bits(), o.overflow] { seen = (seen ^ x as u64).wrapping_mul(0x100000001b3); } }
                    e.main.s.sync();
                    let c = &mut e.chats[0];
                    c.tokens.extend_from_slice(&text[x.len() + i * t..][..t]);
                    c.ring = (c.ring + t) % RING;
                }
                scope::watch(false);
                e.still = false;
                ms.sort_by(f64::total_cmp);
                println!("{line}: middle {:.3} ms, least {:.3}, mean {:.3}, words {seen:016x}", ms[n / 2], ms[0], ms.iter().sum::<f64>() / n as f64);
                if let Some(f) = watch.take() { if let Some(h) = &e.helper { hip::with(hip::HELPER, || h.sync()); } println!("{} notes in {f}", scope::write(&f)?); }
                continue;
            }
            Some("times") => { e.settle(); e.main.time_kernels(num(1)?); println!("over"); continue; }
            Some("tokens") => { if let Some(d) = &mut e.drafter { d.forget_tokens(); if w.get(1) == Some(&"all") { d.know(&(0..VOCAB as u32).collect::<Vec<_>>()); } } println!("{line}"); continue; }
            Some("from") => { at.set(num(1)?); continue; }
            Some("share") => { crate::nemochonk::words::SHARE.store(num(1)?.min(crate::nemochonk::words::FAR), Relaxed); println!("{line}"); continue; }
            Some("dots") => { crate::nemochonk::main_card::DOT_KEYS.store(num(1)?, Relaxed); println!("{line}"); continue; }
            Some("search") => { for x in &crate::nemochonk::main_card::SEARCH_KEYS { x.store(num(1)?, Relaxed); } println!("{line}"); continue; }
            Some(x @ ("check" | "same")) => {
                let at = w.get(1).ok_or("where?")?.split(',').map(|x| x.parse().map_err(|_| format!("{line}: bad number"))).collect::<Result<_, _>>()?;
                let what = What { picture: None, ids: t.ids.clone(), at, n: num(2)? };
                match if x == "check" { checks(&mut e, what) } else { sames(&mut e, what) } { Ok(()) => println!("{line}: passed"), Err(x) => println!("{line}: FAILED, {x}") }
                (e.still, e.plain, e.keep_room, e.disk) = (false, false, false, None);
                deep = vec![];
                std::io::stdout().flush().ok();
                continue;
            }
            Some("rule") => {
                let temp = w.get(2).and_then(|x| x.parse().ok()).unwrap_or(0.7);
                sp = Sampling { temp, top_p: 0.95, min_p: 0.005, seed: num(3).unwrap_or(7) as u64, fixed: w.get(1) != Some(&"free"), ..GREEDY };
                println!("{line}");
                continue;
            }
            Some("fair") => {
                let (n, m) = (num(1)?, num(2)?);
                let x = crate::question(&tk, num(3)?)?;
                let keep = x.len() - 1;
                e.still = true;
                e.teach(0, &x[..keep], 0)?;
                let mut runs: [Vec<Vec<u32>>; 2] = [vec![], vec![]];
                let mut all = [(0u64, 0u64, 0u64); 2]; // passes, guesses, right ones
                for i in 0..2 * n {
                    let k = i % 2;
                    e.chats[0].look = Lookup::default();
                    let a = e.job(0, &x, keep, m, Sampling { fixed: k == 0, seed: 1000 + i as u64, ..sp });
                    e.all_done()?;
                    let (text, end) = std::mem::take(&mut *a.lock().unwrap());
                    let s = &end.unwrap().stats;
                    all[k] = (all[k].0 + s.passes, all[k].1 + s.guesses, all[k].2 + s.right);
                    runs[k].push(text);
                }
                e.still = false;
                let words = |k: usize| runs[k].iter().map(|t| t.len()).sum::<usize>() as f64 / all[k].0 as f64;
                println!("{line}: seed {:.2} tokens per pass, {} of {} guesses right; free {:.2}, {} of {}", words(0), all[0].2, all[0].1, words(1), all[1].2, all[1].1);
                for j in [1, 2, 3, 4, 6, 8, 12, 16] {
                    if j > m { break; }
                    let mut c = std::collections::HashMap::<&[u32], [f64; 2]>::new();
                    for k in 0..2 { for t in &runs[k] { c.entry(&t[..j.min(t.len())]).or_insert([0.0; 2])[k] += 1.0; } }
                    let (mut chi, mut free, mut rest) = (0.0, -1.0, [0.0; 2]);
                    let mut add = |a: [f64; 2]| { chi += (a[0] - a[1]).powi(2) / (a[0] + a[1]); free += 1.0; };
                    let texts = c.len();
                    for a in c.values() { if a[0] + a[1] >= 10.0 { add(*a); } else { rest[0] += a[0]; rest[1] += a[1]; } }
                    if rest[0] + rest[1] >= 10.0 { add(rest); }
                    println!("  the first {j} words: {texts} different beginnings, chi squared {chi:.1} with {free} degrees of freedom{}", if free > 0.0 && (chi - free) / (2.0 * free).sqrt() > 4.0 { " UNLIKE" } else { "" });
                }
                continue;
            }
            Some("fault") => { e.spoil = Some(num(1)?.max(1)); continue; }
            Some("rest") => { std::thread::sleep(Duration::from_secs(num(1)? as u64)); continue; }
            Some("lanes") => { e.most_lanes = num(1)?.clamp(1, LANES); println!("{line}"); continue; }
            // chunks of so many tokens in so many lanes, with so many parts of the staging area; 0: as with two cards
            Some("long") => {
                e.settle();
                e.long = Long { t: (num(1)? / CHUNK * CHUNK).min(e.cpu_lat.len() / L), lanes: num(2).unwrap_or(2).clamp(1, LANES), parts: num(3).unwrap_or(PARTS).max(PARTS) };
                println!("{line}: {} tokens in {} lanes; {} of {} slots", e.long.t, e.long.lanes, if e.long.t > 0 { e.long.slots() } else { 0 }, e.middle.len());
                continue;
            }
            Some("sort") => {
                // everybody out, then the busiest ones in, where contexts come last: at the edge the next long text would push out just those
                e.settle();
                let n = e.cache.on_main();
                for s in 0..e.cache.slots.len() { if e.cache.slots[s] >= 0 { let old = e.cache.slots[s] as usize; (e.cache.table[old], e.cache.slots[s]) = (-1, FREE); } }
                e.main.push_table(&e.cache.table);
                let mut best: Vec<usize> = (0..ALL).filter(|&x| e.cache.table[x] == -1).collect();
                best.sort_by(|&a, &b| e.cache.score(b).total_cmp(&e.cache.score(a)));
                let mut free: Vec<usize> = (0..e.cache.slots.len()).filter(|&s| e.cache.slots[s] == FREE).collect();
                free.sort_by_key(|&s| if e.rooms.is_some() { e.cache.slots.len() - s } else { s.abs_diff(e.cache.slots.len() / 2) });
                let list: Vec<(usize, usize)> = best.into_iter().zip(free).take(num(1).unwrap_or(n)).collect();
                e.fill(&list)?;
                e.main.push_table(&e.cache.table);
                println!("{line}: {} instead of {n} experts on the main card, set {:08x}", e.cache.on_main(), list.iter().map(|x| x.0 as u64).fold(0u64, |h, x| h ^ (x + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(x as u32 % 64)) as u32);
                continue;
            }
            Some("layout") => {
                let scattered = w.get(1) == Some(&"blocks");
                if !scattered && e.chats.len() > 2 { println!("{line}: only two chats have an end each"); continue; }
                for i in 0..e.chats.len() { e.clear(i); e.fit(i, 0); }
                e.settle();
                e.main.s.sync();
                unsafe { (*(Arc::as_ptr(&e.main) as *mut Main)).lay_out(scattered); } // nobody launches anything now
                e.rooms = scattered.then(|| Rooms::new(e.chats.len(), e.chats.len() * e.opt.ctx.div_ceil(KV_POS)));
                deep = vec![];
                println!("{line}");
                continue;
            }
            Some("kernels") => {
                let code = std::fs::read(w.get(1).ok_or("which file?")?).map_err(|x| x.to_string())?;
                e.settle();
                e.main.s.sync();
                if let Some(h) = &e.helper { hip::with(hip::HELPER, || h.sync()); }
                // nobody launches anything now
                unsafe { (*(Arc::as_ptr(&e.main) as *mut Main)).other_kernels(&code)?; if let Some(h) = &e.helper { (*(Arc::as_ptr(h) as *mut Helper)).other_kernels(&code)?; } }
                println!("kernels from {}", w[1]);
                continue;
            }
            Some("read" | "write" | "both" | "ask") => {}
            _ => { println!("{line}: what?"); continue; }
        }
        let (kind, a, b) = (w[0], num(1)?, num(2).unwrap_or(0));
        // what comes before the clock starts
        let mut texts = vec![];
        if kind == "ask" {
            for i in 0..a.min(e.chats.len()) {
                let x = crate::question(&tk, num(3)? + i)?;
                let keep = x.len() - 1;
                e.clear(i);
                e.teach(i, &x[..keep], 0)?;
                texts.push((i, x, keep, b));
            }
        } else if kind != "read" {
            for i in 0..if kind == "write" { a.min(e.chats.len()) } else { 1 } {
                let i = if kind == "both" { 1 } else { i };
                let x = next(600);
                e.teach(i, &x[..600], 0)?;
                texts.push((i, x, 600, if kind == "write" { b } else { b }));
            }
        }
        if kind == "read" || kind == "both" { let x = [&deep[..], &next(a)[deep.len().min(1)..]].concat(); texts.push((0, x, deep.len(), 0)); }
        e.settle();
        e.main.s.sync();
        scope::watch(watch.is_some());
        let (t0, passes, jobs, energy, lent) = (Instant::now(), e.stats.passes, e.crew.pool.jobs(), joules(), e.totals.lent);
        let got: Vec<Got> = texts.iter().map(|(i, x, keep, max)| { if *keep == 0 { e.clear(*i); } e.job(*i, x, *keep, *max, sp) }).collect();
        e.all_done()?;
        let all = ms(t0);
        let watts = (joules() - energy) / all * 1e3;
        scope::watch(false);
        let written: usize = got.iter().map(|g| g.lock().unwrap().0.len()).sum();
        let (guesses, right) = got.iter().filter_map(|g| g.lock().unwrap().1.as_ref().map(|x| (x.stats.guesses, x.stats.right))).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let mark = got.iter().flat_map(|g| g.lock().unwrap().0.clone()).fold(0xCBF2_9CE4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01B3)) as u32;
        let bits = if kind == "read" || kind == "both" { e.main.s.sync(); let k = e.take(e.main.state(0, e.chats[0].ring), STATE); let c = e.main.chunk_scores(e.last, 0); format!(", state {:08x}, scores {:08x}", k.sums.iter().fold(0, |h, x| (h ^ x).wrapping_mul(0x100_0000_01B3)) as u32, c.iter().fold(0u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01B3)) as u32) } else { String::new() };
        println!("{line}: {all:.1} ms{}{}{bits}", if kind == "read" || kind == "both" { format!(", read {:.0} tok/s, {} experts copied for it", a as f64 / all * 1e3, e.totals.lent - lent) } else { String::new() },
            if written > 0 { format!(", wrote {written} in {} passes, {:.1} tok/s, {:.2} ms per pass, {right} of {guesses} guesses right, text {mark:08x}, {} jobs and {watts:.0} W on the processor", e.stats.passes - passes, written as f64 / all * 1e3, all / (e.stats.passes - passes) as f64, e.crew.pool.jobs() - jobs) } else { String::new() });
        if let Some(f) = watch.take() {
            e.main.s.sync();
            if let Some(h) = &e.helper { hip::with(hip::HELPER, || h.sync()); }
            println!("{} notes in {f}", scope::write(&f)?);
        }
        std::io::stdout().flush().ok();
    }
    Ok(())
}

/// Energy the processor has used so far.
fn joules() -> f64 { std::fs::read_to_string("/sys/class/powercap/intel-rapl:0/energy_uj").ok().and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * 1e-6 }
