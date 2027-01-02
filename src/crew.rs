// The threads beside the engine's own: one computes the experts that are on neither card while the cards write, one queues the helper card's
// part of every pass, one carries experts from RAM to the main card. All of them sleep while nobody writes.
use crate::cpu::{self, Pool};
use crate::gguf::Gguf;
use crate::hip::{self, Event, Ferry, Ptr, Stream, MAIN};
use crate::nemochonk::experts::{self as maths, I, L, PARTS, PIECES, SLOT};
use crate::nemochonk::helper_card::Helper;
use crate::nemochonk::main_card::{seq_of, Main, Sign, KX, VT};
use crate::nemochonk::model::{EXPERTS, MOE};
use crate::nemochonk::words::Draw;
use crate::store::{differences, repair};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// A number that threads wait for. They look for it for some microseconds and then sleep: waking up takes a few more, and a core that spins
/// takes 6 W.
pub struct Bell { n: AtomicU64, asleep: AtomicUsize, lock: Mutex<()>, wake: Condvar }
impl Bell {
    pub fn new() -> Bell { Bell { n: AtomicU64::new(0), asleep: AtomicUsize::new(0), lock: Mutex::new(()), wake: Condvar::new() } }
    pub fn ring(&self, n: u64) { self.n.store(n, SeqCst); if self.asleep.load(SeqCst) > 0 { drop(self.lock.lock().unwrap()); self.wake.notify_all(); } }
    /// The next number after `seen`.
    pub fn wait(&self, seen: u64) -> u64 {
        for _ in 0..400 { let n = self.n.load(Acquire); if n != seen { return n; } std::hint::spin_loop(); }
        let mut g = self.lock.lock().unwrap();
        self.asleep.fetch_add(1, SeqCst); // first this, then the look: `ring` does it the other way round, so one of the two notices
        while self.n.load(SeqCst) == seen { g = self.wake.wait(g).unwrap(); }
        self.asleep.fetch_sub(1, SeqCst);
        self.n.load(Acquire)
    }
}
/// Spins until `f` is true; false if that takes longer than `most` seconds.
pub fn until(most: f64, f: impl Fn() -> bool) -> bool {
    let mut n = 0u32;
    let mut t0 = None;
    while !f() {
        n += 1;
        if n % 4096 == 0 { let t = *t0.get_or_insert_with(Instant::now); if t.elapsed().as_secs_f64() > most { return false; } }
        std::hint::spin_loop();
    }
    true
}

/// A pass to the crew: its number and how many tokens it has.
fn order(step: u64, n: usize) -> u64 { step << 8 | n as u64 }
fn read(order: u64) -> (u64, usize) { (order >> 8, (order & 255) as usize) }

pub enum Load {
    /// Experts to their places on the main card; then `done` is set.
    Swap { list: Vec<(usize, Ptr)>, done: Arc<AtomicBool> },
    /// The same for the staging area of a prompt: not before Sign::StageOut has reached `after`; then Sign::StageIn gets `ready`.
    Stage { list: Vec<(usize, Ptr)>, after: u32, ready: u32 },
}

pub struct Crew { pub pool: Pool, cold: Arc<Bell>, far: Option<Arc<Bell>>, /// how the words of the pass are drawn, for the helper
    draw: Arc<Mutex<Option<Draw>>>, /// orders the threads are through with
    cold_done: Arc<AtomicU64>, far_done: Arc<AtomicU64>, mover: mpsc::Sender<Load>, last: u64 }
impl Crew {
    pub fn new(main: Arc<Main>, helper: Option<Arc<Helper>>, file: &'static Gguf, threads: usize) -> Crew {
        let pool = Pool::new(threads);
        let (cold, cold_done, far_done) = (Arc::new(Bell::new()), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        { let (main, bell, done, pool) = (main.clone(), cold.clone(), cold_done.clone(), pool.clone()); std::thread::Builder::new().name("cold experts".into()).spawn(move || cold_experts(&main, &bell, &done, &pool)).unwrap(); }
        let draw = Arc::new(Mutex::new(None::<Draw>));
        let far = helper.map(|h| {
            let draw = draw.clone();
            let bell = Arc::new(Bell::new());
            let (b, done) = (bell.clone(), far_done.clone());
            std::thread::Builder::new().name("helper card".into()).spawn(move || {
                hip::on(hip::HELPER);
                let mut seen = 0;
                loop { seen = b.wait(seen); let (step, n) = read(seen); h.pass(step, n); let d = draw.lock().unwrap().take(); if let Some(d) = d { h.draw(&d); } done.store(seen, Release); }
            }).unwrap();
            bell
        });
        let (mover, orders) = mpsc::channel();
        std::thread::Builder::new().name("mover".into()).spawn(move || carry(&main, file, orders)).unwrap();
        Crew { pool, cold, far, draw, cold_done, far_done, mover, last: 0 }
    }
    /// The pass `d.step` over `d.n` tokens is about to be queued on the main card.
    pub fn pass(&mut self, d: &Draw) {
        self.last = order(d.step, d.n);
        if d.far > 0 { *self.draw.lock().unwrap() = Some(*d); }
        self.cold.ring(self.last);
        if let Some(f) = &self.far { f.ring(self.last); }
    }
    /// Whether everyone is through with the last pass, waiting up to `most` seconds. Only then may the mails be written again.
    pub fn over(&self, most: f64) -> bool { until(most, || self.cold_done.load(Acquire) == self.last && (self.far.is_none() || self.far_done.load(Acquire) == self.last)) }
    pub fn load(&self, l: Load) { self.mover.send(l).expect("the mover thread is gone"); }
}

/// Answers the main card's mails for the experts that are on neither card.
fn cold_experts(main: &Main, bell: &Bell, done: &AtomicU64, pool: &Pool) {
    cpu::pin(0);
    let (post, store) = (main.post, &main.m.store);
    let mut mid = vec![0f32; VT * KX * I];
    let mut part = vec![0f32; VT * KX * L];
    let mut lat = vec![[0f32; L]; VT];
    let mut seen = 0;
    loop {
        seen = bell.wait(seen);
        let (step, n) = read(seen);
        'pass: for mi in 0..MOE {
            let want = seq_of(step, mi);
            let mut cold: [(usize, f32, usize); VT * KX] = [(0, 0.0, 0); VT * KX]; // expert, weight, token
            let mut nc = 0;
            for t in 0..n {
                let m = post.mail(mi, t);
                let mut spins = 0u32;
                while (m.seq.load(Acquire).wrapping_sub(want) as i32) < 0 {
                    spins += 1;
                    if spins % 1024 == 0 && post.trouble().load(Relaxed) != 0 { break 'pass; }
                    std::hint::spin_loop();
                }
                let r = unsafe { std::ptr::read_volatile(&(m.ids, m.wts, m.slots)) };
                let before = nc;
                for j in 0..KX { if r.2[j] == -1 { cold[nc] = (mi * EXPERTS + r.0[j] as usize, r.1[j], t); nc += 1; } }
                if nc > before { lat[t] = m.lat; }
            }
            if nc == 0 { continue; }
            // Tokens that share an expert share one read of it from RAM: `of[u]` lists the entries of expert u.
            let mut of = [(0usize, [0usize; VT], 0usize); VT * KX];
            let mut nu = 0;
            for e in 0..nc {
                let u = (0..nu).find(|&u| of[u].0 == cold[e].0).unwrap_or(nu);
                if u == nu { of[u] = (cold[e].0, [0; VT], 0); nu += 1; }
                let o = &mut of[u];
                o.1[o.2] = e;
                o.2 += 1;
            }
            let (ip, pp, cold, lat, of) = (mid.as_mut_ptr() as usize, part.as_mut_ptr() as usize, &cold, &lat, &of);
            // One job for both layers: where an expert's first is done its second can begin, while others are still at their first.
            #[repr(align(64))] struct Did(AtomicU32);
            let did: [Did; VT * KX] = std::array::from_fn(|_| Did(AtomicU32::new(0)));
            pool.run(nu * (PARTS + PIECES), &|j| unsafe {
                let (mut x, mut y) = ([std::ptr::null(); VT], [std::ptr::null_mut(); VT]);
                if j < nu * PARTS {
                    let (u, q) = (j / PARTS, j % PARTS);
                    let o = &of[u];
                    for (i, &e) in o.1[..o.2].iter().enumerate() { (x[i], y[i]) = (lat[cold[e].2].as_ptr(), (ip as *mut f32).add(e * I)); }
                    maths::first(store.at(o.0), &x[..o.2], q * I / PARTS, (q + 1) * I / PARTS, &y[..o.2]);
                    did[u].0.fetch_add(1, Release);
                    return;
                }
                let (u, q) = ((j - nu * PARTS) / PIECES, (j - nu * PARTS) % PIECES);
                while did[u].0.load(Acquire) < PARTS as u32 { std::hint::spin_loop(); }
                let o = &of[u];
                for (i, &e) in o.1[..o.2].iter().enumerate() { (x[i], y[i]) = ((ip as *const f32).add(e * I), (pp as *mut f32).add(e * L)); }
                maths::second(store.at(o.0), &x[..o.2], q, &y[..o.2]);
            });
            for t in 0..n {
                let mut sum = [0f32; L];
                for e in 0..nc { if cold[e].2 == t { unsafe { cpu::axpy(cold[e].1, part.as_ptr().add(e * L), sum.as_mut_ptr(), L) }; } }
                unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr(), post.cpu_at(mi, t) as *mut f32, L); }
            }
            post.cold(mi).store(want, Release);
        }
        done.store(seen, Release);
    }
}

/// Compares an expert in RAM with the checksum of its bytes in the model file. This PC has a memory cell that forgets (see docs/DESIGN.md), and
/// nothing else would notice: a changed expert is read again, into other memory.
pub fn check(main: &Main, file: &Gguf, e: usize) {
    let store = &main.m.store;
    if store.sound(e) { return; }
    let at = store.at(e);
    let bad = unsafe { std::slice::from_raw_parts(at, SLOT) }.to_vec();
    let mut good = vec![0u8; SLOT];
    let again = main.m.read_again(file, e, good.as_mut_ptr());
    eprintln!("MEMORY ERROR: expert {e} has changed in RAM since it was loaded: {}", differences(&bad, &good, at));
    match again.and_then(|_| repair(at, &bad, &good)) {
        Ok(n) => eprintln!("  repaired from the model file; {n} page(s) of RAM will not be used again until the engine ends"),
        Err(x) => eprintln!("  it could not be repaired: {x}"),
    }
}

const FEW: usize = 8;
/// Copies experts to the main card, each checked on the way. In between it checks all of those in RAM, over and over, four per second: the
/// processor calculates with them where they are.
fn carry(main: &Main, file: &Gguf, orders: mpsc::Receiver<Load>) {
    hip::on(MAIN);
    let (s, ferry, ev, post, store) = (Stream::new(), Ferry::new(), Event::new(), main.post, &main.m.store);
    // Two threads are nearly as quick as the RAM: of more, each only takes time from the processor's experts.
    let pool = Pool::from("mover", 2, cpu::cores().len().saturating_sub(1));
    let copy = |list: &[(usize, Ptr)]| {
        let to: Vec<Ptr> = list.iter().map(|x| x.1).collect();
        // what was damaged has been repaired once `check` is over
        let fill = |i: usize, to: *mut u8| { let e = list[i].0; for _ in 0..3 { if store.copy(e, to) { return; } if store.sound(e) { eprintln!("MEMORY ERROR: expert {e} came out of RAM wrong, and right when it was read again"); } check(main, file, e); } };
        // a few at a time change places while others write: they have time
        ferry.copy_all(&s, &to, SLOT, (list.len() > FEW).then_some(&pool), &fill);
        s.record(ev);
        ev.wait();
    };
    let (mut next, mut last) = (0, Instant::now());
    loop {
        let o = match orders.recv_timeout(Duration::from_millis(250)) { Ok(o) => Some(o), Err(mpsc::RecvTimeoutError::Timeout) => None, Err(_) => return };
        match o {
            Some(Load::Swap { list, done }) => { copy(&list); done.store(true, Release); }
            Some(Load::Stage { list, after, ready }) => {
                until(5.0, || (post.sign(Sign::StageOut).load(Acquire).wrapping_sub(after) as i32) >= 0 || post.trouble().load(Relaxed) != 0);
                copy(&list);
                post.sign(Sign::StageIn).store(ready, Release);
                continue; // the next part is probably waited for
            }
            None => {}
        }
        if last.elapsed() < Duration::from_millis(250) { continue; }
        last = Instant::now();
        if let Some(e) = (0..MOE * EXPERTS).map(|i| (next + i) % (MOE * EXPERTS)).find(|&e| store.in_ram(e)) { check(main, file, e); next = e + 1; }
    }
}
