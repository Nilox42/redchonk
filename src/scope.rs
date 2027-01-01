// When every kernel and every copy of both cards ended, on one clock: for the command `lab`. While nobody asks, a launch costs one look at a
// flag. While it runs, a tiny kernel after each launch writes the card's clock into page-locked RAM, some 3 us each.
use crate::hip::{self, Card, Kernel, Module, Ptr, Stream};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const MOST: usize = 1 << 17;
static ON: AtomicBool = AtomicBool::new(false);
static SCOPE: OnceLock<Scope> = OnceLock::new();
static NAMES: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);
struct Note { i: usize, card: Card, stream: usize, what: String, queued: f64 }
struct Scope { at: usize, next: AtomicUsize, notes: Mutex<Vec<Note>>, kernels: [Kernel; 2], /// microseconds of this clock when the cards' clocks were 0
    zero: [f64; 2], begun: Instant }

/// Remembers what a kernel is called.
pub fn name(k: usize, name: &str) { NAMES.lock().unwrap().get_or_insert_with(HashMap::new).insert(k, name.to_string()); }

/// Call this after each launch (`kernel`) or copy.
#[inline] pub fn after(s: &Stream, kernel: Option<usize>, what: &str) { if ON.load(Relaxed) { note(s, kernel, what); } }
#[cold] fn note(s: &Stream, kernel: Option<usize>, what: &str) {
    let x = SCOPE.get().unwrap();
    if kernel.is_some_and(|k| x.kernels.iter().any(|s| s.id() == k)) { return; }
    let i = x.next.fetch_add(1, Relaxed);
    if i >= MOST { return; }
    let what = kernel.and_then(|k| NAMES.lock().unwrap().as_ref().and_then(|n| n.get(&k).cloned())).unwrap_or(what.to_string());
    x.notes.lock().unwrap().push(Note { i, card: s.card(), stream: s.id(), what, queued: x.begun.elapsed().as_secs_f64() * 1e6 });
    s.launch(x.kernels[s.card() as usize], (1, 1), 1, &((x.at + i * 8) as Ptr));
}
/// Once, while the cards are idle.
pub fn begin() {
    let at = hip::host_alloc(MOST * 8, true) as usize;
    let begun = Instant::now();
    let both = |c: Card| hip::with(c, || {
        let m = Module::load(hip::nemochonk()).unwrap();
        let (k, s) = (m.get("d_stamp"), Stream::new());
        std::mem::forget(m);
        // the quickest answer is the one that says best when the clock was read
        let zero = (0..50).map(|_| {
            let cell = unsafe { std::sync::atomic::AtomicU64::from_ptr(at as *mut u64) };
            cell.store(0, SeqCst);
            s.launch(k, (1, 1), 1, &(at as Ptr));
            s.hand_over();
            while cell.load(Acquire) == 0 { std::hint::spin_loop(); }
            begun.elapsed().as_secs_f64() * 1e6 - cell.load(Acquire) as f64 / 100.0
        }).fold(f64::MAX, f64::min);
        s.sync();
        (k, zero)
    });
    let m = both(hip::MAIN);
    let h = if hip::helped() { both(hip::HELPER) } else { m };
    unsafe { std::ptr::write_bytes(at as *mut u8, 0, 8); }
    let _ = SCOPE.set(Scope { at, next: AtomicUsize::new(0), notes: Mutex::new(vec![]), kernels: [m.0, h.0], zero: [m.1, h.1], begun });
}
pub fn watch(on: bool) { if SCOPE.get().is_some() { ON.store(on, Relaxed); } }
/// Everything so far, once the cards are idle: card, stream, when it was queued, when it was over (microseconds), what.
pub fn write(file: &str) -> Result<usize, String> {
    let x = SCOPE.get().ok_or("nothing was watched")?;
    let mut notes = x.notes.lock().unwrap();
    let mut t = String::new();
    for n in notes.iter() {
        let v = unsafe { std::ptr::read_volatile((x.at + n.i * 8) as *const u64) };
        if v == 0 { continue; }
        let end = v as f64 / 100.0 + x.zero[n.card as usize];
        t += &format!("{} {:x} {:.2} {:.2} {}\n", ["main", "helper"][n.card as usize], n.stream, n.queued, end, n.what);
    }
    std::fs::write(file, t).map_err(|e| format!("{file}: {e}"))?;
    let n = notes.len();
    notes.clear();
    unsafe { std::ptr::write_bytes(x.at as *mut u8, 0, MOST * 8); }
    x.next.store(0, SeqCst);
    Ok(n)
}
