// The processor (a Ryzen 5 1600X: six cores in two halves, AVX2 on 128-bit units): its cores, and the thread pool that computes the few
// experts neither card holds. Their maths is in nemochonk/experts.rs and avx2.rs.
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Whether this processor can run the experts' maths.
pub fn check() -> Result<(), String> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") { Ok(()) } else { Err("this processor is too old: AVX2, FMA and F16C are needed".into()) }
}

/// Sixteen numbers as two halves: their sums, one by one and all together, added up in the order of _mm512_reduce_add_ps.
#[inline]
#[target_feature(enable = "avx2")]
pub fn add2(a: [__m256; 2], b: [__m256; 2]) -> [__m256; 2] { [_mm256_add_ps(a[0], b[0]), _mm256_add_ps(a[1], b[1])] }
#[inline]
#[target_feature(enable = "avx2")]
pub fn sum16(a: [__m256; 2]) -> f32 {
    let a = _mm256_add_ps(a[0], a[1]);
    let a = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)))
}

pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn by8(src: *const u16, dst: *mut f32, n: usize) { for i in (0..n).step_by(8) { _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as _))); } }
    by8(src, dst, n)
}
/// y += a * x
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn by8(a: f32, x: *const f32, y: *mut f32, n: usize) { let a = _mm256_set1_ps(a); for i in (0..n).step_by(8) { _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(a, _mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(y.add(i)))); } }
    by8(a, x, y, n)
}

// ---------------------------------------------------------------- thread pool
/// Ticks (3.6 GHz) that a worker looks for another job before it sleeps: a millisecond.
const AWAKE: u64 = 3_600_000;
type Job = *const (dyn Fn(usize) + Sync);
struct Shared {
    next: AtomicU64, // job number << 32 | next task: one word, so a late thread can never take a task of another job
    job: std::cell::UnsafeCell<(Job, usize)>,
    done: AtomicUsize,
    asleep: AtomicUsize, // workers that a new job has to wake
    pub jobs: AtomicU64,
    lock: Mutex<()>,
    wake: Condvar,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

#[derive(Clone)]
pub struct Pool { s: Arc<Shared> }

extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
}
/// The hardware threads of every physical core as a mask, bit n for thread n, fast cores first. Only the first 64 threads.
pub fn cores() -> &'static [usize] {
    static CORES: OnceLock<Vec<usize>> = OnceLock::new();
    CORES.get_or_init(find_cores)
}
/// A list of Linux like "0,16" or "0-1,8" as a mask.
fn mask_of(list: &str) -> usize {
    let n = |x: &str| x.trim().parse::<usize>().ok();
    list.trim().split(',').filter_map(|p| match p.split_once('-') { Some((a, b)) => Some((n(a)?, n(b)?)), None => Some((n(p)?, n(p)?)) })
        .flat_map(|(a, b)| a..=b.min(63)).filter(|&i| i < 64).fold(0, |m, i| m | 1 << i)
}
fn find_cores() -> Vec<usize> {
    let read = |i: usize, what: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/{what}")).ok();
    let mut all: Vec<(u32, usize)> = vec![];
    for i in 0..64 {
        let Some(m) = read(i, "topology/thread_siblings_list").map(|s| mask_of(&s)).filter(|&m| m != 0) else { continue };
        // the capacity tells fast cores from slow ones where there are both; elsewhere there is no such file, or all are the same
        if !all.iter().any(|c| c.1 == m) { all.push((read(i, "cpu_capacity").and_then(|s| s.trim().parse().ok()).unwrap_or(0), m)); }
    }
    all.sort_by_key(|c| std::cmp::Reverse(c.0));
    all.into_iter().map(|c| c.1).collect()
}
/// Keeps the calling thread on one physical core, either hardware thread, at raised priority. Pinned to a single hardware
/// thread at normal priority it now and then lost it to another program for a 25 ms time slice, and every token waited.
pub fn pin(core: usize) {
    unsafe {
        if let Some(m) = cores().get(core) { sched_setaffinity(0, std::mem::size_of::<usize>(), m); }
        setpriority(0, 0, -5); // needs CAP_SYS_NICE; without it nothing changes
    }
}

/// The calling thread works when nobody else wants the processor.
pub fn modest() { unsafe { setpriority(0, 0, 10); } }

impl Pool {
    /// `threads` workers including the caller of `run`, each on a core of its own, the caller's being the first.
    pub fn new(threads: usize) -> Pool { Pool::from("expert", threads, 1) }
    /// The others are on the cores from `first` on.
    pub fn from(name: &str, threads: usize, first: usize) -> Pool {
        fn none(_: usize) {}
        let s = Arc::new(Shared {
            next: AtomicU64::new(0), job: std::cell::UnsafeCell::new((&none as &(dyn Fn(usize) + Sync) as Job, 0)),
            done: AtomicUsize::new(0), asleep: AtomicUsize::new(0), jobs: AtomicU64::new(0), lock: Mutex::new(()), wake: Condvar::new(),
        });
        for c in 1..threads {
            let s = s.clone();
            std::thread::Builder::new().name(format!("{name} {c}")).spawn(move || {
                pin(first + c - 1);
                let mut seen = 0u64;
                loop {
                    let since = unsafe { _rdtsc() };
                    while s.next.load(Acquire) >> 32 == seen {
                        _mm_pause();
                        // Where one layer had a job others soon have, and waking up costs them time. Later on a core that spins only takes 6 W.
                        if unsafe { _rdtsc() }.wrapping_sub(since) > AWAKE {
                            let g = s.lock.lock().unwrap();
                            s.asleep.fetch_add(1, SeqCst); // first this, then the look: `run` does it the other way round, so one of the two notices
                            if s.next.load(SeqCst) >> 32 == seen { drop(s.wake.wait(g).unwrap()); }
                            s.asleep.fetch_sub(1, SeqCst);
                        }
                    }
                    seen = s.next.load(Acquire) >> 32;
                    let (job, n) = unsafe { std::ptr::read_volatile(s.job.get()) };
                    work(&s, seen, job, n);
                }
            }).unwrap();
        }
        Pool { s }
    }
    pub fn jobs(&self) -> u64 { self.s.jobs.load(Relaxed) }
    /// Runs f(0..n) across the pool and returns when all are done. One caller at a time.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 { return; }
        let s = &self.s;
        s.done.store(0, Relaxed);
        let job: Job = unsafe { std::mem::transmute(f as *const _) };
        // Close the old job first, so a late thread that reads the new job's size cannot take a task under the old number.
        s.next.store(s.next.load(Relaxed) | 0xFFFF_FFFF, SeqCst);
        unsafe { std::ptr::write_volatile(s.job.get(), (job, n)) };
        let g = ((s.next.load(Relaxed) >> 32) + 1) & 0xFFFF_FFFF;
        s.jobs.fetch_add(1, Relaxed);
        s.next.store(g << 32, SeqCst);
        if s.asleep.load(SeqCst) > 0 { drop(s.lock.lock().unwrap()); s.wake.notify_all(); }
        work(s, g, job, n);
        while s.done.load(Acquire) < n { _mm_pause(); }
    }
}
fn work(s: &Shared, g: u64, job: Job, n: usize) {
    loop {
        let v = s.next.load(Acquire);
        if v >> 32 != g || (v & 0xFFFF_FFFF) as usize >= n { return; }
        if s.next.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_err() { continue; }
        unsafe { (*job)((v & 0xFFFF_FFFF) as usize) };
        s.done.fetch_add(1, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn finds_the_cores() {
        let c = cores();
        assert!(!c.is_empty());
        for (i, a) in c.iter().enumerate() { assert!(*a != 0); for b in &c[..i] { assert!(a & b == 0, "two cores share a hardware thread"); } }
    }
    #[test] fn lists_of_threads() {
        for (s, m) in [("0,16\n", 1 | 1 << 16), ("0-1\n", 3), ("3", 8), ("0-1,8-9", 0x303), ("", 0), ("64,65", 0), ("62-65", 3 << 62)] { assert_eq!(mask_of(s), m, "{s:?}"); }
    }
    #[test] fn every_task_runs_once() {
        let p = Pool::new(4);
        for n in [1, 3, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, &|i| { hits[i].fetch_add(1, Relaxed); });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
        }
    }
}
