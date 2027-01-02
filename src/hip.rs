#![allow(dead_code)]
// The slice of the HIP runtime RedChonk uses, loaded at run time (libamdhip64.so; nothing is linked), for two cards.
//
// MAIN runs the dense layers, both chats' memory and the busiest experts; HELPER computes the experts that lie on it. HIP keeps a "current
// device" per thread: `on` sets it. Memory, streams, events and modules belong to the card that was current when they were made; a
// stream remembers its card. The cards cannot reach each other's memory (canAccessPeer = 0 here): what they share is page-locked RAM.
use crate::cpu::Pool;
use crate::scope;
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

pub type Ptr = u64; // a device address: plain 64-bit pointers, page-locked RAM included (that has the same address on both cards)
type H = *mut c_void;

extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> H;
    fn dlsym(handle: H, symbol: *const c_char) -> H;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: i32 = 2;

macro_rules! hip_api {
    ($($name:ident : fn($($t:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($t),*) -> i32,)* hipGetErrorString: unsafe extern "C" fn(i32) -> *const c_char }
        impl Api {
            unsafe fn load(m: H) -> Result<Api, String> {
                Ok(Api {
                    $($name: std::mem::transmute::<H, unsafe extern "C" fn($($t),*) -> i32>(sym(m, stringify!($name))?),)*
                    hipGetErrorString: std::mem::transmute::<H, unsafe extern "C" fn(i32) -> *const c_char>(sym(m, "hipGetErrorString")?),
                })
            }
        }
    };
}

hip_api! {
    hipInit: fn(u32);
    hipSetDevice: fn(i32);
    hipGetDeviceCount: fn(*mut i32);
    hipGetDevicePropertiesR0600: fn(*mut c_void, i32);
    hipDeviceGetPCIBusId: fn(*mut c_char, i32, i32);
    hipMemGetInfo: fn(*mut usize, *mut usize);
    hipMalloc: fn(*mut H, usize);
    hipFree: fn(H);
    hipHostMalloc: fn(*mut H, usize, u32);
    hipHostFree: fn(H);
    hipHostRegister: fn(H, usize, u32);
    hipHostUnregister: fn(H);
    hipHostGetDevicePointer: fn(*mut H, H, u32);
    hipStreamCreateWithFlags: fn(*mut H, u32);
    hipStreamSynchronize: fn(H);
    hipStreamWaitEvent: fn(H, H, u32);
    hipEventCreateWithFlags: fn(*mut H, u32);
    hipEventDestroy: fn(H);
    hipEventRecord: fn(H, H);
    hipEventQuery: fn(H);
    hipEventSynchronize: fn(H);
    hipMemcpyAsync: fn(H, H, usize, i32, H);
    hipMemsetAsync: fn(H, i32, usize, H);
    hipModuleLoadData: fn(*mut H, *const c_void);
    hipModuleGetFunction: fn(*mut H, H, *const c_char);
    hipModuleLaunchKernel: fn(H, u32, u32, u32, u32, u32, u32, u32, H, *mut *mut c_void, *mut *mut c_void);
}

unsafe fn sym(m: H, name: &str) -> Result<H, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(m, c.as_ptr());
    if p.is_null() { return Err(format!("libamdhip64.so has no {name}")); }
    Ok(p)
}

static API: OnceLock<Api> = OnceLock::new();
fn api() -> &'static Api { API.get().expect("hip::init was not called") }

#[track_caller]
fn ck(r: i32, what: &str) {
    if r != 0 {
        let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy();
        panic!("HIP {what} failed: {s} ({r})");
    }
}
fn try_ck(r: i32, what: &str) -> Result<(), String> {
    if r == 0 { return Ok(()); }
    let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy().into_owned();
    Err(format!("HIP {what}: {s} (error {r})"))
}

/// Finds the ROCm folder: REDCHONK_ROCM, `rocm` beside any parent folder of the program, or /opt/rocm.
pub fn rocm_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("REDCHONK_ROCM") { return Some(p.into()); }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().map(|a| a.join("rocm")).find(|p| hip_library_in(p).is_some()).or_else(|| Some(PathBuf::from("/opt/rocm")).filter(|p: &PathBuf| hip_library_in(p).is_some()))
}

/// The HIP runtime shared library inside a Linux ROCm folder (lib/libamdhip64.so.7, lib/libamdhip64.so, ...).
fn hip_library_in(dir: &Path) -> Option<PathBuf> {
    let names = ["lib/libamdhip64.so.7", "lib/libamdhip64.so", "bin/libamdhip64.so.7", "bin/libamdhip64.so"];
    names.iter().map(|n| dir.join(n)).find(|p| p.exists())
        .or_else(|| std::fs::read_dir(dir.join("lib")).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("libamdhip64.so"))))
}

/// (NemoChonk's kernels, the draft model's), compiled by build.rs for gfx1100, the chip of both cards.
static NEMOCHONK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemochonk.co"));
static DRAFTER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/drafter.co"));
pub fn nemochonk() -> &'static [u8] { NEMOCHONK }
pub fn drafter() -> &'static [u8] { DRAFTER }
const CHIP: &str = "gfx1100";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Card { Main = 0, Helper = 1 }
pub use Card::{Helper as HELPER, Main as MAIN};
pub struct Gpu { index: i32, pub name: String, pub chip: String, pub total: usize, pub pci: String, /// see `way`
    pub way: f64 }
static CARDS: OnceLock<Vec<Gpu>> = OnceLock::new(); // the main card, then the helper if there is one
pub fn gpu(c: Card) -> &'static Gpu { &CARDS.get().expect("hip::init was not called")[c as usize] }
/// Whether there is a second card to compute experts on.
pub fn helped() -> bool { CARDS.get().is_some_and(|c| c.len() > 1) }

/// The card's PCI address, such as "0000:07:00.0"; empty if the runtime does not say.
fn pci_of(index: i32) -> String {
    let mut s = [0u8; 32];
    if unsafe { (api().hipDeviceGetPCIBusId)(s.as_mut_ptr() as *mut c_char, s.len() as i32, index) } != 0 { return String::new(); }
    String::from_utf8_lossy(&s).trim_end_matches('\0').to_ascii_lowercase()
}
fn all() -> Vec<Gpu> {
    let mut n = 0;
    if unsafe { (api().hipGetDeviceCount)(&mut n) } != 0 { return vec![]; }
    (0..n).filter_map(|index| {
        // hipDeviceProp_tR0600 has 1472 bytes; the places of the fields used here are from hip_runtime_api.h of ROCm 10.2
        let mut p = [0u64; 512];
        if unsafe { (api().hipGetDevicePropertiesR0600)(p.as_mut_ptr() as _, index) } != 0 { return None; }
        let b = unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, 4096) };
        let text = |at: usize| b[at..at + 256].iter().take_while(|&&c| c != 0).map(|&c| c as char).collect::<String>();
        let chip = text(1160).split(':').next().unwrap().to_string(); // without ":xnack-" and the like
        let pci = pci_of(index);
        Some(Gpu { index, name: text(0), chip, total: p[36] as usize, way: way(&pci), pci })
    }).collect()
}
/// How fast a card is reached from the processor: GT/s times lanes of the narrowest link on the way, which may be one behind the chipset. Of the
/// speeds the highest possible ones count, because links slow down while they have nothing to do. 0 if Linux does not say.
fn way(pci: &str) -> f64 {
    let Ok(card) = std::fs::canonicalize(format!("/sys/bus/pci/devices/{pci}")) else { return 0.0 };
    let number = |at: &Path, what: &str| std::fs::read_to_string(at.join(what)).ok().and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok());
    card.ancestors().map_while(|at| Some(number(at, "max_link_speed")? * number(at, "current_link_width")?)).reduce(f64::min).unwrap_or(0.0)
}
/// The main card, and the helper unless that is "none". Of the cards that are not named, the one that is reached fastest is the main one: everything but
/// the helper's own experts passes through its link.
fn choose(main: Option<&str>, helper: Option<&str>, all: Vec<Gpu>) -> Result<Vec<Gpu>, String> {
    let list = all.iter().map(|g| format!("\n  {}  {} ({}, {:.0} GiB)", g.pci, g.name, g.chip, g.total as f64 / (1u64 << 30) as f64)).collect::<String>();
    let mut left: Vec<Gpu> = all.into_iter().filter(|g| g.chip == CHIP).collect();
    if left.is_empty() { return Err(format!("no Radeon RX 7900 XTX ({CHIP}), the only card this program has code for. Found:{}", if list.is_empty() { " no AMD card at all" } else { &list })); }
    left.sort_by(|a, b| b.way.total_cmp(&a.way));
    let named = |want: Option<&str>, what: &str, left: &mut Vec<Gpu>| match want {
        None | Some("none") => Ok(None),
        Some(w) => left.iter().position(|g| g.pci == w).map(|i| Some(left.remove(i))).ok_or_else(|| format!("{what} {w}: there is no such card. Found:{list}")),
    };
    let (m, h) = (named(main, "--main", &mut left)?, named(helper, "--helper", &mut left)?);
    let mut left = left.into_iter();
    let mut out = vec![m.or_else(|| left.next()).ok_or("--helper names the only card there is")?];
    if helper != Some("none") { out.extend(h.or_else(|| left.next())); }
    Ok(out)
}

/// `main`, `helper`: PCI addresses; None: see `choose`. helper "none": the main card alone.
pub fn init(main: Option<&str>, helper: Option<&str>) -> Result<(), String> {
    if API.get().is_some() { return Ok(()); }
    let lib = if let Ok(p) = std::env::var("REDCHONK_HIP") { PathBuf::from(p) }
        else { match rocm_dir().and_then(|d| hip_library_in(&d)) { Some(p) => p, None => PathBuf::from("libamdhip64.so") } };
    let c = CString::new(lib.to_string_lossy().into_owned()).unwrap();
    // RTLD_NOW: everything resolved up front; $ORIGIN lets the runtime find the libraries beside it.
    let m = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
    if m.is_null() {
        let why = unsafe { dlerror() };
        let why = if why.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned() };
        return Err(format!("cannot load {} ({why})", lib.display()));
    }
    unsafe {
        let _ = API.set(Api::load(m)?);
        try_ck((api().hipInit)(0), "hipInit")?;
        let _ = CARDS.set(choose(main, helper, all())?);
        for i in (0..CARDS.get().unwrap().len()).rev() { // the main card last: it stays the current one
            try_ck((api().hipSetDevice)(CARDS.get().unwrap()[i].index), "hipSetDevice")?;
            (api().hipFree)(null_mut()); // warms up the context: the first hipMemGetInfo can fail without it
        }
    }
    NOW.set(Some(MAIN));
    Ok(())
}

thread_local! { static NOW: Cell<Option<Card>> = const { Cell::new(None) }; }
/// Makes `c` the current card of this thread. Every thread that calls HIP does this first; it costs nothing if it is so already.
pub fn on(c: Card) {
    if NOW.get() == Some(c) { return; }
    ck(unsafe { (api().hipSetDevice)(gpu(c).index) }, "hipSetDevice");
    NOW.set(Some(c));
}
/// The current card of this thread.
pub fn current() -> Card { NOW.get().expect("this thread never said which card it uses (hip::on)") }
/// Runs `f` with `c` as the current card.
pub fn with<R>(c: Card, f: impl FnOnce() -> R) -> R { let old = NOW.get(); on(c); let r = f(); if let Some(o) = old { on(o); } r }

/// Bytes of the current card that are free, and all it has. HIP leaves out what graphics programs hold: on a PC whose desktop runs on the card it
/// named 1 GiB too much. Linux counts everybody, so the smaller number holds.
pub fn mem_info() -> (usize, usize) {
    let (mut f, mut t) = (0usize, 0usize);
    ck(unsafe { (api().hipMemGetInfo)(&mut f, &mut t) }, "hipMemGetInfo");
    (NOW.get().and_then(|c| memory(&place(&gpu(c).pci))).map_or(f, |(all, held)| f.min(all.saturating_sub(held))), t)
}
/// Bytes that programs hold on a card, this one and the desktop among them; 0 if Linux does not say.
pub fn held(c: Card) -> usize { memory(&place(&gpu(c).pci)).map_or(0, |m| m.1) }
fn place(pci: &str) -> PathBuf { Path::new("/sys/bus/pci/devices").join(pci) }
/// All the memory of the card in this folder, and how much of it is in use.
fn memory(card: &Path) -> Option<(usize, usize)> {
    let number = |f: &str| std::fs::read_to_string(card.join(f)).ok()?.trim().parse().ok();
    Some((number("mem_info_vram_total")?, number("mem_info_vram_used")?))
}
pub fn try_malloc(n: usize) -> Result<Ptr, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipMalloc)(&mut p, n) }, "hipMalloc")?;
    Ok(p as Ptr)
}
pub fn malloc(n: usize) -> Ptr { try_malloc(n).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn free(p: Ptr) { ck(unsafe { (api().hipFree)(p as H) }, "hipFree"); }

/// The groups (tokens, weight rows) of a prompt's multiplication, and whether neighbouring groups go along the rows: then they share the
/// tokens they read, otherwise the weights. The shorter side goes first, so that the groups that run at once share both.
pub fn tiles(tokens: usize, rows: usize) -> ((u32, u32), bool) {
    let (t, r) = (tokens.div_ceil(128) as u32, rows.div_ceil(128) as u32);
    if r <= 2 * t { ((r, t), true) } else { ((t, r), false) }
}

/// Page-locked host memory. `coherent`: GPU and CPU see each other's writes while a kernel runs.
pub fn host_alloc(n: usize, coherent: bool) -> *mut u8 { try_host_alloc(n, coherent).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn try_host_alloc(n: usize, coherent: bool) -> Result<*mut u8, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipHostMalloc)(&mut p, n, if coherent { 0x4000_0000 } else { 0x8000_0000 }) }, "hipHostMalloc")?;
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, n) };
    Ok(p as *mut u8)
}
pub fn host_free(p: *mut u8) { ck(unsafe { (api().hipHostFree)(p as H) }, "hipHostFree"); }
pub fn host_register(p: *mut u8, n: usize) -> Result<Ptr, String> {
    try_ck(unsafe { (api().hipHostRegister)(p as H, n, 2) }, "hipHostRegister")?; // 2 = mapped
    let mut d = null_mut();
    try_ck(unsafe { (api().hipHostGetDevicePointer)(&mut d, p as H, 0) }, "hipHostGetDevicePointer")?;
    Ok(d as Ptr)
}
/// The address under which the GPU sees page-locked RAM.
pub fn device_ptr(p: *const u8) -> Result<Ptr, String> {
    let mut d: H = std::ptr::null_mut();
    try_ck(unsafe { (api().hipHostGetDevicePointer)(&mut d, p as H, 0) }, "hipHostGetDevicePointer")?;
    Ok(d as Ptr)
}
pub fn host_unregister(p: *mut u8) { ck(unsafe { (api().hipHostUnregister)(p as H) }, "hipHostUnregister"); }

/// Bytes over each card's link since the start: [card][0 into it, 1 out of it]. Copies count themselves; for kernels that read or write RAM,
/// whoever launches them says how much it is (`crossed`). Flags and waiting are not in it, nor what PCIe adds to every packet.
static LINKS: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
pub fn crossed(c: Card, into: usize, out: usize) { for (n, x) in LINKS[c as usize].iter().zip([into, out]) { n.fetch_add(x as u64, Relaxed); } }
pub fn links() -> [[u64; 2]; 2] { [0, 1].map(|c| [0, 1].map(|i| LINKS[c][i].load(Relaxed))) }

/// The way into VRAM for RAM that is not page-locked: piece by piece through a small page-locked ring.
/// Always for the same stream: a half of the ring is free again once that stream has passed the event at its end.
pub struct Ferry { ring: *mut u8, passed: [Event; 2], at: Cell<usize> }
impl Ferry {
    const PIECE: usize = 4 << 20;
    const HALF: usize = 4; // pieces
    pub fn new() -> Ferry { Ferry { ring: host_alloc(2 * Self::HALF * Self::PIECE, false), passed: [Event::new(), Event::new()], at: Cell::new(0) } }
    pub fn copy_h2d(&self, s: &Stream, dst: Ptr, src: *const u8, n: usize) {
        for from in (0..n).step_by(Self::PIECE) {
            let (i, n) = (self.at.get(), Self::PIECE.min(n - from));
            let half = i / Self::HALF;
            if i % Self::HALF == 0 { self.passed[half].wait(); } // returns at once the first time round
            let p = unsafe { self.ring.add(i * Self::PIECE) };
            unsafe { std::ptr::copy_nonoverlapping(src.add(from), p, n) };
            s.copy_h2d(dst + from as Ptr, p, n);
            if i % Self::HALF == Self::HALF - 1 { s.record(self.passed[half]); }
            self.at.set((i + 1) % (2 * Self::HALF));
        }
    }
    /// The same for things of `n` bytes that go to `to`: `fill` writes each into the ring, several at a time if there is a `pool`.
    pub fn copy_all(&self, s: &Stream, to: &[Ptr], n: usize, pool: Option<&Pool>, fill: &(dyn Fn(usize, *mut u8) + Sync)) {
        assert!(n <= Self::PIECE);
        let mut first = 0;
        while first < to.len() {
            let i = self.at.get();
            let half = i / Self::HALF;
            if i % Self::HALF == 0 { self.passed[half].wait(); }
            let (m, ring) = ((Self::HALF - i % Self::HALF).min(to.len() - first), self.ring as usize + i * Self::PIECE);
            let one = |j: usize| fill(first + j, (ring + j * Self::PIECE) as *mut u8);
            let copy = |j: usize| s.copy_h2d(to[first + j], (ring + j * Self::PIECE) as *const u8, n);
            match pool { Some(p) => { p.run(m, &one); (0..m).for_each(copy); } None => for j in 0..m { one(j); copy(j); } }
            if (i + m) % Self::HALF == 0 { s.record(self.passed[half]); }
            self.at.set((i + m) % (2 * Self::HALF));
            first += m;
        }
    }
}

/// A queue of one card. Its work runs in order.
#[derive(Clone, Copy)]
pub struct Stream(H, Card);
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}
#[derive(Clone, Copy)]
pub struct Event(H);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
#[derive(Clone, Copy)]
pub struct Kernel(H);
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel { pub fn id(&self) -> usize { self.0 as usize } }

impl Event {
    pub fn new() -> Event {
        let mut e = null_mut();
        ck(unsafe { (api().hipEventCreateWithFlags)(&mut e, 2) }, "hipEventCreate"); // 2 = no timing
        Event(e)
    }
    pub fn done(&self) -> bool { unsafe { (api().hipEventQuery)(self.0) == 0 } }
    pub fn free(self) { ck(unsafe { (api().hipEventDestroy)(self.0) }, "hipEventDestroy"); }
    pub fn wait(&self) { ck(unsafe { (api().hipEventSynchronize)(self.0) }, "hipEventSynchronize"); }
}

/// An event that is recorded again and again while others still wait for it: several take turns, so that none is recorded again while it is
/// pending and `record` does not have to wait.
pub struct Relay { events: Vec<Event>, now: Cell<usize> }
impl Relay {
    const TURNS: usize = 16;
    pub fn new() -> Relay { Relay { events: (0..Self::TURNS).map(|_| Event::new()).collect(), now: Cell::new(0) } }
    pub fn record(&self, s: &Stream) {
        self.now.set((self.now.get() + 1) % Self::TURNS);
        s.record(self.events[self.now.get()]);
    }
    /// The one recorded last.
    pub fn last(&self) -> Event { self.events[self.now.get()] }
}

impl Stream {
    /// For code that takes a stream and will not use it.
    pub fn nowhere() -> Stream { Stream(std::ptr::null_mut(), MAIN) }
    pub fn card(&self) -> Card { self.1 }
    pub fn id(&self) -> usize { self.0 as usize }
    pub fn new() -> Stream {
        let mut s = null_mut();
        ck(unsafe { (api().hipStreamCreateWithFlags)(&mut s, 1) }, "hipStreamCreate");
        Stream(s, current())
    }
    pub fn sync(&self) { ck(unsafe { (api().hipStreamSynchronize)(self.0) }, "hipStreamSynchronize"); }
    /// Records `e`, an event of the same card. HIP leaves re-recording a pending event undefined, so this waits for it; an event that was
    /// never recorded returns at once.
    pub fn record(&self, e: Event) {
        e.wait();
        ck(unsafe { (api().hipEventRecord)(e.0, self.0) }, "hipEventRecord");
    }
    /// Hands the queued work to the GPU, by recording one of 32 events nobody waits for, so that the wait in `record` is for the event of 32
    /// calls ago and not for the one just queued.
    pub fn hand_over(&self) {
        static MARKS: [OnceLock<[Event; 32]>; 2] = [OnceLock::new(), OnceLock::new()];
        static NEXT: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
        let c = self.1 as usize;
        self.record(MARKS[c].get_or_init(|| with(self.1, || std::array::from_fn(|_| Event::new())))[NEXT[c].fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 32]);
    }
    pub fn wait_event(&self, e: Event) { ck(unsafe { (api().hipStreamWaitEvent)(self.0, e.0, 0) }, "hipStreamWaitEvent"); }
    pub fn copy_h2d(&self, dst: Ptr, src: *const u8, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 1, self.0) }, "copy to GPU"); crossed(self.1, n, 0); scope::after(self, None, "copy_in"); }
    pub fn copy_d2h(&self, dst: *mut u8, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 2, self.0) }, "copy from GPU"); crossed(self.1, 0, n); scope::after(self, None, "copy_out"); }
    pub fn copy_d2d(&self, dst: Ptr, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 3, self.0) }, "copy on GPU"); }
    /// Writes `n` zeros.
    pub fn zero(&self, at: Ptr, n: usize) { ck(unsafe { (api().hipMemsetAsync)(at as H, 0, n, self.0) }, "clearing memory on the GPU"); }

    /// Launches `groups` workgroups of `local` threads. `args` is a #[repr(C)] struct laid out like the kernel's parameters.
    pub fn launch<A: Copy>(&self, k: Kernel, groups: (u32, u32), local: u32, args: &A) {
        if groups.0 == 0 || groups.1 == 0 { return; }
        let mut size = std::mem::size_of::<A>();
        // HIP_LAUNCH_PARAM_BUFFER_POINTER, ..._SIZE, END
        let mut extra: [*mut c_void; 5] = [1 as _, args as *const A as _, 2 as _, &mut size as *mut usize as _, 3 as _];
        ck(unsafe {
            (api().hipModuleLaunchKernel)(k.0, groups.0, groups.1, 1, local, 1, 1, 0, self.0, null_mut(), extra.as_mut_ptr())
        }, "kernel launch");
        scope::after(self, Some(k.id()), "");
    }
}

pub struct Module(H);
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Module {
    pub fn load(code: &[u8]) -> Result<Module, String> {
        let mut m = null_mut();
        try_ck(unsafe { (api().hipModuleLoadData)(&mut m, code.as_ptr() as _) }, "hipModuleLoadData")?;
        Ok(Module(m))
    }
    pub fn get(&self, name: &str) -> Kernel {
        let c = CString::new(name).unwrap();
        let mut f = null_mut();
        ck(unsafe { (api().hipModuleGetFunction)(&mut f, self.0, c.as_ptr()) }, name);
        scope::name(f as usize, name);
        Kernel(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn g(index: i32, chip: &str, pci: &str, way: f64) -> Gpu { Gpu { index, name: format!("card {index}"), chip: chip.into(), total: 24 << 30, pci: pci.into(), way } }
    #[test] fn picks_the_right_cards() {
        let pick = |main, helper, all| choose(main, helper, all).map(|v| v.iter().map(|g| g.index).collect::<Vec<_>>());
        let both = || vec![g(0, "gfx1100", "0000:08:00.0", 20.0), g(1, "gfx1100", "0000:0b:00.0", 128.0)]; // HIP counts the slow one first
        assert_eq!(pick(None, None, both()), Ok(vec![1, 0]));
        assert_eq!(pick(None, Some("none"), both()), Ok(vec![1]));
        assert_eq!(pick(Some("0000:08:00.0"), Some("0000:0b:00.0"), both()), Ok(vec![0, 1]));
        assert_eq!(pick(Some("0000:08:00.0"), None, both()), Ok(vec![0, 1]));
        assert_eq!(pick(None, Some("0000:0b:00.0"), both()), Ok(vec![0, 1]));
        assert_eq!(pick(None, None, vec![g(0, "gfx1100", "0000:03:00.0", 0.0)]), Ok(vec![0]));
        assert_eq!(pick(None, None, vec![g(0, "gfx1100", "0000:03:00.0", 128.0), g(1, "gfx1100", "0000:07:00.0", 128.0)]), Ok(vec![0, 1]));
        assert_eq!(pick(None, None, vec![g(0, "gfx1036", "0000:0f:00.0", 256.0), g(1, "gfx1100", "0000:0b:00.0", 128.0)]), Ok(vec![1]));
        assert!(pick(Some("0000:99:00.0"), None, both()).unwrap_err().contains("no such card"));
        assert!(pick(None, Some("0000:03:00.0"), vec![g(0, "gfx1100", "0000:03:00.0", 128.0)]).is_err());
        assert!(pick(None, None, vec![g(0, "gfx1201", "0000:0b:00.0", 128.0)]).unwrap_err().contains("7900 XTX"));
        assert!(pick(None, None, vec![]).unwrap_err().contains("no AMD card"));
        assert_eq!(way("0000:ff:1f.7"), 0.0);
    }
    #[test] fn memory_as_linux_counts_it() {
        let d = std::env::temp_dir().join(format!("redchonk-vram-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(memory(&d), None);
        std::fs::write(d.join("mem_info_vram_total"), "25753026560\n").unwrap();
        assert_eq!(memory(&d), None); // half of it is no answer
        std::fs::write(d.join("mem_info_vram_used"), "1142169600\n").unwrap();
        assert_eq!(memory(&d), Some((25_753_026_560, 1_142_169_600)));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
