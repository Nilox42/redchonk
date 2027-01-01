// Memory for weights: VRAM of the current card in big blocks, and RAM in whole pages.
use crate::hip::{self, Ptr};

/// Bump allocator over 16 MiB blocks of the current card's VRAM.
#[derive(Default)]
pub struct Vram { /// the next free address of the block in use, and how much of it is left
    cur: Ptr, left: usize, /// bytes taken from the card
    pub total: usize }
impl Vram {
    pub fn get(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        if n >= 4 << 20 { self.total += n; return hip::malloc(n); }
        if n > self.left { self.cur = hip::malloc(16 << 20); self.left = 16 << 20; self.total += 16 << 20; }
        let p = self.cur;
        self.cur += n as Ptr;
        self.left -= n;
        p
    }
}

#[repr(C)] struct Piece { base: *mut u8, len: usize }
extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mremap(old: *mut u8, old_len: usize, new_len: usize, flags: i32, to: *mut u8) -> *mut u8;
    fn pipe(ends: *mut i32) -> i32;
    fn vmsplice(end: i32, pieces: *const Piece, n: usize, flags: u32) -> isize;
}
/// Bytes of RAM that programs can still have, what the page cache holds included; None if Linux does not say.
pub fn available() -> Option<usize> { meminfo("MemAvailable:") }
/// Bytes of RAM that Linux has.
pub fn total() -> Option<usize> { meminfo("MemTotal:") }
fn meminfo(what: &str) -> Option<usize> {
    let all = std::fs::read_to_string("/proc/meminfo").ok()?;
    all.lines().find_map(|l| l.strip_prefix(what))?.trim().strip_suffix("kB")?.trim().parse::<usize>().ok().map(|k| k << 10)
}
/// RAM in whole pages, zeroed, for as long as the program runs.
pub fn big_host(n: usize) -> Result<*mut u8, String> {
    let p = unsafe { mmap(std::ptr::null_mut(), n, 3, 0x22, -1, 0) }; // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS
    if p.is_null() || p as isize == -1 { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    Ok(p)
}
/// The same, page-locked, with the address under which the cards read it. Only for tables they read directly: the system can neither
/// move nor give back such memory, so the tens of GiB of experts are not page-locked.
pub fn gpu_host(n: usize) -> Result<(*mut u8, Ptr), String> {
    let p = big_host(n)?;
    let at = hip::host_register(p, n).map_err(|e| format!("page-locking RAM: {e}"))?;
    Ok((p, at))
}
/// Puts another page of RAM, holding `new`, in the place of the one at `at`, from one moment to the next. The old one goes into a pipe that
/// nobody ever reads, and so stays allocated: a page with a broken cell must not get to somebody else.
pub fn replace_page(at: *mut u8, new: &[u8]) -> Result<(), String> {
    assert!(at as usize % 4096 == 0 && new.len() == 4096);
    let failed = |what: &str| format!("{what}: {}", std::io::Error::last_os_error());
    unsafe {
        let mut ends = [0i32; 2];
        if pipe(ends.as_mut_ptr()) != 0 { return Err(failed("pipe")); }
        if vmsplice(ends[1], &Piece { base: at, len: 4096 }, 1, 0) != 4096 { return Err(failed("vmsplice")); }
        let p = big_host(4096)?;
        std::ptr::copy_nonoverlapping(new.as_ptr(), p, 4096);
        if mremap(p, 4096, 4096, 3, at) != at { return Err(failed("mremap")); } // MREMAP_MAYMOVE | MREMAP_FIXED
    }
    Ok(())
}
