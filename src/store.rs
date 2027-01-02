// Where the experts live. Each of the 14,336 has one home: a slot on the helper card, which computes it there, or a place in RAM, from which
// the main card holds copies of the busiest. So RAM keeps only about 21 GiB of the 45, and nothing has to cross the helper's slow link.
//
// The checksums are here because the PC this was written on has a bad memory cell: an expert's bytes are summed while the loader has them, and again
// from where they ended up. `Store::sound` can be asked at any time; an expert that changed is read from the model file again.
use crate::mem::{available, big_host, replace_page};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

const ELSEWHERE: u32 = 1 << 31; // with a slot number: at home on the helper card

pub struct Store { base: *mut u8, slot: usize, home: Vec<AtomicU32>, sums: Vec<AtomicU64> }
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Home { /// place in RAM
    Ram(usize), /// slot on the helper card
    Helper(usize) }

impl Store {
    pub fn none() -> Store { Store { base: std::ptr::null_mut(), slot: 0, home: vec![], sums: vec![] } }
    /// Before the experts are loaded. `on_helper`: the experts of the helper's slots, in order; experts take `slot` bytes each.
    pub fn new(slot: usize, all: usize, on_helper: &[usize]) -> Result<Store, String> {
        let places = all - on_helper.len();
        if let Some(free) = available().filter(|&free| places * slot > free) {
            let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
            return Err(format!("not enough RAM: {places} experts need {:.1} GiB, and {:.1} GiB are free. Close other programs; a second card would take about half of them", gib(places * slot), gib(free)));
        }
        let home: Vec<AtomicU32> = (0..all).map(|_| AtomicU32::new(u32::MAX)).collect();
        for (s, &e) in on_helper.iter().enumerate() { let old = home[e].swap(ELSEWHERE | s as u32, Relaxed); assert!(old == u32::MAX, "expert {e} twice on the helper card"); }
        for (p, h) in home.iter().filter(|h| h.load(Relaxed) == u32::MAX).enumerate() { h.store(p as u32, Relaxed); }
        Ok(Store { base: if places > 0 { big_host(places * slot)? } else { std::ptr::null_mut() }, slot, home, sums: (0..all).map(|_| AtomicU64::new(0)).collect() })
    }
    pub fn home(&self, e: usize) -> Home { let h = self.home[e].load(Acquire); if h & ELSEWHERE != 0 { Home::Helper((h & !ELSEWHERE) as usize) } else { Home::Ram(h as usize) } }
    /// The expert's bytes in RAM. Not for those at home on the helper card.
    pub fn at(&self, e: usize) -> *mut u8 { match self.home(e) { Home::Ram(p) => unsafe { self.base.add(p * self.slot) }, Home::Helper(_) => panic!("expert {e} is not in RAM") } }
    pub fn in_ram(&self, e: usize) -> bool { matches!(self.home(e), Home::Ram(_)) }
    /// What the loader saw.
    pub fn set_sum(&self, e: usize, bytes: *const u8) { self.sums[e].store(sum(bytes, self.slot), Relaxed); }
    /// Whether `bytes` are still those the loader saw.
    pub fn same(&self, e: usize, bytes: *const u8) -> bool { self.sums[e].load(Relaxed) == sum(bytes, self.slot) }
    /// Copies an expert out of RAM, see `copy_summed`. False: what came out is not what the loader saw.
    pub fn copy(&self, e: usize, to: *mut u8) -> bool { self.sums[e].load(Relaxed) == unsafe { copy_summed(self.at(e), to, self.slot) } }
    /// Whether the expert's copy in RAM is.
    pub fn sound(&self, e: usize) -> bool { self.same(e, self.at(e)) }
}

pub const PIECE: usize = 2 << 20; // bytes of a `Kept` with one checksum
/// Bytes of the main card in RAM, for conversations set aside. Nothing else has them, so damage cannot be repaired, only noticed. The checksums
/// are those of the bytes before they came to lie here.
#[derive(Default)]
pub struct Kept { pub bytes: Vec<u8>, pub sums: Vec<u64> }
impl Kept {
    /// The first piece that is no longer what came from the card, and where in RAM it is.
    pub fn damage(&self) -> Option<String> {
        let i = self.bytes.chunks(PIECE).zip(&self.sums).position(|(b, s)| sum(b.as_ptr(), b.len()) != *s)?;
        let at = unsafe { self.bytes.as_ptr().add(i * PIECE) } as usize;
        let begin = || physical(at).map_or("(unknown)".into(), |p| format!("{p:#x}"));
        Some(match broken() {
            None => format!("somewhere in the 2 MiB from physical address {} on", begin()),
            Some(b) if (at & !4095..at + PIECE).step_by(4096).any(|a| physical(a).is_some_and(|p| p & !4095 == b & !4095)) => format!("where the broken cell {b:#x} is"),
            Some(_) => format!("NOT where the known broken cell is; its 2 MiB begin at physical address {}", begin()),
        })
    }
}
/// The physical address of a memory cell that is known to be broken, if REDCHONK_BROKEN names one: then the log tells new damage from old.
fn broken() -> Option<u64> { let s = std::env::var("REDCHONK_BROKEN").ok()?; u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok() }

/// Where `bad` differs from `good`: byte by byte, with the physical address in RAM (if this process may know it). The same address again and
/// again, after a restart too, is a broken memory cell; any other pattern is a fault of this program or of something else that writes.
pub fn differences(bad: &[u8], good: &[u8], at: *const u8) -> String {
    let all: Vec<usize> = (0..good.len()).filter(|&i| bad[i] != good[i]).collect();
    let mut s = format!("{} of {} bytes, {} bits", all.len(), good.len(), all.iter().map(|&i| (bad[i] ^ good[i]).count_ones()).sum::<u32>());
    for &i in all.iter().take(6) { s += &format!("; byte {i} at {} is {:08b}, should be {:08b}", physical(at as usize + i).map_or("an unknown address".into(), |p| format!("physical address {p:#x}")), bad[i], good[i]); }
    s
}
/// Puts `good` back where `bad` was found, in other memory: the pages with broken cells are never used again, by nobody, while the engine
/// runs. Returns how many those were. Whoever reads the expert meanwhile sees the old page or the new one.
pub fn repair(at: *mut u8, bad: &[u8], good: &[u8]) -> Result<usize, String> {
    let mut pages: Vec<usize> = (0..good.len()).filter(|&i| bad[i] != good[i]).map(|i| i & !4095).collect();
    pages.dedup();
    for &i in &pages { replace_page(unsafe { at.add(i) }, &good[i..i + 4096])?; }
    Ok(pages.len())
}
fn physical(at: usize) -> Option<u64> {
    use std::os::unix::fs::FileExt;
    let mut b = [0u8; 8];
    std::fs::File::open("/proc/self/pagemap").ok()?.read_exact_at(&mut b, (at / 4096 * 8) as u64).ok()?;
    let v = u64::from_le_bytes(b);
    let page = v & ((1 << 55) - 1);
    (v >> 63 == 1 && page != 0).then_some(page * 4096 + at as u64 % 4096)
}

/// Of whole 32-byte pieces; one flipped bit always changes it.
pub fn sum(p: *const u8, n: usize) -> u64 { summed(p, n, |_, _| ()) }
/// Copies `n` bytes to where only a card will read them, and returns the sum of what it has copied. So they are read once and not twice, and they go
/// past the cache, where nobody needs them. `to` is aligned to 8 bytes.
pub unsafe fn copy_summed(from: *const u8, to: *mut u8, n: usize) -> u64 {
    assert!(to as usize % 8 == 0);
    let s = summed(from, n, |i, v| unsafe { std::arch::x86_64::_mm_stream_si64(to.add(i) as *mut i64, v as i64) });
    std::arch::x86_64::_mm_sfence();
    s
}
#[inline(always)]
fn summed(p: *const u8, n: usize, also: impl Fn(usize, u64)) -> u64 {
    assert!(n % 32 == 0);
    let mut a = [0x9E37_79B9_7F4A_7C15u64, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0x27D4_EB2F_1656_67C5];
    for i in (0..n).step_by(32) {
        for (k, x) in a.iter_mut().enumerate() {
            let v = unsafe { (p.add(i + k * 8) as *const u64).read_unaligned() };
            also(i + k * 8, v);
            *x = (*x ^ v).wrapping_mul(0x9FB2_1C65_1E98_DF25).rotate_left(29);
        }
    }
    a.iter().fold(0, |s, x| (s ^ x).wrapping_mul(0x9FB2_1C65_1E98_DF25).rotate_left(31))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn what_is_summed_is_what_was_copied() {
        let from: Vec<u64> = (0..4096u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        let (n, mut to) = (from.len() * 8, vec![0u64; from.len() + 1]);
        let s = unsafe { copy_summed(from.as_ptr() as _, to.as_mut_ptr() as _, n) };
        assert_eq!((&to[..from.len()], to[from.len()], s), (&from[..], 0, sum(from.as_ptr() as _, n)));
        to[77] ^= 1 << 40;
        assert_ne!(sum(to.as_ptr() as _, n), s);
    }
    #[test] fn a_bad_page_is_replaced() {
        let n = 5 * 4096;
        let at = big_host(n).unwrap();
        let v = unsafe { std::slice::from_raw_parts_mut(at, n) };
        for (i, x) in v.iter_mut().enumerate() { *x = (i % 251) as u8; }
        let good = v.to_vec();
        let old = physical(at as usize + 2 * 4096);
        v[2 * 4096 + 7] ^= 4;
        let bad = v.to_vec();
        assert!(differences(&bad, &good, at).starts_with("1 of 20480 bytes, 1 bits; byte 8199 at "));
        assert_eq!(repair(at, &bad, &good), Ok(1));
        assert_eq!(v, good);
        // only root sees physical addresses
        if old.is_some() { assert_ne!(physical(at as usize + 2 * 4096), old); assert_eq!(physical(at as usize + 4096).map(|x| x % 4096), Some(0)); }
        v[2 * 4096 + 7] = 1; // still writable
        assert_eq!(v[2 * 4096 + 7], 1);
    }
    #[test] fn damage_is_noticed() {
        let bytes: Vec<u8> = (0..PIECE + 4096).map(|i| (i % 249) as u8).collect();
        let sums = bytes.chunks(PIECE).map(|b| sum(b.as_ptr(), b.len())).collect();
        let mut k = Kept { bytes, sums };
        assert_eq!(k.damage(), None);
        k.bytes[PIECE + 9] ^= 4;
        assert!(k.damage().is_some());
        k.bytes[PIECE + 9] ^= 4;
        k.bytes[5] ^= 1;
        assert!(k.damage().unwrap().contains("physical address"));
    }
    #[test] fn homes() {
        let s = Store::new(64, 10, &[7, 2, 3]).unwrap();
        assert_eq!((s.home(7), s.home(2), s.home(3)), (Home::Helper(0), Home::Helper(1), Home::Helper(2)));
        assert_eq!([0, 1, 4, 5, 6, 8, 9].map(|e| s.home(e)), [0, 1, 2, 3, 4, 5, 6].map(Home::Ram));
        assert!(s.in_ram(9) && !s.in_ram(2));
    }
    #[test] fn a_flipped_bit_shows() {
        let s = Store::new(4096, 2, &[]).unwrap();
        let p = s.at(1);
        for i in 0..4096 { unsafe { *p.add(i) = (i * 31 % 251) as u8 }; }
        s.set_sum(1, p);
        assert!(s.sound(1));
        for (at, bit) in [(0, 0), (31, 7), (2048, 3), (4095, 7)] { unsafe { *p.add(at) ^= 1 << bit; assert!(!s.sound(1)); *p.add(at) ^= 1 << bit; } }
        assert!(s.sound(1));
    }
}
