// Conversations on the SSD: after the PC was off, a long one is back in seconds instead of being read again for a minute and a half.
//
// What a conversation has on the main card are blocks of context, which never change once they are full, and states after certain tokens. Each of
// these is a file of its own here, a part, named after its checksum: whoever saves a conversation again writes only what is new, and two with the
// same beginning share it. A conversation is a small file that names its parts. It is written last, so what a crash leaves behind is whole or
// not there. Every 2 MiB have the checksum that they got before they ever lay in RAM, and it is compared on the way out and on the way back.
//
// Everything goes past the page cache, which would push out what other programs need. In the background it goes slowly, and not while the drive is warm.
use crate::gguf::{open_raw, Aligned, Gguf};
use crate::store::{sum, Kept, PIECE};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

/// Raise it when a context block or a state gets another layout, or other numbers for the same tokens: what older versions saved is then deleted.
const LAYOUT: u64 = 1;
// The marks keep the name that the engine had up to 0.10.2: what it has stored stays known.
const PART: u64 = u64::from_le_bytes(*b"NILOXPRT");
const CHAT: u64 = u64::from_le_bytes(*b"NILOXCHT");
const HEAD: usize = 4096; // bytes before a part's own
const READERS: usize = 3; // one alone gets 1.1 GB/s from the drive, three 1.9
const AHEAD: usize = 6; // parts in RAM that the card has not taken yet
const SPARE: u64 = 20 << 30; // bytes that others find free on the drive, always
const PACE: f64 = 100e6; // bytes a second in the background, on average: gigabytes at once heat a drive, and nobody waits for them
const BELOW: i64 = 12_000; // so many thousandths of a degree below its own warning a drive is called warm
const COOLING: Duration = Duration::from_secs(900); // a part waits at most so long for that
const OWN: usize = 4096; // so few tokens of its own do not make another conversation: they are read again in a second

/// A state to go back to, after `pos` tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Point { pub pos: usize, pub state: u64, pub base: bool }
/// A conversation as it lies on the SSD. `used`: when somebody last asked for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Stored { pub tokens: Vec<u32>, pub kv: Vec<u64>, pub state: u64, pub marks: Vec<Point>, pub used: SystemTime }
impl Stored {
    fn parts(&self) -> impl Iterator<Item = u64> + '_ { self.kv.iter().copied().chain([self.state]).chain(self.marks.iter().map(|m| m.state)) }
    fn words(&self, model: u64) -> Vec<u64> {
        let mut w = vec![CHAT, model, self.tokens.len() as u64, self.kv.len() as u64, self.marks.len() as u64, self.state];
        w.extend(self.tokens.chunks(2).map(|t| t[0] as u64 | (*t.get(1).unwrap_or(&0) as u64) << 32));
        w.extend(&self.kv);
        for m in &self.marks { w.extend([m.pos as u64, m.state, m.base as u64]); }
        w
    }
    fn name(&self, model: u64) -> u64 { of_words(self.words(model)) }
    fn bytes(&self, model: u64) -> Vec<u8> { let w = self.words(model); let s = of_words(w.clone()); w.iter().chain([&s]).flat_map(|x| x.to_le_bytes()).collect() }
    fn from(b: &[u8], model: u64, used: SystemTime) -> Option<Stored> {
        let mut w: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let s = w.pop()?;
        if b.len() % 8 != 0 || w.len() < 6 || of_words(w.clone()) != s || (w[0], w[1]) != (CHAT, model) { return None; }
        let [n, blocks, marks] = [w[2], w[3], w[4]].map(|x| x as usize);
        if w.len() != 6 + n.div_ceil(2) + blocks + 3 * marks { return None; }
        let (words, rest) = w[6..].split_at(n.div_ceil(2));
        let mut tokens: Vec<u32> = words.iter().flat_map(|x| [*x as u32, (x >> 32) as u32]).collect();
        tokens.truncate(n);
        Some(Stored { tokens, kv: rest[..blocks].to_vec(), state: w[5], marks: rest[blocks..].chunks(3).map(|m| Point { pos: m[0] as usize, state: m[1], base: m[2] != 0 }).collect(), used })
    }
}
/// Whether `new` is a later copy of `old`, or `old` has next to nothing that `new` does not have: with every question a chat loses the thoughts
/// of the answer before, and goes on from a little earlier.
fn replaces(new: &[u32], old: &[u32]) -> bool { old.len() - old.iter().zip(new).take_while(|(a, b)| a == b).count() <= (old.len() / 16).max(OWN) }
fn of_words(mut w: Vec<u64>) -> u64 { w.push(w.len() as u64); w.resize(w.len().next_multiple_of(4), 0); sum(w.as_ptr() as _, w.len() * 8) }
/// The name of a part.
fn id(k: &Kept) -> u64 { of_words([&[PART, k.bytes.len() as u64][..], &k.sums].concat()) }
/// What a saved conversation has to agree with: the model's tensors, a little of what is in them, and the layout.
pub fn mark(g: &Gguf) -> Result<u64, String> {
    let mut names: Vec<&String> = g.tensors.keys().collect();
    names.sort();
    let (mut w, mut buf) = (vec![LAYOUT], Aligned::new());
    for (i, n) in names.iter().enumerate() {
        let t = &g.tensors[*n];
        w.extend([t.off, t.ty as u64, t.count() as u64]);
        if i % names.len().div_ceil(24) == 0 { let b = g.read(t, 0, t.count().min(4096), &mut buf)?; w.push(sum(b.as_ptr(), b.len() / 32 * 32)); }
    }
    Ok(of_words(w))
}

#[derive(Default)]
struct Shelf { chats: Vec<Stored>, /// their files and those of `open`, with their bytes
    parts: HashMap<u64, usize>, /// parts of conversations that are still being saved, by whoever does that
    open: HashMap<usize, HashSet<u64>>, /// bytes that wait for the writer
    queued: usize }
impl Shelf {
    /// Forgets the parts that nobody names any more, and says which.
    fn unused(&mut self) -> Vec<u64> {
        let named: HashSet<u64> = self.chats.iter().flat_map(|c| c.parts()).chain(self.open.values().flatten().copied()).collect();
        let gone: Vec<u64> = self.parts.keys().copied().filter(|p| !named.contains(p)).collect();
        for p in &gone { self.parts.remove(p); }
        gone
    }
    fn bytes(&self) -> usize { self.parts.values().sum() }
}
enum Work { Part(usize, u64, Arc<Kept>), Chat(usize, Stored) }
struct Place { dir: PathBuf, model: u64, most: usize, shelf: Mutex<Shelf>, hurry: AtomicBool, heat: Option<Heat> }
/// A drive's own thermometer: a file with its temperature in thousandths of a degree, and from where on it is called warm.
pub struct Heat { now: PathBuf, warm: i64 }
pub fn number(p: &Path) -> Option<i64> { std::fs::read_to_string(p).ok()?.trim().parse().ok() }
impl Heat {
    /// That of the drive with this folder or file; None if it has none, or does not say at which temperature it warns.
    pub fn of(dir: &Path) -> Option<Heat> {
        let d = std::fs::metadata(dir).ok()?.dev();
        let (major, minor) = (d >> 8 & 0xfff | d >> 32 & !0xfff, d & 0xff | d >> 12 & 0xff_ff00);
        Heat::above(&std::fs::canonicalize(format!("/sys/dev/block/{major}:{minor}")).ok()?)
    }
    /// The nearest one on the way up from a partition: nvme0/hwmon0 for an NVMe drive, .../hwmon/hwmon0 for others.
    fn above(part: &Path) -> Option<Heat> {
        let inside = |d: &Path| -> Vec<PathBuf> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("hwmon"))).collect() };
        part.ancestors().take(5).find_map(|a| inside(a).iter().chain(&inside(&a.join("hwmon"))).find_map(|h| Some(Heat { warm: number(&h.join("temp1_max"))? - BELOW, now: h.join("temp1_input") })))
    }
    /// Its temperature and the one at which it warns, in degrees.
    pub fn degrees(&self) -> Option<(f64, f64)> { Some((number(&self.now)? as f64 / 1e3, (self.warm + BELOW) as f64 / 1e3)) }
    fn warm(&self) -> Option<i64> { number(&self.now).filter(|&t| t >= self.warm) }
}
pub struct Disk { p: Arc<Place>, to: Option<mpsc::Sender<Work>>, writer: Option<std::thread::JoinHandle<()>> }

impl Place {
    fn shelf(&self) -> MutexGuard<'_, Shelf> { self.shelf.lock().unwrap_or_else(|e| e.into_inner()) }
    fn part(&self, id: u64) -> PathBuf { self.dir.join(format!("{id:016x}.part")) }
    fn chat(&self, name: u64) -> PathBuf { self.dir.join(format!("{name:016x}.chat")) }
    fn delete(&self, parts: &[u64]) { for p in parts { let _ = std::fs::remove_file(self.part(*p)); } }
    /// Room for so many bytes more: the conversations that nobody has asked for the longest have to go.
    fn room(&self, bytes: usize) -> Result<(), String> {
        loop {
            let mut s = self.shelf();
            let (free, need) = (free(&self.dir).unwrap_or(u64::MAX), SPARE + bytes as u64);
            if s.bytes() + bytes <= self.most && free >= need { return Ok(()); }
            // others have filled the drive: then it is no use to throw away what is here
            if free.saturating_add(s.bytes() as u64) < need { return Err("the drive is nearly full".into()); }
            let i = (0..s.chats.len()).min_by_key(|&i| s.chats[i].used).ok_or("there is no room for it")?;
            let c = s.chats.remove(i);
            let gone = s.unused();
            drop(s);
            let _ = std::fs::remove_file(self.chat(c.name(self.model)));
            self.delete(&gone);
        }
    }
    fn save_chat(&self, who: usize, mut c: Stored) -> Result<(), String> {
        {
            let s = self.shelf();
            c.marks.retain(|m| s.parts.contains_key(&m.state)); // one place less to go back to
            if !c.parts().all(|p| s.parts.contains_key(&p)) { return Err("a part of it is missing".into()); }
        }
        let name = c.name(self.model);
        let failed = |e: std::io::Error| e.to_string();
        let (to, new) = (self.chat(name), self.dir.join(format!("{name:016x}.new")));
        let mut f = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&new).map_err(failed)?;
        f.write_all(&c.bytes(self.model)).and_then(|_| f.sync_all()).and_then(|_| std::fs::rename(&new, &to)).and_then(|_| File::open(&self.dir)?.sync_all()).map_err(failed)?;
        let mut s = self.shelf();
        let (old, others) = std::mem::take(&mut s.chats).into_iter().partition::<Vec<_>, _>(|q| replaces(&c.tokens, &q.tokens));
        s.chats = others;
        s.chats.push(c);
        s.open.remove(&who);
        let gone = s.unused();
        drop(s);
        for q in old { let q = q.name(self.model); if q != name { let _ = std::fs::remove_file(self.chat(q)); } }
        self.delete(&gone);
        Ok(())
    }
    /// Waits while the drive is warm, unless there is a hurry.
    fn cool(&self) {
        let (t, mut said) = (Instant::now(), false);
        while let Some(x) = self.heat.as_ref().and_then(|h| h.warm()).filter(|_| !self.hurry.load(Relaxed) && t.elapsed() < COOLING) {
            if !std::mem::replace(&mut said, true) { eprintln!("the SSD is at {} C: conversations are saved when it is cooler", x / 1000); }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    fn write(&self, jobs: mpsc::Receiver<Work>) {
        crate::cpu::modest();
        let (mut buf, mut told) = (Aligned::new(), None);
        for w in jobs {
            match w {
                Work::Part(who, id, k) => {
                    let (mut t, n) = (Instant::now(), k.bytes.len());
                    let new = !self.shelf().parts.contains_key(&id);
                    if new {
                        self.cool();
                        t = Instant::now();
                        match self.room(n + HEAD).and_then(|_| write_part(&self.part(id), &self.dir.join(format!("{id:016x}.new")), id, &k, &mut buf)) {
                            Ok(()) => { self.shelf().parts.insert(id, n + HEAD); }
                            Err(x) => if told.replace(who) != Some(who) { eprintln!("a part of a conversation is not saved on the SSD: {x}"); },
                        }
                    }
                    self.shelf().queued -= n;
                    drop(k);
                    let rest = t + if new { Duration::from_secs_f64(n as f64 / PACE) } else { Duration::ZERO };
                    while Instant::now() < rest && !self.hurry.load(Relaxed) { std::thread::sleep(Duration::from_millis(5)); }
                }
                Work::Chat(who, c) => {
                    let n = c.tokens.len();
                    if let Err(x) = self.save_chat(who, c) {
                        eprintln!("a conversation of {n} tokens is not saved on the SSD: {x}");
                        let gone = { let mut s = self.shelf(); s.open.remove(&who); s.unused() };
                        self.delete(&gone);
                    }
                    told = None;
                }
            }
        }
    }
}

impl Disk {
    /// Looks at what is in `dir`, which belongs to the engine alone, and deletes what is of no use. `most`: bytes it may hold.
    pub fn open(dir: &Path, most: usize, model: u64) -> Result<Disk, String> { Disk::with(dir, most, model, Heat::of) }
    fn with(dir: &Path, most: usize, model: u64, heat: impl Fn(&Path) -> Option<Heat>) -> Result<Disk, String> {
        let failed = |e: std::io::Error| format!("{}: {e}", dir.display());
        // what people have told the model is nobody else's business
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(failed)?;
        let (mut s, mut chats) = (Shelf::default(), vec![]);
        for f in std::fs::read_dir(dir).map_err(failed)? {
            let f = f.map_err(failed)?;
            let (path, meta) = (f.path(), f.metadata().map_err(failed)?);
            let Some((name, kind)) = f.file_name().to_str().and_then(|n| n.split_once('.')).and_then(|(n, k)| Some((u64::from_str_radix(n, 16).ok().filter(|_| n.len() == 16)?, k.to_string()))) else { continue };
            match &kind[..] {
                "part" => { s.parts.insert(name, meta.len() as usize); }
                "chat" => match std::fs::read(&path).ok().and_then(|b| Stored::from(&b, model, meta.modified().unwrap_or(SystemTime::UNIX_EPOCH))) { Some(c) => chats.push((path, c)), None => { let _ = std::fs::remove_file(path); } },
                "new" => { let _ = std::fs::remove_file(path); }
                _ => {}
            }
        }
        for (path, c) in chats { if c.parts().all(|p| s.parts.contains_key(&p)) { s.chats.push(c); } else { let _ = std::fs::remove_file(path); } }
        let gone = s.unused();
        let p = Arc::new(Place { dir: dir.into(), model, most, shelf: Mutex::new(s), hurry: AtomicBool::new(false), heat: heat(dir) });
        p.delete(&gone);
        let _ = p.room(0);
        let (to, jobs) = mpsc::channel();
        let writer = { let p = p.clone(); std::thread::Builder::new().name("ssd writer".into()).spawn(move || p.write(jobs)).map_err(failed)? };
        Ok(Disk { p, to: Some(to), writer: Some(writer) })
    }
    /// Conversations and bytes.
    pub fn holds(&self) -> (usize, usize) { let s = self.p.shelf(); (s.chats.len(), s.bytes()) }
    /// Whether a conversation of so many bytes may come: one alone must not drive out all the others.
    pub fn fits(&self, bytes: usize) -> bool { bytes <= self.p.most / 2 }
    /// Bytes that are in RAM until they are written.
    pub fn queued(&self) -> usize { self.p.shelf().queued }
    pub fn look<R>(&self, f: impl FnOnce(&[Stored]) -> R) -> R { f(&self.p.shelf().chats) }
    /// Saves a part, unless it is there already, for the conversation that `who` is saving. Returns its name.
    pub fn part(&self, who: usize, k: Arc<Kept>) -> u64 {
        let id = id(&k);
        let mut s = self.p.shelf();
        s.open.entry(who).or_default().insert(id);
        if !s.parts.contains_key(&id) { s.queued += k.bytes.len(); let _ = self.to.as_ref().expect("nothing comes after close").send(Work::Part(who, id, k)); }
        id
    }
    /// All parts of a conversation are on their way. It takes the place of earlier copies of itself.
    pub fn chat(&self, who: usize, c: Stored) { let _ = self.to.as_ref().expect("nothing comes after close").send(Work::Chat(who, c)); }
    /// Somebody goes on with conversation `i` of `look`: it stays for longer.
    pub fn touch(&self, i: usize) {
        let mut s = self.p.shelf();
        let Some(c) = s.chats.get_mut(i) else { return };
        c.used = SystemTime::now();
        let (path, used) = (self.p.chat(c.name(self.p.model)), c.used);
        drop(s);
        let _ = File::open(path).and_then(|f| f.set_modified(used));
    }
    /// Reads these parts, in this order.
    pub fn fetch(&self, ids: Vec<u64>) -> Fetch {
        let f = Fetch { line: Arc::new((Mutex::new(Line { ids, ..Line::default() }), Condvar::new())) };
        for i in 0..READERS { let (line, p) = (f.line.clone(), self.p.clone()); let _ = std::thread::Builder::new().name(format!("ssd reader {i}")).spawn(move || read_on(&line, &p)); }
        f
    }
    /// Writes what is left as fast as the drive can, for at most so long. False: not everything is there.
    pub fn close(&mut self, most: Duration) -> bool {
        self.p.hurry.store(true, Relaxed);
        self.to = None;
        let Some(w) = self.writer.take() else { return true };
        let end = Instant::now() + most;
        while !w.is_finished() && Instant::now() < end { std::thread::sleep(Duration::from_millis(5)); }
        w.is_finished()
    }
    /// From now on the drive neither rests nor cools down.
    pub fn hurry(&self) { self.p.hurry.store(true, Relaxed); }
}

/// Parts on their way into RAM.
pub struct Fetch { line: Arc<(Mutex<Line>, Condvar)> }
#[derive(Default)]
struct Line { ids: Vec<u64>, next: usize, taken: usize, got: HashMap<usize, Result<Kept, String>>, gone: bool }
impl Fetch {
    /// The next part, or None if it has not come after `wait`. Not to be asked for more than there are.
    pub fn next(&mut self, wait: Duration) -> Option<Result<Kept, String>> {
        let (line, bell) = &*self.line;
        let mut l = line.lock().unwrap();
        let i = l.taken;
        assert!(i < l.ids.len(), "all parts have been fetched");
        let end = Instant::now() + wait;
        while !l.got.contains_key(&i) && Instant::now() < end { l = bell.wait_timeout(l, end - Instant::now().min(end)).unwrap().0; }
        let k = l.got.remove(&i)?;
        l.taken += 1;
        bell.notify_all();
        Some(k)
    }
}
impl Drop for Fetch { fn drop(&mut self) { self.line.0.lock().unwrap().gone = true; self.line.1.notify_all(); } }
fn read_on(line: &(Mutex<Line>, Condvar), p: &Place) {
    let (line, bell) = line;
    let mut buf = Aligned::new();
    loop {
        let (i, id) = {
            let mut l = line.lock().unwrap();
            while !l.gone && l.next < l.ids.len() && l.next >= l.taken + AHEAD { l = bell.wait(l).unwrap(); }
            if l.gone || l.next >= l.ids.len() { return; }
            l.next += 1;
            (l.next - 1, l.ids[l.next - 1])
        };
        let k = read_part(&p.part(id), id, &mut buf);
        line.lock().unwrap().got.insert(i, k);
        bell.notify_all();
    }
}

/// Bytes that are free on the drive.
fn free(dir: &Path) -> Option<u64> {
    extern "C" { fn statvfs(path: *const std::ffi::c_char, to: *mut u64) -> i32; }
    let (path, mut v) = (std::ffi::CString::new(dir.to_str()?).ok()?, [0u64; 32]); // the struct has 112 bytes: f_bsize, f_frsize, f_blocks, f_bfree, f_bavail ...
    (unsafe { statvfs(path.as_ptr(), v.as_mut_ptr()) } == 0).then(|| v[1] * v[4])
}
/// Another buffer, in other memory. The old one is never given back: it may have the broken cell.
fn other(buf: &mut Aligned) { std::mem::forget(std::mem::replace(buf, Aligned::new())); buf.reserve(PIECE); }

fn write_part(to: &Path, new: &Path, id: u64, k: &Kept, buf: &mut Aligned) -> Result<(), String> {
    let failed = |e: std::io::Error| e.to_string();
    let raw = |flags: i32| OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).custom_flags(flags).open(new);
    let f = raw(0x4000).or_else(|_| raw(0)).map_err(failed)?; // O_DIRECT; some file systems refuse it
    buf.reserve(PIECE);
    let r = (|| {
        let head: Vec<u8> = [PART, id, k.bytes.len() as u64, k.sums.len() as u64].iter().chain(&k.sums).flat_map(|x| x.to_le_bytes()).collect();
        assert!(head.len() <= HEAD);
        buf.slice()[..HEAD].fill(0);
        buf.slice()[..head.len()].copy_from_slice(&head);
        f.write_all_at(&buf.slice()[..HEAD], 0).map_err(failed)?;
        for (i, (b, &s)) in k.bytes.chunks(PIECE).zip(&k.sums).enumerate() {
            let mut good = false;
            for again in [false, true] {
                if again { other(buf); }
                buf.slice()[..b.len()].copy_from_slice(b);
                good = sum(buf.slice().as_ptr(), b.len()) == s;
                if good { break; }
            }
            if !good { return Err(format!("MEMORY ERROR: it has changed in RAM, {}", k.damage().unwrap_or("for a moment".into()))); }
            f.write_all_at(&buf.slice()[..b.len().next_multiple_of(4096)], (HEAD + i * PIECE) as u64).map_err(failed)?;
        }
        f.sync_all().and_then(|_| std::fs::rename(new, to)).map_err(failed)
    })();
    if r.is_err() { let _ = std::fs::remove_file(new); }
    r
}
fn read_part(from: &Path, name: u64, buf: &mut Aligned) -> Result<Kept, String> {
    let f = open_raw(from).map_err(|e| e.to_string())?;
    buf.reserve(PIECE);
    let read = |buf: &mut Aligned, n: usize, at: usize| f.read_exact_at(&mut buf.slice()[..n.next_multiple_of(4096)], at as u64).map_err(|e| e.to_string());
    read(buf, HEAD, 0)?;
    let w: Vec<u64> = buf.slice()[..HEAD].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let (n, count) = (w[2] as usize, w[3] as usize);
    if (w[0], w[1]) != (PART, name) || count > w.len() - 4 || n.div_ceil(PIECE) != count { return Err("its beginning is damaged".into()); }
    let mut k = Kept { bytes: Vec::with_capacity(n), sums: w[4..4 + count].to_vec() };
    if of_words([&[PART, n as u64][..], &k.sums].concat()) != name { return Err("its beginning is damaged".into()); }
    for i in 0..count {
        let m = PIECE.min(n - i * PIECE);
        read(buf, m, HEAD + i * PIECE)?;
        if sum(buf.slice().as_ptr(), m) != k.sums[i] {
            // on the drive, or only in the memory it was read into?
            other(buf);
            read(buf, m, HEAD + i * PIECE)?;
            if sum(buf.slice().as_ptr(), m) != k.sums[i] { return Err(format!("its bytes from {} on are damaged", i * PIECE)); }
        }
        k.bytes.extend_from_slice(&buf.slice()[..m]);
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn kept(seed: usize, n: usize) -> Arc<Kept> {
        let bytes: Vec<u8> = (0..n).map(|i| ((i * 31 + seed * 7919) % 251) as u8).collect();
        Arc::new(Kept { sums: bytes.chunks(PIECE).map(|b| sum(b.as_ptr(), b.len())).collect(), bytes })
    }
    struct Folder(PathBuf);
    impl Folder { fn new(name: &str) -> Folder { let p = std::env::temp_dir().join(format!("redchonk-disk-{name}-{}", std::process::id())); let _ = std::fs::remove_dir_all(&p); Folder(p) } fn files(&self, kind: &str) -> Vec<PathBuf> { std::fs::read_dir(&self.0).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == kind)).collect() } }
    impl Drop for Folder { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    const LONG: Duration = Duration::from_secs(20);
    const BIG: usize = PIECE + 8192;
    /// Conversation of `blocks`, given by their seeds.
    fn save(d: &Disk, who: usize, tokens: std::ops::Range<u32>, blocks: &[usize], state: usize, marks: &[(usize, usize)]) {
        let kv = blocks.iter().map(|&b| d.part(who, kept(b, BIG))).collect();
        let marks = marks.iter().map(|&(pos, s)| Point { pos, state: d.part(who, kept(s, 4096)), base: false }).collect();
        d.chat(who, Stored { tokens: tokens.collect(), kv, state: d.part(who, kept(state, 4096)), marks, used: SystemTime::now() });
    }
    #[test] fn a_conversation_comes_back() {
        let f = Folder::new("back");
        let mut d = Disk::open(&f.0, 1 << 30, 7).unwrap();
        save(&d, 0, 0..9, &[1, 2], 50, &[(4, 51)]);
        assert!(d.close(LONG) && d.queued() == 0);
        let d = Disk::open(&f.0, 1 << 30, 7).unwrap();
        let c = d.look(|c| { assert_eq!(c.len(), 1); c[0].clone() });
        assert_eq!((c.tokens.len(), c.tokens[8], c.kv.len(), c.marks[0].pos), (9, 8, 2, 4));
        let mut x = d.fetch(c.parts().collect());
        for (seed, n) in [(1, BIG), (2, BIG), (50, 4096), (51, 4096)] { let k = x.next(LONG).unwrap().unwrap(); assert!(k.bytes == kept(seed, n).bytes && k.damage().is_none()); }
        // another model, or another layout
        drop(d);
        assert_eq!(Disk::open(&f.0, 1 << 30, 8).unwrap().holds(), (0, 0));
        assert_eq!(f.files("part").len(), 0);
    }
    #[test] fn only_what_is_new_is_written() {
        let f = Folder::new("new");
        let mut d = Disk::open(&f.0, 1 << 30, 7).unwrap();
        save(&d, 0, 0..9000, &[1, 2], 50, &[]);
        save(&d, 0, 0..19000, &[1, 2, 3], 52, &[(9000, 50)]); // it went on
        save(&d, 1, 0..12000, &[1, 2, 4], 53, &[]); // another way from the same beginning
        assert!(d.close(LONG));
        assert_eq!((d.look(|c| c.len()), f.files("part").len(), f.files("chat").len()), (2, 4 + 3, 2));
    }
    #[test] fn what_replaces_what() {
        let a: Vec<u32> = (0..100_000).collect();
        assert!(replaces(&a, &a[..50_000]) && replaces(&a, &a)); // it went on
        assert!(!replaces(&a[..50_000], &a)); // somebody went back: the long one stays
        let mut b = a[..98_000].to_vec();
        b.extend([7; 9000]); // without the last thoughts
        assert!(replaces(&b, &a));
        let mut c = a[..20_000].to_vec(); // the same system prompt
        c.extend([7; 9000]);
        assert!(!replaces(&a, &c) && !replaces(&c, &a));
    }
    #[test] fn half_a_conversation_is_none() {
        let f = Folder::new("half");
        let mut d = Disk::open(&f.0, 1 << 30, 7).unwrap();
        d.part(0, kept(1, BIG)); // the PC froze here
        save(&d, 1, 0..9, &[2], 50, &[]);
        assert!(d.close(LONG));
        assert_eq!(f.files("part").len(), 3);
        std::fs::write(f.0.join("0123456789abcdef.new"), b"half").unwrap();
        std::fs::write(f.0.join("0123456789abcdef.chat"), b"nonsense").unwrap();
        std::fs::write(f.0.join("notes.txt"), b"not ours").unwrap();
        assert_eq!(Disk::open(&f.0, 1 << 30, 7).unwrap().holds().0, 1);
        assert_eq!((f.files("part").len(), f.files("chat").len(), f.files("new").len(), f.files("txt").len()), (2, 1, 0, 1));
        // a conversation without one of its parts
        std::fs::remove_file(f.files("part").pop().unwrap()).unwrap();
        assert_eq!(Disk::open(&f.0, 1 << 30, 7).unwrap().holds(), (0, 0));
    }
    #[test] fn a_warm_drive_is_left_alone() {
        let f = Folder::new("warm");
        // as the kernel shows an NVMe drive: nvme0/hwmon0 beside nvme0/nvme0n1/nvme0n1p2
        let (part, own) = (f.0.join("nvme0/nvme0n1/nvme0n1p2"), f.0.join("nvme0/hwmon0"));
        std::fs::create_dir_all(&part).unwrap();
        assert!(Heat::above(&part).is_none());
        std::fs::create_dir_all(&own).unwrap();
        let say = |what: &str, t: i64| std::fs::write(own.join(what), format!("{t}\n")).unwrap();
        say("temp1_input", 69_850);
        assert!(Heat::above(&part).is_none()); // it does not say when it warns
        say("temp1_max", 81_850);
        assert_eq!(Heat::above(&part).unwrap().warm(), Some(69_850));
        let mut d = Disk::with(&f.0.join("chats"), 1 << 30, 7, |_| Heat::above(&part)).unwrap();
        save(&d, 0, 0..9000, &[1], 50, &[]);
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!((d.holds(), d.queued()), ((0, 0), BIG + 4096));
        say("temp1_input", 69_000);
        let t = Instant::now();
        while d.holds().0 == 0 && t.elapsed() < LONG { std::thread::sleep(Duration::from_millis(5)); }
        assert_eq!((d.holds().0, d.queued()), (1, 0));
        // at the end there is no time for that
        say("temp1_input", 84_000);
        save(&d, 1, 20000..29000, &[2, 3], 51, &[]);
        assert!(d.close(Duration::from_secs(5)) && d.holds().0 == 2);
        // whatever this PC has: a thermometer that says something a drive can have
        if let Some(h) = Heat::of(Path::new(env!("CARGO_MANIFEST_DIR"))) { let t = number(&h.now).unwrap(); println!("{} says {t}, warm from {} on", h.now.display(), h.warm); assert!((0..130_000).contains(&t)); }
    }
    #[test] fn the_drive_gets_its_time() {
        let f = Folder::new("pace");
        let d = Disk::with(&f.0, 1 << 30, 7, |_| None).unwrap();
        let t = Instant::now();
        save(&d, 0, 0..9, &[1, 2, 3, 4], 50, &[]);
        while d.holds().0 == 0 && t.elapsed() < LONG { std::thread::sleep(Duration::from_millis(1)); }
        assert!(d.holds().0 == 1 && t.elapsed().as_secs_f64() >= 4.0 * BIG as f64 / PACE);
        // the same part again and again is written once: paced, these would take ten seconds
        let (t, k) = (Instant::now(), kept(9, BIG));
        for _ in 0..500 { d.part(1, k.clone()); }
        while d.queued() > 0 && t.elapsed() < LONG { std::thread::sleep(Duration::from_millis(1)); }
        assert!(t.elapsed() < Duration::from_secs(5));
    }
    #[test] fn the_oldest_has_to_go() {
        let f = Folder::new("old");
        let one = BIG + 4096 + 2 * HEAD;
        let mut d = Disk::open(&f.0, 3 * one, 7).unwrap();
        assert!(d.fits(one) && !d.fits(2 * one));
        for i in 0..3 { save(&d, 0, i * 10000..i * 10000 + 9000, &[i as usize], 50 + i as usize, &[]); while d.queued() > 0 || d.look(|c| c.len()) <= i as usize { std::thread::sleep(Duration::from_millis(1)); } }
        d.touch(0);
        save(&d, 0, 30000..39000, &[3], 53, &[]);
        assert!(d.close(LONG));
        assert_eq!(d.look(|c| { let mut v: Vec<u32> = c.iter().map(|c| c.tokens[0]).collect(); v.sort(); v }), [0, 20000, 30000]);
        assert_eq!(d.holds().1, 3 * one);
        drop(d);
        // less may be there from now on
        let d = Disk::open(&f.0, 2 * one, 7).unwrap();
        assert_eq!((d.holds().0, f.files("chat").len(), f.files("part").len()), (2, 2, 4));
        assert_eq!(d.look(|c| c.iter().map(|c| c.tokens[0]).min()), Some(0));
    }
    #[test] fn damage_is_noticed_on_both_ways() {
        let f = Folder::new("damage");
        let mut d = Disk::open(&f.0, 1 << 30, 7).unwrap();
        let mut bad = kept(9, BIG);
        Arc::get_mut(&mut bad).unwrap().bytes[77] ^= 4; // in RAM, before it is written
        let bad = d.part(0, bad);
        d.chat(0, Stored { tokens: vec![1; 9], kv: vec![bad], state: d.part(0, kept(50, 4096)), marks: vec![], used: SystemTime::now() });
        save(&d, 1, 0..9, &[1, 2], 51, &[]);
        assert!(d.close(LONG));
        assert_eq!(d.look(|c| c.len()), 1);
        let kv = d.look(|c| c[0].kv.clone());
        let file = f.0.join(format!("{:016x}.part", kv[1]));
        let mut b = std::fs::read(&file).unwrap();
        b[HEAD + PIECE + 5] ^= 1; // on the drive
        std::fs::write(&file, b).unwrap();
        let mut x = d.fetch(vec![kv[0], kv[1], 1234]);
        assert!(x.next(LONG).unwrap().is_ok());
        assert!(x.next(LONG).unwrap().err().unwrap().contains("damaged"));
        assert!(x.next(LONG).unwrap().is_err()); // a file that is not there
    }
}
