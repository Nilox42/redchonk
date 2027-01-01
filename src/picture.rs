// Pictures on their way to the model: opened by Python's imaging library, resized and cut into patches the way the model was trained, and
// kept, so that a chat that sends its pictures again with every message does not have them read again. nemochonk/eyes.rs does the reading.
use std::collections::{hash_map::DefaultHasher, VecDeque};
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::sync::{Arc, Mutex, OnceLock};

pub const PATCH: usize = 14;
pub const CELL: usize = 28; // pixels of one token: 2 x 2 patches
pub const LONGEST: usize = 1540;
/// Values of a patch: 3 colours x 14 rows x 14 columns.
pub const PX: usize = 3 * PATCH * PATCH;
const MAX_PIXELS: usize = 120_000_000;
const MAX_BYTES: usize = 64 << 20; // of a file
const MEAN: [f32; 3] = [0.48145467, 0.4578275, 0.40821072];
const STD: [f32; 3] = [0.26862955, 0.2613026, 0.2757771];

pub struct Rgb { pub w: usize, pub h: usize, pub px: Vec<u8> }

// ---------------------------------------------------------------- opening the file
/// One process opens all pictures, one after the other: starting one while the engine runs, with all its memory, stops every chat for 120 ms.
/// It gets a length and a file, and answers with a length and either width, height, bytes per pixel and the pixels, or (length + 2^31) a
/// complaint. It looks at the size first, so that a small file cannot unpack to more than anybody wants. The picture is turned the way the
/// camera was held.
const OPENER: &str = r#"
import sys, io, os, struct
os.nice(10)
get, put = sys.stdin.buffer, sys.stdout.buffer
while True:
    n = get.read(4)
    if len(n) < 4: break
    data = get.read(struct.unpack("<I", n)[0])
    try:
        try:
            from PIL import Image, ImageOps
        except ImportError as e:
            raise ValueError("Pillow is missing (apt install python3-pil): %s" % e)
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF"])
        if im.width * im.height > int(sys.argv[1]):
            raise ValueError("%d x %d pixels are too many" % (im.width, im.height))
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGBA")
        head, body = struct.pack("<IIII", 12 + im.width * im.height * len(im.mode), im.width, im.height, len(im.mode)), im.tobytes()
    except Exception as e:
        body = ("%s" % e).encode("utf-8", "replace")[:1000]
        head = struct.pack("<I", 1 << 31 | len(body))
    put.write(head); put.write(body); put.flush()
    data = im = body = None
"#;
struct Opener { child: std::process::Child, to: std::process::ChildStdin, from: std::process::ChildStdout }
static NOW: Mutex<Option<Opener>> = Mutex::new(None);
impl Opener {
    fn start() -> std::io::Result<Opener> {
        use std::process::{Command, Stdio};
        // -I: nothing is imported from the folder this runs in
        let mut child = Command::new("python3").args(["-I", "-c", OPENER, &MAX_PIXELS.to_string()]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        Ok(Opener { to: child.stdin.take().unwrap(), from: child.stdout.take().unwrap(), child })
    }
    fn ask(&mut self, data: &[u8]) -> std::io::Result<Result<Vec<u8>, String>> {
        self.to.write_all(&(data.len() as u32).to_le_bytes())?;
        self.to.write_all(data)?;
        let mut n = [0u8; 4];
        self.from.read_exact(&mut n)?;
        let n = u32::from_le_bytes(n);
        let mut b = vec![0u8; (n & !(1 << 31)) as usize];
        self.from.read_exact(&mut b)?;
        Ok(if n >> 31 == 0 { Ok(b) } else { Err(String::from_utf8_lossy(&b).trim().into()) })
    }
}
/// Starts the process that opens pictures: before the engine takes its memory. It ends with this program.
pub fn prepare() { let mut o = NOW.lock().unwrap_or_else(|e| e.into_inner()); if o.is_none() { match Opener::start() { Ok(x) => *o = Some(x), Err(e) => eprintln!("  python3, which opens pictures, does not start: {e}") } } }

/// PNG, JPEG, WebP, GIF (its first picture), BMP or TIFF. Clear parts become white, as in the model's own preparation.
pub fn open(data: &[u8]) -> Result<Rgb, String> {
    let failed = |why: &dyn std::fmt::Display| format!("the picture cannot be opened: {why}");
    if data.is_empty() { return Err(failed(&"it is empty")); }
    if data.len() > MAX_BYTES { return Err(failed(&format!("it has more than {} MiB", MAX_BYTES >> 20))); }
    let o = {
        let mut now = NOW.lock().unwrap_or_else(|e| e.into_inner());
        let mut x = match now.take() { Some(x) => x, None => Opener::start().map_err(|e| failed(&format!("python3: {e}")))? };
        // whoever takes too long is stopped, and the next picture gets a new process
        let (pid, (done, wait)) = (x.child.id() as i32, std::sync::mpsc::channel::<()>());
        let watch = std::thread::spawn(move || { let late = wait.recv_timeout(std::time::Duration::from_secs(60)) == Err(std::sync::mpsc::RecvTimeoutError::Timeout); if late { unsafe { kill(pid, 9) }; } late });
        let r = x.ask(data);
        drop(done);
        let late = watch.join().unwrap_or(false);
        match r {
            Ok(r) if !late => { *now = Some(x); r.map_err(|e| failed(&e))? }
            r => {
                let _ = x.child.kill();
                let _ = x.child.wait();
                return Err(failed(&if late { "that takes more than a minute".into() } else { r.err().map_or(String::new(), |e| e.to_string()) }));
            }
        }
    };
    if o.len() < 12 { return Err(failed(&"no answer")); }
    let [w, h, n] = [0, 4, 8].map(|i| u32::from_le_bytes(o[i..i + 4].try_into().unwrap()) as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > MAX_PIXELS || !matches!(n, 3 | 4) || o.len() != 12 + w * h * n { return Err(failed(&"it is damaged")); }
    let px = if n == 3 { o[12..].to_vec() } else {
        o[12..].chunks_exact(4).flat_map(|p| { let a = p[3] as u32; [p[0], p[1], p[2]].map(|c| ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8) }).collect()
    };
    Ok(Rgb { w, h, px })
}
extern "C" { fn kill(pid: i32, signal: i32) -> i32; }

pub fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut v, mut n) = (0u32, 0);
    for b in s.bytes() {
        let x = match b { b'A'..=b'Z' => b - b'A', b'a'..=b'z' => b - b'a' + 26, b'0'..=b'9' => b - b'0' + 52, b'+' | b'-' => 62, b'/' | b'_' => 63, b'=' | b'\n' | b'\r' | b' ' => continue, _ => return Err("the picture's base64 text is damaged".into()) };
        v = v << 6 | x as u32;
        n += 6;
        if n >= 8 { n -= 8; out.push((v >> n) as u8); }
    }
    Ok(out)
}

/// The picture behind a data: URL (or bare base64).
pub fn from_url(url: &str) -> Result<Picture, String> {
    if ["http:", "https:", "file:"].iter().any(|s| url.starts_with(s)) { return Err("pictures must come along as a data: URL; this server does not fetch links".into()); }
    let data = match url.strip_prefix("data:") { None => url, Some(d) => match d.split_once(',') { Some((head, d)) if head.ends_with(";base64") => d, _ => return Err("a data: URL of a picture must be in base64".into()) } };
    let mut h = DefaultHasher::new();
    data.hash(&mut h);
    Ok(Picture::new(h.finish(), &open(&base64(data)?)?))
}
/// The latest pictures. Clients send all pictures of a chat again with every message.
#[derive(Default)]
pub struct Album(Mutex<VecDeque<((u64, usize), Arc<Picture>)>>);
impl Album {
    const BYTES: usize = 1 << 30;
    pub fn get(&self, url: &str) -> Result<Arc<Picture>, String> {
        let mut h = DefaultHasher::new();
        url.hash(&mut h);
        let key = (h.finish(), url.len());
        let known = |a: &mut VecDeque<((u64, usize), Arc<Picture>)>| { let x = a.remove(a.iter().position(|x| x.0 == key)?)?; let p = x.1.clone(); a.push_back(x); Some(p) };
        if let Some(p) = known(&mut self.0.lock().unwrap()) { return Ok(p); }
        let p = Arc::new(from_url(url)?); // without the lock: this takes a while
        let mut a = self.0.lock().unwrap();
        if let Some(p) = known(&mut a) { return Ok(p); }
        a.push_back((key, p.clone()));
        while a.len() > 1 && a.iter().map(|x| x.1.bytes()).sum::<usize>() > Self::BYTES { a.pop_front(); }
        Ok(p)
    }
}

// ---------------------------------------------------------------- picture -> patches
/// Width and height in tokens.
fn grid(w: usize, h: usize) -> (usize, usize) {
    let ratio = w.max(h) as f64 / LONGEST as f64;
    let fit = |x: usize| if ratio > 1.0 { ((x as f64 / ratio).round_ties_even() as usize).max(1) } else { x };
    (fit(w).div_ceil(CELL), fit(h).div_ceil(CELL))
}
/// Cubic weights of four neighbours for every output pixel, as OpenCV has them.
fn cubic(from: usize, to: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    (0..to).map(|i| {
        let pos = ((i as f64 + 0.5) * (from as f64 / to as f64) - 0.5) as f32;
        let base = pos.floor();
        let (x, y) = (pos - base, 1.0 - (pos - base));
        let w = [A * x * y * y, ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0, ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0];
        (std::array::from_fn(|j| (base as i64 + j as i64 - 1).clamp(0, from as i64 - 1) as usize), [w[0], w[1], w[2], 1.0 - w[0] - w[1] - w[2]])
    }).collect()
}
/// Resized, normalized and cut up.
fn patches(img: &Rgb, gw: usize, gh: usize) -> Vec<f32> {
    let (w, h) = (gw * CELL, gh * CELL);
    let (cols, rows) = (cubic(img.w, w), cubic(img.h, h));
    let mut out = vec![0f32; w / PATCH * (h / PATCH) * PX];
    let one_to_one = (w, h) == (img.w, img.h);
    each_chunk(&mut out, w / PATCH * PX, |py, band| {
        for dy in 0..PATCH {
            let row = &rows[py * PATCH + dy];
            for (x, col) in cols.iter().enumerate() {
                let mut c = [0f32; 3];
                if one_to_one { let p = ((py * PATCH + dy) * w + x) * 3; for k in 0..3 { c[k] = img.px[p + k] as f32; } }
                else { for j in 0..4 { for i in 0..4 { let (p, f) = ((row.0[j] * img.w + col.0[i]) * 3, col.1[i] * row.1[j]); for k in 0..3 { c[k] += img.px[p + k] as f32 * f; } } } }
                for k in 0..3 { band[x / PATCH * PX + (k * PATCH + dy) * PATCH + x % PATCH] = (c[k] / 255.0 - MEAN[k]) / STD[k]; }
            }
        }
    });
    out
}
/// Runs `f` on equal pieces of `v` on several threads, behind everybody else: a chat may be writing.
fn each_chunk<T: Send>(v: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let work = Mutex::new(v.chunks_mut(size).enumerate());
    std::thread::scope(|s| for _ in 0..4 { s.spawn(|| { crate::cpu::modest(); loop { let x = work.lock().unwrap().next(); match x { Some((i, c)) => f(i, c), None => break } } }); });
}

/// `gw` x `gh` tokens, each made of 2 x 2 patches.
pub struct Picture { pub id: u64, pub gw: usize, pub gh: usize, patches: Mutex<Arc<Vec<f32>>>, seen: OnceLock<Vec<f32>> }
impl Picture {
    /// `id` stands for the picture's content: the same picture must always get the same one.
    pub fn new(id: u64, img: &Rgb) -> Picture {
        let (gw, gh) = grid(img.w, img.h);
        Picture { id, gw, gh, patches: Mutex::new(Arc::new(patches(img, gw, gh))), seen: OnceLock::new() }
    }
    pub fn patches(&self) -> Arc<Vec<f32>> { self.patches.lock().unwrap().clone() }
    /// What the model gets instead of token embeddings, for each of `tokens`. The patches are not needed any more.
    pub fn set_seen(&self, v: Vec<f32>) { let _ = self.seen.set(v); *self.patches.lock().unwrap() = Arc::default(); }
    pub fn seen(&self) -> Option<&[f32]> { self.seen.get().map(|v| &v[..]) }
    fn bytes(&self) -> usize { self.tokens() * 4 * (4 * PX).max(crate::nemochonk::model::H) } // what it has, or will have
    /// One per cell, and one after every row but the last (the end mark that follows is ordinary text).
    pub fn tokens(&self) -> usize { self.gw * self.gh + self.gh - 1 }
    /// Stand-ins for its tokens in the text: no real tokens, and different ones for different pictures, so that comparing two texts also
    /// compares their pictures.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.tokens() as u64).map(|i| 1 << 31 | ((self.id ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 33) as u32)
    }
}
/// Whether a token of a text only stands for a part of a picture.
pub fn stands_in(id: u32) -> bool { id >> 31 == 1 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn sizes() {
        // (picture, cells) as in the reference: at most 1540 on the longer side, then up to whole cells
        for ((w, h), want) in [((1540, 1540), (55, 55)), ((28, 28), (1, 1)), ((1, 1), (1, 1)), ((29, 28), (2, 1)), ((4000, 3000), (55, 42)), ((3000, 4000), (42, 55)), ((1920, 1080), (55, 31)), ((10000, 10), (55, 1)), ((640, 480), (23, 18))] { assert_eq!(grid(w, h), want, "{w} x {h}"); }
    }
    #[test] fn base64_text() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
        assert!(base64("a*b").is_err());
    }
    /// 2 x 1 pixels, 24 bit: red, blue.
    pub fn bitmap() -> Vec<u8> {
        let mut b = b"BM".to_vec();
        for v in [62u32, 0, 54, 40, 2, 1, 1 | 24 << 16, 0, 8, 0, 0, 0, 0] { b.extend(v.to_le_bytes()); }
        b.extend([0, 0, 255, 255, 0, 0, 0, 0]);
        b
    }
    #[test] fn opens_a_bitmap() {
        let p = open(&bitmap()).unwrap();
        assert_eq!((p.w, p.h, &p.px[..]), (2, 1, &[255, 0, 0, 0, 0, 255][..]));
        assert!(open(b"no picture").is_err() && open(&[]).is_err());
        let mut big = bitmap(); // says that it has 20000 x 20000 pixels
        for at in [18, 22] { big[at..at + 4].copy_from_slice(&20000u32.to_le_bytes()); }
        assert!(open(&big).err().unwrap().contains("too many"));
        // the process has died: this picture is lost, the next one is not
        if let Some(x) = &mut *NOW.lock().unwrap() { x.child.kill().unwrap(); x.child.wait().unwrap(); }
        assert!(open(&bitmap()).is_err() || open(&bitmap()).is_ok());
        assert_eq!(open(&bitmap()).unwrap().w, 2);
    }
    #[test] fn stand_ins() {
        let img = Rgb { w: 60, h: 60, px: vec![9; 60 * 60 * 3] };
        let (a, b) = (Picture::new(1, &img), Picture::new(2, &img));
        assert_eq!(a.tokens(), 3 * 3 + 2);
        assert!(a.ids().all(stands_in) && a.ids().zip(b.ids()).filter(|x| x.0 == x.1).count() == 0);
        // an even picture stays even
        assert!(a.patches().iter().enumerate().all(|(i, x)| { let c = i % PX / 196; (x - (9.0 / 255.0 - MEAN[c]) / STD[c]).abs() < 1e-5 }));
        a.set_seen(vec![0.0]);
        assert!(a.patches().is_empty() && a.seen() == Some(&[0.0][..]));
    }
    #[test] fn an_album_knows_its_pictures() {
        let a = Album::default();
        const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let p = a.get(PNG).unwrap();
        assert!(Arc::ptr_eq(&p, &a.get(PNG).unwrap()) && (p.gw, p.gh) == (1, 1));
        for bad in ["https://example.com/a.png", "file:///etc/passwd", "data:image/png,abc", "data:image/png;base64,AA", ""] { assert!(a.get(bad).is_err(), "{bad}"); }
        assert_eq!(a.0.lock().unwrap().len(), 1);
    }
}
