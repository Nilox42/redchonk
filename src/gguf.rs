// GGUF v3 reader: metadata, the tensor directory across shards, and unbuffered reads (the model is bigger than the page
// cache can usefully hold next to the page-locked experts).
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

pub fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.read_at(buf, off) }
/// Opens a file for reads that go past the page cache, of whole pages into whole pages.
/// 0x4000 = O_DIRECT, Linux's unbuffered flag; the page cache takes over on filesystems that refuse it.
pub fn open_raw(p: &Path) -> std::io::Result<File> { OpenOptions::new().read(true).custom_flags(0x4000).open(p).or_else(|_| File::open(p)) }

#[derive(Debug, Clone)]
#[allow(dead_code)] // float lists are read past, never used
pub enum Value { Int(i64), Float(f64), Str(Vec<u8>), Strs(Vec<Vec<u8>>), Ints(Vec<i64>), Floats(Vec<f64>) }

#[derive(Debug, Clone)]
pub struct Tensor { pub name: String, pub ty: u32, pub dims: Vec<usize>, pub file: usize, pub off: u64 }
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const BF16: u32 = 30;
pub const MXFP4: u32 = 39;

impl Tensor {
    pub fn count(&self) -> usize { self.dims.iter().product() }
    /// Bytes of `n` consecutive elements (a multiple of the block size).
    pub fn try_bytes_of(&self, n: usize) -> Option<usize> {
        Some(match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q8_0 => n / 32 * 34, MXFP4 => n / 32 * 17, Q4_0 => n / 32 * 18, _ => return None })
    }
    pub fn bytes_of(&self, n: usize) -> usize {
        self.try_bytes_of(n).unwrap_or_else(|| panic!("{}: tensor type {} is not supported", self.name, self.ty))
    }
}

pub struct Gguf { pub meta: HashMap<String, Value>, pub tensors: HashMap<String, Tensor>, files: Vec<File>, pub dir: PathBuf }

/// Reads the header, past the page cache like everything else.
struct Rd<'a> { f: &'a File, buf: Aligned, from: u64, have: usize, at: usize }
impl Rd<'_> {
    const PIECE: usize = 1 << 20;
    fn new(f: &File) -> Rd<'_> { let mut buf = Aligned::new(); buf.reserve(Self::PIECE); Rd { f, buf, from: 0, have: 0, at: 0 } }
    fn position(&self) -> u64 { self.from + self.at as u64 }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = Vec::with_capacity(n);
        while b.len() < n {
            if self.at == self.have {
                if self.have % 4096 != 0 { return Err("GGUF header: the file ends in it".into()); } // only the end of a file cuts a page short
                (self.from, self.at) = (self.from + self.have as u64, 0);
                self.have = pread(self.f, &mut self.buf.slice()[..Self::PIECE], self.from).map_err(|e| format!("GGUF header: {e}"))?;
                if self.have == 0 { return Err("GGUF header: the file ends in it".into()); }
            }
            let k = (n - b.len()).min(self.have - self.at);
            b.extend_from_slice(&self.buf.slice()[self.at..self.at + k]);
            self.at += k;
        }
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap())) }
    fn str(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()?;
        if n > 1 << 28 { return Err("GGUF header: string too long".into()); }
        self.bytes(n as usize)
    }
    fn scalar(&mut self, t: u32) -> Result<Value, String> {
        Ok(match t {
            0 | 7 => Value::Int(self.bytes(1)?[0] as i64),
            1 => Value::Int(self.bytes(1)?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            3 => Value::Int(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_bits(self.u32()?) as f64),
            8 => Value::Str(self.str()?),
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_bits(self.u64()?)),
            _ => return Err(format!("GGUF header: value type {t}")),
        })
    }
    fn value(&mut self, t: u32) -> Result<Value, String> {
        if t != 9 { return self.scalar(t); }
        let et = self.u32()?;
        let n = self.u64()? as usize;
        let (mut s, mut i, mut f) = (vec![], vec![], vec![]);
        for _ in 0..n {
            match self.scalar(et)? { Value::Str(x) => s.push(x), Value::Int(x) => i.push(x), Value::Float(x) => f.push(x), _ => {} }
        }
        Ok(if et == 8 { Value::Strs(s) } else if !f.is_empty() { Value::Floats(f) } else { Value::Ints(i) })
    }
}

/// What one GGUF v3 file holds, be it a whole model or a part of one.
struct Part { f: File, meta: HashMap<String, Value>, tensors: Vec<Tensor> }
fn open_part(path: &Path) -> Result<Part, String> {
    let f = open_raw(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    let mut r = Rd::new(&f);
    if r.bytes(4)? != b"GGUF" || r.u32()? != 3 { return Err(format!("{}: not a GGUF v3 file", path.display())); }
    let (nt, nk) = (r.u64()?, r.u64()?);
    let mut meta = HashMap::new();
    for _ in 0..nk {
        let k = String::from_utf8_lossy(&r.str()?).into_owned();
        let t = r.u32()?;
        let v = r.value(t)?;
        meta.entry(k).or_insert(v);
    }
    let mut tensors = vec![];
    for _ in 0..nt {
        let name = String::from_utf8_lossy(&r.str()?).into_owned();
        let mut dims = vec![];
        for _ in 0..r.u32()? { dims.push(r.u64()? as usize); }
        let (ty, off) = (r.u32()?, r.u64()?);
        tensors.push(Tensor { name, ty, dims, file: 0, off });
    }
    // where the tensors begin; a file that says otherwise and is read as if it did not gives nonsense without a word
    let align = match meta.get("general.alignment") { None => 32, Some(Value::Int(a)) if *a > 0 => *a as u64, Some(_) => return Err(format!("{}: strange alignment", path.display())) };
    let base = r.position().next_multiple_of(align);
    for t in &mut tensors {
        t.off += base;
        // a type that is not supported gets its message from whoever needs the tensor
        if t.try_bytes_of(t.count()).is_some_and(|n| t.off + n as u64 > size) { return Err(format!("{}: {} is cut off (incomplete download?)", path.display(), t.name)); }
    }
    Ok(Part { f, meta, tensors })
}

/// A draft model and a picture reader lie beside the model without being part of it.
fn is_draft(p: &Path) -> bool { p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("dflash")) }
fn is_eyes(p: &Path) -> bool { p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().starts_with("mmproj")) }
fn in_folder(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).collect();
    v.sort();
    Ok(v)
}
/// The draft models in the model's folder.
pub fn drafts_near(dir: &Path) -> Vec<PathBuf> { in_folder(dir).unwrap_or_default().into_iter().filter(|p| is_draft(p)).collect() }
/// The same for the picture reader.
pub fn eyes_near(dir: &Path) -> Option<PathBuf> { in_folder(dir).ok()?.into_iter().find(|p| is_eyes(p)) }

/// The parts of a model given a .gguf file or a folder.
pub fn parts(path: &Path) -> Result<Vec<PathBuf>, String> {
    if !path.exists() { return Err(format!("{}: there is no such file or folder", path.display())); }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if path.is_file() && !name.contains("-of-") { return Ok(vec![path.into()]); }
    let dir = if path.is_dir() { path } else { path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")) };
    let mut v = in_folder(dir)?;
    if let Some(at) = name.find("-of-").filter(|_| path.is_file()) {
        let stem = &name[..at.saturating_sub(5)]; // without the number of the part
        v.retain(|p| p.file_name().unwrap().to_string_lossy().starts_with(stem));
    } else { v.retain(|p| !is_draft(p) && !is_eyes(p)); }
    if v.is_empty() { Err(format!("no .gguf file in {}", dir.display())) } else { Ok(v) }
}

impl Gguf {
    /// A model, of however many files, or one of its companions.
    pub fn open(path: &Path) -> Result<Self, String> {
        let list = parts(path)?;
        let mut g = Gguf { meta: HashMap::new(), tensors: HashMap::new(), files: vec![], dir: list[0].parent().unwrap().into() };
        for p in &list {
            let part = open_part(p)?;
            for (k, v) in part.meta { g.meta.entry(k).or_insert(v); }
            for t in part.tensors { g.tensors.insert(t.name.clone(), Tensor { file: g.files.len(), ..t }); }
            g.files.push(part.f);
        }
        Ok(g)
    }

    pub fn int(&self, k: &str) -> Option<i64> { match self.meta.get(k) { Some(Value::Int(i)) => Some(*i), _ => None } }
    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> { self.tensors.get(name).ok_or_else(|| format!("the model has no tensor {name}")) }

    /// Reads elements [first, first + n) of a tensor; the returned slice lives in `buf`.
    pub fn read<'a>(&self, t: &Tensor, first: usize, n: usize, buf: &'a mut Aligned) -> Result<&'a [u8], String> {
        let (off, len) = (t.off + t.bytes_of(first) as u64, t.bytes_of(n));
        let a = off & !4095;
        let skip = (off - a) as usize;
        let want = (skip + len).next_multiple_of(4096);
        buf.reserve(want);
        let mut got = 0;
        while got < skip + len {
            let r = pread(&self.files[t.file], &mut buf.slice()[got..want], a + got as u64).map_err(|e| format!("reading {}: {e}", t.name))?;
            if r == 0 { return Err(format!("reading {}: unexpected end of file", t.name)); }
            got += r;
        }
        Ok(&buf.slice()[skip..skip + len])
    }
    /// The numbers of a small tensor that the file holds as F32, F16 or BF16.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let mut b = Aligned::new();
        let d = self.read(t, 0, t.count(), &mut b)?;
        numbers(t.ty, d).ok_or_else(|| format!("{name}: expected floats, found type {}", t.ty))
    }
}

/// What the bytes of a tensor stand for, if they are F32, F16 or BF16.
pub fn numbers(ty: u32, d: &[u8]) -> Option<Vec<f32>> {
    let wide: fn(u16) -> f32 = match ty {
        F32 => return Some(d.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()),
        F16 => f16_to_f32,
        BF16 => bf16_to_f32,
        _ => return None,
    };
    Some(d.chunks_exact(2).map(|x| wide(u16::from_le_bytes([x[0], x[1]]))).collect())
}
pub fn f16_to_f32(h: u16) -> f32 {
    use std::arch::x86_64::*;
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
}
pub fn f32_to_f16(x: f32) -> u16 {
    use std::arch::x86_64::*;
    unsafe { _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 }
}
/// BF16 is F32 without the lower 16 bits.
pub fn bf16_to_f32(h: u16) -> f32 { f32::from_bits(u32::from(h) << 16) }

/// A 4096-byte aligned, growable byte buffer.
pub struct Aligned { p: *mut u8, n: usize }
unsafe impl Send for Aligned {}
impl Aligned {
    pub fn new() -> Aligned { Aligned { p: std::ptr::null_mut(), n: 0 } }
    pub fn reserve(&mut self, n: usize) {
        if n <= self.n { return; }
        unsafe {
            self.release();
            let l = std::alloc::Layout::from_size_align(n, 4096).unwrap();
            self.p = std::alloc::alloc_zeroed(l);
            if self.p.is_null() { std::alloc::handle_alloc_error(l); }
        }
        self.n = n;
    }
    pub fn slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
    unsafe fn release(&mut self) {
        if self.n > 0 { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n, 4096).unwrap()); }
        self.n = 0;
    }
}
impl Drop for Aligned { fn drop(&mut self) { unsafe { self.release() } } }

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    enum M<'a> { Int(i32), Str(&'a str) }
    struct T<'a> { name: &'a str, ty: u32, dims: &'a [usize], data: &'a [u8] }

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("redchonk-gguf-{}-{}-{}", std::process::id(), tag, NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_gguf(path: &Path, meta: &[(&str, M)], tensors: &[T]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for &(k, v) in meta {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            match v {
                M::Int(x) => { b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&(x as u32).to_le_bytes()); }
                M::Str(s) => { b.extend_from_slice(&8u32.to_le_bytes()); b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); }
            }
        }
        let mut data = Vec::new();
        for t in tensors {
            let off = data.len() as u64;
            b.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            b.extend_from_slice(t.name.as_bytes());
            b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in t.dims { b.extend_from_slice(&(d as u64).to_le_bytes()); }
            b.extend_from_slice(&t.ty.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            data.extend_from_slice(t.data);
        }
        let base = b.len().next_multiple_of(32);
        b.resize(base, 0);
        b.extend_from_slice(&data);
        std::fs::write(path, b).unwrap();
    }

    fn one(d: &Path, name: &str, tensor: &str) -> PathBuf { let p = d.join(name); write_gguf(&p, &[], &[T { name: tensor, ty: F16, dims: &[2], data: &[1, 2, 3, 4] }]); p }

    #[test]
    fn metadata_and_elements() {
        let d = temp_dir("one");
        let model = d.join("model.gguf");
        let data: Vec<u8> = (0..68).collect();
        write_gguf(&model, &[("n", M::Int(7)), ("arch", M::Str("nemochonk"))], &[T { name: "a.weight", ty: Q8_0, dims: &[32, 2], data: &data }, T { name: "odd.weight", ty: 99, dims: &[4], data: &[] }]);
        let g = Gguf::open(&model).unwrap();
        assert_eq!(g.int("n"), Some(7));
        assert!(matches!(g.meta.get("arch"), Some(Value::Str(s)) if s == b"nemochonk"));
        let (t, mut buf) = (g.tensor("a.weight").unwrap(), Aligned::new());
        assert_eq!((t.ty, t.dims.as_slice(), t.count()), (Q8_0, &[32, 2][..], 64));
        assert_eq!(g.read(t, 32, 32, &mut buf).unwrap(), &data[34..]);
        // a type nobody here can read is only an error for whoever wants it
        assert_eq!(g.tensor("odd.weight").unwrap().try_bytes_of(4), None);
        assert!(g.tensor("b.weight").is_err());
        let short = std::fs::read(&model).unwrap();
        std::fs::write(&model, &short[..short.len() - 1]).unwrap();
        assert!(Gguf::open(&model).err().unwrap().contains("cut off"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn folder_with_a_draft_model() {
        let d = temp_dir("draft");
        assert!(parts(&d).is_err() && drafts_near(&d).is_empty() && eyes_near(&d).is_none());
        let (draft, model, eyes) = (one(&d, "Chonk-DFlash2-Q4_0.gguf", "draft.weight"), one(&d, "Chonk-MXFP4.gguf", "blk.0.weight"), one(&d, "mmproj-Chonk-BF16.gguf", "mm.weight"));
        assert_eq!(parts(&d).unwrap(), vec![model.clone()]);
        assert_eq!(parts(&model).unwrap(), vec![model]);
        assert_eq!((drafts_near(&d), eyes_near(&d)), (vec![draft.clone()], Some(eyes)));
        assert!(Gguf::open(&draft).unwrap().tensor("draft.weight").is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_model_in_parts() {
        let d = temp_dir("numbered");
        let (a, b) = (one(&d, "chonk-00001-of-00002.gguf", "a.weight"), one(&d, "chonk-00002-of-00002.gguf", "b.weight"));
        one(&d, "other-00001-of-00001.gguf", "c.weight");
        assert_eq!(parts(&a).unwrap(), vec![a.clone(), b.clone()]);
        let g = Gguf::open(&b).unwrap();
        assert!(g.tensor("a.weight").is_ok() && g.tensor("b.weight").is_ok() && g.tensor("c.weight").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
