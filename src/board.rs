// The dashboard: a page that is built into the program (board.html), and what it shows besides the server's own numbers. The server gives
// out both, at / and /dashboard, unless it was started with --dashboard none. Nothing of it is written to a drive: the graphs and the last
// requests are kept in RAM, and no text of a chat is among them. The cards' sensors are read only while somebody looks at the page.
use crate::disk::{number, Heat};
use crate::json::q;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub const PAGE: &str = include_str!("board.html");
/// The page's content type, and more headers: it may load nothing from anywhere, talk to this server only, and stand in no other page.
pub const KIND: &str = "text/html; charset=utf-8\r\nCache-Control: no-cache\r\nReferrer-Policy: no-referrer\r\nX-Content-Type-Options: nosniff\r\n\
    Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
/// From one point of the graphs to the next, and how many there are: 15 minutes.
pub const EVERY: Duration = Duration::from_secs(5);
const POINTS: usize = 181;
const REQUESTS: usize = 20;
const GIB: f64 = (1u64 << 30) as f64;

/// A graphics card, as Linux shows it. `link`: bytes per second each way between it and RAM, 0 if unknown.
pub struct Card { name: String, at: PathBuf, link: f64 }
impl Card {
    /// `way`: GT/s times lanes of the narrowest link on the way to it. PCIe 3 to 5 need 130 bits for 128; older links are not met with these cards.
    pub fn new(name: &str, pci: &str, way: f64) -> Card { Card { name: name.into(), at: Path::new("/sys/bus/pci/devices").join(pci), link: way * 1e9 / 8.0 * 128.0 / 130.0 } }
    fn json(&self) -> String {
        let hwmon = std::fs::read_dir(self.at.join("hwmon")).ok().and_then(|d| d.flatten().next()).map(|d| d.path()).unwrap_or_default();
        let all = [("busy", self.at.join("gpu_busy_percent"), 1.0), ("used", self.at.join("mem_info_vram_used"), GIB), ("total", self.at.join("mem_info_vram_total"), GIB), ("watts", hwmon.join("power1_average"), 1e6),
            ("cap", hwmon.join("power1_cap"), 1e6), ("hot", hwmon.join("temp2_input"), 1e3), ("mem", hwmon.join("temp3_input"), 1e3), ("fan", hwmon.join("fan1_input"), 1.0), ("mhz", hwmon.join("freq1_input"), 1e6)];
        format!("{{\"name\":{},\"link\":{:.0}{}}}", q(&self.name), self.link, all.iter().map(|(k, at, by)| format!(",\"{k}\":{}", number(at).map_or("null".into(), |v| format!("{:.2}", v as f64 / by)))).collect::<String>())
    }
}

/// What does not come from the engine: the cards, the main one first, and the drive's thermometer.
struct Around { cards: Vec<Card>, heat: Option<Heat>, /// conversations are kept on that drive
    keeps: bool }
pub struct Board { begun: Instant, around: OnceLock<Around>, past: Mutex<VecDeque<String>>, requests: Mutex<VecDeque<String>>, sensors: Mutex<Option<(Instant, String)>> }
impl Default for Board { fn default() -> Board { Board { begun: Instant::now(), around: OnceLock::new(), past: Mutex::default(), requests: Mutex::default(), sensors: Mutex::default() } } }

fn open<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }
impl Board {
    /// `drive`: a file or folder on the drive whose temperature is shown.
    pub fn look_at(&self, cards: Vec<Card>, drive: Option<&Path>, keeps: bool) { let _ = self.around.set(Around { cards, heat: drive.and_then(Heat::of), keeps }); }
    pub fn keeps(&self) -> bool { self.around.get().is_some_and(|a| a.keeps) }
    /// Counters as they are now, one point of the graphs: the page makes rates of the differences.
    pub fn point(&self, at: f64, counters: &[u64]) {
        let mut p = open(&self.past);
        if p.len() == POINTS { p.pop_front(); }
        p.push_back(format!("[{at:.1}{}]", counters.iter().map(|c| format!(",{c}")).collect::<String>()));
    }
    pub fn request(&self, json: String) { let mut r = open(&self.requests); r.truncate(REQUESTS - 1); r.push_front(json); }
    /// The members of the answer that come from here, each with a comma before it.
    pub fn json(&self) -> String {
        let list = |m: &Mutex<VecDeque<String>>| open(m).iter().cloned().collect::<Vec<_>>().join(",");
        format!(",\"up\":{:.1},\"past\":[{}],\"requests\":[{}]{}", self.begun.elapsed().as_secs_f64(), list(&self.past), list(&self.requests), self.sensors())
    }
    /// Read at most once a second, however many look.
    fn sensors(&self) -> String {
        let mut s = open(&self.sensors);
        if let Some((_, x)) = s.as_ref().filter(|x| x.0.elapsed() < Duration::from_secs(1)) { return x.clone(); }
        let (cards, heat) = self.around.get().map_or((String::new(), None), |a| (a.cards.iter().map(Card::json).collect::<Vec<_>>().join(","), a.heat.as_ref().and_then(Heat::degrees)));
        let ram = [crate::mem::available(), crate::mem::total()].map(|b| b.map_or("null".into(), |b| format!("{:.2}", b as f64 / GIB)));
        let x = format!(",\"cards\":[{cards}],\"drive\":{},\"ram\":[{}]", heat.map_or("null".into(), |(now, warns)| format!("[{now:.0},{warns:.0}]")), ram.join(","));
        *s = Some((Instant::now(), x.clone()));
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::J;

    #[test]
    fn sensors_as_linux_shows_them() {
        let d = std::env::temp_dir().join(format!("redchonk-board-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("hwmon/hwmon5")).unwrap();
        for (f, v) in [("gpu_busy_percent", "97"), ("mem_info_vram_used", "25193836544"), ("mem_info_vram_total", "25753026560"), ("hwmon/hwmon5/power1_average", "271000000"), ("hwmon/hwmon5/temp2_input", "88000")] { std::fs::write(d.join(f), format!("{v}\n")).unwrap(); }
        let j = J::parse(&Card { at: d.clone(), ..Card::new("A \"card\"", "", 256.0) }.json()).unwrap();
        let n = |k: &str| j.get(k).and_then(|v| v.num());
        assert_eq!((j.get("name").and_then(|v| v.str()), n("busy"), n("used"), n("watts"), n("hot")), (Some("A \"card\""), Some(97.0), Some(23.46), Some(271.0), Some(88.0)));
        assert_eq!((j.get("fan"), j.get("cap")), (None, None)); // what is not there is not made up
        assert_eq!(n("link").unwrap().round(), 31_507_692_308.0); // PCIe 4.0 with 16 lanes
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn only_the_newest_are_kept() {
        let b = Board::default();
        for i in 0..400 { b.point(i as f64 * 5.0, &[i, 2 * i]); b.request(format!("{{\"no\":{i}}}")); }
        let j = J::parse(&format!("{{\"a\":0{}}}", b.json())).unwrap();
        let (past, requests) = (j.get("past").unwrap().arr(), j.get("requests").unwrap().arr());
        assert_eq!((past.len(), requests.len()), (POINTS, REQUESTS));
        assert_eq!(past.last().unwrap().arr().iter().map(|x| x.num().unwrap()).collect::<Vec<_>>(), [1995.0, 399.0, 798.0]);
        assert_eq!(past.last().unwrap().arr()[0].num().unwrap() - past[0].arr()[0].num().unwrap(), 900.0);
        assert_eq!((requests[0].get("no").unwrap().num(), requests[19].get("no").unwrap().num()), (Some(399.0), Some(380.0)));
        assert!(j.get("cards").unwrap().arr().is_empty() && j.get("drive").is_none());
    }
}
