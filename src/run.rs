// What the server and the commands see of the engine: several conversations at once, each in a slot of its own.
use crate::grammar::Rules;
use crate::picture::Picture;
use std::sync::{atomic::AtomicBool, Arc};

#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temp: f32, pub top_p: f32, pub min_p: f32, pub top_k: i32, pub seed: u64, /// the seed alone is to fix the text, whatever the draft model guesses
    pub fixed: bool, pub penalty: Penalty }
/// `repeat` divides the score of every token among the last `window` ones, the question included; `frequency` (times how often)
/// and `presence` are subtracted for tokens of the answer.
#[derive(Clone, Copy, Debug)]
pub struct Penalty { pub repeat: f32, pub window: usize, pub frequency: f32, pub presence: f32 }
impl Default for Penalty { fn default() -> Penalty { Penalty { repeat: 1.0, window: 64, frequency: 0.0, presence: 0.0 } } }

/// Counted since the start, or for one answer.
/// lookups: experts asked for while writing; helper: those computed on the helper card; cold: those computed by the CPU.
/// guesses, right: tokens guessed ahead, and those that came true.
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats { pub passes: u64, pub lookups: u64, pub helper: u64, pub cold: u64, pub guesses: u64, pub right: u64 }
/// What only the whole engine has, counted since the start.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    /// The guesses by their place in the line (the first after a certain token, the second ...): how many were tried, and how many of them came true.
    pub places: [[u64; 2]; PLACES],
    /// Experts that moved from RAM to the main card for good, each in the place of another, and those lent to it for one chunk of a prompt.
    pub swaps: u64, pub lent: u64,
    /// Bytes over the links of the main card and of the helper: [into the card, out of it].
    pub links: [[u64; 2]; 2],
    /// Conversations on the SSD and the bytes they take: how it is now, not a count.
    pub stored: (usize, usize),
}
/// Most guesses for one chat in one pass.
pub const PLACES: usize = 7;

/// One answer to write.
pub struct Ask {
    /// The whole prompt: at least one token, at most `max_ctx` - 1.
    pub ids: Vec<u32>,
    /// Where its pictures begin: there `ids` has their stand-ins (Picture::ids). Only for an engine that `sees`.
    pub pictures: Vec<(usize, Arc<Picture>)>,
    /// Where other conversations are likely to branch off (the end of the system prompt); 0: nowhere.
    pub base: usize,
    /// So many tokens at the end of the prompt will be missing when the chat goes on: 2 for the empty thought of an answer without thoughts, else 0.
    pub passing: usize,
    /// Most tokens to write.
    pub max: usize,
    pub sp: Sampling,
    pub rules: Option<Rules>,
    /// Text the answer may copy besides the prompt itself (source.rs): only for guesses.
    pub sources: Vec<Vec<u32>>,
    /// Set from outside to stop, also in the middle of the prompt.
    pub cancel: Arc<AtomicBool>,
    pub to: Box<dyn Listener>,
}

/// Who gets the answer. Called on the engine's thread, between two passes that other conversations wait for: nothing here may block.
pub trait Listener: Send {
    /// The prompt has been read. `cached`: how many of its tokens were known already; `restored`: the conversation came back from there.
    fn read(&mut self, cached: usize, ms: f64, restored: Option<&'static str>);
    /// The next token; false ends the answer (the token still counts as written).
    fn token(&mut self, t: u32) -> bool;
    /// Nothing comes after this. It is always called, once, also after a cancel or a failure, even if `read` never was.
    fn done(self: Box<Self>, end: End);
}
#[derive(Clone, Debug)]
pub struct End {
    pub why: Why,
    pub written: usize,
    /// First token to last.
    pub write_ms: f64,
    /// Of this answer's tokens alone. `passes` it shared with another conversation count in full.
    pub stats: Stats,
    /// Tokens that `rules` forbade and that were drawn again.
    pub redrawn: usize,
}
#[derive(Clone, PartialEq, Debug)]
pub enum Why { /// `token` returned false
    Told, /// `max` tokens are written, or the context is full
    Length, Cancelled, Failed(String) }

pub trait Engine: Send {
    /// Conversations at once.
    fn slots(&self) -> usize;
    /// How many of them are writing or being read to.
    fn busy(&self) -> usize;
    /// Starts an answer in the slot that knows most of its prompt. Only while `busy` < `slots`.
    fn begin(&mut self, a: Ask);
    /// A little work for every busy slot: a part of a prompt, and a pass for those that write. Calls the listeners. 5 to 200 ms.
    fn step(&mut self);
    /// For when nobody waits for an answer. True: there is more to do at once, but whoever comes may come first.
    fn idle(&mut self) -> bool { false }
    /// The conversations from before the start that it still knows, in tokens; the one used last comes last.
    fn before(&self) -> Vec<Vec<u32>> { vec![] }
    /// Ordinary tokens, the ones repetition penalties apply to.
    fn set_usual(&mut self, usual: std::ops::Range<u32>);
    /// The longest conversation of one slot, in tokens.
    fn max_ctx(&self) -> usize;
    /// Whether prompts may have pictures.
    fn sees(&self) -> bool;
    fn stats(&self) -> (Stats, Totals);
    /// Experts on the main card, on the helper, and in all.
    fn experts(&self) -> (usize, usize, usize);
}
