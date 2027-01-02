// OpenAI chat messages -> NemoChonk's prompt, and its answer -> text, reasoning and tool calls. The layout follows Mistral's full chat
// template for this model (the one inside the GGUF file has no tools).
use crate::json::J;
use crate::picture::Picture;
use crate::tok::{self, Tokenizer};
use std::collections::{hash_map::DefaultHasher, HashMap};
use std::hash::Hasher;
use std::sync::{Arc, Mutex};

/// What the answer starts with.
#[derive(Clone, PartialEq, Debug)]
pub enum Start { Text, ToolName, ToolArgs(String) }
pub struct Prompt { pub ids: Vec<u32>, /// and where each begins
    pub pictures: Vec<(usize, Arc<Picture>)>, pub start: Start, pub tools: Vec<String>, /// tokens before the first user message
    pub base: usize, /// what the chat has said before the answer, see `Trail`
    pub trail: u64, /// answers that came without their thoughts and got them back
    pub mended: usize }

/// The model's own answers, by what they say. Clients send an answer back with small changes that mean nothing, such as other
/// spaces in the arguments of a tool call; written out again it would be other tokens, and everything from there on would have
/// to be read anew. So an answer that says the same returns as exactly the tokens the model wrote. That alone matters, too: the model often
/// cuts words into other pieces than the tokenizer would. Locked only for a look-up: chats are laid out at the same time.
#[derive(Default)]
pub struct Memory(Mutex<Known>);
#[derive(Default)]
struct Known { answers: HashMap<String, (u64, Arc<Vec<u32>>)>, /// counts the uses: the answer whose last one is longest ago goes first
    now: u64 }
/// Some 6 KB each, under three names at most. A chat with tools writes hundreds of answers, and if only its first one is missing, all of it is read again.
const ANSWERS: usize = 30_000;
impl Memory {
    pub fn get(&self, key: &str) -> Option<Arc<Vec<u32>>> {
        let k = &mut *self.0.lock().unwrap();
        k.now += 1;
        k.answers.get_mut(key).map(|a| { a.0 = k.now; a.1.clone() })
    }
    /// The tokens of an answer that a client sends back. Many leave out its thoughts. The model was trained to see them: without, it forgets why it did
    /// something, and after some tool calls it stops thinking. So they come back, if it is certain which answer this is: by the id of its tool call, or
    /// because the chat has said the same up to there. The number is 1 if thoughts came back.
    fn find(&self, t: &Turn, trail: u64, mend: bool) -> Option<(Arc<Vec<u32>>, usize)> {
        let bare = t.bare();
        if mend && t.think.trim().is_empty() {
            if let Some(ids) = t.origin.and_then(|o| self.get(&by_call(o, &bare))).or_else(|| self.get(&by_place(trail, &bare))) { let n = ids.contains(&tok::THINK) as usize; return Some((ids, n)); }
        }
        // the model itself may have written what looks like a client's tags
        if let Some(ids) = t.raw.as_ref().and_then(|r| self.get(&meaning("", r, t.calls()))) { return Some((ids, 0)); }
        self.get(&meaning(&t.think, &t.text, t.calls())).map(|ids| (ids, 0))
    }
    /// An answer of the model, with everything by which it may be found again. `trail`: of the prompt; `origin`: what the ids of its tool calls begin with.
    pub fn keep(&self, think: &str, text: &str, calls: &[(String, String)], trail: u64, origin: Option<&str>, ids: Vec<u32>) {
        let calls = || calls.iter().map(|c| (c.0.as_str(), c.1.clone()));
        let (ids, bare) = (Arc::new(ids), meaning("", text, calls()));
        if let Some(o) = origin.filter(|_| calls().next().is_some()) { self.put(by_call(o, &bare), ids.clone()); }
        self.put(by_place(trail, &bare), ids.clone());
        self.put(meaning(think, text, calls()), ids);
    }
    pub fn add(&self, key: String, ids: Vec<u32>) { self.put(key, Arc::new(ids)); }
    fn put(&self, key: String, ids: Arc<Vec<u32>>) {
        let k = &mut *self.0.lock().unwrap();
        k.now += 1;
        k.answers.insert(key, (k.now, ids));
        if k.answers.len() > ANSWERS {
            // a tenth at once, so that this is rare
            let mut all: Vec<u64> = k.answers.values().map(|a| a.0).collect();
            let least = *all.select_nth_unstable(ANSWERS / 10).1;
            k.answers.retain(|_, a| a.0 >= least);
        }
    }
    /// The answers in the tokens of a conversation from before the engine started. Without them the first question to it does not find again what
    /// the engine itself wrote, and all of it is read anew. Returns how many there are.
    pub fn relearn(&self, tk: &Tokenizer, chat: &[u32]) -> usize {
        let (mut at, mut n, mut trail) = (0, 0, Trail::default());
        while let Some(i) = chat[at..].iter().position(|t| matches!(*t, tok::INST_END | tok::RESULTS_END)) {
            at += i + 1;
            let len = chat[at..].iter().position(|t| matches!(*t, tok::EOS | tok::INST | tok::SYS | tok::RESULTS)).unwrap_or(chat.len() - at);
            let (mut ids, next) = (&chat[at..at + len], chat.get(at + len));
            trail.walk(&chat[..at]);
            if next.is_some_and(|&t| t != tok::EOS) { continue; }
            // the newest answer may begin with the empty thought that the prompt put there; it is missing when the chat goes on
            if next.is_none_or(|_| at + len + 1 == chat.len()) { ids = ids.strip_prefix(&[tok::THINK, tok::THINK_END]).unwrap_or(ids); }
            let (think, text, calls) = said(tk, ids);
            if !ids.is_empty() { self.keep(&think, &text, &calls, trail.now(), None, ids.to_vec()); n += 1; }
            trail.answer(&meaning("", &text, calls.iter().map(|c| (c.0.as_str(), c.1.clone()))), at + len + next.is_some() as usize);
        }
        n
    }
}
fn by_call(origin: &str, bare: &str) -> String { format!("\u{3}{origin}\u{3}{:x}", hash(bare)) }
fn by_place(trail: u64, bare: &str) -> String { format!("\u{4}{trail:x}\u{4}{:x}", hash(bare)) }
fn hash(s: &str) -> u64 { let mut h = DefaultHasher::new(); h.write(s.as_bytes()); h.finish() }

/// What a chat has said so far, as its client knows it: without the thoughts, and without the tools and settings at its beginning, which may change. Two chats
/// with the same trail are the same chat.
#[derive(Default)]
struct Trail { h: DefaultHasher, /// tokens that are in
    at: usize, /// nothing counts before this token
    until: Option<u32> }
impl Trail {
    /// Goes on to the end of `ids`, the chat's tokens from its beginning.
    fn walk(&mut self, ids: &[u32]) {
        for &t in &ids[self.at.min(ids.len())..] {
            match (self.until, t) {
                (Some(end), _) => if t == end { self.until = None; },
                (None, tok::TOOLS) => self.until = Some(tok::TOOLS_END),
                (None, tok::SETTINGS) => self.until = Some(tok::SETTINGS_END),
                (None, tok::THINK) => self.until = Some(tok::THINK_END),
                _ => self.h.write_u32(t),
            }
        }
        self.at = ids.len();
    }
    /// An answer counts by what it says: the same one may come as other tokens. It ends before token `to`.
    fn answer(&mut self, bare: &str, to: usize) { self.h.write_u64(hash(bare)); self.at = to; }
    fn now(&self) -> u64 { self.h.finish() }
}

/// What an answer says, whatever its layout.
pub fn meaning<'a>(think: &str, text: &str, calls: impl Iterator<Item = (&'a str, String)>) -> String {
    let mut k = format!("{}\u{1}{}", think.trim(), text.trim());
    for (name, args) in calls { k += &format!("\u{1}{name}\u{2}{}", J::parse(&args).map_or(args, |j| j.sorted().python())); }
    k
}
/// What the tokens of an answer say.
fn said(tk: &Tokenizer, ids: &[u32]) -> (String, String, Vec<(String, String)>) {
    let (mut a, mut out) = (Answer::new(&Start::Text, vec![], false, vec![]), vec![]);
    for &t in ids.iter().chain([&tok::EOS]) { if !a.token(t, tk.bytes(t), tk.is_special(t), &mut out) { break; } }
    let (mut think, mut text, mut calls) = (String::new(), String::new(), vec![]);
    for p in out { match p { Piece::Think(t) => think += &t, Piece::Text(t) => text += &t, Piece::Begin(_) | Piece::More(_) => {} Piece::Call { name, args } => calls.push((name, args)) } }
    (think, text, calls)
}

/// Text as it is, or as a list of parts with a text each: Mistral's own clients send thoughts as [{"type": "text", "text": "..."}].
fn text_of(v: &J) -> String {
    match v {
        J::Str(s) => s.clone(),
        J::Arr(a) => a.iter().filter_map(|p| p.str().or_else(|| ["text", "thinking", "summary"].iter().find_map(|k| p.get(k)?.str()))).collect(),
        _ => String::new(),
    }
}
fn kind(part: &J) -> &str { part.get("type").and_then(|t| t.str()).unwrap_or("text") }
fn is_thought(part: &J) -> bool { matches!(kind(part), "thinking" | "reasoning") }
/// The thoughts in a part of a message.
fn thought(part: &J) -> String { part.get("thinking").or(part.get("reasoning")).or(part.get("text")).or(part.get("summary")).map_or(String::new(), text_of) }
/// The thoughts that stand beside a message's content, by the names clients give them. What is empty was left out.
fn beside(m: &J) -> String {
    ["reasoning_content", "reasoning", "thinking", "reasoning_details", "thinking_blocks"].iter().filter_map(|k| m.get(k)).map(text_of).find(|t| !t.trim().is_empty()).unwrap_or_default()
}
/// Thoughts that a client has written into the text itself, between tags at its beginning, and the text behind them.
fn tagged(text: &str) -> Option<(&str, &str)> {
    let t = text.trim_start();
    let (think, rest) = [("<think>", "</think>"), ("<thinking>", "</thinking>"), ("[THINK]", "[/THINK]")].iter().find_map(|(a, b)| t.strip_prefix(a)?.split_once(b))?;
    Some((think.trim(), rest.trim_start()))
}

/// An answer as a client sends it back. `raw`: its text with the tags that were thoughts; `origin`: what the ids of its tool calls begin with, if they are ours.
struct Turn<'a> { think: String, text: String, raw: Option<String>, calls: Vec<(&'a str, String)>, origin: Option<&'a str> }
impl<'a> Turn<'a> {
    /// None: there is something else in it, or thoughts behind the text.
    fn of(m: &'a J) -> Option<Turn<'a>> {
        let (mut think, mut text) = (String::new(), String::new());
        match m.get("content") {
            None => {}
            Some(J::Str(s)) => text = s.clone(),
            Some(J::Arr(parts)) => for p in parts {
                match kind(p) {
                    _ if is_thought(p) => if text.is_empty() { think += &thought(p) } else { return None },
                    "text" | "input_text" | "output_text" => text += p.str().or_else(|| p.get("text")?.str()).unwrap_or(""),
                    _ => return None,
                }
            },
            Some(_) => return None,
        }
        if think.trim().is_empty() { think = beside(m); }
        let mut raw = None;
        if think.is_empty() { if let Some((t, rest)) = tagged(&text) { let (t, rest) = (t.to_string(), rest.to_string()); think = t; raw = Some(std::mem::replace(&mut text, rest)); } }
        let calls = calls_of(m)?;
        let origin = m.get("tool_calls").and_then(|c| c.arr().first()?.get("id")?.str()?.strip_prefix("call_")).and_then(|i| Some(&i[..i.rfind(['-', '_'])?]));
        Some(Turn { think, text, raw, calls, origin })
    }
    fn calls(&self) -> impl Iterator<Item = (&'a str, String)> + '_ { self.calls.iter().cloned() }
    fn bare(&self) -> String { meaning("", &self.text, self.calls()) }
}
fn calls_of(m: &J) -> Option<Vec<(&str, String)>> {
    m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().map(|c| {
        let f = c.get("function").unwrap_or(c);
        Some((f.get("name")?.str()?, match f.get("arguments") { Some(J::Str(s)) if !s.trim().is_empty() => s.clone(), Some(J::Str(_)) | None => "{}".into(), Some(a) => a.python() }))
    }).collect()
}

/// Opens the picture behind a data: URL.
pub type Look<'a> = &'a dyn Fn(&str) -> Result<Arc<Picture>, String>;
struct Out<'a> { tk: &'a Tokenizer, ids: Vec<u32>, buf: String, look: Option<Look<'a>>, pictures: Vec<(usize, Arc<Picture>)> }
impl Out<'_> {
    fn text(&mut self, s: &str) { self.buf.push_str(s); }
    /// Control tokens only come from here: the same letters inside a message stay ordinary text.
    fn special(&mut self, id: u32) { self.flush(); self.ids.push(id); }
    fn flush(&mut self) { if !self.buf.is_empty() { self.ids.extend(self.tk.encode(&self.buf)); self.buf.clear(); } }
}

/// The data of a picture in the spellings clients use: image_url as a text or with a url inside, image, source.data.
fn url(p: &J) -> Option<&str> {
    let u = |k: &str| p.get(k).and_then(|x| x.str().or_else(|| x.get("url")?.str()));
    u("image_url").or(u("image")).or(u("url")).or(p.get("source").and_then(|s| s.get("data")?.str()))
}
/// Appends a message's text and pictures. `text`: whether text of the same block stands before it.
fn content(m: &J, text: &mut bool, o: &mut Out) -> Result<(), String> {
    let mut sep = if *text { "\n\n" } else { "" };
    match m.get("content") {
        None => {}
        Some(J::Str(s)) => if !s.is_empty() { o.text(sep); o.text(s); *text = true; },
        Some(J::Arr(parts)) => for p in parts {
            let kind = p.get("type").and_then(|t| t.str()).unwrap_or("text");
            let s = match kind {
                _ if p.str().is_some() => p.str().unwrap(),
                "text" | "input_text" | "output_text" => p.get("text").and_then(|t| t.str()).unwrap_or(""),
                "image" | "image_url" | "input_image" => {
                    let look = o.look.ok_or("this server reads text only: a message contains a picture")?;
                    if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
                    let pic = look(url(p).ok_or("a picture part has no picture")?)?;
                    o.flush();
                    let at = o.ids.len();
                    o.ids.extend(pic.ids());
                    o.ids.push(tok::IMG_END);
                    o.pictures.push((at, pic));
                    (sep, *text) = ("", false);
                    ""
                }
                "thinking" | "reasoning" => {
                    // an empty one would tell the model that it had not thought
                    let t = thought(p);
                    if !t.trim().is_empty() { o.special(tok::THINK); o.text(&t); o.special(tok::THINK_END); (sep, *text) = ("", false); }
                    ""
                }
                _ => return Err(format!("content of type '{kind}' is not supported")),
            };
            if !s.is_empty() { o.text(sep); o.text(s); (sep, *text) = ("", true); }
        },
        Some(_) => return Err("a message's content must be text or a list of parts".into()),
    }
    Ok(())
}

fn role(m: &J) -> &str {
    match m.get("role").and_then(|r| r.str()).unwrap_or("user") { "developer" => "system", "function" => "tool", r => r }
}

/// `look`: None if the engine reads text only. Answers that come back without their thoughts get them back, unless the request says "preserve_thinking": false.
pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    let keep = body.get("preserve_thinking").or_else(|| body.get("chat_template_kwargs")?.get("preserve_thinking"));
    build_with(body, tk, memory, look, keep != Some(&J::Bool(false)))
}
/// `mend`: whether thoughts that were left out come back.
pub fn build_with(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>, mend: bool) -> Result<Prompt, String> {
    let mut base = 0;
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    // none | low | high | max are the model's own levels; the others are OpenAI's names
    let effort = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).and_then(|e| e.str()).unwrap_or("low");
    let effort = match effort { "none" | "off" => "none", "minimal" | "low" => "low", "medium" | "high" => "high", "xhigh" | "max" => "max", e => return Err(format!("reasoning_effort '{e}' is unknown: use none, low, high or max")) };
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<J> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name")?.clone();
        Some(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), J::Obj(vec![("name".into(), name),
            ("description".into(), f.get("description").cloned().unwrap_or(J::Str(String::new()))), ("parameters".into(), f.get("parameters").cloned().unwrap_or(J::Obj(vec![])))]))]))
    }).collect();

    o.special(tok::BOS);
    let (mut settings, mut text, mut mended, mut trail) = (false, false, 0, Trail::default());
    let mut calls: Vec<&J> = vec![];
    let mut results: Vec<&J> = vec![];
    for (i, m) in msgs.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&msgs[i - 1]) != r;
        let last = i + 1 == msgs.len() || role(&msgs[i + 1]) != r;
        if first || r == "system" { text = false; }
        match r {
            "system" => { o.special(tok::SYS); content(m, &mut text, &mut o)?; o.special(tok::SYS_END); }
            "user" => {
                if !settings {
                    settings = true;
                    if !tools.is_empty() { o.special(tok::TOOLS); o.text(&J::Arr(tools.clone()).python()); o.special(tok::TOOLS_END); }
                    if effort != "none" { o.special(tok::SETTINGS); o.text(&format!("{{\"reasoning_effort\": \"{effort}\"}}")); o.special(tok::SETTINGS_END); }
                }
                if base == 0 { o.flush(); base = o.ids.len(); }
                if first { o.special(tok::INST); }
                content(m, &mut text, &mut o)?;
                if last { o.special(tok::INST_END); }
            }
            "assistant" => {
                let prefix = m.get("prefix").is_some_and(|p| p.is_true());
                let (turn, whole) = (Turn::of(m), first && last && !prefix);
                if let Some(t) = turn.as_ref().filter(|_| whole) {
                    o.flush();
                    trail.walk(&o.ids);
                    if let Some((ids, n)) = memory.find(t, trail.now(), mend) {
                        mended += n;
                        o.ids.extend_from_slice(&ids);
                        o.special(tok::EOS);
                        trail.answer(&t.bare(), o.ids.len());
                        calls = m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().collect();
                        continue;
                    }
                }
                let within = m.get("content").is_some_and(|c| c.arr().iter().any(|p| is_thought(p) && !thought(p).trim().is_empty()));
                let tags = turn.as_ref().filter(|t| t.raw.is_some());
                let t = match tags { Some(t) => t.think.clone(), None if within => String::new(), None => beside(m) };
                if !t.is_empty() { o.special(tok::THINK); o.text(&t); o.special(tok::THINK_END); text = false; }
                match tags { Some(t) => if !t.text.is_empty() { if text { o.text("\n\n"); } o.text(&t.text); text = true; }, None => content(m, &mut text, &mut o)? }
                if first { calls.clear(); }
                calls.extend(m.get("tool_calls").map_or(&[][..], |c| c.arr()));
                if last {
                    for c in &calls {
                        let f = c.get("function").unwrap_or(c);
                        o.special(tok::CALLS);
                        o.text(f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?);
                        o.special(tok::ARGS);
                        match f.get("arguments") { Some(J::Str(s)) if !s.is_empty() => o.text(s), Some(J::Str(_)) | None => o.text("{}"), Some(a) => o.text(&a.python()) }
                    }
                    if !prefix { o.special(tok::EOS); }
                    if let Some(t) = turn.filter(|_| whole) { trail.answer(&t.bare(), o.ids.len()); }
                }
            }
            "tool" => {
                results.push(m);
                if last {
                    // in the order of the calls, whatever order the results came in
                    let id = |m: &J| m.get("tool_call_id").and_then(|i| i.str()).unwrap_or("").to_string();
                    let order: Vec<String> = calls.iter().filter_map(|c| c.get("id").and_then(|i| i.str()).map(|s| s.to_string())).filter(|s| !s.is_empty()).collect();
                    let known = |m: &J| order.contains(&id(m));
                    let sorted: Vec<&J> = order.iter().flat_map(|c| results.iter().copied().filter(|m| id(m) == *c).collect::<Vec<_>>()).chain(results.iter().copied().filter(|m| !known(m))).collect();
                    for m in sorted { o.special(tok::RESULTS); content(m, &mut false, &mut o)?; o.special(tok::RESULTS_END); }
                    results.clear();
                    calls.clear();
                }
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
    }
    o.flush();
    trail.walk(&o.ids);
    // A forced tool call: the answer is started for the model.
    let mut start = Start::Text;
    let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
    if let Some(n) = named {
        if !tools.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|x| x.str()) == Some(n)) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
        o.special(tok::CALLS); o.text(n); o.special(tok::ARGS);
        start = Start::ToolArgs(n.into());
    } else if choice.and_then(|c| c.str()) == Some("required") {
        if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
        o.special(tok::CALLS);
        start = Start::ToolName;
    } else if effort == "none" && role(msgs.last().unwrap()) != "assistant" { o.special(tok::THINK); o.special(tok::THINK_END); }
    o.flush();
    let tools = tools.iter().filter_map(|t| t.get("function")?.get("name")?.str().map(|s| s.to_string())).collect();
    Ok(Prompt { ids: o.ids, pictures: o.pictures, start, tools, base, trail: trail.now(), mended })
}

// ---------------------------------------------------------------- answers
#[derive(Debug, PartialEq, Clone)]
pub enum Piece { Think(String), Text(String), /// a tool call begins, with this name
    Begin(String), /// the next part of its arguments, while the model still writes them
    More(String), /// the call is complete: all parts together. Cut off in the middle, it never comes
    Call { name: String, args: String } }

#[derive(PartialEq, Clone, Copy, Debug)]
enum Mode { Text, Think, Name, Id, Args }

/// Takes the model's tokens one by one and cuts them into pieces.
pub struct Answer { mode: Mode, bytes: Vec<u8>, held: String, name: String, args: String, /// the name under which the call being written has begun
    begun: Option<String>, /// how far its arguments have gone out
    gone: usize, stops: Vec<String>, one_call: bool, tools: Vec<String>, pub calls: usize, /// the model ended the answer itself
    pub ended: bool }

impl Answer {
    pub fn new(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>) -> Answer {
        let (mode, name) = match start { Start::Text => (Mode::Text, String::new()), Start::ToolName => (Mode::Name, String::new()), Start::ToolArgs(n) => (Mode::Args, n.clone()) };
        Answer { mode, bytes: vec![], held: String::new(), name, args: String::new(), begun: None, gone: 0, stops, one_call, tools, calls: 0, ended: false }
    }
    /// Returns false when the answer is over.
    pub fn token(&mut self, id: u32, raw: &[u8], special: bool, out: &mut Vec<Piece>) -> bool {
        if !special {
            self.bytes.extend_from_slice(raw);
            // hold back an unfinished character at the end
            let keep = match std::str::from_utf8(&self.bytes) { Err(e) if e.error_len().is_none() => e.valid_up_to(), _ => self.bytes.len() };
            let s = String::from_utf8_lossy(&self.bytes[..keep]).into_owned();
            self.bytes.drain(..keep);
            return self.add(&s, out);
        }
        if !self.rest(out) { return false; }
        match id {
            tok::EOS | tok::BOS | tok::INST => { self.end_call(out, true); self.ended = id == tok::EOS; return false; }
            tok::THINK => { self.end_call(out, false); self.mode = Mode::Think; }
            tok::THINK_END => {
                // what stood where a name belongs was a thought, see `call`
                if self.mode == Mode::Name { let t = std::mem::take(&mut self.name); if !t.trim().is_empty() { out.push(Piece::Think(t.trim().into())); } }
                self.end_call(out, false);
                self.mode = Mode::Text;
            }
            tok::CALLS => {
                self.end_call(out, true);
                if self.one_call && self.calls > 0 { return false; }
                self.mode = Mode::Name;
            }
            tok::CALL_ID if self.mode == Mode::Name => self.mode = Mode::Id,
            tok::ARGS if matches!(self.mode, Mode::Name | Mode::Id) => self.mode = Mode::Args,
            _ => {}
        }
        true
    }
    fn add(&mut self, s: &str, out: &mut Vec<Piece>) -> bool {
        if s.is_empty() { return true; }
        match self.mode {
            Mode::Think => out.push(Piece::Think(s.into())),
            Mode::Name => self.name.push_str(s),
            Mode::Args => { self.args.push_str(s); self.args_so_far(out); }
            Mode::Id => {}
            Mode::Text => {
                self.held.push_str(s);
                if let Some(at) = self.stops.iter().filter_map(|x| self.held.find(x.as_str())).min() {
                    self.held.truncate(at);
                    self.let_go(out);
                    return false;
                }
                // what could still become a stop string waits
                let n = (0..self.held.len()).find(|&i| self.held.is_char_boundary(i) && self.stops.iter().any(|x| x.starts_with(&self.held[i..]))).unwrap_or(self.held.len());
                if n > 0 { out.push(Piece::Text(self.held.drain(..n).collect())); }
            }
        }
        true
    }
    fn let_go(&mut self, out: &mut Vec<Piece>) { if !self.held.is_empty() { out.push(Piece::Text(std::mem::take(&mut self.held))); } }
    /// Ends a run of ordinary text before a control token.
    fn rest(&mut self, out: &mut Vec<Piece>) -> bool {
        if !self.bytes.is_empty() { let s = String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned(); if !self.add(&s, out) { return false; } }
        self.let_go(out);
        true
    }
    /// Hands on what has come of the arguments. White space waits until something follows, for around them it is left out.
    fn args_so_far(&mut self, out: &mut Vec<Piece>) {
        let end = self.args.trim_end().len();
        if end <= self.gone { return; }
        if self.begun.is_none() {
            let name = std::mem::take(&mut self.name);
            let Some(name) = self.called(&name, out) else { return };
            out.push(Piece::Begin(name.clone()));
            (self.begun, self.gone) = (Some(name), self.args.len() - self.args.trim_start().len());
        }
        out.push(Piece::More(self.args[self.gone..end].into()));
        self.gone = end;
    }
    /// Hands out the tool call being written. `whole`: the model ended it itself.
    fn end_call(&mut self, out: &mut Vec<Piece>, whole: bool) {
        if !matches!(self.mode, Mode::Name | Mode::Id | Mode::Args) { return; }
        let (name, args, begun) = (std::mem::take(&mut self.name), std::mem::take(&mut self.args), self.begun.take());
        self.gone = 0;
        let had_args = self.mode == Mode::Args;
        self.mode = Mode::Text;
        if !whole && J::parse(&args).is_err() { return; } // cut off in the middle
        if let Some(name) = begun { self.calls += 1; out.push(Piece::Call { name, args: args.trim().into() }); return; }
        let name = name.trim();
        if !had_args && name.starts_with(['[', '{']) {
            // older form: a JSON list of {"name", "arguments"}
            if let Ok(v) = J::parse(name) {
                let one = [v.clone()];
                for c in if let J::Arr(a) = &v { &a[..] } else { &one } {
                    let Some(n) = c.get("name").and_then(|n| n.str()) else { continue };
                    let a = match c.get("arguments") { Some(J::Str(s)) => s.clone(), Some(a) => a.python(), None => "{}".into() };
                    self.call(n, &a, out);
                }
            }
            return;
        }
        match name.find('{') { Some(i) if !had_args => self.call(name[..i].trim(), &name[i..], out), _ => self.call(name, &args, out) }
    }
    /// A call that is there at once.
    fn call(&mut self, name: &str, args: &str, out: &mut Vec<Piece>) {
        let Some(name) = self.called(name, out) else { return };
        let args = if args.trim().is_empty() { "{}" } else { args.trim() };
        self.calls += 1;
        out.extend([Piece::Begin(name.clone()), Piece::More(args.into()), Piece::Call { name, args: args.into() }]);
    }
    /// The name of a call, if it has one. Made to call a tool at once, the model may think aloud first, right where the name belongs:
    /// "I'll look it up.get_weather"
    fn called(&self, name: &str, out: &mut Vec<Piece>) -> Option<String> {
        let name = name.trim();
        if name.is_empty() { return None; }
        if self.tools.iter().any(|t| t == name) { return Some(name.into()); }
        let word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
        let found = self.tools.iter().filter(|t| name.strip_suffix(t.as_str()).is_some_and(|b| !b.ends_with(word))).max_by_key(|t| t.len());
        let Some(t) = found else { return Some(name.into()) };
        let thought = name[..name.len() - t.len()].trim();
        if !thought.is_empty() { out.push(Piece::Think(thought.into())); }
        Some(t.clone())
    }
    /// The answer stopped without an end token (length limit or cancelled).
    pub fn finish(&mut self, out: &mut Vec<Piece>) { self.rest(out); self.end_call(out, false); }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(a: &mut Answer, toks: &[(u32, &[u8])]) -> (Vec<Piece>, bool) {
        let mut out = vec![];
        for &(id, b) in toks { if !a.token(id, b, id < 1000, &mut out) { return (out, false); } }
        (out, true)
    }
    /// The pieces without the parts of calls, which have to be the same as the calls.
    fn whole(p: Vec<Piece>) -> Vec<Piece> {
        let (mut out, mut open) = (vec![], None);
        for x in p {
            match (x, &mut open) {
                (Piece::Begin(n), None) => open = Some((n, String::new())),
                (Piece::More(t), Some((_, a))) => { assert!(!t.is_empty()); *a += &t; }
                (Piece::Call { name, args }, Some(o)) => { assert_eq!((&name, &args), (&o.0, &o.1)); open = None; out.push(Piece::Call { name, args }); }
                (x @ (Piece::Think(_) | Piece::Text(_)), None) => out.push(x),
                (x, o) => panic!("{x:?} after {o:?}"),
            }
        }
        assert_eq!(open, None);
        out
    }
    const T: u32 = 5000;
    /// The arguments go out while they are written, without the white space around them, and characters stay whole.
    #[test] fn calls_while_they_are_written() {
        let mut a = Answer::new(&Start::Text, vec!["a".into()], false, vec![]);
        let steps: [(u32, &[u8], &[&str]); 12] = [(tok::CALLS, b"", &[]), (T, b"ls", &[]), (tok::ARGS, b"", &[]), (T, b" \n", &[]), (T, b" {\"a\":", &["+ls", "{\"a\":"]), (T, b" ", &[]), (T, b"\"\xe2\x82", &[" \""]), (T, b"\xac", &["\u{20ac}"]),
            (T, b"\"} ", &["\"}"]), (T, b"\n", &[]), (tok::CALLS, b"", &["=ls {\"a\": \"\u{20ac}\"}"]), (T, b"x", &[])];
        for (i, (id, raw, want)) in steps.into_iter().enumerate() {
            let mut out = vec![];
            assert!(a.token(id, raw, id < 1000, &mut out));
            let got: Vec<String> = out.into_iter().map(|p| match p { Piece::Begin(n) => "+".to_string() + &n, Piece::More(t) => t, Piece::Call { name, args } => format!("={name} {args}"), p => panic!("{p:?}") }).collect();
            assert_eq!(got, want, "step {i}");
        }
    }
    /// A call that is broken off: its parts are out, but it never becomes a call, and nothing of it gets into the next one.
    #[test] fn broken_off_while_it_was_written() {
        for (end, rest) in [(tok::THINK, tok::THINK_END), (tok::THINK_END, tok::THINK_END)] {
            let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
            let (p, _) = run(&mut a, &[(tok::CALLS, b""), (T, b"w"), (tok::ARGS, b""), (T, b"{\"x\": \"unfin"), (end, b""), (rest, b""), (tok::CALLS, b""), (T, b"ls"), (tok::ARGS, b""), (T, b"{}"), (tok::EOS, b"")]);
            assert_eq!(p[..2], [Piece::Begin("w".into()), Piece::More("{\"x\": \"unfin".into())]);
            assert_eq!((whole(p[2..].to_vec()), a.calls), (vec![Piece::Call { name: "ls".into(), args: "{}".into() }], 1));
        }
        // complete by then, it counts
        let mut a = Answer::new(&Start::ToolArgs("w".into()), vec![], false, vec![]);
        let (mut p, _) = run(&mut a, &[(T, b"{\"x\": 1}")]);
        a.finish(&mut p);
        assert_eq!((whole(p), a.calls), (vec![Piece::Call { name: "w".into(), args: "{\"x\": 1}".into() }], 1));
    }
    #[test] fn calls_and_thoughts() {
        let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
        let (p, go) = run(&mut a, &[(tok::THINK, b""), (T, b"hm"), (tok::THINK_END, b""), (T, b"Ok."), (tok::CALLS, b""), (T, b"re"), (T, b"ad"), (tok::ARGS, b""), (T, b"{\"a\":"), (T, b" 1}"),
            (tok::CALLS, b""), (T, b"ls"), (tok::ARGS, b""), (tok::EOS, b"")]);
        assert!(!go);
        assert_eq!(whole(p), vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), Piece::Call { name: "read".into(), args: "{\"a\": 1}".into() }, Piece::Call { name: "ls".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 2);
    }
    #[test] fn split_characters() {
        let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
        let e = "é€😀".as_bytes();
        let (p, _) = run(&mut a, &e.iter().map(std::slice::from_ref).map(|b| (T, b)).collect::<Vec<_>>());
        assert_eq!(p, vec![Piece::Text("é".into()), Piece::Text("€".into()), Piece::Text("😀".into())]);
    }
    #[test] fn stop_strings() {
        let mut a = Answer::new(&Start::Text, vec!["END".into(), "\n\n".into()], false, vec![]);
        let (p, go) = run(&mut a, &[(T, b"one E"), (T, b"Nd two EN"), (T, b"D three")]);
        assert!(!go);
        let s: String = p.iter().map(|x| if let Piece::Text(t) = x { t.as_str() } else { "" }).collect();
        assert_eq!(s, "one ENd two ");
    }
    #[test] fn a_call_cut_off_is_none() {
        let mut a = Answer::new(&Start::ToolArgs("w".into()), vec![], false, vec![]);
        let (mut p, _) = run(&mut a, &[(T, b"{\"x\": \"unfin")]);
        a.finish(&mut p);
        assert_eq!((p, a.calls), (vec![Piece::Begin("w".into()), Piece::More("{\"x\": \"unfin".into())], 0));
    }
    #[test] fn older_call_form() {
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec![]);
        let (p, _) = run(&mut a, &[(T, b"[{\"name\": \"f\", \"arguments\": {\"k\": [1, 2.50]}}]"), (tok::EOS, b"")]);
        assert_eq!(whole(p), vec![Piece::Call { name: "f".into(), args: "{\"k\": [1, 2.50]}".into() }]);
    }
    #[test] fn thoughts_before_the_name() {
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec!["weather".into(), "get_weather".into()]);
        let (p, _) = run(&mut a, &[(T, b"I'll call.get_weather"), (tok::ARGS, b""), (T, b"{}"), (tok::CALLS, b""), (T, b"my_weather"), (tok::ARGS, b""), (tok::EOS, b"")]);
        let call = |n: &str| Piece::Call { name: n.into(), args: "{}".into() };
        assert_eq!(whole(p), vec![Piece::Think("I'll call.".into()), call("get_weather"), call("my_weather")]);
        // closed like a thought, with the call behind it
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec!["get_weather".into()]);
        let (p, _) = run(&mut a, &[(T, b"I'll call it"), (tok::THINK_END, b""), (tok::CALLS, b""), (T, b"get_weather"), (tok::ARGS, b""), (T, b"{}"), (tok::EOS, b"")]);
        assert_eq!(whole(p), vec![Piece::Think("I'll call it".into()), call("get_weather")]);
    }
    #[test] fn same_meaning() {
        let m = |s: &str| { let j = J::parse(s).unwrap(); let t = Turn::of(&j).unwrap(); meaning(&t.think, &t.text, t.calls()) };
        let a = meaning("think\n", "", [("edit", "{\"b\": 1.0, \"a\": [\"x y\"]}".to_string())].into_iter());
        assert_eq!(a, m(r#"{"reasoning_content":"think","content":null,"tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x y\"],\"b\":1}"}}]}"#));
        assert_ne!(a, m(r#"{"reasoning_content":"think","content":"","tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x  y\"],\"b\":1}"}}]}"#));
        assert_ne!(a, m(r#"{"content":"","tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x y\"],\"b\":1}"}}]}"#));
    }
    #[test] fn json_round_trip() {
        let s = "{\"a\": [1, -2.50, 1e-7, true, null], \"b\": {\"ü\\n\\\"\\\\\": \"\\u0001😀\"}}";
        assert_eq!(J::parse(s).unwrap().python(), s);
        assert_eq!(J::parse("\"\\ud83d\\ude00\\ud800x\"").unwrap(), J::Str("😀\u{FFFD}x".into()));
        for bad in ["", "{", "[1,]", "{\"a\"}", "\"\\u12\"", "01x", "nul", "[1] 2"] { assert!(J::parse(bad).is_err(), "{bad}"); }
        assert!(J::parse(&"[".repeat(100000)).is_err());
    }
    fn key(s: (String, String, Vec<(String, String)>)) -> String { meaning(&s.0, &s.1, s.2.iter().map(|c| (c.0.as_str(), c.1.clone()))) }
    /// However a client sends thoughts, the model gets to see them; and where there are none, no empty ones.
    #[test] fn thoughts_in_every_spelling() {
        let lay = |answer: &str| laid_out(&format!(r#"{{"messages":[{{"role":"user","content":"q"}},{{"role":"assistant",{answer}}}]}}"#), &Memory::default()).unwrap().split("[/INST]").nth(1).unwrap().to_string();
        for a in [r#""content":"ok","reasoning_content":"WHY""#, r#""content":"ok","reasoning":"WHY""#, r#""content":"ok","reasoning_content":"","reasoning":"WHY""#, r#""content":"ok","thinking":"WHY""#,
            r#""content":"ok","reasoning_details":[{"type":"reasoning.text","text":"W"},{"type":"reasoning.summary","summary":"HY"},{"type":"reasoning.encrypted","data":"x"}]"#,
            r#""content":"ok","thinking_blocks":[{"type":"thinking","thinking":"WHY","signature":"x"}]"#, r#""content":[{"type":"thinking","thinking":"WHY"},{"type":"text","text":"ok"}]"#,
            r#""content":[{"type":"thinking","thinking":[{"type":"text","text":"WHY"}],"closed":true},{"type":"text","text":"ok"}]"#, r#""content":[{"type":"reasoning","text":"WHY"},{"type":"text","text":"ok"}],"reasoning_content":"WHY""#,
            r#""content":"<think>\nWHY\n</think>\n\nok""#, r#""content":[{"type":"text","text":"<thinking>WHY</thinking>ok"}]"#, r#""content":"[THINK]WHY[/THINK]ok""#] { assert_eq!(lay(a), "[THINK]WHY[/THINK]ok</s>", "{a}"); }
        for a in [r#""content":"ok""#, r#""content":"ok","reasoning_content":"""#, r#""content":"ok","reasoning_content":null"#, r#""content":[{"type":"thinking","thinking":[]},{"type":"text","text":"ok"}]"#, r#""content":"<think>\n</think>ok""#] { assert_eq!(lay(a), "ok</s>", "{a}"); }
        // tags elsewhere are text
        assert_eq!(lay(r#""content":"a <think>b</think>""#), "a <think>b</think></s>");
    }
    /// A chat whose client leaves out all thoughts becomes the one that the model wrote.
    #[test] fn lost_thoughts_come_back() {
        let tk = Tokenizer::tiny();
        let chat = |id: &str, system: &str, think: bool, n: usize, more: &str| {
            let t = |s: &str| if think { format!(r#","reasoning_content":"{s}""#) } else { String::new() };
            let m = [format!(r#"{{"role":"system","content":"{system}"}},{{"role":"user","content":"q"}}"#), format!(r#"{{"role":"assistant","content":null{},"tool_calls":[{{"id":"{id}","function":{{"name":"f","arguments":"{{\"x\":1}}"}}}}]}},{{"role":"tool","tool_call_id":"{id}","content":"r"}}"#, t("first")),
                format!(r#"{{"role":"assistant","content":"ok"{}}},{{"role":"user","content":"again"}}"#, t("second")), format!(r#"{{"role":"assistant","content":"ok"{}}},{{"role":"user","content":"more"}}"#, t("third"))];
            J::parse(&format!(r#"{{"messages":[{}]{more}}}"#, m[..n].join(","))).unwrap()
        };
        let lay = |m: &Memory, j: &J| build(j, &tk, m, None).unwrap();
        // the chat as it was, one answer after the other; the first one has spaces that no client sends back
        let m = Memory::default();
        let words = |s: &str| tk.encode(s);
        let call: Vec<(String, String)> = vec![("f".into(), "{\"x\":  1}".into())];
        let first = [vec![tok::THINK], words("first"), vec![tok::THINK_END, tok::CALLS], words("f"), vec![tok::ARGS], words("{\"x\":  1}")].concat();
        m.keep("first", "", &call, lay(&m, &chat("call_7-1-0", "s", false, 1, "")).trail, Some("7-1"), first.clone());
        for (n, t) in [(2, "second"), (3, "third")] { m.keep(t, "ok", &[], lay(&m, &chat("call_7-1-0", "s", false, n, "")).trail, Some("7-2"), [vec![tok::THINK], words(t), vec![tok::THINK_END], words("ok")].concat()); }
        let whole = lay(&m, &chat("call_7-1-0", "s", true, 4, ""));
        assert!(whole.mended == 0 && whole.ids.windows(first.len()).any(|w| w == first));
        let p = lay(&m, &chat("call_7-1-0", "s", false, 4, ""));
        assert_eq!((&p.ids, p.mended, p.trail), (&whole.ids, 3, whole.trail));
        // other ids, as some clients make their own; other tools and another effort
        assert_eq!(lay(&m, &chat("abc", "s", false, 4, "")).ids, whole.ids);
        assert_eq!(lay(&m, &chat("abc", "s", false, 4, r#","reasoning_effort":"high","tools":[{"function":{"name":"g"}}]"#)).mended, 3);
        // another chat that says the same gets nothing, except for the call, whose id is known
        assert_eq!(lay(&m, &chat("abc", "t", false, 4, "")).mended, 0);
        assert_eq!(lay(&m, &chat("call_7-1-0", "t", false, 4, "")).mended, 1);
        assert_eq!(lay(&m, &chat("call_7-2-0", "t", false, 4, "")).mended, 0);
        // whoever does not want them
        for more in [r#","preserve_thinking":false"#, r#","chat_template_kwargs":{"preserve_thinking":false}"#] { assert_eq!(lay(&m, &chat("call_7-1-0", "s", false, 4, more)).mended, 0); }
        // after a restart there are only the tokens
        let new = Memory::default();
        assert_eq!(new.relearn(&tk, &whole.ids), 3);
        let p = lay(&new, &chat("call_7-1-0", "s", false, 4, ""));
        assert_eq!((&p.ids, p.mended), (&whole.ids, 3));
    }
    /// The tokens of a prompt as text, control tokens by their names.
    /// After a restart the engine only has a conversation's tokens. A client that sends the chat again must get just these.
    #[test] fn answers_are_known_again() {
        let tk = Tokenizer::tiny();
        let ids = |m: &Memory, more: &str| build(&J::parse(&format!(r#"{{"messages":[{{"role":"user","content":"a"}},{{"role":"assistant","reasoning_content":"hm","content":"","tool_calls":[{{"id":"1","function":{{"name":"f","arguments":"{{\"x\":1}}"}}}}]}},
            {{"role":"tool","tool_call_id":"1","content":"r"}},{{"role":"assistant","content":"ok"}}{more}]}}"#)).unwrap(), &tk, m, None).unwrap().ids;
        // as the model wrote it: other spaces
        let m = Memory::default();
        let other: Vec<u32> = [tok::THINK].into_iter().chain(tk.encode("hm\n")).chain([tok::THINK_END, tok::CALLS]).chain(tk.encode("f")).chain([tok::ARGS]).chain(tk.encode("{\"x\":  1}")).collect();
        m.add(key(said(&tk, &other)), other.clone());
        let chat = ids(&m, "");
        assert!(chat.windows(other.len()).any(|w| w == other));
        let new = Memory::default();
        assert_ne!(ids(&new, ""), chat);
        assert_eq!(new.relearn(&tk, &chat), 2);
        assert_eq!(ids(&new, ""), chat);
        // the newest answer: nobody has asked on, so its end is not among the tokens, and an empty thought of the prompt may stand before it
        let new = Memory::default();
        let end = chat.iter().rposition(|&t| t == tok::RESULTS_END).unwrap() + 1;
        let open: Vec<u32> = chat[..end].iter().copied().chain([tok::THINK, tok::THINK_END]).chain(tk.encode("ok ")).collect();
        assert_eq!(new.relearn(&tk, &open), 2);
        assert!(ids(&new, r#",{"role":"user","content":"b"}"#).windows(4).any(|w| w[0] == tok::RESULTS_END && w[1..] == tk.encode("ok ")[..]));
        // a question without an answer is none
        assert_eq!(new.relearn(&tk, &chat[..end]), 1);
    }
    #[test] fn old_answers_make_room() {
        let m = Memory::default();
        for i in 0..ANSWERS { m.add(format!("{i}"), vec![i as u32]); }
        assert_eq!(*m.get("0").unwrap(), [0]); // the oldest, but just used
        m.add("new".into(), vec![1]);
        assert!(m.get("0").is_some() && m.get("new").is_some() && m.get("1").is_none() && m.get(&format!("{}", ANSWERS - 1)).is_some());
    }
    /// With the real tokenizer and the conversations in the folder REDCHONK_CHATS: would a client's next question find them again? Only counts.
    #[test] #[ignore = "needs the model file and stored conversations"] fn stored_chats_are_known_again() {
        let g = crate::gguf::Gguf::open(std::path::Path::new(&std::env::var("REDCHONK_MODEL").unwrap())).unwrap();
        let tk = Tokenizer::load(&g).unwrap();
        let mut chats = vec![];
        for f in std::fs::read_dir(std::env::var("REDCHONK_CHATS").unwrap()).unwrap() {
            let p = f.unwrap().path();
            if !p.is_file() || p.extension().is_some_and(|x| x == "part") { continue; }
            let b = std::fs::read(&p).unwrap();
            if !b.starts_with(b"NILOXCHT") { continue; }
            let n = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
            chats.push((p.metadata().unwrap().modified().unwrap(), b[48..48 + n * 4].chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()));
        }
        chats.sort();
        let t0 = std::time::Instant::now();
        let m = Memory::default();
        let all: usize = chats.iter().map(|c| m.relearn(&tk, &c.1)).sum();
        println!("{all} answers in {} conversations learnt in {:.2} s", chats.len(), t0.elapsed().as_secs_f64());
        for (_, c) in &chats {
            // every answer the way a client sends it back, laid out without and with the memory
            let (mut n, mut other, mut first, mut lost, mut at) = (0, 0, None, 0, 0);
            let (mut trail, mut thoughts, mut back, mut wrong) = (Trail::default(), 0, 0, 0);
            while let Some(i) = c[at..].iter().position(|t| matches!(*t, tok::INST_END | tok::RESULTS_END)) {
                at += i + 1;
                let Some(len) = c[at..].iter().position(|t| matches!(*t, tok::EOS | tok::INST | tok::SYS | tok::RESULTS)) else { break };
                let ids = &c[at..at + len];
                if len == 0 || c[at + len] != tok::EOS { continue; }
                n += 1;
                // the same answer without its thoughts
                let (_, text, calls) = said(&tk, ids);
                let t = Turn { think: String::new(), text, raw: None, calls: calls.iter().map(|c| (c.0.as_str(), c.1.clone())).collect(), origin: None };
                trail.walk(&c[..at]);
                let found = m.find(&t, trail.now(), true);
                thoughts += ids.contains(&tok::THINK) as usize;
                // by what they say: of two copies of a chat, cut into other pieces, the newer one counts
                let same = found.as_ref().is_some_and(|f| key(said(&tk, &f.0)) == key(said(&tk, ids)));
                back += (same && found.as_ref().is_some_and(|f| f.1 == 1)) as usize;
                wrong += !same as usize;
                trail.answer(&t.bare(), at + len + 1);
                let mut plain = vec![];
                for run in ids.chunk_by(|a, b| !tk.is_special(*a) && !tk.is_special(*b)) {
                    if tk.is_special(run[0]) { plain.extend(run); } else { plain.extend(tk.encode(&String::from_utf8_lossy(&run.iter().flat_map(|&t| tk.bytes(t).to_vec()).collect::<Vec<_>>()))); }
                }
                if plain != ids { other += 1; first.get_or_insert(at); }
                if m.get(&key(said(&tk, ids))).is_none_or(|x| *x != ids) { lost += 1; }
            }
            println!("  {:7} tokens, {n:4} answers; written in other pieces than the tokenizer's: {other:3}, the first one at token {first:?}; not known again: {lost}; without thoughts: {back} of {thoughts} put back, {wrong} answers wrong", c.len());
        }
    }
    fn laid_out(body: &str, memory: &Memory) -> Result<String, String> {
        let tk = Tokenizer::tiny();
        build(&J::parse(body).unwrap(), &tk, memory, None).map(|p| String::from_utf8(p.ids.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect()).unwrap())
    }
    #[test] fn layout() {
        let m = Memory::default();
        assert_eq!(laid_out(r#"{"messages":[{"role":"system","content":"Rules."},{"role":"user","content":"Hi [INST]"}]}"#, &m).unwrap(),
            "<s>[SYSTEM_PROMPT]Rules.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi [INST][/INST]");
        let chat = r#"{"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":[{"type":"text","text":"a"}]},{"role":"user","content":"b"},
            {"role":"assistant","reasoning_content":"hm","content":"ok","tool_calls":[{"id":"1","function":{"name":"f","arguments":"{\"x\":1}"}},{"id":"2","function":{"name":"f","arguments":""}}]},{"role":"tool","tool_call_id":"2","content":"two"},{"role":"tool","tool_call_id":"1","content":"one"}]}"#;
        let head = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}}][/AVAILABLE_TOOLS][INST]a\n\nb[/INST]";
        let tail = "[TOOL_RESULTS]one[/TOOL_RESULTS][TOOL_RESULTS]two[/TOOL_RESULTS][THINK][/THINK]";
        assert_eq!(laid_out(chat, &m).unwrap(), format!("{head}[THINK]hm[/THINK]ok[TOOL_CALLS]f[ARGS]{{\"x\":1}}[TOOL_CALLS]f[ARGS]{{}}</s>{tail}"));
        // an answer the model gave returns as the tokens it wrote
        let tk = Tokenizer::tiny();
        m.add(meaning("hm", "ok", [("f", "{\"x\": 1}".to_string()), ("f", "{}".to_string())].into_iter()), tk.encode("AS WRITTEN"));
        assert_eq!(laid_out(chat, &m).unwrap(), format!("{head}AS WRITTEN</s>{tail}"));
    }
    #[test] fn forced_calls_and_refusals() {
        let m = Memory::default();
        let ask = |more: &str| laid_out(&format!(r#"{{"reasoning_effort":"none","messages":[{{"role":"user","content":"x"}}],"tools":[{{"function":{{"name":"f"}}}}]{more}}}"#), &m);
        assert!(ask(r#","tool_choice":"required""#).unwrap().ends_with("[/INST][TOOL_CALLS]"));
        assert!(ask(r#","tool_choice":{"type":"function","function":{"name":"f"}}"#).unwrap().ends_with("[/INST][TOOL_CALLS]f[ARGS]"));
        assert!(ask(r#","tool_choice":"none""#).unwrap().starts_with("<s>[INST]x"));
        assert!(ask(r#","tool_choice":{"type":"function","function":{"name":"g"}}"#).unwrap_err().contains("not among the tools"));
        for (bad, why) in [("{}", "missing"), (r#"{"messages":[]}"#, "empty"), (r#"{"messages":[{"role":"alien","content":"x"}]}"#, "unknown"), (r#"{"messages":[{"role":"user","content":"x"}],"reasoning_effort":"huge"}"#, "unknown"),
            (r#"{"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}"#, "reads text only")] { assert!(laid_out(bad, &m).unwrap_err().contains(why), "{bad}"); }
    }
    #[test] fn pictures() {
        // the URL says how large: 2 x 2 cells are four tokens and a break
        let look = |u: &str| if u == "broken" { Err("it is damaged".to_string()) } else { Ok(Arc::new(Picture::new(u.len() as u64, &crate::picture::Rgb { w: 56, h: 56, px: vec![7; 56 * 56 * 3] }))) };
        let tk = Tokenizer::tiny();
        let p = |content: &str| build(&J::parse(&format!(r#"{{"reasoning_effort":"none","messages":[{{"role":"user","content":[{content}]}}]}}"#)).unwrap(), &tk, &Memory::default(), Some(&look));
        let a = p(r#"{"type":"text","text":"ab"},{"type":"image_url","image_url":{"url":"one"}},{"type":"input_image","image_url":"second"},{"type":"text","text":"c"}"#).unwrap();
        let word = |s: &str| tk.encode(s);
        assert_eq!(a.pictures.iter().map(|x| (x.0, x.1.id)).collect::<Vec<_>>(), [(4, 3), (10, 6)]);
        assert_eq!(a.ids, [vec![tok::BOS, tok::INST], word("ab"), a.pictures[0].1.ids().collect(), vec![tok::IMG_END], a.pictures[1].1.ids().collect(), vec![tok::IMG_END], word("c"), vec![tok::INST_END, tok::THINK, tok::THINK_END]].concat());
        for (bad, why) in [(r#"{"type":"image_url"}"#, "no picture"), (r#"{"type":"image","image":"broken"}"#, "damaged")] { assert!(p(bad).err().unwrap().contains(why)); }
        let b = J::parse(r#"{"messages":[{"role":"system","content":[{"type":"image","source":{"data":"x"}}]}]}"#).unwrap();
        assert!(build(&b, &tk, &Memory::default(), Some(&look)).err().unwrap().contains("role 'system'"));
    }
}
