// Text the model may copy, written the way it would write it: agents show files with numbered lines, and the model
// writes them back without the numbers, in tool calls as a JSON string. Only guesses come from here, never the answer.
use crate::tok::Tokenizer;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Shorter runs of numbered lines are not worth it.
const LINES: usize = 3;

/// "  12: text", "12|text", "00012| text", "12<tab>text": the number, and what follows it.
fn numbered(line: &str) -> Option<(u64, &str)> {
    let l = line.trim_start_matches(' ');
    let n = l.bytes().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 || n > 7 { return None; }
    let rest = &l[n..];
    let rest = rest.strip_prefix(": ").or_else(|| rest.strip_prefix("| ")).or_else(|| rest.strip_prefix('\t')).or_else(|| rest.strip_prefix('\u{2192}'))
        .or_else(|| rest.strip_prefix('|')).or_else(|| (rest == ":").then_some(""))?;
    Some((l[..n].parse().ok()?, rest))
}

/// The runs of numbered lines in `text`, without their numbers.
pub fn files(text: &str) -> Vec<String> {
    let (mut all, mut now, mut lines, mut last) = (vec![], String::new(), 0, 0);
    let mut end = |now: &mut String, lines: &mut usize| { if *lines >= LINES { all.push(std::mem::take(now)); } now.clear(); *lines = 0; };
    for l in text.lines() {
        match numbered(l) {
            Some((n, rest)) if lines == 0 || n == last + 1 => { now.push_str(rest); now.push('\n'); lines += 1; last = n; }
            Some((n, rest)) => { end(&mut now, &mut lines); now.push_str(rest); now.push('\n'); lines = 1; last = n; }
            None => end(&mut now, &mut lines),
        }
    }
    end(&mut now, &mut lines);
    all
}

/// As it stands inside a JSON string.
fn json(s: &str) -> String { let q = crate::json::q(s); q[1..q.len() - 1].to_string() }

/// What the model may copy out of one part of a prompt, in tokens.
fn prepared(tk: &Tokenizer, part: &[u32]) -> Vec<Vec<u32>> {
    let bytes: Vec<u8> = part.iter().flat_map(|&t| tk.bytes(t).iter().copied()).collect();
    let text = String::from_utf8_lossy(&bytes);
    let files = files(&text);
    if files.is_empty() && text.contains('\n') { return vec![tk.encode(&json(&text))]; }
    files.iter().flat_map(|f| [tk.encode(f), tk.encode(&json(f))]).collect()
}

/// What none of so many prompts in a row contained is forgotten: several chats take turns, and each only adds to its last prompt.
const PROMPTS: u64 = 16;
#[derive(Default)]
struct Known { parts: HashMap<Vec<u32>, (u64, Arc<Vec<Vec<u32>>>)>, prompts: u64 }
/// The parts of the last prompts with their texts, shared by all connections.
#[derive(Default)]
pub struct Sources(Mutex<Known>);
impl Sources {
    /// What the model may copy out of the prompt `ids`, in tokens, in the order of the prompt.
    pub fn of(&self, tk: &Tokenizer, ids: &[u32]) -> Vec<Vec<u32>> {
        let now = { let mut k = self.0.lock().unwrap(); k.prompts += 1; k.prompts };
        let mut all = vec![];
        for part in ids.split(|&t| tk.is_special(t)).filter(|p| p.len() >= 16) {
            let known = self.0.lock().unwrap().parts.get_mut(part).map(|p| { p.0 = now; p.1.clone() });
            // made without the lock, so that a long prompt does not hold up the other connections
            let texts = known.unwrap_or_else(|| { let t = Arc::new(prepared(tk, part)); self.0.lock().unwrap().parts.insert(part.to_vec(), (now, t.clone())); t });
            all.extend(texts.iter().cloned());
        }
        self.0.lock().unwrap().parts.retain(|_, p| p.0 + PROMPTS > now);
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn numbers_of_lines_go() {
        let t = "<file>\n1: fn a() {\n2:     b: 5\n3:\n4: }\n</file>\n7: x\n8: y\n";
        assert_eq!(files(t), ["fn a() {\n    b: 5\n\n}\n"]);
        assert_eq!(files("   9\ta\n  10\tb\n  11\tc"), ["a\nb\nc\n"]);
        assert_eq!(files("00001| a\n00002| \n00003| c\n1: x\n2: y\n3: z"), ["a\n\nc\n", "x\ny\nz\n"]);
        assert!(files("3 apples\n4 pears\n5 plums\n1999: a year\n12 : no").is_empty());
        assert_eq!(json("a \"b\"\n\tc\\"), "a \\\"b\\\"\\n\\tc\\\\");
    }    #[test] fn chats_take_turns() {
        let (tk, s) = (Tokenizer::tiny(), Sources::default());
        let text = |ids: &[u32]| String::from_utf8(ids.iter().flat_map(|&t| tk.bytes(t).to_vec()).collect()).unwrap();
        let prompt = |t: &str| [vec![crate::tok::INST], tk.encode(t), vec![crate::tok::INST_END]].concat();
        let (a, b) = (prompt("Here it is:\n1: let a = 1;\n2: let b;\n3: done"), prompt("no numbers, but\ntwo lines"));
        assert_eq!(s.of(&tk, &a).iter().map(|x| text(x)).collect::<Vec<_>>(), ["let a = 1;\nlet b;\ndone\n", "let a = 1;\\nlet b;\\ndone\\n"]);
        assert_eq!(s.of(&tk, &b).iter().map(|x| text(x)).collect::<Vec<_>>(), ["no numbers, but\\ntwo lines"]);
        assert_eq!(s.of(&tk, &[&a[..], &b].concat()).len(), 3);
        assert_eq!(s.0.lock().unwrap().parts.len(), 2);
        assert!(s.of(&tk, &prompt("short")).is_empty() && s.of(&tk, &prompt("one line only, but a long one")).is_empty());
        // a part no prompt has contained for a while goes
        for _ in 0..PROMPTS { s.of(&tk, &b); }
        assert_eq!(s.0.lock().unwrap().parts.len(), 1);
    }
}
