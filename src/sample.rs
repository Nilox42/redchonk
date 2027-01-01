// A text for `bench`, `check` and `same`: always the same one, so that two builds can be compared, and never the same passage twice, so that
// nothing can be copied from further up. It is put together from parts, so its words repeat more than a real text's: --text FILE takes one.

const WHO: [&str; 16] = ["The harbour master", "A retired teacher", "Our neighbour's daughter", "The night train's conductor", "An engineer from Porto", "The committee", "A young botanist", "The lighthouse keeper",
    "My grandfather", "The museum's archivist", "Two students", "The village baker", "A visiting judge", "The expedition's cook", "An old cartographer", "The orchestra"];
const DID: [&str; 16] = ["measured the depth of", "wrote a long letter about", "refused to sell", "repaired", "had forgotten", "painted", "argued for hours over", "carefully numbered",
    "found an error in", "dreamt of", "photographed", "took apart", "paid far too much for", "lost the key to", "explained the history of", "finally understood"];
const WHAT: [&str; 16] = ["the old bridge", "a crate of oranges", "the tide tables", "a broken barometer", "the northern archive", "three glass bottles", "the town's only cinema", "a map of the reef",
    "the winter timetable", "a copper kettle", "the unfinished symphony", "an unpaid invoice", "the greenhouse", "a box of seeds", "the clock tower", "a manuscript in Latin"];
const WHY: [&str; 16] = ["because the rain would not stop", "although nobody had asked", "before the ferry left", "while the soup was getting cold", "to settle an old bet", "as the law required", "without telling the others", "in less than an hour",
    "for the third time that year", "and was proud of it", "until the lamp went out", "since the price had fallen", "with borrowed tools", "against the doctor's advice", "just as the bells began to ring", "so that the work could go on"];

/// At least `bytes` of prose, code, tables and lists in turns.
pub fn text(bytes: usize) -> String {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut roll = move |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as usize % n };
    let (mut t, mut part) = (String::with_capacity(bytes + 4096), 0);
    while t.len() < bytes {
        part += 1;
        t += &format!("## Part {part}\n\n");
        match part % 4 {
            0 => {
                let (name, a, b) = (["ledger", "queue", "tide", "index", "signal"][roll(5)], 2 + roll(97), 1 + roll(12));
                t += &format!("```python\ndef {name}_{part}(items, limit={a}):\n    \"\"\"Keeps at most `limit` items, the newest first.\"\"\"\n    kept = []\n    for i, item in enumerate(items):\n        if i % {b} == 0 and len(kept) < limit:\n            kept.append((item.weight * {}, item.name))\n    return sorted(kept, reverse=True)\n```\n\n", roll(900));
            }
            2 => {
                t += "| Item | Count | Price |\n| --- | ---: | ---: |\n";
                for _ in 0..4 + roll(6) { t += &format!("| {} | {} | {}.{:02} |\n", WHAT[roll(16)], roll(5000), roll(300), roll(100)); }
                t += "\n";
            }
            _ => for _ in 0..2 + roll(3) {
                for _ in 0..3 + roll(5) { t += &format!("{} {} {} {}. ", WHO[roll(16)], DID[roll(16)], WHAT[roll(16)], WHY[roll(16)]); if roll(4) == 0 { t += &format!("That was in {}, at {}:{:02}. ", 1800 + roll(220), roll(24), roll(60)); } }
                t += "\n\n";
            },
        }
    }
    t
}

#[test]
fn always_the_same_text() {
    let t = text(300_000);
    assert!(t.len() >= 300_000 && t.starts_with(&text(20_000)[..20_000]));
    let mark = t.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3));
    assert_eq!(mark, 15107045350307820395, "the text changed: numbers measured with it can no longer be compared with older ones");
}
