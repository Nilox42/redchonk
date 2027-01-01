"""Tests whether conversations outlive the server: ssd_test.py PROGRAM FOLDER [OPTIONS OF serve]. It starts and stops the server itself, three times,
on port 8092, and FOLDER must be new: it is what --disk gets. Needs the cards for about 7 minutes, and up to 15 more until the drive
has cooled down. Prints one line per check."""
import glob, json, os, re, shutil, signal, struct, subprocess, sys, threading, time, urllib.request

PROGRAM, FOLDER, OPTIONS = sys.argv[1], sys.argv[2], sys.argv[3:]
PORT, BLOCK, bad = 8092, 4096, 0
assert not os.path.exists(FOLDER), FOLDER + " is there already"
def check(name, ok, info=""):
    global bad
    bad += not ok
    print(("ok      " if ok else "FAILED  ") + name + (f"  | {info}" if info else ""), flush=True)

class Server:
    def __init__(self, folder, log):
        self.log = log
        self.p = subprocess.Popen([PROGRAM, "serve", "--port", str(PORT), "--disk", folder, *OPTIONS], stdout=open(log, "w"), stderr=subprocess.STDOUT)
        for _ in range(240):
            time.sleep(0.5)
            if self.p.poll() is not None: sys.exit("the server does not start: " + self.text()[-600:])
            try:
                if get("/health")["status"] == "ok": return
            except Exception: pass
        self.p.terminate(); sys.exit("the server is not ready after two minutes")
    def text(self): return open(self.log, errors="replace").read()
    def stop(self):
        t = time.time(); self.p.send_signal(signal.SIGTERM); self.p.wait(120)
        # the driver needs a few seconds until the memory of the cards is free
        t = time.time() - t
        for _ in range(60):
            if all(int(open(f).read()) < 3e8 for f in glob.glob("/sys/bus/pci/devices/0000:0[b8]:00.0/mem_info_vram_used")): break
            time.sleep(1)
        return t
def get(p): return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=10))
def ask(msgs, n=60, came=None, **more):
    """(answer, tokens that were known, seconds until the prompt was read). `came` collects when the parts arrive."""
    b = {"messages": msgs, "max_tokens": n, "temperature": 0, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}, **more}
    text, t = "", {}
    for l in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300):
        if not l.startswith(b"data: {"): continue
        c = json.loads(l[6:]); t = c.get("timings") or t
        for x in c["choices"]:
            d = x["delta"].get("content") or ""
            if d and came is not None: came.append(time.time())
            text += d
    return text, t.get("cache_n", -1), t.get("prompt_ms", -1) / 1e3, t.get("prompt_n", -1)
SOURCES = [open(p, errors="replace").read() for p in sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True)) if 4000 < os.path.getsize(p) < 200000]
def files(first, chars, word):
    """Program text with a sentence in its middle."""
    s, i = "", first
    while len(s) < chars: s += f"\n\n=== file {i} ===\n" + SOURCES[i % len(SOURCES)]; i += 1
    s = s[:chars]; m = s.rfind("\n", 0, chars // 2)
    return s[:m] + f"\n# The password of this folder is {word}.\n" + s[m:]
class Chat:
    def __init__(self, first, chars, word): self.word = word; self.msgs = [{"role": "user", "content": files(first, chars, word) + "\n\nWhat is the password of this folder? Only the password."}]
    def go_on(self, question=None, **more):
        if question: self.msgs.append({"role": "user", "content": question})
        r = ask(self.msgs, **more)
        self.msgs.append({"role": "assistant", "content": r[0]})
        return r
def stored(): s = get("/stats"); return s["stored"], s["stored_bytes"]
def parts(folder, near):
    """The context blocks of the saved conversation whose length is nearest to `near` tokens (src/disk.rs has the format)."""
    best = min((open(f, "rb").read() for f in glob.glob(folder + "/*.chat")), key=lambda b: abs(struct.unpack_from("<Q", b, 16)[0] - near))
    n, blocks = struct.unpack_from("<2Q", best, 16)
    return [f"{folder}/{p:016x}.part" for p in struct.unpack_from(f"<{blocks}Q", best, 48 + (n + 1) // 2 * 8)]
AGAIN = "And once more: what was the password? Only the password."

base = FOLDER.rstrip("/")
one = Server(FOLDER, base + "-1.log")
check("begins with nothing", stored() == (0, 0))
a, b, c = Chat(0, 560000, "marmalade-4711"), Chat(300, 230000, "lighthouse-0815"), Chat(500, 120000, "cinnamon-2342")
r = a.go_on(); length, reading = r[1] + r[3], r[2]
check(f"a long chat is read ({length} tokens)", a.word in r[0], f"{reading:.1f} s, {r[0]!r}")
r = b.go_on(); check("a second one", b.word in r[0], f"{r[3]} tokens in {r[2]:.1f} s")
r = c.go_on(); third = r[1] + r[3]; check("a third one, for which one has to leave the card", c.word in r[0], f"{third} tokens")
t = time.time()
while stored()[0] < 3 and time.time() - t < 1100: time.sleep(1) # it is written slowly, and not before the drive has cooled down from loading the model
n, size = stored()
check("all three are on the SSD while nobody asks anything", n == 3, f"{size / 1e9:.2f} GB after {time.time() - t:.0f} s")
# what would be there if the PC froze now
shutil.copytree(FOLDER, base + "-frozen", copy_function=os.link)
r = a.go_on(AGAIN); check("the long chat goes on", a.word in r[0] and r[1] > length * 0.9, f"{r[1]} known, {r[2]:.2f} s; {re.findall('conversation restored[^)]*', one.text())}")
def cut():
    try: ask([{"role": "user", "content": files(700, 60000, "x") + "\n\nExplain all of this in detail."}], n=4000)
    except Exception: pass
t = threading.Thread(target=cut); t.start(); time.sleep(6)
took = one.stop(); t.join()
check("ends in the middle of an answer, with everything saved", took < 60 and "conversations are on the SSD" in one.text() and "not enough" not in one.text(), f"{took:.1f} s; " + one.text().strip().splitlines()[-1])

two = Server(FOLDER, base + "-2.log")
check("after the start they are known", stored()[0] >= 4, str(stored()))
came, done = [], []
w = threading.Thread(target=lambda: done.append(ask([{"role": "user", "content": "Write a very long story about a lighthouse keeper, at least 3,000 words."}], n=2500, came=came))); w.start()
while len(came) < 100: time.sleep(0.05)
t0 = time.time(); r = a.go_on(AGAIN); t1 = time.time()
check("the long chat is back from the SSD while another one writes", a.word in r[0] and r[1] > length * 0.9 and "restored from the SSD" in two.text(), f"{r[1]} known, {r[2]:.2f} s instead of {reading:.1f} s of reading")
w.join()
gaps = [y - x for x, y in zip(came, came[1:]) if x < t1 and y > t0]; usual = sorted(y - x for x, y in zip(came, came[1:]) if x > t1 or y < t0) or [0]
check("which did not have to pause", max(gaps) < 0.25, f"longest wait {max(gaps) * 1e3:.0f} ms, otherwise {usual[-1] * 1e3:.0f} ms; {len([x for x in came if t0 < x < t0 + r[2]])} parts in these {r[2]:.2f} s")
r = b.go_on(AGAIN); check("the second one alone", b.word in r[0] and r[1] > BLOCK, f"{r[1]} known, {r[2]:.2f} s")
p = parts(FOLDER, third)[3]
with open(p, "r+b") as f: f.seek(5_000_000); x = f.read(1); f.seek(5_000_000); f.write(bytes([x[0] ^ 16]))
r = c.go_on(AGAIN)
check("a damaged file costs time, not the answer", c.word in r[0] and r[1] <= 3 * BLOCK and "cannot be used" in two.text(), f"{r[1]} known, {r[3]} read again")
r = c.go_on(AGAIN); check("and it goes on", c.word in r[0] and r[1] > third * 0.9, f"{r[1]} known")
stop = threading.Event()
def leave():
    k = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps({"messages": a.msgs + [{"role": "user", "content": "Go on."}], "max_tokens": 50, "stream": True}).encode(), {"Content-Type": "application/json"})
    try: urllib.request.urlopen(k, timeout=0.3).read()
    except Exception: pass
leave(); time.sleep(1.5)
r = a.go_on(AGAIN); check("somebody hangs up while a chat comes back", a.word in r[0] and r[1] > length * 0.9, f"{r[1]} known, {r[2]:.2f} s")
took = two.stop(); check("ends quickly if little is new", took < 30, f"{took:.1f} s; " + two.text().strip().splitlines()[-1])

three = Server(base + "-frozen", base + "-3.log")
del a.msgs[2:]
r = a.go_on(AGAIN); check("what was saved before a freeze is enough", a.word in r[0] and r[1] > length * 0.9, f"{r[1]} known, {r[2]:.2f} s")
three.stop()
for s in (one, two, three):
    for l in s.text().splitlines():
        if re.search("in vain|once more|MEMORY|WRONG|panicked", l): print("  log: " + l[:240])
check("no waits in vain", not any(re.search("in vain|once more|panicked", s.text()) for s in (one, two, three)))
print("ALL CHECKS PASSED" if not bad else f"{bad} CHECKS FAILED")
sys.exit(bad > 0)
