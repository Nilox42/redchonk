#!/usr/bin/env python3
"""How fast a running server writes and reads, with the same questions on every PC: speed.py [PORT] [--quick]. Answers of up to 700 tokens at the server's
default temperature with fixed seeds: short questions, questions behind 200,000 characters of Python's own source code, and two chats at once. Then a new text
is read, alone and while another chat writes. Nobody else may use the server meanwhile. --quick: a third of the questions."""
import asyncio, email, glob, json, os, platform, sys, threading, time, urllib.request

ARGS = [a for a in sys.argv[1:] if a != "--quick"]
QUICK, PORT = "--quick" in sys.argv, int(ARGS[0]) if ARGS else 8082
URL = f"http://127.0.0.1:{PORT}"
TEXT = "".join(f"\n\n=== {os.path.basename(p)} ===\n" + open(p, errors="replace").read() for m in (asyncio, email) for p in sorted(glob.glob(os.path.dirname(m.__file__) + "/*.py")))
FILES = TEXT[:200000]
SHORT = ["Write a rate limiter with a sliding window in Python, with tests.", "Explain step by step why the harmonic series diverges, and how slowly.", "Write a short story about a lighthouse keeper who repairs old radios.",
    "Compare SQLite and PostgreSQL for a small web shop. Give a recommendation.", "Write a Rust function that merges overlapping intervals, and explain its cost.",
    "A train leaves at 9:40 and arrives at 13:05 with two stops of 7 minutes. How long does it move? Then invent three similar exercises with solutions.",
    "Write a bash script that rotates logs, keeps seven days and reports errors by mail.", "Explain to a gardener how compost works and what goes wrong most often.",
    "Find the bug: def avg(x): s=0\n for i in range(1,len(x)): s+=x[i]\n return s/len(x)\nExplain it and write tests.", "Plan a refactoring of a 3,000-line Python file into modules, in detail.",
    "Write SQL for the ten best customers of each month, with explanation.", "What are the arguments for and against a four-day week? Write a balanced article."]
LONG = ["Summarize what base_events.py does, method by method.", "Which of these files deal with timeouts, and how? Quote the places.", "Write unit tests for the queue classes in these files.",
    "Rewrite the Lock class with type hints and docstrings, complete.", "Look for races or mistakes in locks.py and explain what you checked.", "Explain how a Task is cancelled, from the call to the exception, with the functions involved."]
if QUICK: SHORT, LONG = SHORT[:4], LONG[:2]

def call(text, seed, most=700, stream=False):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": most, "seed": seed, "stream": stream}
    return urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)
def ask(text, seed, most=700): return json.load(call(text, seed, most))["timings"]

def group(name, texts, seed, chats=1):
    """`chats` questions at a time; the next ones wait until all of them are answered."""
    got, t0 = [], time.time()
    for i in range(0, len(texts) - chats + 1, chats):
        ts = [threading.Thread(target=lambda k=k: got.append(ask(texts[k], seed + k))) for k in range(i, i + chats)]
        for t in ts: t.start()
        for t in ts: t.join()
    clock = time.time() - t0
    n, s, tried, right = (sum(t[k] for t in got) for k in ("predicted_n", "predicted_ms", "draft_n", "draft_n_accepted"))
    assert len(got) == len(texts) // chats * chats, "an answer is missing"
    print(f"{name:36} {n / s * 1e3:6.1f} tok/s each, {n / clock:6.1f} tok/s in all by the clock, {len(got)} answers, {n} tokens, {100 * right / max(1, tried):.0f}% of {tried} guesses right", flush=True)

def fresh(n): return f"Notes of {time.time()}.\n" + TEXT[200000:200000 + n] + "\n\nSay only: ok" # no text twice, or it would be known already

h = json.load(urllib.request.urlopen(URL + "/health", timeout=10))
print(f"{h['slots']} chats of up to {h['max_ctx']} tokens; questions from Python {platform.python_version()}", flush=True)
ask("Say hello.", 0, 20)
t = ask(FILES + "\n\nSay only: ok", 1, 20)
print(f"{'the files read for the first time':36} {t['prompt_per_second']:6.0f} tok/s, {t['prompt_n']} tokens", flush=True)
group("one chat, short questions", SHORT, 100)
group("one chat, behind the files", [FILES + "\n\n" + q for q in LONG], 200)
if h["slots"] > 1:
    group("two chats, short questions", SHORT, 300, 2)
    group("two chats, behind the files", [FILES + "\n\n" + q for q in LONG], 400, 2)
for size in (30000, 120000):
    t = ask(fresh(size), 1, 5)
    print(f"{'reading alone':36} {t['prompt_per_second']:6.0f} tok/s, {t['prompt_n']} tokens", flush=True)
if h["slots"] > 1:
    came, done = [], threading.Event()
    def write():
        for l in call("Write a very long story about a voyage around the world. Do not stop early.", 7, 4000, True):
            if l.startswith(b"data: {"): came.append(time.time())
            if done.is_set(): break # hanging up ends the answer
    w = threading.Thread(target=write, daemon=True); w.start()
    while len(came) < 100 and w.is_alive(): time.sleep(0.02)
    a = time.time(); t = ask(fresh(120000), 1, 5); z = time.time(); done.set(); w.join(30)
    at = [x for x in came if a <= x <= z]
    print(f"{'reading while another chat writes':36} {t['prompt_per_second']:6.0f} tok/s, {t['prompt_n']} tokens; meanwhile the other chat got {len(at)} pieces, " + (f"its longest pause was {1e3 * max(y - x for x, y in zip(at, at[1:])):.0f} ms" if len(at) > 1 else "TOO FEW to say anything"), flush=True)
