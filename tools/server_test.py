"""Tests a running RedChonk server from outside, the way opencode uses it: server_test.py [PORT]. Prints one line per check."""
import base64, http.client, io, json, random, socket, sys, threading, time, urllib.error, urllib.parse, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8082
B = f"http://127.0.0.1:{PORT}"
bad = 0
def check(name, ok, info=""):
    global bad
    bad += not ok
    print(("ok      " if ok else "FAILED  ") + name + (f"  | {info}" if info else ""), flush=True)
def get(p): return json.load(urllib.request.urlopen(B + p, timeout=10))
def post(body, headers={}, timeout=300):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try: return 200, json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def stream(body, came=None):
    """The whole answer; `came` collects when its parts arrived."""
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(), {"Content-Type": "application/json"})
    out = {"text": "", "think": "", "calls": [], "parts": [], "finish": None, "usage": None, "timings": None, "done": False}
    for l in urllib.request.urlopen(r, timeout=300):
        l = l.decode("utf8").strip()
        if not l: continue
        assert l.startswith("data: "), l
        if l == "data: [DONE]": out["done"] = True; continue
        c = json.loads(l[6:])
        if came is not None and c["choices"] and any(c["choices"][0]["delta"].get(k) for k in ("content", "reasoning_content")): came.append(time.time())
        out["usage"] = c.get("usage") or out["usage"]; out["timings"] = c.get("timings") or out["timings"]
        for x in c["choices"]:
            d = x["delta"]
            out["text"] += d.get("content") or ""; out["think"] += d.get("reasoning_content") or ""
            # a call begins with its name and goes on with parts of its arguments
            for p in d.get("tool_calls") or []:
                if "id" in p: out["calls"].append(p)
                else: out["calls"][p["index"]]["function"]["arguments"] += p["function"]["arguments"]; out["parts"].append(time.time())
            out["finish"] = x["finish_reason"] or out["finish"]
    return out
u = lambda t: {"role": "user", "content": t}
T = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
     {"type": "function", "function": {"name": "write_file", "description": "Writes a text file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]

# what the plugin and the launchers look at
h = get("/health")
check("health", h["status"] == "ok" and h["engine"] == "redchonk" and h["arch"] == "nemochonk" and h["shim"] == "nemochonk-tools", f"{h['slots']} x {h['max_ctx']} tokens; of {h['total_experts']} experts {h['main_experts']} on the main card, {h['helper_experts']} on the helper")
check("models", get("/v1/models")["data"][0]["id"] == h["model"], h["model"])
sl = get("/slots")
check("slots", len(sl) == h["slots"] == get("/props")["total_slots"] and all(x["n_ctx"] == h["max_ctx"] and not x["is_processing"] for x in sl))

# who may ask: programs on this PC, also through a proxy that passes on an address; of web pages only the dashboard, opened at an address
def ask(path, headers):
    k = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10); k.putrequest("GET", path, skip_host=True)
    for x in headers.items(): k.putheader(*x)
    k.endheaders(); r = k.getresponse(); r.read(); return r.status
codes = [ask("/health", x) for x in ({"Host": f"localhost:{PORT}"}, {"Host": "192.168.1.5:8080"}, {"Host": "evil.example:8083"}, {"Host": f"127.0.0.1:{PORT}", "Origin": "https://evil.example"}, {"Host": "192.168.1.5:8080", "Origin": "http://192.168.1.5:8080"}, {"Host": "192.168.1.5:8080", "Origin": "http://192.168.1.6:8080"})]
check("web pages refused, proxies served", codes == [200, 200, 403, 403, 200, 403], codes)

# answers
c, r = post({"messages": [u("What is 17 * 23? Answer with the number only.")], "temperature": 0, "reasoning_effort": "none"})
check("short answer without reasoning", c == 200 and "391" in r["choices"][0]["message"]["content"] and "reasoning_content" not in r["choices"][0]["message"], r["choices"][0]["message"]["content"][:60])
s = stream({"messages": [{"role": "system", "content": "Answer briefly."}, u("Why is the sky blue? Use one emoji and the word café.")], "reasoning_effort": "low", "seed": 3})
check("streamed answer with reasoning", s["done"] and s["finish"] == "stop" and s["think"] and s["text"] and s["usage"]["completion_tokens"] > 10 and "\ufffd" not in s["text"], s["text"][:110].replace("\n", " "))
st = get("/stats")
d = s["timings"]
check("drafted tokens reported", 0 < d["draft_n_accepted"] <= d["draft_n"] and d["draft_n_accepted"] < d["predicted_n"], f"{d['draft_n_accepted']} of {d['draft_n']} right, {d['predicted_n']} written")
check("stats", st["active"] == 0 and st["decoding"] == 0 and st["tokens_total"] > 10 and st["last"]["predicted_n"] > 0)
try: d, page = get("/dashboard"), urllib.request.urlopen(B + "/", timeout=10).read().decode()
except urllib.error.HTTPError: print("    (no dashboard: switched off)")
else: check("dashboard", page.startswith("<!doctype html>") and d["state"] == "ok" and d["totals"]["requests"] > 0 and d["requests"][0]["wrote"] > 0 and len(d["slots"]) == h["slots"] and d["past"] and d["cards"] and all(c["hot"] and 20 < c["total"] < 30 for c in d["cards"]), f"{len(d['cards'])} cards, {d['totals']['requests']} requests")

# tools: a whole round trip
m = [u("What is the weather in Oslo and in Lima? Use the tool for both.")]
s = stream({"messages": m, "tools": T, "temperature": 0})
args = [json.loads(x["function"]["arguments"]) for x in s["calls"]]
check("tool calls", s["finish"] == "tool_calls" and [a.get("city") for a in args] == ["Oslo", "Lima"] and [x["index"] for x in s["calls"]] == [0, 1] and len({x["id"] for x in s["calls"]}) == 2, str(args))
m += [{"role": "assistant", "content": s["text"], "reasoning_content": s["think"], "tool_calls": s["calls"]}] + [{"role": "tool", "tool_call_id": x["id"], "content": t} for x, t in zip(s["calls"], ["-3 C, snow", "24 C, sunny"])]
s = stream({"messages": m, "tools": T, "temperature": 0})
check("answer from the tool results", s["finish"] == "stop" and "3" in s["text"] and "24" in s["text"], s["text"][:110].replace("\n", " "))
unread = lambda s: s["usage"]["prompt_tokens"] - s["usage"]["prompt_tokens_details"]["cached_tokens"]
check("earlier part of the chat reused", unread(s) < 40, f"read {unread(s)} of {s['usage']['prompt_tokens']} tokens")
# many programs leave the thoughts out of the chat; the model needs them
lost = [{k: v for k, v in x.items() if k != "reasoning_content"} for x in m]
if m[1]["reasoning_content"]:
    z, off = stream({"messages": lost, "tools": T, "temperature": 0}), stream({"messages": lost, "tools": T, "temperature": 0, "preserve_thinking": False})
    n, k = s["usage"]["prompt_tokens"], off["usage"]["prompt_tokens"]
    check("thoughts left out of a chat are put back", z["usage"]["prompt_tokens"] == n and unread(z) < 40 and k < n, f"{z['usage']['prompt_tokens']} tokens as with them, {k} if they are not wanted")
    parts = [{"type": "thinking", "thinking": [{"type": "text", "text": m[1]["reasoning_content"]}]}] + ([{"type": "text", "text": m[1]["content"]}] if m[1]["content"] else [])
    z = stream({"messages": [m[0], {**lost[1], "content": parts}] + m[2:], "tools": T, "temperature": 0, "preserve_thinking": False})
    check("thoughts in Mistral's own form are read", z["usage"]["prompt_tokens"] == n, f"{z['usage']['prompt_tokens']} tokens")
else: print("    (the model called the tool without a thought: putting thoughts back not tested)")
# whoever waits for a long file sees it grow; opencode sends tool arguments back without the spaces the model wrote
w = stream({"messages": [u("Write a file poem.txt with a poem of 20 lines about rain.")], "tools": T, "temperature": 0})
check("a call arrives while it is written", len(w["calls"]) == 1 and len(w["parts"]) > 100 and w["parts"][-1] - w["parts"][0] > 0.3, f"{len(w['parts'])} parts in {w['parts'][-1] - w['parts'][0]:.2f} s")
back = [{**c, "function": {**c["function"], "arguments": json.dumps(json.loads(c["function"]["arguments"]), separators=(",", ":"), ensure_ascii=False)}} for c in w["calls"]]
changed = [c["function"]["arguments"] for c in back] != [c["function"]["arguments"] for c in w["calls"]]
s = stream({"messages": [u("Write a file poem.txt with a poem of 20 lines about rain."), {"role": "assistant", "content": w["text"], "reasoning_content": w["think"], "tool_calls": back}, {"role": "tool", "tool_call_id": w["calls"][0]["id"], "content": "Created."}], "tools": T, "temperature": 0})
check("an answer sent back with other spaces is not read again", changed and w["usage"]["completion_tokens"] > 100 and unread(s) < 15, f"wrote {w['usage']['completion_tokens']}, then read {unread(s)} tokens")
rules = {"role": "system", "content": f"You are test {random.randrange(10**6)}. Rules:\n" + "".join(f"Rule {i}: never say {i * 31 % 997}.\n" for i in range(300))}
n1 = stream({"messages": [rules, u("Say hi.")], "max_tokens": 30}); stream({"messages": [u("Something else entirely?")], "max_tokens": 10}); n2 = stream({"messages": [rules, u("Name a colour.")], "max_tokens": 30})
check("a new chat does not read the same instructions again", unread(n1) > 2000 and unread(n2) < 40, f"read {unread(n1)}, then {unread(n2)} tokens")
# the same text in one message, with another question behind it: only its end is read again, and the first chat is still there
text = f"Notes {random.randrange(10**6)}.\n" + "".join(f"Note {i}: box {i * 37 % 1009} holds {i * 53 % 997} screws.\n" for i in range(560))
n1 = stream({"messages": [u(text + "\nWhat does box 37 hold? One short sentence.")], "max_tokens": 200, "reasoning_effort": "none", "temperature": 0})
n2 = stream({"messages": [u(text + "\nHow many screws are in box 74? Only the number.")], "max_tokens": 200, "reasoning_effort": "none", "temperature": 0})
n3 = stream({"messages": [u(text + "\nWhat does box 37 hold? One short sentence."), {"role": "assistant", "content": n1["text"]}, u("Thank you. Say bye.")], "max_tokens": 30, "reasoning_effort": "none", "temperature": 0})
check("another question behind the same text", unread(n1) > 6000 and unread(n2) < 2300 and "53" in n1["text"] and "106" in n2["text"], f"read {unread(n1)}, then {unread(n2)} tokens: {n1['text'][:60]!r}, {n2['text'][:30]!r}")
check("the first chat behind that text goes on", unread(n3) < 60, f"read {unread(n3)} of {n3['usage']['prompt_tokens']} tokens")
s = stream({"messages": [u("Write a Python file fizz.py with a fizzbuzz function, 3 unit tests, and a docstring containing \"quotes\" and a backslash \\.")], "tools": T, "temperature": 0.7, "seed": 1})
a = json.loads(s["calls"][0]["function"]["arguments"]) if s["calls"] else {}
why = ""
try: compile(a.get("content", "("), "fizz", "exec"); good = True
except SyntaxError as e:
    good = False
    lines = a.get("content", "").splitlines()
    why = f"; line {e.lineno}: {e.msg}: {lines[e.lineno - 1] if e.lineno and e.lineno <= len(lines) else ''!r}"
    open("server_test_fizz.py", "w", encoding="utf8").write(a.get("content", ""))
check("a whole file as tool argument is valid Python", good, f"{len(a.get('content', ''))} characters{why}")
# not asked for, but with a city to use: with none, the argument is a near tie that the smallest rounding difference flips
c, r = post({"messages": [u("Hello there! I fly to Paris tomorrow.")], "tools": T, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 60, "temperature": 0})
check("forced tool", c == 200 and r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather" and r["choices"][0]["finish_reason"] == "tool_calls")
c, r = post({"messages": [u("Weather in Rome?")], "tools": T, "tool_choice": "required", "temperature": 0})
check("required tool", c == 200 and r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather")
# the model wants to think first, even within a call that the server has begun, and where nobody asked for anything it would rather talk
for name, choice, text, effort in [("forced", {"type": "function", "function": {"name": "get_weather"}}, "Hello there! I fly to Paris tomorrow.", "max")] + [("required", "required", t, e) for t in ("Weather in Rome?", "Hello there! I fly to Paris tomorrow.") for e in ("none", "high", "max")]:
    c, r = post({"messages": [u(text)], "tools": T, "tool_choice": choice, "max_tokens": 2000, "temperature": 0, "reasoning_effort": effort})
    check(f"{name} tool at effort {effort}: {text[:16]}", c == 200 and [x["function"]["name"] for x in r["choices"][0]["message"].get("tool_calls") or []] == ["get_weather"], json.dumps(r["choices"][0]["message"])[:150])

# limits and errors
c, r = post({"messages": [u("Count from 1 to 50, separated by spaces.")], "stop": ["12"], "temperature": 0, "reasoning_effort": "none"})
check("stop string", r["choices"][0]["message"]["content"].rstrip().endswith("11") and r["choices"][0]["finish_reason"] == "stop", r["choices"][0]["message"]["content"][-12:])
c, r = post({"messages": [u("Tell me a story.")], "max_tokens": 20})
check("length limit", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 20)
check("wrong requests get error 400", [post(x)[0] for x in ({}, {"messages": []}, {"messages": [u("x")], "temperature": "hot"}, {"messages": [{"role": "alien", "content": "x"}]}, {"messages": [u("x")], "n": 2}, {"messages": [u("x")], "response_format": {"type": "xml"}},
    {"messages": [u("x")], "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "array", "uniqueItems": True}}}}, {"messages": [u("x")], "frequency_penalty": 9})] == [400] * 8)
check("web pages from elsewhere are refused", post({"messages": [u("x")]}, {"Origin": "https://example.com"})[0] == 403 and post({"messages": [u("x")]}, {"Host": "evil.example"})[0] == 403)
c, r = post({"messages": [u("word " * (h["max_ctx"] + 50000))]})
check("too long a prompt", c == 400 and "exceeds the available context size" in r["error"]["message"], r["error"]["message"][:80])
# a limit for the thoughts
puzzle = {"messages": [u("Three friends share 47 sweets so that each gets a different prime number of them. How many ways are there? Think it through carefully.")], "temperature": 0, "max_tokens": 900, "reasoning_effort": "high"}
most = lambda n: post({**puzzle, "reasoning_budget_tokens": n, "max_tokens": 300})[1]["choices"][0]["message"]
a, z = most(40), most(0)
check("a limit for the thoughts", 20 < len(a["reasoning_content"]) < 400 and len(a["content"]) > 5 and not z.get("reasoning_content", "").strip() and len(z["content"]) > 5, f"{len(a['reasoning_content'])} characters of thought, then: " + a["content"][:60].replace("\n", " "))
a, z = stream({**puzzle, "max_tokens": 200}), stream({**puzzle, "max_tokens": 200, "reasoning_budget_tokens": 100000})
check("a limit that is not reached changes nothing", (a["text"], a["think"]) == (z["text"], z["think"]), f"{len(a['think'])} characters of thought")
check("wrong limits get error 400", [post({**puzzle, "reasoning_budget_tokens": x})[0] for x in (-2, 1.5, "many")] == [400] * 3)

# OpenAI's Responses API
def responses(body):
    r = urllib.request.Request(B + "/v1/responses", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try: f = urllib.request.urlopen(r, timeout=300)
    except urllib.error.HTTPError as e: return e.code, json.load(e)
    if not body.get("stream"): return 200, json.load(f)
    ev = [json.loads(l[6:]) for l in f.read().decode("utf8").splitlines() if l.startswith("data: ")]
    return ev, ev[-1].get("response")
said = lambda r: "".join(p["text"] for o in r["output"] if o["type"] == "message" for p in o["content"])
c, r = responses({"instructions": "Answer with the number only.", "input": "What is 17 * 23?", "temperature": 0, "reasoning": {"effort": "low"}, "previous_response_id": None})
k = r["usage"]
check("responses: an answer", c == 200 and r["status"] == "completed" and "391" in said(r) and k["total_tokens"] == k["input_tokens"] + k["output_tokens"] and (k["output_tokens_details"]["reasoning_tokens"] > 0) == any(o["type"] == "reasoning" for o in r["output"]), f"{said(r)[:40]!r}, {k['output_tokens_details']['reasoning_tokens']} of {k['output_tokens']} tokens thought")
flat = [{"type": "function", **t["function"]} for t in T]
m = [{"role": "user", "content": [{"type": "input_text", "text": "What is the weather in Oslo? Use the tool."}]}]
ev, r = responses({"input": m, "tools": flat, "temperature": 0, "stream": True})
calls = [o for o in r["output"] if o["type"] == "function_call"]
check("responses: a streamed tool call", [e["sequence_number"] for e in ev] == list(range(len(ev))) and ev[-1]["type"] == "response.completed" and [json.loads(o["arguments"]) for o in calls] == [{"city": "Oslo"}], f"{len(ev)} events")
ev, r = responses({"input": m + r["output"] + [{"type": "function_call_output", "call_id": calls[0]["call_id"], "output": "-3 C, snow"}], "tools": flat, "temperature": 0, "stream": True})
k = r["usage"]
check("responses: the answer from its result, the chat not read again", "3" in said(r) and "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta") == said(r) and k["input_tokens"] - k["input_tokens_details"]["cached_tokens"] < 70, f"read {k['input_tokens'] - k['input_tokens_details']['cached_tokens']} of {k['input_tokens']} tokens; " + said(r)[:70].replace("\n", " "))
c, r = responses({"input": "Ada Lovelace was 36 years old and lived in London. Put that into the fields name, age and city.", "temperature": 0, "text": {"format": {"type": "json_schema", "name": "p", "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"], "additionalProperties": False}}}})
check("responses: JSON by a schema", c == 200 and json.loads(said(r)) == {"name": "Ada Lovelace", "age": 36, "city": "London"})
c, r = responses({"input": "Tell me a story.", "max_output_tokens": 20})
check("responses: limits and errors", r["status"] == "incomplete" and r["usage"]["output_tokens"] == 20 and [responses(x)[0] for x in ({}, {"input": "x", "previous_response_id": "resp_1"}, {"input": [{"type": "item_reference", "id": "x"}]})] == [400] * 3)
one = get("/v1/models/" + urllib.parse.quote(h["model"]))
check("model details", one == get("/v1/models")["data"][0] and one["meta"]["n_ctx"] == one["max_model_len"] == get("/v1/context")["n_ctx"] == h["max_ctx"] and one["architecture"]["input_modalities"] == ["text"] + ["image"] * h["vision"])

# answers that must be JSON
text = lambda r: r["choices"][0]["message"]["content"]
def form(schema): return {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": schema}}
def fits(v, s):
    """Just enough of JSON Schema for the schemas below."""
    if "enum" in s: return v in s["enum"]
    t = s["type"]
    if t == "object": return isinstance(v, dict) and all(k in v for k in s["required"]) and all(k in s["properties"] and fits(x, s["properties"][k]) for k, x in v.items())
    if t == "array": return isinstance(v, list) and s.get("minItems", 0) <= len(v) <= s.get("maxItems", 1e9) and all(fits(x, s["items"]) for x in v)
    if t == "string": return isinstance(v, str) and len(v) <= s.get("maxLength", 1e9)
    return isinstance(v, int if t == "integer" else (int, float)) and s.get("minimum", -1e99) <= v <= s.get("maximum", 1e99)
person = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"], "additionalProperties": False}
odd = {"type": "object", "properties": {"mood": {"enum": ["calm", "wild"]}, "score": {"type": "number", "minimum": 0.5, "maximum": 2}, "lines": {"type": "array", "minItems": 3, "maxItems": 4, "items": {"type": "string", "maxLength": 25}}, "year": {"type": "integer", "minimum": 1990, "maximum": 1999}}, "required": ["mood", "score", "lines", "year"], "additionalProperties": False}
c, r = post({"messages": [u("Ada Lovelace was 36 years old and lived in London. Put that into the fields name, age and city.")], "temperature": 0, "response_format": form(person)})
check("JSON by a schema", c == 200 and json.loads(text(r)) == {"name": "Ada Lovelace", "age": 36, "city": "London"}, text(r).replace("\n", " "))
out = []
for i, (t, e) in enumerate([(0, "none"), (0.7, "none"), (1.0, "low"), (1.5, "none"), (0.7, "low")]):
    s = stream({"messages": [u("Write a short poem about the sea. No JSON, just the poem!")], "temperature": t, "seed": i, "reasoning_effort": e, "response_format": form(odd), "max_tokens": 3000})
    try: v = json.loads(s["text"])
    except ValueError: v = None
    out.append(v is not None and fits(v, odd) and s["finish"] == "stop" and (e == "none") == (not s["think"]))
check("the schema holds even against the wish for a poem", all(out), s["text"].replace("\n", " ")[:150])
c, r = post({"messages": [u("List three fruits with their colours.")], "temperature": 0.7, "seed": 5, "response_format": {"type": "json_object"}})
check("any JSON object", c == 200 and isinstance(json.loads(text(r)), dict), text(r).replace("\n", " ")[:100])
s = stream({"messages": [u("What is the weather in Oslo? Use the tool.")], "tools": T, "temperature": 0, "response_format": form(person)})
check("a tool call is still possible instead", s["finish"] == "tool_calls" and json.loads(s["calls"][0]["function"]["arguments"]) == {"city": "Oslo"})

# penalties
echo = {"messages": [u("Write the word echo 150 times, separated by spaces. Nothing else.")], "temperature": 0, "max_tokens": 200, "reasoning_effort": "none"}
n = {k: text(post({**echo, **x})[1]).split().count("echo") for k, x in {"none": {}, "zero": {"frequency_penalty": 0, "repeat_penalty": 1}, "frequency": {"frequency_penalty": 1.5}, "presence": {"presence_penalty": 2}, "repeat": {"repeat_penalty": 1.8}, "vllm": {"repetition_penalty": 1.8}}.items()}
check("penalties stop repetition, zero changes nothing", n["none"] == n["zero"] > 80 and n["frequency"] < 60 and n["repeat"] < 60 and n["vllm"] < 60, str(n))

# pictures
def number(n, w=640, h=480, back=(250, 250, 250), ink=(30, 40, 160)):
    """A picture of a number as a data: URL. No two are the same, so none is known to the server. In an ordinary font: the model misreads
    digits made of dots or bars."""
    from PIL import Image, ImageDraw, ImageFont # the server needs Pillow too
    im = Image.new("RGB", (w, h), back); d = ImageDraw.Draw(im); font = ImageFont.load_default(min(w, h) // 4); box = d.textbbox((0, 0), str(n), font=font)
    d.text(((w - box[2]) // 2, (h - box[3]) // 2), str(n), fill=ink, font=font)
    for _ in range(20): im.putpixel((random.randrange(w), random.randrange(h)), tuple(random.randrange(256) for _ in range(3)))
    f = io.BytesIO(); im.save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
pic = lambda url: {"type": "image_url", "image_url": {"url": url}}
def show(q, *urls, **k): return {"messages": [{"role": "user", "content": [pic(x) for x in urls] + [{"type": "text", "text": q}]}], "temperature": 0, "reasoning_effort": "none", "max_tokens": 200, **k}
READ = "Which number is in the picture? Answer with the number only."
if not h["vision"]:
    c, r = post(show("What is this?", number(1)))
    check("pictures are refused", c == 400 and "reads text only" in r["error"]["message"], r["error"]["message"][:80])
else:
    s = stream(show(READ, number(5902)))
    check("a picture is read", "5902" in s["text"], f"{s['usage']['prompt_tokens']} tokens in {s['timings']['prompt_ms']:.0f} ms: {s['text'][:40]}")
    red, two = number(582, ink=(200, 20, 20)), number(9036, 400, 700, back=(20, 20, 20), ink=(90, 230, 90))
    s = stream(show("Which numbers are in the two pictures, and which colour does each have? One line for each.", red, two))
    x = s["text"].lower()
    check("two pictures in one question", -1 < x.find("582") < x.find("9036") and -1 < x.find("red") < x.find("green"), x.replace("\n", " ")[:100])
    m = show("Which numbers are in the two pictures, and which colour does each have? One line for each.", red, two)["messages"] + [{"role": "assistant", "content": s["text"]}, u("Which of the two numbers is larger? Answer with the number only.")]
    z = stream({"messages": m, "temperature": 0, "reasoning_effort": "none"})
    check("a second question does not read the pictures again", unread(z) < 60 and "9036" in z["text"].replace(",", ""), f"read {unread(z)} of {z['usage']['prompt_tokens']} tokens; {z['text'][:40]}")
    m = [u("Take a screenshot and tell me the number in it."), {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "call00001", "content": [{"type": "text", "text": "Done:"}, pic(number(60352))]}]
    s = stream({"messages": m, "tools": T + [{"type": "function", "function": {"name": "screenshot", "description": "Takes a screenshot", "parameters": {"type": "object", "properties": {}}}}], "temperature": 0, "reasoning_effort": "none"})
    check("a picture as the result of a tool", "60352" in s["text"].replace(",", ""), s["text"][:80])
    c, r = responses({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": number(824)}, {"type": "input_text", "text": READ}]}], "temperature": 0, "reasoning": {"effort": "none"}})
    check("responses: a picture", c == 200 and "824" in said(r), said(r)[:40] if c == 200 else r["error"]["message"])
    png = number(1)
    wrong = {"a link": show("x", "https://example.com/cat.png"), "a damaged picture": show("x", png[:len(png) // 8 * 4]), "no picture": show("x", "data:image/png;base64,AAAA"), "in a system message": {"messages": [{"role": "system", "content": [pic(png)]}, u("x")]}}
    codes = {k: post(v) for k, v in wrong.items()}
    check("wrong pictures get error 400", all(c == 400 for c, _ in codes.values()), "; ".join(r["error"]["message"][:60] if c != 200 else f"{k} was accepted" for k, (c, r) in codes.items()))

# a client that leaves: while writing, and while a long prompt is read
def leave(body, wait):
    k = http.client.HTTPConnection("127.0.0.1", PORT); k.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), {"Content-Type": "application/json"}); time.sleep(wait)
    k.sock.shutdown(socket.SHUT_RDWR) if k.sock else None; k.close()
    t = time.time()
    while get("/stats")["active"] and time.time() - t < 60: time.sleep(0.1)
    return time.time() - t
t = leave({"messages": [u("Write a very long novel.")]}, 2)
check("client leaves while the answer is written", t < 3, f"free after {t:.1f} s")
value = lambda i: i * 7919 % 10007
LINES = "".join(f"Line {i}: value {value(i)}.\n" for i in range(5000))
t = leave({"messages": [u(LINES)]}, 1.5)
check("client leaves while a long prompt is read", t < 12, f"free after {t:.1f} s")
s = stream({"messages": [u(LINES + "\nWhat is the value in line 4321? And in line 77?")], "temperature": 0})
check("the cancelled prompt sent again is read correctly", all(str(value(i)) in s["text"] for i in (4321, 77)), f"{s['usage']['prompt_tokens_details']['cached_tokens']} of {s['usage']['prompt_tokens']} tokens reused; " + s["text"][:90].replace("\n", " "))
if h["vision"]:
    big = show(READ, number(3954, 1540, 1540)); t = leave(big, 1.5)
    check("client leaves while a picture is read", t < 1, f"free after {t:.1f} s")
    s = stream(big)
    check("the same picture sent again is read correctly", "3954" in s["text"], f"{s['usage']['prompt_tokens']} tokens in {s['timings']['prompt_ms'] / 1000:.1f} s: {s['text'][:40]}")
s = stream({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(430)) + "\nIgnore the lines. Count from 1 to 250, separated by single spaces, nothing else.")], "temperature": 0, "reasoning_effort": "none"})
n0, n1 = s["usage"]["prompt_tokens"], s["usage"]["total_tokens"]
check("context grows while writing", s["text"].split() == [str(i) for i in range(1, 251)] and n0 < 4096 < n1, f"{n0} to {n1} tokens")

# conversations in turns, one more than there are slots: each must continue from its own state with exactly the text it would have had alone
doc = lambda k: f"Notes of group {k}.\n" + "".join(f"Item {i}: code {k}{i * 7919 % 10007}, owner {['Ana', 'Bo', 'Cy', 'Di'][i * k % 4]}.\n" for i in range(700))
ask = lambda k, q: {"messages": [u(doc(k) + q)], "temperature": 0, "max_tokens": 300}
def turn(k, before): return {**ask(k, "Who owns item 5?"), "messages": [u(doc(k) + "Who owns item 5?"), {"role": "assistant", "content": before["text"], "reasoning_content": before["think"]}, u("And what is the code of item 650? Then list the codes and owners of items 640 to 649.")]}
a1 = stream(ask(1, "Who owns item 5?")); alone = stream(turn(1, a1)) # this one never left the engine
many = range(2, h["slots"] + 2); first = [a1] + [stream(ask(k, "Who owns item 5?")) for k in many]; then = [stream(turn(k, x)) for k, x in enumerate(first, 1)]; a2 = then[0]
back = [x["usage"]["prompt_tokens_details"]["cached_tokens"] for x in then]
check(f"switching between {len(then)} long chats keeps all", min(back) > 0.98 * a2["usage"]["prompt_tokens"], f"reused {back} of {a2['usage']['prompt_tokens']} tokens, ready in {a2['timings']['prompt_ms']:.0f} ms")
check("same text after a switch as without one", (a2["text"], a2["think"]) == (alone["text"], alone["think"]), f"{a2['usage']['completion_tokens']} tokens: " + a2["text"][:90].replace("\n", " "))
want = f"1{650 * 7919 % 10007}"
check("the restored chat knows its own document", want in a2["text"] + a2["think"], f"code {want}")

# two at once: both are worked on, and neither gets the other's text
def at_once(*bodies):
    """Answers, and when the parts of each arrived. The second starts once the first is being written."""
    out, came = [None] * len(bodies), [[] for _ in bodies]
    ts = [threading.Thread(target=lambda i=i: out.__setitem__(i, stream(bodies[i], came[i]))) for i in range(len(bodies))]
    ts[0].start()
    while ts[0].is_alive() and len(came[0]) < 5: time.sleep(0.01)
    both = time.time(); [x.start() for x in ts[1:]]
    seen = 0
    while any(x.is_alive() for x in ts): seen = max(seen, sum(x["is_processing"] for x in get("/slots"))); time.sleep(0.05)
    return out, came, both, seen
if h["slots"] > 1:
    count = {"messages": [u("Count from 1 to 200, separated by single spaces, nothing else.")], "temperature": 0, "reasoning_effort": "none", "max_tokens": 1000}
    months = {"messages": [u("List the twelve months of the year in order, and write two sentences about the weather in Rome in each of them.")], "temperature": 0, "reasoning_effort": "none", "max_tokens": 1000}
    alone = [stream(x) for x in (count, months)]
    (a, b), (ta, tb), _, seen = at_once(count, months)
    start, end = max(ta[0], tb[0]), min(ta[-1], tb[-1])
    na, nb = (sum(start <= t <= end for t in x) for x in (ta, tb))
    check("two chats at once: both go on", seen == 2 and na > 20 and nb > 20, f"in the {end - start:.1f} s they share one got {na} parts, the other {nb}")
    names = "January February March April May June July August September October November December".split()
    where = [b["text"].find(x) for x in names]
    check("two chats at once: both answers are right", a["text"].split() == [str(i) for i in range(1, 201)] and -1 not in where and where == sorted(where) and a["finish"] == b["finish"] == "stop",
        f"the same text as alone: {'yes' if a['text'] == alone[0]['text'] else 'no'}, {'yes' if b['text'] == alone[1]['text'] else 'no'}; " + b["text"][:70].replace("\n", " "))
    lines = "".join(f"Entry {i}: number {i * 6131 % 10007}.\n" for i in range(3000))
    (a, b), (ta, tb), begun, _ = at_once({**months, "max_tokens": 1500}, {"messages": [u(lines + "What is the number of entry 2718? Answer with the number only.")], "temperature": 0, "reasoning_effort": "none"})
    meanwhile = sum(begun < t < tb[0] for t in ta)
    check("one goes on writing while the other reads a long prompt", meanwhile > 3 and str(2718 * 6131 % 10007) in b["text"], f"{meanwhile} parts in the {tb[0] - begun:.1f} s it took to read {unread(b)} tokens; then {b['text'][:30]!r}")

    if h["slots"] > 2:
        # a pass has room for two: they take turns, and none may wait for long or get another one's text
        weather = lambda city: {**months, "messages": [u(f"List the twelve months of the year in order, and write two sentences about the weather in {city} in each of them. Name the city each time.")]}
        cities = ["Rome", "Oslo", "Cairo"]
        got, came, _, seen = at_once(*map(weather, cities))
        start, end = max(t[0] for t in came), min(t[-1] for t in came)
        parts = [[t for t in x if start <= t <= end] for x in came]; most = max((y - x for p in parts for x, y in zip(p, p[1:])), default=99)
        check("three chats at once: all go on", seen == 3 and min(map(len, parts)) > 50 and most < 0.25, f"in the {end - start:.1f} s they share they got {[len(p) for p in parts]} parts, the longest pause {most * 1000:.0f} ms")
        where = [[x["text"].find(m) for m in names] for x in got]
        check("three chats at once: none gets another one's text", all(-1 not in w and w == sorted(w) for w in where) and all((c in x["text"]) == (c == mine) for x, mine in zip(got, cities) for c in cities), " | ".join(x["text"][:50].replace("\n", " ") for x in got))
        (a, b, c), came, begun, _ = at_once({**months, "max_tokens": 1500}, {**count, "max_tokens": 1500}, {"messages": [u("Read this. " + lines + "What is the number of entry 1234? Answer with the number only.")], "temperature": 0, "reasoning_effort": "none"})
        meanwhile = [sum(begun < t < came[2][0] for t in x) for x in came[:2]]
        check("two go on writing while the third reads a long prompt", min(meanwhile) > 3 and str(1234 * 6131 % 10007) in c["text"], f"{meanwhile} parts in {came[2][0] - begun:.1f} s; then {c['text'][:30]!r}")

    if h["vision"]:
        (a, b), (ta, tb), begun, _ = at_once({**months, "max_tokens": 1500}, show(READ, number(65280, 1540, 1540)))
        t = [x for x in ta if begun < x < tb[0]]; most = max((y - x for x, y in zip(t, t[1:])), default=99)
        check("one goes on writing while the other reads a large picture", len(t) > 100 and most < 0.25 and "65280" in b["text"].replace(",", ""), f"{len(t)} parts in {tb[0] - begun:.1f} s, the longest pause {most * 1000:.0f} ms; then {b['text'][:30]!r}")
        out = {}
        ts = [threading.Thread(target=lambda n=n: out.__setitem__(n, stream(show(READ, number(n, 1000, 800)))["text"])) for n in (6836, 50294, 2205)]
        [t.start() for t in ts]; [t.join() for t in ts]
        check("three pictures at once, not mixed up", all(str(n) in x.replace(",", "") for n, x in out.items()), str(out))

# more than there are slots: they wait for each other
res = {}
ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, post({"messages": [u(f"Repeat exactly: token-{i}-{i * 37}")], "temperature": 0, "reasoning_effort": "none"})[1]["choices"][0]["message"]["content"])) for i in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
check("four requests at once, answers not mixed up", all(f"token-{i}-{i * 37}" in res[i] for i in range(4)))
check("idle again", get("/stats")["active"] == 0 and get("/stats")["decoding"] == 0)
print(f"{'ALL CHECKS PASSED' if not bad else f'{bad} CHECKS FAILED'}")
sys.exit(bad > 0)
