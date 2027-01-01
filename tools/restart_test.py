#!/usr/bin/env python3
"""Tests whether a chat with thoughts and tool calls is found again after the server was started anew: its client does not send the answers' exact
tokens, and the server has to know them from the stored conversation. Needs a server with an empty --disk folder on PORT.
  restart_test.py PORT first FILE TEXT   asks twice and leaves the chat in FILE      (then stop the server and start it again)
  restart_test.py PORT then FILE         asks once more; passed if nearly all of it was known"""
import json, sys, urllib.request
PORT, WHEN, FILE = sys.argv[1:4]
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Returns the stock of an article.", "parameters": {"type": "object", "properties": {"article": {"type": "string"}, "place": {"type": "string"}}, "required": ["article"]}}}]
def ask(messages, n=900):
    b = {"messages": messages, "tools": TOOLS, "max_tokens": n, "temperature": 0.7}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=200))
    u, m = r["usage"], r["choices"][0]["message"]
    print(f"prompt {u['prompt_tokens']}, known {u['prompt_tokens_details']['cached_tokens']}, answer {u['completion_tokens']}, thoughts {len(m.get('reasoning_content') or '')} characters, {len(m.get('tool_calls') or [])} tool calls")
    return u, m
def follow(chat, m, text):
    chat.append({k: m[k] for k in ("role", "content", "reasoning_content", "tool_calls") if m.get(k)})
    for c in m.get("tool_calls") or []: chat.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"article": "M8 bolt", "stock": 412, "ordered": 90})})
    chat.append({"role": "user", "content": text})
if WHEN == "first":
    chat = [{"role": "system", "content": "You are the clerk of a warehouse. Think first, then use the tool for every question about stock."}, {"role": "user", "content": open(sys.argv[4]).read()[:40000] + "\n\nForget the text above. How many M8 bolts are there in hall 2?"}]
    u, m = ask(chat); follow(chat, m, "And would 380 of them be enough for 12 crates with 30 bolts each? Look again and explain.")
    u, m = ask(chat); follow(chat, m, "Thank you. Now say it in one sentence.")
    json.dump({"chat": chat, "seen": u["prompt_tokens"] + u["completion_tokens"], "answer": u["completion_tokens"]}, open(FILE, "w"))
else:
    x = json.load(open(FILE)); u, m = ask(x["chat"], 300); known = u["prompt_tokens_details"]["cached_tokens"]
    ok = known >= x["seen"] - 8
    print(("ok      " if ok else "FAILED  ") + f"after a restart the chat is known to its end  | {known} of {x['seen']} tokens that had been seen")
    sys.exit(not ok)
