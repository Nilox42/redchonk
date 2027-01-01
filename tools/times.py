#!/usr/bin/env python3
"""Reads a timeline of the command `lab` (watch FILE): where the time of both cards goes, by kernel, and what waits for whom.

  tools/times.py FILE            time by kernel, per stream
  tools/times.py FILE --layers   one line per layer of a prompt chunk
  tools/times.py FILE --raw N M  the entries from N ms to M ms
"""
import sys
from collections import defaultdict

STAMP = 0.0
rows = []
for line in open(sys.argv[1]):
    card, stream, queued, end, what = line.split(None, 4)
    rows.append((card, stream, float(queued), float(end), what.strip()))
if not rows: sys.exit("nothing in it")
t0 = min(r[2] for r in rows)
streams = defaultdict(list)
for card, stream, queued, end, what in rows:
    streams[card, stream].append((end - t0, queued - t0, what))
spans = {}  # stream -> [(start, end, what)]
for k, v in streams.items():
    v.sort()
    last, out = 0.0, []
    for end, queued, what in v:
        start = max(last, queued)
        out.append((start, end, what))
        last = end
    spans[k] = out
if "--raw" in sys.argv:
    a, b = (float(x) * 1e3 for x in sys.argv[sys.argv.index("--raw") + 1:][:2])
    every = sorted((s, e, k[0], k[1][-4:], w) for k, v in spans.items() for s, e, w in v if e >= a and s <= b)
    for s, e, card, st, w in every: print(f"{s/1e3:9.3f} {e/1e3:9.3f} {e-s:8.1f} us  {card:6} {st} {'':{4 if card == 'main' else 30}}{w}")
    sys.exit()
if "--layers" in sys.argv:
    # the main card's stream with the most work; a layer goes from one d_flag (Routed) to the next
    main = max((v for k, v in spans.items() if k[0] == "main"), key=lambda v: sum(1 for x in v if x[2] == "p_merge"))
    layers, now = [], None
    for s, e, w in main:
        if w == "p_route": now = {"at": s, "wait": 0.0, "own": 0.0, "mix": 0.0, "n": 0}; layers.append(now)
        if now is None: continue
        if w == "d_wait": now["wait"] += e - s
        elif w.startswith("p_expert"): now["own"] += e - s; now["n"] += 1
        else: now["mix"] += e - s
        now["end"] = e
    helper = [x for k, v in spans.items() if k[0] == "helper" for x in v]
    helper.sort()
    print("layer   begins   length |  waits  experts   others | helper: begins   copy in  experts  copy out  over")
    for i, l in enumerate(layers):
        h = [x for x in helper if l["at"] <= x[0] < l["at"] + (l["end"] - l["at"])]
        g = lambda f: sum(e - s for s, e, w in h if f(w))
        print(f"{i:5} {l['at']/1e3:8.2f} {(l['end']-l['at'])/1e3:8.2f} | {l['wait']/1e3:6.2f} {l['own']/1e3:8.2f} {l['mix']/1e3:8.2f} | " + (f"{(h[0][0]-l['at'])/1e3:14.2f} {g(lambda w: w == 'copy_in')/1e3:9.2f} {g(lambda w: w.startswith('p_expert'))/1e3:8.2f} {g(lambda w: w == 'copy_out')/1e3:9.2f} {(h[-1][1]-l['at'])/1e3:5.2f}" if h else ""))
    n = len(layers)
    print(f"mean {'':9}{sum(l['end']-l['at'] for l in layers)/n/1e3:8.2f} | {sum(l['wait'] for l in layers)/n/1e3:6.2f} {sum(l['own'] for l in layers)/n/1e3:8.2f} {sum(l['mix'] for l in layers)/n/1e3:8.2f}")
    sys.exit()
for k, v in sorted(spans.items(), key=lambda x: -sum(e - s for s, e, _ in x[1])):
    by = defaultdict(list)
    for s, e, w in v: by[w].append(e - s)
    whole = v[-1][1] - v[0][0]
    print(f"{k[0]} {k[1]}: {len(v)} launches, busy {sum(map(sum, by.values()))/1e3:.2f} of {whole/1e3:.2f} ms")
    for w, t in sorted(by.items(), key=lambda x: -sum(x[1])):
        t.sort()
        print(f"  {w:20} {len(t):6} x {sum(t)/len(t):8.1f} us = {sum(t)/1e3:9.3f} ms  {100*sum(t)/whole:5.1f}%   (least {t[0]:.1f}, middle {t[len(t)//2]:.1f}, most {t[-1]:.1f})")
