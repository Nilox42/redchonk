#!/usr/bin/env python3
"""Writes kernels/block.h: 32 columns of 32 rows of an int8 matrix times T vectors, in the card's own instructions.

RDNA 3 reads its registers from four banks (number % 4) and does two multiply-adds in one instruction if what they need lies in different
banks. The compiler does not look at banks and hardly ever finds such pairs: its code took 1.9 cycles per multiply-add. Here every lane has a
row, so that the vectors' numbers are the same for all lanes and come from scalar registers, and the others have their places: the sums of
even vectors in bank 0, those of odd ones in bank 1, the weights of even columns in bank 2, those of odd ones in bank 3. An even vector's
product with column c and an odd one's with column c + 1 fit into one instruction, which takes 1.4 cycles.
Usage: tools/block.py > kernels/block.h"""
import re

COLS, SUMS, WORDS, NOW, X = 32, 16, 32, 64, 36      # first registers: sums and weights as f32 (16), a line of weights (32), the words in work (2); scalar: inputs (64)

def total(t): return SUMS + 4 * (t // 2) + t % 2
def weight(c): return SUMS + 4 * (c // 2 % 4) + 2 + c % 2

def code(T):
    U = 16 if T <= 4 else 8                         # columns whose inputs are there at a time
    x = lambda t, c: X + t * U + c % U
    out = []
    def go(ins, writes=(), reads=(), valu=True): out.append((ins, set(writes), set(reads), valu))
    def zero(t): return f"v_dual_mov_b32 v{total(t)}, 0"
    for t in range(0, T - 1, 2): go(f"{zero(t)} :: {zero(t + 1)}", [total(t), total(t + 1)])
    if T % 2: go(f"v_mov_b32 v{total(T - 1)}, 0", [total(T - 1)])
    # the weights of 4 columns: the word, its bytes, those as f32
    def fetch(w): return [(f"v_movrels_b32 v{NOW + w % 2}, v{WORDS + w}", [NOW + w % 2], [])] if w < COLS // 4 else []
    def cut(c): v, s = weight(c), NOW + c // 4 % 2; return (f"v_ashrrev_i32 v{v}, 24, v{s}" if c % 4 == 3 else f"v_bfe_i32 v{v}, v{s}, {c % 4 * 8}, 8", [v], [s])
    def turn(c): v = weight(c); return (f"v_cvt_f32_i32 v{v}, v{v}", [v], [v])
    def convert(w): return fetch(w + 1) + ([cut(4 * w + i) for i in range(4)] + [turn(4 * w + i) for i in range(4)] if w < COLS // 4 else [])
    def one(t, c): return f"v_fmac_f32 v{total(t)}, s{x(t, c)}, v{weight(c)}"
    def load(u):
        for t in range(T): go(f"s_load_b{32 * U} s[{X + t * U}:{X + t * U + U - 1}], %[x], %[off] offset:%[k]*{t}+{u * U * 4}", valu=False)
    go("s_mov_b32 m0, %[b]", valu=False)
    load(0)
    for i in fetch(0) + convert(0): go(*i)
    even, odd = range(0, T, 2), range(1, T, 2)
    later = []
    for u in range(COLS // U):
        if u: load(u)
        for s in range(-1, U):
            c = u * U + s                           # even vectors are at this column, odd ones at the next
            if s == -1: go("s_waitcnt lgkmcnt(0)", valu=False)
            a = [(t, c) for t in even] if s >= 0 else []
            b = [(t, c + 1) for t in odd] if s + 1 < U else []
            for i in range(max(len(a), len(b))):
                p = [q[i] for q in (a, b) if i < len(q)]
                w = [total(t) for t, k in p]
                r = w + [weight(k) for t, k in p]
                go(one(*p[0]).replace("v_fmac", "v_dual_fmac") + " :: " + one(*p[1]).replace("v_fmac", "v_dual_fmac") if len(p) == 2 else one(*p[0]), w, r)
            if s >= 0:
                if c % 4 == 0: later = convert(c // 4 + 1)
                while len(later) > {0: 6, 1: 3, 2: 0, 3: 0}[c % 4]: go(*later.pop(0))
    # who needs a result of the last four instructions says so, and another wave goes on in the meantime
    text, last, n = [], {}, 0
    for ins, writes, reads, valu in out:
        if valu:
            n += 1
            gap = min([n - last[r] for r in reads if r in last], default=9)
            if gap <= 4: text.append(f"s_delay_alu instid0(VALU_DEP_{gap})")
            for w in writes: last[w] = n
        text.append(ins)
    return text

print("// Written by tools/block.py, see there: 32 columns of 32 rows of an int8 matrix times T vectors.")
print("#pragma once\n#pragma clang diagnostic ignored \"-Winline-asm\" // that m0 is changed: nobody keeps anything there\ntypedef u32 u32x32 __attribute__((ext_vector_type(32)));")
print("// w: 32 words of weights, `b` the first of the eight that count now; x + off: the inputs in bytes, K numbers between two vectors.")
print("template <int T, int K> struct Block;")
for T in range(1, 9):
    text = code(T)
    sums = ", ".join(f'"=&{{v{total(t)}}}"(sum[{t}])' for t in range(T))
    gone = [f"v{r}" for r in range(SUMS, SUMS + 16) if r not in [total(t) for t in range(T)]] + [f"v{NOW}", f"v{NOW + 1}"] + [f"s{X + i}" for i in range(T * (16 if T <= 4 else 8))]
    print(f"template <int K> struct Block<{T}, K> {{\n    DEV_IN static void go(const u32x32& w, u32 b, const f32* x, u32 off, f32 (&sum)[{T}]) {{\n        asm volatile(")
    for l in text: print(f'            "{l}\\n"')
    print(f'            : {sums}\n            : "{{v[{WORDS}:{WORDS + 31}]}}"(w), [b] "s"(b), [x] "s"(x), [off] "s"(off), [k] "n"(K * 4)')
    print("            : \"m0\", " + ", ".join(f'"{r}"' for r in gone) + ");\n    }\n};")
