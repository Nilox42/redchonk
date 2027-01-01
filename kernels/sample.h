// Top-N, drawing tokens, and the small helpers of the engine.
#pragma once
#include "gemv.h"

// ================================================================ exact top-N of up to 1M floats, N <= 2048
// Radix select in up to three digit passes (11 + 11 + 10 bits), then the list, sorted by index, with ties at the threshold going to the lower
// index, so it is the same every run. One group of 256 threads does a row. A row with at most N values gives 0..n-1.
DEV u32 okey(f32 f) { const u32 u = as_u32(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
DEV int lshift(int level) { return level == 0 ? 21 : level == 1 ? 10 : 0; }
DEV u32 before(u32& sum) {                                 // the sum over the lower lanes of the wave; `sum` becomes that of all 32
    const int lane = tid() & 31;
    u32 pre = 0, o;
    o = xmask<1>(sum); if (lane & 1) pre += o; sum += o;
    o = xmask<2>(sum); if (lane & 2) pre += o; sum += o;
    o = xmask<4>(sum); if (lane & 4) pre += o; sum += o;
    o = xmask<8>(sum); if (lane & 8) pre += o; sum += o;
    o = swap16(sum); if (lane & 16) pre += o; sum += o;
    return pre;
}
// Over the lower threads of a group of 256; `sum` becomes that of all.
DEV u32 ahead(u32& sum) {
    LDS u32 c[8];
    const int wave = tid() >> 5;
    u32 pre = before(sum);
    if ((tid() & 31) == 0) c[wave] = sum;
    barrier();
    sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { const u32 x = c[w]; if (w < wave) pre += x; sum += x; }
    barrier();
    return pre;
}
struct Keys { u32 k[16]; };
struct Nth { u32 key, rem; };
// A group of 256: the value with `want` larger or equal ones among `lines` times 16 keys, to `levels` digits; `rem`: how many of those that share
// these digits are wanted. `keys(i)` are the 16 of line i, 0 where there is none; with NONE these are not counted, which spares their bin the crowd.
template <bool NONE = false, class F> DEV Nth nth(F keys, int lines, int levels, u32 want) {
    LDS u32 hb[2048];
    LDS u32 sel[2];
    const int l = tid();
    Nth f = {0, want};
#pragma unroll 1
    for (int level = 0; level < levels; ++level) {
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        if (l == 0) { sel[0] = 0; sel[1] = 1; }            // if there are fewer
        barrier();
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047;
#pragma unroll 1
        for (int i = l; i < lines; i += 256) {
            const Keys x = keys(i);
#pragma unroll
            for (int j = 0; j < 16; ++j) if ((x.k[j] & mask) == f.key && (!NONE || x.k[j])) __atomic_fetch_add(&hb[(x.k[j] >> sh) & dm], 1u, __ATOMIC_RELAXED);
        }
        barrier();
        if (l < 32) {                                      // the 64 bins, from the top, that hold the wanted value
            u32 s = 0;
#pragma unroll
            for (int i = 0; i < 64; ++i) s += hb[2047 - l * 64 - i];
            u32 sum = s;
            const u32 p = before(sum);
            if (p < f.rem && p + s >= f.rem) { sel[0] = l; sel[1] = f.rem - p; }
        }
        barrier();
        const u32 first = 2047 - sel[0] * 64, r = sel[1];
        barrier();
        if (l < 32) {                                      // the bin
            const u32 b0 = hb[first - 2 * l], b1 = hb[first - 2 * l - 1];
            u32 sum = b0 + b1;
            const u32 p = before(sum);
            if (p < r && p + b0 >= r) { sel[0] = first - 2 * l; sel[1] = r - p; }
            else if (p + b0 < r && p + b0 + b1 >= r) { sel[0] = first - 2 * l - 1; sel[1] = r - p - b0; }
        }
        barrier();
        f.key |= sel[0] << sh; f.rem = sel[1];
        barrier();
    }
    return f;
}
// The values are far more than the caches hold, so what counts is how often they are read, and that all threads have equally much to read. A
// sample says from where on a value may be among the best; one look at all of them lists the lines (16 values) with such values, and the rest is
// done with the lines of the list alone, shared out evenly.
#define SAMPLE 16                                          // one line in so many
#define LISTED 4096                                        // most lines in the list
template <int N> DEV void top_row(const f32* v, i32* out, int n) {
    LDS u16 list[LISTED];
    const int l = tid(), all = (n + 15) / 16;              // lines
    if (n <= N) { for (int i = l; i < n; i += 256) out[i] = i; return; }
    // The lines that count: number i of `lines` is line i * step, or what the list says.
    int lines = all, step = 1;
    bool listed = false;
    auto keys = [&](int line) __attribute__((always_inline)) { // 0 beyond the end
        Keys r; const f32* p = v + line * 16; const int left = n - line * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) { const u32 x = okey(p[j < left ? j : left - 1]); r.k[j] = j < left ? x : 0u; }
        return r;
    };
    auto those = [&](int i) __attribute__((always_inline)) { return keys(listed ? (int)list[i] : i * step); };
    if (n > 32768) {
        lines = all / SAMPLE; step = SAMPLE;
        const u32 from = nth(those, lines, 2, N / SAMPLE * 3 / 2).key;
        // each thread looks at a contiguous run, four lines at a time
        const int run = ((all + 255) / 256 + 3) & ~3, i0 = l * run;
        u32 m[8] = {0, 0, 0, 0, 0, 0, 0, 0}, have = 0, mine = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {                      // up to 256 lines per thread: a million values
#pragma unroll 1
            for (int b = 0; b < 32; b += 4) {
                const int i = i0 + w * 32 + b;
                if (w * 32 + b >= run || i >= all) break;
                Keys x[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) x[q] = keys(i + q < all ? i + q : i);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    u32 h = 0;
#pragma unroll
                    for (int j = 0; j < 16; ++j) h += x[q].k[j] >= from;
                    if (i + q < all) { m[w] |= (u32)(h != 0) << (b + q); have += h; }
                }
            }
            mine += __builtin_popcount(m[w]);
        }
        u32 at = ahead(mine);
        ahead(have);
        // the sample may have promised too much, or too little: then every line counts
        listed = have >= N && mine <= LISTED;
        lines = listed ? (int)mine : all; step = 1;
        if (listed)
#pragma unroll
            for (int w = 0; w < 8; ++w)
#pragma unroll 1
                for (u32 x = m[w]; x; x &= x - 1) list[at++] = (u16)(i0 + w * 32 + __builtin_ctz(x));
        barrier();
    }
    const Nth f = nth(those, lines, 3, N);                 // the Nth largest value, and how many equal to it are kept
    // in the order of the places: each thread a contiguous part of the lines
    const int part = (lines + 255) / 256, i0 = l * part, i1 = i0 + part < lines ? i0 + part : lines;
    u32 gt = 0, eq = 0;
#pragma unroll 1
    for (int i = i0; i < i1; ++i) {
        const Keys x = those(i);
#pragma unroll
        for (int j = 0; j < 16; ++j) { gt += x.k[j] > f.key; eq += x.k[j] == f.key; }
    }
    u32 gw = gt, ew = eq;
    u32 g = ahead(gw), e = ahead(ew);
    if (gt | eq)
#pragma unroll 1
        for (int i = i0; i < i1; ++i) {
            const int line = listed ? (int)list[i] : i;
            const Keys x = keys(line);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (x.k[j] > f.key) { out[g + (e < f.rem ? e : f.rem)] = line * 16 + j; ++g; }
                else if (x.k[j] == f.key) { if (e < f.rem) out[g + e] = line * 16 + j; ++e; }
            }
        }
}
// Row t has n0 + t values, `stride` apart.
struct TopArgs { const f32* v; i32* out; i32 stride, n0; };
KERNEL WG(256) void t_row(TopArgs a) { const int t = gid(); top_row<2048>(a.v + (i64)t * a.stride, a.out + (i64)t * 2048, a.n0 + t); }
// Writing: whoever calculates the values leaves the largest of every line in `tops`. At least N values are as large as the Nth largest of those, so the
// lines with a smaller one hold none of the best N: a look at a sixteenth of the values tells which lines have to be read at all. `from`: if not
// 0, values with a smaller key are not wanted even if fewer than N are left. Returns how many there are; their places come in order.
// One group does a row while the card waits, so every instruction counts: lines are loaded whole (up to 15 values beyond the end), the next one while
// this one is counted, and nothing branches for a single value.
#define ENOUGH 2560                                        // so few lines are all read
typedef u32 u32x4_loose __attribute__((ext_vector_type(4), aligned(4)));
struct Line { u32x4 x[4]; };
DEV Line line_at(const f32* p) { const u32x4_loose* q = (const u32x4_loose*)p; return {{q[0], q[1], q[2], q[3]}}; }
DEV Keys keys_in(const Line& a, int left) {                // as `okey`; 0 beyond the end
    Keys r;
#pragma unroll
    for (int j = 0; j < 16; ++j) { const u32 u = a.x[j >> 2][j & 3]; r.k[j] = u ^ ((u32)((i32)u >> 31) | 0x80000000u); }
    if (left < 16)
#pragma unroll
        for (int j = 0; j < 16; ++j) if (j >= left) r.k[j] = 0;
    return r;
}
// As `nth`, of the keys from `least` (not 0) on. `load(i)`: line i, `left(i)`: how many values there are from its beginning on. The key is 0 if there are fewer.
template <class F, class G> DEV Nth nth_from(F load, G left, int lines, int levels, u32 want, u32 least) {
    LDS u32 hb[2048 + 256];                                // behind the bins one for each thread, for what does not count
    LDS u32 sel[2];
    const int l = tid();
    Nth f = {0, want};
#pragma unroll 1
    for (int level = 0; level < levels; ++level) {
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        if (l == 0) { sel[0] = 0; sel[1] = 0; }            // if there are fewer
        barrier();
        const int sh = lshift(level);
        const u32 dm = level == 2 ? 1023 : 2047, top = f.key | (level == 0 ? ~0u : ~(~0u << lshift(level - 1)));
        const u32 lo = top < least ? ~0u : f.key > least ? f.key : least, span = top < least ? 0u : top - lo;
        if (l < lines) {
            Line next = load(l);
#pragma unroll 1
            for (int i = l; i < lines; i += 256) {
                const Line now = next;
                if (i + 256 < lines) next = load(i + 256);
                const Keys x = keys_in(now, left(i));
#pragma unroll
                for (int j = 0; j < 16; ++j) __atomic_fetch_add(&hb[x.k[j] - lo <= span ? x.k[j] >> sh & dm : 2048u + l], 1u, __ATOMIC_RELAXED);
            }
        }
        barrier();
        if (l < 32) {                                      // the 64 bins, from the top, that hold the wanted value
            u32 s = 0;
#pragma unroll
            for (int i = 0; i < 64; ++i) s += hb[2047 - l * 64 - i];
            u32 sum = s;
            const u32 p = before(sum);
            if (p < f.rem && p + s >= f.rem) { sel[0] = l; sel[1] = f.rem - p; }
        }
        barrier();
        const u32 first = 2047 - sel[0] * 64, r = sel[1];
        barrier();
        if (l < 32) {                                      // the bin
            const u32 b0 = hb[first - 2 * l], b1 = hb[first - 2 * l - 1];
            u32 sum = b0 + b1;
            const u32 p = before(sum);
            if (p < r && p + b0 >= r) { sel[0] = first - 2 * l; sel[1] = r - p; }
            else if (p + b0 < r && p + b0 + b1 >= r) { sel[0] = first - 2 * l - 1; sel[1] = r - p - b0; }
        }
        barrier();
        f.key |= sel[0] << sh; f.rem = sel[1];
        barrier();
    }
    return f;
}
template <int N> DEV u32 best_row(const f32* v, const f32* tops, i32* out, int n, u32 from) {
    LDS u16 list[LISTED];
    LDS u32 marks[LISTED];                                 // of a line in the list: its values above the Nth, and 16 bits further on those equal to it
    const int l = tid(), all = (n + 15) / 16, leaves = (all + 15) / 16; // lines; lines of the largest of lines
    if (n <= N) { for (int i = l; i < n; i += 256) out[i] = i; return n; }
    auto largest = [&](int i) __attribute__((always_inline)) { return line_at(tops + i * 16); };
    auto lines_left = [&](int i) __attribute__((always_inline)) { return all - i * 16; };
    const int part = (leaves + 255) / 256, p0 = l * part;  // up to 16 for a thread: a million values
    bool listed = false, ask = from == 0 && all > ENOUGH;
    int lines = all;
    from = from ? from : 1;
#pragma unroll 1
    for (;;) {
        if (ask) { const u32 x = nth_from(largest, lines_left, leaves, 2, N, from).key; from = x > from ? x : from; }
        u32 m[8] = {0, 0, 0, 0, 0, 0, 0, 0}, mine = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                const int i = p0 + w * 2 + b;
                if (w * 2 + b >= part || i >= leaves) break;
                const Keys x = keys_in(largest(i), lines_left(i));
                u32 h = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) h |= (u32)(x.k[j] >= from) << j;
                m[w] |= h << (b * 16);
            }
            mine += __builtin_popcount(m[w]);
        }
        u32 at = ahead(mine);
        listed = mine <= LISTED;                           // not so if very many are equal: then every line counts
        if (listed) {
            lines = (int)mine;
#pragma unroll
            for (int w = 0; w < 8; ++w)
#pragma unroll 1
                for (u32 x = m[w]; x; x &= x - 1) list[at++] = (u16)(p0 * 16 + w * 32 + __builtin_ctz(x));
        }
        barrier();
        if (listed || ask) break;
        ask = true;
    }
    auto place = [&](int i) __attribute__((always_inline)) { return (listed ? (int)list[i] : i) * 16; };
    auto those = [&](int i) __attribute__((always_inline)) { return line_at(v + place(i)); };
    auto left = [&](int i) __attribute__((always_inline)) { return n - place(i); };
    Nth f = {0, 0};
    if (lines * 16 > N) { f = nth_from(those, left, lines, 3, N, from); if (f.key == 0) f.rem = 0; } // 0: there are fewer than N
    const u32 above = f.key >= from ? f.key + 1 : from;
    auto look = [&](int i) __attribute__((always_inline)) {
        const Keys x = keys_in(those(i), left(i));
        u32 h = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) h |= (u32)(x.k[j] >= above) << j;
#pragma unroll
        for (int j = 0; j < 16; ++j) h |= (u32)(x.k[j] == f.key) << (16 + j);
        return f.rem ? h : h & 0xffffu;
    };
    // in the order of the places: each thread a contiguous part of the lines
    const int run = (lines + 255) / 256, i0 = l * run, i1 = i0 + run < lines ? i0 + run : lines;
    u32 gt = 0, eq = 0;
#pragma unroll 1
    for (int i = i0; i < i1; ++i) { const u32 h = look(i); if (listed) marks[i] = h; gt += __builtin_popcount(h & 0xffffu); eq += __builtin_popcount(h >> 16); }
    u32 gw = gt, ew = eq;
    u32 g = ahead(gw), e = ahead(ew), at = g + (e < f.rem ? e : f.rem);
    if (gt | eq)
#pragma unroll 1
        for (int i = i0; i < i1; ++i) {
            const u32 h = listed ? marks[i] : look(i);
            u32 x = h & 0xffffu;
#pragma unroll 1
            for (u32 q = h >> 16; q && e < f.rem; q &= q - 1) { x |= q & -q; ++e; } // the first of the equal ones
            const int first = place(i);
#pragma unroll 1
            for (; x; x &= x - 1) out[at++] = first + __builtin_ctz(x);
        }
    return gw + (ew < f.rem ? ew : f.rem);
}
// Row t has n0 + t values, `stride` apart, and the largest of its lines (stride + 15) / 16 apart. The rows of two chats in one launch, the first n0
// those of `a`.
struct BestArgs { const f32* v; const f32* tops; i32* out; i32 stride, n0; };
struct Best2Args { BestArgs a, b; i32 n0; };
KERNEL WG(256) void d_best(Best2Args x) {
    code_ahead<30000, 256>();
    const bool b = gid() >= x.n0;
    const int t = b ? gid() - x.n0 : gid(), stride = b ? x.b.stride : x.a.stride;
    best_row<2048>((b ? x.b.v : x.a.v) + (i64)t * stride, (b ? x.b.tops : x.a.tops) + (i64)t * ((stride + 15) >> 4), (b ? x.b.out : x.a.out) + (i64)t * 2048, (b ? x.b.n0 : x.a.n0) + t, 0);
}
// ================================================================ sampling
#define CAND 2048                                          // candidates of the sorted nucleus
struct Out { volatile u32 seq; u32 token; u32 overflow; f32 max_logit; f32 likeliest, drawn; }; // the last two: see s_pick; -1: not known
// All tokens of a pass at once: row t of the launch draws the successor of token t.
#define VOCAB_ROW 262144                                   // LOGITS in graph.rs
struct Manner { i32 mode, top_k; f32 inv_temp, top_p, min_p; };   // mode: 0 = sorted nucleus, 1 = greedy, 2 = full vocabulary
// What the draft model expected at one place, and which of it was drawn as the guess: `n` tokens (0: nothing was drawn, the word is drawn alone),
// best first, their chances, together 1, and a random number that nobody else has seen. `sure`: the guess was not drawn, it is the first of them.
// `Hope` in src/guess.rs.
#define HOPES 32
struct Hope { u32 n, guess; f32 u; u32 sure; u32 ids[HOPES]; f32 q[HOPES]; };
// Each card has a part of the tokens, in 64 groups of 4096: [g0, g1). What is drawn depends on both, so they tell each other the highest score of their
// part, and the main card gets from the helper what it needs of the rest: the groups' sums and the tokens that may be drawn.
struct Peak { volatile u32 seq; f32 max; u32 _[14]; };
struct Found { volatile u32 seq; u32 n; u32 _[30]; f32x4 red[128]; u32 id[CAND]; f32 v[CAND]; };
struct SampleArgs {
    f32* logits; f32* red; i32* list; u32* token; Out* out; const Hope* hope;
    Manner first, second; i32 n0; u32 seq; f32 u[8];       // the first n0 rows are drawn in the first chat's manner
    f32* tops; u32* kept; Peak* mine; const Peak* theirs; Found* found; u32* trouble; i32 g0, g1; // theirs, found: null if this card has all
};
DEV Manner own_row(SampleArgs& a) {
    const int t = gidy();
    a.logits += (i64)t * VOCAB_ROW; a.red += t * 512; a.list += t * 2048; a.token += t;
    a.out = (Out*)((char*)a.out + t * 64); a.hope += t;
    a.tops += t * (VOCAB_ROW / 16); a.kept += t; a.mine += t;
    if (a.theirs) a.theirs += t;
    if (a.found) a.found += t;
    f32 u = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i == t) u = a.u[i];    // no indexing: that would put the arguments into memory
    a.u[0] = u;
    const bool b = t >= a.n0;
    return {b ? a.second.mode : a.first.mode, b ? a.second.top_k : a.first.top_k, b ? a.second.inv_temp : a.first.inv_temp, b ? a.second.top_p : a.first.top_p, b ? a.second.min_p : a.first.min_p};
}
// Repetition penalties, before anything is drawn. Each entry: token (top bit: also divide by `rep`), amount to subtract.
// Row t has n[t] entries, ENTRIES apart.
#define ENTRIES 65536                                      // PENALIZED in engine.rs
struct AdjustArgs { f32* logits; const u32* list; i32 n[8]; f32 rep[8]; u32 from, to; };   // this card has the scores of tokens from .. to
KERNEL WG(64) void s_adjust(AdjustArgs a) {
    const int t = gidy(), i = gid() * 64 + tid();
    if (i >= a.n[t]) return;
    a.logits += (i64)t * VOCAB_ROW; a.list += (i64)t * ENTRIES * 2;
    const u32 e = a.list[i * 2];
    const u32 token = e & 0x7FFFFFFFu;
    if (token < a.from || token >= a.to) return;
    f32* l = a.logits + token;
    f32 v = *l;
    if (e >> 31) v = v > 0 ? v / a.rep[t] : v * a.rep[t];
    *l = v - as_f32(a.list[i * 2 + 1]);
}
KERNEL WG(256) void s_max(SampleArgs a) {                  // 64 groups of 4096: red[g] = {max, argmax}; tops: the largest of every 16
    own_row(a);
    LDS f32 r[8]; LDS u32 ri[8];
    const int g = a.g0 + gid(), l = tid();
    const u32 j0 = g * 4096 + l * 16;
    f32 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = a.logits[j0 + i];
    f32 m = -3.4e38f; u32 mi = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) if (v[i] > m) { m = v[i]; mi = j0 + i; }
    a.tops[j0 / 16] = m;
    auto mg = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > m || (f == m && oi < mi)) { m = f; mi = oi; } };
    mg(xmask<1>(as_u32(m)), xmask<1>(mi)); mg(xmask<2>(as_u32(m)), xmask<2>(mi)); mg(xmask<4>(as_u32(m)), xmask<4>(mi));
    mg(xmask<8>(as_u32(m)), xmask<8>(mi)); mg(swap16(as_u32(m)), swap16(mi));
    if ((l & 31) == 0) { r[l >> 5] = m; ri[l >> 5] = mi; }
    barrier();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[i] > m || (r[i] == m && ri[i] < mi)) { m = r[i]; mi = ri[i]; }
        a.red[g * 4] = m;
        ((u32*)a.red)[g * 4 + 1] = mi;
    }
}
// The highest score of a token on both cards. Who asks for it first tells the other card this one's.
DEV f32 peak(const SampleArgs& a) {
    const int l = tid(), i = l & 31;
    f32 m = -3.4e38f;
#pragma unroll
    for (int k = 0; k < 2; ++k) { const int g = i + k * 32; if (g >= a.g0 && g < a.g1) { const f32 v = a.red[g * 4]; m = v > m ? v : m; } }
    const auto more = [&](u32 o) { m = as_f32(o) > m ? as_f32(o) : m; };
    more(xmask<1>(as_u32(m))); more(xmask<2>(as_u32(m))); more(xmask<4>(as_u32(m))); more(xmask<8>(as_u32(m))); more(swap16(as_u32(m)));
    if (a.theirs) {
        if (gid() == 0 && l == 0) { a.mine->max = m; __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, ""); host_store(&a.mine->seq, a.seq); }
        if (l == 0) await(&a.theirs->seq, a.seq, a.trouble, a.g0 ? 3 : 2);
        barrier();
        const f32 o = *(const volatile f32*)&a.theirs->max;
        m = o > m ? o : m;
    }
    return m;
}
DEV u32 rnd(u32 x, u32 y, u32 z) {                         // pcg3d hash
    x = x * 1664525u + 1013904223u; y = y * 1664525u + 1013904223u; z = z * 1664525u + 1013904223u;
    x += y * z; y += z * x; z += x * y;
    x ^= x >> 16; y ^= y >> 16; z ^= z >> 16;
    x += y * z; y += z * x; z += x * y;
    return x;
}
// Full-vocabulary sampling (no top-k, top-p = 1) by the Gumbel-max trick: exact, no sort. red[64 + g] = {key, token}
KERNEL WG(256) void s_gum(SampleArgs a) {
    const Manner m_ = own_row(a);
    if (m_.mode != 2) return;
    LDS f32 r[8]; LDS u32 ri[8];
    const int g = a.g0 + gid(), l = tid();
    const f32 m = peak(a);
    f32 b = -3.4e38f; u32 bi = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u32 j = g * 4096 + i * 256 + l;
        const f32 z = (a.logits[j] - m) * m_.inv_temp;
        const f32 w = ((f32)rnd(j, 0x9E3779B9u, as_u32(a.u[0])) + 0.5f) * 2.3283062e-10f;
        const f32 k = z - __ocml_log_f32(-__ocml_log1p_f32(w < 0.99999994f ? -w : -0.99999994f));
        if (__ocml_exp_f32(z) >= m_.min_p && k > b) { b = k; bi = j; }
    }
    auto mg = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > b || (f == b && oi < bi)) { b = f; bi = oi; } };
    mg(xmask<1>(as_u32(b)), xmask<1>(bi)); mg(xmask<2>(as_u32(b)), xmask<2>(bi)); mg(xmask<4>(as_u32(b)), xmask<4>(bi));
    mg(xmask<8>(as_u32(b)), xmask<8>(bi)); mg(swap16(as_u32(b)), swap16(bi));
    if ((l & 31) == 0) { r[l >> 5] = b; ri[l >> 5] = bi; }
    barrier();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[i] > b) { b = r[i]; bi = ri[i]; }
        a.red[(64 + g) * 4] = b;
        ((u32*)a.red)[(64 + g) * 4 + 1] = bi;
    }
}
// red[g].z = sum of exp((logit - max) / T). A group more lists the tokens that may be drawn: if `min_p` counts, those that reach it, but never more than
// the best CAND. What is left out by `min_p` ends the sorted nucleus anyway.
KERNEL WG(256) void s_sum(SampleArgs a) {
    code_ahead<30000, 256>();
    const Manner m_ = own_row(a);
    if (m_.mode != 0) return;
    const int g = a.g0 + gid(), l = tid();
    const f32 m = peak(a);
    if (g == a.g1) {
        // a little lower than it has to be: s_pick compares exactly
        const f32 least = m + __ocml_log_f32(m_.min_p) / m_.inv_temp - 0.01f;
        const u32 n = best_row<CAND>(a.logits + a.g0 * 4096, a.tops + a.g0 * 256, a.list, (a.g1 - a.g0) * 4096, m_.min_p > 0 ? okey(least) : 0u);
        if (l == 0) *a.kept = n;
        return;
    }
    LDS f32 r[8];
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) s += __ocml_exp_f32((a.logits[g * 4096 + i * 256 + l] - m) * m_.inv_temp);
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    if (l == 0) { s = 0; for (int i = 0; i < 8; ++i) s += r[i]; a.red[g * 4 + 2] = s; }
}
// The helper card's part, to RAM.
KERNEL WG(256) void h_found(SampleArgs a) {
    const Manner m_ = own_row(a);
    const int l = tid();
    const u32 n = m_.mode == 0 ? *a.kept : 0;
    if (l < 128 && (l & 63) >= a.g0 && (l & 63) < a.g1 && (l < 64 || m_.mode == 2)) a.found->red[l] = ((const f32x4*)a.red)[l];
#pragma unroll 1
    for (u32 i = l; i < n; i += 256) { const u32 j = a.g0 * 4096 + a.list[i]; a.found->id[i] = j; a.found->v[i] = a.logits[j]; }
    if (l == 0) a.found->n = n;
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (l == 0) host_store(&a.found->seq, a.seq);
}
// Sorts the tokens that may be drawn, applies top-k / top-p / min-p and draws with the host-supplied uniform number u.
// If the nucleus is larger than 2048 tokens it says so (overflow) and the host redraws from the full logits.
KERNEL WG(256) void s_pick(SampleArgs a) {
    const Manner m_ = own_row(a);
    LDS f32 v[2 * CAND]; LDS u32 id[2 * CAND];             // those of both cards
    LDS f32x4 red[128];
    LDS u32 hid[HOPES]; LDS f32 hq[HOPES], q[CAND];        // the hope; its chance for each of the best
    const int l = tid();
    u32 tok = 0, over = 0;
    f32 likeliest = -1, drawn = -1;                        // the chance that a guess of either kind counts here
    f32 m = -3.4e38f, z = 0;
    if (a.found) { if (l == 0) await(&a.found->seq, a.seq, a.trouble, 2); barrier(); }
    if (l < 128) red[l] = (l & 63) < a.g1 ? ((const f32x4*)a.red)[l] : a.found->red[l];
    barrier();
    if (l == 0) {
#pragma unroll 16
        for (int i = 0; i < 64; ++i) {
            const f32x4 x = red[i];
            if (x[0] > m) { m = x[0]; tok = as_u32(x[1]); }
            z += x[2];
        }
        if (m_.mode == 2) {
            f32 b = -3.4e38f;
#pragma unroll 16
            for (int i = 64; i < 128; ++i) { const f32x4 x = red[i]; if (x[0] > b) { b = x[0]; tok = as_u32(x[1]); } }
        }
    }
    if (m_.mode == 0) {                                     
        const int own = __builtin_amdgcn_readfirstlane(*a.kept), all = own + (a.found ? (int)__builtin_amdgcn_readfirstlane(a.found->n) : 0);
        const int size = all <= 2 ? 2 : 1 << (32 - __builtin_clz(all - 1));
#pragma unroll 1
        for (int i = l; i < size; i += 256) {
            u32 j = ~0u; f32 x = -3.4e38f;
            if (i < own) { j = a.list[i]; x = a.logits[j]; }
            else if (i < all) { j = a.found->id[i - own]; x = a.found->v[i - own]; }
            id[i] = j; v[i] = x;
        }
        barrier();
        for (int k = 2; k <= size; k <<= 1)                // bitonic, descending; equal logits: lower id first
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int q = l; q < size / 2; q += 256) {
                    const int x = (q & ~(j - 1)) * 2 + (q & (j - 1));
                    const int y = j == k >> 1 ? x ^ (k - 1) : x + j;
                    const f32 p = v[x], r = v[y];
                    const u32 pi = id[x], ri = id[y];
                    if (r > p || (r == p && ri < pi)) { v[x] = r; v[y] = p; id[x] = ri; id[y] = pi; }
                }
                barrier();
            }
        const bool hope = a.hope->n != 0;
        if (hope) {
            if (l < HOPES) { hid[l] = a.hope->ids[l]; hq[l] = a.hope->q[l]; }
            barrier();
            f32 mine[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
            for (int k = 0; k < HOPES; ++k) {
                const u32 x = hid[k];
                const f32 y = hq[k];
#pragma unroll
                for (int i = 0; i < 8; ++i) if (id[l + i * 256] == x) mine[i] = y;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) q[l + i * 256] = mine[i];
            barrier();
        }
        if (l == 0) {
            const int lim = m_.top_k > 0 && m_.top_k < CAND ? m_.top_k : CAND;
            f32 cum = 0;
            int n = 0;
            bool cut = m_.top_k > 0 && m_.top_k <= CAND;
            while (n < lim) {
                if (n == all) { cut = true; break; }       // the others do not reach min_p
                const f32 p = __ocml_exp_f32((v[n] - m) * m_.inv_temp);
                if (p < m_.min_p) { cut = true; break; }
                cum += p; ++n;
                if (cum >= m_.top_p * z) { cut = true; break; }
            }
            over = !cut;
            if (hope && cut) {
                // Rejection sampling: the guess counts with the chance p / q, at most 1. If it does not, the word comes from what p has more
                // than q. Both together give every token exactly its chance p. `settle` in src/guess.rs does the same. A guess that was not drawn
                // came with the chance 1. For the engine, which has to choose between the two kinds: how likely each was to count here.
                const u32 guess = a.hope->guess, first = a.hope->ids[0], sure = a.hope->sure;
                f32 rest = 0, has = 0, alike = 0, top = 0;
                int at = -1;
                for (int i = 0; i < n; ++i) {
                    const f32 p = __ocml_exp_f32((v[i] - m) * m_.inv_temp), both = q[i] * cum;
                    alike += both < p ? both : p;
                    if (id[i] == first) top = p;
                    if (sure) q[i] = id[i] == guess ? 1.f : 0.f;
                    const f32 more = p - q[i] * cum;
                    if (id[i] == guess) { at = i; has = p; }
                    if (more > 0) rest += more;
                }
                likeliest = top / cum; drawn = alike / cum;
                if (at >= 0 && a.hope->u * q[at] * cum < has) tok = guess;
                else {
                    f32 r = a.u[0] * rest;
                    int last = at >= 0 ? at : 0;
                    for (int i = 0; i < n; ++i) {
                        const f32 more = __ocml_exp_f32((v[i] - m) * m_.inv_temp) - q[i] * cum;
                        if (more > 0) { last = i; r -= more; if (r < 0) break; }
                    }
                    tok = id[last];
                }
            } else {
                f32 r = a.u[0] * cum;
                int i = 0;
                for (; i < n - 1; ++i) { r -= __ocml_exp_f32((v[i] - m) * m_.inv_temp); if (r < 0) break; }
                tok = id[i];
            }
        }
    }
    if (l == 0) {
        *a.token = tok;
        a.out->token = tok; a.out->overflow = over; a.out->max_logit = m; a.out->likeliest = likeliest; a.out->drawn = drawn;
        __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
        host_store(&a.out->seq, a.seq);
    }
}
// Puts a host-chosen token where the next step reads it.
struct TokenArgs { u32* token; u32 v; };
KERNEL WG(1) void d_token(TokenArgs a) { *a.token = a.v; }

// Plain copy, n bytes (a multiple of 4096), e.g. page-locked host memory -> VRAM inside the main stream.
struct CopyArgs { void* dst; const void* src; };
KERNEL WG(256) void d_copy(CopyArgs a) {
    const u64 i = (u64)gid() * 256 + tid();
    ((u32x4*)a.dst)[i] = ((const u32x4*)a.src)[i];
}
struct FlagArgs { u32* flag; u32 v; };
struct StampArgs { u64* out; };
KERNEL WG(1) void d_stamp(StampArgs a) { *(volatile u64*)a.out = __builtin_readsteadycounter(); }
KERNEL WG(1) void d_flag(FlagArgs a) {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.flag, a.v);
}
// In-stream update of the residency table, so every token sees one consistent table.
struct TableArgs { i32* table; u32 n; u32 pad; u32 idx[32]; i32 val[32]; };
KERNEL WG(32) void d_table(TableArgs a) {
    const u32 i = tid();
    if (i < a.n) a.table[a.idx[i]] = a.val[i];
}
