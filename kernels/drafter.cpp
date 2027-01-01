// The DFlash 2 draft model of NemoChonk Nano 95B for gfx1100 (wave32): guesses the next 7 tokens at once.
//
// It looks at what the big model had in mind at five of its blocks: f_prep keeps keys and values made from that for the last tokens.
// A block of tokens, the last real one and blanks after it, then goes through three layers, sees those keys and all of itself, and gives
// 32 candidates for each of the next 7 places (f_top, f_pick) and how well each follows each of the place before (f_score).
// Nothing here can change the text, only how often a guess is right.
//
// One matrix operand has 16 rows, so 16 tokens cost hardly more than one: the time goes into reading the weights. Two conversations are 32
// rows (or 16, with blocks of 8) and share that read. A token's result does not depend on its neighbours or on how many there are.
//
// Weights (Q4_0) lie in tiles of 128 rows, a tile in steps of 32 columns: what a group needs for a step is one piece of memory. They are
// multiplied as the whole numbers of the file, their scales are applied to the FP32 sums.
#include "gemv.h"
#include "tiles.h"

#define WIDE 3072
#define LANES (WIDE / 32)
#define HEADS 24
#define DKEYS 4                                            // heads of keys and values, each for QPER heads of queries
#define QPER (HEADS / DKEYS)
#define HD 128
#define VOCAB 262144
#define MID 0.0625f                                        // the middle of the feed-forward goes through f16 this much smaller
#define EPS 1e-5f
#define CAP 30.0f                                          // no score of a token alone is higher: CAP * tanh(score / CAP)
#define TAPS 2                                             // of a convolution: a token and the one before it in the block
#define CONVS (WIDE / 16)                                  // groups of 16 columns that share a factor
#define ROWS 32                                            // most tokens in a launch; parts of a result lie this many rows apart
#define GUESSES 7
#define PICKS 32
#define RANK 256
#define WINDOW 2048

extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);
extern "C" __attribute__((device)) float __ocml_tanh_f32(float);
DEV f32 lane_f32(f32 v, int lane) { return as_f32(__builtin_amdgcn_readlane(as_u32(v), lane)); }

// ================================================================ matrix times up to 32 tokens
// Four bytes below the high byte 0x64 are the f16 numbers 1024 + byte: whole numbers, exact.
DEV void four(u32 c, f16 off, f16x2* p) {
    p[0] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - off;
    p[1] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - off;
}
// The first or second 16 weights of a Q4_0 block, which lie in the lower and in the upper halves of its bytes; 16 weights in 8 bits.
DEV Operand of_q4(u32x4 v, bool second) {
    f16x2 p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) four(v[i] >> (second ? 4 : 0) & 0x0F0F0F0Fu, (f16)1032, p + 2 * i);
    return __builtin_bit_cast(Operand, p);
}
DEV Operand of_q8(u32x4 v) {
    f16x2 p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) four(v[i] ^ 0x80808080u, (f16)1152, p + 2 * i);
    return __builtin_bit_cast(Operand, p);
}

struct MulArgs { const u8* w; const f16* s; const f16* x; f32* y; i32 T, K, stride, parts; f32 scale; };
// P: operands of 16 tokens. C waves share the columns, each has Q times 16 rows; DEEP steps of 32 columns are on their way while one is
// worked on. The columns can also be cut into `parts` for as many groups (second dimension of the launch): a matrix of few rows makes too
// few groups for all compute units. Each part leaves its own result. out(first token, sum(row of the group, token)) is called P times.
template <int P, int C, int Q, int DEEP, class Out> DEV void mul(const MulArgs& a, Out out) {
    LDS f32 part[C][Q * 16][16];
    struct Step { Operand x[P][2]; u32x4 v[Q]; u32 sc[Q]; };
    const int n = tid() & 31, r = n & 15, c = tid() >> 5;
    const int steps = a.K / 32 / C / a.parts, s0 = (gidy() * C + c) * steps, row = gid() * Q * 16 + r;
    const i64 tile = (i64)(row >> 7) * (a.K >> 5) * 128 + (row & 127);
    const f16* x[P];
#pragma unroll
    for (int p = 0; p < P; ++p) x[p] = a.x + (i64)(p * 16 + r < a.T ? p * 16 + r : a.T - 1) * a.K;   // rows past the last token: any numbers do
    auto load = [&](int s, Step& o) {
#pragma unroll
        for (int p = 0; p < P; ++p)
#pragma unroll
            for (int h = 0; h < 2; ++h) o.x[p][h] = *(const Operand*)(x[p] + s * 32 + h * 16);
#pragma unroll
        for (int q = 0; q < Q; ++q) { const i64 at = tile + (i64)s * 128 + q * 16; o.v[q] = ((const u32x4*)a.w)[at]; o.sc[q] = ((const u16*)a.s)[at]; }
    };
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc[P][Q];
#pragma unroll
    for (int p = 0; p < P; ++p)
#pragma unroll
        for (int q = 0; q < Q; ++q) acc[p][q] = none;
    Step line[DEEP + 1];
#pragma unroll
    for (int i = 0; i < DEEP; ++i) load(i < steps ? s0 + i : s0 + steps - 1, line[i]);
#pragma unroll 1
    for (int s = s0; s < s0 + steps; ++s) {
        load(s + DEEP < s0 + steps ? s + DEEP : s0 + steps - 1, line[DEEP]);
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const Operand w0 = of_q4(line[0].v[q], false), w1 = of_q4(line[0].v[q], true);
            const f32 sc = (f32)__builtin_bit_cast(f16, (u16)line[0].sc[q]);
#pragma unroll
            for (int p = 0; p < P; ++p) acc[p][q] += mmul(line[0].x[p][1], w1, mmul(line[0].x[p][0], w0, none)) * sc;
        }
#pragma unroll
        for (int i = 0; i < DEEP; ++i) line[i] = line[i + 1];
    }
#pragma unroll
    for (int p = 0; p < P; ++p) {                          // one after the other: LDS has no room for both
        if (p) barrier();
#pragma unroll
        for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) part[c][q * 16 + r][mm_token(0, n, i)] = acc[p][q][i];
        barrier();
        out(p * 16, [&](int row, int t) {
            f32 v = part[0][row][t];
#pragma unroll
            for (int i = 1; i < C; ++i) v += part[i][row][t];
            return v;
        });
    }
}
// y: [part][ROWS tokens][stride]
template <int P, int C, int Q, int DEEP> DEV void mul_plain(const MulArgs& a) {
    const int row0 = gid() * Q * 16;
    f32* y = a.y + (i64)gidy() * ROWS * a.stride;
    mul<P, C, Q, DEEP>(a, [&](int first, auto sum) {
#pragma unroll
        for (int j = tid(); j < Q * 256; j += C * 32) {
            const int t = first + (j & 15), r = j >> 4;
            const f32 v = sum(r, j & 15);
            if (t < a.T) y[(i64)t * a.stride + row0 + r] = v * a.scale;
        }
    });
}
KERNEL WG(128) void f_mul(MulArgs a) { mul_plain<1, 4, 2, 3>(a); }
KERNEL WG(128) void f_mul2(MulArgs a) { mul_plain<2, 4, 2, 2>(a); }
KERNEL WG(512) void f_wide(MulArgs a) { mul_plain<1, 16, 2, 1>(a); }
KERNEL WG(512) void f_wide2(MulArgs a) { mul_plain<2, 16, 2, 1>(a); }
// Gate and up together: 32 rows of one, 32 of the other, and so on. silu(gate) * up goes on as the next input.
template <int P> DEV void ffn(const MulArgs& a) {
    const int n = tid() & 31, at = gid() * 32 + n;
    mul<P, 16, 4, 1>(a, [&](int first, auto sum) {
        const int t = tid() >> 5;
        const f32 g = sum(n, t), u = sum(32 + n, t);
        if (first + t < a.T) ((f16*)a.y)[(i64)(first + t) * a.stride + at] = (f16)(silu(g) * u * MID);
    });
}
KERNEL WG(512) void f_ffn(MulArgs a) { ffn<1>(a); }
// At most 192 registers, so that 8 waves fit into a SIMD: with 193 only one of these groups, not two, was in a pair of compute units.
KERNEL WG(512) __attribute__((amdgpu_waves_per_eu(8))) void f_ffn2(MulArgs a) { ffn<2>(a); }

// The big model's output matrix, in 8 bits and the tiles of `q8_at`. A wave has 16 rows and reads 128 columns of each, a whole cache line, at
// a time: less than a line and it would be fetched again and again. Each wave begins with other columns, so that they ask different memory.
// Only the rows of the `list` are asked, 16 tokens per entry, and y has them in that order: see `Shortlist` in src/drafter.rs.
struct HeadArgs { const u8* w; const f16* s; const f16* x; f32* y; const u32* list; i32 T; };
KERNEL WG(32) void f_head(HeadArgs a) {
    struct Line { u32x4 v[8]; u32x2 sc; };
    constexpr int STEPS = WIDE / 128;
    const int n = tid(), r = n & 15, row = a.list[gid()] * 16 + r, first = gid() * 7 % STEPS;
    const f16* x = a.x + (i64)(r < a.T ? r : a.T - 1) * WIDE;
    auto load = [&](int i, Line& o) {
        const u64 at = q8_at(row, (i + first) % STEPS * 128, WIDE);
#pragma unroll
        for (int j = 0; j < 8; ++j) o.v[j] = __builtin_nontemporal_load((const u32x4*)(a.w + at) + j);
        o.sc = *(const u32x2*)(a.s + (at >> 5));
    };
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc = none;
    Line now, next;
    load(0, now);
#pragma unroll 1
    for (int i = 0; i < STEPS; ++i) {
        const f16* xp = x + (i + first) % STEPS * 128;     // not read ahead: they are in the cache, and that made it 10% slower
        load(i + 1 < STEPS ? i + 1 : i, next);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const Operand x0 = *(const Operand*)(xp + b * 32), x1 = *(const Operand*)(xp + b * 32 + 16);
            const f32 sc = (f32)__builtin_bit_cast(f16, (u16)(now.sc[b >> 1] >> ((b & 1) * 16)));
            acc += mmul(x1, of_q8(now.v[b * 2 + 1]), mmul(x0, of_q8(now.v[b * 2]), none)) * sc;
        }
        now = next;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int t = mm_token(0, n, i); if (t < a.T) a.y[(i64)t * VOCAB + gid() * 16 + r] = acc[i]; }
}
// Entries `from` .. `to` of the list, from page-locked RAM.
struct ListArgs { u32* list; const u32* host; i32 from, to; };
KERNEL WG(32) void f_list(ListArgs a) { const int i = a.from + gid() * 32 + tid(); if (i < a.to) a.list[i] = a.host[i]; }

// ================================================================ the stream between the layers
// Lane l has the 32 values from l * 32 on. One over the root mean square of all of them.
template <class F> DEV f32 one_over_rms(f32 (&r)[3], F f) {
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) { const f32 v = f(i); s += v * v; }
    s = lane_sum<32>(s);
    if ((tid() & 31) == 0) r[tid() >> 5] = s;
    barrier();
    return rsqrt((r[0] + r[1] + r[2]) * (1.0f / WIDE) + EPS);
}
// The block: h = embeddings, x = norm(h) * wx. The last real token of each conversation comes from the big model's Q8_0 table in RAM, the
// blanks, all alike, from `blank` in VRAM (0: every row is token ids[0], to make `blank` itself).
struct StartArgs { const u8* table; const f32* blank; f32* h; const f32* wx; f16* x; i32 block; u32 ids[2]; };
KERNEL WG(96) void f_start(StartArgs a) {
    LDS f32 r[3];
    const int t = gid(), l = tid();
    f32 v[32];
    if (!a.blank || t % a.block == 0) {
        const u8* b = a.table + ((i64)(t < a.block ? a.ids[0] : a.ids[1]) * LANES + l) * 34;
        const f32 sc = (f32) * (const f16*)b;
#pragma unroll
        for (int i = 0; i < 16; ++i) { const u16 q = ((const u16*)(b + 2))[i]; v[i * 2] = (f32)(i32)(i8)q * sc; v[i * 2 + 1] = (f32)(i32)(i8)(q >> 8) * sc; }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = a.blank[l * 32 + i];
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) a.h[(i64)t * WIDE + l * 32 + i] = v[i];
    if (!a.x) return;
    const f32 k = one_over_rms(r, [&](int i) { return v[i]; });
#pragma unroll
    for (int i = 0; i < 32; ++i) a.x[(i64)t * WIDE + l * 32 + i] = (f16)(v[i] * k * a.wx[l * 32 + i]);
}
// Every token mixed with the ones before it in its block, by columns: o[t] = sum over taps of (dyn[t][tap] + base[tap]) x[t - tap].
// dyn: [token][side][tap][CONVS], base: [side][tap][WIDE].
struct ConvArgs { const f16* x; const f32* dyn; const f32* base; f16* o; i32 block; };
KERNEL WG(96) void f_conv(ConvArgs a) {
    const int t = gid(), at = tid() * 32;
    f32 v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0;
#pragma unroll
    for (int b = 0; b < TAPS; ++b) if (b <= t % a.block) {
        const f32 *dyn = a.dyn + ((i64)t * 2 * TAPS + b) * CONVS + tid() * 2, *base = a.base + b * WIDE + at;
        const f16* x = a.x + (i64)(t - b) * WIDE + at;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] += (dyn[i >> 4] + base[i]) * (f32)x[i];
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) a.o[(i64)t * WIDE + at + i] = (f16)v[i];
}
// h += y mixed in the same way (the other side); x = norm(h) * wx. y may be in parts, see `mul`. Without dyn: x = norm(y) * wx.
// `pack`: only the first GUESSES rows go on, all of them together: the last real token's guesses the first place.
struct TurnArgs { const f32* y; const f32* dyn; const f32* base; f32* h; const f32* wx; f16* x; i32 parts, block, pack; };
KERNEL WG(96) void f_turn(TurnArgs a) {
    LDS f32 r[3];
    const int t = gid(), at = tid() * 32, place = t % a.block;
    f32 h[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) h[i] = a.dyn ? a.h[(i64)t * WIDE + at + i] : 0.0f;
#pragma unroll
    for (int b = 0; b < TAPS; ++b) if (b <= (a.dyn ? place : 0)) {
        f32 y[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) y[i] = 0;
#pragma unroll 1
        for (int p = 0; p < a.parts; ++p)
#pragma unroll
            for (int i = 0; i < 32; ++i) y[i] += a.y[((i64)p * ROWS + t - b) * WIDE + at + i];
        if (a.dyn) {
            const f32 *dyn = a.dyn + ((i64)t * 2 * TAPS + TAPS + b) * CONVS + tid() * 2, *base = a.base + (TAPS + b) * WIDE + at;
#pragma unroll
            for (int i = 0; i < 32; ++i) h[i] += (dyn[i >> 4] + base[i]) * y[i];
        } else
#pragma unroll
            for (int i = 0; i < 32; ++i) h[i] = y[i];
    }
    if (a.dyn)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.h[(i64)t * WIDE + at + i] = h[i];
    const f32 k = one_over_rms(r, [&](int i) { return h[i]; });
    if (a.pack && place >= GUESSES) return;
    const int to = a.pack ? t / a.block * GUESSES + place : t;
#pragma unroll
    for (int i = 0; i < 32; ++i) a.x[(i64)to * WIDE + at + i] = (f16)(h[i] * k * a.wx[at + i]);
}

// ================================================================ attention
// y: [token][stride], `heads` heads of queries (HEADS, or 0: tokens that are only remembered), then keys, then values. Rows 0 .. block - 1
// belong to the first conversation, the next to the second. Keys and values are kept as f16, by position modulo RING:
// k [slot][key head][HD], v [slot / 4][key head][HD][slot % 4]. Pairs (i, i + 64) are turned, unless `turns` is 0.
#define RING (WINDOW + 128)                                // RING in src/drafter.rs; a multiple of 16
struct LookArgs { const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k[2]; f16* v[2]; f16* q; f32* part; f32* dots; f16* x; i32 pos[2], from[2], block, stride, heads; };
KERNEL WG(128) void f_prep(LookArgs a) {
    LDS f32 r[4], v[HD];
    const int g = gid(), t = gidy(), d = tid(), key = g - a.heads, c = t >= a.block, pos = (c ? a.pos[1] : a.pos[0]) + t % a.block, slot = pos % RING;
    const f32* y = a.y + (i64)t * a.stride;
    const f32 x = y[g * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    f32 o = x * rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + EPS) * (key < 0 ? a.wq : a.wk)[d];
    if (a.turns) {
        v[d] = o;
        barrier();
        const double turn = (double)pos * a.turns[d & 63];
        const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
        const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
        o = d >= 64 ? v[d - 64] * sn + o * cs : o * cs - v[d + 64] * sn;
    }
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = (f16)o; return; }
    (c ? a.k[1] : a.k[0])[((i64)slot * DKEYS + key) * HD + d] = (f16)o;
    (c ? a.v[1] : a.v[0])[(((i64)(slot >> 2) * DKEYS + key) * HD + d) * 4 + (slot & 3)] = (f16)y[(g + DKEYS) * HD + d];
}

// A token of the block sees the positions from `from` on that are less than WINDOW behind it, and the whole block, also what comes after
// it. One workgroup per conversation, key head and DSPLIT-th of the keys, one wave per head of queries, with the block's queries as one
// operand; 16 keys at a time, softmax on the fly. What the rings hold outside of that is multiplied too, times a chance of zero: they
// were zeroed at the start, so it is always a number.
#define DSPLIT 16
KERNEL WG(32 * QPER) void f_attn(LookArgs a) {
    const int kh = gid() % DKEYS, sp = gid() / DKEYS, c = gidy(), l = tid(), n = l & 31, r = n & 15, half = n >> 4, head = kh * QPER + (l >> 5);
    const int pos = c ? a.pos[1] : a.pos[0], from = c ? a.from[1] : a.from[0], me = r % a.block, mine = pos + me;
    const int lo = mine - WINDOW + 1 > from ? mine - WINDOW + 1 : from, end = pos + a.block, base = from & ~15;
    const int span = ((end - base + DSPLIT - 1) / DSPLIT + 15) & ~15, k0 = base + sp * span, nk = end < k0 + span ? end : k0 + span;
    const f16 *keys = c ? a.k[1] : a.k[0], *values = c ? a.v[1] : a.v[0];
    const f16* q = a.q + ((i64)(c * a.block + me) * HEADS + head) * HD;
    Operand qo[HD / 16];
    f32x8 acc[HD / 16];
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) { qo[s] = *(const Operand*)(q + s * 16); acc[s] = none; }
    f32 m = -3.4e38f, sum = 0;
#pragma unroll 1
    for (int i0 = k0; i0 < nk; i0 += 16) {
        const int s0 = i0 % RING;                          // RING is a multiple of 16: a step never runs over its end
        const f16* kr = keys + ((i64)(s0 + r) * DKEYS + kh) * HD;
        f32x8 sc = none;
#pragma unroll
        for (int s = 0; s < HD / 16; ++s) sc = mmul(*(const Operand*)(kr + s * 16), qo[s], sc);
        f32 mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int at = i0 + fa_row(n, i); sc[i] = at >= lo && at < end ? sc[i] * 0.08838834764831845f : -3.4e38f; mx = __builtin_fmaxf(mx, sc[i]); }   // 1 / sqrt(HD)
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx), alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16x8 pv;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const f32 p = sc[i] > -3.4e38f ? __ocml_exp_f32(sc[i] - mn) : 0.0f; ps += p; pv[i] = (f16)(p * 16384.0f); }
        sum = sum * alpha + ps + as_f32(swap16(as_u32(ps)));
        m = mn;
        const Operand po = turned(pv);
        f32 al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { const f32 u = lane_f32(alpha, 2 * i), w = lane_f32(alpha, 2 * i + 1); al[i] = half ? w : u; }   // of the query in result place i
#pragma unroll
        for (int s = 0; s < HD / 16; ++s) {
            f16x4 v4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v4[j] = *(const f16x4*)(values + (((i64)((s0 >> 2) + j) * DKEYS + kh) * HD + s * 16 + r) * 4);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][i] *= al[i];
            acc[s] = mmul(po, __builtin_bit_cast(Operand, v4), acc[s]);
        }
    }
    const i64 at = ((i64)(c * DSPLIT + sp) * HEADS + head) * 16;
    if (half == 0) { a.dots[(at + r) * 2] = m; a.dots[(at + r) * 2 + 1] = sum; }
#pragma unroll
    for (int s = 0; s < HD / 16; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.part[(at + fa_row(n, i)) * HD + s * 16 + r] = acc[s][i];
}
KERNEL WG(128) void f_join(LookArgs a) {
    const int h = gid(), t = gidy(), d = tid(), c = t / a.block;
    auto at = [&](int s) { return ((i64)(c * DSPLIT + s) * HEADS + h) * 16 + t % a.block; };
    f32 mx = -3.4e38f, sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < DSPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[at(s) * 2]);
#pragma unroll
    for (int s = 0; s < DSPLIT; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[at(s) * 2] - mx);
        sum += w * a.dots[at(s) * 2 + 1];
        o += w * a.part[at(s) * HD + d];
    }
    a.x[((i64)t * HEADS + h) * HD + d] = (f16)(o * (1.0f / 16384.0f) / sum);
}

// ================================================================ the candidates
// A score and its token as one number: higher scores first, of equal ones the lower token.
DEV u64 key_of(f32 v, u32 id) { const u32 u = as_u32(v); return (u64)(u ^ ((u32)((i32)u >> 31) | 0x80000000u)) << 32 | (u32)~id; }
DEV f32 key_score(u64 k) { const u32 u = (u32)(k >> 32); return as_f32(u & 0x80000000u ? u ^ 0x80000000u : ~u); }
DEV u64 max_of(u64 a, u32 hi, u32 lo) { const u64 b = (u64)hi << 32 | lo; return a > b ? a : b; }
template <int M> DEV u64 max_with(u64 k) { return max_of(k, xmask<M>((u32)(k >> 32)), xmask<M>((u32)k)); }
// The PICKS highest of what the 256 lanes hold, one after the other: store(place, key), called by all lanes.
// Only the lane that had the highest looks for its next one; the other waves skip that.
template <int N, class F> DEV void best(u64 (&r)[2][8], const u64 (&k)[N], F store) {
    u64 cur = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) if (k[i] > cur) cur = k[i];
#pragma unroll 1
    for (int j = 0; j < PICKS; ++j) {
        u64 m = max_with<8>(max_with<4>(max_with<2>(max_with<1>(cur))));
        m = max_of(m, swap16((u32)(m >> 32)), swap16((u32)m));
        if ((tid() & 31) == 0) r[j & 1][tid() >> 5] = m;
        barrier();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[j & 1][i] > m) m = r[j & 1][i];
        store(j, m);
        if (cur == m) {
            u64 next = 0;
#pragma unroll
            for (int i = 0; i < N; ++i) if (k[i] < m && k[i] > next) next = k[i];
            cur = next;
        }
    }
}
// Row t is place t % GUESSES + 1 of conversation t / GUESSES. seg: [row][SEGS][PICKS]; cand, unary: [row][PICKS]; gate: [row][RANK].
// prev, next: RANK numbers of 8 bits per token, then all their scales, one for 32. In RAM. ids: the last real tokens.
// host_*: [row][PICKS] and [row][PICKS of the place before][PICKS].
#define SEGS (VOCAB / 8192)
struct PickArgs { const f32* logits; u64* seg; u32* cand; f32* unary; const f32* gate; const u8* prev; const u8* next; u32* host_ids; f32* host_scores; u32 ids[2]; const u32* list; i32 listed; };
KERNEL WG(256) void f_top(PickArgs a) {
    LDS u64 r[2][8];
    const int g = gid(), t = gidy(), l = tid();
    const f32* v = a.logits + (i64)t * VOCAB + g * 8192;
    u64 k[32];
    // the entries come 16 rows apart, so a lane needs as many as it has numbers
#pragma unroll
    for (int i = 0; i < 32; ++i) { const int at = g * 8192 + i * 256 + l; k[i] = at < a.listed * 16 ? key_of(v[i * 256 + l], a.list[at >> 4] * 16 + (at & 15)) : 0; }
    best(r, k, [&](int j, u64 m) { if (l == 0) a.seg[(t * SEGS + g) * PICKS + j] = m; });
}
KERNEL WG(256) void f_pick(PickArgs a) {
    LDS u64 r[2][8];
    const int t = gid(), l = tid();
    u64 k[SEGS * PICKS / 256];
#pragma unroll
    for (int i = 0; i < SEGS * PICKS / 256; ++i) { const int at = i * 256 + l; k[i] = at < (a.listed + 511) / 512 * PICKS ? a.seg[t * SEGS * PICKS + at] : 0; }
    best(r, k, [&](int j, u64 m) { if (l == 0) { a.cand[t * PICKS + j] = ~(u32)m; a.unary[t * PICKS + j] = CAP * __ocml_tanh_f32(key_score(m) / CAP); } });
}
// One workgroup per place: the rows of its candidates as they are in RAM, those of the place before times the gate.
KERNEL WG(256) void f_score(PickArgs a) {
    alignas(16) LDS f32 m[PICKS][RANK];
    LDS f32 sc[PICKS][RANK / 32];
    LDS u32 w[PICKS][RANK / 4];
    const int t = gid(), l = tid(), row = l >> 3, b = l & 7;      // 32 numbers of a row of each table per lane
    const bool last = t % GUESSES == 0;                    // before this place comes the last real token: one row, not PICKS
    auto fetch = [&](const u8* table, u32 id, u32x4 (&q)[2]) {
        const u32x4* p = (const u32x4*)(table + (i64)id * RANK) + b * 2;
        q[0] = p[0]; q[1] = p[1];
        return (f32)((const f16*)(table + (i64)VOCAB * RANK))[(i64)id * (RANK / 32) + b];
    };
    u32x4 q[2], z[2];
    sc[row][b] = fetch(a.next, a.cand[t * PICKS + row], q);
    f32 zs = 0;
    z[0] = z[1] = (u32x4){0, 0, 0, 0};
    if (!last || row == 0) zs = fetch(a.prev, !last ? a.cand[(t - 1) * PICKS + row] : t ? a.ids[1] : a.ids[0], z);
#pragma unroll
    for (int i = 0; i < 8; ++i) w[row][b * 8 + i] = q[i >> 2][i & 3];
#pragma unroll
    for (int i = 0; i < 32; ++i) m[row][b * 32 + i] = (f32)(i32)(i8)(z[i >> 4][i >> 2 & 3] >> ((i & 3) * 8)) * zs * a.gate[(i64)t * RANK + b * 32 + i];
    barrier();
    // the first place has one row of scores; the others of its block are left as they were, and nobody may read them
#pragma unroll 1
    for (int e = l; e < (last ? PICKS : PICKS * PICKS); e += 256) {
        const int i = last ? 0 : e / PICKS, j = e % PICKS;
        f32 s = a.unary[t * PICKS + j];
#pragma unroll 1
        for (int k = 0; k < RANK / 32; ++k) {
            f32 u = 0;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const u32 v = w[j][k * 8 + c];
                const f32x4 p = *(const f32x4*)&m[i][k * 32 + c * 4];
                u += (f32)(i32)(i8)v * p.x + (f32)(i32)(i8)(v >> 8) * p.y + (f32)(i32)(i8)(v >> 16) * p.z + (f32)((i32)v >> 24) * p.w;
            }
            s += u * sc[j][k];
        }
        a.host_scores[t * PICKS * PICKS + e] = s;
    }
    if (l < PICKS) a.host_ids[t * PICKS + l] = a.cand[t * PICKS + l];
}
struct FlagArgs { u32* flag; u32 v; };
KERNEL WG(1) void f_flag(FlagArgs a) {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.flag, a.v);
}
