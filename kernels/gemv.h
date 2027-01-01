// Weight formats and matrix times vector, for decode.
#pragma once
#include "prelude.h"
#include "block.h"

DEV f32 silu(f32 x) { return x / (1.0f + __ocml_exp_f32(-x)); }
DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + __ocml_exp_f32(-x)); }
DEV f32 softplus(f32 x) { return x <= 20.0f ? __ocml_log1p_f32(__ocml_exp_f32(x)) : x; }
DEV f32 rsqrt(f32 x) { return 1.0f / __builtin_sqrtf(x); }
#ifdef CLAMP
DEV f32 act(f32 x) {                                       // clamped squared ReLU
    if (!(x > 0.0f)) return 0.0f;
    const f32 c = CLAMP * __ocml_tanh_f32(x * (1.0f / CLAMP));
    return c * c;
}
#else
DEV f32 act(f32 x) { return x; }
#endif

// ================================================================ weight formats
enum { Q8, MX4, F16P, MX4C };                             // F16P: plain f16; MX4C: MXFP4 by columns, the experts' second matrix

// MXFP4 block: 16 bytes, byte j = element j (low nibble) and element j + 16 (high nibble).
// 2*|value| as f16 has a zero low byte for all 8 codes, so one v_perm looks up four weights.
DEV u32 mx_hi(u32 codes, u32 signs) {
    return __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) | (signs & 0x80808080u);
}
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
DEV f16x2 pair_lo(u32 h) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, h, 0x010C000Cu)); }
DEV f16x2 pair_hi(u32 h) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, h, 0x030C020Cu)); }
DEV f32 e8m0(u8 e) { return as_f32((u32)e << 23); }        // 2^(e-127); e = 0 reads as 0

// ================================================================ decode GEMV
// LPR lanes work on one row, BPL blocks of 32 weights per lane, NW waves share a row, RW row-steps per wave.
// Each wave keeps its x values in registers for all its rows; the only traffic is the weights.
template <int FMT, int LPR, int BPL, int RW, int NW, bool ACT, class Store>
DEV void gemv(const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    constexpr int PER = 32 / LPR, K = LPR * BPL * 32 * NW;
    constexpr int BB = FMT == Q8 ? 32 : 16;                // bytes per block
    const int lane = tid() & 31, wave = NW > 1 ? tid() >> 5 : 0, sub = lane & (LPR - 1);
    const int blk0 = (wave * LPR + sub) * BPL;
    f32 xr[BPL * 32];
#pragma unroll
    for (int i = 0; i < BPL * 8; ++i) {
        const f32x4 v = ((const f32x4*)(x + blk0 * 32))[i];
        xr[i * 4] = v.x; xr[i * 4 + 1] = v.y; xr[i * 4 + 2] = v.z; xr[i * 4 + 3] = v.w;
    }
    // Not unrolled: each row is then one burst of loads. Unrolled, the scheduler mixes rows and waits after every other
    // load, which cost 40% of the bandwidth.
    LDS f32 part[NW][RW * PER];
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const int row = (group * RW + r) * PER + lane / LPR;
        const u32x4* wp = (const u32x4*)(w + (i64)row * (K / 32 * BB) + blk0 * BB);
        u32x4 wv[BPL * BB / 16];
        f32 sc[BPL];
#pragma unroll
        for (int i = 0; i < BPL * BB / 16; ++i) wv[i] = wp[i];
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            if constexpr (FMT == Q8) sc[b] = (f32)((const f16*)s)[(i64)row * (K / 32) + blk0 + b];
            else sc[b] = 0.5f * e8m0(s[(i64)row * (K / 32) + blk0 + b]);
        }
        f32 acc = 0;
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            f32 d = 0;
            const f32* xb = xr + b * 32;
            if constexpr (FMT == Q8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 q = wv[b * 2 + i / 4][i % 4];
                    d += (f32)(i32)(i8)(q) * xb[i * 4];
                    d += (f32)(i32)(i8)(q >> 8) * xb[i * 4 + 1];
                    d += (f32)(i32)(i8)(q >> 16) * xb[i * 4 + 2];
                    d += (f32)((i32)q >> 24) * xb[i * 4 + 3];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 q = wv[b][i];
                    const u32 lo = mx_hi(q, q << 4), hi = mx_hi(q >> 4, q);
                    const f16x2 a = pair_lo(lo), c = pair_hi(lo), e = pair_lo(hi), f = pair_hi(hi);
                    d += (f32)a.x * xb[i * 4] + (f32)a.y * xb[i * 4 + 1];
                    d += (f32)c.x * xb[i * 4 + 2] + (f32)c.y * xb[i * 4 + 3];
                    d += (f32)e.x * xb[16 + i * 4] + (f32)e.y * xb[17 + i * 4];
                    d += (f32)f.x * xb[18 + i * 4] + (f32)f.y * xb[19 + i * 4];
                }
            }
            acc += d * sc[b];
        }
        acc = lane_sum<LPR>(acc);
        if constexpr (NW > 1) { if (sub == 0) part[wave][r * PER + lane / LPR] = acc; }
        else if (sub == 0 && row < rows) store(row, ACT ? act(acc) : acc);
    }
    if constexpr (NW > 1) {
        barrier();
        if (wave != 0 || sub != 0) return;
#pragma unroll 1
        for (int r = 0; r < RW; ++r) {
            const int row = (group * RW + r) * PER + lane / LPR;
            f32 t = 0;
            for (int v = 0; v < NW; ++v) t += part[v][r * PER + lane / LPR];
            if (row < rows) store(row, ACT ? act(t) : t);
        }
    }
}

// The big model's int8 matrices lie in tiles of 32 rows and 128 columns, 4 KiB, each row a cache line. The scales, an f16 for every 32 numbers,
// have the same order. So a group that works on 32 rows reads whole pages from end to end; with the rows one after the other it touched 32
// places 3 to 12 KB apart at once, and the memory was up to twice as slow. From tile to tile the rows move on by two places: the memory has 24
// channels, which take turns every 256 bytes, and without that the pieces of one row lay in only three of them. Number of a weight:
DEV u64 q8_at(u32 row, u32 col, u32 K) { return (u64)(row / 32 * 32) * K + (col / 128 * 4096 + (row + col / 128 * 2) % 32 * 128 + col % 128); }
// The same for T tokens that share one read of the weights, int8 with an f16 to scale every 32 of a row. NW waves share the columns of a group's
// rows, LPR x 32 each. There are two ways, for few tokens and for many, and both add in the same order, whatever T is, so that a token's result
// does not depend on its neighbours: 32 products one after the other, those sums in pairs of pairs, then the waves' parts.
// `ready` returns when x may be read: the first weights are on their way by then. `after` is called once the results are stored, by the first
// `gemvt_waves` waves of a group.
struct Nothing { DEV_IN void operator()() const {} };
enum { FEW = 4 };                                          // tokens; src/nemochonk/main_card.rs has it too
template <int T, int LPR> constexpr int gemvt_rows() { return T <= FEW ? 128 / LPR : 32; } // per group
template <int T, int LPR, int NW> constexpr int gemvt_waves() { constexpr int n = (gemvt_rows<T, LPR>() * T + 31) / 32; return n < NW ? n : NW; }
// The waves' parts of the sums: one place for all matrices of a launch, for groups need less LDS then.
template <int N> DEV f32* gemvt_parts() { LDS f32 parts[N]; return parts; }

// Few tokens: a lane has 32 columns of a row, and their numbers of all tokens in registers. Many small groups, which is what the memory likes.
template <int T, int LPR, int NW, bool ACT, class Store, class Ready, class After>
DEV void gemvt_few(const u8* w, const u8* s, const f32* x, int group, int rows, Store store, Ready ready, After after) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW;
    auto* part = (f32 (*)[4 * PER][T])gemvt_parts<(NW > 4 ? NW : 4) * 32 * T>();
    const int l = tid(), lane = l & 31, wave = l >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
    const auto now = [&](int r) { return (r + group) & 3; };  // not all groups begin with the same row: other channels
    u32x4 w0, w1; f32 sc;
    const auto fetch = [&](int r) {
        const u64 at = q8_at((group * 4 + now(r)) * PER + lane / LPR, blk * 32, K);
        const u32x4* wp = (const u32x4*)(w + at);
        w0 = __builtin_nontemporal_load(wp); w1 = __builtin_nontemporal_load(wp + 1);   // a pass reads them once: no place for them in the 96 MB cache
        sc = (f32)((const f16*)s)[at / 32];
    };
    fetch(0);
    ready();
    f32 xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = ((const f32x4*)(x + t * K + blk * 32))[i];
            xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        if (r > 0) fetch(r);
        f32 acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u32 q = i < 4 ? w0[i & 3] : w1[i & 3];
            const f32 q0 = (f32)(i32)(i8)q, q1 = (f32)(i32)(i8)(q >> 8), q2 = (f32)(i32)(i8)(q >> 16), q3 = (f32)((i32)q >> 24);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const f32* xb = xr[t] + i * 4;
                acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) { const f32 v = lane_sum<LPR>(acc[t] * sc); if (sub == 0) part[wave][now(r) * PER + lane / LPR][t] = v; }
    }
    barrier();
#pragma unroll
    for (int j = l; j < 4 * PER * T; j += NW * 32) {
        const int t = j % T, q = j / T, row = group * 4 * PER + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (row < rows) store(t, row, ACT ? act(v) : v);
    }
    if (wave < gemvt_waves<T, LPR, NW>()) after();
}
// Many tokens: a lane has a row, 32 in a group. All lanes multiply with the same numbers then, which come from scalar registers: an eighth of the
// reads and fewer cycles, see tools/block.py. The weights come by whole cache lines, one ahead of the one in work.
// No launch may write an x that it has read before: `ready` does not renew what the scalar cache holds.
template <int T, int LPR, int NW, bool ACT, class Store, class Ready, class After>
DEV void gemvt_many(const u8* w, const u8* s, const f32* x, int group, int rows, Store store, Ready ready, After after) {
    constexpr int K = LPR * 32 * NW, LINES = LPR / 4;
    auto* part = (f32 (*)[32][T])gemvt_parts<(NW > 4 ? NW : 4) * 32 * T>();
    const int l = tid(), lane = l & 31;
    const u32 wave = __builtin_amdgcn_readfirstlane(l >> 5), blk = wave * LPR;
    struct Line { u32x32 w; u32x2 s; };
    const auto fetch = [&](u32 i) {
        struct { u32x4 v[8]; } v;
        const u64 at = q8_at(group * 32 + lane, (blk + i * 4) * 32, K);
#pragma unroll
        for (int j = 0; j < 8; ++j) v.v[j] = __builtin_nontemporal_load((const u32x4*)(w + at) + j);
        return Line{__builtin_bit_cast(u32x32, v), *(const u32x2*)(s + at / 16)};
    };
    Line next = fetch(0);
    ready();
    f32 held[4][T], left[T], sum[T], ls = 0;
#pragma unroll 1
    for (u32 i = 0; i < LINES; ++i) {
        const Line now = next;
        if (i + 1 < LINES) next = fetch(i + 1);
#pragma unroll 1
        for (u32 b = 0; b < 4; ++b) {
            f32 v[T];
            Block<T, K>::go(now.w, b * 8, x, (blk + i * 4 + b) * 128, v);
            const f32 sc = (f32)__builtin_bit_cast(f16, (u16)((b < 2 ? now.s.x : now.s.y) >> (b % 2 * 16)));
            if (b % 2 == 0) {
#pragma unroll
                for (int t = 0; t < T; ++t) left[t] = v[t];
                ls = sc;
                continue;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = __builtin_fmaf(left[t], ls, v[t] * sc);
            const u32 p = i * 2 + b / 2;                   // a pair joins the one before it, those two the two before them, and so on
            const auto join = [&](int h) {
#pragma unroll
                for (int t = 0; t < T; ++t) sum[t] += held[h][t];
            };
            const auto hold = [&](int h) {
#pragma unroll
                for (int t = 0; t < T; ++t) held[h][t] = sum[t];
            };
            if (p & 1) {
                join(0);
                if (p & 2) {
                    join(1);
                    if constexpr (LPR > 8) { if (p & 4) { join(2); if constexpr (LPR > 16) { if (p & 8) join(3); else hold(3); } } else hold(2); }
                } else hold(1);
            } else hold(0);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) part[wave][lane][t] = sum[t];
    barrier();
#pragma unroll
    for (int j = l; j < 32 * T; j += NW * 32) {
        const int t = j % T, q = j / T, r = group * 32 + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (r < rows) store(t, r, ACT ? act(v) : v);
    }
    if (wave < gemvt_waves<T, LPR, NW>()) after();
}
template <int T, int LPR, int NW, bool ACT, class Store, class Ready = Nothing, class After = Nothing>
DEV void gemvt(const u8* w, const u8* s, const f32* x, int group, int rows, Store store, Ready ready = {}, After after = {}) {
    if constexpr (T <= FEW) gemvt_few<T, LPR, NW, ACT>(w, s, x, group, rows, store, ready, after);
    else gemvt_many<T, LPR, NW, ACT>(w, s, x, group, rows, store, ready, after);
}
// The router's gate, whose weights are pairs of f16, high parts and low parts * 2^12: 3072 columns, 4 rows per group of three waves.
template <int T, class Store, class Ready, class After>
DEV void gatev(const u8* w, const f32* x, int group, int rows, Store store, Ready ready, After after) {
    constexpr int K = 3072, NW = 3, B = T <= 4 ? T : 4;    // at most two inputs at a time, for few registers; tokens past T are computed from token T - 1 and dropped
    auto* part = (f32 (*)[4][T])gemvt_parts<(NW > 4 ? NW : 4) * 32 * T>();
    const int l = tid(), lane = l & 31, wave = l >> 5, blk = wave * 32 + lane;
    ready();
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
        f32 xr[B][32];
#pragma unroll
        for (int t = 0; t < B; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32x4 v = ((const f32x4*)(x + (t0 + t < T ? t0 + t : T - 1) * K + blk * 32))[i];
                xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
            }
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const i64 at = (i64)(group * 4 + r) * (K / 32) + blk;
            const f16x8* hp = (const f16x8*)(w + at * 64);
            const f16x8* lp = (const f16x8*)(w + (at + (i64)rows * (K / 32)) * 64);
            f16x8 u[4], v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { u[i] = hp[i]; v[i] = lp[i]; }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                f32 hi = 0, lo = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) { hi += (f32)u[i >> 3][i & 7] * xr[t][i]; lo += (f32)v[i >> 3][i & 7] * xr[t][i]; }
                const f32 y = lane_sum<32>(hi + lo * (1.0f / 4096.0f));
                if (lane == 0 && t0 + t < T) part[wave][r][t0 + t] = y;
            }
        }
    }
    barrier();
#pragma unroll
    for (int j = l; j < 4 * T; j += NW * 32) store(j % T, group * 4 + j / T, (part[0][j / T][j % T] + part[1][j / T][j % T]) + part[2][j / T][j % T]);
    if (wave == 0) after();
}
