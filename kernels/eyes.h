// The picture reader's products in f32 on the matrix units, and its attention of all patches to all.
#pragma once
#include "gemm.h"

#define VQ 384                                             // patches that look in one batch
#define VH 16                                              // heads
#define VK 128                                             // a head's numbers
#define VSCALE 0.08838834764831845f

DEV u16 to_bf16(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }
struct VGemmArgs {
    const u16* w; const f32* x; f32* add; f32* y; i32 T, K, N, gelu;
};
// 128 patches x 128 rows of weights. An f32 number goes in as two bf16, 16 bits together, and both parts meet the same weights: those are
// fetched once. Four waves with 4 x 4 blocks each, as for prompts.
KERNEL WG(128) void v_gemm(VGemmArgs a) {
    LDS u32x4 mx[2][4][128];                               // [part][8 columns][patch]
    LDS u32x4 mw[4][128];                                  // [8 columns][row]
    typedef u16 u16x8 __attribute__((ext_vector_type(8)));
    const int l = tid(), wave = l >> 5, r = l & 15, t0 = gid() * 128, r0 = gidy() * 128, tw = (wave & 1) * 64, nw = (wave >> 1) * 64;
    f32x8 c[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < a.K; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32x4 none = {0, 0, 0, 0};
            const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + l < a.T ? t0 + l : a.T - 1) * a.K + k0 + i * 8);
            u16x8 hi, lo;
#pragma unroll
            for (int j = 0; j < 8; ++j) { hi[j] = to_bf16(v[j]); lo[j] = to_bf16(v[j] - as_f32((u32)hi[j] << 16)); }
            mx[0][i][l] = __builtin_bit_cast(u32x4, hi);
            mx[1][i][l] = __builtin_bit_cast(u32x4, lo);
            mw[i][l] = r0 + l < a.N ? *(const u32x4*)(a.w + (i64)(r0 + l) * a.K + k0 + i * 8) : none;
        }
        barrier();
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            struct Two { u32x4 lo, hi; };
            OperandB w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = __builtin_bit_cast(OperandB, (Two{mw[st * 2][nw + i * 16 + r], mw[st * 2 + 1][nw + i * 16 + r]}));
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const OperandB x = __builtin_bit_cast(OperandB, (Two{mx[h][st * 2][tw + j * 16 + r], mx[h][st * 2 + 1][tw + j * 16 + r]}));
#pragma unroll
                    for (int i = 0; i < 4; ++i) c[j][i] = mmul_b(x, w[i], c[j][i]);
                }
        }
        barrier();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int t = t0 + mm_token(tw + j * 16, l & 31, q), row = r0 + nw + i * 16 + r;
                if (t >= a.T || row >= a.N) continue;
                const i64 at = (i64)t * a.N + row;
                f32 v = c[j][i][q];
                if (a.gelu) v *= 0.5f * __ocml_erfc_f32(v * -0.70710678118654752f);
                if (a.add) a.add[at] += v; else a.y[at] = v;
            }
}

// Up to VQ patches from q0 on look at all n, 16 heads. A group has one head, 128 of the patches and one of `splits` parts of the keys, a wave
// 16 patches. Nothing but the result is written down: 16 keys at a time, their scores become weights relative to the best score so far, and
// the values are added up with these. Every number goes in as two f16, a + a' and b + b', without a' * b', which is below what f32
// resolves. q, k [head][patch][VK], v [head][VK][patch], the small parts of all heads behind the large ones.
// dots: [split][patch][head] best score, sum of weights; part: the same places, VK values.
struct VLookArgs { const f16* q; const f16* k; const f16* v; f32* dots; f32* part; f32* o; i32 n, np, q0, cnt, splits; };
KERNEL WG(256) void v_look(VLookArgs a) {
    LDS f16x8 kx[2][2][16][16];                            // [buffer][part][8 numbers][key]
    LDS f16x8 vx[2][2][2][VK];                             // [buffer][part][8 keys][number]
    struct Two { f16x8 lo, hi; };
    const int l = tid(), n = l & 31, r = n & 15, half = n >> 4, h = gid() % VH, t0 = gid() / VH * 128 + (l >> 5) * 16, t = t0 + r;
    const int span = ((a.np + a.splits - 1) / a.splits + 15) & ~15, k0 = gidy() * span, k1 = k0 + span < a.np ? k0 + span : a.np;
    const f16* q = a.q + ((i64)h * a.n + a.q0 + (t < a.cnt ? t : a.cnt - 1)) * VK;
    const f16* k = a.k + (i64)h * a.n * VK + (l >> 4) * 8 + (l & 15) * VK;
    const f16* v = a.v + (i64)(h * VK + (l & 127)) * a.np + (l >> 7) * 8;
    const i64 rest = (i64)a.n * VH * VK, vrest = (i64)a.np * VH * VK;
    Operand qo[2][8];
    f32x8 acc[8];
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 8; ++s) { qo[0][s] = *(const Operand*)(q + s * 16); qo[1][s] = *(const Operand*)(q + rest + s * 16); acc[s] = none; }
    struct Block { f16x8 k[2], v[2]; };
    auto fetch = [&](int i) { return Block{{*(const f16x8*)(k + (i64)i * VK), *(const f16x8*)(k + rest + (i64)i * VK)}, {*(const f16x8*)(v + i), *(const f16x8*)(v + vrest + i)}}; };
    auto put = [&](int b, const Block& x) {
#pragma unroll
        for (int j = 0; j < 2; ++j) { kx[b][j][l >> 4][l & 15] = x.k[j]; vx[b][j][l >> 7][l & 127] = x.v[j]; }
    };
    f32 m = -3.4e38f, sum = 0;
    int b = 0;
    put(0, fetch(k0));
    barrier();
#pragma unroll 1
    for (int i0 = k0; i0 < k1; i0 += 16) {
        const Block next = fetch(i0 + 16 < k1 ? i0 + 16 : i0);  // on its way while this one is worked on
        f32x8 sc = none;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const Operand kh = __builtin_bit_cast(Operand, (Two{kx[b][0][s * 2][r], kx[b][0][s * 2 + 1][r]})), kl = __builtin_bit_cast(Operand, (Two{kx[b][1][s * 2][r], kx[b][1][s * 2 + 1][r]}));
            sc = mmul(kh, qo[0][s], sc);
            sc = mmul(kh, qo[1][s], sc);
            sc = mmul(kl, qo[0][s], sc);
        }
        put(b ^ 1, next);
        f32 mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] = i0 + fa_row(n, i) < a.n ? sc[i] * VSCALE : -3.4e38f; mx = __builtin_fmaxf(mx, sc[i]); }
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx), alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16x8 large, small;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = sc[i] > -3.4e38f ? __ocml_exp_f32(sc[i] - mn) : 0.0f, u = p * 16384.0f;
            ps += p;
            large[i] = (f16)u;
            small[i] = (f16)(u - (f32)large[i]);
        }
        sum = sum * alpha + ps + as_f32(swap16(as_u32(ps)));
        m = mn;
        const Operand ph = turned(large), pl = turned(small);
        f32 al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {                      // of the patch in result place i
            const f32 u = as_f32(__builtin_amdgcn_readlane(as_u32(alpha), 2 * i)), w = as_f32(__builtin_amdgcn_readlane(as_u32(alpha), 2 * i + 1));
            al[i] = half ? w : u;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const Operand vh = __builtin_bit_cast(Operand, (Two{vx[b][0][0][s * 16 + r], vx[b][0][1][s * 16 + r]})), vl = __builtin_bit_cast(Operand, (Two{vx[b][1][0][s * 16 + r], vx[b][1][1][s * 16 + r]}));
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][i] *= al[i];
            acc[s] = mmul(ph, vh, acc[s]);
            acc[s] = mmul(ph, vl, acc[s]);
            acc[s] = mmul(pl, vh, acc[s]);
        }
        barrier();
        b ^= 1;
    }
    const i64 at = (i64)gidy() * VQ;
    if (half == 0 && t < a.cnt) { f32* d = a.dots + ((at + t) * VH + h) * 2; d[0] = m; d[1] = sum; }
#pragma unroll
    for (int i = 0; i < 8; ++i) if (t0 + fa_row(n, i) < a.cnt)
#pragma unroll
        for (int s = 0; s < 8; ++s) a.part[((at + t0 + fa_row(n, i)) * VH + h) * VK + s * 16 + r] = acc[s][i];
}
// Puts the parts together.
KERNEL WG(128) void v_join(VLookArgs a) {
    const int t = gid(), h = gidy(), d = tid();
    auto at = [&](int s) { return ((i64)s * VQ + t) * VH + h; };
    f32 mx = -3.4e38f, sum = 0, o = 0;
    for (int s = 0; s < a.splits; ++s) mx = __builtin_fmaxf(mx, a.dots[at(s) * 2]);
    for (int s = 0; s < a.splits; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[at(s) * 2] - mx);
        sum += w * a.dots[at(s) * 2 + 1];
        o += w * a.part[at(s) * VK + d];
    }
    a.o[(i64)(a.q0 + t) * VH * VK + h * VK + d] = o * (1.0f / 16384.0f) / sum;
}
