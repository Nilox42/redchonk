// RedChonk's GPU kernels for NemoChonk, for two Radeon RX 7900 XTX (gfx1100, wave32).
//
// Decode kernels (d_*, on the helper card h_*) run up to 8 tokens of two chats, FP32 throughout.
// Prefill kernels (p_*) run many tokens with f16 activations on the WMMA matrix units, FP32 sums.
// Attention (a_*) kernels are shared by both; top-k (t_*) and sampling (s_*) are in sample.h, for every model.
#include "prelude.h"

enum {
    H = 3072, STREAMS = 3,
    HEADS = 24, DK = 128, DV = 64, HH = 3,                 // GDP
    GQ = 0, GK = 3072, GV = 12288, GCONV = 16896,          // offsets in the fused GDP projection
    GGATE = 16896, GALPHA = 18432, GBETA = 18456, GDIM = 18528,
    AH = 16, AD = 256, ID = 128, IH = 4,                   // DSA: attention heads/dim, indexer dim/heads
    AQ = 0, AK = 4096, AV = 4352, AIK = 4608, AIW = 4736, ADIM = 4740,
    TOPN = 2048,
    EXPERTS = 512, KX = 10, L = 768, I = 4096,             // MoE
};
#define CLAMP 16.0f
#define ROUTED_SCALE 3.16f

// One expert slot: [W1 nibbles][W1 scales][W2 nibbles][W2 scales]. W2 lies column by column, see nemochonk/experts.rs.
#define W_NIB (4096u * 768u / 2u)
#define W_SCL (4096u * 768u / 32u)
#define SLOT_BYTES (2u * (W_NIB + W_SCL))

#include "gemv.h"
#include "gemm.h"
#include "sample.h"
#include "tiles.h"

#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8)
// From rows one after the other, as they come from the file, to the tiles of `q8_at`: a group per tile, `rows` a multiple of 32.
struct TileArgs { const u8* w; const u8* s; u8* tw; u8* ts; i32 K; };
KERNEL WG(32) void d_tile(TileArgs a) {
    const int tile = gid(), wide = a.K / 128, row = tile / wide * 32 + tid(), col = tile % wide * 128;
    const u64 from = (u64)row * a.K + col, to = q8_at(row, col, a.K);
#pragma unroll
    for (int j = 0; j < 8; ++j) ((u32x4*)(a.tw + to))[j] = ((const u32x4*)(a.w + from))[j];
    *(u32x2*)(a.ts + to / 16) = *(const u32x2*)(a.s + from / 16);
}

struct GemvArgs { const u8* w; const u8* s; const f32* x; f32* y; i32 rows; };   // x [T][columns], y [T][rows]
#define GEMV(name, T, LPR, NW, ACT)                                                                              \
    KERNEL WG(NW * 32) void name##_t##T(GemvArgs a) {                                                            \
        gemvt<T, LPR, NW, ACT>(a.w, a.s, a.x, gid(), a.rows, [&](int t, int r, f32 v) { a.y[(i64)t * a.rows + r] = v; }); \
    }
#define GEMVS(T)                                                                                                 \
    GEMV(d_gemv_768, T, 8, 3, false)                                                                             \
    GEMV(d_gemv_1536, T, 16, 3, false)                                                                           \
    GEMV(d_gemv_3072, T, 32, 3, false)                                                                           \
    GEMV(d_gemv_3072_act, T, 32, 3, true)                                                                        \
    GEMV(d_gemv_4096, T, 32, 4, false)                                                                           \
    GEMV(d_gemv_12288, T, 32, 12, false)
PER_T(GEMVS)

// The scores of the words from the last hidden states. Both cards can share the rows: then the main card sends the states to the helper in the same
// launch, a group for each token, and each card calculates its rows. `out`: where to, in RAM; null: nobody else needs them.
struct State { volatile u32 seq; u32 _[31]; f32 x[H]; };
struct HeadArgs { const u8* w; const u8* s; const f32* x; f32* y; i32 rows, stride; State* out; u32 seq; };
DEV void send_state(const HeadArgs& a, int t) {
    const int l = tid();
    const f32x4* x = (const f32x4*)(a.x + t * H) + l * 8;
    f32x4* to = (f32x4*)a.out[t].x + l * 8;
    f32x4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = x[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) to[i] = v[i];
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (l == 0) host_store(&a.out[t].seq, a.seq);
}
#define HEAD(T)                                                                                                  \
    KERNEL WG(96) void d_head_t##T(HeadArgs a) {                                                                 \
        int g = gid();                                                                                           \
        if (a.out) { if (g < T) { send_state(a, g); return; } g -= T; }                                          \
        gemvt<T, 32, 3, false>(a.w, a.s, a.x, g, a.rows, [&](int t, int r, f32 v) { a.y[(i64)t * a.stride + r] = v; }); \
    }
PER_T(HEAD)
struct HTakeStateArgs { const State* from; f32* x; u32* trouble; u32 seq; };
KERNEL WG(96) void h_state(HTakeStateArgs a) {
    const int l = tid(), t = gid();
    if (l == 0) await(&a.from[t].seq, a.seq, a.trouble, 3);
    barrier();
    const f32x4* x = (const f32x4*)a.from[t].x + l * 8;
    f32x4* to = (f32x4*)(a.x + t * H) + l * 8;
    f32x4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = x[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) to[i] = v[i];
}

// ================================================================ wide residual
// Optionally adds an update to the three streams, then produces one or two normalized reads of them.
template <class F> struct WideArgs {
    f32* st; const F* u1; const F* u2; const f32* n1; F* o1; const f32* n2; F* o2;
    f32 wr[3], rt[3], r1[3], r2[3]; f32 eps;
};
template <class F> DEV void wide(const WideArgs<F>& a) {
    LDS f32 sums[8][2];
    const int l = tid(), t = gid(), wave = l >> 5;
    f32* st = a.st + (i64)t * STREAMS * H;
    f32 m1[12], m2[12], s1 = 0, s2 = 0;
    // All loads first, stores last: the compiler cannot know that the buffers do not overlap, and with stores in between
    // every load waits for the one before it.
    f32 x[12], y[12], z[12], u[12], n1[12], n2[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) { const int h = l + i * 256; x[i] = st[h]; y[i] = st[H + h]; z[i] = st[2 * H + h]; }
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 12; ++i) u[i] = (f32)a.u1[(i64)t * H + l + i * 256];
        if (a.u2)
#pragma unroll
            for (int i = 0; i < 12; ++i) u[i] += (f32)a.u2[(i64)t * H + l + i * 256];
    }
    if (a.o1)
#pragma unroll
        for (int i = 0; i < 12; ++i) n1[i] = a.n1[l + i * 256];
    if (a.o2)
#pragma unroll
        for (int i = 0; i < 12; ++i) n2[i] = a.n2[l + i * 256];
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            x[i] = x[i] * a.rt[0] + a.wr[0] * u[i];
            y[i] = y[i] * a.rt[1] + a.wr[1] * u[i];
            z[i] = z[i] * a.rt[2] + a.wr[2] * u[i];
        }
#pragma unroll
        for (int i = 0; i < 12; ++i) { const int h = l + i * 256; st[h] = x[i]; st[H + h] = y[i]; st[2 * H + h] = z[i]; }
    }
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        m1[i] = x[i] * a.r1[0] + y[i] * a.r1[1] + z[i] * a.r1[2];
        m2[i] = x[i] * a.r2[0] + y[i] * a.r2[1] + z[i] * a.r2[2];
        s1 += m1[i] * m1[i];
        s2 += m2[i] * m2[i];
    }
    if (!a.o1) return;
    s1 = lane_sum<32>(s1);
    s2 = lane_sum<32>(s2);
    if ((l & 31) == 0) { sums[wave][0] = s1; sums[wave][1] = s2; }
    barrier();
    s1 = s2 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s1 += sums[i][0]; s2 += sums[i][1]; }
    s1 = rsqrt(s1 / H + a.eps);
    s2 = rsqrt(s2 / H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        a.o1[(i64)t * H + h] = (F)(m1[i] * s1 * n1[i]);
        if (a.o2) a.o2[(i64)t * H + h] = (F)(m2[i] * s2 * n2[i]);
    }
}
KERNEL WG(256) void d_wide(WideArgs<f32> a) { wide(a); }
KERNEL WG(256) void p_wide(WideArgs<f16> a) { wide(a); }

// Token embedding straight from the page-locked Q8_0 table in host memory (34-byte blocks: f16 scale, 32 x i8).
// ids[t] is the token; decode passes the GPU-side token the sampler just wrote.
// Also begins the pass: the `done` counters of its launches are zero from here on, see "a block's end and the next one's beginning".
#define DONE_WORDS 768
struct EmbedArgs { const u8* table; const u32* ids; f32* st; u32* done; };
KERNEL WG(96) void d_embed(EmbedArgs a) {
    const int t = gid(), b = tid();
    if (t == 0 && a.done)
#pragma unroll
        for (int i = 0; i < DONE_WORDS / 96; ++i) a.done[b + i * 96] = 0;
    const u8* blk = a.table + ((u64)a.ids[t] * 96 + b) * 34;
    const f32 sc = (f32) * (const f16*)blk;
    f32* st = a.st + (i64)t * STREAMS * H + b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u16 q = ((const u16*)(blk + 2))[i];
        const f32 v0 = (f32)(i32)(i8)q * sc, v1 = (f32)(i32)(i8)(q >> 8) * sc;
        st[i * 2] = st[H + i * 2] = st[2 * H + i * 2] = v0;
        st[i * 2 + 1] = st[H + i * 2 + 1] = st[2 * H + i * 2 + 1] = v1;
    }
}

// ================================================================ router
// Gate (FP32 split into f16 hi + f16 lo * 2^12, exact to ~23 bits) and latent down-projection in one launch.
struct RouterArgs { const f16* gate; const u8* dw; const u8* ds; const f32* x; f32* logits; f32* lat; };
enum { GATES = EXPERTS / 4 };                              // groups
template <int T> constexpr int routers() { return GATES + L / gemvt_rows<T, 32>(); }
template <int T, class Ready, class After> DEV void router(const RouterArgs& a, int g, Ready ready, After after) {
    if (g < GATES) gatev<T>((const u8*)a.gate, a.x, g, EXPERTS, [&](int t, int r, f32 v) { a.logits[t * EXPERTS + r] = v; }, ready, after);
    else gemvt<T, 32, 3, false>(a.dw, a.ds, a.x, g - GATES, L, [&](int t, int r, f32 v) { a.lat[t * L + r] = v; }, ready, after);
}

// Top-10 of 512 by sigmoid(logit) + bias; ties go to the lower id. One wave, 16 experts per lane.
DEV void topk10(const f32* logits, const f32* bias, u32* ids, f32* wts) {
    const int lane = tid() & 31;
    f32 key[16], sc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        sc[j] = sigmoid(logits[e]);
        key[j] = sc[j] + bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bk = key[0], bs = sc[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < 16; ++j)
            if (key[j] > bk) { bk = key[j]; bs = sc[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi, u32 os) {
            const f32 o = as_f32(ok);
            if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; bs = as_f32(os); }
        };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi), xmask<1>(as_u32(bs)));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi), xmask<2>(as_u32(bs)));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi), xmask<4>(as_u32(bs)));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi), xmask<8>(as_u32(bs)));
        merge(swap16(as_u32(bk)), swap16(bi), swap16(as_u32(bs)));
        ids[k] = bi;
        wts[k] = bs;
        sum += bs;
        if ((bi & 31) == (u32)lane) key[bi >> 5] = -__builtin_inff();
    }
    const f32 inv = ROUTED_SCALE / sum;
#pragma unroll
    for (int k = 0; k < KX; ++k) wts[k] *= inv;
}

struct WaitArgs { const u32* flag; u32* trouble; u32 seq; u32 who; };
KERNEL WG(1) void d_wait(WaitArgs a) { await(a.flag, a.seq, a.trouble, a.who); }

// What the main card tells the processor and the helper card about one MoE layer of one token (coherent host memory).
// An expert's slot: 0 and up on the main card, -1 the processor computes it, -2 and down on the helper card (slot -2 - v there).
struct Mail { volatile u32 seq; u32 n_cold; u32 n_far; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 lat[L]; };
// The same decision for the expert kernels (device memory).
struct Route { u32 n_cold; u32 n_far; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };

// Picks the experts, looks each one up in the on-GPU residency table, and mails the processor and the helper card their shares.
// One group per token; the mails of one layer lie 4096 bytes apart.
struct RouteArgs { const f32* logits; const f32* bias; const f32* lat; const i32* table; Route* route; u8* mail; u32 seq, batch; };
DEV void route_one(const RouteArgs& a, int t) {
    const int lane = tid();
    const f32* lat = a.lat + t * L;
    Mail* mail = (Mail*)(a.mail + t * 4096);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX];
    topk10(a.logits + t * EXPERTS, a.bias, ids, wts);
    u32 cold = 0, far = 0;
    i32 slots[KX];
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = a.table[ids[k]]; cold += slots[k] == -1; far += slots[k] < -1; }
    if (cold | far) {
        f32 v[L / 32];
#pragma unroll
        for (int i = 0; i < L / 32; ++i) v[i] = lat[lane + i * 32];
#pragma unroll
        for (int i = 0; i < L / 32; ++i) mail->lat[lane + i * 32] = v[i];
    }
    if (lane < KX) {
        u32 id = 0; f32 wt = 0; i32 sl = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == lane) { id = ids[k]; wt = wts[k]; sl = slots[k]; }
        route->ids[lane] = mail->ids[lane] = id;
        route->wts[lane] = mail->wts[lane] = wt;
        route->slots[lane] = mail->slots[lane] = sl;
    }
    if (lane == 0) { route->n_cold = cold; route->n_far = far; mail->n_cold = cold; mail->n_far = far; mail->batch = a.batch; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}

// ================================================================ MoE FFN, decode
struct FfnArgs {                                           // the routed experts on this card
    const u8* arena; const Route* route; const f32* ex; f32* ey;
};
// Rows q * 128 .. + 128 of an expert's second layer, from the columns whose input is not zero: usually one in six. Each of the
// four waves takes a quarter of the columns. Waiting for memory is what takes long here, so 16 columns are fetched at a time (32 were 0.7% slower),
// without a branch in between: the list ends with columns times zero.
DEV void columns(const u8* w, const f32* x, int q, f32* y) {
    constexpr int PART = I / 4;
    LDS f32 val[4][PART + 32]; LDS u16 col[4][PART + 32]; LDS f32 part[4][32][4];
    const int lane = tid() & 31, wave = tid() >> 5;
    const u8* wq = w + q * (I * 64);
    const u8* sq = w + W_NIB + q * (I / 32 * 128);
    int n = 0;
#pragma unroll 1
    for (int i = 0; i < PART; i += 16 * 32) {
        f32 v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = x[wave * PART + i + j * 32 + lane];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 m = __builtin_amdgcn_ballot_w32(v[j] != 0.0f);
            const int at = n + __builtin_amdgcn_mbcnt_lo(m, 0);
            if (v[j] != 0.0f) { val[wave][at] = v[j]; col[wave][at] = (u16)(wave * PART + i + j * 32 + lane); }
            n += __builtin_popcount(m);
        }
    }
    val[wave][n + lane] = 0; col[wave][n + lane] = 0;
    f32 a[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int i = 0; i < n; i += 16) {
        const int idx = i + (lane & 15);
        const u32 cv = (u32)col[wave][idx], xv = as_u32(0.5f * val[wave][idx]);
        u32 b[16], s[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 c = __builtin_amdgcn_readlane(cv, j);
            b[j] = *(const u16*)(wq + c * 64 + (u64)(u32)(lane * 2));
            s[j] = *(const u32*)(sq + (c >> 5) * 128 + (u64)(u32)(lane * 4));
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const f32 v = as_f32(__builtin_amdgcn_readlane(xv, j));
            const u32 d = (b[j] & 0x0F0Fu) | ((b[j] & 0xF0F0u) << 12), h = mx_hi(d, d << 4);
            const f16x2 p0 = pair_lo(h), p1 = pair_hi(h);
            a[0] += (f32)p0.x * (v * e8m0((u8)s[j])); a[1] += (f32)p0.y * (v * e8m0((u8)(s[j] >> 8)));
            a[2] += (f32)p1.x * (v * e8m0((u8)(s[j] >> 16))); a[3] += (f32)p1.y * (v * e8m0((u8)(s[j] >> 24)));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane][j] = a[j];
    barrier();
    if (wave != 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = (part[0][lane][j] + part[1][lane][j]) + (part[2][lane][j] + part[3][lane][j]);
    f32* o = y + q * 128 + lane * 2;
    o[0] = a[0]; o[1] = a[1]; o[64] = a[2]; o[65] = a[3];
}

// ================================================================ GDP (gated delta product), decode
// One workgroup per head does the whole block: conv + SiLU, three Householder-style delta updates of the 64 x 128
// state, the read-out and the gated norm. T tokens run one after another with the state in registers. The state after
// every token goes to its own ring entry, so dropping tokens (a stop, a wrong guess) costs nothing.
#define RING 9
struct GdpArgs {
    const f32* x; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm; f32* out;
    u8* st; u64 c_off, s_off; i32 ring, T; f32 eps;        // st: RING states one after another
};
#define STATE_BYTES (32ull * (GCONV * 3 * 4 + (u64)HEADS * DV * DK * 4))
DEV void gdp(const GdpArgs& a, int h) {
    LDS f32 c[704];                                        // q 128 | k 3 x 128 | v 3 x 64
    LDS f32 o[DV];
    const int l = tid(), wave = l >> 5, lane = l & 31;
    int chan[3]; f32 s0[3], s1[3], s2[3], w[3][4];
    const f32* conv_in = (const f32*)(a.st + a.ring * STATE_BYTES + a.c_off);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = l + j * 256;
        if (i >= 704) break;
        int ch;
        if (i < 128) ch = GQ + h * DK + i;
        else if (i < 512) ch = GK + (((i - 128) >> 7) * HEADS + h) * DK + ((i - 128) & 127);
        else ch = GV + (((i - 512) >> 6) * HEADS + h) * DV + ((i - 512) & 63);
        chan[j] = ch;
        const f32* p = conv_in + ch * 3;
        s0[j] = p[0]; s1[j] = p[1]; s2[j] = p[2];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[j][q] = a.conv[ch * 4 + q];
    }
    const i64 base = ((i64)h * DV + wave * 8) * DK + lane * 4;
    f32x4 s[8];
    const f32* ssm_in = (const f32*)(a.st + a.ring * STATE_BYTES + a.s_off);
#pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = *(const f32x4*)(ssm_in + base + r * DK);
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f32* xt = a.x + (i64)t * GDIM;
        u8* next = a.st + (a.ring + 1 + t) % RING * STATE_BYTES;
        f32* conv_out = (f32*)(next + a.c_off);
        f32* ssm_out = (f32*)(next + a.s_off);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = l + j * 256;
            if (i >= 704) break;
            const f32 x = xt[chan[j]];
            c[i] = silu(s0[j] * w[j][0] + s1[j] * w[j][1] + s2[j] * w[j][2] + x * w[j][3]);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = x;
            f32* d = conv_out + chan[j] * 3;
            d[0] = s0[j]; d[1] = s1[j]; d[2] = x;
        }
        barrier();
        const f32 decay = __ocml_exp_f32(a.a_neg[h] * softplus(xt[GALPHA + h] + a.dt_bias[h]));
#pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay;
#pragma unroll
        for (int u = 0; u < HH; ++u) {
            const f32* kp = c + 128 + u * 128 + lane * 4;
            f32x4 k = {kp[0], kp[1], kp[2], kp[3]};
            k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
            const f32 beta = sigmoid(xt[GBETA + u * HEADS + h]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * ((c[512 + u * 64 + wave * 8 + r] - mem) * beta);
            }
        }
        const f32* qp = c + lane * 4;
        f32x4 q = {qp[0], qp[1], qp[2], qp[3]};
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const f32 y = lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
            if (lane == 0) o[wave * 8 + r] = y;
            *(f32x4*)(ssm_out + base + r * DK) = s[r];
        }
        barrier();
        if (wave == 0) {
            const int d0 = h * DV + lane * 2;
            const f32 g0 = o[lane * 2] * silu(xt[GGATE + d0]), g1 = o[lane * 2 + 1] * silu(xt[GGATE + d0 + 1]);
            const f32 n = rsqrt(lane_sum<32>(g0 * g0 + g1 * g1) / DV + a.eps);
            f32* out = a.out + (i64)t * HEADS * DV;
            out[d0] = g0 * n * a.norm[d0];
            out[d0 + 1] = g1 * n * a.norm[d0 + 1];
        }
    }
}
// Two chats in one launch: the second one's 24 heads follow the first one's.
DEV GdpArgs of(bool b, const GdpArgs& x, const GdpArgs& y) {
    GdpArgs a = x;
    a.x = b ? y.x : x.x; a.out = b ? y.out : x.out; a.st = b ? y.st : x.st; a.ring = b ? y.ring : x.ring; a.T = b ? y.T : x.T;
    return a;
}
struct Gdp2Args { GdpArgs g, h; };
KERNEL WG(256) void d_gdp(Gdp2Args a) { code_ahead<9800, 256>(); gdp(of(gid() >= HEADS, a.g, a.h), gid() % HEADS); }

// 128 tokens x 128 rows per group; shape picked by measurement
KERNEL WG(128) void p_gemm(GemmArgs a) { dense_gemm<Q8, false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act(GemmArgs a) { dense_gemm<Q8, true, 2, 2, 4, 4, 32>(a); }

struct GateArgs { const f16* gate; const f16* x; f32* y; i32 T; };
// Eight waves with 4 x 2 blocks each: two sums of 4 x 4 would not fit into a wave's registers, and what the compiler then keeps in memory
// made this take four times as long.
KERNEL WG(256) void p_gate(GateArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gidy() * 128, r0 = gid() * 128;
    auto xr = [&](int t) { return a.x + (i64)(t0 + t) * H; };
    Acc<4, 2> hi, lo;
    gemm_ahead<F16P, 2, 4, 4, 2, 32>(m, (const u8*)a.gate, 0, H, r0, EXPERTS, a.T - t0, xr, hi);
    gemm_ahead<F16P, 2, 4, 4, 2, 32>(m, (const u8*)(a.gate + EXPERTS * H), 0, H, r0, EXPERTS, a.T - t0, xr, lo);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) hi.c[j][i] += lo.c[j][i] * (1.0f / 4096.0f);
    gemm_out<2>(hi, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * EXPERTS + r0 + r] = v; });
}

struct PRouteArgs { const f32* logits; const f32* bias; u32* ids; f32* wts; };
KERNEL WG(32) void p_route(PRouteArgs a) {
    const int t = gid(), lane = tid();
    u32 ids[KX]; f32 wts[KX];
    topk10(a.logits + (i64)t * EXPERTS, a.bias, ids, wts);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < KX; ++k) { a.ids[t * KX + k] = ids[k]; a.wts[t * KX + k] = wts[k]; }
}

// Routed experts in prefill: up to 64 tokens of one expert per group. task = token * 10 + rank.
// The pointer says that it is one into VRAM: the compiler cannot know, and loads that might be from LDS are slower.
struct Group { const __attribute__((address_space(1))) u8* expert; u32 off; u32 cnt; };
struct ExpertArgs { const Group* groups; const u32* tasks; const f16* lat; f16* inter; f32* part; };
// A group with few tokens calculates only for 16 or 32. The numbers come out the same. (With `else` in place of the returns in the kernels
// the compiler needs more registers than there are.)
template <int P> DEV void expert1(void* lds, const ExpertArgs& a, const Group& g) {
    const int r0 = gid() * 256;
    Acc<P, 4> c;
    gemm<MX4, 1, 4, P, 4, 32>(*(Tile<P * 16, 256, 32>*)lds, (const u8*)g.expert, (const u8*)g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
template <int P> DEV void expert2(void* lds, const ExpertArgs& a, const Group& g) {
    const int r0 = gid() * 256;
    const u8* w = (const u8*)g.expert + W_NIB + W_SCL;
    Acc<P, 4> c;
    gemm<MX4C, 1, 4, P, 4, 64>(*(Tile<P * 16, 256, 64>*)lds, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}
KERNEL WG(128) void p_expert1(ExpertArgs a) {
    LDS Tile<64, 256, 32> m;
    const Group g = a.groups[gidy()];
    if (g.cnt > 32) { expert1<4>(&m, a, g); return; }
    if (g.cnt > 16) { expert1<2>(&m, a, g); return; }
    expert1<1>(&m, a, g);
}
KERNEL WG(128) void p_expert2(ExpertArgs a) {
    LDS Tile<64, 256, 64> m;
    const Group g = a.groups[gidy()];
    if (g.cnt > 32) { expert2<4>(&m, a, g); return; }
    if (g.cnt > 16) { expert2<2>(&m, a, g); return; }
    expert2<1>(&m, a, g);
}

// The same for up to 128 tokens: twice as many share each read and unpacking of the weights. The numbers come out the same.
KERNEL WG(256) void p_expert1_wide(ExpertArgs a) {
    LDS Tile<128, 256, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
    gemm<MX4, 2, 4, 4, 4, 32>(m, (const u8*)g.expert, (const u8*)g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
KERNEL WG(256) void p_expert2_wide(ExpertArgs a) {
    LDS Tile<128, 256, 64> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    const u8* w = (const u8*)g.expert + W_NIB + W_SCL;
    Acc<4, 4> c;
    gemm<MX4C, 2, 4, 4, 4, 64>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}

// on[task]: 1 where `part` holds this card's result, 0 the processor's, 2 the helper's: those two are already summed per token.
struct PMergeArgs { const f32* wts; const u8* on; const f32* part; const f32* cpu; const f32* helper; const f32* norm; f16* out; f32 eps; };
KERNEL WG(256) void p_merge(PMergeArgs a) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5;
    const i64 t = gid();
    f32 v[3] = {0, 0, 0}, s = 0;
    // Only a token that the others did something for has rows to fetch over PCIe.
    u32 who[KX]; bool cold = false, far = false;
#pragma unroll
    for (int k = 0; k < KX; ++k) { who[k] = a.on[t * KX + k]; cold |= who[k] == 0; far |= who[k] == 2; }
    if (cold)
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] = a.cpu[t * L + l + i * 256];
    if (far)
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] += a.helper[t * L + l + i * 256];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = v[i];
#pragma unroll
        for (int k = 0; k < KX; ++k) if (who[k] == 1) x += a.wts[t * KX + k] * a.part[(t * KX + k) * L + r];
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = (f16)(v[i] * s * a.norm[l + i * 256]);
}

// ================================================================ GDP, prefill
struct PGdpArgs {
    const f16* x; f16* c; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm;
    const f32* conv_in; f32* conv_out; const f32* ssm_in; f32* ssm_out; f16* o; i32 T; f32 eps; f16* prep;
};
// Causal 4-tap convolution + SiLU, all tokens in parallel, CONV_T in a group: a token needs the three before it, which are then
// fetched once and not four times. The last token's group writes the new conv state.
#define CONV_T 8
KERNEL WG(256) void p_conv(PGdpArgs a) {
    const int ch = gid() * 256 + tid(), t0 = gidy() * CONV_T;
    f32 w[4], x[CONV_T + 3];                               // x[i]: token t0 - 3 + i
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = a.conv[ch * 4 + i];
#pragma unroll
    for (int i = 0; i < 3; ++i) x[i] = t0 > 0 ? (f32)a.x[(i64)(t0 - 3 + i) * GDIM + ch] : a.conv_in[ch * 3 + i];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) x[3 + i] = (f32)a.x[(i64)(t0 + i < a.T ? t0 + i : a.T - 1) * GDIM + ch];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) {
        const int t = t0 + i;
        const f32 x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        if (t < a.T) a.c[(i64)t * GCONV + ch] = (f16)silu(x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3]);
        if (t == a.T - 1) { f32* d = a.conv_out + ch * 3; d[0] = x1; d[1] = x2; d[2] = x3; }
    }
}
// The recurrence itself: one wave owns 4 of a head's 64 state rows and walks the tokens in order.
KERNEL WG(32) void p_gdp(PGdpArgs a) {
    const int h = gid(), v0 = gidy() * 4, lane = tid();
    const i64 base = ((i64)h * DV + v0) * DK + lane * 4;
    f32x4 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = *(const f32x4*)(a.ssm_in + base + r * DK);
    const f32 an = a.a_neg[h], db = a.dt_bias[h];
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f16* x = a.x + (i64)t * GDIM;
        const f16* c = a.c + (i64)t * GCONV;
        const f32 decay = __ocml_exp_f32(an * softplus((f32)x[GALPHA + h] + db));
#pragma unroll
        for (int r = 0; r < 4; ++r) s[r] *= decay;
#pragma unroll
        for (int u = 0; u < HH; ++u) {
            const f16x4 kr = *(const f16x4*)(c + GK + (u * HEADS + h) * DK + lane * 4);
            const f16x4 vr = *(const f16x4*)(c + GV + (u * HEADS + h) * DV + v0);
            f32x4 k = {(f32)kr.x, (f32)kr.y, (f32)kr.z, (f32)kr.w};
            k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
            const f32 beta = sigmoid((f32)x[GBETA + u * HEADS + h]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * (((f32)vr[r] - mem) * beta);
            }
        }
        const f16x4 qr = *(const f16x4*)(c + GQ + h * DK + lane * 4);
        f32x4 q = {(f32)qr.x, (f32)qr.y, (f32)qr.z, (f32)qr.w};
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f;
        f16x4 y;
#pragma unroll
        for (int r = 0; r < 4; ++r) y[r] = (f16)lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
        if (lane == 0) *(f16x4*)(a.o + ((i64)t * HEADS + h) * DV + v0) = y;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) *(f32x4*)(a.ssm_out + base + r * DK) = s[r];
}
// ---------------------------------------------------------------- the same on the matrix units, 16 tokens (48 updates) at a time
// Update m = 3 * token + u. With g the sum of the log decays from the block's start, S the state before the block (value x key), k and
// q normalized:  A[m][i] = beta_m e^(g_m - g_i) k_m.k_i  (i < m),   P[t][i] = e^(g_t - g_i) q_t.k_i  (i <= 3t + 2),
//   T = (1 + A)^-1 diag(beta),  Y = v - e^g (S k),  updates D = T Y,  outputs = e^g (S q) + (P T) Y,  S' = e^g15 S + (e^(g15 - g) D)^T k
// which is the update by update recurrence written out; as in qwen4.cpp (p_gdn_blocks, p_gdn_scan), where the choices are explained.
// T and P T of all blocks come from p_gdp_blocks: per head in f16 the tiles [T (0,0) (1,0) (1,1) (2,0) (2,1) (2,2), P T 0 1 2][hi, lo]
// [row][column], then in f32 e^g / |k| of the 48 updates, e^g / |q| of the 16 tokens, e^g15. Powers of two keep both halves of
// a number inside f16: state and Y times GS (room up to 1023; the largest seen is 23), T / |k| times GT, P T times GP.
#define GS 64.0f
#define GT 32.0f
#define GP 256.0f
#define GB_HEAD 4768                                       // f16 per head and block; the engine knows this number too
#define GB (HEADS * GB_HEAD)
#define GB_S 4608
KERNEL WG(64) void p_gdp_blocks(PGdpArgs a) {
    LDS f32 A[48][48], P[16][48], nks[48], nqs[16], ga[16], be[48], g[16];
    const int h = gid(), ch = gidy(), l = tid(), n = l & 31, w = l >> 5, r = n & 15, t0 = ch * 16;
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };         // past the end: beta = 0, decay 1, any finite numbers
    f16* out = (f16*)a.prep + (i64)ch * GB + h * GB_HEAD;
    const f16* kr[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) { const int m = p * 16 + r; kr[p] = a.c + (i64)token(t0 + m / 3) * GCONV + GK + (m % 3 * HEADS + h) * DK + fa_col(n, 0); }
    const f16* qr = a.c + (i64)token(t0 + r) * GCONV + GQ + h * DK + fa_col(n, 0);
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    // wave 0: k k tiles (0,0) (1,0) (1,1), q k tiles 0 and 1; wave 1: k k tiles (2,0) (2,1) (2,2), q k tile 2
    f32x8 x0 = zero, x1 = zero, x2 = zero, y0 = zero, y1 = zero;
    f32 n0 = 0, n1 = 0, nq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Operand k0 = *(const Operand*)(kr[0] + j * 16), k1 = *(const Operand*)(kr[1] + j * 16), qo = *(const Operand*)(qr + j * 16);
        if (w == 0) {
            x0 = mmul(k0, k0, x0); x1 = mmul(k1, k0, x1); x2 = mmul(k1, k1, x2);
            y0 = mmul(qo, k0, y0); y1 = mmul(qo, k1, y1);
#pragma unroll
            for (int e = 0; e < FA_OP; ++e) { n0 += (f32)k0[e] * (f32)k0[e]; n1 += (f32)k1[e] * (f32)k1[e]; }
        } else {
            const Operand k2 = *(const Operand*)(kr[2] + j * 16);
            x0 = mmul(k2, k0, x0); x1 = mmul(k2, k1, x1); x2 = mmul(k2, k2, x2);
            y0 = mmul(qo, k2, y0);
#pragma unroll
            for (int e = 0; e < FA_OP; ++e) { n0 += (f32)k2[e] * (f32)k2[e]; nq += (f32)qo[e] * (f32)qo[e]; }
        }
    }
    if (n < 16) {
        nks[(w == 0 ? 0 : 32) + r] = rsqrt(n0 + 1e-6f);
        if (w == 0) nks[16 + r] = rsqrt(n1 + 1e-6f);
        else {
            nqs[r] = rsqrt(nq + 1e-6f) * 0.08838834764831845f;         // 1/sqrt(128)
            const f16* x = a.x + (i64)token(t0 + r) * GDIM;
            ga[r] = t0 + r < a.T ? a.a_neg[h] * softplus((f32)x[GALPHA + h] + a.dt_bias[h]) : 0.0f;
        }
    }
    if (l < 48) be[l] = t0 + l / 3 < a.T ? sigmoid((f32)(a.x + (i64)token(t0 + l / 3) * GDIM)[GBETA + l % 3 * HEADS + h]) : 0.0f;
    barrier();
    if (l < 16) {
        f32 sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) if (i <= l) sum += ga[i];
        g[l] = sum;
    }
    barrier();
    // tile (p, q) of A and tile q of P from the products: component i is row fa_row(n, i), the lane is column r
    auto put_a = [&](int p, int q, f32x8 x) {
        const int i = q * 16 + r;
        const f32 ni = nks[i];
        const f32 gc = g[i / 3];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = p * 16 + fa_row(n, e);
            const f32 gm = g[m / 3];
            A[m][i] = i < m ? be[m] * __ocml_exp_f32(gm - gc) * ni * nks[m] * x[e] : 0.0f;
        }
    };
    auto put_p = [&](int q, f32x8 x) {
        const int i = q * 16 + r;
        const f32 ni = nks[i];
        const f32 gc = g[i / 3];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = fa_row(n, e);
            const f32 gt = g[t];
            P[t][i] = i <= 3 * t + 2 ? __ocml_exp_f32(gt - gc) * ni * nqs[t] * x[e] : 0.0f;
        }
    };
    if (w == 0) { put_a(0, 0, x0); put_a(1, 0, x1); put_a(1, 1, x2); put_p(0, y0); put_p(1, y1); }
    else { put_a(2, 0, x0); put_a(2, 1, x1); put_a(2, 2, x2); put_p(2, y0); }
    barrier();
    f32* s = (f32*)(out + GB_S);
    if (l < 48) {                                          // thread l: column l of T and of P T
        const int q = l >> 4, c = l & 15;
        f32 x[48];
#pragma unroll
        for (int m = 0; m < 48; ++m) {
            f32 v = m == l ? be[l] : 0.0f;
#pragma unroll
            for (int i = 0; i < m; ++i) v -= A[m][i] * x[i];           // x[i] is 0 above the diagonal
            x[m] = v;
            const f32 y = v * __ocml_exp_f32(g[15] - g[m / 3]) * (nks[m] * GT);
            const int p = m >> 4;
            if (q <= p) {
                f16* o = out + (p * (p + 1) / 2 + q) * 512 + (m & 15) * 16 + c;
                const f16 hi = (f16)y;
                o[0] = hi; o[256] = (f16)(y - (f32)hi);
            }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            f32 y = 0;
#pragma unroll
            for (int i = 0; i < 3 * t + 3; ++i) y += P[t][i] * x[i];
            y *= GP;
            f16* o = out + (6 + q) * 512 + t * 16 + c;
            const f16 hi = (f16)y;
            o[0] = hi; o[256] = (f16)(y - (f32)hi);
        }
        s[l] = __ocml_exp_f32(g[l / 3]) * nks[l];
    } else {
        s[l] = __ocml_exp_f32(g[l - 48]) * nqs[l - 48] * GP;
        if (l == 48) s[64] = __ocml_exp_f32(g[15]);
    }
}
// One group: 16 rows (values) of a head's state; each of its 4 waves holds 32 of the 128 columns (keys). The waves add up their shares of
// S k and S q through LDS, three of them work out D and the outputs, then every wave updates its columns. Rows of a.o up to the
// next multiple of 16 tokens are written.
KERNEL WG(128) void p_gdp_scan(PGdpArgs a) {
    LDS f32 ex[4][4][32][8];                               // [wave][S k of updates 0-15, 16-31, 32-47, S q][lane][component]
    LDS f16 kt[4][2][3][256];                              // [wave][16 of its columns][16 updates][key column][update]
    LDS f16 vs[3][256];                                    // [16 updates][update][row]
    LDS f16 ds[3][2][256];                                 // [16 updates][hi, lo][row][update]
    const int h = gid(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, row = gidy() * 16 + r, blocks = (a.T + 15) / 16;
    const bool first = n < 16;                             // both halves of a wave hold the same operands, the first one writes
    const i64 base = ((i64)h * DV + row) * DK + w * 32;
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 s[2];                                            // the state times GS
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) s[j][i] = a.ssm_in[base + j * 16 + fa_row(n, i)] * GS;
    Operand k[3][2], q[2], v[3];
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
    auto fetch = [&](int ch) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int m = p * 16 + r, u = m % 3 * HEADS + h;
            const f16* c = a.c + (i64)token(ch * 16 + m / 3) * GCONV + fa_col(n, 0);
#pragma unroll
            for (int j = 0; j < 2; ++j) k[p][j] = *(const Operand*)(c + GK + u * DK + w * 32 + j * 16);
            if (w == p) v[p] = *(const Operand*)(c + GV + u * DV + gidy() * 16);
        }
        const f16* c = a.c + (i64)token(ch * 16 + r) * GCONV + GQ + h * DK + w * 32 + fa_col(n, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) q[j] = *(const Operand*)(c + j * 16);
    };
    fetch(0);
#pragma unroll 1
    for (int ch = 0; ch < blocks; ++ch) {
        const f16* b = (const f16*)a.prep + (i64)ch * GB + h * GB_HEAD;
        const f32* sc = (const f32*)(b + GB_S);
        const f16* mp = b + r * 16 + fa_col(n, 0);
        auto tile = [&](int i, int lo) { return *(const Operand*)(mp + i * 512 + lo * 256); };
        const f32 decay = sc[64];
        // S k and S q over this wave's columns; keys and values for later
        f32x8 x[3] = {zero, zero, zero}, y = zero;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Operand hi, lo;
            halves(s[j], hi, lo);
#pragma unroll
            for (int p = 0; p < 3; ++p) x[p] += mmul(k[p][j], hi, mmul(k[p][j], lo, zero));
            y += mmul(q[j], hi, mmul(q[j], lo, zero));
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int e = 0; e < 8; ++e) kt[w][j][p][fa_row(n, e) * 16 + r] = fa_own(k[p][j], e);
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            *(f32x8*)ex[w][p][n] = x[p];
            if (w == p && first) *(Operand*)(vs[p] + r * 16 + fa_col(n, 0)) = v[p];
        }
        *(f32x8*)ex[w][3][n] = y;
        barrier();
        auto shares = [&](int p) { return ((*(const f32x8*)ex[0][p][n] + *(const f32x8*)ex[1][p][n]) + *(const f32x8*)ex[2][p][n]) + *(const f32x8*)ex[3][p][n]; };
        if (w < 3) {
            Operand yh[3], yl[3];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                if (w == 0 && p == 2) break;
                f32x8 t = shares(p);
#pragma unroll
                for (int i = 0; i < 8; ++i) { const int m = fa_row(n, i); t[i] = (f32)vs[p][m * 16 + r] * GS - t[i] * sc[p * 16 + m]; }
                halves(t, yh[p], yl[p]);
            }
            // tile `at` times Y's tile p, small parts first
            auto add = [&](int at, int p, f32x8 d) { return mmul(tile(at, 0), yh[p], mmul(tile(at, 0), yl[p], mmul(tile(at, 1), yh[p], d))); };
            auto keep = [&](int p, f32x8 d) {
                Operand hi, lo;
                d *= 1.0f / GT;
                halves(d, hi, lo);
                if (first) { *(Operand*)(ds[p][0] + r * 16 + fa_col(n, 0)) = hi; *(Operand*)(ds[p][1] + r * 16 + fa_col(n, 0)) = lo; }
            };
            if (w == 0) { keep(0, add(0, 0, zero)); keep(1, add(2, 1, add(1, 0, zero))); }
            else if (w == 1) keep(2, add(5, 2, add(4, 1, add(3, 0, zero))));
            else {
                f32x8 o = shares(3);
#pragma unroll
                for (int i = 0; i < 8; ++i) o[i] *= sc[48 + fa_row(n, i)];
                o = add(8, 2, add(7, 1, add(6, 0, o)));
#pragma unroll
                for (int i = 0; i < 8; ++i) a.o[(i64)(ch * 16 + fa_row(n, i)) * (HEADS * DV) + h * DV + row] = (f16)(o[i] * (1.0f / (GS * GP)));
            }
        }
        fetch(ch + 1 < blocks ? ch + 1 : ch);              // their wait overlaps the rest of this block
        barrier();
        Operand dh[3], dl[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) { dh[p] = *(const Operand*)(ds[p][0] + r * 16 + fa_col(n, 0)); dl[p] = *(const Operand*)(ds[p][1] + r * 16 + fa_col(n, 0)); }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            f32x8 u = zero;
#pragma unroll
            for (int p = 0; p < 3; ++p) { const Operand c = *(const Operand*)(kt[w][j][p] + r * 16 + fa_col(n, 0)); u = mmul(c, dh[p], mmul(c, dl[p], u)); }
#pragma unroll
            for (int i = 0; i < 8; ++i) s[j][i] = __builtin_fmaf(s[j][i], decay, u[i]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.ssm_out[base + j * 16 + fa_row(n, i)] = s[j][i] * (1.0f / GS);
}
// The recurrence in f64, rounded once: only for measuring how far the fast kernels are from it (REDCHONK_PROMPT=exact); slow.
// One wave: one row of a head's state. The state is handed on as f32.
KERNEL WG(32) void p_gdp_exact(PGdpArgs a) {
    const int h = gid(), row = gidy(), l = tid();
    const i64 base = ((i64)h * DV + row) * DK + l * 4;
    auto sum = [&](const double* v) {
        LDS double all[32];
        all[l] = v[0] + v[1] + v[2] + v[3];
        barrier();
        double s = 0;
        for (int i = 0; i < 32; ++i) s += all[i];
        barrier();
        return s;
    };
    auto unit = [&](const f16* p, double by, double* v) {
        double q[4];
        for (int i = 0; i < 4; ++i) { v[i] = (double)(f32)p[l * 4 + i]; q[i] = v[i] * v[i]; }
        const double n = by / __builtin_sqrt(sum(q) + 1e-6);
        for (int i = 0; i < 4; ++i) v[i] *= n;
    };
    double s[4], v[4], m[4];
    for (int i = 0; i < 4; ++i) s[i] = a.ssm_in[base + i];
    for (int t = 0; t < a.T; ++t) {
        const f16* x = a.x + (i64)t * GDIM;
        const f16* c = a.c + (i64)t * GCONV;
        const double z = (double)(f32)x[GALPHA + h] + (double)a.dt_bias[h];
        // ln(1 + e^z) through its slope at the f32 value: exact enough without a log in f64
        const f32 y0 = softplus((f32)z);
        const double ey = __ocml_exp_f64((double)y0), sp = (double)y0 + (1.0 + __ocml_exp_f64(z) - ey) / ey;
        const double decay = __ocml_exp_f64((double)a.a_neg[h] * sp);
        for (int i = 0; i < 4; ++i) s[i] *= decay;
        for (int u = 0; u < HH; ++u) {
            unit(c + GK + (u * HEADS + h) * DK, 1.0, v);
            const double beta = 1.0 / (1.0 + __ocml_exp_f64(-(double)(f32)x[GBETA + u * HEADS + h]));
            for (int i = 0; i < 4; ++i) m[i] = s[i] * v[i];
            const double d = ((double)(f32)c[GV + (u * HEADS + h) * DV + row] - sum(m)) * beta;
            for (int i = 0; i < 4; ++i) s[i] += v[i] * d;
        }
        unit(c + GQ + h * DK, 0.08838834764831844055, v);
        for (int i = 0; i < 4; ++i) m[i] = s[i] * v[i];
        const double o = sum(m);
        if (l == 0) a.o[((i64)t * HEADS + h) * DV + row] = (f16)o;
    }
    for (int i = 0; i < 4; ++i) a.ssm_out[base + i] = (f32)s[i];
}
// Gated per-head norm, in place on o.
KERNEL WG(32) void p_gdp_norm(PGdpArgs a) {
    const int h = gid(), t = gidy(), lane = tid(), d0 = h * DV + lane * 2;
    const f16* x = a.x + (i64)t * GDIM + GGATE + d0;
    f16* o = a.o + (i64)t * HEADS * DV + d0;
    const f32 g0 = (f32)o[0] * silu((f32)x[0]), g1 = (f32)o[1] * silu((f32)x[1]);
    const f32 n = rsqrt(lane_sum<32>(g0 * g0 + g1 * g1) / DV + a.eps);
    o[0] = (f16)(g0 * n * a.norm[d0]);
    o[1] = (f16)(g1 * n * a.norm[d0 + 1]);
}

// ================================================================ DSA attention
// KV lives in the expert arena in blocks of 4096 positions; each block holds, for each of the 8 attention layers, K (256 x f16),
// V (256 x f16) and the indexer key (128 x f16) per position. Where a chat's blocks are, the lowest bits of its address say:
// 0: they grow downwards from there, the arena's top; 1: upwards, from its bottom; 2: anywhere, and there is a table of their addresses.
#define KV_POS 4096u
#define KV_LAYER (KV_POS * (2u * 2u * AD + 2u * ID))
#define KV_BLOCK (8ull * KV_LAYER)
// Loops over positions are there twice, once for each kind (`IN`): a question in every round made reading 0.5 to 1% slower.
enum Lie { ENDS, BLOCKS, EITHER };
DEV bool in_blocks(const u8* end) { return (u64)end & 2; }
template <Lie IN = EITHER> DEV f16* kv_block(u8* end, int layer, u32 pos) {
    const u64 b = pos / KV_POS, up = (u64)end & 1;
    u64 at;
    // nobody writes the table while a kernel reads it: `d_table` does, in a launch of its own. So it may come through the scalar cache.
    if (IN == BLOCKS || (IN == EITHER && in_blocks(end))) at = ((const __attribute__((address_space(4))) u64*)((u64)end - 2))[b];
    else at = (u64)end - up + (up ? b * KV_BLOCK : 0 - (b + 1) * KV_BLOCK);
    return (f16*)(at + (u64)layer * KV_LAYER);
}
template <Lie IN = EITHER> DEV f16* kv_k(u8* end, int layer, u32 pos) { return kv_block<IN>(end, layer, pos) + (pos % KV_POS) * AD; }
template <Lie IN = EITHER> DEV f16* kv_v(u8* end, int layer, u32 pos) { return kv_block<IN>(end, layer, pos) + KV_POS * AD + (pos % KV_POS) * AD; }
DEV f16* kv_i(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * 2 * AD + (pos % KV_POS) * ID; }
struct AttnArgs {
    const void* x;                                         // fused projection, or the block input for a_idxq
    u8* kv; f32* q; f32* iw; const f32* nw; const f32* nb; void* y;
    f32* score; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;             // pos = position of the first token of this batch
};
DEV int keys_of(const AttnArgs& a, int t) { const int n = a.pos + t + 1; return n < TOPN ? n : TOPN; }

// Splits the fused projection: scaled queries out, K / V / layer-normed indexer key into the cache.
template <class F> DEV void attn_prep(const AttnArgs& a, int t) {
    LDS f32 sums[8][2];
    const int l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) a.q[(i64)t * AH * AD + l + i * 256] = (f32)x[AQ + l + i * 256] * (1.0f / 16.0f);
    kv_k(a.kv, a.layer, pos)[l] = (f16)x[AK + l];
    kv_v(a.kv, a.layer, pos)[l] = (f16)x[AV + l];
    if (l < IH) a.iw[t * IH + l] = (f32)x[AIW + l] * 0.044194173824159216f; // 1/sqrt(4 * 128)
    const f32 v = l < ID ? (f32)x[AIK + l] : 0.0f;
    const f32 s = lane_sum<32>(v), q = lane_sum<32>(v * v);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    if (l >= ID) return;
    const f32 mean = (sums[0][0] + sums[1][0] + sums[2][0] + sums[3][0]) / ID;
    const f32 var = (sums[0][1] + sums[1][1] + sums[2][1] + sums[3][1]) / ID - mean * mean;
    kv_i(a.kv, a.layer, pos)[l] = (f16)((v - mean) * rsqrt((var > 0 ? var : 0) + a.eps) * a.nw[l] + a.nb[l]);
}
// Decode: the tokens of two chats in one launch. The first n0 are the first chat's; `b` counts from its own first token on.
struct Attn2Args { AttnArgs a, b; i32 n0; };
struct Turn { AttnArgs a; int t; };
DEV Turn turn(const Attn2Args& x, int t) {
    const bool b = t >= x.n0;
    Turn r = {x.a, b ? t - x.n0 : t};
#define EACH(f) r.a.f = b ? x.b.f : x.a.f;
    EACH(x) EACH(kv) EACH(q) EACH(iw) EACH(y) EACH(score) EACH(list) EACH(dots) EACH(part) EACH(pos) EACH(T) EACH(stride)
#undef EACH
    return r;
}
KERNEL WG(256) void d_attn_prep(Attn2Args x) { const Turn r = turn(x, gid()); attn_prep<f32>(r.a, r.t); }

// The experts are chosen before the block's mixer runs, and their first layers need nothing from it. So they go into those of
// its launches that would leave most of the GPU idle: GDP (24 groups) and the attention's preparation (one per token).
// Groups from `first` on, every wave with 64 rows of its own.
template <int T> DEV void beside(const FfnArgs& a, int first) {
    const int unit = (gid() - first) * 8 + (tid() >> 5), e = unit / 64, t = e / KX, k = e % KX;
    if (t >= T) return;
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 16, 1, true>(p, p + W_NIB, a.ex + t * L, unit % 64, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
}
struct GdpBesideArgs { GdpArgs g, h; FfnArgs f; i32 heads; };  // heads: 24, or 48 for two chats
struct PrepBesideArgs { Attn2Args a; FfnArgs f; };
#define BESIDE(T)                                                                                                       \
    KERNEL WG(256) void d_gdp_beside_t##T(GdpBesideArgs a) {                                                             \
        code_ahead<13600, 256>(a.heads);                                                                                  \
        if ((int)gid() < a.heads) gdp(of(gid() >= HEADS, a.g, a.h), gid() % HEADS); else beside<T>(a.f, a.heads);        \
    }                                                                                                                    \
    KERNEL WG(256) void d_prep_beside_t##T(PrepBesideArgs a) {                                                           \
        if (gid() < T) { const Turn r = turn(a.a, gid()); attn_prep<f32>(r.a, r.t); } else beside<T>(a.f, T);            \
    }
PER_T(BESIDE)

// ---- two things at once ----
// Every launch waits for the one before, which costs some 3 us and leaves the GPU half idle at both ends. What the experts of a block need
// and what its mixer needs are apart from each other until the end of the block, so they share launches: 8 for a block instead of 11.
// First comes, in the same launch, what others wait for.
#define STORE(a) [&](int t, int r, f32 v) { (a).y[(i64)t * (a).rows + r] = v; }
struct OutFfn2Args { FfnArgs f; GemvArgs o; };                 // the experts' second layers; the mixer's output
template <int T, int LPR, int NW> DEV void out_ffn2(const OutFfn2Args& a) {
    const int g = gid(), e = g / 6, t = e / KX, k = e % KX;
    if (t >= T) {
        if (tid() >= NW * 32) { barrier(); return; }
        gemvt<T, LPR, NW, false>(a.o.w, a.o.s, a.o.x, g - T * KX * 6, a.o.rows, STORE(a.o));
        return;
    }
    const i32 slot = a.f.route[t].slots[k];
    if (slot < 0) return;
    columns(a.f.arena + (u64)slot * SLOT_BYTES + W_NIB + W_SCL, a.f.ex + e * I, g % 6, a.f.ey + e * L);
}
#define TOGETHER(T)                                                                                                      \
    KERNEL WG(128) void d_out1536_ffn2_t##T(OutFfn2Args a) { code_ahead<8000 + T * 290, 128>(); out_ffn2<T, 16, 3>(a); } \
    KERNEL WG(128) void d_out4096_ffn2_t##T(OutFfn2Args a) { code_ahead<8000 + T * 290, 128>(); out_ffn2<T, 32, 4>(a); }
PER_T(TOGETHER)

// ---- a block's end and the next one's beginning ----
// One launch for everything between two mixers. A launch waits until the one before is through, and then the memory idles until the first
// groups have their numbers; here the groups of the next step already hold weights when the last results they wait for arrive.
// The steps follow each other in the order of the groups. The card starts groups in that order, so whatever a group waits for is running
// or done: nobody waits for a group that finds no room. Each step has a counter of the waves that are through, in VRAM.
DEV void tell(u32* done) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if ((tid() & 31) == 0) __scoped_atomic_fetch_add(done, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
// Not endless either, see `await`. Who gives up lets the others go as well.
DEV void hear(u32* done, u32 n, volatile u32* trouble) {
    if ((tid() & 31) == 0) {
        u64 t0 = 0;
#pragma unroll 1
        for (u32 k = 1; __scoped_atomic_load_n(done, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < n; ++k) {
            __builtin_amdgcn_s_sleep(1);
            if (k % 1024) continue;
            const u64 now = __builtin_readsteadycounter();
            if (!t0) t0 = now;
            if (now - t0 > 200000000ull) { host_store(trouble, 4); __scoped_atomic_store_n(done, 1u << 30, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); break; }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}
// `wide` in groups of 128: a wave does the work of two, so that every sum is added up in the same order.
DEV void wide128(const WideArgs<f32>& a, int t) {
    LDS f32 sums[8][2];
    const int l = tid(), lane = l & 31, wave = l >> 5;
    f32* st = a.st + (i64)t * STREAMS * H;
    const auto place = [&](int i) { return (wave + i / 12 * 4) * 32 + lane + i % 12 * 256; };
    f32 x[24], y[24], z[24], u[24], n1[24], n2[24], m1[24], m2[24];
#pragma unroll
    for (int i = 0; i < 24; ++i) { const int h = place(i); x[i] = st[h]; y[i] = st[H + h]; z[i] = st[2 * H + h]; }
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 24; ++i) u[i] = a.u1[(i64)t * H + place(i)];
        if (a.u2)
#pragma unroll
            for (int i = 0; i < 24; ++i) u[i] += a.u2[(i64)t * H + place(i)];
    }
#pragma unroll
    for (int i = 0; i < 24; ++i) n1[i] = a.n1[place(i)];
    if (a.o2)
#pragma unroll
        for (int i = 0; i < 24; ++i) n2[i] = a.n2[place(i)];
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 24; ++i) {
            x[i] = x[i] * a.rt[0] + a.wr[0] * u[i];
            y[i] = y[i] * a.rt[1] + a.wr[1] * u[i];
            z[i] = z[i] * a.rt[2] + a.wr[2] * u[i];
        }
#pragma unroll
        for (int i = 0; i < 24; ++i) { const int h = place(i); st[h] = x[i]; st[H + h] = y[i]; st[2 * H + h] = z[i]; }
    }
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        f32 s1 = 0, s2 = 0;
#pragma unroll
        for (int i = o * 12; i < o * 12 + 12; ++i) {
            m1[i] = x[i] * a.r1[0] + y[i] * a.r1[1] + z[i] * a.r1[2];
            m2[i] = x[i] * a.r2[0] + y[i] * a.r2[1] + z[i] * a.r2[2];
            s1 += m1[i] * m1[i];
            s2 += m2[i] * m2[i];
        }
        s1 = lane_sum<32>(s1);
        s2 = lane_sum<32>(s2);
        if (lane == 0) { sums[wave + o * 4][0] = s1; sums[wave + o * 4][1] = s2; }
    }
    barrier();
    f32 s1 = 0, s2 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s1 += sums[i][0]; s2 += sums[i][1]; }
    s1 = rsqrt(s1 / H + a.eps);
    s2 = rsqrt(s2 / H + a.eps);
#pragma unroll
    for (int i = 0; i < 24; ++i) a.o1[(i64)t * H + place(i)] = m1[i] * s1 * n1[i];
    if (a.o2)
#pragma unroll
        for (int i = 0; i < 24; ++i) a.o2[(i64)t * H + place(i)] = m2[i] * s2 * n2[i];
}
// Sums the experts in rank order (no atomics: the same result every run): the processor's sum, the helper's, then this card's experts.
// This is where the main card waits for the other two. The helper has a flag for every token, 64 bytes apart.
struct MergeArgs { const Route* route; const f32* part; const volatile u32* cold; const f32* cpu; const volatile u32* far; const f32* helper; const f32* norm; f32* out; u32* trouble; u32 seq; f32 eps; };
DEV void merge(const MergeArgs& a, int t) {
    LDS f32 sums[8];
    const int l = tid(), lane = l & 31, wave = l >> 5;
    const Route* route = a.route + t;
    const f32* part = a.part + t * KX * L;
    const auto place = [&](int i) { return (wave + i / 3 * 4) * 32 + lane + i % 3 * 256; };
    const bool cold = route->n_cold != 0, far = route->n_far != 0;
    f32 x[6], v[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = 0;
    if (cold | far) {
        if (l == 0) {
            if (cold) await(a.cold, a.seq, a.trouble, 1);
            if (far) await(a.far + t * 16, a.seq, a.trouble, 2);
        }
        barrier();
#pragma unroll
        for (int i = 0; i < 6; ++i) v[i] = a.helper[t * L + place(i)];
        if (cold)
#pragma unroll
            for (int i = 0; i < 6; ++i) x[i] = a.cpu[t * L + place(i)];
        if (far)
#pragma unroll
            for (int i = 0; i < 6; ++i) x[i] += v[i];
    }
#pragma unroll
    for (int k = 0; k < KX; ++k)
        if (route->slots[k] >= 0) {
#pragma unroll
            for (int i = 0; i < 6; ++i) x[i] += route->wts[k] * part[k * L + place(i)];
        }
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        f32 s = 0;
#pragma unroll
        for (int i = o * 3; i < o * 3 + 3; ++i) s += x[i] * x[i];
        s = lane_sum<32>(s);
        if (lane == 0) sums[wave + o * 4] = s;
    }
    barrier();
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 6; ++i) a.out[t * L + place(i)] = x[i] * s * a.norm[place(i)];
}
struct BetweenArgs {
    u32* done; i32 moe, next;                              // next: 0 nothing, 1 a projection, 2 the router as well
    WideArgs<f32> w1; MergeArgs m; GemvArgs s1, s2, up;    // with moe: the mixer's output to the streams, the experts' sum, the common expert
    WideArgs<f32> w2;                                      // the block's last output to the streams, what the next one reads
    RouterArgs r; RouteArgs c; GemvArgs p;
};
template <int T> DEV void between(const BetweenArgs& a) {
    enum { WIDE1, SUM, FIRST, SECOND, WIDE2, ROUTER };
    constexpr int R = gemvt_rows<T, 32>(), UP = gemvt_rows<T, 8>(); // rows per group
    volatile u32* const trouble = a.m.trouble;
    const bool idle = tid() >= 96;                         // most steps need three waves
    int g = gid();
    if (a.moe) {
        if (g < T) { wide128(a.w1, g); tell(a.done + WIDE1); return; }
        if ((g -= T) < T) { merge(a.m, g); tell(a.done + SUM); return; }
        if ((g -= T) < I / R) {
            if (idle) { barrier(); return; }
            gemvt<T, 32, 3, true>(a.s1.w, a.s1.s, a.s1.x, g, I, STORE(a.s1), [&] { hear(a.done + WIDE1, 4 * T, trouble); }, [&] { tell(a.done + FIRST); });
            return;
        }
        if ((g -= I / R) < H / R) {
            gemvt<T, 32, 4, false>(a.s2.w, a.s2.s, a.s2.x, g, H, STORE(a.s2), [&] { hear(a.done + FIRST, I / R * gemvt_waves<T, 32, 3>(), trouble); }, [&] { tell(a.done + SECOND); });
            return;
        }
        if ((g -= H / R) < H / UP) {
            if (idle) { barrier(); return; }
            gemvt<T, 8, 3, false>(a.up.w, a.up.s, a.up.x, g, H, STORE(a.up), [&] { hear(a.done + SUM, 4 * T, trouble); }, [&] { tell(a.done + SECOND); });
            return;
        }
        g -= H / UP;
    }
    if (g < T) {
        if (a.moe) hear(a.done + SECOND, H / R * gemvt_waves<T, 32, 4>() + H / UP * gemvt_waves<T, 8, 3>(), trouble);
        wide128(a.w2, g);
        tell(a.done + WIDE2);
        return;
    }
    g -= T;
    const auto ready = [&] { hear(a.done + WIDE2, 4 * T, trouble); };
    if (a.next == 2) {
        if (g < routers<T>()) {
            if (idle) { barrier(); return; }
            router<T>(a.r, g, ready, [&] { tell(a.done + ROUTER); });
            return;
        }
        if ((g -= routers<T>()) < T) {
            if (tid() >= 32) { barrier(); return; }
            hear(a.done + ROUTER, GATES + L / R * gemvt_waves<T, 32, 3>(), trouble);
            route_one(a.c, g);
            return;
        }
        g -= T;
    }
    if (idle) { barrier(); return; }
    gemvt<T, 32, 3, false>(a.p.w, a.p.s, a.p.x, g, a.p.rows, STORE(a.p), ready);
}
#define BETWEEN(T) KERNEL WG(128) void d_between_t##T(BetweenArgs a) { code_ahead<36000 + T * 1900, 128>(2 * T); between<T>(a); }
PER_T(BETWEEN)
KERNEL WG(256) void p_attn_prep(AttnArgs a) { attn_prep<f16>(a, gid()); }

// LayerNorm of the block input for the indexer query.
template <class F> DEV void idx_norm(const AttnArgs& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const F* x = (const F*)a.x + (i64)t * H;
    f32 s = 0, q = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) { const f32 v = (f32)x[l + i * 256]; s += v; q += v * v; }
    s = lane_sum<32>(s); q = lane_sum<32>(q);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    s = q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s += sums[i][0]; q += sums[i][1]; }
    const f32 mean = s / H, var = q / H - mean * mean, inv = rsqrt((var > 0 ? var : 0) + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        ((F*)a.y)[(i64)t * H + h] = (F)(((f32)x[h] - mean) * inv * a.nw[h] + a.nb[h]);
    }
}
KERNEL WG(256) void d_idx_norm(AttnArgs a) { idx_norm<f32>(a); }
KERNEL WG(256) void p_idx_norm(AttnArgs a) { idx_norm<f16>(a); }

// Indexer score of 128 keys for one token: sum over 4 heads of weight * max(0, q . k). x = indexer queries [T][512].
template <class F> DEV void idx_score(const AttnArgs& a) {
    const int t = gidy(), lane = tid(), sub = lane & 7, n = a.pos + t + 1;
    const int j0 = gid() * 128;
    if (j0 >= n) return;
    const F* qp = (const F*)a.x + (i64)t * IH * ID;
    f32 q[IH][16], w[IH];
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        w[h] = a.iw[t * IH + h];
#pragma unroll
        for (int i = 0; i < 16; ++i) q[h][i] = (f32)qp[h * ID + sub * 16 + i];
    }
    const f16* base = kv_i(a.kv, a.layer, j0);             // 128 keys never cross a 4096 block
#pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        const int j = r * 4 + (lane >> 3);
        const f16x8* kp = (const f16x8*)(base + j * ID + sub * 16);
        const f16x8 k0 = kp[0], k1 = kp[1];
        f32 tot = 0;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += q[h][i] * (f32)k0[i] + q[h][8 + i] * (f32)k1[i];
            d = lane_sum<8>(d);
            tot += w[h] * (d > 0 ? d : 0);
        }
        if (sub == 0 && j0 + j < n) a.score[(i64)t * a.stride + j0 + j] = tot;
    }
}
// Writing: T consecutive tokens share one read of the keys. Half a wave has 8 columns of a key in each lane. The sums over its lanes are made for
// four keys at once: in each of the first two steps a lane goes on with half of them, and then lanes 4 * i to 4 * i + 3 have key i. They are the
// same additions in the same order as for one key alone. Only lanes 4 and 8 apart can do that without more instructions, because a DPP mask
// stands for four lanes in a row: so they have the neighbouring columns. `dots`: the largest score of every 16 positions, for `best_row`.
// AHEAD: the next keys are fetched while these are multiplied. PASSING: they get no place in the 96 MB cache.
constexpr bool AHEAD = true, PASSING = true;
// In lanes without the bit MASK: a + that of the lane which differs in this bit; in the others the same with b.
#define HALVE(MASK, WITHOUT, WITH)                                                                                                       \
    DEV f32 halve##MASK(f32 a, f32 b) {                                                                                                  \
        f32 r;                                                                                                                           \
        asm("v_add_f32_dpp %0, %1, %1 row_xmask:" #MASK " row_mask:0xf bank_mask:" #WITHOUT "\n\t"                                      \
            "v_add_f32_dpp %0, %2, %2 row_xmask:" #MASK " row_mask:0xf bank_mask:" #WITH : "=&v"(r) : "v"(a), "v"(b));                   \
        return r;                                                                                                                        \
    }
HALVE(4, 0x5, 0xa)
HALVE(8, 0x3, 0xc)
template <int T> DEV void idx_scores(const AttnArgs& a) {
    const int lane = tid(), sub = (lane >> 2 & 3) | (lane & 3) << 2, j0 = gid() * a.chunk, lines = (a.stride + 15) >> 4; // sub: which columns
    constexpr int B = T <= 5 ? T : T == 6 ? 3 : 4;         // more than 5 do not fit into the registers: the keys are read twice then
    struct Four { f16x8 k[4]; };
    const f16* base = kv_i(a.kv, a.layer, j0);             // a power of two never crosses a 4096 block
    const auto fetch = [&](int r) __attribute__((always_inline)) {
        Four x;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const f16x8* p = (const f16x8*)(base + ((r + i) * 2 + (lane >> 4)) * ID + sub * 8);
            x.k[i] = PASSING ? __builtin_nontemporal_load(p) : *p;
        }
        return x;
    };
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
    Four next = fetch(0);
    f32 q[B][IH][8], w[B][IH], top[B];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const int tt = t0 + t < T ? t0 + t : T - 1;
            w[t][h] = a.iw[tt * IH + h];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[t][h][i] = ((const f32*)a.x)[(tt * IH + h) * ID + sub * 8 + i];
        }
#pragma unroll 2
    for (int r = 0; r < a.chunk / 2; r += 4) {             // 8 keys; 16 positions are a line
        Four now = next;
        if (AHEAD) { if (r + 4 < a.chunk / 2) next = fetch(r + 4); }
        else if (r) now = fetch(r);
        const int j = j0 + (r + (lane >> 2 & 3)) * 2 + (lane >> 4);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            f32 tot = 0;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32 d[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d[i] = 0;
#pragma unroll
                    for (int c = 0; c < 8; ++c) d[i] += q[t][h][c] * (f32)now.k[i][c];
                }
                f32 s = halve8(halve4(d[0], d[1]), halve4(d[2], d[3]));
                s += as_f32(xmask<1>(as_u32(s)));
                s += as_f32(xmask<2>(as_u32(s)));
                tot += w[t][h] * (s > 0 ? s : 0);
            }
            const bool there = j <= a.pos + t0 + t;
            if ((lane & 3) == 0 && t0 + t < T && there) a.score[(i64)(t0 + t) * a.stride + j] = tot;
            if (!(r & 4)) top[t] = -3.4e38f;
            top[t] = there && tot > top[t] ? tot : top[t];
            if (r & 4) {
                f32 m = top[t];
                const auto more = [&](u32 o) { m = as_f32(o) > m ? as_f32(o) : m; };
                more(xmask<4>(as_u32(m))); more(xmask<8>(as_u32(m))); more(swap16(as_u32(m)));
                const int first = j0 + (r & ~7) * 2;
                if (lane == 0 && t0 + t < T && first <= a.pos + t0 + t) a.dots[(i64)(t0 + t) * lines + (first >> 4)] = m;
            }
        }
    }
    }
}
#define IDX(T) KERNEL WG(32) void d_idx_score_t##T(AttnArgs a) { code_ahead<(T < 3 ? 5000 * T : T == 4 ? 18000 : T == 5 ? 22000 : T > 6 ? 18400 : 14100), 32>(); idx_scores<T>(a); }
PER_T(IDX)
KERNEL WG(32) void p_idx_score(AttnArgs a) { idx_score<f16>(a); }

// q . k for `chunk` keys and all 16 heads. list == null: every position so far.
template <Lie IN> DEV void dot(const AttnArgs& a, int t) {
    const int lane = tid(), n = keys_of(a, t), i0 = gid() * a.chunk;
    if (i0 >= n) return;
    f32 q[AH][8];
#pragma unroll
    for (int h = 0; h < AH; ++h) {
        const f32x4* p = (const f32x4*)(a.q + ((i64)t * AH + h) * AD + lane * 8);
        const f32x4 u = p[0], v = p[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[h][i] = u[i]; q[h][4 + i] = v[i]; }
    }
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 k = *(const f16x8*)(kv_k<IN>(a.kv, a.layer, p) + lane * 8);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (f32)k[j];
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * TOPN + i] = mine;
    }
}
DEV void dot(const AttnArgs& a, int t) { if (in_blocks(a.kv)) { dot<BLOCKS>(a, t); return; } dot<ENDS>(a, t); }
KERNEL WG(32) void a_dot(AttnArgs a) { dot(a, gidy()); }
KERNEL WG(32) void d_dot(Attn2Args x) { code_ahead<15300, 32>(); const Turn r = turn(x, gidy()); dot(r.a, r.t); }
// The two for prompts on the matrix units. Queries and keys are f16 as they come out of the projections, so every product is exact.
// Which positions a prompt's tokens look at: each token's 2048 best by the indexer. x = indexer queries [T][4][128], T up to 128.
// Up to MANY positions a sample of the scores (p_scan_some) tells for each token from where on a score may be among its best (p_scan_from); then all
// are calculated, but only those above it are kept (p_scan_all), and the best are picked from these candidates (p_scan_pick). Where a sample
// promised too much or too little, the token gets all its scores and picks from them (p_scan_again, p_scan_row); so do all tokens beyond MANY
// positions (p_idx_tiles, t_row). Either way the list is the same: the best, the first of equal ones, in the order of the positions.
#define MANY 409600                                        // positions with one bit each in a group's memory
#define KEPT 6144                                          // most candidates of a token
struct ScanMeta { u32 from, count, need, _[13]; };         // of a token, a cache line
struct ScanArgs {
    const f16* x; u8* kv; const f32* iw; f32* score; ScanMeta* meta; u32* keys; u32* places; i32* out;
    i32 layer, pos, T, stride;                             // pos = position of the first token; stride: columns of `score`
};
// Eight waves, each with 16 keys in its registers, from position start(wave) on (below 0: none). The queries of 16 tokens at a time lie in the
// group's memory, for all of them, and the next 16 are on their way meanwhile. (With a wave for itself the queries came through the caches
// again for every 16 keys, and that took longer than the maths.) done(t1, k0, scores, from): from token t1 on, laid out as `mmul` does it.
template <class Start, class Done> DEV void scan(const ScanArgs& a, Start start, Done done) {
    LDS f16x8 qs[2][IH][16][16];                           // [head][columns / 8][token]: neighbours ask different banks
    LDS f32 ws[2][16][IH];
    LDS u32 fs[2][16];
    const int l = tid(), n = l & 31, r = n & 15, k0 = start(l >> 5);
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};           // a matrix unit rounds its sum 8 times: the long sums stay outside
    // addresses are one for all threads of a wave plus 32 bits of each thread's own: registers
    const u8* base = (const u8*)kv_i(a.kv, a.layer, k0 < 0 ? 0 : k0); // 16 keys never cross a 4096 block
    const u32 kat = (r * ID + fa_col(n, 0)) * 2;
    Operand k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(base + j * 32 + (u64)kat);
    auto fetch = [&](int t1, int to) __attribute__((always_inline)) {
        // 1024 pieces of 8 columns
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = i * 256 + l, r = at & 15, h = at >> 8, c = at >> 4 & 15, t = t1 + r < a.T ? t1 + r : a.T - 1;
            qs[to][h][c][r] = *(const f16x8*)(a.x + (i64)t * IH * ID + h * ID + c * 8);
        }
        if (l < 16 * IH) { const int r = l >> 2, t = t1 + r < a.T ? t1 + r : a.T - 1; ws[to][r][l & 3] = a.iw[t * IH + (l & 3)]; }
        if (a.meta && l < 16) fs[to][l] = a.meta[t1 + l < a.T ? t1 + l : a.T - 1].from;
    };
    fetch(0, 0);
    barrier();
#pragma unroll 1
    for (int t1 = 0, b = 0; t1 < a.T; t1 += 16, b ^= 1) {
        if (t1 + 16 < a.T) fetch(t1 + 16, b ^ 1);
        if (k0 >= 0) {
            f32x8 tot = zero;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32x8 d = zero;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    struct { f16x8 lo, hi; } q = {qs[b][h][j * 2][r], qs[b][h][j * 2 + 1][r]};
                    d += mmul(__builtin_bit_cast(Operand, q), k[j], zero);
                    if (j & 1) __asm__ volatile("" : "+v"(d) :: "memory"); // two queries on their way at a time: registers
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) tot[e] += ws[b][fa_row(n, e)][h] * (d[e] > 0 ? d[e] : 0);
            }
            done(t1, k0, tot, fs[b]);
        }
        barrier();
    }
}
// All scores, one row per token.
DEV void scan_rows(const ScanArgs& a, int g) {
    const int n = tid() & 31, r = n & 15;
    scan(a, [&](int w) { const int k = (g + w) * 16; return k < a.pos + a.T ? k : -1; }, [&](int t1, int k0, const f32x8& tot, const u32*) __attribute__((always_inline)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = t1 + fa_row(n, e);
            if (t < a.T && k0 + r <= a.pos + t) *(f32*)((u8*)(a.score + k0) + (u64)(u32)((t * a.stride + r) * 4)) = tot[e];
        }
    });
}
KERNEL WG(256) void p_idx_tiles(ScanArgs a) { scan_rows(a, gid() * 8); }
// 16 keys of every 256.
KERNEL WG(256) void p_scan_some(ScanArgs a) {
    const int g = gid() * 8, n = tid() & 31, r = n & 15;
    a.meta = nullptr;
    scan(a, [&](int w) { return (g + w) * 16 < a.stride ? (g + w) * 256 : -1; }, [&](int t1, int k0, const f32x8& tot, const u32*) __attribute__((always_inline)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = t1 + fa_row(n, e);
            if (t < a.T) *(f32*)((u8*)(a.score + k0 / 16) + (u64)(u32)((t * a.stride + r) * 4)) = k0 + r <= a.pos + t ? tot[e] : -3.4e38f;
        }
    });
}
KERNEL WG(256) void p_scan_from(ScanArgs a) {
    const int t = gid();
    const f32* v = a.score + (i64)t * a.stride;
    const u32 want = (u32)(TOPN * 1.5f * a.stride / (a.pos + t + 1)) + 1;
    const Nth f = nth([&](int i) __attribute__((always_inline)) {
        Keys x;
#pragma unroll
        for (int j = 0; j < 16; ++j) x.k[j] = okey(v[i * 16 + j]);
        return x;
    }, a.stride / 16, 2, want);
    if (tid() == 0) { ScanMeta* m = a.meta + t; m->from = f.key; m->count = 0; m->need = 0; }
}
KERNEL WG(256) void p_scan_all(ScanArgs a) {
    const int g = gid() * 8, n = tid() & 31, r = n & 15;
    scan(a, [&](int w) { const int k = (g + w) * 16; return k < a.pos + a.T ? k : -1; }, [&](int t1, int k0, const f32x8& tot, const u32* from) __attribute__((always_inline)) {
        u32 hit[8], any = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = fa_row(n, e), t = t1 + row;
            hit[e] = __builtin_amdgcn_ballot_w32(t < a.T && k0 + r <= a.pos + t && okey(tot[e]) >= from[row]);
            any |= hit[e];
        }
        if (!any) return;
        // a half of the lanes has a row of its own, and its first lane asks for places for all of them
        const u32 half = n & 16 ? 0xFFFF0000u : 0xFFFFu;
        u32 at[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            at[e] = 0;
            if (r == 0 && (hit[e] & half)) at[e] = __atomic_fetch_add(&a.meta[t1 + fa_row(n, e)].count, (u32)__builtin_popcount(hit[e] & half), __ATOMIC_RELAXED);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (!hit[e]) continue;
            const u32 lo = __builtin_amdgcn_readlane(at[e], 0), hi = __builtin_amdgcn_readlane(at[e], 16);
            if (!(hit[e] >> n & 1)) continue;
            const u32 p = (n & 16 ? hi : lo) + __builtin_popcount(hit[e] & half & ((1u << n) - 1));
            const i64 to = (i64)(t1 + fa_row(n, e)) * KEPT + p;
            if (p < KEPT) { a.keys[to] = okey(tot[e]); a.places[to] = k0 + r; }
        }
    });
}
KERNEL WG(256) void p_scan_pick(ScanArgs a) {
    LDS u32 bits[MANY / 32];
    LDS u32 equal;
    const int l = tid(), t = gid(), words = (a.pos + t + 1 + 31) / 32;
    ScanMeta* m = a.meta + t;
    const int count = (int)m->count;
    if (count < TOPN || count > KEPT) { if (l == 0) m->need = 1; return; }
    const u32* keys = a.keys + (i64)t * KEPT;
    const u32* places = a.places + (i64)t * KEPT;
    const Nth f = nth([&](int i) __attribute__((always_inline)) {
        Keys x;
#pragma unroll
        for (int j = 0; j < 16; ++j) { const u32 y = keys[i * 16 + j]; x.k[j] = i * 16 + j < count ? y : 0u; }
        return x;
    }, (count + 15) / 16, 3, TOPN);
#pragma unroll 4
    for (int i = l; i < words; i += 256) bits[i] = 0;
    if (l == 0) equal = 0;
    barrier();
#pragma unroll 2
    for (int i = l; i < count; i += 256) {
        const u32 x = keys[i], p = places[i];
        if (x >= f.key) __atomic_fetch_or(&bits[p >> 5], 1u << (p & 31), __ATOMIC_RELAXED);
        if (x == f.key) __atomic_fetch_add(&equal, 1u, __ATOMIC_RELAXED);
    }
    barrier();
    const bool good = equal == f.rem;                      // all of the equal ones belong to the best, or nobody can say here which
    barrier();
    if (!good) { if (l == 0) m->need = 1; return; }
    const int part = (words + 255) / 256, i0 = l * part, i1 = i0 + part < words ? i0 + part : words;
    u32 mine = 0;
#pragma unroll 4
    for (int i = i0; i < i1; ++i) mine += __builtin_popcount(bits[i]);
    u32 at = ahead(mine);
    i32* out = a.out + (i64)t * TOPN;
#pragma unroll 1
    for (int i = i0; i < i1; ++i)
#pragma unroll 1
        for (u32 x = bits[i]; x; x &= x - 1) out[at++] = i * 32 + __builtin_ctz(x);
}
KERNEL WG(256) void p_scan_again(ScanArgs a) {
    LDS u32 any;
    const int l = tid();
    if (l == 0) any = 0;
    barrier();
    if (l < a.T && a.meta[l].need) __atomic_store_n(&any, 1u, __ATOMIC_RELAXED);
    barrier();
    if (!any) return;
#pragma unroll 1
    for (int g = gid() * 8; g * 16 < a.pos + a.T; g += 144 * 8) scan_rows(a, g);           // 144 groups in all
}
KERNEL WG(256) void p_scan_row(ScanArgs a) {
    const int t = gid();
    if (a.meta[t].need) top_row<TOPN>(a.score + (i64)t * a.stride, a.out + (i64)t * TOPN, a.pos + t + 1);
}
// a_dot: 16 heads times 16 keys at a time.
template <Lie IN> DEV void dot_tiles(const AttnArgs& a) {
    const int t = gidy(), n = tid(), r = n & 15, all = keys_of(a, t), i0 = gid() * a.chunk, i1 = i0 + a.chunk < all ? i0 + a.chunk : all;
    if (i0 >= all) return;
    const f32* qp = a.q + ((i64)t * AH + r) * AD + fa_col(n, 0);
    Operand q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < FA_OP; ++e) q[j][e] = (f16)(qp[j * 16 + e] * 16.0f);   // exact: they were f16 before the 1/16
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const int at = i + r < all ? i + r : i;
        const f16* k = kv_k<IN>(a.kv, a.layer, a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at) + fa_col(n, 0);
        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 d = zero, d2 = zero;
#pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 2) {
            d += mmul(q[j0], *(const Operand*)(k + j0 * 16), zero);
            d2 += mmul(q[j0 + 1], *(const Operand*)(k + j0 * 16 + 16), zero);
            __asm__ volatile("" : "+v"(d), "+v"(d2) :: "memory"); // the queries fill half of the registers: two keys at a time
        }
        // Keep all lanes active for the final matrix product, including on partial tiles.
        // Each row has TOPN entries, chunks are 64 keys, and a_soft ignores the padding.
#pragma unroll
        for (int e = 0; e < 8; ++e) out[fa_row(n, e) * TOPN + i + r] = (d[e] + d2[e]) * (1.0f / 16.0f);
    }
}
KERNEL WG(32) void p_dot_tiles(AttnArgs a) { if (in_blocks(a.kv)) { dot_tiles<BLOCKS>(a); return; } dot_tiles<ENDS>(a); }
// Softmax of one head's row, in place.
DEV void soft(const AttnArgs& a, int t) {
    LDS f32 r[8];
    const int h = gid(), l = tid(), n = keys_of(a, t);
    f32* p = a.dots + ((i64)t * AH + h) * TOPN;
    f32 v[8], m = -3.4e38f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int j = l + i * 256; v[i] = j < n ? p[j] : -3.4e38f; m = v[i] > m ? v[i] : m; }
    auto mx = [&](u32 o) { const f32 f = as_f32(o); m = f > m ? f : m; };
    mx(xmask<1>(as_u32(m))); mx(xmask<2>(as_u32(m))); mx(xmask<4>(as_u32(m))); mx(xmask<8>(as_u32(m))); mx(swap16(as_u32(m)));
    if ((l & 31) == 0) r[l >> 5] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = r[i] > m ? r[i] : m;
    barrier();
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = l + i * 256 < n ? __ocml_exp_f32(v[i] - m) : 0.0f; s += v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += r[i];
    s = 1.0f / s;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (l + i * 256 < n) p[l + i * 256] = v[i] * s;
}
KERNEL WG(256) void a_soft(AttnArgs a) { soft(a, gidy()); }
KERNEL WG(256) void d_soft(Attn2Args x) { const Turn r = turn(x, gidy()); soft(r.a, r.t); }
// Weighted sum of `chunk` values for all 16 heads into part[t][chunk][head][256].
template <Lie IN> DEV void values(const AttnArgs& a, int t) {
    const int lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 v = *(const f16x8*)(kv_v<IN>(a.kv, a.layer, p) + lane * 8);
        const f32x4 v0 = {(f32)v[0], (f32)v[1], (f32)v[2], (f32)v[3]}, v1 = {(f32)v[4], (f32)v[5], (f32)v[6], (f32)v[7]};
#pragma unroll
        for (int h = 0; h < AH; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
DEV void values(const AttnArgs& a, int t) { if (in_blocks(a.kv)) { values<BLOCKS>(a, t); return; } values<ENDS>(a, t); }
// The same sums in the same order for prompts, from Pyroclast 0.7.5 (LICENSE-PYROCLAST-MIT): the heads share the reading of a value and its
// conversion, and places and weights come 32 at a time, from whose lanes each key's go to all others.
DEV f32 shared_f32(f16 x) { f32 v = (f32)x; __asm__("" : "+v"(v)); return v; } // else it is converted inside every product, and those cannot be issued two at a time
template <Lie IN> DEV void many_values(const AttnArgs& a, int t) {
    const int lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk, i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
#pragma unroll 1
    for (int from = i0; from < i1; from += 32) {
        const u32 places = a.list ? (u32)a.list[(i64)t * TOPN + from + lane] : (u32)(from + lane);
        u32 weights[AH];
#pragma unroll
        for (int h = 0; h < AH; ++h) weights[h] = as_u32(dots[h * TOPN + from + lane]);
        const int most = i1 - from < 32 ? i1 - from : 32;
#pragma unroll 4
        for (int i = 0; i < most; ++i) {
            const f16x8 v = *(const f16x8*)(kv_v<IN>(a.kv, a.layer, __builtin_amdgcn_readlane(places, i)) + lane * 8);
            const f32x4 v0 = {shared_f32(v[0]), shared_f32(v[1]), shared_f32(v[2]), shared_f32(v[3])}, v1 = {shared_f32(v[4]), shared_f32(v[5]), shared_f32(v[6]), shared_f32(v[7])};
#pragma unroll
            for (int h = 0; h < AH; ++h) { const f32 w = as_f32(__builtin_amdgcn_readlane(weights[h], i)); acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
        }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
KERNEL WG(32) void a_val(AttnArgs a) {
    if (in_blocks(a.kv)) { many_values<BLOCKS>(a, gidy()); return; }
    many_values<ENDS>(a, gidy());
}
KERNEL WG(32) void d_val(Attn2Args x) { code_ahead<11200, 32>(); const Turn r = turn(x, gidy()); values(r.a, r.t); }
template <class F> DEV void attn_sum(const AttnArgs& a, int t) {
    const int d = gid() * 256 + tid(), n = keys_of(a, t);
    const int chunks = (TOPN + a.chunk - 1) / a.chunk, used = (n + a.chunk - 1) / a.chunk;
    f32 s = 0;
    for (int c = 0; c < used; ++c) s += a.part[((i64)t * chunks + c) * AH * AD + d];
    ((F*)a.y)[(i64)t * AH * AD + d] = (F)s;
}
KERNEL WG(256) void d_attn_sum(Attn2Args x) { const Turn r = turn(x, gidy()); attn_sum<f32>(r.a, r.t); }
KERNEL WG(256) void p_attn_sum(AttnArgs a) { attn_sum<f16>(a, gidy()); }

// The same for the attention of a prompt. One group per head and token.
KERNEL WG(256) void p_attn_exact(AttnArgs a) {
    LDS double w[TOPN];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * TOPN : nullptr;
    for (int i = l; i < n; i += 256) {
        const f16* k = kv_k(a.kv, a.layer, list ? (u32)list[i] : (u32)i);
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)k[j];
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)kv_v(a.kv, a.layer, list ? (u32)list[i] : (u32)i)[l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s);
}

// ================================================================ the draft model's view
// Keeps what a block's mixer reads from the three streams, before the norm: row t, place `which` of five. For passes and for chunks.
struct TapArgs { const f32* st; f16* out; f32 r[3]; i32 which; };
KERNEL WG(256) void d_tap(TapArgs a) {
    const i64 t = gid(); const int l = tid(); const f32* st = a.st + t * STREAMS * H;
#pragma unroll
    for (int i = 0; i < 12; ++i) { const int h = l + i * 256; a.out[(t * 5 + a.which) * H + h] = (f16)(st[h] * a.r[0] + st[H + h] * a.r[1] + st[2 * H + h] * a.r[2]); }
}

// ================================================================ the helper card
// Decode: queued ahead of the main card's mail. h_take waits for it and fetches one token's inputs; then come both layers of its
// experts, and h_sum puts their weighted sum into RAM, a flag per token.
struct TakeArgs { const u8* mail; Route* route; f32* lat; u32* trouble; u32 seq; };
KERNEL WG(32) void h_take(TakeArgs a) {
    const int l = tid(), t = gid();
    const Mail* m = (const Mail*)(a.mail + t * 4096);
    Route* r = a.route + t;
    if (l == 0) await(&m->seq, a.seq, a.trouble, 3);
    barrier();
    const u32 far = m->n_far;
    if (l < KX) { const i32 v = m->slots[l]; r->slots[l] = v < -1 ? -2 - v : -1; r->wts[l] = m->wts[l]; }
    if (l == 0) r->n_far = far;
    if (!far) return;
    f32 v[L / 32];
#pragma unroll
    for (int i = 0; i < L / 32; ++i) v[i] = m->lat[l + i * 32];
#pragma unroll
    for (int i = 0; i < L / 32; ++i) a.lat[t * L + l + i * 32] = v[i];
}
#define FAR(T) KERNEL WG(256) void h_ffn1_t##T(FfnArgs a) { beside<T>(a, 0); }
PER_T(FAR)
KERNEL WG(128) void h_ffn2(FfnArgs a) {
    const int g = gid(), e = g / 6, t = e / KX;
    const i32 slot = a.route[t].slots[e % KX];
    if (slot >= 0) columns(a.arena + (u64)slot * SLOT_BYTES + W_NIB + W_SCL, a.ex + e * I, g % 6, a.ey + e * L);
}
struct HSumArgs { const Route* route; const f32* part; f32* out; u32* flag; u32 seq; };
KERNEL WG(256) void h_sum(HSumArgs a) {
    const int l = tid(), t = gid();
    const Route* r = a.route + t;
    if (!r->n_far) return;
    const f32* part = a.part + t * KX * L;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        f32 x = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (r->slots[k] >= 0) x += r->wts[k] * part[k * L + l + i * 256];
        a.out[t * L + l + i * 256] = x;
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (l == 0) host_store(a.flag + t * 16, a.seq);
}
// Prompts: the weighted sum of a token's experts on this card (on[task] == 2).
struct HPSumArgs { const f32* wts; const u8* on; const f32* part; f32* out; };
KERNEL WG(256) void h_psum(HPSumArgs a) {
    const i64 t = gid(); const int l = tid();
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        f32 x = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (a.on[t * KX + k] == 2) x += a.wts[t * KX + k] * a.part[(t * KX + k) * L + l + i * 256];
        a.out[t * L + l + i * 256] = x;
    }
}

// ================================================================ picture reader
// Patches are tokens here; all of them see each other. The reader amplifies rounding errors a lot (with bf16 values between the
// layers single patches end up somewhere else entirely), so everything stays in f32, and what enters the matrix units is split
// into two numbers, the rounded one and what the rounding left over.
#include "eyes.h"
struct VNormArgs { const f32* x; const f32* w; f32* y; i32 n; f32 eps; };
KERNEL WG(256) void v_norm(VNormArgs a) {
    LDS f32 sums[8];
    const int l = tid();
    const i64 o = (i64)gid() * a.n;
    f32 s = 0;
    for (int i = l; i < a.n; i += 256) s += a.x[o + i] * a.x[o + i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    const f32 r = rsqrt(s / a.n + a.eps);
    for (int i = l; i < a.n; i += 256) a.y[o + i] = a.x[o + i] * r * a.w[i];
}
// Splits into 16 heads of 128. Queries and keys [head][patch][128] are turned by their place (row: first half, column: second
// half); values lie the other way round, [head][128][patch]. What the rounding to f16 left over follows behind each of them.
struct VSplitArgs { const f32* x; const f32* rot; f16* y; i32 n, np, gw, v; };
KERNEL WG(256) void v_split(VSplitArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * 2048;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = j * 256 + l, h = p >> 6, i = p & 63;
        const f32 u = x[p * 2], v = x[p * 2 + 1];
        if (a.v) {
            f16* y = a.y + (i64)(h * 128 + i * 2) * a.np + t;
            const i64 left = (i64)a.np * 2048;
            y[0] = (f16)u; y[left] = (f16)(u - (f32)(f16)u);
            y[a.np] = (f16)v; y[a.np + left] = (f16)(v - (f32)(f16)v);
        } else {
            const f32* r = a.rot + (i < 32 ? t / a.gw : t % a.gw) * 128 + i * 2;
            f16* y = a.y + ((i64)h * a.n + t) * 128 + i * 2;
            const i64 left = (i64)a.n * 2048;
            const f32 c = u * r[0] - v * r[1], s = u * r[1] + v * r[0];
            y[0] = (f16)c; y[left] = (f16)(c - (f32)(f16)c);
            y[1] = (f16)s; y[left + 1] = (f16)(s - (f32)(f16)s);
        }
    }
}
struct VGateArgs { const f32* a; const f32* b; f32* y; };
KERNEL WG(256) void v_gate(VGateArgs a) { const i64 i = (i64)gid() * 256 + tid(); a.y[i] = silu(a.a[i]) * a.b[i]; }
// 2 x 2 patches side by side: [cell][channel][row][column]
struct VFoldArgs { const f32* x; f32* y; i32 gw; };
KERNEL WG(256) void v_fold(VFoldArgs a) {
    const int m = gid(), w = a.gw / 2, l = tid();
    const i64 at = (i64)(m / w * 2) * a.gw + m % w * 2;
#pragma unroll
    for (int c = l; c < 2048; c += 256)
#pragma unroll
        for (int i = 0; i < 4; ++i) a.y[((i64)m * 2048 + c) * 4 + i] = a.x[(at + (i >> 1) * a.gw + (i & 1)) * 2048 + c];
}
// What was seen takes the place of token embeddings.
struct VPutArgs { const f32* x; f32* st; };
KERNEL WG(256) void v_put(VPutArgs a) {
    const int t = gid();
#pragma unroll
    for (int i = tid(); i < H; i += 256) {
        const f32 v = a.x[(i64)t * H + i];
        f32* st = a.st + (i64)t * 3 * H + i;
        st[0] = st[H] = st[2 * H] = v;
    }
}
