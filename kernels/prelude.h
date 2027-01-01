// The few HIP keywords and builtins of RDNA 3 that the kernels use, without the HIP headers.
#pragma once

#define KERNEL extern "C" __attribute__((global))
#define DEV static __attribute__((device)) __attribute__((always_inline)) inline
#define DEV_IN __attribute__((device)) __attribute__((always_inline)) inline // for members
#define LDS __attribute__((shared))
#define WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
typedef _Float16 f16;
typedef float f32;

typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x4 __attribute__((ext_vector_type(4)));
typedef f16 f16x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));

extern "C" __attribute__((device)) float __ocml_tanh_f32(float);
extern "C" __attribute__((device)) float __ocml_log1p_f32(float);
extern "C" __attribute__((device)) float __ocml_exp_f32(float);
extern "C" __attribute__((device)) double __ocml_exp_f64(double);
extern "C" __attribute__((device)) float __ocml_log_f32(float);
extern "C" __attribute__((device)) float __ocml_erfc_f32(float);

DEV u32 tid() { return __builtin_amdgcn_workitem_id_x(); }                 // thread in the workgroup
DEV u32 gid() { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 gidy() { return __builtin_amdgcn_workgroup_id_y(); }
// A kernel whose code is long waits for it: 8 KB are fetched when it starts, and from there on only 2 lines of 64 bytes ahead, from wherever they lie.
// So the first groups read all of the code as if it were data: then it is in the L2 cache. `BYTES`: how long the kernel is, at most (what follows is
// code, too; whole groups read). `from`: the first group that does it. They wait for what they have read, so it should be groups that nobody waits for.
#ifndef CODE_AHEAD
#define CODE_AHEAD 1                                       // 0: for comparisons
#endif
template <int BYTES, int SIZE> DEV void code_ahead(u32 from = 0) {
    if (!CODE_AHEAD) return;
    const u32 line = (gid() - from) * SIZE + tid();        // 128 bytes each
    if (gid() - from >= (BYTES / 128 + SIZE - 1) / SIZE || gidy() != 0) return;
    u64 here;
    asm volatile("s_getpc_b64 %0" : "=s"(here));
    (void)*(const volatile __attribute__((address_space(1))) u32*)((here & ~127ull) + line * 128);
}
// Orders local (LDS) memory only: every barrier here hands LDS data from one wave to another. A fence over global memory
// as well would flush the first-level cache twice per barrier.
DEV void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

DEV u32 as_u32(f32 x) { return __builtin_bit_cast(u32, x); }
DEV f32 as_f32(u32 x) { return __builtin_bit_cast(f32, x); }

// ---- cross-lane moves in one wave32 (DPP, no memory) ----
template <int MASK> DEV u32 xmask(u32 v) {                                  // lane ^ MASK, MASK in 1..15
    return __builtin_amdgcn_update_dpp(v, v, 0x160 + MASK, 0xF, 0xF, true);
}
DEV u32 swap16(u32 v) {                                                     // lane ^ 16
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
}
// Sum over each group of N consecutive lanes (N = 1, 2, 4, 8, 16, 32); every lane gets the result.
template <int N> DEV f32 lane_sum(f32 v) {
    if constexpr (N >= 2) v += as_f32(xmask<1>(as_u32(v)));
    if constexpr (N >= 4) v += as_f32(xmask<2>(as_u32(v)));
    if constexpr (N >= 8) v += as_f32(xmask<4>(as_u32(v)));
    if constexpr (N >= 16) v += as_f32(xmask<8>(as_u32(v)));
    if constexpr (N >= 32) v += as_f32(swap16(as_u32(v)));
    return v;
}

// ---- host-visible (coherent) memory ----
DEV u32 host_load(const volatile u32* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
DEV void host_store(volatile u32* p, u32 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
// Waits until *flag has reached seq. No wait here is endless: after a second and a half, or once anyone else gave up, it says so in
// `trouble` and goes on with whatever is there; the host then throws the pass away.
DEV void await(const volatile u32* flag, u32 seq, volatile u32* trouble, u32 who) {
    u64 t0 = 0;
#pragma unroll 1
    for (u32 n = 1; (i32)(host_load(flag) - seq) < 0; ++n) {
        __builtin_amdgcn_s_sleep(1);
        if (n % 256) continue;
        const u64 now = __builtin_readsteadycounter();     // 100 MHz
        if (!t0) t0 = now;
        if (now - t0 > 150000000ull || host_load(trouble)) { host_store(trouble, who); return; }
    }
}

// ---- matrix units: 16 x 16 results from 16 columns, FP32 sums ----
// Operand lane n holds all 16 columns of row n % 16 (both halves of the wave hold the same); result lane n, component i is
// [token 2i + n / 16][weight row n % 16].
typedef f16x16 Operand;
typedef bf16x16 OperandB;
DEV int mm_token(int first, int n, int i) { return first + 2 * i + (n >> 4); }
DEV f32x8 mmul(f16x16 t, f16x16 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t, w, c); }
DEV f32x8 mmul_b(bf16x16 t, bf16x16 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(t, w, c); }
