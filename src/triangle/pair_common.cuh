// The mma.sync helpers and the row LayerNorm shared by the pair-track kernels (trimul.cu, tri_attn_in.cu): adapted from
// LocalFold's CUDA AF2 (af3/src/flash.cuh, fusedtriangle.cuh). Included inside each file's anonymous namespace.
#pragma once
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>


__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cpWait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// the sigmoid on one MUFU op (tanh.approx, |error| <= ~2.5e-4: below the f16/bf16 rounding of what it gates)
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
// a 16-column weight stage, unpadded, its two 16-byte halves swapped on rows with bit 2 of k set: both the cp.async
// writes and the ldmatrix.trans reads conflict-free
__device__ __forceinline__ int stageSw(int k, int c) { return k * 16 + (c ^ (((k >> 2) & 1) << 3)); }

// R rows of x [rows, C] bf16 LayerNorm'd into Xs [R][LDX] f16, a warp a row, eight rows in flight; rowOf(r) the row's
// index in x or -1 (zeros)
template <int C, int R, int WARPS, class RowOf>
__device__ __forceinline__ void lnRows(const __nv_bfloat16* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                       const float* __restrict__ offset, float eps, half* Xs, int LDX, int warp,
                                       int lane) {
  constexpr int RPW = R / WARPS, B = RPW % 8 == 0 ? 8 : RPW % 4 == 0 ? 4 : 1, K = C / 32;
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = scale[lane + 32 * k]; of[k] = offset[lane + 32 * k]; }
  for (int base = 0; base < RPW; base += B) {
    __nv_bfloat16 w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      long long row = rowOf(warp + (base + b) * WARPS);
      const __nv_bfloat16* xp = x + (row >= 0 ? (size_t)row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row >= 0 ? xp[32 * k] : __float2bfloat16(0.f);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = __bfloat162float(w[b][k]); s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + eps);
      half* xrow = Xs + (warp + (base + b) * WARPS) * LDX + lane;
#pragma unroll
      for (int k = 0; k < K; ++k) xrow[32 * k] = __float2half((v[k] - mean) * inv * sc[k] + of[k]);
    }
  }
}

template <class M> __device__ __forceinline__ float maskAt(const M* m, size_t i) {
  if constexpr (std::is_same_v<M, bool>) return m[i] ? 1.f : 0.f;
  else return (float)m[i];
}

