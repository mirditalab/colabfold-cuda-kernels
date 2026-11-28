// AF2's fused triangle multiplication on sm_80+, around ColabFold's bf16 contraction (an XLA einsum on cuBLAS):
//
//   CckTriMulIn:  a, b [C, n, n] = mask * (LN(x) Wp + bp) * sigmoid(LN(x) Wg + bg)   (left and right, channel major)
//                 t2 [n, n, C]   = LN(x) Wgl + bgl                                   (the output gate, before its sigmoid)
//   CckTriMulOut: out [n, n, C]  = (x +) (LN_c(prod[:, r]) Wo + bo) * sigmoid(t2)
//
// Adapted from LocalFold's CUDA AF2 (triIn256K and triangleOutK, af3/src/fused256.cuh): mma.sync m16n8k16 in f16 with
// f32 accumulators, the LayerNorm'd rows held as A fragments and the weights streamed through shared memory 16 columns
// a stage. The input kernel computes the output gate beside a and b (five projections from one set of fragments), so
// the output kernel reads t2 where ColabFold's Triton epilogue recomputes LN(x) and its gating linear (on the A100 that
// costs the epilogue ~40% and saves the input kernel ~17%). The weights arrive f16 and tiled as the stages stream them
// (cuda_ops.trimul_in/_out: XLA's convert of AF2's weights does it): each stage a contiguous [C, 16], step j < 16 the
// projection's left channels 8j..8j+7 then its right's, and the gate's the same; steps 16..19 the gating linear's
// columns two tiles a step. Read untiled, the scattered 16-byte pieces cost the input kernel 1.6x (528: 528 -> 331 us).
// x and out are bf16 [n * n, C]; n a multiple of 8 (ColabFold pads the length to 8).
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int C = 128;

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
template <int R, int WARPS, class RowOf>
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

// ---------------------------------------------------------------- the input side
// A block is 128 rows (4 warps, two 16-row tiles a warp: each weight fragment read from shared memory feeds two MMAs).
// Steps 0..15 make a and b's channels 8j..8j+7 (the stage's columns 0-7 the left projection's, 8-15 the right's, and
// a second stage of the same from the gate weights); steps 16..19 the gating linear's 32 columns 32i..32i+31, two
// 16-column tiles a step.
constexpr int IN_WARPS = 4, IN_MT = 2, IN_R = 16 * IN_WARPS * IN_MT, IN_NTH = 32 * IN_WARPS;
constexpr int IN_LDX = C + 8, IN_LDT = IN_R + 8, IN_KS = C / 16, IN_CH = 8;
constexpr size_t IN_STAGE = (size_t)2 * C * 16 * 2;
constexpr size_t inSmem() {
  size_t rows = (size_t)IN_R * IN_LDX * 2;
  size_t ab = (size_t)2 * IN_CH * IN_LDT * 2, t2s = (size_t)IN_WARPS * 16 * 32 * 2;
  size_t stages = 2 * IN_STAGE + (ab > t2s ? ab : t2s);
  return rows > stages ? rows : stages;
}

template <class M>
__global__ void __launch_bounds__(IN_NTH, 4)
triInK(const __nv_bfloat16* __restrict__ x, const M* __restrict__ mask, const float* __restrict__ lnScale,
       const float* __restrict__ lnOffset, const half* __restrict__ Wt, const float* __restrict__ bp,
       const float* __restrict__ bg, const float* __restrict__ bgl, __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
       half* __restrict__ t2, unsigned pp, float eps) {
  constexpr int NC = 16, R = IN_R, NTH = IN_NTH, MT = IN_MT, KS = IN_KS, LDT = IN_LDT, CH = IN_CH;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;
  auto W0 = [&](int s) { return (half*)(smem + s * IN_STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * NC; };
  __nv_bfloat16* Ta = (__nv_bfloat16*)(smem + 2 * IN_STAGE);
  __nv_bfloat16* Tb = Ta + CH * LDT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  constexpr int abSteps = C / CH, steps = abSteps + C / NC / 2;
  constexpr int ITER = C * (NC / 8) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  auto issue = [&](int j, int st) {
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int k = k0 + it * (NTH / (NC / 8));
      half *d0 = W0(st) + stageSw(k, c0_), *d1 = W1(st) + stageSw(k, c0_);
      const half* src = Wt + ((size_t)(2 * j) * C + k) * NC + c0_;
      cpAsync16(d0, src, true);
      cpAsync16(d1, src + (size_t)C * NC, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][KS][4];
  lnRows<R, IN_WARPS>(x, [&](int r) { unsigned q = row0 + r; return q < pp ? (long long)q : -1ll; }, lnScale,
                      lnOffset, eps, Xs, IN_LDX, warp, lane);
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
      ldsm4(xa[mt][ks], Xs + ((warp * MT + mt) * 16 + (lane & 15)) * IN_LDX + ks * 16 + (lane >> 4) * 8);
  }
  __syncthreads();  // every warp has its fragments: the stages take the rows' memory
  issue(0, 0);
  const int lrBase = warp * (16 * MT) + g;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    unsigned q0 = row0 + lrBase + mt * 16, q1 = q0 + 8;
    m0[mt] = q0 < pp ? maskAt(mask, q0) : 0.f;
    m1[mt] = q1 < pp ? maskAt(mask, q1) : 0.f;
  }
  for (int j = 0; j < steps; ++j) {
    const int st = j & 1;
    const bool gating = j >= abSteps;
    cpWait0();
    __syncthreads();
    if (j + 1 < steps) issue(j + 1, st ^ 1);
    const half *w0 = W0(st), *w1 = W1(st);
    float p[MT][2][4] = {}, q[MT][2][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + stageSw(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + stageSw(ks * 16 + kl, cl));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816(p[mt][0], xa[mt][ks], f0[0], f0[1]);
        mma16816(p[mt][1], xa[mt][ks], f0[2], f0[3]);
      }
      if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw((ks + 1) * 16 + kl, cl));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816(q[mt][0], xa[mt][ks], f1[0], f1[1]);
        mma16816(q[mt][1], xa[mt][ks], f1[2], f1[3]);
      }
    }
    // the biases: an ab step's column nt * 8 + 2 tig is channel 8 j + 2 tig of the left (nt 0) or right (1) half
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float2 bpv, bqv;
      if (!gating) {
        const int col = nt * C + j * CH + 2 * tig;
        bpv = __ldg(reinterpret_cast<const float2*>(bp + col));
        bqv = __ldg(reinterpret_cast<const float2*>(bg + col));
      } else {
        const int col = 32 * (j - abSteps) + nt * 8 + 2 * tig;
        bpv = __ldg(reinterpret_cast<const float2*>(bgl + col));
        bqv = __ldg(reinterpret_cast<const float2*>(bgl + col + 16));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        p[mt][nt][0] += bpv.x; p[mt][nt][1] += bpv.y; p[mt][nt][2] += bpv.x; p[mt][nt][3] += bpv.y;
        q[mt][nt][0] += bqv.x; q[mt][nt][1] += bqv.y; q[mt][nt][2] += bqv.x; q[mt][nt][3] += bqv.y;
      }
    }
    if (gating) {
      // the gating linear's 32 columns (p the first tile's, q the second's), staged a warp at a time so each row goes out
      // as 64 contiguous bytes
      const int c0 = 32 * (j - abSteps);
      half* Ys = reinterpret_cast<half*>(smem + 2 * IN_STAGE) + warp * 16 * 32;
      const int sw0 = (g >> 1) & 3;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
          *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
          *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
          *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
          *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
          unsigned qa = row0 + (warp * MT + mt) * 16 + r;
          if (qa < pp) *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
        }
        __syncwarp();
      }
    } else {
      // the thread's columns 2 tig, 2 tig + 1 of each half are channels 8 j + 2 tig (+1) of a (left) and b (right)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int ch = 2 * tig + e;
          Ta[ch * LDT + lr0] = __float2bfloat16(p[mt][0][e] * sigmH(q[mt][0][e]) * m0[mt]);
          Tb[ch * LDT + lr0] = __float2bfloat16(p[mt][1][e] * sigmH(q[mt][1][e]) * m0[mt]);
          Ta[ch * LDT + lr1] = __float2bfloat16(p[mt][0][2 + e] * sigmH(q[mt][0][2 + e]) * m1[mt]);
          Tb[ch * LDT + lr1] = __float2bfloat16(p[mt][1][2 + e] * sigmH(q[mt][1][2 + e]) * m1[mt]);
        }
      }
      __syncthreads();
      // 8 rows (16 bytes) of a channel a thread
#pragma unroll
      for (int it_ = 0; it_ < (CH * (R / 8) + NTH - 1) / NTH; ++it_) {
        if ((CH * (R / 8)) % NTH != 0 && it_ * NTH + (int)threadIdx.x >= CH * (R / 8)) break;
        int ch = ch0 + it_ * (NTH / (R / 8));
        unsigned row = row0 + r8;
        if (row < pp) {
          size_t at = (size_t)(j * CH + ch) * pp + row;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
}

// ---------------------------------------------------------------- the output side
// A block is 64 rows (4 warps). The product's tile [C][64] bf16 is loaded by cp.async (the rows are contiguous in each
// channel's plane), the centre norm's statistics taken two rows a warp step, each warp's A fragments built from the
// tile normalised on the way; the tile's memory then holds Wo's stages, 16 output columns at a time, and each chunk's
// output is staged so the gate, the bias and the residual go out 16 bytes a row.
constexpr int OUT_WARPS = 4, OUT_R = 16 * OUT_WARPS, OUT_NTH = 32 * OUT_WARPS, OUT_NC = 16, OUT_LDP = OUT_R + 8;
constexpr size_t OUT_STAGE = (size_t)C * OUT_NC * 2;
constexpr size_t outTile() {
  size_t tile = (size_t)C * OUT_LDP * 2, stages = 2 * OUT_STAGE + (size_t)OUT_R * (OUT_NC + 4) * 4;
  return tile > stages ? tile : stages;
}
constexpr size_t outSmem() { return outTile() + 2 * (size_t)OUT_R * 4 + 2 * (size_t)C * 4; }

template <bool ADD>
__global__ void __launch_bounds__(OUT_NTH, 4)
triOutK(const __nv_bfloat16* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
        const half* __restrict__ Wo, const float* __restrict__ ob, const half* __restrict__ t2,
        const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, unsigned pp, float eps) {
  constexpr int R = OUT_R, NTH = OUT_NTH, NC = OUT_NC, LDP = OUT_LDP, KS = C / 16, WARPS = OUT_WARPS;
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = (__nv_bfloat16*)smem;              // [C][LDP], then the weight stages
  float* stat = (float*)(smem + outTile());               // [R] mean, [R] 1/sd
  float* nsc = stat + 2 * R;                              // [C] scale, [C] offset
  for (int c = threadIdx.x; c < C; c += NTH) { nsc[c] = cnScale[c]; nsc[C + c] = cnOffset[c]; }
  auto Ws = [&](int s) { return (half*)(smem + s * OUT_STAGE); };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
#pragma unroll
  for (int t0_ = 0; t0_ < C * (R / 8); t0_ += NTH) {
    int t = t0_ + (int)threadIdx.x, c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * pp + (row < pp ? row : 0), row < pp);
  }
  cpCommit();
  cpWait0();
  __syncthreads();
  // the centre norm's mean and 1/sd, two rows a warp (a bf16 pair a word: conflict-free reads)
  auto rowStats = [&](int r, float (&v)[C / 32]) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < C / 32; ++k) s += v[k];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, q = 0.f;
#pragma unroll
    for (int k = 0; k < C / 32; ++k) { float d = v[k] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) { stat[r] = mean; stat[R + r] = rsqrtf(q / C + eps); }
  };
  for (int r = 2 * warp; r < R; r += 2 * WARPS) {
    float va[C / 32], vb[C / 32];
#pragma unroll
    for (int k = 0; k < C / 32; ++k) {
      uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
      float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
      va[k] = f.x; vb[k] = f.y;
    }
    rowStats(r, va);
    rowStats(r + 1, vb);
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return (__bfloat162float(Ps[k * LDP + r]) - m) * inv * nsc[k] + nsc[C + k];
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k), nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k), nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();  // Ps is dead from here: the weight stages take it
  constexpr int ITER = C * (NC / 8) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  auto issue = [&](int n, int st) {
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int k = k0 + it * (NTH / (NC / 8));
      cpAsync16(Ws(st) + stageSw(k, c0_), Wo + ((size_t)n * C + k) * NC + c0_, true);
    }
    cpCommit();
  };
  issue(0, 0);
  constexpr int LDO = NC + 4, LPR = 32 / (NC / 4), PER = 16 / LPR;
  float* Os = (float*)(smem + 2 * OUT_STAGE) + warp * 16 * LDO;
  const int q0_ = (lane % (NC / 4)) * 4;
  size_t pr_[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    size_t row = row0 + warp * 16 + i * LPR + lane / (NC / 4);
    pr_[i] = row < pp ? row : SIZE_MAX;
  }
  constexpr int chunks = C / NC;
  for (int n = 0; n < chunks; ++n) {
    const int st = n & 1;
    // the chunk's residual and gate, loaded before its MMAs so they cover the latency
    uint2 pv[PER], gv[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      if (pr_[i] != SIZE_MAX) {
        gv[i] = *reinterpret_cast<const uint2*>(t2 + pr_[i] * C + n * NC + q0_);
        if constexpr (ADD) pv[i] = *reinterpret_cast<const uint2*>(x + pr_[i] * C + n * NC + q0_);
      }
    }
    cpWait0();
    __syncthreads();
    if (n + 1 < chunks) issue(n + 1, st ^ 1);
    const half* w = Ws(st);
    float acc[NC / 8][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], w + stageSw((ks + 1) * 16 + kl, cl));
      mma16816(acc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(acc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      int c = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + c) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const int c = n * NC + q0_;
    const float4 b4 = *reinterpret_cast<const float4*>(ob + c);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      if (pr_[i] == SIZE_MAX) continue;
      int rl = i * LPR + lane / (NC / 4);
      float4 o = *reinterpret_cast<const float4*>(Os + rl * LDO + q0_);
      float2 g01 = __half22float2(*reinterpret_cast<half2*>(&gv[i].x)), g23 = __half22float2(*reinterpret_cast<half2*>(&gv[i].y));
      float4 v = make_float4((o.x + b4.x) * sigmH(g01.x), (o.y + b4.y) * sigmH(g01.y), (o.z + b4.z) * sigmH(g23.x),
                             (o.w + b4.w) * sigmH(g23.y));
      if constexpr (ADD) {
        float2 x01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pv[i].x));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pv[i].y));
        v.x += x01.x; v.y += x01.y; v.z += x23.x; v.w += x23.y;
      }
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 wv;
      wv.x = *reinterpret_cast<uint32_t*>(&lo);
      wv.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(out + pr_[i] * C + c) = wv;
    }
    __syncwarp();
  }
}

template <class K> cudaError_t raiseSmem(K kernel, size_t smem) {
  // (every launch: cheap, and per process rather than per launcher - LocalFold's static flags let a launcher of the
  // same instantiation with less memory lower it under another)
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}

ffi::Error badArg(const char* what) { return ffi::Error(ffi::ErrorCode::kInvalidArgument, what); }

bool isPair(ffi::AnyBuffer::Dimensions d, int n) {
  return d.size() == 3 && d[0] == n && d[1] == n && d[2] == C;
}

ffi::Error triIn(cudaStream_t stream, ffi::AnyBuffer x, ffi::AnyBuffer mask, ffi::Buffer<ffi::F32> lnScale,
                 ffi::Buffer<ffi::F32> lnOffset, ffi::Buffer<ffi::F16> wt, ffi::Buffer<ffi::F32> bp,
                 ffi::Buffer<ffi::F32> bg, ffi::Buffer<ffi::F32> bgl, float eps, ffi::Result<ffi::Buffer<ffi::BF16>> a,
                 ffi::Result<ffi::Buffer<ffi::BF16>> b, ffi::Result<ffi::Buffer<ffi::F16>> t2) {
  auto dx = x.dimensions();
  if (dx.size() != 3) return badArg("CckTriMulIn: x [n, n, 128] bf16");
  const int n = (int)dx[0];
  if (!isPair(dx, n) || x.element_type() != ffi::DataType::BF16 || n % 8)
    return badArg("CckTriMulIn: x [n, n, 128] bf16, n a multiple of 8");
  if (mask.element_count() != (size_t)n * n) return badArg("CckTriMulIn: mask [n, n]");
  if (lnScale.element_count() != C || lnOffset.element_count() != C || wt.element_count() != 5 * C * C ||
      bp.element_count() != 2 * C || bg.element_count() != 2 * C || bgl.element_count() != C)
    return badArg("CckTriMulIn: LN [128] f32, the weights tiled [20, 2, 128, 16] f16, biases f32 [256], [256], [128]");
  if (a->element_count() != (size_t)C * n * n || b->element_count() != (size_t)C * n * n ||
      t2->element_count() != (size_t)n * n * C)
    return badArg("CckTriMulIn: outputs a, b [128, n, n] bf16, t2 [n, n, 128] f16");
  const unsigned pp = (unsigned)n * (unsigned)n;
  const size_t smem = inSmem();
  dim3 grid((pp + IN_R - 1) / IN_R);
  auto launch = [&](auto mp) -> cudaError_t {
    using M = std::remove_cv_t<std::remove_pointer_t<decltype(mp)>>;
    auto k = triInK<M>;
    cudaError_t e = raiseSmem(k, smem);
    if (e != cudaSuccess) return e;
    k<<<grid, IN_NTH, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.untyped_data()), mp, lnScale.typed_data(), lnOffset.typed_data(),
        reinterpret_cast<const half*>(wt.typed_data()), bp.typed_data(), bg.typed_data(), bgl.typed_data(),
        reinterpret_cast<__nv_bfloat16*>(a->typed_data()), reinterpret_cast<__nv_bfloat16*>(b->typed_data()),
        reinterpret_cast<half*>(t2->typed_data()), pp, eps);
    return cudaGetLastError();
  };
  cudaError_t err;
  switch (mask.element_type()) {
    case ffi::DataType::F32: err = launch(reinterpret_cast<const float*>(mask.untyped_data())); break;
    case ffi::DataType::BF16: err = launch(reinterpret_cast<const __nv_bfloat16*>(mask.untyped_data())); break;
    case ffi::DataType::F16: err = launch(reinterpret_cast<const half*>(mask.untyped_data())); break;
    case ffi::DataType::PRED: err = launch(reinterpret_cast<const bool*>(mask.untyped_data())); break;
    default: return badArg("CckTriMulIn: mask f32, bf16, f16 or bool");
  }
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error triOut(cudaStream_t stream, ffi::Buffer<ffi::BF16> prod, ffi::Buffer<ffi::F16> t2, ffi::AnyBuffer x,
                  ffi::Buffer<ffi::F32> cnScale, ffi::Buffer<ffi::F32> cnOffset, ffi::Buffer<ffi::F16> wo,
                  ffi::Buffer<ffi::F32> ob, float eps, bool addInput, ffi::Result<ffi::AnyBuffer> out) {
  auto dp = prod.dimensions();
  if (dp.size() != 3 || dp[0] != C || dp[1] != dp[2] || dp[1] % 8)
    return badArg("CckTriMulOut: prod [128, n, n] bf16, n a multiple of 8");
  const int n = (int)dp[1];
  if (!isPair(t2.dimensions(), n)) return badArg("CckTriMulOut: t2 [n, n, 128] f16");
  if (!isPair(out->dimensions(), n) || out->element_type() != ffi::DataType::BF16)
    return badArg("CckTriMulOut: out [n, n, 128] bf16");
  if (addInput && (!isPair(x.dimensions(), n) || x.element_type() != ffi::DataType::BF16))
    return badArg("CckTriMulOut: x [n, n, 128] bf16 with add_input");
  if (cnScale.element_count() != C || cnOffset.element_count() != C || wo.element_count() != C * C ||
      ob.element_count() != C)
    return badArg("CckTriMulOut: centre norm [128] f32, output projection tiled [8, 128, 16] f16, its bias [128] f32");
  const unsigned pp = (unsigned)n * (unsigned)n;
  const size_t smem = outSmem();
  dim3 grid((pp + OUT_R - 1) / OUT_R);
  auto run = [&](auto k) -> cudaError_t {
    cudaError_t e = raiseSmem(k, smem);
    if (e != cudaSuccess) return e;
    k<<<grid, OUT_NTH, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(prod.typed_data()), cnScale.typed_data(), cnOffset.typed_data(),
        reinterpret_cast<const half*>(wo.typed_data()), ob.typed_data(), reinterpret_cast<const half*>(t2.typed_data()),
        reinterpret_cast<const __nv_bfloat16*>(x.untyped_data()), reinterpret_cast<__nv_bfloat16*>(out->untyped_data()),
        pp, eps);
    return cudaGetLastError();
  };
  cudaError_t err = addInput ? run(triOutK<true>) : run(triOutK<false>);
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(CckTriMulIn, triIn,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F16>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Attr<float>("eps")
                                  .Ret<ffi::Buffer<ffi::BF16>>()
                                  .Ret<ffi::Buffer<ffi::BF16>>()
                                  .Ret<ffi::Buffer<ffi::F16>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(CckTriMulOut, triOut,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::BF16>>()
                                  .Arg<ffi::Buffer<ffi::F16>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F16>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Attr<float>("eps")
                                  .Attr<bool>("add_input")
                                  .Ret<ffi::AnyBuffer>(),
                              {ffi::Traits::kCmdBufferCompatible});
