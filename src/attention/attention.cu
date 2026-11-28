// AF2's gated attention on sm_80+ (triangle attention, MSA row and column attention), read in place from ColabFold's
// packed projection p [X, Y, 4, H, 32] f16 (q, k, v, gate): rows attend along Y, columns along X, with no transposed
// copy of p or of the output o [X, Y, H, 32].
//
//   o[b, i, h] = sigmoid(g + gb_h) * softmax_j(scale q.k + bias[h, i, j], keys j with kmask[b, j]) . v
//
// FlashAttention-2 on mma.sync m16n8k16 in f16: K, V and the bias tile cp.async double-buffered, Q in registers.
// Its structure (adapted from LocalFold's CUDA AF2, flashGrid2R) is what the Triton kernel cannot express:
//   - two 16-query tiles a warp: every K and V fragment read from shared memory feeds both tiles' MMAs;
//   - two batches a block (RR): the bias tile, the same for every batch, is read from L2 once for both;
//   - the bias tile loaded by ldmatrix straight into the score accumulators, which the q.k MMAs then add to;
//   - P.V accumulated in f16, P taken against the running maximum plus 8 (P <= 2^8 stays in range);
//   - the speculative softmax: a tile whose every row stays within 2^8 of the warp's running maximum keeps it, and
//     skips the cross-lane maximum and the rescale.
// Masked keys are -inf, read only in the tiles from a row's first masked key on; the queries are all n. A row with no key
// (padding, which the model masks downstream) attends over all of them, or, with trim, gives zeros, as do the queries
// from lim on. The bias is f16 in the log2 domain, [H, n, ld] with ld a multiple of 8.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

#ifndef CCK_ATTN_BK
#define CCK_ATTN_BK 32
#endif
#ifndef CCK_ATTN_MINB
#define CCK_ATTN_MINB 4
#endif
constexpr int D = 32, WARPS = 2, BK = CCK_ATTN_BK, MT = 2, RR = 2;
constexpr int BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32, LDB = BK + 8;
constexpr size_t STAGE = (size_t)RR * 2 * BK * D * 2 + (size_t)(16 * MT * WARPS) * LDB * 2;
constexpr int SMEM = 2 * (int)STAGE;
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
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
// d (f16 m16n8) += a (m16k16) b (k16n8)
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// the row sums of P (rows g and g + 8) as P . 1 on the tensor cores, f32
__device__ __forceinline__ void mma16816Lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1 = 0.f, d3 = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// a K/V row of 32 halves is 64 bytes, unpadded: its four 16-byte chunks XOR-swizzled by (row >> 1) & 3, so the cp.async
// writes (two rows a 128-byte line) and the 8-row ldmatrix reads both hit distinct banks
__device__ __forceinline__ int kvAt(int r, int c) { return r * D + (c ^ (((r >> 1) & 3) << 3)); }

// a row's keys: x past its last unmasked key (0: none), y its first masked one (n: none); one warp a row
// keys[rows].x: set by attnK<., ., 1> where it left a block with holes to MODE 2; zeroed here, before it
__global__ void scanK(const bool* __restrict__ kmask, int2* __restrict__ keys, int n, size_t rows) {
  if (blockIdx.x == 0 && threadIdx.x == 0) keys[rows] = make_int2(0, 0);
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const bool* m = kmask + row * (size_t)n;
  int last = 0, first = n;
  for (int j = lane; j < n; j += 32) {
    if (m[j]) last = j + 1;
    else if (j < first) first = j;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    last = max(last, __shfl_xor_sync(~0u, last, o));
    first = min(first, __shfl_xor_sync(~0u, first, o));
  }
  if (lane == 0) keys[row] = make_int2(last, first);
}

// the block's batch-head index b and query tile qt. sw > 0: the blocks of one head walk sw row groups across each query
// tile before the next, so the resident blocks share a bias tile once a head's bias outgrows the L2
__device__ __forceinline__ void blockAt(size_t rows, int sw, size_t nq, size_t L, size_t& b, size_t& qt) {
  const size_t perHead = (rows + RR - 1) / RR;
  if (sw > 0) {
    const size_t perHeadBlocks = perHead * nq;
    const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / perHeadBlocks) * perHead + group * sw + within % gsz;
    qt = within / gsz;
  } else {
    b = L / nq;
    qt = L % nq;
  }
}

// HOLES: some row of the block has a masked key before its last live one, so masked keys are read from kmask in every
// tile from the first; without, a row's keys are a prefix and only the tile past its last is masked (ColabFold masks
// padding, at the end: every block). The two are separate branches of the kernel, so the mask's reads cost the common
// one nothing (in one body their registers spilled the prefix form, 3% at 528 tokens)
// BB: the bias in bf16, unscaled (a small grid's: its conversion would be a launch of its own), turned into the f16
// log2 domain as its fragments leave ldmatrix. kA, kB: the block's two rows' keys (scanK's int2)
template <bool NB, class OT, bool HOLES, bool BB = false>
__device__ __forceinline__ void attnBody(size_t b, size_t qt, int2 kA, int2 kB, const half* __restrict__ p, const half* __restrict__ bias, int biasStride, const bool* __restrict__ kmask,
      int2* __restrict__ keys, const int* __restrict__ limp, const float* __restrict__ gateBias, OT* __restrict__ out, int n, int heads,
      float scale, size_t rows, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw,
      bool trim) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  auto Kst = [&](int s) { return (half*)(smem + s * STAGE) + rg * 2 * BK * D; };
  auto Vst = [&](int s) { return Kst(s) + BK * D; };
  auto Bst = [&](int s) { return (half*)(smem + s * STAGE) + RR * 2 * BK * D; };
  const int warp = tr >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rows + RR - 1) / RR;
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + rg;
  const bool live = rl < rows;  // a last block's spare row computes, stores nothing
  if (!live) rl = rows - 1;
  const int Wd = heads * D;
  const half* base = p + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  constexpr int KV_CHUNKS = BK * (D / 8), B_CHUNKS = BQ * (BK / 8);
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR, B_PER = (B_CHUNKS + NT - 1) / NT;
  const half* biasHead = NB ? nullptr : bias + (size_t)h * n * biasStride;
  const half* kvCur[KV_PER];
  int kvOff[KV_PER], kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * NTR + tr, jj = u / (D / 8), c = (u % (D / 8)) * 8;
    kvJ[k] = (KV_CHUNKS % NTR == 0 || u < KV_CHUNKS) ? jj : 1 << 30;
    kvOff[k] = kvAt(jj, c);
    kvCur[k] = base + (size_t)jj * posStride + Wd + c;
  }
  const half* bCur[B_PER];
  int bOff[B_PER], bC[B_PER];
  bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * NT + threadIdx.x, qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
    bool valid = B_CHUNKS % NT == 0 || u < B_CHUNKS;
    bRow[k] = valid && i < n;
    bC[k] = valid ? c : 1 << 30;
    bOff[k] = valid ? qi * LDB + c : 0;
    bCur[k] = NB ? nullptr : biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
  }
  const size_t kvStep = (size_t)BK * posStride;
  auto issue = [&](int j0, int st) {
    half *K = Kst(st), *V = Vst(st), *B = Bst(st);
    if (j0 + BK <= n) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (KV_CHUNKS % NTR == 0 || kvJ[k] < (1 << 30)) {
          cpAsync16(K + kvOff[k], kvCur[k], true);
          cpAsync16(V + kvOff[k], kvCur[k] + Wd, true);
        }
        kvCur[k] += kvStep;
      }
      if constexpr (!NB) {
#pragma unroll
        for (int k = 0; k < B_PER; ++k) {
          if (B_CHUNKS % NT == 0 || bC[k] < (1 << 30)) cpAsync16(B + bOff[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
          bCur[k] += BK;
        }
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      if (kvJ[k] >= (1 << 30)) continue;
      bool ok = j0 + kvJ[k] < n;
      cpAsync16(K + kvOff[k], ok ? kvCur[k] : base, ok);
      cpAsync16(V + kvOff[k], (ok ? kvCur[k] : base) + Wd, ok);
    }
    if constexpr (!NB) {
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        if (B_CHUNKS % NT != 0 && bC[k] >= (1 << 30)) continue;
        bool ok = bRow[k] && j0 + bC[k] < n;
        cpAsync16(B + bOff[k], ok ? bCur[k] : biasHead, ok);
      }
    }
    cpCommit();
  };
  issue(0, 0);
  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  auto ib = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g; };
  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][D / 16][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      int e = ks * 16 + tig * 2;
      qa[mt][ks][0] = q2(ib(mt), e);
      qa[mt][ks][1] = q2(ib(mt) + 8, e);
      qa[mt][ks][2] = q2(ib(mt), e + 8);
      qa[mt][ks][3] = q2(ib(mt) + 8, e + 8);
    }
  }
  // the row's keys (scanK): kn past its last live key (the tiles it walks), fm its first masked one (the tiles before it
  // read no mask); both rows walk the longer row's tiles, each masking past its own
  const int2 sc = rg == 0 ? kA : kB;
  int kn = sc.x, fm = sc.y, ko = (rg == 0 ? kB : kA).x;
  // trim: a row with no key and the queries past lim (the last token any row lets through) give zeros; without it a row
  // with no key (padding) attends over all of them
  const bool noKey = kn == 0, emptyRow = trim && noKey;
  if (noKey) { kn = n; fm = n; }
  if (ko == 0) ko = n;
  const int lim = trim ? *limp : n;
  const bool* mrow = kmask + rl * (size_t)n;
  const int kmax = kn > ko ? kn : ko;
  uint32_t o[MT][D / 8][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (kmax + BK - 1) / BK;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait0();
    __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (warpLive) {
      const half *K = Kst(st), *V = Vst(st), *B = Bst(st);
      uint32_t sh[MT][BK / 8][2];
      if constexpr (!NB) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const half* rowp = B + (warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
#pragma unroll
          for (int nt = 0; nt < BK / 8; nt += 2) {
            uint32_t r4[4];
            ldsm4(r4, rowp + nt * 8);
            if constexpr (BB) {
#pragma unroll
              for (int k = 0; k < 4; ++k)
                r4[k] = pack2(__uint_as_float(r4[k] << 16) * LOG2E, __uint_as_float(r4[k] & 0xFFFF0000u) * LOG2E);
            }
            sh[mt][nt][0] = r4[0];
            sh[mt][nt][1] = r4[1];
            sh[mt][nt + 1][0] = r4[2];
            sh[mt][nt + 1][1] = r4[3];
          }
        }
      }
      // masked keys and keys past this row's last: -inf (f16 0xFC00) in the accumulator, which the MMAs add finite
      // values to; a tile wholly before the first masked key reads no mask
      const bool edge = (tile + 1) * BK > (HOLES ? fm : kn);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          if constexpr (NB) { sh[mt][nt][0] = 0u; sh[mt][nt][1] = 0u; }
          if (edge) {
            int jg = tile * BK + nt * 8 + tig * 2;
            bool m0 = jg < kn, m1 = jg + 1 < kn;
            if constexpr (HOLES) {
              m0 = m0 && (noKey || mrow[jg]);
              m1 = m1 && (noKey || mrow[jg + 1]);
            }
            if (!m0) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
            }
            if (!m1) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
            }
          }
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], K + kvAt(lane & 7, (lane >> 3) * 8));
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < BK / 8) ldsm4(kb[cur ^ 1], K + kvAt((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
      __half2 hn[MT][2];
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
          x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
        }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + 8.f || t1_[mt] > mx[mt][1] + 8.f;
        full = __any_sync(~0u, over);
        if (!full) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f);
            hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f);
          }
        }
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + kvAt(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
            mx[mt][0] = n0;
            mx[mt][1] = n1;
          } else {
            float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
            float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0;
            mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < D / 8; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
            }
            lsum0[mt] *= c0;
            lsum2[mt] *= c1;
          }
          hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f);
          hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f);
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
          mma16816Lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < D / 8; et += 2) {
          const int cur = (t * (D / 16) + (et >> 1)) & 1;
          if (et + 2 < D / 8)
            ldsm4t(vb[cur ^ 1], V + kvAt(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8));
          else if (t + 1 < BK / 16)
            ldsm4t(vb[cur ^ 1], V + kvAt((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
      }
    }
  }
  half2 ga[MT][D / 8], gb2[MT][D / 8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = ib(mt), i1 = i0 + 8;
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      ga[mt][et] = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
      gb2[mt][et] = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
    }
  }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      float gx = gateBias[h * D + e], gy = gateBias[h * D + e + 1];
      float2 a = __half22float2(ga[mt][et]), b2 = __half22float2(gb2[mt][et]);
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      half* Ys = (half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
        else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      const float z0 = emptyRow || ib(mt) >= lim ? 0.f : 1.f, z1 = emptyRow || ib(mt) + 8 >= lim ? 0.f : 1.f;
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * (D + 8) + e) =
          cv(z0 * f0.x * inv0 * sigm(a.x + gx), z0 * f0.y * inv0 * sigm(a.y + gy));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) =
          cv(z1 * f1.x * inv1 * sigm(b2.x + gx), z1 * f1.y * inv1 * sigm(b2.y + gy));
    }
  }
  static_assert((size_t)WARPS * RR * 16 * MT * (D + 8) * 2 <= 2 * STAGE, "the output staging fits in the stages");
  __syncwarp();
  {
    const half* Ys = (const half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
    constexpr int PER = D / 8, ROWS_AT = 32 / PER;
#pragma unroll
    for (int r0 = 0; r0 < 16 * MT; r0 += ROWS_AT) {
      int r = r0 + lane / PER, c = (lane % PER) * 8;
      int i = q0 + warp * 16 * MT + r;
      if (live && i < n)
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  }
}

// MODE 0: either body, as the block's rows need (one launch: a small grid, where a launch costs more than the 3% a
// second body's code costs); 1: the prefix body, a block with holes left to MODE 2, which does those blocks alone
// MODE 0: either body, as the block's rows need, the rows' keys scanned here (one launch: a small grid, where a launch
// costs more than the 3% a second body's code costs); 1: the prefix body, a block with holes left to MODE 2, which does
// those blocks alone (scanK's keys)
template <bool NB, class OT, int MODE, bool BB = false>
__global__ void __launch_bounds__(NT, CCK_ATTN_MINB)
attnK(const half* __restrict__ p, const half* __restrict__ bias, int biasStride, const bool* __restrict__ kmask,
      int2* __restrict__ keys, const int* __restrict__ limp, const float* __restrict__ gateBias, OT* __restrict__ out, int n, int heads,
      float scale, size_t rows, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw,
      bool trim) {
  const size_t nq = (n + BQ - 1) / BQ, perHead = (rows + RR - 1) / RR;
  auto rowsOf = [&](size_t b, size_t& r0, size_t& r1) { r0 = (b % perHead) * RR; r1 = r0 + 1 < rows ? r0 + 1 : r0; };
  auto holesOf = [](int2 k0, int2 k1) { return (k0.x > 0 && k0.y < k0.x) || (k1.x > 0 && k1.y < k1.x); };
  size_t b, qt, r0, r1;
  if constexpr (MODE == 2) {
    // one wave walking every block: those whose rows have holes run; none (MODE 1 left none) and it ends at once
    if (keys[rows].x == 0) return;
    const size_t total = nq * perHead * heads;
    for (size_t L = blockIdx.x; L < total; L += gridDim.x) {
      blockAt(rows, sw, nq, L, b, qt);
      rowsOf(b, r0, r1);
      const int2 k0 = keys[r0], k1 = keys[r1];
      if (holesOf(k0, k1)) {
        attnBody<NB, OT, true>(b, qt, k0, k1, p, bias, biasStride, kmask, keys, limp, gateBias, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, trim);
        __syncthreads();
      }
    }
    return;
  }
  blockAt(rows, sw, nq, (size_t)blockIdx.y * gridDim.x + blockIdx.x, b, qt);
  rowsOf(b, r0, r1);
  int2 k0, k1;
  if constexpr (MODE == 0) {
    // the two rows' masks scanned here: half the block a row (scanK's arithmetic)
    __shared__ int2 part[NT / 32];
    const int half_ = NT / 2, t = threadIdx.x % half_;
    const bool* m = kmask + (threadIdx.x < half_ ? r0 : r1) * (size_t)n;
    int last = 0, first = n;
    for (int j = t; j < n; j += half_) {
      if (m[j]) last = j + 1;
      else if (j < first) first = j;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      last = max(last, __shfl_xor_sync(~0u, last, o));
      first = min(first, __shfl_xor_sync(~0u, first, o));
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = make_int2(last, first);
    __syncthreads();
    constexpr int W = NT / 64;  // warps a row
    k0 = part[0]; k1 = part[W];
#pragma unroll
    for (int w = 1; w < W; ++w) {
      k0 = make_int2(max(k0.x, part[w].x), min(k0.y, part[w].y));
      k1 = make_int2(max(k1.x, part[W + w].x), min(k1.y, part[W + w].y));
    }
  } else {
    k0 = keys[r0]; k1 = keys[r1];
  }
  const bool holes = holesOf(k0, k1);
  if constexpr (MODE == 1) {
    if (holes && threadIdx.x == 0) keys[rows].x = 1;
    if (!holes) attnBody<NB, OT, false>(b, qt, k0, k1, p, bias, biasStride, kmask, keys, limp, gateBias, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, trim);
  } else {
    if (holes) attnBody<NB, OT, true, BB>(b, qt, k0, k1, p, bias, biasStride, kmask, keys, limp, gateBias, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, trim);
    else attnBody<NB, OT, false, BB>(b, qt, k0, k1, p, bias, biasStride, kmask, keys, limp, gateBias, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, trim);
  }
}

template <bool NB, class OT, int MODE, bool BB = false>
cudaError_t setSmem() {
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(attnK<NB, OT, MODE, BB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (e != cudaSuccess) return e;
    attr = true;
  }
  return cudaSuccess;
}

// below this many tokens one launch (MODE 0, the bias bf16 as given); from it scanK and MODES 1 and 2
constexpr int SMALL_N = 256;

template <bool NB, class OT>
cudaError_t launch(cudaStream_t st, const half* p, const half* bias, bool biasBf16, int ld, const bool* mask,
                   int2* keys, const int* lim, const float* gb, OT* out, int n, int heads, float scale, size_t rows,
                   size_t rs, size_t ps, size_t ors, size_t ops, bool trim) {
  dim3 grid((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
  const int sw = n >= 3500 ? 4 : 0;
  cudaError_t e;
  if (n < SMALL_N) {
    if (biasBf16) {
      if ((e = setSmem<NB, OT, 0, true>()) != cudaSuccess) return e;
      attnK<NB, OT, 0, true><<<grid, NT, SMEM, st>>>(p, bias, ld, mask, keys, lim, gb, out, n, heads, scale, rows, rs,
                                                     ps, ors, ops, sw, trim);
    } else {
      if ((e = setSmem<NB, OT, 0>()) != cudaSuccess) return e;
      attnK<NB, OT, 0><<<grid, NT, SMEM, st>>>(p, bias, ld, mask, keys, lim, gb, out, n, heads, scale, rows, rs, ps,
                                               ors, ops, sw, trim);
    }
  } else {
    if (biasBf16) return cudaErrorInvalidValue;  // (the f16 log2 bias from SMALL_N on: cuda_attn.attention)
    scanK<<<(unsigned)((rows + 7) / 8), 256, 0, st>>>(mask, keys, n, rows);
    if ((e = setSmem<NB, OT, 1>()) != cudaSuccess || (e = setSmem<NB, OT, 2>()) != cudaSuccess) return e;
    attnK<NB, OT, 1><<<grid, NT, SMEM, st>>>(p, bias, ld, mask, keys, lim, gb, out, n, heads, scale, rows, rs, ps, ors,
                                             ops, sw, trim);
    attnK<NB, OT, 2><<<4 * 108, NT, SMEM, st>>>(p, bias, ld, mask, keys, lim, gb, out, n, heads, scale, rows, rs, ps,
                                                ors, ops, sw, trim);
  }
  return cudaGetLastError();
}

// p [X, Y, 4, H, 32] f16; bias [H, n, ld] f16 (log2 domain) or, below SMALL_N tokens, bf16 (unscaled), or [0] for none; kmask [batches, n] bool; gate_bias [H, 32] f32;
// out [X, Y, H, 32] bf16 or f16. column: attend along X (batch Y).
// kmask [batches, n] bool, the keys; lim [1] s32: with trim, the queries from lim on and the rows with no key are zeros (packed_attention's trim)
ffi::Error attention(cudaStream_t stream, ffi::AnyBuffer p, ffi::AnyBuffer bias, ffi::Buffer<ffi::PRED> kmask,
                     ffi::Buffer<ffi::S32> lim, ffi::Buffer<ffi::F32> gate_bias, float scale, bool column, bool trim,
                     ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::Buffer<ffi::S32>> keys) {
  auto dp = p.dimensions();
  if (dp.size() != 5 || dp[2] != 4 || dp[4] != D || p.element_type() != ffi::DataType::F16)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckAttention: p [X, Y, 4, H, 32] f16");
  const size_t X = dp[0], Y = dp[1], H = dp[3];
  const size_t W = H * D, rows = column ? Y : X;
  const int n = (int)(column ? X : Y);
  if (kmask.dimensions().size() != 2 || (size_t)kmask.dimensions()[0] != rows || kmask.dimensions()[1] != n)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckAttention: kmask [batches, n] bool");
  if (gate_bias.element_count() != W) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckAttention: gate_bias");
  const bool nb = bias.element_count() == 0;
  int ld = 0;
  if (!nb) {
    auto db = bias.dimensions();
    if (db.size() != 3 || (size_t)db[0] != H || db[1] != n || db[2] < n || db[2] % 8 ||
        !(bias.element_type() == ffi::DataType::F16 || (bias.element_type() == ffi::DataType::BF16 && n < SMALL_N)))
      return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                        "CckAttention: bias [H, n, ld] f16 (log2 domain), or bf16 (unscaled) below 256 tokens; ld a "
                        "multiple of 8");
    ld = (int)db[2];
  }
  const size_t rs = column ? 4 * W : Y * 4 * W, ps = column ? Y * 4 * W : 4 * W;
  const size_t ors = column ? W : Y * W, ops = column ? Y * W : W;
  const half* pp = reinterpret_cast<const half*>(p.untyped_data());
  const half* bp = nb ? nullptr : reinterpret_cast<const half*>(bias.untyped_data());
  const bool bbf = !nb && bias.element_type() == ffi::DataType::BF16;
  const bool* lp = kmask.typed_data();
  if (keys->element_count() < 2 * rows + 2)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckAttention: keys workspace [2 batches + 2] s32");
  int2* kp = reinterpret_cast<int2*>(keys->typed_data());
  const int* mp = lim.typed_data();
  const float* gp = gate_bias.typed_data();
  cudaError_t err;
  if (out->element_type() == ffi::DataType::BF16) {
    auto* op = reinterpret_cast<__nv_bfloat16*>(out->untyped_data());
    err = nb ? launch<true>(stream, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim)
             : launch<false>(stream, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim);
  } else if (out->element_type() == ffi::DataType::F16) {
    auto* op = reinterpret_cast<half*>(out->untyped_data());
    err = nb ? launch<true>(stream, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim)
             : launch<false>(stream, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim);
  } else {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckAttention: out bf16 or f16");
  }
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(CckAttention, attention,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::PRED>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Attr<float>("scale")
                                  .Attr<bool>("column")
                                  .Attr<bool>("trim")
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::Buffer<ffi::S32>>(),
                              {ffi::Traits::kCmdBufferCompatible});
