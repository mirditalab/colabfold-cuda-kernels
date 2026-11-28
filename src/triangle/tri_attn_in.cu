// AF2's triangle attention input projection on sm_80+: LN(x) for x [n, n, 128] bf16, projected to ColabFold's packed
// q, k, v, gate p [n, n, 4, H, 32] f16 (CckAttention reads it in place) and to the pair bias, written straight into
// CckAttention's [H, n, ld] f16 log2 layout (the rows' padding unwritten: CckAttention reads no key from n on, n a
// multiple of 8) - transposed for the ending node (column), as ColabFold's swapaxes is.
//
// Adapted from LocalFold's CUDA AF2 (gridInK, af3/src/fusedtriangle.cuh): 8 warps, 128 rows a block, the rows'
// LayerNorm held as mma.sync A fragments, the [128, 512] weight streamed through shared memory 64 columns a stage
// (double-buffered by cp.async), each warp's output staged so a store is 16 bytes a lane; the bias projection ([128, 16],
// the heads zero-padded) on the same fragments after. ColabFold's Triton projection wrote the bias [H, n * n] in the
// pair's dtype, which an XLA pass then scaled, rounded to f16, padded and (for columns) transposed.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

#include "pair_common.cuh"

constexpr int C = 128, NQ = 4 * C, WARPS = 8, NC = 64, R = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, LDW = NC + 8;
constexpr int KS = C / 16, HMAX = 16;
constexpr float LOG2E = 1.4426950408889634f;
constexpr size_t smemBytes() {
  size_t xr = (size_t)R * LDX * 2, st = (size_t)C * LDW * 2, ys = (size_t)R * LDW * 2;
  return st + (xr > st + ys ? xr : st + ys);
}

__global__ void __launch_bounds__(NTH, 2)
triAttnInK(const __nv_bfloat16* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
           const half* __restrict__ Wq, const half* __restrict__ Wb, half* __restrict__ out, half* __restrict__ bias,
           int n, int heads, int ld, bool swap, float eps) {
  extern __shared__ __align__(16) unsigned char smem[];
  // stage 0 of Wst at smem[0 .. C LDW); the LN'd rows right after it in the prologue (over stage 1 and YsBase, which are
  // only written once every warp holds its fragments); the bias projection over stage 0 after the last chunk
  half* Wst = (half*)smem;
  half* Xs = Wst + C * LDW;
  half* YsBase = Wst + 2 * C * LDW;
  half* Wbs = Wst;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned rows = (unsigned)n * (unsigned)n;
  const unsigned row0 = blockIdx.x * R;
  constexpr int ITER = C * (NC / 8) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  auto issue = [&](int j, int st) {
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int k = k0 + it * (NTH / (NC / 8));
      cpAsync16(Wst + st * C * LDW + k * LDW + c0, Wq + (size_t)k * NQ + j * NC + c0, true);
    }
    cpCommit();
  };
  auto issueBias = [&] {
    const int kb0 = (int)threadIdx.x >> 1, cb0 = ((int)threadIdx.x & 1) * 8;
#pragma unroll
    for (int it = 0; it < C * 2 / NTH; ++it) {
      int k = kb0 + it * (NTH / 2);
      cpAsync16(Wbs + k * 24 + cb0, Wb + (size_t)k * HMAX + cb0, true);
    }
    cpCommit();
  };
  issue(0, 0);
  lnRows<C, R, WARPS>(x, [&](int r) { unsigned q = row0 + r; return q < rows ? (long long)q : -1ll; }, lnScale, lnOffset,
                      eps, Xs, LDX, warp, lane);
  cpWait0();
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  __syncthreads();
  constexpr int chunks = NQ / NC;
  issue(1, 1);
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    if (j > 0) {
      cpWait0();
      __syncthreads();
      if (j + 1 < chunks) issue(j + 1, st ^ 1);
      else issueBias();
    }
    const half* w = Wst + st * C * LDW;
    float acc[NC / 8][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f[2][4];
    ldsm4t(f[0], w + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        const int cur = (ks * (NC / 16) + n2) & 1;
        if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * LDW + cl);
        mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    // through the warp's own rows of YsBase, so a store is 16 bytes a lane, whole 128-byte rows
    half* Ys = YsBase + warp * 16 * LDW;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      int c = nt * 8 + tig * 2;
      *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const unsigned tileRow0 = row0 + warp * 16;
#pragma unroll
    for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
      int r = i * (32 / (NC / 8)) + r_base;
      unsigned row = tileRow0 + r;
      if (row < rows)
        *reinterpret_cast<uint4*>(out + (size_t)row * NQ + j * NC + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDW + c_out);
    }
    __syncwarp();
  }
  // the pair bias: heads <= 8 in one n-tile
  cpWait0();
  __syncthreads();
  float acc[2][4] = {};
  {
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f[2][4];
    ldsm4t(f[0], Wbs + kl * 24 + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl);
      mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
      if (heads > 8) mma16816(acc[1], xa[ks], f[cur][2], f[cur][3]);
    }
  }
  if (!swap) {
    // bias[h][i][j] for row (i, j): a head's 16 rows of the tile are 16 consecutive j, staged so each goes out whole
    half* Ys = YsBase + warp * 16 * 20;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      if (nt == 1 && heads <= 8) break;
      int h = nt * 8 + tig * 2;
      Ys[h * 20 + g] = __float2half(LOG2E * acc[nt][0]);
      Ys[(h + 1) * 20 + g] = __float2half(LOG2E * acc[nt][1]);
      Ys[h * 20 + g + 8] = __float2half(LOG2E * acc[nt][2]);
      Ys[(h + 1) * 20 + g + 8] = __float2half(LOG2E * acc[nt][3]);
    }
    __syncwarp();
    int r = lane & 15;
    unsigned q = row0 + warp * 16 + r;
    if (q < rows) {
      unsigned qa = q / (unsigned)n, qb = q - qa * (unsigned)n;
      size_t base = (size_t)qa * ld + qb, hStep = (size_t)n * ld;
      for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Ys[h * 20 + r];
    }
  } else {
    // the ending node's bias[h][j][i] for row (i, j)
    unsigned r0 = row0 + warp * 16 + g;
#pragma unroll
    for (int half8 = 0; half8 < 2; ++half8) {
      unsigned q = r0 + half8 * 8;
      if (q >= rows) continue;
      unsigned qa = q / (unsigned)n, qb = q - qa * (unsigned)n;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          int h = nt * 8 + tig * 2 + e;
          if (h < heads) bias[((size_t)h * n + qb) * ld + qa] = __float2half(LOG2E * acc[nt][half8 * 2 + e]);
        }
    }
  }
}

ffi::Error badArg(const char* what) { return ffi::Error(ffi::ErrorCode::kInvalidArgument, what); }

ffi::Error triAttnIn(cudaStream_t stream, ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::F32> lnScale,
                     ffi::Buffer<ffi::F32> lnOffset, ffi::Buffer<ffi::F16> w, ffi::Buffer<ffi::F16> wb, float eps,
                     bool column, ffi::Result<ffi::Buffer<ffi::F16>> p, ffi::Result<ffi::Buffer<ffi::F16>> bias) {
  auto dx = x.dimensions();
  if (dx.size() != 3 || dx[0] != dx[1] || dx[2] != C) return badArg("CckTriAttnIn: x [n, n, 128] bf16");
  const int n = (int)dx[0];
  if (lnScale.element_count() != C || lnOffset.element_count() != C || w.element_count() != (size_t)C * NQ ||
      wb.element_count() != (size_t)C * HMAX)
    return badArg("CckTriAttnIn: LN [128] f32, the q/k/v/gate weight [128, 512] f16, the bias weight [128, 16] f16");
  if (p->element_count() != (size_t)n * n * NQ) return badArg("CckTriAttnIn: p [n, n, 4, H, 32] f16");
  auto db = bias->dimensions();
  if (db.size() != 3 || db[1] != n || db[2] < n || db[2] % 8 || db[0] < 1 || db[0] > HMAX)
    return badArg("CckTriAttnIn: bias [H, n, ld] f16, H <= 16, ld a multiple of 8");
  const int heads = (int)db[0], ld = (int)db[2];
  const unsigned rows = (unsigned)n * (unsigned)n;
  const size_t smem = smemBytes();
  cudaError_t err = cudaFuncSetAttribute(triAttnInK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (err == cudaSuccess) {
    triAttnInK<<<(rows + R - 1) / R, NTH, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.typed_data()), lnScale.typed_data(), lnOffset.typed_data(),
        reinterpret_cast<const half*>(w.typed_data()), reinterpret_cast<const half*>(wb.typed_data()),
        reinterpret_cast<half*>(p->typed_data()), reinterpret_cast<half*>(bias->typed_data()), n, heads, ld, column, eps);
    err = cudaGetLastError();
  }
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(CckTriAttnIn, triAttnIn,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::BF16>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F16>>()
                                  .Arg<ffi::Buffer<ffi::F16>>()
                                  .Attr<float>("eps")
                                  .Attr<bool>("column")
                                  .Ret<ffi::Buffer<ffi::F16>>()
                                  .Ret<ffi::Buffer<ffi::F16>>(),
                              {ffi::Traits::kCmdBufferCompatible});
