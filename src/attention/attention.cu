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

// two query tiles a warp (every K and V fragment from shared memory feeds both) from SMALL_N tokens; one below, where a
// 64-query block pads a short sequence most (72 tokens: 10.5 against 12.6 us a launch)
#define CCK_ATTN_NS mt2
#define CCK_ATTN_MT 2
#include "attention_impl.cuh"
#undef CCK_ATTN_NS
#undef CCK_ATTN_MT
#define CCK_ATTN_NS mt1
#define CCK_ATTN_MT 1
#include "attention_impl.cuh"
#undef CCK_ATTN_NS
#undef CCK_ATTN_MT

namespace {

using mt2::SMALL_N;
using mt2::D;

#define LAUNCH(NBV, ...) (n < SMALL_N ? mt1::launch<NBV>(stream, __VA_ARGS__) : mt2::launch<NBV>(stream, __VA_ARGS__))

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
    err = nb ? LAUNCH(true, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim)
             : LAUNCH(false, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim);
  } else if (out->element_type() == ffi::DataType::F16) {
    auto* op = reinterpret_cast<half*>(out->untyped_data());
    err = nb ? LAUNCH(true, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim)
             : LAUNCH(false, pp, bp, bbf, ld, lp, kp, mp, gp, op, n, (int)H, scale, rows, rs, ps, ors, ops, trim);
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
