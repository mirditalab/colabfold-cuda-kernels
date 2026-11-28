// AF2's MSA transition on sm_80+, in place on the bf16 MSA x [M, 256]:
//
//   x += ReLU(LN(x) W1 + b1) W2 + b2        W1 [256, 1024], W2 [1024, 256], all bf16
//
// as a LayerNorm kernel and two cuBLASLt GEMMs, the bias and ReLU in the first's epilogue and the bias and the residual
// (beta = 1, in place) in the second's (as LocalFold's CUDA AF2 runs it). One kernel holding a row block's 16 x 256
// output reads each 256-wide weight fragment for one MMA, which is what the Triton kernel does, 1.25x slower; XLA's own
// GEMMs leave the bias and ReLU as a pass of their own over the 1024-wide intermediate inside the model's layer scan.
// The cuBLASLt jax already loaded is opened at run time (fp8_contract.cpp's way), so the library still links libc only.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <map>
#include <mutex>
#include <tuple>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int C = 256, I = 1024;

struct Lt {
  decltype(&cublasLtCreate) create = nullptr;
  decltype(&cublasLtMatmulDescCreate) desc_create = nullptr;
  decltype(&cublasLtMatmulDescSetAttribute) desc_set = nullptr;
  decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
  decltype(&cublasLtMatmulPreferenceCreate) pref_create = nullptr;
  decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set = nullptr;
  decltype(&cublasLtMatmulPreferenceDestroy) pref_destroy = nullptr;
  decltype(&cublasLtMatmulAlgoGetHeuristic) heuristic = nullptr;
  decltype(&cublasLtMatmul) matmul = nullptr;
  cublasLtHandle_t handle = nullptr;
};

const Lt* lt() {
  static const Lt* loaded = []() -> const Lt* {
    static Lt l;
    void* so = nullptr;
    for (const char* name : {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"}) {
      so = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
      if (so == nullptr) so = dlopen(name, RTLD_NOW | RTLD_LOCAL);
      if (so != nullptr) break;
    }
    if (so == nullptr) return nullptr;
#define CCK_SYM(field, name) \
  if ((l.field = reinterpret_cast<decltype(l.field)>(dlsym(so, #name))) == nullptr) return nullptr;
    CCK_SYM(create, cublasLtCreate)
    CCK_SYM(desc_create, cublasLtMatmulDescCreate)
    CCK_SYM(desc_set, cublasLtMatmulDescSetAttribute)
    CCK_SYM(layout_create, cublasLtMatrixLayoutCreate)
    CCK_SYM(pref_create, cublasLtMatmulPreferenceCreate)
    CCK_SYM(pref_set, cublasLtMatmulPreferenceSetAttribute)
    CCK_SYM(pref_destroy, cublasLtMatmulPreferenceDestroy)
    CCK_SYM(heuristic, cublasLtMatmulAlgoGetHeuristic)
    CCK_SYM(matmul, cublasLtMatmul)
#undef CCK_SYM
    if (l.create(&l.handle) != CUBLAS_STATUS_SUCCESS) return nullptr;
    return &l;
  }();
  return loaded;
}

struct Plan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  cublasLtMatmulAlgo_t algo;
  size_t workspace;
};

// column-major D [n, m] = A [n, k] B [k, m] (+ C): the row-major [m, k] . [k, n] = [m, n] read as transposes.
// relu: the first GEMM's bias and ReLU epilogue; else the bias alone (the second, its C the residual)
const Plan* plan(const Lt& l, int n, int k, int m, bool relu, size_t workspace) {
  static std::mutex mu;
  static std::map<std::tuple<int, int, int, bool, size_t>, Plan> plans;
  std::lock_guard<std::mutex> lock(mu);
  const auto key = std::make_tuple(n, k, m, relu, workspace);
  if (auto it = plans.find(key); it != plans.end()) return &it->second;
  Plan p{};
  const cublasOperation_t op_n = CUBLAS_OP_N;
  const cublasLtEpilogue_t epi = relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
  const cudaDataType_t bf = CUDA_R_16BF;
  if (l.desc_create(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      l.desc_set(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
      l.desc_set(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
      l.desc_set(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) != CUBLAS_STATUS_SUCCESS ||
      l.desc_set(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bf, sizeof(bf)) != CUBLAS_STATUS_SUCCESS)
    return nullptr;
  if (l.layout_create(&p.la, CUDA_R_16BF, n, k, n) != CUBLAS_STATUS_SUCCESS ||
      l.layout_create(&p.lb, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
      l.layout_create(&p.lc, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS)
    return nullptr;
  cublasLtMatmulPreference_t pref;
  if (l.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) return nullptr;
  l.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace));
  cublasLtMatmulHeuristicResult_t res;
  int found = 0;
  const bool ok = l.heuristic(l.handle, p.op, p.la, p.lb, p.lc, p.lc, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS;
  l.pref_destroy(pref);
  if (!ok || found == 0) return nullptr;
  p.algo = res.algo;
  p.workspace = res.workspaceSize;
  return &plans.emplace(key, p).first->second;
}

// LayerNorm, a warp a row of 256 (8 channels a lane), bf16 in and out, f32 statistics
__global__ void __launch_bounds__(256) lnK(const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale,
                                          const float* __restrict__ offset, __nv_bfloat16* __restrict__ y,
                                          size_t rows, float eps) {
  const size_t row = (size_t)blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31, c = lane * 8;
  const uint4 w = *reinterpret_cast<const uint4*>(x + row * C + c);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&w);
  float v[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(h[e]);
    v[2 * e] = f.x; v[2 * e + 1] = f.y;
  }
  float s = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) s += v[e];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.f / C);
  float q = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) { v[e] -= mean; q += v[e] * v[e]; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  const float rs = rsqrtf(q * (1.f / C) + eps);
  uint4 out;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int e = 0; e < 4; ++e)
    oh[e] = __floats2bfloat162_rn(v[2 * e] * rs * scale[c + 2 * e] + offset[c + 2 * e],
                                  v[2 * e + 1] * rs * scale[c + 2 * e + 1] + offset[c + 2 * e + 1]);
  *reinterpret_cast<uint4*>(y + row * C + c) = out;
}

// y: LN(x) already made (bf16 [M, 256], the MSA column attention's output projection emits it), or [0] to make it here
ffi::Error msa_transition(cudaStream_t stream, ffi::AnyBuffer x, ffi::AnyBuffer y, ffi::Buffer<ffi::F32> scale,
                          ffi::Buffer<ffi::F32> offset, ffi::AnyBuffer w1, ffi::AnyBuffer b1, ffi::AnyBuffer w2,
                          ffi::AnyBuffer b2, float eps, ffi::Result<ffi::AnyBuffer> out,
                          ffi::Result<ffi::AnyBuffer> yws, ffi::Result<ffi::AnyBuffer> hws,
                          ffi::Result<ffi::AnyBuffer> ws) {
  const auto dx = x.dimensions();
  const bool bf = x.element_type() == ffi::DataType::BF16 && w1.element_type() == ffi::DataType::BF16 &&
                  b1.element_type() == ffi::DataType::BF16 && w2.element_type() == ffi::DataType::BF16 &&
                  b2.element_type() == ffi::DataType::BF16;
  if (dx.size() != 2 || dx[1] != C || !bf || out->untyped_data() != x.untyped_data())
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckMsaTransition: bf16 x [M, 256] aliased to the output");
  if (w1.element_count() != (size_t)C * I || b1.element_count() != I || w2.element_count() != (size_t)I * C ||
      b2.element_count() != C || scale.element_count() != C || offset.element_count() != C)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckMsaTransition: 256 channels, a 1024-wide intermediate");
  const size_t m = dx[0];
  if (yws->size_bytes() < m * C * 2 || hws->size_bytes() < m * I * 2)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckMsaTransition: workspace too small");
  const Lt* l = lt();
  if (l == nullptr) return ffi::Error(ffi::ErrorCode::kUnavailable, "CckMsaTransition: no cuBLASLt in this process");
  const Plan* p1 = plan(*l, I, C, (int)m, true, ws->size_bytes());
  const Plan* p2 = plan(*l, C, I, (int)m, false, ws->size_bytes());
  if (p1 == nullptr || p2 == nullptr)
    return ffi::Error(ffi::ErrorCode::kUnimplemented, "CckMsaTransition: cuBLASLt has no such GEMM here");
  auto* xp = reinterpret_cast<__nv_bfloat16*>(out->untyped_data());
  const bool given = y.element_count() > 0;
  if (given && (y.element_count() != m * C || y.element_type() != ffi::DataType::BF16))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckMsaTransition: y [M, 256] bf16");
  auto* yp = given ? reinterpret_cast<__nv_bfloat16*>(y.untyped_data())
                   : reinterpret_cast<__nv_bfloat16*>(yws->untyped_data());
  if (!given) lnK<<<(unsigned)((m + 7) / 8), 256, 0, stream>>>(xp, scale.typed_data(), offset.typed_data(), yp, m, eps);
  const float one = 1.f, zero = 0.f;
  const void* b1p = b1.untyped_data();
  const void* b2p = b2.untyped_data();
  if (l->desc_set(p1->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &b1p, sizeof(b1p)) != CUBLAS_STATUS_SUCCESS ||
      l->desc_set(p2->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &b2p, sizeof(b2p)) != CUBLAS_STATUS_SUCCESS)
    return ffi::Error(ffi::ErrorCode::kInternal, "CckMsaTransition: bias");
  // h^T [1024, m] = ReLU(W1^T [1024, 256] y^T [256, m] + b1)
  if (l->matmul(l->handle, p1->op, &one, w1.untyped_data(), p1->la, yp, p1->lb, &zero, hws->untyped_data(), p1->lc,
                hws->untyped_data(), p1->lc, &p1->algo, ws->untyped_data(), p1->workspace, stream) !=
      CUBLAS_STATUS_SUCCESS)
    return ffi::Error(ffi::ErrorCode::kInternal, "CckMsaTransition: first GEMM");
  // x^T [256, m] += W2^T [256, 1024] h^T [1024, m] + b2
  if (l->matmul(l->handle, p2->op, &one, w2.untyped_data(), p2->la, hws->untyped_data(), p2->lb, &one, xp, p2->lc, xp,
                p2->lc, &p2->algo, ws->untyped_data(), p2->workspace, stream) != CUBLAS_STATUS_SUCCESS)
    return ffi::Error(ffi::ErrorCode::kInternal, "CckMsaTransition: second GEMM");
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
  return ffi::Error::Success();
}

}  // namespace

// The bias pointers are set on the plans at each call: the plans (and their descriptors) are shared by every call of a
// shape, so a command buffer that captured one call reads whichever biases the last call set - not command-buffer safe.
XLA_FFI_DEFINE_HANDLER_SYMBOL(CckMsaTransition, msa_transition,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Attr<float>("eps")
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());
