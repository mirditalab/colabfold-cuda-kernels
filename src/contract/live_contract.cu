// The triangle multiplication's contraction over a bucketed fold's live length: out[c] = a[c] b[c]^T (outgoing) or
// a[c]^T b[c] (incoming) over the leading round_up(live, 32) rows, columns and depth; the rest is not written. f16
// comes out f32 (its sums overflow f16). live is read on the device, so one compiled fold serves its whole bucket.
// A CUTLASS grouped GEMM, one group per channel, its problem sizes written on the device by a one-block kernel.
#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using RowMajor = cutlass::layout::RowMajor;
using ColumnMajor = cutlass::layout::ColumnMajor;

// each card's tensor-core MMA: Volta m8n8k4, Turing m16n8k8, Ampere on m16n8k16 with cp.async's four stages
template <int CC> struct Mma;
template <> struct Mma<70> { using Arch = cutlass::arch::Sm70; using Shape = cutlass::gemm::GemmShape<8, 8, 4>;
                             static constexpr int kStages = 2; };
template <> struct Mma<75> { using Arch = cutlass::arch::Sm75; using Shape = cutlass::gemm::GemmShape<16, 8, 8>;
                             static constexpr int kStages = 2; };
template <> struct Mma<80> { using Arch = cutlass::arch::Sm80; using Shape = cutlass::gemm::GemmShape<16, 8, 16>;
                             static constexpr int kStages = 4; };

// 128 x 128 tiles: a 256-row tile would compute the padding up to its edge
template <int CC, class T, class D, class LA, class LB>
using Grouped = cutlass::gemm::device::GemmGrouped<typename cutlass::gemm::kernel::DefaultGemmGrouped<
    T, LA, cutlass::ComplexTransform::kNone, 8, T, LB, cutlass::ComplexTransform::kNone, 8, D, RowMajor, float,
    cutlass::arch::OpClassTensorOp, typename Mma<CC>::Arch, cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, typename Mma<CC>::Shape,
    cutlass::epilogue::thread::LinearCombination<D, 16 / sizeof(D), float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, Mma<CC>::kStages,
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel>;

// the depth rounded to the 32-row K tile: a partial first tile shifts every later load off its 128-byte line
constexpr int kRound = 32;

// the workspace a call needs for c channels: sizes, then the three pointer and three leading-dimension arrays
size_t workspace_bytes(int c) {
    return size_t(c) * (sizeof(cutlass::gemm::GemmCoord) + 3 * sizeof(void*) + 3 * sizeof(int64_t)) + 64;
}

struct Arrays {
    cutlass::gemm::GemmCoord* sizes;
    void** pa;
    void** pb;
    void** pd;
    int64_t* lda;
    int64_t* ldb;
    int64_t* ldd;
};

Arrays carve(void* ws, int c) {
    char* p = static_cast<char*>(ws);
    auto take = [&](size_t bytes) { char* q = p; p += (bytes + 15) & ~size_t(15); return q; };
    Arrays a;
    a.pa = reinterpret_cast<void**>(take(c * sizeof(void*)));
    a.pb = reinterpret_cast<void**>(take(c * sizeof(void*)));
    a.pd = reinterpret_cast<void**>(take(c * sizeof(void*)));
    a.lda = reinterpret_cast<int64_t*>(take(c * sizeof(int64_t)));
    a.ldb = reinterpret_cast<int64_t*>(take(c * sizeof(int64_t)));
    a.ldd = reinterpret_cast<int64_t*>(take(c * sizeof(int64_t)));
    a.sizes = reinterpret_cast<cutlass::gemm::GemmCoord*>(take(c * sizeof(cutlass::gemm::GemmCoord)));
    return a;
}

struct Shape {
    int c, i, j, k;           // channels, out rows, out columns, depth
    int64_t lda, ldb, ldd;    // leading dimensions
    int64_t sa, sb, sd;       // channel strides, elements
};

__global__ void prep(const int* live, Shape s, const char* a, const char* b, char* d, int d_bytes, Arrays w) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= s.c) return;
    const int e = (*live + kRound - 1) / kRound * kRound;
    w.sizes[g] = cutlass::gemm::GemmCoord(min(e, s.i), min(e, s.j), min(e, s.k));
    // two-byte operands
    w.pa[g] = const_cast<char*>(a) + g * s.sa * 2;
    w.pb[g] = const_cast<char*>(b) + g * s.sb * 2;
    w.pd[g] = d + g * s.sd * d_bytes;
    w.lda[g] = s.lda;
    w.ldb[g] = s.ldb;
    w.ldd[g] = s.ldd;
}

// the MMA the current device runs (70, 75 or 80), a device each; CCK_LIVE_MMA forces an older one, which newer cards
// also run (tests on one card)
int mma_arch() {
    static std::mutex mu;
    static std::map<int, int> arch;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    auto it = arch.find(dev);
    if (it == arch.end()) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const int cc = major * 10 + minor;
        int mma = cc >= 80 ? 80 : cc >= 75 ? 75 : 70;
        const char* force = std::getenv("CCK_LIVE_MMA");
        if (force && *force) mma = std::min(mma, std::atoi(force) >= 75 ? 75 : 70);
        it = arch.emplace(dev, mma).first;
    }
    return it->second;
}

// threadblocks for the persistent scheduler, a device each
template <class G>
int threadblocks() {
    static std::mutex mu;
    static std::map<int, int> count;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    auto it = count.find(dev);
    if (it == count.end()) it = count.emplace(dev, G::sufficient()).first;
    return it->second;
}

template <class G>
ffi::Error run(cudaStream_t stream, const Shape& s, const void* a, const void* b, const int* live, void* d, void* ws) {
    using A = typename G::ElementA;
    using B = typename G::ElementB;
    using D = typename G::ElementC;
    Arrays w = carve(ws, s.c);
    prep<<<(s.c + 127) / 128, 128, 0, stream>>>(live, s, static_cast<const char*>(a), static_cast<const char*>(b),
                                                 static_cast<char*>(d), int(sizeof(D)), w);
    typename G::EpilogueOutputOp::Params ep(1.0f, 0.0f);
    typename G::Arguments args(w.sizes, s.c, threadblocks<G>(), ep, reinterpret_cast<A**>(w.pa),
                               reinterpret_cast<B**>(w.pb), reinterpret_cast<D**>(w.pd), reinterpret_cast<D**>(w.pd),
                               w.lda, w.ldb, w.ldd, w.ldd);
    G gemm;
    if (gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess ||
        gemm.run(stream) != cutlass::Status::kSuccess) {
        return ffi::Error(ffi::ErrorCode::kInternal, "CckLiveContract: CUTLASS grouped GEMM failed");
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
    return ffi::Error::Success();
}

ffi::Error live_contract(cudaStream_t stream, ffi::AnyBuffer a, ffi::AnyBuffer b, ffi::Buffer<ffi::S32> live,
                         bool incoming, ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> ws) {
    const auto da = a.dimensions(), db = b.dimensions(), dd = out->dimensions();
    if (da.size() != 3 || db.size() != 3 || dd.size() != 3 || live.element_count() != 1) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: a, b and out [C, ., .], live [1]");
    }
    Shape s{};
    s.c = int(da[0]);
    if (incoming) {  // a [C, K, I], b [C, K, J]: both I and J contiguous
        s.k = int(da[1]), s.i = int(da[2]), s.j = int(db[2]);
        s.lda = s.i, s.ldb = s.j;
        if (db[1] != s.k) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: mismatched depth");
    } else {         // a [C, I, K], b [C, J, K]: both K contiguous
        s.i = int(da[1]), s.k = int(da[2]), s.j = int(db[1]);
        s.lda = s.k, s.ldb = s.k;
        if (db[2] != s.k) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: mismatched depth");
    }
    s.ldd = s.j;
    s.sa = int64_t(da[1]) * da[2], s.sb = int64_t(db[1]) * db[2], s.sd = int64_t(s.i) * s.j;
    if (db[0] != s.c || dd[0] != s.c || dd[1] != s.i || dd[2] != s.j) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: mismatched shapes");
    }
    if (ws->size_bytes() < workspace_bytes(s.c)) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: workspace too small");
    }
    const ffi::DataType ta = a.element_type();
    const ffi::DataType td = ta == ffi::DataType::F16 ? ffi::DataType::F32 : ta;
    if (b.element_type() != ta || out->element_type() != td) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: a and b of one type, out f32 for f16");
    }
    // 16-byte accesses: every contiguous extent a multiple of 8
    if (s.lda % 8 || s.ldb % 8 || s.ldd % 8) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: rows must be 16 bytes");
    }
    const void *pa = a.untyped_data(), *pb = b.untyped_data();
    void *d = out->untyped_data(), *w = ws->untyped_data();
    const int* l = live.typed_data();
    using bf16 = cutlass::bfloat16_t;
    using f16 = cutlass::half_t;
    const int cc = mma_arch();
    if (ta == ffi::DataType::BF16 && cc == 80) {
        return incoming ? run<Grouped<80, bf16, bf16, ColumnMajor, RowMajor>>(stream, s, pa, pb, l, d, w)
                        : run<Grouped<80, bf16, bf16, RowMajor, ColumnMajor>>(stream, s, pa, pb, l, d, w);
    }
    if (ta == ffi::DataType::F16) {
        switch (cc) {
        case 70: return incoming ? run<Grouped<70, f16, float, ColumnMajor, RowMajor>>(stream, s, pa, pb, l, d, w)
                                 : run<Grouped<70, f16, float, RowMajor, ColumnMajor>>(stream, s, pa, pb, l, d, w);
        case 75: return incoming ? run<Grouped<75, f16, float, ColumnMajor, RowMajor>>(stream, s, pa, pb, l, d, w)
                                 : run<Grouped<75, f16, float, RowMajor, ColumnMajor>>(stream, s, pa, pb, l, d, w);
        default: return incoming ? run<Grouped<80, f16, float, ColumnMajor, RowMajor>>(stream, s, pa, pb, l, d, w)
                                 : run<Grouped<80, f16, float, RowMajor, ColumnMajor>>(stream, s, pa, pb, l, d, w);
        }
    }
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "CckLiveContract: bf16 (sm_80 on) or f16");
}

}  // namespace

extern "C" size_t CckLiveContractWorkspace(int channels) { return workspace_bytes(channels); }

XLA_FFI_DEFINE_HANDLER_SYMBOL(CckLiveContract, live_contract,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Attr<bool>("incoming")
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>(),
                              {ffi::Traits::kCmdBufferCompatible});
#endif
