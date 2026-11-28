import sys
p = sys.argv[1]; s = open(p).read()
start = s.index("#if CUDA_VERSION >= 13000\nusing CudaMemcpyBatchPtr = const void*;")
endmark = "#endif\n}\n#endif\n\n#if defined(USE_ROCM) && defined(HIP_VERSION)"
end = s.index(endmark) + len("#endif\n}\n")
new = '''// cudaMemcpyBatchAsync lost its trailing `failIdx` argument in CUDA 13. The symbol is resolved with dlsym from whichever
// libcudart the process has loaded (e.g. torch's wheel), which can differ from the CUDA_VERSION of the nvcc that compiled this
// file (nvcc 12.x + a CUDA 13 runtime is common). Choose the signature from the loaded runtime, not from the compile-time headers.
using CudaMemcpyBatchPtr = void*;
using CudaMemcpyBatchAsyncFn = void*;
using CudaMemcpyBatchAsyncFnV12 = cudaError_t (*)(
    void**, void**, size_t*, size_t, cudaMemcpyAttributes*, size_t*, size_t, size_t*, cudaStream_t);
using CudaMemcpyBatchAsyncFnV13 = cudaError_t (*)(
    void**, void**, size_t*, size_t, cudaMemcpyAttributes*, size_t*, size_t, cudaStream_t);

inline auto get_cuda_memcpy_batch_async() -> CudaMemcpyBatchAsyncFn {
  static CudaMemcpyBatchAsyncFn cuda_memcpy_batch_async = []() { return dlsym(RTLD_DEFAULT, "cudaMemcpyBatchAsync"); }();
  return cuda_memcpy_batch_async;
}

// Major version of the libcudart that provides cudaMemcpyBatchAsync (same dlsym lookup as the function itself).
inline auto loaded_cuda_runtime_version() -> int {
  static int version = []() {
    using GetVersionFn = cudaError_t (*)(int*);
    auto fn = reinterpret_cast<GetVersionFn>(dlsym(RTLD_DEFAULT, "cudaRuntimeGetVersion"));
    int v = 0;
    if (fn == nullptr || fn(&v) != cudaSuccess) return 0;
    return v;
  }();
  return version;
}

inline auto call_cuda_memcpy_batch_async(
    CudaMemcpyBatchAsyncFn copy_fn,
    CudaMemcpyBatchPtr* dsts,
    CudaMemcpyBatchPtr* srcs,
    size_t* sizes,
    size_t count,
    cudaMemcpyAttributes* attrs,
    size_t* attrs_idxs,
    size_t num_attrs,
    cudaStream_t stream) -> cudaError_t {
  if (loaded_cuda_runtime_version() >= 13000) {
    return reinterpret_cast<CudaMemcpyBatchAsyncFnV13>(copy_fn)(
        dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream);
  }
  size_t fail_idx = std::numeric_limits<size_t>::max();
  return reinterpret_cast<CudaMemcpyBatchAsyncFnV12>(copy_fn)(
      dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, &fail_idx, stream);
}
'''
open(p, "w").write(s[:start] + new + s[end:])
print("rewrote", p)
