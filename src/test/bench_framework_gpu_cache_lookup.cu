// Lookup microbenchmark for the framework GPU cache hit path.
//
// It is not a ctest: it reports timings that only make sense as a before/after
// comparison on the same GPU. QueryGpuCache waits for the miss count, so the
// reported wall time covers the kernel plus that one host wait, exactly what a
// cache-aware lookup pays.

#include "framework/cache/gpu_embedding_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace {

namespace cache = recstore::framework::gpu;

void Check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t mid = values.size() / 2;
  return values.size() % 2 ? values[mid]
                           : 0.5 * (values[mid - 1] + values[mid]);
}

} // namespace

int main(int argc, char** argv) {
  const size_t rows    = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 8192;
  const size_t repeats = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 200;
  const size_t warmups = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 20;
  constexpr int64_t kDim      = 128;
  constexpr int64_t kCapacity = 1 << 20;

  Check(cudaSetDevice(0));
  cache::EnableGpuCache(kCapacity, kDim, 0);

  std::vector<int64_t> host_keys(rows);
  std::vector<float> host_values(rows * kDim);
  for (size_t i = 0; i < rows; ++i) {
    // Unique by construction: a collision would make the no-evict prefill
    // report "already resident" and fail the harness.
    host_keys[i] = 1 + static_cast<int64_t>(i) * 131;
    for (int64_t d = 0; d < kDim; ++d) {
      host_values[i * kDim + d] =
          static_cast<float>((i * kDim + d) % 97) * 0.5f;
    }
  }

  int64_t* device_keys         = nullptr;
  float* device_values         = nullptr;
  float* device_out            = nullptr;
  uint64_t* device_positions   = nullptr;
  int64_t* device_missing_keys = nullptr;
  size_t* device_missing_count = nullptr;
  Check(cudaMalloc(&device_keys, rows * sizeof(int64_t)));
  Check(cudaMalloc(&device_values, rows * kDim * sizeof(float)));
  Check(cudaMalloc(&device_out, rows * kDim * sizeof(float)));
  Check(cudaMalloc(&device_positions, rows * sizeof(uint64_t)));
  Check(cudaMalloc(&device_missing_keys, rows * sizeof(int64_t)));
  Check(cudaMalloc(&device_missing_count, sizeof(size_t)));
  Check(cudaMemcpy(device_keys,
                   host_keys.data(),
                   rows * sizeof(int64_t),
                   cudaMemcpyHostToDevice));
  Check(cudaMemcpy(device_values,
                   host_values.data(),
                   rows * kDim * sizeof(float),
                   cudaMemcpyHostToDevice));

  cudaStream_t stream = nullptr;
  Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cache::CacheContext context{0, stream};

  bool* inserted = nullptr;
  Check(cudaMalloc(&inserted, rows * sizeof(bool)));
  cache::FillGpuCacheNoEvict(
      device_keys, rows, device_values, kDim, inserted, context);
  Check(cudaStreamSynchronize(stream));
  std::vector<uint8_t> mask(rows);
  Check(cudaMemcpy(
      mask.data(), inserted, rows * sizeof(bool), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < rows; ++i) {
    if (!mask[i]) {
      std::fprintf(stderr, "prefill failed for row %zu\n", i);
      return 1;
    }
  }

  const cache::LookupBuffers buffers{
      device_out, device_positions, device_missing_keys, device_missing_count};
  for (size_t i = 0; i < warmups; ++i) {
    cache::QueryGpuCache(device_keys, rows, kDim, buffers, context);
  }

  std::vector<double> micros;
  micros.reserve(repeats);
  for (size_t i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    const size_t missing =
        cache::QueryGpuCache(device_keys, rows, kDim, buffers, context);
    const auto stop = std::chrono::steady_clock::now();
    if (missing != 0) {
      std::fprintf(stderr, "unexpected %zu misses\n", missing);
      return 1;
    }
    micros.push_back(
        std::chrono::duration<double, std::micro>(stop - start).count());
  }

  const double median = Median(micros);
  const double best   = *std::min_element(micros.begin(), micros.end());
  std::printf(
      "rows=%zu dim=%lld repeats=%zu median_us=%.2f min_us=%.2f "
      "median_ns_per_row=%.2f min_ns_per_row=%.2f\n",
      rows,
      static_cast<long long>(kDim),
      repeats,
      median,
      best,
      median * 1000.0 / static_cast<double>(rows),
      best * 1000.0 / static_cast<double>(rows));

  cache::DisableGpuCache();
  Check(cudaStreamDestroy(stream));
  Check(cudaFree(device_keys));
  Check(cudaFree(device_values));
  Check(cudaFree(device_out));
  Check(cudaFree(device_positions));
  Check(cudaFree(device_missing_keys));
  Check(cudaFree(device_missing_count));
  Check(cudaFree(inserted));
  return 0;
}
