#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <cstdio>
#include <mutex>

#include "storage/gpu_cache/nv_gpu_cache.hpp"
#include "storage/gpu_cache/gpu_cache_nohash.h"

namespace recstore {
struct CacheQueryResult : public torch::CustomClassHolder {
  CacheQueryResult(torch::Tensor values,
                   torch::Tensor missing_index,
                   torch::Tensor missing_keys)
      : values_(values),
        missing_index_(missing_index),
        missing_keys_(missing_keys) {}

  std::string __repr__() const {
    std::stringstream ss;
    ss << "CacheQueryResult(values=" << values_ << ", missing_index="
       << missing_index_ << ", missing_keys=" << missing_keys_ << ")";
    return ss.str();
  }

  torch::Tensor values() { return values_; }
  torch::Tensor missing_index() { return missing_index_; }
  torch::Tensor missing_keys() { return missing_keys_; }

  torch::Tensor values_;
  torch::Tensor missing_index_;
  torch::Tensor missing_keys_;
};

class GpuCache : public torch::CustomClassHolder {
  using key_t                            = int64_t;
  constexpr static int set_associativity = 2;
  constexpr static int WARP_SIZE         = 32;
  constexpr static int bucket_size       = WARP_SIZE * set_associativity;

public:
  GpuCache(int64_t num_items, int64_t emb_dim)
      : emb_dim(emb_dim),
        cache((num_items + bucket_size - 1) / bucket_size, emb_dim) {}

  c10::intrusive_ptr<CacheQueryResult>
  Query(torch::Tensor keys, torch::Tensor values) {
    // Serialize Query against Replace on this instance: get_kernel relies on
    // host-side serialization, and this cache does not go through
    // gpu::WithCache.
    std::lock_guard<std::mutex> lock(mu_);
    // std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> Query(
    // torch::Tensor keys) {

    torch::Device device = keys.device();
    TORCH_CHECK(device.is_cuda(),
                "The tensor of requested indices must be on GPU.");
    c10::cuda::CUDAGuard device_guard(device);
    SetDeviceLocked(device);
    const cudaStream_t stream = at::cuda::getDefaultCUDAStream(device.index());

    TORCH_CHECK(keys.scalar_type() == torch::kLong,
                "The tensor of requested indices must be of type int64.");

    // torch::Tensor values = at::zeros(
    //     torch::IntArrayRef({(int64_t)keys.sizes()[0], (int64_t)emb_dim}),
    //     at::TensorOptions().dtype(torch::kFloat).device(device));

    torch::Tensor missing_index =
        torch::zeros(torch::IntArrayRef({(int64_t)keys.sizes()[0]}),
                     at::TensorOptions().dtype(torch::kLong).device(device));

    torch::Tensor missing_keys = torch::zeros_like(keys);
    torch::Tensor missing_len =
        at::zeros(1, at::TensorOptions().dtype(torch::kLong).device(device));

    WaitForPreviousLocked(stream);
    cache.Query(
        static_cast<const key_t*>(keys.data_ptr<key_t>()),
        keys.sizes()[0],
        static_cast<float*>(values.data_ptr<float>()),
        (uint64_t*)(missing_index.data_ptr<int64_t>()),
        static_cast<key_t*>(missing_keys.data_ptr<key_t>()),
        (uint64_t*)missing_len.data_ptr<int64_t>(),
        stream);
    RecordOnStreamLocked(stream);

    auto missing_len_host = missing_len.cpu().item<int64_t>();

    TORCH_CHECK(missing_len_host >= 0, "");
    TORCH_CHECK(missing_len_host <= keys.sizes()[0], "");

    torch::Tensor ret_missing_index =
        missing_index.slice(0, 0, missing_len_host);
    torch::Tensor ret_missing_key = missing_keys.slice(0, 0, missing_len_host);

    return c10::make_intrusive<CacheQueryResult>(
        values, ret_missing_index, ret_missing_key);
  }

  void Replace(torch::Tensor keys, torch::Tensor values) {
    std::lock_guard<std::mutex> lock(mu_);
    TORCH_CHECK(keys.scalar_type() == torch::kLong,
                "The tensor of requested indices must be of type int64.");
    TORCH_CHECK(keys.sizes()[0] == values.sizes()[0],
                "First dimensions of keys and values must match");
    TORCH_CHECK(values.sizes()[1] == emb_dim,
                "Embedding dimension must match ");

    torch::Device device = keys.device();
    TORCH_CHECK(device.is_cuda(),
                "The tensor of requested indices must be on GPU.");
    c10::cuda::CUDAGuard device_guard(device);
    SetDeviceLocked(device);
    const cudaStream_t stream = at::cuda::getDefaultCUDAStream(device.index());

    WaitForPreviousLocked(stream);
    cache.Replace(keys.data_ptr<key_t>(),
                  keys.sizes()[0],
                  values.data_ptr<float>(),
                  stream);
    RecordOnStreamLocked(stream);
  }

  virtual ~GpuCache() {
    if (last_event_ == nullptr) {
      return;
    }
    // Synchronize before member `cache` frees GPU memory (Replace is async),
    // and avoid throwing CUDAGuard inside a noexcept destructor during
    // teardown.
    int prev_device       = -1;
    const bool got_device = cudaGetDevice(&prev_device) == cudaSuccess;
    const bool switched =
        got_device && device_ >= 0 && prev_device != device_ &&
        cudaSetDevice(device_) == cudaSuccess;
    // Tear the event down even when the device switch failed; skipping it
    // would leak the handle and leave a pending Replace undrained.
    (void)cudaEventSynchronize(last_event_);
    if (cudaError_t sync_error = cudaGetLastError()) {
      std::fprintf(stderr,
                   "GpuCache teardown lost a pending operation: %s\n",
                   cudaGetErrorString(sync_error));
    }
    (void)cudaEventDestroy(last_event_);
    last_event_ = nullptr;
    if (switched) {
      (void)cudaSetDevice(prev_device);
    }
  }

private:
  static void CheckCuda(cudaError_t status) {
    TORCH_CHECK(
        status == cudaSuccess, "CUDA error: ", cudaGetErrorString(status));
  }

  void SetDeviceLocked(const torch::Device& device) {
    if (device_ < 0) {
      device_ = device.index();
    } else {
      TORCH_CHECK(device_ == device.index(),
                  "GpuCache device mismatch: expected ",
                  device_,
                  ", got ",
                  device.index());
    }
  }

  // Chain this instance's previous operation onto `stream`. Both Query and
  // Replace run on a caller stream, and per-thread default streams or an
  // explicit stream must not reorder a fill against the query it follows.
  void WaitForPreviousLocked(cudaStream_t stream) {
    if (last_event_ == nullptr) {
      CheckCuda(cudaEventCreateWithFlags(&last_event_, cudaEventDisableTiming));
      return;
    }
    CheckCuda(cudaStreamWaitEvent(stream, last_event_, 0));
  }

  void RecordOnStreamLocked(cudaStream_t stream) {
    CheckCuda(cudaEventRecord(last_event_, stream));
  }

  std::mutex mu_;
  cudaEvent_t last_event_ = nullptr;
  int device_             = -1;
  size_t emb_dim;
  gpu_cache::gpu_cache<key_t,
                       uint64_t,
                       std::numeric_limits<key_t>::max(),
                       set_associativity,
                       WARP_SIZE>
      cache;
};

} // namespace recstore