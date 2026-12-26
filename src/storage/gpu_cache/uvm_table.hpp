/*
 * Copyright (c) 2023, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include "nv_util.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace gpu_cache {

template <typename key_type, typename index_type>
class HashBlock {
public:
  key_type* keys;
  size_t num_sets;
  size_t capacity;

  HashBlock(size_t expected_capacity, int set_size, int batch_size);
  ~HashBlock();
  void add(const key_type* new_keys,
           const size_t num_keys,
           key_type* missing_keys,
           int* num_missing_keys,
           cudaStream_t stream);
  void query(const key_type* query_keys,
             const size_t num_keys,
             index_type* output_indices,
             key_type* missing_keys,
             int* missing_positions,
             int* num_missing_keys,
             cudaStream_t stream);
  void query(const key_type* query_keys,
             int* num_keys,
             index_type* output_indices,
             cudaStream_t stream);
  void clear(cudaStream_t stream);

private:
  int max_set_size_;
  int batch_size_;
  int* set_sizes_;
};

template <typename vec_type>
class H2HCopy {
public:
  H2HCopy(int num_threads) : num_threads_(num_threads) {
    for (int i = 0; i < num_threads_; i++) {
      threads_.emplace_back([this, i]() { WorkerLoop(i); });
    }
  }

  void copy(vec_type* dst_data_ptr,
            vec_type* src_data_ptr,
            size_t num_keys,
            int vec_size,
            std::function<size_t(size_t)> get_index_func) {
    if (num_keys == 0 || num_threads_ <= 0) {
      return;
    }
    std::lock_guard<std::mutex> guard(submit_mutex_);
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      dst_data_ptr_         = dst_data_ptr;
      src_data_ptr_         = src_data_ptr;
      get_index_            = std::move(get_index_func);
      num_keys_             = num_keys;
      vec_size_             = vec_size;
      num_finished_workers_ = 0;
      ++job_id_;
    }
    work_cv_.notify_all();

    std::unique_lock<std::mutex> lock(state_mutex_);
    done_cv_.wait(lock, [this]() {
      return num_finished_workers_ == num_threads_;
    });
  }

  ~H2HCopy() {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      terminate_ = true;
    }
    work_cv_.notify_all();
    for (auto& t : threads_) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

private:
  void WorkerLoop(int idx) {
    uint64_t seen_job = 0;
    while (true) {
      vec_type* dst_data_ptr = nullptr;
      vec_type* src_data_ptr = nullptr;
      std::function<size_t(size_t)> get_index;
      size_t num_keys = 0;
      int vec_size    = 0;
      {
        std::unique_lock<std::mutex> lock(state_mutex_);
        work_cv_.wait(lock, [this, seen_job]() {
          return terminate_ || job_id_ != seen_job;
        });
        if (terminate_) {
          return;
        }
        seen_job     = job_id_;
        dst_data_ptr = dst_data_ptr_;
        src_data_ptr = src_data_ptr_;
        get_index    = get_index_;
        num_keys     = num_keys_;
        vec_size     = vec_size_;
      }

      if (num_keys > 0) {
        size_t chunk = (num_keys - 1) / static_cast<size_t>(num_threads_) + 1;
        size_t begin = static_cast<size_t>(idx) * chunk;
        size_t end   = std::min(begin + chunk, num_keys);
        for (size_t i = begin; i < end; i++) {
          size_t idx_vec = get_index(i);
          if (idx_vec == std::numeric_limits<size_t>::max()) {
            continue;
          }
          std::memcpy(dst_data_ptr + i * vec_size,
                      src_data_ptr + idx_vec * vec_size,
                      sizeof(vec_type) * static_cast<size_t>(vec_size));
        }
      }

      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (++num_finished_workers_ == num_threads_) {
          done_cv_.notify_one();
        }
      }
    }
  }

  vec_type* src_data_ptr_{nullptr};
  vec_type* dst_data_ptr_{nullptr};

  std::function<size_t(size_t)> get_index_;

  size_t num_keys_{0};
  int vec_size_{0};

  std::mutex submit_mutex_;
  std::mutex state_mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  const int num_threads_;
  std::vector<std::thread> threads_;
  uint64_t job_id_{0};
  bool terminate_{false};
  int num_finished_workers_{0};
};

template <typename key_type, typename index_type, typename vec_type = float>
class UvmTable {
public:
  UvmTable(const size_t device_table_capacity,
           const size_t host_table_capacity,
           const int max_batch_size,
           const int vec_size,
           const vec_type default_value = (vec_type)0);
  ~UvmTable();
  void query(const key_type* d_keys,
             const int len,
             vec_type* d_vectors,
             cudaStream_t stream = 0);
  void add(const key_type* h_keys, const vec_type* h_vectors, const size_t len);
  void clear(cudaStream_t stream = 0);

private:
  static constexpr int num_buffers_ = 2;
  key_type* d_keys_buffer_;
  vec_type* d_vectors_buffer_;
  vec_type* d_vectors_;

  index_type* d_output_indices_;
  index_type* d_output_host_indices_;
  index_type* h_output_host_indices_;

  key_type* d_missing_keys_;
  int* d_missing_positions_;
  int* d_missing_count_;

  std::vector<vec_type> h_vectors_;
  key_type* h_missing_keys_;

  cudaStream_t query_stream_;
  cudaEvent_t query_event_;

  vec_type* h_cpy_buffers_[num_buffers_];
  vec_type* d_cpy_buffers_[num_buffers_];
  cudaStream_t cpy_streams_[num_buffers_];
  cudaEvent_t cpy_events_[num_buffers_];

  std::unordered_map<key_type, index_type> h_final_missing_items_;

  int max_batch_size_;
  int vec_size_;
  size_t num_set_;
  size_t num_host_set_;
  size_t table_capacity_;
  std::vector<vec_type> default_vector_;

  HashBlock<key_type, index_type> device_table_;
  HashBlock<key_type, index_type> host_table_;
};
} // namespace gpu_cache