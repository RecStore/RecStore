#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <folly/SharedMutex.h>
#include <folly/synchronization/Rcu.h>

#include "base/factory.h"
#include "base/simd_update.h"
#include "storage/index/dram/extendible_hash_index.h"
#include "storage/index/dram/pet_hash_index.h"
#include "storage/index/dram/unordered_map_index.h"
#include "storage/index/ssd/CCEH.h"
#include "storage/index/utils/hash.h"
#include "storage/kv_engine/base_kv.h"
#include "storage/kv_engine/checkpoint_format.h"
#include "storage/value_store/dram_value_store.h"
#include "storage/value_store/hybrid_value_store.h"
#include "storage/value_store/ssd_value_store.h"

// Temporary A/B switch for the batched known-absent insert path; default on.
inline bool MissingBatchInsertEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("RECSTORE_MISSING_BATCH_INSERT");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Prototype: insert zero rows for GET misses while the trainer is in its
// dense window. Default off until the ordering and lifecycle are validated.
inline bool AsyncMissingInsertEnabled() {
  const char* value = std::getenv("RECSTORE_ASYNC_MISSING_INSERT");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

class KVEngineComposite : public BaseKV {
  struct OnlineSnapshot {
    uint64_t key;
    uint64_t handle;
    std::vector<char> data;
  };
  struct OnlineJob {
    uint64_t generation;
    std::vector<OnlineSnapshot> hot;
  };
  struct MissingInsertJob {
    std::vector<uint64_t> keys;
    int64_t dim = 0;
  };

public:
  KVEngineComposite(std::unique_ptr<Index> index,
                    std::unique_ptr<ValueStore> value_store,
                    int num_threads             = 0,
                    bool read_epochs            = false,
                    uint64_t retired_rows_limit = 65536,
                    size_t value_size_hint      = 0)
      : BaseKV(BaseKVConfig{}),
        index_(std::move(index)),
        value_store_(std::move(value_store)),
        num_threads_(std::max(num_threads, 1)),
        default_value_size_hint_(value_size_hint) {
    ResetTableValueSizes();
    checkpoint_tid_limit_ = static_cast<size_t>(num_threads_);
    InitCheckpointKeys();
    read_epochs_ = read_epochs;
    if (retired_rows_limit == 0)
      throw std::invalid_argument("retired row limit must be positive");
    retired_rows_limit_ = retired_rows_limit;
    if (read_epochs_)
      background_thread_ = std::thread([this] { BackgroundLoop(); });
  }

  explicit KVEngineComposite(const BaseKVConfig& config) : BaseKV(config) {
    ResetTableValueSizes();
    config_                      = config;
    const auto& j                = config.json_config_;
    const std::string index_type = j.at("index").at("type").get<std::string>();
    const std::string value_type = j.at("value").at("type").get<std::string>();
    if ((index_type == "SSD" || index_type == "SSD_EXTENDIBLE_HASH") &&
        RecoverIndexRequested(config)) {
      throw std::invalid_argument(
          "CCEH recovery is not supported by KVEngineComposite because "
          "recovered keys are not enumerable by the composite checkpoint "
          "tracker");
    }
    using IF = base::Factory<Index, const BaseKVConfig&>;
    using VF = base::Factory<ValueStore, const BaseKVConfig&>;
    index_.reset(IF::NewInstance(index_type, config));
    value_store_.reset(VF::NewInstance(value_type, config));
    num_threads_          = config.num_threads_;
    checkpoint_tid_limit_ = static_cast<size_t>(std::max(num_threads_, 1));
    InitCheckpointKeys();
    default_value_size_hint_ =
        j.at("value").value("default_value_size_hint", 0);
    read_epochs_      = j.value("read_epochs", false);
    const auto& value = j.at("value");
    if (default_value_size_hint_ > 0 && value.contains("dram_allocator")) {
      retired_rows_limit_ = std::max<uint64_t>(
          1024,
          value.at("dram_allocator").at("capacity_bytes").get<uint64_t>() /
              default_value_size_hint_ / 64);
    }
    if (j.contains("read_epoch_retire_limit_rows")) {
      const auto& limit = j.at("read_epoch_retire_limit_rows");
      if (!limit.is_number_integer() || limit.get<int64_t>() <= 0) {
        throw std::invalid_argument(
            "read_epoch_retire_limit_rows must be positive");
      }
      retired_rows_limit_ = limit.get<uint64_t>();
    }
    if (!index_ || !value_store_) {
      throw std::runtime_error("failed to create KVEngine components");
    }
    auto* hybrid = dynamic_cast<HybridValueStore*>(value_store_.get());
    const bool async_admission =
        j.at("value").contains("tiering") &&
        j.at("value").at("tiering").value("async_admission", false);
    if (async_admission &&
        (hybrid == nullptr || !hybrid->OnlinePlacementEnabled())) {
      throw std::invalid_argument("async admission requires online admission");
    }
    if (hybrid != nullptr && hybrid->OnlinePlacementEnabled()) {
      if (default_value_size_hint_ == 0 ||
          default_value_size_hint_ % sizeof(float) != 0) {
        throw std::invalid_argument(
            "online admission requires fixed-size float rows");
      }
      online_store_       = hybrid;
      online_residents_   = hybrid->DramProfileKeys();
      online_ghost_limit_ = std::max<size_t>(online_residents_.size() / 20, 1);
      online_async_       = async_admission;
    }
    if (online_async_ || read_epochs_)
      background_thread_ = std::thread([this] { BackgroundLoop(); });
  }

  ~KVEngineComposite() override {
    StopMissingWorker();
    if (background_thread_.joinable()) {
      {
        std::lock_guard<std::mutex> lock(background_mu_);
        background_stop_ = true;
      }
      background_cv_.notify_all();
      background_thread_.join();
      if (background_error_) {
        LOG(ERROR) << "online admission stopped after a background failure";
      }
    }
    if (read_epochs_)
      read_domain_.synchronize();
  }

  bool HasConcurrentOwnedReads() const override { return read_epochs_; }

  void DrainBackgroundWork() override {
    WaitForBackgroundWork();
    // Queued miss publications become visible state (index entries and
    // tracked keys), so checkpoint, load and clear paths must not run ahead
    // of them.
    WaitForMissingInserts();
  }

  void Get(const uint64_t key, std::string& value, unsigned tid) override {
    bool cold = false;
    std::vector<OnlineSnapshot> snapshots;
    uint64_t generation = 0;
    std::unique_lock<folly::rcu_domain> read_epoch;
    {
      auto online_lock = LockOnlineRead();
      read_epoch       = LockReadEpoch();
      Value_t handle   = kValueHandleNone;
      ReadValue(key, value, &cold, &handle);
      CaptureSnapshot(snapshots, key, handle, value.data(), value.size(), 1);
      generation = online_generation_;
    }
    if (online_store_ != nullptr && cold) {
      MaybeAdmit({key}, tid, 1, std::move(snapshots), generation);
    }
  }

  bool Exists(const uint64_t key, unsigned tid) override {
    (void)tid;
    // Drain queued miss pre-inserts so Exists() observes a deterministic view.
    WaitForMissingInserts();
    Value_t handle = kValueHandleNone;
    index_->Get(key, handle);
    return handle != kValueHandleNone;
  }

  void SetAsyncMissingInsertAllowed(bool allowed) override {
    async_missing_insert_allowed_.store(allowed, std::memory_order_release);
    if (!allowed) {
      WaitForMissingInserts();
    }
  }

  void RegisterTableValueSize(uint8_t tag, size_t value_bytes) override {
    if (value_bytes == 0 || value_bytes % sizeof(float) != 0) {
      throw std::invalid_argument(
          "registered table value size must be a positive float multiple");
    }
    auto& slot            = table_value_bytes_[tag];
    const size_t existing = slot.load(std::memory_order_relaxed);
    if (existing != 0 && existing != value_bytes) {
      throw std::invalid_argument(
          "table tag " + std::to_string(tag) +
          " is already registered with a different value size");
    }
    slot.store(value_bytes, std::memory_order_release);
  }

  void Put(const uint64_t key,
           const std::string_view& value,
           unsigned tid) override {
    WaitForMissingInserts();
    WaitForRetirementBudget();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    PutInternal(key, value.data(), value.size(), tid, true);
  }

  void BatchPut(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned tid) override {
    if (values == nullptr || keys.Size() != static_cast<int>(values->size())) {
      throw std::invalid_argument("KVEngine::BatchPut size mismatch");
    }
    (void)tid;
    if (keys.Size() == 0) {
      return;
    }
    WaitForMissingInserts();
    WaitForRetirementBudget();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);

    for (int i = 0; i < keys.Size(); ++i) {
      const auto& item = (*values)[i];
      ValidateOnlineRowSize(static_cast<size_t>(item.Size()) * sizeof(float));
      ValidateTableValueSize(
          keys[i], static_cast<size_t>(item.Size()) * sizeof(float));
    }

    struct PutItem {
      uint64_t key = 0;
      ValueStore::WriteSpec spec{};
    };
    std::vector<PutItem> items;
    items.reserve(static_cast<size_t>(keys.Size()));
    std::unordered_map<uint64_t, size_t> positions;
    positions.reserve(static_cast<size_t>(keys.Size()));

    for (int i = 0; i < keys.Size(); ++i) {
      const auto& item    = (*values)[i];
      const void* data    = item.Data();
      const size_t size   = static_cast<size_t>(item.Size()) * sizeof(float);
      const auto inserted = positions.emplace(keys[i], items.size());
      if (inserted.second) {
        items.push_back(PutItem{keys[i], ValueStore::WriteSpec{data, size}});
      } else {
        // Assignment is last-wins without turning duplicate batches into
        // individual SSD writes.
        items[inserted.first->second].spec = ValueStore::WriteSpec{data, size};
      }
    }

    std::vector<uint64_t> batch_keys;
    std::vector<ValueStore::WriteSpec> specs;
    batch_keys.reserve(items.size());
    specs.reserve(items.size());
    for (const auto& item : items) {
      batch_keys.push_back(item.key);
      specs.push_back(item.spec);
    }
    auto new_handles = value_store_->BatchAllocAndWrite(batch_keys, specs);
    if (new_handles.size() != items.size()) {
      LOG(FATAL) << "KVEngine::BatchPut allocation result size mismatch";
    }
    for (size_t i = 0; i < items.size(); ++i) {
      if (new_handles[i] == kValueHandleNone) {
        LOG(FATAL) << "KVEngine batch value allocation failed, key="
                   << items[i].key << " size=" << items[i].spec.size;
      }
    }

    std::vector<Value_t> old_handles(items.size(), kValueHandleNone);
    try {
      index_->BatchPutWithOld(
          base::ConstArray<uint64_t>(batch_keys),
          new_handles.data(),
          old_handles.data(),
          tid);
    } catch (...) {
      // A refused key (CCEH directory cap) aborts the batch. Rows that already
      // landed stay readable, so the rollback has to classify each item by the
      // handle currently in the index: a landed insert still needs checkpoint
      // tracking, a landed overwrite must retire the previous value, and a key
      // that never landed releases the slot allocated for it.
      for (size_t i = 0; i < items.size(); ++i) {
        Value_t current = kValueHandleNone;
        index_->Get(items[i].key, current, tid);
        if (current != new_handles[i]) {
          RetireHandle(new_handles[i]);
          continue;
        }
        if (old_handles[i] == kValueHandleNone) {
          TrackKey(items[i].key, tid);
        } else if (old_handles[i] != new_handles[i]) {
          RetireHandle(old_handles[i]);
        }
      }
      throw;
    }
    size_t retired_count = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      const Value_t old_handle = old_handles[i];
      if (old_handle == kValueHandleNone)
        TrackKey(items[i].key, tid);
      if (old_handle != kValueHandleNone && old_handle != new_handles[i])
        old_handles[retired_count++] = old_handle;
    }
    old_handles.resize(retired_count);
    RetireHandles(std::move(old_handles));
  }

  uint64_t BatchDelete(base::ConstArray<uint64_t> keys, unsigned tid) override {
    if (keys.Size() == 0) {
      return 0;
    }
    // A queued read-miss insert would otherwise land after this delete and
    // resurrect the key.
    WaitForMissingInserts();
    WaitForRetirementBudget();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    return DeleteKeysLocked(keys, tid);
  }

  void BatchGet(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned tid) override {
    auto online_lock = LockOnlineRead();
    auto read_epoch  = LockReadEpoch();
    (void)tid;
    values->resize(keys.Size());
    thread_local std::vector<Value_t> handles;
    thread_local std::vector<std::vector<float>> buffers;
    handles.assign(keys.Size(), kValueHandleNone);
    buffers.clear();
    buffers.resize(keys.Size());

    if (keys.Size() > 0) {
      index_->BatchGet(keys, handles.data(), tid);
    }
    std::vector<uint64_t> batch_handles;
    std::vector<size_t> batch_indices;
    std::vector<size_t> batch_expected;
    batch_handles.reserve(static_cast<size_t>(keys.Size()));
    batch_indices.reserve(static_cast<size_t>(keys.Size()));
    batch_expected.reserve(static_cast<size_t>(keys.Size()));
    for (int i = 0; i < keys.Size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        (*values)[i] = base::ConstArray<float>();
        continue;
      }
      if (const char* ptr = value_store_->DirectPtr(handles[i])) {
        const size_t expected = TableValueBytes(keys[i]);
        const size_t bytes =
            expected != 0
                ? expected
                : (online_store_ != nullptr
                       ? default_value_size_hint_
                       : value_store_->SlotCapacity(handles[i]));
        if (expected != 0 &&
            value_store_->SlotCapacity(handles[i]) < expected) {
          throw std::runtime_error(
              "KVEngine::BatchGet slot shorter than the registered table "
              "value size");
        }
        if (online_store_ != nullptr || read_epochs_) {
          buffers[i].resize(bytes / sizeof(float));
          std::memcpy(buffers[i].data(), ptr, bytes);
          (*values)[i] = base::ConstArray<float>(buffers[i]);
        } else {
          (*values)[i] = base::ConstArray<float>(
              reinterpret_cast<float*>(const_cast<char*>(ptr)),
              bytes / sizeof(float));
        }
        continue;
      }
      batch_handles.push_back(handles[i]);
      batch_indices.push_back(static_cast<size_t>(i));
      batch_expected.push_back(TableValueBytes(keys[i]));
    }

    std::vector<ValueStore::ReadResult> batch_results;
    if (!batch_handles.empty()) {
      value_store_->BatchRead(batch_handles, batch_results);
      if (batch_results.size() != batch_indices.size()) {
        LOG(FATAL) << "KVEngine::BatchGet read result size mismatch";
      }
      for (size_t i = 0; i < batch_indices.size(); ++i) {
        const size_t idx      = batch_indices[i];
        const auto& result    = batch_results[i];
        const size_t expected = batch_expected[i];
        if (expected != 0) {
          if (result.data.size() < expected) {
            throw std::runtime_error(
                "KVEngine::BatchGet slot shorter than the registered table "
                "value size");
          }
          buffers[idx].resize(expected / sizeof(float));
          std::memcpy(buffers[idx].data(), result.data.data(), expected);
        } else {
          buffers[idx].resize(result.data.size() / sizeof(float));
          if (!result.data.empty()) {
            std::memcpy(
                buffers[idx].data(), result.data.data(), result.data.size());
          }
        }
        (*values)[idx] =
            base::ConstArray<float>(buffers[idx].data(), buffers[idx].size());
      }
    }
    if (online_store_ != nullptr && !batch_indices.empty()) {
      std::vector<uint64_t> cold_keys;
      std::vector<OnlineSnapshot> snapshots;
      for (size_t row : batch_indices) {
        cold_keys.push_back(keys[row]);
        CaptureSnapshot(
            snapshots,
            keys[row],
            handles[row],
            (*values)[row].Data(),
            (*values)[row].Size() * sizeof(float),
            keys.Size());
      }
      const uint64_t generation = online_generation_;
      online_lock.unlock();
      MaybeAdmit(cold_keys, tid, keys.Size(), std::move(snapshots), generation);
    }
  }

  bool BatchGetFlat(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t embedding_dim,
      unsigned tid,
      BatchGetFlatStats* stats = nullptr,
      uint8_t* found           = nullptr) override {
    if (values == nullptr || num_rows < 0 || embedding_dim <= 0 ||
        keys.Size() != static_cast<size_t>(num_rows)) {
      return false;
    }
    auto online_lock       = LockOnlineRead();
    auto read_epoch        = LockReadEpoch();
    const size_t row_bytes = static_cast<size_t>(embedding_dim) * sizeof(float);
    thread_local std::vector<Value_t> handles;
    handles.assign(keys.Size(), kValueHandleNone);
    const auto index_lookup_start =
        stats != nullptr ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
    if (keys.Size() > 0) {
      index_->BatchGet(keys, handles.data(), tid);
    }
    if (found != nullptr) {
      for (size_t row = 0; row < handles.size(); ++row) {
        found[row] = handles[row] != kValueHandleNone;
      }
    }
    if (stats != nullptr) {
      stats->index_lookup_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast< std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - index_lookup_start)
              .count());
    }
    thread_local std::vector<uint64_t> async_missing_keys;
    async_missing_keys.clear();
    if (AsyncMissingInsertEnabled() &&
        async_missing_insert_allowed_.load(std::memory_order_acquire)) {
      async_missing_keys.reserve(handles.size());
      for (size_t row = 0; row < handles.size(); ++row) {
        if (handles[row] == kValueHandleNone)
          async_missing_keys.push_back(keys[static_cast<int>(row)]);
      }
    }

    std::uint64_t missing_zero_fill_ns = 0;
    std::uint64_t missing_rows         = 0;
    const auto row_copy_start =
        stats != nullptr ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
    const bool fixed_rows_read =
        online_store_ == nullptr && default_value_size_hint_ == row_bytes &&
        (AllRowsUseRegisteredWidth(keys, handles, row_bytes)
             ? value_store_->ReadFlatFixedRowsTrusted(
                   handles.data(),
                   static_cast<size_t>(num_rows),
                   values,
                   row_bytes,
                   &missing_rows)
             : value_store_->ReadFlatFixedRows(
                   handles.data(),
                   static_cast<size_t>(num_rows),
                   values,
                   row_bytes,
                   &missing_rows));
    if (fixed_rows_read) {
      if (stats != nullptr) {
        stats->zero_fill_ns = 0;
        stats->row_copy_ns  = static_cast<std::uint64_t>(
            std::chrono::duration_cast< std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - row_copy_start)
                .count());
        stats->missing_rows = missing_rows;
      }
      EnqueueMissingRows(async_missing_keys, embedding_dim);
      return true;
    }
    std::vector<uint64_t> batch_handles;
    std::vector<size_t> batch_rows;
    std::vector<size_t> batch_expected;
    batch_handles.reserve(static_cast<size_t>(num_rows));
    batch_rows.reserve(static_cast<size_t>(num_rows));
    batch_expected.reserve(static_cast<size_t>(num_rows));
    for (int64_t row = 0; row < num_rows; ++row) {
      const Value_t handle = handles[static_cast<size_t>(row)];
      float* dst           = values + row * embedding_dim;
      if (handle == kValueHandleNone) {
        const auto missing_zero_start =
            stats != nullptr ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
        std::memset(dst, 0, row_bytes);
        if (stats != nullptr) {
          missing_zero_fill_ns += static_cast<std::uint64_t>(
              std::chrono::duration_cast< std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - missing_zero_start)
                  .count());
        }
        ++missing_rows;
        continue;
      }
      const size_t expected = TableValueBytes(keys[static_cast<int>(row)]);
      if (const char* ptr = value_store_->DirectPtr(handle)) {
        const size_t slot_bytes = value_store_->SlotCapacity(handle);
        if (expected != 0) {
          if (row_bytes != expected || slot_bytes < expected) {
            LOG(ERROR) << "KVEngine::BatchGetFlat table value size mismatch"
                       << " row=" << row
                       << " key=" << keys[static_cast<int>(row)]
                       << " table_bytes=" << expected << " requested_bytes="
                       << row_bytes << " slot_bytes=" << slot_bytes;
            return false;
          }
        } else if (default_value_size_hint_ != row_bytes ||
                   !value_store_->GetLayoutId().plain()) {
          if (slot_bytes != row_bytes) {
            LOG(ERROR) << "KVEngine::BatchGetFlat row size mismatch row=" << row
                       << " key=" << keys[static_cast<int>(row)]
                       << " expected_bytes=" << row_bytes
                       << " actual_bytes=" << slot_bytes;
            return false;
          }
        }
        std::memcpy(dst, ptr, row_bytes);
      } else {
        batch_handles.push_back(handle);
        batch_rows.push_back(static_cast<size_t>(row));
        batch_expected.push_back(expected);
      }
    }
    if (!batch_handles.empty()) {
      std::vector<ValueStore::ReadResult> batch_results;
      value_store_->BatchRead(batch_handles, batch_results);
      if (batch_results.size() != batch_rows.size()) {
        LOG(ERROR) << "KVEngine::BatchGetFlat result size mismatch";
        return false;
      }
      for (size_t i = 0; i < batch_rows.size(); ++i) {
        const size_t row      = batch_rows[i];
        const size_t expected = batch_expected[i];
        const auto& result    = batch_results[i];
        const size_t bytes    = expected != 0 ? expected : row_bytes;
        const bool size_ok =
            expected != 0
                ? (row_bytes == expected && result.data.size() >= expected)
                : result.data.size() == row_bytes;
        if (!size_ok) {
          LOG(ERROR) << "KVEngine::BatchGetFlat read size mismatch row=" << row
                     << " key=" << keys[static_cast<int>(row)]
                     << " expected_bytes=" << bytes << " requested_bytes="
                     << row_bytes << " actual_bytes=" << result.data.size();
          return false;
        }
        std::memcpy(values + row * embedding_dim, result.data.data(), bytes);
      }
    }
    if (stats != nullptr) {
      stats->zero_fill_ns = missing_zero_fill_ns;
      stats->row_copy_ns  = static_cast<std::uint64_t>(
          std::chrono::duration_cast< std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - row_copy_start)
              .count());
      stats->missing_rows = missing_rows;
    }
    if (online_store_ != nullptr && !batch_rows.empty()) {
      std::vector<uint64_t> cold_keys;
      std::vector<OnlineSnapshot> snapshots;
      for (size_t row : batch_rows) {
        cold_keys.push_back(keys[row]);
        CaptureSnapshot(
            snapshots,
            keys[row],
            handles[row],
            values + row * embedding_dim,
            row_bytes,
            keys.Size());
      }
      const uint64_t generation = online_generation_;
      online_lock.unlock();
      MaybeAdmit(cold_keys, tid, keys.Size(), std::move(snapshots), generation);
    }
    EnqueueMissingRows(async_missing_keys, embedding_dim);
    return true;
  }

  void EnqueueMissingRows(const std::vector<uint64_t>& keys, int64_t dim) {
    if (keys.empty() || !AsyncMissingInsertEnabled() ||
        !async_missing_insert_allowed_.load(std::memory_order_acquire))
      return;
    std::lock_guard<std::mutex> lock(missing_mu_);
    if (missing_disabled_ || missing_stop_ ||
        !async_missing_insert_allowed_.load(std::memory_order_acquire))
      return;
    // Bound the backlog: a caller that only reads and never reaches the update
    // barrier must not grow the queue without limit. Dropped keys are still
    // inserted by the synchronous miss path in ApplySgdUpdateFlat.
    if (missing_queued_keys_ + keys.size() > kMissingQueueKeyLimit)
      return;
    if (!missing_thread_.joinable()) {
      try {
        missing_thread_ = std::thread([this] { MissingInsertLoop(); });
      } catch (...) {
        LOG(ERROR) << "failed to start async missing-row worker";
        missing_disabled_ = true;
        return;
      }
    }
    missing_queued_keys_ += keys.size();
    missing_queue_.push_back(MissingInsertJob{keys, dim});
    missing_pending_.store(true, std::memory_order_release);
    missing_cv_.notify_one();
  }

  void WaitForMissingInserts() {
    // Fast path when no job is queued or active and no worker error is pending.
    if (!missing_pending_.load(std::memory_order_acquire) &&
        !missing_has_error_.load(std::memory_order_acquire)) {
      return;
    }
    // Drain even when the feature is currently off: a job queued while it was
    // on must still be observed, otherwise the following update can race the
    // queued publication.
    std::unique_lock<std::mutex> lock(missing_mu_);
    missing_cv_.wait(lock, [this] {
      return missing_queue_.empty() && !missing_active_;
    });
    if (missing_error_) {
      // Best effort only: the update path below still inserts missing rows
      // itself, so a worker failure must not fail training.
      LOG(ERROR) << "async missing-row pre-insert failed; disabled";
      missing_error_ = nullptr;
      missing_has_error_.store(false, std::memory_order_release);
    }
  }

  void MissingInsertLoop() {
    for (;;) {
      MissingInsertJob job;
      {
        std::unique_lock<std::mutex> lock(missing_mu_);
        missing_cv_.wait(lock, [this] {
          return missing_stop_ || !missing_queue_.empty();
        });
        if (missing_stop_ && missing_queue_.empty()) {
          missing_pending_.store(false, std::memory_order_release);
          return;
        }
        job = std::move(missing_queue_.front());
        missing_queue_.pop_front();
        missing_queued_keys_ -= job.keys.size();
        missing_active_ = true;
      }
      try {
        InsertMissingRowsLocked(job.keys, job.dim);
      } catch (...) {
        std::lock_guard<std::mutex> lock(missing_mu_);
        if (!missing_error_)
          missing_error_ = std::current_exception();
        missing_has_error_.store(true, std::memory_order_release);
        missing_disabled_ = true;
        missing_queue_.clear();
        missing_queued_keys_ = 0;
      }
      {
        std::lock_guard<std::mutex> lock(missing_mu_);
        missing_active_ = false;
        if (missing_queue_.empty()) {
          missing_pending_.store(false, std::memory_order_release);
        }
        missing_cv_.notify_all();
      }
    }
  }

  void InsertMissingRowsLocked(const std::vector<uint64_t>& keys, int64_t dim) {
    if (keys.empty() || dim <= 0)
      return;
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
    ValidateOnlineRowSize(row_bytes);
    auto online_lock = LockOnlineWrite();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);

    std::vector<uint64_t> unique;
    unique.reserve(keys.size());
    std::unordered_set<uint64_t> seen;
    seen.reserve(keys.size());
    for (uint64_t key : keys) {
      if (seen.insert(key).second)
        unique.push_back(key);
    }

    std::vector<Value_t> handles(unique.size(), kValueHandleNone);
    index_->BatchGet(base::ConstArray<uint64_t>(unique), handles.data(), 0);
    std::vector<uint64_t> missing;
    missing.reserve(unique.size());
    for (size_t i = 0; i < unique.size(); ++i) {
      if (handles[i] == kValueHandleNone)
        missing.push_back(unique[i]);
    }
    if (missing.empty())
      return;
    for (uint64_t key : missing)
      ValidateTableValueSize(key, row_bytes);

    std::vector<float> zeros(missing.size() * static_cast<size_t>(dim), 0.0f);
    std::vector<ValueStore::WriteSpec> specs;
    specs.reserve(missing.size());
    for (size_t i = 0; i < missing.size(); ++i) {
      specs.push_back({zeros.data() + i * static_cast<size_t>(dim), row_bytes});
    }
    auto new_handles = value_store_->BatchAllocAndWrite(missing, specs);
    if (new_handles.size() != missing.size()) {
      RetireHandles(std::move(new_handles));
      throw std::runtime_error("async missing-row allocation size mismatch");
    }
    for (Value_t handle : new_handles) {
      if (handle == kValueHandleNone) {
        RetireHandles(std::move(new_handles));
        throw std::runtime_error("async missing-row allocation failed");
      }
    }
    // Publish under the write lock, but treat a batch failure like the other
    // known-absent rollback paths: a key that already landed stays readable
    // and tracked, while slots for keys that never landed are released.
    std::vector<uint64_t> published;
    published.reserve(missing.size());
    try {
      index_->BatchInsertKnownAbsent(
          base::ConstArray<uint64_t>(missing), new_handles.data(), 0);
      published = missing;
    } catch (...) {
      for (size_t i = 0; i < missing.size(); ++i) {
        Value_t current = kValueHandleNone;
        index_->Get(missing[i], current, 0);
        if (current == new_handles[i]) {
          published.push_back(missing[i]);
        } else {
          // The index either has no entry or still has an older handle; only
          // the allocation that failed to publish is ours to release.
          RetireHandle(new_handles[i]);
        }
      }
      if (!published.empty()) {
        for (uint64_t key : published)
          TrackKey(key, 0);
        BumpOnlineGeneration();
      }
      throw;
    }
    // These rows are published by the worker, not by a training tid; the
    // sharded key sets make tracking independent of the caller's tid.
    for (uint64_t key : published)
      TrackKey(key, 0);
    BumpOnlineGeneration();
  }

  void StopMissingWorker() {
    {
      std::lock_guard<std::mutex> lock(missing_mu_);
      missing_stop_ = true;
      // Best-effort jobs: drop the backlog instead of inserting up to
      // kMissingQueueKeyLimit rows during teardown.
      missing_queue_.clear();
      missing_queued_keys_ = 0;
      if (!missing_active_) {
        missing_pending_.store(false, std::memory_order_release);
      }
    }
    missing_cv_.notify_all();
    if (missing_thread_.joinable())
      missing_thread_.join();
  }

  bool BatchGetFlatRange(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t row_dim,
      int64_t value_offset,
      int64_t value_dim,
      unsigned tid,
      BatchGetFlatStats* stats = nullptr,
      bool collect_profile     = true) override {
    return BatchGetFlatRangeImpl(
        keys,
        values,
        num_rows,
        row_dim,
        value_offset,
        value_dim,
        tid,
        nullptr,
        stats,
        collect_profile);
  }

  bool BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t row_dim,
      int64_t value_offset,
      int64_t value_dim,
      unsigned tid,
      MissingPositionsOutput* missing,
      BatchGetFlatStats* stats = nullptr,
      bool collect_profile     = true) override {
    return BatchGetFlatRangeImpl(
        keys,
        values,
        num_rows,
        row_dim,
        value_offset,
        value_dim,
        tid,
        missing,
        stats,
        collect_profile);
  }

  bool BatchGetIndexOnly(base::ConstArray<uint64_t> keys,
                         unsigned tid,
                         BatchGetFlatStats* stats = nullptr) override {
    thread_local std::vector<Value_t> handles;
    handles.assign(keys.Size(), kValueHandleNone);
    if (keys.Size() > 0) {
      index_->BatchGet(keys, handles.data(), tid);
    }
    if (stats != nullptr) {
      std::uint64_t missing_rows = 0;
      for (const Value_t handle : handles) {
        if (handle == kValueHandleNone) {
          ++missing_rows;
        }
      }
      stats->missing_rows = missing_rows;
    }
    return true;
  }

  bool BatchGetDirectFixedRows(
      base::ConstArray<uint64_t> keys,
      int64_t num_rows,
      int64_t embedding_dim,
      unsigned tid,
      std::vector<DirectFixedRow>* rows,
      BatchGetFlatStats* stats = nullptr) override {
    if (online_store_ != nullptr || read_epochs_) {
      return false;
    }
    if (rows == nullptr || num_rows < 0 || embedding_dim <= 0 ||
        keys.Size() != static_cast<size_t>(num_rows)) {
      return false;
    }
    const size_t row_bytes = static_cast<size_t>(embedding_dim) * sizeof(float);
    if (default_value_size_hint_ != row_bytes ||
        !value_store_->GetLayoutId().plain()) {
      return false;
    }
    thread_local std::vector<Value_t> handles;
    handles.assign(keys.Size(), kValueHandleNone);
    const auto index_lookup_start =
        stats != nullptr ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
    if (keys.Size() > 0) {
      index_->BatchGet(keys, handles.data(), tid);
    }
    if (stats != nullptr) {
      stats->index_lookup_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast< std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - index_lookup_start)
              .count());
    }

    thread_local std::vector<ValueStore::DirectFixedRow> store_rows;
    store_rows.resize(static_cast<size_t>(num_rows));
    uint64_t missing_rows = 0;
    if (!value_store_->GetDirectFixedRows(
            handles.data(),
            static_cast<size_t>(num_rows),
            row_bytes,
            store_rows.data(),
            &missing_rows)) {
      return false;
    }
    rows->resize(store_rows.size());
    for (size_t i = 0; i < store_rows.size(); ++i) {
      (*rows)[i] = DirectFixedRow{
          store_rows[i].data, store_rows[i].size, store_rows[i].missing};
    }
    if (stats != nullptr) {
      stats->missing_rows = missing_rows;
    }
    return true;
  }

  RDMABackingRegion GetRDMABackingRegion() const override {
    if (!value_store_ || read_epochs_) {
      return {};
    }
    return RDMABackingRegion{
        value_store_->RDMABackingData(), value_store_->RDMABackingSize()};
  }

  bool ApplySgdUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      float learning_rate,
      uint8_t tag,
      unsigned tid,
      UpdateFlatStats* stats = nullptr) override {
    if (read_epochs_ && online_store_ == nullptr)
      return false;
    if (grads == nullptr || keys.Size() != static_cast<size_t>(num_rows) ||
        embedding_dim <= 0) {
      return false;
    }
    WaitForMissingInserts();
    using clock = std::chrono::steady_clock;
    WaitForRetirementBudget();
    auto read_epoch  = LockReadEpoch();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    const int tag_bits      = static_cast<int>(sizeof(tag) * 8);
    const int shift         = static_cast<int>(sizeof(uint64_t) * 8) - tag_bits;
    const uint64_t key_mask = ~0ULL >> tag_bits;
    const size_t row_bytes = static_cast<size_t>(embedding_dim) * sizeof(float);

    const auto tag_start = clock::now();
    thread_local std::vector<uint64_t> tagged_keys;
    tagged_keys.resize(static_cast<size_t>(num_rows));
    for (int64_t r = 0; r < num_rows; ++r) {
      tagged_keys[static_cast<size_t>(r)] =
          (static_cast<uint64_t>(tag) << shift) |
          (keys[static_cast<size_t>(r)] & key_mask);
    }
    if (stats != nullptr) {
      stats->tag_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              clock::now() - tag_start)
              .count());
    }

    thread_local std::vector<DirectFixedRow> rows;
    base::ConstArray<uint64_t> tagged(tagged_keys);
    BatchGetFlatStats get_stats;
    const auto batch_get_start = clock::now();
    if (!BatchGetDirectFixedRows(
            tagged,
            num_rows,
            embedding_dim,
            tid,
            &rows,
            stats != nullptr ? &get_stats : nullptr)) {
      std::vector<uint64_t> cold_keys;
      std::vector<OnlineSnapshot> snapshots;
      ApplySgdMixedRows(
          tagged_keys,
          grads,
          embedding_dim,
          learning_rate,
          tid,
          &cold_keys,
          &snapshots,
          stats);
      const uint64_t generation = online_generation_;
      checkpoint_lock.unlock();
      if (online_lock.owns_lock())
        online_lock.unlock();
      if (online_store_ != nullptr && !cold_keys.empty()) {
        MaybeAdmit(cold_keys,
                   tid,
                   tagged_keys.size(),
                   std::move(snapshots),
                   generation);
      }
      return true;
    }
    if (stats != nullptr) {
      stats->batch_get_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              clock::now() - batch_get_start)
              .count());
      stats->index_lookup_ns = get_stats.index_lookup_ns;
      stats->store_read_ns =
          stats->batch_get_ns > get_stats.index_lookup_ns
              ? stats->batch_get_ns - get_stats.index_lookup_ns
              : 0;
      stats->missing_rows = get_stats.missing_rows;
    }

    const auto loop_start = clock::now();
    if (checkpoint_retention_active_.load(std::memory_order_relaxed)) {
      // A dump still holds the handles snapshotted before it released
      // checkpoint_mu_, so nothing may be rewritten in place.
      ApplySgdUpdateFlatRetained(
          tagged_keys,
          grads,
          rows,
          num_rows,
          embedding_dim,
          learning_rate,
          row_bytes,
          tid);
      if (stats != nullptr) {
        stats->writeback_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock::now() - loop_start)
                .count());
      }
      return true;
    }
    // Missing rows are buffered and published after the loop: a key that
    // repeats in one batch must accumulate its gradients, otherwise each
    // occurrence overwrites the previous one. Hits still update in place.
    thread_local std::vector<uint64_t> missing_keys;
    thread_local std::vector<float> missing_values;
    thread_local std::unordered_map<uint64_t, size_t> missing_positions;
    missing_keys.clear();
    missing_values.clear();
    missing_positions.clear();
    const size_t row_dim  = static_cast<size_t>(embedding_dim);
    const auto sgd_update = base::SelectSgdRowUpdate();
    for (int64_t r = 0; r < num_rows; ++r) {
      const auto& row   = rows[static_cast<size_t>(r)];
      const float* grad = grads + r * embedding_dim;
      if (row.missing) {
        const auto inserted = missing_positions.emplace(
            tagged_keys[static_cast<size_t>(r)], missing_keys.size());
        if (inserted.second) {
          missing_keys.push_back(tagged_keys[static_cast<size_t>(r)]);
          missing_values.resize(missing_values.size() + row_dim, 0.0f);
        }
        float* value = missing_values.data() + inserted.first->second * row_dim;
        sgd_update(value, grad, embedding_dim, learning_rate);
        continue;
      }

      float* value = reinterpret_cast<float*>(const_cast<char*>(row.data));
      sgd_update(value, grad, embedding_dim, learning_rate);
    }
    if (stats != nullptr) {
      // Miss inserts are timed in the publication loop below.
      stats->writeback_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              clock::now() - loop_start)
              .count());
    }
    if (!missing_keys.empty() && MissingBatchInsertEnabled()) {
      ValidateOnlineRowSize(row_bytes);
      for (uint64_t key : missing_keys) {
        ValidateTableValueSize(key, row_bytes);
      }
      const auto miss_start =
          stats != nullptr ? clock::now() : clock::time_point{};
      std::vector<ValueStore::WriteSpec> specs;
      specs.reserve(missing_keys.size());
      for (size_t i = 0; i < missing_keys.size(); ++i) {
        specs.push_back({missing_values.data() + i * row_dim, row_bytes});
      }
      auto handles = value_store_->BatchAllocAndWrite(missing_keys, specs);
      if (handles.size() != missing_keys.size()) {
        LOG(FATAL) << "KVEngine missing-row allocation result size mismatch";
      }
      const auto alloc_end =
          stats != nullptr ? clock::now() : clock::time_point{};
      for (Value_t handle : handles) {
        if (handle == kValueHandleNone) {
          LOG(FATAL) << "KVEngine missing-row value allocation failed";
        }
      }
      // Every key here missed the BatchGet above and the batch is deduplicated;
      // the sparse commit path serializes applies per table, so the index can
      // skip the per-key old-value probe.
      try {
        index_->BatchInsertKnownAbsent(
            base::ConstArray<uint64_t>(missing_keys), handles.data(), tid);
      } catch (...) {
        for (size_t i = 0; i < handles.size(); ++i) {
          Value_t current = kValueHandleNone;
          index_->Get(missing_keys[i], current, tid);
          if (current == handles[i]) {
            TrackKey(missing_keys[i], tid);
          } else {
            RetireHandle(handles[i]);
          }
        }
        throw;
      }
      const auto index_end =
          stats != nullptr ? clock::now() : clock::time_point{};
      for (uint64_t key : missing_keys)
        TrackKey(key, tid);
      if (stats != nullptr) {
        const auto track_end = clock::now();
        stats->missing_write_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                track_end - miss_start)
                .count());
        stats->missing_alloc_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                alloc_end - miss_start)
                .count());
        stats->missing_index_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                index_end - alloc_end)
                .count());
        stats->missing_track_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                track_end - index_end)
                .count());
      }
    } else {
      for (size_t i = 0; i < missing_keys.size(); ++i) {
        const auto miss_start =
            stats != nullptr ? clock::now() : clock::time_point{};
        PutInternalStats miss_stats;
        PutInternal(missing_keys[i],
                    missing_values.data() + i * row_dim,
                    row_bytes,
                    tid,
                    false,
                    stats != nullptr ? &miss_stats : nullptr);
        if (stats != nullptr) {
          stats->missing_write_ns += static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  clock::now() - miss_start)
                  .count());
          stats->missing_alloc_ns += miss_stats.alloc_ns;
          stats->missing_index_ns += miss_stats.index_ns;
          stats->missing_track_ns += miss_stats.track_ns;
        }
      }
    }
    return true;
  }

  bool ApplySgdUpdateFlatRange(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t row_dim,
      int64_t update_offset,
      int64_t update_dim,
      float learning_rate,
      unsigned tid) override {
    if (read_epochs_ && online_store_ == nullptr)
      return false;
    if (online_store_ != nullptr) {
      return false;
    }
    if (grads == nullptr || keys.Size() != static_cast<size_t>(num_rows) ||
        row_dim <= 0 || update_offset < 0 || update_dim <= 0 ||
        update_offset > row_dim || update_dim > row_dim - update_offset) {
      return false;
    }
    // This path rejects missing rows, so it must not inspect the index while
    // a queued publication for the same key is still in flight.
    WaitForMissingInserts();
    const size_t row_bytes = static_cast<size_t>(row_dim) * sizeof(float);
    if (default_value_size_hint_ != row_bytes ||
        !value_store_->GetLayoutId().plain()) {
      return false;
    }

    WaitForRetirementBudget();
    auto online_lock = LockOnlineWrite();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    thread_local std::vector<DirectFixedRow> rows;
    if (!BatchGetDirectFixedRows(keys, num_rows, row_dim, tid, &rows)) {
      return false;
    }
    for (int64_t row = 0; row < num_rows; ++row) {
      const auto& direct_row = rows[static_cast<size_t>(row)];
      if (direct_row.missing || direct_row.data == nullptr ||
          direct_row.size != row_bytes) {
        return false;
      }
    }
    if (checkpoint_retention_active_.load(std::memory_order_relaxed)) {
      // See ApplySgdUpdateFlat: a dump may still read the snapshotted handle.
      ApplySgdUpdateFlatRangeRetained(
          keys,
          grads,
          rows,
          num_rows,
          row_dim,
          update_offset,
          update_dim,
          learning_rate,
          row_bytes,
          tid);
      BumpOnlineGeneration();
      return true;
    }
    const auto sgd_update = base::SelectSgdRowUpdate();
    for (int64_t row = 0; row < num_rows; ++row) {
      float* value =
          reinterpret_cast<float*>(
              const_cast<char*>(rows[static_cast<size_t>(row)].data)) +
          update_offset;
      const float* grad = grads + row * update_dim;
      sgd_update(value, grad, update_dim, learning_rate);
    }
    BumpOnlineGeneration();
    return true;
  }

  bool ApplyAdaGradUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdaGradUpdateParams& params,
      unsigned tid) override {
    return ApplyAdaGradUpdateFlatImpl(
        keys, grad_rows, num_rows, embedding_dim, params, tid, false);
  }

  bool ApplyRowWiseAdaGradUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdaGradUpdateParams& params,
      unsigned tid) override {
    return ApplyAdaGradUpdateFlatImpl(
        keys, grad_rows, num_rows, embedding_dim, params, tid, true);
  }

  bool ApplyAdamWUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      const BaseKV::AdamWUpdateParams& params,
      unsigned tid) override {
    // This in-place path needs the plain layout of DRAM and SSD_SLAB. Tiered
    // stores and read epochs hand out value copies, so they keep the row-wise
    // BatchGet/Put path in AdamW::UpdateRows.
    if (read_epochs_ || online_store_ != nullptr)
      return false;
    if (grads == nullptr || keys.Size() != static_cast<size_t>(num_rows) ||
        num_rows < 0 || embedding_dim <= 0) {
      return false;
    }
    if (num_rows == 0)
      return true;
    const size_t row_bytes = static_cast<size_t>(embedding_dim) * sizeof(float);
    const int tag_bits     = static_cast<int>(sizeof(params.parameter_tag) * 8);
    const int shift        = static_cast<int>(sizeof(uint64_t) * 8) - tag_bits;
    const uint64_t key_mask = ~0ULL >> tag_bits;

    // One state entry per distinct row id for each of the three tensors.
    // Repeated input rows accumulate into that entry sequentially in input
    // order and publish once. The row-wise fallback instead re-reads the same
    // pre-update snapshot for every occurrence and publishes per row, so its
    // duplicates are last-wins, not additive.
    thread_local std::vector<uint64_t> unique_keys;
    thread_local std::vector<size_t> row_group;
    thread_local std::unordered_map<uint64_t, size_t> group_index;
    thread_local std::vector<uint64_t> tagged_keys;
    thread_local std::vector<uint64_t> handles;
    thread_local std::vector<uint8_t> row_state;
    thread_local std::vector<size_t> copy_slot;
    thread_local std::vector<float> copies;
    thread_local std::vector<float*> pointers;

    unique_keys.clear();
    group_index.clear();
    group_index.reserve(static_cast<size_t>(num_rows));
    row_group.resize(static_cast<size_t>(num_rows));
    for (int64_t row = 0; row < num_rows; ++row) {
      const uint64_t key  = keys[static_cast<size_t>(row)] & key_mask;
      const auto inserted = group_index.emplace(key, unique_keys.size());
      if (inserted.second)
        unique_keys.push_back(key);
      row_group[static_cast<size_t>(row)] = inserted.first->second;
    }
    const size_t groups   = unique_keys.size();
    const uint8_t tags[3] = {
        params.parameter_tag,
        params.first_moment_tag,
        params.second_moment_tag};
    tagged_keys.resize(groups * 3);
    for (size_t tensor = 0; tensor < 3; ++tensor) {
      const uint64_t tag = static_cast<uint64_t>(tags[tensor]) << shift;
      for (size_t group = 0; group < groups; ++group)
        tagged_keys[tensor * groups + group] = tag | unique_keys[group];
    }
    for (uint64_t key : tagged_keys) {
      if (TableValueBytes(key) != row_bytes)
        return false;
    }

    // The four guards match ApplySgdUpdateFlat's publication order; wait for
    // any queued async miss pre-inserts before inspecting the index.
    WaitForMissingInserts();
    WaitForRetirementBudget();
    auto read_epoch  = LockReadEpoch();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    // The handles fetched below are mutated in place, so no other writer may
    // replace them until the writeback ends. Put, BatchPut, BulkLoad and the
    // flat SGD updates take this lock shared; BatchDelete, LoadCheckpoint,
    // SnapshotKeys, clear and sibling flat AdamW batches take it exclusive,
    // and all of them hold it across their whole mutation. Exclusive here
    // therefore closes the window in which a concurrent Put could retire a
    // handle that the 1 ms delayed recycle then hands to another key.
    // Readers (Get, BatchGet) never take it, and SaveCheckpoint holds it only
    // for its handle snapshot before dumping through retention COW, so a dump
    // keeps running and only its snapshot phase waits for this batch. The cost
    // is that writers wait for the duration of one batch (2 ms on DRAM, 16 ms
    // on SSD_SLAB at 4096x128).
    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    handles.assign(tagged_keys.size(), kValueHandleNone);
    index_->BatchGet(
        base::ConstArray<uint64_t>(tagged_keys), handles.data(), tid);

    const bool retained =
        checkpoint_retention_active_.load(std::memory_order_relaxed);
    // 0 = rewritten in place, 1 = mutable copy, 2 = missing row.
    row_state.assign(handles.size(), 0);
    copy_slot.assign(handles.size(), 0);
    copies.clear();
    std::vector<uint64_t> read_handles;
    std::vector<size_t> read_slots;
    size_t copy_count = 0;
    for (size_t i = 0; i < handles.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        row_state[i] = 2;
        copy_slot[i] = copy_count++;
        continue;
      }
      const char* direct =
          retained ? nullptr : value_store_->DirectPtr(handles[i]);
      if (direct != nullptr) {
        if (value_store_->SlotCapacity(handles[i]) < row_bytes)
          return false;
        continue;
      }
      row_state[i] = 1;
      copy_slot[i] = copy_count++;
      read_handles.push_back(handles[i]);
      read_slots.push_back(i);
    }
    copies.assign(copy_count * static_cast<size_t>(embedding_dim), 0.0f);
    pointers.assign(handles.size(), nullptr);
    for (size_t i = 0; i < handles.size(); ++i) {
      if (row_state[i] == 0) {
        pointers[i] = reinterpret_cast<float*>(
            const_cast<char*>(value_store_->DirectPtr(handles[i])));
      } else {
        pointers[i] =
            copies.data() + copy_slot[i] * static_cast<size_t>(embedding_dim);
      }
    }
    // Every mutation below is destructive, so validate all copied rows first.
    if (!read_handles.empty()) {
      std::vector<ValueStore::ReadResult> results;
      value_store_->BatchRead(read_handles, results);
      if (results.size() != read_handles.size())
        return false;
      for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].data.size() != row_bytes)
          return false;
        std::memcpy(pointers[read_slots[i]], results[i].data.data(), row_bytes);
      }
    }

    // When any row needs a fresh allocation and index publish (missing or
    // retained under an active checkpoint dump), validate every publishable
    // key upfront and stage all in-place rows so an exception during
    // allocation or publication cannot leave partial mutations on live rows.
    bool has_staged_publish = false;
    for (size_t i = 0; i < handles.size(); ++i) {
      if (row_state[i] == 2 || retained) {
        has_staged_publish = true;
        ValidateOnlineRowSize(row_bytes);
        ValidateTableValueSize(tagged_keys[i], row_bytes);
      }
    }
    std::vector<float> staged_inplace;
    std::vector<float*> live_inplace_ptrs;
    std::vector<size_t> live_inplace_slots;
    if (has_staged_publish) {
      size_t inplace_count = 0;
      for (size_t i = 0; i < handles.size(); ++i) {
        if (row_state[i] == 0) {
          ++inplace_count;
        }
      }
      staged_inplace.resize(inplace_count * static_cast<size_t>(embedding_dim));
      live_inplace_ptrs.reserve(inplace_count);
      live_inplace_slots.reserve(inplace_count);
      size_t stage_idx = 0;
      for (size_t i = 0; i < handles.size(); ++i) {
        if (row_state[i] == 0) {
          float* dst = staged_inplace.data() +
                       stage_idx * static_cast<size_t>(embedding_dim);
          std::memcpy(dst, pointers[i], row_bytes);
          live_inplace_ptrs.push_back(pointers[i]);
          live_inplace_slots.push_back(stage_idx);
          pointers[i] = dst;
          ++stage_idx;
        }
      }
    }

    const float decay = 1.0f - params.learning_rate * params.weight_decay;
    const base::AdamWRowParams row_params{
        params.beta1,
        1.0f - params.beta1,
        params.beta2,
        1.0f - params.beta2,
        params.correction1,
        params.correction2,
        decay,
        params.learning_rate,
        params.epsilon};
    const auto row_update = base::SelectAdamWRowUpdate();
    for (int64_t row = 0; row < num_rows; ++row) {
      const size_t group = row_group[static_cast<size_t>(row)];
      row_update(grads + row * embedding_dim,
                 pointers[group],
                 pointers[groups + group],
                 pointers[2 * groups + group],
                 embedding_dim,
                 row_params);
    }

    // In-place rows need no writeback when nothing is staged. Copies are one
    // batched store write when no dump holds their handles; during a dump and
    // for missing rows they are allocated and published atomically as a batch
    // before any staged in-place rows are copied back to live memory.
    std::vector<uint64_t> publish_keys;
    std::vector<ValueStore::WriteSpec> publish_specs;
    std::vector<uint64_t> write_handles;
    std::vector<ValueStore::WriteSpec> writes;
    for (size_t i = 0; i < handles.size(); ++i) {
      if (row_state[i] == 0)
        continue;
      const void* value = pointers[i];
      if (row_state[i] == 2 || retained) {
        publish_keys.push_back(tagged_keys[i]);
        publish_specs.push_back({value, row_bytes});
      } else {
        write_handles.push_back(handles[i]);
        writes.push_back({value, row_bytes});
      }
    }
    if (!publish_keys.empty()) {
      auto new_handles =
          value_store_->BatchAllocAndWrite(publish_keys, publish_specs);
      if (new_handles.size() != publish_keys.size()) {
        RetireHandles(std::move(new_handles));
        throw std::runtime_error(
            "KVEngine::ApplyAdamWUpdateFlat allocation size mismatch");
      }
      for (size_t i = 0; i < new_handles.size(); ++i) {
        if (new_handles[i] == kValueHandleNone) {
          RetireHandles(std::move(new_handles));
          throw std::runtime_error(
              "KVEngine::ApplyAdamWUpdateFlat value allocation failed");
        }
      }
      std::vector<Value_t> old_handles(publish_keys.size(), kValueHandleNone);
      try {
        index_->BatchPutWithOld(
            base::ConstArray<uint64_t>(publish_keys),
            new_handles.data(),
            old_handles.data(),
            tid);
      } catch (...) {
        for (size_t i = 0; i < publish_keys.size(); ++i) {
          Value_t current = kValueHandleNone;
          index_->Get(publish_keys[i], current, tid);
          if (current != new_handles[i]) {
            RetireHandle(new_handles[i]);
            continue;
          }
          if (old_handles[i] == kValueHandleNone) {
            TrackKey(publish_keys[i], tid);
          } else if (old_handles[i] != new_handles[i]) {
            RetireHandle(old_handles[i]);
          }
        }
        throw;
      }
      size_t retired_count = 0;
      for (size_t i = 0; i < publish_keys.size(); ++i) {
        const Value_t old_handle = old_handles[i];
        if (old_handle == kValueHandleNone) {
          TrackKey(publish_keys[i], tid);
        } else if (old_handle != new_handles[i]) {
          old_handles[retired_count++] = old_handle;
        }
      }
      old_handles.resize(retired_count);
      RetireHandles(std::move(old_handles));
    }
    if (has_staged_publish) {
      for (size_t i = 0; i < live_inplace_ptrs.size(); ++i) {
        const float* src =
            staged_inplace.data() +
            live_inplace_slots[i] * static_cast<size_t>(embedding_dim);
        std::memcpy(live_inplace_ptrs[i], src, row_bytes);
      }
    }
    if (!write_handles.empty())
      value_store_->BatchWrite(write_handles, writes);
    return true;
  }

  void BulkLoad(base::ConstArray<uint64_t> keys, const void* value) override {
    BulkLoadRange(keys, value, 0);
  }

  void BulkLoadRange(base::ConstArray<uint64_t> keys,
                     const void* value,
                     unsigned tid,
                     BulkLoadStats* stats = nullptr) override {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto& j          = config_.json_config_;
    const size_t value_size =
        (j.contains("value") && j.at("value").is_object())
            ? j.at("value").value("default_value_size_hint", 0)
            : 0;
    if (value_size == 0) {
      LOG(FATAL) << "KVEngine::BulkLoad requires value_size hint";
    }
    if (keys.Size() == 0) {
      return;
    }
    WaitForMissingInserts();
    WaitForRetirementBudget();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    const char* data = reinterpret_cast<const char*>(value);
    std::vector<uint64_t> bulk_keys;
    std::vector<ValueStore::WriteSpec> specs;
    // Deduplicate keeping the last occurrence so IndexBatchPutWithRollback
    // never sees duplicate keys or double-retires an old handle on failure.
    std::unordered_map<uint64_t, size_t> last_index;
    last_index.reserve(static_cast<size_t>(keys.Size()));
    bool has_dup = false;
    for (int i = 0; i < keys.Size(); ++i) {
      auto [it, inserted] = last_index.emplace(keys[i], static_cast<size_t>(i));
      if (!inserted) {
        it->second = static_cast<size_t>(i);
        has_dup    = true;
      }
    }
    if (!has_dup) {
      bulk_keys.reserve(static_cast<size_t>(keys.Size()));
      specs.reserve(static_cast<size_t>(keys.Size()));
      for (int i = 0; i < keys.Size(); ++i) {
        bulk_keys.push_back(keys[i]);
        specs.push_back(
            ValueStore::WriteSpec{data + i * value_size, value_size});
      }
    } else {
      bulk_keys.reserve(last_index.size());
      specs.reserve(last_index.size());
      for (int i = 0; i < keys.Size(); ++i) {
        if (last_index[keys[i]] != static_cast<size_t>(i)) {
          continue;
        }
        bulk_keys.push_back(keys[i]);
        specs.push_back(
            ValueStore::WriteSpec{data + i * value_size, value_size});
      }
    }
    for (uint64_t key : bulk_keys)
      ValidateTableValueSize(key, value_size);
    const auto prepare_end = clock::now();
    std::vector<uint64_t> handles =
        value_store_->BatchAllocAndWrite(bulk_keys, specs);
    const auto alloc_end = clock::now();
    if (handles.size() != bulk_keys.size()) {
      LOG(FATAL) << "KVEngine::BulkLoad allocation result size mismatch";
    }
    for (size_t i = 0; i < bulk_keys.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        LOG(FATAL) << "KVEngine bulk value allocation failed, key="
                   << bulk_keys[i] << " size=" << value_size;
      }
    }
    const auto validate_end = clock::now();
    const base::ConstArray<uint64_t> put_keys(bulk_keys);
    IndexBatchPutWithRollback(put_keys, handles, tid);
    const auto index_end = clock::now();
    TrackKeys(put_keys, tid);
    const auto track_end = clock::now();
    if (stats != nullptr) {
      auto ns = [](clock::duration duration) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(duration)
                .count());
      };
      stats->prepare_ns         = ns(prepare_end - total_start);
      stats->value_alloc_ns     = ns(alloc_end - prepare_end);
      stats->handle_validate_ns = ns(validate_end - alloc_end);
      stats->index_put_ns       = ns(index_end - validate_end);
      stats->key_track_ns       = ns(track_end - index_end);
      stats->total_ns           = ns(track_end - total_start);
    }
  }

  bool BulkLoadFixedRows(
      base::ConstArray<uint64_t> keys,
      const void* rows,
      size_t row_bytes,
      int64_t num_rows,
      unsigned tid,
      BulkLoadStats* stats          = nullptr,
      DirectFixedRow* inserted_rows = nullptr) override {
    if (online_store_ != nullptr) {
      return false;
    }
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    if ((num_rows != 0 && rows == nullptr) || row_bytes == 0 || num_rows < 0 ||
        keys.Size() != static_cast<size_t>(num_rows)) {
      return false;
    }
    if (default_value_size_hint_ != row_bytes ||
        !value_store_->GetLayoutId().plain()) {
      return false;
    }

    WaitForRetirementBudget();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::shared_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    std::vector<uint64_t> handles(
        static_cast<size_t>(num_rows), kValueHandleNone);
    for (int i = 0; i < keys.Size(); ++i) {
      const size_t expected = TableValueBytes(keys[i]);
      if (expected == 0) {
        table_written_unregistered_[KeyTag(keys[i])].store(
            true, std::memory_order_release);
      } else if (expected != row_bytes) {
        return false;
      }
    }
    const auto prepare_end  = clock::now();
    constexpr size_t kBatch = 512;
    char* destinations[kBatch];
    const auto* source = static_cast<const char*>(rows);
    for (size_t begin = 0; begin < handles.size(); begin += kBatch) {
      const size_t count = std::min(kBatch, handles.size() - begin);
      if (!value_store_->AllocBatch(
              row_bytes, count, handles.data() + begin, destinations)) {
        // Nothing has been published yet, including earlier batches.
        for (uint64_t allocated : handles) {
          if (allocated != kValueHandleNone)
            value_store_->Free(allocated);
        }
        return false;
      }
      for (size_t j = 0; j < count; ++j) {
        const size_t i = begin + j;
        std::memcpy(destinations[j], source + i * row_bytes, row_bytes);
        if (inserted_rows != nullptr)
          inserted_rows[i] = DirectFixedRow{destinations[j], row_bytes, false};
      }
    }
    const auto alloc_end    = clock::now();
    const auto validate_end = alloc_end;
    IndexBatchPutWithRollback(keys, handles, tid);
    const auto index_end = clock::now();
    TrackKeys(keys, tid);
    const auto track_end = clock::now();
    if (stats != nullptr) {
      auto ns = [](clock::duration duration) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(duration)
                .count());
      };
      stats->prepare_ns         = ns(prepare_end - total_start);
      stats->value_alloc_ns     = ns(alloc_end - prepare_end);
      stats->handle_validate_ns = ns(validate_end - alloc_end);
      stats->index_put_ns       = ns(index_end - validate_end);
      stats->key_track_ns       = ns(track_end - index_end);
      stats->total_ns           = ns(track_end - total_start);
    }
    return true;
  }

  bool SaveCheckpoint(const std::string& file,
                      const std::string& metadata) override {
    DrainBackgroundWork();
    // A dump no longer holds checkpoint_mu_ for its whole run, so concurrent
    // saves are serialized here instead of by that lock.
    std::lock_guard<std::mutex> save_guard(checkpoint_save_mu_);
    auto online_lock = LockOnlineWrite();
    if (file.empty()) {
      LOG(ERROR) << "KVEngine checkpoint path is empty";
      return false;
    }

    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    std::vector<uint64_t> keys = CollectCheckpointKeys();
    // Alloc-on-write stores keep a published handle's bytes until Retire(), so
    // the dump can run on a handle snapshot without blocking commits. The
    // deferral below keeps replaced handles readable for the whole dump.
    const bool deferred = value_store_->RetainsValueBytesUntilRetire();
    std::vector<Value_t> handles;
    bool missing_key = false;
    if (deferred) {
      BeginCheckpointRetention();
      handles.resize(keys.size(), kValueHandleNone);
      if (!keys.empty()) {
        index_->BatchGet(base::ConstArray<uint64_t>(keys), handles.data(), 0);
      }
      for (const Value_t handle : handles) {
        missing_key = missing_key || handle == kValueHandleNone;
      }
      checkpoint_lock.unlock();
    }
    // Ends deferred retirement on every exit, write failures included.
    struct RetentionScope {
      explicit RetentionScope(KVEngineComposite* owner) : engine(owner) {}
      ~RetentionScope() {
        if (engine != nullptr)
          engine->EndCheckpointRetirement();
      }
      KVEngineComposite* engine;
    } retention_scope(deferred ? this : nullptr);
    if (missing_key) {
      LOG(ERROR) << "KVEngine checkpoint tracked a key with no value handle";
      return false;
    }
    // The dump no longer needs the write lock: deferred retention keeps the
    // snapshotted handles readable, and the non-deferred path still holds
    // checkpoint_mu_ exclusively, so no writer can replace bytes in place.
    if (online_lock.owns_lock())
      online_lock.unlock();
    return WriteCheckpointFile(
        file, metadata, keys, deferred ? &handles : nullptr);
  }

  bool LoadCheckpoint(const std::string& file,
                      const std::string& expected_metadata) override {
    DrainBackgroundWork();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    if (HasCheckpointRecords()) {
      LOG(ERROR) << "KVEngine checkpoint load requires an empty engine";
      return false;
    }
    if (file.empty()) {
      LOG(ERROR) << "KVEngine checkpoint path is empty";
      return false;
    }

    std::error_code error;
    const std::uintmax_t file_size = std::filesystem::file_size(file, error);
    if (error || file_size > std::numeric_limits<uint64_t>::max()) {
      LOG(ERROR) << "Failed to inspect checkpoint file: " << file;
      return false;
    }
    uint64_t remaining = static_cast<uint64_t>(file_size);
    std::ifstream input(file, std::ios::binary);
    if (!input) {
      LOG(ERROR) << "Failed to open checkpoint file: " << file;
      return false;
    }

    std::array<char, kCheckpointMagic.size()> magic{};
    uint32_t version       = 0;
    uint64_t metadata_size = 0;
    uint64_t record_count  = 0;
    if (!ReadBytes(input, magic.data(), magic.size(), &remaining) ||
        !ReadPod(input, &version, &remaining) ||
        !ReadPod(input, &metadata_size, &remaining) ||
        !ReadPod(input, &record_count, &remaining) ||
        magic != kCheckpointMagic ||
        (version != kCheckpointVersion && version != 2) ||
        metadata_size > remaining ||
        metadata_size > std::numeric_limits<size_t>::max()) {
      LOG(ERROR) << "Invalid or truncated checkpoint header: " << file;
      return false;
    }
    ValueStore::LayoutId file_layout;
    if (version == kCheckpointVersion &&
        (!ReadPod(input, &file_layout.strategy, &remaining) ||
         !ReadPod(input, &file_layout.checksum, &remaining))) {
      LOG(ERROR) << "Truncated checkpoint layout identity: " << file;
      return false;
    }

    std::string metadata(static_cast<size_t>(metadata_size), '\0');
    if (!ReadBytes(input, metadata.data(), metadata_size, &remaining)) {
      LOG(ERROR) << "Truncated checkpoint metadata: " << file;
      return false;
    }
    if (metadata != expected_metadata) {
      // Print both sides: after an optimizer key-layout change the stored
      // metadata lacks the new marker, and a bare "mismatch" hides why.
      LOG(ERROR) << "Checkpoint metadata mismatch: " << file << " (stored="
                 << metadata << " expected=" << expected_metadata << ")";
      return false;
    }
    const ValueStore::LayoutId layout_id = value_store_->GetLayoutId();
    if (version == 2) {
      if (!layout_id.plain()) {
        LOG(ERROR) << "Checkpoint has no SSD layout identity: " << file;
        return false;
      }
    } else if (file_layout.strategy != layout_id.strategy ||
               file_layout.checksum != layout_id.checksum) {
      LOG(ERROR) << "Checkpoint SSD layout identity mismatch: " << file;
      return false;
    }
    if (remaining < sizeof(uint64_t)) {
      LOG(ERROR) << "Checkpoint checksum is missing: " << file;
      return false;
    }
    if (record_count > std::numeric_limits<size_t>::max() ||
        record_count >
            (remaining - sizeof(uint64_t)) / (2 * sizeof(uint64_t))) {
      LOG(ERROR) << "Invalid checkpoint record count: " << file;
      return false;
    }

    uint64_t checksum = kCheckpointChecksumSeed;
    UpdateChecksum(&checksum, magic.data(), magic.size());
    UpdateChecksumPod(&checksum, version);
    UpdateChecksumPod(&checksum, metadata_size);
    UpdateChecksumPod(&checksum, record_count);
    if (version == kCheckpointVersion) {
      UpdateChecksumPod(&checksum, file_layout.strategy);
      UpdateChecksumPod(&checksum, file_layout.checksum);
    }
    UpdateChecksum(&checksum, metadata.data(), metadata.size());
    std::vector<std::pair<uint64_t, std::string>> records;
    records.reserve(static_cast<size_t>(record_count));
    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(static_cast<size_t>(record_count));
    for (uint64_t i = 0; i < record_count; ++i) {
      uint64_t key        = 0;
      uint64_t value_size = 0;
      if (!ReadPod(input, &key, &remaining) ||
          !ReadPod(input, &value_size, &remaining) || value_size > remaining ||
          value_size > std::numeric_limits<size_t>::max() ||
          !seen_keys.insert(key).second) {
        LOG(ERROR) << "Invalid or truncated checkpoint record: " << file;
        return false;
      }
      std::string value(static_cast<size_t>(value_size), '\0');
      if (!ReadBytes(input, value.data(), value_size, &remaining)) {
        LOG(ERROR) << "Truncated checkpoint value: " << file;
        return false;
      }
      UpdateChecksumPod(&checksum, key);
      UpdateChecksumPod(&checksum, value_size);
      UpdateChecksum(&checksum, value.data(), value.size());
      records.emplace_back(key, std::move(value));
    }
    uint64_t saved_checksum = 0;
    if (!ReadPod(input, &saved_checksum, &remaining) || remaining != 0) {
      LOG(ERROR) << "Checkpoint contains trailing data: " << file;
      return false;
    }
    if (saved_checksum != checksum) {
      LOG(ERROR) << "Checkpoint checksum mismatch: " << file;
      return false;
    }

    for (const auto& record : records) {
      PutInternal(
          record.first, record.second.data(), record.second.size(), 0, false);
    }
    return true;
  }

  uint64_t CheckpointRecordCount() const override { return ActiveKeyCount(); }

  // The sharded key sets keep this exact without collecting or sorting: a key
  // is inserted once no matter how many threads overwrite it.
  uint64_t ActiveKeyCount() const override {
    return active_key_count_.load(std::memory_order_acquire);
  }

  std::vector<uint64_t> SnapshotKeys() const override {
    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    return CollectCheckpointKeys();
  }

  void clear() override {
    DrainBackgroundWork();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    const std::vector<uint64_t> keys = CollectCheckpointKeys();
    if (!keys.empty()) {
      DeleteKeysLocked(base::ConstArray<uint64_t>(keys), 0);
    }
  }

  void Util() override {
    const double util = index_->Utilization();
    if (util < 0.0) {
      LOG(INFO) << "KVEngine index utilization=unsupported"
                << " value=" << value_store_->GetInfo();
    } else {
      LOG(INFO) << "KVEngine index utilization=" << util
                << " value=" << value_store_->GetInfo();
    }
  }

  void DebugInfo() const override {
    index_->DebugInfo();
    LOG(INFO) << value_store_->GetInfo();
  }

  std::string ExtraResultFields() const override {
    if (read_epochs_)
      WaitForBackgroundWork();
    auto online_lock = LockOnlineRead();
    const std::string fields =
        (value_store_ ? value_store_->ExtraResultFields() : "") +
        sgd_read_time_.Fields("tier_sgd_read") +
        sgd_write_time_.Fields("tier_sgd_write") +
        migration_read_time_.Fields("tier_migration_read") +
        migration_prepare_time_.Fields("tier_migration_prepare") +
        migration_publish_time_.Fields("tier_migration_publish") +
        " read_epochs=" + std::to_string(read_epochs_) +
        " retired_rows_pending=" +
        std::to_string(retired_rows_pending_.load()) +
        " retired_rows_peak=" + std::to_string(retired_rows_peak_.load()) +
        " retired_rows_limit=" + std::to_string(retired_rows_limit_) +
        retirement_wait_time_.Fields("retirement_wait") +
        reclamation_free_time_.Fields("reclamation_free") +
        reclamation_time_.Fields("reclamation");
    if (online_store_ == nullptr)
      return fields;
    return fields +
           " online_promoted_rows=" + std::to_string(online_promoted_rows_) +
           " online_migration_read_rows=" +
           std::to_string(online_migration_read_rows_) +
           " online_exchange_batches=" +
           std::to_string(online_exchange_batches_) +
           " online_capacity_rejects=" +
           std::to_string(online_capacity_rejects_) +
           " online_async=" + std::to_string(online_async_) +
           " online_submitted_jobs=" + std::to_string(online_submitted_jobs_) +
           " online_stale_jobs=" + std::to_string(online_stale_jobs_) +
           " online_queue_drops=" + std::to_string(online_queue_drops_) +
           " online_ghost_keys=" + std::to_string(online_ghost_.size()) +
           " online_ghost_limit=" + std::to_string(online_ghost_limit_);
  }

  void ResetStats() override {
    DrainBackgroundWork();
    DrainBackgroundWork();
    retirement_wait_time_.Reset();
    reclamation_free_time_.Reset();
    reclamation_time_.Reset();
    auto online_lock = LockOnlineWrite();
    sgd_read_time_.Reset();
    sgd_write_time_.Reset();
    migration_read_time_.Reset();
    migration_prepare_time_.Reset();
    migration_publish_time_.Reset();
    if (online_store_ != nullptr) {
      online_promoted_rows_       = 0;
      online_migration_read_rows_ = 0;
      online_exchange_batches_    = 0;
      online_capacity_rejects_    = 0;
      online_submitted_jobs_ = online_stale_jobs_ = online_queue_drops_ = 0;
    }
    if (value_store_) {
      value_store_->ResetStats();
    }
  }

private:
  struct CheckpointKeyShard {
    std::mutex mu;
    std::unordered_set<uint64_t> keys;
  };
  // 64 shards keep concurrent TrackKey calls independent; deletes and point
  // lookups stay O(1) regardless of how many keys the store holds.
  static constexpr size_t kCheckpointKeyShardCount = 64;

  void WaitForRetirementBudget() {
    if (checkpoint_retention_active_.load(std::memory_order_acquire) &&
        checkpoint_deferred_pending_.load(std::memory_order_acquire) >=
            retired_rows_limit_) {
      const auto begin = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lock(checkpoint_retire_mu_);
      checkpoint_retire_cv_.wait(lock, [this] {
        return !checkpoint_retention_active_.load(std::memory_order_acquire) ||
               checkpoint_deferred_pending_.load(std::memory_order_acquire) <
                   retired_rows_limit_;
      });
      lock.unlock();
      retirement_wait_time_.Record(begin);
    }
    if (!read_epochs_ || retired_rows_pending_.load() < retired_rows_limit_)
      return;
    const auto begin = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(background_mu_);
    reclaim_requested_ = true;
    background_cv_.notify_all();
    // Wait before taking publication locks: readers and the reclaimer must
    // remain free to finish. In-flight batches can overshoot this row
    // threshold.
    background_cv_.wait(lock, [this] {
      return background_error_ ||
             retired_rows_pending_.load() < retired_rows_limit_;
    });
    if (background_error_)
      std::rethrow_exception(background_error_);
    lock.unlock();
    retirement_wait_time_.Record(begin);
  }

  std::unique_lock<folly::rcu_domain> LockReadEpoch() const {
    RethrowBackgroundError();
    std::unique_lock<folly::rcu_domain> lock(read_domain_, std::defer_lock);
    if (read_epochs_)
      lock.lock();
    return lock;
  }

  void WaitForBackgroundWork() const {
    if (!online_async_ && !read_epochs_)
      return;
    std::unique_lock<std::mutex> lock(background_mu_);
    background_cv_.wait(lock, [this] {
      return background_error_ ||
             (!background_active_ && !background_pending_ &&
              !reclaim_requested_ && retired_rows_pending_.load() == 0);
    });
    if (background_error_)
      std::rethrow_exception(background_error_);
  }

  bool DeferCheckpointRetirement(std::vector<uint64_t>& handles) {
    std::lock_guard<std::mutex> lock(checkpoint_retire_mu_);
    if (!checkpoint_retention_active_.load(std::memory_order_relaxed))
      return false;
    checkpoint_deferred_retire_.insert(
        checkpoint_deferred_retire_.end(), handles.begin(), handles.end());
    checkpoint_deferred_pending_.fetch_add(
        handles.size(), std::memory_order_release);
    return true;
  }

  // A checkpoint that dumps snapshotted handles drops the write lock, so a
  // mutation may replace a handle it still has to read. Deferring retirement
  // keeps those slots alive until the dump finishes; the store must promise
  // bytes stay put until Retire() for this to be used.
  void BeginCheckpointRetention() {
    std::lock_guard<std::mutex> lock(checkpoint_retire_mu_);
    checkpoint_retention_active_.store(true, std::memory_order_release);
  }

  void EndCheckpointRetirement() {
    std::vector<uint64_t> deferred;
    {
      std::lock_guard<std::mutex> lock(checkpoint_retire_mu_);
      checkpoint_retention_active_.store(false, std::memory_order_release);
      checkpoint_deferred_pending_.store(0, std::memory_order_release);
      deferred.swap(checkpoint_deferred_retire_);
    }
    checkpoint_retire_cv_.notify_all();
    RetireHandles(std::move(deferred));
  }

  void RetireHandle(uint64_t handle) {
    if (handle == kValueHandleNone)
      return;
    if (!read_epochs_ &&
        !checkpoint_retention_active_.load(std::memory_order_relaxed)) {
      value_store_->Retire(handle);
      return;
    }
    RetireHandles({handle});
  }

  void RetireHandles(std::vector<uint64_t> handles) {
    handles.erase(std::remove(handles.begin(), handles.end(), kValueHandleNone),
                  handles.end());
    if (handles.empty())
      return;
    if (checkpoint_retention_active_.load(std::memory_order_relaxed) &&
        DeferCheckpointRetirement(handles)) {
      return;
    }
    if (!read_epochs_) {
      for (uint64_t handle : handles)
        value_store_->Retire(handle);
      return;
    }
    const size_t count = handles.size();
    uint64_t pending   = 0;
    {
      std::unique_lock<std::mutex> lock(background_mu_);
      if (background_error_)
        std::rethrow_exception(background_error_);
      try {
        retired_handles_.insert(
            retired_handles_.end(), handles.begin(), handles.end());
      } catch (...) {
        // Publication already happened. Preserve allocations until destruction
        // rather than reusing a value that may still have readers.
        background_error_ = std::current_exception();
        background_pending_.reset();
        background_stop_ = true;
        lock.unlock();
        background_cv_.notify_all();
        throw;
      }
      pending            = retired_rows_pending_.fetch_add(count) + count;
      reclaim_requested_ = true;
    }
    uint64_t peak = retired_rows_peak_.load();
    while (peak < pending &&
           !retired_rows_peak_.compare_exchange_weak(peak, pending)) {
    }
    background_cv_.notify_all();
  }

  bool BatchGetFlatRangeImpl(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t row_dim,
      int64_t value_offset,
      int64_t value_dim,
      unsigned tid,
      MissingPositionsOutput* missing,
      BatchGetFlatStats* stats,
      bool collect_profile) {
    if (missing != nullptr) {
      missing->count = 0;
    }
    if (online_store_ != nullptr) {
      return false;
    }
    if (values == nullptr || num_rows < 0 || row_dim <= 0 || value_offset < 0 ||
        value_dim <= 0 || value_offset > row_dim ||
        value_dim > row_dim - value_offset ||
        keys.Size() != static_cast<size_t>(num_rows)) {
      return false;
    }

    if (missing != nullptr) {
      if (missing->capacity < static_cast<size_t>(num_rows) ||
          (num_rows > 0 && missing->positions == nullptr)) {
        return false;
      }
    }

    auto read_epoch = LockReadEpoch();
    const size_t stored_row_bytes =
        static_cast<size_t>(row_dim) * sizeof(float);
    if (default_value_size_hint_ != stored_row_bytes) {
      return false;
    }

    const size_t source_offset_bytes =
        static_cast<size_t>(value_offset) * sizeof(float);
    const size_t output_row_bytes =
        static_cast<size_t>(value_dim) * sizeof(float);

    thread_local std::vector<Value_t> handles;
    handles.assign(keys.Size(), kValueHandleNone);

    const bool profile_enabled = stats != nullptr && collect_profile;
    if (stats != nullptr) {
      stats->index_lookup_ns = 0;
      stats->zero_fill_ns    = 0;
      stats->row_copy_ns     = 0;
      stats->missing_rows    = 0;
    }

    if (num_rows == 0) {
      return true;
    }

    const auto index_lookup_start =
        profile_enabled ? std::chrono::steady_clock::now()
                        : std::chrono::steady_clock::time_point{};
    if (keys.Size() > 0) {
      index_->BatchGet(keys, handles.data(), tid);
    }
    if (profile_enabled) {
      stats->index_lookup_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - index_lookup_start)
              .count());
    }

    uint64_t missing_rows = 0;
    const auto row_copy_start =
        profile_enabled ? std::chrono::steady_clock::now()
                        : std::chrono::steady_clock::time_point{};
    if (!value_store_->ReadFlatFixedRowSlices(
            handles.data(),
            static_cast<size_t>(num_rows),
            values,
            stored_row_bytes,
            source_offset_bytes,
            output_row_bytes,
            &missing_rows,
            missing == nullptr
                ? nullptr
                : reinterpret_cast<int64_t*>(missing->positions))) {
      return false;
    }
    if (stats != nullptr) {
      if (profile_enabled) {
        stats->row_copy_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - row_copy_start)
                .count());
      }
      stats->missing_rows = missing_rows;
    }

    if (missing != nullptr) {
      missing->count = static_cast<size_t>(missing_rows);
    }

    return true;
  }

  struct TieringTime {
    std::atomic<uint64_t> total_ns{0}, max_ns{0}, calls{0};

    void Record(std::chrono::steady_clock::time_point begin) {
      const uint64_t elapsed = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - begin)
              .count());
      total_ns.fetch_add(elapsed, std::memory_order_relaxed);
      calls.fetch_add(1, std::memory_order_relaxed);
      uint64_t maximum = max_ns.load(std::memory_order_relaxed);
      while (maximum < elapsed &&
             !max_ns.compare_exchange_weak(
                 maximum, elapsed, std::memory_order_relaxed)) {
      }
    }

    void Reset() {
      total_ns.store(0, std::memory_order_relaxed);
      max_ns.store(0, std::memory_order_relaxed);
      calls.store(0, std::memory_order_relaxed);
    }

    std::string Fields(const std::string& name) const {
      return " " + name + "_ns=" + std::to_string(total_ns.load()) + " " +
             name + "_max_ns=" + std::to_string(max_ns.load()) + " " + name +
             "_calls=" + std::to_string(calls.load());
    }
  };

  // AdaGrad/RowWiseAdaGrad in-place path. It is the zero-allocation DRAM form
  // of the optimizer update: the two tensors share the row ids, so one batched
  // index lookup resolves both and the gradient is applied to the live rows.
  // Repeated keys hit the same handle, so they accumulate in input order.
  //
  // It returns false for everything it cannot rewrite safely, which keeps the
  // optimizer on its allocating FetchOwnedRows + BatchPut path:
  //   - read epochs or an online tier, where BatchGet hands out copies;
  //   - a checkpoint dump holding the handles it snapshotted (retention);
  //   - a value store without direct DRAM backing (SSD_SLAB, tiered, static
  //     layouts), so the SSD writeback that fixed the lost updates stays in
  //     effect;
  //   - any missing key or unexpected row size, because this path cannot
  //     insert and must not write a partial row (RowWiseAdaGrad inserts
  //     missing rows from zero, AdaGrad skips them).
  //
  // It takes the exclusive checkpoint lock plus ApplySgdUpdateFlat's four
  // publication guards, so no concurrent Put/BatchPut/Delete or checkpoint
  // handle snapshot can replace a row under the in-place writes.
  bool ApplyAdaGradUpdateFlatImpl(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const BaseKV::AdaGradUpdateParams& params,
      unsigned tid,
      bool row_wise) {
    if (read_epochs_ || online_store_ != nullptr)
      return false;
    if (grad_rows == nullptr || keys.Size() != static_cast<size_t>(num_rows) ||
        num_rows < 0 || embedding_dim <= 0) {
      return false;
    }
    if (num_rows == 0)
      return true;
    // Only a directly addressable DRAM store can be rewritten in place; tiered
    // and SSD stores keep a handle's bytes behind a copy or a page read.
    if (value_store_->RDMABackingData() == nullptr)
      return false;
    const size_t row_bytes = static_cast<size_t>(embedding_dim) * sizeof(float);
    const size_t acc_bytes = row_wise ? sizeof(float) : row_bytes;
    const int tag_bits     = static_cast<int>(sizeof(params.parameter_tag) * 8);
    const int shift        = static_cast<int>(sizeof(uint64_t) * 8) - tag_bits;
    const uint64_t key_mask = ~0ULL >> tag_bits;
    const size_t rows       = static_cast<size_t>(num_rows);

    thread_local std::vector<uint64_t> tagged_keys;
    thread_local std::vector<uint64_t> handles;
    thread_local std::vector<float*> param_rows;
    thread_local std::vector<float*> acc_rows;

    tagged_keys.resize(rows * 2);
    const uint8_t tags[2] = {params.parameter_tag, params.accumulator_tag};
    for (size_t tensor = 0; tensor < 2; ++tensor) {
      const uint64_t tag = static_cast<uint64_t>(tags[tensor]) << shift;
      for (size_t row = 0; row < rows; ++row)
        tagged_keys[tensor * rows + row] = tag | (keys[row] & key_mask);
    }

    WaitForMissingInserts();
    WaitForRetirementBudget();
    auto read_epoch  = LockReadEpoch();
    auto online_lock = LockOnlineWrite();
    BumpOnlineGeneration();
    std::unique_lock<std::shared_mutex> checkpoint_lock(checkpoint_mu_);
    if (checkpoint_retention_active_.load(std::memory_order_relaxed))
      return false;

    handles.assign(tagged_keys.size(), kValueHandleNone);
    index_->BatchGet(
        base::ConstArray<uint64_t>(tagged_keys), handles.data(), tid);
    // Every row must already live in a directly addressable value of exactly
    // the row size, otherwise the caller's BatchPut path owns the write. All
    // rows are validated before the first mutation.
    //
    // SlotCapacity is the value's stored byte length, not a rounded allocation
    // budget: BatchGet hands the caller SlotCapacity(handle) / sizeof(float)
    // floats (see the DirectPtr branch of BatchGet), and the row-wise fallbacks
    // reject anything that is not exactly embedding_dim. Exact-length DRAM
    // allocators (PERSIST_LOOP_SLAB, PERSIST_MEMORY_POOL and
    // CONCURRENT_SLAB_MEMORY_POOL) record the requested byte count, whereas
    // R2_SLAB/R2ShmMalloc report jemalloc's rounded je_malloc_usable_size; any
    // mismatch here declines the in-place update instead of reading past the
    // stored value.
    param_rows.resize(rows);
    acc_rows.resize(rows);
    for (size_t row = 0; row < rows; ++row) {
      if (handles[row] == kValueHandleNone ||
          handles[rows + row] == kValueHandleNone) {
        return false;
      }
      const char* param = value_store_->DirectPtr(handles[row]);
      const char* acc   = value_store_->DirectPtr(handles[rows + row]);
      const size_t param_expected = TableValueBytes(tagged_keys[row]);
      const size_t acc_expected   = TableValueBytes(tagged_keys[rows + row]);
      if (param == nullptr || acc == nullptr || row_bytes != param_expected ||
          acc_bytes != acc_expected ||
          value_store_->SlotCapacity(handles[row]) < row_bytes ||
          value_store_->SlotCapacity(handles[rows + row]) < acc_bytes) {
        return false;
      }
      param_rows[row] = reinterpret_cast<float*>(const_cast<char*>(param));
      acc_rows[row]   = reinterpret_cast<float*>(const_cast<char*>(acc));
    }

    const auto row_wise_update = base::SelectRowWiseAdaGradRowUpdate();
    const auto adagrad_update  = base::SelectAdaGradRowUpdate();
    for (int64_t row = 0; row < num_rows; ++row) {
      const size_t index    = static_cast<size_t>(row);
      const float* row_grad = grad_rows[index];
      float* param          = param_rows[index];
      float* acc            = acc_rows[index];
      if (row_wise) {
        row_wise_update(
            row_grad,
            param,
            acc,
            embedding_dim,
            params.learning_rate,
            params.epsilon);
        continue;
      }
      adagrad_update(
          row_grad,
          param,
          acc,
          embedding_dim,
          params.learning_rate,
          params.epsilon);
    }
    return true;
  }

  // A dump may still read handles snapshotted before it released
  // checkpoint_mu_, so every rewritten row is published as a new allocation.
  // Repeated keys accumulate in one copy and publish once; copying per
  // occurrence would let the last gradient overwrite the earlier ones.
  void ApplySgdUpdateFlatRetained(
      const std::vector<uint64_t>& keys,
      const float* grads,
      const std::vector<DirectFixedRow>& rows,
      int64_t num_rows,
      int64_t dim,
      float learning_rate,
      size_t row_bytes,
      unsigned tid) {
    thread_local std::vector<size_t> group_of;
    thread_local std::vector<uint64_t> group_keys;
    thread_local std::vector<float> group_values;
    thread_local std::unordered_map<uint64_t, size_t> group_index;
    const size_t row_dim = static_cast<size_t>(dim);
    group_of.resize(static_cast<size_t>(num_rows));
    group_keys.clear();
    group_values.clear();
    group_index.clear();
    group_index.reserve(static_cast<size_t>(num_rows));
    for (int64_t r = 0; r < num_rows; ++r) {
      const size_t row    = static_cast<size_t>(r);
      const auto inserted = group_index.emplace(keys[row], group_keys.size());
      if (inserted.second) {
        group_keys.push_back(keys[row]);
        const size_t base = group_values.size();
        group_values.resize(base + row_dim, 0.0f);
        if (!rows[row].missing) {
          std::memcpy(group_values.data() + base, rows[row].data, row_bytes);
        }
      }
      group_of[row] = inserted.first->second;
    }
    for (int64_t r = 0; r < num_rows; ++r) {
      const size_t row  = static_cast<size_t>(r);
      float* value      = group_values.data() + group_of[row] * row_dim;
      const float* grad = grads + r * dim;
#pragma omp simd
      for (int64_t c = 0; c < dim; ++c)
        value[c] -= learning_rate * grad[c];
    }
    for (size_t group = 0; group < group_keys.size(); ++group) {
      PutInternal(group_keys[group],
                  group_values.data() + group * row_dim,
                  row_bytes,
                  tid,
                  false);
    }
  }

  void ApplySgdUpdateFlatRangeRetained(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      const std::vector<DirectFixedRow>& rows,
      int64_t num_rows,
      int64_t row_dim,
      int64_t update_offset,
      int64_t update_dim,
      float learning_rate,
      size_t row_bytes,
      unsigned tid) {
    thread_local std::vector<size_t> group_of;
    thread_local std::vector<uint64_t> group_keys;
    thread_local std::vector<float> group_values;
    thread_local std::unordered_map<uint64_t, size_t> group_index;
    const size_t dim = static_cast<size_t>(row_dim);
    group_of.resize(static_cast<size_t>(num_rows));
    group_keys.clear();
    group_values.clear();
    group_index.clear();
    group_index.reserve(static_cast<size_t>(num_rows));
    for (int64_t r = 0; r < num_rows; ++r) {
      const size_t row    = static_cast<size_t>(r);
      const uint64_t key  = keys[r];
      const auto inserted = group_index.emplace(key, group_keys.size());
      if (inserted.second) {
        group_keys.push_back(key);
        const size_t base = group_values.size();
        group_values.resize(base + dim, 0.0f);
        std::memcpy(group_values.data() + base, rows[row].data, row_bytes);
      }
      group_of[row] = inserted.first->second;
    }
    for (int64_t r = 0; r < num_rows; ++r) {
      const size_t row = static_cast<size_t>(r);
      float* value     = group_values.data() + group_of[row] * dim +
                     static_cast<size_t>(update_offset);
      const float* grad = grads + r * update_dim;
#pragma omp simd
      for (int64_t column = 0; column < update_dim; ++column) {
        value[column] -= learning_rate * grad[column];
      }
    }
    for (size_t group = 0; group < group_keys.size(); ++group) {
      PutInternal(group_keys[group],
                  group_values.data() + group * dim,
                  row_bytes,
                  tid,
                  false);
    }
  }

  void ApplySgdMixedRows(
      const std::vector<uint64_t>& keys,
      const float* grads,
      int64_t dim,
      float learning_rate,
      unsigned tid,
      std::vector<uint64_t>* cold_keys,
      std::vector<OnlineSnapshot>* snapshots,
      UpdateFlatStats* stats) {
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
    ValidateOnlineRowSize(row_bytes);
    std::vector<uint64_t> unique_keys;
    std::vector<size_t> row_indices;
    std::unordered_map<uint64_t, size_t> positions;
    positions.reserve(keys.size());
    for (uint64_t key : keys) {
      const auto inserted = positions.emplace(key, unique_keys.size());
      if (inserted.second)
        unique_keys.push_back(key);
      row_indices.push_back(inserted.first->second);
    }
    std::vector<Value_t> handles(unique_keys.size(), kValueHandleNone);
    index_->BatchGet(
        base::ConstArray<uint64_t>(unique_keys), handles.data(), tid);
    const bool retained =
        checkpoint_retention_active_.load(std::memory_order_relaxed);
    std::vector<float*> pointers(unique_keys.size());
    std::vector<std::vector<float>> missing(unique_keys.size());
    // A dump keeps the snapshotted handles readable, so DRAM rows are updated
    // in copies and published as new allocations while it runs.
    std::vector<std::vector<float>> dram_copies(
        retained ? unique_keys.size() : 0);
    std::vector<uint64_t> ssd_handles;
    std::vector<size_t> ssd_rows;
    for (size_t i = 0; i < unique_keys.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        missing[i].assign(static_cast<size_t>(dim), 0.0f);
        pointers[i] = missing[i].data();
      } else if (const char* ptr = value_store_->DirectPtr(handles[i])) {
        if (value_store_->SlotCapacity(handles[i]) < row_bytes) {
          throw std::runtime_error("SGD row dimension exceeds DRAM value size");
        }
        if (retained) {
          dram_copies[i].resize(static_cast<size_t>(dim));
          std::memcpy(dram_copies[i].data(), ptr, row_bytes);
          pointers[i] = dram_copies[i].data();
        } else {
          pointers[i] = reinterpret_cast<float*>(const_cast<char*>(ptr));
        }
      } else {
        ssd_handles.push_back(handles[i]);
        ssd_rows.push_back(i);
        cold_keys->push_back(unique_keys[i]);
      }
    }
    std::vector<ValueStore::ReadResult> ssd_values;
    if (!ssd_handles.empty()) {
      const auto begin = std::chrono::steady_clock::now();
      value_store_->BatchRead(ssd_handles, ssd_values);
      sgd_read_time_.Record(begin);
    }
    if (ssd_values.size() != ssd_rows.size())
      throw std::runtime_error("SGD read count mismatch");
    std::vector<std::vector<float>> ssd_floats(ssd_rows.size());
    for (size_t i = 0; i < ssd_rows.size(); ++i) {
      if (ssd_values[i].data.size() != row_bytes)
        throw std::runtime_error("SGD SSD row size mismatch");
      ssd_floats[i].resize(static_cast<size_t>(dim));
      std::memcpy(ssd_floats[i].data(), ssd_values[i].data.data(), row_bytes);
      pointers[ssd_rows[i]] = ssd_floats[i].data();
    }
    // Duplicate keys share a destination and apply gradients in input order.
    for (size_t row = 0; row < keys.size(); ++row) {
      float* value      = pointers[row_indices[row]];
      const float* grad = grads + row * dim;
#pragma omp simd
      for (int64_t column = 0; column < dim; ++column) {
        value[column] -= learning_rate * grad[column];
      }
    }
    std::vector<ValueStore::WriteSpec> updates;
    for (const auto& value : ssd_floats)
      updates.push_back({value.data(), row_bytes});
    if (retained) {
      // Publishing a fresh handle keeps the dump's snapshot bytes intact; the
      // old slots stay readable until the retention window closes.
      for (size_t i = 0; i < unique_keys.size(); ++i) {
        if (!dram_copies[i].empty()) {
          PutInternal(
              unique_keys[i], dram_copies[i].data(), row_bytes, tid, false);
        }
      }
      if (!ssd_handles.empty()) {
        const auto begin = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ssd_rows.size(); ++i) {
          PutInternal(unique_keys[ssd_rows[i]],
                      ssd_floats[i].data(),
                      row_bytes,
                      tid,
                      false);
        }
        sgd_write_time_.Record(begin);
      }
    } else if (!ssd_handles.empty()) {
      // BatchGet's SSD results are copies, so every modified cold row needs
      // explicit writeback before a subsequent read or promotion can see it.
      const auto begin = std::chrono::steady_clock::now();
      value_store_->BatchWrite(ssd_handles, updates);
      sgd_write_time_.Record(begin);
    }
    for (size_t i = 0; i < unique_keys.size(); ++i) {
      if (handles[i] != kValueHandleNone)
        continue;
      PutInternal(unique_keys[i], missing[i].data(), row_bytes, tid, false);
      if (stats != nullptr)
        ++stats->missing_rows;
    }
    for (size_t i = 0; i < ssd_rows.size(); ++i) {
      const size_t row = ssd_rows[i];
      CaptureSnapshot(
          *snapshots,
          unique_keys[row],
          handles[row],
          ssd_floats[i].data(),
          row_bytes,
          keys.size());
    }
  }

  std::shared_lock<folly::SharedMutex> LockOnlineRead() const {
    std::shared_lock<folly::SharedMutex> lock(online_mu_, std::defer_lock);
    if (online_store_ != nullptr) {
      RethrowBackgroundError();
      lock.lock();
    }
    return lock;
  }

  std::unique_lock<folly::SharedMutex> LockOnlineWrite() const {
    // Writers must serialize even when there is no online store: several
    // index paths (notably BatchInsertKnownAbsent) are only correct for a
    // single writer, and the engine has no other engine-level write lock.
    // Readers keep using the lock-free/RCU paths.
    RethrowBackgroundError();
    return std::unique_lock<folly::SharedMutex>(online_mu_);
  }

  void RethrowBackgroundError() const {
    if (!online_async_ && !read_epochs_)
      return;
    std::lock_guard<std::mutex> lock(background_mu_);
    if (background_error_)
      std::rethrow_exception(background_error_);
  }

  void BumpOnlineGeneration() {
    if (online_store_ != nullptr)
      ++online_generation_;
  }

  static size_t AdmissionBudget(size_t rows) {
    return std::min<size_t>(256, 16 * std::max<size_t>(1, (rows + 499) / 500));
  }

  void CaptureSnapshot(
      std::vector<OnlineSnapshot>& snapshots,
      uint64_t key,
      uint64_t handle,
      const void* data,
      size_t size,
      size_t request_rows) const {
    if (!online_async_ || handle == kValueHandleNone ||
        snapshots.size() >= AdmissionBudget(request_rows) ||
        online_ghost_.count(key) == 0 ||
        value_store_->DirectPtr(handle) != nullptr)
      return;
    if (size != default_value_size_hint_)
      throw std::runtime_error("online snapshot size mismatch");
    for (const auto& snapshot : snapshots)
      if (snapshot.key == key)
        return;
    const char* begin = static_cast<const char*>(data);
    snapshots.push_back({key, handle, std::vector<char>(begin, begin + size)});
  }

  void BackgroundLoop() {
    for (;;) {
      std::unique_ptr<OnlineJob> job;
      std::vector<uint64_t> retired;
      {
        std::unique_lock<std::mutex> lock(background_mu_);
        background_cv_.wait(lock, [this] {
          return background_stop_ || background_pending_ || reclaim_requested_;
        });
        if (!background_pending_ && !reclaim_requested_)
          return;
        job = std::move(background_pending_);
        retired.swap(retired_handles_);
        reclaim_requested_ = false;
        background_active_ = true;
      }
      try {
        if (job)
          RunBackgroundJob(*job);
        if (!retired.empty()) {
          const auto begin = std::chrono::steady_clock::now();
          // Every queued publication precedes this grace period. Readers of
          // those versions must finish before any of their slots can be reused.
          read_domain_.synchronize();
          const auto free_begin = std::chrono::steady_clock::now();
          // Admission retains its read epoch and validates under background_mu_
          // before enqueue. Retirement of that source follows its publication
          // under the same mutex. Run the job before freeing this retired
          // batch.
          std::sort(retired.begin(), retired.end());
          for (uint64_t handle : retired)
            value_store_->Free(handle);
          reclamation_free_time_.Record(free_begin);
          reclamation_time_.Record(begin);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(background_mu_);
        background_error_ = std::current_exception();
        background_pending_.reset();
        background_stop_ = true;
      }
      {
        std::lock_guard<std::mutex> lock(background_mu_);
        retired_rows_pending_.fetch_sub(retired.size());
        background_active_ = false;
      }
      background_cv_.notify_all();
    }
  }

  void RunBackgroundJob(OnlineJob& job) {
    std::vector<uint64_t> victim_keys, hot_keys, old_handles;
    std::vector<size_t> victim_slots;
    std::vector<std::vector<char>> victim_data;
    {
      auto lock = LockOnlineWrite();
      if (job.generation != online_generation_) {
        ++online_stale_jobs_;
        return;
      }
      job.hot.erase(std::remove_if(job.hot.begin(),
                                   job.hot.end(),
                                   [&](const auto& hot) {
                                     Value_t current = kValueHandleNone;
                                     index_->Get(hot.key, current, 0);
                                     return current != hot.handle;
                                   }),
                    job.hot.end());
      if (job.hot.empty()) {
        ++online_stale_jobs_;
        return;
      }
      for (size_t scanned = 0; scanned < online_residents_.size() &&
                               victim_keys.size() < job.hot.size();
           ++scanned) {
        const size_t slot  = online_cursor_++ % online_residents_.size();
        const uint64_t key = online_residents_[slot];
        Value_t handle     = kValueHandleNone;
        index_->Get(key, handle, 0);
        if (handle == kValueHandleNone)
          continue;
        const char* ptr = value_store_->DirectPtr(handle);
        if (ptr == nullptr)
          continue;
        victim_slots.push_back(slot);
        victim_keys.push_back(key);
        old_handles.push_back(handle);
        victim_data.emplace_back(ptr, ptr + default_value_size_hint_);
      }
    }
    const size_t count = victim_keys.size();
    if (count == 0)
      return;
    std::vector<ValueStore::WriteSpec> victim_specs, hot_specs;
    for (const auto& value : victim_data)
      victim_specs.push_back({value.data(), value.size()});
    for (size_t i = 0; i < count; ++i) {
      hot_keys.push_back(job.hot[i].key);
      old_handles.push_back(job.hot[i].handle);
      hot_specs.push_back({job.hot[i].data.data(), job.hot[i].data.size()});
    }
    // Private copies need no engine guard. A foreground mutation invalidates
    // the entire batch before it can publish either side of the exchange.
    const auto prepare_begin = std::chrono::steady_clock::now();
    auto replacements = online_store_->PrepareExchange(victim_specs, hot_specs);
    migration_prepare_time_.Record(prepare_begin);
    bool published = false;
    try {
      auto lock = LockOnlineWrite();
      if (replacements.empty()) {
        online_capacity_rejects_ += count;
        return;
      }
      if (job.generation != online_generation_) {
        ++online_stale_jobs_;
      } else {
        std::vector<uint64_t> keys = victim_keys;
        keys.insert(keys.end(), hot_keys.begin(), hot_keys.end());
        for (size_t i = 0; i < keys.size(); ++i) {
          Value_t current = kValueHandleNone;
          index_->Get(keys[i], current, 0);
          if (current != old_handles[i])
            throw std::logic_error("online generation missed a mutation");
        }
        std::vector<Value_t> retired(keys.size(), kValueHandleNone);
        const auto publish_begin = std::chrono::steady_clock::now();
        online_store_->ExchangeDramKeys(victim_keys, hot_keys);
        index_->BatchPutWithOld(
            base::ConstArray<uint64_t>(keys),
            replacements.data(),
            retired.data(),
            0);
        published = true;
        // A completed migration preserves values. Only foreground mutations
        // invalidate other snapshots; source handles detect moved rows.
        for (size_t i = 0; i < count; ++i) {
          CHECK_EQ(retired[i], old_handles[i]);
          CHECK_EQ(retired[i + count], old_handles[i + count]);
          online_residents_[victim_slots[i]] = hot_keys[i];
          online_ghost_.erase(hot_keys[i]);
        }
        for (uint64_t handle : retired)
          RetireHandle(handle);
        online_promoted_rows_ += count;
        ++online_exchange_batches_;
        migration_publish_time_.Record(publish_begin);
      }
    } catch (...) {
      if (!published)
        for (uint64_t handle : replacements)
          value_store_->Free(handle);
      throw;
    }
    if (!published)
      for (uint64_t handle : replacements)
        value_store_->Free(handle);
  }

  void ValidateOnlineRowSize(size_t size) const {
    if (online_store_ != nullptr && size != default_value_size_hint_) {
      throw std::invalid_argument(
          "online admission requires the configured fixed row size");
    }
  }

  static constexpr uint8_t KeyTag(uint64_t key) {
    return static_cast<uint8_t>(key >> 56);
  }

  size_t TableValueBytes(uint64_t key) const {
    return table_value_bytes_[KeyTag(key)].load(std::memory_order_relaxed);
  }

  void ValidateTableValueSize(uint64_t key, size_t size) const {
    const size_t expected = TableValueBytes(key);
    if (expected == 0) {
      table_written_unregistered_[KeyTag(key)].store(
          true, std::memory_order_release);
      return;
    }
    if (expected != size) {
      throw std::invalid_argument(
          "KVEngine table value size mismatch: key=" + std::to_string(key) +
          " expected_bytes=" + std::to_string(expected) +
          " actual_bytes=" + std::to_string(size));
    }
  }

  bool AllRowsUseRegisteredWidth(base::ConstArray<uint64_t> keys,
                                 const std::vector<Value_t>& handles,
                                 size_t row_bytes) const {
    for (size_t row = 0; row < handles.size(); ++row) {
      if (handles[row] == kValueHandleNone)
        continue;
      const uint8_t tag = KeyTag(keys[static_cast<int>(row)]);
      if (table_value_bytes_[tag].load(std::memory_order_relaxed) !=
              row_bytes ||
          table_written_unregistered_[tag].load(std::memory_order_acquire)) {
        return false;
      }
    }
    return true;
  }

  void ResetTableValueSizes() {
    for (auto& entry : table_value_bytes_) {
      entry.store(0, std::memory_order_relaxed);
    }
    for (auto& entry : table_written_unregistered_) {
      entry.store(false, std::memory_order_relaxed);
    }
  }

  void ReadValue(uint64_t key,
                 std::string& value,
                 bool* cold          = nullptr,
                 Value_t* out_handle = nullptr) {
    Value_t handle = kValueHandleNone;
    index_->Get(key, handle);
    if (out_handle != nullptr)
      *out_handle = handle;
    ReadValueByHandle(handle, value, cold, TableValueBytes(key));
  }

  void ReadValueByHandle(Value_t handle,
                         std::string& value,
                         bool* cold            = nullptr,
                         size_t expected_bytes = 0) {
    if (handle == kValueHandleNone) {
      value.clear();
      return;
    }
    if (expected_bytes == 0 && online_store_ == nullptr && !read_epochs_) {
      value_store_->ReadValue(handle, value);
      return;
    }
    if (const char* ptr = value_store_->DirectPtr(handle)) {
      const size_t bytes =
          expected_bytes != 0
              ? expected_bytes
              : (online_store_ != nullptr ? default_value_size_hint_
                                          : value_store_->SlotCapacity(handle));
      if (expected_bytes != 0 &&
          value_store_->SlotCapacity(handle) < expected_bytes) {
        throw std::runtime_error(
            "KVEngine read slot shorter than the registered table value size");
      }
      value.resize(bytes);
      std::memcpy(value.data(), ptr, value.size());
      return;
    }
    if (cold != nullptr)
      *cold = true;
    value.resize(expected_bytes != 0 ? expected_bytes
                                     : value_store_->SlotCapacity(handle));
    const size_t actual =
        value_store_->Read(handle, value.data(), value.size());
    if (expected_bytes != 0 && actual != expected_bytes) {
      throw std::runtime_error(
          "KVEngine read returned fewer bytes than the registered table value "
          "size");
    }
    value.resize(actual);
  }

  // Coalesces the per-record key/size/value pieces into large file writes
  // while leaving the on-disk layout byte-identical.
  class CheckpointOutputBuffer {
  public:
    explicit CheckpointOutputBuffer(std::ofstream& output) : output_(output) {}

    void Append(const void* data, size_t size) {
      if (!ok_ || size == 0)
        return;
      const char* begin = static_cast<const char*>(data);
      if (size >= kLimit) {
        ok_ = Flush();
        if (!ok_)
          return;
        output_.write(begin, static_cast<std::streamsize>(size));
        ok_ = output_.good();
        return;
      }
      if (buffer_.size() + size > kLimit) {
        ok_ = Flush();
        if (!ok_)
          return;
      }
      buffer_.insert(buffer_.end(), begin, begin + size);
    }

    bool Flush() {
      if (!ok_)
        return false;
      if (!buffer_.empty()) {
        output_.write(
            buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        buffer_.clear();
      }
      ok_ = output_.good();
      return ok_;
    }

    bool Good() const { return ok_; }

  private:
    static constexpr size_t kLimit = 1U << 20;
    std::ofstream& output_;
    std::vector<char> buffer_;
    bool ok_ = true;
  };

  // Runs under the checkpoint write lock when handles is null (the store
  // rewrites values in place, so the dump has to stay serialized).
  bool WriteCheckpointFile(const std::string& file,
                           const std::string& metadata,
                           const std::vector<uint64_t>& keys,
                           const std::vector<Value_t>* handles) {
    const std::filesystem::path checkpoint_path(file);
    std::filesystem::path temp_path(file);
    temp_path += ".tmp";
    std::error_code error;
    std::filesystem::remove(temp_path, error);

    std::ofstream output(temp_path, std::ios::binary | std::ios::trunc);
    if (!output) {
      LOG(ERROR) << "Failed to open checkpoint temp file: " << temp_path;
      return false;
    }

    const uint64_t metadata_size = static_cast<uint64_t>(metadata.size());
    const uint64_t record_count  = static_cast<uint64_t>(keys.size());
    uint64_t checksum            = kCheckpointChecksumSeed;
    UpdateChecksum(&checksum, kCheckpointMagic.data(), kCheckpointMagic.size());
    UpdateChecksumPod(&checksum, kCheckpointVersion);
    UpdateChecksumPod(&checksum, metadata_size);
    UpdateChecksumPod(&checksum, record_count);
    const ValueStore::LayoutId layout_id = value_store_->GetLayoutId();
    UpdateChecksumPod(&checksum, layout_id.strategy);
    UpdateChecksumPod(&checksum, layout_id.checksum);
    UpdateChecksum(&checksum, metadata.data(), metadata.size());
    CheckpointOutputBuffer buffer(output);
    buffer.Append(kCheckpointMagic.data(), kCheckpointMagic.size());
    buffer.Append(&kCheckpointVersion, sizeof(kCheckpointVersion));
    buffer.Append(&metadata_size, sizeof(metadata_size));
    buffer.Append(&record_count, sizeof(record_count));
    buffer.Append(&layout_id.strategy, sizeof(layout_id.strategy));
    buffer.Append(&layout_id.checksum, sizeof(layout_id.checksum));
    buffer.Append(metadata.data(), metadata.size());
    bool write_ok = buffer.Good();

    auto append_record = [&](uint64_t key, const char* data, size_t size) {
      const uint64_t value_size = static_cast<uint64_t>(size);
      UpdateChecksumPod(&checksum, key);
      UpdateChecksumPod(&checksum, value_size);
      UpdateChecksum(&checksum, data, size);
      buffer.Append(&key, sizeof(key));
      buffer.Append(&value_size, sizeof(value_size));
      buffer.Append(data, size);
      return buffer.Good();
    };

    if (handles == nullptr) {
      for (size_t i = 0; i < keys.size(); ++i) {
        const uint64_t key = keys[i];
        std::string value;
        ReadValue(key, value);
        if (!Exists(key, 0)) {
          LOG(ERROR) << "KVEngine checkpoint tracked key is missing: " << key;
          write_ok = false;
          break;
        }
        if (!append_record(key, value.data(), value.size())) {
          write_ok = false;
          break;
        }
      }
    } else if (online_store_ != nullptr) {
      // Online admission rows are sized by the configured hint, which the
      // generic BatchRead capacity does not know.
      for (size_t i = 0; i < keys.size(); ++i) {
        std::string value;
        ReadValueByHandle(
            (*handles)[i], value, nullptr, TableValueBytes(keys[i]));
        if (!append_record(keys[i], value.data(), value.size())) {
          write_ok = false;
          break;
        }
      }
    } else {
      // One I/O batch per chunk instead of one synchronous read per row.
      constexpr size_t kReadChunk = 4096;
      std::vector<uint64_t> chunk_handles;
      std::vector<ValueStore::ReadResult> results;
      chunk_handles.reserve(kReadChunk);
      for (size_t begin = 0; begin < keys.size(); begin += kReadChunk) {
        const size_t end   = std::min(begin + kReadChunk, keys.size());
        const size_t count = end - begin;
        chunk_handles.assign(handles->begin() + begin, handles->begin() + end);
        value_store_->BatchRead(chunk_handles, results);
        if (results.size() != count) {
          LOG(ERROR) << "KVEngine checkpoint read result size mismatch";
          write_ok = false;
          break;
        }
        for (size_t i = 0; i < count; ++i) {
          const uint64_t key    = keys[begin + i];
          const size_t expected = TableValueBytes(key);
          const auto& data      = results[i].data;
          if (expected != 0 && data.size() < expected) {
            LOG(ERROR)
                << "KVEngine checkpoint read returned fewer bytes than the "
                   "registered table value size: key="
                << key;
            write_ok = false;
            break;
          }
          const size_t bytes = expected != 0 ? expected : data.size();
          if (!append_record(key, data.data(), bytes)) {
            write_ok = false;
            break;
          }
        }
        if (!write_ok)
          break;
      }
    }
    buffer.Append(&checksum, sizeof(checksum));
    write_ok = write_ok && buffer.Flush();
    output.flush();
    write_ok = write_ok && output.good();
    output.close();
    write_ok = write_ok && !output.fail();
    if (!write_ok) {
      LOG(ERROR) << "Failed to write checkpoint temp file: " << temp_path;
      std::filesystem::remove(temp_path, error);
      return false;
    }

    error.clear();
    std::filesystem::rename(temp_path, checkpoint_path, error);
    if (error) {
      LOG(ERROR) << "Failed to publish checkpoint " << checkpoint_path << ": "
                 << error.message();
      std::filesystem::remove(temp_path, error);
      return false;
    }
    return true;
  }

  void MaybeAdmit(const std::vector<uint64_t>& cold_keys,
                  unsigned tid,
                  size_t request_rows,
                  std::vector<OnlineSnapshot> snapshots = {},
                  uint64_t generation                   = 0) {
    auto online_lock = LockOnlineWrite();
    // LOCAL_SHM may combine many 500-row windows into a single request.
    const size_t budget = AdmissionBudget(request_rows);
    std::vector<uint64_t> hot_keys, hot_handles;
    std::unordered_set<uint64_t> seen;
    for (uint64_t key : cold_keys) {
      if (!seen.insert(key).second || online_store_->DramKeyEligible(key))
        continue;
      Value_t handle = kValueHandleNone;
      index_->Get(key, handle, tid);
      if (handle == kValueHandleNone ||
          value_store_->DirectPtr(handle) != nullptr)
        continue;
      if (online_ghost_.count(key) == 0) {
        const uint64_t token = ++online_ghost_token_;
        online_ghost_[key]   = token;
        online_ghost_fifo_.emplace_back(key, token);
        while (online_ghost_fifo_.size() > online_ghost_limit_) {
          const auto expired = online_ghost_fifo_.front();
          online_ghost_fifo_.pop_front();
          auto found = online_ghost_.find(expired.first);
          if (found != online_ghost_.end() && found->second == expired.second) {
            online_ghost_.erase(found);
          }
        }
        continue;
      }
      hot_keys.push_back(key);
      hot_handles.push_back(handle);
      if (hot_keys.size() == budget)
        break;
    }
    if (hot_keys.empty())
      return;
    if (online_async_) {
      if (generation != online_generation_) {
        ++online_stale_jobs_;
        return;
      }
      auto job        = std::make_unique<OnlineJob>();
      job->generation = generation;
      for (size_t i = 0; i < hot_keys.size(); ++i) {
        auto found = std::find_if(
            snapshots.begin(), snapshots.end(), [&](const auto& snapshot) {
              return snapshot.key == hot_keys[i] &&
                     snapshot.handle == hot_handles[i];
            });
        if (found != snapshots.end())
          job->hot.push_back(std::move(*found));
      }
      if (job->hot.empty())
        return;
      {
        std::lock_guard<std::mutex> lock(background_mu_);
        if (background_pending_ &&
            background_pending_->generation != generation) {
          background_pending_.reset();
          ++online_stale_jobs_;
        }
        if (background_pending_) {
          for (auto& hot : job->hot) {
            auto& pending = background_pending_->hot;
            if (pending.size() == 256) {
              ++online_queue_drops_;
              break;
            }
            if (std::none_of(
                    pending.begin(), pending.end(), [&](const auto& row) {
                      return row.key == hot.key;
                    })) {
              pending.push_back(std::move(hot));
            }
          }
        } else {
          background_pending_ = std::move(job);
          ++online_submitted_jobs_;
        }
      }
      background_cv_.notify_one();
      return;
    }

    std::vector<uint64_t> victim_keys, victim_handles;
    std::vector<size_t> victim_slots;
    std::vector<std::vector<char>> victim_data;
    for (size_t scanned = 0; scanned < online_residents_.size() &&
                             victim_keys.size() < hot_keys.size();
         ++scanned) {
      const size_t slot  = online_cursor_++ % online_residents_.size();
      const uint64_t key = online_residents_[slot];
      Value_t handle     = kValueHandleNone;
      index_->Get(key, handle, tid);
      if (handle == kValueHandleNone)
        continue;
      const char* ptr = value_store_->DirectPtr(handle);
      if (ptr == nullptr)
        continue;
      victim_slots.push_back(slot);
      victim_keys.push_back(key);
      victim_handles.push_back(handle);
      victim_data.emplace_back(ptr, ptr + default_value_size_hint_);
    }
    const size_t count = victim_keys.size();
    if (count == 0)
      return;
    hot_keys.resize(count);
    hot_handles.resize(count);
    std::vector<ValueStore::ReadResult> hot_data;
    online_migration_read_rows_ += count;
    // Re-read after acquiring the write lock: a sparse update may have
    // replaced the value between the foreground read and this admission.
    const auto read_begin = std::chrono::steady_clock::now();
    value_store_->BatchRead(hot_handles, hot_data);
    migration_read_time_.Record(read_begin);
    if (hot_data.size() != count)
      throw std::runtime_error("online read count mismatch");
    std::vector<uint64_t> keys = victim_keys;
    keys.insert(keys.end(), hot_keys.begin(), hot_keys.end());
    std::vector<ValueStore::WriteSpec> specs;
    for (const auto& value : victim_data)
      specs.push_back({value.data(), value.size()});
    for (const auto& value : hot_data) {
      if (value.data.size() != default_value_size_hint_) {
        throw std::runtime_error("online value size mismatch");
      }
      specs.push_back({value.data.data(), value.data.size()});
    }
    std::vector<Value_t> old(keys.size(), kValueHandleNone);
    online_store_->ExchangeDramKeys(victim_keys, hot_keys);
    std::vector<uint64_t> replacements;
    const auto prepare_begin = std::chrono::steady_clock::now();
    try {
      replacements = value_store_->BatchAllocAndWrite(keys, specs);
    } catch (...) {
      online_store_->ExchangeDramKeys(hot_keys, victim_keys);
      throw;
    }
    migration_prepare_time_.Record(prepare_begin);
    bool valid = replacements.size() == keys.size();
    for (size_t i = 0; i < replacements.size(); ++i) {
      valid =
          valid && replacements[i] != kValueHandleNone &&
          (value_store_->DirectPtr(replacements[i]) != nullptr) == (i >= count);
    }
    if (!valid) {
      for (uint64_t handle : replacements)
        value_store_->Free(handle);
      online_store_->ExchangeDramKeys(hot_keys, victim_keys);
      online_capacity_rejects_ += count;
      return;
    }
    const auto publish_begin = std::chrono::steady_clock::now();
    index_->BatchPutWithOld(
        base::ConstArray<uint64_t>(keys), replacements.data(), old.data(), tid);
    for (size_t i = 0; i < count; ++i) {
      CHECK_EQ(old[i], victim_handles[i]);
      CHECK_EQ(old[i + count], hot_handles[i]);
      online_residents_[victim_slots[i]] = hot_keys[i];
      online_ghost_.erase(hot_keys[i]);
    }
    // Both new copies are complete before publication. All readers hold a
    // shared guard through their copy, so retiring these handles is safe.
    for (uint64_t handle : old)
      RetireHandle(handle);
    online_promoted_rows_ += count;
    ++online_exchange_batches_;
    migration_publish_time_.Record(publish_begin);
  }

  static bool ReadBytes(
      std::ifstream& input, void* data, uint64_t size, uint64_t* remaining) {
    if (remaining == nullptr || size > *remaining ||
        size > static_cast<uint64_t>(
                   (std::numeric_limits<std::streamsize>::max)())) {
      return false;
    }
    if (size != 0) {
      input.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
      if (!input) {
        return false;
      }
    }
    *remaining -= size;
    return true;
  }

  template <typename T>
  static bool ReadPod(std::ifstream& input, T* value, uint64_t* remaining) {
    return ReadBytes(input, value, sizeof(*value), remaining);
  }

  static void
  UpdateChecksum(uint64_t* checksum, const void* data, size_t size) {
    if (size != 0) {
      *checksum = xxhash(data, size, *checksum);
    }
  }

  template <typename T>
  static void UpdateChecksumPod(uint64_t* checksum, const T& value) {
    UpdateChecksum(checksum, &value, sizeof(value));
  }

  std::vector<uint64_t> CollectCheckpointKeys() const {
    std::vector<uint64_t> keys;
    keys.reserve(active_key_count_.load(std::memory_order_relaxed));
    for (const auto& shard : checkpoint_key_shards_) {
      std::lock_guard<std::mutex> lock(shard->mu);
      keys.insert(keys.end(), shard->keys.begin(), shard->keys.end());
    }
    // Keep checkpoint record order deterministic across runs.
    std::sort(keys.begin(), keys.end());
    return keys;
  }

  bool HasCheckpointRecords() const {
    return active_key_count_.load(std::memory_order_relaxed) != 0;
  }

  void InitCheckpointKeys() {
    checkpoint_key_shards_.reserve(kCheckpointKeyShardCount);
    for (size_t i = 0; i < kCheckpointKeyShardCount; ++i)
      checkpoint_key_shards_.push_back(std::make_unique<CheckpointKeyShard>());
  }

  void ValidateCheckpointTid(unsigned tid) const {
    if (tid >= checkpoint_tid_limit_) {
      LOG(FATAL) << "KVEngine checkpoint tid out of range: " << tid
                 << " >= " << checkpoint_tid_limit_;
    }
  }

  CheckpointKeyShard& CheckpointShard(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return *checkpoint_key_shards_[key & (kCheckpointKeyShardCount - 1)];
  }

  void TrackKey(uint64_t key, unsigned tid) {
    (void)tid;
    auto& shard = CheckpointShard(key);
    std::lock_guard<std::mutex> lock(shard.mu);
    if (shard.keys.insert(key).second) {
      active_key_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void TrackKeys(base::ConstArray<uint64_t> keys, unsigned tid) {
    (void)tid;
    if (keys.Size() >= static_cast<int>(kCheckpointKeyShardCount)) {
      // Bulk loads insert a large batch: take every shard once instead of
      // paying a lock round trip per key.
      std::vector<std::unique_lock<std::mutex>> locks;
      locks.reserve(kCheckpointKeyShardCount);
      for (auto& shard : checkpoint_key_shards_)
        locks.emplace_back(shard->mu);
      uint64_t added = 0;
      for (int i = 0; i < keys.Size(); ++i) {
        CheckpointKeyShard& shard = CheckpointShard(keys[i]);
        if (shard.keys.insert(keys[i]).second)
          ++added;
      }
      active_key_count_.fetch_add(added, std::memory_order_relaxed);
      return;
    }
    for (int i = 0; i < keys.Size(); ++i)
      TrackKey(keys[i], tid);
  }

  void EraseKey(uint64_t key) {
    auto& shard = CheckpointShard(key);
    std::lock_guard<std::mutex> lock(shard.mu);
    if (shard.keys.erase(key) != 0) {
      active_key_count_.fetch_sub(1, std::memory_order_relaxed);
    }
  }

  uint64_t DeleteKeysLocked(base::ConstArray<uint64_t> keys, unsigned tid) {
    (void)tid;
    if (!index_->SupportsDelete()) {
      // An index that cannot delete must report unsupported rather than
      // "already missing". Skip the per-key scan and make the no-op visible.
      RECSTORE_LOG_EVERY_MS(ERROR, 60000)
          << "engine=kv_composite event=delete_unsupported requested="
          << keys.Size()
          << " keys; the index cannot remove rows, leaving them in place";
      return 0;
    }
    uint64_t deleted = 0;
    for (int i = 0; i < keys.Size(); ++i) {
      uint64_t key = keys[i];
      // Index::Delete may rewrite the key it is given, so erase the tracked
      // copy instead of the mutated argument. The removed handle comes back
      // from the same locked lookup as the delete, so a concurrent Put of the
      // same key cannot make us retire a handle that is no longer in the index.
      const uint64_t tracked_key = key;
      Value_t handle             = kValueHandleNone;
      if (index_->Delete(key, &handle) != DeleteStatus::kDeleted) {
        continue;
      }
      RetireHandle(handle);
      EraseKey(tracked_key);
      ++deleted;
    }
    return deleted;
  }

  // BulkLoad allocates every value before touching the index, so a refused key
  // (CCEH directory cap) must release the rows that never landed. Keys that
  // already landed stay readable; they need checkpoint tracking, and an
  // overwrite must retire the value it replaced.
  void IndexBatchPutWithRollback(base::ConstArray<uint64_t> keys,
                                 std::vector<uint64_t>& handles,
                                 unsigned tid) {
    std::vector<Value_t> old_handles(handles.size(), kValueHandleNone);
    try {
      index_->BatchPutWithOld(keys, handles.data(), old_handles.data(), tid);
    } catch (...) {
      std::unordered_set<Value_t> retired_old;
      for (size_t i = 0; i < handles.size(); ++i) {
        Value_t current = kValueHandleNone;
        index_->Get(keys[static_cast<int>(i)], current, tid);
        if (current != handles[i]) {
          RetireHandle(handles[i]);
          continue;
        }
        if (old_handles[i] == kValueHandleNone) {
          TrackKey(keys[static_cast<int>(i)], tid);
        } else if (old_handles[i] != handles[i] &&
                   retired_old.insert(old_handles[i]).second) {
          RetireHandle(old_handles[i]);
        }
      }
      throw;
    }
    for (size_t i = 0; i < handles.size(); ++i) {
      if (old_handles[i] != kValueHandleNone && old_handles[i] != handles[i]) {
        RetireHandle(old_handles[i]);
      }
    }
  }

  struct PutInternalStats {
    std::uint64_t alloc_ns = 0;
    std::uint64_t index_ns = 0;
    std::uint64_t track_ns = 0;
  };

  void PutInternal(uint64_t key,
                   const void* data,
                   size_t size,
                   unsigned tid,
                   bool emit_fence,
                   PutInternalStats* stats = nullptr) {
    ValidateOnlineRowSize(size);
    ValidateTableValueSize(key, size);
    (void)tid;
    (void)emit_fence;
    using clock = std::chrono::steady_clock;
    const auto alloc_start =
        stats != nullptr ? clock::now() : clock::time_point{};
    Value_t new_handle = value_store_->AllocAndWrite(key, data, size);
    if (new_handle == kValueHandleNone) {
      LOG(FATAL) << "KVEngine value allocation failed, key=" << key
                 << " size=" << size;
      return;
    }
    const auto index_start =
        stats != nullptr ? clock::now() : clock::time_point{};
    Value_t old_handle = kValueHandleNone;
    try {
      old_handle = index_->Put(key, new_handle, tid);
    } catch (...) {
      // The index refused the row (e.g. the CCEH directory is at its depth
      // cap). Free the value slot allocated for it so a failed write does not
      // also leak storage.
      RetireHandle(new_handle);
      throw;
    }
    if (old_handle != kValueHandleNone && old_handle != new_handle) {
      RetireHandle(old_handle);
    }
    const auto track_start =
        stats != nullptr ? clock::now() : clock::time_point{};
    // Checkpoint tracking already contains overwritten keys. Delete removes
    // them under the exclusive checkpoint lock, so reinsertion tracks again.
    if (old_handle == kValueHandleNone) {
      TrackKey(key, tid);
    }
    if (stats != nullptr) {
      const auto end = clock::now();
      stats->alloc_ns += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              index_start - alloc_start)
              .count());
      stats->index_ns += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              track_start - index_start)
              .count());
      stats->track_ns += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              end - track_start)
              .count());
    }
  }

  inline static constexpr std::array<char, 8> kCheckpointMagic =
      recstore::checkpoint_format::kMagic;
  inline static constexpr uint32_t kCheckpointVersion =
      recstore::checkpoint_format::kVersion;
  inline static constexpr uint64_t kCheckpointChecksumSeed =
      recstore::checkpoint_format::kChecksumSeed;

  BaseKVConfig config_;
  std::unique_ptr<Index> index_;
  std::unique_ptr<ValueStore> value_store_;
  bool read_epochs_ = false;
  mutable folly::rcu_domain read_domain_;
  std::atomic<uint64_t> retired_rows_pending_{0}, retired_rows_peak_{0};
  uint64_t retired_rows_limit_    = 65536;
  int num_threads_                = 0;
  size_t default_value_size_hint_ = 0;
  // Table-layer fixed value length per 8-bit key tag; 0 means unregistered and
  // reads fall back to the allocator's slot capacity.
  std::array<std::atomic<size_t>, 256> table_value_bytes_;
  // A tag written while unregistered may hold short rows that were validated
  // only against the allocator slot size; keep the per-row capacity check for
  // those tags even after a late RegisterTableValueSize().
  mutable std::array<std::atomic<bool>, 256> table_written_unregistered_;
  HybridValueStore* online_store_ = nullptr;
  // ponytail: serialize opt-in exchange and writes; shard this guard only
  // after measurements show contention on a changing working set.
  mutable folly::SharedMutex online_mu_;
  // ponytail: a single pending batch and one worker bound temporary payloads;
  // use per-row versions only if global-generation retries limit admission.
  bool online_async_          = false;
  uint64_t online_generation_ = 0;
  std::thread background_thread_;
  mutable std::mutex background_mu_;
  mutable std::condition_variable background_cv_;
  std::unique_ptr<OnlineJob> background_pending_;
  std::vector<uint64_t> retired_handles_;
  bool reclaim_requested_ = false;
  bool background_active_ = false, background_stop_ = false;
  std::exception_ptr background_error_;
  mutable std::mutex missing_mu_;
  std::condition_variable missing_cv_;
  std::deque<MissingInsertJob> missing_queue_;
  std::thread missing_thread_;
  std::atomic<bool> async_missing_insert_allowed_{true};
  std::atomic<bool> missing_pending_{false};
  std::atomic<bool> missing_has_error_{false};
  bool missing_stop_          = false;
  bool missing_active_        = false;
  bool missing_disabled_      = false;
  size_t missing_queued_keys_ = 0;
  std::exception_ptr missing_error_;
  static constexpr size_t kMissingQueueKeyLimit = 1u << 20;
  std::vector<uint64_t> online_residents_;
  size_t online_cursor_        = 0;
  size_t online_ghost_limit_   = 0;
  uint64_t online_ghost_token_ = 0;
  std::unordered_map<uint64_t, uint64_t> online_ghost_;
  std::deque<std::pair<uint64_t, uint64_t>> online_ghost_fifo_;
  uint64_t online_promoted_rows_       = 0;
  uint64_t online_migration_read_rows_ = 0;
  uint64_t online_exchange_batches_    = 0;
  uint64_t online_capacity_rejects_    = 0;
  uint64_t online_submitted_jobs_ = 0, online_stale_jobs_ = 0,
           online_queue_drops_ = 0;
  TieringTime sgd_read_time_, sgd_write_time_, retirement_wait_time_;
  TieringTime reclamation_time_, reclamation_free_time_;
  TieringTime migration_read_time_, migration_prepare_time_,
      migration_publish_time_;
  mutable std::shared_mutex checkpoint_mu_;
  // Serializes dumps because checkpoint_mu_ is held only for the snapshot.
  mutable std::mutex checkpoint_save_mu_;
  // Retirement deferred while a checkpoint dumps snapshotted handles.
  mutable std::mutex checkpoint_retire_mu_;
  std::condition_variable checkpoint_retire_cv_;
  std::atomic<bool> checkpoint_retention_active_{false};
  std::atomic<uint64_t> checkpoint_deferred_pending_{0};
  std::vector<uint64_t> checkpoint_deferred_retire_;
  std::vector<std::unique_ptr<CheckpointKeyShard>> checkpoint_key_shards_;
  std::atomic<uint64_t> active_key_count_{0};
  size_t checkpoint_tid_limit_ = 1;
};

FACTORY_REGISTER(
    BaseKV, KVEngineComposite, KVEngineComposite, const BaseKVConfig&);
