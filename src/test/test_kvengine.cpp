// ======== 笛卡尔积参数化测试 ========

#include <tuple>
#include <cmath>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/lock.h"
#include "memory/shm_file.h"
#include "optimizer/optimizer.h"
#include "ps/base/parameters.h"

#include "storage/kv_engine/engine_composite.h"
#include "storage/kv_engine/engine_factory.h"
#include "storage/kv_engine/engine_selector.h"
#include "storage/kv_engine/load_db.h"
#include "storage/nvm/pet_kv/pet_hash.h"
#include "test_io_uring_helper.h"

namespace {

// Minimal engine that only implements the pure virtual API, so BatchPut
// exercises the BaseKV default fallback rather than an engine override.
class FallbackBatchPutKV : public BaseKV {
public:
  FallbackBatchPutKV() : BaseKV(BaseKVConfig{}) {}

  void Get(const uint64_t key, std::string& value, unsigned) override {
    auto it = store_.find(key);
    value   = it == store_.end() ? std::string() : it->second;
  }

  void
  Put(const uint64_t key, const std::string_view& value, unsigned) override {
    ++put_calls;
    store_[key] = std::string(value);
  }

  void BatchGet(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned) override {
    values->clear();
    values->resize(keys.Size());
  }

  int put_calls = 0;
  std::unordered_map<uint64_t, std::string> store_;
};

} // namespace

TEST(BaseKVDefaultBatchPutTest, FallsBackToPutForEveryKey) {
  FallbackBatchPutKV kv;
  std::vector<uint64_t> keys           = {1, 2, 3};
  std::vector<std::vector<float>> rows = {
      {1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}};
  std::vector<base::ConstArray<float>> slices;
  for (const auto& row : rows) {
    slices.emplace_back(row.data(), static_cast<int>(row.size()));
  }

  kv.BatchPut(base::ConstArray<uint64_t>(keys), &slices, 0);

  EXPECT_EQ(kv.put_calls, 3);
  ASSERT_EQ(kv.store_.size(), 3u);
  const std::string& stored = kv.store_.at(3);
  ASSERT_EQ(stored.size(), 2 * sizeof(float));
  const float* values = reinterpret_cast<const float*>(stored.data());
  EXPECT_FLOAT_EQ(values[0], 5.0f);
  EXPECT_FLOAT_EQ(values[1], 6.0f);
}

TEST(BaseKVDefaultBatchPutTest, EmptyBatchIsNoOp) {
  FallbackBatchPutKV kv;
  std::vector<uint64_t> keys;
  std::vector<base::ConstArray<float>> slices;

  kv.BatchPut(base::ConstArray<uint64_t>(keys), &slices, 0);

  EXPECT_EQ(kv.put_calls, 0);
  EXPECT_TRUE(kv.store_.empty());
}

TEST(BaseKVDefaultBatchPutTest, SizeMismatchThrows) {
  FallbackBatchPutKV kv;
  std::vector<uint64_t> keys           = {1, 2};
  std::vector<std::vector<float>> rows = {{1.0f}};
  std::vector<base::ConstArray<float>> slices;
  for (const auto& row : rows) {
    slices.emplace_back(row.data(), static_cast<int>(row.size()));
  }

  EXPECT_THROW(kv.BatchPut(base::ConstArray<uint64_t>(keys), &slices, 0),
               std::invalid_argument);
  EXPECT_THROW(kv.BatchPut(base::ConstArray<uint64_t>(keys), nullptr, 0),
               std::invalid_argument);

  EXPECT_EQ(kv.put_calls, 0);
  EXPECT_TRUE(kv.store_.empty());
}

namespace {

// Index that refuses one key, so the engine's batch rollback can be observed
// without relying on the CCEH depth limit.
class RollbackTestIndex : public Index {
public:
  RollbackTestIndex() : Index(BaseKVConfig{}) {}

  void Refuse(Key_t key) { refuse_key_ = key; }

  void Get(Key_t key, Value_t& pointer, unsigned) override {
    const auto it = entries_.find(key);
    pointer       = it == entries_.end() ? NONE : it->second;
  }

  Value_t Put(Key_t key, Value_t pointer, unsigned) override {
    if (key == refuse_key_) {
      throw std::runtime_error("index refused key");
    }
    const auto it     = entries_.find(key);
    const Value_t old = it == entries_.end() ? NONE : it->second;
    entries_[key]     = pointer;
    return old;
  }

  void BatchPut(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    for (int i = 0; i < keys.Size(); ++i) {
      Put(keys[i], pointers[i], tid);
    }
  }

  void BatchGet(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    for (int i = 0; i < keys.Size(); ++i) {
      Get(keys[i], pointers[i], tid);
    }
  }

  DeleteStatus Delete(Key_t& key, Value_t* old_value = nullptr) override {
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
      return DeleteStatus::kNotFound;
    }
    if (old_value != nullptr) {
      *old_value = it->second;
    }
    entries_.erase(it);
    return DeleteStatus::kDeleted;
  }

  double Utilization() override { return 0; }
  size_t Capacity() override { return 0; }

private:
  std::unordered_map<Key_t, Value_t> entries_;
  Key_t refuse_key_ = std::numeric_limits<Key_t>::max();
};

// Minimal value store that records allocations and frees, so the rollback test
// can tell a retired old handle from a leaked or wrongly retired new one.
class CountingValueStore : public ValueStore {
public:
  void FailAllocAt(size_t call) { fail_alloc_at_ = call; }

  void BlockAllocation() {
    std::lock_guard<std::mutex> lock(alloc_mu_);
    block_allocation_    = true;
    allocation_entered_  = false;
    allocation_released_ = false;
  }

  void WaitForAllocation() {
    std::unique_lock<std::mutex> lock(alloc_mu_);
    alloc_cv_.wait(lock, [this] { return allocation_entered_; });
  }

  void ReleaseAllocation() {
    std::lock_guard<std::mutex> lock(alloc_mu_);
    allocation_released_ = true;
    alloc_cv_.notify_all();
  }

  uint64_t Alloc(size_t size) override {
    ++alloc_calls_;
    if (fail_alloc_at_ != 0 && alloc_calls_ == fail_alloc_at_) {
      return kValueHandleNone;
    }
    if (block_allocation_) {
      std::unique_lock<std::mutex> lock(alloc_mu_);
      allocation_entered_ = true;
      alloc_cv_.notify_all();
      alloc_cv_.wait(lock, [this] { return allocation_released_; });
    }
    const uint64_t handle = next_handle_++;
    data_[handle]         = std::vector<char>(size, 0);
    return handle;
  }

  void Write(uint64_t handle, const void* data, size_t size) override {
    const auto it = data_.find(handle);
    if (it == data_.end()) {
      return;
    }
    const auto* bytes = static_cast<const char*>(data);
    it->second.assign(bytes, bytes + size);
  }

  uint64_t AllocAndWrite(const void* data, size_t size) override {
    const uint64_t handle = Alloc(size);
    if (handle == kValueHandleNone) {
      return handle;
    }
    Write(handle, data, size);
    allocated_.push_back(handle);
    return handle;
  }

  size_t Read(uint64_t handle, void* out_buf, size_t buf_size) override {
    const auto it = data_.find(handle);
    if (it == data_.end()) {
      return 0;
    }
    const size_t count = std::min(buf_size, it->second.size());
    std::memcpy(out_buf, it->second.data(), count);
    return count;
  }

  void Free(uint64_t handle) override {
    if (data_.erase(handle) != 0) {
      freed_.push_back(handle);
    }
  }

  size_t SlotCapacity(uint64_t handle) const override {
    const auto it = data_.find(handle);
    return it == data_.end() ? 0 : it->second.size();
  }

  const std::vector<uint64_t>& allocated() const { return allocated_; }
  const std::vector<uint64_t>& freed() const { return freed_; }

private:
  uint64_t next_handle_     = 1;
  size_t alloc_calls_       = 0;
  size_t fail_alloc_at_     = 0;
  bool block_allocation_    = false;
  bool allocation_entered_  = false;
  bool allocation_released_ = false;
  std::mutex alloc_mu_;
  std::condition_variable alloc_cv_;
  std::unordered_map<uint64_t, std::vector<char>> data_;
  std::vector<uint64_t> allocated_;
  std::vector<uint64_t> freed_;
};

class ScopedEnvFlag {
public:
  ScopedEnvFlag(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name_);
    if (old != nullptr) {
      old_value_ = old;
      had_value_ = true;
    }
    setenv(name_, value, 1);
  }

  ~ScopedEnvFlag() {
    if (had_value_) {
      setenv(name_, old_value_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }

  ScopedEnvFlag(const ScopedEnvFlag&)            = delete;
  ScopedEnvFlag& operator=(const ScopedEnvFlag&) = delete;

private:
  const char* name_;
  std::string old_value_;
  bool had_value_ = false;
};

std::vector<base::ConstArray<float>>
MakeRows(std::vector<std::vector<float>>& storage, float value) {
  for (auto& row : storage) {
    std::fill(row.begin(), row.end(), value);
  }
  std::vector<base::ConstArray<float>> rows;
  rows.reserve(storage.size());
  for (const auto& row : storage) {
    rows.emplace_back(row.data(), static_cast<int>(row.size()));
  }
  return rows;
}

} // namespace

TEST(KVEngineCompositeRollbackTest, TracksLandedInsertOnRefusedBatch) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto* index_ptr = index.get();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  index_ptr->Refuse(2);

  const std::vector<uint64_t> keys{1, 2};
  std::vector<std::vector<float>> storage(keys.size(), std::vector<float>(32));
  auto rows = MakeRows(storage, 0.5f);

  EXPECT_THROW(engine.BatchPut(base::ConstArray<uint64_t>(keys), &rows, 0),
               std::runtime_error);

  EXPECT_TRUE(engine.Exists(1, 0));
  EXPECT_FALSE(engine.Exists(2, 0));
  // Key 1 landed before key 2 was refused, so the checkpoint must see it.
  EXPECT_EQ(engine.CheckpointRecordCount(), 1u);
  ASSERT_EQ(store_ptr->allocated().size(), 2u);
  ASSERT_EQ(store_ptr->freed().size(), 1u);
  EXPECT_EQ(store_ptr->freed()[0], store_ptr->allocated()[1]);
}

TEST(KVEngineCompositeRollbackTest, RetiresOverwrittenHandleAndUnlandedSlot) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto* index_ptr = index.get();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  index_ptr->Refuse(2);

  const std::vector<uint64_t> initial_keys{1};
  std::vector<std::vector<float>> initial_storage(1, std::vector<float>(32));
  auto initial_rows = MakeRows(initial_storage, 1.0f);
  engine.BatchPut(base::ConstArray<uint64_t>(initial_keys), &initial_rows, 0);
  ASSERT_EQ(engine.CheckpointRecordCount(), 1u);
  ASSERT_EQ(store_ptr->allocated().size(), 1u);
  const uint64_t old_handle = store_ptr->allocated()[0];

  const std::vector<uint64_t> keys{1, 2};
  std::vector<std::vector<float>> storage(keys.size(), std::vector<float>(32));
  auto rows = MakeRows(storage, 2.0f);

  EXPECT_THROW(engine.BatchPut(base::ConstArray<uint64_t>(keys), &rows, 0),
               std::runtime_error);

  ASSERT_EQ(store_ptr->allocated().size(), 3u);
  const uint64_t new_handle = store_ptr->allocated()[1];
  const uint64_t refused    = store_ptr->allocated()[2];
  EXPECT_TRUE(engine.Exists(1, 0));
  EXPECT_FALSE(engine.Exists(2, 0));
  // The overwrite keeps its key tracked exactly once; the old value and the
  // slot that never reached the index are both released.
  EXPECT_EQ(engine.CheckpointRecordCount(), 1u);
  const auto& freed = store_ptr->freed();
  EXPECT_NE(std::find(freed.begin(), freed.end(), old_handle), freed.end());
  EXPECT_NE(std::find(freed.begin(), freed.end(), refused), freed.end());
  EXPECT_EQ(std::find(freed.begin(), freed.end(), new_handle), freed.end());
}

TEST(KVEngineCompositeRollbackTest,
     AsyncMissingInsertKeepsPublishedRowOnRefusedBatch) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto* index_ptr = index.get();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  index_ptr->Refuse(2);

  constexpr int64_t kDim = 32;
  const std::vector<uint64_t> keys{1, 2};
  std::vector<float> output(keys.size() * kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(keys),
      output.data(),
      static_cast<int64_t>(keys.size()),
      kDim,
      0));
  engine.DrainBackgroundWork();

  // Key 1 landed before key 2 was refused. Its published slot and checkpoint
  // tracking must survive, while only the unpublished slot is retired.
  EXPECT_TRUE(engine.Exists(1, 0));
  EXPECT_FALSE(engine.Exists(2, 0));
  EXPECT_EQ(engine.CheckpointRecordCount(), 1u);
  ASSERT_EQ(store_ptr->allocated().size(), 2u);
  ASSERT_EQ(store_ptr->freed().size(), 1u);
  EXPECT_EQ(store_ptr->freed()[0], store_ptr->allocated()[1]);
  std::string value;
  engine.Get(1, value, 0);
  ASSERT_EQ(value.size(), static_cast<size_t>(kDim) * sizeof(float));
  for (char byte : value) {
    EXPECT_EQ(byte, 0);
  }
}

TEST(KVEngineCompositeRollbackTest,
     AsyncMissingInsertRetiresHandlesWhenAllocationFails) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  store_ptr->FailAllocAt(2);

  constexpr int64_t kDim = 32;
  const std::vector<uint64_t> keys{1, 2};
  std::vector<float> output(keys.size() * kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(keys),
      output.data(),
      static_cast<int64_t>(keys.size()),
      kDim,
      0));
  engine.DrainBackgroundWork();

  EXPECT_FALSE(engine.Exists(1, 0));
  EXPECT_FALSE(engine.Exists(2, 0));
  EXPECT_EQ(engine.CheckpointRecordCount(), 0u);
  ASSERT_EQ(store_ptr->allocated().size(), 1u);
  ASSERT_EQ(store_ptr->freed().size(), 1u);
  EXPECT_EQ(store_ptr->freed()[0], store_ptr->allocated()[0]);
}

TEST(KVEngineCompositeRollbackTest,
     AsyncMissingInsertRejectsMismatchedTableValueSize) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  constexpr uint8_t kTag = 7;
  constexpr int64_t kDim = 8;
  engine.RegisterTableValueSize(kTag, 16);
  const uint64_t key = (static_cast<uint64_t>(kTag) << 56) | 1;

  std::vector<float> output(kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(&key, 1), output.data(), 1, kDim, 0));
  engine.DrainBackgroundWork();

  EXPECT_FALSE(engine.Exists(key, 0));
  EXPECT_TRUE(store_ptr->allocated().empty());
  EXPECT_EQ(engine.CheckpointRecordCount(), 0u);
}

TEST(KVEngineCompositeRollbackTest,
     AsyncMissingInsertPublishesRegisteredTableValue) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  constexpr uint8_t kTag = 7;
  constexpr int64_t kDim = 8;
  engine.RegisterTableValueSize(kTag, kDim * sizeof(float));
  const uint64_t key = (static_cast<uint64_t>(kTag) << 56) | 2;

  std::vector<float> output(kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(&key, 1), output.data(), 1, kDim, 0));
  engine.DrainBackgroundWork();

  EXPECT_TRUE(engine.Exists(key, 0));
  EXPECT_EQ(engine.CheckpointRecordCount(), 1u);
  ASSERT_EQ(store_ptr->allocated().size(), 1u);
  std::string value;
  engine.Get(key, value, 0);
  ASSERT_EQ(value.size(), static_cast<size_t>(kDim) * sizeof(float));
  for (char byte : value) {
    EXPECT_EQ(byte, 0);
  }
}

TEST(KVEngineCompositeRollbackTest, BatchDeleteDrainsQueuedMissInsert) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  store_ptr->BlockAllocation();

  constexpr int64_t kDim = 32;
  const uint64_t key     = 9001;
  std::vector<float> output(kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(&key, 1), output.data(), 1, kDim, 0));
  store_ptr->WaitForAllocation();

  std::atomic<bool> delete_finished{false};
  uint64_t deleted = 0;
  std::thread deleter([&] {
    deleted = engine.BatchDelete(base::ConstArray<uint64_t>(&key, 1), 0);
    delete_finished.store(true, std::memory_order_release);
  });
  EXPECT_FALSE(delete_finished.load(std::memory_order_acquire));
  store_ptr->ReleaseAllocation();
  deleter.join();

  EXPECT_EQ(deleted, 1u);
  EXPECT_FALSE(engine.Exists(key, 0));
  EXPECT_EQ(engine.CheckpointRecordCount(), 0u);
  EXPECT_EQ(store_ptr->freed().size(), 1u);
}

TEST(KVEngineCompositeRollbackTest,
     AsyncMissingInsertDisabledByPolicySkipsPreInsert) {
  auto index = std::make_unique<RollbackTestIndex>();
  auto store = std::make_unique<CountingValueStore>();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  engine.SetAsyncMissingInsertAllowed(false);

  constexpr int64_t kDim = 32;
  const uint64_t key     = 9101;
  std::vector<float> output(kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(&key, 1), output.data(), 1, kDim, 0));
  engine.DrainBackgroundWork();

  EXPECT_FALSE(engine.Exists(key, 0));
  EXPECT_EQ(engine.CheckpointRecordCount(), 0u);
}

TEST(KVEngineCompositeRollbackTest, ExistsDrainsQueuedMissInsert) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto store      = std::make_unique<CountingValueStore>();
  auto* store_ptr = store.get();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 128);
  ScopedEnvFlag async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");
  store_ptr->BlockAllocation();

  constexpr int64_t kDim = 32;
  const uint64_t key     = 9102;
  std::vector<float> output(kDim, -1.0f);
  ASSERT_TRUE(engine.BatchGetFlat(
      base::ConstArray<uint64_t>(&key, 1), output.data(), 1, kDim, 0));
  store_ptr->WaitForAllocation();

  std::atomic<bool> exists_result{false};
  std::atomic<bool> exists_done{false};
  std::thread reader([&] {
    exists_result.store(engine.Exists(key, 0), std::memory_order_release);
    exists_done.store(true, std::memory_order_release);
  });
  EXPECT_FALSE(exists_done.load(std::memory_order_acquire));
  store_ptr->ReleaseAllocation();
  reader.join();

  EXPECT_TRUE(exists_result.load(std::memory_order_acquire));
  EXPECT_EQ(engine.CheckpointRecordCount(), 1u);
}

TEST(KVEngineCompositeRollbackTest,
     AdamWFlatStagesInPlaceRowsOnPublishFailure) {
  auto index      = std::make_unique<RollbackTestIndex>();
  auto* index_ptr = index.get();
  auto store      = std::make_unique<CountingValueStore>();
  KVEngineComposite engine(
      std::move(index), std::move(store), 1, false, 65536, 16);

  constexpr int64_t kDim = 4;
  const uint64_t row_id  = 42;
  BaseKV::AdamWUpdateParams params;
  params.learning_rate     = 0.1f;
  params.beta1             = 0.9f;
  params.beta2             = 0.98f;
  params.epsilon           = 1e-8f;
  params.weight_decay      = 0.0f;
  params.correction1       = 10.0f;
  params.correction2       = 50.0f;
  params.parameter_tag     = 0;
  params.first_moment_tag  = 1;
  params.second_moment_tag = 2;

  const size_t row_bytes = static_cast<size_t>(kDim) * sizeof(float);
  engine.RegisterTableValueSize(params.parameter_tag, row_bytes);
  engine.RegisterTableValueSize(params.first_moment_tag, row_bytes);
  engine.RegisterTableValueSize(params.second_moment_tag, row_bytes);

  const uint64_t param_key = (uint64_t{0} << 56) | row_id;
  const uint64_t m1_key    = (uint64_t{1} << 56) | row_id;
  const uint64_t m2_key    = (uint64_t{2} << 56) | row_id;
  std::vector<float> init_param(kDim, 1.5f);
  engine.Put(param_key,
             std::string_view(reinterpret_cast<const char*>(init_param.data()),
                              init_param.size() * sizeof(float)),
             0);
  // Refuse the second moment key so publishing the missing rows fails.
  index_ptr->Refuse(m2_key);

  std::vector<float> grads(kDim, 2.0f);
  EXPECT_THROW(
      engine.ApplyAdamWUpdateFlat(
          base::ConstArray<uint64_t>(&row_id, 1),
          grads.data(),
          1,
          kDim,
          params,
          0),
      std::runtime_error);

  // The existing in-place param row must stay completely unmodified.
  std::string stored_param;
  engine.Get(param_key, stored_param, 0);
  ASSERT_EQ(stored_param.size(), init_param.size() * sizeof(float));
  const auto* floats = reinterpret_cast<const float*>(stored_param.data());
  for (int64_t col = 0; col < kDim; ++col) {
    EXPECT_FLOAT_EQ(floats[col], 1.5f);
  }
  EXPECT_FALSE(engine.Exists(m2_key, 0));
  (void)m1_key;
}

TEST(IndexCapabilityTest, DefaultUtilizationDoesNotAbort) {
  struct MinimalIndex : public Index {
    explicit MinimalIndex(const BaseKVConfig& cfg) : Index(cfg) {}
    void Get(Key_t, Value_t& p, unsigned) override { p = NONE; }
    Value_t Put(Key_t, Value_t, unsigned) override { return NONE; }
    void BatchPut(base::ConstArray<Key_t>, Value_t*, unsigned) override {}
    void BatchGet(base::ConstArray<Key_t>, Value_t*, unsigned) override {}
    DeleteStatus Delete(Key_t&, Value_t*) override {
      return DeleteStatus::kUnsupported;
    }
  };
  MinimalIndex idx(BaseKVConfig{});
  EXPECT_LT(idx.Utilization(), 0.0);
  EXPECT_EQ(idx.Capacity(), 0u);
}

TEST(IndexCapabilityTest, DramPetHashAndUnorderedMapReportUtilization) {
  BaseKVConfig cfg;
  cfg.json_config_["capacity"] = 64;
  DramPetHashIndex pet_idx(cfg);
  EXPECT_DOUBLE_EQ(pet_idx.Utilization(), 0.0);
  pet_idx.Put(1, 10, 0);
  EXPECT_GT(pet_idx.Utilization(), 0.0);

  DramUnorderedMapIndex map_idx(cfg);
  EXPECT_DOUBLE_EQ(map_idx.Utilization(), 0.0);
  map_idx.Put(1, 10, 0);
  EXPECT_GT(map_idx.Utilization(), 0.0);
  EXPECT_EQ(map_idx.Capacity(), 1u);
}

TEST(LoadDBHelperTest, RejectsValuesLargerThanTheStagingBuffer) {
  // Both PreLoadDB branches stage rows in a fixed 32KB buffer. The guard fires
  // before kv_ is touched, so a null backend is safe here.
  LoadDBHelper helper(nullptr, 0, 1, 16, 64 * 1024);
  EXPECT_DEATH(helper.PreLoadDB(false), "staging buffer is 32KB");
}

TEST(PetHashTest, ShardedSizeTracksConcurrentMutations) {
  using Hash                        = base::PetHash<uint64_t, uint64_t>;
  using PersistentHash              = base::PetHash<uint64_t, uint64_t, true>;
  constexpr uint64_t kCapacity      = 4096;
  constexpr uint64_t kThreadCount   = 4;
  constexpr uint64_t kKeysPerThread = 512;

  EXPECT_EQ(sizeof(PersistentHash), 64);

  const uint64_t memory_size = Hash::MemorySize(kCapacity);
  void* memory               = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity);

  std::vector<std::thread> threads;
  for (uint64_t thread_id = 0; thread_id < kThreadCount; ++thread_id) {
    threads.emplace_back([hash, thread_id] {
      for (uint64_t i = 0; i < kKeysPerThread; ++i) {
        const uint64_t key = thread_id * kKeysPerThread + i + 1;
        hash->Set(key, key);
      }
    });
  }
  for (auto& thread : threads)
    thread.join();
  EXPECT_EQ(hash->Size(), kThreadCount * kKeysPerThread);

  threads.clear();
  base::Barrier delete_barrier(kThreadCount);
  for (uint64_t thread_id = 0; thread_id < kThreadCount; ++thread_id) {
    threads.emplace_back([hash, thread_id, &delete_barrier] {
      for (uint64_t i = 0; i < kKeysPerThread; i += 2) {
        delete_barrier.Wait();
        hash->Delete(thread_id * kKeysPerThread + i + 1);
      }
    });
  }
  for (auto& thread : threads)
    thread.join();
  EXPECT_EQ(hash->Size(), kThreadCount * kKeysPerThread / 2);
  EXPECT_TRUE(hash->Valid(memory_size));

  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, ConcurrentDeletesOfSameKeyCountOnce) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 128;
  constexpr uint64_t kKeyCount = 64;
  constexpr int kThreadCount   = 4;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity);
  for (uint64_t key = 1; key <= kKeyCount; ++key)
    hash->Set(key, key);

  base::Barrier barrier(kThreadCount);
  std::atomic<int> removed{0};
  std::vector<std::thread> threads;
  for (int tid = 0; tid < kThreadCount; ++tid) {
    threads.emplace_back([&] {
      for (uint64_t key = 1; key <= kKeyCount; ++key) {
        barrier.Wait();
        if (hash->Delete(key))
          removed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& thread : threads)
    thread.join();
  // A racing Delete on an already removed key must report a miss: callers use
  // the return value to decide whether to retire the value handle.
  EXPECT_EQ(removed.load(), static_cast<int>(kKeyCount));
  EXPECT_EQ(hash->Size(), 0);
  EXPECT_TRUE(hash->Valid(memory_size));
  for (uint64_t key = 1; key <= kKeyCount; ++key) {
    EXPECT_FALSE(hash->Get(key).second);
    hash->Set(key, key);
  }
  EXPECT_EQ(hash->Size(), kKeyCount);
  EXPECT_TRUE(hash->Valid(memory_size));
  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, DeleteReportsWhetherKeyWasPresent) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 64;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity);
  hash->Set(7, 70);

  EXPECT_FALSE(hash->Delete(8));
  EXPECT_TRUE(hash->Delete(7));
  EXPECT_FALSE(hash->Delete(7));

  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, InsertCanExpireAndEvictWhileHoldingChunkLock) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 28;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity, true);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity, true);
  // Two chunks of 14 slots. Keys chosen below share home chunk 0 so the
  // first 14 fill it and the rest overflow into chunk 1.
  std::vector<uint64_t> keys;
  for (uint64_t key = 1; keys.size() < 26; ++key) {
    if (hash->HomeChunk(key).second == 0)
      keys.push_back(key);
  }
  for (uint64_t key : keys)
    hash->Set(key, key);
  uint64_t next_key = keys.back() + 1;
  while (hash->HomeChunk(next_key).second != 0)
    ++next_key;
  const uint64_t expired_key = keys.front();
  hash->Set(next_key, next_key, [&](const auto& key, const auto&, const bool&) {
    return key != expired_key;
  });
  EXPECT_FALSE(hash->Get(expired_key).second);
  EXPECT_TRUE(hash->Get(keys.back()).second);
  EXPECT_TRUE(hash->Get(next_key).second);
  EXPECT_EQ(hash->Size(), 26);
  EXPECT_TRUE(hash->Valid(memory_size));

  uint64_t victim    = 0;
  uint64_t force_key = next_key + 1;
  while (hash->HomeChunk(force_key).second != 0)
    ++force_key;
  hash->Set(
      force_key,
      force_key,
      [&](const auto& key, const auto&, const bool& force) {
        if (force)
          victim = key;
        return true;
      },
      true);
  EXPECT_NE(victim, 0);
  EXPECT_FALSE(hash->Get(victim).second);
  EXPECT_TRUE(hash->Get(force_key).second);
  EXPECT_EQ(hash->Size(), 26);
  EXPECT_TRUE(hash->Valid(memory_size));
  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, LayoutAlignmentAndCapacityContract) {
  using Hash           = base::PetHash<uint64_t, uint64_t>;
  using PersistentHash = base::PetHash<uint64_t, uint64_t, true>;
  using Chunk          = base::F14Chunk<uint64_t, uint64_t>;
  static_assert(
      alignof(base::EntryT<uint64_t, uint64_t>) >= 8, "entry alignment");
  static_assert(offsetof(Chunk, value_) == 64, "chunk value offset");
  static_assert(sizeof(Chunk) == 320, "chunk size");
  static_assert(sizeof(PersistentHash) == 64, "persistent header size");
  static_assert(
      std::is_same_v<decltype(std::declval<Hash&>().Capacity()), uint64_t>,
      "Capacity must preserve the 64-bit capacity");

  constexpr uint64_t kCapacity = 28;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity, true);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity, true);
  EXPECT_EQ(hash->Capacity(), kCapacity);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(hash->HomeChunk(1).first) % 64, 0u);
  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, OverflowCountersSaturateUnderConcurrency) {
  using Chunk = base::F14Chunk<uint64_t, uint64_t>;
  Chunk chunk;
  chunk.overflow_count_.store(0);
  constexpr int kThreads    = 8;
  constexpr int kIterations = 4096;
  std::atomic<int> increments{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < kIterations; ++i) {
        if (chunk.IncOverflow())
          increments.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& thread : threads)
    thread.join();
  EXPECT_EQ(chunk.OverflowCount(), 255u);
  EXPECT_EQ(increments.load(), 255);

  threads.clear();
  chunk.overflow_count_.store(64);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < kIterations; ++i)
        chunk.DecOverflow();
    });
  }
  for (auto& thread : threads)
    thread.join();
  EXPECT_EQ(chunk.OverflowCount(), 0u);
  chunk.overflow_count_.store(255);
  chunk.DecOverflow();
  EXPECT_EQ(chunk.OverflowCount(), 255u);
}

TEST(PetHashTest, HighOverflowChainKeepsEveryKeyVisible) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 1024;
  constexpr size_t kKeys       = 300;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity, true);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity, true);

  std::vector<uint64_t> keys;
  keys.reserve(kKeys);
  for (uint64_t key = 1; keys.size() < kKeys; ++key) {
    if (hash->HomeChunk(key).second == 0)
      keys.push_back(key);
  }
  for (uint64_t key : keys)
    hash->Set(key, key + 7);
  EXPECT_EQ(hash->Size(), kKeys);
  EXPECT_TRUE(hash->Valid(memory_size));
  for (uint64_t key : keys) {
    const auto [value, exists] = hash->Get(key);
    EXPECT_TRUE(exists) << "key " << key;
    EXPECT_EQ(value, key + 7);
  }
  for (size_t i = 0; i < keys.size(); i += 2)
    EXPECT_TRUE(hash->Delete(keys[i]));
  EXPECT_EQ(hash->Size(), kKeys / 2);
  for (size_t i = 0; i < keys.size(); ++i)
    EXPECT_EQ(hash->Get(keys[i]).second, (i % 2) == 1);
  EXPECT_TRUE(hash->Valid(memory_size));
  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, TagBitsSpreadAcrossHomeChunks) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 4096;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity);

  constexpr uint64_t kRowId = 0x0000123456789ABCULL;
  constexpr uint64_t kTags  = 78;
  std::unordered_map<uint64_t, size_t> home_counts;
  std::unordered_map<uint64_t, size_t> legacy_home_counts;
  const uint64_t chunk_num = hash->Capacity() / Hash::kChunkSize;
  for (uint64_t tag = 0; tag < kTags; ++tag) {
    const uint64_t key = (tag << 56) | kRowId;
    ++home_counts[hash->HomeChunk(key).second];
    const uint64_t legacy = key * 0xc6a4a7935bd1e995ULL;
    ++legacy_home_counts[legacy & (chunk_num - 1)];
  }
  EXPECT_EQ(legacy_home_counts.size(), 1u);
  EXPECT_GT(home_counts.size(), 32u);
  size_t max_home = 0;
  for (const auto& entry : home_counts)
    max_home = std::max(max_home, entry.second);
  EXPECT_LE(max_home, 8u);
  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, BatchSetPrefetchBoundsAndValues) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 128;
  const uint64_t memory_size   = Hash::MemorySize(kCapacity);
  void* memory                 = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity);

  std::vector<uint64_t> keys(24);
  std::vector<uint64_t> values(24);
  for (size_t i = 0; i < keys.size(); ++i) {
    keys[i]   = 1000 + i;
    values[i] = 5000 + i;
  }
  hash->BatchSet(base::ConstArray<uint64_t>(keys), values.data());
  for (size_t i = 0; i < keys.size(); ++i)
    EXPECT_EQ(hash->Get(keys[i]).first, values[i]);

  std::vector<uint64_t> new_keys(20);
  std::vector<uint64_t> new_values(20);
  for (size_t i = 0; i < new_keys.size(); ++i) {
    new_keys[i]   = 2000 + i;
    new_values[i] = 7000 + i;
  }
  hash->BatchSetNew(base::ConstArray<uint64_t>(new_keys), new_values.data());
  for (size_t i = 0; i < new_keys.size(); ++i)
    EXPECT_EQ(hash->Get(new_keys[i]).first, new_values[i]);
  EXPECT_TRUE(hash->Valid(memory_size));
  hash->~Hash();
  free(memory);
}

TEST(PetHashTest, BatchSetPreservesInsertAndOverwriteSemantics) {
  using Hash                   = base::PetHash<uint64_t, uint64_t>;
  constexpr uint64_t kCapacity = 128;

  const uint64_t memory_size = Hash::MemorySize(kCapacity);
  void* memory               = nullptr;
  ASSERT_EQ(posix_memalign(&memory, alignof(Hash), memory_size), 0);
  auto* hash = new (memory) Hash();
  hash->Initialize(kCapacity);

  std::vector<uint64_t> keys   = {1, 2, 3};
  std::vector<uint64_t> values = {10, 20, 30};
  std::vector<uint64_t> old_values(keys.size(), 99);
  hash->BatchSet(
      base::ConstArray<uint64_t>(keys), values.data(), old_values.data());
  EXPECT_EQ(old_values, std::vector<uint64_t>({0, 0, 0}));
  EXPECT_EQ(hash->Size(), 3);

  keys   = {2, 4, 1};
  values = {200, 40, 100};
  old_values.assign(keys.size(), 99);
  hash->BatchSet(
      base::ConstArray<uint64_t>(keys), values.data(), old_values.data());
  EXPECT_EQ(old_values, std::vector<uint64_t>({20, 0, 10}));
  EXPECT_EQ(hash->Size(), 4);

  const auto [value1, exists1] = hash->Get(1);
  const auto [value2, exists2] = hash->Get(2);
  const auto [value3, exists3] = hash->Get(3);
  const auto [value4, exists4] = hash->Get(4);
  EXPECT_TRUE(exists1);
  EXPECT_TRUE(exists2);
  EXPECT_TRUE(exists3);
  EXPECT_TRUE(exists4);
  EXPECT_EQ(value1, 100);
  EXPECT_EQ(value2, 200);
  EXPECT_EQ(value3, 30);
  EXPECT_EQ(value4, 40);
  EXPECT_TRUE(hash->Valid(memory_size));

  hash->~Hash();
  free(memory);
}

class KVEngineCartesianTest
    : public ::testing::TestWithParam<
          std::tuple<const char*, const char*, const char*>> {
public:
  static std::string Sanitize(std::string s) {
    for (char& c : s)
      if (!std::isalnum((unsigned char)c))
        c = '_';
    return s;
  }

  static bool IsHeavyTestName(const std::string& test_name) {
    static const std::vector<std::string> kHeavyPrefixes = {
        "RandomData",
        "PerformanceTest",
        "StressTest",
        "ConcurrentPutTest",
        "ConcurrentGetTest",
        "ConcurrentReadWriteTest",
        "ConcurrentBatchGetTest",
        "DataConsistencyTest"};
    for (const auto& prefix : kHeavyPrefixes) {
      if (test_name.rfind(prefix, 0) == 0) {
        return true;
      }
    }
    return false;
  }

  static bool IsSlabAllocatorForHeavyScenarios(const std::string& allocator) {
    return allocator == "PERSIST_LOOP_SLAB" ||
           allocator == "CONCURRENT_SLAB_MEMORY_POOL";
  }

  static bool RunAllEnabled() {
    const char* value = std::getenv("RUN_ALL");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }

  static bool ShouldRunHeavyScenario(const std::string& idx,
                                     const std::string& val,
                                     const std::string& allocator) {
    if (RunAllEnabled())
      return true;
    if (idx == "DRAM_EXTENDIBLE_HASH" && val == "DRAM_VALUE_STORE")
      return true;
    if (!IsSlabAllocatorForHeavyScenarios(allocator))
      return false;
    return idx == "DRAM_UNORDERED_MAP" || idx == "DRAM_PET_HASH";
  }

protected:
  // Sets an environment variable for the test body and restores the previous
  // value, so A/B switches never leak into sibling tests.
  class ScopedEnvVar {
  public:
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
      const char* old = std::getenv(name_);
      if (old != nullptr) {
        old_value_ = old;
        had_value_ = true;
      }
      setenv(name_, value, 1);
    }
    ~ScopedEnvVar() {
      if (had_value_) {
        setenv(name_, old_value_.c_str(), 1);
      } else {
        unsetenv(name_);
      }
    }
    ScopedEnvVar(const ScopedEnvVar&)            = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

  private:
    const char* name_;
    std::string old_value_;
    bool had_value_ = false;
  };

  std::string CreateFixedLengthValue(const std::string& base_value) {
    std::string value = base_value;
    value.resize(128);
    return value;
  }

  void SetUp() override {
    const char *idx_c, *val_c, *allocator_c;
    std::tie(idx_c, val_c, allocator_c) = GetParam();
    index_type_                         = idx_c;
    value_type_                         = val_c;
    allocator_type_                     = allocator_c;

    const auto* test_info =
        ::testing::UnitTest::GetInstance()->current_test_info();
    if (test_info != nullptr && IsHeavyTestName(test_info->name()) &&
        !ShouldRunHeavyScenario(index_type_, value_type_, allocator_type_)) {
      GTEST_SKIP() << "Skip heavy scenario for (" << index_type_ << ","
                   << value_type_ << "," << allocator_type_ << ")";
    }

    const std::string test_name =
        "test_kv_engine_cartesian_" + std::to_string(getpid()) + "_" +
        index_type_ + "_" + value_type_ + "_" + allocator_type_;
    dram_test_dir_ = "/dev/shm/" + test_name;
    ssd_test_dir_  = "/tmp/" + test_name;
    std::filesystem::create_directories(dram_test_dir_);
    std::filesystem::create_directories(ssd_test_dir_);

    base::PMMmapRegisterCenter::GetConfig().backend =
        base::PMMmapRegisterCenter::Backend::kAnonymousDram;
    base::PMMmapRegisterCenter::GetConfig().numa_id = 0;

    cfg_.num_threads_     = 8;
    const size_t capacity = 1000000;
    const int value_sz    = 128;

    if ((index_type_ == "SSD" || index_type_ == "SSD_EXTENDIBLE_HASH") &&
        value_type_ != "SSD_VALUE_STORE") {
      GTEST_SKIP() << "Skip invalid SSD index combo with " << value_type_;
    }

    if (NeedsIoUring(index_type_, value_type_)) {
      std::string reason;
      if (!test_utils::CanUseIoUring(&reason)) {
        GTEST_SKIP() << reason;
      }
    }

    cfg_.json_config_ = BuildConfig(capacity, value_sz);

    auto r       = base::ResolveEngine(cfg_);
    engine_name_ = r.engine;
    ASSERT_EQ(engine_name_, std::string("KVEngineComposite"))
        << "selector derived mismatch for (" << index_type_ << ","
        << value_type_ << "," << allocator_type_ << ")";

    try {
      kv_engine_.reset(base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          engine_name_, r.cfg));
    } catch (const std::exception& e) {
      if (RunAllEnabled()) {
        FAIL() << "Create engine failed for allocator=" << allocator_type_
               << " : " << e.what();
      } else {
        GTEST_SKIP() << "Create engine failed for allocator=" << allocator_type_
                     << " : " << e.what();
      }
    }
    if (!kv_engine_) {
      if (RunAllEnabled()) {
        FAIL() << "Engine '" << engine_name_ << "' or allocator '"
               << allocator_type_ << "' not registered/linked.";
      } else {
        GTEST_SKIP() << "Engine '" << engine_name_ << "' or allocator '"
                     << allocator_type_ << "' not registered/linked.";
      }
    }
  }

  void TearDown() override {
    kv_engine_.reset();
    std::filesystem::remove_all(dram_test_dir_);
    std::filesystem::remove_all(ssd_test_dir_);
  }

  class SimpleBarrier {
  public:
    explicit SimpleBarrier(int count) : count_(count), current_(0) {}

    void wait() {
      std::unique_lock<std::mutex> lock(mutex_);
      ++current_;
      if (current_ == count_) {
        condition_.notify_all();
      } else {
        condition_.wait(lock, [this] { return current_ == count_; });
      }
    }

  private:
    int count_;
    int current_;
    std::mutex mutex_;
    std::condition_variable condition_;
  };

  std::string dram_test_dir_;
  std::string ssd_test_dir_;
  BaseKVConfig cfg_;
  std::unique_ptr<BaseKV> kv_engine_;
  std::string index_type_, value_type_, allocator_type_, engine_name_;

private:
  static bool IsSsdIndex(const std::string& idx) {
    return idx == "SSD" || idx == "SSD_EXTENDIBLE_HASH";
  }

  static bool NeedsIoUring(const std::string& idx, const std::string& val) {
    return IsSsdIndex(idx) || val == "SSD_VALUE_STORE" ||
           val == "TIERED_VALUE_STORE";
  }

  json BuildConfig(size_t capacity, int value_sz) const {
    json j = {{"engine_type", "KVEngineComposite"},
              {"capacity", capacity},
              {"index", {{"type", index_type_}}},
              {"value",
               {{"type", value_type_}, {"default_value_size_hint", value_sz}}}};
    if (value_type_ == "DRAM_VALUE_STORE") {
      j["value"]["path"]           = dram_test_dir_ + "/value";
      j["value"]["dram_allocator"] = {
          {"type", allocator_type_},
          {"capacity_bytes", capacity * static_cast<size_t>(value_sz)}};
    } else if (value_type_ == "SSD_VALUE_STORE") {
      j["value"]["ssd_allocator"] = {
          {"type", "SSD_BUDDY"},
          {"capacity_bytes", capacity * static_cast<size_t>(value_sz)},
          {"min_block_size", 128},
          {"max_block_size", 65536},
          {"io",
           {{"type", "IOURING"},
            {"queue_depth", 512},
            {"base_offset_bytes", 4096}}}};
      j["value"]["path"] = ssd_test_dir_ + "/value_pages.db";
    } else if (value_type_ == "TIERED_VALUE_STORE") {
      j["value"]["dram_allocator"] = {
          {"type", allocator_type_},
          {"capacity_bytes", capacity * static_cast<size_t>(value_sz) / 2},
          {"path", dram_test_dir_ + "/dram"}};
      j["value"]["ssd_allocator"] = {
          {"type", "SSD_BUDDY"},
          {"capacity_bytes", capacity * static_cast<size_t>(value_sz)},
          {"min_block_size", 128},
          {"max_block_size", 65536},
          {"path", ssd_test_dir_ + "/tiered_value_pages.db"},
          {"io",
           {{"type", "IOURING"},
            {"queue_depth", 512},
            {"base_offset_bytes", 4096}}}};
      j["value"]["tiering"] = {{"cache_policy", "LRU"}};
    }
    return j;
  }
};

TEST_P(KVEngineCartesianTest, BasicPutAndGet) {
  uint64_t key      = 123;
  std::string value = CreateFixedLengthValue("test_value_123");
  std::string retrieved_value;

  kv_engine_->Put(key, value, 0);

  kv_engine_->Get(key, retrieved_value, 0);

  EXPECT_EQ(retrieved_value, value);
}

TEST_P(KVEngineCartesianTest, GetNonExistentKey) {
  uint64_t key = 999;
  std::string retrieved_value;

  kv_engine_->Get(key, retrieved_value, 0);

  EXPECT_TRUE(retrieved_value.empty());
}

TEST_P(KVEngineCartesianTest, KeyOverwrite) {
  uint64_t key       = 100;
  std::string value1 = CreateFixedLengthValue("initial_value");
  std::string value2 = CreateFixedLengthValue("updated_value");
  std::string retrieved_value;

  kv_engine_->Put(key, value1, 0);
  kv_engine_->Get(key, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, value1);

  kv_engine_->Put(key, value2, 0);
  kv_engine_->Get(key, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, value2);
}

TEST_P(KVEngineCartesianTest, MultiplePutAndGet) {
  const int num_pairs = 50;
  std::vector<std::pair<uint64_t, std::string>> test_data;

  for (int i = 0; i < num_pairs; i++) {
    test_data.emplace_back(
        i, CreateFixedLengthValue("value_" + std::to_string(i)));
  }

  for (const auto& pair : test_data) {
    kv_engine_->Put(pair.first, pair.second, 0);
  }

  for (const auto& pair : test_data) {
    std::string retrieved_value;
    kv_engine_->Get(pair.first, retrieved_value, 0);
    EXPECT_EQ(retrieved_value, pair.second) << "Failed for key " << pair.first;
  }
}
TEST_P(KVEngineCartesianTest, BatchPutDuplicateKeysKeepLastValue) {
  constexpr uint64_t kKey              = 4242;
  const std::vector<uint64_t> keys     = {kKey, kKey};
  std::vector<std::vector<float>> rows = {
      std::vector<float>(32, 1.0f), std::vector<float>(32, 2.0f)};
  std::vector<base::ConstArray<float>> slices;
  for (const auto& row : rows) {
    slices.emplace_back(row.data(), static_cast<int>(row.size()));
  }

  kv_engine_->BatchPut(base::ConstArray<uint64_t>(keys), &slices, 0);

  std::string stored;
  kv_engine_->Get(kKey, stored, 0);
  ASSERT_EQ(stored.size(), 32 * sizeof(float));
  const float* value = reinterpret_cast<const float*>(stored.data());
  for (int i = 0; i < 32; ++i) {
    EXPECT_FLOAT_EQ(value[i], 2.0f) << "column " << i;
  }
}

TEST_P(KVEngineCartesianTest, BatchGet) {
  const int num_keys = 1000;
  std::vector<uint64_t> keys;
  std::vector<std::string> expected_values;

  for (int i = 0; i < num_keys; i++) {
    keys.push_back(i);
    expected_values.push_back(
        CreateFixedLengthValue("batch_value_" + std::to_string(i)));
    kv_engine_->Put(i, expected_values[i], 0);
  }

  base::ConstArray<uint64_t> keys_array(keys.data(), keys.size());

  std::vector<base::ConstArray<float>> batch_values;
  kv_engine_->BatchGet(keys_array, &batch_values, 0);

  EXPECT_EQ(batch_values.size(), num_keys);

  for (int i = 0; i < num_keys; i++) {
    if (batch_values[i].Size() > 0) {
      std::string retrieved_value((char*)batch_values[i].Data(),
                                  batch_values[i].Size() * sizeof(float));
      size_t null_pos = retrieved_value.find('\0');
      if (null_pos != std::string::npos) {
        retrieved_value = retrieved_value.substr(0, null_pos);
      }

      std::string expected_original = "batch_value_" + std::to_string(i);
      EXPECT_EQ(retrieved_value, expected_original) << "Failed for key " << i;
    }
  }
}

TEST_P(KVEngineCartesianTest, BatchGetNonExistentKeys) {
  std::vector<uint64_t> keys = {999, 1000, 1001};
  base::ConstArray<uint64_t> keys_array(keys.data(), keys.size());

  std::vector<base::ConstArray<float>> batch_values;
  kv_engine_->BatchGet(keys_array, &batch_values, 0);

  EXPECT_EQ(batch_values.size(), 3);
  for (const auto& value : batch_values) {
    EXPECT_EQ(value.Size(), 0);
  }
}

TEST_P(KVEngineCartesianTest, BatchGetMixedKeys) {
  kv_engine_->Put(1, CreateFixedLengthValue("value_1"), 0);
  kv_engine_->Put(3, CreateFixedLengthValue("value_3"), 0);
  kv_engine_->Put(5, CreateFixedLengthValue("value_5"), 0);

  std::vector<uint64_t> keys = {1, 2, 3, 4, 5, 6};
  base::ConstArray<uint64_t> keys_array(keys.data(), keys.size());

  std::vector<base::ConstArray<float>> batch_values;
  kv_engine_->BatchGet(keys_array, &batch_values, 0);

  EXPECT_EQ(batch_values.size(), 6);

  EXPECT_GT(batch_values[0].Size(), 0); // key 1 exists
  EXPECT_EQ(batch_values[1].Size(), 0); // key 2 doesn't exist
  EXPECT_GT(batch_values[2].Size(), 0); // key 3 exists
  EXPECT_EQ(batch_values[3].Size(), 0); // key 4 doesn't exist
  EXPECT_GT(batch_values[4].Size(), 0); // key 5 exists
  EXPECT_EQ(batch_values[5].Size(), 0); // key 6 doesn't exist
}

TEST_P(KVEngineCartesianTest, BatchGetFlatCopiesRowsAndZerosMissing) {
  const std::vector<uint64_t> put_keys       = {11, 13};
  std::vector<std::vector<float>> put_values = {
      {1.0f, 2.0f, 3.0f, 4.0f}, {10.0f, 20.0f, 30.0f, 40.0f}};
  std::vector<base::ConstArray<float>> put_slices;
  put_slices.reserve(put_values.size());
  for (const auto& row : put_values) {
    put_slices.emplace_back(row.data(), static_cast<int>(row.size()));
  }
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(put_keys.data(), put_keys.size()),
      &put_slices,
      0);

  const std::vector<uint64_t> get_keys = {11, 12, 13};
  std::vector<float> out(get_keys.size() * 4, -1.0f);
  BaseKV::BatchGetFlatStats stats;
  ASSERT_TRUE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(get_keys.data(), get_keys.size()),
      out.data(),
      static_cast<int64_t>(get_keys.size()),
      4,
      0,
      &stats));

  EXPECT_FLOAT_EQ(out[0], 1.0f);
  EXPECT_FLOAT_EQ(out[1], 2.0f);
  EXPECT_FLOAT_EQ(out[2], 3.0f);
  EXPECT_FLOAT_EQ(out[3], 4.0f);
  EXPECT_FLOAT_EQ(out[4], 0.0f);
  EXPECT_FLOAT_EQ(out[5], 0.0f);
  EXPECT_FLOAT_EQ(out[6], 0.0f);
  EXPECT_FLOAT_EQ(out[7], 0.0f);
  EXPECT_FLOAT_EQ(out[8], 10.0f);
  EXPECT_FLOAT_EQ(out[9], 20.0f);
  EXPECT_FLOAT_EQ(out[10], 30.0f);
  EXPECT_FLOAT_EQ(out[11], 40.0f);
  EXPECT_EQ(stats.missing_rows, 1);
}

TEST_P(KVEngineCartesianTest, AsyncMissingInsertPublishesZeroRowsBeforeUpdate) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Async missing-row insert requires DRAM_VALUE_STORE";
  }
  ScopedEnvVar async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");

  constexpr int64_t kDim     = 8;
  const uint64_t missing_key = 5001;
  const uint64_t barrier_key = 5002;
  std::vector<float> seed(kDim, 5.0f);
  std::vector<base::ConstArray<float>> seed_slices = {
      base::ConstArray<float>(seed.data(), static_cast<int>(seed.size()))};
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(&barrier_key, 1), &seed_slices, 0);

  std::vector<float> out(kDim, -1.0f);
  BaseKV::BatchGetFlatStats stats;
  ASSERT_TRUE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(&missing_key, 1),
      out.data(),
      1,
      kDim,
      0,
      &stats));
  EXPECT_EQ(stats.missing_rows, 1u);
  for (float value : out) {
    EXPECT_FLOAT_EQ(value, 0.0f);
  }

  // Any flat update is the publish barrier for the queued pre-insert.
  std::vector<float> grads(kDim, 0.0f);
  ASSERT_TRUE(kv_engine_->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(&barrier_key, 1),
      grads.data(),
      1,
      kDim,
      0.1f,
      0,
      0));

  std::string value;
  kv_engine_->Get(missing_key, value, 0);
  ASSERT_EQ(value.size(), static_cast<size_t>(kDim) * sizeof(float));
  const auto* floats = reinterpret_cast<const float*>(value.data());
  for (int64_t col = 0; col < kDim; ++col) {
    EXPECT_FLOAT_EQ(floats[col], 0.0f);
  }
}

TEST_P(KVEngineCartesianTest, AsyncMissingInsertKeepsConcurrentPutValue) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Async missing-row insert requires DRAM_VALUE_STORE";
  }
  ScopedEnvVar async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");

  constexpr int64_t kDim     = 8;
  const uint64_t missing_key = 5101;
  const uint64_t barrier_key = 5102;
  std::vector<float> seed(kDim, 1.0f);
  std::vector<base::ConstArray<float>> seed_slices = {
      base::ConstArray<float>(seed.data(), static_cast<int>(seed.size()))};
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(&barrier_key, 1), &seed_slices, 0);

  std::vector<float> out(kDim, -1.0f);
  ASSERT_TRUE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(&missing_key, 1), out.data(), 1, kDim, 0));

  // A real value lands before the worker publishes its zero row. The publish
  // path re-checks the index, so whichever order wins keeps this value.
  std::vector<float> put_row(kDim, 3.0f);
  std::vector<base::ConstArray<float>> put_slices = {base::ConstArray<float>(
      put_row.data(), static_cast<int>(put_row.size()))};
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(&missing_key, 1), &put_slices, 0);

  std::vector<float> grads(kDim, 0.0f);
  ASSERT_TRUE(kv_engine_->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(&barrier_key, 1),
      grads.data(),
      1,
      kDim,
      0.1f,
      0,
      0));

  std::string value;
  kv_engine_->Get(missing_key, value, 0);
  ASSERT_EQ(value.size(), static_cast<size_t>(kDim) * sizeof(float));
  const auto* floats = reinterpret_cast<const float*>(value.data());
  for (int64_t col = 0; col < kDim; ++col) {
    EXPECT_FLOAT_EQ(floats[col], 3.0f);
  }
}

TEST_P(KVEngineCartesianTest, AsyncMissingInsertDisabledLeavesRowsMissing) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Async missing-row insert requires DRAM_VALUE_STORE";
  }
  ScopedEnvVar async_flag("RECSTORE_ASYNC_MISSING_INSERT", "0");

  constexpr int64_t kDim     = 8;
  const uint64_t missing_key = 5201;
  const uint64_t barrier_key = 5202;
  std::vector<float> seed(kDim, 2.0f);
  std::vector<base::ConstArray<float>> seed_slices = {
      base::ConstArray<float>(seed.data(), static_cast<int>(seed.size()))};
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(&barrier_key, 1), &seed_slices, 0);

  std::vector<float> out(kDim, -1.0f);
  ASSERT_TRUE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(&missing_key, 1), out.data(), 1, kDim, 0));

  std::vector<float> grads(kDim, 0.0f);
  ASSERT_TRUE(kv_engine_->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(&barrier_key, 1),
      grads.data(),
      1,
      kDim,
      0.1f,
      0,
      0));

  std::string value;
  kv_engine_->Get(missing_key, value, 0);
  EXPECT_TRUE(value.empty());
}

TEST_P(KVEngineCartesianTest, AsyncMissingInsertJoinsWorkerOnDestruction) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Async missing-row insert requires DRAM_VALUE_STORE";
  }
  ScopedEnvVar async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");

  constexpr int64_t kDim = 8;
  std::vector<uint64_t> keys(64);
  for (size_t i = 0; i < keys.size(); ++i) {
    keys[i] = 5300 + i;
  }
  std::vector<float> out(keys.size() * kDim, -1.0f);
  BaseKV::BatchGetFlatStats stats;
  ASSERT_TRUE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(keys.data(), keys.size()),
      out.data(),
      static_cast<int64_t>(keys.size()),
      kDim,
      0,
      &stats));
  EXPECT_EQ(stats.missing_rows, keys.size());
  // Destroying the engine while a job is queued or in flight must join the
  // worker without hanging or throwing.
  kv_engine_.reset();
}

TEST_P(KVEngineCartesianTest, BatchGetFlatRejectsMismatchedDim) {
  const std::vector<uint64_t> keys            = {21};
  std::vector<float> row                      = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<base::ConstArray<float>> slices = {
      base::ConstArray<float>(row.data(), static_cast<int>(row.size()))};
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), &slices, 0);

  std::vector<float> out(3, -1.0f);
  EXPECT_FALSE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(keys.data(), keys.size()),
      out.data(),
      1,
      3,
      0));
}

TEST(KVEngineFlatReadTest, DramRowsSupportNonPowerOfTwoByteWidths) {
  constexpr int64_t kDim = 15;
  const std::string value_path =
      "/dev/shm/test_kv_engine_flat_non_power_" + std::to_string(getpid());
  std::filesystem::create_directories(value_path);

  base::PMMmapRegisterCenter::GetConfig().backend =
      base::PMMmapRegisterCenter::Backend::kAnonymousDram;
  BaseKVConfig config;
  config.num_threads_ = 1;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 128},
      {"index", {{"type", "DRAM_PET_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path},
        {"default_value_size_hint", kDim * sizeof(float)},
        {"dram_allocator",
         {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
          {"capacity_bytes", 64ULL << 20}}}}}};
  auto resolved = base::ResolveEngine(config);
  std::unique_ptr<BaseKV> engine(
      base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          resolved.engine, resolved.cfg));
  ASSERT_NE(engine, nullptr);

  const std::vector<uint64_t> put_keys = {101, 202};
  std::vector<float> first(kDim);
  std::vector<float> second(kDim);
  for (int64_t column = 0; column < kDim; ++column) {
    first[static_cast<size_t>(column)]  = static_cast<float>(column + 1);
    second[static_cast<size_t>(column)] = static_cast<float>(100 + column);
  }
  std::vector<base::ConstArray<float>> rows = {
      base::ConstArray<float>(first.data(), static_cast<int>(first.size())),
      base::ConstArray<float>(second.data(), static_cast<int>(second.size()))};
  engine->BatchPut(base::ConstArray<uint64_t>(put_keys), &rows, 0);

  const std::vector<uint64_t> get_keys = {202, 303, 101};
  std::vector<float> output(get_keys.size() * kDim, -1.0F);
  BaseKV::BatchGetFlatStats stats;
  ASSERT_TRUE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(get_keys),
      output.data(),
      get_keys.size(),
      kDim,
      0,
      &stats));
  EXPECT_EQ(stats.missing_rows, 1);
  EXPECT_EQ(std::vector<float>(output.begin(), output.begin() + kDim), second);
  EXPECT_EQ(
      std::vector<float>(output.begin() + kDim, output.begin() + 2 * kDim),
      std::vector<float>(kDim, 0.0F));
  EXPECT_EQ(std::vector<float>(output.begin() + 2 * kDim, output.end()), first);

  engine.reset();
  std::filesystem::remove_all(value_path);
}

TEST(KVEngineFlatReadTest, DramRowsSupportDirectFixedSlices) {
  constexpr int64_t kDim            = 16;
  constexpr int64_t kMetadataFloats = sizeof(int64_t) / sizeof(float);
  constexpr int64_t kStoredDim      = kMetadataFloats + kDim;
  const std::string value_path =
      "/dev/shm/test_kv_engine_flat_slice_" + std::to_string(getpid());
  std::filesystem::create_directories(value_path);

  base::PMMmapRegisterCenter::GetConfig().backend =
      base::PMMmapRegisterCenter::Backend::kAnonymousDram;
  BaseKVConfig config;
  config.num_threads_ = 1;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 128},
      {"index", {{"type", "DRAM_PET_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path},
        {"default_value_size_hint", kStoredDim * sizeof(float)},
        {"dram_allocator",
         {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
          {"capacity_bytes", 64ULL << 20}}}}}};
  auto resolved = base::ResolveEngine(config);
  std::unique_ptr<BaseKV> engine(
      base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          resolved.engine, resolved.cfg));
  ASSERT_NE(engine, nullptr);

  const std::vector<uint64_t> put_keys = {101, 202};
  std::vector<float> first(kStoredDim);
  std::vector<float> second(kStoredDim);
  const int64_t first_index  = 17;
  const int64_t second_index = 29;
  std::memcpy(first.data(), &first_index, sizeof(first_index));
  std::memcpy(second.data(), &second_index, sizeof(second_index));
  for (int64_t column = 0; column < kDim; ++column) {
    first[static_cast<size_t>(kMetadataFloats + column)] =
        static_cast<float>(column + 1);
    second[static_cast<size_t>(kMetadataFloats + column)] =
        static_cast<float>(100 + column);
  }
  std::vector<base::ConstArray<float>> rows = {
      base::ConstArray<float>(first.data(), static_cast<int>(first.size())),
      base::ConstArray<float>(second.data(), static_cast<int>(second.size()))};
  engine->BatchPut(base::ConstArray<uint64_t>(put_keys), &rows, 0);

  const std::vector<uint64_t> get_keys = {202, 303, 101};
  std::vector<float> output(get_keys.size() * kDim, -1.0F);
  BaseKV::BatchGetFlatStats stats;
  ASSERT_TRUE(engine->BatchGetFlatRange(
      base::ConstArray<uint64_t>(get_keys),
      output.data(),
      get_keys.size(),
      kStoredDim,
      kMetadataFloats,
      kDim,
      0,
      &stats));
  EXPECT_EQ(stats.missing_rows, 1);
  EXPECT_EQ(std::vector<float>(output.begin(), output.begin() + kDim),
            std::vector<float>(second.begin() + kMetadataFloats, second.end()));
  EXPECT_EQ(
      std::vector<float>(output.begin() + kDim, output.begin() + 2 * kDim),
      std::vector<float>(kDim, 0.0F));
  EXPECT_EQ(std::vector<float>(output.begin() + 2 * kDim, output.end()),
            std::vector<float>(first.begin() + kMetadataFloats, first.end()));
  EXPECT_FALSE(engine->BatchGetFlatRange(
      base::ConstArray<uint64_t>(get_keys),
      output.data(),
      get_keys.size(),
      kStoredDim,
      kStoredDim,
      kDim,
      0));

  engine.reset();
  std::filesystem::remove_all(value_path);
}

TEST_P(KVEngineCartesianTest, ApplySgdUpdateFlatUpdatesAndInitializesRows) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Direct flat SGD update requires DRAM_VALUE_STORE";
  }

  constexpr int64_t kDim     = 32;
  std::vector<uint64_t> keys = {101, 202};
  std::vector<float> initial(kDim, 1.0f);
  kv_engine_->Put(
      keys[0],
      std::string_view(reinterpret_cast<const char*>(initial.data()),
                       initial.size() * sizeof(float)),
      0);

  std::vector<float> grads(keys.size() * kDim, 2.0f);
  BaseKV::UpdateFlatStats stats;
  ASSERT_TRUE(kv_engine_->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(keys),
      grads.data(),
      keys.size(),
      kDim,
      0.1f,
      0,
      0,
      &stats));
  EXPECT_EQ(stats.missing_rows, 1u);
  EXPECT_GE(stats.batch_get_ns, stats.index_lookup_ns);

  for (size_t row = 0; row < keys.size(); ++row) {
    std::string value;
    kv_engine_->Get(keys[row], value, 0);
    ASSERT_EQ(value.size(), initial.size() * sizeof(float));
    const auto* floats   = reinterpret_cast<const float*>(value.data());
    const float expected = row == 0 ? 0.8f : -0.2f;
    for (int64_t col = 0; col < kDim; ++col) {
      EXPECT_FLOAT_EQ(floats[col], expected);
    }
  }
}

TEST_P(KVEngineCartesianTest,
       ApplySgdUpdateFlatAccumulatesRepeatedMissingKeys) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Direct flat SGD update requires DRAM_VALUE_STORE";
  }

  constexpr int64_t kDim     = 32;
  const uint64_t missing_key = 303;
  // One unseen key twice in one batch: both gradients must land on the row
  // created by the first occurrence, in input order.
  const std::vector<uint64_t> keys = {missing_key, missing_key};
  std::vector<float> grads(2 * kDim, 0.0f);
  for (int64_t col = 0; col < kDim; ++col) {
    grads[col]        = 10.0f;
    grads[kDim + col] = 4.0f;
  }
  ASSERT_TRUE(kv_engine_->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(keys),
      grads.data(),
      keys.size(),
      kDim,
      0.5f,
      0,
      0));

  std::string value;
  kv_engine_->Get(missing_key, value, 0);
  ASSERT_EQ(value.size(), sizeof(float) * kDim);
  const auto* floats = reinterpret_cast<const float*>(value.data());
  for (int64_t col = 0; col < kDim; ++col) {
    EXPECT_FLOAT_EQ(floats[col], -7.0f);
  }
}

TEST_P(KVEngineCartesianTest,
       ApplySgdUpdateFlatConcurrentMissesPublishOneEntry) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Direct flat SGD update requires DRAM_VALUE_STORE";
  }

  constexpr int64_t kDim = 32;
  constexpr int kThreads = 8;
  constexpr int kRounds  = 20;
  constexpr float kLr    = 0.01f;
  constexpr float kGrad  = 1.0f;
  std::vector<uint64_t> keys;
  for (uint64_t i = 0; i < 32; ++i) {
    keys.push_back(9000 + i);
  }
  std::vector<float> grads(keys.size() * kDim, kGrad);
  std::atomic<int> failures{0};

  // All writers start from an empty index and race to publish the same rows.
  // Two publishers would create a second index entry, leak a value row, and
  // drop one batch of gradients.
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&]() {
      for (int round = 0; round < kRounds; ++round) {
        if (!kv_engine_->ApplySgdUpdateFlat(
                base::ConstArray<uint64_t>(keys),
                grads.data(),
                static_cast<int64_t>(keys.size()),
                kDim,
                kLr,
                0,
                0)) {
          ++failures;
          return;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  ASSERT_EQ(failures.load(), 0);

  const float expected = -kLr * kGrad * static_cast<float>(kThreads * kRounds);
  for (uint64_t key : keys) {
    std::string value;
    kv_engine_->Get(key, value, 0);
    ASSERT_EQ(value.size(), sizeof(float) * kDim) << "key " << key;
    const auto* floats = reinterpret_cast<const float*>(value.data());
    for (int64_t col = 0; col < kDim; ++col) {
      EXPECT_NEAR(floats[col], expected, 1e-4f) << "key " << key;
    }
  }

  // clear() removes one entry per tracked key. A duplicated entry would
  // survive and keep reporting the key as present.
  kv_engine_->clear();
  for (uint64_t key : keys) {
    EXPECT_FALSE(kv_engine_->Exists(key, 0)) << "key " << key;
  }
}

TEST_P(KVEngineCartesianTest, IndexedBulkLoadSerializesWithMissInsert) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Direct flat SGD update requires DRAM_VALUE_STORE";
  }

  // Indexed bulk load writes an 8-byte row index followed by the embedding, so
  // 30 floats fill the configured 128-byte row exactly.
  constexpr int64_t kDim = 30;
  constexpr int kKeys    = 16;
  constexpr int kRounds  = 50;
  constexpr float kLr    = 0.01f;
  std::vector<uint64_t> all_keys;
  all_keys.reserve(static_cast<size_t>(kKeys * kRounds));
  std::atomic<int> failures{0};

  for (int round = 0; round < kRounds; ++round) {
    std::vector<uint64_t> keys(static_cast<size_t>(kKeys));
    for (int i = 0; i < kKeys; ++i) {
      keys[static_cast<size_t>(i)] =
          20000 + static_cast<uint64_t>(round * kKeys + i);
    }
    all_keys.insert(all_keys.end(), keys.begin(), keys.end());

    constexpr size_t row_bytes = sizeof(int64_t) + kDim * sizeof(float);
    std::vector<float> rows(kKeys * row_bytes / sizeof(float), 3.0f);
    for (int64_t i = 0; i < kKeys; ++i) {
      std::memcpy(rows.data() + i * (row_bytes / sizeof(float)), &i, sizeof(i));
    }
    std::vector<float> grads(static_cast<size_t>(kKeys * kDim), 1.0f);
    std::atomic<bool> start{false};

    // The SGD path checks for a missing key and then publishes it. If the bulk
    // load lands the same key in that window, the known-absent insert would
    // claim a second index entry; both writers must take the engine write lock.
    std::thread bulk([&]() {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (!kv_engine_->BulkLoadFixedRows(
              base::ConstArray<uint64_t>(keys),
              rows.data(),
              row_bytes,
              kKeys,
              0)) {
        ++failures;
      }
    });
    std::thread sgd([&]() {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (!kv_engine_->ApplySgdUpdateFlat(
              base::ConstArray<uint64_t>(keys),
              grads.data(),
              kKeys,
              kDim,
              kLr,
              0,
              0)) {
        ++failures;
      }
    });
    start.store(true, std::memory_order_release);
    bulk.join();
    sgd.join();
    ASSERT_EQ(failures.load(), 0) << "round " << round;
  }

  for (uint64_t key : all_keys) {
    EXPECT_TRUE(kv_engine_->Exists(key, 0)) << "key " << key;
  }
  // A duplicated index entry would survive clear() and keep the key present.
  kv_engine_->clear();
  for (uint64_t key : all_keys) {
    EXPECT_FALSE(kv_engine_->Exists(key, 0)) << "key " << key;
  }
}

TEST_P(KVEngineCartesianTest, ApplySgdUpdateFlatRangeDrainsQueuedMissInsert) {
  if (value_type_ != "DRAM_VALUE_STORE") {
    GTEST_SKIP() << "Async missing-row insert requires DRAM_VALUE_STORE";
  }
  ScopedEnvVar async_flag("RECSTORE_ASYNC_MISSING_INSERT", "1");

  constexpr int64_t kDim     = 32;
  const uint64_t missing_key = 5201;
  base::ConstArray<uint64_t> keys(&missing_key, 1);

  // The read miss queues an async zero-row publication for this key.
  std::vector<float> out(kDim, -1.0f);
  ASSERT_TRUE(kv_engine_->BatchGetFlat(keys, out.data(), 1, kDim, 0));

  // The range update rejects rows that are still missing, so it must drain
  // the queued publication instead of racing it.
  std::vector<float> grads(kDim, 2.0f);
  ASSERT_TRUE(kv_engine_->ApplySgdUpdateFlatRange(
      keys, grads.data(), 1, kDim, 0, kDim, 0.5f, 0));

  std::string value;
  kv_engine_->Get(missing_key, value, 0);
  ASSERT_EQ(value.size(), static_cast<size_t>(kDim) * sizeof(float));
  const auto* floats = reinterpret_cast<const float*>(value.data());
  for (int64_t col = 0; col < kDim; ++col) {
    EXPECT_FLOAT_EQ(floats[col], -1.0f);
  }
}

TEST_P(KVEngineCartesianTest, BatchPutMixedOverwriteAndRealloc) {
  const std::vector<uint64_t> keys = {7001, 7002, 7003, 7004};
  std::vector<std::vector<float>> initial_values(
      keys.size(), std::vector<float>(16, 1.0f));
  std::vector<base::ConstArray<float>> initial_slices;
  initial_slices.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    for (size_t j = 0; j < initial_values[i].size(); ++j) {
      initial_values[i][j] = static_cast<float>(i * 10 + j);
    }
    initial_slices.emplace_back(
        initial_values[i].data(), static_cast<int>(initial_values[i].size()));
  }
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), &initial_slices, 0);

  std::vector<std::vector<float>> updated_values(keys.size());
  updated_values[0].resize(16); // overwrite path
  updated_values[1].resize(48); // realloc path
  updated_values[2].resize(16); // overwrite path
  updated_values[3].resize(64); // realloc path
  for (size_t i = 0; i < updated_values.size(); ++i) {
    for (size_t j = 0; j < updated_values[i].size(); ++j) {
      updated_values[i][j] = static_cast<float>(1000 + i * 100 + j);
    }
  }
  std::vector<base::ConstArray<float>> updated_slices;
  updated_slices.reserve(keys.size());
  for (size_t i = 0; i < updated_values.size(); ++i) {
    updated_slices.emplace_back(
        updated_values[i].data(), static_cast<int>(updated_values[i].size()));
  }
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), &updated_slices, 0);

  std::vector<base::ConstArray<float>> out_values;
  kv_engine_->BatchGet(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), &out_values, 0);
  ASSERT_EQ(out_values.size(), keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_EQ(out_values[i].Size(), static_cast<int>(updated_values[i].size()));
    for (int j = 0; j < out_values[i].Size(); ++j) {
      EXPECT_FLOAT_EQ(out_values[i][j], updated_values[i][j])
          << "key=" << keys[i] << " idx=" << j;
    }
  }
}

TEST_P(KVEngineCartesianTest, BatchGetRepeatedKeysKeepsConsistentValues) {
  std::vector<uint64_t> put_keys                  = {8101, 8102};
  std::vector<std::vector<float>> put_values_data = {
      std::vector<float>(32, 0.0f), std::vector<float>(32, 0.0f)};
  for (int i = 0; i < 32; ++i) {
    put_values_data[0][i] = static_cast<float>(i + 1);
    put_values_data[1][i] = static_cast<float>(200 + i);
  }
  std::vector<base::ConstArray<float>> put_values = {
      base::ConstArray<float>(
          put_values_data[0].data(), put_values_data[0].size()),
      base::ConstArray<float>(
          put_values_data[1].data(), put_values_data[1].size())};
  kv_engine_->BatchPut(
      base::ConstArray<uint64_t>(put_keys.data(), put_keys.size()),
      &put_values,
      0);

  std::vector<uint64_t> get_keys = {8102, 8101, 8102, 8101, 8101};
  std::vector<base::ConstArray<float>> out_values;
  kv_engine_->BatchGet(
      base::ConstArray<uint64_t>(get_keys.data(), get_keys.size()),
      &out_values,
      0);
  ASSERT_EQ(out_values.size(), get_keys.size());

  for (size_t i = 0; i < get_keys.size(); ++i) {
    const auto& expected =
        (get_keys[i] == 8101) ? put_values_data[0] : put_values_data[1];
    ASSERT_EQ(out_values[i].Size(), static_cast<int>(expected.size()));
    for (int j = 0; j < out_values[i].Size(); ++j) {
      EXPECT_FLOAT_EQ(out_values[i][j], expected[j])
          << "key=" << get_keys[i] << " idx=" << j;
    }
  }
}

// #401: a BatchGet view is only guaranteed until the next BatchGet on the
// same thread. Another thread's call must not disturb views this thread
// already holds, and callers must copy before reusing the outer vector.
TEST_P(KVEngineCartesianTest, BatchGetViewsAreThreadLocalPerCall) {
  constexpr int kFloatsPerRow            = 32;
  const std::vector<uint64_t> held_keys  = {8201, 8202};
  const std::vector<uint64_t> other_keys = {8203, 8204};
  const std::vector<uint64_t> all_keys   = {8201, 8202, 8203, 8204};

  auto make_row = [](int seed) {
    std::vector<float> row(kFloatsPerRow);
    for (int col = 0; col < kFloatsPerRow; ++col) {
      row[static_cast<size_t>(col)] = static_cast<float>(seed * 100 + col);
    }
    return row;
  };
  auto put_rows = [&](const std::vector<uint64_t>& keys,
                      const std::vector<std::vector<float>>& rows) {
    std::vector<base::ConstArray<float>> slices;
    slices.reserve(rows.size());
    for (const auto& row : rows) {
      slices.emplace_back(row.data(), static_cast<int>(row.size()));
    }
    kv_engine_->BatchPut(
        base::ConstArray<uint64_t>(keys.data(), keys.size()), &slices, 0);
  };

  const std::vector<std::vector<float>> initial_rows = {
      make_row(1), make_row(2), make_row(3), make_row(4)};
  put_rows(all_keys, initial_rows);

  std::vector<base::ConstArray<float>> held;
  kv_engine_->BatchGet(
      base::ConstArray<uint64_t>(held_keys.data(), held_keys.size()), &held, 0);
  ASSERT_EQ(held.size(), held_keys.size());

  // Copy before the next same-thread call; these copies must stay intact.
  std::vector<std::vector<float>> owned_first;
  owned_first.reserve(held.size());
  for (const auto& view : held) {
    owned_first.emplace_back(view.Data(), view.Data() + view.Size());
  }

  std::vector<std::vector<float>> worker_rows;
  std::thread worker([&]() {
    std::vector<base::ConstArray<float>> other;
    kv_engine_->BatchGet(
        base::ConstArray<uint64_t>(other_keys.data(), other_keys.size()),
        &other,
        0);
    EXPECT_EQ(other.size(), other_keys.size());
    for (const auto& view : other) {
      worker_rows.emplace_back(view.Data(), view.Data() + view.Size());
    }
  });
  worker.join();
  ASSERT_EQ(worker_rows.size(), other_keys.size());

  // Another thread's BatchGet must not invalidate views held on this thread.
  for (size_t i = 0; i < held_keys.size(); ++i) {
    const auto& expected = initial_rows[i];
    ASSERT_EQ(held[i].Size(), static_cast<int>(expected.size()));
    for (int col = 0; col < held[i].Size(); ++col) {
      EXPECT_FLOAT_EQ(held[i][col], expected[static_cast<size_t>(col)])
          << "key=" << held_keys[i] << " col=" << col;
    }
  }

  // A same-thread BatchGet reusing the outer vector returns the new values.
  const std::vector<std::vector<float>> updated_rows = {
      make_row(5), make_row(6)};
  put_rows(held_keys, updated_rows);
  kv_engine_->BatchGet(
      base::ConstArray<uint64_t>(held_keys.data(), held_keys.size()), &held, 0);
  ASSERT_EQ(held.size(), held_keys.size());
  for (size_t i = 0; i < held_keys.size(); ++i) {
    const auto& expected = updated_rows[i];
    ASSERT_EQ(held[i].Size(), static_cast<int>(expected.size()));
    for (int col = 0; col < held[i].Size(); ++col) {
      EXPECT_FLOAT_EQ(held[i][col], expected[static_cast<size_t>(col)])
          << "key=" << held_keys[i] << " col=" << col;
    }
  }

  // The snapshot copied before the second call still holds the old rows.
  for (size_t i = 0; i < owned_first.size(); ++i) {
    ASSERT_EQ(owned_first[i].size(), initial_rows[i].size());
    for (size_t col = 0; col < owned_first[i].size(); ++col) {
      EXPECT_FLOAT_EQ(owned_first[i][col], initial_rows[i][col])
          << "key=" << held_keys[i] << " col=" << col;
    }
  }
}

TEST_P(KVEngineCartesianTest, BulkLoadThenGetAndBatchGet) {
  constexpr int kRows         = 8;
  constexpr int kFloatsPerRow = 32;
  std::vector<uint64_t> keys;
  keys.reserve(kRows);
  std::vector<float> values(kRows * kFloatsPerRow);
  for (int row = 0; row < kRows; ++row) {
    keys.push_back(static_cast<uint64_t>(9001 + row));
    for (int col = 0; col < kFloatsPerRow; ++col) {
      values[row * kFloatsPerRow + col] = static_cast<float>(row * 100 + col);
    }
  }

  kv_engine_->BulkLoad(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), values.data());

  for (int row = 0; row < kRows; ++row) {
    std::string out;
    kv_engine_->Get(keys[row], out, 0);
    ASSERT_EQ(out.size(), kFloatsPerRow * sizeof(float));
    EXPECT_EQ(std::memcmp(
                  out.data(), values.data() + row * kFloatsPerRow, out.size()),
              0)
        << "row=" << row;
  }

  std::vector<base::ConstArray<float>> out_values;
  kv_engine_->BatchGet(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), &out_values, 0);
  ASSERT_EQ(out_values.size(), keys.size());
  for (int row = 0; row < kRows; ++row) {
    ASSERT_EQ(out_values[row].Size(), kFloatsPerRow);
    for (int col = 0; col < kFloatsPerRow; ++col) {
      EXPECT_FLOAT_EQ(out_values[row][col], values[row * kFloatsPerRow + col])
          << "row=" << row << " col=" << col;
    }
  }
}

TEST_P(KVEngineCartesianTest, BoundaryValues) {
  uint64_t key1           = 1;
  std::string empty_value = CreateFixedLengthValue("");
  std::string retrieved_value;

  kv_engine_->Put(key1, empty_value, 0);
  kv_engine_->Get(key1, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, empty_value);

  uint64_t key2          = 2;
  std::string long_value = CreateFixedLengthValue(std::string(100, 'x'));
  kv_engine_->Put(key2, long_value, 0);
  kv_engine_->Get(key2, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, long_value);

  uint64_t key3             = 3;
  std::string special_value = CreateFixedLengthValue("Hello\nWorld\t\0Test");
  kv_engine_->Put(key3, special_value, 0);
  kv_engine_->Get(key3, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, special_value);
}

TEST_P(KVEngineCartesianTest, SpecialKeys) {
  std::string test_value = CreateFixedLengthValue("test_value");
  std::string retrieved_value;

  kv_engine_->Put(0, test_value, 0);
  kv_engine_->Get(0, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, test_value);

  uint64_t large_key = UINT64_MAX - 1000;
  kv_engine_->Put(large_key, test_value, 0);
  kv_engine_->Get(large_key, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, test_value);
}

TEST_P(KVEngineCartesianTest, RandomData) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<uint64_t> key_dist(1, 1000);
  std::uniform_int_distribution<int> value_length_dist(1, 50);

  const int num_operations = 200;
  std::unordered_map<uint64_t, std::string> expected_data;

  for (int i = 0; i < num_operations; i++) {
    uint64_t key     = key_dist(gen);
    int value_length = value_length_dist(gen);

    std::string base_value;
    for (int j = 0; j < value_length; j++) {
      base_value += static_cast<char>('a' + (gen() % 26));
    }
    std::string value = CreateFixedLengthValue(base_value);

    kv_engine_->Put(key, value, 0);
    expected_data[key] = value;
  }

  for (const auto& pair : expected_data) {
    std::string retrieved_value;
    kv_engine_->Get(pair.first, retrieved_value, 0);
    EXPECT_EQ(retrieved_value, pair.second) << "Failed for key " << pair.first;
  }
}

TEST_P(KVEngineCartesianTest, PerformanceTest) {
  const int num_operations = 200;

  auto start_time = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < num_operations; i++) {
    std::string value =
        CreateFixedLengthValue("performance_test_value_" + std::to_string(i));
    kv_engine_->Put(i, value, 0);
  }

  auto insert_end_time = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < num_operations; i++) {
    std::string retrieved_value;
    kv_engine_->Get(i, retrieved_value, 0);
    EXPECT_FALSE(retrieved_value.empty())
        << "Failed to get value for key " << i;
    std::string expected_prefix = "performance_test_value_" + std::to_string(i);
    EXPECT_TRUE(retrieved_value.find(expected_prefix) != std::string::npos)
        << "Retrieved value doesn't contain expected prefix for key " << i;
  }

  auto get_end_time = std::chrono::high_resolution_clock::now();

  auto insert_duration = std::chrono::duration_cast<std::chrono::microseconds>(
      insert_end_time - start_time);
  auto get_duration = std::chrono::duration_cast<std::chrono::microseconds>(
      get_end_time - insert_end_time);

  std::cout << "KVEngineComposite Performance Results for " << num_operations
            << " operations:\n";
  std::cout << "Insert time: " << insert_duration.count() << " microseconds\n";
  std::cout << "Get time: " << get_duration.count() << " microseconds\n";
  std::cout << "Insert throughput: "
            << (num_operations * 1000000.0 / insert_duration.count())
            << " ops/sec\n";
  std::cout << "Get throughput: "
            << (num_operations * 1000000.0 / get_duration.count())
            << " ops/sec\n";
}

TEST_P(KVEngineCartesianTest, StressTest) {
  const int num_operations = 2000;

  for (int i = 0; i < num_operations; i++) {
    std::string base_value = "stress_test_value_" + std::to_string(i) + "_" +
                             std::string(20, 'x'); // 较长的值
    std::string value = CreateFixedLengthValue(base_value);
    kv_engine_->Put(i, value, 0);
  }

  for (int i = 0; i < num_operations; i++) {
    std::string retrieved_value;
    kv_engine_->Get(i, retrieved_value, 0);
    EXPECT_FALSE(retrieved_value.empty()) << "Failed for key " << i;
    EXPECT_TRUE(
        retrieved_value.find("stress_test_value_" + std::to_string(i)) !=
        std::string::npos);
  }
}

TEST_P(KVEngineCartesianTest, ConcurrentPutTest) {
  const int num_threads           = 8;
  const int operations_per_thread = 200;
  std::vector<std::thread> threads;
  std::atomic<int> failed_operations(0);

  SimpleBarrier barrier(num_threads);

  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back(
        [this, t, operations_per_thread, &barrier, &failed_operations]() {
          barrier.wait();

          for (int i = 0; i < operations_per_thread; i++) {
            uint64_t key = t * operations_per_thread + i;
            std::string base_value =
                "thread_" + std::to_string(t) + "_value_" + std::to_string(i);
            std::string value = CreateFixedLengthValue(base_value);

            try {
              kv_engine_->Put(key, value, t);
            } catch (const std::exception& e) {
              failed_operations++;
            }
          }
        });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(failed_operations.load(), 0);

  for (int t = 0; t < num_threads; t++) {
    for (int i = 0; i < operations_per_thread; i++) {
      uint64_t key = t * operations_per_thread + i;
      std::string retrieved_value;
      kv_engine_->Get(key, retrieved_value, 0);
      EXPECT_FALSE(retrieved_value.empty()) << "Failed for key " << key;
      std::string expected_prefix =
          "thread_" + std::to_string(t) + "_value_" + std::to_string(i);
      EXPECT_TRUE(retrieved_value.find(expected_prefix) != std::string::npos)
          << "Value mismatch for key " << key;
    }
  }
}

TEST_P(KVEngineCartesianTest, ConcurrentGetTest) {
  const int num_data         = 200;
  const int num_threads      = 8;
  const int reads_per_thread = 200;

  for (int i = 0; i < num_data; i++) {
    std::string base_value = "concurrent_get_value_" + std::to_string(i);
    std::string value      = CreateFixedLengthValue(base_value);
    kv_engine_->Put(i, value, 0);
  }

  std::vector<std::thread> threads;
  std::atomic<int> successful_reads(0);
  std::atomic<int> failed_reads(0);

  SimpleBarrier barrier(num_threads);

  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back(
        [this,
         t,
         reads_per_thread,
         num_data,
         &barrier,
         &successful_reads,
         &failed_reads]() {
          barrier.wait();

          std::random_device rd;
          std::mt19937 gen(rd());
          std::uniform_int_distribution<int> dist(0, num_data - 1);

          for (int i = 0; i < reads_per_thread; i++) {
            uint64_t key = dist(gen);
            std::string retrieved_value;

            try {
              kv_engine_->Get(key, retrieved_value, 0);
              if (!retrieved_value.empty()) {
                successful_reads++;
              } else {
                failed_reads++;
              }
            } catch (const std::exception& e) {
              failed_reads++;
            }
          }
        });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_GT(successful_reads.load(), 0);
  EXPECT_EQ(failed_reads.load(), 0);
  EXPECT_EQ(successful_reads.load(), num_threads * reads_per_thread);
}

TEST_P(KVEngineCartesianTest, ConcurrentReadWriteTest) {
  const int num_threads           = 8;
  const int operations_per_thread = 200;
  std::vector<std::thread> threads;
  std::atomic<int> successful_operations(0);
  std::atomic<int> failed_operations(0);

  SimpleBarrier barrier(num_threads);

  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back(
        [this,
         t,
         operations_per_thread,
         &barrier,
         &successful_operations,
         &failed_operations]() {
          barrier.wait();

          std::random_device rd;
          std::mt19937 gen(rd());
          std::uniform_int_distribution<int> op_dist(0, 1); // 0: Put, 1: Get
          std::uniform_int_distribution<uint64_t> key_dist(0, 199);

          for (int i = 0; i < operations_per_thread; i++) {
            uint64_t key = key_dist(gen);
            bool is_put  = op_dist(gen) == 0;

            try {
              if (is_put) {
                std::string base_value = "mixed_thread_" + std::to_string(t) +
                                         "_value_" + std::to_string(i);
                std::string value = CreateFixedLengthValue(base_value);
                kv_engine_->Put(key, value, t);
                successful_operations++;
              } else {
                std::string retrieved_value;
                kv_engine_->Get(key, retrieved_value, 0);
                successful_operations++;
              }
            } catch (const std::exception& e) {
              failed_operations++;
            }
          }
        });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(failed_operations.load(), 0);
  EXPECT_EQ(successful_operations.load(), num_threads * operations_per_thread);
}

TEST_P(KVEngineCartesianTest, ConcurrentBatchGetTest) {
  const int num_data    = 100;
  const int num_threads = 8;
  const int batch_size  = 10;

  for (int i = 0; i < num_data; i++) {
    std::string base_value = "batch_get_value_" + std::to_string(i);
    std::string value      = CreateFixedLengthValue(base_value);
    kv_engine_->Put(i, value, 0);
  }

  std::vector<std::thread> threads;
  std::atomic<int> successful_batches(0);
  std::atomic<int> failed_batches(0);

  SimpleBarrier barrier(num_threads);

  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back(
        [this,
         t,
         batch_size,
         num_data,
         &barrier,
         &successful_batches,
         &failed_batches]() {
          barrier.wait();

          std::random_device rd;
          std::mt19937 gen(rd());
          std::uniform_int_distribution<int> dist(0, num_data - 1);

          for (int batch = 0; batch < 5; batch++) {
            std::vector<uint64_t> keys;
            for (int i = 0; i < batch_size; i++) {
              keys.push_back(dist(gen));
            }

            try {
              base::ConstArray<uint64_t> keys_array(keys.data(), keys.size());
              std::vector<base::ConstArray<float>> batch_values;
              kv_engine_->BatchGet(keys_array, &batch_values, 0);

              if (batch_values.size() == keys.size()) {
                successful_batches++;
              } else {
                failed_batches++;
              }
            } catch (const std::exception& e) {
              failed_batches++;
            }
          }
        });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_GT(successful_batches.load(), 0);
  EXPECT_EQ(failed_batches.load(), 0);
}

TEST_P(KVEngineCartesianTest, DataConsistencyTest) {
  const int num_threads     = 8;
  const int num_keys        = 200;
  const int updates_per_key = 3;

  std::vector<std::thread> threads;
  std::atomic<int> total_updates(0);

  SimpleBarrier barrier(num_threads);

  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back(
        [this, t, num_keys, updates_per_key, &barrier, &total_updates]() {
          barrier.wait();

          for (int update = 0; update < updates_per_key; update++) {
            for (int key = 0; key < num_keys; key++) {
              std::string base_value =
                  "consistency_thread_" + std::to_string(t) + "_update_" +
                  std::to_string(update) + "_key_" + std::to_string(key);
              std::string value = CreateFixedLengthValue(base_value);

              try {
                kv_engine_->Put(key, value, t);
                total_updates++;
              } catch (const std::exception& e) {
              }
            }
          }
        });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  int valid_keys = 0;
  for (int key = 0; key < num_keys; key++) {
    std::string retrieved_value;
    kv_engine_->Get(key, retrieved_value, 0);
    if (!retrieved_value.empty()) {
      valid_keys++;
      EXPECT_TRUE(
          retrieved_value.find("consistency_thread_") != std::string::npos)
          << "Invalid value for key " << key;
    }
  }

  EXPECT_GT(valid_keys, num_keys / 2);
  EXPECT_GT(total_updates.load(), 0);
}

#if defined(RECSTORE_TEST_ENABLE_FASTERKV_ENGINE) ||                           \
    defined(RECSTORE_TEST_ENABLE_HPS_ENGINE)

class KVEngineExternalEngineTest
    : public ::testing::TestWithParam<const char*> {
public:
  static std::string Sanitize(std::string s) {
    for (char& c : s)
      if (!std::isalnum((unsigned char)c))
        c = '_';
    return s;
  }

protected:
  std::string CreateFixedLengthValue(const std::string& base_value) {
    std::string value = base_value;
    value.resize(128);
    return value;
  }

  void SetUp() override {
    engine_type_ = GetParam();
    test_dir_    = "/tmp/test_kv_engine_external_" + engine_type_ + "_" +
                std::to_string(getpid());
    std::filesystem::remove_all(test_dir_);
    std::filesystem::create_directories(test_dir_);

    cfg_.num_threads_ = 8;
    cfg_.json_config_ = {
        {"engine_type", engine_type_},
        {"path", test_dir_},
        {"capacity", 1000000},
        {"value_size", 128}};

    auto resolved = base::ResolveEngine(cfg_);
    engine_name_  = resolved.engine;
    ASSERT_EQ(engine_name_, engine_type_);

    try {
      kv_engine_.reset(base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          engine_name_, resolved.cfg));
    } catch (const std::exception& e) {
      FAIL() << "Create external engine failed for " << engine_type_ << " : "
             << e.what();
    }
    ASSERT_NE(kv_engine_, nullptr);
  }

  void TearDown() override {
    kv_engine_.reset();
    std::filesystem::remove_all(test_dir_);
  }

  std::string test_dir_;
  BaseKVConfig cfg_;
  std::unique_ptr<BaseKV> kv_engine_;
  std::string engine_type_;
  std::string engine_name_;
};

TEST_P(KVEngineExternalEngineTest, BasicPutAndGet) {
  uint64_t key      = 123;
  std::string value = CreateFixedLengthValue("external_test_value_123");
  std::string retrieved_value;

  kv_engine_->Put(key, value, 0);
  kv_engine_->Get(key, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, value);
}

TEST_P(KVEngineExternalEngineTest, GetNonExistentKey) {
  std::string retrieved_value;
  kv_engine_->Get(999999, retrieved_value, 0);
  EXPECT_TRUE(retrieved_value.empty());
}

TEST_P(KVEngineExternalEngineTest, KeyOverwrite) {
  uint64_t key       = 456;
  std::string value1 = CreateFixedLengthValue("external_value1");
  std::string value2 = CreateFixedLengthValue("external_value2");
  std::string retrieved_value;

  kv_engine_->Put(key, value1, 0);
  kv_engine_->Put(key, value2, 0);
  kv_engine_->Get(key, retrieved_value, 0);
  EXPECT_EQ(retrieved_value, value2);
}

TEST_P(KVEngineExternalEngineTest, MultiplePutAndGet) {
  const int num_keys = 100;
  for (int i = 0; i < num_keys; i++) {
    std::string value =
        CreateFixedLengthValue("external_key_" + std::to_string(i));
    kv_engine_->Put(i, value, 0);
  }
  for (int i = 0; i < num_keys; i++) {
    std::string expected =
        CreateFixedLengthValue("external_key_" + std::to_string(i));
    std::string retrieved;
    kv_engine_->Get(i, retrieved, 0);
    EXPECT_EQ(retrieved, expected) << "Mismatch for key " << i;
  }
}

TEST_P(KVEngineExternalEngineTest, BatchGet) {
  std::vector<uint64_t> keys;
  for (int i = 0; i < 10; i++) {
    keys.push_back(i);
    kv_engine_->Put(i, CreateFixedLengthValue("batch_" + std::to_string(i)), 0);
  }

  base::ConstArray<uint64_t> key_view(keys.data(), keys.size());
  std::vector<base::ConstArray<float>> values;
  kv_engine_->BatchGet(key_view, &values, 0);

  ASSERT_EQ(values.size(), keys.size());
  const int floats_per_row = 128 / static_cast<int>(sizeof(float));
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_EQ(values[i].Size(), floats_per_row);
  }
}

TEST_P(KVEngineExternalEngineTest, BatchGetFlatUnsupported) {
  std::vector<uint64_t> keys = {1, 2};
  for (uint64_t key : keys) {
    kv_engine_->Put(
        key, CreateFixedLengthValue("flat_" + std::to_string(key)), 0);
  }

  std::vector<float> flat_values(keys.size() * 32);
  EXPECT_FALSE(kv_engine_->BatchGetFlat(
      base::ConstArray<uint64_t>(keys.data(), keys.size()),
      flat_values.data(),
      static_cast<int64_t>(keys.size()),
      32,
      0));
}

TEST_P(KVEngineExternalEngineTest, BulkLoadThenGetAndBatchGet) {
  const int num_keys = 50;
  std::vector<uint64_t> keys(num_keys);
  std::vector<std::string> values(num_keys);
  std::vector<char> bulk_data(static_cast<size_t>(num_keys) * 128);

  for (int i = 0; i < num_keys; i++) {
    keys[i]   = i + 1000;
    values[i] = CreateFixedLengthValue("bulk_" + std::to_string(i));
    std::memcpy(
        bulk_data.data() + static_cast<size_t>(i) * 128, values[i].data(), 128);
  }

  base::ConstArray<uint64_t> key_view(keys.data(), keys.size());
  kv_engine_->BulkLoad(key_view, bulk_data.data());

  for (int i = 0; i < num_keys; i++) {
    std::string retrieved;
    kv_engine_->Get(keys[i], retrieved, 0);
    EXPECT_EQ(retrieved, values[i]);
  }

  std::vector<base::ConstArray<float>> batch_values;
  kv_engine_->BatchGet(key_view, &batch_values, 0);
  ASSERT_EQ(batch_values.size(), keys.size());
}

#  ifdef RECSTORE_TEST_ENABLE_FASTERKV_ENGINE
INSTANTIATE_TEST_SUITE_P(
    FasterKV,
    KVEngineExternalEngineTest,
    ::testing::Values("KVEngineFasterKV"),
    [](const testing::TestParamInfo<KVEngineExternalEngineTest::ParamType>&
           info) { return KVEngineExternalEngineTest::Sanitize(info.param); });
#  endif

#  ifdef RECSTORE_TEST_ENABLE_HPS_ENGINE
INSTANTIATE_TEST_SUITE_P(
    HPSRocksDB,
    KVEngineExternalEngineTest,
    ::testing::Values("KVEngineHPSRocksDB"),
    [](const testing::TestParamInfo<KVEngineExternalEngineTest::ParamType>&
           info) { return KVEngineExternalEngineTest::Sanitize(info.param); });
#  endif

#endif // RECSTORE_TEST_ENABLE_FASTERKV_ENGINE ||
       // RECSTORE_TEST_ENABLE_HPS_ENGINE

INSTANTIATE_TEST_SUITE_P(
    AllCombos,
    KVEngineCartesianTest,
    ::testing::Combine(
        ::testing::Values(
            "DRAM_EXTENDIBLE_HASH", "DRAM_UNORDERED_MAP", "DRAM_PET_HASH"),
        ::testing::Values(
            "DRAM_VALUE_STORE", "SSD_VALUE_STORE", "TIERED_VALUE_STORE"),
        ::testing::Values(
            "PERSIST_LOOP_SLAB", "R2_SLAB", "CONCURRENT_SLAB_MEMORY_POOL")),
    [](const testing::TestParamInfo<KVEngineCartesianTest::ParamType>& info) {
      auto idx = std::get<0>(info.param);
      auto val = std::get<1>(info.param);
      auto mm  = std::get<2>(info.param);
      std::string name =
          KVEngineCartesianTest::Sanitize(idx) + "_" +
          KVEngineCartesianTest::Sanitize(val) + "_" +
          KVEngineCartesianTest::Sanitize(mm);
      return name;
    });

TEST(KVEngineNestedConfigTest, DramIndexDramValueSmoke) {
  const std::string test_dir =
      "/dev/shm/test_kv_engine_nested_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig cfg;
  cfg.num_threads_ = 4;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", test_dir + "/value"},
        {"default_value_size_hint", 128},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 128}}}}}};

  auto resolved = base::ResolveEngine(cfg);
  ASSERT_EQ(resolved.engine, "KVEngineComposite");
  std::unique_ptr<BaseKV> kv(
      base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          resolved.engine, resolved.cfg));

  std::string value = "nested-config-value";
  value.resize(128);
  kv->Put(7, value, 0);

  std::string out;
  kv->Get(7, out, 0);
  EXPECT_EQ(out, value);

  std::string overwrite = "nested-config-overwrite";
  overwrite.resize(128);
  kv->Put(7, overwrite, 0);
  kv->Get(7, out, 0);
  EXPECT_EQ(out, overwrite);

  kv.reset();
  std::filesystem::remove_all(test_dir);
}

namespace {

std::unique_ptr<BaseKV> CreateCompositeEngine(const BaseKVConfig& cfg) {
  auto resolved = base::ResolveEngine(cfg);
  EXPECT_EQ(resolved.engine, "KVEngineComposite");
  return std::unique_ptr<BaseKV>(
      base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          resolved.engine, resolved.cfg));
}

} // namespace

TEST(KVEngineCompositeConfigTest,
     ResolveEngineDefaultsToCompositeWithoutEngineType) {
  BaseKVConfig cfg;
  cfg.json_config_ = {{"capacity", 1024},
                      {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}}},
                      {"value", {{"type", "DRAM_VALUE_STORE"}}}};
  auto resolved    = base::ResolveEngine(cfg);
  EXPECT_EQ(resolved.engine, "KVEngineComposite");
}

TEST(KVEngineCompositeConfigTest, DramValueStoreAllowsAnonymousPathInSelector) {
  BaseKVConfig cfg;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", ""},
        {"default_value_size_hint", 128},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 128}}}}}};

  EXPECT_NO_THROW(base::ResolveEngine(cfg));
  EXPECT_THROW(CreateCompositeEngine(cfg), std::invalid_argument);
}

TEST(KVEngineCompositeConfigTest, DramValueStoreAcceptsDevShmPath) {
  BaseKVConfig cfg;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", "/dev/shm/kv/value"},
        {"default_value_size_hint", 128},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 128}}}}}};

  EXPECT_NO_THROW(CreateCompositeEngine(cfg));
}

TEST(KVEngineCompositeConfigTest, SsdIndexOptInRecoveryIsRejected) {
  struct ScopedCcehRecoverEnv {
    bool had_value = false;
    std::string value;
    ScopedCcehRecoverEnv() {
      if (const char* raw = std::getenv("RECSTORE_CCEH_RECOVER")) {
        had_value = true;
        value     = raw;
      }
      unsetenv("RECSTORE_CCEH_RECOVER");
    }
    ~ScopedCcehRecoverEnv() {
      if (had_value)
        setenv("RECSTORE_CCEH_RECOVER", value.c_str(), 1);
      else
        unsetenv("RECSTORE_CCEH_RECOVER");
    }
  } env_guard;

  const std::string test_dir =
      "/tmp/test_kv_engine_ssd_recovery_" + std::to_string(getpid());
  const std::string value_dir =
      "/dev/shm/test_kv_engine_ssd_recovery_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::remove_all(value_dir);
  std::filesystem::create_directories(test_dir);
  std::filesystem::create_directories(value_dir);

  BaseKVConfig cfg;
  cfg.num_threads_ = 1;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index",
       {{"type", "SSD_EXTENDIBLE_HASH"},
        {"path", test_dir + "/index_pages.db"},
        {"io",
         {{"type", "IOURING"},
          {"queue_depth", 512},
          {"base_offset_bytes", 0}}}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_dir + "/value"},
        {"default_value_size_hint", 128},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 128}}}}}};
  for (const char* index_type : {"SSD_EXTENDIBLE_HASH", "SSD"}) {
    cfg.json_config_["index"]["type"]    = index_type;
    cfg.json_config_["index"]["recover"] = true;
    try {
      CreateCompositeEngine(cfg);
      FAIL() << "expected SSD index recovery to be rejected for " << index_type;
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string(e.what()).find("checkpoint tracker"),
                std::string::npos);
    }
  }

  cfg.json_config_["index"]["recover"] = false;
  cfg.json_config_["recover_index"]    = true;
  EXPECT_THROW(CreateCompositeEngine(cfg), std::invalid_argument);
  cfg.json_config_.erase("recover_index");

  ASSERT_EQ(setenv("RECSTORE_CCEH_RECOVER", "1", 1), 0);
  EXPECT_THROW(CreateCompositeEngine(cfg), std::invalid_argument);
  ASSERT_EQ(unsetenv("RECSTORE_CCEH_RECOVER"), 0);

  std::string reason;
  if (!test_utils::CanUseIoUring(&reason)) {
    std::filesystem::remove_all(test_dir);
    std::filesystem::remove_all(value_dir);
    GTEST_SKIP() << reason;
  }
  EXPECT_NO_THROW({
    std::unique_ptr<BaseKV> engine = CreateCompositeEngine(cfg);
    EXPECT_NE(engine, nullptr);
  });
  std::filesystem::remove_all(test_dir);
  std::filesystem::remove_all(value_dir);
}

TEST(KVEngineTableValueSizeTest, RegisteredTagBoundsReadsAndWrites) {
  const std::string test_dir =
      "/dev/shm/test_kv_table_value_size_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", test_dir + "/value"},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 64ULL << 20}}}}}};
  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(config);
  ASSERT_NE(engine, nullptr);

  constexpr size_t kDim       = 10;
  constexpr uint8_t kTableTag = 7;
  constexpr uint8_t kShortTag = 9;
  constexpr uint8_t kPlainTag = 11;
  const auto tagged_key       = [](uint8_t tag, uint64_t key) {
    return (static_cast<uint64_t>(tag) << 56) | key;
  };

  engine->RegisterTableValueSize(kTableTag, kDim * sizeof(float));
  std::vector<float> row(kDim);
  for (size_t i = 0; i < kDim; ++i) {
    row[i] = static_cast<float>(i + 1);
  }
  const uint64_t key = tagged_key(kTableTag, 1);
  engine->Put(key,
              std::string_view(reinterpret_cast<const char*>(row.data()),
                               row.size() * sizeof(float)),
              0);

  // A 40 B row lands in jemalloc's 48 B size class; reads must report the
  // registered 40 B table length, not the slot capacity.
  std::string stored;
  engine->Get(key, stored, 0);
  ASSERT_EQ(stored.size(), kDim * sizeof(float));
  EXPECT_EQ(std::memcmp(stored.data(), row.data(), stored.size()), 0);

  std::vector<uint64_t> keys{key};
  std::vector<base::ConstArray<float>> slices;
  engine->BatchGet(base::ConstArray<uint64_t>(keys), &slices, 0);
  ASSERT_EQ(slices.size(), 1u);
  ASSERT_EQ(slices[0].Size(), static_cast<int>(kDim));
  EXPECT_EQ(std::memcmp(slices[0].Data(), row.data(), stored.size()), 0);

  std::vector<float> flat(kDim, 0.0f);
  ASSERT_TRUE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(keys), flat.data(), 1, kDim, 0));
  EXPECT_EQ(std::memcmp(flat.data(), row.data(), stored.size()), 0);

  std::vector<float> wrong_dim(kDim + 2, 0.0f);
  EXPECT_FALSE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(keys), wrong_dim.data(), 1, kDim + 2, 0));

  EXPECT_THROW(engine->Put(key, std::string(kDim * sizeof(float) - 4, '\0'), 0),
               std::invalid_argument);
  EXPECT_THROW(engine->RegisterTableValueSize(12, 41), std::invalid_argument);

  // A slot smaller than the registered table length is a contract violation.
  const uint64_t short_key = tagged_key(kShortTag, 2);
  engine->Put(short_key, std::string(40, '\x1'), 0);
  engine->RegisterTableValueSize(kShortTag, 96);
  EXPECT_THROW(engine->Get(short_key, stored, 0), std::runtime_error);

  engine->RegisterTableValueSize(13, 40);
  EXPECT_THROW(engine->RegisterTableValueSize(13, 44), std::invalid_argument);

  // Tags without a registered length keep the previous capacity semantics.
  const uint64_t plain_key = tagged_key(kPlainTag, 3);
  engine->Put(plain_key, std::string(40, '\0'), 0);
  engine->Get(plain_key, stored, 0);
  EXPECT_EQ(stored.size(), 48u);

  engine.reset();
  std::filesystem::remove_all(test_dir);
}

TEST(KVEngineTableValueSizeTest,
     RegisteredFixedWidthBatchGetFlatUsesTableContract) {
  const std::string test_dir =
      "/dev/shm/test_kv_table_fixed_fast_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", test_dir + "/value"},
        {"default_value_size_hint", 128},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 64ULL << 20}}}}}};
  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(config);
  ASSERT_NE(engine, nullptr);
  const auto tagged_key = [](uint8_t tag, uint64_t key) {
    return (static_cast<uint64_t>(tag) << 56) | key;
  };

  constexpr uint8_t kTag = 31;
  constexpr int64_t kDim = 32;
  const size_t row_bytes = static_cast<size_t>(kDim) * sizeof(float);
  engine->RegisterTableValueSize(kTag, row_bytes);
  std::vector<uint64_t> keys = {
      tagged_key(kTag, 1), tagged_key(kTag, 2), tagged_key(kTag, 3)};
  std::vector<float> row0(static_cast<size_t>(kDim));
  std::vector<float> row1(static_cast<size_t>(kDim));
  for (int64_t i = 0; i < kDim; ++i) {
    row0[static_cast<size_t>(i)] = static_cast<float>(i + 1);
    row1[static_cast<size_t>(i)] = static_cast<float>(100 + i);
  }
  engine->Put(
      keys[0],
      std::string_view(reinterpret_cast<const char*>(row0.data()), row_bytes),
      0);
  engine->Put(
      keys[1],
      std::string_view(reinterpret_cast<const char*>(row1.data()), row_bytes),
      0);
  std::vector<float> flat(static_cast<size_t>(3 * kDim), -1.0f);
  ASSERT_TRUE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(keys), flat.data(), 3, kDim, 0));
  EXPECT_EQ(std::memcmp(flat.data(), row0.data(), row_bytes), 0);
  EXPECT_EQ(std::memcmp(flat.data() + kDim, row1.data(), row_bytes), 0);
  EXPECT_TRUE(std::all_of(flat.begin() + 2 * kDim, flat.end(), [](float value) {
    return value == 0.0f;
  }));

  // Rows written before the tag was registered keep the per-row slot check,
  // so a short slot still fails BatchGetFlat after a late registration.
  constexpr uint8_t kLegacyTag = 32;
  const uint64_t legacy_key    = tagged_key(kLegacyTag, 1);
  engine->Put(legacy_key, std::string(40, '\x1'), 0);
  engine->RegisterTableValueSize(kLegacyTag, row_bytes);
  std::vector<float> legacy_out(static_cast<size_t>(kDim), -7.0f);
  EXPECT_FALSE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(&legacy_key, 1),
      legacy_out.data(),
      1,
      kDim,
      0));

  // Bulk load validates registered table widths instead of silently writing
  // the configured default hint into a table with a different fixed width.
  constexpr uint8_t kBulkTag = 33;
  engine->RegisterTableValueSize(kBulkTag, 96);
  const uint64_t bulk_key = tagged_key(kBulkTag, 1);
  std::vector<char> bulk(row_bytes, 0);
  EXPECT_THROW(
      engine->BulkLoad(base::ConstArray<uint64_t>(&bulk_key, 1), bulk.data()),
      std::invalid_argument);

  engine.reset();
  std::filesystem::remove_all(test_dir);
}

// The non-direct (BatchRead) branch of BatchGetFlat is used by SSD and tiered
// stores; it must reject a requested row width that differs from the
// registered table value size just like the direct branch does.
TEST(KVEngineTableValueSizeTest, SsdNonDirectReadRejectsMismatchedRowBytes) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;

  const std::string test_dir =
      "/tmp/test_kv_ssd_table_value_size_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "SSD_VALUE_STORE"},
        {"path", test_dir + "/value_pages.db"},
        {"default_value_size_hint", 512},
        {"ssd_allocator",
         {{"type", "SSD_SLAB"},
          {"capacity_bytes", 128ULL << 20},
          {"size_classes", {128, 256, 512, 1024, 4096}},
          {"io",
           {{"type", "IOURING"},
            {"queue_depth", 64},
            {"base_offset_bytes", 4096}}}}}}}};
  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(config);
  ASSERT_NE(engine, nullptr);

  constexpr uint8_t kTag          = 21;
  constexpr int64_t kDim          = 128;
  constexpr size_t kExpectedBytes = static_cast<size_t>(kDim) * sizeof(float);
  engine->RegisterTableValueSize(kTag, kExpectedBytes);
  const uint64_t key = (static_cast<uint64_t>(kTag) << 56) | 1;
  std::vector<float> row(static_cast<size_t>(kDim));
  for (int64_t i = 0; i < kDim; ++i)
    row[static_cast<size_t>(i)] = static_cast<float>(i + 1);
  engine->Put(key,
              std::string_view(
                  reinterpret_cast<const char*>(row.data()), kExpectedBytes),
              0);

  const std::vector<uint64_t> keys = {key};
  // Requesting half the registered width used to copy 512 B into a 256 B row.
  constexpr int64_t kNarrowDim = 64;
  std::vector<float> narrow(static_cast<size_t>(kNarrowDim) * 2, -7.0f);
  EXPECT_FALSE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(keys), narrow.data(), 1, kNarrowDim, 0));
  for (size_t i = static_cast<size_t>(kNarrowDim); i < narrow.size(); ++i) {
    EXPECT_FLOAT_EQ(narrow[i], -7.0f) << "guard overwritten at " << i;
  }

  // Requesting a wider row used to leave the tail of the row untouched.
  constexpr int64_t kWideDim = 192;
  std::vector<float> wide(static_cast<size_t>(kWideDim), -9.0f);
  EXPECT_FALSE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(keys), wide.data(), 1, kWideDim, 0));
  for (size_t i = 0; i < wide.size(); ++i) {
    EXPECT_FLOAT_EQ(wide[i], -9.0f) << "row written at " << i;
  }

  std::vector<float> exact(static_cast<size_t>(kDim), 0.0f);
  ASSERT_TRUE(engine->BatchGetFlat(
      base::ConstArray<uint64_t>(keys), exact.data(), 1, kDim, 0));
  for (int64_t i = 0; i < kDim; ++i)
    EXPECT_FLOAT_EQ(exact[static_cast<size_t>(i)], row[static_cast<size_t>(i)]);

  engine.reset();
  std::filesystem::remove_all(test_dir);
}

TEST(KVEngineTableValueSizeTest,
     RowWiseAdaGradUpdatesNonSizeClassRowsOnR2Slab) {
  const std::string test_dir =
      "/dev/shm/test_kv_table_rowwise_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", test_dir + "/value"},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 64ULL << 20}}}}}};
  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(config);
  ASSERT_NE(engine, nullptr);

  // dim 10 stores 40 B rows, which jemalloc rounds to a 48 B slot; the scalar
  // row-wise accumulator lands in a 16 B slot for its 4 B value. Before the
  // table-length contract both reads came back wider than the table width.
  RowWiseAdaGrad optimizer(0.1f, 1e-8f);
  const int tag =
      optimizer.Init({"table"}, EmbeddingTableConfig{8, 10, 3}, engine.get());
  ASSERT_EQ(tag, 6); // RowWise keeps parameter and accumulator per table.

  const uint64_t key = (static_cast<uint64_t>(tag) << 56) | 1;
  std::vector<float> grads(10, 0.5f);
  ParameterCompressor compressor;
  ParameterPack pack(key, 10, grads.data());
  compressor.AddItem(pack, nullptr);
  std::string block;
  compressor.ToBlock(&block);
  const auto* reader =
      reinterpret_cast<const ParameterCompressReader*>(block.data());
  ASSERT_TRUE(reader->Valid(static_cast<int>(block.size())));

  EXPECT_NO_THROW(optimizer.Update("table", reader, 0));
  EXPECT_NO_THROW(optimizer.Update("table", reader, 0));

  std::string value;
  engine->Get(key, value, 0);
  EXPECT_EQ(value.size(), 10 * sizeof(float));

  engine.reset();
  std::filesystem::remove_all(test_dir);
}

TEST(KVEngineSgdRangeConcurrencyTest,
     SerializesWithPutsBatchPutsAndCheckpoints) {
  const std::string test_dir =
      "/dev/shm/test_kv_sgd_range_conc_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  constexpr int64_t kDim   = 16;
  constexpr uint64_t kRows = 64;
  constexpr int64_t kBatch = 8;
  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_PET_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", test_dir + "/value"},
        {"default_value_size_hint", kDim * sizeof(float)},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 32ULL << 20}}}}}};
  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(config);
  ASSERT_NE(engine, nullptr);

  std::vector<float> initial(static_cast<size_t>(kDim), 1.0f);
  const std::string initial_value(reinterpret_cast<const char*>(initial.data()),
                                  initial.size() * sizeof(float));
  for (uint64_t key = 0; key < kRows; ++key)
    engine->Put(key, initial_value, 0);

  std::atomic<bool> start{false};
  std::atomic<int> failures{0};
  std::atomic<bool> saved{true};
  std::vector<std::thread> threads;

  for (int id = 0; id < 2; ++id) {
    threads.emplace_back([&, id] {
      std::vector<uint64_t> batch_keys(static_cast<size_t>(kBatch));
      std::vector<float> grads(static_cast<size_t>(kBatch * kDim));
      while (!start.load(std::memory_order_acquire))
        std::this_thread::yield();
      for (int round = 0; round < 60; ++round) {
        const uint64_t base =
            static_cast<uint64_t>((round * 7 + id * 13) % kRows);
        for (int64_t row = 0; row < kBatch; ++row) {
          batch_keys[static_cast<size_t>(row)] =
              (base + static_cast<uint64_t>(row)) % kRows;
          for (int64_t col = 0; col < kDim; ++col) {
            grads[static_cast<size_t>(row * kDim + col)] =
                0.0005f * static_cast<float>((col + id + round) % 7 + 1);
          }
        }
        if (!engine->ApplySgdUpdateFlatRange(
                base::ConstArray<uint64_t>(batch_keys),
                grads.data(),
                kBatch,
                kDim,
                0,
                kDim,
                0.001f,
                static_cast<unsigned>(id))) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (int id = 0; id < 2; ++id) {
    threads.emplace_back([&, id] {
      std::vector<float> replacement(static_cast<size_t>(kDim), 2.0f);
      const std::string replacement_value(
          reinterpret_cast<const char*>(replacement.data()),
          replacement.size() * sizeof(float));
      std::vector<uint64_t> batch_keys(static_cast<size_t>(kBatch));
      std::vector<float> batch_rows(static_cast<size_t>(kBatch * kDim), 2.0f);
      std::vector<base::ConstArray<float>> batch_values;
      batch_values.reserve(static_cast<size_t>(kBatch));
      for (int64_t row = 0; row < kBatch; ++row)
        batch_values.emplace_back(batch_rows.data() + row * kDim, kDim);
      while (!start.load(std::memory_order_acquire))
        std::this_thread::yield();
      for (int round = 0; round < 80; ++round) {
        const uint64_t key =
            static_cast<uint64_t>((round * 11 + id * 29) % kRows);
        engine->Put(key, replacement_value, 0);
        const uint64_t base =
            static_cast<uint64_t>((round * 5 + id * 7) % kRows);
        for (int64_t row = 0; row < kBatch; ++row)
          batch_keys[static_cast<size_t>(row)] =
              (base + static_cast<uint64_t>(row)) % kRows;
        engine->BatchPut(
            base::ConstArray<uint64_t>(batch_keys), &batch_values, 0);
      }
    });
  }
  threads.emplace_back([&] {
    while (!start.load(std::memory_order_acquire))
      std::this_thread::yield();
    for (int round = 0; round < 2; ++round) {
      const std::string checkpoint =
          test_dir + "/sgd-range-" + std::to_string(round) + ".ckpt";
      if (!engine->SaveCheckpoint(checkpoint, R"({"run_id":"range-race"})")) {
        saved.store(false, std::memory_order_relaxed);
      }
    }
  });

  start.store(true, std::memory_order_release);
  for (auto& thread : threads)
    thread.join();

  EXPECT_EQ(failures.load(), 0);
  EXPECT_TRUE(saved.load());
  for (uint64_t key = 0; key < kRows; ++key) {
    std::string value;
    engine->Get(key, value, 0);
    ASSERT_EQ(value.size(), static_cast<size_t>(kDim) * sizeof(float));
    const float* floats = reinterpret_cast<const float*>(value.data());
    for (int64_t col = 0; col < kDim; ++col)
      EXPECT_TRUE(std::isfinite(floats[col])) << "key " << key;
  }
  engine.reset();
  std::filesystem::remove_all(test_dir);
}

TEST(KVEngineFlatReadTest, DramRowsReportMissingPositions) {
  constexpr int64_t kDim            = 16;
  constexpr int64_t kMetadataFloats = sizeof(int64_t) / sizeof(float);
  constexpr int64_t kStoredDim      = kMetadataFloats + kDim;

  const std::string value_path =
      "/dev/shm/test_kv_engine_flat_missing_" + std::to_string(getpid());
  std::filesystem::create_directories(value_path);

  struct BackendGuard {
    base::PMMmapRegisterCenter::Backend previous =
        base::PMMmapRegisterCenter::GetConfig().backend;
    ~BackendGuard() {
      base::PMMmapRegisterCenter::GetConfig().backend = previous;
    }
  } backend_guard;
  base::PMMmapRegisterCenter::GetConfig().backend =
      base::PMMmapRegisterCenter::Backend::kAnonymousDram;

  BaseKVConfig config;
  config.num_threads_ = 1;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 128},
      {"index", {{"type", "DRAM_PET_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path},
        {"default_value_size_hint", kStoredDim * sizeof(float)},
        {"dram_allocator",
         {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
          {"capacity_bytes", 64ULL << 20}}}}}};
  auto resolved = base::ResolveEngine(config);
  std::unique_ptr<BaseKV> engine(
      base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          resolved.engine, resolved.cfg));
  ASSERT_NE(engine, nullptr);

  // Store metadata followed by the embedding slice.
  const std::vector<uint64_t> put_keys = {101, 202};
  std::vector<float> first(kStoredDim);
  std::vector<float> second(kStoredDim);
  const int64_t first_index  = 17;
  const int64_t second_index = 29;
  std::memcpy(first.data(), &first_index, sizeof(first_index));
  std::memcpy(second.data(), &second_index, sizeof(second_index));
  for (int64_t column = 0; column < kDim; ++column) {
    first[static_cast<size_t>(kMetadataFloats + column)] =
        static_cast<float>(column + 1);
    second[static_cast<size_t>(kMetadataFloats + column)] =
        static_cast<float>(100 + column);
  }
  std::vector<base::ConstArray<float>> rows = {
      base::ConstArray<float>(first.data(), static_cast<int>(first.size())),
      base::ConstArray<float>(second.data(), static_cast<int>(second.size()))};
  engine->BatchPut(base::ConstArray<uint64_t>(put_keys), &rows, 0);

  // Key 303 is absent; output rows must retain input order.
  const std::vector<uint64_t> get_keys = {202, 303, 101};
  std::vector<float> output(get_keys.size() * kDim, -1.0F);
  std::vector<uint64_t> positions(get_keys.size(), 999);
  BaseKV::MissingPositionsOutput missing{positions.data(), positions.size(), 0};
  BaseKV::BatchGetFlatStats stats;

  ASSERT_TRUE(engine->BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t>(get_keys),
      output.data(),
      get_keys.size(),
      kStoredDim,
      kMetadataFloats,
      kDim,
      0,
      &missing,
      &stats,
      false));

  EXPECT_EQ(missing.count, 1U);
  EXPECT_EQ(positions[0], 1U);
  EXPECT_EQ(stats.missing_rows, 1U);

  EXPECT_EQ(stats.index_lookup_ns, 0U);
  EXPECT_EQ(stats.row_copy_ns, 0U);

  for (int64_t i = 0; i < kDim; ++i) {
    EXPECT_FLOAT_EQ(output[i], second[kMetadataFloats + i]);
    EXPECT_FLOAT_EQ(output[kDim + i], 0.0F);
    EXPECT_FLOAT_EQ(output[2 * kDim + i], first[kMetadataFloats + i]);
  }

  const auto positions_before_failure = positions;
  // A failed query must clear the count from the previous successful query.
  EXPECT_FALSE(engine->BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t>(get_keys),
      nullptr,
      get_keys.size(),
      kStoredDim,
      kMetadataFloats,
      kDim,
      0,
      &missing,
      nullptr,
      false));
  EXPECT_EQ(missing.count, 0U);
  EXPECT_EQ(positions, positions_before_failure);

  std::vector<uint64_t> small_positions(2, 999);
  std::vector<float> rejected_output(get_keys.size() * kDim, -1.0F);
  BaseKV::MissingPositionsOutput too_small{
      small_positions.data(), small_positions.size(), 123};
  EXPECT_FALSE(engine->BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t>(get_keys),
      rejected_output.data(),
      get_keys.size(),
      kStoredDim,
      kMetadataFloats,
      kDim,
      0,
      &too_small,
      nullptr,
      false));
  EXPECT_EQ(too_small.count, 0U);
  EXPECT_EQ(small_positions[0], 999U);
  EXPECT_EQ(small_positions[1], 999U);
  EXPECT_EQ(rejected_output, std::vector<float>(get_keys.size() * kDim, -1.0F));

  const std::vector<uint64_t> hit_keys = {202, 101};
  std::vector<float> hit_output(hit_keys.size() * kDim, -1.0F);
  std::vector<uint64_t> hit_positions(hit_keys.size(), 999);
  BaseKV::MissingPositionsOutput hit_missing{
      hit_positions.data(), hit_positions.size(), 123};

  ASSERT_TRUE(engine->BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t>(hit_keys),
      hit_output.data(),
      hit_keys.size(),
      kStoredDim,
      kMetadataFloats,
      kDim,
      0,
      &hit_missing,
      nullptr,
      false));
  ASSERT_EQ(hit_missing.count, 0U);
  for (int64_t i = 0; i < kDim; ++i) {
    EXPECT_EQ(hit_output[i], second[kMetadataFloats + i]);
    EXPECT_EQ(hit_output[i + kDim], first[kMetadataFloats + i]);
  }

  // Every row in this batch is missing.
  const std::vector<uint64_t> all_missing_keys = {303, 404, 505};
  std::vector<float> all_missing_output(all_missing_keys.size() * kDim, -1.0F);
  std::vector<uint64_t> all_missing_positions(all_missing_keys.size(), 999);
  BaseKV::MissingPositionsOutput all_missing{
      all_missing_positions.data(), all_missing_positions.size(), 123};
  BaseKV::BatchGetFlatStats all_missing_stats;

  ASSERT_TRUE(engine->BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t>(all_missing_keys),
      all_missing_output.data(),
      all_missing_keys.size(),
      kStoredDim,
      kMetadataFloats,
      kDim,
      0,
      &all_missing,
      &all_missing_stats,
      false));
  EXPECT_EQ(all_missing.count, 3U);
  EXPECT_EQ(all_missing_stats.missing_rows, 3U);
  EXPECT_EQ(all_missing_positions[0], 0U);
  EXPECT_EQ(all_missing_positions[1], 1U);
  EXPECT_EQ(all_missing_positions[2], 2U);
  for (float value : all_missing_output) {
    EXPECT_FLOAT_EQ(value, 0.0F);
  }

  engine.reset();
  std::filesystem::remove_all(value_path);
}

namespace {

class MissingPositionsTestEngine {
public:
  explicit MissingPositionsTestEngine(int64_t dim = 16) : dim_(dim) {}
  static constexpr int64_t kMetadataFloats    = sizeof(int64_t) / sizeof(float);
  static constexpr uint64_t kPositionSentinel = 999;
  static constexpr float kValueSentinel       = -1234.0F;

  int64_t Dim() const { return dim_; }
  int64_t StoredDim() const { return kMetadataFloats + Dim(); }

  void SetUp() {
    previous_backend_ = base::PMMmapRegisterCenter::GetConfig().backend;
    base::PMMmapRegisterCenter::GetConfig().backend =
        base::PMMmapRegisterCenter::Backend::kAnonymousDram;
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    value_path_ =
        "/dev/shm/test_kv_missing_positions_" + std::to_string(getpid()) + "_" +
        KVEngineCartesianTest::Sanitize(info->name());
    std::filesystem::create_directories(value_path_);
    BaseKVConfig config;
    config.num_threads_ = 1;
    config.json_config_ = {
        {"engine_type", "KVEngineComposite"},
        {"capacity", 128},
        {"index", {{"type", "DRAM_PET_HASH"}}},
        {"value",
         {{"type", "DRAM_VALUE_STORE"},
          {"path", value_path_},
          {"default_value_size_hint", StoredDim() * sizeof(float)},
          {"dram_allocator",
           {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
            {"capacity_bytes", 64ULL << 20}}}}}};
    engine_ = CreateCompositeEngine(config);
    ASSERT_NE(engine_, nullptr);
    const std::vector<uint64_t> keys = {101, 202, 404};
    for (uint64_t key : keys) {
      std::vector<float> row(StoredDim(), 0.0F);
      const int64_t metadata = static_cast<int64_t>(key + 9000);
      std::memcpy(row.data(), &metadata, sizeof(metadata));
      for (int64_t col = 0; col < Dim(); ++col) {
        row[kMetadataFloats + col] = ExpectedValue(key, col);
      }
      engine_->Put(key,
                   std::string_view(reinterpret_cast<const char*>(row.data()),
                                    row.size() * sizeof(float)),
                   0);
    }
  }

  ~MissingPositionsTestEngine() {
    engine_.reset();
    if (!value_path_.empty())
      std::filesystem::remove_all(value_path_);
    base::PMMmapRegisterCenter::GetConfig().backend = previous_backend_;
  }

  // Key 404 deliberately has a zero embedding: zero values do not imply a miss.
  static float ExpectedValue(uint64_t key, int64_t col) {
    if (key == 101)
      return static_cast<float>(col + 1);
    if (key == 202)
      return static_cast<float>(100 + col);
    return 0.0F;
  }

  std::vector<float> ExpectedRows(
      const std::vector<uint64_t>& keys, int64_t offset, int64_t width) const {
    std::vector<float> expected;
    for (uint64_t key : keys) {
      for (int64_t col = 0; col < width; ++col) {
        expected.push_back(ExpectedValue(key, offset + col));
      }
    }
    return expected;
  }

  bool Read(const std::vector<uint64_t>& keys,
            float* values,
            BaseKV::MissingPositionsOutput* missing,
            BaseKV::BatchGetFlatStats* stats = nullptr,
            bool profile                     = false) {
    return engine_->BatchGetFlatRangeWithMissing(
        base::ConstArray<uint64_t>(keys),
        values,
        keys.size(),
        StoredDim(),
        kMetadataFloats,
        Dim(),
        0,
        missing,
        stats,
        profile);
  }

  int64_t dim_;
  std::unique_ptr<BaseKV> engine_;
  std::string value_path_;
  base::PMMmapRegisterCenter::Backend previous_backend_ =
      base::PMMmapRegisterCenter::GetConfig().backend;

  void DuplicateMissesRemainOrderedAndCompact() {
    const std::vector<uint64_t> keys = {909, 202, 808, 909, 101, 404, 808};
    for (bool profile : {false, true}) {
      SCOPED_TRACE(profile);
      std::vector<float> output(keys.size() * Dim() + 2, kValueSentinel);
      std::vector<uint64_t> positions(keys.size() + 2, kPositionSentinel);
      BaseKV::MissingPositionsOutput missing{
          positions.data() + 1, keys.size(), 77};
      BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
      ASSERT_TRUE(Read(keys, output.data() + 1, &missing, &stats, profile));
      ASSERT_EQ(missing.count, 4U);
      EXPECT_EQ(std::vector<uint64_t>(positions.begin() + 1,
                                      positions.begin() + 1 + missing.count),
                (std::vector<uint64_t>{0, 2, 3, 6}));
      // Only the valid prefix is specified; guards lie outside capacity.
      EXPECT_EQ(positions.front(), kPositionSentinel);
      EXPECT_EQ(positions.back(), kPositionSentinel);
      EXPECT_EQ(stats.missing_rows, 4U);
      EXPECT_EQ(stats.zero_fill_ns, 0U);
      if (!profile) {
        EXPECT_EQ(stats.index_lookup_ns, 0U);
        EXPECT_EQ(stats.row_copy_ns, 0U);
      }
      EXPECT_EQ(output.front(), kValueSentinel);
      EXPECT_EQ(output.back(), kValueSentinel);
      EXPECT_EQ(std::vector<float>(output.begin() + 1, output.end() - 1),
                ExpectedRows(keys, 0, Dim()));
    }
  }

  void MissingPositionsDoNotRequireStats() {
    const std::vector<uint64_t> keys = {808, 404, 808};
    for (bool profile : {false, true}) {
      SCOPED_TRACE(profile);
      std::vector<float> output(keys.size() * Dim(), kValueSentinel);
      std::vector<uint64_t> positions(keys.size(), kPositionSentinel);
      BaseKV::MissingPositionsOutput missing{
          positions.data(), positions.size(), 77};
      ASSERT_TRUE(Read(keys, output.data(), &missing, nullptr, profile));
      ASSERT_EQ(missing.count, 2U);
      EXPECT_EQ(std::vector<uint64_t>(
                    positions.begin(), positions.begin() + missing.count),
                (std::vector<uint64_t>{0, 2}));
      EXPECT_EQ(output, ExpectedRows(keys, 0, Dim()));
    }
  }

  void OptionalMissingMatchesLegacyForEveryHitPattern() {
    const std::vector<std::vector<uint64_t>> batches = {
        {202, 101, 202, 404}, {909, 808, 909}, {909, 202, 808, 101, 404}};
    for (const auto& keys : batches) {
      for (bool profile : {false, true}) {
        for (bool with_stats : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << "keys=" << ::testing::PrintToString(keys)
                       << " profile=" << profile << " stats=" << with_stats);
          std::vector<float> output(keys.size() * Dim(), kValueSentinel);
          std::vector<float> legacy(output);
          BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
          BaseKV::BatchGetFlatStats legacy_stats{77, 77, 77, 77};
          ASSERT_TRUE(Read(
              keys,
              output.data(),
              nullptr,
              with_stats ? &stats : nullptr,
              profile));
          ASSERT_TRUE(engine_->BatchGetFlatRange(
              base::ConstArray<uint64_t>(keys),
              legacy.data(),
              keys.size(),
              StoredDim(),
              kMetadataFloats,
              Dim(),
              0,
              with_stats ? &legacy_stats : nullptr,
              profile));
          EXPECT_EQ(output, ExpectedRows(keys, 0, Dim()));
          EXPECT_EQ(legacy, output);
          if (with_stats) {
            uint64_t expected_missing = 0;
            for (uint64_t key : keys)
              expected_missing += key == 808 || key == 909;
            EXPECT_EQ(stats.missing_rows, expected_missing);
            EXPECT_EQ(legacy_stats.missing_rows, expected_missing);
            EXPECT_EQ(stats.zero_fill_ns, 0U);
            EXPECT_EQ(legacy_stats.zero_fill_ns, 0U);
            if (!profile) {
              EXPECT_EQ(stats.index_lookup_ns, 0U);
              EXPECT_EQ(stats.row_copy_ns, 0U);
              EXPECT_EQ(legacy_stats.index_lookup_ns, 0U);
              EXPECT_EQ(legacy_stats.row_copy_ns, 0U);
            }
          }
        }
      }
    }
  }

  void ReusedOutputsResetCountAcrossBatchSizes() {
    std::vector<float> output(4 * Dim(), kValueSentinel);
    std::vector<uint64_t> positions(8, kPositionSentinel);
    BaseKV::MissingPositionsOutput missing{
        positions.data() + 1, positions.size() - 2, 77};
    BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
    const std::vector<std::vector<uint64_t>> batches = {
        {909, 808, 909, 808}, {101, 404}, {202, 909, 101}, {808}};
    const std::vector<std::vector<uint64_t>> expected_positions = {
        {0, 1, 2, 3}, {}, {1}, {0}};
    const std::vector<size_t> counts = {4, 0, 1, 1};
    for (size_t i = 0; i < batches.size(); ++i) {
      SCOPED_TRACE(i);
      const auto before = output;
      ASSERT_TRUE(Read(batches[i], output.data(), &missing, &stats));
      ASSERT_EQ(missing.count, counts[i]);
      EXPECT_EQ(stats.missing_rows, counts[i]);
      EXPECT_EQ(std::vector<uint64_t>(positions.begin() + 1,
                                      positions.begin() + 1 + missing.count),
                expected_positions[i]);
      EXPECT_EQ(positions.front(), kPositionSentinel);
      EXPECT_EQ(positions.back(), kPositionSentinel);
      const size_t written = batches[i].size() * Dim();
      EXPECT_EQ(std::vector<float>(output.begin(), output.begin() + written),
                ExpectedRows(batches[i], 0, Dim()));
      EXPECT_EQ(std::vector<float>(output.begin() + written, output.end()),
                std::vector<float>(before.begin() + written, before.end()));
    }
  }

  void InvalidMissingBuffersRejectBeforeWritingValues() {
    const std::vector<std::vector<uint64_t>> batches = {{101, 202}, {909, 808}};
    for (const auto& keys : batches) {
      for (bool null_positions : {false, true}) {
        SCOPED_TRACE(null_positions);
        std::vector<float> output(keys.size() * Dim(), kValueSentinel);
        std::vector<uint64_t> positions(keys.size(), kPositionSentinel);
        BaseKV::MissingPositionsOutput missing{
            null_positions ? nullptr : positions.data(),
            null_positions ? keys.size() : keys.size() - 1,
            77};
        EXPECT_FALSE(Read(keys, output.data(), &missing));
        EXPECT_EQ(missing.count, 0U);
        EXPECT_EQ(output, std::vector<float>(output.size(), kValueSentinel));
        EXPECT_EQ(positions,
                  std::vector<uint64_t>(positions.size(), kPositionSentinel));
      }
    }
  }

  void InvalidRangeArgumentsMatchLegacyRejection() {
    struct InvalidArgs {
      const char* name;
      int64_t rows, row_dim, offset, width;
      bool null_values = false;
    };
    const std::vector<InvalidArgs> cases = {
        {"null values", 2, StoredDim(), kMetadataFloats, Dim(), true},
        {"negative rows", -1, StoredDim(), kMetadataFloats, Dim()},
        {"key count mismatch", 1, StoredDim(), kMetadataFloats, Dim()},
        {"zero row dimension", 2, 0, 0, 1},
        {"negative row dimension", 2, -1, 0, 1},
        {"negative offset", 2, StoredDim(), -1, Dim()},
        {"zero slice dimension", 2, StoredDim(), kMetadataFloats, 0},
        {"negative slice dimension", 2, StoredDim(), kMetadataFloats, -1},
        {"offset past row", 2, StoredDim(), StoredDim() + 1, 1},
        {"offset at row end", 2, StoredDim(), StoredDim(), 1},
        {"slice past row", 2, StoredDim(), kMetadataFloats, Dim() + 1},
        {"stored size mismatch", 2, StoredDim() + 1, kMetadataFloats, Dim()}};
    const std::vector<uint64_t> keys = {101, 909};
    for (const auto& args : cases) {
      SCOPED_TRACE(args.name);
      std::vector<float> output(keys.size() * StoredDim(), kValueSentinel);
      std::vector<uint64_t> positions(keys.size(), kPositionSentinel);
      BaseKV::MissingPositionsOutput missing{
          positions.data(), positions.size(), 77};
      float* values = args.null_values ? nullptr : output.data();
      EXPECT_FALSE(engine_->BatchGetFlatRangeWithMissing(
          base::ConstArray<uint64_t>(keys),
          values,
          args.rows,
          args.row_dim,
          args.offset,
          args.width,
          0,
          &missing));
      EXPECT_EQ(missing.count, 0U);
      EXPECT_FALSE(engine_->BatchGetFlatRange(
          base::ConstArray<uint64_t>(keys),
          values,
          args.rows,
          args.row_dim,
          args.offset,
          args.width,
          0));
      EXPECT_EQ(output, std::vector<float>(output.size(), kValueSentinel));
      EXPECT_EQ(positions,
                std::vector<uint64_t>(positions.size(), kPositionSentinel));
    }
  }

  void InteriorAndLastColumnSlicesUseCompactStride() {
    const std::vector<uint64_t> keys = {202, 909, 101};
    for (int64_t start : {int64_t{1}, Dim() - 1}) {
      const int64_t width = Dim() - start;
      SCOPED_TRACE(start);
      std::vector<float> output(keys.size() * width + 2, kValueSentinel);
      std::vector<uint64_t> positions(keys.size(), kPositionSentinel);
      BaseKV::MissingPositionsOutput missing{
          positions.data(), positions.size(), 77};
      ASSERT_TRUE(engine_->BatchGetFlatRangeWithMissing(
          base::ConstArray<uint64_t>(keys),
          output.data() + 1,
          keys.size(),
          StoredDim(),
          kMetadataFloats + start,
          width,
          0,
          &missing));
      ASSERT_EQ(missing.count, 1U);
      EXPECT_EQ(positions[0], 1U);
      EXPECT_EQ(output.front(), kValueSentinel);
      EXPECT_EQ(output.back(), kValueSentinel);
      EXPECT_EQ(std::vector<float>(output.begin() + 1, output.end() - 1),
                ExpectedRows(keys, start, width));
    }
  }

  void EmptyBatchSucceedsBeforeAndAfterLookup() {
    // A fresh thread isolates the implementation's thread_local handle buffer.
    bool cold_result     = false;
    bool warm_result     = false;
    bool nonempty_result = false;
    float output         = kValueSentinel;
    BaseKV::MissingPositionsOutput missing{nullptr, 0, 77};
    BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
    size_t cold_count = 77;
    BaseKV::BatchGetFlatStats cold_stats;
    std::thread worker([&] {
      cold_result = Read({}, &output, &missing, &stats);
      cold_count  = missing.count;
      cold_stats  = stats;
      std::vector<float> nonempty(Dim());
      nonempty_result = Read({101}, nonempty.data(), nullptr);
      missing.count   = 77;
      stats           = {77, 77, 77, 77};
      warm_result     = Read({}, &output, &missing, &stats);
    });
    worker.join();
    ASSERT_TRUE(nonempty_result);
    ::testing::Test::RecordProperty(
        "empty_cold_result", cold_result ? "true" : "false");
    ::testing::Test::RecordProperty(
        "empty_warm_result", warm_result ? "true" : "false");
    // Empty batches must succeed regardless of prior queries on this thread.
    EXPECT_EQ(output, kValueSentinel);
    EXPECT_EQ(cold_count, 0U);
    EXPECT_EQ(cold_stats.missing_rows, 0U);
    EXPECT_EQ(cold_stats.index_lookup_ns, 0U);
    EXPECT_EQ(cold_stats.zero_fill_ns, 0U);
    EXPECT_EQ(cold_stats.row_copy_ns, 0U);
    EXPECT_EQ(missing.count, 0U);
    EXPECT_EQ(stats.missing_rows, 0U);
    EXPECT_EQ(stats.index_lookup_ns, 0U);
    EXPECT_EQ(stats.zero_fill_ns, 0U);
    EXPECT_EQ(stats.row_copy_ns, 0U);
    EXPECT_TRUE(cold_result);
    EXPECT_TRUE(warm_result);
  }
};

} // namespace

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsAllHit) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  const std::vector<uint64_t> keys = {202, 404, 101};
  std::vector<float> output(keys.size() * test.Dim(), test.kValueSentinel);
  std::vector<uint64_t> positions(keys.size(), test.kPositionSentinel);
  BaseKV::MissingPositionsOutput missing{
      positions.data(), positions.size(), 77};
  BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
  ASSERT_TRUE(test.Read(keys, output.data(), &missing, &stats));
  EXPECT_EQ(missing.count, 0U);
  EXPECT_EQ(stats.missing_rows, 0U);
  EXPECT_EQ(output, test.ExpectedRows(keys, 0, test.Dim()));
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsAllMiss) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  const std::vector<uint64_t> keys = {303, 505, 606};
  std::vector<float> output(keys.size() * test.Dim(), test.kValueSentinel);
  std::vector<uint64_t> positions(keys.size(), test.kPositionSentinel);
  BaseKV::MissingPositionsOutput missing{
      positions.data(), positions.size(), 77};
  BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
  ASSERT_TRUE(test.Read(keys, output.data(), &missing, &stats));
  EXPECT_EQ(missing.count, 3U);
  EXPECT_EQ(stats.missing_rows, 3U);
  EXPECT_EQ(positions, (std::vector<uint64_t>{0, 1, 2}));
  EXPECT_EQ(output, std::vector<float>(output.size(), 0.0F));
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsDuplicateKeys) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  const std::vector<uint64_t> keys = {101, 303, 303, 202};
  std::vector<float> output(keys.size() * test.Dim(), test.kValueSentinel);
  std::vector<uint64_t> positions(keys.size(), test.kPositionSentinel);
  BaseKV::MissingPositionsOutput missing{
      positions.data(), positions.size(), 77};
  BaseKV::BatchGetFlatStats stats{77, 77, 77, 77};
  ASSERT_TRUE(test.Read(keys, output.data(), &missing, &stats));
  ASSERT_EQ(missing.count, 2U);
  EXPECT_EQ(stats.missing_rows, 2U);
  EXPECT_EQ(std::vector<uint64_t>(
                positions.begin(), positions.begin() + missing.count),
            (std::vector<uint64_t>{1, 2}));
  EXPECT_EQ(output, test.ExpectedRows(keys, 0, test.Dim()));
  test.DuplicateMissesRemainOrderedAndCompact();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsInsufficientCapacity) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  const std::vector<uint64_t> keys = {202, 303, 101};
  std::vector<float> output(keys.size() * test.Dim(), test.kValueSentinel);
  std::vector<uint64_t> positions(2, test.kPositionSentinel);
  BaseKV::MissingPositionsOutput missing{
      positions.data(), positions.size(), 77};
  EXPECT_FALSE(test.Read(keys, output.data(), &missing));
  EXPECT_EQ(missing.count, 0U);
  EXPECT_EQ(positions, std::vector<uint64_t>(2, test.kPositionSentinel));
  EXPECT_EQ(output, std::vector<float>(output.size(), test.kValueSentinel));
  missing = {nullptr, keys.size(), 77};
  EXPECT_FALSE(test.Read(keys, output.data(), &missing));
  EXPECT_EQ(missing.count, 0U);
  EXPECT_EQ(output, std::vector<float>(output.size(), test.kValueSentinel));
  test.InvalidMissingBuffersRejectBeforeWritingValues();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsOptionalOutput) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.OptionalMissingMatchesLegacyForEveryHitPattern();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsWithoutProfiling) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.DuplicateMissesRemainOrderedAndCompact();
  test.MissingPositionsDoNotRequireStats();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsNonPowerOfTwoWidth) {
  MissingPositionsTestEngine test(15);
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.DuplicateMissesRemainOrderedAndCompact();
  test.InteriorAndLastColumnSlicesUseCompactStride();
}

TEST(KVEngineFlatReadTest, DramRowsOriginalFlatRangeRemainsCompatible) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.OptionalMissingMatchesLegacyForEveryHitPattern();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsResetAcrossQueries) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.ReusedOutputsResetCountAcrossBatchSizes();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsInvalidRanges) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.InvalidRangeArgumentsMatchLegacyRejection();
}

TEST(KVEngineFlatReadTest, DramRowsMissingPositionsEmptyBatchColdAndWarm) {
  MissingPositionsTestEngine test;
  test.SetUp();
  ASSERT_NE(test.engine_, nullptr);
  test.EmptyBatchSucceedsBeforeAndAfterLookup();
}

TEST(KVEngineCompositeBatchPutTest,
     SsdExtendibleHashBatchPutUpdatesValuesAndRetiresHandles) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;

  const std::string test_dir =
      "/tmp/test_kv_engine_ssd_batchput_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig cfg;
  cfg.num_threads_ = 4;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 4096},
      {"index",
       {{"type", "SSD_EXTENDIBLE_HASH"},
        {"path", test_dir + "/index_pages.db"},
        {"io",
         {{"type", "IOURING"},
          {"queue_depth", 512},
          {"base_offset_bytes", 0}}}}},
      {"value",
       {{"type", "SSD_VALUE_STORE"},
        {"default_value_size_hint", 128},
        {"path", test_dir + "/value_pages.db"},
        {"ssd_allocator",
         {{"type", "SSD_SLAB"},
          {"capacity_bytes", 128 * 1024 * 1024},
          {"size_classes", {128, 256, 512, 1024, 4096}},
          {"io",
           {{"type", "IOURING"},
            {"queue_depth", 512},
            {"base_offset_bytes", 4096}}}}}}}};

  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(cfg);
  ASSERT_NE(engine, nullptr);

  constexpr size_t kKeys      = 256;
  constexpr int kFloatsPerRow = 32;
  constexpr int kRounds       = 8;
  std::vector<uint64_t> keys(kKeys);
  for (size_t i = 0; i < kKeys; ++i)
    keys[i] = 5000 + i;

  auto make_rows = [&](int round, std::vector<std::vector<float>>& storage) {
    storage.assign(kKeys, std::vector<float>(kFloatsPerRow, 0.0f));
    for (size_t i = 0; i < kKeys; ++i)
      for (int j = 0; j < kFloatsPerRow; ++j)
        storage[i][j] = static_cast<float>(round * 100000 + i * 100 + j);
  };

  for (int round = 0; round < kRounds; ++round) {
    std::vector<std::vector<float>> storage;
    make_rows(round, storage);
    std::vector<base::ConstArray<float>> rows;
    rows.reserve(kKeys);
    for (const auto& row : storage)
      rows.emplace_back(row.data(), static_cast<int>(row.size()));

    // Every round overwrites all keys through BatchPut, which reaches the
    // index through CCEH::BatchPutWithOld and retires the replaced handles.
    engine->BatchPut(
        base::ConstArray<uint64_t>(keys.data(), keys.size()), &rows, 0);

    std::vector<base::ConstArray<float>> out;
    engine->BatchGet(
        base::ConstArray<uint64_t>(keys.data(), keys.size()), &out, 0);
    ASSERT_EQ(out.size(), kKeys);
    for (size_t i = 0; i < kKeys; ++i) {
      ASSERT_EQ(out[i].Size(), kFloatsPerRow) << "key=" << keys[i];
      for (int j = 0; j < kFloatsPerRow; ++j)
        ASSERT_FLOAT_EQ(out[i][j], storage[i][j])
            << "round=" << round << " key=" << keys[i] << " idx=" << j;
    }
  }

  EXPECT_EQ(engine->ActiveKeyCount(), static_cast<uint64_t>(kKeys));

  engine.reset();
  std::filesystem::remove_all(test_dir);
}

TEST(KVEngineCompositeBatchPutTest,
     SsdExtendibleHashBatchDeleteRemovesRowsAndFreesValueSlots) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;

  const std::string test_dir =
      "/tmp/test_kv_engine_ssd_delete_" + std::to_string(getpid());
  std::filesystem::remove_all(test_dir);
  std::filesystem::create_directories(test_dir);

  BaseKVConfig cfg;
  cfg.num_threads_ = 2;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 4096},
      {"index",
       {{"type", "SSD_EXTENDIBLE_HASH"},
        {"path", test_dir + "/index_pages.db"},
        {"io",
         {{"type", "IOURING"},
          {"queue_depth", 512},
          {"base_offset_bytes", 0}}}}},
      {"value",
       {{"type", "SSD_VALUE_STORE"},
        {"default_value_size_hint", 64},
        {"path", test_dir + "/value_pages.db"},
        {"ssd_allocator",
         {{"type", "SSD_BUDDY"},
          {"capacity_bytes", 128 * 32},
          {"min_block_size", 128},
          {"max_block_size", 128},
          {"io",
           {{"type", "IOURING"},
            {"queue_depth", 512},
            {"base_offset_bytes", 4096}}}}}}}};

  std::unique_ptr<BaseKV> engine = CreateCompositeEngine(cfg);
  ASSERT_NE(engine, nullptr);

  constexpr size_t kKeys      = 16;
  constexpr int kFloatsPerRow = 16;
  auto make_row               = [](float base) {
    std::vector<float> row(kFloatsPerRow);
    for (int i = 0; i < kFloatsPerRow; ++i)
      row[i] = base + static_cast<float>(i);
    return row;
  };

  std::vector<uint64_t> keys(kKeys);
  for (size_t i = 0; i < kKeys; ++i) {
    keys[i]        = 7000 + i;
    const auto row = make_row(static_cast<float>(i * 100));
    engine->Put(keys[i],
                std::string_view(reinterpret_cast<const char*>(row.data()),
                                 row.size() * sizeof(float)),
                0);
  }
  EXPECT_EQ(engine->ActiveKeyCount(), static_cast<uint64_t>(kKeys));
  EXPECT_NE(engine->ExtraResultFields().find(" ssd_live_allocs=16 "),
            std::string::npos)
      << engine->ExtraResultFields();

  EXPECT_EQ(engine->BatchDelete(
                base::ConstArray<uint64_t>(keys.data(), keys.size()), 0),
            static_cast<uint64_t>(kKeys));
  EXPECT_EQ(engine->ActiveKeyCount(), 0u);
  for (uint64_t key : keys)
    EXPECT_FALSE(engine->Exists(key, 0)) << "key=" << key;
  EXPECT_NE(engine->ExtraResultFields().find(" ssd_live_allocs=0 "),
            std::string::npos)
      << engine->ExtraResultFields();

  // The freed value slots must be reusable: the buddy pool only holds 31
  // slots of this size, so filling it again would fail if slots leaked.
  for (size_t i = 0; i < kKeys; ++i) {
    const auto row = make_row(static_cast<float>(i * 100 + 50));
    engine->Put(keys[i],
                std::string_view(reinterpret_cast<const char*>(row.data()),
                                 row.size() * sizeof(float)),
                0);
  }
  EXPECT_EQ(engine->ActiveKeyCount(), static_cast<uint64_t>(kKeys));
  EXPECT_NE(engine->ExtraResultFields().find(" ssd_live_allocs=16 "),
            std::string::npos)
      << engine->ExtraResultFields();
  std::vector<base::ConstArray<float>> out;
  engine->BatchGet(
      base::ConstArray<uint64_t>(keys.data(), keys.size()), &out, 0);
  ASSERT_EQ(out.size(), kKeys);
  for (size_t i = 0; i < kKeys; ++i) {
    ASSERT_EQ(out[i].Size(), kFloatsPerRow);
    for (int j = 0; j < kFloatsPerRow; ++j)
      EXPECT_FLOAT_EQ(out[i][j], static_cast<float>(i * 100 + 50 + j));
  }

  engine.reset();
  std::filesystem::remove_all(test_dir);
}

TEST(DramValueStoreRegressionTest, DirectPtrNoneReturnsNull) {
  BaseKVConfig config;
  config.json_config_ = {
      {"path", "/tmp/recstore_direct_ptr_none"},
      {"capacity", 16},
      {"value_size", 16},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", "/tmp/recstore_direct_ptr_none"},
        {"default_value_size_hint", 16},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 1 << 20}}}}},
  };
  DramValueStore store(config);
  EXPECT_EQ(store.DirectPtr(kValueHandleNone), nullptr);
}

TEST(KVEngineCompositeRegressionTest, BatchPutMismatchThrowsInvalidArgument) {
  BaseKVConfig cfg;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 64},
      {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}, {"initial_capacity", 64}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", "/tmp/recstore_reg_batchput"},
        {"default_value_size_hint", 16},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 1 << 20}}}}}};
  auto engine = CreateCompositeEngine(cfg);
  const std::vector<uint64_t> keys{1, 2};
  std::vector<base::ConstArray<float>> values;
  EXPECT_THROW(engine->BatchPut(base::ConstArray<uint64_t>(keys), &values, 0),
               std::invalid_argument);
}

TEST(KVEngineCompositeRegressionTest, BulkLoadDeduplicatesKeepingLastValue) {
  BaseKVConfig cfg;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 64},
      {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}, {"initial_capacity", 64}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", "/tmp/recstore_reg_bulkload"},
        {"default_value_size_hint", 4 * sizeof(float)},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 64 << 20}}}}}};
  auto engine = CreateCompositeEngine(cfg);
  const std::vector<uint64_t> keys{10, 20, 10};
  const std::vector<float> values{
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      2.0f,
      2.0f,
      2.0f,
      2.0f,
      3.0f,
      3.0f,
      3.0f,
      3.0f,
  };
  engine->BulkLoad(base::ConstArray<uint64_t>(keys), values.data());
  std::string out;
  engine->Get(10, out, 0);
  ASSERT_EQ(out.size(), 4 * sizeof(float));
  const float* row = reinterpret_cast<const float*>(out.data());
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(row[i], 3.0f);
  }
  EXPECT_EQ(engine->ActiveKeyCount(), 2u);
}

TEST(KVEngineCompositeRegressionTest, TrackKeyAcceptsHighTid) {
  BaseKVConfig cfg;
  cfg.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 64},
      {"num_threads", 2},
      {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}, {"initial_capacity", 64}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", "/tmp/recstore_reg_hightid"},
        {"default_value_size_hint", 4 * sizeof(float)},
        {"dram_allocator",
         {{"type", "R2_SLAB"}, {"capacity_bytes", 64 << 20}}}}}};
  auto engine = CreateCompositeEngine(cfg);
  const std::array<float, 4> row{1.0f, 2.0f, 3.0f, 4.0f};
  engine->Put(
      77,
      std::string_view(reinterpret_cast<const char*>(row.data()), sizeof(row)),
      64);
  EXPECT_EQ(engine->ActiveKeyCount(), 1u);
}
