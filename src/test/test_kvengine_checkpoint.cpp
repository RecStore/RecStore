#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include "memory/shm_file.h"
#include "storage/io_backend/force_link.h"
#include "storage/kv_engine/engine_composite.h"
#include "test_io_uring_helper.h"

namespace {

// Holds the first value read of a checkpoint until a concurrent Put lands, so
// the test can tell whether commits wait for the whole dump.
class BlockingDramValueStore : public DramValueStore {
public:
  using DramValueStore::DramValueStore;

  void ReadValue(uint64_t handle, std::string& value) override {
    WaitOnce();
    DramValueStore::ReadValue(handle, value);
  }

  void BatchRead(const std::vector<uint64_t>& handles,
                 std::vector<ReadResult>& out_results) override {
    WaitOnce();
    ValueStore::BatchRead(handles, out_results);
  }

  void BlockNextRead() { block_next_.store(true); }

  void WaitForRead() {
    while (!read_entered_.load())
      std::this_thread::yield();
  }

  void NotifyPutDone() {
    {
      std::lock_guard<std::mutex> lock(wait_mu_);
      put_done_.store(true);
    }
    cv_.notify_all();
  }

  bool PutLandedDuringRead() const { return put_landed_during_read_.load(); }

private:
  void WaitOnce() {
    if (block_next_.exchange(false)) {
      read_entered_.store(true);
      std::unique_lock<std::mutex> lock(wait_mu_);
      cv_.wait_for(lock, std::chrono::seconds(2), [this] {
        return put_done_.load();
      });
      put_landed_during_read_.store(put_done_.load());
    }
  }

  std::atomic<bool> block_next_{false};
  std::atomic<bool> read_entered_{false};
  std::atomic<bool> put_done_{false};
  std::atomic<bool> put_landed_during_read_{false};
  std::mutex wait_mu_;
  std::condition_variable cv_;
};

class KVEngineCheckpointTest : public ::testing::Test {
protected:
  void SetUp() override {
    ForceLinkIOBackends();
    root_ = std::filesystem::temp_directory_path() /
            ("recstore-kv-checkpoint-" + std::to_string(getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);

    base::PMMmapRegisterCenter::GetConfig().backend =
        base::PMMmapRegisterCenter::Backend::kAnonymousDram;
    base::PMMmapRegisterCenter::GetConfig().numa_id = 0;
  }

  void TearDown() override { std::filesystem::remove_all(root_); }

  std::unique_ptr<KVEngineComposite>
  MakeEngine(const std::string& name,
             const std::string& index_type = "DRAM_UNORDERED_MAP",
             size_t capacity               = 1024,
             size_t allocator_bytes        = 1024 * 1024) {
    const std::filesystem::path value_path = root_ / name / "value";
    std::filesystem::create_directories(value_path.parent_path());

    BaseKVConfig config;
    config.num_threads_ = 2;
    config.json_config_ = {
        {"engine_type", "KVEngineComposite"},
        {"capacity", capacity},
        {"index", {{"type", index_type}}},
        {"value",
         {{"type", "DRAM_VALUE_STORE"},
          {"path", value_path.string()},
          {"default_value_size_hint", 4 * sizeof(float)},
          {"dram_allocator",
           {{"type", "PERSIST_LOOP_SLAB"},
            {"capacity_bytes", allocator_bytes}}}}}};
    return std::make_unique<KVEngineComposite>(config);
  }

  std::unique_ptr<KVEngineComposite>
  MakeSsdEngine(const std::string& name, size_t capacity, size_t value_size) {
    const std::filesystem::path dir = root_ / name;
    std::filesystem::create_directories(dir);
    BaseKVConfig config;
    config.num_threads_ = 2;
    config.json_config_ = {
        {"engine_type", "KVEngineComposite"},
        {"capacity", capacity},
        {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
        {"value",
         {{"type", "SSD_VALUE_STORE"},
          {"path", (dir / "value_pages.db").string()},
          {"default_value_size_hint", value_size},
          {"ssd_allocator",
           {{"type", "SSD_SLAB"},
            {"capacity_bytes", 128ULL << 20},
            {"size_classes", {128, 256, 512, 1024, 4096}},
            {"io",
             {{"type", "IOURING"},
              {"queue_depth", 64},
              {"base_offset_bytes", 4096}}}}}}}};
    return std::make_unique<KVEngineComposite>(config);
  }

  template <size_t N>
  static std::string FloatBytes(const std::array<float, N>& values) {
    return std::string(reinterpret_cast<const char*>(values.data()),
                       values.size() * sizeof(float));
  }

  std::filesystem::path root_;
};

TEST_F(KVEngineCheckpointTest, RoundTripsParameterAndRowWiseAccumulator) {
  constexpr uint64_t parameter_key   = 42;
  constexpr uint64_t batch_key       = 43;
  constexpr uint64_t accumulator_key = (1ULL << 56) | parameter_key;
  const std::string metadata =
      R"({"run_id":"hstu-test","step":10,"shard_id":0})";
  const std::string parameter =
      FloatBytes(std::array<float, 4>{1.0f, -2.0f, 3.5f, 4.0f});
  const std::array<float, 4> batch_parameter = {5.0f, 6.0f, 7.0f, 8.0f};
  const std::string accumulator = FloatBytes(std::array<float, 1>{12.5f});
  const std::filesystem::path checkpoint = root_ / "sparse.ckpt";

  auto source                           = MakeEngine("source");
  const std::vector<uint64_t> bulk_keys = {parameter_key};
  source->BulkLoad(base::ConstArray<uint64_t>(bulk_keys), parameter.data());
  const std::vector<uint64_t> batch_keys            = {batch_key};
  std::vector<base::ConstArray<float>> batch_values = {
      base::ConstArray<float>(batch_parameter.data(), batch_parameter.size())};
  source->BatchPut(base::ConstArray<uint64_t>(batch_keys), &batch_values, 0);
  source->Put(accumulator_key, accumulator, 0);
  ASSERT_EQ(source->CheckpointRecordCount(), 3);
  ASSERT_TRUE(source->SaveCheckpoint(checkpoint.string(), metadata));
  EXPECT_FALSE(std::filesystem::exists(checkpoint.string() + ".tmp"));

  // Loading cannot silently merge a checkpoint into live sparse state.
  EXPECT_FALSE(source->LoadCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(source->CheckpointRecordCount(), 3);
  source.reset();

  auto restored = MakeEngine("restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(restored->CheckpointRecordCount(), 3);

  std::string actual;
  restored->Get(parameter_key, actual, 0);
  EXPECT_EQ(actual, parameter);
  restored->Get(batch_key, actual, 0);
  EXPECT_EQ(actual, FloatBytes(batch_parameter));
  restored->Get(accumulator_key, actual, 0);
  EXPECT_EQ(actual, accumulator);
}

TEST_F(KVEngineCheckpointTest, RoundTripsConcurrentWriterKeys) {
  constexpr uint64_t keys_per_thread = 100;
  const std::string metadata         = R"({"run_id":"concurrent-writers"})";
  const std::string value            = FloatBytes(std::array<float, 1>{3.5f});
  const std::filesystem::path checkpoint = root_ / "concurrent.ckpt";
  auto source                            = MakeEngine("concurrent-source");

  std::vector<std::thread> writers;
  for (unsigned tid = 0; tid < 2; ++tid) {
    writers.emplace_back([&, tid]() {
      for (uint64_t i = 0; i < keys_per_thread; ++i) {
        source->Put(tid * keys_per_thread + i, value, tid);
      }
    });
  }
  for (auto& writer : writers) {
    writer.join();
  }

  ASSERT_EQ(source->CheckpointRecordCount(), 2 * keys_per_thread);
  ASSERT_TRUE(source->SaveCheckpoint(checkpoint.string(), metadata));
  source.reset();

  auto restored = MakeEngine("concurrent-restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(restored->CheckpointRecordCount(), 2 * keys_per_thread);
  std::string actual;
  restored->Get(0, actual, 0);
  EXPECT_EQ(actual, value);
  restored->Get(2 * keys_per_thread - 1, actual, 1);
  EXPECT_EQ(actual, value);
}

TEST_F(KVEngineCheckpointTest, RoundTripsOverwriteDeleteAndReinsert) {
  for (const std::string index : {"DRAM_UNORDERED_MAP", "DRAM_PET_HASH"}) {
    SCOPED_TRACE(index);
    auto source                       = MakeEngine(index + "-overwrite", index);
    const std::array<float, 4> first  = {1, 1, 1, 1};
    const std::array<float, 4> second = {2, 2, 2, 2};
    const std::array<float, 4> last   = {3, 3, 3, 3};
    for (uint64_t key : {10, 20, 30}) {
      source->Put(key, FloatBytes(first), 0);
      source->Put(key, FloatBytes(second), 1);
    }
    const std::vector<uint64_t> batch_keys = {20, 30, 40};
    std::vector<base::ConstArray<float>> batch_values(
        batch_keys.size(), base::ConstArray<float>(last.data(), last.size()));
    source->BatchPut(base::ConstArray<uint64_t>(batch_keys), &batch_values, 1);
    const std::vector<uint64_t> deleted = {10, 20, 999};
    ASSERT_EQ(source->BatchDelete(base::ConstArray<uint64_t>(deleted), 0), 2);
    ASSERT_EQ(source->CheckpointRecordCount(), 2);
    source->Put(10, FloatBytes(first), 1);
    const std::vector<uint64_t> duplicate_keys            = {20, 20};
    std::vector<base::ConstArray<float>> duplicate_values = {
        base::ConstArray<float>(second.data(), second.size()),
        base::ConstArray<float>(last.data(), last.size())};
    source->BatchPut(
        base::ConstArray<uint64_t>(duplicate_keys), &duplicate_values, 0);
    ASSERT_EQ(source->CheckpointRecordCount(), 4);
    const auto checkpoint = root_ / (index + "-overwrite.ckpt");
    ASSERT_TRUE(source->SaveCheckpoint(checkpoint.string(), index));
    source.reset();
    auto restored = MakeEngine(index + "-restored", index);
    ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), index));
    ASSERT_EQ(restored->CheckpointRecordCount(), 4);
    std::string value;
    restored->Get(10, value, 0);
    EXPECT_EQ(value, FloatBytes(first));
    for (uint64_t key : {20, 30, 40}) {
      restored->Get(key, value, 0);
      EXPECT_EQ(value, FloatBytes(last));
    }
    restored->Get(999, value, 0);
    EXPECT_TRUE(value.empty());
  }
}

TEST_F(KVEngineCheckpointTest, SnapshotsConcurrentPetHashWriters) {
  auto source               = MakeEngine("pet-concurrent", "DRAM_PET_HASH");
  const std::string initial = FloatBytes(std::array<float, 4>{1, 1, 1, 1});
  const std::array<std::string, 2> updates = {
      FloatBytes(std::array<float, 4>{2, 2, 2, 2}),
      FloatBytes(std::array<float, 4>{3, 3, 3, 3})};
  for (uint64_t key = 0; key < 64; ++key)
    source->Put(key, initial, 0);
  std::atomic<unsigned> ready{0};
  std::atomic<bool> start{false};
  std::vector<std::thread> writers;
  for (unsigned tid = 0; tid < 2; ++tid) {
    writers.emplace_back([&, tid] {
      ready.fetch_add(1);
      while (!start.load())
        std::this_thread::yield();
      for (unsigned round = 0; round < 100; ++round) {
        for (uint64_t key = 0; key < 128; ++key) {
          source->Put(key, updates[tid], tid);
        }
      }
    });
  }
  while (ready.load() != 2)
    std::this_thread::yield();
  start.store(true);
  std::vector<std::filesystem::path> checkpoints;
  bool saved = true;
  for (int i = 0; i < 3; ++i) {
    checkpoints.push_back(
        root_ / ("concurrent-" + std::to_string(i) + ".ckpt"));
    saved &= source->SaveCheckpoint(checkpoints.back().string(), "concurrent");
  }
  for (auto& writer : writers)
    writer.join();
  ASSERT_TRUE(saved);
  ASSERT_EQ(source->CheckpointRecordCount(), 128);
  checkpoints.push_back(root_ / "concurrent-final.ckpt");
  ASSERT_TRUE(
      source->SaveCheckpoint(checkpoints.back().string(), "concurrent"));
  source.reset();
  for (size_t i = 0; i < checkpoints.size(); ++i) {
    auto restored =
        MakeEngine("snapshot-" + std::to_string(i), "DRAM_PET_HASH");
    ASSERT_TRUE(
        restored->LoadCheckpoint(checkpoints[i].string(), "concurrent"));
    EXPECT_GE(restored->CheckpointRecordCount(), 64);
    EXPECT_LE(restored->CheckpointRecordCount(), 128);
    for (uint64_t key = 0; key < 128; ++key) {
      std::string value;
      restored->Get(key, value, 0);
      if (key < 64 || i + 1 == checkpoints.size())
        EXPECT_FALSE(value.empty());
      EXPECT_TRUE(value.empty() || value == initial || value == updates[0] ||
                  value == updates[1]);
    }
  }
}

TEST_F(KVEngineCheckpointTest, DumpKeepsCommitsOffTheLockAndStaysPointInTime) {
  const std::filesystem::path value_path = root_ / "deferred" / "value";
  std::filesystem::create_directories(value_path.parent_path());
  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path.string()},
        {"default_value_size_hint", 4 * sizeof(float)},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 1024}}}}}};

  auto store = std::make_unique<BlockingDramValueStore>(config);
  BlockingDramValueStore* store_ptr = store.get();
  auto source                       = std::make_unique<KVEngineComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/4 * sizeof(float));

  const std::string initial = FloatBytes(std::array<float, 4>{1, 1, 1, 1});
  const std::string updated = FloatBytes(std::array<float, 4>{2, 2, 2, 2});
  for (uint64_t key = 0; key < 8; ++key)
    source->Put(key, initial, 0);

  const std::filesystem::path checkpoint = root_ / "deferred.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(source->SaveCheckpoint(checkpoint.string(), "deferred"));
  });
  store_ptr->WaitForRead();
  // Both land after the key snapshot: the dump must not wait for them, and
  // key 0 must still be written with the value from the snapshot instant.
  source->Put(0, updated, 0);
  source->Put(100, updated, 0);
  // The SGD fast path rewrites rows in place; during a dump it must publish a
  // new row instead so the snapshot handle keeps the old bytes.
  const uint64_t sgd_key           = 1;
  const std::array<float, 4> grads = {10, 10, 10, 10};
  ASSERT_TRUE(source->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(&sgd_key, 1), grads.data(), 1, 4, 0.5f, 0, 0));
  const uint64_t range_key = 2;
  ASSERT_TRUE(source->ApplySgdUpdateFlatRange(
      base::ConstArray<uint64_t>(&range_key, 1),
      grads.data(),
      1,
      4,
      0,
      4,
      0.5f,
      0));
  store_ptr->NotifyPutDone();
  dump.join();

  ASSERT_TRUE(saved.load());
  EXPECT_TRUE(store_ptr->PutLandedDuringRead());
  std::string live;
  source->Get(1, live, 0);
  EXPECT_NE(live, initial);
  source->Get(2, live, 0);
  EXPECT_NE(live, initial);
  source.reset();

  auto restored = MakeEngine("deferred-restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), "deferred"));
  EXPECT_EQ(restored->CheckpointRecordCount(), 8);
  std::string actual;
  restored->Get(0, actual, 0);
  EXPECT_EQ(actual, initial);
  restored->Get(1, actual, 0);
  EXPECT_EQ(actual, initial);
  restored->Get(2, actual, 0);
  EXPECT_EQ(actual, initial);
  restored->Get(100, actual, 0);
  EXPECT_TRUE(actual.empty());
}

TEST_F(KVEngineCheckpointTest, DumpAccumulatesRepeatedSgdKeysInOneBatch) {
  const std::filesystem::path value_path = root_ / "repeated" / "value";
  std::filesystem::create_directories(value_path.parent_path());
  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path.string()},
        {"default_value_size_hint", 4 * sizeof(float)},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 1024}}}}}};

  auto store = std::make_unique<BlockingDramValueStore>(config);
  BlockingDramValueStore* store_ptr = store.get();
  auto source                       = std::make_unique<KVEngineComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/4 * sizeof(float));

  const std::string initial = FloatBytes(std::array<float, 4>{1, 1, 1, 1});
  for (uint64_t key = 0; key < 8; ++key)
    source->Put(key, initial, 0);

  const std::filesystem::path checkpoint = root_ / "repeated.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(source->SaveCheckpoint(checkpoint.string(), "repeated"));
  });
  store_ptr->WaitForRead();
  // The same key twice in one batch must apply both gradients to one copy and
  // publish it once, instead of republishing from the snapshot row.
  const std::array<uint64_t, 2> flat_keys = {3, 3};
  const std::array<float, 8> flat_grads   = {10, 10, 10, 10, 4, 4, 4, 4};
  ASSERT_TRUE(source->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(flat_keys.data(), flat_keys.size()),
      flat_grads.data(),
      2,
      4,
      0.5f,
      0,
      0));
  const std::array<uint64_t, 2> range_keys = {4, 4};
  ASSERT_TRUE(source->ApplySgdUpdateFlatRange(
      base::ConstArray<uint64_t>(range_keys.data(), range_keys.size()),
      flat_grads.data(),
      2,
      4,
      0,
      4,
      0.5f,
      0));
  store_ptr->NotifyPutDone();
  dump.join();

  ASSERT_TRUE(saved.load());
  const std::string accumulated =
      FloatBytes(std::array<float, 4>{-6, -6, -6, -6});
  std::string live;
  source->Get(3, live, 0);
  EXPECT_EQ(live, accumulated);
  source->Get(4, live, 0);
  EXPECT_EQ(live, accumulated);
  source.reset();

  auto restored = MakeEngine("repeated-restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), "repeated"));
  std::string actual;
  restored->Get(3, actual, 0);
  EXPECT_EQ(actual, initial);
  restored->Get(4, actual, 0);
  EXPECT_EQ(actual, initial);
}

TEST_F(KVEngineCheckpointTest, DumpPublishesMixedRowSgdUpdatesCopyOnWrite) {
  const std::filesystem::path value_path = root_ / "mixed" / "value";
  std::filesystem::create_directories(value_path.parent_path());
  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path.string()},
        {"default_value_size_hint", 4 * sizeof(float)},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 1024}}}}}};

  auto store = std::make_unique<BlockingDramValueStore>(config);
  BlockingDramValueStore* store_ptr = store.get();
  // A zero hint routes ApplySgdUpdateFlat through ApplySgdMixedRows, whose
  // direct-row path used to rewrite the snapshotted DRAM row in place.
  auto source = std::make_unique<KVEngineComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/0);

  const std::string initial = FloatBytes(std::array<float, 4>{1, 1, 1, 1});
  source->Put(5, initial, 0);

  const std::filesystem::path checkpoint = root_ / "mixed.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(source->SaveCheckpoint(checkpoint.string(), "mixed"));
  });
  store_ptr->WaitForRead();
  const std::array<uint64_t, 2> keys = {5, 5};
  const std::array<float, 8> grads   = {10, 10, 10, 10, 4, 4, 4, 4};
  ASSERT_TRUE(source->ApplySgdUpdateFlat(
      base::ConstArray<uint64_t>(keys.data(), keys.size()),
      grads.data(),
      2,
      4,
      0.5f,
      0,
      0));
  store_ptr->NotifyPutDone();
  dump.join();

  ASSERT_TRUE(saved.load());
  std::string live;
  source->Get(5, live, 0);
  EXPECT_EQ(live, FloatBytes(std::array<float, 4>{-6, -6, -6, -6}));
  source.reset();

  auto restored = MakeEngine("mixed-restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), "mixed"));
  std::string actual;
  restored->Get(5, actual, 0);
  EXPECT_EQ(actual, initial);
}

TEST_F(KVEngineCheckpointTest, SgdRangeSerializesWithWritesDuringRetention) {
  const std::filesystem::path value_path = root_ / "range-race" / "value";
  std::filesystem::create_directories(value_path.parent_path());
  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", "DRAM_PET_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path.string()},
        {"default_value_size_hint", 4 * sizeof(float)},
        {"dram_allocator",
         {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 1024 * 1024}}}}}};

  auto store = std::make_unique<BlockingDramValueStore>(config);
  BlockingDramValueStore* store_ptr = store.get();
  auto source                       = std::make_unique<KVEngineComposite>(
      std::make_unique<DramPetHashIndex>(config),
      std::move(store),
      /*num_threads=*/2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/4 * sizeof(float));

  const std::string initial = FloatBytes(std::array<float, 4>{1, 1, 1, 1});
  for (uint64_t key = 0; key < 8; ++key)
    source->Put(key, initial, 0);

  const std::filesystem::path checkpoint = root_ / "range-retention.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(source->SaveCheckpoint(checkpoint.string(), "range-race"));
  });
  store_ptr->WaitForRead();

  // Retention is active and the dump no longer holds online_mu_; the range
  // update and point/batch writers must still serialize with each other.
  std::atomic<int> failures{0};
  std::thread range_writer([&] {
    const std::array<uint64_t, 1> keys = {1};
    const std::array<float, 4> grads   = {10, 10, 10, 10};
    for (int round = 0; round < 8; ++round) {
      if (!source->ApplySgdUpdateFlatRange(
              base::ConstArray<uint64_t>(keys.data(), keys.size()),
              grads.data(),
              1,
              4,
              0,
              4,
              0.5f,
              0)) {
        failures.fetch_add(1);
      }
    }
  });
  std::thread point_writer([&] {
    const std::string updated = FloatBytes(std::array<float, 4>{2, 2, 2, 2});
    for (int round = 0; round < 8; ++round) {
      source->Put(2, updated, 0);
      const std::array<uint64_t, 2> keys             = {3, 4};
      const std::array<std::array<float, 4>, 2> rows = {
          std::array<float, 4>{3, 3, 3, 3}, std::array<float, 4>{4, 4, 4, 4}};
      std::vector<base::ConstArray<float>> values = {
          base::ConstArray<float>(rows[0].data(), 4),
          base::ConstArray<float>(rows[1].data(), 4)};
      source->BatchPut(
          base::ConstArray<uint64_t>(keys.data(), keys.size()), &values, 0);
    }
  });
  range_writer.join();
  point_writer.join();

  store_ptr->NotifyPutDone();
  dump.join();
  ASSERT_TRUE(saved.load());
  EXPECT_EQ(failures.load(), 0);

  std::string live;
  source->Get(1, live, 0);
  EXPECT_EQ(live, FloatBytes(std::array<float, 4>{-39, -39, -39, -39}));
  source->Get(2, live, 0);
  EXPECT_EQ(live, FloatBytes(std::array<float, 4>{2, 2, 2, 2}));
  source->Get(3, live, 0);
  EXPECT_EQ(live, FloatBytes(std::array<float, 4>{3, 3, 3, 3}));
  source->Get(4, live, 0);
  EXPECT_EQ(live, FloatBytes(std::array<float, 4>{4, 4, 4, 4}));
  source.reset();

  auto restored = MakeEngine("range-retention-restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), "range-race"));
  for (uint64_t key = 0; key < 8; ++key) {
    std::string actual;
    restored->Get(key, actual, 0);
    EXPECT_EQ(actual, initial) << "key " << key;
  }
}

TEST_F(KVEngineCheckpointTest, RejectsMetadataMismatchAndMalformedFiles) {
  const std::string metadata =
      R"({"run_id":"hstu-test","step":10,"shard_id":0})";
  const std::filesystem::path checkpoint = root_ / "valid.ckpt";

  auto source = MakeEngine("source");
  source->Put(7, FloatBytes(std::array<float, 2>{1.0f, 2.0f}), 0);
  ASSERT_TRUE(source->SaveCheckpoint(checkpoint.string(), metadata));
  source.reset();

  auto mismatch = MakeEngine("mismatch");
  EXPECT_FALSE(mismatch->LoadCheckpoint(
      checkpoint.string(), R"({"run_id":"different","step":10,"shard_id":0})"));
  EXPECT_EQ(mismatch->CheckpointRecordCount(), 0);
  mismatch.reset();

  std::ifstream input(checkpoint, std::ios::binary);
  ASSERT_TRUE(input.good());
  std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                          std::istreambuf_iterator<char>());
  ASSERT_GT(bytes.size(), 1);

  const std::filesystem::path truncated = root_ / "truncated.ckpt";
  {
    std::ofstream output(truncated, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 1));
    ASSERT_TRUE(output.good());
  }
  auto truncated_target = MakeEngine("truncated-target");
  EXPECT_FALSE(truncated_target->LoadCheckpoint(truncated.string(), metadata));
  EXPECT_EQ(truncated_target->CheckpointRecordCount(), 0);
  truncated_target.reset();

  const std::filesystem::path bad_magic = root_ / "bad-magic.ckpt";
  bytes.front() ^= 0x1;
  {
    std::ofstream output(bad_magic, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(output.good());
  }
  auto bad_magic_target = MakeEngine("bad-magic-target");
  EXPECT_FALSE(bad_magic_target->LoadCheckpoint(bad_magic.string(), metadata));
  EXPECT_EQ(bad_magic_target->CheckpointRecordCount(), 0);

  const std::filesystem::path corrupt_value = root_ / "corrupt-value.ckpt";
  bytes.front() ^= 0x1;
  ASSERT_GT(bytes.size(), sizeof(uint64_t));
  bytes[bytes.size() - sizeof(uint64_t) - 1] ^= 0x1;
  {
    std::ofstream output(corrupt_value, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(output.good());
  }
  auto corrupt_value_target = MakeEngine("corrupt-value-target");
  EXPECT_FALSE(
      corrupt_value_target->LoadCheckpoint(corrupt_value.string(), metadata));
  EXPECT_EQ(corrupt_value_target->CheckpointRecordCount(), 0);
}

TEST_F(KVEngineCheckpointTest,
       ActiveKeyCountIsExactAcrossOverwritesAndDeletes) {
  auto engine               = MakeEngine("active-count");
  const std::string value   = FloatBytes(std::array<float, 4>{1, 2, 3, 4});
  const std::string updated = FloatBytes(std::array<float, 4>{4, 3, 2, 1});
  constexpr uint64_t kKeys  = 1000;
  for (uint64_t key = 0; key < kKeys; ++key)
    engine->Put(key, value, static_cast<unsigned>(key % 2));
  EXPECT_EQ(engine->ActiveKeyCount(), kKeys);

  // Overwriting every key from either thread must not double count.
  for (uint64_t key = 0; key < kKeys; ++key)
    engine->Put(key, updated, static_cast<unsigned>((key + 1) % 2));
  EXPECT_EQ(engine->ActiveKeyCount(), kKeys);

  uint64_t expected = kKeys;
  for (uint64_t batch = 0; batch < 10; ++batch) {
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i < 100; ++i)
      keys.push_back(batch * 100 + i);
    EXPECT_EQ(engine->BatchDelete(base::ConstArray<uint64_t>(keys), 0), 100U);
    expected -= 100;
    EXPECT_EQ(engine->ActiveKeyCount(), expected);
  }
  EXPECT_EQ(engine->ActiveKeyCount(), 0U);

  // Reinserting deleted keys counts them again, and the checkpoint agrees.
  for (uint64_t key = 0; key < kKeys / 2; ++key)
    engine->Put(key, value, 0);
  EXPECT_EQ(engine->ActiveKeyCount(), kKeys / 2);
  const std::string metadata = R"({"run_id":"active-count"})";
  const auto checkpoint      = root_ / "active-count.ckpt";
  ASSERT_TRUE(engine->SaveCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(engine->CheckpointRecordCount(), kKeys / 2);
  engine.reset();

  auto restored = MakeEngine("active-count-restored");
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(restored->CheckpointRecordCount(), kKeys / 2);
}

TEST_F(KVEngineCheckpointTest, ActiveKeyCountIsExactUnderConcurrentPuts) {
  auto engine             = MakeEngine("active-count-mt");
  const std::string value = FloatBytes(std::array<float, 4>{1, 2, 3, 4});
  std::vector<std::thread> writers;
  for (unsigned tid = 0; tid < 2; ++tid) {
    writers.emplace_back([&, tid]() {
      const uint64_t begin = tid == 0 ? 0 : 200;
      for (uint64_t key = begin; key < begin + 300; ++key)
        engine->Put(key, value, tid);
    });
  }
  for (auto& writer : writers)
    writer.join();
  EXPECT_EQ(engine->ActiveKeyCount(), 500U);

  // Both threads overwrite the same key range; the count is still the number
  // of distinct live keys.
  writers.clear();
  for (unsigned tid = 0; tid < 2; ++tid) {
    writers.emplace_back([&, tid]() {
      for (uint64_t key = 0; key < 500; ++key)
        engine->Put(key, value, tid);
    });
  }
  for (auto& writer : writers)
    writer.join();
  EXPECT_EQ(engine->ActiveKeyCount(), 500U);
  EXPECT_EQ(engine->CheckpointRecordCount(), 500U);
  const std::string metadata = R"({"run_id":"active-count-mt"})";
  const auto checkpoint      = root_ / "active-count-mt.ckpt";
  ASSERT_TRUE(engine->SaveCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(engine->CheckpointRecordCount(), 500U);
}

TEST_F(KVEngineCheckpointTest, ChunkedDumpRoundTripsMoreThanOneReadChunk) {
  constexpr size_t kRecords   = 5000;
  constexpr size_t kValueSize = 512;
  auto source =
      MakeEngine("chunked-dram", "DRAM_UNORDERED_MAP", 8192, 64ULL << 20);
  for (uint64_t key = 0; key < kRecords; ++key) {
    std::string value(kValueSize, static_cast<char>(key & 0xff));
    std::memcpy(value.data(), &key, sizeof(key));
    source->Put(key, value, 0);
  }
  EXPECT_EQ(source->ActiveKeyCount(), kRecords);

  const std::string metadata = R"({"run_id":"chunked-dram"})";
  const auto checkpoint      = root_ / "chunked-dram.ckpt";
  ASSERT_TRUE(source->SaveCheckpoint(checkpoint.string(), metadata));
  source.reset();

  auto restored = MakeEngine(
      "chunked-dram-restored", "DRAM_UNORDERED_MAP", 8192, 64ULL << 20);
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(restored->CheckpointRecordCount(), kRecords);
  for (uint64_t key :
       {uint64_t{0},
        uint64_t{1},
        uint64_t{4095},
        uint64_t{4096},
        uint64_t{4097},
        kRecords - 1}) {
    std::string value;
    restored->Get(key, value, 0);
    ASSERT_EQ(value.size(), kValueSize);
    uint64_t stored_key = 0;
    std::memcpy(&stored_key, value.data(), sizeof(stored_key));
    EXPECT_EQ(stored_key, key);
    EXPECT_EQ(static_cast<unsigned char>(value[sizeof(key)]),
              static_cast<unsigned char>(key & 0xff));
  }
}

TEST_F(KVEngineCheckpointTest, ChunkedDumpRoundTripsOnSsdSlab) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;
  constexpr size_t kRecords   = 5000;
  constexpr size_t kValueSize = 512;
  auto source = MakeSsdEngine("chunked-ssd", kRecords, kValueSize);
  for (uint64_t key = 0; key < kRecords; ++key) {
    std::string value(kValueSize, static_cast<char>(key & 0xff));
    std::memcpy(value.data(), &key, sizeof(key));
    source->Put(key, value, 0);
  }
  EXPECT_EQ(source->ActiveKeyCount(), kRecords);

  const std::string metadata = R"({"run_id":"chunked-ssd"})";
  const auto checkpoint      = root_ / "chunked-ssd.ckpt";
  ASSERT_TRUE(source->SaveCheckpoint(checkpoint.string(), metadata));
  source.reset();

  auto restored = MakeSsdEngine("chunked-ssd-restored", kRecords, kValueSize);
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  EXPECT_EQ(restored->CheckpointRecordCount(), kRecords);
  std::string value;
  restored->Get(4096, value, 0);
  ASSERT_EQ(value.size(), kValueSize);
  uint64_t stored_key = 0;
  std::memcpy(&stored_key, value.data(), sizeof(stored_key));
  EXPECT_EQ(stored_key, 4096U);
}

} // namespace
