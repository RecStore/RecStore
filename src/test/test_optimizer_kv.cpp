// AdamW/AdaGrad persistence and numerical equivalence against the real
// composite KV engine (DRAM, SSD, and a checkpoint-retention window).
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include "memory/shm_file.h"
#include "optimizer/optimizer.h"
#include "storage/kv_engine/engine_composite.h"
#include "test_io_uring_helper.h"

namespace {

uint64_t TaggedKey(uint64_t key, TAG_TYPE tag) {
  constexpr int tag_bits = sizeof(TAG_TYPE) * 8;
  constexpr int shift    = sizeof(uint64_t) * 8 - tag_bits;
  return (static_cast<uint64_t>(tag) << shift) | (key & (~0ULL >> tag_bits));
}

std::string FloatBytes(const std::vector<float>& values) {
  return std::string(reinterpret_cast<const char*>(values.data()),
                     values.size() * sizeof(float));
}

std::vector<float> FloatValues(const std::string& value) {
  return std::vector<float>(
      reinterpret_cast<const float*>(value.data()),
      reinterpret_cast<const float*>(value.data()) +
          value.size() / sizeof(float));
}

class CountingComposite : public KVEngineComposite {
public:
  explicit CountingComposite(const BaseKVConfig& config)
      : KVEngineComposite(config) {}

  bool ApplyAdamWUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdamWUpdateParams& params,
      unsigned tid) override {
    ++calls;
    return KVEngineComposite::ApplyAdamWUpdateFlat(
        keys, grads, num_rows, embedding_dim, params, tid);
  }

  int calls = 0;
};

struct RowState {
  std::vector<float> param;
  std::vector<float> first_moment;
  std::vector<float> second_moment;
};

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

  void Release() {
    {
      std::lock_guard<std::mutex> lock(wait_mu_);
      released_.store(true);
    }
    cv_.notify_all();
  }

private:
  void WaitOnce() {
    if (block_next_.exchange(false)) {
      read_entered_.store(true);
      std::unique_lock<std::mutex> lock(wait_mu_);
      cv_.wait_for(lock, std::chrono::seconds(2), [this] {
        return released_.load();
      });
    }
  }

  std::atomic<bool> block_next_{false};
  std::atomic<bool> read_entered_{false};
  std::atomic<bool> released_{false};
  std::mutex wait_mu_;
  std::condition_variable cv_;
};

class OptimizerKvTest : public ::testing::Test {
protected:
  void SetUp() override {
    root_ = std::filesystem::temp_directory_path() /
            ("recstore-optimizer-kv-" + std::to_string(getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
    base::PMMmapRegisterCenter::GetConfig().backend =
        base::PMMmapRegisterCenter::Backend::kAnonymousDram;
    base::PMMmapRegisterCenter::GetConfig().numa_id = 0;
  }

  void TearDown() override { std::filesystem::remove_all(root_); }

  BaseKVConfig
  DramConfig(size_t capacity, int64_t dim, const std::string& name) const {
    const std::filesystem::path value_path = root_ / name / "value";
    std::filesystem::create_directories(value_path.parent_path());
    BaseKVConfig config;
    config.num_threads_ = 2;
    config.json_config_ = {
        {"engine_type", "KVEngineComposite"},
        {"capacity", capacity},
        {"index", {{"type", "DRAM_UNORDERED_MAP"}}},
        {"value",
         {{"type", "DRAM_VALUE_STORE"},
          {"path", value_path.string()},
          {"default_value_size_hint", static_cast<size_t>(dim) * sizeof(float)},
          {"dram_allocator",
           {{"type", "PERSIST_LOOP_SLAB"}, {"capacity_bytes", 64ULL << 20}}}}}};
    return config;
  }

  BaseKVConfig
  SsdConfig(size_t capacity, int64_t dim, const std::string& name) const {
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
          {"default_value_size_hint", static_cast<size_t>(dim) * sizeof(float)},
          {"ssd_allocator",
           {{"type", "SSD_SLAB"},
            {"capacity_bytes", 128ULL << 20},
            {"size_classes", {128, 256, 512, 1024, 4096}},
            {"io",
             {{"type", "IOURING"},
              {"queue_depth", 64},
              {"base_offset_bytes", 4096}}}}}}}};
    return config;
  }

  static std::unique_ptr<KVEngineComposite> MakeEngine(const BaseKVConfig& c) {
    return std::make_unique<KVEngineComposite>(c);
  }

  std::filesystem::path root_;
};

constexpr float kLearningRate = 0.001f;
constexpr float kBeta1        = 0.9f;
constexpr float kBeta2        = 0.98f;
constexpr float kEpsilon      = 1e-8f;
constexpr float kWeightDecay  = 0.1f;

void ApplyReferenceAdamW(
    std::unordered_map<uint64_t, RowState>* rows,
    uint64_t key,
    const float* grad,
    int64_t dim,
    float step) {
  RowState& row = (*rows)[key];
  row.param.resize(static_cast<size_t>(dim), 0.0f);
  row.first_moment.resize(static_cast<size_t>(dim), 0.0f);
  row.second_moment.resize(static_cast<size_t>(dim), 0.0f);
  const float bias1       = 1.0f - std::pow(kBeta1, step);
  const float bias2       = 1.0f - std::pow(kBeta2, step);
  const float correction1 = 1.0f / bias1;
  const float correction2 = 1.0f / bias2;
  const float decay       = 1.0f - kLearningRate * kWeightDecay;
  for (int64_t col = 0; col < dim; ++col) {
    const float value = grad[col];
    row.first_moment[static_cast<size_t>(col)] =
        kBeta1 * row.first_moment[static_cast<size_t>(col)] +
        (1.0f - kBeta1) * value;
    row.second_moment[static_cast<size_t>(col)] =
        kBeta2 * row.second_moment[static_cast<size_t>(col)] +
        (1.0f - kBeta2) * value * value;
    const float m_hat =
        row.first_moment[static_cast<size_t>(col)] * correction1;
    const float v_hat =
        row.second_moment[static_cast<size_t>(col)] * correction2;
    row.param[static_cast<size_t>(col)] =
        decay * row.param[static_cast<size_t>(col)] -
        kLearningRate * m_hat / (std::sqrt(v_hat) + kEpsilon);
  }
}

struct AdamWKeys {
  uint64_t param  = 0;
  uint64_t first  = 0;
  uint64_t second = 0;
  uint64_t step   = 0;
};

AdamWKeys MakeAdamWKeys(uint64_t table_id) {
  AdamWKeys keys;
  keys.param =
      MakeTensorTag(table_id, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
  keys.first = MakeTensorTag(
      table_id, AdamW::kTensorFirstMoment, AdamW::kTensorsPerTable);
  keys.second = MakeTensorTag(
      table_id, AdamW::kTensorSecondMoment, AdamW::kTensorsPerTable);
  keys.step =
      MakeTensorTag(table_id, AdamW::kTensorStep, AdamW::kTensorsPerTable);
  return keys;
}

void SeedRows(BaseKV* engine,
              const AdamWKeys& tags,
              const std::unordered_map<uint64_t, RowState>& rows) {
  for (const auto& entry : rows) {
    engine->Put(
        TaggedKey(entry.first, tags.param), FloatBytes(entry.second.param), 0);
    engine->Put(TaggedKey(entry.first, tags.first),
                FloatBytes(entry.second.first_moment),
                0);
    engine->Put(TaggedKey(entry.first, tags.second),
                FloatBytes(entry.second.second_moment),
                0);
  }
}

void ExpectRowsMatch(const std::unordered_map<uint64_t, RowState>& expected,
                     BaseKV* engine,
                     const AdamWKeys& tags,
                     int64_t dim) {
  for (const auto& entry : expected) {
    std::string value;
    engine->Get(TaggedKey(entry.first, tags.param), value, 0);
    ASSERT_EQ(value.size(), static_cast<size_t>(dim) * sizeof(float));
    const auto param = FloatValues(value);
    engine->Get(TaggedKey(entry.first, tags.first), value, 0);
    ASSERT_EQ(value.size(), static_cast<size_t>(dim) * sizeof(float));
    const auto first = FloatValues(value);
    engine->Get(TaggedKey(entry.first, tags.second), value, 0);
    ASSERT_EQ(value.size(), static_cast<size_t>(dim) * sizeof(float));
    const auto second = FloatValues(value);
    for (int64_t col = 0; col < dim; ++col) {
      const size_t c = static_cast<size_t>(col);
      EXPECT_NEAR(param[c], entry.second.param[c], 1e-6)
          << "key=" << entry.first;
      EXPECT_NEAR(first[c], entry.second.first_moment[c], 1e-6);
      EXPECT_NEAR(second[c], entry.second.second_moment[c], 1e-6);
    }
  }
}

void RunAdamWSequence(BaseKV* engine, int64_t dim) {
  constexpr uint64_t kTableId = 3;
  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig config{32, dim};
  config.table_id = kTableId;
  const int tag   = optimizer.Init({"table"}, config, engine);
  ASSERT_EQ(tag,
            static_cast<int>(MakeTensorTag(
                kTableId, AdamW::kTensorParameter, AdamW::kTensorsPerTable)));
  const AdamWKeys tags = MakeAdamWKeys(kTableId);

  std::unordered_map<uint64_t, RowState> expected;
  for (uint64_t key = 0; key < 8; ++key) {
    RowState row;
    row.param.resize(static_cast<size_t>(dim));
    row.first_moment.assign(static_cast<size_t>(dim), 0.0f);
    row.second_moment.assign(static_cast<size_t>(dim), 0.0f);
    for (int64_t col = 0; col < dim; ++col) {
      row.param[static_cast<size_t>(col)] =
          0.01f * static_cast<float>(key + 1) * static_cast<float>(col + 1);
    }
    expected.emplace(key, std::move(row));
  }
  SeedRows(engine, tags, expected);

  float step    = 0.0f;
  auto run_step = [&](const std::vector<uint64_t>& keys) {
    std::vector<float> grads(keys.size() * static_cast<size_t>(dim));
    for (size_t row = 0; row < keys.size(); ++row) {
      for (int64_t col = 0; col < dim; ++col) {
        grads[row * static_cast<size_t>(dim) + static_cast<size_t>(col)] =
            0.05f * static_cast<float>(row + 1) -
            0.01f * static_cast<float>(col);
      }
    }
    std::vector<uint64_t> tagged_keys;
    tagged_keys.reserve(keys.size());
    for (uint64_t key : keys)
      tagged_keys.push_back(TaggedKey(key, tags.param));
    optimizer.UpdateFlat(
        "table",
        tagged_keys,
        grads.data(),
        static_cast<int64_t>(keys.size()),
        dim,
        0);
    step += 1.0f;
    for (size_t row = 0; row < keys.size(); ++row) {
      ApplyReferenceAdamW(
          &expected,
          keys[row],
          grads.data() + row * static_cast<size_t>(dim),
          dim,
          step);
    }
    ExpectRowsMatch(expected, engine, tags, dim);
  };

  run_step({1, 2, 3, 4});
  // A duplicate key accumulates both gradients and a missing key starts at
  // zero, exactly like the row-wise path on DRAM.
  run_step({2, 2, 5, 9});
  run_step({0, 1, 2, 3, 4, 5, 9});
}

TEST_F(OptimizerKvTest, AdamWFlatMatchesReferenceOnDram) {
  auto engine =
      std::make_unique<CountingComposite>(DramConfig(32, 8, "dram-adamw"));
  RunAdamWSequence(engine.get(), 8);
  EXPECT_EQ(engine->calls, 3);
}

TEST_F(OptimizerKvTest, AdamWFlatPersistsOnSsd) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;
  auto engine =
      std::make_unique<CountingComposite>(SsdConfig(32, 8, "ssd-adamw"));
  RunAdamWSequence(engine.get(), 8);
  EXPECT_EQ(engine->calls, 3);
}

TEST_F(OptimizerKvTest, AdamWFlatPublishesNewRowsDuringCheckpointDump) {
  constexpr int64_t kDim      = 8;
  constexpr uint64_t kTableId = 5;
  const std::string metadata  = R"({"run_id":"adamw-retention"})";
  BaseKVConfig config         = DramConfig(16, kDim, "retention-adamw");
  auto store      = std::make_unique<BlockingDramValueStore>(config);
  auto* store_ptr = store.get();
  auto engine     = std::make_unique<KVEngineComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      /*num_threads=*/2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig table_config{16, kDim};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  const AdamWKeys tags = MakeAdamWKeys(kTableId);

  std::unordered_map<uint64_t, RowState> initial;
  for (uint64_t key = 0; key < 4; ++key) {
    RowState row;
    row.param.assign(static_cast<size_t>(kDim), 1.0f + static_cast<float>(key));
    row.first_moment.assign(static_cast<size_t>(kDim), 0.0f);
    row.second_moment.assign(static_cast<size_t>(kDim), 0.0f);
    initial.emplace(key, row);
  }
  SeedRows(engine.get(), tags, initial);

  const std::filesystem::path checkpoint = root_ / "adamw-retention.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(engine->SaveCheckpoint(checkpoint.string(), metadata));
  });
  store_ptr->WaitForRead();

  std::vector<uint64_t> keys{TaggedKey(0, tags.param)};
  std::vector<float> grads(static_cast<size_t>(kDim), 2.0f);
  optimizer.UpdateFlat("table", keys, grads.data(), 1, kDim, 0);
  auto expected = initial;
  ApplyReferenceAdamW(&expected, 0, grads.data(), kDim, 1.0f);
  ExpectRowsMatch(expected, engine.get(), tags, kDim);

  store_ptr->Release();
  dump.join();
  ASSERT_TRUE(saved.load());

  // The dump must hold the pre-update bytes even though the live row moved.
  auto restored = MakeEngine(DramConfig(16, kDim, "retention-restored"));
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  ExpectRowsMatch(initial, restored.get(), tags, kDim);
}

} // namespace
