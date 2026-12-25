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
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include "memory/shm_file.h"
#include "optimizer/optimizer.h"
#include "storage/io_backend/force_link.h"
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

// Builds the flat ParameterCompressReader layout Optimizer::Update receives: an
// item count, the end offset of every item, then the packed
// ParameterCompressItem records. Each gradient vector also sets that item's
// dim.
std::vector<char>
MakeParameterReaderBuffer(const std::vector<uint64_t>& keys,
                          const std::vector<std::vector<float>>& grads) {
  const int size = static_cast<int>(keys.size());
  std::vector<int> ends(keys.size(), 0);
  int item_bytes = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    item_bytes += static_cast<int>(sizeof(ParameterCompressItem)) +
                  static_cast<int>(grads[i].size() * sizeof(float));
    ends[i] = item_bytes;
  }
  const size_t header = sizeof(int) + keys.size() * sizeof(int);
  std::vector<char> buffer(header + static_cast<size_t>(item_bytes), 0);
  std::memcpy(buffer.data(), &size, sizeof(int));
  if (!ends.empty())
    std::memcpy(
        buffer.data() + sizeof(int), ends.data(), ends.size() * sizeof(int));
  char* cursor = buffer.data() + header;
  for (size_t i = 0; i < keys.size(); ++i) {
    auto* item = reinterpret_cast<ParameterCompressItem*>(cursor);
    item->key  = keys[i];
    item->dim  = static_cast<int>(grads[i].size());
    if (!grads[i].empty())
      std::memcpy(
          item->embedding, grads[i].data(), grads[i].size() * sizeof(float));
    cursor += sizeof(ParameterCompressItem) + grads[i].size() * sizeof(float);
  }
  return buffer;
}

class CountingComposite : public KVEngineComposite {
public:
  explicit CountingComposite(const BaseKVConfig& config)
      : KVEngineComposite(config) {}

  CountingComposite(std::unique_ptr<Index> index,
                    std::unique_ptr<ValueStore> value_store,
                    int num_threads,
                    bool read_epochs,
                    uint64_t retired_rows_limit,
                    size_t value_size_hint)
      : KVEngineComposite(
            std::move(index),
            std::move(value_store),
            num_threads,
            read_epochs,
            retired_rows_limit,
            value_size_hint) {}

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

  bool ApplyAdaGradUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdaGradUpdateParams& params,
      unsigned tid) override {
    ++adagrad_calls;
    const bool in_place = KVEngineComposite::ApplyAdaGradUpdateFlat(
        keys, grad_rows, num_rows, embedding_dim, params, tid);
    adagrad_in_place += in_place ? 1 : 0;
    return in_place;
  }

  bool ApplyRowWiseAdaGradUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdaGradUpdateParams& params,
      unsigned tid) override {
    ++row_wise_calls;
    const bool in_place = KVEngineComposite::ApplyRowWiseAdaGradUpdateFlat(
        keys, grad_rows, num_rows, embedding_dim, params, tid);
    row_wise_in_place += in_place ? 1 : 0;
    return in_place;
  }

  int calls             = 0;
  int adagrad_calls     = 0;
  int adagrad_in_place  = 0;
  int row_wise_calls    = 0;
  int row_wise_in_place = 0;
};

struct RowState {
  std::vector<float> param;
  std::vector<float> first_moment;
  std::vector<float> second_moment;
};

class BlockingDramValueStore : public DramValueStore {
public:
  using DramValueStore::DramValueStore;

  uint64_t AllocAndWrite(const void* data, size_t size) override {
    ++allocations;
    return DramValueStore::AllocAndWrite(data, size);
  }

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

  // Counts value allocations so tests can assert an update rewrote rows in
  // place instead of republishing them.
  std::atomic<int> allocations{0};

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
    ForceLinkIOBackends();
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

// AdaGrad and RowWiseAdaGrad both keep one accumulator row per key; the
// RowWise accumulator is a single float.
struct AdaGradKeys {
  uint64_t param = 0;
  uint64_t accum = 0;
};

AdaGradKeys MakeAdaGradKeys(uint64_t table_id) {
  AdaGradKeys keys;
  keys.param = MakeTensorTag(table_id, 0, 2);
  keys.accum = MakeTensorTag(table_id, 1, 2);
  return keys;
}

struct AdaGradRow {
  std::vector<float> param;
  std::vector<float> accum;
};

void ApplyReferenceAdaGrad(AdaGradRow* row, const float* grad, int64_t dim) {
  for (int64_t col = 0; col < dim; ++col) {
    const size_t c = static_cast<size_t>(col);
    row->accum[c] += grad[col] * grad[col];
    const float adaptive_lr =
        kLearningRate / (std::sqrt(row->accum[c]) + kEpsilon);
    row->param[c] -= adaptive_lr * grad[col];
  }
}

void ApplyReferenceRowWiseAdaGrad(
    AdaGradRow* row, const float* grad, int64_t dim) {
  float grad_square_mean = 0.0f;
  for (int64_t col = 0; col < dim; ++col)
    grad_square_mean += grad[col] * grad[col];
  grad_square_mean /= static_cast<float>(dim);
  row->accum[0] += grad_square_mean;
  const float adaptive_lr =
      kLearningRate / (std::sqrt(row->accum[0]) + kEpsilon);
  for (int64_t col = 0; col < dim; ++col)
    row->param[static_cast<size_t>(col)] -= adaptive_lr * grad[col];
}

void SeedAdaGradRows(BaseKV* engine,
                     const AdaGradKeys& tags,
                     const std::unordered_map<uint64_t, AdaGradRow>& rows) {
  for (const auto& entry : rows) {
    engine->Put(
        TaggedKey(entry.first, tags.param), FloatBytes(entry.second.param), 0);
    engine->Put(
        TaggedKey(entry.first, tags.accum), FloatBytes(entry.second.accum), 0);
  }
}

void ExpectAdaGradRows(const std::unordered_map<uint64_t, AdaGradRow>& expected,
                       BaseKV* engine,
                       const AdaGradKeys& tags) {
  for (const auto& entry : expected) {
    if (entry.second.param.empty())
      continue;
    std::string value;
    engine->Get(TaggedKey(entry.first, tags.param), value, 0);
    ASSERT_EQ(value.size(), entry.second.param.size() * sizeof(float))
        << "key=" << entry.first;
    const auto param = FloatValues(value);
    for (size_t c = 0; c < param.size(); ++c)
      EXPECT_NEAR(param[c], entry.second.param[c], 1e-6)
          << "key=" << entry.first << " col=" << c;
    engine->Get(TaggedKey(entry.first, tags.accum), value, 0);
    ASSERT_EQ(value.size(), entry.second.accum.size() * sizeof(float));
    const auto accum = FloatValues(value);
    for (size_t c = 0; c < accum.size(); ++c)
      EXPECT_NEAR(accum[c], entry.second.accum[c], 1e-6)
          << "key=" << entry.first << " col=" << c;
  }
}

void ExpectAdaGradRowAbsent(
    BaseKV* engine, const AdaGradKeys& tags, uint64_t key) {
  std::string value;
  engine->Get(TaggedKey(key, tags.param), value, 0);
  EXPECT_TRUE(value.empty()) << "key=" << key;
  engine->Get(TaggedKey(key, tags.accum), value, 0);
  EXPECT_TRUE(value.empty()) << "key=" << key;
}

// Two identical-width steps including a duplicate key and one never-seeded key.
// AdaGrad skips the absent key, RowWiseAdaGrad inserts it from zero, and both
// accumulate duplicates in input order.
void RunAdaGradSequence(BaseKV* engine, int64_t dim, bool row_wise) {
  constexpr uint64_t kTableId = 9;
  std::unique_ptr<Optimizer> optimizer;
  if (row_wise)
    optimizer = std::make_unique<RowWiseAdaGrad>(kLearningRate, kEpsilon);
  else
    optimizer = std::make_unique<AdaGrad>(kLearningRate, kEpsilon);
  EmbeddingTableConfig config{32, static_cast<uint64_t>(dim)};
  config.table_id = kTableId;
  optimizer->Init({"table"}, config, engine);
  const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

  std::unordered_map<uint64_t, AdaGradRow> expected;
  for (uint64_t key = 0; key < 6; ++key) {
    AdaGradRow row;
    row.param.resize(static_cast<size_t>(dim));
    row.accum.assign(row_wise ? 1 : static_cast<size_t>(dim), 0.0f);
    for (int64_t col = 0; col < dim; ++col) {
      row.param[static_cast<size_t>(col)] =
          0.01f * static_cast<float>(key + 1) * static_cast<float>(col + 1);
    }
    expected.emplace(key, std::move(row));
  }
  SeedAdaGradRows(engine, tags, expected);

  auto run_step = [&](const std::vector<uint64_t>& keys) {
    const size_t rows = keys.size();
    std::vector<float> grads(rows * static_cast<size_t>(dim));
    for (size_t row = 0; row < rows; ++row) {
      for (int64_t col = 0; col < dim; ++col) {
        grads[row * static_cast<size_t>(dim) + static_cast<size_t>(col)] =
            0.05f * static_cast<float>(row + 1) -
            0.01f * static_cast<float>(col);
      }
    }
    std::vector<uint64_t> tagged_keys;
    tagged_keys.reserve(rows);
    for (uint64_t key : keys)
      tagged_keys.push_back(TaggedKey(key, tags.param));
    optimizer->UpdateFlat(
        "table", tagged_keys, grads.data(), static_cast<int64_t>(rows), dim, 0);

    for (size_t row = 0; row < rows; ++row) {
      AdaGradRow& expected_row = expected[keys[row]];
      if (expected_row.param.empty()) {
        if (!row_wise)
          continue;
        expected_row.param.assign(static_cast<size_t>(dim), 0.0f);
        expected_row.accum.assign(1, 0.0f);
      }
      const float* grad = grads.data() + row * static_cast<size_t>(dim);
      if (row_wise)
        ApplyReferenceRowWiseAdaGrad(&expected_row, grad, dim);
      else
        ApplyReferenceAdaGrad(&expected_row, grad, dim);
    }
  };

  run_step({1, 2, 3});
  // A duplicate key accumulates both gradients into one row.
  run_step({2, 2, 4});
  // 9 was never seeded: AdaGrad leaves it absent, RowWiseAdaGrad inserts it.
  run_step({0, 9});
  ExpectAdaGradRows(expected, engine, tags);
  if (!row_wise)
    ExpectAdaGradRowAbsent(engine, tags, 9);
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
  // zero; the row-wise fallback would keep only the last duplicate instead.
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

std::vector<float> ReadTensor(BaseKV* engine, uint64_t key) {
  std::string value;
  engine->Get(key, value, 0);
  return FloatValues(value);
}

// Point writes and flat AdamW batches race on the same tagged keys. The
// in-place path must not crash, must keep every moment row inside the range the
// gradients can produce, and must never write into a slot another key owns:
// canary rows carry an exact constant that no AdamW update can produce.
void RunAdamWWriteStorm(
    BaseKV* engine,
    const AdamWKeys& tags,
    AdamW* optimizer,
    int64_t dim,
    uint64_t rows,
    int64_t batch_rows,
    int rounds,
    bool with_checkpoint,
    const std::string& checkpoint_path) {
  constexpr uint64_t kCanaryBase = 4096;
  constexpr uint64_t kCanaryRows = 24;
  constexpr uint64_t kFreshBase  = 8192;
  constexpr int kFreshRows       = 8;
  constexpr float kCanaryValue   = 42.0f;
  constexpr float kPutParam      = 1000.0f;
  constexpr float kMaxGrad       = 1.0f;
  constexpr int kUpdaters        = 4;
  constexpr int kPutters         = 2;
  const size_t row_dim           = static_cast<size_t>(dim);

  const std::vector<float> canary(row_dim, kCanaryValue);
  const std::string canary_value = FloatBytes(canary);
  for (uint64_t row = 0; row < kCanaryRows; ++row) {
    for (uint64_t tag : {tags.param, tags.first, tags.second})
      engine->Put(TaggedKey(kCanaryBase + row, tag), canary_value, 0);
  }

  std::atomic<bool> start{false};
  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;
  for (int id = 0; id < kUpdaters; ++id) {
    threads.emplace_back([&, id] {
      std::mt19937 rng(static_cast<uint32_t>(id) * 7919u + 11u);
      std::vector<uint64_t> keys;
      std::vector<float> grads;
      while (!start.load(std::memory_order_acquire))
        std::this_thread::yield();
      for (int round = 0; round < rounds; ++round) {
        const uint64_t first = rng() % rows;
        keys.clear();
        for (int64_t row = 0; row < batch_rows; ++row) {
          keys.push_back(TaggedKey(
              (first + static_cast<uint64_t>(row)) % rows, tags.param));
        }
        if (round % 3 == 0)
          keys.push_back(keys.front());
        grads.resize(keys.size() * row_dim);
        for (size_t row = 0; row < keys.size(); ++row) {
          const float sign = (row % 2 == 0) ? 1.0f : -1.0f;
          for (int64_t col = 0; col < dim; ++col) {
            grads[row * row_dim + static_cast<size_t>(col)] =
                sign * (0.25f + 0.005f * static_cast<float>(col));
          }
        }
        optimizer->UpdateFlat(
            "table",
            keys,
            grads.data(),
            static_cast<int64_t>(keys.size()),
            dim,
            0);
      }
    });
  }
  for (int id = 0; id < kPutters; ++id) {
    threads.emplace_back([&, id] {
      std::mt19937 rng(static_cast<uint32_t>(id) * 104729u + 7u);
      std::vector<float> overlap(row_dim, kPutParam);
      const std::string overlap_value = FloatBytes(overlap);
      std::vector<uint64_t> batch_keys;
      std::vector<base::ConstArray<float>> batch_values;
      while (!start.load(std::memory_order_acquire))
        std::this_thread::yield();
      while (!stop.load(std::memory_order_acquire)) {
        const uint64_t canary_row = kCanaryBase + rng() % kCanaryRows;
        engine->Put(TaggedKey(canary_row, tags.param), canary_value, 0);
        engine->Put(TaggedKey(rng() % rows, tags.param), overlap_value, 0);
        batch_keys.clear();
        batch_values.clear();
        for (uint64_t i = 0; i < 4; ++i) {
          batch_keys.push_back(TaggedKey(
              kCanaryBase + (canary_row + i) % kCanaryRows, tags.param));
          batch_values.emplace_back(canary.data(), static_cast<int>(dim));
        }
        engine->BatchPut(
            base::ConstArray<uint64_t>(batch_keys), &batch_values, 0);
      }
    });
  }
  std::atomic<bool> dump_ok{true};
  std::thread dumper;
  if (with_checkpoint) {
    dumper = std::thread([&] {
      while (!start.load(std::memory_order_acquire))
        std::this_thread::yield();
      for (int round = 0; round < 2 && !stop.load(std::memory_order_acquire);
           ++round) {
        if (!engine->SaveCheckpoint(
                checkpoint_path, R"({"run_id":"adamw-write-storm"})")) {
          dump_ok.store(false);
        }
      }
    });
  }

  start.store(true, std::memory_order_release);
  for (int id = 0; id < kUpdaters; ++id)
    threads[static_cast<size_t>(id)].join();
  stop.store(true, std::memory_order_release);
  for (size_t id = static_cast<size_t>(kUpdaters); id < threads.size(); ++id)
    threads[id].join();
  if (dumper.joinable())
    dumper.join();
  ASSERT_TRUE(dump_ok.load());

  for (uint64_t row = 0; row < kCanaryRows; ++row) {
    for (uint64_t tag : {tags.param, tags.first, tags.second}) {
      const auto values = ReadTensor(engine, TaggedKey(kCanaryBase + row, tag));
      ASSERT_EQ(values.size(), row_dim) << "canary row " << row;
      for (int64_t col = 0; col < dim; ++col) {
        EXPECT_EQ(values[static_cast<size_t>(col)], kCanaryValue)
            << "canary row " << row << " column " << col;
      }
    }
  }
  for (uint64_t row = 0; row < rows; ++row) {
    const auto param  = ReadTensor(engine, TaggedKey(row, tags.param));
    const auto first  = ReadTensor(engine, TaggedKey(row, tags.first));
    const auto second = ReadTensor(engine, TaggedKey(row, tags.second));
    ASSERT_EQ(param.size(), row_dim) << "row " << row;
    ASSERT_EQ(first.size(), row_dim) << "row " << row;
    ASSERT_EQ(second.size(), row_dim) << "row " << row;
    for (int64_t col = 0; col < dim; ++col) {
      const size_t c = static_cast<size_t>(col);
      ASSERT_TRUE(std::isfinite(param[c])) << "row " << row;
      ASSERT_TRUE(std::isfinite(first[c])) << "row " << row;
      ASSERT_TRUE(std::isfinite(second[c])) << "row " << row;
      EXPECT_LE(std::fabs(param[c]), 2.0f * kPutParam) << "row " << row;
      EXPECT_LE(std::fabs(first[c]), kMaxGrad) << "row " << row;
      EXPECT_GE(second[c], 0.0f) << "row " << row;
      EXPECT_LE(second[c], kMaxGrad * kMaxGrad) << "row " << row;
    }
  }

  // The engine still applies an exact reference step once the storm stops; the
  // step tensor holds whatever the concurrent updates reached.
  std::string step_value;
  engine->Get(TaggedKey(AdamW::kStepKey, tags.step), step_value, 0);
  ASSERT_EQ(step_value.size(), sizeof(float));
  const float step = base::ConstArray<float>(step_value).Data()[0] + 1.0f;
  std::unordered_map<uint64_t, RowState> expected;
  for (int64_t i = 0; i < kFreshRows; ++i) {
    RowState state;
    state.param.assign(row_dim, 0.5f + static_cast<float>(i));
    state.first_moment.assign(row_dim, 0.0f);
    state.second_moment.assign(row_dim, 0.0f);
    expected.emplace(kFreshBase + static_cast<uint64_t>(i), std::move(state));
  }
  SeedRows(engine, tags, expected);
  std::vector<uint64_t> fresh_keys;
  std::vector<float> fresh_grads(static_cast<size_t>(kFreshRows) * row_dim);
  for (int64_t i = 0; i < kFreshRows; ++i) {
    fresh_keys.push_back(
        TaggedKey(kFreshBase + static_cast<uint64_t>(i), tags.param));
    for (int64_t col = 0; col < dim; ++col) {
      fresh_grads[static_cast<size_t>(i) * row_dim + static_cast<size_t>(col)] =
          0.1f * static_cast<float>(i + 1) - 0.01f * static_cast<float>(col);
    }
  }
  optimizer->UpdateFlat(
      "table", fresh_keys, fresh_grads.data(), kFreshRows, dim, 0);
  for (int64_t i = 0; i < kFreshRows; ++i) {
    ApplyReferenceAdamW(
        &expected,
        kFreshBase + static_cast<uint64_t>(i),
        fresh_grads.data() + static_cast<size_t>(i) * row_dim,
        dim,
        step);
  }
  ExpectRowsMatch(expected, engine, tags, dim);
}

// read_epochs hands value copies to readers, so the composite engine declines
// the in-place AdamW path and AdamW::UpdateRows takes its own
// fetch/apply/publish fallback. The fallback must fetch owned copies (BatchGet
// can reuse per-thread scratch) and accumulate duplicate keys in input order,
// so every step has to match the reference exactly.
TEST_F(OptimizerKvTest, AdamWCopiedReadsFallBackToReferenceSteps) {
  constexpr int64_t kDim = 8;
  BaseKVConfig config    = DramConfig(32, kDim, "adamw-read-epochs");
  auto engine            = std::make_unique<CountingComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::make_unique<DramValueStore>(config),
      /*num_threads=*/2,
      /*read_epochs=*/true,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  RunAdamWSequence(engine.get(), kDim);
  // The fast path was offered every batch and declined each one.
  EXPECT_EQ(engine->calls, 3);
}

// The flat reader carries a per-item dim. A short item only updates its own
// columns (FillReaderGradRows zero-pads the rest); an oversized item used to be
// silently truncated, so it must be rejected instead.
TEST_F(OptimizerKvTest, AdaGradUpdateValidatesItemDim) {
  constexpr int64_t kDim      = 4;
  constexpr uint64_t kTableId = 21;
  auto engine = MakeEngine(DramConfig(32, kDim, "adagrad-item-dim"));
  AdaGrad optimizer(kLearningRate, kEpsilon);
  EmbeddingTableConfig table_config{32, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

  std::unordered_map<uint64_t, AdaGradRow> rows;
  AdaGradRow row;
  row.param.assign(static_cast<size_t>(kDim), 1.0f);
  row.accum.assign(static_cast<size_t>(kDim), 0.0f);
  rows.emplace(1, row);
  SeedAdaGradRows(engine.get(), tags, rows);

  // Short item: only the first two columns see a gradient.
  {
    const std::vector<float> grad{0.5f, -0.25f};
    auto buffer = MakeParameterReaderBuffer({TaggedKey(1, tags.param)}, {grad});
    const auto* reader =
        reinterpret_cast<const ParameterCompressReader*>(buffer.data());
    ASSERT_EQ(reader->item_size(), 1);
    ASSERT_EQ(reader->item(0)->dim, 2);
    EXPECT_NO_THROW(optimizer.Update("table", reader, 0));

    std::vector<float> padded(grad);
    padded.resize(static_cast<size_t>(kDim), 0.0f);
    ApplyReferenceAdaGrad(&rows[1], padded.data(), kDim);
    ExpectAdaGradRows(rows, engine.get(), tags);
  }

  // Full-width item is still accepted.
  {
    const std::vector<float> grad{0.25f, 0.5f, -0.5f, 1.0f};
    auto buffer = MakeParameterReaderBuffer({TaggedKey(1, tags.param)}, {grad});
    const auto* reader =
        reinterpret_cast<const ParameterCompressReader*>(buffer.data());
    ASSERT_EQ(reader->item(0)->dim, kDim);
    EXPECT_NO_THROW(optimizer.Update("table", reader, 0));
    ApplyReferenceAdaGrad(&rows[1], grad.data(), kDim);
    ExpectAdaGradRows(rows, engine.get(), tags);
  }

  // One column past the table width must throw instead of truncating.
  {
    const std::vector<float> grad{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    auto buffer = MakeParameterReaderBuffer({TaggedKey(1, tags.param)}, {grad});
    const auto* reader =
        reinterpret_cast<const ParameterCompressReader*>(buffer.data());
    ASSERT_EQ(reader->item(0)->dim, kDim + 1);
    EXPECT_THROW(optimizer.Update("table", reader, 0), std::runtime_error);
  }
}

TEST_F(OptimizerKvTest, AdamWFlatStaysConsistentUnderConcurrentWrites) {
  constexpr int64_t kDim      = 128;
  constexpr uint64_t kRows    = 512;
  constexpr int64_t kBatch    = 4096;
  constexpr uint64_t kTableId = 7;
  auto engine = MakeEngine(DramConfig(1024, kDim, "adamw-write-storm"));
  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig table_config{kRows, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  RunAdamWWriteStorm(
      engine.get(),
      MakeAdamWKeys(kTableId),
      &optimizer,
      kDim,
      kRows,
      kBatch,
      /*rounds=*/8,
      /*with_checkpoint=*/false,
      {});
}

TEST_F(OptimizerKvTest,
       AdamWFlatStaysConsistentUnderConcurrentWritesDuringCheckpoint) {
  constexpr int64_t kDim      = 128;
  constexpr uint64_t kRows    = 512;
  constexpr int64_t kBatch    = 4096;
  constexpr uint64_t kTableId = 7;
  auto engine = MakeEngine(DramConfig(1024, kDim, "adamw-storm-checkpoint"));
  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig table_config{kRows, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  RunAdamWWriteStorm(
      engine.get(),
      MakeAdamWKeys(kTableId),
      &optimizer,
      kDim,
      kRows,
      kBatch,
      /*rounds=*/8,
      /*with_checkpoint=*/true,
      (root_ / "adamw-write-storm.ckpt").string());
}

TEST_F(OptimizerKvTest, AdamWFlatStaysConsistentUnderConcurrentWritesOnSsd) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;
  constexpr int64_t kDim      = 128;
  constexpr uint64_t kRows    = 128;
  constexpr int64_t kBatch    = 256;
  constexpr uint64_t kTableId = 7;
  auto engine = MakeEngine(SsdConfig(1024, kDim, "adamw-storm-ssd"));
  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig table_config{kRows, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  RunAdamWWriteStorm(
      engine.get(),
      MakeAdamWKeys(kTableId),
      &optimizer,
      kDim,
      kRows,
      kBatch,
      /*rounds=*/2,
      /*with_checkpoint=*/false,
      {});
}

// DRAM rows are rewritten in place: the two test steps that touch only
// existing rows must not allocate, and the third one falls back for the
// missing key.
TEST_F(OptimizerKvTest, AdaGradFlatUpdatesDramRowsInPlace) {
  constexpr int64_t kDim = 8;
  auto engine =
      std::make_unique<CountingComposite>(DramConfig(32, kDim, "dram-adagrad"));
  RunAdaGradSequence(engine.get(), kDim, /*row_wise=*/false);
  EXPECT_EQ(engine->adagrad_calls, 3);
  EXPECT_EQ(engine->adagrad_in_place, 2);
}

TEST_F(OptimizerKvTest, RowWiseAdaGradFlatUpdatesDramRowsInPlace) {
  constexpr int64_t kDim = 8;
  auto engine =
      std::make_unique<CountingComposite>(DramConfig(32, kDim, "dram-rowwise"));
  RunAdaGradSequence(engine.get(), kDim, /*row_wise=*/true);
  EXPECT_EQ(engine->row_wise_calls, 3);
  EXPECT_EQ(engine->row_wise_in_place, 2);
}

// A fully present DRAM batch must rewrite the existing values, not publish new
// ones: zero store allocations while param and accumulator both change.
TEST_F(OptimizerKvTest, AdaGradFlatDramBatchAllocatesNothing) {
  constexpr int64_t kDim      = 8;
  constexpr uint64_t kTableId = 11;
  BaseKVConfig config         = DramConfig(32, kDim, "dram-adagrad-alloc");
  auto store      = std::make_unique<BlockingDramValueStore>(config);
  auto* store_ptr = store.get();
  auto engine     = std::make_unique<KVEngineComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      /*num_threads=*/2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  AdaGrad optimizer(kLearningRate, kEpsilon);
  EmbeddingTableConfig table_config{32, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

  std::unordered_map<uint64_t, AdaGradRow> rows;
  for (uint64_t key = 0; key < 2; ++key) {
    AdaGradRow row;
    row.param.assign(static_cast<size_t>(kDim), 1.0f + static_cast<float>(key));
    row.accum.assign(static_cast<size_t>(kDim), 0.5f);
    rows.emplace(key, std::move(row));
  }
  SeedAdaGradRows(engine.get(), tags, rows);

  std::vector<uint64_t> keys{
      TaggedKey(0, tags.param), TaggedKey(1, tags.param)};
  std::vector<float> grads(keys.size() * static_cast<size_t>(kDim), 0.25f);
  store_ptr->allocations.store(0);
  optimizer.UpdateFlat("table", keys, grads.data(), 2, kDim, 0);
  EXPECT_EQ(store_ptr->allocations.load(), 0);

  for (uint64_t key = 0; key < 2; ++key)
    ApplyReferenceAdaGrad(&rows[key], grads.data() + key * kDim, kDim);
  ExpectAdaGradRows(rows, engine.get(), tags);
}

// While a dump holds its handle snapshot the fast path must step aside: the
// update goes through the COW write-back, the live rows still see it, and the
// checkpoint keeps the pre-update bytes.
TEST_F(OptimizerKvTest, AdaGradFlatFallsBackDuringCheckpointDump) {
  constexpr int64_t kDim      = 8;
  constexpr uint64_t kTableId = 13;
  const std::string metadata  = R"({"run_id":"adagrad-retention"})";
  BaseKVConfig config         = DramConfig(16, kDim, "retention-adagrad");
  auto store      = std::make_unique<BlockingDramValueStore>(config);
  auto* store_ptr = store.get();
  auto engine     = std::make_unique<CountingComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      /*num_threads=*/2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  AdaGrad optimizer(kLearningRate, kEpsilon);
  EmbeddingTableConfig table_config{16, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

  std::unordered_map<uint64_t, AdaGradRow> initial;
  for (uint64_t key = 0; key < 4; ++key) {
    AdaGradRow row;
    row.param.assign(static_cast<size_t>(kDim), 1.0f + static_cast<float>(key));
    row.accum.assign(static_cast<size_t>(kDim), 0.0f);
    initial.emplace(key, std::move(row));
  }
  SeedAdaGradRows(engine.get(), tags, initial);

  const std::filesystem::path checkpoint = root_ / "adagrad-retention.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(engine->SaveCheckpoint(checkpoint.string(), metadata));
  });
  store_ptr->WaitForRead();

  std::vector<uint64_t> keys{TaggedKey(0, tags.param)};
  std::vector<float> grads(static_cast<size_t>(kDim), 2.0f);
  optimizer.UpdateFlat("table", keys, grads.data(), 1, kDim, 0);
  EXPECT_EQ(engine->adagrad_calls, 1);
  EXPECT_EQ(engine->adagrad_in_place, 0);

  auto updated = initial;
  ApplyReferenceAdaGrad(&updated[0], grads.data(), kDim);
  ExpectAdaGradRows(updated, engine.get(), tags);

  store_ptr->Release();
  dump.join();
  ASSERT_TRUE(saved.load());

  auto restored =
      MakeEngine(DramConfig(16, kDim, "retention-adagrad-restored"));
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  ExpectAdaGradRows(initial, restored.get(), tags);
}

TEST_F(OptimizerKvTest, RowWiseAdaGradFlatFallsBackDuringCheckpointDump) {
  constexpr int64_t kDim      = 8;
  constexpr uint64_t kTableId = 15;
  const std::string metadata  = R"({"run_id":"rowwise-retention"})";
  BaseKVConfig config         = DramConfig(16, kDim, "retention-rowwise");
  auto store      = std::make_unique<BlockingDramValueStore>(config);
  auto* store_ptr = store.get();
  auto engine     = std::make_unique<CountingComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      /*num_threads=*/2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  RowWiseAdaGrad optimizer(kLearningRate, kEpsilon);
  EmbeddingTableConfig table_config{16, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

  std::unordered_map<uint64_t, AdaGradRow> initial;
  for (uint64_t key = 0; key < 4; ++key) {
    AdaGradRow row;
    row.param.assign(static_cast<size_t>(kDim), 1.0f + static_cast<float>(key));
    row.accum.assign(1, 0.0f);
    initial.emplace(key, std::move(row));
  }
  SeedAdaGradRows(engine.get(), tags, initial);

  const std::filesystem::path checkpoint = root_ / "rowwise-retention.ckpt";
  store_ptr->BlockNextRead();
  std::atomic<bool> saved{false};
  std::thread dump([&] {
    saved.store(engine->SaveCheckpoint(checkpoint.string(), metadata));
  });
  store_ptr->WaitForRead();

  std::vector<uint64_t> keys{TaggedKey(0, tags.param)};
  std::vector<float> grads(static_cast<size_t>(kDim), 2.0f);
  optimizer.UpdateFlat("table", keys, grads.data(), 1, kDim, 0);
  EXPECT_EQ(engine->row_wise_calls, 1);
  EXPECT_EQ(engine->row_wise_in_place, 0);

  auto updated = initial;
  ApplyReferenceRowWiseAdaGrad(&updated[0], grads.data(), kDim);
  ExpectAdaGradRows(updated, engine.get(), tags);

  store_ptr->Release();
  dump.join();
  ASSERT_TRUE(saved.load());

  auto restored =
      MakeEngine(DramConfig(16, kDim, "retention-rowwise-restored"));
  ASSERT_TRUE(restored->LoadCheckpoint(checkpoint.string(), metadata));
  ExpectAdaGradRows(initial, restored.get(), tags);
}

// SSD rows are not directly addressable, so the fast path must decline and the
// BatchPut write-back has to keep persisting both tensors.
TEST_F(OptimizerKvTest, AdaGradFlatPersistsOnSsd) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;
  constexpr int64_t kDim = 8;
  auto engine =
      std::make_unique<CountingComposite>(SsdConfig(32, kDim, "ssd-adagrad"));
  RunAdaGradSequence(engine.get(), kDim, /*row_wise=*/false);
  EXPECT_EQ(engine->adagrad_calls, 3);
  EXPECT_EQ(engine->adagrad_in_place, 0);
}

TEST_F(OptimizerKvTest, RowWiseAdaGradFlatPersistsOnSsd) {
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;
  constexpr int64_t kDim = 8;
  auto engine =
      std::make_unique<CountingComposite>(SsdConfig(32, kDim, "ssd-rowwise"));
  RunAdaGradSequence(engine.get(), kDim, /*row_wise=*/true);
  EXPECT_EQ(engine->row_wise_calls, 3);
  EXPECT_EQ(engine->row_wise_in_place, 0);
}

// Verify RowWiseAdaGrad takes the zero-allocation DRAM fast path across
// exact-length DRAM allocators (where 4-byte accumulators preserve their
// requested byte length) for both UpdateFlat and Update reader paths with
// duplicate keys.
TEST_F(OptimizerKvTest, RowWiseAdaGradDramFastPathWorksAcrossAllocators) {
  constexpr int64_t kDim      = 10;
  constexpr uint64_t kTableId = 25;
  const std::vector<std::string> allocators{
      "PERSIST_LOOP_SLAB", "CONCURRENT_SLAB_MEMORY_POOL", "R2_SLAB"};

  for (const std::string& allocator : allocators) {
    SCOPED_TRACE("allocator=" + allocator);
    BaseKVConfig config = DramConfig(32, kDim, "rowwise-alloc-" + allocator);
    config.json_config_["value"]["dram_allocator"]["type"] = allocator;
    auto store      = std::make_unique<BlockingDramValueStore>(config);
    auto* store_ptr = store.get();
    auto engine     = std::make_unique<CountingComposite>(
        std::make_unique<DramUnorderedMapIndex>(config),
        std::move(store),
        /*num_threads=*/2,
        /*read_epochs=*/false,
        /*retired_rows_limit=*/65536,
        /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

    RowWiseAdaGrad optimizer(kLearningRate, kEpsilon);
    EmbeddingTableConfig table_config{32, static_cast<uint64_t>(kDim)};
    table_config.table_id = kTableId;
    optimizer.Init({"table"}, table_config, engine.get());
    const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

    std::unordered_map<uint64_t, AdaGradRow> expected;
    for (uint64_t key = 1; key <= 4; ++key) {
      AdaGradRow row;
      row.param.assign(
          static_cast<size_t>(kDim), 0.5f * static_cast<float>(key));
      row.accum.assign(1, 0.25f * static_cast<float>(key));
      expected.emplace(key, std::move(row));
    }
    SeedAdaGradRows(engine.get(), tags, expected);
    store_ptr->allocations.store(0);

    // Step 1: UpdateFlat with duplicate key.
    {
      const std::vector<uint64_t> raw_keys{1, 2, 1, 3};
      std::vector<uint64_t> tagged;
      std::vector<float> grads(raw_keys.size() * static_cast<size_t>(kDim));
      for (size_t i = 0; i < raw_keys.size(); ++i) {
        tagged.push_back(TaggedKey(raw_keys[i], tags.param));
        for (int64_t col = 0; col < kDim; ++col) {
          grads[i * static_cast<size_t>(kDim) + static_cast<size_t>(col)] =
              0.1f * static_cast<float>(i + 1) -
              0.02f * static_cast<float>(col);
        }
      }
      optimizer.UpdateFlat(
          "table",
          tagged,
          grads.data(),
          static_cast<int64_t>(raw_keys.size()),
          kDim,
          0);
      for (size_t i = 0; i < raw_keys.size(); ++i) {
        ApplyReferenceRowWiseAdaGrad(
            &expected[raw_keys[i]],
            grads.data() + i * static_cast<size_t>(kDim),
            kDim);
      }
      ExpectAdaGradRows(expected, engine.get(), tags);
    }

    // Step 2: Update (reader path) with duplicate key.
    {
      const std::vector<uint64_t> raw_keys{2, 4, 2};
      std::vector<uint64_t> tagged;
      std::vector<std::vector<float>> grads;
      for (size_t i = 0; i < raw_keys.size(); ++i) {
        tagged.push_back(TaggedKey(raw_keys[i], tags.param));
        std::vector<float> g(static_cast<size_t>(kDim));
        for (int64_t col = 0; col < kDim; ++col) {
          g[static_cast<size_t>(col)] =
              -0.05f * static_cast<float>(i + 1) +
              0.03f * static_cast<float>(col);
        }
        grads.push_back(std::move(g));
      }
      auto buffer = MakeParameterReaderBuffer(tagged, grads);
      const auto* reader =
          reinterpret_cast<const ParameterCompressReader*>(buffer.data());
      optimizer.Update("table", reader, 0);
      for (size_t i = 0; i < raw_keys.size(); ++i) {
        ApplyReferenceRowWiseAdaGrad(
            &expected[raw_keys[i]], grads[i].data(), kDim);
      }
      ExpectAdaGradRows(expected, engine.get(), tags);
    }

    EXPECT_EQ(engine->row_wise_calls, 2);
    EXPECT_EQ(engine->row_wise_in_place, 2);
    EXPECT_EQ(store_ptr->allocations.load(), 0);
  }
}

// R2_SLAB rounds a 40 B (dim 10) row to jemalloc's 48 B class. The fast path
// must compare against the registered table size, not the rounded slot size,
// and batch-publish missing rows through one allocation/write pass.
TEST_F(OptimizerKvTest, AdamWFlatUsesFastPathOnR2SlabNonSizeClassRows) {
  constexpr int64_t kDim      = 10;
  constexpr uint64_t kTableId = 27;
  BaseKVConfig config         = DramConfig(32, kDim, "adamw-r2-dim10");
  config.json_config_["value"]["dram_allocator"]["type"] = "R2_SLAB";
  auto store      = std::make_unique<BlockingDramValueStore>(config);
  auto* store_ptr = store.get();
  auto engine     = std::make_unique<CountingComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::move(store),
      /*num_threads=*/2,
      /*read_epochs=*/false,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig table_config{32, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;
  optimizer.Init({"table"}, table_config, engine.get());
  const AdamWKeys tags = MakeAdamWKeys(kTableId);

  std::unordered_map<uint64_t, RowState> expected;
  for (uint64_t key = 0; key < 4; ++key) {
    RowState row;
    row.param.assign(
        static_cast<size_t>(kDim), 0.1f * static_cast<float>(key + 1));
    row.first_moment.assign(static_cast<size_t>(kDim), 0.0f);
    row.second_moment.assign(static_cast<size_t>(kDim), 0.0f);
    expected.emplace(key, std::move(row));
  }
  SeedRows(engine.get(), tags, expected);

  const std::vector<uint64_t> raw_keys{1, 1, 2, 5};
  std::vector<uint64_t> tagged;
  std::vector<float> grads(raw_keys.size() * static_cast<size_t>(kDim));
  for (size_t row = 0; row < raw_keys.size(); ++row) {
    tagged.push_back(TaggedKey(raw_keys[row], tags.param));
    for (int64_t col = 0; col < kDim; ++col) {
      grads[row * static_cast<size_t>(kDim) + static_cast<size_t>(col)] =
          0.05f * static_cast<float>(row + 1) - 0.01f * static_cast<float>(col);
    }
  }

  store_ptr->allocations.store(0);
  optimizer.UpdateFlat("table", tagged, grads.data(), raw_keys.size(), kDim, 0);
  for (size_t row = 0; row < raw_keys.size(); ++row) {
    ApplyReferenceAdamW(
        &expected,
        raw_keys[row],
        grads.data() + row * static_cast<size_t>(kDim),
        kDim,
        1.0f);
  }
  ExpectRowsMatch(expected, engine.get(), tags, kDim);
  // Only the missing key's parameter and both moments plus the step scalar
  // are allocated; existing rows are rewritten in place.
  EXPECT_EQ(store_ptr->allocations.load(), 4);

  store_ptr->allocations.store(0);
  const std::vector<uint64_t> existing{0, 1, 2};
  std::vector<uint64_t> existing_tagged;
  std::vector<float> existing_grads(
      existing.size() * static_cast<size_t>(kDim));
  for (size_t row = 0; row < existing.size(); ++row) {
    existing_tagged.push_back(TaggedKey(existing[row], tags.param));
    for (int64_t col = 0; col < kDim; ++col) {
      existing_grads[row * static_cast<size_t>(kDim) +
                     static_cast<size_t>(col)] =
          -0.02f * static_cast<float>(row + 1) +
          0.005f * static_cast<float>(col);
    }
  }
  optimizer.UpdateFlat(
      "table",
      existing_tagged,
      existing_grads.data(),
      existing.size(),
      kDim,
      0);
  for (size_t row = 0; row < existing.size(); ++row) {
    ApplyReferenceAdamW(
        &expected,
        existing[row],
        existing_grads.data() + row * static_cast<size_t>(kDim),
        kDim,
        2.0f);
  }
  ExpectRowsMatch(expected, engine.get(), tags, kDim);
  // Existing rows stay in place; only the step scalar is allocated.
  EXPECT_EQ(store_ptr->allocations.load(), 1);
  EXPECT_EQ(engine->calls, 2);
}

// Exercise AdamW::Update (reader path), empty batch step progression,
// dimension-mismatch rejection, and multi-table tag isolation on the
// read_epochs=true copied-read fallback path.
TEST_F(OptimizerKvTest, AdamWCopiedReadsFallbackEdgeCases) {
  constexpr int64_t kDim       = 6;
  constexpr uint64_t kTableAId = 31;
  constexpr uint64_t kTableBId = 32;
  BaseKVConfig config          = DramConfig(32, kDim, "adamw-fallback-edges");
  auto engine                  = std::make_unique<CountingComposite>(
      std::make_unique<DramUnorderedMapIndex>(config),
      std::make_unique<DramValueStore>(config),
      /*num_threads=*/2,
      /*read_epochs=*/true,
      /*retired_rows_limit=*/65536,
      /*value_size_hint=*/static_cast<size_t>(kDim) * sizeof(float));

  AdamW optimizer(kLearningRate, kBeta1, kBeta2, kEpsilon, kWeightDecay);
  EmbeddingTableConfig cfg_a{32, static_cast<uint64_t>(kDim)};
  cfg_a.table_id = kTableAId;
  EmbeddingTableConfig cfg_b{32, static_cast<uint64_t>(kDim)};
  cfg_b.table_id = kTableBId;
  optimizer.Init({"table_a"}, cfg_a, engine.get());
  optimizer.Init({"table_b"}, cfg_b, engine.get());

  const AdamWKeys tags_a = MakeAdamWKeys(kTableAId);
  const AdamWKeys tags_b = MakeAdamWKeys(kTableBId);

  std::unordered_map<uint64_t, RowState> expected_a;
  std::unordered_map<uint64_t, RowState> expected_b;
  for (uint64_t key = 1; key <= 3; ++key) {
    RowState a;
    a.param.assign(static_cast<size_t>(kDim), 0.2f * static_cast<float>(key));
    a.first_moment.assign(static_cast<size_t>(kDim), 0.0f);
    a.second_moment.assign(static_cast<size_t>(kDim), 0.0f);
    expected_a.emplace(key, std::move(a));

    RowState b;
    b.param.assign(static_cast<size_t>(kDim), -0.4f * static_cast<float>(key));
    b.first_moment.assign(static_cast<size_t>(kDim), 0.0f);
    b.second_moment.assign(static_cast<size_t>(kDim), 0.0f);
    expected_b.emplace(key, std::move(b));
  }
  SeedRows(engine.get(), tags_a, expected_a);
  SeedRows(engine.get(), tags_b, expected_b);

  float step_a = 0.0f;
  // Step 1: AdamW::Update reader path with duplicate key (2, 2) and absent key
  // (7).
  {
    const std::vector<uint64_t> raw_keys{2, 2, 7};
    std::vector<uint64_t> tagged;
    std::vector<std::vector<float>> grads;
    for (size_t i = 0; i < raw_keys.size(); ++i) {
      tagged.push_back(TaggedKey(raw_keys[i], tags_a.param));
      std::vector<float> g(static_cast<size_t>(kDim));
      for (int64_t col = 0; col < kDim; ++col) {
        g[static_cast<size_t>(col)] =
            0.15f * static_cast<float>(i + 1) - 0.01f * static_cast<float>(col);
      }
      grads.push_back(std::move(g));
    }
    auto buffer = MakeParameterReaderBuffer(tagged, grads);
    const auto* reader =
        reinterpret_cast<const ParameterCompressReader*>(buffer.data());
    optimizer.Update("table_a", reader, 0);
    step_a += 1.0f;
    for (size_t i = 0; i < raw_keys.size(); ++i) {
      ApplyReferenceAdamW(
          &expected_a, raw_keys[i], grads[i].data(), kDim, step_a);
    }
    ExpectRowsMatch(expected_a, engine.get(), tags_a, kDim);
    // table_b must be completely untouched.
    ExpectRowsMatch(expected_b, engine.get(), tags_b, kDim);
  }

  // Step 2: empty UpdateFlat still advances table_a's step counter.
  {
    const std::vector<uint64_t> empty_keys;
    const float dummy = 0.0f;
    optimizer.UpdateFlat("table_a", empty_keys, &dummy, 0, kDim, 0);
    step_a += 1.0f;
  }

  // Step 3: follow-up UpdateFlat observes the incremented step (step_a == 3).
  {
    const std::vector<uint64_t> tagged{TaggedKey(1, tags_a.param)};
    const std::vector<float> grad(static_cast<size_t>(kDim), 0.3f);
    optimizer.UpdateFlat("table_a", tagged, grad.data(), 1, kDim, 0);
    step_a += 1.0f;
    ApplyReferenceAdamW(&expected_a, 1, grad.data(), kDim, step_a);
    ExpectRowsMatch(expected_a, engine.get(), tags_a, kDim);
  }

  // Wrong-table key tag and mismatched reader dim must throw.
  {
    const std::vector<uint64_t> wrong_tag{TaggedKey(1, tags_a.param)};
    const std::vector<float> grad(static_cast<size_t>(kDim), 0.1f);
    EXPECT_THROW(
        optimizer.UpdateFlat("table_b", wrong_tag, grad.data(), 1, kDim, 0),
        std::runtime_error);
  }
  {
    const std::vector<float> short_grad{0.1f, 0.2f};
    auto buffer =
        MakeParameterReaderBuffer({TaggedKey(1, tags_a.param)}, {short_grad});
    const auto* reader =
        reinterpret_cast<const ParameterCompressReader*>(buffer.data());
    EXPECT_THROW(optimizer.Update("table_a", reader, 0), std::runtime_error);
  }
  ExpectRowsMatch(expected_b, engine.get(), tags_b, kDim);
}

// Verify AdaGrad::Update rejects negative item->dim and that DRAM in-place
// execution matches SSD COW writeback bit-for-bit on duplicate keys.
TEST_F(OptimizerKvTest, AdaGradRejectsNegativeDimAndMatchesSsdParity) {
  constexpr int64_t kDim      = 4;
  constexpr uint64_t kTableId = 29;
  auto dram_engine = MakeEngine(DramConfig(32, kDim, "adagrad-neg-dim-dram"));
  AdaGrad neg_opt(kLearningRate, kEpsilon);
  EmbeddingTableConfig cfg{32, static_cast<uint64_t>(kDim)};
  cfg.table_id = kTableId;
  neg_opt.Init({"table"}, cfg, dram_engine.get());
  const AdaGradKeys tags = MakeAdaGradKeys(kTableId);

  // Craft a reader item with negative dim directly.
  auto buffer = MakeParameterReaderBuffer(
      {TaggedKey(1, tags.param)}, {std::vector<float>{0.5f}});
  auto* item = reinterpret_cast<ParameterCompressItem*>(
      buffer.data() + sizeof(int) + sizeof(int));
  item->dim = -1;
  const auto* reader =
      reinterpret_cast<const ParameterCompressReader*>(buffer.data());
  EXPECT_THROW(neg_opt.Update("table", reader, 0), std::runtime_error);

  std::string reason;
  if (!test_utils::CanUseIoUring(&reason))
    GTEST_SKIP() << reason;

  // Compare DRAM fast path vs SSD fallback bit-for-bit across both optimizers.
  for (bool row_wise : {false, true}) {
    SCOPED_TRACE(row_wise ? "row_wise" : "full_adagrad");
    auto dram = std::make_unique<CountingComposite>(
        DramConfig(32, kDim, row_wise ? "parity-dram-rw" : "parity-dram-full"));
    auto ssd = std::make_unique<CountingComposite>(
        SsdConfig(32, kDim, row_wise ? "parity-ssd-rw" : "parity-ssd-full"));
    std::unique_ptr<Optimizer> opt_dram =
        row_wise
            ? std::unique_ptr<Optimizer>(
                  std::make_unique<RowWiseAdaGrad>(kLearningRate, kEpsilon))
            : std::unique_ptr<Optimizer>(
                  std::make_unique<AdaGrad>(kLearningRate, kEpsilon));
    std::unique_ptr<Optimizer> opt_ssd =
        row_wise
            ? std::unique_ptr<Optimizer>(
                  std::make_unique<RowWiseAdaGrad>(kLearningRate, kEpsilon))
            : std::unique_ptr<Optimizer>(
                  std::make_unique<AdaGrad>(kLearningRate, kEpsilon));
    opt_dram->Init({"table"}, cfg, dram.get());
    opt_ssd->Init({"table"}, cfg, ssd.get());

    std::unordered_map<uint64_t, AdaGradRow> seed;
    for (uint64_t key = 0; key < 4; ++key) {
      AdaGradRow row;
      row.param.assign(
          static_cast<size_t>(kDim), 0.75f + 0.25f * static_cast<float>(key));
      row.accum.assign(row_wise ? 1 : static_cast<size_t>(kDim), 0.1f);
      seed.emplace(key, std::move(row));
    }
    SeedAdaGradRows(dram.get(), tags, seed);
    SeedAdaGradRows(ssd.get(), tags, seed);

    const std::vector<uint64_t> batch_keys{
        TaggedKey(0, tags.param),
        TaggedKey(2, tags.param),
        TaggedKey(0, tags.param),
        TaggedKey(3, tags.param)};
    const std::vector<float> batch_grads{
        0.5f,
        -0.25f,
        0.1f,
        0.4f,
        -0.3f,
        0.2f,
        0.6f,
        -0.1f,
        0.2f,
        0.7f,
        -0.5f,
        0.15f,
        0.8f,
        0.1f,
        -0.4f,
        0.25f};
    opt_dram->UpdateFlat("table", batch_keys, batch_grads.data(), 4, kDim, 0);
    opt_ssd->UpdateFlat("table", batch_keys, batch_grads.data(), 4, kDim, 0);

    for (uint64_t key = 0; key < 4; ++key) {
      std::string dram_p, ssd_p, dram_a, ssd_a;
      dram->Get(TaggedKey(key, tags.param), dram_p, 0);
      ssd->Get(TaggedKey(key, tags.param), ssd_p, 0);
      dram->Get(TaggedKey(key, tags.accum), dram_a, 0);
      ssd->Get(TaggedKey(key, tags.accum), ssd_a, 0);
      EXPECT_EQ(dram_p, ssd_p) << "param mismatch on key " << key;
      EXPECT_EQ(dram_a, ssd_a) << "accum mismatch on key " << key;
    }
  }
}

// Copied-read paths (read_epochs and SSD) make the composite engine decline
// the in-place SGD update, so SGD::UpdateFlat must fetch owned rows, apply
// duplicates in input order, and publish the updated rows back with BatchPut.
TEST_F(OptimizerKvTest, SgdFlatFallbackPersistsCopiedReadUpdates) {
  constexpr int64_t kDim      = 4;
  constexpr uint64_t kTableId = 37;
  const size_t row_bytes      = static_cast<size_t>(kDim) * sizeof(float);
  const uint64_t tag          = MakeTensorTag(kTableId, 0, 1);
  EmbeddingTableConfig table_config{64, static_cast<uint64_t>(kDim)};
  table_config.table_id = kTableId;

  auto run_case = [&](BaseKV* engine, const std::string& label) {
    SCOPED_TRACE(label);
    SGD optimizer(kLearningRate);
    optimizer.Init({"table"}, table_config, engine);

    std::unordered_map<uint64_t, std::vector<float>> expected;
    expected[0] = {1.0f, 2.0f, 3.0f, 4.0f};
    expected[1] = {-1.0f, 0.5f, 2.0f, -3.0f};
    for (const auto& entry : expected) {
      engine->Put(TaggedKey(entry.first, tag), FloatBytes(entry.second), 0);
    }

    const std::vector<uint64_t> raw_keys = {0, 2, 0, 1, 2, 3};
    for (int step = 0; step < 3; ++step) {
      std::vector<uint64_t> keys;
      keys.reserve(raw_keys.size());
      std::vector<float> grads(static_cast<size_t>(raw_keys.size()) * kDim);
      for (size_t row = 0; row < raw_keys.size(); ++row) {
        keys.push_back(TaggedKey(raw_keys[row], tag));
        auto& param = expected[raw_keys[row]];
        if (param.empty())
          param.assign(static_cast<size_t>(kDim), 0.0f);
        for (int64_t col = 0; col < kDim; ++col) {
          const float grad = (step + 1) * 0.1f * static_cast<float>(row + 1) -
                             0.01f * static_cast<float>(col);
          grads[row * kDim + static_cast<size_t>(col)] = grad;
          param[static_cast<size_t>(col)] -= kLearningRate * grad;
        }
      }
      optimizer.UpdateFlat(
          "table", keys, grads.data(), raw_keys.size(), kDim, 0);

      for (const auto& entry : expected) {
        std::string value;
        engine->Get(TaggedKey(entry.first, tag), value, 0);
        ASSERT_EQ(value.size(), row_bytes)
            << "key=" << entry.first << " step=" << step;
        const auto actual = FloatValues(value);
        for (int64_t col = 0; col < kDim; ++col) {
          EXPECT_NEAR(actual[static_cast<size_t>(col)],
                      entry.second[static_cast<size_t>(col)],
                      1e-6f)
              << "key=" << entry.first << " step=" << step << " col=" << col;
        }
      }
    }
  };

  {
    BaseKVConfig config = DramConfig(64, kDim, "sgd-dram-inplace");
    auto engine         = std::make_unique<CountingComposite>(
        std::make_unique<DramUnorderedMapIndex>(config),
        std::make_unique<DramValueStore>(config),
        /*num_threads=*/2,
        /*read_epochs=*/false,
        /*retired_rows_limit=*/65536,
        row_bytes);
    run_case(engine.get(), "dram_in_place");
  }
  {
    BaseKVConfig config = DramConfig(64, kDim, "sgd-dram-read-epochs");
    auto engine         = std::make_unique<CountingComposite>(
        std::make_unique<DramUnorderedMapIndex>(config),
        std::make_unique<DramValueStore>(config),
        /*num_threads=*/2,
        /*read_epochs=*/true,
        /*retired_rows_limit=*/65536,
        row_bytes);
    run_case(engine.get(), "dram_read_epochs");
  }
  std::string reason;
  if (!test_utils::CanUseIoUring(&reason)) {
    GTEST_SKIP() << reason;
  }
  {
    BaseKVConfig config = SsdConfig(64, kDim, "sgd-ssd-read-epochs");
    config.json_config_["read_epochs"] = true;
    auto engine = std::make_unique<CountingComposite>(config);
    run_case(engine.get(), "ssd_read_epochs");
  }
}

TEST_F(OptimizerKvTest, AdamWRejectsTableId63SentinelCollision) {
  auto engine =
      std::make_unique<CountingComposite>(DramConfig(32, 4, "tag-adamw-63"));
  AdamW optimizer(0.01f);
  EmbeddingTableConfig config;
  config.table_id       = 63;
  config.num_embeddings = 16;
  config.embedding_dim  = 4;
  EXPECT_THROW(optimizer.Init({"t63"}, config, engine.get()),
               std::runtime_error);
}

TEST_F(OptimizerKvTest, UpdateFlatChecksEveryKeyTag) {
  auto engine =
      std::make_unique<CountingComposite>(DramConfig(32, 4, "tag-check-all"));
  EmbeddingTableConfig config;
  config.table_id       = 1;
  config.num_embeddings = 16;
  config.embedding_dim  = 4;
  const std::vector<float> grads(8, 0.1f);

  {
    EmbeddingTableConfig c = config;
    c.table_id             = 1;
    SGD sgd(0.01f);
    ASSERT_GT(sgd.Init({"t_sgd"}, c, engine.get()), 0);
    const TAG_TYPE good_tag = MakeTensorTag(1, 0, 1);
    const TAG_TYPE bad_tag  = static_cast<TAG_TYPE>(good_tag + 1);
    const std::vector<uint64_t> bad_keys{
        TaggedKey(1, good_tag), TaggedKey(2, bad_tag)};
    EXPECT_THROW(sgd.UpdateFlat("t_sgd", bad_keys, grads.data(), 2, 4, 0),
                 std::runtime_error);
  }
  {
    EmbeddingTableConfig c = config;
    c.table_id             = 2;
    AdaGrad adagrad(0.01f, 1e-8f);
    ASSERT_GT(adagrad.Init({"t_ada"}, c, engine.get()), 0);
    const TAG_TYPE good_tag = MakeTensorTag(2, 0, 2);
    const TAG_TYPE bad_tag  = static_cast<TAG_TYPE>(good_tag + 1);
    const std::vector<uint64_t> bad_keys{
        TaggedKey(1, good_tag), TaggedKey(2, bad_tag)};
    EXPECT_THROW(adagrad.UpdateFlat("t_ada", bad_keys, grads.data(), 2, 4, 0),
                 std::runtime_error);
  }
  {
    EmbeddingTableConfig c = config;
    c.table_id             = 3;
    RowWiseAdaGrad rw(0.01f, 1e-8f);
    ASSERT_GT(rw.Init({"t_rw"}, c, engine.get()), 0);
    const TAG_TYPE good_tag = MakeTensorTag(3, 0, 2);
    const TAG_TYPE bad_tag  = static_cast<TAG_TYPE>(good_tag + 1);
    const std::vector<uint64_t> bad_keys{
        TaggedKey(1, good_tag), TaggedKey(2, bad_tag)};
    EXPECT_THROW(rw.UpdateFlat("t_rw", bad_keys, grads.data(), 2, 4, 0),
                 std::runtime_error);
  }
  {
    EmbeddingTableConfig c = config;
    c.table_id             = 4;
    AdamW adamw(0.01f);
    ASSERT_GT(adamw.Init({"t_adamw"}, c, engine.get()), 0);
    const TAG_TYPE good_tag =
        MakeTensorTag(4, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
    const TAG_TYPE bad_tag = static_cast<TAG_TYPE>(good_tag + 1);
    const std::vector<uint64_t> bad_keys{
        TaggedKey(1, good_tag), TaggedKey(2, bad_tag)};
    EXPECT_THROW(adamw.UpdateFlat("t_adamw", bad_keys, grads.data(), 2, 4, 0),
                 std::runtime_error);
  }
}

} // namespace
