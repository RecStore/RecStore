#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "optimizer/optimizer.h"

namespace {

class InMemoryKV final : public BaseKV {
public:
  InMemoryKV() : BaseKV(BaseKVConfig{}) {}

  void Get(uint64_t key, std::string& value, unsigned) override {
    const auto it = values_.find(key);
    value         = it == values_.end() ? std::string() : it->second;
  }

  void Put(uint64_t key, const std::string_view& value, unsigned) override {
    values_[key] = std::string(value);
  }

  void BatchGet(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned) override {
    values->clear();
    values->reserve(keys.Size());
    for (const auto key : keys) {
      const auto it = values_.find(key);
      if (it == values_.end()) {
        values->emplace_back();
      } else {
        values->emplace_back(it->second);
      }
    }
  }

  std::vector<float> ReadFloats(uint64_t key) {
    std::string value;
    Get(key, value, 0);
    return base::ConstArray<float>(value).ToVector();
  }

private:
  std::unordered_map<uint64_t, std::string> values_;
};

// Records the table-layer value lengths declared by SparseTensor::init.
class RecordingKV final : public BaseKV {
public:
  RecordingKV() : BaseKV(BaseKVConfig{}) {}

  void Get(uint64_t, std::string& value, unsigned) override { value.clear(); }
  void Put(uint64_t, const std::string_view&, unsigned) override {}
  void BatchGet(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned) override {
    values->assign(static_cast<size_t>(keys.Size()), base::ConstArray<float>());
  }
  void RegisterTableValueSize(uint8_t tag, size_t value_bytes) override {
    sizes_[tag] = value_bytes;
  }

  const std::unordered_map<uint8_t, size_t>& sizes() const { return sizes_; }

private:
  std::unordered_map<uint8_t, size_t> sizes_;
};

TEST(OptimizerTableValueSizeTest, RegistersFixedRowBytesPerTensorTag) {
  RecordingKV kv;
  SGD sgd(0.1f);
  const int tag = sgd.Init({"table"}, EmbeddingTableConfig{100, 10, 3}, &kv);
  EXPECT_EQ(tag, 3);
  ASSERT_EQ(kv.sizes().count(3), 1u);
  EXPECT_EQ(kv.sizes().at(3), 40u);

  RecordingKV adam_kv;
  AdamW adamw;
  const int param_tag =
      adamw.Init({"table"}, EmbeddingTableConfig{100, 10, 5}, &adam_kv);
  EXPECT_EQ(param_tag, 20);
  EXPECT_EQ(adam_kv.sizes().at(20), 40u); // parameter
  EXPECT_EQ(adam_kv.sizes().at(21), 40u); // first moment
  EXPECT_EQ(adam_kv.sizes().at(22), 40u); // second moment
  EXPECT_EQ(adam_kv.sizes().at(23), 4u);  // scalar step
}

uint64_t TaggedKey(uint64_t key, TAG_TYPE tag) {
  constexpr int tag_bits = sizeof(TAG_TYPE) * 8;
  constexpr int shift    = sizeof(uint64_t) * 8 - tag_bits;
  return (static_cast<uint64_t>(tag) << shift) | key;
}

TEST(OptimizerFactoryTest, SelectsConfiguredOptimizerAndRejectsUnknownType) {
  auto adagrad = CreateOptimizer(json{
      {"type", "AdaGrad"},
      {"learning_rate", 0.01},
      {"epsilon", 1e-8},
  });
  EXPECT_NE(dynamic_cast<AdaGrad*>(adagrad.get()), nullptr);
  EXPECT_THROW(
      CreateOptimizer(json{
          {"type", "AdaGrad"},
          {"learning_rate", 0.01},
          {"epsilon", -1.0},
      }),
      std::invalid_argument);
  auto optimizer = CreateOptimizer(json{
      {"type", "RowWiseAdagrad"},
      {"learning_rate", 0.001},
      {"epsilon", 1e-8},
  });
  EXPECT_NE(dynamic_cast<RowWiseAdaGrad*>(optimizer.get()), nullptr);
  auto adamw = CreateOptimizer(json{
      {"type", "AdamW"},
      {"learning_rate", 0.001},
      {"beta1", 0.9},
      {"beta2", 0.98},
      {"epsilon", 1e-8},
      {"weight_decay", 0.1},
  });
  EXPECT_NE(dynamic_cast<AdamW*>(adamw.get()), nullptr);
  EXPECT_THROW(
      CreateOptimizer(json{{"type", "Adam"}, {"learning_rate", 0.001}}),
      std::invalid_argument);
}

TEST(AdamWTest, MatchesTwoStepBiasCorrectedFormulaAndPersistsState) {
  constexpr float learning_rate   = 0.001f;
  constexpr float beta1           = 0.9f;
  constexpr float beta2           = 0.98f;
  constexpr float epsilon         = 1e-8f;
  constexpr float weight_decay    = 0.1f;
  constexpr int64_t embedding_dim = 2;
  constexpr uint64_t key          = 7;
  constexpr uint64_t step_key     = (std::numeric_limits<uint64_t>::max() >> 8);

  InMemoryKV kv;
  const std::vector<float> initial{1.0f, -2.0f};
  kv.Put(key,
         std::string(reinterpret_cast<const char*>(initial.data()),
                     initial.size() * sizeof(float)),
         0);

  const std::vector<uint64_t> keys{key};
  const std::vector<float> first_grad{3.0f, 4.0f};
  {
    AdamW optimizer(learning_rate, beta1, beta2, epsilon, weight_decay);
    optimizer.Init({"table"}, EmbeddingTableConfig{16, embedding_dim}, &kv);
    optimizer.UpdateFlat("table", keys, first_grad.data(), 1, embedding_dim, 0);
  }

  std::vector<float> m(embedding_dim), v(embedding_dim), expected = initial;
  for (int i = 0; i < embedding_dim; ++i) {
    m[i]        = (1.0f - beta1) * first_grad[i];
    v[i]        = (1.0f - beta2) * first_grad[i] * first_grad[i];
    expected[i] = (1.0f - learning_rate * weight_decay) * expected[i] -
                  learning_rate * (m[i] / (1.0f - beta1)) /
                      (std::sqrt(v[i] / (1.0f - beta2)) + epsilon);
  }
  auto actual = kv.ReadFloats(key);
  ASSERT_EQ(actual.size(), expected.size());
  for (int i = 0; i < embedding_dim; ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-6);
  }
  EXPECT_FLOAT_EQ(
      kv.ReadFloats(TaggedKey(
          step_key,
          MakeTensorTag(0, AdamW::kTensorStep, AdamW::kTensorsPerTable)))[0],
      1.0f);

  // Recreating the optimizer models a PS restart after its KV checkpoint is
  // restored. The next update must resume at step 2.
  AdamW restarted_optimizer(learning_rate, beta1, beta2, epsilon, weight_decay);
  restarted_optimizer.Init(
      {"table"}, EmbeddingTableConfig{16, embedding_dim}, &kv);
  const std::vector<float> second_grad{1.0f, -2.0f};
  restarted_optimizer.UpdateFlat(
      "table", keys, second_grad.data(), 1, embedding_dim, 0);
  for (int i = 0; i < embedding_dim; ++i) {
    m[i] = beta1 * m[i] + (1.0f - beta1) * second_grad[i];
    v[i] = beta2 * v[i] + (1.0f - beta2) * second_grad[i] * second_grad[i];
    expected[i] =
        (1.0f - learning_rate * weight_decay) * expected[i] -
        learning_rate * (m[i] / (1.0f - std::pow(beta1, 2.0f))) /
            (std::sqrt(v[i] / (1.0f - std::pow(beta2, 2.0f))) + epsilon);
  }
  actual = kv.ReadFloats(key);
  for (int i = 0; i < embedding_dim; ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-6);
  }
  EXPECT_FLOAT_EQ(
      kv.ReadFloats(TaggedKey(
          step_key,
          MakeTensorTag(0, AdamW::kTensorStep, AdamW::kTensorsPerTable)))[0],
      2.0f);
}

TEST(AdamWTest, VectorizedWideRowsMatchTheScalarFormula) {
  constexpr float learning_rate   = 0.001f;
  constexpr float beta1           = 0.9f;
  constexpr float beta2           = 0.98f;
  constexpr float epsilon         = 1e-8f;
  constexpr float weight_decay    = 0.1f;
  constexpr int64_t embedding_dim = 19; // AVX2 body + scalar tail
  constexpr int rows              = 2;

  InMemoryKV kv;
  const std::vector<uint64_t> keys{7, 9};
  std::vector<std::vector<float>> initial(
      rows, std::vector<float>(embedding_dim));
  for (int row = 0; row < rows; ++row) {
    for (int64_t col = 0; col < embedding_dim; ++col) {
      initial[row][col] =
          0.05f * static_cast<float>(row + 1) * static_cast<float>(col) - 0.7f;
    }
    kv.Put(keys[row],
           std::string(reinterpret_cast<const char*>(initial[row].data()),
                       initial[row].size() * sizeof(float)),
           0);
  }

  AdamW optimizer(learning_rate, beta1, beta2, epsilon, weight_decay);
  optimizer.Init({"table"}, EmbeddingTableConfig{16, embedding_dim}, &kv);

  std::vector<std::vector<float>> grads(
      2, std::vector<float>(rows * embedding_dim));
  for (int step = 0; step < 2; ++step) {
    for (int row = 0; row < rows; ++row) {
      for (int64_t col = 0; col < embedding_dim; ++col) {
        grads[step][row * embedding_dim + col] =
            static_cast<float>(step + 1) * 0.01f *
                static_cast<float>((col * 3 + row) % 7) -
            0.03f;
      }
    }
    optimizer.UpdateFlat(
        "table", keys, grads[step].data(), rows, embedding_dim, 0);
  }

  std::vector<std::vector<float>> moment1(
      rows, std::vector<float>(embedding_dim));
  std::vector<std::vector<float>> moment2(
      rows, std::vector<float>(embedding_dim));
  std::vector<std::vector<float>> expected = initial;
  for (int step = 1; step <= 2; ++step) {
    const float bias1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float bias2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    for (int row = 0; row < rows; ++row) {
      for (int64_t col = 0; col < embedding_dim; ++col) {
        const float grad  = grads[step - 1][row * embedding_dim + col];
        moment1[row][col] = beta1 * moment1[row][col] + (1.0f - beta1) * grad;
        moment2[row][col] =
            beta2 * moment2[row][col] + (1.0f - beta2) * grad * grad;
        expected[row][col] =
            (1.0f - learning_rate * weight_decay) * expected[row][col] -
            learning_rate * (moment1[row][col] / bias1) /
                (std::sqrt(moment2[row][col] / bias2) + epsilon);
      }
    }
  }

  for (int row = 0; row < rows; ++row) {
    const auto actual = kv.ReadFloats(keys[row]);
    ASSERT_EQ(actual.size(), expected[row].size());
    for (size_t col = 0; col < actual.size(); ++col) {
      EXPECT_NEAR(actual[col], expected[row][col], 1e-5);
    }
  }
}

TEST(AdamWTest, KeepsTablesWithDistinctIdsInSeparateKeySpaces) {
  constexpr int64_t embedding_dim = 2;
  constexpr uint64_t key          = 7;
  constexpr uint64_t step_key     = (std::numeric_limits<uint64_t>::max() >> 8);

  InMemoryKV kv;
  AdamW optimizer(0.001f, 0.9f, 0.98f, 1e-8f, 0.1f);
  EmbeddingTableConfig first{16, embedding_dim};
  EmbeddingTableConfig second{16, embedding_dim};
  second.table_id      = 1;
  const auto first_tag = MakeTensorTag(
      first.table_id, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
  const auto second_tag = MakeTensorTag(
      second.table_id, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
  ASSERT_EQ(optimizer.Init({"first"}, first, &kv), static_cast<int>(first_tag));
  ASSERT_EQ(optimizer.Init({"second"}, second, &kv),
            static_cast<int>(second_tag));

  const std::vector<uint64_t> first_keys{TaggedKey(key, first_tag)};
  const std::vector<float> first_grad{1.0f, 1.0f};
  optimizer.UpdateFlat(
      "first", first_keys, first_grad.data(), 1, embedding_dim, 0);
  const std::vector<uint64_t> second_keys{TaggedKey(key, second_tag)};
  const std::vector<float> second_grad{-2.0f, -2.0f};
  optimizer.UpdateFlat(
      "second", second_keys, second_grad.data(), 1, embedding_dim, 0);

  // Same row id and same step: each table owns its own parameter, moments and
  // step counter.
  const auto first_param  = kv.ReadFloats(TaggedKey(key, first_tag));
  const auto second_param = kv.ReadFloats(TaggedKey(key, second_tag));
  ASSERT_EQ(first_param.size(), embedding_dim);
  ASSERT_EQ(second_param.size(), embedding_dim);
  EXPECT_NE(first_param[0], second_param[0]);
  EXPECT_NE(first_param[1], second_param[1]);
  // Moments live in their own per-table tags as well.
  const auto first_moment  = kv.ReadFloats(TaggedKey(
      key,
      MakeTensorTag(0, AdamW::kTensorFirstMoment, AdamW::kTensorsPerTable)));
  const auto second_moment = kv.ReadFloats(TaggedKey(
      key,
      MakeTensorTag(1, AdamW::kTensorFirstMoment, AdamW::kTensorsPerTable)));
  ASSERT_EQ(first_moment.size(), embedding_dim);
  ASSERT_EQ(second_moment.size(), embedding_dim);
  EXPECT_NEAR(first_moment[0], 0.1f, 1e-6);
  EXPECT_NEAR(second_moment[0], -0.2f, 1e-6);
  EXPECT_FLOAT_EQ(
      kv.ReadFloats(TaggedKey(
          step_key,
          MakeTensorTag(0, AdamW::kTensorStep, AdamW::kTensorsPerTable)))[0],
      1.0f);
  EXPECT_FLOAT_EQ(
      kv.ReadFloats(TaggedKey(
          step_key,
          MakeTensorTag(1, AdamW::kTensorStep, AdamW::kTensorsPerTable)))[0],
      1.0f);
}

TEST(AdamWTest, RejectsSecondNameSharingOneTableId) {
  InMemoryKV kv;
  AdamW optimizer(0.001f, 0.9f, 0.98f, 1e-8f, 0.1f);
  optimizer.Init({"table_a"}, EmbeddingTableConfig{16, 2}, &kv);
  // Two names under one table_id would still map onto the same tags.
  EXPECT_THROW(optimizer.Init({"table_b"}, EmbeddingTableConfig{16, 2}, &kv),
               std::runtime_error);
}

TEST(AdamWTest, RejectsTableIdThatOverflowsTheEightBitTag) {
  InMemoryKV kv;
  AdamW optimizer(0.001f, 0.9f, 0.98f, 1e-8f, 0.1f);
  EmbeddingTableConfig last{16, 2};
  last.table_id = 62;
  // table_id 63 puts kStepKey at 0xFFFFFFFFFFFFFFFF (index INVALID sentinel),
  // so 62 is the last valid table_id under the 8-bit key layout.
  EXPECT_EQ(optimizer.Init({"last"}, last, &kv),
            static_cast<int>(MakeTensorTag(62, 0, 4)));

  EmbeddingTableConfig invalid_sentinel{16, 2};
  invalid_sentinel.table_id = 63;
  EXPECT_THROW(optimizer.Init({"sentinel"}, invalid_sentinel, &kv),
               std::runtime_error);

  EmbeddingTableConfig overflow{16, 2};
  overflow.table_id = 64;
  // The tag must fail loudly instead of wrapping around to table 0.
  EXPECT_THROW(optimizer.Init({"overflow"}, overflow, &kv), std::runtime_error);
}

TEST(AdamWTest, RejectsClientKeysTaggedForAnotherTable) {
  InMemoryKV kv;
  AdamW optimizer(0.001f, 0.9f, 0.98f, 1e-8f, 0.1f);
  EmbeddingTableConfig config{16, 2};
  config.table_id = 1;
  const auto table_tag =
      MakeTensorTag(1, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
  const auto foreign_tag =
      MakeTensorTag(2, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
  const std::vector<float> grad{1.0f, 1.0f};
  optimizer.Init({"table"}, config, &kv);
  const std::vector<uint64_t> keys{TaggedKey(7, foreign_tag)};
  EXPECT_THROW(optimizer.UpdateFlat("table", keys, grad.data(), 1, 2, 0),
               std::runtime_error);
  const std::vector<uint64_t> own_keys{TaggedKey(7, table_tag)};
  EXPECT_NO_THROW(
      optimizer.UpdateFlat("table", own_keys, grad.data(), 1, 2, 0));
}

TEST(AdamWTest, AllowsSingleTableWithNonZeroTableId) {
  InMemoryKV kv;
  AdamW optimizer(0.001f, 0.9f, 0.98f, 1e-8f, 0.1f);
  EmbeddingTableConfig config{16, 2};
  config.table_id = 5;
  // A fused table may be registered under any backend table id; the returned
  // parameter tag carries it.
  EXPECT_EQ(optimizer.Init({"fused"}, config, &kv),
            static_cast<int>(MakeTensorTag(
                5, AdamW::kTensorParameter, AdamW::kTensorsPerTable)));
}

TEST(AdamWTest, AllowsReRegisteringTheSameTable) {
  InMemoryKV kv;
  AdamW optimizer(0.001f, 0.9f, 0.98f, 1e-8f, 0.1f);
  optimizer.Init({"table"}, EmbeddingTableConfig{16, 2}, &kv);
  // Ranks and restarts re-register the same table; only a different name is
  // rejected.
  EXPECT_NO_THROW(optimizer.Init({"table"}, EmbeddingTableConfig{16, 2}, &kv));
}

TEST(RowWiseAdaGradTest, MatchesTwoStepFormulaAndInitializesMissingRows) {
  constexpr float learning_rate   = 0.001f;
  constexpr float epsilon         = 1e-8f;
  constexpr int64_t embedding_dim = 2;
  constexpr uint64_t key          = 7;

  InMemoryKV kv;
  RowWiseAdaGrad optimizer(learning_rate, epsilon);
  optimizer.Init({"table"}, EmbeddingTableConfig{16, embedding_dim}, &kv);

  const std::vector<uint64_t> keys{key};
  const std::vector<float> first_grad{3.0f, 4.0f};
  optimizer.UpdateFlat("table", keys, first_grad.data(), 1, embedding_dim, 0);

  const float first_accumulator = 12.5f;
  const float first_scale =
      learning_rate / (std::sqrt(first_accumulator) + epsilon);
  const std::vector<float> expected_first{
      -first_scale * first_grad[0], -first_scale * first_grad[1]};
  const auto first_value = kv.ReadFloats(key);
  ASSERT_EQ(first_value.size(), expected_first.size());
  EXPECT_NEAR(first_value[0], expected_first[0], 1e-7);
  EXPECT_NEAR(first_value[1], expected_first[1], 1e-7);

  const auto first_state =
      kv.ReadFloats(TaggedKey(key, static_cast<TAG_TYPE>(MOMENT_1)));
  ASSERT_EQ(first_state.size(), 1);
  EXPECT_FLOAT_EQ(first_state[0], first_accumulator);

  const std::vector<float> second_grad{1.0f, -2.0f};
  optimizer.UpdateFlat("table", keys, second_grad.data(), 1, embedding_dim, 0);

  const float second_accumulator = first_accumulator + 2.5f;
  const float second_scale =
      learning_rate / (std::sqrt(second_accumulator) + epsilon);
  const auto second_value = kv.ReadFloats(key);
  ASSERT_EQ(second_value.size(), expected_first.size());
  EXPECT_NEAR(
      second_value[0], expected_first[0] - second_scale * second_grad[0], 1e-7);
  EXPECT_NEAR(
      second_value[1], expected_first[1] - second_scale * second_grad[1], 1e-7);

  const auto second_state =
      kv.ReadFloats(TaggedKey(key, static_cast<TAG_TYPE>(MOMENT_1)));
  ASSERT_EQ(second_state.size(), 1);
  EXPECT_FLOAT_EQ(second_state[0], second_accumulator);
}

TEST(OptimizerTableIdTest, RejectsDuplicateTableIdAcrossOptimizers) {
  EmbeddingTableConfig cfg;
  cfg.table_id       = 3;
  cfg.num_embeddings = 16;
  cfg.embedding_dim  = 4;

  {
    InMemoryKV kv;
    SGD sgd(0.01f);
    sgd.Init({"table_a"}, cfg, &kv);
    EXPECT_NO_THROW(sgd.Init({"table_a"}, cfg, &kv));
    EXPECT_THROW(sgd.Init({"table_b"}, cfg, &kv), std::runtime_error);
  }
  {
    InMemoryKV kv;
    AdaGrad adagrad(0.01f, 1e-8f);
    adagrad.Init({"table_a"}, cfg, &kv);
    EXPECT_NO_THROW(adagrad.Init({"table_a"}, cfg, &kv));
    EXPECT_THROW(adagrad.Init({"table_b"}, cfg, &kv), std::runtime_error);
  }
  {
    InMemoryKV kv;
    RowWiseAdaGrad rowwise(0.01f, 1e-8f);
    rowwise.Init({"table_a"}, cfg, &kv);
    EXPECT_NO_THROW(rowwise.Init({"table_a"}, cfg, &kv));
    EXPECT_THROW(rowwise.Init({"table_b"}, cfg, &kv), std::runtime_error);
  }
  {
    InMemoryKV kv;
    SGD sgd(0.01f);
    EXPECT_THROW(sgd.Init({"table_a", "table_b"}, cfg, &kv),
                 std::runtime_error);
  }
  {
    InMemoryKV kv;
    AdaGrad adagrad(0.01f, 1e-8f);
    EXPECT_THROW(adagrad.Init({"table_a", "table_b"}, cfg, &kv),
                 std::runtime_error);
  }
  {
    InMemoryKV kv;
    RowWiseAdaGrad rowwise(0.01f, 1e-8f);
    EXPECT_THROW(rowwise.Init({"table_a", "table_b"}, cfg, &kv),
                 std::runtime_error);
  }
}

} // namespace
