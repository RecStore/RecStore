#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <memory>
#include <stdexcept>
#include "sparse_tensor.h"
#include "ps/base/base_client.h"
#include "ps/base/parameters.h"

using ::ParameterCompressReader;
using recstore::EmbeddingTableConfig;

class Optimizer {
protected:
  std::unordered_map<std::string, SparseTensor*> tensor_map_;
  // #400: each tensor tag encodes table_id, so tables only share keys when they
  // were registered under the same backend table_id. Rejecting that keeps a
  // misconfiguration from silently merging two tables' optimizer state.
  std::unordered_map<uint64_t, std::string> table_id_owners_;

  void ValidateAndClaimTableId(uint64_t table_id,
                               const std::vector<std::string>& table_name,
                               const char* optimizer_name) {
    const auto owner = table_id_owners_.find(table_id);
    const std::string* expected =
        (owner != table_id_owners_.end()) ? &owner->second : nullptr;
    for (const auto& name : table_name) {
      if (expected == nullptr) {
        expected = &name;
      } else if (name != *expected) {
        throw std::runtime_error(
            std::string(optimizer_name) + " table_id " +
            std::to_string(table_id) + " is already registered as '" +
            *expected + "', so '" + name +
            "' would share its keys (RecStore issue #400)");
      }
    }
    if (expected != nullptr && owner == table_id_owners_.end()) {
      table_id_owners_.emplace(table_id, *expected);
    }
  }

public:
  virtual ~Optimizer() {
    for (auto& pair : tensor_map_) {
      delete pair.second;
    }
  }

  virtual int Init(const std::vector<std::string> table_name,
                   const EmbeddingTableConfig& config,
                   BaseKV* base_kv)   = 0;
  virtual int TensorsPerTable() const = 0;

  // Learning rate applied by this optimizer. Returns a negative value when the
  // optimizer does not expose a single scalar rate, so callers can skip the
  // client/server consistency check instead of failing every update.
  virtual float LearningRate() const { return -1.0f; }

  virtual void Update(std::string table,
                      const ParameterCompressReader* reader,
                      unsigned tid) = 0;
  virtual void UpdateFlat(
      std::string table,
      const base::ConstArray<uint64_t>& keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      unsigned tid) = 0;
};

class SGD : public Optimizer {
private:
  float learning_rate_;

public:
  explicit SGD(float lr = 0.01) : learning_rate_(lr) {}
  float LearningRate() const override { return learning_rate_; }

  int Init(const std::vector<std::string> table_name,
           const EmbeddingTableConfig& config,
           BaseKV* base_kv) override;
  int TensorsPerTable() const override { return 1; }
  void Update(std::string table,
              const ParameterCompressReader* reader,
              unsigned tid) override;
  void UpdateFlat(std::string table,
                  const base::ConstArray<uint64_t>& keys,
                  const float* grads,
                  int64_t num_rows,
                  int64_t embedding_dim,
                  unsigned tid) override;
};

class AdaGrad : public Optimizer {
private:
  float learning_rate_;
  float epsilon_;

public:
  explicit AdaGrad(float lr = 0.01, float epsilon = 1e-10)
      : learning_rate_(lr), epsilon_(epsilon) {}
  float LearningRate() const override { return learning_rate_; }

  int Init(const std::vector<std::string> table_name,
           const EmbeddingTableConfig& config,
           BaseKV* base_kv) override;
  int TensorsPerTable() const override { return 2; }
  void Update(std::string table,
              const ParameterCompressReader* reader,
              unsigned tid) override;
  void UpdateFlat(std::string table,
                  const base::ConstArray<uint64_t>& keys,
                  const float* grads,
                  int64_t num_rows,
                  int64_t embedding_dim,
                  unsigned tid) override;

private:
  void UpdateFlatRows(std::string table,
                      const base::ConstArray<uint64_t>& keys,
                      const float* const* grad_rows,
                      int64_t num_rows,
                      int64_t embedding_dim,
                      unsigned tid);
};

class RowWiseAdaGrad : public Optimizer {
private:
  float learning_rate_;
  float epsilon_;

public:
  explicit RowWiseAdaGrad(float lr = 0.01, float epsilon = 1e-10)
      : learning_rate_(lr), epsilon_(epsilon) {}
  float LearningRate() const override { return learning_rate_; }

  int Init(const std::vector<std::string> table_name,
           const EmbeddingTableConfig& config,
           BaseKV* base_kv) override;
  int TensorsPerTable() const override { return 2; }
  void Update(std::string table,
              const ParameterCompressReader* reader,
              unsigned tid) override;
  void UpdateFlat(std::string table,
                  const base::ConstArray<uint64_t>& keys,
                  const float* grads,
                  int64_t num_rows,
                  int64_t embedding_dim,
                  unsigned tid) override;

private:
  void UpdateFlatRows(std::string table,
                      const base::ConstArray<uint64_t>& keys,
                      const float* const* grad_rows,
                      int64_t num_rows,
                      int64_t embedding_dim,
                      unsigned tid);
};

// Sparse AdamW keeps first/second moments and a persisted step counter in
// RecStore.  Updates are applied to rows present in the submitted sparse
// gradient (the same sparse visibility contract as the existing optimizers).
class AdamW : public Optimizer {
private:
  float learning_rate_;
  float beta1_;
  float beta2_;
  float epsilon_;
  float weight_decay_;

  void UpdateRows(const std::string& table,
                  const uint64_t* keys,
                  const float* grads,
                  int64_t num_rows,
                  int64_t embedding_dim,
                  unsigned tid);

public:
  // Roles index into MakeTensorTag(table_id, role, kTensorsPerTable). The
  // values are part of the checkpoint key layout: changing them requires
  // bumping kCheckpointOptimizerLayout.
  enum TensorRole : int {
    kTensorParameter    = 0,
    kTensorFirstMoment  = 1,
    kTensorSecondMoment = 2,
    kTensorStep         = 3,
  };
  static constexpr int kTensorsPerTable = 4;
  // Key id of the persisted step scalar; its tag is kTensorStep. The offline
  // checkpoint migrator asserts its own copy of this value.
  static constexpr uint64_t kStepKey =
      (std::numeric_limits<uint64_t>::max() >> 8);
  static_assert(kTensorStep + 1 == kTensorsPerTable,
                "AdamW roles must cover every tensor of the table");
  explicit AdamW(float lr           = 0.001,
                 float beta1        = 0.9,
                 float beta2        = 0.98,
                 float epsilon      = 1e-8,
                 float weight_decay = 0.0)
      : learning_rate_(lr),
        beta1_(beta1),
        beta2_(beta2),
        epsilon_(epsilon),
        weight_decay_(weight_decay) {}
  float LearningRate() const override { return learning_rate_; }

  int Init(const std::vector<std::string> table_name,
           const EmbeddingTableConfig& config,
           BaseKV* base_kv) override;
  int TensorsPerTable() const override { return kTensorsPerTable; }
  void Update(std::string table,
              const ParameterCompressReader* reader,
              unsigned tid) override;
  void UpdateFlat(std::string table,
                  const base::ConstArray<uint64_t>& keys,
                  const float* grads,
                  int64_t num_rows,
                  int64_t embedding_dim,
                  unsigned tid) override;
};

std::unique_ptr<Optimizer> CreateOptimizer(const json& config);
