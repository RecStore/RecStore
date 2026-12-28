#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "base/array.h"
#include "storage/kv_engine/base_kv.h"

namespace recstore::embedding {

// Numeric profile returned by the table. Framework adapters translate this
// map into their native dictionary type; the table itself stays free of any
// Python or framework dependency.
using Profile = std::map<std::string, double>;

// Borrowed view of a uint64 key batch. Keeps the table implementation free of
// framework-specific array types while still allowing the binding to pass a
// numpy buffer without copying.
struct KeySpan {
  const uint64_t* values = nullptr;
  size_t count           = 0;

  KeySpan() = default;
  KeySpan(const uint64_t* values, size_t count)
      : values(values), count(count) {}
  explicit KeySpan(base::ConstArray<uint64_t> keys)
      : values(keys.Data()), count(static_cast<size_t>(keys.Size())) {}

  const uint64_t* data() const { return values; }
  size_t size() const { return count; }
  bool empty() const { return count == 0; }
  uint64_t operator[](size_t index) const { return values[index]; }
  base::ConstArray<uint64_t> AsConstArray() const {
    return base::ConstArray<uint64_t>(values, static_cast<int>(count));
  }
};

struct IndexedTableConfig {
  int64_t capacity      = 0;
  int64_t embedding_dim = 0;
  int num_threads       = 1;
  int index_prefetch    = 16;
};

// In-process embedding table on top of BaseKV.
//
// The table owns the embedding-specific semantics: stable row ids, the
// [int64 row_id | float embedding] row layout, missing-row allocation,
// sparse optimizers and checkpoint state. The storage engine is injected, so
// a new engine, value store or index can be selected without changing this
// class or its Python binding.
class IndexedEmbeddingTable {
public:
  static constexpr int64_t kAdamSlotBlockRows = 65536;
  static constexpr int64_t kRowPrefixFloats =
      static_cast<int64_t>(sizeof(int64_t) / sizeof(float));

  // Single source of truth for the stored row size. Framework adapters use
  // this to validate an injected engine config without knowing the layout.
  static int64_t RowBytes(int64_t embedding_dim) {
    return (embedding_dim + kRowPrefixFloats) *
           static_cast<int64_t>(sizeof(float));
  }

  struct AdamSlotBlock {
    explicit AdamSlotBlock(int64_t dim, bool initialize = true)
        : elements(static_cast<size_t>(kAdamSlotBlockRows) *
                   static_cast<size_t>(dim)),
          values(new float[elements * 2]) {
      if (initialize) {
        std::memset(values.get(), 0, elements * 2 * sizeof(float));
      }
    }

    size_t elements;
    std::unique_ptr<float[]> values;
  };

  struct DirectRowRef {
    uint64_t key    = 0;
    const char* row = nullptr;
  };

  struct AdamUpdateStats {
    uint64_t index_lookup_ns     = 0;
    uint64_t index_lookup_max_ns = 0;
    uint64_t engine_get_ns       = 0;
    uint64_t row_validate_ns     = 0;
    uint64_t slot_alloc_ns       = 0;
    uint64_t math_ns             = 0;
    bool direct_row_update       = false;
    bool direct_row_fallback     = false;
  };

  struct RestoredIndexedState {
    int64_t next_row_index = 0;
    uint64_t active_rows   = 0;
    uint64_t adam_step     = 0;
    float adam_beta1_t     = 1.0f;
    float adam_beta2_t     = 1.0f;
    int64_t slot_rows      = 0;
    std::vector<int64_t> free_rows;
    std::vector<float> exp_avg;
    std::vector<float> exp_avg_sq;
  };

  struct BulkInsertStats {
    uint64_t pack_ns          = 0;
    uint64_t engine_insert_ns = 0;
    uint64_t slot_prepare_ns  = 0;
    uint64_t total_ns         = 0;
    std::array<uint64_t, 6> bulk_cpu_ns{};
    std::array<uint64_t, 6> bulk_max_ns{};
  };

  IndexedEmbeddingTable(std::unique_ptr<BaseKV> engine,
                        const IndexedTableConfig& config);
  ~IndexedEmbeddingTable();

  IndexedEmbeddingTable(const IndexedEmbeddingTable&)            = delete;
  IndexedEmbeddingTable& operator=(const IndexedEmbeddingTable&) = delete;

  int64_t capacity_rows() const { return capacity; }
  int64_t embedding_dim() const { return dim; }
  int64_t row_floats() const { return storage_dim; }
  int worker_count() const { return num_threads; }

  int EffectiveWorkers(size_t rows) const;
  Profile SetMinRowsPerWorker(int rows);
  Profile WorkerPolicy() const;
  int64_t AllocateRowIndex();
  void ClearAdamSlotRow(int64_t row_index);
  void EnsureAdamSlotRows(int64_t rows);
  void EnsureDirectRows(int64_t rows);
  float* AdamSlotPtr(int64_t row_index, bool squared);
  void EnableAdamSlots();

  bool ApplySgdUpdateParallel(KeySpan keys, const float* grads, float lr);
  bool ApplyAdamWTFUpdateParallel(
      KeySpan keys,
      const float* grads,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      AdamUpdateStats* stats);
  bool ApplyAdamWTFUpdateRowsParallel(
      KeySpan keys,
      const int64_t* row_indices,
      const float* grads,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      AdamUpdateStats* stats);
  bool ApplyAdamWTFUpdateRowsTwoBatchesParallel(
      KeySpan keys_a,
      const int64_t* row_indices_a,
      const float* grads_a,
      KeySpan keys_b,
      const int64_t* row_indices_b,
      const float* grads_b,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      AdamUpdateStats* stats);

  // Reads rows and reports misses through `found`. `indices` receives the
  // stable row id (-1 on a miss), `values` receives [rows, dim] floats.
  Profile LookupIndexed(
      base::ConstArray<uint64_t> keys,
      int64_t* indices,
      float* values,
      bool* found,
      bool allocate_missing,
      bool collect_profile);

  // Reads values only. When `missing_positions` is non-null it receives the
  // compact ascending positions of missing rows, and `missing_count` receives
  // their count. `row_indices` is optional; when present the stable row id is
  // returned alongside each value and validated.
  Profile LookupValues(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t* missing_positions,
      int64_t* row_indices,
      bool collect_profile,
      uint64_t* missing_count);

  // Looks up values, allocates stable row ids for misses and asks the caller
  // to provide initial rows for them. The initializer must write
  // `rows * dim` floats into `out`.
  Profile LookupValuesInitMissing(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t* row_indices,
      int64_t* missing_positions,
      const std::function<void(const int64_t* ids, float* out, size_t rows)>&
          initializer);

  int64_t Size();
  void Snapshot(std::vector<int64_t>* ids,
                std::vector<int64_t>* indices,
                std::vector<float>* values);
  int64_t DeleteKeys(const std::vector<uint64_t>& requested_keys,
                     bool reset_allocator);
  int64_t Clear();
  void Put(base::ConstArray<uint64_t> keys,
           const int64_t* indices,
           const float* values);
  BulkInsertStats BulkInsert(base::ConstArray<uint64_t> keys,
                             const int64_t* indices,
                             const float* values);
  BulkInsertStats BulkInsertLocked(base::ConstArray<uint64_t> keys,
                                   const int64_t* indices,
                                   const float* values);

  std::vector<int64_t> NormalizedFreeRows();
  bool WriteIndexedState(const std::filesystem::path& state_path,
                         const std::string& metadata);
  RestoredIndexedState ReadIndexedState(const std::filesystem::path& state_path,
                                        const std::string& expected_metadata);
  void ValidateRestoredRows(const RestoredIndexedState& state);
  bool WriteIndexedManifest(
      const std::filesystem::path& checkpoint_path,
      const std::filesystem::path& temp_path,
      const std::string& metadata,
      const std::string& kv_filename,
      const std::string& state_filename);
  bool
  SaveCheckpoint(const std::string& checkpoint, const std::string& metadata);
  bool LoadCheckpoint(const std::string& checkpoint,
                      const std::string& expected_metadata);

  Profile SgdUpdate(base::ConstArray<uint64_t> keys,
                    const float* grads,
                    double lr,
                    bool collect_profile);
  Profile AdamWUpdate(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool collect_profile);
  Profile AdamWUpdateTwoBatches(
      base::ConstArray<uint64_t> keys_a,
      const float* grads_a,
      base::ConstArray<uint64_t> keys_b,
      const float* grads_b,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool collect_profile);
  Profile AdamWUpdateRows(
      base::ConstArray<uint64_t> keys,
      const int64_t* row_indices,
      const float* grads,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool collect_profile);
  Profile AdamWUpdateRowsTwoBatches(
      base::ConstArray<uint64_t> keys_a,
      const int64_t* row_indices_a,
      const float* grads_a,
      base::ConstArray<uint64_t> keys_b,
      const int64_t* row_indices_b,
      const float* grads_b,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool collect_profile);
  Profile OptimizerStateStats() const;
  Profile SetAdamExecution(bool vectorized, int prefetch_distance);
  Profile StorageStats();

private:
  std::vector<int64_t> ExistingRows(base::ConstArray<uint64_t> keys);
  void ReconcileRows(base::ConstArray<uint64_t> keys,
                     const std::vector<int64_t>& old_indices,
                     const int64_t* indices);
  int64_t DeleteKeysLocked(const std::vector<uint64_t>& requested_keys,
                           bool reset_allocator);

  std::unique_ptr<BaseKV> kv;
  int64_t capacity;
  int64_t dim;
  int64_t storage_dim;
  int num_threads;
  std::atomic<int> min_rows_per_worker{256};
  int index_prefetch     = 16;
  int64_t next_row_index = 0;
  std::vector<int64_t> free_row_indices;
  uint64_t adam_step         = 0;
  float adam_beta1_t         = 1.0f;
  float adam_beta2_t         = 1.0f;
  bool adam_vectorized       = false;
  int adam_prefetch_distance = 0;
  bool eager_adam_slots      = false;
  std::vector<std::unique_ptr<AdamSlotBlock>> adam_slot_blocks;
  std::vector<DirectRowRef> direct_rows;
  std::vector<std::vector<BaseKV::DirectFixedRow>> worker_rows_scratch;
  std::vector<BaseKV::DirectFixedRow> inserted_rows_scratch;
  std::unique_ptr<bool[]> found_scratch;
  size_t found_scratch_rows = 0;
  std::vector<int64_t> row_indices_scratch;
  std::vector<uint64_t> merged_keys_scratch;
  std::vector<int64_t> merged_row_indices_scratch;
  std::vector<float> merged_grads_scratch;
  std::mutex mu;
};

} // namespace recstore::embedding
