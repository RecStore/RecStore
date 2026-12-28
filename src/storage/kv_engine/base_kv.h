#pragma once
#include <boost/coroutine2/all.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "base/array.h"
#include "base/json.h"
#include "base/log.h"

using boost::coroutines2::coroutine;

// #define XMH_SIMPLE_MALLOC

struct BaseKVConfig {
  int num_threads_ = 0;
  json json_config_; // add your custom config in this field
};
/*
KVEngineComposite uses the nested configuration format:
{
  "engine_type": "KVEngineComposite",
  "capacity": 1000000,
  "index": {"type": "DRAM_EXTENDIBLE_HASH"},
  "value": {
    "type": "DRAM_VALUE_STORE",
    "path": "/tmp/recstore/value",
    "default_value_size_hint": 128,
    "dram_allocator": {
      "type": "PERSIST_LOOP_SLAB",
      "capacity_bytes": 128000000
    }
  }
}

ResolveEngine returns the matching factory name; engine_type defaults to
KVEngineComposite when omitted.
Field validation happens in each engine constructor. KVEngineComposite rejects
legacy top-level fields such as path/index_type/value_type and nested file_path.
*/

class BaseKV {
public:
  virtual ~BaseKV() {}

  explicit BaseKV(const BaseKVConfig& config){};

  virtual void Util() {
    std::cout << "BaseKV Util: no impl" << std::endl;
    return;
  }
  virtual std::string ExtraResultFields() const { return ""; }
  virtual void ResetStats() {}
  virtual void Get(const uint64_t key, std::string& value, unsigned tid) = 0;
  virtual bool Exists(const uint64_t key, unsigned tid) {
    std::string value;
    Get(key, value, tid);
    return !value.empty();
  }

  virtual void
  Put(const uint64_t key, const std::string_view& value, unsigned tid) = 0;

  // Default fallback for engines without a native batched write. Callers may
  // use BatchPut on any BaseKV implementation; KVEngineComposite overrides
  // this with a single batched index/value-store write.
  //
  // A caller-side size mismatch is a programming error, not an empty batch:
  // throwing keeps transport handlers (which already map exceptions to an
  // error status) from reporting success while dropping writes.
  virtual void BatchPut(base::ConstArray<uint64_t> keys,
                        std::vector<base::ConstArray<float>>* values,
                        unsigned tid) {
    if (values == nullptr || keys.Size() != static_cast<int>(values->size())) {
      throw std::invalid_argument("BaseKV::BatchPut keys/values size mismatch");
    }
    if (keys.Size() == 0) {
      return;
    }
    // Optimizers rely on BatchPut to persist rows that BatchGet returned as
    // copies. Engines without a batched write still need those writes.
    for (int i = 0; i < keys.Size(); ++i) {
      const auto& value = (*values)[i];
      Put(keys[i],
          std::string_view(reinterpret_cast<const char*>(value.Data()),
                           static_cast<size_t>(value.Size()) * sizeof(float)),
          tid);
    }
  }

  virtual void BatchPut(coroutine<void>::push_type& sink,
                        base::ConstArray<uint64_t> keys,
                        std::vector<base::ConstArray<float>>* values,
                        unsigned tid) {
    (void)sink;
    BatchPut(keys, values, tid);
  };

  virtual uint64_t BatchDelete(base::ConstArray<uint64_t> keys, unsigned tid) {
    (void)keys;
    (void)tid;
    return 0;
  }

  // Fills exactly keys.Size() entries in input order; by contract a miss is an
  // empty ConstArray (KVEnginePetKV still CHECK-fails on a miss). The callee
  // owns the element storage: it may alias a per-thread scratch buffer (which
  // the next BatchGet on that thread reuses) or a value-store slot (which a
  // concurrent Put/UPDATE or an eviction can overwrite). No view outlives the
  // call; copy the rows first if they must be kept.
  virtual void BatchGet(base::ConstArray<uint64_t> keys,
                        std::vector<base::ConstArray<float>>* values,
                        unsigned tid) = 0;

  // Optional table-layer contract: the owner of the key space (the optimizer)
  // registers the fixed byte length of every value under an 8-bit key tag.
  // Engines whose allocator reports rounded slot capacities (jemalloc size
  // classes) use the registered length for reads instead of treating the
  // capacity as the value length, and reject writes whose size disagrees.
  // Engines without table metadata keep the default no-op.
  virtual void RegisterTableValueSize(uint8_t tag, size_t value_bytes) {
    (void)tag;
    (void)value_bytes;
  }

  struct BatchGetFlatStats {
    std::uint64_t index_lookup_ns = 0;
    std::uint64_t zero_fill_ns    = 0;
    std::uint64_t row_copy_ns     = 0;
    std::uint64_t missing_rows    = 0;
  };

  // Sub-stage breakdown of ApplySgdUpdateFlat. Only filled when the caller
  // passes a non-null pointer, so the hot path stays untouched otherwise.
  struct UpdateFlatStats {
    std::uint64_t tag_ns           = 0;
    std::uint64_t batch_get_ns     = 0;
    std::uint64_t index_lookup_ns  = 0;
    std::uint64_t store_read_ns    = 0;
    std::uint64_t writeback_ns     = 0;
    std::uint64_t missing_write_ns = 0;
    std::uint64_t missing_alloc_ns = 0;
    std::uint64_t missing_index_ns = 0;
    std::uint64_t missing_track_ns = 0;
    std::uint64_t missing_rows     = 0;
  };

  // positions points to a caller-owned buffer for compact missing-row
  // positions. Entries are zero-based row indices into the original keys, not
  // key values. Positions are returned in ascending input order, including
  // every occurrence of a missing key.
  //
  // capacity is measured in uint64_t elements, not bytes. KVEngineComposite
  // requires capacity >= num_rows when this output is requested.
  //
  // On success, count is the number of positions written. Only
  // positions[0, count) is valid; remaining elements need not be modified or
  // cleared.
  struct MissingPositionsOutput {
    std::uint64_t* positions = nullptr;
    size_t capacity          = 0;
    size_t count             = 0;
  };

  struct BulkLoadStats {
    std::uint64_t prepare_ns         = 0;
    std::uint64_t value_alloc_ns     = 0;
    std::uint64_t handle_validate_ns = 0;
    std::uint64_t index_put_ns       = 0;
    std::uint64_t key_track_ns       = 0;
    std::uint64_t total_ns           = 0;
  };

  struct DirectFixedRow {
    const char* data = nullptr;
    size_t size      = 0;
    bool missing     = false;
  };

  struct RDMABackingRegion {
    char* data  = nullptr;
    size_t size = 0;
  };

  // On success, found distinguishes missing keys from stored zero rows.
  virtual bool BatchGetFlat(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t embedding_dim,
      unsigned tid,
      BatchGetFlatStats* stats = nullptr,
      uint8_t* found           = nullptr) {
    return false;
  }

  virtual bool BatchGetFlatRange(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t row_dim,
      int64_t value_offset,
      int64_t value_dim,
      unsigned tid,
      BatchGetFlatStats* stats = nullptr,
      bool collect_profile     = true,
      // When non-null, the first stats->missing_rows entries contain compact,
      // ascending positions of missing keys. Remaining entries are unspecified.
      int64_t* missing_positions = nullptr) {
    return false;
  }

  virtual bool BatchGetFlatRangeWithMissing(
      base::ConstArray<uint64_t> keys,
      float* values,
      int64_t num_rows,
      int64_t row_dim,
      int64_t value_offset,
      int64_t value_dim,
      unsigned tid,
      MissingPositionsOutput* missing_positions,
      BatchGetFlatStats* stats = nullptr,
      bool collect_profile     = true) {
    return false;
  }

  virtual bool BatchGetIndexOnly(base::ConstArray<uint64_t> keys,
                                 unsigned tid,
                                 BatchGetFlatStats* stats = nullptr) {
    return false;
  }

  virtual bool BatchGetDirectFixedRows(
      base::ConstArray<uint64_t> keys,
      int64_t num_rows,
      int64_t embedding_dim,
      unsigned tid,
      std::vector<DirectFixedRow>* rows,
      BatchGetFlatStats* stats = nullptr) {
    return false;
  }

  virtual RDMABackingRegion GetRDMABackingRegion() const { return {}; }

  virtual void BatchGet(coroutine<void>::push_type& sink,
                        base::ConstArray<uint64_t> keys,
                        std::vector<base::ConstArray<float>>* values,
                        unsigned tid) {
    LOG(FATAL) << "not implemented";
  }

  virtual bool ApplySgdUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      float learning_rate,
      uint8_t tag,
      unsigned tid,
      UpdateFlatStats* stats = nullptr) {
    return false;
  }

  virtual bool ApplySgdUpdateFlatRange(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t row_dim,
      int64_t update_offset,
      int64_t update_dim,
      float learning_rate,
      unsigned tid) {
    return false;
  }

  // AdaGrad and RowWiseAdaGrad own two tensors that share the row ids: the
  // parameter and one accumulator row. The accumulator is embedding_dim wide
  // for AdaGrad and a single float for RowWiseAdaGrad. Repeated keys accumulate
  // every gradient into one entry in input order; missing keys are skipped by
  // AdaGrad and inserted from zero by RowWiseAdaGrad, exactly like the
  // row-wise BatchGet/BatchPut path the optimizer falls back to.
  struct AdaGradUpdateParams {
    float learning_rate     = 0.0f;
    float epsilon           = 0.0f;
    uint8_t parameter_tag   = 0;
    uint8_t accumulator_tag = 0;
  };

  // grad_rows[row] points at embedding_dim gradient floats. The pointer form
  // lets the compressed reader transport hand over its per-item payloads
  // without flattening them into a dense buffer first.
  //
  // A true return means the rows were updated in place. False asks the caller
  // to run the allocating BatchGet/BatchPut path instead.
  // Allows optimizers whose contract skips missing rows (for example AdaGrad)
  // to disable background zero-row pre-insertion on read misses.
  virtual void SetAsyncMissingInsertAllowed(bool allowed) { (void)allowed; }

  virtual bool ApplyAdaGradUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdaGradUpdateParams& params,
      unsigned tid) {
    (void)keys;
    (void)grad_rows;
    (void)num_rows;
    (void)embedding_dim;
    (void)params;
    (void)tid;
    return false;
  }

  virtual bool ApplyRowWiseAdaGradUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* const* grad_rows,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdaGradUpdateParams& params,
      unsigned tid) {
    (void)keys;
    (void)grad_rows;
    (void)num_rows;
    (void)embedding_dim;
    (void)params;
    (void)tid;
    return false;
  }

  // AdamW applies one sparse step to three tensors that share the row ids:
  // the parameter, the first moment, and the second moment. The tags identify
  // each tensor in the 8-bit tagged key layout used by the optimizer (#400).
  // correction1/correction2 are 1 / (1 - beta^step), precomputed by the caller
  // so the engine applies exactly the same bias correction as the row-wise
  // path.
  struct AdamWUpdateParams {
    float learning_rate       = 0.0f;
    float beta1               = 0.0f;
    float beta2               = 0.0f;
    float epsilon             = 0.0f;
    float weight_decay        = 0.0f;
    float correction1         = 0.0f;
    float correction2         = 0.0f;
    uint8_t parameter_tag     = 0;
    uint8_t first_moment_tag  = 0;
    uint8_t second_moment_tag = 0;
  };

  // Updates the parameter, first and second moment rows of one table. Missing
  // rows start at zero. Repeated keys accumulate every gradient into one state
  // entry in input order; the row-wise fallback is last-wins per key.
  virtual bool ApplyAdamWUpdateFlat(
      base::ConstArray<uint64_t> keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      const AdamWUpdateParams& params,
      unsigned tid) {
    (void)keys;
    (void)grads;
    (void)num_rows;
    (void)embedding_dim;
    (void)params;
    (void)tid;
    return false;
  }

  virtual void DebugInfo() const {}

  virtual void BulkLoad(base::ConstArray<uint64_t> keys, const void* value) {
    LOG(FATAL) << "not implemented";
  };

  virtual void BulkLoadRange(base::ConstArray<uint64_t> keys,
                             const void* value,
                             unsigned tid,
                             BulkLoadStats* stats = nullptr) {
    (void)tid;
    (void)stats;
    BulkLoad(keys, value);
  }

  // Publishes pre-packed fixed-size rows without interpreting their payload.
  // The embedding table owns the row layout; engines only allocate, copy
  // `row_bytes` per key and publish the index entries. Unsupported stores
  // return false.
  virtual bool BulkLoadFixedRows(
      base::ConstArray<uint64_t> keys,
      const void* rows,
      size_t row_bytes,
      int64_t num_rows,
      unsigned tid,
      BulkLoadStats* stats = nullptr,
      DirectFixedRow* inserted_rows = nullptr) {
    (void)keys;
    (void)rows;
    (void)row_bytes;
    (void)num_rows;
    (void)tid;
    (void)stats;
    (void)inserted_rows;
    return false;
  }

  virtual void LoadFakeData(int64_t key_capacity, int value_size) {
    std::vector<uint64_t> keys;
    float* values = new float[value_size / sizeof(float) * key_capacity];
    keys.reserve(key_capacity);
    for (int64_t i = 0; i < key_capacity; i++) {
      keys.push_back(i);
    }
    this->BulkLoad(base::ConstArray<uint64_t>(keys), values);
    delete[] values;
  };

  virtual void clear() {
    LOG(WARNING) << "clear() not fully implemented for this KV engine";
  };

  virtual bool
  SaveCheckpoint(const std::string& file, const std::string& metadata) {
    (void)file;
    (void)metadata;
    return false;
  }

  virtual bool LoadCheckpoint(const std::string& file,
                              const std::string& expected_metadata) {
    (void)file;
    (void)expected_metadata;
    return false;
  }

  virtual uint64_t CheckpointRecordCount() const { return 0; }

  virtual uint64_t ActiveKeyCount() const { return CheckpointRecordCount(); }

  virtual std::vector<uint64_t> SnapshotKeys() const { return {}; }

  // Complete optional maintenance and surface its failures at a quiescent
  // point.
  // Owned snapshots remain valid while COW writes publish new handles.
  virtual bool HasConcurrentOwnedReads() const { return false; }

  virtual void DrainBackgroundWork() {}

protected:
};
