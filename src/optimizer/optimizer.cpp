#include "optimizer.h"
#include "ps/local_shm/local_shm_stage_report.h"
#include "storage/index/dram/extendible_hash.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>
#endif

namespace {

std::vector<uint64_t> CollectReaderKeys(const ParameterCompressReader* reader) {
  const int size = reader->item_size();
  std::vector<uint64_t> keys;
  keys.reserve(size);
  for (int i = 0; i < size; ++i) {
    keys.push_back(reader->item(i)->key);
  }
  return keys;
}

// BatchGet may return pointers into engine scratch space that the next
// BatchGet on the same thread reuses, so each optimizer that reads two tensors
// must own the first result before requesting the second.
std::vector<std::vector<float>> FetchOwnedRows(
    SparseTensor* tensor, const std::vector<uint64_t>& keys, unsigned tid) {
  std::vector<base::ConstArray<float>> fetched;
  tensor->BatchGet(keys, &fetched, tid);
  std::vector<std::vector<float>> owned(fetched.size());
  for (size_t row = 0; row < fetched.size(); ++row) {
    if (fetched[row].Size() > 0) {
      owned[row].assign(
          fetched[row].Data(), fetched[row].Data() + fetched[row].Size());
    }
  }
  return owned;
}

struct KeyGroups {
  std::vector<size_t> row_group;
  std::vector<uint64_t> keys;
  std::vector<size_t> first_row;
};

// Repeated keys apply their gradients in input order to one row, then publish
// once; this matches the in-place DRAM behavior of the row-wise path.
KeyGroups BuildKeyGroups(const std::vector<uint64_t>& keys) {
  KeyGroups groups;
  groups.row_group.resize(keys.size());
  std::unordered_map<uint64_t, size_t> positions;
  positions.reserve(keys.size());
  for (size_t row = 0; row < keys.size(); ++row) {
    const auto inserted = positions.emplace(keys[row], groups.keys.size());
    if (inserted.second)
      groups.keys.push_back(keys[row]);
    groups.row_group[row] = inserted.first->second;
  }
  groups.first_row.assign(groups.keys.size(), keys.size());
  for (size_t row = 0; row < keys.size(); ++row) {
    size_t& first = groups.first_row[groups.row_group[row]];
    if (first == keys.size())
      first = row;
  }
  return groups;
}

void ValidateFlatUpdateArgs(const base::ConstArray<uint64_t>& keys,
                            const float* grads,
                            int64_t num_rows,
                            int64_t embedding_dim) {
  if (grads == nullptr) {
    throw std::runtime_error("UpdateFlat grads pointer is null");
  }
  if (num_rows < 0 || embedding_dim <= 0) {
    throw std::runtime_error("UpdateFlat invalid rows/dim");
  }
  if (keys.Size() != static_cast<size_t>(num_rows)) {
    throw std::runtime_error("UpdateFlat keys size mismatch");
  }
}

// Points at each reader item's gradient row. Items are laid out with a header
// between rows, so they cannot be handed to the engine as one dense block; the
// engine takes a row pointer per item instead.
void FillReaderGradRows(const ParameterCompressReader* reader,
                        int64_t embedding_dim,
                        std::vector<float>* padded,
                        std::vector<const float*>* rows) {
  const int size = static_cast<int>(reader->item_size());
  rows->resize(static_cast<size_t>(size));
  bool dense = true;
  for (int i = 0; i < size; ++i) {
    const auto* item                = reader->item(i);
    (*rows)[static_cast<size_t>(i)] = item->data();
    dense                           = dense && item->dim == embedding_dim;
  }
  if (dense)
    return;
  // A short item only updates its own columns; zero-fill the rest so the row
  // still sees the same gradient as the dense path.
  const size_t dim = static_cast<size_t>(embedding_dim);
  padded->resize(static_cast<size_t>(size) * dim);
  for (int i = 0; i < size; ++i) {
    const auto* item = reader->item(i);
    float* dst       = padded->data() + static_cast<size_t>(i) * dim;
    int64_t count    = std::min<int64_t>(embedding_dim, item->dim);
    if (count < 0)
      count = 0;
    std::copy_n(item->data(), count, dst);
    std::fill(dst + count, dst + embedding_dim, 0.0f);
    (*rows)[static_cast<size_t>(i)] = dst;
  }
}

// Dense grads to the per-row pointers the engine fast path takes.
void FillDenseGradRows(const float* grads,
                       int64_t num_rows,
                       int64_t embedding_dim,
                       std::vector<const float*>* rows) {
  rows->resize(static_cast<size_t>(num_rows));
  for (int64_t row = 0; row < num_rows; ++row)
    (*rows)[static_cast<size_t>(row)] = grads + row * embedding_dim;
}

// Splits one direct sparse update into its stages so the perf report can tell
// index probing, value-store reads, the in-place write-back, and the
// missing-row inserts apart. The stage buckets are disjoint.
void ReportSgdUpdateFlatBreakdown(const BaseKV::UpdateFlatStats& stats,
                                  const ExtendibleHashInsertCounters& hash) {
  constexpr double kNsPerUs = 1000.0;
  recstore::ReportLocalShmStageMetric(
      "sgd_update_tag_us", stats.tag_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_batch_get_us", stats.batch_get_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_index_us", stats.index_lookup_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_store_read_us", stats.store_read_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_writeback_us", stats.writeback_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_missing_write_us", stats.missing_write_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_miss_alloc_us", stats.missing_alloc_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_miss_index_us", stats.missing_index_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_miss_track_us", stats.missing_track_ns / kNsPerUs);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_missing_rows", static_cast<double>(stats.missing_rows));
  recstore::ReportLocalShmStageMetric(
      "sgd_update_index_inserts", static_cast<double>(hash.insert_calls));
  recstore::ReportLocalShmStageMetric(
      "sgd_update_index_splits", static_cast<double>(hash.split_calls));
  recstore::ReportLocalShmStageMetric(
      "sgd_update_index_split_us", hash.split_ns / kNsPerUs);
}

void CheckUpdateKeyTag(
    uint64_t key, TAG_TYPE expected, const std::string& table) {
  const TAG_TYPE got = ExtractKeyTag(key);
  if (got != expected) {
    throw std::runtime_error(
        "update key tag mismatch for table " + table + ": got " +
        std::to_string(static_cast<unsigned>(got)) + " expected " +
        std::to_string(static_cast<unsigned>(expected)));
  }
}

int InitOrReuseTensor(
    std::unordered_map<std::string, SparseTensor*>* tensor_map,
    const std::string& name,
    TensorType type,
    TAG_TYPE tag,
    std::vector<uint64_t> shape,
    BaseKV* base_kv) {
  auto it = tensor_map->find(name);
  if (it != tensor_map->end()) {
    if (it->second->Tag() != tag ||
        it->second->EmbeddingDim() != static_cast<int64_t>(shape[1])) {
      throw std::runtime_error(
          "table already registered with a different tag/dim: " + name);
    }
    return static_cast<int>(tag);
  }
  auto* tensor             = new SparseTensor();
  std::string mutable_name = name;
  tensor->init(mutable_name, type, tag, shape, base_kv);
  (*tensor_map)[name] = tensor;
  return static_cast<int>(tag);
}

} // namespace

std::unique_ptr<Optimizer> CreateOptimizer(const json& config) {
  if (!config.is_object()) {
    throw std::invalid_argument("cache_ps.optimizer must be an object");
  }
  const std::string type    = config.value("type", "SGD");
  const float learning_rate = config.value("learning_rate", 0.01f);
  if (!std::isfinite(learning_rate) || learning_rate < 0.0f) {
    throw std::invalid_argument("cache_ps.optimizer.learning_rate is invalid");
  }
  if (type == "SGD")
    return std::make_unique<SGD>(learning_rate);
  if (type == "RowWiseAdagrad") {
    const float epsilon = config.value("epsilon", 1e-10f);
    if (!std::isfinite(epsilon) || epsilon < 0.0f) {
      throw std::invalid_argument("cache_ps.optimizer.epsilon is invalid");
    }
    return std::make_unique<RowWiseAdaGrad>(learning_rate, epsilon);
  }
  if (type == "AdamW") {
    const float beta1        = config.value("beta1", 0.9f);
    const float beta2        = config.value("beta2", 0.98f);
    const float epsilon      = config.value("epsilon", 1e-8f);
    const float weight_decay = config.value("weight_decay", 0.0f);
    if (!std::isfinite(beta1) || beta1 < 0.0f || beta1 >= 1.0f ||
        !std::isfinite(beta2) || beta2 < 0.0f || beta2 >= 1.0f ||
        !std::isfinite(epsilon) || epsilon < 0.0f ||
        !std::isfinite(weight_decay) || weight_decay < 0.0f) {
      throw std::invalid_argument(
          "cache_ps.optimizer AdamW parameters are invalid");
    }
    return std::make_unique<AdamW>(
        learning_rate, beta1, beta2, epsilon, weight_decay);
  }
  throw std::invalid_argument("Unsupported cache_ps.optimizer.type: " + type);
}

int SGD::Init(const std::vector<std::string> table_name,
              const EmbeddingTableConfig& config,
              BaseKV* base_kv) {
  LOG(INFO) << "SGD::Init called with " << table_name.size() << " table(s)";
  int param_tag = -1;
  const int k   = TensorsPerTable();
  for (const auto& name : table_name) {
    LOG(INFO) << "  Initializing table: '" << name << "' with shape ["
              << config.num_embeddings << ", " << config.embedding_dim
              << "] table_id=" << config.table_id;
    std::vector<uint64_t> shape = {config.num_embeddings, config.embedding_dim};
    param_tag                   = InitOrReuseTensor(
        &tensor_map_,
        name,
        PARAMETER,
        MakeTensorTag(config.table_id, 0, k),
        shape,
        base_kv);
  }
  LOG(INFO) << "SGD::Init completed. tensor_map_ now has " << tensor_map_.size()
            << " entries";
  return param_tag;
}

void SGD::Update(
    std::string table, const ParameterCompressReader* reader, unsigned tid) {
  auto it = tensor_map_.find(table);
  if (it == tensor_map_.end()) {
    LOG(ERROR) << "Table not found in SGD optimizer: '" << table << "'";
    throw std::runtime_error("Table not found: " + table);
  }

  int size                   = reader->item_size();
  std::vector<uint64_t> keys = CollectReaderKeys(reader);
  if (!keys.empty()) {
    CheckUpdateKeyTag(keys[0], it->second->Tag(), table);
  }

  const int64_t embedding_dim = it->second->EmbeddingDim();
  if (embedding_dim <= 0) {
    throw std::runtime_error("SGD requires a positive embedding dimension");
  }
  if (size == 0)
    return;
  std::vector<float> flat_grads(
      static_cast<size_t>(size) * embedding_dim, 0.0f);
  for (int i = 0; i < size; ++i) {
    const auto* item    = reader->item(i);
    const int64_t count = std::min<int64_t>(embedding_dim, item->dim);
    std::copy_n(item->data(), count, flat_grads.data() + i * embedding_dim);
  }
  // Use the same explicit SSD writeback path as flat transport updates.
  UpdateFlat(table,
             base::ConstArray<uint64_t>(keys),
             flat_grads.data(),
             size,
             embedding_dim,
             tid);
}

void SGD::UpdateFlat(
    std::string table,
    const base::ConstArray<uint64_t>& keys,
    const float* grads,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  ValidateFlatUpdateArgs(keys, grads, num_rows, embedding_dim);

  auto it = tensor_map_.find(table);
  if (it == tensor_map_.end()) {
    LOG(ERROR) << "Table not found in SGD optimizer: '" << table << "'";
    throw std::runtime_error("Table not found: " + table);
  }
  if (it->second->EmbeddingDim() != embedding_dim) {
    throw std::runtime_error(
        "SGD::UpdateFlat embedding_dim mismatch for table " + table);
  }
  if (keys.Size() > 0) {
    CheckUpdateKeyTag(keys[0], it->second->Tag(), table);
  }

  // Only ask for the sub-stage breakdown when the stage report is actually on;
  // otherwise the per-update and per-insert clock reads are pure overhead.
  const bool collect_stats       = recstore::IsLocalShmStageReportEnabled();
  const auto direct_update_start = std::chrono::steady_clock::now();
  BaseKV::UpdateFlatStats update_stats;
  ExtendibleHashInsertCounters hash_before;
  if (collect_stats) {
    GetExtendibleHashInsertCounters(&hash_before);
  }
  if (it->second->ApplySgdUpdateFlat(
          keys,
          grads,
          num_rows,
          embedding_dim,
          learning_rate_,
          tid,
          collect_stats ? &update_stats : nullptr)) {
    recstore::ReportLocalShmStageMetric(
        "sgd_update_direct_us",
        recstore::LocalShmElapsedUs(direct_update_start));
    if (collect_stats) {
      ExtendibleHashInsertCounters hash_after;
      GetExtendibleHashInsertCounters(&hash_after);
      const ExtendibleHashInsertCounters hash_delta{
          hash_after.insert_calls - hash_before.insert_calls,
          hash_after.split_calls - hash_before.split_calls,
          hash_after.split_ns - hash_before.split_ns};
      ReportSgdUpdateFlatBreakdown(update_stats, hash_delta);
    }
    return;
  }

  std::vector<uint64_t> key_vec(keys.Data(), keys.Data() + keys.Size());
  const auto batch_get_start = std::chrono::steady_clock::now();
  const auto current_values  = FetchOwnedRows(it->second, key_vec, tid);
  recstore::ReportLocalShmStageMetric(
      "sgd_update_batch_get_us", recstore::LocalShmElapsedUs(batch_get_start));

  for (size_t row = 0; row < current_values.size(); ++row) {
    if (!current_values[row].empty() &&
        static_cast<int64_t>(current_values[row].size()) != embedding_dim) {
      throw std::runtime_error(
          "SGD::UpdateFlat embedding_dim mismatch for table " + table);
    }
  }

  const auto apply_start = std::chrono::steady_clock::now();
  int64_t missing_rows   = 0;
  for (int64_t row = 0; row < num_rows; ++row) {
    if (current_values[static_cast<size_t>(row)].empty())
      ++missing_rows;
  }

  // BatchGet returns copies for read-epoch and non-DRAM paths, so accumulate
  // duplicate keys per group and publish every row once with a batched write.
  const KeyGroups groups = BuildKeyGroups(key_vec);
  const size_t dim       = static_cast<size_t>(embedding_dim);
  std::vector<float> group_params(groups.keys.size() * dim, 0.0f);
  for (size_t group = 0; group < groups.keys.size(); ++group) {
    const size_t first = groups.first_row[group];
    if (!current_values[first].empty()) {
      std::memcpy(group_params.data() + group * dim,
                  current_values[first].data(),
                  dim * sizeof(float));
    }
  }
  for (int64_t row = 0; row < num_rows; ++row) {
    const size_t group    = groups.row_group[static_cast<size_t>(row)];
    const float* row_grad = grads + row * embedding_dim;
    float* param          = group_params.data() + group * dim;
#pragma omp simd
    for (int64_t col = 0; col < embedding_dim; ++col)
      param[col] -= learning_rate_ * row_grad[col];
  }

  std::vector<base::ConstArray<float>> updated_params;
  updated_params.reserve(groups.keys.size());
  for (size_t group = 0; group < groups.keys.size(); ++group) {
    updated_params.emplace_back(
        group_params.data() + group * dim, static_cast<int>(dim));
  }
  if (!groups.keys.empty()) {
    it->second->BatchPut(groups.keys, &updated_params, tid);
  }
  recstore::ReportLocalShmStageMetric(
      "sgd_update_apply_us", recstore::LocalShmElapsedUs(apply_start));
  recstore::ReportLocalShmStageMetric(
      "sgd_update_missing_rows", static_cast<double>(missing_rows));
}

int AdaGrad::Init(const std::vector<std::string> table_name,
                  const EmbeddingTableConfig& config,
                  BaseKV* base_kv) {
  int param_tag = -1;
  const int k   = TensorsPerTable();
  for (const auto& name : table_name) {
    std::vector<uint64_t> shape = {config.num_embeddings, config.embedding_dim};
    param_tag                   = InitOrReuseTensor(
        &tensor_map_,
        name,
        PARAMETER,
        MakeTensorTag(config.table_id, 0, k),
        shape,
        base_kv);
    InitOrReuseTensor(
        &tensor_map_,
        name + "_accumulated_grad",
        MOMENT_1,
        MakeTensorTag(config.table_id, 1, k),
        shape,
        base_kv);
  }
  return param_tag;
}

void AdaGrad::Update(
    std::string table, const ParameterCompressReader* reader, unsigned tid) {
  auto param_it = tensor_map_.find(table);
  if (param_it == tensor_map_.end()) {
    throw std::runtime_error("Table not found: " + table);
  }

  std::string acc_table = table + "_accumulated_grad";
  auto acc_it           = tensor_map_.find(acc_table);
  if (acc_it == tensor_map_.end()) {
    throw std::runtime_error(
        "Accumulated gradient table not found: " + acc_table);
  }

  const int size = reader->item_size();
  if (size == 0)
    return;
  std::vector<uint64_t> keys = CollectReaderKeys(reader);
  CheckUpdateKeyTag(keys[0], param_it->second->Tag(), table);

  const int64_t embedding_dim = param_it->second->EmbeddingDim();
  if (embedding_dim <= 0) {
    throw std::runtime_error("AdaGrad requires a positive embedding dimension");
  }
  // A short item is zero-padded by FillReaderGradRows and only updates its own
  // columns; an oversized item would be silently truncated, so reject it.
  for (int i = 0; i < size; ++i) {
    const int64_t item_dim = reader->item(i)->dim;
    if (item_dim < 0 || item_dim > embedding_dim) {
      throw std::runtime_error(
          "AdaGrad::Update embedding_dim mismatch for table " + table);
    }
  }
  thread_local std::vector<float> padded;
  thread_local std::vector<const float*> grad_rows;
  FillReaderGradRows(reader, embedding_dim, &padded, &grad_rows);
  // Same single implementation for both transports so the DRAM fast path and
  // the SSD write-back cover this entry point too.
  UpdateFlatRows(
      table,
      base::ConstArray<uint64_t>(keys),
      grad_rows.data(),
      size,
      embedding_dim,
      tid);
}

void AdaGrad::UpdateFlat(
    std::string table,
    const base::ConstArray<uint64_t>& keys,
    const float* grads,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  ValidateFlatUpdateArgs(keys, grads, num_rows, embedding_dim);
  thread_local std::vector<const float*> grad_rows;
  FillDenseGradRows(grads, num_rows, embedding_dim, &grad_rows);
  UpdateFlatRows(table, keys, grad_rows.data(), num_rows, embedding_dim, tid);
}

void AdaGrad::UpdateFlatRows(
    std::string table,
    const base::ConstArray<uint64_t>& keys,
    const float* const* grad_rows,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  auto param_it = tensor_map_.find(table);
  if (param_it == tensor_map_.end()) {
    throw std::runtime_error("Table not found: " + table);
  }

  std::string acc_table = table + "_accumulated_grad";
  auto acc_it           = tensor_map_.find(acc_table);
  if (acc_it == tensor_map_.end()) {
    throw std::runtime_error(
        "Accumulated gradient table not found: " + acc_table);
  }

  if (keys.Size() > 0) {
    CheckUpdateKeyTag(keys[0], param_it->second->Tag(), table);
  }

  BaseKV::AdaGradUpdateParams fast_params;
  fast_params.learning_rate   = learning_rate_;
  fast_params.epsilon         = epsilon_;
  fast_params.parameter_tag   = param_it->second->Tag();
  fast_params.accumulator_tag = acc_it->second->Tag();
  if (param_it->second->ApplyAdaGradUpdateFlat(
          keys, grad_rows, num_rows, embedding_dim, fast_params, tid)) {
    return;
  }

  std::vector<uint64_t> key_vec(keys.Data(), keys.Data() + keys.Size());
  const auto params       = FetchOwnedRows(param_it->second, key_vec, tid);
  const auto accumulators = FetchOwnedRows(acc_it->second, key_vec, tid);
  for (size_t row = 0; row < params.size(); ++row) {
    if ((!params[row].empty() &&
         static_cast<int64_t>(params[row].size()) != embedding_dim) ||
        (!accumulators[row].empty() &&
         static_cast<int64_t>(accumulators[row].size()) != embedding_dim)) {
      throw std::runtime_error(
          "AdaGrad::UpdateFlat embedding_dim mismatch for table " + table);
    }
  }

  const KeyGroups groups = BuildKeyGroups(key_vec);
  const size_t dim       = static_cast<size_t>(embedding_dim);
  std::vector<float> group_params(groups.keys.size() * dim, 0.0f);
  std::vector<float> group_accumulators(groups.keys.size() * dim, 0.0f);
  std::vector<char> present(groups.keys.size(), 0);
  for (size_t group = 0; group < groups.keys.size(); ++group) {
    const size_t first = groups.first_row[group];
    if (params[first].empty() || accumulators[first].empty())
      continue;
    std::memcpy(group_params.data() + group * dim,
                params[first].data(),
                dim * sizeof(float));
    std::memcpy(group_accumulators.data() + group * dim,
                accumulators[first].data(),
                dim * sizeof(float));
    present[group] = 1;
  }
  for (int64_t row = 0; row < num_rows; ++row) {
    const size_t group = groups.row_group[static_cast<size_t>(row)];
    if (!present[group])
      continue;
    const float* row_grad = grad_rows[row];
    float* param_data     = group_params.data() + group * dim;
    float* acc_data       = group_accumulators.data() + group * dim;
#pragma omp simd
    for (int64_t col = 0; col < embedding_dim; ++col) {
      acc_data[col] += row_grad[col] * row_grad[col];
      const float adaptive_lr =
          learning_rate_ / (std::sqrt(acc_data[col]) + epsilon_);
      param_data[col] -= adaptive_lr * row_grad[col];
    }
  }

  // BatchGet returns copies for SSD and read-epoch rows; persist every
  // mutated row so the next read observes this step.
  std::vector<uint64_t> updated_keys;
  std::vector<base::ConstArray<float>> updated_params;
  std::vector<base::ConstArray<float>> updated_accumulators;
  for (size_t group = 0; group < groups.keys.size(); ++group) {
    if (!present[group])
      continue;
    updated_keys.push_back(groups.keys[group]);
    updated_params.emplace_back(
        group_params.data() + group * dim, static_cast<int>(dim));
    updated_accumulators.emplace_back(
        group_accumulators.data() + group * dim, static_cast<int>(dim));
  }
  if (!updated_keys.empty()) {
    param_it->second->BatchPut(updated_keys, &updated_params, tid);
    acc_it->second->BatchPut(updated_keys, &updated_accumulators, tid);
  }
}

int RowWiseAdaGrad::Init(const std::vector<std::string> table_name,
                         const EmbeddingTableConfig& config,
                         BaseKV* base_kv) {
  int param_tag = -1;
  const int k   = TensorsPerTable();
  for (const auto& name : table_name) {
    std::vector<uint64_t> shape = {config.num_embeddings, config.embedding_dim};
    std::vector<uint64_t> acc_shape = {config.num_embeddings, 1};
    param_tag                       = InitOrReuseTensor(
        &tensor_map_,
        name,
        PARAMETER,
        MakeTensorTag(config.table_id, 0, k),
        shape,
        base_kv);
    InitOrReuseTensor(
        &tensor_map_,
        name + "_rowwise_accumulated_grad",
        MOMENT_1,
        MakeTensorTag(config.table_id, 1, k),
        acc_shape,
        base_kv);
  }
  return param_tag;
}

void RowWiseAdaGrad::Update(
    std::string table, const ParameterCompressReader* reader, unsigned tid) {
  auto param_it = tensor_map_.find(table);
  if (param_it == tensor_map_.end()) {
    throw std::runtime_error("Table not found: " + table);
  }

  std::string acc_table = table + "_rowwise_accumulated_grad";
  auto acc_it           = tensor_map_.find(acc_table);
  if (acc_it == tensor_map_.end()) {
    throw std::runtime_error(
        "Row-wise accumulated gradient table not found: " + acc_table);
  }

  const int size = reader->item_size();
  if (size == 0)
    return;
  std::vector<uint64_t> keys = CollectReaderKeys(reader);
  CheckUpdateKeyTag(keys[0], param_it->second->Tag(), table);

  const int64_t embedding_dim = param_it->second->EmbeddingDim();
  for (int i = 0; i < size; ++i) {
    if (reader->item(i)->dim != embedding_dim) {
      throw std::runtime_error(
          "RowWiseAdaGrad::Update embedding_dim mismatch for table " + table);
    }
  }
  thread_local std::vector<float> padded;
  thread_local std::vector<const float*> grad_rows;
  FillReaderGradRows(reader, embedding_dim, &padded, &grad_rows);
  // Same single implementation for both transports so the DRAM fast path and
  // the SSD write-back cover this entry point too.
  UpdateFlatRows(
      table,
      base::ConstArray<uint64_t>(keys),
      grad_rows.data(),
      size,
      embedding_dim,
      tid);
}

void RowWiseAdaGrad::UpdateFlat(
    std::string table,
    const base::ConstArray<uint64_t>& keys,
    const float* grads,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  ValidateFlatUpdateArgs(keys, grads, num_rows, embedding_dim);
  thread_local std::vector<const float*> grad_rows;
  FillDenseGradRows(grads, num_rows, embedding_dim, &grad_rows);
  UpdateFlatRows(table, keys, grad_rows.data(), num_rows, embedding_dim, tid);
}

void RowWiseAdaGrad::UpdateFlatRows(
    std::string table,
    const base::ConstArray<uint64_t>& keys,
    const float* const* grad_rows,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  auto param_it = tensor_map_.find(table);
  if (param_it == tensor_map_.end()) {
    throw std::runtime_error("Table not found: " + table);
  }

  std::string acc_table = table + "_rowwise_accumulated_grad";
  auto acc_it           = tensor_map_.find(acc_table);
  if (acc_it == tensor_map_.end()) {
    throw std::runtime_error(
        "Row-wise accumulated gradient table not found: " + acc_table);
  }

  if (keys.Size() > 0) {
    CheckUpdateKeyTag(keys[0], param_it->second->Tag(), table);
  }

  BaseKV::AdaGradUpdateParams fast_params;
  fast_params.learning_rate   = learning_rate_;
  fast_params.epsilon         = epsilon_;
  fast_params.parameter_tag   = param_it->second->Tag();
  fast_params.accumulator_tag = acc_it->second->Tag();
  if (param_it->second->ApplyRowWiseAdaGradUpdateFlat(
          keys, grad_rows, num_rows, embedding_dim, fast_params, tid)) {
    return;
  }

  std::vector<uint64_t> key_vec(keys.Data(), keys.Data() + keys.Size());
  const auto params       = FetchOwnedRows(param_it->second, key_vec, tid);
  const auto accumulators = FetchOwnedRows(acc_it->second, key_vec, tid);
  for (size_t row = 0; row < params.size(); ++row) {
    if ((!params[row].empty() &&
         static_cast<int64_t>(params[row].size()) != embedding_dim) ||
        (!accumulators[row].empty() && accumulators[row].size() != 1)) {
      throw std::runtime_error(
          "RowWiseAdaGrad::UpdateFlat embedding_dim mismatch for table " +
          table);
    }
  }

  const KeyGroups groups = BuildKeyGroups(key_vec);
  const size_t dim       = static_cast<size_t>(embedding_dim);
  std::vector<std::vector<float>> group_params(groups.keys.size());
  std::vector<std::vector<float>> group_accumulators(groups.keys.size());
  for (size_t group = 0; group < groups.keys.size(); ++group) {
    const size_t first = groups.first_row[group];
    group_params[group].assign(
        params[first].empty() ? dim : params[first].size(), 0.0f);
    group_accumulators[group].assign(
        accumulators[first].empty() ? 1 : accumulators[first].size(), 0.0f);
    if (!params[first].empty())
      group_params[group] = params[first];
    if (!accumulators[first].empty())
      group_accumulators[group] = accumulators[first];
  }

  for (int64_t row = 0; row < num_rows; ++row) {
    const size_t group     = groups.row_group[static_cast<size_t>(row)];
    const float* row_grad  = grad_rows[row];
    float grad_square_mean = 0.0f;
#pragma omp simd reduction(+ : grad_square_mean)
    for (int64_t col = 0; col < embedding_dim; ++col) {
      grad_square_mean += row_grad[col] * row_grad[col];
    }
    grad_square_mean /= static_cast<float>(embedding_dim);

    float& accumulated_grad = group_accumulators[group][0];
    accumulated_grad += grad_square_mean;
    const float adaptive_lr =
        learning_rate_ / (std::sqrt(accumulated_grad) + epsilon_);
    float* param_data = group_params[group].data();
#pragma omp simd
    for (int64_t col = 0; col < embedding_dim; ++col) {
      param_data[col] -= adaptive_lr * row_grad[col];
    }
  }

  std::vector<uint64_t> updated_keys;
  std::vector<base::ConstArray<float>> updated_params;
  std::vector<base::ConstArray<float>> updated_accumulators;
  for (size_t group = 0; group < groups.keys.size(); ++group) {
    updated_keys.push_back(groups.keys[group]);
    updated_params.emplace_back(group_params[group].data(),
                                static_cast<int>(group_params[group].size()));
    updated_accumulators.emplace_back(
        group_accumulators[group].data(),
        static_cast<int>(group_accumulators[group].size()));
  }
  if (!updated_keys.empty()) {
    param_it->second->BatchPut(updated_keys, &updated_params, tid);
    acc_it->second->BatchPut(updated_keys, &updated_accumulators, tid);
  }
}

int AdamW::Init(const std::vector<std::string> table_name,
                const EmbeddingTableConfig& config,
                BaseKV* base_kv) {
  // Compute the tags first so an overflowing table_id fails before it claims
  // anything.
  const TAG_TYPE param_tag = MakeTensorTag(
      config.table_id, AdamW::kTensorParameter, AdamW::kTensorsPerTable);
  const TAG_TYPE first_moment_tag = MakeTensorTag(
      config.table_id, AdamW::kTensorFirstMoment, AdamW::kTensorsPerTable);
  const TAG_TYPE second_moment_tag = MakeTensorTag(
      config.table_id, AdamW::kTensorSecondMoment, AdamW::kTensorsPerTable);
  const TAG_TYPE step_tag = MakeTensorTag(
      config.table_id, AdamW::kTensorStep, AdamW::kTensorsPerTable);

  // #400: the tags carry table_id, so two tables only collide when they are
  // registered under the same backend table_id. Reject that instead of letting
  // one table overwrite the other's parameter, moments and step.
  for (const auto& name : table_name) {
    const auto owner = table_id_owners_.find(config.table_id);
    if (owner == table_id_owners_.end()) {
      table_id_owners_.emplace(config.table_id, name);
    } else if (owner->second != name) {
      throw std::runtime_error(
          "AdamW table_id " + std::to_string(config.table_id) +
          " is already registered as '" + owner->second + "', so '" + name +
          "' would share its parameter/moment/step keys (RecStore issue #400)");
    }
  }

  for (const auto& name : table_name) {
    std::vector<uint64_t> shape = {config.num_embeddings, config.embedding_dim};
    InitOrReuseTensor(&tensor_map_, name, PARAMETER, param_tag, shape, base_kv);
    InitOrReuseTensor(
        &tensor_map_,
        name + "_adamw_m",
        MOMENT_1,
        first_moment_tag,
        shape,
        base_kv);
    InitOrReuseTensor(
        &tensor_map_,
        name + "_adamw_v",
        MOMENT_2,
        second_moment_tag,
        shape,
        base_kv);
    std::vector<uint64_t> step_shape = {1, 1};
    InitOrReuseTensor(
        &tensor_map_,
        name + "_adamw_step",
        MOMENT_1,
        step_tag,
        step_shape,
        base_kv);
  }
  return static_cast<int>(param_tag);
}

void AdamW::Update(
    std::string table, const ParameterCompressReader* reader, unsigned tid) {
  auto param_it = tensor_map_.find(table);
  if (param_it == tensor_map_.end()) {
    throw std::runtime_error("Table not found: " + table);
  }
  const int size    = reader->item_size();
  const int64_t dim = param_it->second->EmbeddingDim();
  std::vector<uint64_t> keys;
  std::vector<float> grads;
  keys.reserve(size);
  grads.reserve(static_cast<size_t>(size) * static_cast<size_t>(dim));
  for (int i = 0; i < size; ++i) {
    const auto* item = reader->item(i);
    if (item->dim != dim) {
      throw std::runtime_error(
          "AdamW::Update embedding_dim mismatch for table " + table);
    }
    keys.push_back(item->key);
    grads.insert(grads.end(), item->data(), item->data() + dim);
  }
  UpdateRows(table, keys.data(), grads.data(), size, dim, tid);
}

void AdamW::UpdateFlat(
    std::string table,
    const base::ConstArray<uint64_t>& keys,
    const float* grads,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  ValidateFlatUpdateArgs(keys, grads, num_rows, embedding_dim);
  auto it = tensor_map_.find(table);
  if (it == tensor_map_.end()) {
    throw std::runtime_error("Table not found: " + table);
  }
  if (it->second->EmbeddingDim() != embedding_dim) {
    throw std::runtime_error(
        "AdamW::UpdateFlat embedding_dim mismatch for table " + table);
  }
  UpdateRows(table, keys.Data(), grads, num_rows, embedding_dim, tid);
}

struct AdamWRowParams {
  float beta1;
  float one_minus_beta1;
  float beta2;
  float one_minus_beta2;
  float correction1;
  float correction2;
  float decay;
  float learning_rate;
  float epsilon;
};

void AdamWRowUpdateScalar(
    const float* grads,
    float* param,
    float* first,
    float* second,
    int64_t dim,
    const AdamWRowParams& q) {
  for (int64_t col = 0; col < dim; ++col) {
    const float grad  = grads[col];
    first[col]        = q.beta1 * first[col] + q.one_minus_beta1 * grad;
    second[col]       = q.beta2 * second[col] + q.one_minus_beta2 * grad * grad;
    const float m_hat = first[col] * q.correction1;
    const float v_hat = second[col] * q.correction2;
    param[col]        = q.decay * param[col] -
                 q.learning_rate * m_hat / (std::sqrt(v_hat) + q.epsilon);
  }
}

#if defined(__x86_64__) || defined(__i386__)
// Default-on AVX2/FMA path. The scalar version stays available for CPUs
// without AVX2 and for A/B runs via RECSTORE_OPTIMIZER_AVX2=0.
__attribute__((target("avx2,fma"), noinline)) void AdamWRowUpdateAvx2(
    const float* grads,
    float* param,
    float* first,
    float* second,
    int64_t dim,
    const AdamWRowParams& q) {
  const __m256 vbeta1       = _mm256_set1_ps(q.beta1);
  const __m256 vone_minus_1 = _mm256_set1_ps(q.one_minus_beta1);
  const __m256 vbeta2       = _mm256_set1_ps(q.beta2);
  const __m256 vone_minus_2 = _mm256_set1_ps(q.one_minus_beta2);
  const __m256 vcorr1       = _mm256_set1_ps(q.correction1);
  const __m256 vcorr2       = _mm256_set1_ps(q.correction2);
  const __m256 vdecay       = _mm256_set1_ps(q.decay);
  const __m256 vlr          = _mm256_set1_ps(q.learning_rate);
  const __m256 veps         = _mm256_set1_ps(q.epsilon);

  int64_t col = 0;
  for (; col + 8 <= dim; col += 8) {
    const __m256 grad = _mm256_loadu_ps(grads + col);
    const __m256 p    = _mm256_loadu_ps(param + col);
    __m256 m1         = _mm256_loadu_ps(first + col);
    __m256 m2         = _mm256_loadu_ps(second + col);
    m1 = _mm256_fmadd_ps(vbeta1, m1, _mm256_mul_ps(vone_minus_1, grad));
    m2 = _mm256_fmadd_ps(
        vbeta2, m2, _mm256_mul_ps(vone_minus_2, _mm256_mul_ps(grad, grad)));
    const __m256 m_hat   = _mm256_mul_ps(m1, vcorr1);
    const __m256 v_hat   = _mm256_mul_ps(m2, vcorr2);
    const __m256 denom   = _mm256_add_ps(_mm256_sqrt_ps(v_hat), veps);
    const __m256 updated = _mm256_fmsub_ps(
        vdecay, p, _mm256_div_ps(_mm256_mul_ps(vlr, m_hat), denom));
    _mm256_storeu_ps(first + col, m1);
    _mm256_storeu_ps(second + col, m2);
    _mm256_storeu_ps(param + col, updated);
  }
  for (; col < dim; ++col) {
    const float grad  = grads[col];
    first[col]        = q.beta1 * first[col] + q.one_minus_beta1 * grad;
    second[col]       = q.beta2 * second[col] + q.one_minus_beta2 * grad * grad;
    const float m_hat = first[col] * q.correction1;
    const float v_hat = second[col] * q.correction2;
    param[col]        = q.decay * param[col] -
                 q.learning_rate * m_hat / (std::sqrt(v_hat) + q.epsilon);
  }
}
#endif

using AdamWRowUpdateFn = void (*)(
    const float*, float*, float*, float*, int64_t, const AdamWRowParams&);

AdamWRowUpdateFn SelectAdamWRowUpdate() {
#if defined(__x86_64__) || defined(__i386__)
  static const AdamWRowUpdateFn selected = [] {
    const char* disable = std::getenv("RECSTORE_OPTIMIZER_AVX2");
    if (disable != nullptr && std::strcmp(disable, "0") == 0) {
      return &AdamWRowUpdateScalar;
    }
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
      return &AdamWRowUpdateAvx2;
    }
    return &AdamWRowUpdateScalar;
  }();
  return selected;
#else
  return &AdamWRowUpdateScalar;
#endif
}

void AdamW::UpdateRows(
    const std::string& table,
    const uint64_t* keys,
    const float* grads,
    int64_t num_rows,
    int64_t embedding_dim,
    unsigned tid) {
  auto param_it  = tensor_map_.find(table);
  auto first_it  = tensor_map_.find(table + "_adamw_m");
  auto second_it = tensor_map_.find(table + "_adamw_v");
  auto step_it   = tensor_map_.find(table + "_adamw_step");
  if (param_it == tensor_map_.end() || first_it == tensor_map_.end() ||
      second_it == tensor_map_.end() || step_it == tensor_map_.end()) {
    throw std::runtime_error("AdamW state table not found for table " + table);
  }
  // Client keys must already name this table; otherwise a mis-tagged update
  // would write another table's rows into this one's key space.
  if (num_rows > 0) {
    CheckUpdateKeyTag(keys[0], param_it->second->Tag(), table);
  }

  std::string step_value;
  step_it->second->Get(AdamW::kStepKey, step_value, tid);
  float step =
      step_value.empty() ? 0.0f : base::ConstArray<float>(step_value).Data()[0];
  step += 1.0f;
  const float bias1 = 1.0f - std::pow(beta1_, step);
  const float bias2 = 1.0f - std::pow(beta2_, step);
  if (!(bias1 > 0.0f) || !(bias2 > 0.0f)) {
    throw std::runtime_error("AdamW bias correction underflow");
  }

  const float correction1 = 1.0f / bias1;
  const float correction2 = 1.0f / bias2;
  // The composite engine updates parameter and both moment rows with one
  // state snapshot and one batched writeback. Any backend without that path
  // keeps the row-wise BatchGet/Put loop below.
  BaseKV::AdamWUpdateParams flat_params;
  flat_params.learning_rate     = learning_rate_;
  flat_params.beta1             = beta1_;
  flat_params.beta2             = beta2_;
  flat_params.epsilon           = epsilon_;
  flat_params.weight_decay      = weight_decay_;
  flat_params.correction1       = correction1;
  flat_params.correction2       = correction2;
  flat_params.parameter_tag     = param_it->second->Tag();
  flat_params.first_moment_tag  = first_it->second->Tag();
  flat_params.second_moment_tag = second_it->second->Tag();
  if (param_it->second->ApplyAdamWUpdateFlat(
          base::ConstArray<uint64_t>(keys, static_cast<int>(num_rows)),
          grads,
          num_rows,
          embedding_dim,
          flat_params,
          tid)) {
    const std::string next_step(
        reinterpret_cast<const char*>(&step), sizeof(float));
    step_it->second->Put(AdamW::kStepKey, next_step, tid);
    return;
  }

  // The composite engine declines the in-place path when it hands out value
  // copies (read epochs or a tiered store) instead of rewriting rows in place.
  // BatchGet can then return pointers into per-thread scratch that the next
  // BatchGet on this thread reuses, so every tensor has to be copied before the
  // next fetch. Duplicate keys are grouped and applied in input order to one
  // row state, matching ApplyAdamWUpdateFlat.
  std::vector<uint64_t> key_vec(keys, keys + num_rows);
  const KeyGroups groups   = BuildKeyGroups(key_vec);
  const size_t dim         = static_cast<size_t>(embedding_dim);
  const size_t group_count = groups.keys.size();
  const auto params        = FetchOwnedRows(param_it->second, groups.keys, tid);
  const auto first         = FetchOwnedRows(first_it->second, groups.keys, tid);
  const auto second = FetchOwnedRows(second_it->second, groups.keys, tid);
  for (size_t group = 0; group < group_count; ++group) {
    if ((!params[group].empty() &&
         static_cast<int64_t>(params[group].size()) != embedding_dim) ||
        (!first[group].empty() &&
         static_cast<int64_t>(first[group].size()) != embedding_dim) ||
        (!second[group].empty() &&
         static_cast<int64_t>(second[group].size()) != embedding_dim)) {
      throw std::runtime_error(
          "AdamW::UpdateFlat embedding_dim mismatch for table " + table);
    }
  }

  // Absent rows start from zero, like the fresh allocation the in-place path
  // publishes for a missing key.
  std::vector<float> group_params(group_count * dim, 0.0f);
  std::vector<float> group_moment1(group_count * dim, 0.0f);
  std::vector<float> group_moment2(group_count * dim, 0.0f);
  for (size_t group = 0; group < group_count; ++group) {
    if (!params[group].empty())
      std::memcpy(group_params.data() + group * dim,
                  params[group].data(),
                  dim * sizeof(float));
    if (!first[group].empty())
      std::memcpy(group_moment1.data() + group * dim,
                  first[group].data(),
                  dim * sizeof(float));
    if (!second[group].empty())
      std::memcpy(group_moment2.data() + group * dim,
                  second[group].data(),
                  dim * sizeof(float));
  }

  const float decay = 1.0f - learning_rate_ * weight_decay_;
  const AdamWRowParams row_params{
      beta1_,
      1.0f - beta1_,
      beta2_,
      1.0f - beta2_,
      correction1,
      correction2,
      decay,
      learning_rate_,
      epsilon_};
  const AdamWRowUpdateFn row_update = SelectAdamWRowUpdate();
  for (int64_t row = 0; row < num_rows; ++row) {
    const size_t group    = groups.row_group[static_cast<size_t>(row)];
    const float* row_grad = grads + row * embedding_dim;
    float* param          = group_params.data() + group * dim;
    float* moment1        = group_moment1.data() + group * dim;
    float* moment2        = group_moment2.data() + group * dim;
    row_update(row_grad, param, moment1, moment2, embedding_dim, row_params);
  }

  // One write per tensor for all groups: a repeated key publishes its final
  // state once, and the engine keeps the batched writeback.
  std::vector<base::ConstArray<float>> updated_params;
  std::vector<base::ConstArray<float>> updated_first;
  std::vector<base::ConstArray<float>> updated_second;
  updated_params.reserve(group_count);
  updated_first.reserve(group_count);
  updated_second.reserve(group_count);
  for (size_t group = 0; group < group_count; ++group) {
    updated_params.emplace_back(
        group_params.data() + group * dim, static_cast<int>(dim));
    updated_first.emplace_back(
        group_moment1.data() + group * dim, static_cast<int>(dim));
    updated_second.emplace_back(
        group_moment2.data() + group * dim, static_cast<int>(dim));
  }
  if (group_count > 0) {
    param_it->second->BatchPut(groups.keys, &updated_params, tid);
    first_it->second->BatchPut(groups.keys, &updated_first, tid);
    second_it->second->BatchPut(groups.keys, &updated_second, tid);
  }

  const std::string next_step(
      reinterpret_cast<const char*>(&step), sizeof(float));
  step_it->second->Put(AdamW::kStepKey, next_step, tid);
}
