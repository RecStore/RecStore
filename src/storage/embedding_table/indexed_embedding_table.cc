#include "storage/embedding_table/indexed_embedding_table.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace recstore::embedding {

IndexedEmbeddingTable::IndexedEmbeddingTable(std::unique_ptr<BaseKV> engine,
                                             const IndexedTableConfig& config)
    : kv(std::move(engine)),
      capacity(config.capacity),
      dim(config.embedding_dim),
      storage_dim((RowBytes(config.embedding_dim)) / sizeof(float)),
      num_threads(std::max(1, config.num_threads)),
      index_prefetch(config.index_prefetch) {
  if (!kv) {
    throw std::invalid_argument("IndexedEmbeddingTable requires a KV engine");
  }
  if (capacity <= 0) {
    throw std::invalid_argument("capacity must be positive");
  }
  if (dim <= 0) {
    throw std::invalid_argument("embedding_dim must be positive");
  }
  direct_rows.reserve(
      static_cast<size_t>(std::min<int64_t>(capacity, 32'000'000)));
  worker_rows_scratch.resize(static_cast<size_t>(num_threads));
}

IndexedEmbeddingTable::~IndexedEmbeddingTable() = default;

int IndexedEmbeddingTable::EffectiveWorkers(size_t rows) const {
  if (rows == 0)
    return 1;
  const size_t rows_per_worker = static_cast<size_t>(
      std::max(1, min_rows_per_worker.load(std::memory_order_relaxed)));
  const size_t useful_workers = (rows + rows_per_worker - 1) / rows_per_worker;
  return std::max(1, std::min(num_threads, static_cast<int>(useful_workers)));
}

Profile IndexedEmbeddingTable::SetMinRowsPerWorker(int rows) {
  if (rows <= 0) {
    throw std::invalid_argument("min_rows_per_worker must be positive");
  }
  std::lock_guard<std::mutex> lock(mu);
  min_rows_per_worker.store(rows, std::memory_order_relaxed);
  return WorkerPolicy();
}

Profile IndexedEmbeddingTable::WorkerPolicy() const {
  Profile policy;
  policy["num_threads"] = num_threads;
  policy["min_rows_per_worker"] =
      min_rows_per_worker.load(std::memory_order_relaxed);
  policy["index_prefetch"] = index_prefetch;
  return policy;
}

int64_t IndexedEmbeddingTable::AllocateRowIndex() {
  if (!free_row_indices.empty()) {
    const int64_t row_index = free_row_indices.back();
    free_row_indices.pop_back();
    return row_index;
  }
  if (next_row_index >= capacity) {
    throw std::runtime_error(
        "IndexedEmbeddingTable row-index capacity exceeded");
  }
  return next_row_index++;
}

void IndexedEmbeddingTable::EnsureDirectRows(int64_t rows) {
  if (rows < 0 || rows > capacity) {
    throw std::runtime_error("direct-row count exceeds engine capacity");
  }
  if (direct_rows.size() < static_cast<size_t>(rows)) {
    direct_rows.resize(static_cast<size_t>(rows));
  }
}

int64_t IndexedEmbeddingTable::Size() {
  std::lock_guard<std::mutex> lock(mu);
  const uint64_t size = kv->ActiveKeyCount();
  if (size > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
    throw std::runtime_error(
        "IndexedEmbeddingTable active key count is too large");
  }
  return static_cast<int64_t>(size);
}

void IndexedEmbeddingTable::Snapshot(std::vector<int64_t>* ids,
                                     std::vector<int64_t>* indices,
                                     std::vector<float>* values) {
  if (ids == nullptr || indices == nullptr || values == nullptr) {
    throw std::invalid_argument("snapshot outputs must not be null");
  }
  std::lock_guard<std::mutex> lock(mu);
  const std::vector<uint64_t> keys = kv->SnapshotKeys();
  ids->resize(keys.size());
  indices->resize(keys.size());
  values->assign(keys.size() * static_cast<size_t>(dim), 0.0f);
  if (keys.empty()) {
    return;
  }
  static_assert(sizeof(uint64_t) == sizeof(int64_t));
  std::memcpy(ids->data(), keys.data(), keys.size() * sizeof(uint64_t));

  const int workers = EffectiveWorkers(keys.size());
  std::vector<uint8_t> worker_ok(static_cast<size_t>(workers), 1);
#pragma omp parallel for num_threads(workers) schedule(static)
  for (int worker = 0; worker < workers; ++worker) {
    const size_t begin = keys.size() * static_cast<size_t>(worker) /
                         static_cast<size_t>(workers);
    const size_t end = keys.size() * static_cast<size_t>(worker + 1) /
                       static_cast<size_t>(workers);
    if (begin == end)
      continue;
    auto& local_rows = worker_rows_scratch[static_cast<size_t>(worker)];
    const bool ok    = kv->BatchGetDirectFixedRows(
        base::ConstArray<uint64_t>(
            keys.data() + begin, static_cast<int>(end - begin)),
        static_cast<int64_t>(end - begin),
        storage_dim,
        static_cast<unsigned>(worker),
        &local_rows);
    if (!ok || local_rows.size() != end - begin) {
      worker_ok[static_cast<size_t>(worker)] = 0;
    }
  }
  if (!std::all_of(worker_ok.begin(), worker_ok.end(), [](uint8_t ok) {
        return ok != 0;
      })) {
    throw std::runtime_error(
        "IndexedEmbeddingTable snapshot row lookup failed");
  }

  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  int invalid_row        = 0;
#pragma omp parallel for num_threads(workers) schedule(static)                 \
    reduction(| : invalid_row)
  for (int worker = 0; worker < workers; ++worker) {
    const size_t begin = keys.size() * static_cast<size_t>(worker) /
                         static_cast<size_t>(workers);
    const auto& local_rows = worker_rows_scratch[static_cast<size_t>(worker)];
    for (size_t local = 0; local < local_rows.size(); ++local) {
      const size_t output_row = begin + local;
      const auto& row         = local_rows[local];
      if (row.missing || row.data == nullptr || row.size != row_bytes) {
        invalid_row = 1;
        continue;
      }
      std::memcpy(indices->data() + output_row, row.data, sizeof(int64_t));
      std::memcpy(values->data() + output_row * static_cast<size_t>(dim),
                  row.data + sizeof(int64_t),
                  static_cast<size_t>(dim) * sizeof(float));
    }
  }
  if (invalid_row != 0) {
    throw std::runtime_error(
        "IndexedEmbeddingTable snapshot contains invalid rows");
  }
}

int64_t IndexedEmbeddingTable::DeleteKeysLocked(
    const std::vector<uint64_t>& requested_keys, bool reset_allocator) {
  std::vector<uint64_t> keys;
  keys.reserve(requested_keys.size());
  std::unordered_set<uint64_t> seen;
  seen.reserve(requested_keys.size());
  for (const uint64_t key : requested_keys) {
    if (seen.insert(key).second) {
      keys.push_back(key);
    }
  }

  std::vector<BaseKV::DirectFixedRow> rows;
  if (!keys.empty() &&
      !kv->BatchGetDirectFixedRows(
          base::ConstArray<uint64_t>(keys),
          static_cast<int64_t>(keys.size()),
          storage_dim,
          0,
          &rows)) {
    throw std::runtime_error("IndexedEmbeddingTable delete row lookup failed");
  }
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  std::vector<std::pair<uint64_t, int64_t>> deleted_rows;
  deleted_rows.reserve(keys.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& row = rows[i];
    if (row.missing) {
      continue;
    }
    if (row.data == nullptr || row.size != row_bytes) {
      throw std::runtime_error(
          "IndexedEmbeddingTable delete found an invalid row");
    }
    int64_t row_index = -1;
    std::memcpy(&row_index, row.data, sizeof(int64_t));
    if (row_index < 0 || row_index >= next_row_index) {
      throw std::runtime_error(
          "IndexedEmbeddingTable delete found an invalid stable index");
    }
    deleted_rows.emplace_back(keys[i], row_index);
  }

  const uint64_t deleted =
      keys.empty() ? 0 : kv->BatchDelete(base::ConstArray<uint64_t>(keys), 0);
  if (deleted != deleted_rows.size()) {
    throw std::runtime_error(
        "IndexedEmbeddingTable delete count does not match fetched rows");
  }
  std::vector<int64_t> deleted_indices;
  deleted_indices.reserve(deleted_rows.size());
  for (const auto& [key, row_index] : deleted_rows) {
    if (static_cast<size_t>(row_index) < direct_rows.size() &&
        direct_rows[static_cast<size_t>(row_index)].key == key) {
      direct_rows[static_cast<size_t>(row_index)] = {};
    }
    ClearAdamSlotRow(row_index);
    deleted_indices.push_back(row_index);
  }
  if (reset_allocator) {
    if (kv->ActiveKeyCount() != 0) {
      throw std::runtime_error(
          "IndexedEmbeddingTable clear left active keys in the engine");
    }
    next_row_index = 0;
    free_row_indices.clear();
    direct_rows.clear();
  } else {
    free_row_indices.insert(
        free_row_indices.end(), deleted_indices.begin(), deleted_indices.end());
  }
  return static_cast<int64_t>(deleted);
}

int64_t IndexedEmbeddingTable::DeleteKeys(
    const std::vector<uint64_t>& requested_keys, bool reset_allocator) {
  std::lock_guard<std::mutex> lock(mu);
  return DeleteKeysLocked(requested_keys, reset_allocator);
}

int64_t IndexedEmbeddingTable::Clear() {
  std::lock_guard<std::mutex> lock(mu);
  return DeleteKeysLocked(kv->SnapshotKeys(), true);
}

std::vector<int64_t> IndexedEmbeddingTable::NormalizedFreeRows() {
  const std::vector<uint64_t> keys = kv->SnapshotKeys();
  if (keys.size() != kv->ActiveKeyCount()) {
    throw std::runtime_error("RecStore checkpoint key tracking/count mismatch");
  }
  std::vector<BaseKV::DirectFixedRow> rows;
  if (!keys.empty() &&
      !kv->BatchGetDirectFixedRows(
          base::ConstArray<uint64_t>(keys),
          static_cast<int64_t>(keys.size()),
          storage_dim,
          0,
          &rows)) {
    throw std::runtime_error("RecStore checkpoint row lookup failed");
  }

  std::vector<uint8_t> occupied(static_cast<size_t>(next_row_index), 0);
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  for (const auto& row : rows) {
    if (row.missing || row.data == nullptr || row.size != row_bytes) {
      throw std::runtime_error("RecStore checkpoint found an invalid row");
    }
    int64_t row_index = -1;
    std::memcpy(&row_index, row.data, sizeof(int64_t));
    if (row_index < 0 || row_index >= next_row_index ||
        occupied[static_cast<size_t>(row_index)] != 0) {
      throw std::runtime_error(
          "RecStore checkpoint found an invalid stable index");
    }
    occupied[static_cast<size_t>(row_index)] = 1;
  }

  std::vector<uint8_t> already_free(static_cast<size_t>(next_row_index), 0);
  for (const int64_t row_index : free_row_indices) {
    if (row_index < 0 || row_index >= next_row_index ||
        occupied[static_cast<size_t>(row_index)] != 0 ||
        already_free[static_cast<size_t>(row_index)] != 0) {
      throw std::runtime_error(
          "RecStore checkpoint found an invalid free stable index");
    }
    already_free[static_cast<size_t>(row_index)] = 1;
  }

  std::vector<int64_t> normalized;
  normalized.reserve(static_cast<size_t>(next_row_index) - keys.size());
  for (int64_t row_index = 0; row_index < next_row_index; ++row_index) {
    if (occupied[static_cast<size_t>(row_index)] == 0 &&
        already_free[static_cast<size_t>(row_index)] == 0) {
      normalized.push_back(row_index);
    }
  }
  normalized.insert(
      normalized.end(), free_row_indices.begin(), free_row_indices.end());
  if (normalized.size() + keys.size() != static_cast<size_t>(next_row_index)) {
    throw std::runtime_error(
        "RecStore checkpoint allocator state is inconsistent");
  }
  return normalized;
}

std::vector<int64_t>
IndexedEmbeddingTable::ExistingRows(base::ConstArray<uint64_t> keys) {
  if (kv->ActiveKeyCount() == 0)
    return {};
  std::vector<BaseKV::DirectFixedRow> old_rows;
  std::vector<int64_t> old_indices(keys.Size(), -1);
  if (keys.Size() != 0 &&
      !kv->BatchGetDirectFixedRows(
          keys, static_cast<int64_t>(keys.Size()), storage_dim, 0, &old_rows)) {
    throw std::runtime_error("existing-row lookup failed");
  }
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  for (size_t i = 0; i < old_rows.size(); ++i) {
    if (old_rows[i].missing)
      continue;
    if (old_rows[i].data == nullptr || old_rows[i].size != row_bytes) {
      throw std::runtime_error("existing row is invalid");
    }
    std::memcpy(&old_indices[i], old_rows[i].data, sizeof(int64_t));
  }
  return old_indices;
}

void IndexedEmbeddingTable::ReconcileRows(
    base::ConstArray<uint64_t> keys,
    const std::vector<int64_t>& old_indices,
    const int64_t* indices) {
  // New mappings are already live. A row reassigned within this batch stays
  // live.
  for (size_t i = 0; i < old_indices.size(); ++i) {
    const int64_t old = old_indices[i];
    if (old < 0 || old == indices[i] ||
        static_cast<size_t>(old) >= direct_rows.size())
      continue;
    auto& ref = direct_rows[old];
    if (ref.row && ref.key == keys[static_cast<int>(i)]) {
      ref = {};
      ClearAdamSlotRow(old);
      free_row_indices.push_back(old);
    }
  }
  // Explicit indices can claim a free row without calling AllocateRowIndex.
  free_row_indices.erase(
      std::remove_if(free_row_indices.begin(),
                     free_row_indices.end(),
                     [&](int64_t row) {
                       return static_cast<size_t>(row) < direct_rows.size() &&
                              direct_rows[row].row;
                     }),
      free_row_indices.end());
}

void IndexedEmbeddingTable::Put(base::ConstArray<uint64_t> keys,
                                const int64_t* indices,
                                const float* values) {
  if (indices == nullptr || values == nullptr) {
    throw std::invalid_argument(
        "put_indexed: ids, indices, and values must be non-null");
  }

  std::lock_guard<std::mutex> lock(mu);
  const auto old_indices = ExistingRows(keys);
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  std::vector<float> packed(
      static_cast<size_t>(keys.Size()) * static_cast<size_t>(storage_dim));
  std::vector<base::ConstArray<float>> arrays(static_cast<size_t>(keys.Size()));
  for (int i = 0; i < keys.Size(); ++i) {
    const int64_t row_index = indices[i];
    if (row_index < 0 || row_index >= capacity) {
      throw std::invalid_argument("put_indexed: row index is out of range");
    }
    float* row = packed.data() +
                 static_cast<size_t>(i) * static_cast<size_t>(storage_dim);
    std::memcpy(row, &row_index, sizeof(int64_t));
    std::memcpy(row + sizeof(int64_t) / sizeof(float),
                values + static_cast<size_t>(i) * static_cast<size_t>(dim),
                static_cast<size_t>(dim) * sizeof(float));
    arrays[static_cast<size_t>(i)] =
        base::ConstArray<float>(row, static_cast<int>(storage_dim));
    next_row_index = std::max(next_row_index, row_index + 1);
  }
  if (keys.Size() != 0) {
    kv->BatchPut(keys, &arrays, 0);
    std::vector<BaseKV::DirectFixedRow> new_rows;
    if (!kv->BatchGetDirectFixedRows(
            keys,
            static_cast<int64_t>(keys.Size()),
            storage_dim,
            0,
            &new_rows)) {
      throw std::runtime_error("put_indexed: inserted-row lookup failed");
    }
    EnsureDirectRows(next_row_index);
    for (int i = 0; i < keys.Size(); ++i) {
      const auto& row = new_rows[static_cast<size_t>(i)];
      if (row.missing || row.data == nullptr || row.size != row_bytes) {
        throw std::runtime_error("put_indexed: inserted row is invalid");
      }
      int64_t row_index = -1;
      std::memcpy(&row_index, row.data, sizeof(int64_t));
      if (row_index < 0 || row_index >= next_row_index) {
        throw std::runtime_error(
            "put_indexed: inserted stable index is invalid");
      }
      direct_rows[static_cast<size_t>(row_index)] =
          DirectRowRef{keys[i], row.data};
    }
    ReconcileRows(keys, old_indices, indices);
  }
}

IndexedEmbeddingTable::BulkInsertStats IndexedEmbeddingTable::BulkInsertLocked(
    base::ConstArray<uint64_t> keys,
    const int64_t* indices,
    const float* values) {
  using clock      = std::chrono::steady_clock;
  const auto start = clock::now();
  if (keys.Size() == 0) {
    return BulkInsertStats{};
  }
  if (keys.Size() != 0 && (indices == nullptr || values == nullptr)) {
    throw std::invalid_argument(
        "bulk_insert_indexed: ids, indices, and values must be non-null");
  }
  int invalid_index     = 0;
  int64_t max_row_index = -1;
  const int workers     = EffectiveWorkers(keys.Size());
#pragma omp parallel for num_threads(workers) schedule(static)                 \
    reduction(| : invalid_index) reduction(max : max_row_index)
  for (int64_t i = 0; i < static_cast<int64_t>(keys.Size()); ++i) {
    const int64_t row_index = indices[i];
    if (row_index < 0 || row_index >= capacity) {
      invalid_index = 1;
      continue;
    }
    max_row_index = std::max(max_row_index, row_index);
  }
  if (invalid_index != 0) {
    throw std::invalid_argument(
        "bulk_insert_indexed: row index is out of range");
  }
  const auto validate_end = clock::now();

  uint64_t slot_prepare_ns = 0;
  std::vector<BaseKV::BulkLoadStats> worker_stats(static_cast<size_t>(workers));
  std::vector<uint8_t> worker_ok(static_cast<size_t>(workers), 1);
  std::vector<std::exception_ptr> errors(workers);
  EnsureDirectRows(max_row_index + 1);
  inserted_rows_scratch.resize(static_cast<size_t>(keys.Size()));
  if (eager_adam_slots) {
    const auto slot_start = clock::now();
    EnsureAdamSlotRows(max_row_index + 1);
    slot_prepare_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock::now() - slot_start)
            .count());
  }
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  std::vector<float> packed_rows(
      static_cast<size_t>(keys.Size()) * static_cast<size_t>(storage_dim));
#pragma omp parallel for num_threads(workers) schedule(static)
  for (int worker = 0; worker < workers; ++worker) {
    const size_t begin =
        static_cast<size_t>(keys.Size()) * static_cast<size_t>(worker) /
        static_cast<size_t>(workers);
    const size_t end =
        static_cast<size_t>(keys.Size()) * static_cast<size_t>(worker + 1) /
        static_cast<size_t>(workers);
    if (begin == end)
      continue;
    for (size_t i = begin; i < end; ++i) {
      float* row = packed_rows.data() + i * static_cast<size_t>(storage_dim);
      std::memcpy(row, indices + i, sizeof(int64_t));
      std::memcpy(row + sizeof(int64_t) / sizeof(float),
                  values + i * static_cast<size_t>(dim),
                  static_cast<size_t>(dim) * sizeof(float));
    }
    try {
      worker_ok[static_cast<size_t>(worker)] =
          kv->BulkLoadFixedRows(
              base::ConstArray<uint64_t>(
                  keys.Data() + begin, static_cast<int>(end - begin)),
              packed_rows.data() + begin * static_cast<size_t>(storage_dim),
              row_bytes,
              static_cast<int64_t>(end - begin),
              static_cast<unsigned>(worker),
              &worker_stats[static_cast<size_t>(worker)],
              inserted_rows_scratch.data() + begin)
              ? 1
              : 0;
    } catch (...) {
      errors[worker] = std::current_exception();
    }
  }
  for (const auto& error : errors) {
    if (error)
      std::rethrow_exception(error);
  }
  if (!std::all_of(worker_ok.begin(), worker_ok.end(), [](uint8_t ok) {
        return ok != 0;
      })) {
    throw std::runtime_error("BulkLoadFixedRows failed for local indexed rows");
  }
  for (int i = 0; i < keys.Size(); ++i) {
    const int64_t row_index = indices[i];
    const auto& row         = inserted_rows_scratch[static_cast<size_t>(i)];
    if (row.missing || row.data == nullptr || row.size != row_bytes) {
      throw std::runtime_error(
          "BulkLoadFixedRows returned an invalid direct row");
    }
    direct_rows[static_cast<size_t>(row_index)] =
        DirectRowRef{keys[i], row.data};
  }
  next_row_index        = std::max(next_row_index, max_row_index + 1);
  const auto insert_end = clock::now();

  BulkInsertStats stats;
  auto ns = [](clock::duration d) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
  };
  stats.pack_ns          = ns(validate_end - start);
  stats.engine_insert_ns = ns(insert_end - validate_end);
  stats.slot_prepare_ns  = slot_prepare_ns;
  stats.total_ns         = ns(insert_end - start);
  auto sum_field         = [&](auto member) {
    uint64_t cpu = 0;
    uint64_t max = 0;
    for (const auto& worker_stat : worker_stats) {
      const uint64_t value = worker_stat.*member;
      cpu += value;
      max = std::max(max, value);
    }
    return std::make_pair(cpu, max);
  };
  const auto prepare     = sum_field(&BaseKV::BulkLoadStats::prepare_ns);
  const auto value_alloc = sum_field(&BaseKV::BulkLoadStats::value_alloc_ns);
  const auto handle_validate =
      sum_field(&BaseKV::BulkLoadStats::handle_validate_ns);
  const auto index_put    = sum_field(&BaseKV::BulkLoadStats::index_put_ns);
  const auto key_track    = sum_field(&BaseKV::BulkLoadStats::key_track_ns);
  const auto worker_total = sum_field(&BaseKV::BulkLoadStats::total_ns);
  stats.bulk_cpu_ns       = {
      prepare.first,
      value_alloc.first,
      handle_validate.first,
      index_put.first,
      key_track.first,
      worker_total.first};
  stats.bulk_max_ns = {
      prepare.second,
      value_alloc.second,
      handle_validate.second,
      index_put.second,
      key_track.second,
      worker_total.second};
  return stats;
}

IndexedEmbeddingTable::BulkInsertStats IndexedEmbeddingTable::BulkInsert(
    base::ConstArray<uint64_t> keys,
    const int64_t* indices,
    const float* values) {
  std::lock_guard<std::mutex> lock(mu);
  const auto old_indices = ExistingRows(keys);
  auto stats             = BulkInsertLocked(keys, indices, values);
  ReconcileRows(keys, old_indices, indices);
  return stats;
}

Profile IndexedEmbeddingTable::StorageStats() {
  std::lock_guard<std::mutex> lock(mu);
  const uint64_t active_rows = kv->ActiveKeyCount();
  const uint64_t stable_rows = static_cast<uint64_t>(next_row_index);
  const uint64_t free_rows   = static_cast<uint64_t>(free_row_indices.size());
  const uint64_t embedding_row_bytes =
      static_cast<uint64_t>(dim) * sizeof(float);
  const uint64_t value_row_bytes =
      static_cast<uint64_t>(storage_dim) * sizeof(float);
  const uint64_t adam_bytes =
      static_cast<uint64_t>(adam_slot_blocks.size()) *
      static_cast<uint64_t>(kAdamSlotBlockRows) * static_cast<uint64_t>(dim) *
      sizeof(float) * 2;
  Profile stats;
  stats["capacity"]            = static_cast<double>(capacity);
  stats["active_rows"]         = static_cast<double>(active_rows);
  stats["stable_rows"]         = static_cast<double>(stable_rows);
  stats["free_rows"]           = static_cast<double>(free_rows);
  stats["embedding_row_bytes"] = static_cast<double>(embedding_row_bytes);
  stats["value_row_bytes"]     = static_cast<double>(value_row_bytes);
  stats["adam_slot_bytes"]     = static_cast<double>(adam_bytes);
  stats["direct_row_bytes"] =
      static_cast<double>(direct_rows.size() * sizeof(DirectRowRef));
  stats["estimated_embedding_bytes"] =
      static_cast<double>(stable_rows * embedding_row_bytes);
  stats["estimated_value_bytes"] =
      static_cast<double>(active_rows * value_row_bytes);
  return stats;
}

} // namespace recstore::embedding
