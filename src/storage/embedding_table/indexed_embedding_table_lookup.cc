#include "storage/embedding_table/indexed_embedding_table.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace recstore::embedding {
namespace {

enum class MissingAllocationProof { None, SignedInt64, PartitionUInt64 };

// Strict ordering under either bijection proves missing-key uniqueness.
// Quanta ids_partition_kernel.cu sorts rotR16(key) through a uint64_t pointer;
// flipping the sign bit separately recognizes ordinary signed-int64 order.
// Found keys do not affect either proof. Neither transform reorders the input.
MissingAllocationProof AllocateMissingRowIndices(
    IndexedEmbeddingTable& store,
    KeySpan keys,
    const bool* found,
    int64_t* indices,
    size_t reserve_count                 = 0,
    std::vector<int64_t>* allocated_rows = nullptr) {
  bool have_previous       = false;
  bool signed_sorted       = true;
  bool partition_sorted    = true;
  uint64_t previous_signed = 0;
  uint64_t previous_part   = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (found[i])
      continue;
    const uint64_t key           = keys[i];
    const uint64_t signed_key    = key ^ (uint64_t{1} << 63);
    const uint64_t partition_key = (key << 48) | (key >> 16);
    if (have_previous) {
      signed_sorted &= signed_key > previous_signed;
      partition_sorted &= partition_key > previous_part;
      if (!signed_sorted && !partition_sorted)
        break;
    }
    previous_signed = signed_key;
    previous_part   = partition_key;
    have_previous   = true;
  }
  if (!have_previous)
    return MissingAllocationProof::None;

  if (signed_sorted || partition_sorted) {
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!found[i]) {
        const int64_t row = store.AllocateRowIndex();
        indices[i]        = row;
        if (allocated_rows != nullptr)
          allocated_rows->push_back(row);
      }
    }
    return signed_sorted ? MissingAllocationProof::SignedInt64
                         : MissingAllocationProof::PartitionUInt64;
  }

  std::unordered_map<uint64_t, int64_t> new_indices;
  if (reserve_count != 0)
    new_indices.reserve(reserve_count);
  // Strict order already proved uniqueness on the fast paths. The fused
  // initializer needs one output per key, so reject repeats before reserving.
  if (allocated_rows != nullptr) {
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!found[i] && !new_indices.emplace(keys[i], -1).second)
        throw std::invalid_argument(
            "lookup_values_rows_init_missing_into_raw: duplicate missing key");
    }
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    if (found[i])
      continue;
    auto it = new_indices.try_emplace(keys[i], -1).first;
    if (it->second == -1) {
      const int64_t row = store.AllocateRowIndex();
      it->second        = row;
      if (allocated_rows != nullptr)
        allocated_rows->push_back(row);
    }
    indices[i] = it->second;
  }
  return MissingAllocationProof::None;
}

double Ns(std::chrono::steady_clock::duration duration) {
  return static_cast<double>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
}

} // namespace

Profile IndexedEmbeddingTable::LookupIndexed(
    base::ConstArray<uint64_t> keys,
    int64_t* indices,
    float* values,
    bool* found,
    bool allocate_missing,
    bool collect_profile) {
  using clock            = std::chrono::steady_clock;
  const auto total_start = clock::now();
  if (keys.Size() < 0 ||
      (keys.Size() != 0 && (keys.Data() == nullptr || indices == nullptr ||
                            values == nullptr || found == nullptr))) {
    throw std::invalid_argument("lookup_indexed: invalid arguments");
  }
  const KeySpan key_span(keys);
  const auto convert_end = clock::now();

  const int workers = EffectiveWorkers(key_span.size());
  std::vector<BaseKV::BatchGetFlatStats> worker_stats(
      static_cast<size_t>(workers));
  std::vector<uint8_t> worker_ok(static_cast<size_t>(workers), 1);
  std::vector<uint64_t> worker_get_ns(static_cast<size_t>(workers), 0);
  std::vector<uint64_t> worker_unpack_ns(static_cast<size_t>(workers), 0);
  clock::time_point lock_start;
  clock::time_point lock_end;
  clock::time_point engine_end;
  uint64_t missing_rows        = 0;
  uint64_t missing_allocate_ns = 0;
  auto missing_allocate_proof  = MissingAllocationProof::None;

  lock_start = clock::now();
  std::unique_lock<std::mutex> lock(mu);
  lock_end               = clock::now();
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
#pragma omp parallel for num_threads(workers) schedule(static)                 \
    reduction(+ : missing_rows)
  for (int worker = 0; worker < workers; ++worker) {
    const size_t begin = key_span.size() * static_cast<size_t>(worker) /
                         static_cast<size_t>(workers);
    const size_t end = key_span.size() * static_cast<size_t>(worker + 1) /
                       static_cast<size_t>(workers);
    if (begin == end)
      continue;
    auto& local_rows     = worker_rows_scratch[static_cast<size_t>(worker)];
    const auto get_start = clock::now();
    const bool ok        = kv->BatchGetDirectFixedRows(
        base::ConstArray<uint64_t>(
            key_span.data() + begin, static_cast<int>(end - begin)),
        static_cast<int64_t>(end - begin),
        storage_dim,
        static_cast<unsigned>(worker),
        &local_rows,
        collect_profile ? &worker_stats[static_cast<size_t>(worker)] : nullptr);
    const auto get_end                         = clock::now();
    worker_get_ns[static_cast<size_t>(worker)] = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            get_end - get_start)
            .count());
    if (!ok || local_rows.size() != end - begin) {
      worker_ok[static_cast<size_t>(worker)] = 0;
      continue;
    }
    const auto unpack_start = clock::now();
    for (size_t local = 0; local < local_rows.size(); ++local) {
      const size_t output_row = begin + local;
      const auto& row         = local_rows[local];
      if (row.missing) {
        found[output_row] = false;
        std::memset(values + output_row * static_cast<size_t>(dim),
                    0,
                    static_cast<size_t>(dim) * sizeof(float));
        indices[output_row] = -1;
        ++missing_rows;
        continue;
      }
      if (row.data == nullptr || row.size != row_bytes) {
        worker_ok[static_cast<size_t>(worker)] = 0;
        break;
      }
      found[output_row] = true;
      std::memcpy(indices + output_row, row.data, sizeof(int64_t));
      std::memcpy(values + output_row * static_cast<size_t>(dim),
                  row.data + sizeof(int64_t),
                  static_cast<size_t>(dim) * sizeof(float));
    }
    worker_unpack_ns[static_cast<size_t>(worker)] = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock::now() - unpack_start)
            .count());
  }
  if (!std::all_of(worker_ok.begin(), worker_ok.end(), [](uint8_t ok) {
        return ok != 0;
      })) {
    throw std::runtime_error(
        "lookup_indexed: engine lookup or row unpack failed");
  }
  if (allocate_missing && missing_rows != 0) {
    const auto allocation_start =
        collect_profile ? clock::now() : clock::time_point{};
    missing_allocate_proof = AllocateMissingRowIndices(
        *this, key_span, found, indices, static_cast<size_t>(missing_rows));
    if (collect_profile) {
      missing_allocate_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              clock::now() - allocation_start)
              .count());
    }
  }
  engine_end = clock::now();

  Profile profile;
  profile["missing_rows"] = static_cast<double>(missing_rows);
  profile["rows"]         = static_cast<double>(key_span.size());
  profile["workers"]      = static_cast<double>(workers);
  if (!collect_profile) {
    return profile;
  }
  uint64_t get_cpu_ns          = 0;
  uint64_t get_max_ns          = 0;
  uint64_t unpack_cpu_ns       = 0;
  uint64_t unpack_max_ns       = 0;
  uint64_t index_lookup_cpu_ns = 0;
  uint64_t index_lookup_max_ns = 0;
  for (int worker = 0; worker < workers; ++worker) {
    const size_t index = static_cast<size_t>(worker);
    get_cpu_ns += worker_get_ns[index];
    get_max_ns = std::max(get_max_ns, worker_get_ns[index]);
    unpack_cpu_ns += worker_unpack_ns[index];
    unpack_max_ns = std::max(unpack_max_ns, worker_unpack_ns[index]);
    index_lookup_cpu_ns += worker_stats[index].index_lookup_ns;
    index_lookup_max_ns =
        std::max(index_lookup_max_ns, worker_stats[index].index_lookup_ns);
  }
  profile["arg_convert_ns"]         = Ns(convert_end - total_start);
  profile["output_alloc_ns"]        = 0.0;
  profile["lock_wait_ns"]           = Ns(lock_end - lock_start);
  profile["engine_get_ns"]          = static_cast<double>(get_max_ns);
  profile["engine_get_cpu_ns"]      = static_cast<double>(get_cpu_ns);
  profile["engine_index_lookup_ns"] = static_cast<double>(index_lookup_cpu_ns);
  profile["engine_index_lookup_cpu_ns"] =
      static_cast<double>(index_lookup_cpu_ns);
  profile["engine_index_lookup_max_ns"] =
      static_cast<double>(index_lookup_max_ns);
  profile["unpack_copy_ns"]       = static_cast<double>(unpack_max_ns);
  profile["unpack_copy_cpu_ns"]   = static_cast<double>(unpack_cpu_ns);
  profile["engine_get_unpack_ns"] = Ns(engine_end - lock_end);
  profile["missing_allocate_ns"]  = static_cast<double>(missing_allocate_ns);
  profile["missing_allocate_fast_path"] =
      missing_allocate_proof != MissingAllocationProof::None ? 1.0 : 0.0;
  profile["missing_allocate_proof_code"] =
      static_cast<double>(static_cast<int>(missing_allocate_proof));
  profile["total_ns"] = Ns(engine_end - total_start);
  return profile;
}

Profile IndexedEmbeddingTable::LookupValues(
    base::ConstArray<uint64_t> keys,
    float* values,
    int64_t* missing_positions,
    int64_t* row_indices,
    bool collect_profile,
    uint64_t* missing_count) {
  using clock            = std::chrono::steady_clock;
  const auto total_start = clock::now();
  if (keys.Size() < 0 ||
      (keys.Size() != 0 && (keys.Data() == nullptr || values == nullptr))) {
    throw std::invalid_argument("lookup_values_into_raw: invalid arguments");
  }
  const KeySpan key_span(keys);
  auto* value_ptr   = values;
  const int workers = EffectiveWorkers(key_span.size());
  std::vector<BaseKV::BatchGetFlatStats> worker_stats(
      static_cast<size_t>(workers));
  std::vector<uint8_t> worker_ok(static_cast<size_t>(workers), 1);
  clock::time_point lock_start;
  clock::time_point lock_end;
  clock::time_point engine_end;

  lock_start = clock::now();
  std::unique_lock<std::mutex> lock(mu);
  lock_end = clock::now();
  if (row_indices != nullptr && found_scratch_rows < key_span.size()) {
    found_scratch      = std::make_unique<bool[]>(key_span.size());
    found_scratch_rows = key_span.size();
  }
#pragma omp parallel for num_threads(workers) schedule(static)
  for (int worker = 0; worker < workers; ++worker) {
    const size_t begin = key_span.size() * static_cast<size_t>(worker) /
                         static_cast<size_t>(workers);
    const size_t end = key_span.size() * static_cast<size_t>(worker + 1) /
                       static_cast<size_t>(workers);
    if (begin == end)
      continue;
    auto& stats = worker_stats[static_cast<size_t>(worker)];
    if (row_indices == nullptr) {
      BaseKV::MissingPositionsOutput missing;
      if (missing_positions != nullptr) {
        missing.positions =
            reinterpret_cast<uint64_t*>(missing_positions + begin);
        missing.capacity = end - begin;
      }
      worker_ok[static_cast<size_t>(worker)] =
          kv->BatchGetFlatRangeWithMissing(
              base::ConstArray<uint64_t>(
                  key_span.data() + begin, static_cast<int>(end - begin)),
              value_ptr + begin * static_cast<size_t>(dim),
              static_cast<int64_t>(end - begin),
              storage_dim,
              static_cast<int64_t>(sizeof(int64_t) / sizeof(float)),
              dim,
              static_cast<unsigned>(worker),
              missing_positions == nullptr ? nullptr : &missing,
              &stats,
              collect_profile)
              ? 1
              : 0;
      continue;
    }

    auto& local_rows = worker_rows_scratch[static_cast<size_t>(worker)];
    const bool ok    = kv->BatchGetDirectFixedRows(
        base::ConstArray<uint64_t>(
            key_span.data() + begin, static_cast<int>(end - begin)),
        static_cast<int64_t>(end - begin),
        storage_dim,
        static_cast<unsigned>(worker),
        &local_rows,
        collect_profile ? &stats : nullptr);
    if (!ok || local_rows.size() != end - begin) {
      worker_ok[static_cast<size_t>(worker)] = 0;
      continue;
    }
    uint64_t local_missing = 0;
    const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
    for (size_t local = 0; local < end - begin; ++local) {
      const size_t output = begin + local;
      const auto& row     = local_rows[local];
      if (row.missing) {
        found_scratch[output] = false;
        std::memset(value_ptr + output * static_cast<size_t>(dim),
                    0,
                    static_cast<size_t>(dim) * sizeof(float));
        row_indices[output] = -1;
        if (missing_positions != nullptr) {
          missing_positions[begin + local_missing] =
              static_cast<int64_t>(local);
        }
        ++local_missing;
        continue;
      }
      if (row.data == nullptr || row.size != row_bytes) {
        worker_ok[static_cast<size_t>(worker)] = 0;
        break;
      }
      found_scratch[output] = true;
      int64_t row_index     = -1;
      std::memcpy(&row_index, row.data, sizeof(int64_t));
      if (row_index < 0 || row_index >= next_row_index) {
        worker_ok[static_cast<size_t>(worker)] = 0;
        break;
      }
      row_indices[output] = row_index;
      std::memcpy(value_ptr + output * static_cast<size_t>(dim),
                  row.data + sizeof(int64_t),
                  static_cast<size_t>(dim) * sizeof(float));
    }
    stats.missing_rows = local_missing;
  }
  engine_end = clock::now();
  if (!std::all_of(worker_ok.begin(), worker_ok.end(), [](uint8_t ok) {
        return ok != 0;
      })) {
    throw std::runtime_error("lookup_values_into_raw: engine lookup failed");
  }
  const auto compact_start = clock::now();
  if (missing_positions != nullptr) {
    size_t write = 0;
    for (int worker = 0; worker < workers; ++worker) {
      const size_t begin = key_span.size() * static_cast<size_t>(worker) /
                           static_cast<size_t>(workers);
      const uint64_t count =
          worker_stats[static_cast<size_t>(worker)].missing_rows;
      for (uint64_t local = 0; local < count; ++local) {
        missing_positions[write++] =
            static_cast<int64_t>(begin) + missing_positions[begin + local];
      }
    }
    if (missing_count != nullptr) {
      *missing_count = write;
    }
  } else if (missing_count != nullptr) {
    uint64_t count = 0;
    for (const auto& stats : worker_stats) {
      count += stats.missing_rows;
    }
    *missing_count = count;
  }
  const auto compact_end = clock::now();
  const auto total_end   = clock::now();

  uint64_t missing_rows        = 0;
  uint64_t index_lookup_cpu_ns = 0;
  uint64_t index_lookup_max_ns = 0;
  uint64_t row_copy_cpu_ns     = 0;
  uint64_t row_copy_max_ns     = 0;
  for (const auto& stats : worker_stats) {
    missing_rows += stats.missing_rows;
    index_lookup_cpu_ns += stats.index_lookup_ns;
    index_lookup_max_ns = std::max(index_lookup_max_ns, stats.index_lookup_ns);
    row_copy_cpu_ns += stats.row_copy_ns;
    row_copy_max_ns = std::max(row_copy_max_ns, stats.row_copy_ns);
  }
  if (missing_count != nullptr && missing_positions == nullptr) {
    *missing_count = missing_rows;
  }

  Profile profile;
  profile["missing_rows"] = static_cast<double>(missing_rows);
  profile["rows"]         = static_cast<double>(key_span.size());
  profile["workers"]      = static_cast<double>(workers);
  if (!collect_profile) {
    return profile;
  }
  profile["lock_wait_ns"] = Ns(lock_end - lock_start);
  profile["engine_index_lookup_cpu_ns"] =
      static_cast<double>(index_lookup_cpu_ns);
  profile["engine_index_lookup_max_ns"] =
      static_cast<double>(index_lookup_max_ns);
  profile["row_copy_cpu_ns"]      = static_cast<double>(row_copy_cpu_ns);
  profile["row_copy_max_ns"]      = static_cast<double>(row_copy_max_ns);
  profile["engine_get_unpack_ns"] = Ns(engine_end - lock_end);
  profile["missing_positions_compact_ns"] = Ns(compact_end - compact_start);
  profile["total_ns"]                     = Ns(total_end - total_start);
  return profile;
}

Profile IndexedEmbeddingTable::LookupValuesInitMissing(
    base::ConstArray<uint64_t> keys,
    float* values,
    int64_t* row_indices,
    int64_t* missing_positions,
    const std::function<void(const int64_t* ids, float* out, size_t rows)>&
        initializer) {
  using clock            = std::chrono::steady_clock;
  const auto total_start = clock::now();
  if (!initializer) {
    throw std::invalid_argument(
        "lookup_values_rows_init_missing_into_raw: initializer is required");
  }
  if (keys.Size() < 0 ||
      (keys.Size() != 0 &&
       (keys.Data() == nullptr || row_indices == nullptr || values == nullptr ||
        missing_positions == nullptr))) {
    throw std::invalid_argument(
        "lookup_values_rows_init_missing_into_raw: invalid arguments");
  }

  const KeySpan key_span(keys);
  uint64_t missing_count = 0;
  Profile lookup_profile = LookupValues(
      keys, values, missing_positions, row_indices, true, &missing_count);
  const auto lookup_end       = clock::now();
  const double lookup_only_ns = lookup_profile["total_ns"];
  if (missing_count == 0) {
    lookup_profile["initialized_rows"] = 0.0;
    lookup_profile["init_ns"]          = 0.0;
    lookup_profile["insert_ns"]        = 0.0;
    lookup_profile["fused_missing"]    = 1.0;
    lookup_profile["total_ns"]         = Ns(lookup_end - total_start);
    return lookup_profile;
  }
  if (missing_count > key_span.size()) {
    throw std::runtime_error(
        "lookup_values_rows_init_missing_into_raw: missing count exceeds rows");
  }
  for (uint64_t i = 0; i < missing_count; ++i) {
    const int64_t position = missing_positions[i];
    if (position < 0 || position >= keys.Size()) {
      throw std::runtime_error(
          "lookup_values_rows_init_missing_into_raw: invalid missing position");
    }
  }

  std::unique_ptr<bool[]> found(new bool[key_span.size()]);
  std::fill(found.get(), found.get() + key_span.size(), true);
  for (uint64_t i = 0; i < missing_count; ++i) {
    found[static_cast<size_t>(missing_positions[i])] = false;
  }

  MissingAllocationProof allocation_proof = MissingAllocationProof::None;
  std::vector<uint64_t> missing_keys(static_cast<size_t>(missing_count));
  std::vector<int64_t> missing_rows(static_cast<size_t>(missing_count));
  std::vector<int64_t> allocated_rows;
  allocated_rows.reserve(static_cast<size_t>(missing_count));
  std::vector<float> initialized(
      static_cast<size_t>(missing_count) * static_cast<size_t>(dim));
  std::vector<int64_t> missing_ids(static_cast<size_t>(missing_count));
  auto rollback_reservation = [&]() {
    std::lock_guard<std::mutex> lock(mu);
    for (const auto row : allocated_rows) {
      if (row < next_row_index &&
          (static_cast<size_t>(row) >= direct_rows.size() ||
           direct_rows[row].row == nullptr))
        free_row_indices.push_back(row);
    }
  };
  const auto allocate_start = clock::now();
  try {
    std::lock_guard<std::mutex> lock(mu);
    allocation_proof = AllocateMissingRowIndices(
        *this,
        key_span,
        found.get(),
        row_indices,
        static_cast<size_t>(missing_count),
        &allocated_rows);
    for (uint64_t i = 0; i < missing_count; ++i) {
      const size_t position = static_cast<size_t>(missing_positions[i]);
      missing_keys[static_cast<size_t>(i)] = key_span[position];
      missing_rows[static_cast<size_t>(i)] = row_indices[position];
    }
  } catch (...) {
    rollback_reservation();
    throw;
  }
  const auto allocate_end = clock::now();

  for (uint64_t i = 0; i < missing_count; ++i) {
    missing_ids[static_cast<size_t>(i)] =
        static_cast<int64_t>(missing_keys[static_cast<size_t>(i)]);
  }
  try {
    initializer(missing_ids.data(),
                initialized.data(),
                static_cast<size_t>(missing_count));
  } catch (...) {
    rollback_reservation();
    throw;
  }
  const auto init_end = clock::now();

  BulkInsertStats insert_stats;
  try {
    std::lock_guard<std::mutex> lock(mu);
    // The callback runs unlocked. Do not overwrite a concurrent publication
    // or return its stable row to the allocator on failure.
    const base::ConstArray<uint64_t> batch(missing_keys);
    const auto existing = ExistingRows(batch);
    if (std::any_of(existing.begin(), existing.end(), [](int64_t row) {
          return row >= 0;
        }))
      throw std::runtime_error(
          "missing key already inserted during initialization");
    for (const auto row : missing_rows) {
      if (row >= next_row_index ||
          (static_cast<size_t>(row) < direct_rows.size() &&
           direct_rows[row].row != nullptr))
        throw std::runtime_error("reserved row changed during initialization");
    }
    try {
      insert_stats =
          BulkInsertLocked(batch, missing_rows.data(), initialized.data());
    } catch (...) {
      // A worker may already have published a prefix. All keys were absent
      // under this same lock, so only this insert can own these entries.
      kv->BatchDelete(batch, 0);
      throw;
    }
  } catch (...) {
    rollback_reservation();
    throw;
  }
  const auto insert_end = clock::now();

  const int workers = EffectiveWorkers(static_cast<size_t>(missing_count));
#pragma omp parallel for num_threads(workers) schedule(static)
  for (int64_t i = 0; i < static_cast<int64_t>(missing_count); ++i) {
    const size_t position = static_cast<size_t>(missing_positions[i]);
    std::memcpy(
        values + position * static_cast<size_t>(dim),
        initialized.data() + static_cast<size_t>(i) * static_cast<size_t>(dim),
        static_cast<size_t>(dim) * sizeof(float));
  }
  const auto total_end = clock::now();

  lookup_profile["missing_rows"]     = static_cast<double>(missing_count);
  lookup_profile["initialized_rows"] = static_cast<double>(missing_count);
  lookup_profile["missing_allocate_proof_code"] =
      static_cast<double>(static_cast<int>(allocation_proof));
  lookup_profile["engine_internal_us"]  = lookup_only_ns / 1000.0;
  lookup_profile["missing_allocate_ns"] = Ns(allocate_end - allocate_start);
  lookup_profile["init_ns"]             = Ns(init_end - allocate_end);
  lookup_profile["insert_ns"]           = Ns(insert_end - init_end);
  lookup_profile["bulk_engine_insert_ns"] =
      static_cast<double>(insert_stats.engine_insert_ns);
  lookup_profile["bulk_pack_ns"] = static_cast<double>(insert_stats.pack_ns);
  lookup_profile["bulk_slot_prepare_ns"] =
      static_cast<double>(insert_stats.slot_prepare_ns);
  static constexpr const char* kBulkFields[] = {
      "prepare",
      "value_alloc",
      "handle_validate",
      "index_put",
      "key_track",
      "worker_total",
  };
  for (size_t i = 0; i < 6; ++i) {
    lookup_profile[std::string("bulk_") + kBulkFields[i] + "_cpu_ns"] =
        static_cast<double>(insert_stats.bulk_cpu_ns[i]);
    lookup_profile[std::string("bulk_") + kBulkFields[i] + "_max_ns"] =
        static_cast<double>(insert_stats.bulk_max_ns[i]);
  }
  lookup_profile["fused_missing"] = 1.0;
  lookup_profile["total_ns"]      = Ns(total_end - total_start);
  return lookup_profile;
}

} // namespace recstore::embedding
