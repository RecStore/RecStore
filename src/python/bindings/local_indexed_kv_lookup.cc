#include "local_indexed_kv.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <unistd.h>

#include "storage/index/utils/hash.h"

namespace recstore::python {
namespace {

enum class MissingAllocationProof { None, SignedInt64, PartitionUInt64 };

const char* MissingAllocationProofName(MissingAllocationProof proof) {
  switch (proof) {
  case MissingAllocationProof::SignedInt64:
    return "signed_int64";
  case MissingAllocationProof::PartitionUInt64:
    return "quanta_partition_uint64";
  default:
    return "none";
  }
}

// Strict ordering under either bijection proves missing-key uniqueness.
// Quanta ids_partition_kernel.cu sorts rotR16(key) through a uint64_t pointer;
// flipping the sign bit separately recognizes ordinary signed-int64 order.
// Found keys do not affect either proof. Neither transform reorders the input.
MissingAllocationProof AllocateMissingRowIndices(
    LocalIndexedKV& store,
    const Int64KeyView& keys,
    const bool* found,
    int64_t* indices,
    size_t reserve_count = 0) {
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
    // Keep allocation in input order, including free-list LIFO reuse and the
    // original partial-reservation behavior when row capacity is exhausted.
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!found[i])
        indices[i] = store.AllocateRowIndex();
    }
    return signed_sorted ? MissingAllocationProof::SignedInt64
                         : MissingAllocationProof::PartitionUInt64;
  }

  std::unordered_map<uint64_t, int64_t> new_indices;
  if (reserve_count != 0)
    new_indices.reserve(reserve_count);
  for (size_t i = 0; i < keys.size(); ++i) {
    if (found[i])
      continue;
    auto it = new_indices.find(keys[i]);
    if (it == new_indices.end())
      it = new_indices.emplace(keys[i], store.AllocateRowIndex()).first;
    indices[i] = it->second;
  }
  return MissingAllocationProof::None;
}

} // namespace

py::tuple LocalIndexedKV::LookupIndexedImpl(
    const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& ids,
    bool allocate_missing,
    py::dict* profile) {
  using clock            = std::chrono::steady_clock;
  const auto total_start = clock::now();
  const auto keys        = CheckIdsView(ids);
  const auto convert_end = clock::now();
  const auto n           = static_cast<py::ssize_t>(keys.size());
  py::array_t<int64_t> indices(OneDimShape(n));
  py::array_t<float> values({n, static_cast<py::ssize_t>(dim)});
  py::array_t<bool> found(OneDimShape(n));
  auto* index_ptr      = indices.mutable_data();
  auto* value_ptr      = values.mutable_data();
  auto* found_ptr      = found.mutable_data();
  const auto alloc_end = clock::now();

  std::unique_lock<std::mutex> lock(mu);
  const auto lock_end = clock::now();
  const int workers   = EffectiveWorkers(keys.size());
  std::vector<BaseKV::BatchGetFlatStats> worker_stats(
      static_cast<size_t>(workers));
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
        &local_rows,
        &worker_stats[static_cast<size_t>(worker)]);
    if (!ok || local_rows.size() != end - begin) {
      worker_ok[static_cast<size_t>(worker)] = 0;
      continue;
    }
  }
  if (!std::all_of(worker_ok.begin(), worker_ok.end(), [](uint8_t ok) {
        return ok != 0;
      })) {
    throw std::runtime_error("BatchGetDirectFixedRows failed");
  }
  const auto engine_end  = clock::now();
  const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
  int invalid_row        = 0;
#pragma omp parallel for num_threads(workers) schedule(static)                 \
    reduction(| : invalid_row)
  for (int worker = 0; worker < workers; ++worker) {
    const size_t begin = keys.size() * static_cast<size_t>(worker) /
                         static_cast<size_t>(workers);
    const auto& local_rows = worker_rows_scratch[static_cast<size_t>(worker)];
    for (size_t local = 0; local < local_rows.size(); ++local) {
      const size_t i  = begin + local;
      const auto& row = local_rows[local];
      if (row.missing) {
        found_ptr[i] = false;
        std::memset(value_ptr + i * static_cast<size_t>(dim),
                    0,
                    static_cast<size_t>(dim) * sizeof(float));
        index_ptr[i] = -1;
        continue;
      }
      if (row.data == nullptr || row.size != row_bytes) {
        invalid_row = 1;
        continue;
      }
      found_ptr[i] = true;
      std::memcpy(index_ptr + i, row.data, sizeof(int64_t));
      std::memcpy(value_ptr + i * static_cast<size_t>(dim),
                  row.data + sizeof(int64_t),
                  static_cast<size_t>(dim) * sizeof(float));
    }
  }
  if (invalid_row != 0) {
    throw std::runtime_error("LocalIndexedKV stored row has invalid size");
  }
  auto missing_allocate_proof  = MissingAllocationProof::None;
  uint64_t missing_allocate_ns = 0;
  if (allocate_missing) {
    const auto allocation_start =
        profile != nullptr ? clock::now() : clock::time_point{};
    missing_allocate_proof =
        AllocateMissingRowIndices(*this, keys, found_ptr, index_ptr);
    if (profile != nullptr) {
      missing_allocate_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              clock::now() - allocation_start)
              .count());
    }
  }
  const auto unpack_end = clock::now();
  if (profile != nullptr) {
    auto ns = [](clock::duration d) {
      return static_cast<double>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
    };
    (*profile)["arg_convert_ns"]  = ns(convert_end - total_start);
    (*profile)["output_alloc_ns"] = ns(alloc_end - convert_end);
    (*profile)["lock_wait_ns"]    = ns(lock_end - alloc_end);
    (*profile)["engine_get_ns"]   = ns(engine_end - lock_end);
    uint64_t index_lookup_ns      = 0;
    uint64_t missing_rows         = 0;
    for (const auto& stats : worker_stats) {
      index_lookup_ns += stats.index_lookup_ns;
      missing_rows += stats.missing_rows;
    }
    (*profile)["engine_index_lookup_ns"] = static_cast<double>(index_lookup_ns);
    (*profile)["unpack_copy_ns"]         = ns(unpack_end - engine_end);
    (*profile)["missing_allocate_ns"] =
        static_cast<double>(missing_allocate_ns);
    (*profile)["missing_allocate_fast_path"] =
        missing_allocate_proof != MissingAllocationProof::None;
    (*profile)["missing_allocate_proof"] =
        MissingAllocationProofName(missing_allocate_proof);
    (*profile)["total_ns"]     = ns(unpack_end - total_start);
    (*profile)["missing_rows"] = static_cast<double>(missing_rows);
    (*profile)["rows"]         = static_cast<double>(keys.size());
    (*profile)["workers"]      = static_cast<double>(workers);
  }
  return py::make_tuple(
      std::move(indices), std::move(values), std::move(found));
}

py::tuple LocalIndexedKV::LookupIndexed(
    const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& ids,
    bool allocate_missing) {
  return LookupIndexedImpl(ids, allocate_missing, nullptr);
}

py::tuple LocalIndexedKV::LookupIndexedProfiled(
    const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& ids,
    bool allocate_missing) {
  py::dict profile;
  py::tuple result = LookupIndexedImpl(ids, allocate_missing, &profile);
  return py::make_tuple(result[0], result[1], result[2], std::move(profile));
}

py::dict LocalIndexedKV::LookupIndexedIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t indices_address,
    uintptr_t values_address,
    uintptr_t found_address,
    bool allocate_missing,
    bool release_gil,
    bool collect_profile) {
  return LookupIndexedIntoRawImpl(
      ids_address,
      num_rows,
      indices_address,
      values_address,
      found_address,
      allocate_missing,
      release_gil,
      collect_profile,
      true);
}

py::dict LocalIndexedKV::LookupIndexedLegacyIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t indices_address,
    uintptr_t values_address,
    uintptr_t found_address,
    bool allocate_missing,
    bool release_gil,
    bool collect_profile) {
  return LookupIndexedIntoRawImpl(
      ids_address,
      num_rows,
      indices_address,
      values_address,
      found_address,
      allocate_missing,
      release_gil,
      collect_profile,
      false);
}

py::dict LocalIndexedKV::LookupIndexedFusedIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t indices_address,
    uintptr_t values_address,
    uintptr_t found_address,
    bool allocate_missing,
    bool release_gil,
    bool collect_profile) {
  return LookupIndexedIntoRawImpl(
      ids_address,
      num_rows,
      indices_address,
      values_address,
      found_address,
      allocate_missing,
      release_gil,
      collect_profile,
      true);
}

py::dict LocalIndexedKV::LookupIndexedIntoRawImpl(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t indices_address,
    uintptr_t values_address,
    uintptr_t found_address,
    bool allocate_missing,
    bool release_gil,
    bool collect_profile,
    bool fused) {
  // This ABI-neutral entry point is intentionally internal. Framework
  // adapters validate dtype, device, contiguity, shape, and buffer lifetime
  // before passing the CPU tensor addresses used for this synchronous call.
  using clock            = std::chrono::steady_clock;
  const auto total_start = clock::now();
  if (num_rows < 0 ||
      static_cast<uint64_t>(num_rows) >
          static_cast<uint64_t>((std::numeric_limits<int>::max)())) {
    throw std::invalid_argument("lookup_indexed_into_raw: invalid row count");
  }
  if (num_rows > 0 && (ids_address == 0 || indices_address == 0 ||
                       values_address == 0 || found_address == 0)) {
    throw std::invalid_argument(
        "lookup_indexed_into_raw: non-empty tensors require valid pointers");
  }

  const auto keys = Int64KeyView{reinterpret_cast<const uint64_t*>(ids_address),
                                 static_cast<size_t>(num_rows)};
  auto* index_ptr = reinterpret_cast<int64_t*>(indices_address);
  auto* value_ptr = reinterpret_cast<float*>(values_address);
  auto* found_ptr = reinterpret_cast<bool*>(found_address);
  const auto convert_end = clock::now();

  const int workers = EffectiveWorkers(keys.size());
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

  auto execute = [&]() {
    lock_start = clock::now();
    std::unique_lock<std::mutex> lock(mu);
    lock_end               = clock::now();
    const size_t row_bytes = static_cast<size_t>(storage_dim) * sizeof(float);
#pragma omp parallel for num_threads(workers) schedule(static)                 \
    reduction(+ : missing_rows)
    for (int worker = 0; worker < workers; ++worker) {
      const size_t begin = keys.size() * static_cast<size_t>(worker) /
                           static_cast<size_t>(workers);
      const size_t end = keys.size() * static_cast<size_t>(worker + 1) /
                         static_cast<size_t>(workers);
      if (begin == end)
        continue;
      if (fused) {
        auto& stats          = worker_stats[static_cast<size_t>(worker)];
        const auto get_start = clock::now();
        const bool ok        = kv->BatchGetIndexedFlat(
            base::ConstArray<uint64_t>(
                keys.data() + begin, static_cast<int>(end - begin)),
            index_ptr + begin,
            value_ptr + begin * static_cast<size_t>(dim),
            found_ptr + begin,
            static_cast<int64_t>(end - begin),
            dim,
            static_cast<unsigned>(worker),
            &stats,
            collect_profile);
        worker_get_ns[static_cast<size_t>(worker)] = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock::now() - get_start)
                .count());
        worker_ok[static_cast<size_t>(worker)] = ok ? 1 : 0;
        missing_rows += stats.missing_rows;
        continue;
      }
      auto& local_rows     = worker_rows_scratch[static_cast<size_t>(worker)];
      const auto get_start = clock::now();
      const bool ok        = kv->BatchGetDirectFixedRows(
          base::ConstArray<uint64_t>(
              keys.data() + begin, static_cast<int>(end - begin)),
          static_cast<int64_t>(end - begin),
          storage_dim,
          static_cast<unsigned>(worker),
          &local_rows,
          collect_profile ? &worker_stats[static_cast<size_t>(worker)]
                                 : nullptr);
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
          found_ptr[output_row] = false;
          std::memset(value_ptr + output_row * static_cast<size_t>(dim),
                      0,
                      static_cast<size_t>(dim) * sizeof(float));
          index_ptr[output_row] = -1;
          ++missing_rows;
          continue;
        }
        if (row.data == nullptr || row.size != row_bytes) {
          worker_ok[static_cast<size_t>(worker)] = 0;
          break;
        }
        found_ptr[output_row] = true;
        std::memcpy(index_ptr + output_row, row.data, sizeof(int64_t));
        std::memcpy(value_ptr + output_row * static_cast<size_t>(dim),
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
          "lookup_indexed_into_raw: engine lookup or row unpack failed");
    }

    if (allocate_missing && missing_rows != 0) {
      const auto allocation_start =
          collect_profile ? clock::now() : clock::time_point{};
      missing_allocate_proof = AllocateMissingRowIndices(
          *this, keys, found_ptr, index_ptr, static_cast<size_t>(missing_rows));
      if (collect_profile) {
        missing_allocate_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock::now() - allocation_start)
                .count());
      }
    }
    engine_end = clock::now();
  };

  if (release_gil) {
    py::gil_scoped_release nogil;
    execute();
  } else {
    execute();
  }
  const auto total_end = clock::now();

  py::dict profile;
  profile["missing_rows"] = static_cast<double>(missing_rows);
  profile["rows"]         = static_cast<double>(keys.size());
  profile["workers"]      = static_cast<double>(workers);
  if (!collect_profile)
    return profile;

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
  auto ns = [](clock::duration duration) {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
  };
  profile["arg_convert_ns"]  = ns(convert_end - total_start);
  profile["output_alloc_ns"] = 0.0;
  profile["lock_wait_ns"]    = ns(lock_end - lock_start);
  // These are critical-path estimates inside the fused parallel region.
  profile["engine_get_ns"]     = static_cast<double>(get_max_ns);
  profile["engine_get_cpu_ns"] = static_cast<double>(get_cpu_ns);
  // `engine_index_lookup_ns` is retained as the aggregate CPU time for
  // compatibility.  The max value is the corresponding critical-path
  // estimate; summing worker times must not be compared with wall time.
  profile["engine_index_lookup_ns"] = static_cast<double>(index_lookup_cpu_ns);
  profile["engine_index_lookup_cpu_ns"] =
      static_cast<double>(index_lookup_cpu_ns);
  profile["engine_index_lookup_max_ns"] =
      static_cast<double>(index_lookup_max_ns);
  profile["unpack_copy_ns"]     = static_cast<double>(unpack_max_ns);
  profile["unpack_copy_cpu_ns"] = static_cast<double>(unpack_cpu_ns);
  if (fused) {
    uint64_t copy_cpu_ns = 0;
    uint64_t copy_max_ns = 0;
    for (const auto& stats : worker_stats) {
      copy_cpu_ns += stats.row_copy_ns;
      copy_max_ns = std::max(copy_max_ns, stats.row_copy_ns);
    }
    profile["row_copy_cpu_ns"] = static_cast<double>(copy_cpu_ns);
    profile["row_copy_max_ns"] = static_cast<double>(copy_max_ns);
  }
  profile["engine_get_unpack_ns"] = ns(engine_end - lock_end);
  profile["missing_allocate_ns"]  = static_cast<double>(missing_allocate_ns);
  profile["missing_allocate_fast_path"] =
      missing_allocate_proof != MissingAllocationProof::None;
  profile["missing_allocate_proof"] =
      MissingAllocationProofName(missing_allocate_proof);
  profile["total_ns"] = ns(total_end - total_start);
  return profile;
}

uint64_t LocalIndexedKV::LookupValuesIntoRawImpl(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t values_address,
    bool release_gil,
    py::dict* profile,
    uintptr_t missing_positions_address,
    uintptr_t row_indices_address) {
  using clock                = std::chrono::steady_clock;
  const bool collect_profile = profile != nullptr;
  const auto total_start     = clock::now();
  if (num_rows < 0 ||
      static_cast<uint64_t>(num_rows) >
          static_cast<uint64_t>((std::numeric_limits<int>::max)())) {
    throw std::invalid_argument("lookup_values_into_raw: invalid row count");
  }
  if (num_rows > 0 && (ids_address == 0 || values_address == 0)) {
    throw std::invalid_argument(
        "lookup_values_into_raw: non-empty tensors require valid pointers");
  }

  const auto keys = Int64KeyView{reinterpret_cast<const uint64_t*>(ids_address),
                                 static_cast<size_t>(num_rows)};
  auto* value_ptr = reinterpret_cast<float*>(values_address);
  auto* missing_positions =
      reinterpret_cast<int64_t*>(missing_positions_address);
  auto* row_indices = reinterpret_cast<int64_t*>(row_indices_address);
  const int workers = EffectiveWorkers(keys.size());
  std::vector<BaseKV::BatchGetFlatStats> worker_stats(
      static_cast<size_t>(workers));
  std::vector<uint8_t> worker_ok(static_cast<size_t>(workers), 1);
  clock::time_point lock_start;
  clock::time_point lock_end;
  clock::time_point engine_end;

  auto execute = [&]() {
    lock_start = clock::now();
    std::unique_lock<std::mutex> lock(mu);
    lock_end = clock::now();
    if (row_indices != nullptr && found_scratch_rows < keys.size()) {
      found_scratch      = std::make_unique<bool[]>(keys.size());
      found_scratch_rows = keys.size();
    }
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int worker = 0; worker < workers; ++worker) {
      const size_t begin = keys.size() * static_cast<size_t>(worker) /
                           static_cast<size_t>(workers);
      const size_t end = keys.size() * static_cast<size_t>(worker + 1) /
                         static_cast<size_t>(workers);
      if (begin == end)
        continue;
      auto& stats = worker_stats[static_cast<size_t>(worker)];
      if (row_indices == nullptr) {
        worker_ok[static_cast<size_t>(worker)] =
            kv->BatchGetFlatRange(
                base::ConstArray<uint64_t>(
                    keys.data() + begin, static_cast<int>(end - begin)),
                value_ptr + begin * static_cast<size_t>(dim),
                static_cast<int64_t>(end - begin),
                storage_dim,
                static_cast<int64_t>(sizeof(int64_t) / sizeof(float)),
                dim,
                static_cast<unsigned>(worker),
                &stats,
                collect_profile,
                missing_positions == nullptr ? nullptr
                                             : missing_positions + begin)
                ? 1
                : 0;
        continue;
      }

      const bool ok = kv->BatchGetIndexedFlat(
          base::ConstArray<uint64_t>(
              keys.data() + begin, static_cast<int>(end - begin)),
          row_indices + begin,
          value_ptr + begin * static_cast<size_t>(dim),
          found_scratch.get() + begin,
          static_cast<int64_t>(end - begin),
          dim,
          static_cast<unsigned>(worker),
          &stats,
          collect_profile);
      if (!ok) {
        worker_ok[static_cast<size_t>(worker)] = 0;
        continue;
      }
      uint64_t local_missing = 0;
      for (size_t local = 0; local < end - begin; ++local) {
        const size_t output = begin + local;
        if (!found_scratch[output]) {
          if (missing_positions != nullptr) {
            missing_positions[begin + local_missing] =
                static_cast<int64_t>(local);
          }
          ++local_missing;
          continue;
        }
        const int64_t row_index = row_indices[output];
        if (row_index < 0 || row_index >= next_row_index) {
          worker_ok[static_cast<size_t>(worker)] = 0;
          break;
        }
      }
      stats.missing_rows = local_missing;
    }
    engine_end = clock::now();
  };

  if (release_gil) {
    py::gil_scoped_release nogil;
    execute();
  } else {
    execute();
  }
  if (!std::all_of(worker_ok.begin(), worker_ok.end(), [](uint8_t ok) {
        return ok != 0;
      })) {
    throw std::runtime_error("lookup_values_into_raw: engine lookup failed");
  }
  const auto compact_start = clock::now();
  if (missing_positions != nullptr) {
    size_t write = 0;
    for (int worker = 0; worker < workers; ++worker) {
      const size_t begin = keys.size() * static_cast<size_t>(worker) /
                           static_cast<size_t>(workers);
      const uint64_t count =
          worker_stats[static_cast<size_t>(worker)].missing_rows;
      for (uint64_t local = 0; local < count; ++local) {
        missing_positions[write++] =
            static_cast<int64_t>(begin) + missing_positions[begin + local];
      }
    }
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

  if (!collect_profile)
    return missing_rows;

  auto ns = [](clock::duration duration) {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
  };
  (*profile)["missing_rows"] = static_cast<double>(missing_rows);
  (*profile)["rows"]         = static_cast<double>(keys.size());
  (*profile)["workers"]      = static_cast<double>(workers);
  (*profile)["lock_wait_ns"] = ns(lock_end - lock_start);
  (*profile)["engine_index_lookup_cpu_ns"] =
      static_cast<double>(index_lookup_cpu_ns);
  (*profile)["engine_index_lookup_max_ns"] =
      static_cast<double>(index_lookup_max_ns);
  (*profile)["row_copy_cpu_ns"]      = static_cast<double>(row_copy_cpu_ns);
  (*profile)["row_copy_max_ns"]      = static_cast<double>(row_copy_max_ns);
  (*profile)["engine_get_unpack_ns"] = ns(engine_end - lock_end);
  (*profile)["missing_positions_compact_ns"] = ns(compact_end - compact_start);
  (*profile)["total_ns"]                     = ns(total_end - total_start);
  return missing_rows;
}

uint64_t LocalIndexedKV::LookupValuesIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t values_address,
    bool release_gil) {
  return LookupValuesIntoRawImpl(
      ids_address, num_rows, values_address, release_gil, nullptr);
}

py::dict LocalIndexedKV::LookupValuesIntoRawProfiled(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t values_address,
    bool release_gil) {
  py::dict profile;
  LookupValuesIntoRawImpl(
      ids_address, num_rows, values_address, release_gil, &profile);
  return profile;
}

uint64_t LocalIndexedKV::LookupValuesWithMissesIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t values_address,
    uintptr_t missing_positions_address,
    bool release_gil) {
  if (num_rows > 0 && missing_positions_address == 0) {
    throw std::invalid_argument(
        "lookup_values_with_misses_into_raw: missing positions require a "
        "valid pointer");
  }
  return LookupValuesIntoRawImpl(
      ids_address,
      num_rows,
      values_address,
      release_gil,
      nullptr,
      missing_positions_address);
}

py::dict LocalIndexedKV::LookupValuesWithMissesIntoRawProfiled(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t values_address,
    uintptr_t missing_positions_address,
    bool release_gil) {
  if (num_rows > 0 && missing_positions_address == 0) {
    throw std::invalid_argument(
        "lookup_values_with_misses_into_raw_profiled: missing positions "
        "require a valid pointer");
  }
  py::dict profile;
  LookupValuesIntoRawImpl(
      ids_address,
      num_rows,
      values_address,
      release_gil,
      &profile,
      missing_positions_address);
  return profile;
}

uint64_t LocalIndexedKV::LookupValuesRowsWithMissesIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t row_indices_address,
    uintptr_t values_address,
    uintptr_t missing_positions_address,
    bool release_gil) {
  if (num_rows > 0 &&
      (row_indices_address == 0 || missing_positions_address == 0)) {
    throw std::invalid_argument(
        "lookup_values_rows_with_misses_into_raw: output pointers must be "
        "valid");
  }
  return LookupValuesIntoRawImpl(
      ids_address,
      num_rows,
      values_address,
      release_gil,
      nullptr,
      missing_positions_address,
      row_indices_address);
}

py::dict LocalIndexedKV::LookupValuesRowsWithMissesIntoRawProfiled(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t row_indices_address,
    uintptr_t values_address,
    uintptr_t missing_positions_address,
    bool release_gil) {
  if (num_rows > 0 &&
      (row_indices_address == 0 || missing_positions_address == 0)) {
    throw std::invalid_argument(
        "lookup_values_rows_with_misses_into_raw_profiled: output pointers "
        "must be valid");
  }
  py::dict profile;
  LookupValuesIntoRawImpl(
      ids_address,
      num_rows,
      values_address,
      release_gil,
      &profile,
      missing_positions_address,
      row_indices_address);
  return profile;
}

py::dict LocalIndexedKV::LookupValuesRowsInitMissingIntoRaw(
    uintptr_t ids_address,
    int64_t num_rows,
    uintptr_t row_indices_address,
    uintptr_t values_address,
    uintptr_t missing_positions_address,
    py::function initializer,
    bool release_gil) {
  using clock            = std::chrono::steady_clock;
  const auto total_start = clock::now();
  if (num_rows < 0 ||
      (num_rows > 0 &&
       (ids_address == 0 || row_indices_address == 0 || values_address == 0 ||
        missing_positions_address == 0))) {
    throw std::invalid_argument(
        "lookup_values_rows_init_missing_into_raw: invalid arguments");
  }
  if (!initializer) {
    throw std::invalid_argument(
        "lookup_values_rows_init_missing_into_raw: initializer is required");
  }

  const auto keys = Int64KeyView{reinterpret_cast<const uint64_t*>(ids_address),
                                 static_cast<size_t>(num_rows)};
  auto* rows      = reinterpret_cast<int64_t*>(row_indices_address);
  auto* values    = reinterpret_cast<float*>(values_address);
  auto* missing_positions =
      reinterpret_cast<int64_t*>(missing_positions_address);

  py::dict lookup_profile;
  const uint64_t missing_count = LookupValuesIntoRawImpl(
      ids_address,
      num_rows,
      values_address,
      release_gil,
      &lookup_profile,
      missing_positions_address,
      row_indices_address);
  const auto lookup_end = clock::now();
  const double lookup_only_ns =
      static_cast<double>(lookup_profile["total_ns"].cast<double>());
  if (missing_count == 0) {
    lookup_profile["initialized_rows"] = 0.0;
    lookup_profile["init_ns"]          = 0.0;
    lookup_profile["insert_ns"]        = 0.0;
    lookup_profile["fused_missing"]    = true;
    lookup_profile["total_ns"]         = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            lookup_end - total_start)
            .count());
    return lookup_profile;
  }
  if (missing_count > static_cast<uint64_t>(num_rows)) {
    throw std::runtime_error(
        "lookup_values_rows_init_missing_into_raw: missing count exceeds rows");
  }

  // This fast path is for the training contract where the lookup input is
  // unique. AllocateMissingRowIndices dedups duplicate misses onto one row,
  // but BulkLoadIndexedFloatRange would then insert the same key twice while
  // the caller copies two different initialized rows back. Reject duplicates
  // instead of silently returning values that a later lookup does not match.
  std::unordered_set<uint64_t> unique_missing;
  unique_missing.reserve(static_cast<size_t>(missing_count));
  for (uint64_t i = 0; i < missing_count; ++i) {
    const int64_t position = missing_positions[i];
    if (position < 0 || position >= num_rows) {
      throw std::runtime_error(
          "lookup_values_rows_init_missing_into_raw: invalid missing position");
    }
    if (!unique_missing.insert(keys[static_cast<size_t>(position)]).second) {
      throw std::invalid_argument(
          "lookup_values_rows_init_missing_into_raw: duplicate missing key");
    }
  }

  std::unique_ptr<bool[]> found(new bool[static_cast<size_t>(num_rows)]);
  std::fill(found.get(), found.get() + num_rows, true);
  for (uint64_t i = 0; i < missing_count; ++i) {
    found[static_cast<size_t>(missing_positions[i])] = false;
  }

  MissingAllocationProof allocation_proof = MissingAllocationProof::None;
  std::vector<uint64_t> missing_keys(static_cast<size_t>(missing_count));
  std::vector<int64_t> missing_rows(static_cast<size_t>(missing_count));
  const auto allocate_start = clock::now();
  {
    std::lock_guard<std::mutex> lock(mu);
    allocation_proof = AllocateMissingRowIndices(
        *this, keys, found.get(), rows, missing_count);
    for (uint64_t i = 0; i < missing_count; ++i) {
      const size_t position = static_cast<size_t>(missing_positions[i]);
      missing_keys[static_cast<size_t>(i)] = keys[position];
      missing_rows[static_cast<size_t>(i)] = rows[position];
    }
  }
  const auto allocate_end = clock::now();

  py::array_t<float, py::array::c_style | py::array::forcecast> initialized =
      initializer(static_cast<py::ssize_t>(missing_count));
  if (initialized.ndim() != 2 ||
      initialized.shape(0) != static_cast<py::ssize_t>(missing_count) ||
      initialized.shape(1) != static_cast<py::ssize_t>(dim)) {
    throw std::invalid_argument(
        "lookup_values_rows_init_missing_into_raw: initializer must return "
        "[missing_rows, embedding_dim]");
  }
  const auto init_end = clock::now();

  BulkInsertStats insert_stats;
  auto insert = [&]() {
    std::lock_guard<std::mutex> lock(mu);
    insert_stats = BulkInsertIndexedLocked(
        Int64KeyView{missing_keys.data(), missing_keys.size()},
        missing_rows.data(),
        initialized.data());
  };
  // Drop the GIL before mu so mu is released before the GIL is reacquired.
  if (release_gil) {
    py::gil_scoped_release nogil;
    insert();
  } else {
    insert();
  }
  const auto insert_end = clock::now();

  const int workers = EffectiveWorkers(static_cast<size_t>(missing_count));
#pragma omp parallel for num_threads(workers) schedule(static)
  for (int64_t i = 0; i < static_cast<int64_t>(missing_count); ++i) {
    const size_t position = static_cast<size_t>(missing_positions[i]);
    std::memcpy(values + position * static_cast<size_t>(dim),
                initialized.data(static_cast<py::ssize_t>(i), 0),
                static_cast<size_t>(dim) * sizeof(float));
  }
  const auto total_end = clock::now();

  auto ns = [](clock::duration duration) {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
  };
  lookup_profile["missing_rows"]     = static_cast<double>(missing_count);
  lookup_profile["initialized_rows"] = static_cast<double>(missing_count);
  lookup_profile["missing_allocate_proof"] =
      MissingAllocationProofName(allocation_proof);
  lookup_profile["engine_internal_us"]  = lookup_only_ns / 1000.0;
  lookup_profile["missing_allocate_ns"] = ns(allocate_end - allocate_start);
  lookup_profile["init_ns"]             = ns(init_end - allocate_end);
  lookup_profile["insert_ns"]           = ns(insert_end - init_end);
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
    lookup_profile[py::str(std::string("bulk_") + kBulkFields[i] + "_cpu_ns")] =
        static_cast<double>(insert_stats.bulk_cpu_ns[i]);
    lookup_profile[py::str(std::string("bulk_") + kBulkFields[i] + "_max_ns")] =
        static_cast<double>(insert_stats.bulk_max_ns[i]);
  }
  lookup_profile["fused_missing"] = true;
  lookup_profile["total_ns"]      = ns(total_end - total_start);
  return lookup_profile;
}

} // namespace recstore::python
