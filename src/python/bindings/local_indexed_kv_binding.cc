#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/json.h"
#include "recstore_kv_bindings.h"
#include "storage/embedding_table/indexed_embedding_table.h"
#include "storage/kv_engine/engine_builder.h"

namespace recstore::python {
namespace {

using embedding::IndexedEmbeddingTable;
using embedding::IndexedTableConfig;
using embedding::KeySpan;
using embedding::Profile;

double Ns(std::chrono::steady_clock::duration duration) {
  return static_cast<double>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
}

py::dict ToDict(const Profile& profile) {
  static const std::set<std::string> kBoolKeys = {
      "missing_allocate_fast_path",
      "adam_vectorized",
      "direct_row_update",
      "direct_row_fallback",
      "ordered_merge",
      "disjoint_batches",
      "fused_missing",
      "adam_slots_eager",
      "vectorized_requested",
      "avx2_available",
      "vectorized_active",
  };
  py::dict out;
  for (const auto& [key, value] : profile) {
    if (kBoolKeys.count(key) != 0) {
      out[py::str(key)] = py::bool_(value != 0.0);
    } else {
      out[py::str(key)] = value;
    }
  }
  auto proof = profile.find("missing_allocate_proof_code");
  if (proof != profile.end()) {
    const int code = static_cast<int>(proof->second);
    out["missing_allocate_proof"] =
        code == 1 ? "signed_int64"
                  : (code == 2 ? "quanta_partition_uint64" : "none");
  }
  return out;
}

void ValidateRowLayout(json& config, int64_t embedding_dim) {
  if (!config.is_object()) {
    throw std::invalid_argument("KV engine config must be a JSON object");
  }
  const std::string engine = config.value("engine_type", "KVEngineComposite");
  if (engine != "KVEngineComposite") {
    throw std::invalid_argument(
        "IndexedEmbeddingTable requires a KVEngineComposite-compatible "
        "engine that supports direct fixed rows");
  }
  const int64_t row_bytes = IndexedEmbeddingTable::RowBytes(embedding_dim);
  auto value              = config.find("value");
  if (value == config.end() || !value->is_object()) {
    throw std::invalid_argument("KV engine config requires a value object with "
                                "default_value_size_hint");
  }
  auto hint = value->find("default_value_size_hint");
  if (hint == value->end()) {
    (*value)["default_value_size_hint"] = row_bytes;
    return;
  }
  if (!hint->is_number_integer() || hint->get<int64_t>() != row_bytes) {
    throw std::invalid_argument(
        "value.default_value_size_hint must equal the indexed row size " +
        std::to_string(row_bytes));
  }
}

BaseKVConfig MakeConfig(
    int64_t capacity,
    int64_t embedding_dim,
    const std::string& index_type,
    const std::string& value_path,
    const std::string& allocator,
    int64_t allocator_capacity,
    int num_threads,
    int index_prefetch) {
  if (capacity <= 0 || embedding_dim <= 0) {
    throw std::invalid_argument("capacity and embedding_dim must be positive");
  }
  if (num_threads <= 0) {
    num_threads = 1;
  }
  const int64_t row_bytes = IndexedEmbeddingTable::RowBytes(embedding_dim);
  const uint64_t alloc_bytes =
      allocator_capacity > 0
          ? static_cast<uint64_t>(allocator_capacity)
          : std::max<uint64_t>(64ULL << 20,
                               static_cast<uint64_t>(capacity) *
                                   static_cast<uint64_t>(row_bytes + 8) * 2);
  BaseKVConfig config;
  config.num_threads_ = static_cast<unsigned>(num_threads);
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", static_cast<uint64_t>(capacity)},
      {"index", {{"type", index_type}, {"prefetch_distance", index_prefetch}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", value_path},
        {"default_value_size_hint", row_bytes},
        {"dram_allocator",
         {{"type", allocator}, {"capacity_bytes", alloc_bytes}}}}}};
  return config;
}

BaseKVConfig MakeConfigFromJson(
    const std::string& config_json,
    int64_t capacity,
    int64_t embedding_dim,
    int num_threads) {
  if (capacity <= 0 || embedding_dim <= 0) {
    throw std::invalid_argument("capacity and embedding_dim must be positive");
  }
  if (num_threads <= 0) {
    num_threads = 1;
  }
  BaseKVConfig config;
  config.num_threads_ = static_cast<unsigned>(num_threads);
  config.json_config_ = json::parse(config_json);
  ValidateRowLayout(config.json_config_, embedding_dim);
  auto& cfg = config.json_config_;
  if (cfg.contains("capacity")) {
    if (!cfg["capacity"].is_number_integer() ||
        cfg["capacity"].get<int64_t>() != capacity) {
      throw std::invalid_argument(
          "config capacity must match the explicit capacity argument");
    }
  } else {
    cfg["capacity"] = static_cast<uint64_t>(capacity);
  }
  return config;
}

class PyIndexedEmbeddingTable {
public:
  PyIndexedEmbeddingTable(
      int64_t capacity,
      int64_t embedding_dim,
      const std::string& index_type,
      const std::string& value_path,
      const std::string& allocator,
      int64_t allocator_capacity,
      int num_threads,
      int index_prefetch) {
    auto config = MakeConfig(
        capacity,
        embedding_dim,
        index_type,
        value_path,
        allocator,
        allocator_capacity,
        num_threads,
        index_prefetch);
    Initialize(capacity,
               embedding_dim,
               num_threads,
               index_prefetch,
               std::move(config));
  }

  PyIndexedEmbeddingTable(const std::string& config_json,
                          int64_t capacity,
                          int64_t embedding_dim,
                          int num_threads) {
    auto config =
        MakeConfigFromJson(config_json, capacity, embedding_dim, num_threads);
    const int index_prefetch =
        config.json_config_.contains("index") &&
                config.json_config_["index"].contains("prefetch_distance")
            ? config.json_config_["index"]["prefetch_distance"].get<int>()
            : 16;
    Initialize(capacity,
               embedding_dim,
               num_threads,
               index_prefetch,
               std::move(config));
  }

  py::tuple LookupIndexed(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      bool allocate_missing) {
    return LookupIndexedImpl(ids, allocate_missing, false);
  }

  py::tuple LookupIndexedProfiled(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      bool allocate_missing) {
    return LookupIndexedImpl(ids, allocate_missing, true);
  }

  py::dict LookupIndexedIntoRaw(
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
        collect_profile);
  }

  py::dict LookupIndexedLegacyIntoRaw(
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
        collect_profile);
  }

  py::dict LookupIndexedFusedIntoRaw(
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
        collect_profile);
  }

  uint64_t LookupValuesIntoRaw(uintptr_t ids_address,
                               int64_t num_rows,
                               uintptr_t values_address,
                               bool release_gil) {
    return LookupValuesIntoRawImpl(
        ids_address, num_rows, values_address, release_gil, nullptr, 0, 0);
  }

  py::dict LookupValuesIntoRawProfiled(
      uintptr_t ids_address,
      int64_t num_rows,
      uintptr_t values_address,
      bool release_gil) {
    return LookupValuesIntoRawProfiledImpl(
        ids_address, num_rows, values_address, release_gil, 0, 0);
  }

  uint64_t LookupValuesWithMissesIntoRaw(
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
        missing_positions_address,
        0);
  }

  py::dict LookupValuesWithMissesIntoRawProfiled(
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
    return LookupValuesIntoRawProfiledImpl(
        ids_address,
        num_rows,
        values_address,
        release_gil,
        missing_positions_address,
        0);
  }

  uint64_t LookupValuesRowsWithMissesIntoRaw(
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

  py::dict LookupValuesRowsWithMissesIntoRawProfiled(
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
    return LookupValuesIntoRawProfiledImpl(
        ids_address,
        num_rows,
        values_address,
        release_gil,
        missing_positions_address,
        row_indices_address);
  }

  py::dict LookupValuesRowsInitMissingIntoRaw(
      uintptr_t ids_address,
      int64_t num_rows,
      uintptr_t row_indices_address,
      uintptr_t values_address,
      uintptr_t missing_positions_address,
      py::function initializer,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    if (!initializer) {
      throw std::invalid_argument(
          "lookup_values_rows_init_missing_into_raw: initializer is required");
    }
    const auto keys = MakeKeys(ids_address, num_rows);
    auto* rows      = reinterpret_cast<int64_t*>(row_indices_address);
    auto* values    = reinterpret_cast<float*>(values_address);
    auto* missing   = reinterpret_cast<int64_t*>(missing_positions_address);
    auto init       = [&](const int64_t* ids, float* out, size_t count) {
      py::gil_scoped_acquire gil;
      (void)ids;
      py::array_t<float, py::array::c_style | py::array::forcecast> result =
          initializer(static_cast<py::ssize_t>(count));
      if (result.ndim() != 2 ||
          result.shape(0) != static_cast<py::ssize_t>(count) ||
          result.shape(1) !=
              static_cast<py::ssize_t>(table_->embedding_dim())) {
        throw std::invalid_argument(
            "lookup_values_rows_init_missing_into_raw: initializer must "
                  "return [missing_rows, embedding_dim]");
      }
      std::memcpy(
          out,
          result.data(),
          static_cast<size_t>(count) *
              static_cast<size_t>(table_->embedding_dim()) * sizeof(float));
    };
    auto execute = [&] {
      return table_->LookupValuesInitMissing(keys, values, rows, missing, init);
    };
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = execute();
    } else {
      profile = execute();
    }
    profile["total_ns"] = Ns(clock::now() - total_start);
    return ToDict(profile);
  }

  int64_t Size() { return table_->Size(); }

  int64_t RowBytes() const {
    return IndexedEmbeddingTable::RowBytes(table_->embedding_dim());
  }

  py::tuple SnapshotIndexed() {
    std::vector<int64_t> ids;
    std::vector<int64_t> indices;
    std::vector<float> values;
    table_->Snapshot(&ids, &indices, &values);
    const auto rows = static_cast<py::ssize_t>(ids.size());
    py::array_t<int64_t> id_array(OneDimShape(rows));
    py::array_t<int64_t> index_array(OneDimShape(rows));
    py::array_t<float> value_array(
        {rows, static_cast<py::ssize_t>(table_->embedding_dim())});
    if (rows != 0) {
      std::memcpy(
          id_array.mutable_data(), ids.data(), ids.size() * sizeof(int64_t));
      std::memcpy(index_array.mutable_data(),
                  indices.data(),
                  indices.size() * sizeof(int64_t));
      std::memcpy(value_array.mutable_data(),
                  values.data(),
                  values.size() * sizeof(float));
    }
    return py::make_tuple(
        std::move(id_array), std::move(index_array), std::move(value_array));
  }

  int64_t DeleteIndexed(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids) {
    const auto keys = CheckIds(ids);
    return table_->DeleteKeys(keys, false);
  }

  int64_t ClearIndexed() { return table_->Clear(); }

  void PutIndexed(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          indices,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          values) {
    const auto keys = CheckIdsView(ids);
    auto index_view = indices.unchecked<1>();
    auto value_view = values.unchecked<2>();
    if (index_view.shape(0) != static_cast<py::ssize_t>(keys.size()) ||
        value_view.shape(0) != static_cast<py::ssize_t>(keys.size()) ||
        value_view.shape(1) != table_->embedding_dim()) {
      throw std::invalid_argument(
          "put_indexed: ids, indices, and [num_ids, dim] values must align");
    }
    table_->Put(keys.AsConstArray(), index_view.data(0), value_view.data(0, 0));
  }

  py::dict BulkInsertIndexed(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          indices,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          values,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto keys        = CheckIdsView(ids);
    auto index_view        = indices.unchecked<1>();
    auto value_view        = values.unchecked<2>();
    if (index_view.shape(0) != static_cast<py::ssize_t>(keys.size()) ||
        value_view.shape(0) != static_cast<py::ssize_t>(keys.size()) ||
        value_view.shape(1) != table_->embedding_dim()) {
      throw std::invalid_argument(
          "bulk_insert_indexed: ids, indices, and [num_ids, dim] values "
          "must align");
    }
    const auto convert_end = clock::now();
    IndexedEmbeddingTable::BulkInsertStats stats;
    if (release_gil) {
      py::gil_scoped_release nogil;
      stats = table_->BulkInsert(
          keys.AsConstArray(), index_view.data(0), value_view.data(0, 0));
    } else {
      stats = table_->BulkInsert(
          keys.AsConstArray(), index_view.data(0), value_view.data(0, 0));
    }
    const auto total_end = clock::now();
    Profile profile;
    profile["arg_convert_ns"]   = Ns(convert_end - total_start);
    profile["pack_ns"]          = static_cast<double>(stats.pack_ns);
    profile["engine_insert_ns"] = static_cast<double>(stats.engine_insert_ns);
    profile["slot_prepare_ns"]  = static_cast<double>(stats.slot_prepare_ns);
    static constexpr const char* kBulkFields[] = {
        "prepare",
        "value_alloc",
        "handle_validate",
        "index_put",
        "key_track",
        "worker_total",
    };
    for (size_t i = 0; i < 6; ++i) {
      profile[std::string("bulk_") + kBulkFields[i] + "_cpu_ns"] =
          static_cast<double>(stats.bulk_cpu_ns[i]);
      profile[std::string("bulk_") + kBulkFields[i] + "_max_ns"] =
          static_cast<double>(stats.bulk_max_ns[i]);
    }
    profile["total_ns"] = Ns(total_end - total_start);
    return ToDict(profile);
  }

  py::dict SgdUpdateIndexed(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads,
      double lr,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto keys        = CheckIdsView(ids);
    auto g                 = grads.unchecked<2>();
    ValidateGrads(g.shape(0), g.shape(1), keys.size(), "sgd_update_indexed");
    const auto convert_end = clock::now();
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = table_->SgdUpdate(keys.AsConstArray(), g.data(0, 0), lr, true);
    } else {
      profile = table_->SgdUpdate(keys.AsConstArray(), g.data(0, 0), lr, true);
    }
    const auto total_end      = clock::now();
    profile["arg_convert_ns"] = Ns(convert_end - total_start);
    profile["total_ns"]       = Ns(total_end - total_start);
    return ToDict(profile);
  }

  py::dict AdamWTFUpdateIndexed(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto keys        = CheckIdsView(ids);
    auto g                 = grads.unchecked<2>();
    ValidateGrads(
        g.shape(0), g.shape(1), keys.size(), "adamw_tf_update_indexed");
    const auto convert_end = clock::now();
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = table_->AdamWUpdate(
          keys.AsConstArray(),
          g.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    } else {
      profile = table_->AdamWUpdate(
          keys.AsConstArray(),
          g.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    }
    const auto total_end      = clock::now();
    profile["arg_convert_ns"] = Ns(convert_end - total_start);
    profile["total_ns"]       = Ns(total_end - total_start);
    return ToDict(profile);
  }

  py::dict AdamWTFUpdateIndexedTwoBatches(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids_a,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads_a,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids_b,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads_b,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto keys_a      = CheckIdsView(ids_a);
    const auto keys_b      = CheckIdsView(ids_b);
    auto g_a               = grads_a.unchecked<2>();
    auto g_b               = grads_b.unchecked<2>();
    ValidateGrads(g_a.shape(0),
                  g_a.shape(1),
                  keys_a.size(),
                  "adamw_tf_update_indexed_two_batches");
    ValidateGrads(g_b.shape(0),
                  g_b.shape(1),
                  keys_b.size(),
                  "adamw_tf_update_indexed_two_batches");
    const auto convert_end = clock::now();
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = table_->AdamWUpdateTwoBatches(
          keys_a.AsConstArray(),
          g_a.data(0, 0),
          keys_b.AsConstArray(),
          g_b.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    } else {
      profile = table_->AdamWUpdateTwoBatches(
          keys_a.AsConstArray(),
          g_a.data(0, 0),
          keys_b.AsConstArray(),
          g_b.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    }
    const auto total_end      = clock::now();
    profile["arg_convert_ns"] = Ns(convert_end - total_start);
    profile["total_ns"]       = Ns(total_end - total_start);
    return ToDict(profile);
  }

  py::dict AdamWTFUpdateRows(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          row_indices,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto keys        = CheckIdsView(ids);
    auto rows              = row_indices.unchecked<1>();
    auto g                 = grads.unchecked<2>();
    if (rows.shape(0) != static_cast<py::ssize_t>(keys.size())) {
      throw std::invalid_argument(
          "adamw_tf_update_rows: ids and rows must align");
    }
    ValidateGrads(g.shape(0), g.shape(1), keys.size(), "adamw_tf_update_rows");
    const auto convert_end = clock::now();
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = table_->AdamWUpdateRows(
          keys.AsConstArray(),
          rows.data(0),
          g.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    } else {
      profile = table_->AdamWUpdateRows(
          keys.AsConstArray(),
          rows.data(0),
          g.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    }
    const auto total_end      = clock::now();
    profile["arg_convert_ns"] = Ns(convert_end - total_start);
    profile["total_ns"]       = Ns(total_end - total_start);
    return ToDict(profile);
  }

  py::dict AdamWTFUpdateRowsTwoBatches(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids_a,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          row_indices_a,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads_a,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids_b,
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          row_indices_b,
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          grads_b,
      double lr,
      double beta1,
      double beta2,
      double eps,
      double weight_decay,
      bool release_gil) {
    using clock            = std::chrono::steady_clock;
    const auto total_start = clock::now();
    const auto keys_a      = CheckIdsView(ids_a);
    const auto keys_b      = CheckIdsView(ids_b);
    auto rows_a            = row_indices_a.unchecked<1>();
    auto rows_b            = row_indices_b.unchecked<1>();
    auto g_a               = grads_a.unchecked<2>();
    auto g_b               = grads_b.unchecked<2>();
    if (rows_a.shape(0) != static_cast<py::ssize_t>(keys_a.size()) ||
        rows_b.shape(0) != static_cast<py::ssize_t>(keys_b.size())) {
      throw std::invalid_argument(
          "adamw_tf_update_rows_two_batches: ids and rows must align");
    }
    ValidateGrads(g_a.shape(0),
                  g_a.shape(1),
                  keys_a.size(),
                  "adamw_tf_update_rows_two_batches");
    ValidateGrads(g_b.shape(0),
                  g_b.shape(1),
                  keys_b.size(),
                  "adamw_tf_update_rows_two_batches");
    const auto convert_end = clock::now();
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = table_->AdamWUpdateRowsTwoBatches(
          keys_a.AsConstArray(),
          rows_a.data(0),
          g_a.data(0, 0),
          keys_b.AsConstArray(),
          rows_b.data(0),
          g_b.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    } else {
      profile = table_->AdamWUpdateRowsTwoBatches(
          keys_a.AsConstArray(),
          rows_a.data(0),
          g_a.data(0, 0),
          keys_b.AsConstArray(),
          rows_b.data(0),
          g_b.data(0, 0),
          lr,
          beta1,
          beta2,
          eps,
          weight_decay,
          true);
    }
    const auto total_end      = clock::now();
    profile["arg_convert_ns"] = Ns(convert_end - total_start);
    profile["total_ns"]       = Ns(total_end - total_start);
    return ToDict(profile);
  }

  void EnableAdamSlots() { table_->EnableAdamSlots(); }

  py::dict OptimizerStateStats() {
    auto profile            = table_->OptimizerStateStats();
    py::dict out            = ToDict(profile);
    out["adam_slot_layout"] = "row_interleaved";
    return out;
  }

  py::dict SetAdamExecution(bool vectorized, int prefetch_distance) {
    return ToDict(table_->SetAdamExecution(vectorized, prefetch_distance));
  }

  py::dict SetMinRowsPerWorker(int rows) {
    py::dict out          = ToDict(table_->SetMinRowsPerWorker(rows));
    out["worker_scaling"] = "ceil(rows / min_rows_per_worker)";
    return out;
  }

  py::dict WorkerPolicy() {
    py::dict out          = ToDict(table_->WorkerPolicy());
    out["worker_scaling"] = "ceil(rows / min_rows_per_worker)";
    return out;
  }

  py::dict StorageStats() { return ToDict(table_->StorageStats()); }

  bool SaveCheckpoint(const std::string& path, const std::string& metadata) {
    return table_->SaveCheckpoint(path, metadata);
  }

  bool LoadCheckpoint(const std::string& path,
                      const std::string& expected_metadata) {
    return table_->LoadCheckpoint(path, expected_metadata);
  }

private:
  void Initialize(int64_t capacity,
                  int64_t embedding_dim,
                  int num_threads,
                  int index_prefetch,
                  BaseKVConfig config) {
    IndexedTableConfig table_config;
    table_config.capacity       = capacity;
    table_config.embedding_dim  = embedding_dim;
    table_config.num_threads    = num_threads;
    table_config.index_prefetch = index_prefetch;
    table_                      = std::make_unique<IndexedEmbeddingTable>(
        base::BuildKVEngine(std::move(config)), table_config);
  }

  static base::ConstArray<uint64_t>
  MakeKeys(uintptr_t ids_address, int64_t num_rows) {
    if (num_rows < 0 ||
        static_cast<uint64_t>(num_rows) >
            static_cast<uint64_t>((std::numeric_limits<int>::max)())) {
      throw std::invalid_argument("invalid row count");
    }
    if (num_rows > 0 && ids_address == 0) {
      throw std::invalid_argument("non-empty tensors require valid pointers");
    }
    return base::ConstArray<uint64_t>(
        reinterpret_cast<const uint64_t*>(ids_address),
        static_cast<int>(num_rows));
  }

  void ValidateGrads(
      py::ssize_t rows, py::ssize_t dim, size_t keys, const char* name) const {
    if (rows != static_cast<py::ssize_t>(keys) ||
        dim != static_cast<py::ssize_t>(table_->embedding_dim())) {
      throw std::invalid_argument(
          std::string(name) + ": grads must be [num_ids, dim] float");
    }
  }

  py::tuple LookupIndexedImpl(
      const py::array_t<int64_t, py::array::c_style | py::array::forcecast>&
          ids,
      bool allocate_missing,
      bool collect_profile) {
    const auto keys = CheckIdsView(ids);
    const auto rows = static_cast<py::ssize_t>(keys.size());
    py::array_t<int64_t> indices(OneDimShape(rows));
    py::array_t<float> values(
        {rows, static_cast<py::ssize_t>(table_->embedding_dim())});
    py::array_t<bool> found(OneDimShape(rows));
    auto profile = table_->LookupIndexed(
        keys.AsConstArray(),
        indices.mutable_data(),
        values.mutable_data(),
        found.mutable_data(),
        allocate_missing,
        collect_profile);
    if (collect_profile) {
      return py::make_tuple(
          std::move(indices),
          std::move(values),
          std::move(found),
          ToDict(profile));
    }
    return py::make_tuple(
        std::move(indices), std::move(values), std::move(found));
  }

  py::dict LookupIndexedIntoRawImpl(
      uintptr_t ids_address,
      int64_t num_rows,
      uintptr_t indices_address,
      uintptr_t values_address,
      uintptr_t found_address,
      bool allocate_missing,
      bool release_gil,
      bool collect_profile) {
    if (num_rows > 0 &&
        (indices_address == 0 || values_address == 0 || found_address == 0)) {
      throw std::invalid_argument(
          "lookup_indexed_into_raw: non-empty tensors require valid "
          "pointers");
    }
    const auto keys = MakeKeys(ids_address, num_rows);
    auto* indices   = reinterpret_cast<int64_t*>(indices_address);
    auto* values    = reinterpret_cast<float*>(values_address);
    auto* found     = reinterpret_cast<bool*>(found_address);
    Profile profile;
    if (release_gil) {
      py::gil_scoped_release nogil;
      profile = table_->LookupIndexed(
          keys, indices, values, found, allocate_missing, collect_profile);
    } else {
      profile = table_->LookupIndexed(
          keys, indices, values, found, allocate_missing, collect_profile);
    }
    return ToDict(profile);
  }

  uint64_t LookupValuesIntoRawImpl(
      uintptr_t ids_address,
      int64_t num_rows,
      uintptr_t values_address,
      bool release_gil,
      py::dict* profile,
      uintptr_t missing_positions_address,
      uintptr_t row_indices_address) {
    const auto keys = MakeKeys(ids_address, num_rows);
    auto* values    = reinterpret_cast<float*>(values_address);
    auto* missing   = reinterpret_cast<int64_t*>(missing_positions_address);
    auto* rows      = reinterpret_cast<int64_t*>(row_indices_address);
    uint64_t missing_count = 0;
    Profile result;
    const bool collect_profile = profile != nullptr;
    if (release_gil) {
      py::gil_scoped_release nogil;
      result = table_->LookupValues(
          keys, values, missing, rows, collect_profile, &missing_count);
    } else {
      result = table_->LookupValues(
          keys, values, missing, rows, collect_profile, &missing_count);
    }
    if (profile != nullptr) {
      *profile = ToDict(result);
    }
    return missing_count;
  }

  py::dict LookupValuesIntoRawProfiledImpl(
      uintptr_t ids_address,
      int64_t num_rows,
      uintptr_t values_address,
      bool release_gil,
      uintptr_t missing_positions_address,
      uintptr_t row_indices_address) {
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

  std::unique_ptr<IndexedEmbeddingTable> table_;
};

} // namespace

void BindLocalIndexedKV(py::module_& m) {
  m.def(
      "indexed_row_bytes",
      [](int64_t embedding_dim) {
        return IndexedEmbeddingTable::RowBytes(embedding_dim);
      },
      py::arg("embedding_dim"));
  py::class_<PyIndexedEmbeddingTable>(m, "LocalIndexedKV")
      .def(py::init<int64_t,
                    int64_t,
                    const std::string&,
                    const std::string&,
                    const std::string&,
                    int64_t,
                    int,
                    int>(),
           py::arg("capacity"),
           py::arg("embedding_dim"),
           py::arg("index_type"),
           py::arg("value_path"),
           py::arg("allocator")          = "CONCURRENT_SLAB_MEMORY_POOL",
           py::arg("allocator_capacity") = 0,
           py::arg("num_threads")        = 1,
           py::arg("index_prefetch")     = 16)
      .def(py::init<const std::string&, int64_t, int64_t, int>(),
           py::arg("config_json"),
           py::arg("capacity"),
           py::arg("embedding_dim"),
           py::arg("num_threads") = 1)
      .def("lookup_indexed",
           &PyIndexedEmbeddingTable::LookupIndexed,
           py::arg("ids"),
           py::arg("allocate_missing") = true)
      .def("lookup_indexed_profiled",
           &PyIndexedEmbeddingTable::LookupIndexedProfiled,
           py::arg("ids"),
           py::arg("allocate_missing") = true)
      .def("lookup_indexed_into_raw",
           &PyIndexedEmbeddingTable::LookupIndexedIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("indices_address"),
           py::arg("values_address"),
           py::arg("found_address"),
           py::arg("allocate_missing") = true,
           py::arg("release_gil")      = true,
           py::arg("collect_profile")  = false)
      .def("lookup_indexed_fused_into_raw",
           &PyIndexedEmbeddingTable::LookupIndexedFusedIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("indices_address"),
           py::arg("values_address"),
           py::arg("found_address"),
           py::arg("allocate_missing") = true,
           py::arg("release_gil")      = true,
           py::arg("collect_profile")  = false)
      .def("lookup_indexed_legacy_into_raw",
           &PyIndexedEmbeddingTable::LookupIndexedLegacyIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("indices_address"),
           py::arg("values_address"),
           py::arg("found_address"),
           py::arg("allocate_missing") = true,
           py::arg("release_gil")      = true,
           py::arg("collect_profile")  = false)
      .def("lookup_values_into_raw",
           &PyIndexedEmbeddingTable::LookupValuesIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("values_address"),
           py::arg("release_gil") = true)
      .def("lookup_values_into_raw_profiled",
           &PyIndexedEmbeddingTable::LookupValuesIntoRawProfiled,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("values_address"),
           py::arg("release_gil") = true)
      .def("lookup_values_with_misses_into_raw",
           &PyIndexedEmbeddingTable::LookupValuesWithMissesIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("values_address"),
           py::arg("missing_positions_address"),
           py::arg("release_gil") = true)
      .def("lookup_values_with_misses_into_raw_profiled",
           &PyIndexedEmbeddingTable::LookupValuesWithMissesIntoRawProfiled,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("values_address"),
           py::arg("missing_positions_address"),
           py::arg("release_gil") = true)
      .def("lookup_values_rows_with_misses_into_raw",
           &PyIndexedEmbeddingTable::LookupValuesRowsWithMissesIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("row_indices_address"),
           py::arg("values_address"),
           py::arg("missing_positions_address"),
           py::arg("release_gil") = true)
      .def("lookup_values_rows_with_misses_into_raw_profiled",
           &PyIndexedEmbeddingTable::LookupValuesRowsWithMissesIntoRawProfiled,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("row_indices_address"),
           py::arg("values_address"),
           py::arg("missing_positions_address"),
           py::arg("release_gil") = true)
      .def("lookup_values_rows_init_missing_into_raw",
           &PyIndexedEmbeddingTable::LookupValuesRowsInitMissingIntoRaw,
           py::arg("ids_address"),
           py::arg("num_rows"),
           py::arg("row_indices_address"),
           py::arg("values_address"),
           py::arg("missing_positions_address"),
           py::arg("initializer"),
           py::arg("release_gil") = true)
      .def("size", &PyIndexedEmbeddingTable::Size)
      .def("row_bytes", &PyIndexedEmbeddingTable::RowBytes)
      .def("snapshot_indexed", &PyIndexedEmbeddingTable::SnapshotIndexed)
      .def("delete_indexed", &PyIndexedEmbeddingTable::DeleteIndexed)
      .def("clear_indexed", &PyIndexedEmbeddingTable::ClearIndexed)
      .def(
          "save_checkpoint",
          [](PyIndexedEmbeddingTable& self,
             const std::string& path,
             const std::string& metadata) {
            return self.SaveCheckpoint(path, metadata);
          },
          py::arg("path"),
          py::arg("metadata"))
      .def(
          "load_checkpoint",
          [](PyIndexedEmbeddingTable& self,
             const std::string& path,
             const std::string& expected_metadata) {
            return self.LoadCheckpoint(path, expected_metadata);
          },
          py::arg("path"),
          py::arg("expected_metadata"))
      .def("put_indexed", &PyIndexedEmbeddingTable::PutIndexed)
      .def("enable_adam_slots", &PyIndexedEmbeddingTable::EnableAdamSlots)
      .def("bulk_insert_indexed",
           &PyIndexedEmbeddingTable::BulkInsertIndexed,
           py::arg("ids"),
           py::arg("indices"),
           py::arg("values"),
           py::arg("release_gil") = true)
      .def("sgd_update_indexed",
           &PyIndexedEmbeddingTable::SgdUpdateIndexed,
           py::arg("ids"),
           py::arg("grads"),
           py::arg("lr"),
           py::arg("release_gil") = true)
      .def("adamw_tf_update_indexed",
           &PyIndexedEmbeddingTable::AdamWTFUpdateIndexed,
           py::arg("ids"),
           py::arg("grads"),
           py::arg("lr"),
           py::arg("beta1"),
           py::arg("beta2"),
           py::arg("eps"),
           py::arg("weight_decay"),
           py::arg("release_gil") = true)
      .def("adamw_tf_update_indexed_two_batches",
           &PyIndexedEmbeddingTable::AdamWTFUpdateIndexedTwoBatches,
           py::arg("ids_a"),
           py::arg("grads_a"),
           py::arg("ids_b"),
           py::arg("grads_b"),
           py::arg("lr"),
           py::arg("beta1"),
           py::arg("beta2"),
           py::arg("eps"),
           py::arg("weight_decay"),
           py::arg("release_gil") = true)
      .def("adamw_tf_update_rows",
           &PyIndexedEmbeddingTable::AdamWTFUpdateRows,
           py::arg("ids"),
           py::arg("row_indices"),
           py::arg("grads"),
           py::arg("lr"),
           py::arg("beta1"),
           py::arg("beta2"),
           py::arg("eps"),
           py::arg("weight_decay"),
           py::arg("release_gil") = true)
      .def("adamw_tf_update_rows_two_batches",
           &PyIndexedEmbeddingTable::AdamWTFUpdateRowsTwoBatches,
           py::arg("ids_a"),
           py::arg("row_indices_a"),
           py::arg("grads_a"),
           py::arg("ids_b"),
           py::arg("row_indices_b"),
           py::arg("grads_b"),
           py::arg("lr"),
           py::arg("beta1"),
           py::arg("beta2"),
           py::arg("eps"),
           py::arg("weight_decay"),
           py::arg("release_gil") = true)
      .def("optimizer_state_stats",
           &PyIndexedEmbeddingTable::OptimizerStateStats)
      .def("set_adam_execution",
           &PyIndexedEmbeddingTable::SetAdamExecution,
           py::arg("vectorized")        = false,
           py::arg("prefetch_distance") = 0)
      .def("set_min_rows_per_worker",
           &PyIndexedEmbeddingTable::SetMinRowsPerWorker,
           py::arg("rows"))
      .def("worker_policy", &PyIndexedEmbeddingTable::WorkerPolicy)
      .def("storage_stats", &PyIndexedEmbeddingTable::StorageStats);
}

} // namespace recstore::python
