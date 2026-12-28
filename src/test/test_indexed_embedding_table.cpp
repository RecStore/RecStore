// Contract checks for the engine-independent indexed embedding table.
//
// The table is built with a BaseKVConfig, exactly like a production caller.
// Running the same semantics against two DRAM index implementations proves
// that a new engine/index/value-store combination does not require changes in
// the Python binding layer.
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "storage/embedding_table/indexed_embedding_table.h"
#include "storage/kv_engine/engine_builder.h"

namespace {

constexpr int64_t kDim = 8;
const int64_t kRowBytes =
    recstore::embedding::IndexedEmbeddingTable::RowBytes(kDim);

void Check(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

BaseKVConfig Config(const std::string& path,
                    const std::string& index_type,
                    int64_t row_bytes = kRowBytes) {
  BaseKVConfig config;
  config.num_threads_ = 2;
  config.json_config_ = {
      {"engine_type", "KVEngineComposite"},
      {"capacity", 1024},
      {"index", {{"type", index_type}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", path},
        {"default_value_size_hint", row_bytes},
        {"dram_allocator",
         {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
          {"capacity_bytes", 64ULL << 20}}}}}};
  return config;
}

std::unique_ptr<recstore::embedding::IndexedEmbeddingTable>
MakeTable(const std::string& path, const std::string& index_type) {
  recstore::embedding::IndexedTableConfig config;
  config.capacity       = 1024;
  config.embedding_dim  = kDim;
  config.num_threads    = 2;
  config.index_prefetch = 1;
  return std::make_unique<recstore::embedding::IndexedEmbeddingTable>(
      base::BuildKVEngine(Config(path, index_type)), config);
}

std::vector<float> Row(float base) {
  std::vector<float> row(static_cast<size_t>(kDim));
  for (int64_t i = 0; i < kDim; ++i)
    row[static_cast<size_t>(i)] = base + static_cast<float>(i);
  return row;
}

} // namespace

extern "C" void RecStoreForceLinkKVEngineRegistrations();

int main() {
  RecStoreForceLinkKVEngineRegistrations();
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("recstore_indexed_table_" + std::to_string(stamp));
  std::filesystem::create_directories(root);

  const std::string metadata =
      "{\"checkpoint_id\":\"contract\",\"identity\":{\"table\":\"t\"}}";
  for (const std::string index_type : {"DRAM_PET_HASH", "DRAM_UNORDERED_MAP"}) {
    const std::string name = index_type == "DRAM_PET_HASH" ? "pet" : "umap";
    auto table             = MakeTable((root / name).string(), index_type);
    const auto empty_stats = table->BulkInsert(
        base::ConstArray<uint64_t>(nullptr, 0), nullptr, nullptr);
    Check(empty_stats.total_ns == 0, index_type + ": empty bulk insert");

    const std::array<int64_t, 2> ids{17, 91};
    const std::array<int64_t, 2> rows{3, 7};
    std::vector<float> values       = Row(10.0f);
    const std::vector<float> second = Row(100.0f);
    values.insert(values.end(), second.begin(), second.end());
    table->BulkInsert(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(ids.data()), 2),
        rows.data(),
        values.data());
    Check(table->Size() == 2, index_type + ": bulk insert size");

    const std::array<int64_t, 4> query{17, 42, 91, 43};
    std::array<int64_t, 4> stable_rows{};
    std::array<float, 4 * kDim> read_values{};
    std::array<bool, 4> found{};
    auto profile = table->LookupIndexed(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(query.data()), 4),
        stable_rows.data(),
        read_values.data(),
        found.data(),
        true,
        true);
    Check(profile["missing_rows"] == 2, index_type + ": miss count");
    Check(stable_rows[0] == 3 && stable_rows[1] == 8 && stable_rows[2] == 7 &&
              stable_rows[3] == 9,
          index_type + ": stable rows");
    Check(found[0] && !found[1] && found[2] && !found[3],
          index_type + ": found mask");
    Check(read_values[0] == 10.0f && read_values[2 * kDim] == 100.0f,
          index_type + ": read values");
    Check(read_values[kDim] == 0.0f && read_values[3 * kDim] == 0.0f,
          index_type + ": miss zero fill");

    std::array<int64_t, 4> missing_positions{-9, -9, -9, -9};
    uint64_t missing_count = 0;
    table->LookupValues(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(query.data()), 4),
        read_values.data(),
        missing_positions.data(),
        nullptr,
        false,
        &missing_count);
    Check(missing_count == 2 && missing_positions[0] == 1 &&
              missing_positions[1] == 3,
          index_type + ": compact missing positions");

    std::array<float, kDim> grad{};
    grad.fill(1.0f);
    table->SgdUpdate(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(ids.data()), 1),
        grad.data(),
        0.5,
        false);
    std::array<float, kDim> updated{};
    table->LookupValues(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(ids.data()), 1),
        updated.data(),
        nullptr,
        nullptr,
        false,
        nullptr);
    Check(updated[0] == 9.5f, index_type + ": SGD update");

    table->AdamWUpdate(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(ids.data()), 1),
        grad.data(),
        0.1,
        0.9,
        0.98,
        1e-8,
        0.0,
        false);
    Check(table->OptimizerStateStats()["adam_step"] == 1,
          index_type + ": Adam step");
    std::array<float, kDim> final_row{};
    table->LookupValues(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(ids.data()), 1),
        final_row.data(),
        nullptr,
        nullptr,
        false,
        nullptr);

    std::vector<int64_t> snapshot_ids;
    std::vector<int64_t> snapshot_rows;
    std::vector<float> snapshot_values;
    table->Snapshot(&snapshot_ids, &snapshot_rows, &snapshot_values);
    Check(snapshot_ids.size() == 2 && snapshot_rows.size() == 2 &&
              snapshot_values.size() == 2 * kDim,
          index_type + ": snapshot shape");

    const auto checkpoint = root / (name + ".manifest");
    Check(table->SaveCheckpoint(checkpoint.string(), metadata),
          index_type + ": checkpoint save");

    // Restore into a table built with a different index implementation. The
    // table semantics and checkpoint format must not depend on the engine.
    auto restored = MakeTable(
        (root / (name + "_restore")).string(),
        index_type == "DRAM_PET_HASH" ? "DRAM_UNORDERED_MAP" : "DRAM_PET_HASH");
    Check(restored->LoadCheckpoint(checkpoint.string(), metadata),
          index_type + ": checkpoint load");
    std::array<float, kDim> restored_row{};
    restored->LookupValues(
        base::ConstArray<uint64_t>(
            reinterpret_cast<const uint64_t*>(ids.data()), 1),
        restored_row.data(),
        nullptr,
        nullptr,
        false,
        nullptr);
    Check(restored_row[0] == final_row[0], index_type + ": restore value");
  }

  // A mismatched row layout must fail loudly instead of silently reading or
  // writing a shorter allocation.
  try {
    recstore::embedding::IndexedTableConfig config;
    config.capacity       = 16;
    config.embedding_dim  = kDim;
    config.num_threads    = 1;
    config.index_prefetch = 1;
    recstore::embedding::IndexedEmbeddingTable table(
        base::BuildKVEngine(Config(
            (root / "bad_hint").string(), "DRAM_PET_HASH", kRowBytes - 4)),
        config);
    const int64_t id               = 1;
    const int64_t row              = 0;
    const std::vector<float> value = Row(0.0f);
    table.BulkInsert(
        base::ConstArray<uint64_t>(reinterpret_cast<const uint64_t*>(&id), 1),
        &row,
        value.data());
    throw std::runtime_error("mismatched row layout was accepted");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()) == "mismatched row layout was accepted")
      throw;
  }

  std::filesystem::remove_all(root);
  std::cout << "indexed embedding table contract passed\n";
  return 0;
}
