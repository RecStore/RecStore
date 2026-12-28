// Standalone contract checks for fused indexed reads and allocator isolation.
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "storage/kv_engine/engine_composite.h"

static void Check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

static BaseKVConfig Config(const std::string& name) {
  BaseKVConfig c;
  c.num_threads_ = 1;
  c.json_config_ = {
      {"capacity", 1024},
      {"index", {{"type", "DRAM_PET_HASH"}}},
      {"value",
       {{"type", "DRAM_VALUE_STORE"},
        {"path", name},
        {"default_value_size_hint", 72},
        {"dram_allocator",
         {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
          {"capacity_bytes", 64ULL << 20}}}}}};
  return c;
}

int main(int argc, char** argv) {
  Check(argc == 2, "pass a unique output path prefix");
  const std::string root = argv[1];
  KVEngineComposite engine(Config(root + "_engine"));
  std::vector<uint64_t> keys{17, 91, 17};
  std::array<int64_t, 3> indices{};
  std::array<float, 48> values{};
  std::array<bool, 3> found{};
  BaseKV::BatchGetFlatStats stats;
  std::vector<BaseKV::DirectFixedRow> direct_rows;
  auto get = [&] {
    if (!engine.BatchGetDirectFixedRows(
            base::ConstArray<uint64_t>(keys), 3, 18, 0, &direct_rows, &stats)) {
      return false;
    }
    for (size_t row = 0; row < direct_rows.size(); ++row) {
      const auto& source = direct_rows[row];
      if (source.missing) {
        found[row]   = false;
        indices[row] = -1;
        std::memset(values.data() + row * 16, 0, 16 * sizeof(float));
        continue;
      }
      if (source.data == nullptr || source.size != 18 * sizeof(float)) {
        return false;
      }
      found[row] = true;
      std::memcpy(&indices[row], source.data, sizeof(int64_t));
      std::memcpy(values.data() + row * 16,
                  source.data + sizeof(int64_t),
                  16 * sizeof(float));
    }
    return true;
  };
  Check(get(), "all-miss read failed");
  Check(stats.missing_rows == 3 && indices[0] == -1 && !found[0],
        "miss semantics");
  std::array<float, 18> row{};
  const int64_t stable = 1234567890123LL;
  std::memcpy(row.data(), &stable, sizeof(stable));
  for (int i = 0; i < 16; ++i)
    row[i + 2] = static_cast<float>(i + 9);
  engine.Put(
      17,
      std::string(reinterpret_cast<const char*>(row.data()), sizeof(row)),
      0);
  Check(get(), "mixed read failed");
  Check(stats.missing_rows == 1 && indices[0] == stable && indices[2] == stable,
        "stable index or duplicate key changed");
  Check(found[0] && !found[1] && found[2], "found mask changed");
  for (int i = 0; i < 16; ++i) {
    Check(values[i] == i + 9 && values[16 + i] == 0 && values[32 + i] == i + 9,
          "value or missing zero fill changed");
  }
  std::array<uint64_t, 3> missing_positions{99, 99, 99};
  BaseKV::MissingPositionsOutput output{
      missing_positions.data(), missing_positions.size()};
  Check(engine.BatchGetFlatRangeWithMissing(
            base::ConstArray<uint64_t>(keys),
            values.data(),
            3,
            18,
            2,
            16,
            0,
            &output,
            &stats,
            false),
        "value-only read with missing positions failed");
  Check(stats.missing_rows == 1 && missing_positions[0] == 1 &&
            missing_positions[1] == 99 && output.count == 1,
        "missing positions were not compact and ordered");
  const base::ConstArray<uint64_t> empty(nullptr, 0);
  direct_rows.clear();
  Check(engine.BatchGetDirectFixedRows(empty, 0, 18, 0, &direct_rows, &stats),
        "empty batch rejected");
  Check(stats.missing_rows == 0 && direct_rows.empty(),
        "stale statistics after empty batch");
  Check(!engine.BatchGetDirectFixedRows(
            base::ConstArray<uint64_t>(keys),
            3,
            15 * sizeof(float),
            0,
            &direct_rows),
        "wrong row width accepted");
  Check(!engine.BatchGetDirectFixedRows(
            base::ConstArray<uint64_t>(keys), 3, 18, 0, nullptr),
        "null row output accepted");
  Check(!engine.BatchGetDirectFixedRows(
            empty, (std::numeric_limits<int64_t>::max)(), 18, 0, &direct_rows),
        "overflow dimension accepted");

  // A size hint is not a proof that every stored row has that size. The fused
  // reader must reject a short allocation, just like the descriptor path.
  engine.Put(91, std::string(4, 'x'), 0);
  Check(!get(), "undersized row was read out of bounds");

  // Simultaneous pools of the same class must never share their TLS hot chunk.
  DramValueStore first(Config(root + "_first"));
  DramValueStore second(Config(root + "_second"));
  const auto h1 = first.AllocAndWrite(row.data(), sizeof(row));
  row[2]        = -99;
  const auto h2 = second.AllocAndWrite(row.data(), sizeof(row));
  ValueStore::DirectFixedRow one_row{};
  uint64_t misses;
  Check(first.GetDirectFixedRows(&h1, 1, sizeof(row), &one_row, &misses) &&
            one_row.size == sizeof(row) &&
            reinterpret_cast<const float*>(one_row.data + sizeof(int64_t))[0] ==
                9,
        "first allocator corrupted");
  Check(second.GetDirectFixedRows(&h2, 1, sizeof(row), &one_row, &misses) &&
            one_row.size == sizeof(row) &&
            reinterpret_cast<const float*>(one_row.data + sizeof(int64_t))[0] ==
                -99,
        "second allocator corrupted");
  first.Retire(h1);
  second.Retire(h2);
  std::cout
      << "indexed flat contracts and independent allocator ownership: PASS\n";
}
