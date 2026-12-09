#include "ps/brpc/dist_brpc_ps_client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/init/Init.h>
#include <future>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "base/array.h"
#include "base/factory.h"
#include "base/hash.h"
#include "base/init.h"
#include "base/tensor.h"
#include "base/thread.h"
#include "base/timer.h"
#include "ps/base/base_client.h"
#include "test/server_mgr/ps_server_launcher.h"

using namespace xmh;
using namespace recstore;

namespace {
constexpr int kDistBrpcPort0 = 16133;
constexpr int kDistBrpcPort1 = 16134;

base::RecTensor
OwnedEmbedding(int64_t n, int64_t d, const std::vector<float>& flat) {
  base::RecTensor t({n, d}, base::DataType::FLOAT32);
  if (t.data() != nullptr && !flat.empty()) {
    std::memcpy(
        t.data(),
        flat.data(),
        sizeof(float) *
            std::min(flat.size(), static_cast<size_t>(t.num_elements())));
  }
  return t;
}

bool TensorEq(const base::RecTensor& a, const std::vector<float>& b) {
  if (static_cast<size_t>(a.num_elements()) != b.size()) {
    return false;
  }
  if (b.empty()) {
    return true;
  }
  const float* p = a.data_as<float>();
  for (size_t i = 0; i < b.size(); ++i) {
    if (std::abs(p[i] - b[i]) > 1e-6f) {
      return false;
    }
  }
  return true;
}
} // namespace

void TestBasicConfig() {
  std::cout << "=== Testing Basic Configuration (bRPC) ===" << std::endl;

  json recstore_config = {
      {"distributed_client",
       {{"servers",
         {{{"host", "127.0.0.1"}, {"port", kDistBrpcPort0}, {"shard", 0}},
          {{"host", "127.0.0.1"}, {"port", kDistBrpcPort1}, {"shard", 1}}}},
        {"num_shards", 2},
        {"hash_method", "city_hash"}}}};

  try {
    DistributedBRPCParameterClient client(recstore_config);
    std::cout << "Recstore bRPC config parsed successfully, shard count: "
              << client.shard_count() << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "Recstore bRPC config test failed: " << e.what() << std::endl;
  }
}

void TestFactoryClient() {
  std::cout << "=== Testing Factory Pattern (bRPC) ===" << std::endl;

  json config = {
      {"distributed_client",
       {{"servers",
         {{{"host", "127.0.0.1"}, {"port", kDistBrpcPort0}, {"shard", 0}},
          {{"host", "127.0.0.1"}, {"port", kDistBrpcPort1}, {"shard", 1}}}},
        {"num_shards", 2},
        {"hash_method", "city_hash"}}}};

  std::unique_ptr<BasePSClient> base_client(
      base::Factory<BasePSClient, json>::NewInstance(
          "distributed_brpc", config));

  if (!base_client) {
    std::cerr << "Failed to create distributed bRPC PS client via factory!"
              << std::endl;
    return;
  }

  std::cout << "Successfully created distributed bRPC PS client via factory"
            << std::endl;

  auto* client =
      dynamic_cast<DistributedBRPCParameterClient*>(base_client.get());
  if (!client) {
    std::cerr << "Failed to cast to DistributedBRPCParameterClient!"
              << std::endl;
    return;
  }

  try {
    client->ClearPS();
    std::vector<uint64_t> keys_vec = {1, 2, 3};
    base::ConstArray<uint64_t> keys(keys_vec);
    auto rightvalues = OwnedEmbedding(3, 3, {1, 0, 0, 2, 2, 0, 3, 3, 3});
    auto values      = OwnedEmbedding(3, 3, std::vector<float>(9, -1.0f));

    CHECK(client->GetParameter(keys, values) == 0);

    CHECK(client->PutParameter(keys, rightvalues) == 0);
    CHECK(client->GetParameter(keys, values) == 0);
    CHECK(TensorEq(values, {1, 0, 0, 2, 2, 0, 3, 3, 3}));

    client->ClearPS();
    CHECK(client->GetParameter(keys, values) == 0);

    std::cout << "load fake data" << std::endl;
    CHECK(client->LoadFakeData(100));
    std::cout << "load fake data done" << std::endl;
    std::cout << "dump fake data" << std::endl;
    CHECK(client->DumpFakeData(100));
    std::cout << "dump fake data done" << std::endl;

    std::cout << "All distributed bRPC PS operations passed!" << std::endl;
  } catch (const std::exception& e) {
    std::cout << "Test skipped (servers not available): " << e.what()
              << std::endl;
  }
}

void TestDirectClient() {
  std::cout << "=== Testing Direct bRPC Client Creation ===" << std::endl;

  json config = {
      {"distributed_client",
       {{"servers",
         {{{"host", "127.0.0.1"}, {"port", kDistBrpcPort0}, {"shard", 0}},
          {{"host", "127.0.0.1"}, {"port", kDistBrpcPort1}, {"shard", 1}}}},
        {"num_shards", 2},
        {"hash_method", "city_hash"}}}};

  try {
    DistributedBRPCParameterClient client(config);
    std::cout << "Direct bRPC client created successfully, shard count: "
              << client.shard_count() << std::endl;

    client.ClearPS();
    std::vector<uint64_t> keys = {1001, 1002, 1003};
    auto rightvalues = OwnedEmbedding(3, 3, {1, 0, 1, 2, 2, 0, 3, 3, 3});
    auto values      = OwnedEmbedding(3, 3, std::vector<float>(9, -1.0f));
    base::ConstArray<uint64_t> keys_array(keys);

    CHECK(client.GetParameter(keys_array, values) == 0);

    CHECK(client.PutParameter(keys_array, rightvalues) == 0);
    CHECK(client.GetParameter(keys_array, values) == 0);
    CHECK(TensorEq(values, {1, 0, 1, 2, 2, 0, 3, 3, 3}));

    {
      std::vector<float> flat(9, 0.0f);
      std::vector<uint8_t> found(3, 0xff);
      CHECK(client.GetParameterFlatWithFound(
          keys_array, flat.data(), found.data(), 3, 3));
      CHECK(found == std::vector<uint8_t>({1, 1, 1}));
      CHECK(flat == std::vector<float>({1, 0, 1, 2, 2, 0, 3, 3, 3}));
    }

    client.ClearPS();
    CHECK(client.GetParameter(keys_array, values) == 0);

    {
      std::vector<float> flat(9, -1.0f);
      std::vector<uint8_t> found(3, 0xff);
      CHECK(client.GetParameterFlatWithFound(
          keys_array, flat.data(), found.data(), 3, 3));
      CHECK(found == std::vector<uint8_t>({0, 0, 0}));
      CHECK(flat == std::vector<float>(9, 0.0f));
    }

    std::cout << "All direct bRPC client operations passed!" << std::endl;
  } catch (const std::exception& e) {
    std::cout << "Test skipped (servers not available): " << e.what()
              << std::endl;
  }
}

void TestLargeBatch() {
  std::cout << "=== Testing Large Batch Operations (bRPC) ===" << std::endl;

  json config = {
      {"distributed_client",
       {{"servers",
         {{{"host", "127.0.0.1"}, {"port", kDistBrpcPort0}, {"shard", 0}},
          {{"host", "127.0.0.1"}, {"port", kDistBrpcPort1}, {"shard", 1}}}},
        {"num_shards", 2},
        {"hash_method", "city_hash"},
        {"max_keys_per_request", 50}}}};

  try {
    DistributedBRPCParameterClient client(config);

    std::vector<uint64_t> large_keys;
    std::vector<float> large_flat;
    large_keys.reserve(100);
    large_flat.reserve(200);
    for (int i = 0; i < 100; ++i) {
      large_keys.push_back(2000 + static_cast<uint64_t>(i) * 2);
      large_flat.push_back(float(i));
      large_flat.push_back(float(i * 2));
    }
    auto large_values = OwnedEmbedding(100, 2, large_flat);
    auto retrieved    = OwnedEmbedding(100, 2, std::vector<float>(200, -1.0f));
    base::ConstArray<uint64_t> keys_array(large_keys);

    client.ClearPS();
    CHECK(client.PutParameter(keys_array, large_values) == 0);
    CHECK(client.GetParameter(keys_array, retrieved) == 0);
    CHECK(TensorEq(retrieved, large_flat));

    std::cout << "Large batch test passed!" << std::endl;
  } catch (const std::exception& e) {
    std::cout << "Test skipped (servers not available): " << e.what()
              << std::endl;
  }
}

void TestCheckpointRoundTrip() {
  std::cout << "=== Testing bRPC Checkpoint Round Trip ===" << std::endl;

  json config = {
      {"distributed_client",
       {{"servers",
         {{{"host", "127.0.0.1"}, {"port", kDistBrpcPort0}, {"shard", 0}},
          {{"host", "127.0.0.1"}, {"port", kDistBrpcPort1}, {"shard", 1}}}},
        {"num_shards", 2},
        {"hash_method", "city_hash"}}}};

  DistributedBRPCParameterClient client(config);

  std::vector<uint64_t> keys = {41, 42, 43, 44, 45, 46};
  std::vector<float> flat;
  flat.reserve(keys.size() * 2);
  for (int i = 0; i < static_cast<int>(keys.size()); ++i) {
    flat.push_back(static_cast<float>(i) + 0.5f);
    flat.push_back(-static_cast<float>(i) - 0.25f);
  }
  auto values = OwnedEmbedding(keys.size(), 2, flat);
  auto retrieved =
      OwnedEmbedding(keys.size(), 2, std::vector<float>(12, -1.0f));
  base::ConstArray<uint64_t> keys_array(keys);

  client.ClearPS();
  CHECK(client.PutParameter(keys_array, values) == 0);

  // FanOutCheckpoint treats the path as a directory and derives one file per
  // shard, so the directory has to exist before the first save.
  const std::string path = "/tmp/recstore-brpc-dist-checkpoint";
  std::filesystem::create_directories(path);
  const std::string metadata =
      R"({"checkpoint_id":"brpc-dist-roundtrip-v1",)"
      R"("identity":{"test":"brpc-dist-checkpoint"}})";
  CHECK(client.SaveCheckpoint(path, metadata));

  client.ClearPS();
  CHECK(client.LoadCheckpoint(path, metadata));
  CHECK(client.GetParameter(keys_array, retrieved) == 0);
  CHECK(TensorEq(retrieved, flat));

  std::cout << "Checkpoint round trip passed." << std::endl;
}

namespace {

constexpr int64_t kLargeDim      = 128;
constexpr size_t kLargeBatchKeys = 20000;

std::vector<uint64_t> SequentialKeys(size_t n, uint64_t base) {
  std::vector<uint64_t> keys(n);
  for (size_t i = 0; i < n; ++i) {
    keys[i] = base + static_cast<uint64_t>(i);
  }
  return keys;
}

// UpdateParameter rejects keys whose top 8 bits do not match the table tag.
void TagKeys(std::vector<uint64_t>* keys, uint64_t table_id) {
  const uint64_t tag = table_id << 56;
  for (auto& key : *keys) {
    key |= tag;
  }
}

std::vector<float> DeterministicRows(size_t rows, int64_t dim, float scale) {
  std::vector<float> values(rows * static_cast<size_t>(dim));
  for (size_t row = 0; row < rows; ++row) {
    for (int64_t col = 0; col < dim; ++col) {
      values[row * static_cast<size_t>(dim) + static_cast<size_t>(col)] =
          scale *
          (static_cast<float>(row % 251) + 0.125f * static_cast<float>(col));
    }
  }
  return values;
}

SparseGradientCommitHeader
MakeCommitHeader(int64_t session, int64_t step, int64_t dim, int64_t kind = 0) {
  SparseGradientCommitHeader h;
  h.session       = static_cast<uint64_t>(session);
  h.step          = step;
  h.rank          = 0;
  h.world         = 1;
  h.dim           = static_cast<uint32_t>(dim);
  h.learning_rate = 0.01f;
  h.divisor       = 1;
  h.kind          = static_cast<uint32_t>(kind);
  return h;
}

json TwoShardConfig(int port0, int port1, int num_shards = 2) {
  json servers       = json::array();
  const int ports[2] = {port0, port1};
  for (int shard = 0; shard < num_shards; ++shard) {
    servers.push_back(
        {{"host", "127.0.0.1"}, {"port", ports[shard]}, {"shard", shard}});
  }
  return {{"distributed_client",
           {{"servers", servers},
            {"num_shards", num_shards},
            {"hash_method", "city_hash"}}}};
}

} // namespace

// Exercises Get / GetFlatWithFound / Put / Update with 20,000 keys x 128 dims.
// `small_chunks` forces the explicit max_keys_per_request path so the chunking
// loop is covered even though the default now sends one RPC per shard.
void TestLargeMultiShardBatch(bool small_chunks) {
  std::cout << "=== Testing 20K-key multi-shard batch ("
            << (small_chunks ? "max_keys_per_request=257" : "default chunking")
            << ") ===" << std::endl;

  json config = TwoShardConfig(kDistBrpcPort0, kDistBrpcPort1);
  if (small_chunks) {
    config["distributed_client"]["max_keys_per_request"] = 257;
  }
  DistributedBRPCParameterClient client(config);

  std::vector<uint64_t> keys =
      SequentialKeys(kLargeBatchKeys, small_chunks ? 8000000 : 7000000);
  const uint64_t table_id = small_chunks ? 3 : 2;
  TagKeys(&keys, table_id);
  base::ConstArray<uint64_t> keys_array(keys);
  const size_t rows = keys.size();
  const int64_t dim = kLargeDim;
  const auto values = DeterministicRows(rows, dim, 1.0f);
  const std::string table =
      small_chunks ? "dist_large_batch_small" : "dist_large_batch_default";

  EmbeddingTableConfig table_config;
  table_config.num_embeddings = 1ULL << 21;
  table_config.embedding_dim  = static_cast<uint64_t>(dim);
  table_config.table_id       = table_id;

  client.ClearPS();
  CHECK(client.InitEmbeddingTable(table, table_config) >= 0);

  auto full_values = OwnedEmbedding(rows, dim, values);
  CHECK(client.PutParameter(keys_array, full_values) == 0);

  auto got = OwnedEmbedding(rows, dim, std::vector<float>(rows * dim, -1.0f));
  CHECK(client.GetParameter(keys_array, got) == 0);
  CHECK(TensorEq(got, values));

  std::vector<float> flat(rows * static_cast<size_t>(dim), -1.0f);
  std::vector<uint8_t> found(rows, 0);
  CHECK(client.GetParameterFlatWithFound(
      keys_array, flat.data(), found.data(), rows, dim));
  CHECK(std::all_of(found.begin(), found.end(), [](uint8_t v) {
    return v == 1;
  }));
  CHECK(flat == values);

  const auto grads = DeterministicRows(rows, dim, 0.5f);
  auto grad_tensor = OwnedEmbedding(rows, dim, grads);
  CHECK(client.UpdateParameter(table, keys_array, grad_tensor, 0.01f) == 0);
  CHECK(client.GetParameter(keys_array, got) == 0);
  std::vector<float> expected(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    expected[i] = values[i] - 0.01f * grads[i];
  }
  CHECK(TensorEq(got, expected));

  client.ClearPS();
  CHECK(client.GetParameter(keys_array, got) == 0);
  CHECK(TensorEq(got, std::vector<float>(rows * dim, 0.0f)));
  std::cout << "Large multi-shard batch passed." << std::endl;
}

// num_shards == 1 takes the fast path: no partitioning, no scatter and no
// worker threads, so it must still match the sharded result exactly.
void TestSingleShardFastPath() {
  std::cout << "=== Testing single-shard fast path ===" << std::endl;

  json config = TwoShardConfig(kDistBrpcPort0, kDistBrpcPort1, 1);
  DistributedBRPCParameterClient client(config);
  CHECK(client.shard_count() == 1);

  std::vector<uint64_t> keys = SequentialKeys(kLargeBatchKeys, 9000000);
  const uint64_t table_id    = 4;
  TagKeys(&keys, table_id);
  base::ConstArray<uint64_t> keys_array(keys);
  const size_t rows = keys.size();
  const int64_t dim = 64;
  const auto values = DeterministicRows(rows, dim, 2.0f);

  EmbeddingTableConfig table_config;
  table_config.num_embeddings = 1ULL << 21;
  table_config.embedding_dim  = static_cast<uint64_t>(dim);
  table_config.table_id       = table_id;

  client.ClearPS();
  CHECK(client.InitEmbeddingTable("dist_single", table_config) >= 0);

  auto full_values = OwnedEmbedding(rows, dim, values);
  CHECK(client.PutParameter(keys_array, full_values) == 0);

  auto got = OwnedEmbedding(rows, dim, std::vector<float>(rows * dim, -1.0f));
  CHECK(client.GetParameter(keys_array, got) == 0);
  CHECK(TensorEq(got, values));

  std::vector<float> flat(rows * static_cast<size_t>(dim), -1.0f);
  std::vector<uint8_t> found(rows, 0);
  CHECK(client.GetParameterFlatWithFound(
      keys_array, flat.data(), found.data(), rows, dim));
  CHECK(flat == values);

  const auto grads = DeterministicRows(rows, dim, 0.25f);
  auto grad_tensor = OwnedEmbedding(rows, dim, grads);
  CHECK(client.UpdateParameter("dist_single", keys_array, grad_tensor, 0.01f) ==
        0);
  CHECK(client.GetParameter(keys_array, got) == 0);
  std::vector<float> expected(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    expected[i] = values[i] - 0.01f * grads[i];
  }
  CHECK(TensorEq(got, expected));
  client.ClearPS();
  std::cout << "Single-shard fast path passed." << std::endl;
}

// Concurrent callers share one DistributedShardedClient instance. The client
// used to keep partition buffers as members, so this raced and corrupted keys.
void TestConcurrentGetParameter() {
  std::cout << "=== Testing concurrent GetParameter on one client ==="
            << std::endl;

  json config = TwoShardConfig(kDistBrpcPort0, kDistBrpcPort1);
  DistributedBRPCParameterClient client(config);

  const std::vector<uint64_t> keys = SequentialKeys(kLargeBatchKeys, 10000000);
  base::ConstArray<uint64_t> keys_array(keys);
  const size_t rows = keys.size();
  const int64_t dim = kLargeDim;
  const auto values = DeterministicRows(rows, dim, 0.75f);

  client.ClearPS();
  auto full_values = OwnedEmbedding(rows, dim, values);
  CHECK(client.PutParameter(keys_array, full_values) == 0);

  constexpr int kThreads = 6;
  std::vector<std::thread> threads;
  std::vector<char> ok(kThreads, 0);
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      auto got =
          OwnedEmbedding(rows, dim, std::vector<float>(rows * dim, -1.0f));
      if (client.GetParameter(keys_array, got) != 0 || !TensorEq(got, values)) {
        return;
      }
      std::vector<float> flat(rows * static_cast<size_t>(dim), -1.0f);
      std::vector<uint8_t> found(rows, 0);
      if (!client.GetParameterFlatWithFound(
              keys_array, flat.data(), found.data(), rows, dim) ||
          flat != values) {
        return;
      }
      ok[t] = 1;
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (int t = 0; t < kThreads; ++t) {
    CHECK(ok[t] == 1);
  }
  client.ClearPS();
  std::cout << "Concurrent GetParameter passed." << std::endl;
}

// Concurrent prefetch through one distributed client must not race on the
// per-shard prefetch registry. Without per-client serialization the bRPC map
// emplace corrupted the heap.
void TestPrefetchConcurrency() {
  std::cout << "=== Testing concurrent PrefetchParameter on one client ==="
            << std::endl;

  json config = TwoShardConfig(kDistBrpcPort0, kDistBrpcPort1);
  DistributedBRPCParameterClient client(config);
  client.ClearPS();

  struct CaseData {
    std::vector<uint64_t> keys;
    std::vector<float> flat;
  };

  std::vector<CaseData> cases(16);
  for (size_t c = 0; c < cases.size(); ++c) {
    auto& cs = cases[c];
    cs.flat.reserve(36);
    for (int i = 0; i < 12; ++i) {
      uint64_t k = 3000 + static_cast<uint64_t>(c) * 100 + i;
      cs.keys.push_back(k);
      cs.flat.push_back(static_cast<float>(k));
      cs.flat.push_back(static_cast<float>(k + 1));
      cs.flat.push_back(static_cast<float>(k + 2));
    }
    auto values = OwnedEmbedding(12, 3, cs.flat);
    base::ConstArray<uint64_t> keys_array(cs.keys);
    CHECK(client.PutParameter(keys_array, values) == 0);
  }

  std::vector<std::future<bool>> futures;
  futures.reserve(cases.size());
  for (const auto& cs : cases) {
    futures.emplace_back(std::async(std::launch::async, [&client, cs]() {
      base::ConstArray<uint64_t> keys_array(cs.keys);
      uint64_t prefetch_id = client.PrefetchParameter(keys_array);
      if (prefetch_id == 0) {
        return false;
      }
      client.WaitForPrefetch(prefetch_id);
      base::RecTensor fetched({0, 3}, base::DataType::FLOAT32);
      if (!client.GetPrefetchResult(prefetch_id, fetched)) {
        return false;
      }
      return TensorEq(fetched, cs.flat);
    }));
  }

  for (auto& future : futures) {
    CHECK(future.get());
  }
  client.ClearPS();
  std::cout << "Concurrent PrefetchParameter passed." << std::endl;
}

// A 20,000 x 128 step is ~10 MiB of gradients per side: far above the old
// 256 KiB payload slot, so it must complete without tripping the transport
// limit, keep per-shard chunks ordered, and still deliver an end marker to the
// shard that owns no rows in a step.
void TestMultiShardSparseGradientCommit() {
  std::cout << "=== Testing multi-shard SparseGradientCommit ===" << std::endl;

  json config = TwoShardConfig(kDistBrpcPort0, kDistBrpcPort1);
  DistributedBRPCParameterClient client(config);
  CHECK(client.SparseGradientCommitPayloadLimit() >= 16u * 1024u * 1024u);

  const int64_t dim       = kLargeDim;
  const std::string table = "dist_sparse_commit";
  EmbeddingTableConfig table_config;
  table_config.num_embeddings = 1ULL << 21;
  table_config.embedding_dim  = static_cast<uint64_t>(dim);
  table_config.table_id       = 5;

  std::vector<uint64_t> keys = SequentialKeys(kLargeBatchKeys, 11000000);
  TagKeys(&keys, table_config.table_id);
  base::ConstArray<uint64_t> keys_array(keys);
  const size_t rows     = keys.size();
  const auto grads      = DeterministicRows(rows, dim, 0.5f);
  const int64_t session = 42424242;

  client.ClearPS();
  CHECK(client.InitEmbeddingTable(table, table_config) >= 0);

  auto grad_tensor = OwnedEmbedding(rows, dim, grads);
  auto h           = MakeCommitHeader(session, 0, dim);
  CHECK(client.SparseGradientCommit(table, h, keys_array, grad_tensor) == 0);

  auto got = OwnedEmbedding(rows, dim, std::vector<float>(rows * dim, -1.0f));
  CHECK(client.GetParameter(keys_array, got) == 0);
  std::vector<float> expected(rows * static_cast<size_t>(dim));
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = -0.01f * grads[i];
  }
  CHECK(TensorEq(got, expected));

  // Steps that touch only shard 0 and only shard 1: the other shard receives
  // an empty packet and must still advance the committed step.
  for (int only_shard = 0; only_shard < 2; ++only_shard) {
    std::vector<uint64_t> subset_keys;
    std::vector<size_t> subset_rows;
    for (size_t i = 0; i < rows; ++i) {
      if (static_cast<int>(GetHash(keys[i]) % 2) == only_shard) {
        subset_keys.push_back(keys[i]);
        subset_rows.push_back(i);
      }
    }
    CHECK(!subset_keys.empty());

    std::vector<float> subset_grads(
        subset_rows.size() * static_cast<size_t>(dim));
    for (size_t i = 0; i < subset_rows.size(); ++i) {
      std::memcpy(subset_grads.data() + i * static_cast<size_t>(dim),
                  grads.data() + subset_rows[i] * static_cast<size_t>(dim),
                  static_cast<size_t>(dim) * sizeof(float));
    }
    base::ConstArray<uint64_t> subset_keys_array(subset_keys);
    auto subset_tensor = OwnedEmbedding(subset_rows.size(), dim, subset_grads);
    auto step_header   = MakeCommitHeader(session, only_shard + 1, dim);
    CHECK(client.SparseGradientCommit(
              table, step_header, subset_keys_array, subset_tensor) ==
          only_shard + 1);

    auto subset_got = OwnedEmbedding(
        subset_rows.size(),
        dim,
        std::vector<float>(subset_grads.size(), -1.0f));
    CHECK(client.GetParameter(subset_keys_array, subset_got) == 0);
    std::vector<float> subset_expected(subset_grads.size());
    for (size_t i = 0; i < subset_rows.size(); ++i) {
      for (int64_t col = 0; col < dim; ++col) {
        const size_t at =
            i * static_cast<size_t>(dim) + static_cast<size_t>(col);
        subset_expected[at] =
            expected[subset_rows[i] * static_cast<size_t>(dim) +
                     static_cast<size_t>(col)] -
            0.01f * subset_grads[at];
      }
    }
    CHECK(TensorEq(subset_got, subset_expected));
  }

  // Close the session so a later run against a reused server starts clean.
  base::ConstArray<uint64_t> empty_keys;
  base::RecTensor empty_grads({0, dim}, base::DataType::FLOAT32);
  auto close_header = MakeCommitHeader(session, 2, dim, 2);
  CHECK(client.SparseGradientCommit(
            table, close_header, empty_keys, empty_grads) == 2);

  client.ClearPS();
  std::cout << "Multi-shard SparseGradientCommit passed." << std::endl;
}

int main(int argc, char** argv) {
  folly::Init(&argc, &argv);
  xmh::Reporter::StartReportThread(2000);

  auto launch_options =
      recstore::test::PSServerLauncher::LoadOptionsFromEnvironment();
  launch_options.override_ps_type = "BRPC";
  launch_options.override_ports   = {kDistBrpcPort0, kDistBrpcPort1};
  recstore::test::ScopedPSServer server(launch_options, true);

  TestBasicConfig();
  TestFactoryClient();
  TestDirectClient();
  TestLargeBatch();
  TestCheckpointRoundTrip();
  TestLargeMultiShardBatch(false);
  TestLargeMultiShardBatch(true);
  TestSingleShardFastPath();
  TestConcurrentGetParameter();
  TestPrefetchConcurrency();
  TestMultiShardSparseGradientCommit();
  return 0;
}
