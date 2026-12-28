#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "framework/common/ps_client_config_adapter.h"
#include "ps/client_factory.h"
#include "ps/base/dist_sharded_client.h"
#include "ps/base/sparse_gradient_commit.h"
#include "ps/brpc/dist_brpc_ps_client.h"
#include "ps/grpc/dist_grpc_ps_client.h"
#include "ps/local_shm/local_shm_client.h"

namespace recstore {

// Records the payload size of every exchange so tests can observe chunking
// without a live transport.
class RecordingSparseCommitClient : public SparseGradientCommitClient {
public:
  explicit RecordingSparseCommitClient(size_t payload_limit)
      : payload_limit_(payload_limit) {}

  size_t SparseGradientCommitPayloadLimit() const override {
    return payload_limit_;
  }

  size_t SparseGradientCommitChunkBytes() const override {
    return chunk_bytes_ > 0 ? chunk_bytes_ : payload_limit_;
  }

  void SetChunkBytes(size_t chunk_bytes) { chunk_bytes_ = chunk_bytes; }

  int64_t ExchangeSparseGradientCommit(const std::string&,
                                       const std::string& payload) override {
    payload_sizes.push_back(payload.size());
    return ++exchanges_;
  }

  std::vector<size_t> payload_sizes;
  int64_t exchanges_ = 0;

private:
  size_t payload_limit_ = 0;
  size_t chunk_bytes_   = 0;
};

// Minimal shard client: records prefetch chunk sizes and never touches a
// network transport.
class RecordingShardClient : public ShardClient {
public:
  explicit RecordingShardClient(const json& config) { (void)config; }

  int GetParameter(const base::ConstArray<uint64_t>&,
                   base::RecTensor&) override {
    return 0;
  }
  int PutParameter(const base::ConstArray<uint64_t>&,
                   const base::RecTensor&) override {
    return 0;
  }
  int UpdateParameter(const std::string&,
                      const base::ConstArray<uint64_t>&,
                      const base::RecTensor&,
                      float) override {
    return 0;
  }
  int InitEmbeddingTable(const std::string&,
                         const EmbeddingTableConfig&) override {
    return 0;
  }
  void Command(PSCommand) override {}
  uint64_t PrefetchParameter(const base::ConstArray<uint64_t>& keys) override {
    RecordedChunks().push_back(static_cast<int>(keys.Size()));
    return ++next_prefetch_id_;
  }
  bool IsPrefetchDone(uint64_t) override { return true; }
  void WaitForPrefetch(uint64_t) override {}
  bool GetPrefetchResult(uint64_t, base::RecTensor&) override { return false; }

  static std::vector<int>& RecordedChunks() {
    static std::vector<int> chunks;
    return chunks;
  }

private:
  uint64_t next_prefetch_id_ = 0;
};

TEST(PSClientFactoryTest, RpcClientsCapSparseCommitChunksToOneMiB) {
  const json config = {{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}};

  BRPCParameterClient brpc(config);
  EXPECT_EQ(brpc.SparseGradientCommitPayloadLimit(),
            kSparseGradientCommitPayloadLimit);
  EXPECT_EQ(brpc.SparseGradientCommitChunkBytes(),
            kSparseGradientCommitChunkBytes);

  GRPCParameterClient grpc(config);
  EXPECT_EQ(grpc.SparseGradientCommitPayloadLimit(),
            kSparseGradientCommitPayloadLimit);
  EXPECT_EQ(grpc.SparseGradientCommitChunkBytes(),
            kSparseGradientCommitChunkBytes);
}

TEST(PSClientFactoryTest, SparseCommitChunkerHonorsClientChunkCap) {
  constexpr int64_t kDim  = 128;
  constexpr size_t kRows  = 4096;
  constexpr size_t kLimit = 8 * 1024 * 1024;

  std::vector<uint64_t> keys(kRows);
  for (size_t i = 0; i < kRows; ++i) {
    keys[i] = i + 1;
  }
  std::vector<float> grads(kRows * kDim, 0.5f);
  base::ConstArray<uint64_t> key_array(keys);
  base::RecTensor grad_tensor(grads.data(), {kRows, kDim});

  SparseGradientCommitHeader header;
  header.session       = 7;
  header.step          = 0;
  header.dim           = static_cast<uint32_t>(kDim);
  header.kind          = 0;
  header.learning_rate = 0.01f;
  header.divisor       = 1;
  header.version       = 1;

  // A client whose chunk target matches its slot budget (local-SHM) sends the
  // whole >1 MiB batch in one exchange.
  RecordingSparseCommitClient wide(kLimit);
  wide.SparseGradientCommit("table", header, key_array, grad_tensor);
  ASSERT_EQ(wide.payload_sizes.size(), 1u);
  EXPECT_GT(wide.payload_sizes[0], kSparseGradientCommitChunkBytes);

  // An RPC-style 1 MiB chunk cap splits the same batch.
  RecordingSparseCommitClient rpc(kLimit);
  rpc.SetChunkBytes(kSparseGradientCommitChunkBytes);
  rpc.SparseGradientCommit("table", header, key_array, grad_tensor);
  ASSERT_GT(rpc.payload_sizes.size(), 1u);
  for (const size_t bytes : rpc.payload_sizes) {
    EXPECT_LE(bytes, kSparseGradientCommitChunkBytes);
  }
}

TEST(PSClientFactoryTest, PrefetchChunksWithConservativeUnknownDim) {
  json config = {
      {"distributed_client",
       {{"num_shards", 1},
        {"hash_method", "city_hash"},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}}})}}},
  };

  DistributedShardedClient<RecordingShardClient> client(config, "Fake");
  auto& chunks = RecordingShardClient::RecordedChunks();
  chunks.clear();

  constexpr size_t kKeys = 5000;
  std::vector<uint64_t> keys(kKeys);
  for (size_t i = 0; i < kKeys; ++i) {
    keys[i] = i + 1;
  }
  base::ConstArray<uint64_t> key_array(keys);

  const uint64_t prefetch_id = client.PrefetchParameter(key_array);
  EXPECT_NE(prefetch_id, 0u);

  // PrefetchParameter does not know the row width, so the 1 MiB budget uses the
  // conservative 128-dim row estimate: 1985 keys per chunk, below the 16384
  // hard cap.
  ASSERT_EQ(chunks.size(), 3u);
  EXPECT_EQ(chunks[0], 1985);
  EXPECT_EQ(chunks[1], 1985);
  EXPECT_EQ(chunks[2], 1030);
}

TEST(PSClientFactoryTest, AllowsRdmaForFrameworkUsage) {
  json config = {
      {"cache_ps", {{"ps_type", "RDMA"}}},
      {"client", {{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}}},
      {"distributed_client",
       {{"num_shards", 1},
        {"hash_method", "city_hash"},
        {"max_keys_per_request", 1},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}}})}}},
      {"rdma_deployment",
       {{"num_clients", 1},
        {"nodes",
         json::array({json{{"node_id", 0},
                           {"role", "server"},
                           {"device", "mlx5_0"},
                           {"port", 1},
                           {"gid_index", 0},
                           {"mode", "ib"}},
                      json{{"node_id", 1},
                           {"role", "client"},
                           {"device", "mlx5_0"},
                           {"port", 1},
                           {"gid_index", 0},
                           {"mode", "ib"}}})}}},
  };

  EXPECT_EQ(ResolveFrameworkPSClientType(config), PSClientType::kRdma);

  std::unique_ptr<BasePSClient> client =
      CreatePSClient(ResolvePSClientOptionsFromFrameworkConfig(config));
  ASSERT_NE(client, nullptr);
}

TEST(PSClientFactoryTest, RejectsUnknownType) {
  json config = {{"cache_ps", {{"ps_type", "banana"}}}};

  EXPECT_THROW(
      {
        const auto type = ResolveFrameworkPSClientType(config);
        (void)type;
      },
      std::invalid_argument);
}

TEST(PSClientFactoryTest, UsesDefaultGrpcClientConfig) {
  json config = {{"cache_ps", {{"ps_type", "grpc"}}}};

  EXPECT_EQ(ResolveFrameworkPSClientType(config), PSClientType::kGrpc);

  json client_config = ResolveFrameworkPSClientTransportConfig(config);
  EXPECT_EQ(client_config["host"], "127.0.0.1");
  EXPECT_EQ(client_config["port"], 15000);
  EXPECT_EQ(client_config["shard"], 0);
}

TEST(PSClientFactoryTest, PreservesExplicitBrpcClientConfig) {
  json config = {
      {"cache_ps", {{"ps_type", "BRPC"}}},
      {"client", {{"host", "10.0.0.5"}, {"port", 25123}, {"shard", 1}}},
  };

  EXPECT_EQ(ResolveFrameworkPSClientType(config), PSClientType::kBrpc);

  json client_config = ResolveFrameworkPSClientTransportConfig(config);
  EXPECT_EQ(client_config["host"], "10.0.0.5");
  EXPECT_EQ(client_config["port"], 25123);
  EXPECT_EQ(client_config["shard"], 1);
}

TEST(PSClientFactoryTest, ResolvesDistributedClientConfigWithFieldFallback) {
  json config = {
      {"cache_ps",
       {{"ps_type", "BRPC"}, {"num_shards", 2}, {"hash_method", "city_hash"}}},
      {"distributed_client",
       {{"servers",
         json::array(
             {{{"host", "10.0.0.1"}, {"port", 25123}, {"shard", 1}},
              {{"host", "10.0.0.2"}, {"port", 25124}, {"shard", 0}}})}}},
  };

  json client_config = ResolveFrameworkDistributedClientConfig(config);
  EXPECT_EQ(client_config["num_shards"], 2);
  EXPECT_EQ(client_config["hash_method"], "city_hash");
  ASSERT_TRUE(client_config["servers"].is_array());
  ASSERT_EQ(client_config["servers"].size(), 2);
  EXPECT_EQ(client_config["servers"][0]["shard"], 1);

  PSClientCreateOptions options =
      ResolvePSClientOptionsFromFrameworkConfig(config);
  EXPECT_EQ(options.raw_config["distributed_client"]["num_shards"], 2);
  EXPECT_EQ(options.raw_config["distributed_client"]["hash_method"],
            "city_hash");
}

TEST(PSClientFactoryTest, DefaultsDistributedNumShardsToServerCount) {
  json config = {
      {"cache_ps", {{"ps_type", "GRPC"}}},
      {"distributed_client",
       {{"hash_method", "simple_mod"},
        {"servers",
         json::array(
             {{{"host", "10.0.0.1"}, {"port", 25123}, {"shard", 0}},
              {{"host", "10.0.0.2"}, {"port", 25124}, {"shard", 1}}})}}},
  };

  json client_config = ResolveFrameworkDistributedClientConfig(config);
  EXPECT_EQ(client_config["num_shards"], 2);
  EXPECT_TRUE(HasFrameworkDistributedClientConfig(config));
}

TEST(PSClientFactoryTest, CreatesDistributedGrpcClientWhenConfigured) {
  json config = {
      {"cache_ps", {{"ps_type", "GRPC"}}},
      {"distributed_client",
       {{"num_shards", 2},
        {"hash_method", "simple_mod"},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}},
              {{"host", "127.0.0.1"}, {"port", 25001}, {"shard", 1}}})}}},
  };

  std::unique_ptr<BasePSClient> client =
      CreatePSClient(ResolvePSClientOptionsFromFrameworkConfig(config));
  ASSERT_NE(client, nullptr);
  EXPECT_NE(dynamic_cast<DistributedGRPCParameterClient*>(client.get()),
            nullptr);
}

TEST(PSClientFactoryTest, CreatesDistributedBrpcClientWhenConfigured) {
  json config = {
      {"cache_ps", {{"ps_type", "BRPC"}}},
      {"distributed_client",
       {{"num_shards", 2},
        {"hash_method", "simple_mod"},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}},
              {{"host", "127.0.0.1"}, {"port", 25001}, {"shard", 1}}})}}},
  };

  std::unique_ptr<BasePSClient> client =
      CreatePSClient(ResolvePSClientOptionsFromFrameworkConfig(config));
  ASSERT_NE(client, nullptr);
  EXPECT_NE(dynamic_cast<DistributedBRPCParameterClient*>(client.get()),
            nullptr);
}

TEST(PSClientFactoryTest, RejectsDistributedShardMapWithMissingShard) {
  json config = {
      {"distributed_client",
       {{"num_shards", 2},
        {"hash_method", "city_hash"},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 1}}})}}}};

  EXPECT_THROW(DistributedBRPCParameterClient client(config),
               std::invalid_argument);
  EXPECT_THROW(DistributedGRPCParameterClient client(config),
               std::invalid_argument);
}

TEST(PSClientFactoryTest, RejectsDistributedShardMapWithDuplicateShard) {
  json config = {
      {"distributed_client",
       {{"num_shards", 2},
        {"hash_method", "city_hash"},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}},
              {{"host", "127.0.0.1"}, {"port", 25001}, {"shard", 0}}})}}}};

  EXPECT_THROW(DistributedBRPCParameterClient client(config),
               std::invalid_argument);
}

TEST(PSClientFactoryTest, RejectsDistributedShardOutsideShardRange) {
  json config = {
      {"distributed_client",
       {{"num_shards", 2},
        {"hash_method", "city_hash"},
        {"servers",
         json::array(
             {{{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}},
              {{"host", "127.0.0.1"}, {"port", 25001}, {"shard", 2}}})}}}};

  EXPECT_THROW(DistributedBRPCParameterClient client(config),
               std::invalid_argument);
}

TEST(PSClientFactoryTest, CreatesDistributedBrpcClientForSingleServer) {
  json config = {
      {"cache_ps", {{"ps_type", "BRPC"}}},
      {"client", {{"host", "127.0.0.1"}, {"port", 25000}, {"shard", 0}}},
  };

  std::unique_ptr<BasePSClient> client =
      CreatePSClient(ResolvePSClientOptionsFromFrameworkConfig(config));
  ASSERT_NE(client, nullptr);
  EXPECT_NE(dynamic_cast<DistributedBRPCParameterClient*>(client.get()),
            nullptr);
}

TEST(PSClientFactoryTest, CreatesLocalShmClientFromConfig) {
  json config = {
      {"cache_ps", {{"ps_type", "LOCAL_SHM"}}},
      {"local_shm",
       {{"region_name", "recstore_local_ps_factory_test"},
        {"slot_count", 4},
        {"slot_buffer_bytes", 4096},
        {"client_timeout_ms", 1000}}},
  };

  EXPECT_EQ(ResolveFrameworkPSClientType(config), PSClientType::kLocalShm);

  json client_config = ResolveFrameworkPSClientTransportConfig(config);
  EXPECT_EQ(client_config["region_name"], "recstore_local_ps_factory_test");
  EXPECT_EQ(client_config["slot_count"], 4);
  EXPECT_EQ(client_config["slot_buffer_bytes"], 4096);

  std::unique_ptr<BasePSClient> client =
      CreatePSClient(ResolvePSClientOptionsFromFrameworkConfig(config));
  ASSERT_NE(client, nullptr);
  EXPECT_NE(dynamic_cast<LocalShmPSClient*>(client.get()), nullptr);
}

} // namespace recstore
