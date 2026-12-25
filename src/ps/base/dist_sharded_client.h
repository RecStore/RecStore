#pragma once

// Shared implementation for distributed, sharded parameter-server clients.
//
// DistributedGRPCParameterClient (grpc/dist_grpc_ps_client.*) and
// DistributedBRPCParameterClient (brpc/dist_brpc_ps_client.*) are identical
// apart from the underlying single-shard client type. The routing, chunking,
// async fan-out, result merging and prefetch bookkeeping all live here as a
// CRTP-free class template parameterised on that client type.

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "base/array.h"
#include "base/hash.h"
#include "base/json.h"
#include "base/log.h"
#include "base/timer.h"
#include "ps/base/base_client.h"
#include "ps/base/shard_client.h"

#ifdef ENABLE_PERF_REPORT
#  include <chrono>
#  include "base/report/report_client.h"
#endif

using json = nlohmann::json;

namespace recstore {

// Per-request byte budget for shard RPCs. The transports accept much more
// (bRPC's -max_body_size defaults to 64 MiB, the gRPC channel and server are
// unlimited), but bodies around 1 MiB measured at least as fast as the old
// 256 KiB slices while cutting round trips 4x; larger fresh allocations cost
// more in page faults and copies on a local network. The budget also keeps a
// single request far below both transports' limits for large embedding dims.
// Deployments can override it with
// distributed_client.max_payload_bytes_per_request.
inline constexpr int64_t kDefaultShardRpcPayloadBudgetBytes = 1 * 1024 * 1024;
inline constexpr int64_t kMinShardRpcPayloadBudgetBytes     = 64 * 1024;
// Conservative row width used when a caller cannot report the embedding dim
// (PrefetchParameter). 128 floats keeps the default 1 MiB budget near 1985
// keys per chunk, so even a 4096-dim response stays below bRPC's 64 MiB
// default -max_body_size.
inline constexpr int64_t kUnknownEmbeddingDimFallback = 128;

// ClientT is the single-shard client type (GRPCParameterClient /
// BRPCParameterClient). It must expose GetParameter/PutParameter/
// UpdateParameter/Command/ClearPS/LoadFakeData/DumpFakeData/LoadCkpt/
// InitEmbeddingTable and the Prefetch* family.
template <typename ClientT>
class DistributedShardedClient : public BasePSClient {
  static_assert(std::is_base_of<ShardClient, ClientT>::value,
                "ClientT must derive from ShardClient");

public:
  explicit DistributedShardedClient(json config, const char* transport_name)
      : BasePSClient(config), transport_name_(transport_name) {
    json client_config;

    if (config.contains("distributed_client")) {
      LOG(INFO) << "Detected recstore config format, extracting "
                   "distributed_client section";
      client_config = config["distributed_client"];
    } else {
      LOG(FATAL)
          << "Invalid config format. Expected either recstore config with "
             "'distributed_client' section "
          << "or direct client config with 'servers' and 'num_shards' fields";
    }

    if (!client_config.contains("servers") ||
        !client_config["servers"].is_array()) {
      LOG(FATAL)
          << "Missing or invalid 'servers' field in distributed client config";
    }

    if (!client_config.contains("num_shards") ||
        !client_config["num_shards"].is_number_integer()) {
      LOG(FATAL) << "Missing or invalid 'num_shards' field in distributed "
                    "client config";
    }

    num_shards_           = client_config["num_shards"].get<int>();
    max_keys_per_request_ = client_config.value("max_keys_per_request", 16384);
    hash_method_          = client_config.value("hash_method", "city_hash");
    if (num_shards_ <= 0) {
      throw std::invalid_argument("distributed_client.num_shards must be > 0");
    }
    if (max_keys_per_request_ <= 0) {
      LOG(FATAL) << "Invalid max_keys_per_request: " << max_keys_per_request_
                 << ", must be > 0";
    }

    shard_payload_budget_bytes_ = client_config.value(
        "max_payload_bytes_per_request", kDefaultShardRpcPayloadBudgetBytes);
    if (shard_payload_budget_bytes_ < kMinShardRpcPayloadBudgetBytes) {
      LOG(WARNING) << "max_payload_bytes_per_request ("
                   << shard_payload_budget_bytes_ << ") is below the minimum "
                   << kMinShardRpcPayloadBudgetBytes << "; clamping";
      shard_payload_budget_bytes_ = kMinShardRpcPayloadBudgetBytes;
    }

    auto servers = client_config["servers"];
    server_configs_.reserve(servers.size());

    for (size_t i = 0; i < servers.size(); ++i) {
      const auto& server = servers[i];
      if (!server.contains("host") || !server.contains("port") ||
          !server.contains("shard")) {
        LOG(FATAL) << "Server config " << i
                   << " missing required fields (host, port, shard)";
      }

      ServerConfig cfg;
      cfg.host  = server["host"].get<std::string>();
      cfg.port  = server["port"].get<int>();
      cfg.shard = server["shard"].get<int>();

      if (cfg.shard < 0 || cfg.shard >= num_shards_) {
        throw std::invalid_argument(
            "Server config " + std::to_string(i) + " has shard " +
            std::to_string(cfg.shard) +
            ", outside [0, num_shards=" + std::to_string(num_shards_) + ")");
      }
      if (shard_to_client_index_.count(cfg.shard) != 0) {
        throw std::invalid_argument(
            "Duplicate server entry for shard " + std::to_string(cfg.shard));
      }

      server_configs_.push_back(cfg);
      shard_to_client_index_[cfg.shard] = i;
    }

    if (server_configs_.size() != static_cast<size_t>(num_shards_)) {
      LOG(WARNING) << "Number of servers (" << server_configs_.size()
                   << ") doesn't match num_shards (" << num_shards_ << ")";
    }

    // Every logical shard must route to exactly one client. Without this
    // check a missing shard would only surface later as an exception from
    // shard_to_client_index_.at() in the middle of a training step.
    for (int shard_id = 0; shard_id < num_shards_; ++shard_id) {
      const auto it = shard_to_client_index_.find(shard_id);
      if (it == shard_to_client_index_.end() || it->second < 0 ||
          static_cast<size_t>(it->second) >= server_configs_.size()) {
        throw std::invalid_argument(
            "distributed_client servers do not cover shard " +
            std::to_string(shard_id) +
            " (num_shards=" + std::to_string(num_shards_) +
            ", servers=" + std::to_string(server_configs_.size()) + ")");
      }
    }

    InitializeClients();

    LOG(INFO) << "Initialized Distributed" << transport_name_
              << "ParameterClient with " << num_shards_
              << " shards, hash method: " << hash_method_;
  }

  ~DistributedShardedClient() override = default;

  int shard_count() const { return num_shards_; }

  // Smallest payload slot across the underlying shard clients; each shard
  // chunks its own commit, so the safest advertised value is the minimum.
  size_t SparseGradientCommitPayloadLimit() const override {
    size_t limit = std::numeric_limits<size_t>::max();
    for (const auto& client : clients_) {
      limit = std::min(limit, client->SparseGradientCommitPayloadLimit());
    }
    return limit == std::numeric_limits<size_t>::max() ? 0 : limit;
  }

  // ---- Extended (non-virtual) API ----------------------------------------

  bool ClearPS() {
    std::vector<std::future<bool>> futures;
    for (auto& client : clients_) {
      futures.push_back(std::async(std::launch::async, [&client]() {
        return client->ClearPS();
      }));
    }
    bool all_success = true;
    for (auto& future : futures) {
      if (!future.get()) {
        all_success = false;
      }
    }
    return all_success;
  }

  bool LoadFakeData(int64_t n) {
    std::vector<std::future<bool>> futures;
    for (auto& client : clients_) {
      ClientT* raw = client.get();
      futures.push_back(std::async(std::launch::async, [raw, n]() {
        return raw->LoadFakeData(n);
      }));
    }
    bool all_success = true;
    for (auto& future : futures) {
      if (!future.get()) {
        all_success = false;
      }
    }
    return all_success;
  }

  bool DumpFakeData(int64_t n) {
    std::vector<std::future<bool>> futures;
    for (auto& client : clients_) {
      ClientT* raw = client.get();
      futures.push_back(std::async(std::launch::async, [raw, n]() {
        return raw->DumpFakeData(n);
      }));
    }
    bool all_success = true;
    for (auto& future : futures) {
      if (!future.get()) {
        all_success = false;
      }
    }
    return all_success;
  }

  bool LoadCkpt(const std::vector<std::string>& model_config_path,
                const std::vector<std::string>& emb_file_path) {
    std::vector<std::future<bool>> futures;
    for (auto& client : clients_) {
      futures.push_back(std::async(
          std::launch::async, [&client, &model_config_path, &emb_file_path]() {
            return client->LoadCkpt(model_config_path, emb_file_path);
          }));
    }
    bool all_success = true;
    for (auto& future : futures) {
      if (!future.get()) {
        all_success = false;
      }
    }
    return all_success;
  }

  bool SaveCheckpoint(const std::string& path,
                      const std::string& metadata) override {
    return FanOutCheckpoint(path, metadata, true);
  }

  bool LoadCheckpoint(const std::string& path,
                      const std::string& metadata) override {
    return FanOutCheckpoint(path, metadata, false);
  }

  // ---- BasePSClient virtual overrides ------------------------------------

  int GetParameter(const base::ConstArray<uint64_t>& keys,
                   base::RecTensor& values) override {
#ifdef ENABLE_PERF_REPORT
    auto start_time = std::chrono::high_resolution_clock::now();
#endif
    if (!IsFloatEmbeddingValues(values, static_cast<int64_t>(keys.Size()))) {
      return -1;
    }
    if (keys.Size() == 0) {
      return 0;
    }

    xmh::Timer timer(std::string("Distributed") + transport_name_ +
                     "ParameterClient::GetParameter");

    const int64_t D         = values.shape(1);
    const size_t chunk_keys = EffectiveChunkKeys(D);

    // Single-shard fast path: every key is already in shard order, so skip
    // partitioning, per-shard staging buffers and thread creation entirely.
    if (num_shards_ == 1) {
      ClientT* client = FindShardClient(0);
      if (client == nullptr) {
        return -1;
      }
      float* dst              = values.data_as<float>();
      const size_t total_keys = static_cast<size_t>(keys.Size());
      for (size_t start = 0; start < total_keys; start += chunk_keys) {
        const size_t rows = std::min(chunk_keys, total_keys - start);
        base::ConstArray<uint64_t> key_chunk(keys.Data() + start, rows);
        base::RecTensor chunk(dst + start * static_cast<size_t>(D),
                              {static_cast<int64_t>(rows), D});
        if (client->GetParameter(key_chunk, chunk) != 0) {
          LOG(ERROR) << "Failed to get parameters from shard 0";
          return -1;
        }
      }
      return 0;
    }

    std::vector<std::vector<uint64_t>> partitioned_keys;
    std::vector<std::vector<size_t>> key_index_mapping;
    std::vector<int> active_shards;
    PartitionKeys(keys, &partitioned_keys, &key_index_mapping, &active_shards);

    std::vector<base::RecTensor> partitioned_results(
        static_cast<size_t>(num_shards_));
    for (int shard_id : active_shards) {
      partitioned_results[shard_id] = base::RecTensor(
          std::vector<int64_t>{
              static_cast<int64_t>(partitioned_keys[shard_id].size()), D},
          base::DataType::FLOAT32);
    }

    std::vector<char> shard_ok(static_cast<size_t>(num_shards_), 1);
    RunShards(active_shards, [&](int shard_id) {
      ClientT* client = FindShardClient(shard_id);
      if (client == nullptr) {
        shard_ok[shard_id] = 0;
        return;
      }
      const auto& shard_keys_vec = partitioned_keys[shard_id];
      float* shard_dst = partitioned_results[shard_id].data_as<float>();
      for (size_t start = 0; start < shard_keys_vec.size();
           start += chunk_keys) {
        const size_t rows = std::min(chunk_keys, shard_keys_vec.size() - start);
        base::ConstArray<uint64_t> shard_chunk(
            shard_keys_vec.data() + start, rows);
        base::RecTensor chunk(shard_dst + start * static_cast<size_t>(D),
                              {static_cast<int64_t>(rows), D});
        if (client->GetParameter(shard_chunk, chunk) != 0) {
          shard_ok[shard_id] = 0;
          return;
        }
      }
    });

    for (int shard_id : active_shards) {
      if (!shard_ok[shard_id]) {
        LOG(ERROR) << "Failed to get parameters from one of the shards";
        return -1;
      }
    }

    for (int shard_id : active_shards) {
      ScatterEmbeddingRows(
          partitioned_results[shard_id], key_index_mapping[shard_id], values);
    }

#ifdef ENABLE_PERF_REPORT
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_time)
            .count();
    double start_us =
        std::chrono::duration_cast<std::chrono::microseconds>(
            start_time.time_since_epoch())
            .count();
    FlameGraphData fg_data = {
        "dist_client::GetParameter",
        start_us,
        1,
        static_cast<double>(duration),
        static_cast<double>(duration)};
    std::string unique_id =
        "embread_debug" + std::to_string(recstore::g_trace_id);
    report_flame_graph("emb_read_flame_map", unique_id.c_str(), fg_data);
#endif

    return 0;
  }

  bool GetParameterFlatWithFound(
      const base::ConstArray<uint64_t>& keys,
      float* values,
      uint8_t* found,
      int64_t num_rows,
      int64_t embedding_dim) override {
    if (values == nullptr || found == nullptr || embedding_dim <= 0) {
      return false;
    }
    if (num_rows != static_cast<int64_t>(keys.Size())) {
      return false;
    }
    if (num_rows == 0) {
      return true;
    }
    std::memset(found, 0, static_cast<size_t>(num_rows));

    const int64_t D         = embedding_dim;
    const size_t chunk_keys = EffectiveChunkKeys(D);

    if (num_shards_ == 1) {
      ClientT* client = FindShardClient(0);
      if (client == nullptr) {
        return false;
      }
      const size_t total_keys = static_cast<size_t>(keys.Size());
      for (size_t start = 0; start < total_keys; start += chunk_keys) {
        const int64_t rows =
            static_cast<int64_t>(std::min(chunk_keys, total_keys - start));
        base::ConstArray<uint64_t> key_chunk(keys.Data() + start, rows);
        if (!client->GetParameterFlatWithFound(
                key_chunk, values + start * D, found + start, rows, D)) {
          LOG(ERROR) << "Failed to get parameters with found mask from shard 0";
          return false;
        }
      }
      return true;
    }

    std::vector<std::vector<uint64_t>> partitioned_keys;
    std::vector<std::vector<size_t>> key_index_mapping;
    std::vector<int> active_shards;
    PartitionKeys(keys, &partitioned_keys, &key_index_mapping, &active_shards);

    std::vector<std::vector<float>> shard_values(
        static_cast<size_t>(num_shards_));
    std::vector<std::vector<uint8_t>> shard_found(
        static_cast<size_t>(num_shards_));
    std::vector<char> shard_ok(static_cast<size_t>(num_shards_), 1);
    for (int shard_id : active_shards) {
      const size_t rows = partitioned_keys[shard_id].size();
      shard_values[shard_id].assign(rows * static_cast<size_t>(D), 0.0f);
      shard_found[shard_id].assign(rows, 0);
    }

    RunShards(active_shards, [&](int shard_id) {
      ClientT* client = FindShardClient(shard_id);
      if (client == nullptr) {
        shard_ok[shard_id] = 0;
        return;
      }
      const auto& shard_keys_vec = partitioned_keys[shard_id];
      for (size_t start = 0; start < shard_keys_vec.size();
           start += chunk_keys) {
        const int64_t chunk_rows = static_cast<int64_t>(
            std::min(chunk_keys, shard_keys_vec.size() - start));
        base::ConstArray<uint64_t> shard_chunk(
            shard_keys_vec.data() + start, chunk_rows);
        if (!client->GetParameterFlatWithFound(
                shard_chunk,
                shard_values[shard_id].data() + start * D,
                shard_found[shard_id].data() + start,
                chunk_rows,
                D)) {
          shard_ok[shard_id] = 0;
          return;
        }
      }
    });

    for (int shard_id : active_shards) {
      if (!shard_ok[shard_id]) {
        LOG(ERROR) << "Failed to get parameters with found mask from shard "
                   << shard_id;
        return false;
      }
    }

    for (int shard_id : active_shards) {
      const auto& indices  = key_index_mapping[shard_id];
      const auto& src      = shard_values[shard_id];
      const auto& src_mask = shard_found[shard_id];
      for (size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(values + indices[i] * static_cast<size_t>(D),
                    src.data() + i * static_cast<size_t>(D),
                    static_cast<size_t>(D) * sizeof(float));
        found[indices[i]] = src_mask[i];
      }
    }
    return true;
  }

  int PutParameter(const base::ConstArray<uint64_t>& keys,
                   const base::RecTensor& values) override {
    if (!IsFloatEmbeddingValues(values, static_cast<int64_t>(keys.Size()))) {
      LOG(ERROR) << "Keys and values size mismatch: " << keys.Size();
      return -1;
    }
    if (keys.Size() == 0) {
      return 0;
    }

    const int64_t D         = values.shape(1);
    const size_t chunk_keys = EffectiveChunkKeys(D);

    if (num_shards_ == 1) {
      ClientT* client = FindShardClient(0);
      if (client == nullptr) {
        return -1;
      }
      // data() exposes the mutable view even on a const tensor; the shard
      // client only reads these rows.
      float* src              = static_cast<float*>(values.data());
      const size_t total_keys = static_cast<size_t>(keys.Size());
      for (size_t start = 0; start < total_keys; start += chunk_keys) {
        const int64_t rows =
            static_cast<int64_t>(std::min(chunk_keys, total_keys - start));
        base::ConstArray<uint64_t> key_chunk(keys.Data() + start, rows);
        base::RecTensor value_chunk(
            src + start * static_cast<size_t>(D), {rows, D});
        if (client->PutParameter(key_chunk, value_chunk) != 0) {
          LOG(ERROR) << "Failed to put parameters to shard 0";
          return -1;
        }
      }
      return 0;
    }

    std::vector<std::vector<uint64_t>> partitioned_keys;
    std::vector<std::vector<size_t>> key_index_mapping;
    std::vector<int> active_shards;
    PartitionKeys(keys, &partitioned_keys, &key_index_mapping, &active_shards);

    std::vector<base::RecTensor> partitioned_values(
        static_cast<size_t>(num_shards_));
    for (int shard_id : active_shards) {
      partitioned_values[shard_id] = base::RecTensor(
          std::vector<int64_t>{
              static_cast<int64_t>(key_index_mapping[shard_id].size()), D},
          base::DataType::FLOAT32);
      GatherEmbeddingRows(
          values, key_index_mapping[shard_id], partitioned_values[shard_id]);
    }

    std::vector<char> shard_ok(static_cast<size_t>(num_shards_), 1);
    RunShards(active_shards, [&](int shard_id) {
      ClientT* client = FindShardClient(shard_id);
      if (client == nullptr) {
        shard_ok[shard_id] = 0;
        return;
      }
      const auto& shard_keys_vec = partitioned_keys[shard_id];
      float* shard_src = partitioned_values[shard_id].data_as<float>();
      for (size_t start = 0; start < shard_keys_vec.size();
           start += chunk_keys) {
        const int64_t rows = static_cast<int64_t>(
            std::min(chunk_keys, shard_keys_vec.size() - start));
        base::ConstArray<uint64_t> shard_chunk(
            shard_keys_vec.data() + start, rows);
        base::RecTensor value_chunk(
            shard_src + start * static_cast<size_t>(D), {rows, D});
        if (client->PutParameter(shard_chunk, value_chunk) != 0) {
          shard_ok[shard_id] = 0;
          return;
        }
      }
    });

    for (int shard_id : active_shards) {
      if (!shard_ok[shard_id]) {
        LOG(ERROR) << "Failed to put parameters to one of the shards";
        return -1;
      }
    }

    return 0;
  }

  void Command(PSCommand command) override {
    std::vector<std::future<void>> futures;
    for (auto& client : clients_) {
      futures.push_back(std::async(std::launch::async, [&client, command]() {
        client->Command(command);
      }));
    }
    for (auto& future : futures) {
      future.wait();
    }
  }

  int UpdateParameter(const std::string& table_name,
                      const base::ConstArray<uint64_t>& keys,
                      const base::RecTensor& grads,
                      float learning_rate = 0.0f) override {
    if (!IsFloatEmbeddingValues(grads, static_cast<int64_t>(keys.Size()))) {
      LOG(ERROR) << "UpdateParameter keys/grads size mismatch: " << keys.Size();
      return -1;
    }
    if (keys.Size() == 0) {
      return 0;
    }

    const int64_t D         = grads.shape(1);
    const size_t chunk_keys = EffectiveChunkKeys(D);

    if (num_shards_ == 1) {
      ClientT* client = FindShardClient(0);
      if (client == nullptr) {
        return -1;
      }
      // data() exposes the mutable view even on a const tensor; the shard
      // client only reads these rows.
      float* src              = static_cast<float*>(grads.data());
      const size_t total_keys = static_cast<size_t>(keys.Size());
      for (size_t start = 0; start < total_keys; start += chunk_keys) {
        const int64_t rows =
            static_cast<int64_t>(std::min(chunk_keys, total_keys - start));
        base::ConstArray<uint64_t> key_chunk(keys.Data() + start, rows);
        base::RecTensor grad_chunk(
            src + start * static_cast<size_t>(D), {rows, D});
        if (client->UpdateParameter(
                table_name, key_chunk, grad_chunk, learning_rate) != 0) {
          LOG(ERROR) << "Failed to update parameters on shard 0";
          return -1;
        }
      }
      return 0;
    }

    std::vector<std::vector<uint64_t>> partitioned_keys;
    std::vector<std::vector<size_t>> key_index_mapping;
    std::vector<int> active_shards;
    PartitionKeys(keys, &partitioned_keys, &key_index_mapping, &active_shards);

    std::vector<base::RecTensor> partitioned_grads(
        static_cast<size_t>(num_shards_));
    for (int shard_id : active_shards) {
      partitioned_grads[shard_id] = base::RecTensor(
          std::vector<int64_t>{
              static_cast<int64_t>(key_index_mapping[shard_id].size()), D},
          base::DataType::FLOAT32);
      GatherEmbeddingRows(
          grads, key_index_mapping[shard_id], partitioned_grads[shard_id]);
    }

    std::vector<char> shard_ok(static_cast<size_t>(num_shards_), 1);
    RunShards(active_shards, [&](int shard_id) {
      ClientT* client = FindShardClient(shard_id);
      if (client == nullptr) {
        shard_ok[shard_id] = 0;
        return;
      }
      const auto& shard_keys_vec = partitioned_keys[shard_id];
      float* shard_src           = partitioned_grads[shard_id].data_as<float>();
      for (size_t start = 0; start < shard_keys_vec.size();
           start += chunk_keys) {
        const int64_t rows = static_cast<int64_t>(
            std::min(chunk_keys, shard_keys_vec.size() - start));
        base::ConstArray<uint64_t> shard_chunk(
            shard_keys_vec.data() + start, rows);
        base::RecTensor grad_chunk(
            shard_src + start * static_cast<size_t>(D), {rows, D});
        if (client->UpdateParameter(
                table_name, shard_chunk, grad_chunk, learning_rate) != 0) {
          shard_ok[shard_id] = 0;
          return;
        }
      }
    });

    for (int shard_id : active_shards) {
      if (!shard_ok[shard_id]) {
        LOG(ERROR) << "Failed to update parameters on one of the shards";
        return -1;
      }
    }

    return 0;
  }

  int64_t SparseGradientCommit(const std::string& table,
                               SparseGradientCommitHeader h,
                               const base::ConstArray<uint64_t>& keys,
                               const base::RecTensor& grads) override {
    std::vector<std::vector<uint64_t>> shard_keys(clients_.size());
    std::vector<std::vector<size_t>> indices(clients_.size());
    const size_t total_keys = static_cast<size_t>(keys.Size());
    for (size_t i = 0; i < total_keys; ++i) {
      const int shard_id     = GetShardId(keys[i]);
      const int client_index = FindShardClientIndex(shard_id);
      if (client_index < 0) {
        throw std::runtime_error(
            "SparseGradientCommit missing client for shard " +
            std::to_string(shard_id));
      }
      shard_keys[static_cast<size_t>(client_index)].push_back(keys[i]);
      indices[static_cast<size_t>(client_index)].push_back(i);
    }

    // Every shard receives an end marker, including shards with no rows, so
    // this always fans out to all clients rather than only active shards.
    // Chunks inside one shard stay ordered (the single-shard client sends them
    // serially); the fan-out is across shards only.
    std::vector<int64_t> committed(clients_.size(), 0);
    std::vector<int> all_clients(clients_.size());
    for (size_t i = 0; i < clients_.size(); ++i) {
      all_clients[i] = static_cast<int>(i);
    }
    RunShards(all_clients, [&](int client_index) {
      base::RecTensor part(
          {static_cast<int64_t>(indices[client_index].size()), h.dim},
          base::DataType::FLOAT32);
      if (!indices[client_index].empty()) {
        GatherEmbeddingRows(grads, indices[client_index], part);
      }
      committed[client_index] = clients_[client_index]->SparseGradientCommit(
          table,
          h,
          base::ConstArray<uint64_t>(
              shard_keys[client_index].data(), shard_keys[client_index].size()),
          part);
    });

    int64_t result = std::numeric_limits<int64_t>::max();
    for (int64_t step : committed) {
      result = std::min(result, step);
    }
    return result;
  }

  int InitEmbeddingTable(
      const std::string& table_name,
      const recstore::EmbeddingTableConfig& config) override {
    std::vector<std::future<int>> futures;
    for (auto& client : clients_) {
      futures.push_back(
          std::async(std::launch::async, [&client, &table_name, &config]() {
            return client->InitEmbeddingTable(table_name, config);
          }));
    }

    int tag = -1;
    for (auto& future : futures) {
      const int rc = future.get();
      if (rc < 0) {
        LOG(ERROR) << "InitEmbeddingTable failed on one of the shards";
        return -1;
      }
      if (tag < 0) {
        tag = rc;
      } else if (tag != rc) {
        LOG(ERROR) << "InitEmbeddingTable tag mismatch across shards";
        return -1;
      }
    }
    return tag;
  }

  uint64_t PrefetchParameter(const base::ConstArray<uint64_t>& keys) override {
    auto cleanup_state = [this](const DistPrefetchState& state) {
      for (const auto& shard_state : state.shard_states) {
        if (shard_state.client_index < 0 ||
            shard_state.client_index >= static_cast<int>(clients_.size())) {
          continue;
        }
        auto* client = clients_[shard_state.client_index].get();
        for (uint64_t child_prefetch_id : shard_state.child_prefetch_ids) {
          client->WaitForPrefetch(child_prefetch_id);
          base::RecTensor discard;
          client->GetPrefetchResult(child_prefetch_id, discard);
        }
      }
    };

    if (keys.Size() == 0) {
      std::lock_guard<std::mutex> lk(prefetch_mu_);
      uint64_t prefetch_id          = next_prefetch_id_++;
      auto state                    = std::make_shared<DistPrefetchState>();
      state->total_keys             = 0;
      prefetch_states_[prefetch_id] = state;
      return prefetch_id;
    }

    std::vector<std::vector<uint64_t>> shard_keys(num_shards_);
    std::vector<std::vector<size_t>> shard_indices(num_shards_);
    const size_t total_keys = static_cast<size_t>(keys.Size());
    for (size_t i = 0; i < total_keys; ++i) {
      const int shard_id = GetShardId(keys[i]);
      shard_keys[shard_id].push_back(keys[i]);
      shard_indices[shard_id].push_back(i);
    }

    auto state        = std::make_shared<DistPrefetchState>();
    state->total_keys = keys.Size();

    for (int shard_id = 0; shard_id < num_shards_; ++shard_id) {
      if (shard_keys[shard_id].empty()) {
        continue;
      }

      const int client_index = FindShardClientIndex(shard_id);
      if (client_index < 0) {
        cleanup_state(*state);
        return 0;
      }

      DistPrefetchShardState shard_state;
      shard_state.shard_id         = shard_id;
      shard_state.client_index     = client_index;
      shard_state.original_indices = std::move(shard_indices[shard_id]);

      const auto& skeys       = shard_keys[shard_id];
      const size_t chunk_keys = EffectiveChunkKeys(0);
      for (size_t start = 0; start < skeys.size(); start += chunk_keys) {
        size_t end = std::min(start + chunk_keys, skeys.size());
        base::ConstArray<uint64_t> chunk(
            skeys.data() + start, static_cast<int>(end - start));
        uint64_t child_prefetch_id =
            clients_[shard_state.client_index]->PrefetchParameter(chunk);
        if (child_prefetch_id == 0) {
          LOG(ERROR) << "PrefetchParameter failed for shard " << shard_id;
          cleanup_state(*state);
          return 0;
        }
        shard_state.child_prefetch_ids.push_back(child_prefetch_id);
        shard_state.chunk_sizes.push_back(static_cast<int>(end - start));
      }
      state->shard_states.push_back(std::move(shard_state));
    }

    std::lock_guard<std::mutex> lk(prefetch_mu_);
    uint64_t prefetch_id          = next_prefetch_id_++;
    prefetch_states_[prefetch_id] = std::move(state);
    return prefetch_id;
  }

  bool IsPrefetchDone(uint64_t prefetch_id) override {
    std::shared_ptr<DistPrefetchState> state;
    {
      std::lock_guard<std::mutex> lk(prefetch_mu_);
      auto it = prefetch_states_.find(prefetch_id);
      if (it == prefetch_states_.end()) {
        LOG(ERROR) << "Invalid prefetch_id: " << prefetch_id;
        return false;
      }
      state = it->second;
    }

    for (const auto& shard_state : state->shard_states) {
      auto* client = clients_[shard_state.client_index].get();
      for (uint64_t child_prefetch_id : shard_state.child_prefetch_ids) {
        if (!client->IsPrefetchDone(child_prefetch_id)) {
          return false;
        }
      }
    }
    return true;
  }

  void WaitForPrefetch(uint64_t prefetch_id) override {
    std::shared_ptr<DistPrefetchState> state;
    {
      std::lock_guard<std::mutex> lk(prefetch_mu_);
      auto it = prefetch_states_.find(prefetch_id);
      if (it == prefetch_states_.end()) {
        LOG(ERROR) << "Invalid prefetch_id: " << prefetch_id;
        return;
      }
      state = it->second;
    }

    for (const auto& shard_state : state->shard_states) {
      auto* client = clients_[shard_state.client_index].get();
      for (uint64_t child_prefetch_id : shard_state.child_prefetch_ids) {
        client->WaitForPrefetch(child_prefetch_id);
      }
    }
  }

  bool
  GetPrefetchResult(uint64_t prefetch_id, base::RecTensor& values) override {
    std::shared_ptr<DistPrefetchState> state;
    {
      std::lock_guard<std::mutex> lk(prefetch_mu_);
      auto it = prefetch_states_.find(prefetch_id);
      if (it == prefetch_states_.end()) {
        LOG(ERROR) << "Invalid prefetch_id: " << prefetch_id;
        return false;
      }
      state = it->second;
    }

    WaitForPrefetch(prefetch_id);

    const bool discard = values.data() == nullptr && values.dim() == 0;
    if (!discard && !EnsureEmbeddingOutput(
                        values, static_cast<int64_t>(state->total_keys))) {
      return false;
    }
    const int64_t D = discard ? 0 : values.shape(1);

    bool ok_all = true;
    for (const auto& shard_state : state->shard_states) {
      auto* client        = clients_[shard_state.client_index].get();
      size_t shard_offset = 0;
      for (size_t i = 0; i < shard_state.child_prefetch_ids.size(); ++i) {
        const int expected =
            (i < shard_state.chunk_sizes.size()
                 ? shard_state.chunk_sizes[i]
                 : -1);
        base::RecTensor chunk_values;
        if (!ok_all || discard || expected <= 0) {
          if (!client->GetPrefetchResult(
                  shard_state.child_prefetch_ids[i], chunk_values)) {
            ok_all = false;
          }
          continue;
        }
        chunk_values = base::RecTensor(
            {static_cast<int64_t>(expected), D}, base::DataType::FLOAT32);
        if (!client->GetPrefetchResult(
                shard_state.child_prefetch_ids[i], chunk_values)) {
          ok_all = false;
          continue;
        }
        if (static_cast<int>(chunk_values.shape(0)) != expected) {
          LOG(ERROR) << "Prefetch chunk size mismatch: got "
                     << chunk_values.shape(0) << ", expected " << expected;
          ok_all = false;
          continue;
        }
        const float* src = chunk_values.data_as<float>();
        float* dst       = values.data_as<float>();
        for (int row = 0; row < expected; ++row) {
          if (shard_offset >= shard_state.original_indices.size()) {
            LOG(ERROR) << "Prefetch result overflow in shard "
                       << shard_state.shard_id;
            ok_all = false;
            break;
          }
          const size_t orig = shard_state.original_indices[shard_offset++];
          std::memcpy(dst + orig * static_cast<size_t>(D),
                      src + row * D,
                      static_cast<size_t>(D) * sizeof(float));
        }
      }
    }

    {
      std::lock_guard<std::mutex> lk(prefetch_mu_);
      prefetch_states_.erase(prefetch_id);
    }
    return ok_all;
  }

private:
  struct ServerConfig {
    std::string host;
    int port;
    int shard;
  };

  struct DistPrefetchShardState {
    int shard_id     = -1;
    int client_index = -1;
    std::vector<size_t> original_indices;
    std::vector<uint64_t> child_prefetch_ids;
    std::vector<int> chunk_sizes;
  };

  struct DistPrefetchState {
    size_t total_keys = 0;
    std::vector<DistPrefetchShardState> shard_states;
  };

  static std::string
  ShardCheckpointPath(const std::string& path, int shard_id) {
    const std::string prefix =
        path.empty() || path.back() == '/' ? path : path + "/";
    return prefix + "recstore-shard-" + std::to_string(shard_id) + ".bin";
  }

  bool FanOutCheckpoint(
      const std::string& path, const std::string& metadata, bool save) {
    if (path.empty() || metadata.empty()) {
      LOG(ERROR) << "Checkpoint path and metadata must be non-empty";
      return false;
    }
    const char* action = save ? "save" : "load";
    std::vector<int> shards;
    std::vector<std::string> files;
    std::vector<std::future<bool>> futures;
    shards.reserve(server_configs_.size());
    files.reserve(server_configs_.size());
    futures.reserve(server_configs_.size());
    for (const auto& server : server_configs_) {
      const int client_index = FindShardClientIndex(server.shard);
      if (client_index < 0) {
        return false;
      }
      ClientT* client = clients_[static_cast<size_t>(client_index)].get();
      const std::string file = ShardCheckpointPath(path, server.shard);
      shards.push_back(server.shard);
      files.push_back(file);
      futures.push_back(
          std::async(std::launch::async, [client, file, metadata, save]() {
            return save ? client->SaveCheckpoint(file, metadata)
                        : client->LoadCheckpoint(file, metadata);
          }));
    }

    int failed = 0;
    for (size_t i = 0; i < futures.size(); ++i) {
      if (futures[i].get()) {
        continue;
      }
      ++failed;
      LOG(ERROR) << "Checkpoint " << action << " failed for shard " << shards[i]
                 << " (file " << files[i] << ")";
    }
    if (failed != 0) {
      LOG(ERROR) << "Checkpoint " << action << " failed on " << failed << "/"
                 << futures.size() << " shards";
    }
    return failed == 0;
  }

  void InitializeClients() {
    clients_.clear();
    clients_.reserve(server_configs_.size());

    for (const auto& server_config : server_configs_) {
      json client_config = {{"host", server_config.host},
                            {"port", server_config.port},
                            {"shard", server_config.shard}};

      clients_.push_back(std::make_unique<ClientT>(client_config));

      LOG(INFO) << "Created " << transport_name_ << " client for shard "
                << server_config.shard << " at " << server_config.host << ":"
                << server_config.port;
    }
  }

  // Returns the client vector index for a logical shard, or -1 after logging.
  // The constructor rejects incomplete maps, but every hot path still checks
  // this instead of using unordered_map::at() so a missing shard can never
  // surface as an uncaught std::out_of_range.
  int FindShardClientIndex(int shard_id) const {
    const auto it = shard_to_client_index_.find(shard_id);
    if (it == shard_to_client_index_.end()) {
      LOG(ERROR) << "No client found for shard " << shard_id;
      return -1;
    }
    if (it->second < 0 || static_cast<size_t>(it->second) >= clients_.size()) {
      LOG(ERROR) << "Client index " << it->second << " for shard " << shard_id
                 << " is out of range (" << clients_.size() << " clients)";
      return -1;
    }
    return it->second;
  }

  ClientT* FindShardClient(int shard_id) const {
    const int client_index = FindShardClientIndex(shard_id);
    return client_index < 0 ? nullptr
                            : clients_[static_cast<size_t>(client_index)].get();
  }

  int GetShardId(uint64_t key) const {
    if (hash_method_ == "city_hash") {
      return GetHash(key) % num_shards_;
    } else if (hash_method_ == "simple_mod") {
      return key % num_shards_;
    } else {
      LOG(ERROR) << "Unknown hash method: " << hash_method_
                 << ", using city_hash";
      return GetHash(key) % num_shards_;
    }
  }

  // Maximum keys one shard RPC may carry. max_keys_per_request_ is the hard
  // cap; the byte budget additionally shrinks the chunk for large embedding
  // dims so a single body never approaches bRPC's 64 MiB default. dim <= 0
  // means the caller does not know the row width (PrefetchParameter), so the
  // budget is computed with the conservative kUnknownEmbeddingDimFallback width
  // instead of falling back to the raw key cap; smaller max_keys_per_request_
  // and larger max_payload_bytes_per_request still apply.
  size_t EffectiveChunkKeys(int64_t dim) const {
    const int64_t effective_dim = dim > 0 ? dim : kUnknownEmbeddingDimFallback;
    const int64_t row_bytes =
        static_cast<int64_t>(16) +
        effective_dim * static_cast<int64_t>(sizeof(float));
    const int64_t by_bytes =
        std::max<int64_t>(1, shard_payload_budget_bytes_ / row_bytes);
    return static_cast<size_t>(
        std::min<int64_t>(max_keys_per_request_, by_bytes));
  }

  // Routes each key to its shard. Buffers belong to the caller so concurrent
  // calls on one client never share mutable partition state.
  void PartitionKeys(const base::ConstArray<uint64_t>& keys,
                     std::vector<std::vector<uint64_t>>* partitioned_keys,
                     std::vector<std::vector<size_t>>* key_index_mapping,
                     std::vector<int>* active_shards) const {
    partitioned_keys->assign(static_cast<size_t>(num_shards_), {});
    key_index_mapping->assign(static_cast<size_t>(num_shards_), {});
    active_shards->clear();

    const size_t total_keys = static_cast<size_t>(keys.Size());
    for (size_t i = 0; i < total_keys; ++i) {
      const uint64_t key = keys[i];
      const int shard_id = GetShardId(key);
      if ((*partitioned_keys)[shard_id].empty()) {
        active_shards->push_back(shard_id);
      }
      (*partitioned_keys)[shard_id].push_back(key);
      (*key_index_mapping)[shard_id].push_back(i);
    }
  }

  // Runs fn(shard_id) for every shard in `shards`, executing the first shard
  // on the caller thread and dispatching remaining shards onto a bounded,
  // lazily initialized worker pool so multi-shard requests avoid per-request
  // OS thread creation. A single shard therefore never creates a thread.
  // Exceptions from any shard are captured, every other shard is still allowed
  // to finish, and the first error is rethrown afterwards.
  template <typename Fn>
  void RunShards(const std::vector<int>& shards, const Fn& fn) const {
    if (shards.empty()) {
      return;
    }
    if (shards.size() == 1) {
      fn(shards.front());
      return;
    }
    const size_t extra = shards.size() - 1;
    std::vector<std::future<void>> futures;
    futures.reserve(extra);
    std::exception_ptr first_error;
    try {
      for (size_t i = 1; i < shards.size(); ++i) {
        const int shard_id = shards[i];
        auto promise       = std::make_shared<std::promise<void>>();
        auto future        = promise->get_future();
        shard_executor_.Enqueue(extra, [promise, &fn, shard_id]() {
          try {
            fn(shard_id);
            promise->set_value();
          } catch (...) {
            promise->set_exception(std::current_exception());
          }
        });
        futures.push_back(std::move(future));
      }
    } catch (...) {
      first_error = std::current_exception();
      for (auto& future : futures) {
        future.wait();
      }
      std::rethrow_exception(first_error);
    }
    try {
      fn(shards.front());
    } catch (...) {
      first_error = std::current_exception();
    }
    for (auto& future : futures) {
      try {
        future.get();
      } catch (...) {
        if (!first_error) {
          first_error = std::current_exception();
        }
      }
    }
    if (first_error) {
      std::rethrow_exception(first_error);
    }
  }

  class ShardExecutor {
  public:
    static constexpr size_t kMaxWorkers = 16;

    ShardExecutor() = default;
    ~ShardExecutor() {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
      }
      cv_.notify_all();
      for (auto& worker : workers_) {
        if (worker.joinable()) {
          worker.join();
        }
      }
    }

    ShardExecutor(const ShardExecutor&)            = delete;
    ShardExecutor& operator=(const ShardExecutor&) = delete;

    void Enqueue(size_t desired_workers, std::function<void()> task) {
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_) {
          throw std::runtime_error("ShardExecutor is stopping");
        }
        const size_t target = std::min(desired_workers, kMaxWorkers);
        while (workers_.size() < target) {
          workers_.emplace_back([this]() { WorkerLoop(); });
        }
        tasks_.push(std::move(task));
      }
      cv_.notify_one();
    }

  private:
    void WorkerLoop() {
      while (true) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lock(mu_);
          cv_.wait(lock, [this]() { return stop_ || !tasks_.empty(); });
          if (stop_ && tasks_.empty()) {
            return;
          }
          task = std::move(tasks_.front());
          tasks_.pop();
        }
        task();
      }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::queue<std::function<void()>> tasks_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
  };

  const char* transport_name_;

  // Config
  int num_shards_;
  int max_keys_per_request_;
  int64_t shard_payload_budget_bytes_;
  std::string hash_method_;

  std::vector<ServerConfig> server_configs_;

  // Single-shard clients (one per server entry).
  std::vector<std::unique_ptr<ClientT>> clients_;

  // Declared after clients_ so all worker threads join before clients_ are
  // destroyed.
  mutable ShardExecutor shard_executor_;

  // Logical shard id -> index in clients_.
  std::unordered_map<int, int> shard_to_client_index_;

  std::mutex prefetch_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<DistPrefetchState>>
      prefetch_states_;
  uint64_t next_prefetch_id_ = 1;
};

} // namespace recstore
