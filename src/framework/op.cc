#include "framework/op.h"
#include "framework/common/hierkv_local_runtime.h"
#include "framework/common/local_shm_op_component.h"
#include "framework/common/op_runtime_support.h"
#include "framework/common/ps_client_config_adapter.h"
#include "ps/client_factory.h"
#include "ps/rdma/rdma_ps_client_adapter.h"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <filesystem>
#include <mutex>
#include <memory>
#include <numeric>
#include <thread>
#include <cstdlib>
#include <emmintrin.h>
#include <string>
#include <fstream>
#include "base/tensor.h"
#include <glog/logging.h>
#ifdef ENABLE_PERF_REPORT
#  include "base/report/report_client.h"
#endif

namespace recstore {

namespace {
std::string NormalizeBackendName(std::string backend_name) {
  std::transform(
      backend_name.begin(),
      backend_name.end(),
      backend_name.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return backend_name;
}

bool IsReadWriteSuccess(BasePSClient* client, int ret) {
  (void)client;
  return ret == 0;
}

std::string ResolveBackendNameWithHierKV(const json& config) {
  if (config.contains("cache_ps") && config["cache_ps"].contains("ps_type")) {
    const std::string ps_type =
        NormalizeBackendName(config["cache_ps"]["ps_type"].get<std::string>());
    if (IsHierKVBackendName(ps_type)) {
      return ps_type;
    }
  }
  switch (ResolveFrameworkPSClientType(config)) {
  case PSClientType::kGrpc:
    return HasFrameworkDistributedClientConfig(config)
             ? "distributed_grpc"
             : "grpc";
  case PSClientType::kBrpc:
    return HasFrameworkDistributedClientConfig(config)
             ? "distributed_brpc"
             : "brpc";
  case PSClientType::kRdma:
    return "rdma";
  case PSClientType::kLocalShm:
    return "local_shm";
  }

  return "unknown";
}
} // namespace

void validate_keys(const base::RecTensor& keys) {
  if (keys.dtype() != base::DataType::UINT64) {
    throw std::invalid_argument("Keys tensor must have dtype UINT64, but got " +
                                base::DataTypeToString(keys.dtype()));
  }
  if (keys.dim() != 1) {
    throw std::invalid_argument("Keys tensor must be 1-dimensional, but has " +
                                std::to_string(keys.dim()) + " dimensions.");
  }
}

void validate_embeddings(const base::RecTensor& embeddings,
                         const std::string& name) {
  if (embeddings.dtype() != base::DataType::FLOAT32) {
    throw std::invalid_argument(
        name + " tensor must have dtype FLOAT32, but got " +
        base::DataTypeToString(embeddings.dtype()));
  }
  if (embeddings.dim() != 2) {
    throw std::invalid_argument(
        name + " tensor must be 2-dimensional, but has " +
        std::to_string(embeddings.dim()) + " dimensions.");
  }
  // No fixed embedding dimension check for mock.
}

void KVClientOp::EmbInit(const base::RecTensor& keys,
                         const base::RecTensor& init_values) {
  EmbWrite(keys, init_values);
}

void KVClientOp::EmbDelete(const base::RecTensor& keys) {
  throw std::runtime_error("Not impl");
}
bool KVClientOp::EmbExists(const base::RecTensor& keys) {
  throw std::runtime_error("Not impl");
}

void KVClientOp::WaitForWrite(uint64_t write_id) {
  throw std::runtime_error("Not impl");
}
void KVClientOp::SaveToFile(const std::string& path) {
  throw std::runtime_error("Not impl");
}
void KVClientOp::LoadFromFile(const std::string& path) {
  throw std::runtime_error("Not impl");
}

bool KVClientOp::SaveCheckpoint(const std::string& path,
                                const std::string& metadata) {
  if (path.empty() || metadata.empty()) {
    throw std::invalid_argument(
        "checkpoint path and metadata must be non-empty");
  }
#ifdef USE_FAKE_KVCLIENT
  throw std::runtime_error("Checkpoint save is unsupported by fake KVClient");
#else
  if (ps_client_ == nullptr) {
    throw std::runtime_error("PS client is not initialized");
  }
  return ps_client_->SaveCheckpoint(path, metadata);
#endif
}

bool KVClientOp::LoadCheckpoint(const std::string& path,
                                const std::string& metadata) {
  if (path.empty() || metadata.empty()) {
    throw std::invalid_argument(
        "checkpoint path and metadata must be non-empty");
  }
#ifdef USE_FAKE_KVCLIENT
  throw std::runtime_error("Checkpoint load is unsupported by fake KVClient");
#else
  if (ps_client_ == nullptr) {
    throw std::runtime_error("PS client is not initialized");
  }
  return ps_client_->LoadCheckpoint(path, metadata);
#endif
}

uint64_t KVClientOp::EmbWriteAsync(const base::RecTensor& keys,
                                   const base::RecTensor& values) {
  throw std::runtime_error("Not impl");
}

std::shared_ptr<CommonOp> GetKVClientOp() {
  static std::shared_ptr<CommonOp> instance;
  static std::once_flag once_flag;
  std::call_once(once_flag, []() {
    instance = std::make_shared<KVClientOp>();
  });
  return instance;
}

} // namespace recstore

#ifndef USE_FAKE_KVCLIENT

namespace recstore {

KVClientOp::KVClientOp() {
  std::lock_guard<std::mutex> lock(ps_client_mutex_);
  if (!ps_client_) {
    try {
      json config      = GetGlobalConfig();
      ps_backend_name_ = ResolveBackendNameWithHierKV(config);
      if (IsHierKVBackendName(ps_backend_name_)) {
        ConfigureLogging();
        LOG(INFO) << "Initialized local HierKV backend in KVClientOp.";
        return;
      }
      bool use_rdma = false;
      try {
        use_rdma = ResolveFrameworkPSClientType(config) == PSClientType::kRdma;
      } catch (...) {
        use_rdma = false;
      }

      if (use_rdma) {
        InitializeRdmaProcessRuntime();
        ConfigureLogging(false);
      } else {
        ConfigureLogging();
      }
      ps_client_holder_ =
          std::shared_ptr<BasePSClient>(create_ps_client_from_config(config));
      ps_client_ = ps_client_holder_.get();

      LOG(INFO) << "PS client initialized successfully.";
    } catch (const std::exception& e) {
      LOG(ERROR) << "Failed to initialize PS client: " << std::string(e.what());
      throw;
    }
  }
}

std::mutex KVClientOp::ps_client_mutex_;
BasePSClient* KVClientOp::ps_client_ = nullptr;
std::shared_ptr<BasePSClient> KVClientOp::ps_client_holder_;

std::shared_ptr<BasePSClient> KVClientOp::SnapshotPSClient() {
  std::lock_guard<std::mutex> lock(ps_client_mutex_);
  return ps_client_holder_;
}

void KVClientOp::SetPSConfig(const std::string& host, int port) {
  std::lock_guard<std::mutex> lock(ps_client_mutex_);
  if (IsHierKVBackendName(ps_backend_name_)) {
    LOG(INFO) << "HierKV backend ignores set_ps_config host=" << host
              << " port=" << port;
    return;
  }
  ps_client_holder_.reset();
  ps_client_ = nullptr;

  json file_config = GetGlobalConfig();
  int final_port   = port;
  if (final_port <= 0) {
    if (file_config.contains("client") &&
        file_config["client"].contains("port")) {
      final_port = file_config["client"]["port"].get<int>();
    } else if (file_config.contains("cache_ps") &&
               file_config["cache_ps"].contains("servers") &&
               file_config["cache_ps"]["servers"].is_array() &&
               !file_config["cache_ps"]["servers"].empty()) {
      final_port = file_config["cache_ps"]["servers"][0]["port"].get<int>();
    } else {
      final_port = 15000;
    }
  }

  std::string final_host = host;
  if (final_host.empty()) {
    final_host = "127.0.0.1";
  }

  json config = file_config;
  config.erase("distributed_client");
  if (!config.contains("client")) {
    config["client"] = json::object();
  }
  config["client"]["host"]  = final_host;
  config["client"]["port"]  = final_port;
  config["client"]["shard"] = 0;

  ps_client_holder_ =
      std::shared_ptr<BasePSClient>(create_ps_client_from_config(config));
  ps_client_       = ps_client_holder_.get();
  ps_backend_name_ = ResolveBackendNameWithHierKV(config);
  LOG(INFO) << "Re-initialized PS client with host=" << final_host
            << " port=" << final_port;
}

void KVClientOp::SetPSBackend(const std::string& backend) {
  if (backend.empty()) {
    throw std::invalid_argument("backend must be non-empty");
  }

  const std::string normalized_backend = NormalizeBackendName(backend);
  std::lock_guard<std::mutex> lock(ps_client_mutex_);
  if (IsHierKVBackendName(normalized_backend)) {
    ps_client_holder_.reset();
    ps_client_       = nullptr;
    ps_backend_name_ = normalized_backend;
    LOG(INFO) << "Switched KVClientOp backend to local HierKV runtime.";
    return;
  }

  json config = GetGlobalConfig();
  if (!config.contains("cache_ps")) {
    config["cache_ps"] = json::object();
  }
  config["cache_ps"]["ps_type"] = NormalizePSType(backend);

  ps_client_holder_.reset();
  ps_client_ = nullptr;
  ps_client_holder_ =
      std::shared_ptr<BasePSClient>(create_ps_client_from_config(config));
  ps_client_       = ps_client_holder_.get();
  ps_backend_name_ = ResolveBackendNameWithHierKV(config);
  LOG(INFO) << "Re-initialized PS client with backend=" << ps_backend_name_;
}

std::string KVClientOp::CurrentPSBackend() const { return ps_backend_name_; }

void KVClientOp::EmbRead(const RecTensor& keys, RecTensor& values) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    GetHierKVLocalRuntime().Read(keys, values);
    return;
  }
  if (ps_client_ == nullptr) {
    throw std::runtime_error("PS client is not initialized. Please call "
                             "KVClientOp::SetPSClient() first.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto start_time = std::chrono::high_resolution_clock::now();
  double start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  std::string report_id =
      "op::EmbRead|" + std::to_string(static_cast<uint64_t>(start_us));
  std::string unique_id =
      "embread_debug|" + std::to_string(static_cast<uint64_t>(start_us));
#  endif

  LOG(INFO) << "EmbRead: keys.shape=" << keys.shape(0) << ", values.shape=["
            << values.shape(0) << ", " << values.shape(1) << "]";
  LOG(INFO) << "EmbRead: keys.data=" << keys.data_as<uint64_t>()
            << ", values.data=" << values.data_as<float>();
  if (keys.shape(0) > 0) {
    std::ostringstream oss;
    oss << "EmbRead: keys start with: ";
    for (int i = 0; i < std::min((int64_t)10, keys.shape(0)); ++i)
      oss << keys.data_as<uint64_t>()[i] << ", ";
    LOG(INFO) << oss.str();
  }
  if (values.shape(0) > 0) {
    std::ostringstream oss;
    oss << "EmbRead: values start with: ";
    for (int i = 0; i < std::min((int64_t)10, values.shape(0)); ++i) {
      oss << "[";
      for (int j = 0; j < std::min((int64_t)10, values.shape(1)); ++j) {
        oss << values.data_as<float>()[i * values.shape(1) + j] << ", ";
      }
      oss << "] ";
    }
    LOG(INFO) << oss.str();
  }
  validate_keys(keys);
  validate_embeddings(values, "Values");

  const int64_t L = keys.shape(0);
  if (values.shape(0) != L) {
    throw std::invalid_argument(
        "Dimension mismatch: Keys has length " + std::to_string(L) +
        " but values has length " + std::to_string(values.shape(0)));
  }
  const uint64_t* keys_data = keys.data_as<uint64_t>();
  base::ConstArray<uint64_t> keys_array(keys_data, L);
  float* values_data = values.data_as<float>();

  const int64_t D    = values.shape(1);
  const size_t total = static_cast<size_t>(L) * static_cast<size_t>(D);
  std::fill_n(values_data, total, 0.0f);

  int ret = ps_client_->GetParameter(keys_array, values);
  if (!IsReadWriteSuccess(ps_client_, ret)) {
    throw std::runtime_error("Failed to read embeddings from PS client.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  std::string op_latency_key =
      "EmbRead|" + std::to_string(static_cast<uint64_t>(start_us));
  report("op_latency",
         op_latency_key.c_str(),
         "recstore_us",
         static_cast<double>(duration));

  report("embread_stages",
         report_id.c_str(),
         "duration_us",
         static_cast<double>(duration));

  report("embread_stages",
         report_id.c_str(),
         "request_size",
         static_cast<double>(keys.shape(0)));

  FlameGraphData op_data = {
      "op::EmbRead",
      start_us,
      0, // level
      static_cast<double>(duration),
      static_cast<double>(duration)};
  report_flame_graph("emb_read_flame_map", unique_id.c_str(), op_data);
#  endif
}

bool KVClientOp::EmbReadWithFound(
    const RecTensor& keys, RecTensor& values, uint8_t* found) {
  if (ps_client_ == nullptr || found == nullptr) {
    return false;
  }
  validate_keys(keys);
  validate_embeddings(values, "Values");
  const int64_t rows = keys.shape(0);
  if (values.shape(0) != rows) {
    throw std::invalid_argument(
        "Dimension mismatch: Keys has length " + std::to_string(rows) +
        " but values has length " + std::to_string(values.shape(0)));
  }
  if (rows == 0) {
    return true;
  }
  base::ConstArray<uint64_t> keys_array(keys.data_as<uint64_t>(), rows);
  return ps_client_->GetParameterFlatWithFound(
      keys_array, values.data_as<float>(), found, rows, values.shape(1));
}

void KVClientOp::EmbUpdate(const base::RecTensor& keys,
                           const base::RecTensor& grads) {
  EmbUpdate("default", keys, grads);
}

void KVClientOp::EmbUpdate(const std::string& table_name,
                           const base::RecTensor& keys,
                           const base::RecTensor& grads) {
  EmbUpdateWithLearningRate(table_name, keys, grads, 0.0f);
}

void KVClientOp::EmbUpdateWithLearningRate(
    const std::string& table_name,
    const base::RecTensor& keys,
    const base::RecTensor& grads,
    float learning_rate) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    GetHierKVLocalRuntime().Update(table_name, keys, grads, learning_rate);
    return;
  }
  if (ps_client_ == nullptr) {
    throw std::runtime_error("PS client is not initialized. Please call "
                             "KVClientOp::SetPSClient() first.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto start_time         = std::chrono::high_resolution_clock::now();
  const uint64_t trace_id = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count());
  struct TraceGuard {
    explicit TraceGuard(uint64_t new_trace_id)
        : previous_trace_id_(recstore::g_trace_id) {
      recstore::g_trace_id = new_trace_id;
    }
    ~TraceGuard() { recstore::g_trace_id = previous_trace_id_; }
    uint64_t previous_trace_id_;
  } trace_guard(trace_id);
#  endif

  int64_t validate_done_us = 0;
  validate_keys(keys);
  validate_embeddings(grads, "Grads");

  const int64_t L = keys.shape(0);
  if (grads.shape(0) != L) {
    throw std::invalid_argument(
        "Dimension mismatch: Keys has length " + std::to_string(L) +
        " but grads has length " + std::to_string(grads.shape(0)));
  }

  const int64_t D = grads.shape(1);
  if (D <= 0) {
    throw std::invalid_argument(
        "Invalid grad dimension D: " + std::to_string(D));
  }

#  ifdef ENABLE_PERF_REPORT
  auto validate_done_time = std::chrono::high_resolution_clock::now();
  validate_done_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          validate_done_time - start_time)
          .count();
#  endif

  const uint64_t* keys_data = keys.data_as<uint64_t>();
  base::ConstArray<uint64_t> keys_array(keys_data, L);

  int ret =
      ps_client_->UpdateParameter(table_name, keys_array, grads, learning_rate);
  if (ret != 0) {
    throw std::runtime_error("Failed to update embeddings via PS client.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  double start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  std::string op_latency_key =
      "EmbUpdate|" + std::to_string(static_cast<uint64_t>(start_us));
  report("op_latency",
         op_latency_key.c_str(),
         "recstore_us",
         static_cast<double>(duration));

  std::string update_stage_id =
      "op_client::EmbUpdate|" + std::to_string(trace_id);
  report("embupdate_stages",
         update_stage_id.c_str(),
         "op_total_us",
         static_cast<double>(duration));
  report("embupdate_stages",
         update_stage_id.c_str(),
         "op_validate_us",
         static_cast<double>(validate_done_us));
  report("embupdate_stages",
         update_stage_id.c_str(),
         "request_size",
         static_cast<double>(L));
  report("embupdate_stages",
         update_stage_id.c_str(),
         "embedding_dim",
         static_cast<double>(D));
#  endif
}

int64_t KVClientOp::SparseGradientCommit(
    const std::string& table,
    SparseGradientCommitHeader header,
    const base::RecTensor& keys,
    const base::RecTensor& grads) {
  if (!ps_client_)
    throw std::runtime_error("PS client is not initialized");
  return ps_client_->SparseGradientCommit(
      table,
      header,
      base::ConstArray<uint64_t>(keys.data_as<uint64_t>(), keys.shape(0)),
      grads);
}

int64_t KVClientOp::SparseGradientCommitAsync(
    const std::string& table,
    SparseGradientCommitHeader header,
    const base::RecTensor& keys,
    const base::RecTensor& grads,
    std::function<void()> ready) {
  if (!ps_client_)
    throw std::runtime_error("PS client is not initialized");
  auto* client = ps_client_;
  return sparse_commits_.Submit(
      [client, table](SparseGradientCommitHeader h,
                      const base::RecTensor& k,
                      const base::RecTensor& g) {
        return client->SparseGradientCommit(
            table,
            h,
            base::ConstArray<uint64_t>(k.data_as<uint64_t>(), k.shape(0)),
            g);
      },
      header,
      keys,
      grads,
      std::move(ready));
}

void KVClientOp::WaitSparseGradientCommit(int64_t id) {
  sparse_commits_.Wait(id);
}

void KVClientOp::CloseSparseGradientCommit(const std::string& table,
                                           SparseGradientCommitHeader header) {
  base::RecTensor keys({0}, base::DataType::UINT64);
  base::RecTensor grads({0, int64_t(header.dim)}, base::DataType::FLOAT32);
  SparseGradientCommit(table, header, keys, grads);
}

uint64_t KVClientOp::EmbUpdateAsync(
    const std::string& table_name,
    const base::RecTensor& keys,
    const base::RecTensor& grads,
    framework::CacheUpdateActions cache,
    float learning_rate) {
  if (ps_client_ == nullptr)
    throw std::runtime_error("PS client is not initialized");
  if (ps_backend_name_ != "rdma")
    throw std::runtime_error("emb_update_async requires the RDMA backend");
  validate_keys(keys);
  validate_embeddings(grads, "Grads");
  if (table_name.empty() || keys.shape(0) != grads.shape(0) ||
      grads.shape(1) <= 0)
    throw std::invalid_argument("Invalid asynchronous embedding update shape");
  const int64_t rows = keys.shape(0);
  auto id            = ps_client_->SubmitUpdateParameterAsync(
      table_name,
      base::ConstArray<uint64_t>(keys.data_as<uint64_t>(), rows),
      grads,
      learning_rate);
  pending_updates_.Add(id, rows, std::move(cache));
  return id;
}

void KVClientOp::WaitForEmbUpdate(uint64_t update_id) {
  if (ps_client_ == nullptr)
    throw std::runtime_error("PS client is not initialized");
  pending_updates_.Wait(update_id, [this, update_id] {
    if (ps_client_->WaitUpdateParameter(update_id) != 0)
      throw std::runtime_error("Failed to complete asynchronous RDMA update");
  });
}

void KVClientOp::EmbUpdateCached(
    const std::string& table,
    const base::RecTensor& keys,
    const base::RecTensor& grads,
    const framework::CacheUpdateActions& cache,
    bool local,
    float learning_rate) {
  framework::g_cache_aware_op.Update(keys.shape(0), cache, [&] {
    if (local)
      LocalUpdateFlat(table, keys, grads, learning_rate);
    else
      EmbUpdateWithLearningRate(table, keys, grads, learning_rate);
  });
}

void KVClientOp::EmbWriteCached(
    const base::RecTensor& keys,
    const base::RecTensor& values,
    const framework::CacheUpdateActions& cache,
    bool per_key) {
  EmbWrite(keys, values);
  if (per_key)
    framework::g_cache_aware_op.AfterUpdate(keys.shape(0), cache, true);
  else if (cache.enabled && cache.enabled())
    framework::CacheAwareOp::ClearNoThrow(cache.clear);
}

int KVClientOp::InitEmbeddingTableCached(
    const std::string& table_name,
    const EmbeddingTableConfig& config,
    const framework::CacheUpdateActions& cache) {
  const auto tag = InitEmbeddingTable(table_name, config);
  framework::CacheAwareOp::AfterReload(tag >= 0, cache);
  return tag;
}

bool KVClientOp::LoadCheckpointCached(
    const std::string& path,
    const std::string& metadata,
    const framework::CacheUpdateActions& cache) {
  const bool loaded = LoadCheckpoint(path, metadata);
  framework::CacheAwareOp::AfterReload(loaded, cache);
  return loaded;
}

int KVClientOp::InitEmbeddingTable(const std::string& table_name,
                                   const EmbeddingTableConfig& config) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    if (!GetHierKVLocalRuntime().InitEmbeddingTable(table_name, config)) {
      return -1;
    }
    return static_cast<int>(config.table_id);
  }
  if (ps_client_ == nullptr) {
    throw std::runtime_error("PS client is not initialized. Please call "
                             "KVClientOp::SetPSClient() first.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto start_time = std::chrono::high_resolution_clock::now();
#  endif
  int ret = ps_client_->InitEmbeddingTable(table_name, config);
#  ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  double start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  std::string op_latency_key =
      "InitEmbeddingTable|" + std::to_string(static_cast<uint64_t>(start_us));
  // report(table_name, key, metric_name, value)
  report("op_latency",
         op_latency_key.c_str(),
         "recstore_us",
         static_cast<double>(duration));
#  endif
  return ret;
}

void KVClientOp::EmbWrite(const RecTensor& keys, const RecTensor& values) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    GetHierKVLocalRuntime().Write(keys, values);
    return;
  }
  if (ps_client_ == nullptr) {
    throw std::runtime_error("PS client is not initialized. Please call "
                             "KVClientOp::SetPSClient() first.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto start_time = std::chrono::high_resolution_clock::now();
#  endif

  validate_keys(keys);
  validate_embeddings(values, "Values");

  const int64_t L          = keys.shape(0);
  const auto& values_shape = values.shape();
  if (values.shape(0) != L) {
    throw std::invalid_argument(
        "Dimension mismatch: Keys has length " + std::to_string(L) +
        " but values has length " + std::to_string(values.shape(0)));
  }
  const int64_t D = values.shape(1);

  const uint64_t* keys_data = keys.data_as<uint64_t>();
  base::ConstArray<uint64_t> keys_array(keys_data, L);

  const int64_t total_values = L * D;
  if (values_shape[0] * values_shape[1] != total_values) {
    throw std::invalid_argument(
        "Values total elements mismatch: expected " +
        std::to_string(total_values) + ", but got " +
        std::to_string(values_shape[0] * values_shape[1]));
  }

  if (D <= 0) {
    throw std::invalid_argument(
        "Invalid embedding dimension D: " + std::to_string(D));
  }

  int ret = ps_client_->PutParameter(keys_array, values);
  if (!IsReadWriteSuccess(ps_client_, ret)) {
    throw std::runtime_error("Failed to write embeddings to PS client.");
  }

#  ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  double start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  std::string op_latency_key =
      "EmbWrite|" + std::to_string(static_cast<uint64_t>(start_us));
  report("op_latency",
         op_latency_key.c_str(),
         "recstore_us",
         static_cast<double>(duration));
#  endif
}

void KVClientOp::EmbInit(const base::RecTensor& keys,
                         const InitStrategy& strategy) {
  validate_keys(keys);
}

uint64_t
KVClientOp::EmbPrefetch(const base::RecTensor& keys, const RecTensor& values) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    const int64_t embedding_dim = values.dim() == 2 ? values.shape(1) : 0;
    return GetHierKVLocalRuntime().Prefetch(keys, embedding_dim);
  }
  const uint64_t* keys_data = keys.data_as<uint64_t>();
  int64_t L                 = keys.shape(0);
  base::ConstArray<uint64_t> keys_array(keys_data, L);
  return ps_client_->PrefetchParameter(keys_array);
}

bool KVClientOp::IsPrefetchDone(uint64_t prefetch_id) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    return GetHierKVLocalRuntime().IsPrefetchDone(prefetch_id);
  }
  return ps_client_->IsPrefetchDone(prefetch_id);
}

void KVClientOp::WaitForPrefetch(uint64_t prefetch_id) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    GetHierKVLocalRuntime().WaitForPrefetch(prefetch_id);
    return;
  }
  ps_client_->WaitForPrefetch(prefetch_id);
}

void KVClientOp::GetPretchResult(uint64_t prefetch_id, RecTensor& values) {
  if (IsHierKVBackendName(ps_backend_name_)) {
    GetHierKVLocalRuntime().ConsumePrefetch(prefetch_id, values);
    return;
  }
  if (!ps_client_->GetPrefetchResult(prefetch_id, values)) {
    throw std::runtime_error("Failed to get prefetch result from PS client.");
  }
}

bool KVClientOp::IsWriteDone(uint64_t write_id) {
  // return ps_client_->IsWriteDone(write_id);
  throw std::runtime_error("Not impl");
}

namespace testing {} // namespace testing

} // namespace recstore

#else

#  include "common/op_mock.cc"

#endif // USE_FAKE_KVCLIENT
