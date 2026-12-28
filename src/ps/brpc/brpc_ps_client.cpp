#include "brpc_ps_client.h"

#include <brpc/channel.h>
#include <fmt/format.h>
#include <gflags/gflags.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <future>
#include <string>
#include <vector>

#include <google/protobuf/arena.h>

#include "base/array.h"
#include "base/factory.h"
#include "base/flatc.h"
#include "base/log.h"
#include "base/timer.h"
#include "ps/base/parameters.h"
#include "ps_brpc.pb.h"

#ifdef ENABLE_PERF_REPORT
#  include <chrono>
#  include "base/report/report_client.h"
#endif

using recstoreps_brpc::CommandRequest;
using recstoreps_brpc::CommandResponse;
using recstoreps_brpc::GetParameterRequest;
using recstoreps_brpc::GetParameterResponse;
using recstoreps_brpc::InitEmbeddingTableRequest;
using recstoreps_brpc::InitEmbeddingTableResponse;
using recstoreps_brpc::PSCommand;
using recstoreps_brpc::PutParameterRequest;
using recstoreps_brpc::PutParameterResponse;
using recstoreps_brpc::UpdateParameterRequest;
using recstoreps_brpc::UpdateParameterResponse;

namespace {

const ParameterCompressReader* ExtractGetResponseReader(
    const brpc::Controller& cntl,
    const GetParameterResponse& response,
    std::string* payload_storage,
    int* payload_size) {
  if (!cntl.response_attachment().empty()) {
    const auto& attachment = cntl.response_attachment();
    if (attachment.backing_block_num() == 1) {
      const auto block = attachment.backing_block(0);
      *payload_size    = static_cast<int>(block.size());
      return reinterpret_cast<const ParameterCompressReader*>(block.data());
    }
    payload_storage->clear();
    attachment.copy_to(payload_storage);
    *payload_size = payload_storage->size();
    return reinterpret_cast<const ParameterCompressReader*>(
        payload_storage->data());
  }

  *payload_size = response.parameter_value().size();
  return reinterpret_cast<const ParameterCompressReader*>(
      response.parameter_value().data());
}

} // namespace

DEFINE_int32(brpc_timeout_ms, 5000, "brpc request timeout in milliseconds");
DEFINE_int32(brpc_max_retry, 3, "brpc max retry times");
DEFINE_bool(parameter_client_random_init_brpc, false, "");
DEFINE_bool(brpc_ps_use_rdma,
            false,
            "Use RDMA transport for the brpc PS channel (requires brpc built "
            "with WITH_RDMA=ON).");

namespace {

// The brpc PS client is loaded as a shared library from Python and never calls
// gflags::ParseCommandLineFlags, so RDMA options are configured from env vars
// (consistent with the RECSTORE_RDMA_* convention used by the raw-verbs path).
//   RECSTORE_BRPC_USE_RDMA=1        -> enable RDMA transport
//   RECSTORE_BRPC_RDMA_DEVICE=mlx5_0 -> select the HCA (maps to brpc
//   -rdma_device) RECSTORE_BRPC_TIMEOUT_MS=60000   -> request timeout (maps to
//   -brpc_timeout_ms)
bool ResolveBrpcUseRdmaFromEnv(bool fallback) {
  const char* value = std::getenv("RECSTORE_BRPC_USE_RDMA");
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  return std::string(value) != "0";
}

void ApplyBrpcRdmaDeviceFromEnv() {
  const char* dev = std::getenv("RECSTORE_BRPC_RDMA_DEVICE");
  if (dev != nullptr && *dev != '\0') {
    google::SetCommandLineOption("rdma_device", dev);
  }
}

int BrpcTimeoutMsFromEnv(int fallback) {
  const char* ms = std::getenv("RECSTORE_BRPC_TIMEOUT_MS");
  if (ms == nullptr || *ms == '\0') {
    return fallback;
  }
  try {
    return std::stoi(ms);
  } catch (...) {
    return fallback;
  }
}

} // namespace

// New constructor that takes JSON config
BRPCParameterClient::BRPCParameterClient(json config) {
  host_  = config.value("host", "localhost");
  port_  = config.value("port", 15000);
  shard_ = config.value("shard", 0);
  timeout_ms_ =
      BrpcTimeoutMsFromEnv(config.value("timeout_ms", FLAGS_brpc_timeout_ms));
  max_retry_ = config.value("max_retry", FLAGS_brpc_max_retry);

  Initialize();

  // Initialize bRPC channel
  channel_ = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms    = timeout_ms_;
  options.max_retry     = max_retry_;
  bool use_rdma_enabled = ResolveBrpcUseRdmaFromEnv(
      config.value("use_rdma", FLAGS_brpc_ps_use_rdma));
  if (use_rdma_enabled) {
    ApplyBrpcRdmaDeviceFromEnv();
  }
#if BRPC_WITH_RDMA
  options.use_rdma = use_rdma_enabled;
#endif

  std::string server_addr = fmt::format("{}:{}", host_, port_);
  if (channel_->Init(server_addr.c_str(), &options) != 0) {
    LOG(ERROR) << "Failed to initialize bRPC channel to " << server_addr;
  } else {
    LOG(INFO) << "Initialized bRPC PS Client Shard " << shard_ << " at "
              << server_addr << " (use_rdma=" << use_rdma_enabled << ")";
  }
}

// Legacy constructor for backward compatibility
BRPCParameterClient::BRPCParameterClient(
    const std::string& host, int port, int shard)
    : host_(host),
      port_(port),
      shard_(shard),
      timeout_ms_(BrpcTimeoutMsFromEnv(FLAGS_brpc_timeout_ms)),
      max_retry_(FLAGS_brpc_max_retry) {
  Initialize();

  channel_ = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms    = timeout_ms_;
  options.max_retry     = max_retry_;
  bool use_rdma_enabled = ResolveBrpcUseRdmaFromEnv(FLAGS_brpc_ps_use_rdma);
  if (use_rdma_enabled) {
    ApplyBrpcRdmaDeviceFromEnv();
  }
#if BRPC_WITH_RDMA
  options.use_rdma = use_rdma_enabled;
#endif

  std::string server_addr = fmt::format("{}:{}", host, port);
  if (channel_->Init(server_addr.c_str(), &options) != 0) {
    LOG(ERROR) << "Failed to initialize bRPC channel to " << server_addr;
  } else {
    LOG(INFO) << "Initialized bRPC PS Client Shard " << shard_ << " at "
              << server_addr << " (use_rdma=" << use_rdma_enabled << ")";
  }
}

bool BRPCParameterClient::Initialize() { return true; }

int BRPCParameterClient::GetParameter(const base::ConstArray<uint64_t>& keys,
                                      base::RecTensor& values) {
  if (!recstore::IsFloatEmbeddingValues(
          values, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  if (keys.Size() == 0) {
    return 0;
  }
  return GetParameterImpl(
      keys, values.data_as<float>(), values.shape(1), nullptr);
}

bool BRPCParameterClient::GetParameterFlatWithFound(
    const base::ConstArray<uint64_t>& keys,
    float* values,
    uint8_t* found,
    int64_t num_rows,
    int64_t embedding_dim) {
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
  return GetParameterImpl(keys, values, embedding_dim, found) == 0;
}

int BRPCParameterClient::GetParameterImpl(
    const base::ConstArray<uint64_t>& keys,
    float* dst,
    int64_t embedding_dim,
    uint8_t* found) {
#ifdef ENABLE_PERF_REPORT
  auto start_time = std::chrono::high_resolution_clock::now();
#endif

  const int64_t D = embedding_dim;
  std::memset(dst, 0, keys.Size() * static_cast<size_t>(D) * sizeof(float));

  if (FLAGS_parameter_client_random_init_brpc) {
    std::fill(dst, dst + keys.Size() * static_cast<size_t>(D), 0.1f);
    if (found != nullptr) {
      std::fill(found, found + keys.Size(), static_cast<uint8_t>(1));
    }
    return 0;
  }

  int request_num =
      (keys.Size() + MAX_PARAMETER_BATCH_BRPC - 1) / MAX_PARAMETER_BATCH_BRPC;
  google::protobuf::Arena arena;
  std::vector<GetParameterRequest*> requests(request_num);
  std::vector<GetParameterResponse*> responses(request_num);
  for (int i = 0; i < request_num; ++i) {
    requests[i] = google::protobuf::Arena::Create<GetParameterRequest>(&arena);
    responses[i] =
        google::protobuf::Arena::Create<GetParameterResponse>(&arena);
  }
  std::vector<brpc::Controller> controllers(request_num);
  std::vector<int> key_sizes;

  recstoreps_brpc::ParameterService_Stub stub(channel_.get());

#ifdef ENABLE_PERF_REPORT
  auto wait_start_time = std::chrono::high_resolution_clock::now();
#endif

  // Send async RPC requests
  for (int start = 0, index = 0; start < keys.Size();
       start += MAX_PARAMETER_BATCH_BRPC, ++index) {
    int key_size =
        std::min((int)(keys.Size() - start), MAX_PARAMETER_BATCH_BRPC);
    key_sizes.push_back(key_size);

    controllers[index].request_attachment().append(
        reinterpret_cast<const char*>(&keys[start]),
        sizeof(uint64_t) * key_size);

    google::protobuf::Closure* done = brpc::NewCallback([]() { /* no-op */ });
    stub.GetParameter(
        &controllers[index], requests[index], responses[index], done);
  }

  // Wait for all RPCs to complete before the stack arena and controllers go
  // away. The first failure is reported, but every other in-flight call still
  // has to be joined.
  int result = 0;
  for (int i = 0; i < request_num; ++i) {
    brpc::Join(controllers[i].call_id());
    if (controllers[i].Failed() && result == 0) {
      LOG(ERROR) << "bRPC GetParameter failed: " << controllers[i].ErrorText();
      result = -1;
    }
  }
  if (result != 0) {
    return result;
  }

#ifdef ENABLE_PERF_REPORT
  auto wait_end_time = std::chrono::high_resolution_clock::now();
  auto wait_duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          wait_end_time - wait_start_time)
          .count();
  double wait_start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          wait_start_time.time_since_epoch())
          .count();
  std::string wait_label =
      "brpc_client::RPC_Call_And_Wait_Shard" + std::to_string(shard_);
  FlameGraphData wait_fg = {
      wait_label,
      wait_start_us,
      2, // level
      static_cast<double>(wait_duration),
      static_cast<double>(wait_duration)};
  std::string unique_id =
      "embread_debug|" + std::to_string(static_cast<uint64_t>(wait_start_us));
  report_flame_graph("emb_read_flame_map", unique_id.c_str(), wait_fg);

  double start_us_for_rpc =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  std::string report_id_for_rpc =
      "brpc_client::GetParameter_Vec|" +
      std::to_string(static_cast<uint64_t>(start_us_for_rpc));

  report("embread_stages",
         report_id_for_rpc.c_str(),
         "rpc_duration_us",
         static_cast<double>(wait_duration));

  auto deserialize_start_time = std::chrono::high_resolution_clock::now();
#endif

  // Parse responses
  std::string payload_storage;
  size_t row_offset = 0;
  for (int i = 0; i < responses.size(); ++i) {
    auto* response   = responses[i];
    int key_size     = key_sizes[i];
    int payload_size = 0;
    auto parameters  = ExtractGetResponseReader(
        controllers[i], *response, &payload_storage, &payload_size);

    if (payload_size == 0 || parameters == nullptr) {
      if (key_size > 0) {
        LOG(ERROR) << "GetParameter received empty payload for " << key_size
                   << " keys";
        return -1;
      }
      row_offset += static_cast<size_t>(key_size);
      continue;
    }
    if (!parameters->Valid(payload_size)) {
      LOG(ERROR) << "GetParameter invalid payload: " << payload_size;
      return -1;
    }

    if (parameters->size == 0) {
      row_offset += static_cast<size_t>(key_size);
      continue;
    }
    if (unlikely(parameters->size != key_size)) {
      LOG(ERROR) << "GetParameter error: " << parameters->size << " vs "
                 << key_size;
      return -1;
    }

    CopyCompressItemsToFlat(parameters, dst, D, row_offset, found);
    row_offset += static_cast<size_t>(key_size);
  }

#ifdef ENABLE_PERF_REPORT
  auto deserialize_end_time = std::chrono::high_resolution_clock::now();
  auto deserialize_duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          deserialize_end_time - deserialize_start_time)
          .count();
  double deserialize_start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          deserialize_start_time.time_since_epoch())
          .count();
  std::string des_label =
      "brpc_client::Deserialize_Shard" + std::to_string(shard_);
  FlameGraphData des_fg = {
      des_label,
      deserialize_start_us,
      2, // level
      static_cast<double>(deserialize_duration),
      static_cast<double>(deserialize_duration)};
  std::string des_unique_id =
      "embread_debug|" +
      std::to_string(static_cast<uint64_t>(deserialize_start_us));
  report_flame_graph("emb_read_flame_map", des_unique_id.c_str(), des_fg);

  double start_us_for_des =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  std::string report_id_for_des =
      "brpc_client::GetParameter_Vec|" +
      std::to_string(static_cast<uint64_t>(start_us_for_des));
  report("embread_stages",
         report_id_for_des.c_str(),
         "deserialize_duration_us",
         static_cast<double>(deserialize_duration));
#endif

#ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  report("ps_client_latency",
         "GetParameter",
         "latency_us",
         static_cast<double>(duration));

  double start_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          start_time.time_since_epoch())
          .count();
  FlameGraphData fg_data = {
      "brpc_client::GetParameter_Vec",
      start_us,
      1, // level
      static_cast<double>(duration),
      static_cast<double>(duration)};

  std::string report_id = "brpc_client::GetParameter_Vec|" +
                          std::to_string(static_cast<uint64_t>(start_us));

  report("embread_stages",
         report_id.c_str(),
         "duration_us",
         static_cast<double>(duration));

  report("embread_stages",
         report_id.c_str(),
         "request_size",
         static_cast<double>(keys.Size()));

  std::string final_unique_id =
      "embread_debug|" + std::to_string(static_cast<uint64_t>(start_us));
  report_flame_graph("emb_read_flame_map", final_unique_id.c_str(), fg_data);
#endif

  return 0;
}

static void OnPrefetchDone(std::shared_ptr<BrpcPrefetchBatch>* batch_holder) {
  (*batch_holder)->completed_count_.fetch_add(1, std::memory_order_release);
  delete batch_holder;
}

BRPCParameterClient::~BRPCParameterClient() {
  std::unordered_map<uint64_t, std::shared_ptr<BrpcPrefetchBatch>> batches;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    batches.swap(prefetch_batches_);
  }
  for (auto& kv : batches) {
    auto& pb = kv.second;
    if (!pb) {
      continue;
    }
    for (int i = 0; i < pb->batch_size_; ++i) {
      if (pb->controllers_[i]) {
        brpc::StartCancel(pb->controllers_[i]->call_id());
      }
    }
    for (int i = 0; i < pb->batch_size_; ++i) {
      if (pb->controllers_[i]) {
        brpc::Join(pb->controllers_[i]->call_id());
      }
    }
  }
}

uint64_t
BRPCParameterClient::PrefetchParameter(const base::ConstArray<uint64_t>& keys) {
  int request_num =
      (keys.Size() + MAX_PARAMETER_BATCH_BRPC - 1) / MAX_PARAMETER_BATCH_BRPC;

  auto pb = std::make_shared<BrpcPrefetchBatch>(request_num);
  for (int start = 0, index = 0; start < keys.Size();
       start += MAX_PARAMETER_BATCH_BRPC, ++index) {
    int key_size =
        std::min((int)(keys.Size() - start), MAX_PARAMETER_BATCH_BRPC);
    pb->key_sizes_[index]   = key_size;
    pb->controllers_[index] = std::make_unique<brpc::Controller>();
    pb->controllers_[index]->request_attachment().append(
        reinterpret_cast<const char*>(&keys[start]),
        sizeof(uint64_t) * key_size);
  }

  uint64_t prefetch_id = 0;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    prefetch_id = next_prefetch_id_++;
    prefetch_batches_.emplace(prefetch_id, pb);
  }

  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  for (int index = 0; index < request_num; ++index) {
    GetParameterRequest request;
    auto* holder = new std::shared_ptr<BrpcPrefetchBatch>(pb);
    google::protobuf::Closure* done = brpc::NewCallback(OnPrefetchDone, holder);
    stub.GetParameter(
        pb->controllers_[index].get(), &request, &pb->responses_[index], done);
  }

  return prefetch_id;
}

bool BRPCParameterClient::IsPrefetchDone(uint64_t prefetch_id) {
  std::shared_ptr<BrpcPrefetchBatch> pb;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    auto it = prefetch_batches_.find(prefetch_id);
    if (it == prefetch_batches_.end()) {
      LOG(ERROR) << "Invalid prefetch_id: " << prefetch_id;
      return false;
    }
    pb = it->second;
  }

  return pb->completed_count_.load(std::memory_order_acquire) ==
         pb->batch_size_;
}

void BRPCParameterClient::WaitForPrefetch(uint64_t prefetch_id) {
  std::shared_ptr<BrpcPrefetchBatch> pb;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    auto it = prefetch_batches_.find(prefetch_id);
    if (it == prefetch_batches_.end()) {
      LOG(ERROR) << "Invalid prefetch_id: " << prefetch_id;
      return;
    }
    pb = it->second;
  }
  for (int i = 0; i < pb->batch_size_; ++i) {
    if (pb->controllers_[i]) {
      brpc::Join(pb->controllers_[i]->call_id());
    }
  }
  pb->completed_count_.store(pb->batch_size_, std::memory_order_release);
}

bool BRPCParameterClient::GetPrefetchResult(uint64_t prefetch_id,
                                            base::RecTensor& values) {
  WaitForPrefetch(prefetch_id);

  std::shared_ptr<BrpcPrefetchBatch> pb;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    auto it = prefetch_batches_.find(prefetch_id);
    if (it == prefetch_batches_.end()) {
      LOG(ERROR) << "Invalid prefetch_id: " << prefetch_id;
      return false;
    }
    pb = std::move(it->second);
    prefetch_batches_.erase(it);
  }

  int request_num = pb->batch_size_;

  int keys_size = 0;
  for (const auto& size : pb->key_sizes_) {
    keys_size += size;
  }
  const bool discard = values.data() == nullptr && values.dim() == 0;
  if (!discard && !recstore::EnsureEmbeddingOutput(
                      values, static_cast<int64_t>(keys_size))) {
    return false;
  }
  const int64_t D = discard ? 0 : values.shape(1);
  float* dst      = discard ? nullptr : values.data_as<float>();
  if (!discard && dst != nullptr && keys_size > 0) {
    std::memset(dst,
                0,
                static_cast<size_t>(keys_size) * static_cast<size_t>(D) *
                    sizeof(float));
  }
  size_t row_offset = 0;

  for (int i = 0; i < request_num; ++i) {
    if (pb->controllers_[i]->Failed()) {
      LOG(ERROR) << "Prefetch request failed: "
                 << pb->controllers_[i]->ErrorText();
      return false;
    }

    auto& response = pb->responses_[i];
    int key_size   = pb->key_sizes_[i];
    std::string payload_storage;
    int payload_size = 0;
    auto parameters  = ExtractGetResponseReader(
        *pb->controllers_[i], response, &payload_storage, &payload_size);

    if (payload_size == 0 || parameters == nullptr) {
      if (key_size > 0) {
        LOG(ERROR) << "GetPrefetchResult received empty payload for "
                   << key_size << " keys";
        return false;
      }
      row_offset += static_cast<size_t>(key_size);
      continue;
    }
    if (!parameters->Valid(payload_size)) {
      LOG(ERROR) << "Prefetch invalid payload: " << payload_size;
      return false;
    }

    if (parameters->size == 0) {
      row_offset += static_cast<size_t>(key_size);
      continue;
    }
    if (unlikely(parameters->size != key_size)) {
      LOG(ERROR) << "GetParameter error: " << parameters->size << " vs "
                 << key_size;
      return false;
    }

    if (!discard) {
      CopyCompressItemsToFlat(parameters, dst, D, row_offset);
      row_offset += static_cast<size_t>(key_size);
    }
  }

  return true;
}

bool BRPCParameterClient::ClearPS() {
  CommandRequest request;
  CommandResponse response;
  request.set_command(PSCommand::CLEAR_PS);

  brpc::Controller cntl;
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.Command(&cntl, &request, &response, nullptr);

  if (cntl.Failed()) {
    LOG(ERROR) << "bRPC Command failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool BRPCParameterClient::LoadFakeData(int64_t data) {
  CommandRequest request;
  CommandResponse response;
  request.set_command(PSCommand::LOAD_FAKE_DATA);
  request.add_arg1(&data, sizeof(int64_t));

  brpc::Controller cntl;
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.Command(&cntl, &request, &response, nullptr);

  if (cntl.Failed()) {
    LOG(ERROR) << "bRPC LoadFakeData failed: " << cntl.ErrorText();
    return false;
  }
  if (response.reply().size() != static_cast<size_t>(data)) {
    LOG(ERROR) << "bRPC LoadFakeData reply size mismatch: expected " << data
               << ", got " << response.reply().size();
    return false;
  }
  return true;
}

bool BRPCParameterClient::DumpFakeData(int64_t n) {
  CommandRequest request;
  CommandResponse response;
  request.set_command(PSCommand::DUMP_FAKE_DATA);
  request.add_arg1(&n, sizeof(int64_t));

  brpc::Controller cntl;
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.Command(&cntl, &request, &response, nullptr);

  if (cntl.Failed()) {
    LOG(ERROR) << "bRPC DumpFakeData failed: " << cntl.ErrorText();
    return false;
  }
  if (response.reply() != "ok") {
    LOG(ERROR) << "bRPC DumpFakeData unexpected reply: " << response.reply();
    return false;
  }
  return true;
}

bool BRPCParameterClient::LoadCkpt(
    const std::vector<std::string>& model_config_path,
    const std::vector<std::string>& emb_file_path) {
  CommandRequest request;
  CommandResponse response;
  request.set_command(PSCommand::RELOAD_PS);

  for (auto& each : model_config_path) {
    request.add_arg1(each);
  }
  for (auto& each : emb_file_path) {
    request.add_arg2(each);
  }

  brpc::Controller cntl;
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.Command(&cntl, &request, &response, nullptr);

  if (cntl.Failed()) {
    LOG(ERROR) << "bRPC LoadCkpt failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool BRPCParameterClient::SaveCheckpoint(const std::string& path,
                                         const std::string& metadata) {
  return Checkpoint(path, metadata, true);
}

bool BRPCParameterClient::LoadCheckpoint(const std::string& path,
                                         const std::string& metadata) {
  return Checkpoint(path, metadata, false);
}

bool BRPCParameterClient::Checkpoint(
    const std::string& path, const std::string& metadata, bool save) {
  if (path.empty() || metadata.empty()) {
    LOG(ERROR) << "Checkpoint path and metadata must be non-empty";
    return false;
  }
  CommandRequest request;
  CommandResponse response;
  request.set_command(
      save ? PSCommand::SAVE_CHECKPOINT : PSCommand::LOAD_CHECKPOINT);
  request.add_arg1(path);
  request.add_arg2(metadata);

  brpc::Controller cntl;
  // A full dump of a large table takes far longer than the default 5s RPC
  // budget; mirror the gRPC client's 600s checkpoint deadline.
  cntl.set_timeout_ms(600000);
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.Command(&cntl, &request, &response, nullptr);

  if (cntl.Failed()) {
    LOG(ERROR) << "bRPC checkpoint " << (save ? "save" : "load")
               << " failed: " << cntl.ErrorText();
    return false;
  }
  if (response.reply() != "ok") {
    LOG(ERROR) << "bRPC checkpoint unexpected reply: " << response.reply();
    return false;
  }
  return true;
}

bool BRPCParameterClient::PutParameter(const std::vector<uint64_t>& keys,
                                       const base::RecTensor& values) {
#ifdef ENABLE_PERF_REPORT
  auto start_time = std::chrono::high_resolution_clock::now();
#endif
  if (!recstore::IsFloatEmbeddingValues(
          values, static_cast<int64_t>(keys.size()))) {
    return false;
  }
  const int64_t D  = keys.empty() ? 0 : values.shape(1);
  const float* src = keys.empty() ? nullptr : values.data_as<float>();

  recstoreps_brpc::ParameterService_Stub stub(channel_.get());

  for (int start = 0, index = 0; start < keys.size();
       start += MAX_PARAMETER_BATCH_BRPC, ++index) {
    int key_size =
        std::min((int)(keys.size() - start), MAX_PARAMETER_BATCH_BRPC);

    PutParameterRequest request;
    PutParameterResponse response;
    ParameterCompressor compressor;
    CompressEmbeddingRows(
        &compressor, keys.data() + start, src + start * D, key_size, D);

    brpc::Controller cntl;
    compressor.AppendToIOBuf(&cntl.request_attachment());
    stub.PutParameter(&cntl, &request, &response, nullptr);

    if (cntl.Failed()) {
      LOG(ERROR) << "bRPC PutParameter failed: " << cntl.ErrorText();
      return false;
    }
  }

#ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  report("ps_client_latency",
         "PutParameter",
         "latency_us",
         static_cast<double>(duration));
#endif

  return true;
}

int BRPCParameterClient::PutParameter(const base::ConstArray<uint64_t>& keys,
                                      const base::RecTensor& values) {
  std::vector<uint64_t> key_vec(keys.Data(), keys.Data() + keys.Size());
  bool success = PutParameter(key_vec, values);
  return success ? 0 : -1;
}

void BRPCParameterClient::Command(recstore::PSCommand command) {
  switch (command) {
  case recstore::PSCommand::CLEAR_PS:
    ClearPS();
    break;
  case recstore::PSCommand::RELOAD_PS:
    LOG(WARNING) << "RELOAD_PS command requires additional parameters";
    break;
  case recstore::PSCommand::LOAD_FAKE_DATA: {
    int64_t fake_data = 1000;
    LoadFakeData(fake_data);
  } break;
  case recstore::PSCommand::DUMP_FAKE_DATA: {
    DumpFakeData(4096);
  } break;
  case recstore::PSCommand::SAVE_CHECKPOINT:
  case recstore::PSCommand::LOAD_CHECKPOINT:
    LOG(ERROR) << "bRPC backend does not support checkpoint commands";
    break;
  default:
    LOG(ERROR) << "Unknown PS command: " << static_cast<int>(command);
    break;
  }
}

int BRPCParameterClient::UpdateParameter(
    const std::string& table_name,
    const base::ConstArray<uint64_t>& keys,
    const base::RecTensor& grads,
    float learning_rate) {
#ifdef ENABLE_PERF_REPORT
  auto start_time         = std::chrono::high_resolution_clock::now();
  const uint64_t trace_id = recstore::g_trace_id;
#endif
  if (!recstore::IsFloatEmbeddingValues(
          grads, static_cast<int64_t>(keys.Size()))) {
    LOG(ERROR) << "UpdateParameter keys/grads size mismatch: " << keys.Size();
    return -1;
  }

  ParameterCompressor compressor;
  if (keys.Size() > 0) {
    CompressEmbeddingRows(
        &compressor,
        keys.Data(),
        grads.data_as<float>(),
        keys.Size(),
        grads.shape(1));
  }
#ifdef ENABLE_PERF_REPORT
  auto serialize_done_time = std::chrono::high_resolution_clock::now();
#endif
  if (keys.Size() == 0) {
    LOG(WARNING) << "UpdateParameter no gradients to send";
    return 0;
  }

  UpdateParameterRequest request;
  UpdateParameterResponse response;
  request.set_table_name(table_name);
  request.set_learning_rate(learning_rate);

  brpc::Controller cntl;
  // Gradient updates are non-idempotent; disable automatic channel retries.
  cntl.set_max_retry(0);
#ifdef ENABLE_PERF_REPORT
  if (trace_id != 0) {
    cntl.http_request().SetHeader(
        "x-recstore-trace-id", std::to_string(trace_id));
  }
  auto rpc_start_time = std::chrono::high_resolution_clock::now();
#endif
  compressor.AppendToIOBuf(&cntl.request_attachment());
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.UpdateParameter(&cntl, &request, &response, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "UpdateParameter RPC failed: " << cntl.ErrorText();
    return -1;
  }

#ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  auto serialize_duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          serialize_done_time - start_time)
          .count();
  auto rpc_duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - rpc_start_time)
          .count();
  report("ps_client_latency",
         "UpdateParameter",
         "latency_us",
         static_cast<double>(duration));

  const uint64_t effective_trace_id =
      trace_id == 0
          ? static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    start_time.time_since_epoch())
                    .count())
          : trace_id;
  std::string stage_id =
      "brpc_client::EmbUpdate|" + std::to_string(effective_trace_id);
  report("embupdate_stages",
         stage_id.c_str(),
         "client_serialize_us",
         static_cast<double>(serialize_duration));
  report("embupdate_stages",
         stage_id.c_str(),
         "client_rpc_us",
         static_cast<double>(rpc_duration));
  report("embupdate_stages",
         stage_id.c_str(),
         "client_total_us",
         static_cast<double>(duration));
  report("embupdate_stages",
         stage_id.c_str(),
         "client_request_size",
         static_cast<double>(keys.Size()));
#endif

  return response.success() ? 0 : -1;
}

int BRPCParameterClient::InitEmbeddingTable(
    const std::string& table_name,
    const recstore::EmbeddingTableConfig& config) {
#ifdef ENABLE_PERF_REPORT
  auto start_time = std::chrono::high_resolution_clock::now();
#endif

  InitEmbeddingTableRequest request;
  InitEmbeddingTableResponse response;
  request.set_table_name(table_name);
  request.set_config_payload(config.Serialize());

  brpc::Controller cntl;
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.InitEmbeddingTable(&cntl, &request, &response, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "InitEmbeddingTable RPC failed: " << cntl.ErrorText();
    return -1;
  }

#ifdef ENABLE_PERF_REPORT
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time)
          .count();
  report("ps_client_latency",
         "InitEmbeddingTable",
         "latency_us",
         static_cast<double>(duration));
#endif

  return response.success() ? response.tag() : -1;
}

size_t BRPCParameterClient::SparseGradientCommitPayloadLimit() const {
  return recstore::kSparseGradientCommitPayloadLimit;
}

int64_t BRPCParameterClient::ExchangeSparseGradientCommit(
    const std::string& table, const std::string& payload) {
  recstoreps_brpc::SparseGradientCommitRequest request;
  recstoreps_brpc::SparseGradientCommitResponse response;
  request.set_table_name(table);
  request.set_payload(payload);
  brpc::Controller controller;
  recstoreps_brpc::ParameterService_Stub stub(channel_.get());
  stub.SparseGradientCommit(&controller, &request, &response, nullptr);
  if (controller.Failed() || !response.error().empty()) {
    throw std::runtime_error(
        "SparseGradientCommit: " +
        (controller.Failed() ? controller.ErrorText() : response.error()));
  }
  return response.committed_step();
}
