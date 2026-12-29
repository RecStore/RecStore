#include "ps/rdma/petps_client.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

#include <folly/portability/GFlags.h>

#include "base/config.h"
#include "ps/rdma/control_plane.h"
#include "ps/rdma/rdma_deployment.h"
#include "ps/rdma/rdma_common.h"
#include "ps/rdma/rc_options.h"

DECLARE_int32(global_id);
DECLARE_int32(num_server_processes);
DECLARE_int32(num_client_processes);
DECLARE_int32(value_size);
DECLARE_int32(max_kv_num_per_request);
DEFINE_string(rdma_get_response_mode,
              "direct_sg",
              "RDMA GET response mode: direct_sg or staging_copy");

namespace petps {
namespace {

using petps::Exchange;
using petps::NamespaceToken;
using petps::NowNs;

std::size_t
ComputeMaxGetKeysPerRpc(std::size_t value_size, bool with_found = false) {
  return GetKeysPerRpcByResponseBudget(
      value_size,
      static_cast<std::size_t>(FLAGS_rdma_rc_mtu_bytes),
      static_cast<std::size_t>(FLAGS_rdma_rc_target_response_mtu),
      with_found);
}

void FillBaseDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    std::size_t key_count,
    const RcClientQpView& view,
    std::uint32_t shard_id,
    std::uint32_t client_id,
    std::size_t value_size) {
  if (value_size == 0) {
    value_size = static_cast<std::size_t>(FLAGS_value_size);
  }
  *descriptor            = RequestDescriptor{};
  descriptor->seq        = seq;
  descriptor->shard_id   = shard_id;
  descriptor->client_id  = client_id;
  descriptor->qp_index   = static_cast<std::uint32_t>(view.qp_index);
  descriptor->key_count  = static_cast<std::uint32_t>(key_count);
  descriptor->value_size = static_cast<std::uint32_t>(value_size);
  descriptor->embedding_dim =
      static_cast<std::uint32_t>(value_size / sizeof(float));
  descriptor->payload_offset =
      static_cast<std::uint32_t>(Align64(sizeof(RequestDescriptor)));
  descriptor->client_response_addr =
      reinterpret_cast<std::uint64_t>(view.response_payload);
  descriptor->client_status_addr = reinterpret_cast<std::uint64_t>(view.status);
}

} // namespace

PetPSClient::PetPSClient(const std::string& host, int port, int shard)
    : PetPSClient(host, port, shard, -1) {}

PetPSClient::PetPSClient(
    const std::string& host, int port, int shard, int logical_client_id)
    : namespace_token_(NamespaceToken()),
      shard_(shard),
      explicit_client_id_(logical_client_id) {
  (void)host;
  (void)port;
}

PetPSClient::~PetPSClient() {
  // Stop and join the rebuild worker before transport_ is destroyed. A worker
  // blocked inside RebuildLane() must finish first; every other thread has
  // already stopped using this client by the time the destructor runs.
  {
    std::lock_guard<std::mutex> lock(rebuild_mu_);
    rebuild_stop_ = true;
  }
  rebuild_cv_.notify_all();
  if (rebuild_worker_.joinable()) {
    rebuild_worker_.join();
  }
}

void PetPSClient::Barrier(const std::string&, int) {}

void PetPSClient::InitializeTransport() {
  if (thread_initialized_) {
    return;
  }
  client_id_ =
      explicit_client_id_ >= 0
          ? explicit_client_id_
          : (FLAGS_rdma_rc_client_id_base >= 0
                 ? FLAGS_rdma_rc_client_id_base
                 : FLAGS_global_id - FLAGS_num_server_processes);
  if (client_id_ < 0) {
    throw std::runtime_error("invalid RC write logical client_id");
  }
  const int logical_num_clients =
      FLAGS_rdma_rc_num_logical_clients >= 0
          ? FLAGS_rdma_rc_num_logical_clients
          : FLAGS_num_client_processes;
  if (client_id_ >= logical_num_clients) {
    throw std::runtime_error("RC write logical client_id out of range");
  }
  config_.shard_id                 = shard_;
  config_.client_id                = client_id_;
  config_.num_clients              = logical_num_clients;
  config_.qps_per_client_per_shard = FLAGS_rdma_rc_qps_per_client_per_shard;
  config_.slots_per_qp             = FLAGS_rdma_rc_slots_per_qp;
  config_.request_slot_bytes =
      static_cast<std::size_t>(FLAGS_rdma_rc_request_slot_bytes);
  config_.response_slot_bytes =
      static_cast<std::size_t>(FLAGS_rdma_rc_response_slot_bytes);
  config_.control_plane_host       = FLAGS_rdma_control_plane_host;
  config_.control_plane_port       = FLAGS_rdma_control_plane_port;
  config_.control_plane_timeout_ms = FLAGS_rdma_control_plane_timeout_ms;
  config_.namespace_token          = namespace_token_;

  const char* configured_path = std::getenv("RECSTORE_CONFIG");
  const std::string config_path =
      configured_path != nullptr && *configured_path != '\0'
          ? std::string(configured_path)
          : base::ResolveRecStoreConfigPath().string();
  std::ifstream config_file(config_path);
  if (!config_file.is_open()) {
    throw std::runtime_error("cannot open RDMA client config: " + config_path);
  }
  nlohmann::json config_json;
  config_file >> config_json;
  const auto deployment =
      recstore::ParseResolvedRdmaDeploymentConfig(config_json);
  const auto& fabric  = recstore::LocalRdmaFabric(deployment, FLAGS_global_id);
  config_.node_id     = FLAGS_global_id;
  config_.num_servers = deployment.num_shards;
  config_.num_os_clients       = deployment.num_clients;
  config_.deployment_id        = deployment.deployment_id;
  config_.deployment_epoch     = deployment.epoch;
  config_.protocol_version     = deployment.protocol_version;
  config_.configuration_digest = deployment.configuration_digest;
  config_.fabric_digest        = deployment.fabric_digest;
  config_.fabric               = fabric;

  // The transport publishes and connects its QPs before WaitServer, and the
  // shard may have connected back to them by the time a retry happens. Keep
  // the transport alive across attempts: a fresh one would publish a different
  // QP number with the same generation, and the server's stale-lane check
  // reads an unchanged generation as "nothing to rebuild", leaving its QP
  // pointed at the closed peer. Only the local slot view is rebuilt on retry.
  if (transport_ == nullptr) {
    transport_ = std::make_unique<RcShardClientTransport>(config_);
  }
  // One control-plane client per shard client: the WaitServer handshake and
  // every slow-path health probe share one channel/stub instead of connecting
  // per probe.
  if (control_plane_ == nullptr) {
    control_plane_ =
        std::make_unique<RdmaControlPlaneClient>(RdmaControlPlaneEndpoint{
            config_.control_plane_host,
            config_.control_plane_port,
            config_.control_plane_timeout_ms,
            config_.deployment_id,
            config_.deployment_epoch,
            config_.protocol_version,
            config_.configuration_digest,
            config_.fabric_digest,
            config_.num_servers,
        });
  }
  control_plane_->WaitServer(shard_, config_.control_plane_timeout_ms);
  // Slot views are local pointers into the transport's lane region, so they
  // are cheap to rebuild and do not disturb the peer.
  std::vector<QpContext> qps(
      static_cast<std::size_t>(config_.qps_per_client_per_shard));
  for (int qp = 0; qp < config_.qps_per_client_per_shard; ++qp) {
    QpContext& context = qps[static_cast<std::size_t>(qp)];
    context.qp_index   = qp;
    context.slots.reserve(static_cast<std::size_t>(config_.slots_per_qp));
    for (int slot_in_qp = 0; slot_in_qp < config_.slots_per_qp; ++slot_in_qp) {
      context.slots.push_back(
          SlotContext{transport_->OpenSlot(qp, slot_in_qp), 1, false});
    }
  }
  qps_ = std::move(qps);
  // Idempotent: InitializeTransport() is retried after a WaitServer timeout,
  // and the worker must survive later attempts.
  if (FLAGS_rdma_lane_rebuild_enabled) {
    StartRebuildWorkerLocked();
  }
}

void PetPSClient::InitThread() {
  std::lock_guard<std::mutex> guard(mu_);
  InitializeTransport();
  thread_initialized_ = true;
}

std::size_t
PetPSClient::ResponseBufferBytes(std::size_t key_count, bool with_found) const {
  return FixedSlotResponseBytes(
      key_count, static_cast<std::size_t>(FLAGS_value_size), with_found);
}

void* PetPSClient::GetReceiveBuffer(size_t size) {
  std::lock_guard<std::mutex> guard(mu_);
  // Reuse an idle pooled buffer instead of allocating fresh heap memory every
  // batch. Fresh mmap'd pages must be faulted in (zero-filled) on first write,
  // which is the dominant cost on the RDMA submit critical path.
  while (!receive_buffer_free_.empty()) {
    const std::size_t idx = receive_buffer_free_.back();
    receive_buffer_free_.pop_back();
    auto& buf = receive_buffers_[idx];
    if (buf.size() >= size) {
      // Content is fully overwritten by the RPC completion before it is read,
      // so a reuse needs no zero-fill here.
      return buf.data();
    }
    const char* old_data = buf.data();
    buf.assign(size, 0);
    if (old_data != buf.data()) {
      receive_buffer_index_.erase(old_data);
      receive_buffer_index_.emplace(buf.data(), idx);
    }
    return buf.data();
  }
  receive_buffers_.emplace_back(size, 0);
  receive_buffer_index_.emplace(
      receive_buffers_.back().data(), receive_buffers_.size() - 1);
  return receive_buffers_.back().data();
}

void PetPSClient::ReturnGetReceiveBuffer(const float* buffer) {
  if (buffer == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> guard(mu_);
  const auto it =
      receive_buffer_index_.find(reinterpret_cast<const char*>(buffer));
  if (it != receive_buffer_index_.end()) {
    receive_buffer_free_.push_back(it->second);
  }
}

const float* PetPSClient::BorrowGetResultPayload(
    int rpc_id,
    std::size_t* key_count,
    std::size_t* response_bytes,
    std::int32_t* status_code) {
  PendingRpc pending;
  {
    std::lock_guard<std::mutex> guard(mu_);
    if (!PendingRpcLocked(rpc_id, &pending)) {
      return nullptr;
    }
  }
  if (pending.failed) {
    throw ShardUnreachableError(
        "shard " + std::to_string(shard_) + " unreachable: lane " +
        std::to_string(pending.qp_index) + " rebuilt during wait");
  }

  auto& slot                 = SlotAt(pending.qp_index, pending.slot_in_qp);
  const bool profile_enabled = FLAGS_rdma_rc_profile_interval_ms > 0;
  const std::uint64_t wait_start_ns = profile_enabled ? NowNs() : 0;
  const std::int32_t rc_status      = WaitForStatusWord(
      pending.qp_index, slot.view.status, pending.seq, pending.lane_epoch);
  if (profile_enabled) {
    profile_.wait_rpc_count.fetch_add(1, std::memory_order_relaxed);
    profile_.wait_status_ns.fetch_add(
        NowNs() - wait_start_ns, std::memory_order_relaxed);
  }

  const std::size_t actual_response_bytes = std::min<std::size_t>(
      slot.view.status->response_bytes, pending.response_bytes);
  if (key_count != nullptr) {
    *key_count = pending.key_count;
  }
  if (response_bytes != nullptr) {
    *response_bytes = actual_response_bytes;
  }
  if (status_code != nullptr) {
    *status_code = rc_status;
  }
  if (pending.recv_buffer != nullptr) {
    const std::size_t values_bytes =
        pending.response_bytes - pending.found_bytes;
    const int value_size =
        pending.key_count == 0
            ? FLAGS_value_size
            : static_cast<int>(values_bytes / pending.key_count);
    auto* user_status = FixedSlotStatusWord(
        pending.recv_buffer,
        pending.key_count,
        value_size,
        pending.found_bytes != 0);
    *user_status = rc_status;
  }
  MaybeReportProfile();
  return reinterpret_cast<const float*>(slot.view.response_payload);
}

bool PetPSClient::HasAvailableSlots(std::size_t required) const {
  std::lock_guard<std::mutex> guard(mu_);
  std::size_t available = 0;
  for (const auto& qp : qps_) {
    // Drain old GETs before an acquire can rebuild a lane and invalidate them.
    if (qp.dead.load(std::memory_order_relaxed) ||
        qp.dirty.load(std::memory_order_acquire) ||
        qp.rebuilding.load(std::memory_order_acquire)) {
      return false;
    }
    for (const auto& slot : qp.slots) {
      if (!slot.busy) {
        ++available;
      }
    }
  }
  return available >= required;
}

PetPSClient::SlotHandle PetPSClient::AcquireIdleSlot() {
  if (FLAGS_rdma_rc_profile_interval_ms > 0) {
    profile_.acquire_qp_count.fetch_add(1, std::memory_order_relaxed);
  }
  int usable_lanes   = 0;
  int dead_lanes     = 0;
  int degraded_lanes = 0;
  for (std::size_t off = 0; off < qps_.size(); ++off) {
    const auto qp_index =
        (static_cast<std::size_t>(client_id_) + off) % qps_.size();
    auto& qp = qps_[qp_index];
    if (qp.dead.load(std::memory_order_relaxed)) {
      ++dead_lanes;
      continue;
    }
    const bool qp_dirty = qp.dirty.load(std::memory_order_acquire);
    if (qp_dirty || qp.rebuilding.load(std::memory_order_acquire)) {
      // A degraded lane is rebuilt lazily, but the rebuild itself runs on the
      // worker thread so this acquire never holds mu_ across the bilateral
      // handshake. The cooldown keeps a sustained outage from burning the
      // budget on every acquire; a non-rebuildable lane stays retired. A lane
      // whose rebuild is in flight is skipped until the worker finishes.
      const auto now = std::chrono::steady_clock::now();
      if (qp_dirty && FLAGS_rdma_lane_rebuild_enabled &&
          qp.rebuildable.load(std::memory_order_relaxed) &&
          now >= qp.next_rebuild_at) {
        BeginLaneRebuildLocked(static_cast<int>(qp_index),
                               /*schedule_async=*/true);
      }
      ++degraded_lanes;
      continue;
    }
    ++usable_lanes;
    for (std::size_t slot_in_qp = 0; slot_in_qp < qp.slots.size();
         ++slot_in_qp) {
      if (!qp.slots[slot_in_qp].busy) {
        qp.slots[slot_in_qp].busy = true;
        return SlotHandle{
            static_cast<int>(qp_index),
            static_cast<int>(slot_in_qp),
        };
      }
    }
  }
  if (FLAGS_rdma_rc_profile_interval_ms > 0) {
    profile_.acquire_qp_failures.fetch_add(1, std::memory_order_relaxed);
  }
  if (usable_lanes == 0 && !qps_.empty()) {
    throw ShardUnreachableError(
        "shard " + std::to_string(shard_) + " unreachable: no usable lane (" +
        std::to_string(dead_lanes) + " dead, " +
        std::to_string(degraded_lanes) + " of " + std::to_string(qps_.size()) +
        " degraded)");
  }
  throw std::runtime_error("no idle RC write slot available");
}

void PetPSClient::MarkLaneDirty(
    int qp_index,
    const char* reason,
    const RdmaServerHealthSnapshot* snapshot,
    std::int64_t waited_ms,
    bool rebuildable) {
  auto& lane = qps_[static_cast<std::size_t>(qp_index)];
  // A lane can be marked dirty by more than one cause; a rebuildable cause must
  // not be masked by an earlier non-rebuildable one, so OR the flag in.
  const bool was_rebuildable = lane.rebuildable.load(std::memory_order_relaxed);
  lane.rebuildable.store(
      was_rebuildable || rebuildable, std::memory_order_relaxed);
  const bool already_dirty =
      lane.dirty.exchange(true, std::memory_order_relaxed);
  if (already_dirty) {
    return;
  }
  const std::string verdict =
      snapshot != nullptr && snapshot->known
          ? RdmaServerHealthToString(snapshot->health)
          : "unknown";
  LOG(WARNING) << "component=rdma_rc_client event=lane_dirty shard=" << shard_
               << " client_id=" << client_id_ << " lane=" << qp_index
               << " reason=" << reason << " verdict=" << verdict
               << " last_seen_age_ms="
               << (snapshot != nullptr ? snapshot->last_seen_age_ms : -1)
               << " waited_ms=" << waited_ms;
}

bool PetPSClient::BeginLaneRebuildLocked(int qp_index, bool schedule_async) {
  auto& lane = qps_[static_cast<std::size_t>(qp_index)];
  if (lane.dead.load(std::memory_order_relaxed)) {
    return false;
  }
  bool expected = false;
  if (!lane.rebuilding.compare_exchange_strong(expected, true)) {
    return false;
  }
  if (lane.rebuild_attempts >= FLAGS_rdma_lane_rebuild_max_attempts) {
    lane.dead.store(true, std::memory_order_relaxed);
    lane.rebuilding.store(false, std::memory_order_relaxed);
    LOG(WARNING) << "component=rdma_rc_client event=lane_rebuild_exhausted"
                 << " shard=" << shard_ << " client_id=" << client_id_
                 << " lane=" << qp_index
                 << " attempts=" << lane.rebuild_attempts;
    return false;
  }
  if (schedule_async) {
    const auto now = std::chrono::steady_clock::now();
    if (now < lane.next_rebuild_at) {
      lane.rebuilding.store(false, std::memory_order_relaxed);
      return false;
    }
    lane.next_rebuild_at =
        now + std::chrono::milliseconds(static_cast<std::int64_t>(
                  FLAGS_rdma_lane_rebuild_cooldown_ms));
  }
  ++lane.rebuild_attempts;
  if (schedule_async) {
    StartRebuildWorkerLocked();
    {
      std::lock_guard<std::mutex> lock(rebuild_mu_);
      if (rebuild_stop_.load(std::memory_order_relaxed)) {
        lane.rebuilding.store(false, std::memory_order_relaxed);
        return false;
      }
      rebuild_queue_.push_back(qp_index);
    }
    rebuild_cv_.notify_one();
    VLOG(1) << "component=rdma_rc_client event=lane_rebuild_scheduled"
            << " shard=" << shard_ << " client_id=" << client_id_
            << " lane=" << qp_index << " attempt=" << lane.rebuild_attempts;
  }
  return true;
}

void PetPSClient::FinishLaneRebuildLocked(
    int qp_index, bool rebuilt, const std::string& error) {
  auto& lane = qps_[static_cast<std::size_t>(qp_index)];
  lane.rebuilding.store(false, std::memory_order_relaxed);
  if (!error.empty()) {
    LOG(WARNING) << "component=rdma_rc_client event=lane_rebuild_failed"
                 << " shard=" << shard_ << " client_id=" << client_id_
                 << " lane=" << qp_index << " error=\"" << error << "\"";
    return;
  }
  if (!rebuilt) {
    LOG(WARNING) << "component=rdma_rc_client event=lane_rebuild_timeout"
                 << " shard=" << shard_ << " client_id=" << client_id_
                 << " lane=" << qp_index
                 << " attempts=" << lane.rebuild_attempts;
    return;
  }
  // The QP was reset, so every slot of this lane is free again and any RPC
  // still pending on it lost its response. Mark those entries failed instead of
  // erasing them: a missing entry makes QueryRPCFinished() report "done" and
  // WaitRPCFinish() return silently, so the caller would decode a response that
  // never arrived (a zeroed buffer decodes as RpcStatus::kOk). The marker also
  // keeps RevokeRPCResource from clearing a slot that a new request has since
  // reused.
  for (auto& slot : lane.slots) {
    slot.busy = false;
  }
  for (auto& entry : pending_rpcs_) {
    if (entry.second.qp_index == qp_index) {
      entry.second.failed = true;
    }
  }
  // Bump the epoch before clearing dirty so a waiter can never observe
  // "clean lane with the old epoch" and mistake a reused slot for its own.
  lane.epoch.fetch_add(1, std::memory_order_relaxed);
  lane.dirty.store(false, std::memory_order_relaxed);
  lane.rebuildable.store(false, std::memory_order_relaxed);
  lane.generation = transport_->LaneGeneration(qp_index);
  // A successful handshake is stronger evidence than the cached health verdict:
  // drop it so a stale `dead` cannot retire this lane again within the TTL.
  health_probe_gate_.InvalidateVerdict();
  LOG(WARNING) << "component=rdma_rc_client event=lane_recovered"
               << " shard=" << shard_ << " client_id=" << client_id_
               << " lane=" << qp_index << " generation=" << lane.generation
               << " attempts=" << lane.rebuild_attempts;
}

void PetPSClient::RebuildWorkerLoop() {
  for (;;) {
    int qp_index = -1;
    {
      std::unique_lock<std::mutex> lock(rebuild_mu_);
      rebuild_cv_.wait(lock, [this] {
        return rebuild_stop_.load(std::memory_order_relaxed) ||
               !rebuild_queue_.empty();
      });
      if (rebuild_stop_.load(std::memory_order_relaxed)) {
        return;
      }
      qp_index = rebuild_queue_.front();
      rebuild_queue_.erase(rebuild_queue_.begin());
    }
    bool rebuilt = false;
    std::string error;
    try {
      rebuilt = transport_->RebuildLane(qp_index);
    } catch (const std::exception& failure) {
      error = failure.what();
    } catch (...) {
      error = "unknown rebuild failure";
    }
    std::lock_guard<std::mutex> guard(mu_);
    FinishLaneRebuildLocked(qp_index, rebuilt, error);
  }
}

void PetPSClient::StartRebuildWorkerLocked() {
  if (rebuild_worker_started_) {
    return;
  }
  rebuild_stop_.store(false, std::memory_order_relaxed);
  rebuild_worker_         = std::thread([this] { RebuildWorkerLoop(); });
  rebuild_worker_started_ = true;
}

bool PetPSClient::TryRebuildLaneLocked(int qp_index) {
  // Inline path kept for tests that force a rebuild of healthy lanes. It
  // holds mu_ across the handshake, exactly like the pre-worker behaviour.
  if (!BeginLaneRebuildLocked(qp_index, /*schedule_async=*/false)) {
    return false;
  }
  bool rebuilt = false;
  std::string error;
  try {
    rebuilt = transport_->RebuildLane(qp_index);
  } catch (const std::exception& failure) {
    error = failure.what();
  } catch (...) {
    error = "unknown rebuild failure";
  }
  FinishLaneRebuildLocked(qp_index, rebuilt, error);
  return rebuilt;
}

void PetPSClient::MaybeProbeShardHealth(int qp_index, std::int64_t waited_ms) {
  const int ttl_ms = FLAGS_rdma_health_probe_interval_ms;
  const auto now   = std::chrono::steady_clock::now();
  // Sibling lanes share this shard's verdict: reusing it retires every lane of
  // a dead shard in one interval instead of one lane per interval.
  RdmaServerHealthSnapshot snapshot;
  if (health_probe_gate_.TryReadVerdict(now, ttl_ms, &snapshot)) {
    ApplyShardHealthVerdict(qp_index, snapshot, waited_ms, /*cached=*/true);
    return;
  }
  if (!health_probe_gate_.TryBeginProbe(now, ttl_ms)) {
    return;
  }
  snapshot = control_plane_->GetServerHealth(
      shard_, FLAGS_rdma_health_probe_timeout_ms);
  health_probe_gate_.EndProbe();
  health_probe_gate_.StoreVerdict(std::chrono::steady_clock::now(), snapshot);
  ApplyShardHealthVerdict(qp_index, snapshot, waited_ms, /*cached=*/false);
}

void PetPSClient::ApplyShardHealthVerdict(
    int qp_index,
    const RdmaServerHealthSnapshot& snapshot,
    std::int64_t waited_ms,
    bool cached) {
  if (!IsShardUnreachable(snapshot)) {
    VLOG(1) << "component=rdma_rc_client event=health_probe shard=" << shard_
            << " lane=" << qp_index << " known=" << snapshot.known
            << " health=" << RdmaServerHealthToString(snapshot.health)
            << " last_seen_age_ms=" << snapshot.last_seen_age_ms
            << " waited_ms=" << waited_ms << " cached=" << cached;
    return;
  }
  MarkLaneDirty(
      qp_index, "health_dead", &snapshot, waited_ms, /*rebuildable=*/true);
  throw ShardUnreachableError(
      "shard " + std::to_string(shard_) + " unreachable: control plane " +
      "reports dead (lane=" + std::to_string(qp_index) +
      " last_seen_age_ms=" + std::to_string(snapshot.last_seen_age_ms) +
      " waited_ms=" + std::to_string(waited_ms) + ")");
}

void PetPSClient::FailLaneOnCompletionError(
    int qp_index,
    const RawVerbsCompletionError& error,
    std::int64_t waited_ms) {
  // A completion error means the lane's QP is dead (retry exhaustion, flush or
  // a protocol fault) and its slots can never be reused safely, so the lane is
  // retired exactly like a lane that lost a completion.
  const std::string reason =
      std::string("cq_") + RawVerbsErrorClassToString(error.error_class);
  MarkLaneDirty(qp_index,
                reason.c_str(),
                nullptr,
                waited_ms,
                IsRawVerbsUnreachableError(error.error_class));
  if (IsRawVerbsUnreachableError(error.error_class)) {
    throw ShardUnreachableError(
        "shard " + std::to_string(shard_) + " unreachable: lane " +
        std::to_string(qp_index) +
        " RDMA completion failed: " + DescribeRawVerbsCompletionError(error));
  }
  throw RawVerbsCompletionException(
      error,
      "shard=" + std::to_string(shard_) + " lane=" + std::to_string(qp_index) +
          " waited_ms=" + std::to_string(waited_ms));
}

std::int32_t PetPSClient::WaitForStatusWord(
    int qp_index,
    const StatusWord* status,
    std::uint64_t seq,
    std::uint64_t lane_epoch) {
  const auto start             = std::chrono::steady_clock::now();
  const bool probe_wanted      = FLAGS_rdma_health_probe_after_ms > 0;
  const bool harvest_wanted    = FLAGS_rdma_cq_harvest_interval_ms > 0;
  int spin_iterations          = 0;
  std::int64_t next_harvest_ms = FLAGS_rdma_cq_harvest_interval_ms;
  while (!StatusWordDone(*status, seq)) {
    const auto& lane = qps_[static_cast<std::size_t>(qp_index)];
    if (lane.rebuilding.load(std::memory_order_acquire) ||
        lane.dirty.load(std::memory_order_acquire)) {
      // A sibling request already retired this lane (health verdict or lost
      // completion) or the background worker owns its QP: fail fast instead
      // of waiting for the full wait budget.
      throw ShardUnreachableError(
          "shard " + std::to_string(shard_) + " unreachable: lane " +
          std::to_string(qp_index) + " retired");
    }
    if (lane.epoch.load(std::memory_order_acquire) != lane_epoch) {
      // The lane was rebuilt while this RPC was in flight: its slot was freed
      // and may already belong to another request, so this response will never
      // arrive. Fail fast instead of blocking on the reused slot.
      throw ShardUnreachableError(
          "shard " + std::to_string(shard_) + " unreachable: lane " +
          std::to_string(qp_index) + " rebuilt during wait");
    }
    if (spin_iterations < FLAGS_rdma_rc_wait_spin_iterations) {
      ++spin_iterations;
    } else {
      spin_iterations = 0;
      std::this_thread::yield();
    }
    std::int64_t elapsed_ms = 0;
    if (FLAGS_rdma_wait_timeout_ms > 0 || probe_wanted || harvest_wanted) {
      elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    }
    if (FLAGS_rdma_wait_timeout_ms > 0 &&
        elapsed_ms > FLAGS_rdma_wait_timeout_ms) {
      // The completion never came: the slot must not be reused, so the whole
      // lane is retired before reporting the existing timeout.
      MarkLaneDirty(
          qp_index, "wait_timeout", nullptr, elapsed_ms, /*rebuildable=*/true);
      throw std::runtime_error("RC write RPC wait timeout");
    }
    if (harvest_wanted && elapsed_ms >= next_harvest_ms) {
      next_harvest_ms = elapsed_ms + FLAGS_rdma_cq_harvest_interval_ms;
      RawVerbsCompletionError completion_error;
      bool lane_failed = false;
      {
        // Harvest under the client mutex so it serializes with submit drains.
        // The lane state was checked outside mu_: recheck it here so a rebuild
        // that started (or finished) while this waiter spun is never harvested
        // concurrently with RebuildLane owning the lane memory without mu_.
        std::lock_guard<std::mutex> guard(mu_);
        const auto& locked_lane = qps_[static_cast<std::size_t>(qp_index)];
        if (locked_lane.rebuilding.load(std::memory_order_acquire) ||
            locked_lane.dirty.load(std::memory_order_acquire)) {
          throw ShardUnreachableError(
              "shard " + std::to_string(shard_) + " unreachable: lane " +
              std::to_string(qp_index) + " retired");
        }
        if (locked_lane.epoch.load(std::memory_order_acquire) != lane_epoch) {
          throw ShardUnreachableError(
              "shard " + std::to_string(shard_) + " unreachable: lane " +
              std::to_string(qp_index) + " rebuilt during wait");
        }
        try {
          lane_failed =
              transport_->HarvestLaneCompletion(qp_index, &completion_error);
        } catch (...) {
          // A failed CQ poll/repost leaves completion unknown. Retire the lane
          // before cleanup can release its slots, preserving the original
          // error.
          MarkLaneDirty(qp_index,
                        "cq_harvest_exception",
                        nullptr,
                        elapsed_ms,
                        /*rebuildable=*/false);
          throw;
        }
      }
      if (lane_failed) {
        FailLaneOnCompletionError(qp_index, completion_error, elapsed_ms);
      }
    }
    if (probe_wanted && elapsed_ms >= FLAGS_rdma_health_probe_after_ms) {
      MaybeProbeShardHealth(qp_index, elapsed_ms);
    }
  }
  const std::int32_t rpc_status = status->status;
  if (rpc_status == static_cast<std::int32_t>(RpcStatus::kLaneUnhealthy)) {
    // The server already knows this lane cannot deliver responses. Retire it
    // now so the next acquire runs the existing rebuild path instead of the
    // caller waiting for the timeout budget to expire.
    const std::int64_t waited_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start)
            .count();
    MarkLaneDirty(qp_index,
                  "server_lane_unhealthy",
                  nullptr,
                  waited_ms,
                  /*rebuildable=*/true);
    throw ShardUnreachableError(
        "shard " + std::to_string(shard_) +
        " unreachable: server reports lane " + std::to_string(qp_index) +
        " unhealthy");
  }
  return rpc_status;
}

PetPSClient::SlotContext& PetPSClient::SlotAt(int qp_index, int slot_in_qp) {
  auto& qp = qps_.at(static_cast<std::size_t>(qp_index));
  return qp.slots.at(static_cast<std::size_t>(slot_in_qp));
}

const PetPSClient::SlotContext&
PetPSClient::SlotAt(int qp_index, int slot_in_qp) const {
  const auto& qp = qps_.at(static_cast<std::size_t>(qp_index));
  return qp.slots.at(static_cast<std::size_t>(slot_in_qp));
}

void PetPSClient::EnsureThreadInitializedLocked() const {
  if (!thread_initialized_) {
    throw std::runtime_error("PetPSClient::InitThread must be called first");
  }
}

bool PetPSClient::PendingRpcLocked(int rpc_id, PendingRpc* pending) const {
  const auto it = pending_rpcs_.find(rpc_id);
  if (it == pending_rpcs_.end()) {
    return false;
  }
  if (pending != nullptr) {
    *pending = it->second;
  }
  return true;
}

bool PetPSClient::RpcFailedLocked(int rpc_id) const {
  const auto it = pending_rpcs_.find(rpc_id);
  return it != pending_rpcs_.end() && it->second.failed;
}

bool PetPSClient::RequestPayloadFitsSlot(std::size_t payload_bytes) const {
  return Align64(sizeof(RequestDescriptor)) + payload_bytes +
             Align64(sizeof(CommitWord)) <=
         config_.request_slot_bytes;
}

float* PetPSClient::AllocateStatusReceiveBufferLocked(SlotContext* slot) {
  // The status word belongs to one slot, and a slot hosts at most one in-flight
  // RPC, so it needs no heap allocation. Allocating per RPC leaked one buffer
  // (plus an index entry) on every PUT/UPDATE/INIT for the process lifetime.
  std::memset(slot->status_buffer, 0, sizeof(slot->status_buffer));
  return reinterpret_cast<float*>(slot->status_buffer);
}

void PetPSClient::MaybeReportProfile() {
  if (FLAGS_rdma_rc_profile_interval_ms <= 0) {
    return;
  }
  const std::uint64_t now = NowNs();
  const std::uint64_t interval =
      static_cast<std::uint64_t>(FLAGS_rdma_rc_profile_interval_ms) * 1000000;
  std::uint64_t expected =
      profile_.next_report_ns.load(std::memory_order_relaxed);
  if (expected == 0) {
    profile_.next_report_ns.compare_exchange_strong(
        expected, now + interval, std::memory_order_relaxed);
    return;
  }
  if (now < expected ||
      !profile_.next_report_ns.compare_exchange_strong(
          expected, now + interval, std::memory_order_relaxed)) {
    return;
  }

  const std::uint64_t submit_count    = Exchange(&profile_.submit_rpc_count);
  const std::uint64_t wait_count      = Exchange(&profile_.wait_rpc_count);
  const std::uint64_t revoke_count    = Exchange(&profile_.revoke_rpc_count);
  const std::uint64_t submit_ns       = Exchange(&profile_.submit_request_ns);
  const std::uint64_t wait_ns         = Exchange(&profile_.wait_status_ns);
  const std::uint64_t copy_ns         = Exchange(&profile_.copy_response_ns);
  const std::uint64_t revoke_ns       = Exchange(&profile_.revoke_resource_ns);
  const std::uint64_t pending_samples = Exchange(&profile_.pending_rpc_samples);
  const std::uint64_t pending_sum     = Exchange(&profile_.pending_rpc_sum);
  std::cout
      << "component=rdma_rc_client_profile" << " shard=" << shard_
      << " client_id=" << client_id_ << " submit_count=" << submit_count
      << " wait_count=" << wait_count << " revoke_count=" << revoke_count
      << " acquire_qp_count=" << Exchange(&profile_.acquire_qp_count)
      << " acquire_qp_failures=" << Exchange(&profile_.acquire_qp_failures)
      << " submit_avg_ns=" << (submit_count == 0 ? 0 : submit_ns / submit_count)
      << " wait_status_avg_ns=" << (wait_count == 0 ? 0 : wait_ns / wait_count)
      << " copy_response_avg_ns="
      << (wait_count == 0 ? 0 : copy_ns / wait_count)
      << " copied_bytes=" << Exchange(&profile_.response_bytes_copied)
      << " revoke_avg_ns=" << (revoke_count == 0 ? 0 : revoke_ns / revoke_count)
      << " pending_rpc_peak=" << Exchange(&profile_.pending_rpc_peak)
      << " pending_rpc_avg="
      << (pending_samples == 0 ? 0 : pending_sum / pending_samples)
      << " pending_rpc_last="
      << profile_.pending_rpc_last.load(std::memory_order_relaxed) << std::endl;
}

void PetPSClient::FillGetDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    std::size_t key_count,
    std::size_t response_bytes,
    std::size_t value_size,
    const RcClientQpView& view,
    bool with_found) const {
  FillBaseDescriptor(
      descriptor,
      seq,
      key_count,
      view,
      static_cast<std::uint32_t>(shard_),
      static_cast<std::uint32_t>(client_id_),
      value_size);
  descriptor->op = static_cast<std::uint16_t>(RcOp::kGet);
  descriptor->payload_bytes =
      static_cast<std::uint32_t>(GetRequestBytes(key_count));
  descriptor->response_bytes = static_cast<std::uint32_t>(response_bytes);
  if (with_found) {
    // A hit mask cannot be expressed as row SGEs, so found reads always take
    // the copy path regardless of the configured response mode.
    descriptor->flags |= kRcFlagGetWithFound;
  } else if (FLAGS_rdma_get_response_mode == "direct_sg") {
    descriptor->flags |= kRcFlagGetDirectSg | kRcFlagGetAllowFallbackCopy;
  } else if (FLAGS_rdma_get_response_mode != "staging_copy") {
    LOG(FATAL) << "unsupported --rdma_get_response_mode="
               << FLAGS_rdma_get_response_mode;
  }
}

void PetPSClient::FillPutDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    std::size_t key_count,
    std::size_t payload_bytes,
    const RcClientQpView& view) const {
  FillBaseDescriptor(
      descriptor,
      seq,
      key_count,
      view,
      static_cast<std::uint32_t>(shard_),
      static_cast<std::uint32_t>(client_id_),
      0);
  descriptor->op             = static_cast<std::uint16_t>(RcOp::kPut);
  descriptor->payload_bytes  = static_cast<std::uint32_t>(payload_bytes);
  descriptor->response_bytes = 0;
}

void PetPSClient::FillUpdateDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    std::size_t key_count,
    std::size_t payload_bytes,
    const std::string& table_name,
    const RcClientQpView& view) const {
  FillPutDescriptor(descriptor, seq, key_count, payload_bytes, view);
  descriptor->op = static_cast<std::uint16_t>(RcOp::kUpdate);
  if (!CopyTableName(table_name, &descriptor->table_name)) {
    throw std::runtime_error("UPDATE table name too long");
  }
}

void PetPSClient::FillPutFlatDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    std::size_t key_count,
    std::size_t payload_bytes,
    std::size_t embedding_dim,
    const RcClientQpView& view) const {
  FillPutDescriptor(descriptor, seq, key_count, payload_bytes, view);
  descriptor->op            = static_cast<std::uint16_t>(RcOp::kPutFlat);
  descriptor->embedding_dim = static_cast<std::uint32_t>(embedding_dim);
}

void PetPSClient::FillUpdateFlatDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    std::size_t key_count,
    std::size_t payload_bytes,
    std::size_t embedding_dim,
    const std::string& table_name,
    const RcClientQpView& view) const {
  FillUpdateDescriptor(
      descriptor, seq, key_count, payload_bytes, table_name, view);
  descriptor->op            = static_cast<std::uint16_t>(RcOp::kUpdateFlat);
  descriptor->embedding_dim = static_cast<std::uint32_t>(embedding_dim);
}

void PetPSClient::FillInitTableDescriptor(
    RequestDescriptor* descriptor,
    std::uint64_t seq,
    const std::string& table_name,
    const RcClientQpView& view) const {
  FillPutDescriptor(
      descriptor, seq, /*key_count=*/0, InitTablePayloadBytes(), view);
  descriptor->op = static_cast<std::uint16_t>(RcOp::kInitTable);
  if (!CopyTableName(table_name, &descriptor->table_name)) {
    throw std::runtime_error("INIT table name too long");
  }
}

int PetPSClient::SubmitRpcLocked(
    SlotContext* slot,
    const RequestDescriptor& descriptor,
    const void* payload,
    std::size_t payload_bytes,
    float* recv_buffer,
    std::size_t key_count,
    std::size_t response_bytes,
    std::size_t found_bytes) {
  if (slot == nullptr) {
    throw std::runtime_error("slot context is null");
  }
  ResetStatusWord(slot->view.status, descriptor.seq);
  const bool profile_enabled          = FLAGS_rdma_rc_profile_interval_ms > 0;
  const std::uint64_t submit_start_ns = profile_enabled ? NowNs() : 0;
  try {
    transport_->SubmitRequest(slot->view, descriptor, payload, payload_bytes);
  } catch (const RawVerbsCompletionException& error) {
    // Draining the previous request on this slot surfaced a dead QP: the slot
    // must not be reused, so the lane is retired before failing this request.
    FailLaneOnCompletionError(
        slot->view.qp_index, error.error(), /*waited_ms=*/-1);
  } catch (const RcTrackedCompletionTimeout&) {
    // The previous request's completion never arrived: its slot memory may
    // still be read by the server, so the lane is retired before the timeout
    // is reported unchanged.
    MarkLaneDirty(slot->view.qp_index,
                  "drain_timeout",
                  nullptr,
                  /*waited_ms=*/-1,
                  /*rebuildable=*/true);
    throw;
  }
  if (profile_enabled) {
    profile_.submit_rpc_count.fetch_add(1, std::memory_order_relaxed);
    profile_.submit_request_ns.fetch_add(
        NowNs() - submit_start_ns, std::memory_order_relaxed);
  }
  VLOG(1) << "component=rdma_rc_client event=submit shard=" << shard_
          << " client_id=" << client_id_ << " qp=" << slot->view.qp_index
          << " slot=" << slot->view.slot_index << " seq=" << descriptor.seq
          << " op=" << descriptor.op << " key_count=" << key_count
          << " payload_bytes=" << payload_bytes
          << " response_bytes=" << response_bytes;

  const int rpc_id = next_rpc_id_.fetch_add(1);
  pending_rpcs_.emplace(
      rpc_id,
      PendingRpc{
          slot->view.qp_index,
          slot->view.slot_in_qp,
          slot->view.slot_index,
          descriptor.seq,
          recv_buffer,
          key_count,
          response_bytes,
          found_bytes,
          qps_[static_cast<std::size_t>(slot->view.qp_index)].epoch.load(
              std::memory_order_relaxed),
      });
  if (profile_enabled) {
    const std::uint64_t pending_size = pending_rpcs_.size();
    profile_.pending_rpc_samples.fetch_add(1, std::memory_order_relaxed);
    profile_.pending_rpc_sum.fetch_add(pending_size, std::memory_order_relaxed);
    profile_.pending_rpc_last.store(pending_size, std::memory_order_relaxed);
    std::uint64_t peak =
        profile_.pending_rpc_peak.load(std::memory_order_relaxed);
    while (pending_size > peak &&
           !profile_.pending_rpc_peak.compare_exchange_weak(
               peak, pending_size, std::memory_order_relaxed)) {
    }
    MaybeReportProfile();
  }
  return rpc_id;
}

int PetPSClient::GetParameter(const base::ConstArray<uint64_t>& keys,
                              base::RecTensor& values) {
  if (!recstore::IsFloatEmbeddingValues(
          values, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  if (keys.Size() == 0) {
    return 0;
  }
  const int embedding_dim = static_cast<int>(values.shape(1));
  const int value_size    = embedding_dim * static_cast<int>(sizeof(float));
  const std::size_t response_bytes =
      FixedSlotResponseBytes(keys.Size(), value_size);
  float* recv        = static_cast<float*>(GetReceiveBuffer(response_bytes));
  const int rpc_id   = GetParameter(keys, recv, false, 0, embedding_dim);
  const auto* status = FixedSlotStatusWord(recv, keys.Size(), value_size);
  if (*status != static_cast<std::int32_t>(RpcStatus::kOk)) {
    RevokeRPCResource(rpc_id);
    return -1;
  }
  std::memcpy(values.data_as<float>(),
              recv,
              keys.Size() * static_cast<std::size_t>(value_size));
  RevokeRPCResource(rpc_id);
  return 0;
}

int PetPSClient::PutParameter(const std::vector<uint64_t>& keys,
                              const base::RecTensor& values) {
  return PutParameter(base::ConstArray<uint64_t>(keys), values);
}

int PetPSClient::InitEmbeddingTable(
    const std::string& table_name,
    const recstore::EmbeddingTableConfig& config) {
  return InitEmbeddingTable(
      table_name, config.num_embeddings, config.embedding_dim, config.table_id);
}

void PetPSClient::Command(recstore::PSCommand command) {
  if (command == recstore::PSCommand::SAVE_CHECKPOINT ||
      command == recstore::PSCommand::LOAD_CHECKPOINT) {
    LOG(ERROR) << "The RDMA data plane has no checkpoint command; save or "
                  "load through a gRPC or bRPC PS deployment";
    return;
  }
  Barrier("rdma_command", 0);
}

uint64_t
PetPSClient::PrefetchParameter(const base::ConstArray<uint64_t>& keys) {
  if (keys.Size() == 0) {
    throw std::invalid_argument("RDMA prefetch requires at least one key");
  }
  // ponytail: single-RPC prefetch only. A batch larger than the RC response
  // budget throws here; chunking lives in the sharded routing layer, not on the
  // single-shard transport.
  const int embedding_dim = FLAGS_value_size / sizeof(float);
  const std::size_t response_bytes =
      FixedSlotResponseBytes(keys.Size(), FLAGS_value_size);
  float* recv = static_cast<float*>(GetReceiveBuffer(response_bytes));
  const int rpc_id =
      GetParameter(keys, recv, /*isAsync=*/true, 0, embedding_dim);

  std::lock_guard<std::mutex> guard(prefetch_mu_);
  const uint64_t prefetch_id = next_prefetch_id_++;
  prefetches_.emplace(
      prefetch_id, PrefetchState{rpc_id, recv, keys.Size(), embedding_dim});
  return prefetch_id;
}

bool PetPSClient::IsPrefetchDone(uint64_t prefetch_id) {
  std::lock_guard<std::mutex> guard(prefetch_mu_);
  const auto it = prefetches_.find(prefetch_id);
  if (it == prefetches_.end()) {
    return false;
  }
  return QueryRPCFinished(it->second.rpc_id);
}

void PetPSClient::WaitForPrefetch(uint64_t prefetch_id) {
  int rpc_id = -1;
  {
    std::lock_guard<std::mutex> guard(prefetch_mu_);
    const auto it = prefetches_.find(prefetch_id);
    if (it == prefetches_.end()) {
      return;
    }
    rpc_id = it->second.rpc_id;
  }
  WaitRPCFinish(rpc_id);
}

bool PetPSClient::GetPrefetchResult(uint64_t prefetch_id,
                                    base::RecTensor& values) {
  PrefetchState state;
  {
    std::lock_guard<std::mutex> guard(prefetch_mu_);
    const auto it = prefetches_.find(prefetch_id);
    if (it == prefetches_.end()) {
      return false;
    }
    state = it->second;
    prefetches_.erase(it);
  }
  bool failed = false;
  {
    std::lock_guard<std::mutex> guard(mu_);
    failed = RpcFailedLocked(state.rpc_id);
  }
  if (failed) {
    // The lane was rebuilt while this prefetch was in flight, so the response
    // buffer holds no result. The status word cannot tell (a zero-filled buffer
    // decodes as kOk), so check the pending marker first.
    RevokeRPCResource(state.rpc_id);
    return false;
  }
  const auto* status =
      FixedSlotStatusWord(state.recv_buffer, state.key_count, FLAGS_value_size);
  if (*status != static_cast<std::int32_t>(RpcStatus::kOk)) {
    RevokeRPCResource(state.rpc_id);
    return false;
  }
  const bool discard = values.data() == nullptr && values.dim() == 0;
  if (!discard) {
    if (!recstore::EnsureEmbeddingOutput(
            values, static_cast<int64_t>(state.key_count)) ||
        values.shape(1) != state.embedding_dim) {
      RevokeRPCResource(state.rpc_id);
      return false;
    }
    std::memcpy(
        values.data_as<float>(),
        state.recv_buffer,
        state.key_count * static_cast<std::size_t>(state.embedding_dim) *
            sizeof(float));
  }
  RevokeRPCResource(state.rpc_id);
  return true;
}

int PetPSClient::GetParameter(
    base::ConstArray<uint64_t> keys,
    float* values,
    bool isAsync,
    int,
    int embedding_dim,
    bool want_found) {
  if (keys.Size() == 0) {
    auto* status =
        reinterpret_cast<std::int32_t*>(reinterpret_cast<char*>(values));
    *status = static_cast<std::int32_t>(RpcStatus::kOk);
    return 0;
  }
  const std::size_t value_size =
      embedding_dim > 0
          ? static_cast<std::size_t>(embedding_dim) * sizeof(float)
          : static_cast<std::size_t>(FLAGS_value_size);
  const std::size_t found_bytes = want_found ? keys.Size() : 0;
  int rpc_id                    = 0;
  {
    std::lock_guard<std::mutex> guard(mu_);
    EnsureThreadInitializedLocked();
    if (keys.Size() > ComputeMaxGetKeysPerRpc(value_size, want_found)) {
      throw std::runtime_error(
          "single-shard GET batch exceeds RC response budget");
    }

    const SlotHandle slot_handle = AcquireIdleSlot();
    auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
    RequestDescriptor descriptor;
    const std::size_t response_bytes =
        GetResponsePayloadBytes(keys.Size(), value_size, want_found);
    FillGetDescriptor(
        &descriptor,
        slot.next_seq++,
        keys.Size(),
        response_bytes,
        value_size,
        slot.view,
        want_found);
    if (descriptor.payload_bytes >
        PutPayloadBudget(config_.request_slot_bytes)) {
      slot.busy = false;
      throw std::runtime_error("GET request exceeds RC request slot");
    }
    rpc_id = SubmitRpcLocked(
        &slot,
        descriptor,
        keys.Data(),
        descriptor.payload_bytes,
        values,
        keys.Size(),
        response_bytes,
        found_bytes);
  }
  if (!isAsync) {
    WaitRPCFinish(rpc_id);
  }
  return rpc_id;
}

bool PetPSClient::GetParameterFlatWithFound(
    const base::ConstArray<uint64_t>& keys,
    float* values,
    uint8_t* found,
    int64_t num_rows,
    int64_t embedding_dim) {
  if (values == nullptr || found == nullptr || embedding_dim <= 0 ||
      num_rows < 0 || keys.Size() != static_cast<std::size_t>(num_rows)) {
    return false;
  }
  if (keys.Size() == 0) {
    return true;
  }
  // The pooled buffer holds rows | mask | local status word.
  const std::size_t value_size =
      static_cast<std::size_t>(embedding_dim) * sizeof(float);
  const std::size_t response_bytes =
      FixedSlotResponseBytes(keys.Size(), value_size, /*with_found=*/true);
  float* recv = static_cast<float*>(GetReceiveBuffer(response_bytes));
  int rpc_id;
  try {
    rpc_id = GetParameter(
        keys,
        recv,
        /*isAsync=*/false,
        0,
        static_cast<int>(embedding_dim),
        /*want_found=*/true);
  } catch (...) {
    ReturnGetReceiveBuffer(recv);
    throw;
  }
  const auto* status =
      FixedSlotStatusWord(recv, keys.Size(), value_size, /*with_found=*/true);
  const bool ok = *status == static_cast<std::int32_t>(RpcStatus::kOk);
  if (ok) {
    std::memcpy(values, recv, keys.Size() * value_size);
    std::memcpy(
        found, FixedSlotFoundMask(recv, keys.Size(), value_size), keys.Size());
  }
  RevokeRPCResource(rpc_id);
  ReturnGetReceiveBuffer(recv);
  return ok;
}

bool PetPSClient::QueryRPCFinished(int rpc_id) {
  std::lock_guard<std::mutex> guard(mu_);
  PendingRpc pending;
  if (!PendingRpcLocked(rpc_id, &pending)) {
    return true;
  }
  if (pending.failed) {
    throw ShardUnreachableError(
        "shard " + std::to_string(shard_) + " unreachable: lane " +
        std::to_string(pending.qp_index) + " rebuilt during wait");
  }
  const auto& slot = SlotAt(pending.qp_index, pending.slot_in_qp);
  return StatusWordDone(*slot.view.status, pending.seq);
}

std::int32_t PetPSClient::WaitRPCFinish(int rpc_id) {
  PendingRpc pending;
  {
    std::lock_guard<std::mutex> guard(mu_);
    if (!PendingRpcLocked(rpc_id, &pending)) {
      // Already revoked: the caller must not re-read slot memory, so report a
      // neutral success like the previous void signature let it assume.
      return static_cast<std::int32_t>(RpcStatus::kOk);
    }
    if (pending.failed) {
      throw ShardUnreachableError(
          "shard " + std::to_string(shard_) + " unreachable: lane " +
          std::to_string(pending.qp_index) + " rebuilt during wait");
    }
  }

  auto& slot                 = SlotAt(pending.qp_index, pending.slot_in_qp);
  const bool profile_enabled = FLAGS_rdma_rc_profile_interval_ms > 0;
  const std::uint64_t wait_start_ns = profile_enabled ? NowNs() : 0;
  const std::int32_t status_code    = WaitForStatusWord(
      pending.qp_index, slot.view.status, pending.seq, pending.lane_epoch);
  if (profile_enabled) {
    profile_.wait_rpc_count.fetch_add(1, std::memory_order_relaxed);
    profile_.wait_status_ns.fetch_add(
        NowNs() - wait_start_ns, std::memory_order_relaxed);
  }
  VLOG(1) << "component=rdma_rc_client event=done shard=" << shard_
          << " client_id=" << client_id_ << " qp=" << pending.qp_index
          << " slot=" << pending.slot_index << " seq=" << pending.seq
          << " status=" << status_code
          << " response_bytes=" << pending.response_bytes;
  const std::size_t actual_response_bytes = std::min<std::size_t>(
      slot.view.status->response_bytes, pending.response_bytes);
  if (actual_response_bytes > 0 && !FLAGS_rdma_rc_skip_client_copy) {
    const std::uint64_t copy_start_ns = profile_enabled ? NowNs() : 0;
    // Rows and the optional hit mask travel in one payload, so a single copy
    // fills the caller buffer (see FixedSlotFoundMask for the layout).
    std::memcpy(
        pending.recv_buffer, slot.view.response_payload, actual_response_bytes);
    if (profile_enabled) {
      profile_.copy_response_ns.fetch_add(
          NowNs() - copy_start_ns, std::memory_order_relaxed);
      profile_.response_bytes_copied.fetch_add(
          actual_response_bytes, std::memory_order_relaxed);
    }
  }
  const std::size_t values_bytes = pending.response_bytes - pending.found_bytes;
  const int value_size =
      pending.key_count == 0
          ? FLAGS_value_size
          : static_cast<int>(values_bytes / pending.key_count);
  auto* user_status = FixedSlotStatusWord(
      pending.recv_buffer,
      pending.key_count,
      value_size,
      pending.found_bytes != 0);
  *user_status = status_code;
  MaybeReportProfile();
  return status_code;
}

void PetPSClient::RevokeRPCResource(int rpc_id) {
  std::lock_guard<std::mutex> guard(mu_);
  const auto it = pending_rpcs_.find(rpc_id);
  if (it == pending_rpcs_.end()) {
    return;
  }
  const bool profile_enabled          = FLAGS_rdma_rc_profile_interval_ms > 0;
  const std::uint64_t revoke_start_ns = profile_enabled ? NowNs() : 0;
  auto& qp   = qps_[static_cast<std::size_t>(it->second.qp_index)];
  auto& slot = qp.slots[static_cast<std::size_t>(it->second.slot_in_qp)];
  if (it->second.failed) {
    // A lane rebuild already released this slot; it may now belong to another
    // request, so clearing it would corrupt that request's commit word.
    VLOG(1) << "component=rdma_rc_client event=revoke_skipped_failed_rpc"
            << " shard=" << shard_ << " lane=" << it->second.qp_index
            << " slot=" << it->second.slot_in_qp;
  } else if (qp.dirty.load(std::memory_order_acquire) ||
             qp.rebuilding.load(std::memory_order_acquire)) {
    // A retired or rebuilding lane never hands its slots back: the server may
    // still read the request payload, or the completion may still arrive later.
    VLOG(1) << "component=rdma_rc_client event=revoke_skipped_dirty_lane"
            << " shard=" << shard_ << " lane=" << it->second.qp_index
            << " slot=" << it->second.slot_in_qp;
  } else {
    transport_->ClearRequestSlot(slot.view);
    slot.busy = false;
  }
  // NOTE: the recv_buffer is NOT returned to the pool here. In the adapter's
  // sync chunk window the batch still references this buffer until
  // FinalizeBatchIfNeeded consumes it; returning it early would let a later
  // GetReceiveBuffer overwrite the response. The adapter returns chunk buffers
  // to the pool via ReturnGetReceiveBuffer() after the batch is finalized.
  pending_rpcs_.erase(it);
  if (profile_enabled) {
    const std::uint64_t pending_size = pending_rpcs_.size();
    profile_.pending_rpc_samples.fetch_add(1, std::memory_order_relaxed);
    profile_.pending_rpc_sum.fetch_add(pending_size, std::memory_order_relaxed);
    profile_.pending_rpc_last.store(pending_size, std::memory_order_relaxed);
    profile_.revoke_rpc_count.fetch_add(1, std::memory_order_relaxed);
    profile_.revoke_resource_ns.fetch_add(
        NowNs() - revoke_start_ns, std::memory_order_relaxed);
    MaybeReportProfile();
  }
}

int PetPSClient::PutParameter(const base::ConstArray<uint64_t>& keys,
                              const base::RecTensor& values) {
  if (!recstore::IsFloatEmbeddingValues(
          values, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  if (keys.Size() == 0) {
    return 0;
  }
  const int64_t D  = values.shape(1);
  const float* src = values.data_as<float>();

  std::size_t begin            = 0;
  const std::size_t total_keys = static_cast<std::size_t>(keys.Size());
  while (begin < total_keys) {
    const std::size_t end =
        std::min(begin + static_cast<std::size_t>(FLAGS_max_kv_num_per_request),
                 total_keys);
    const base::ConstArray<uint64_t> key_slice =
        keys.SubArray(static_cast<int>(begin), static_cast<int>(end));
    base::RecTensor value_slice(
        const_cast<float*>(src + begin * static_cast<size_t>(D)),
        {static_cast<int64_t>(end - begin), D});

    std::string payload;
    std::string error;
    const std::size_t payload_bytes =
        PutPayloadBytes(key_slice, value_slice, &payload, &error);
    if (payload_bytes == 0 && key_slice.Size() != 0) {
      throw std::runtime_error("RC PUT payload build failed: " + error);
    }

    float* recv = nullptr;
    int rpc_id  = 0;
    {
      std::lock_guard<std::mutex> guard(mu_);
      EnsureThreadInitializedLocked();
      const SlotHandle slot_handle = AcquireIdleSlot();
      auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
      RequestDescriptor descriptor;
      FillPutDescriptor(
          &descriptor,
          slot.next_seq++,
          key_slice.Size(),
          payload_bytes,
          slot.view);
      if (!RequestPayloadFitsSlot(payload_bytes)) {
        slot.busy = false;
        throw std::runtime_error("PUT request exceeds RC request slot");
      }
      recv   = AllocateStatusReceiveBufferLocked(&slot);
      rpc_id = SubmitRpcLocked(
          &slot, descriptor, payload.data(), payload_bytes, recv, 0, 0);
    }
    const std::int32_t status = WaitRPCFinish(rpc_id);
    RevokeRPCResource(rpc_id);
    if (status != static_cast<std::int32_t>(RpcStatus::kOk)) {
      return -1;
    }
    begin = end;
  }

  return 0;
}

int PetPSClient::InitEmbeddingTable(
    const std::string& table_name,
    std::uint64_t num_embeddings,
    std::uint64_t embedding_dim,
    std::uint64_t table_id) {
  const std::array<std::uint64_t, 3> payload_words = {
      num_embeddings,
      embedding_dim,
      table_id,
  };

  float* recv = nullptr;
  int rpc_id  = 0;
  {
    std::lock_guard<std::mutex> guard(mu_);
    EnsureThreadInitializedLocked();
    const SlotHandle slot_handle = AcquireIdleSlot();
    auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
    RequestDescriptor descriptor;
    FillInitTableDescriptor(
        &descriptor, slot.next_seq++, table_name, slot.view);
    if (!RequestPayloadFitsSlot(descriptor.payload_bytes)) {
      slot.busy = false;
      throw std::runtime_error("INIT request exceeds RC request slot");
    }
    recv   = AllocateStatusReceiveBufferLocked(&slot);
    rpc_id = SubmitRpcLocked(
        &slot,
        descriptor,
        payload_words.data(),
        descriptor.payload_bytes,
        recv,
        0,
        0);
  }

  WaitRPCFinish(rpc_id);
  PendingRpc pending;
  std::int32_t rpc_status =
      static_cast<std::int32_t>(RpcStatus::kInvalidPayload);
  std::uint32_t tag_word = 0;
  {
    std::lock_guard<std::mutex> guard(mu_);
    if (PendingRpcLocked(rpc_id, &pending)) {
      const auto& slot = SlotAt(pending.qp_index, pending.slot_in_qp);
      rpc_status       = slot.view.status->status;
      tag_word         = slot.view.status->reserved;
    }
  }
  RevokeRPCResource(rpc_id);
  if (rpc_status != static_cast<std::int32_t>(RpcStatus::kOk)) {
    return -1;
  }
  return static_cast<int>(tag_word);
}

int PetPSClient::UpdateParameter(
    const std::string& table_name,
    const base::ConstArray<uint64_t>& keys,
    const base::RecTensor& grads,
    float learning_rate) {
  if (keys.Size() == 0) {
    return 0;
  }
  if (!recstore::IsFloatEmbeddingValues(
          grads, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  const int64_t D  = grads.shape(1);
  const float* src = grads.data_as<float>();

  std::size_t begin            = 0;
  const std::size_t total_keys = static_cast<std::size_t>(keys.Size());
  while (begin < total_keys) {
    const std::size_t end =
        std::min(begin + static_cast<std::size_t>(FLAGS_max_kv_num_per_request),
                 total_keys);
    const base::ConstArray<uint64_t> key_slice =
        keys.SubArray(static_cast<int>(begin), static_cast<int>(end));
    base::RecTensor grad_slice(
        const_cast<float*>(src + begin * static_cast<size_t>(D)),
        {static_cast<int64_t>(end - begin), D});

    std::string payload;
    std::string error;
    const std::size_t payload_bytes =
        UpdatePayloadBytes(key_slice, grad_slice, &payload, &error);
    if (payload_bytes == 0 && key_slice.Size() != 0) {
      throw std::runtime_error("RC UPDATE payload build failed: " + error);
    }

    float* recv = nullptr;
    int rpc_id  = 0;
    {
      std::lock_guard<std::mutex> guard(mu_);
      EnsureThreadInitializedLocked();

      const SlotHandle slot_handle = AcquireIdleSlot();
      auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
      RequestDescriptor descriptor;
      FillUpdateDescriptor(
          &descriptor,
          slot.next_seq++,
          key_slice.Size(),
          payload_bytes,
          table_name,
          slot.view);
      descriptor.learning_rate = learning_rate;
      if (!RequestPayloadFitsSlot(payload_bytes)) {
        slot.busy = false;
        throw std::runtime_error("UPDATE request exceeds RC request slot");
      }
      recv   = AllocateStatusReceiveBufferLocked(&slot);
      rpc_id = SubmitRpcLocked(
          &slot, descriptor, payload.data(), payload_bytes, recv, 0, 0);
    }

    const std::int32_t status = WaitRPCFinish(rpc_id);
    RevokeRPCResource(rpc_id);
    if (status != static_cast<std::int32_t>(RpcStatus::kOk)) {
      return -1;
    }
    begin = end;
  }

  return 0;
}

int PetPSClient::SubmitPutParameterFlat(base::ConstArray<uint64_t> keys,
                                        const float* values,
                                        std::size_t embedding_dim) {
  if (keys.Size() == 0) {
    return 0;
  }
  if (values == nullptr || embedding_dim == 0 ||
      keys.Size() > static_cast<std::size_t>(FLAGS_max_kv_num_per_request)) {
    return -1;
  }

  const std::size_t payload_bytes =
      FlatUpdatePayloadBytes(keys.Size(), embedding_dim);
  if (payload_bytes == 0) {
    throw std::runtime_error("RC PUT flat payload has invalid shape");
  }

  std::lock_guard<std::mutex> guard(mu_);
  EnsureThreadInitializedLocked();
  const SlotHandle slot_handle = AcquireIdleSlot();
  auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
  if (!RequestPayloadFitsSlot(payload_bytes)) {
    slot.busy = false;
    throw std::runtime_error("PUT flat request exceeds RC request slot");
  }
  const std::size_t key_bytes = keys.Size() * sizeof(std::uint64_t);
  auto* payload               = static_cast<char*>(slot.view.payload);
  std::memcpy(payload, keys.Data(), key_bytes);
  std::memcpy(
      payload + key_bytes, values, keys.Size() * embedding_dim * sizeof(float));

  RequestDescriptor descriptor;
  FillPutFlatDescriptor(
      &descriptor,
      slot.next_seq++,
      keys.Size(),
      payload_bytes,
      embedding_dim,
      slot.view);
  float* recv = AllocateStatusReceiveBufferLocked(&slot);
  return SubmitRpcLocked(&slot, descriptor, payload, payload_bytes, recv, 0, 0);
}

int PetPSClient::SubmitPutParameterFlatGather(
    const std::uint64_t* keys,
    const float* values,
    std::size_t num_rows,
    std::size_t embedding_dim,
    const std::size_t* row_indices,
    std::size_t row_count) {
  if (row_count == 0) {
    return 0;
  }
  if (keys == nullptr || values == nullptr || row_indices == nullptr ||
      embedding_dim == 0 ||
      row_count > static_cast<std::size_t>(FLAGS_max_kv_num_per_request)) {
    return -1;
  }

  const std::size_t payload_bytes =
      FlatUpdatePayloadBytes(row_count, embedding_dim);
  if (payload_bytes == 0) {
    throw std::runtime_error("RC PUT flat gather payload has invalid shape");
  }

  std::lock_guard<std::mutex> guard(mu_);
  EnsureThreadInitializedLocked();
  const SlotHandle slot_handle = AcquireIdleSlot();
  auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
  if (!RequestPayloadFitsSlot(payload_bytes)) {
    slot.busy = false;
    throw std::runtime_error("PUT flat gather request exceeds RC request slot");
  }
  std::string error;
  if (PackFlatUpdatePayloadGather(
          keys,
          values,
          num_rows,
          embedding_dim,
          row_indices,
          row_count,
          slot.view.payload,
          payload_bytes,
          &error) == 0) {
    slot.busy = false;
    throw std::runtime_error(
        "RC PUT flat gather payload build failed: " + error);
  }

  RequestDescriptor descriptor;
  FillPutFlatDescriptor(
      &descriptor,
      slot.next_seq++,
      row_count,
      payload_bytes,
      embedding_dim,
      slot.view);
  float* recv = AllocateStatusReceiveBufferLocked(&slot);
  return SubmitRpcLocked(
      &slot, descriptor, slot.view.payload, payload_bytes, recv, 0, 0);
}

int PetPSClient::SubmitUpdateParameterFlat(
    const std::string& table_name,
    base::ConstArray<uint64_t> keys,
    const float* grads,
    std::size_t embedding_dim,
    float learning_rate) {
  if (keys.Size() == 0) {
    return 0;
  }
  if (grads == nullptr || embedding_dim == 0 ||
      keys.Size() > static_cast<std::size_t>(FLAGS_max_kv_num_per_request)) {
    return -1;
  }

  const std::size_t payload_bytes =
      FlatUpdatePayloadBytes(keys.Size(), embedding_dim);
  if (payload_bytes == 0) {
    throw std::runtime_error("RC UPDATE payload has invalid shape");
  }

  std::lock_guard<std::mutex> guard(mu_);
  EnsureThreadInitializedLocked();
  const SlotHandle slot_handle = AcquireIdleSlot();
  auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
  if (!RequestPayloadFitsSlot(payload_bytes)) {
    slot.busy = false;
    throw std::runtime_error("UPDATE request exceeds RC request slot");
  }
  const std::size_t key_bytes = keys.Size() * sizeof(std::uint64_t);
  auto* payload               = static_cast<char*>(slot.view.payload);
  std::memcpy(payload, keys.Data(), key_bytes);
  std::memcpy(
      payload + key_bytes, grads, keys.Size() * embedding_dim * sizeof(float));

  RequestDescriptor descriptor;
  FillUpdateFlatDescriptor(
      &descriptor,
      slot.next_seq++,
      keys.Size(),
      payload_bytes,
      embedding_dim,
      table_name,
      slot.view);
  descriptor.learning_rate = learning_rate;
  float* recv              = AllocateStatusReceiveBufferLocked(&slot);
  return SubmitRpcLocked(&slot, descriptor, payload, payload_bytes, recv, 0, 0);
}

int PetPSClient::SubmitUpdateParameterFlatGather(
    const std::string& table_name,
    const std::uint64_t* keys,
    const float* grads,
    std::size_t num_rows,
    std::size_t embedding_dim,
    const std::size_t* row_indices,
    std::size_t row_count,
    float learning_rate) {
  if (row_count == 0) {
    return 0;
  }
  if (keys == nullptr || grads == nullptr || row_indices == nullptr ||
      embedding_dim == 0 ||
      row_count > static_cast<std::size_t>(FLAGS_max_kv_num_per_request)) {
    return -1;
  }

  const std::size_t payload_bytes =
      FlatUpdatePayloadBytes(row_count, embedding_dim);
  if (payload_bytes == 0) {
    throw std::runtime_error("RC UPDATE gather payload has invalid shape");
  }

  std::lock_guard<std::mutex> guard(mu_);
  EnsureThreadInitializedLocked();
  const SlotHandle slot_handle = AcquireIdleSlot();
  auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
  if (!RequestPayloadFitsSlot(payload_bytes)) {
    slot.busy = false;
    throw std::runtime_error("UPDATE gather request exceeds RC request slot");
  }
  std::string error;
  if (PackFlatUpdatePayloadGather(
          keys,
          grads,
          num_rows,
          embedding_dim,
          row_indices,
          row_count,
          slot.view.payload,
          payload_bytes,
          &error) == 0) {
    slot.busy = false;
    throw std::runtime_error("RC UPDATE gather payload build failed: " + error);
  }

  RequestDescriptor descriptor;
  FillUpdateFlatDescriptor(
      &descriptor,
      slot.next_seq++,
      row_count,
      payload_bytes,
      embedding_dim,
      table_name,
      slot.view);
  descriptor.learning_rate = learning_rate;
  float* recv              = AllocateStatusReceiveBufferLocked(&slot);
  return SubmitRpcLocked(
      &slot, descriptor, slot.view.payload, payload_bytes, recv, 0, 0);
}

size_t PetPSClient::SparseGradientCommitPayloadLimit() const {
  return PutPayloadBudget(FLAGS_rdma_rc_request_slot_bytes);
}

int64_t PetPSClient::ExchangeSparseGradientCommit(const std::string& table,
                                                  const std::string& data) {
  return WaitSparseGradientCommit(SubmitSparseGradientCommit(table, data));
}

int PetPSClient::SubmitSparseGradientCommit(const std::string& table,
                                            const std::string& data) {
  {
    std::lock_guard<std::mutex> guard(mu_);
    EnsureThreadInitializedLocked();
    if (!RequestPayloadFitsSlot(data.size())) {
      throw std::runtime_error("Sparse gradient commit exceeds RDMA slot");
    }
    const auto slot_handle = AcquireIdleSlot();
    auto& slot = SlotAt(slot_handle.qp_index, slot_handle.slot_in_qp);
    RequestDescriptor descriptor;
    FillUpdateFlatDescriptor(
        &descriptor, slot.next_seq++, 0, data.size(), 0, table, slot.view);
    descriptor.op = static_cast<uint16_t>(RcOp::kSparseGradientCommit);
    descriptor.response_bytes = sizeof(int64_t);
    return SubmitRpcLocked(
        &slot,
        descriptor,
        data.data(),
        data.size(),
        nullptr,
        0,
        sizeof(int64_t));
  }
}

int64_t PetPSClient::WaitSparseGradientCommit(int rpc) {
  try {
    size_t bytes       = 0;
    int32_t status     = 0;
    const auto* result = BorrowGetResultPayload(rpc, nullptr, &bytes, &status);
    if (status != static_cast<int32_t>(RpcStatus::kOk) ||
        bytes != sizeof(int64_t)) {
      throw std::runtime_error("RDMA sparse gradient commit failed");
    }
    int64_t committed;
    std::memcpy(&committed, result, sizeof(committed));
    RevokeRPCResource(rpc);
    return committed;
  } catch (...) {
    RevokeRPCResource(rpc);
    throw;
  }
}

int PetPSClient::WaitUpdateParameter(int rpc_id) {
  if (rpc_id == 0) {
    return 0;
  }
  {
    std::lock_guard<std::mutex> guard(mu_);
    if (!PendingRpcLocked(rpc_id, nullptr)) {
      // An unknown handle is a caller error, not a completed RPC. Keep the
      // -1 contract even though WaitRPCFinish treats "already revoked" as ok.
      return -1;
    }
  }
  const std::int32_t status = WaitRPCFinish(rpc_id);
  RevokeRPCResource(rpc_id);
  return status == static_cast<std::int32_t>(RpcStatus::kOk) ? 0 : -1;
}

int PetPSClient::FakePutParameter(base::ConstArray<uint64_t> keys,
                                  float* values) {
  const int embedding_dim = FLAGS_value_size / sizeof(float);
  base::RecTensor tensor(
      values, {static_cast<int64_t>(keys.Size()), embedding_dim});
  return PutParameter(keys, tensor);
}

} // namespace petps
