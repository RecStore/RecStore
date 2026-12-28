#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/array.h"
#include "ps/rdma/raw_verbs_transport.h"
#include "ps/rdma/rdma_deployment.h"
#include "ps/rdma/rdma_protocol.h"

namespace petps {

struct RcTransportConfig {
  int node_id        = -1; // Dense deployment node id for this process.
  int num_servers    = 0;  // Number of server nodes in the deployment.
  int num_os_clients = 0;  // Number of client processes in the deployment.
  int shard_id       = 0;  // Logical shard served by this transport.
  int client_id      = -1; // Logical client id for response slot selection.
  int num_clients    = 1;  // Total client count expected by the server.
  int qps_per_client_per_shard   = 32; // Number of lanes per client per shard.
  int slots_per_qp               = 1; // Logical slots multiplexed on each lane.
  std::size_t request_slot_bytes = 1 << 20;  // Bytes per server request slot.
  std::size_t response_slot_bytes = 1 << 20; // Bytes per client response slot.
  std::string control_plane_host  = "127.0.0.1";
  int control_plane_port          = 25100;
  int control_plane_timeout_ms    = 30000;
  std::string namespace_token =
      "default"; // Shared-memory namespace for this run.
  std::string deployment_id;
  std::uint64_t deployment_epoch = 0;
  std::uint32_t protocol_version = recstore::kRdmaDeploymentProtocolVersion;
  std::string configuration_digest;
  std::string fabric_digest;
  recstore::ResolvedRdmaFabric fabric;
};

struct RcClientQpView {
  int qp_index                  = 0; // Lane index local to the client.
  int slot_in_qp                = 0; // Logical slot index within the lane.
  int slot_index                = 0; // Global request slot index on the server.
  void* request_slot            = nullptr; // Base address of the request slot.
  RequestDescriptor* descriptor = nullptr;
  char* payload          = nullptr; // Request payload region after descriptor.
  CommitWord* commit     = nullptr; // Commit word at end of request slot.
  void* response_slot    = nullptr; // Base address of the client response slot.
  char* response_payload = nullptr; // Response payload region before status.
  StatusWord* status     = nullptr; // Status word at end of response slot.
};

// Raised when a tracked completion (a submit-commit or response-status CQE) did
// not arrive within the wait budget: the slot's memory may still be referenced
// by the peer, so the caller must retire the lane instead of reusing the slot.
class RcTrackedCompletionTimeout : public std::runtime_error {
public:
  explicit RcTrackedCompletionTimeout(const std::string& message)
      : std::runtime_error(message) {}
};

// Raised when a response payload must not be posted because its lane was
// rebuilt after the request was accepted. The client slot now belongs to a new
// generation, so writing it would corrupt that generation's response; the
// caller must drop the response instead of completing it.
class RcLaneRebuiltDuringResponse : public std::runtime_error {
public:
  explicit RcLaneRebuiltDuringResponse(const std::string& message)
      : std::runtime_error(message) {}
};

class RcShardClientTransport {
public:
  explicit RcShardClientTransport(const RcTransportConfig& config);
  ~RcShardClientTransport();

  RcShardClientTransport(const RcShardClientTransport&)            = delete;
  RcShardClientTransport& operator=(const RcShardClientTransport&) = delete;

  RcClientQpView OpenQp(int qp_index);
  RcClientQpView OpenSlot(int qp_index, int slot_in_qp);
  void SubmitRequest(const RcClientQpView& view,
                     const RequestDescriptor& descriptor,
                     const void* payload,
                     std::size_t payload_bytes);
  void ClearRequestSlot(const RcClientQpView& view);
  // Drains at most one completion from a lane CQ without blocking. Successful
  // completions are folded into the lane's tracked-completion bookkeeping so a
  // later SubmitRequest() drain still finds them; a completion error is copied
  // into `error` and reported as true so the caller can classify and retire the
  // lane. Callers must serialize with the client submit path (PetPSClient holds
  // its mutex around both).
  bool HarvestLaneCompletion(int qp_index, RawVerbsCompletionError* error);
  // Rebuilds one lane QP after a peer-side failure and completes the bilateral
  // handshake: publish the bumped lane generation, then wait until the peer
  // rebuilds and republishes too. Returns true once the peer acknowledged
  // within --rdma_lane_rebuild_wait_ms. Callers must serialize this with the
  // submit path and the CQ harvest (PetPSClient holds its mutex). Requires a
  // single OS client per shard (num_os_clients == 1): the server side cannot
  // reset a QP that shares its CQ, so a multi-client deployment returns false
  // and keeps the terminal-dirty behaviour.
  bool RebuildLane(int qp_index);
  std::uint64_t LaneGeneration(int qp_index) const;
  std::size_t request_slot_bytes() const { return config_.request_slot_bytes; }
  std::size_t response_slot_bytes() const {
    return config_.response_slot_bytes;
  }
  const RcTransportConfig& config() const { return config_; }

private:
  struct Lane {
    std::unique_ptr<RawVerbsTransport>
        verbs; // RC QP and registered memory for this lane.
    void* lane_base =
        nullptr; // Local registered region for all slots in this lane.
    std::vector<std::uint8_t> submit_completion_pending;
    std::vector<std::uint8_t> submit_completion_ready;
    // Number of times this lane's QP was rebuilt; the value published in the
    // lane metadata so the server can observe the bump.
    std::uint64_t generation = 0;
  };

  Lane& LaneAt(int qp_index);
  const Lane& LaneAt(int qp_index) const;

  RcTransportConfig config_;
  int server_node_id_ = 0; // Global node id of the target shard server.
  std::vector<Lane> lanes_;
};

class RcShardServerTransport {
public:
  explicit RcShardServerTransport(const RcTransportConfig& config);
  ~RcShardServerTransport();

  RcShardServerTransport(const RcShardServerTransport&)            = delete;
  RcShardServerTransport& operator=(const RcShardServerTransport&) = delete;

  int TotalSlots() const;
  void RegisterLocalMemoryRegion(void* base, std::size_t bytes);
  int SlotIndex(int client_id, int qp_index, int slot_in_qp) const;
  // Unchecked variants for callers that enumerate the configured slot space.
  int SlotIndexUnchecked(int client_id, int qp_index, int slot_in_qp) const;
  void DecodeSlotIndex(
      int slot_index, int* client_id, int* qp_index, int* slot_in_qp) const;
  void* RequestSlot(int slot_index) const;
  RequestDescriptor* RequestDescriptorAt(int slot_index) const;
  char* RequestPayloadAt(int slot_index) const;
  CommitWord* RequestCommitAt(int slot_index) const;
  CommitWord* RequestCommitAtUnchecked(int slot_index) const;

  struct ResponseView {
    void* slot         = nullptr; // Base address of the client response slot.
    char* payload      = nullptr; // Response payload region.
    StatusWord* status = nullptr; // Final completion word for this response.
  };

  ResponseView OpenClientResponse(int client_id, int qp_index, int slot_in_qp);
  void CompleteResponse(int client_id,
                        int qp_index,
                        int slot_in_qp,
                        const ResponseView& response,
                        std::uint64_t seq);
  // Current response epoch of a lane. It changes on every server-side lane
  // rebuild, so a caller that captured it before posting can tell whether the
  // slot it is about to write still belongs to the same client generation.
  std::uint64_t ResponseEpoch(int client_id, int qp_index) const;
  // Largest SGE count a response payload WR toward (client_id, qp_index) may
  // carry. The device can grant fewer SGEs per WR than the requested cap, and a
  // WR above the granted value is rejected by ibv_post_send() with EINVAL.
  std::size_t MaxResponseSgesPerWr(int client_id, int qp_index) const;
  // Number of response payload posts refused because the lane was rebuilt after
  // the request was accepted (RcLaneRebuiltDuringResponse). A non-zero value is
  // direct evidence that the rebuild fence fired instead of merely that no bad
  // response reached the client.
  std::uint64_t ResponseRejectedEpochCount() const {
    return response_rejected_epoch_count_.load(std::memory_order_relaxed);
  }
  // Posts response payload rows from `sges`. Throws RcLaneRebuiltDuringResponse
  // when the lane was rebuilt after `expected_epoch` was captured: the payload
  // would land in a slot the client already released (and whose pool may have
  // handed it to a new request). Get-payload workers pass the epoch they
  // captured when the request was accepted.
  void WriteResponsePayloadSg(
      int client_id,
      int qp_index,
      int slot_in_qp,
      std::uint64_t expected_epoch,
      base::ConstArray<RawVerbsSge> sges,
      std::uint64_t response_offset,
      std::uint64_t bytes);
  void CompleteResponseStatusOnly(
      int client_id,
      int qp_index,
      int slot_in_qp,
      const ResponseView& response,
      std::uint64_t seq);
  // For each client served by `qp_index`, rebuild the server-side QP when the
  // client published a new lane generation (i.e. the client rebuilt its side).
  // Must be called from a thread that owns those lanes (the polling thread that
  // scans `qp_index`). Rebuilding requires the lane CQ to carry a single client
  // QP (num_os_clients == 1); otherwise it is skipped, because a shared CQ
  // cannot be drained safely. Returns the number of lanes rebuilt.
  int PollClientRebuildRequests(int qp_index,
                                std::vector<int>* rebuilt_client_ids = nullptr);
  const RcTransportConfig& config() const { return config_; }

private:
  struct Lane {
    std::unique_ptr<RawVerbsTransport>
        verbs;                     // RC QP and registered memory for this lane.
    void* request_slots = nullptr; // Local registered slots for all clients.
    std::vector<void*> response_staging; // Per-client-per-slot registered
                                         // response staging slots.
    std::vector<std::uint8_t> response_completion_pending;
    std::vector<std::uint8_t> response_completion_ready;
    // Last client lane generation observed per logical client id. A change
    // means the client rebuilt its side, so this side must rebuild too.
    std::vector<std::uint64_t> observed_client_generation;
    // Serializes QP reset/rebuild against payload posts from the get-payload
    // workers. A post either completes before the rebuild (its WR is flushed by
    // the reset) or observes the bumped epoch afterwards and refuses.
    std::mutex rebuild_mu;
    // Bumped on every server-side rebuild. Payload posts carry the value they
    // captured when the request was accepted.
    std::atomic<std::uint64_t> response_epoch{0};
  };

  Lane& LaneAt(int client_id, int qp_index);
  const Lane& LaneAt(int client_id, int qp_index) const;
  bool RebuildClientLaneIfStale(int client_id, int qp_index);

  RcTransportConfig config_; // Transport sizing and namespace config.
  std::vector<Lane> lanes_;  // One verbs RC lane per qp_index.
  // Local MR addresses survive QP rebuilds and are fixed until destruction.
  std::vector<void*> request_slots_;
  // Fence observability: incremented by WriteResponsePayloadSg() when it
  // refuses to post into a rebuilt lane.
  std::atomic<std::uint64_t> response_rejected_epoch_count_{0};
};

} // namespace petps
