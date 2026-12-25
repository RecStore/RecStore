#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "base/array.h"
#include "base/log.h"
#include "ps/base/shard_client.h"
#include "ps/rdma/control_plane.h"
#include "ps/rdma/rc_transport.h"
#include "ps/rdma/rdma_protocol.h"
#include "ps/rdma/rdma_status.h"

namespace petps {

class PetPSClient : public recstore::ShardClient {
public:
  explicit PetPSClient(const std::string& host, int port, int shard);
  PetPSClient(
      const std::string& host, int port, int shard, int logical_client_id);
  ~PetPSClient() override;

  void Barrier(const std::string& ss, int k);
  void InitThread();

  int64_t ExchangeSparseGradientCommit(const std::string& table,
                                       const std::string& payload) override;
  size_t SparseGradientCommitPayloadLimit() const override;
  int SubmitSparseGradientCommit(const std::string& table,
                                 const std::string& payload);
  int64_t WaitSparseGradientCommit(int rpc_id);

  int GetParameter(const base::ConstArray<uint64_t>& keys,
                   base::RecTensor& values) override;
  // `want_found` makes the server append a per-row hit mask to the response;
  // `values` must then hold ResponseBufferBytes(keys.Size(), true) bytes and
  // the mask lands right after the rows (see FixedSlotFoundMask).
  int GetParameter(base::ConstArray<uint64_t> keys,
                   float* values,
                   bool isAsync,
                   int async_req_id  = 0,
                   int embedding_dim = 0,
                   bool want_found   = false);
  bool GetParameterFlatWithFound(
      const base::ConstArray<uint64_t>& keys,
      float* values,
      uint8_t* found,
      int64_t num_rows,
      int64_t embedding_dim) override;

  std::size_t
  ResponseBufferBytes(std::size_t key_count, bool with_found = false) const;

  void* GetReceiveBuffer(size_t size);
  // Return a GetReceiveBuffer() result to the pool once the owning batch has
  // fully consumed it (after FinalizeBatchIfNeeded). Buffers not registered in
  // the pool (user-provided direct write targets) are ignored.
  void ReturnGetReceiveBuffer(const float* buffer);
  const float* BorrowGetResultPayload(
      int rpc_id,
      std::size_t* key_count,
      std::size_t* response_bytes,
      std::int32_t* status_code);
  bool QueryRPCFinished(int rpc_id);
  // Returns the server status word. Callers must use the value instead of
  // reading the slot's status buffer afterwards: the slot may already belong
  // to another thread.
  std::int32_t WaitRPCFinish(int rpc_id);
  void RevokeRPCResource(int rpc_id);
  // Snapshot only: callers must serialize submissions around this check.
  bool HasAvailableSlots(std::size_t required) const;

  int PutParameter(const std::vector<uint64_t>& keys,
                   const base::RecTensor& values);
  int PutParameter(const base::ConstArray<uint64_t>& keys,
                   const base::RecTensor& values) override;
  int InitEmbeddingTable(const std::string& table_name,
                         std::uint64_t num_embeddings,
                         std::uint64_t embedding_dim,
                         std::uint64_t table_id = 0);
  int InitEmbeddingTable(const std::string& table_name,
                         const recstore::EmbeddingTableConfig& config) override;
  int UpdateParameter(const std::string& table_name,
                      const base::ConstArray<uint64_t>& keys,
                      const base::RecTensor& grads,
                      float learning_rate = 0.0f) override;
  void Command(recstore::PSCommand command) override;
  uint64_t PrefetchParameter(const base::ConstArray<uint64_t>& keys) override;
  bool IsPrefetchDone(uint64_t prefetch_id) override;
  void WaitForPrefetch(uint64_t prefetch_id) override;
  bool
  GetPrefetchResult(uint64_t prefetch_id, base::RecTensor& values) override;
  int SubmitPutParameterFlat(base::ConstArray<uint64_t> keys,
                             const float* values,
                             std::size_t embedding_dim);
  int SubmitPutParameterFlatGather(
      const std::uint64_t* keys,
      const float* values,
      std::size_t num_rows,
      std::size_t embedding_dim,
      const std::size_t* row_indices,
      std::size_t row_count);
  int SubmitUpdateParameterFlat(
      const std::string& table_name,
      base::ConstArray<uint64_t> keys,
      const float* grads,
      std::size_t embedding_dim,
      float learning_rate = 0.0f);
  int SubmitUpdateParameterFlatGather(
      const std::string& table_name,
      const std::uint64_t* keys,
      const float* grads,
      std::size_t num_rows,
      std::size_t embedding_dim,
      const std::size_t* row_indices,
      std::size_t row_count,
      float learning_rate = 0.0f);
  int WaitUpdateParameter(int rpc_id);
  int FakePutParameter(base::ConstArray<uint64_t> keys, float* values);

private:
  // Test-only hook onto the lane rebuild path (defined in
  // src/test/ps/rdma/petps_integration_test.cpp); production code has no
  // use for forcing a rebuild of healthy lanes.
  friend struct PetPSClientTestAccess;

  struct SlotContext {
    RcClientQpView view;            // Local request/response slot view.
    std::uint64_t next_seq = 1;     // Monotonic request sequence for this lane.
    bool busy              = false; // True while one RPC is in flight.
    // Receive target for the server-written status word. A slot hosts at most
    // one in-flight RPC, so the buffer is reused with the slot instead of
    // being allocated per RPC.
    alignas(4) char status_buffer[sizeof(std::int32_t)] = {};
  };

  // Not copyable or movable: the lane state holds atomics and the vector that
  // owns these is built in place by InitializeTransport.
  struct QpContext {
    int qp_index = 0;
    std::vector<SlotContext> slots;
    // Lane state. `dirty` means the lane is not currently serviceable: waiters
    // fail fast and AcquireIdleSlot skips it. `dead` is terminal (the rebuild
    // budget is exhausted). `rebuildable` marks a cause a QP rebuild can cure,
    // so a degraded lane is rebuilt lazily on the next acquire.
    std::atomic<bool> dirty{false};
    std::atomic<bool> dead{false};
    std::atomic<bool> rebuildable{false};
    // True while the background worker owns the lane's QP. Submits, CQ
    // harvest and revoke skip the lane until the worker clears it, so the
    // rebuild may run without mu_ blocking every other lane.
    std::atomic<bool> rebuilding{false};
    int rebuild_attempts     = 0; // Guarded by mu_.
    std::uint64_t generation = 0; // Guarded by mu_.
    // Bumped on every successful rebuild. A waiter snapshots it at submit time
    // (PendingRpc::lane_epoch); a mismatch means the rebuild already released
    // and may have reused the waiter's slot, so the waiter must fail fast
    // instead of waiting out its budget on a slot it no longer owns.
    std::atomic<std::uint64_t> epoch{0};
    // Earliest steady-clock time the next lazy rebuild may run (cooldown so a
    // sustained outage does not burn the budget on every acquire). Guarded by
    // mu_.
    std::chrono::steady_clock::time_point next_rebuild_at{};
  };

  struct PendingRpc {
    int qp_index               = -1;      // Lane used for this pending RPC.
    int slot_in_qp             = -1;      // Logical slot within the lane.
    int slot_index             = -1;      // Global request slot index.
    std::uint64_t seq          = 0;       // Sequence number written into slot.
    float* recv_buffer         = nullptr; // User-visible response buffer.
    std::size_t key_count      = 0;       // Number of keys in this RPC.
    std::size_t response_bytes = 0;       // Response payload bytes (rows+mask).
    std::size_t found_bytes    = 0; // Mask bytes included in response_bytes.
    std::uint64_t lane_epoch   = 0; // QpContext::epoch at submit time.
    // Set when a lane rebuild discarded this RPC before its response arrived.
    // The entry is kept (not erased) so every waiter path reports an error
    // instead of a missing entry that looks like success; the slot was already
    // released by the rebuild, so RevokeRPCResource must not touch it.
    bool failed = false;
  };

  struct ProfileCounters {
    std::atomic<std::uint64_t> acquire_qp_count{0};
    std::atomic<std::uint64_t> acquire_qp_failures{0};
    std::atomic<std::uint64_t> submit_rpc_count{0};
    std::atomic<std::uint64_t> wait_rpc_count{0};
    std::atomic<std::uint64_t> revoke_rpc_count{0};
    std::atomic<std::uint64_t> submit_request_ns{0};
    std::atomic<std::uint64_t> wait_status_ns{0};
    std::atomic<std::uint64_t> copy_response_ns{0};
    std::atomic<std::uint64_t> revoke_resource_ns{0};
    std::atomic<std::uint64_t> response_bytes_copied{0};
    std::atomic<std::uint64_t> pending_rpc_peak{0};
    std::atomic<std::uint64_t> pending_rpc_samples{0};
    std::atomic<std::uint64_t> pending_rpc_sum{0};
    std::atomic<std::uint64_t> pending_rpc_last{0};
    std::atomic<std::uint64_t> next_report_ns{0};
  };

  void InitializeTransport();
  struct SlotHandle {
    int qp_index   = -1;
    int slot_in_qp = -1;
  };
  SlotHandle AcquireIdleSlot();
  // Waits for the slot status word, running the slow-path health probe after
  // the configured delay and failing fast with ShardUnreachableError once the
  // lane is dirty.
  std::int32_t WaitForStatusWord(int qp_index,
                                 const StatusWord* status,
                                 std::uint64_t seq,
                                 std::uint64_t lane_epoch);
  // Queries the control plane about this shard at most once per probe
  // interval; when the verdict is Dead the lane is retired and
  // ShardUnreachableError is thrown.
  void MaybeProbeShardHealth(int qp_index, std::int64_t waited_ms);
  // Applies a shard health verdict to one lane. Dead retires the lane and
  // throws; any other verdict only logs.
  void ApplyShardHealthVerdict(int qp_index,
                               const RdmaServerHealthSnapshot& snapshot,
                               std::int64_t waited_ms,
                               bool cached);
  // Marks the lane as unusable for its waiters: its slots are not reused and
  // its waiters fail fast. `reason` is wait_timeout, health_dead, drain_timeout
  // or cq_<class>. `rebuildable` tells the lazy-rebuild path whether a QP
  // rebuild could cure this cause; it defaults to false so only call sites that
  // recognize a peer-side failure opt in (local/protocol faults must not).
  void MarkLaneDirty(int qp_index,
                     const char* reason,
                     const RdmaServerHealthSnapshot* snapshot,
                     std::int64_t waited_ms,
                     bool rebuildable = false);
  // Reserves a rebuild attempt for a degraded lane and marks it rebuilding.
  // Returns false when the lane is dead, already being rebuilt, not
  // rebuildable, cooling down, or out of budget. Requires mu_.
  bool BeginLaneRebuildLocked(int qp_index, bool schedule_async);
  // Applies the outcome of a rebuild attempt. `error` is empty on success.
  // Requires mu_ and a matching BeginLaneRebuildLocked().
  void
  FinishLaneRebuildLocked(int qp_index, bool rebuilt, const std::string& error);
  // Rebuild worker: drains the queue and runs RebuildLane() outside mu_ so
  // submits on healthy lanes keep moving.
  void RebuildWorkerLoop();
  void StartRebuildWorkerLocked();
  // Rebuilds one degraded lane inline. Used by tests to force a rebuild of
  // healthy lanes; production schedules through the worker instead. Requires
  // mu_.
  bool TryRebuildLaneLocked(int qp_index);
  // Retires the lane on a CQ completion error and throws: peer-side failures
  // (retry exhaustion, flushes) surface as ShardUnreachableError, local or
  // rejected operations keep their typed raw-verbs error.
  [[noreturn]] void FailLaneOnCompletionError(
      int qp_index,
      const RawVerbsCompletionError& error,
      std::int64_t waited_ms);
  SlotContext& SlotAt(int qp_index, int slot_in_qp);
  const SlotContext& SlotAt(int qp_index, int slot_in_qp) const;
  void EnsureThreadInitializedLocked() const;
  bool PendingRpcLocked(int rpc_id, PendingRpc* pending) const;
  // True when `rpc_id` was discarded by a lane rebuild. Requires mu_.
  bool RpcFailedLocked(int rpc_id) const;
  bool RequestPayloadFitsSlot(std::size_t payload_bytes) const;
  float* AllocateStatusReceiveBufferLocked(SlotContext* slot);
  void MaybeReportProfile();
  void FillGetDescriptor(
      RequestDescriptor* descriptor,
      std::uint64_t seq,
      std::size_t key_count,
      std::size_t response_bytes,
      std::size_t value_size,
      const RcClientQpView& view,
      bool with_found = false) const;
  void FillPutDescriptor(RequestDescriptor* descriptor,
                         std::uint64_t seq,
                         std::size_t key_count,
                         std::size_t payload_bytes,
                         const RcClientQpView& view) const;
  void FillUpdateDescriptor(
      RequestDescriptor* descriptor,
      std::uint64_t seq,
      std::size_t key_count,
      std::size_t payload_bytes,
      const std::string& table_name,
      const RcClientQpView& view) const;
  void FillPutFlatDescriptor(
      RequestDescriptor* descriptor,
      std::uint64_t seq,
      std::size_t key_count,
      std::size_t payload_bytes,
      std::size_t embedding_dim,
      const RcClientQpView& view) const;
  void FillUpdateFlatDescriptor(
      RequestDescriptor* descriptor,
      std::uint64_t seq,
      std::size_t key_count,
      std::size_t payload_bytes,
      std::size_t embedding_dim,
      const std::string& table_name,
      const RcClientQpView& view) const;
  void FillInitTableDescriptor(RequestDescriptor* descriptor,
                               std::uint64_t seq,
                               const std::string& table_name,
                               const RcClientQpView& view) const;
  // Requires `mu_` (every call site holds it). Never waits for the RPC here:
  // the status wait must run outside `mu_` because WaitForStatusWord harvests
  // the lane CQ under that mutex.
  int SubmitRpcLocked(
      SlotContext* slot,
      const RequestDescriptor& descriptor,
      const void* payload,
      std::size_t payload_bytes,
      float* recv_buffer,
      std::size_t key_count,
      std::size_t response_bytes,
      std::size_t found_bytes = 0);

  struct PrefetchState {
    int rpc_id            = -1;      // In-flight async GET handle.
    float* recv_buffer    = nullptr; // Response buffer for the async GET.
    std::size_t key_count = 0;
    int64_t embedding_dim = 0;
  };

  std::string namespace_token_; // Shared-memory namespace token.
  int shard_              = 0;
  int explicit_client_id_ = -1; // Optional logical client id override.
  int client_id_          = -1; // Logical client id derived from global id.
  RcTransportConfig config_;    // Transport slot sizing and shard config.
  std::unique_ptr<RcShardClientTransport> transport_; // Slot transport owner.
  // Control-plane connection shared by the init handshake and the slow-path
  // health probes.
  std::unique_ptr<RdmaControlPlaneClient> control_plane_;
  std::vector<QpContext> qps_; // One context per client-side QP lane.
  std::vector<std::vector<char>>
      receive_buffers_; // All heap-backed response buffers ever allocated.
                        // Element data() pointers stay stable for the buffer
                        // lifetime, so they can be pooled by index.
  std::vector<std::size_t>
      receive_buffer_free_; // Indices into receive_buffers_ idle for reuse
                            // (LIFO). Avoids a fresh mmap + zero-fill +
                            // page-fault every batch on the submit path.
  std::unordered_map<const char*, std::size_t>
      receive_buffer_index_; // data() pointer -> receive_buffers_ index, used
                             // to return a buffer to the pool at revoke time.
  std::unordered_map<int, PendingRpc> pending_rpcs_; // In-flight RPC table.
  mutable std::mutex mu_; // Guards transport setup and pending RPC state.
  // Lane rebuild queue. Kept separate from mu_ so enqueueing cannot be
  // delayed by an in-progress submit, and the worker can wait without mu_.
  std::mutex rebuild_mu_;
  std::condition_variable rebuild_cv_;
  std::vector<int> rebuild_queue_;
  std::atomic<bool> rebuild_stop_{false};
  bool rebuild_worker_started_ = false;
  std::thread rebuild_worker_;
  std::atomic<int> next_rpc_id_{1}; // Monotonic RPC handle generator.
  std::mutex prefetch_mu_;          // Guards the prefetch handle table.
  std::unordered_map<uint64_t, PrefetchState> prefetches_;
  uint64_t next_prefetch_id_ = 1;
  ProfileCounters profile_;
  bool thread_initialized_ = false; // Set after InitThread has run.
  // Slow path: shared by all lanes because shard health is per-shard.
  RdmaSlowPathProbeGate health_probe_gate_;
};

} // namespace petps
