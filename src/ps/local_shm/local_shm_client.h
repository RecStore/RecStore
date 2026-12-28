#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "base/array.h"
#include "base/factory.h"
#include "base/json.h"
#include "ps/base/base_client.h"
#include "ps/local_shm/local_shm_region.h"

namespace recstore {

struct LocalShmFlatGetHandle {
  static constexpr uint32_t kInvalidSlotId =
      std::numeric_limits<uint32_t>::max();

  uint32_t slot_id    = kInvalidSlotId;
  uint64_t request_id = 0;
  float* values       = nullptr;
  // Trailing key_count-byte hit mask, valid only when expect_found is set.
  uint8_t* found        = nullptr;
  int64_t num_rows      = 0;
  int64_t embedding_dim = 0;
  uint64_t output_bytes = 0;
  bool expect_found     = false;
  // Set when the wait timed out: the slot must not go back to the free queue
  // because the server may still be writing into it.
  bool quarantined = false;
};

struct LocalShmRequestProfile {
  uint32_t opcode             = 0;
  double acquire_slot_us      = 0.0;
  double enqueue_us           = 0.0;
  double wait_us              = 0.0;
  double release_us           = 0.0;
  double request_total_us     = 0.0;
  double server_queue_wait_us = 0.0;
  double server_backend_us    = 0.0;
};

struct LocalShmActiveRequestProfile {
  std::chrono::steady_clock::time_point request_start{};
  uint32_t opcode        = 0;
  double acquire_slot_us = 0.0;
  double enqueue_us      = 0.0;
  double wait_us         = 0.0;
  bool active            = false;
};

class LocalShmPSClient : public BasePSClient {
public:
  explicit LocalShmPSClient(json config);
  ~LocalShmPSClient() override;

  int64_t ExchangeSparseGradientCommit(const std::string& table,
                                       const std::string& payload) override;
  size_t SparseGradientCommitPayloadLimit() const override {
    return region_.slot_buffer_bytes() > 4096
             ? region_.slot_buffer_bytes() - 4096
             : 0;
  }

  int GetParameter(const base::ConstArray<uint64_t>& keys,
                   base::RecTensor& values) override;
  int GetParameterFlat(const base::ConstArray<uint64_t>& keys,
                       float* values,
                       int64_t num_rows,
                       int64_t embedding_dim);
  // Same request as GetParameterFlat, plus a per-row hit mask (1 = present).
  bool GetParameterFlatWithFound(
      const base::ConstArray<uint64_t>& keys,
      float* values,
      uint8_t* found,
      int64_t num_rows,
      int64_t embedding_dim) override;
  int SubmitGetParameterFlat(
      const base::ConstArray<uint64_t>& keys,
      int64_t num_rows,
      int64_t embedding_dim,
      LocalShmFlatGetHandle* handle,
      bool want_found = false);
  // Same as SubmitGetParameterFlat but enqueues on an explicit ready queue, so
  // one caller can stripe a large read across several server workers.
  int SubmitGetParameterFlatOnQueue(
      const base::ConstArray<uint64_t>& keys,
      int64_t num_rows,
      int64_t embedding_dim,
      LocalShmFlatGetHandle* handle,
      bool want_found,
      uint32_t ready_queue_id);
  int WaitGetParameterFlat(LocalShmFlatGetHandle* handle);
  void ReleaseGetParameterFlat(LocalShmFlatGetHandle* handle);
  int PutParameter(const base::ConstArray<uint64_t>& keys,
                   const base::RecTensor& values) override;
  int PutParameterFlat(const base::ConstArray<uint64_t>& keys,
                       const float* values,
                       int64_t num_rows,
                       int64_t embedding_dim);
  int UpdateParameter(const std::string& table_name,
                      const base::ConstArray<uint64_t>& keys,
                      const base::RecTensor& grads,
                      float learning_rate = 0.0f) override;
  int UpdateParameterFlat(
      const std::string& table_name,
      const base::ConstArray<uint64_t>& keys,
      const float* grads,
      int64_t num_rows,
      int64_t embedding_dim,
      float learning_rate = 0.0f);
  int InitEmbeddingTable(const std::string& table_name,
                         const EmbeddingTableConfig& config) override;
  bool GetSlotPayloadRegion(const void** base, std::size_t* bytes) const;
  uint32_t CurrentReadyQueueId() const;
  LocalShmRequestProfile GetLastRequestProfile() const;

  void Command(PSCommand command) override;

  uint64_t PrefetchParameter(const base::ConstArray<uint64_t>& keys) override;
  bool IsPrefetchDone(uint64_t prefetch_id) override;
  void WaitForPrefetch(uint64_t prefetch_id) override;
  bool
  GetPrefetchResult(uint64_t prefetch_id, base::RecTensor& values) override;

private:
  struct QuarantinedSlot {
    uint32_t slot_id;
    uint64_t request_id;
  };

  int AcquireSlot();
  // Blocking acquire that prefers free queue `free_queue_hint` and falls back
  // to the other free queues, so a client is never stuck on the empty queue of
  // a queue-heavy but slot-scarce geometry.
  int AcquireSlotOnQueue(uint32_t free_queue_hint);
  // Non-blocking acquire that tries every free queue. Used for the extra slots
  // of a pipelined read: it must never wait, or concurrent readers could all
  // hold one slot and deadlock on the next.
  int TryAcquireSlot(uint32_t free_queue_hint);
  int SubmitGetParameterFlatInternal(
      const base::ConstArray<uint64_t>& keys,
      int64_t num_rows,
      int64_t embedding_dim,
      LocalShmFlatGetHandle* handle,
      bool want_found,
      uint32_t ready_queue_id,
      int preacquired_slot);
  // Chunked get: one slot and one request per chunk, optionally pipelined
  // across `ready_queue_count()` server workers. `base_queue` is the first
  // ready queue of the stripes; callers pin it when a background helper must
  // not drift onto another process's queue.
  int PipelinedGetParameterFlat(
      const base::ConstArray<uint64_t>& keys,
      int64_t num_rows,
      int64_t embedding_dim,
      float* values,
      uint8_t* found,
      bool want_found,
      uint32_t base_queue);
  int64_t GetReadSliceRows(int64_t num_rows,
                           int64_t embedding_dim,
                           bool want_found,
                           bool* parallel) const;
  void ReleaseSlot(uint32_t slot_id);
  // Returns the slot only when the server actually finished this request.
  // After a timeout the server may still be reading the request payload or
  // writing the response, so recycling the slot would corrupt the next
  // request; the slot is quarantined instead.
  void ReleaseSlotAfterWait(uint32_t slot_id, uint64_t request_id, bool waited);
  // Records a timed-out slot so ReclaimQuarantinedSlots() can hand it back
  // once the server has finished it.
  void QuarantineSlot(uint32_t slot_id, uint64_t request_id);
  // Returns quarantined slots whose request reached kDone/kError to the free
  // queue. Safe because the server is finished with the payload; a still
  // running request (kWriting/kReady/kRunning) stays quarantined.
  size_t ReclaimQuarantinedSlots();
  bool WaitForSlot(uint32_t slot_id, uint64_t request_id);
  uint64_t NextRequestId();
  uint32_t ResolveReadyQueueId(const json& config) const;
  void ResetActiveRequestProfile() const;
  void FinalizeActiveRequestProfile(
      const LocalShmSlotHeader* header,
      const std::chrono::steady_clock::time_point& request_start) const;

public:
  // Slots waiting for the server to finish before they can return to the free
  // queue, and the total that have been handed back so far.
  uint64_t QuarantinedSlotCount() const {
    return quarantined_slots_.load(std::memory_order_relaxed);
  }
  uint64_t ReclaimedQuarantinedSlotCount() const {
    return reclaimed_quarantined_slots_.load(std::memory_order_relaxed);
  }

private:
  LocalShmRegion region_;
  std::string region_name_;
  uint32_t client_id_               = 0;
  uint32_t ready_queue_id_          = 0;
  bool thread_ready_queue_sharding_ = false;
  // Thread that constructed this client. It always keeps ready_queue_id_ so
  // rank-to-queue mapping stays deterministic; only extra threads shard.
  std::thread::id owner_thread_id_ = std::this_thread::get_id();
  // Per-client counter for extra-thread shard indices. A function-local static
  // would be shared by every client in the process and shift unrelated
  // clients (including other ranks) onto each other's queues.
  mutable std::atomic<uint32_t> next_thread_queue_{1};
  uint32_t timeout_ms_ = 30000;
  mutable std::shared_mutex table_dims_mu_;
  std::unordered_map<std::string, int64_t> table_embedding_dims_;
  struct ShmPrefetchState {
    std::vector<uint64_t> keys;
    int64_t embedding_dim = 0;
    uint32_t base_queue   = 0;
    size_t submitted_rows = 0;
    struct SubmittedChunk {
      LocalShmFlatGetHandle handle;
      size_t row_offset = 0;
      int64_t num_rows  = 0;
    };
    std::mutex mu;
    std::vector<SubmittedChunk> chunks;
  };
  std::mutex prefetch_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<ShmPrefetchState>> prefetch_map_;
  std::mutex quarantine_mu_;
  std::vector<QuarantinedSlot> quarantined_list_;
  std::atomic<uint64_t> quarantined_slots_{0};
  std::atomic<uint64_t> reclaimed_quarantined_slots_{0};
};

// Per-thread profile of the last completed local_shm request. Exposed so
// callers can see inside the shared-memory round trip (slot acquire, copy,
// wake latency, server queue wait, server work) without new timers.
LocalShmRequestProfile GetLastLocalShmRequestProfile();

} // namespace recstore
