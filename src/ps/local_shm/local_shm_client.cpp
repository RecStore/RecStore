#include "ps/local_shm/local_shm_client.h"
#include "ps/local_shm/local_shm_futex.h"
#include "ps/local_shm/local_shm_queue.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <unistd.h>
#include <vector>

namespace recstore {

namespace {

std::size_t InitTablePayloadBytes(const std::string& table_name) {
  return table_name.size() + sizeof(uint64_t) * 3;
}

std::size_t GetPayloadBytes(std::size_t key_count) {
  return sizeof(uint64_t) * key_count;
}

std::size_t
GetFlatPayloadBytes(std::size_t key_count, std::size_t embedding_dim) {
  return sizeof(uint64_t) * key_count +
         sizeof(float) * key_count * embedding_dim;
}

std::size_t PutPayloadBytes(std::size_t key_count, std::size_t embedding_dim) {
  return sizeof(uint64_t) * key_count +
         sizeof(float) * key_count * embedding_dim;
}

std::size_t UpdateFlatPayloadBytes(const std::string& table_name,
                                   std::size_t key_count,
                                   std::size_t embedding_dim) {
  return table_name.size() + sizeof(uint64_t) * key_count +
         sizeof(float) * key_count * embedding_dim;
}

uint64_t SteadyNowNs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

double NsToUs(uint64_t ns) { return static_cast<double>(ns) / 1000.0; }

thread_local LocalShmRequestProfile g_last_request_profile;
thread_local LocalShmActiveRequestProfile g_active_request_profile;

void ResetFlatGetHandle(LocalShmFlatGetHandle* handle) {
  if (handle == nullptr) {
    return;
  }
  handle->slot_id       = LocalShmFlatGetHandle::kInvalidSlotId;
  handle->request_id    = 0;
  handle->values        = nullptr;
  handle->num_rows      = 0;
  handle->embedding_dim = 0;
  handle->output_bytes  = 0;
  handle->found         = nullptr;
  handle->expect_found  = false;
  // The slot was either returned or moved to the quarantine list, where
  // ReclaimQuarantinedSlots() hands it back after the server finishes; either
  // way this handle no longer refers to it and must be reusable.
  handle->quarantined = false;
}

bool IsFlatGetHandleClear(const LocalShmFlatGetHandle& handle) {
  return handle.slot_id == LocalShmFlatGetHandle::kInvalidSlotId &&
         handle.request_id == 0 && handle.values == nullptr &&
         handle.found == nullptr && !handle.expect_found &&
         handle.num_rows == 0 && handle.embedding_dim == 0 &&
         handle.output_bytes == 0 && !handle.quarantined;
}

void MarkError(LocalShmSlotHeader* header, LocalStatusCode code) {
  header->status_code = static_cast<uint32_t>(code);
  header->state.store(static_cast<uint32_t>(LocalSlotState::kError));
}

void MarkActiveRequestOpcode(uint32_t opcode) {
  if (!g_active_request_profile.active) {
    return;
  }
  g_active_request_profile.opcode = opcode;
}

uint32_t ReadQueueSelector(const json& config, uint32_t fallback) {
  if (config.contains("ready_queue_index")) {
    return config["ready_queue_index"].get<uint32_t>();
  }
  if (config.contains("client_rank")) {
    return config["client_rank"].get<uint32_t>();
  }
  if (config.contains("rank")) {
    return config["rank"].get<uint32_t>();
  }
  if (config.contains("local_rank")) {
    return config["local_rank"].get<uint32_t>();
  }
  if (const char* env = std::getenv("RECSTORE_LOCAL_SHM_READY_QUEUE_INDEX")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if (const char* env = std::getenv("LOCAL_RANK")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if (const char* env = std::getenv("RANK")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  return fallback;
}

// A pinned queue means the caller wants every request of this client on one
// server worker; that predates the sharded default, so keep it.
bool HasPinnedReadyQueue(const json& config) {
  return config.contains("ready_queue_index") ||
         std::getenv("RECSTORE_LOCAL_SHM_READY_QUEUE_INDEX") != nullptr;
}

// Large reads are split into smaller requests so several ready queues can
// serve them at once; below this size one request is cheaper.
constexpr int64_t kParallelReadMinKeys = 4096;
// Upper bound on the read fan-out of a single caller. A higher value only adds
// in-flight slots and futex traffic without giving the server more parallelism.
constexpr uint32_t kMaxReadFanout = 8;

} // namespace

LocalShmPSClient::LocalShmPSClient(json config) : BasePSClient(config) {
  region_name_ = config.value("region_name", "recstore_local_ps");
  timeout_ms_  = config.value("client_timeout_ms", 30000);
  client_id_   = static_cast<uint32_t>(::getpid());
  if (!region_.Attach(region_name_)) {
    LOG(WARNING) << "LocalShmPSClient failed to attach region " << region_name_;
    return;
  }
  ready_queue_id_ = ResolveReadyQueueId(config);
  // The server runs one worker per ready queue, so spread client threads over
  // them unless the caller pinned a specific queue.
  thread_ready_queue_sharding_ =
      config.value("thread_ready_queue_sharding", !HasPinnedReadyQueue(config));
  LOG(INFO) << "LocalShmPSClient attached region=" << region_name_
            << " pid=" << ::getpid() << " client_id=" << client_id_
            << " timeout_ms=" << timeout_ms_
            << " ready_queue_count=" << region_.ready_queue_count()
            << " ready_queue_id=" << ready_queue_id_
            << " thread_ready_queue_sharding=" << thread_ready_queue_sharding_;
}

LocalShmPSClient::~LocalShmPSClient() {
  // Async prefetch lambdas call GetParameter(), which can touch quarantine_mu_
  // and quarantined_list_. Those members are declared after prefetch_map_, so
  // the implicit destructor would destroy them before the futures are
  // destroyed and waited on. Drain every future here, while all members are
  // still alive, so no worker can run into a destroyed member.
  std::unordered_map<uint64_t, std::future<base::RecTensor>> pending;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    pending.swap(prefetch_map_);
  }
  // wait() only blocks; unlike get() it does not rethrow the task's exception.
  for (auto& entry : pending) {
    if (entry.second.valid()) {
      entry.second.wait();
    }
  }
}

int LocalShmPSClient::GetParameter(const base::ConstArray<uint64_t>& keys,
                                   base::RecTensor& values) {
  if (!IsFloatEmbeddingValues(values, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  const int64_t n = keys.Size();
  if (n == 0) {
    return 0;
  }
  const int64_t D = values.shape(1);
  return PipelinedGetParameterFlat(
      keys,
      n,
      D,
      values.data_as<float>(),
      nullptr,
      false,
      CurrentReadyQueueId());
}

bool LocalShmPSClient::GetSlotPayloadRegion(const void** base,
                                            std::size_t* bytes) const {
  if (base == nullptr || bytes == nullptr) {
    return false;
  }
  *base  = nullptr;
  *bytes = 0;
  if (!region_.IsOpen() || region_.slot_count() == 0 ||
      region_.slot_buffer_bytes() == 0) {
    return false;
  }
  *base  = region_.slot_payload(0);
  *bytes = static_cast<std::size_t>(region_.slot_count()) *
           AlignUp(region_.slot_buffer_bytes());
  return *base != nullptr && *bytes > 0;
}

int LocalShmPSClient::GetParameterFlat(
    const base::ConstArray<uint64_t>& keys,
    float* values,
    int64_t num_rows,
    int64_t embedding_dim) {
  if (values == nullptr) {
    LOG(ERROR) << "LocalShmPSClient::GetParameter invalid_state"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " key_count="
               << num_rows << " embedding_dim=" << embedding_dim;
    return -1;
  }
  return PipelinedGetParameterFlat(
      keys,
      num_rows,
      embedding_dim,
      values,
      nullptr,
      false,
      CurrentReadyQueueId());
}

bool LocalShmPSClient::GetParameterFlatWithFound(
    const base::ConstArray<uint64_t>& keys,
    float* values,
    uint8_t* found,
    int64_t num_rows,
    int64_t embedding_dim) {
  if (values == nullptr || found == nullptr) {
    LOG(ERROR) << "LocalShmPSClient::GetParameterFlatWithFound invalid_state"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " key_count="
               << num_rows << " embedding_dim=" << embedding_dim;
    return false;
  }
  if (num_rows == 0) {
    return true;
  }
  return PipelinedGetParameterFlat(
             keys,
             num_rows,
             embedding_dim,
             values,
             found,
             true,
             CurrentReadyQueueId()) == 0;
}

int64_t LocalShmPSClient::GetReadSliceRows(
    int64_t num_rows,
    int64_t embedding_dim,
    bool want_found,
    bool* parallel) const {
  *parallel = false;
  const std::size_t per_key =
      sizeof(uint64_t) +
      sizeof(float) * static_cast<std::size_t>(embedding_dim) +
      (want_found ? 1 : 0);
  const int64_t max_rows_per_slot =
      static_cast<int64_t>(region_.slot_buffer_bytes() / per_key);
  if (max_rows_per_slot <= 0) {
    return 0;
  }
  int64_t slice_rows        = std::min<int64_t>(max_rows_per_slot, num_rows);
  const int64_t queue_count = static_cast<int64_t>(region_.ready_queue_count());
  // Split by the slot limit only when a batch really needs several requests;
  // splitting a small batch would trade one round trip for several.
  if (queue_count > 1 &&
      (num_rows > max_rows_per_slot || num_rows >= kParallelReadMinKeys)) {
    *parallel                   = true;
    const int64_t target_slices = std::min<int64_t>(
        std::min<int64_t>(queue_count, kMaxReadFanout), num_rows);
    slice_rows = std::min<int64_t>(
        max_rows_per_slot,
        std::max<int64_t>(1, (num_rows + target_slices - 1) / target_slices));
  }
  return slice_rows;
}

int LocalShmPSClient::PipelinedGetParameterFlat(
    const base::ConstArray<uint64_t>& keys,
    int64_t num_rows,
    int64_t embedding_dim,
    float* values,
    uint8_t* found,
    bool want_found,
    uint32_t base_queue) {
  if (num_rows == 0) {
    return 0;
  }
  if (!region_.IsOpen() || values == nullptr || embedding_dim < 0 ||
      keys.Size() != static_cast<std::size_t>(num_rows)) {
    LOG(ERROR) << "LocalShmPSClient::PipelinedGetParameterFlat invalid_state"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_
               << " key_count=" << keys.Size() << " num_rows=" << num_rows
               << " embedding_dim=" << embedding_dim;
    return -1;
  }

  ResetActiveRequestProfile();
  g_active_request_profile.active        = true;
  g_active_request_profile.request_start = std::chrono::steady_clock::now();

  if (embedding_dim == 0) {
    // The server derives the width for dimension-less requests, so the slice
    // size is unknown here; keep the single request the async API exposes.
    if (want_found) {
      LOG(ERROR) << "LocalShmPSClient::GetParameterFlatWithFound"
                 << " unsupported_for_dynamic_dim"
                 << " pid=" << static_cast<int>(::getpid())
                 << " backend=local_shm" << " region_name=" << region_name_
                 << " key_count=" << num_rows;
      return -1;
    }
    LocalShmFlatGetHandle handle;
    if (SubmitGetParameterFlatOnQueue(
            keys, num_rows, 0, &handle, false, base_queue) != 0) {
      return -1;
    }
    const int wait_rc = WaitGetParameterFlat(&handle);
    if (wait_rc == 0 && handle.output_bytes > 0) {
      std::memcpy(
          values, handle.values, static_cast<std::size_t>(handle.output_bytes));
    }
    ReleaseGetParameterFlat(&handle);
    return wait_rc;
  }

  bool parallel = false;
  const int64_t slice_rows =
      GetReadSliceRows(num_rows, embedding_dim, want_found, &parallel);
  if (slice_rows <= 0) {
    LOG(ERROR) << "LocalShmPSClient::PipelinedGetParameterFlat slot_too_small"
               << " slot_buffer_bytes=" << region_.slot_buffer_bytes()
               << " embedding_dim=" << embedding_dim;
    return -1;
  }
  const int64_t num_slices   = (num_rows + slice_rows - 1) / slice_rows;
  const uint32_t queue_count = region_.ready_queue_count();
  // One in-flight request per queued slice keeps every server worker busy
  // without holding more slots than a caller can usefully consume.
  const std::size_t window =
      parallel
          ? static_cast<std::size_t>(std::min<int64_t>(
                num_slices,
                std::min<int64_t>(
                    static_cast<int64_t>(queue_count), kMaxReadFanout)))
          : 1;

  struct InflightGet {
    LocalShmFlatGetHandle handle;
    int64_t start = 0;
    int64_t rows  = 0;
  };
  std::deque<InflightGet> inflight;
  int64_t next_start = 0;
  bool failed        = false;

  while (next_start < num_rows || !inflight.empty()) {
    while (!failed && next_start < num_rows && inflight.size() < window) {
      const int64_t rows = std::min<int64_t>(slice_rows, num_rows - next_start);
      const uint32_t slice_queue =
          static_cast<uint32_t>((next_start / slice_rows) % queue_count);
      // Take the free slot from the same shard queue this slice is submitted
      // to, so the server worker that owns the slot also owns the request.
      const uint32_t queue_id = (base_queue + slice_queue) % queue_count;
      int slot                = -1;
      if (!inflight.empty() && window > 1) {
        // Extra slots are taken without waiting: if the region is saturated,
        // finish the requests already in flight instead of blocking all
        // readers out of their free queues.
        slot = TryAcquireSlot(queue_id);
        if (slot < 0) {
          break;
        }
      }
      InflightGet item;
      item.start = next_start;
      item.rows  = rows;
      base::ConstArray<uint64_t> chunk_keys(
          keys.Data() + next_start, static_cast<int>(rows));
      if (SubmitGetParameterFlatInternal(
              chunk_keys,
              rows,
              embedding_dim,
              &item.handle,
              want_found,
              queue_id,
              slot) != 0) {
        failed = true;
        break;
      }
      inflight.push_back(item);
      next_start += rows;
    }
    if (inflight.empty()) {
      break;
    }
    InflightGet item = inflight.front();
    inflight.pop_front();
    const int wait_rc = WaitGetParameterFlat(&item.handle);
    if (wait_rc == 0) {
      const std::size_t values_bytes =
          sizeof(float) * static_cast<std::size_t>(item.rows) *
          static_cast<std::size_t>(embedding_dim);
      std::memcpy(values + item.start * embedding_dim,
                  item.handle.values,
                  values_bytes);
      if (want_found) {
        std::memcpy(found + item.start,
                    item.handle.found,
                    static_cast<std::size_t>(item.rows));
      }
    } else {
      failed = true;
    }
    ReleaseGetParameterFlat(&item.handle);
  }
  return (failed || next_start != num_rows) ? -1 : 0;
}

int LocalShmPSClient::SubmitGetParameterFlat(
    const base::ConstArray<uint64_t>& keys,
    int64_t num_rows,
    int64_t embedding_dim,
    LocalShmFlatGetHandle* handle,
    bool want_found) {
  return SubmitGetParameterFlatInternal(
      keys,
      num_rows,
      embedding_dim,
      handle,
      want_found,
      CurrentReadyQueueId(),
      -1);
}

int LocalShmPSClient::SubmitGetParameterFlatOnQueue(
    const base::ConstArray<uint64_t>& keys,
    int64_t num_rows,
    int64_t embedding_dim,
    LocalShmFlatGetHandle* handle,
    bool want_found,
    uint32_t ready_queue_id) {
  const uint32_t queue_count = region_.ready_queue_count();
  if (queue_count == 0) {
    return -1;
  }
  return SubmitGetParameterFlatInternal(
      keys,
      num_rows,
      embedding_dim,
      handle,
      want_found,
      ready_queue_id % queue_count,
      -1);
}

int LocalShmPSClient::SubmitGetParameterFlatInternal(
    const base::ConstArray<uint64_t>& keys,
    int64_t num_rows,
    int64_t embedding_dim,
    LocalShmFlatGetHandle* handle,
    bool want_found,
    uint32_t ready_queue_id,
    int preacquired_slot) {
  const auto release_preacquired = [&]() {
    if (preacquired_slot >= 0 && region_.IsOpen()) {
      ReleaseSlot(static_cast<uint32_t>(preacquired_slot));
    }
  };
  if (handle == nullptr) {
    LOG(ERROR) << "LocalShmPSClient::SubmitGetParameterFlat null_handle"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_;
    release_preacquired();
    return -1;
  }
  if (!IsFlatGetHandleClear(*handle)) {
    LOG(ERROR) << "LocalShmPSClient::SubmitGetParameterFlat handle_not_clear"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " slot_id="
               << handle->slot_id << " request_id=" << handle->request_id
               << " output_bytes=" << handle->output_bytes;
    release_preacquired();
    return -1;
  }
  if (!region_.IsOpen()) {
    LOG(ERROR) << "LocalShmPSClient::SubmitGetParameterFlat invalid_state"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " key_count="
               << num_rows << " embedding_dim=" << embedding_dim;
    release_preacquired();
    return -1;
  }
  if (num_rows < 0 || keys.Size() != static_cast<size_t>(num_rows)) {
    LOG(ERROR) << "LocalShmPSClient::SubmitGetParameterFlat invalid_row_count"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_
               << " key_count=" << keys.Size() << " num_rows=" << num_rows
               << " embedding_dim=" << embedding_dim;
    release_preacquired();
    return -1;
  }
  if (embedding_dim < 0) {
    LOG(ERROR)
        << "LocalShmPSClient::SubmitGetParameterFlat invalid_embedding_dim"
        << " pid=" << static_cast<int>(::getpid()) << " backend=local_shm"
        << " region_name=" << region_name_
        << " ready_queue_id=" << ready_queue_id_ << " key_count=" << num_rows
        << " embedding_dim=" << embedding_dim;
    release_preacquired();
    return -1;
  }

  const int slot = preacquired_slot >= 0 ? preacquired_slot
                                         : AcquireSlotOnQueue(ready_queue_id);
  if (slot < 0) {
    LOG(ERROR) << "LocalShmPSClient::SubmitGetParameterFlat acquire_slot_failed"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " key_count="
               << num_rows << " embedding_dim=" << embedding_dim;
    return -1;
  }

  auto* header  = region_.slot_header(static_cast<uint32_t>(slot));
  auto* payload = region_.slot_payload(static_cast<uint32_t>(slot));
  const std::size_t input_bytes = GetPayloadBytes(keys.Size());
  const std::size_t payload_bytes =
      GetFlatPayloadBytes(
          keys.Size(), static_cast<std::size_t>(embedding_dim)) +
      (want_found ? keys.Size() : 0);
  if (payload_bytes > region_.slot_buffer_bytes()) {
    LOG(ERROR)
        << "LocalShmPSClient::SubmitGetParameterFlat input_too_large"
        << " pid=" << static_cast<int>(::getpid()) << " backend=local_shm"
        << " region_name=" << region_name_
        << " ready_queue_id=" << ready_queue_id_ << " key_count=" << num_rows
        << " embedding_dim=" << embedding_dim << " slot_id=" << slot
        << " input_bytes=" << input_bytes << " payload_bytes=" << payload_bytes
        << " slot_buffer_bytes=" << region_.slot_buffer_bytes();
    MarkError(header, LocalStatusCode::kBufferTooSmall);
    ReleaseSlot(static_cast<uint32_t>(slot));
    return -1;
  }

  const uint64_t request_id = NextRequestId();
  header->opcode            = static_cast<uint32_t>(
      want_found ? LocalOpcode::kGetWithFound : LocalOpcode::kGet);
  MarkActiveRequestOpcode(header->opcode);
  header->status_code       = static_cast<uint32_t>(LocalStatusCode::kOk);
  header->client_id         = client_id_;
  header->request_id        = request_id;
  header->client_pid        = static_cast<int64_t>(::getpid());
  header->table_name_len    = 0;
  header->key_count         = static_cast<uint32_t>(num_rows);
  header->embedding_dim     = static_cast<uint32_t>(embedding_dim);
  header->learning_rate     = 0.0f;
  header->input_bytes       = input_bytes;
  header->output_bytes      = 0;
  header->server_seen_epoch = region_.control()->server_epoch;
  header->error_message_len = 0;
  header->client_enqueue_timestamp_ns = 0;
  header->server_dequeue_timestamp_ns = 0;
  header->server_backend_duration_us  = 0;

  if (keys.Size() > 0) {
    std::memcpy(payload, keys.Data(), input_bytes);
  }
  header->state.store(static_cast<uint32_t>(LocalSlotState::kReady));
  const auto enqueue_start            = std::chrono::steady_clock::now();
  header->client_enqueue_timestamp_ns = SteadyNowNs();
  auto* ready_header = region_.ready_queue_header(ready_queue_id);
  CHECK(LocalShmQueueEnqueue(ready_header,
                             region_.ready_queue_cells(ready_queue_id),
                             static_cast<uint32_t>(slot)));
  FutexWakeOne(&ready_header->enqueue_pos);
  if (g_active_request_profile.active) {
    g_active_request_profile.enqueue_us =
        std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
            std::chrono::steady_clock::now() - enqueue_start)
            .count();
  }

  handle->slot_id       = static_cast<uint32_t>(slot);
  handle->request_id    = request_id;
  handle->values        = nullptr;
  handle->found         = nullptr;
  handle->expect_found  = want_found;
  handle->num_rows      = num_rows;
  handle->embedding_dim = embedding_dim;
  handle->output_bytes  = 0;
  return 0;
}

int LocalShmPSClient::WaitGetParameterFlat(LocalShmFlatGetHandle* handle) {
  if (handle == nullptr) {
    LOG(ERROR) << "LocalShmPSClient::WaitGetParameterFlat null_handle"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_;
    return -1;
  }
  if (handle->slot_id == LocalShmFlatGetHandle::kInvalidSlotId ||
      handle->request_id == 0) {
    LOG(ERROR) << "LocalShmPSClient::WaitGetParameterFlat invalid_handle"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " slot_id="
               << handle->slot_id << " request_id=" << handle->request_id;
    return -1;
  }
  if (handle->values != nullptr) {
    LOG(ERROR) << "LocalShmPSClient::WaitGetParameterFlat already_waited"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " slot_id="
               << handle->slot_id << " request_id=" << handle->request_id;
    return -1;
  }

  auto* header          = region_.slot_header(handle->slot_id);
  const auto wait_start = std::chrono::steady_clock::now();
  const bool ok         = WaitForSlot(handle->slot_id, handle->request_id);
  if (g_active_request_profile.active) {
    g_active_request_profile.wait_us =
        std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
            std::chrono::steady_clock::now() - wait_start)
            .count();
  }
  if (!ok) {
    // Timed out: the server may still be writing this slot. Keep it out of the
    // free queue so no other request can reuse the payload mid-flight.
    handle->quarantined = true;
    LOG(ERROR) << "LocalShmPSClient::WaitGetParameterFlat wait_failed"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_
               << " slot_id=" << handle->slot_id
               << " request_id=" << handle->request_id << " quarantined=true";
    return -1;
  }
  if (header->status_code != static_cast<uint32_t>(LocalStatusCode::kOk)) {
    LOG(ERROR) << "LocalShmPSClient::WaitGetParameterFlat request_failed"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " slot_id="
               << handle->slot_id << " request_id=" << handle->request_id
               << " status_code=" << header->status_code;
    return -1;
  }

  if (handle->embedding_dim > 0) {
    const std::size_t expected_output_bytes =
        sizeof(float) * static_cast<std::size_t>(handle->num_rows) *
            static_cast<std::size_t>(handle->embedding_dim) +
        (handle->expect_found ? static_cast<std::size_t>(handle->num_rows) : 0);
    if (header->output_bytes != expected_output_bytes) {
      LOG(ERROR)
          << "LocalShmPSClient::WaitGetParameterFlat output_size_mismatch"
          << " pid=" << static_cast<int>(::getpid()) << " backend=local_shm"
          << " region_name=" << region_name_ << " ready_queue_id="
          << ready_queue_id_ << " slot_id=" << handle->slot_id
          << " request_id=" << handle->request_id
          << " expected_output_bytes=" << expected_output_bytes
          << " actual_output_bytes=" << header->output_bytes
          << " server_embedding_dim=" << header->embedding_dim;
      return -1;
    }
  }

  auto* payload = region_.slot_payload(handle->slot_id);
  const std::size_t values_bytes =
      sizeof(float) * static_cast<std::size_t>(handle->num_rows) *
      static_cast<std::size_t>(handle->embedding_dim);
  handle->values =
      reinterpret_cast<float*>(payload + GetPayloadBytes(handle->num_rows));
  if (handle->expect_found) {
    handle->found = payload + GetPayloadBytes(handle->num_rows) + values_bytes;
  }
  handle->output_bytes = header->output_bytes;
  if (g_active_request_profile.active) {
    FinalizeActiveRequestProfile(
        header, g_active_request_profile.request_start);
  }
  return 0;
}

void LocalShmPSClient::ReleaseGetParameterFlat(LocalShmFlatGetHandle* handle) {
  if (handle == nullptr) {
    LOG(ERROR) << "LocalShmPSClient::ReleaseGetParameterFlat null_handle"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_;
    return;
  }
  if (handle->slot_id == LocalShmFlatGetHandle::kInvalidSlotId) {
    LOG(ERROR) << "LocalShmPSClient::ReleaseGetParameterFlat invalid_handle"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_
               << " request_id=" << handle->request_id;
    ResetFlatGetHandle(handle);
    return;
  }
  if (handle->quarantined) {
    LOG(ERROR) << "LocalShmPSClient::ReleaseGetParameterFlat quarantined_slot"
               << " pid=" << static_cast<int>(::getpid())
               << " backend=local_shm" << " region_name=" << region_name_
               << " ready_queue_id=" << ready_queue_id_ << " slot_id="
               << handle->slot_id << " request_id=" << handle->request_id;
    QuarantineSlot(handle->slot_id, handle->request_id);
    ResetFlatGetHandle(handle);
    return;
  }
  ReleaseSlot(handle->slot_id);
  ResetFlatGetHandle(handle);
}

int LocalShmPSClient::PutParameter(const base::ConstArray<uint64_t>& keys,
                                   const base::RecTensor& values) {
  if (!region_.IsOpen()) {
    return -1;
  }
  if (!IsFloatEmbeddingValues(values, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  const int64_t n = keys.Size();
  if (n == 0) {
    return 0;
  }
  const int64_t D   = values.shape(1);
  const float* vals = values.data_as<float>();
  const std::size_t per_key =
      sizeof(uint64_t) + sizeof(float) * static_cast<std::size_t>(D);
  const std::size_t max_keys = region_.slot_buffer_bytes() / per_key;
  if (max_keys == 0) {
    return -1;
  }
  for (int64_t start = 0; start < n; start += static_cast<int64_t>(max_keys)) {
    const int64_t chunk =
        std::min<int64_t>(static_cast<int64_t>(max_keys), n - start);
    base::ConstArray<uint64_t> chunk_keys(
        keys.Data() + start, static_cast<int>(chunk));
    if (PutParameterFlat(chunk_keys, vals + start * D, chunk, D) != 0) {
      return -1;
    }
  }
  return 0;
}

int LocalShmPSClient::PutParameterFlat(
    const base::ConstArray<uint64_t>& keys,
    const float* values,
    int64_t num_rows,
    int64_t embedding_dim) {
  if (!region_.IsOpen() || values == nullptr || num_rows < 0 ||
      embedding_dim <= 0 || keys.Size() != static_cast<size_t>(num_rows)) {
    return -1;
  }

  const int slot = AcquireSlot();
  if (slot < 0) {
    return -1;
  }
  ResetActiveRequestProfile();
  g_active_request_profile.active        = true;
  g_active_request_profile.request_start = std::chrono::steady_clock::now();
  auto* header  = region_.slot_header(static_cast<uint32_t>(slot));
  auto* payload = region_.slot_payload(static_cast<uint32_t>(slot));
  const std::size_t input_bytes =
      PutPayloadBytes(static_cast<std::size_t>(num_rows),
                      static_cast<std::size_t>(embedding_dim));
  if (input_bytes > region_.slot_buffer_bytes()) {
    MarkError(header, LocalStatusCode::kBufferTooSmall);
    ReleaseSlot(static_cast<uint32_t>(slot));
    return -1;
  }

  const uint64_t request_id = NextRequestId();
  header->opcode            = static_cast<uint32_t>(LocalOpcode::kPut);
  MarkActiveRequestOpcode(header->opcode);
  header->status_code       = static_cast<uint32_t>(LocalStatusCode::kOk);
  header->client_id         = client_id_;
  header->request_id        = request_id;
  header->client_pid        = static_cast<int64_t>(::getpid());
  header->table_name_len    = 0;
  header->key_count         = static_cast<uint32_t>(num_rows);
  header->embedding_dim     = static_cast<uint32_t>(embedding_dim);
  header->learning_rate     = 0.0f;
  header->input_bytes       = input_bytes;
  header->output_bytes      = 0;
  header->server_seen_epoch = region_.control()->server_epoch;
  header->error_message_len = 0;
  header->client_enqueue_timestamp_ns = 0;
  header->server_dequeue_timestamp_ns = 0;
  header->server_backend_duration_us  = 0;

  uint8_t* cursor = payload;
  if (num_rows > 0) {
    std::memcpy(cursor,
                keys.Data(),
                sizeof(uint64_t) * static_cast<std::size_t>(num_rows));
    cursor += sizeof(uint64_t) * static_cast<std::size_t>(num_rows);
    std::memcpy(cursor,
                values,
                sizeof(float) * static_cast<std::size_t>(num_rows) *
                    static_cast<std::size_t>(embedding_dim));
  }
  header->state.store(static_cast<uint32_t>(LocalSlotState::kReady));
  const uint32_t ready_queue_id       = CurrentReadyQueueId();
  const auto enqueue_start            = std::chrono::steady_clock::now();
  header->client_enqueue_timestamp_ns = SteadyNowNs();
  auto* ready_header = region_.ready_queue_header(ready_queue_id);
  CHECK(LocalShmQueueEnqueue(ready_header,
                             region_.ready_queue_cells(ready_queue_id),
                             static_cast<uint32_t>(slot)));
  FutexWakeOne(&ready_header->enqueue_pos);
  g_active_request_profile.enqueue_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - enqueue_start)
          .count();

  const auto wait_start = std::chrono::steady_clock::now();
  const bool waited     = WaitForSlot(static_cast<uint32_t>(slot), request_id);
  const bool ok =
      waited &&
      header->status_code == static_cast<uint32_t>(LocalStatusCode::kOk);
  g_active_request_profile.wait_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - wait_start)
          .count();
  FinalizeActiveRequestProfile(header, g_active_request_profile.request_start);
  ReleaseSlotAfterWait(static_cast<uint32_t>(slot), request_id, waited);
  return ok ? 0 : -1;
}

int LocalShmPSClient::UpdateParameter(
    const std::string& table_name,
    const base::ConstArray<uint64_t>& keys,
    const base::RecTensor& grads,
    float learning_rate) {
  if (!IsFloatEmbeddingValues(grads, static_cast<int64_t>(keys.Size()))) {
    return -1;
  }
  const int64_t n = keys.Size();
  if (n == 0) {
    return 0;
  }
  const int64_t D = grads.shape(1);
  const float* g  = grads.data_as<float>();
  const std::size_t per_key =
      sizeof(uint64_t) + sizeof(float) * static_cast<std::size_t>(D);
  const std::size_t max_keys =
      (region_.slot_buffer_bytes() >= table_name.size()
           ? (region_.slot_buffer_bytes() - table_name.size()) / per_key
           : 0);
  if (max_keys == 0) {
    return -1;
  }
  for (int64_t start = 0; start < n; start += static_cast<int64_t>(max_keys)) {
    const int64_t chunk =
        std::min<int64_t>(static_cast<int64_t>(max_keys), n - start);
    base::ConstArray<uint64_t> chunk_keys(
        keys.Data() + start, static_cast<int>(chunk));
    if (UpdateParameterFlat(
            table_name, chunk_keys, g + start * D, chunk, D, learning_rate) !=
        0) {
      return -1;
    }
  }
  return 0;
}

int LocalShmPSClient::UpdateParameterFlat(
    const std::string& table_name,
    const base::ConstArray<uint64_t>& keys,
    const float* grads,
    int64_t num_rows,
    int64_t embedding_dim,
    float learning_rate) {
  if (!region_.IsOpen() || grads == nullptr || num_rows < 0 ||
      embedding_dim <= 0 || keys.Size() != static_cast<size_t>(num_rows)) {
    return -1;
  }
  const auto known_dim_it = table_embedding_dims_.find(table_name);
  if (known_dim_it != table_embedding_dims_.end() &&
      known_dim_it->second != embedding_dim) {
    LOG(ERROR) << "LocalShmPSClient::UpdateParameterFlat embedding_dim mismatch"
               << " table_name=" << table_name << " expected="
               << known_dim_it->second << " actual=" << embedding_dim;
    return -1;
  }
  const int slot = AcquireSlot();
  if (slot < 0) {
    return -1;
  }
  ResetActiveRequestProfile();
  g_active_request_profile.active        = true;
  g_active_request_profile.request_start = std::chrono::steady_clock::now();

  auto* header  = region_.slot_header(static_cast<uint32_t>(slot));
  auto* payload = region_.slot_payload(static_cast<uint32_t>(slot));
  const std::size_t input_bytes = UpdateFlatPayloadBytes(
      table_name, keys.Size(), static_cast<std::size_t>(embedding_dim));
  if (input_bytes > region_.slot_buffer_bytes()) {
    MarkError(header, LocalStatusCode::kBufferTooSmall);
    ReleaseSlot(static_cast<uint32_t>(slot));
    return -1;
  }

  const uint64_t request_id = NextRequestId();
  header->opcode            = static_cast<uint32_t>(LocalOpcode::kUpdateFlat);
  MarkActiveRequestOpcode(header->opcode);
  header->status_code       = static_cast<uint32_t>(LocalStatusCode::kOk);
  header->client_id         = client_id_;
  header->request_id        = request_id;
  header->client_pid        = static_cast<int64_t>(::getpid());
  header->table_name_len    = static_cast<uint32_t>(table_name.size());
  header->key_count         = static_cast<uint32_t>(keys.Size());
  header->embedding_dim     = static_cast<uint32_t>(embedding_dim);
  header->learning_rate     = learning_rate;
  header->input_bytes       = input_bytes;
  header->output_bytes      = 0;
  header->server_seen_epoch = region_.control()->server_epoch;
  header->error_message_len = 0;
  header->client_enqueue_timestamp_ns = 0;
  header->server_dequeue_timestamp_ns = 0;
  header->server_backend_duration_us  = 0;

  uint8_t* cursor = payload;
  if (!table_name.empty()) {
    std::memcpy(cursor, table_name.data(), table_name.size());
    cursor += table_name.size();
  }
  if (keys.Size() > 0) {
    std::memcpy(cursor, keys.Data(), sizeof(uint64_t) * keys.Size());
    cursor += sizeof(uint64_t) * keys.Size();
  }
  std::memcpy(cursor,
              grads,
              sizeof(float) * keys.Size() * static_cast<size_t>(embedding_dim));
  header->state.store(static_cast<uint32_t>(LocalSlotState::kReady));
  const uint32_t ready_queue_id       = CurrentReadyQueueId();
  const auto enqueue_start            = std::chrono::steady_clock::now();
  header->client_enqueue_timestamp_ns = SteadyNowNs();
  auto* ready_header = region_.ready_queue_header(ready_queue_id);
  CHECK(LocalShmQueueEnqueue(ready_header,
                             region_.ready_queue_cells(ready_queue_id),
                             static_cast<uint32_t>(slot)));
  FutexWakeOne(&ready_header->enqueue_pos);
  g_active_request_profile.enqueue_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - enqueue_start)
          .count();

  const auto wait_start = std::chrono::steady_clock::now();
  const bool waited     = WaitForSlot(static_cast<uint32_t>(slot), request_id);
  const bool ok =
      waited &&
      header->status_code == static_cast<uint32_t>(LocalStatusCode::kOk);
  g_active_request_profile.wait_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - wait_start)
          .count();
  FinalizeActiveRequestProfile(header, g_active_request_profile.request_start);
  ReleaseSlotAfterWait(static_cast<uint32_t>(slot), request_id, waited);
  return ok ? 0 : -1;
}

int64_t LocalShmPSClient::ExchangeSparseGradientCommit(
    const std::string& table, const std::string& data) {
  if (!region_.IsOpen() ||
      table.size() + data.size() > region_.slot_buffer_bytes()) {
    throw std::runtime_error("Sparse gradient commit exceeds SHM slot");
  }
  const int slot = AcquireSlot();
  if (slot < 0)
    throw std::runtime_error("No SHM gradient commit slot");
  auto* header              = region_.slot_header(slot);
  auto* payload             = region_.slot_payload(slot);
  const uint64_t request_id = NextRequestId();
  header->opcode = static_cast<uint32_t>(LocalOpcode::kSparseGradientCommit);
  header->status_code       = static_cast<uint32_t>(LocalStatusCode::kOk);
  header->client_id         = client_id_;
  header->request_id        = request_id;
  header->client_pid        = static_cast<int64_t>(::getpid());
  header->table_name_len    = table.size();
  header->key_count         = 0;
  header->embedding_dim     = 0;
  header->input_bytes       = table.size() + data.size();
  header->output_bytes      = 0;
  header->server_seen_epoch = region_.control()->server_epoch;
  header->error_message_len = 0;
  header->client_enqueue_timestamp_ns = SteadyNowNs();
  header->server_dequeue_timestamp_ns = 0;
  header->server_backend_duration_us  = 0;
  std::memcpy(payload, table.data(), table.size());
  std::memcpy(payload + table.size(), data.data(), data.size());
  header->state.store(static_cast<uint32_t>(LocalSlotState::kReady));
  const auto queue = CurrentReadyQueueId();
  auto* ready      = region_.ready_queue_header(queue);
  CHECK(LocalShmQueueEnqueue(ready, region_.ready_queue_cells(queue), slot));
  FutexWakeOne(&ready->enqueue_pos);
  const bool waited = WaitForSlot(slot, request_id);
  const bool ok =
      waited &&
      header->status_code == static_cast<uint32_t>(LocalStatusCode::kOk) &&
      header->output_bytes == sizeof(int64_t);
  int64_t committed = -1;
  if (ok)
    std::memcpy(&committed, payload, sizeof(committed));
  ReleaseSlotAfterWait(slot, request_id, waited);
  if (!ok)
    throw std::runtime_error("SHM sparse gradient commit failed");
  return committed;
}

int LocalShmPSClient::InitEmbeddingTable(const std::string& table_name,
                                         const EmbeddingTableConfig& config) {
  if (!region_.IsOpen()) {
    return -1;
  }
  const int slot = AcquireSlot();
  if (slot < 0) {
    return -1;
  }
  ResetActiveRequestProfile();
  g_active_request_profile.active        = true;
  g_active_request_profile.request_start = std::chrono::steady_clock::now();

  auto* header  = region_.slot_header(static_cast<uint32_t>(slot));
  auto* payload = region_.slot_payload(static_cast<uint32_t>(slot));
  const std::size_t input_bytes = InitTablePayloadBytes(table_name);
  if (input_bytes > region_.slot_buffer_bytes()) {
    MarkError(header, LocalStatusCode::kBufferTooSmall);
    ReleaseSlot(static_cast<uint32_t>(slot));
    return -1;
  }

  const uint64_t request_id = NextRequestId();
  header->opcode            = static_cast<uint32_t>(LocalOpcode::kInitTable);
  MarkActiveRequestOpcode(header->opcode);
  header->status_code       = static_cast<uint32_t>(LocalStatusCode::kOk);
  header->client_id         = client_id_;
  header->request_id        = request_id;
  header->client_pid        = static_cast<int64_t>(::getpid());
  header->table_name_len    = static_cast<uint32_t>(table_name.size());
  header->key_count         = 0;
  header->embedding_dim     = static_cast<uint32_t>(config.embedding_dim);
  header->input_bytes       = input_bytes;
  header->output_bytes      = 0;
  header->server_seen_epoch = region_.control()->server_epoch;
  header->error_message_len = 0;
  header->client_enqueue_timestamp_ns = 0;
  header->server_dequeue_timestamp_ns = 0;
  header->server_backend_duration_us  = 0;

  uint8_t* cursor = payload;
  if (!table_name.empty()) {
    std::memcpy(cursor, table_name.data(), table_name.size());
    cursor += table_name.size();
  }
  std::memcpy(cursor, &config.num_embeddings, sizeof(config.num_embeddings));
  cursor += sizeof(config.num_embeddings);
  std::memcpy(cursor, &config.embedding_dim, sizeof(config.embedding_dim));
  cursor += sizeof(config.embedding_dim);
  std::memcpy(cursor, &config.table_id, sizeof(config.table_id));
  header->state.store(static_cast<uint32_t>(LocalSlotState::kReady));
  const uint32_t ready_queue_id       = CurrentReadyQueueId();
  const auto enqueue_start            = std::chrono::steady_clock::now();
  header->client_enqueue_timestamp_ns = SteadyNowNs();
  auto* ready_header = region_.ready_queue_header(ready_queue_id);
  CHECK(LocalShmQueueEnqueue(ready_header,
                             region_.ready_queue_cells(ready_queue_id),
                             static_cast<uint32_t>(slot)));
  FutexWakeOne(&ready_header->enqueue_pos);
  g_active_request_profile.enqueue_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - enqueue_start)
          .count();

  const auto wait_start = std::chrono::steady_clock::now();
  const bool waited     = WaitForSlot(static_cast<uint32_t>(slot), request_id);
  const bool ok =
      waited &&
      header->status_code == static_cast<uint32_t>(LocalStatusCode::kOk);
  g_active_request_profile.wait_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - wait_start)
          .count();
  FinalizeActiveRequestProfile(header, g_active_request_profile.request_start);
  const int tag = ok ? static_cast<int>(header->user_tag) : -1;
  ReleaseSlotAfterWait(static_cast<uint32_t>(slot), request_id, waited);
  if (ok) {
    table_embedding_dims_[table_name] = config.embedding_dim;
  }
  return tag;
}

void LocalShmPSClient::Command(PSCommand) {}

uint64_t
LocalShmPSClient::PrefetchParameter(const base::ConstArray<uint64_t>& keys) {
  if (table_embedding_dims_.empty()) {
    throw std::runtime_error("SHM prefetch requires an initialized table");
  }
  const auto dim = table_embedding_dims_.begin()->second;
  for (const auto& table : table_embedding_dims_) {
    if (table.second != dim) {
      throw std::runtime_error(
          "SHM prefetch requires a uniform embedding dimension");
    }
  }
  std::vector<uint64_t> owned;
  if (keys.Size())
    owned.assign(keys.Data(), keys.Data() + keys.Size());
  const auto id = NextRequestId();
  // Reuse the chunked GET path so a large prefetch cannot retain all SHM slots
  // and prevent the next sparse gradient submission from making progress. Pin
  // the helper to the client's own queue: the extra thread would otherwise
  // take the next shard index and, in a multi-rank job, land on a neighbour
  // rank's primary queue.
  const uint32_t base_queue = ready_queue_id_;
  auto result               = std::async(
      std::launch::async, [this, owned = std::move(owned), dim, base_queue]() {
        base::RecTensor values(
            {static_cast<int64_t>(owned.size()), dim}, base::DataType::FLOAT32);
        if (PipelinedGetParameterFlat(
                base::ConstArray<uint64_t>(owned),
                static_cast<int64_t>(owned.size()),
                dim,
                values.data_as<float>(),
                nullptr,
                false,
                base_queue) != 0) {
          throw std::runtime_error("SHM prefetch GET failed");
        }
        return values;
      });
  std::lock_guard<std::mutex> lock(prefetch_mu_);
  prefetch_map_.emplace(id, std::move(result));
  return id;
}

bool LocalShmPSClient::IsPrefetchDone(uint64_t id) {
  std::lock_guard<std::mutex> lock(prefetch_mu_);
  const auto it = prefetch_map_.find(id);
  return it != prefetch_map_.end() &&
         it->second.wait_for(std::chrono::seconds(0)) ==
             std::future_status::ready;
}

void LocalShmPSClient::WaitForPrefetch(uint64_t id) {
  std::lock_guard<std::mutex> lock(prefetch_mu_);
  prefetch_map_.at(id).wait();
}

bool LocalShmPSClient::GetPrefetchResult(uint64_t id, base::RecTensor& values) {
  std::future<base::RecTensor> result;
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    auto it = prefetch_map_.find(id);
    if (it == prefetch_map_.end())
      return false;
    result = std::move(it->second);
    prefetch_map_.erase(it);
  }
  auto output = result.get();
  if (values.dim() == 2 && values.shape(1) != output.shape(1))
    return false;
  values = std::move(output);
  return true;
}

int LocalShmPSClient::AcquireSlot() {
  return AcquireSlotOnQueue(CurrentReadyQueueId());
}

int LocalShmPSClient::AcquireSlotOnQueue(uint32_t free_queue_hint) {
  if (!region_.IsOpen()) {
    return -1;
  }
  const uint32_t queue_count = region_.ready_queue_count();
  if (queue_count == 0) {
    return -1;
  }
  // A slot lives in free queue slot_id % queue_count, so when the geometry has
  // more queues than slots the queues at or above slot_count can never receive
  // one. Normalize the hint to a queue that can actually serve this request.
  const uint32_t live_queues =
      std::min(queue_count, std::max<uint32_t>(1, region_.slot_count()));
  // A slot that timed out but has since been completed by the server can go
  // back to the free queue; without this it is lost for the process lifetime.
  ReclaimQuarantinedSlots();
  const uint32_t hint             = free_queue_hint % live_queues;
  const uint32_t scan_queue_count = live_queues;
  const auto acquire_start        = std::chrono::steady_clock::now();
  const auto deadline = acquire_start + std::chrono::milliseconds(timeout_ms_);

  while (true) {
    // Probe the preferred queue first and the rest only when it is empty: with
    // a sane geometry the first dequeue succeeds and this stays one CAS.
    for (uint32_t probe = 0; probe < scan_queue_count; ++probe) {
      const uint32_t free_queue_id = (hint + probe) % scan_queue_count;
      uint32_t slot_id             = 0;
      if (LocalShmQueueDequeue(region_.free_queue_header(free_queue_id),
                               region_.free_queue_cells(free_queue_id),
                               &slot_id)) {
        auto* header = region_.slot_header(slot_id);
        header->state.store(static_cast<uint32_t>(LocalSlotState::kWriting),
                            std::memory_order_release);
        if (g_active_request_profile.active) {
          g_active_request_profile.acquire_slot_us =
              std::chrono::duration_cast<
                  std::chrono::duration<double, std::micro>>(
                  std::chrono::steady_clock::now() - acquire_start)
                  .count();
        }
        return static_cast<int>(slot_id);
      }
    }
    auto* hint_header = region_.free_queue_header(hint);
    const uint32_t observed =
        hint_header->enqueue_pos.load(std::memory_order_acquire);
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      break;
    }
    // Bound the sleep so a slot returned to another free queue is noticed even
    // when this queue stays empty; an uncontended wait still costs one futex.
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    FutexWaitUntilValueChange(
        &hint_header->enqueue_pos,
        observed,
        std::min(remaining, std::chrono::milliseconds(2)));
    // The wake may be a quarantined slot that just finished; hand it back
    // before the next dequeue attempt.
    ReclaimQuarantinedSlots();
  }
  return -1;
}

int LocalShmPSClient::TryAcquireSlot(uint32_t free_queue_hint) {
  if (!region_.IsOpen()) {
    return -1;
  }
  const uint32_t queue_count = region_.ready_queue_count();
  if (queue_count == 0) {
    return -1;
  }
  const uint32_t live_queues =
      std::min(queue_count, std::max<uint32_t>(1, region_.slot_count()));
  const uint32_t hint      = free_queue_hint % live_queues;
  const auto acquire_start = std::chrono::steady_clock::now();
  for (uint32_t probe = 0; probe < live_queues; ++probe) {
    const uint32_t free_queue_id = (hint + probe) % live_queues;
    uint32_t slot_id             = 0;
    if (LocalShmQueueDequeue(region_.free_queue_header(free_queue_id),
                             region_.free_queue_cells(free_queue_id),
                             &slot_id)) {
      auto* header = region_.slot_header(slot_id);
      header->state.store(static_cast<uint32_t>(LocalSlotState::kWriting),
                          std::memory_order_release);
      if (g_active_request_profile.active) {
        g_active_request_profile.acquire_slot_us =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::micro>>(
                std::chrono::steady_clock::now() - acquire_start)
                .count();
      }
      return static_cast<int>(slot_id);
    }
  }
  return -1;
}

void LocalShmPSClient::QuarantineSlot(uint32_t slot_id, uint64_t request_id) {
  {
    std::lock_guard<std::mutex> lock(quarantine_mu_);
    quarantined_list_.push_back(QuarantinedSlot{slot_id, request_id});
  }
  quarantined_slots_.fetch_add(1, std::memory_order_relaxed);
}

size_t LocalShmPSClient::ReclaimQuarantinedSlots() {
  if (!region_.IsOpen() ||
      quarantined_slots_.load(std::memory_order_relaxed) == 0) {
    return 0;
  }
  std::vector<QuarantinedSlot> reclaimable;
  {
    std::lock_guard<std::mutex> lock(quarantine_mu_);
    auto it = quarantined_list_.begin();
    while (it != quarantined_list_.end()) {
      auto* header         = region_.slot_header(it->slot_id);
      const uint32_t state = header->state.load(std::memory_order_acquire);
      const bool finished =
          state == static_cast<uint32_t>(LocalSlotState::kDone) ||
          state == static_cast<uint32_t>(LocalSlotState::kError);
      // The request id check pins the state to *this* request: a newer request
      // that already took the slot must not be mistaken for a completion.
      if (finished && header->request_id == it->request_id) {
        reclaimable.push_back(*it);
        it = quarantined_list_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto& slot : reclaimable) {
    ReleaseSlot(slot.slot_id);
  }
  if (!reclaimable.empty()) {
    quarantined_slots_.fetch_sub(reclaimable.size(), std::memory_order_relaxed);
    reclaimed_quarantined_slots_.fetch_add(
        reclaimable.size(), std::memory_order_relaxed);
    LOG(WARNING) << "LocalShmPSClient reclaimed quarantined_slots"
                 << " pid=" << static_cast<int>(::getpid())
                 << " backend=local_shm" << " region_name=" << region_name_
                 << " count=" << reclaimable.size() << " still_quarantined="
                 << quarantined_slots_.load(std::memory_order_relaxed);
  }
  return reclaimable.size();
}

void LocalShmPSClient::ReleaseSlotAfterWait(
    uint32_t slot_id, uint64_t request_id, bool waited) {
  if (waited) {
    ReleaseSlot(slot_id);
    return;
  }
  LOG(ERROR) << "LocalShmPSClient::ReleaseSlotAfterWait quarantined_slot"
             << " pid=" << static_cast<int>(::getpid()) << " backend=local_shm"
             << " region_name=" << region_name_ << " ready_queue_id="
             << ready_queue_id_ << " slot_id=" << slot_id << " reason=timeout";
  QuarantineSlot(slot_id, request_id);
}

void LocalShmPSClient::ReleaseSlot(uint32_t slot_id) {
  const auto release_start = std::chrono::steady_clock::now();
  auto* header             = region_.slot_header(slot_id);
  header->state.store(
      static_cast<uint32_t>(LocalSlotState::kFree), std::memory_order_release);
  const uint32_t free_queue_id = slot_id % region_.ready_queue_count();
  auto* free_header            = region_.free_queue_header(free_queue_id);
  CHECK(LocalShmQueueEnqueue(
      free_header, region_.free_queue_cells(free_queue_id), slot_id));
  FutexWakeOne(&free_header->enqueue_pos);
  g_last_request_profile.release_us =
      std::chrono::duration_cast< std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - release_start)
          .count();
}

bool LocalShmPSClient::WaitForSlot(uint32_t slot_id, uint64_t request_id) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
  auto* header = region_.slot_header(slot_id);
  while (std::chrono::steady_clock::now() < deadline) {
    // Load the doorbell before the state so a completion published between
    // the two loads cannot make the futex wait observe the new doorbell value
    // for a state that was read as still running.
    const uint32_t observed =
        header->completion_doorbell.load(std::memory_order_acquire);
    const uint32_t state = header->state.load(std::memory_order_acquire);
    if (header->request_id == request_id &&
        (state == static_cast<uint32_t>(LocalSlotState::kDone) ||
         state == static_cast<uint32_t>(LocalSlotState::kError))) {
      return true;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      break;
    }
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    FutexWaitUntilValueChange(
        &header->completion_doorbell, observed, remaining);
  }
  LOG(ERROR) << "LocalShmPSClient::WaitForSlot timeout request_id="
             << request_id << " slot_id=" << slot_id
             << " state=" << header->state.load() << " completion_doorbell="
             << header->completion_doorbell.load(std::memory_order_acquire)
             << " server_epoch=" << region_.control()->server_epoch;
  // The server still owns status_code until it publishes a terminal state;
  // the timeout is a local observation only.
  return false;
}

uint64_t LocalShmPSClient::NextRequestId() {
  return region_.control()->next_request_id.fetch_add(1);
}

uint32_t LocalShmPSClient::ResolveReadyQueueId(const json& config) const {
  const uint32_t queue_count = region_.ready_queue_count();
  CHECK_GT(queue_count, 0U);
  return ReadQueueSelector(config, client_id_) % queue_count;
}

uint32_t LocalShmPSClient::CurrentReadyQueueId() const {
  const uint32_t queue_count = region_.ready_queue_count();
  CHECK_GT(queue_count, 0U);
  if (!thread_ready_queue_sharding_ || queue_count == 1 ||
      std::this_thread::get_id() == owner_thread_id_) {
    // The constructing thread keeps ready_queue_id_ so the rank/local_rank to
    // queue mapping stays deterministic; extra threads spread over the rest.
    return ready_queue_id_;
  }
  // Extra threads spread from this client's own queue with a per-client
  // counter, so several clients in one process (and other ranks' clients) do
  // not share a shard sequence. The thread_local cache keeps a thread on the
  // same queue across calls; it is keyed by client so a thread that serves
  // two clients gets a distinct index for each.
  thread_local const LocalShmPSClient* cached_client = nullptr;
  thread_local uint32_t thread_queue                 = 1;
  if (cached_client != this) {
    cached_client = this;
    thread_queue  = next_thread_queue_.fetch_add(1, std::memory_order_relaxed);
  }
  return (ready_queue_id_ + thread_queue) % queue_count;
}

LocalShmRequestProfile LocalShmPSClient::GetLastRequestProfile() const {
  return g_last_request_profile;
}

LocalShmRequestProfile GetLastLocalShmRequestProfile() {
  return g_last_request_profile;
}

void LocalShmPSClient::ResetActiveRequestProfile() const {
  g_last_request_profile   = LocalShmRequestProfile{};
  g_active_request_profile = LocalShmActiveRequestProfile{};
}

void LocalShmPSClient::FinalizeActiveRequestProfile(
    const LocalShmSlotHeader* header,
    const std::chrono::steady_clock::time_point& request_start) const {
  g_last_request_profile.opcode = g_active_request_profile.opcode;
  g_last_request_profile.acquire_slot_us =
      g_active_request_profile.acquire_slot_us;
  g_last_request_profile.enqueue_us = g_active_request_profile.enqueue_us;
  g_last_request_profile.wait_us    = g_active_request_profile.wait_us;
  g_last_request_profile.request_total_us =
      std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(
          std::chrono::steady_clock::now() - request_start)
          .count();
  g_last_request_profile.server_backend_us =
      static_cast<double>(header->server_backend_duration_us);
  if (header->client_enqueue_timestamp_ns != 0 &&
      header->server_dequeue_timestamp_ns >=
          header->client_enqueue_timestamp_ns) {
    g_last_request_profile.server_queue_wait_us =
        NsToUs(header->server_dequeue_timestamp_ns -
               header->client_enqueue_timestamp_ns);
  }
  g_active_request_profile.active = false;
}

FACTORY_REGISTER(BasePSClient, local_shm, LocalShmPSClient, json);

} // namespace recstore
