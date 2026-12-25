#include "local_shm_region.h"

#include "ps/local_shm/local_shm_queue.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <unistd.h>

namespace recstore {

namespace {

std::string NormalizeRegionName(const std::string& region_name) {
  if (!region_name.empty() && region_name.front() == '/') {
    return region_name;
  }
  return "/" + region_name;
}

} // namespace

LocalShmRegion::~LocalShmRegion() { Close(); }

bool LocalShmRegion::Create(const std::string& region_name,
                            uint32_t slot_count,
                            uint32_t slot_buffer_bytes,
                            uint32_t ready_queue_count) {
  Close();
  // Power-of-two slot_count keeps (pos % capacity) continuous across uint32
  // wraparound in the Vyukov ring queue.
  if (slot_count == 0 || (slot_count & (slot_count - 1)) != 0 ||
      slot_buffer_bytes == 0 || ready_queue_count == 0) {
    LOG(ERROR) << "LocalShmRegion::Create invalid geometry";
    return false;
  }

  region_name_       = NormalizeRegionName(region_name);
  slot_count_        = slot_count;
  slot_buffer_bytes_ = slot_buffer_bytes;
  ready_queue_count_ = ready_queue_count;

  std::size_t total_bytes = 0;
  if (!TryTotalRegionBytes(
          slot_count_, slot_buffer_bytes_, ready_queue_count_, &total_bytes) ||
      total_bytes >
          static_cast<std::size_t>(std::numeric_limits<off_t>::max())) {
    LOG(ERROR) << "LocalShmRegion::Create invalid geometry for " << region_name_
               << ": slot_count=" << slot_count_
               << " slot_buffer_bytes=" << slot_buffer_bytes_
               << " ready_queue_count=" << ready_queue_count_
               << " overflows the addressable region size";
    return false;
  }
  mapped_size_ = total_bytes;

  // Track whether this call created the region so cleanup never unlinks a
  // region owned by another process.
  bool created_region = false;
  fd_ = shm_open(region_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
  if (fd_ >= 0) {
    created_region = true;
  } else if (errno == EEXIST) {
    fd_ = shm_open(region_name_.c_str(), O_RDWR, 0666);
    if (fd_ < 0) {
      LOG(ERROR) << "shm_open open failed for " << region_name_ << ": "
                 << std::strerror(errno);
      return false;
    }
  } else {
    LOG(ERROR) << "shm_open create failed for " << region_name_ << ": "
               << std::strerror(errno);
    return false;
  }

  auto fail_create = [&]() {
    if (created_region) {
      shm_unlink(region_name_.c_str());
    }
    Close();
    return false;
  };

  // ftruncate on tmpfs succeeds lazily, so an oversized /dev/shm region would
  // only fail later with SIGBUS when pages are first faulted. Check free space
  // before growing the backing file.
  struct stat st {};
  if (fstat(fd_, &st) != 0) {
    LOG(ERROR) << "fstat failed for " << region_name_ << ": "
               << std::strerror(errno);
    return fail_create();
  }
  // Use resident tmpfs allocation rather than st_size: a lazy ftruncate can
  // leave a large sparse st_size that has not consumed /dev/shm blocks yet.
  const uint64_t existing_bytes =
      st.st_blocks > 0 ? static_cast<uint64_t>(st.st_blocks) * 512ULL : 0ULL;
  struct statvfs vfs {};
  if (fstatvfs(fd_, &vfs) != 0) {
    LOG(WARNING) << "fstatvfs failed for " << region_name_ << ": "
                 << std::strerror(errno)
                 << "; skipping /dev/shm free-space preflight";
  } else {
    const uint64_t block_size =
        vfs.f_frsize > 0 ? static_cast<uint64_t>(vfs.f_frsize)
                         : static_cast<uint64_t>(vfs.f_bsize);
    if (block_size == 0) {
      LOG(WARNING) << "fstatvfs reported zero block size for " << region_name_
                   << "; skipping /dev/shm free-space preflight";
    } else {
      const uint64_t avail_blocks = static_cast<uint64_t>(vfs.f_bavail);
      const uint64_t avail_bytes =
          avail_blocks > std::numeric_limits<uint64_t>::max() / block_size
              ? std::numeric_limits<uint64_t>::max()
              : avail_blocks * block_size;
      const uint64_t mapped_bytes = static_cast<uint64_t>(mapped_size_);
      const uint64_t needed_growth =
          mapped_bytes > existing_bytes ? mapped_bytes - existing_bytes : 0;
      if (needed_growth > avail_bytes) {
        LOG(ERROR) << "LocalShmRegion create for " << region_name_ << " needs "
                   << (mapped_bytes >> 20) << " MiB but only "
                   << (avail_bytes >> 20) << " MiB is available in /dev/shm ("
                   << (needed_growth >> 20) << " MiB growth; slot_count="
                   << slot_count_ << " slot_buffer_bytes=" << slot_buffer_bytes_
                   << "); reduce local_shm.slot_count / "
                      "local_shm.slot_buffer_bytes or increase /dev/shm size";
        return fail_create();
      }
    }
  }

  if (ftruncate(fd_, static_cast<off_t>(mapped_size_)) != 0) {
    LOG(ERROR) << "ftruncate failed for " << region_name_ << ": "
               << std::strerror(errno);
    return fail_create();
  }
  if (!MapRegion(fd_, mapped_size_)) {
    return fail_create();
  }

  auto* ctrl = control();
  __atomic_store_n(&ctrl->magic, uint64_t{0}, __ATOMIC_RELEASE);
  ctrl->version      = kLocalShmVersion;
  ctrl->reserved0    = 0;
  ctrl->server_epoch = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
  if (ctrl->server_epoch == 0) {
    ctrl->server_epoch = 1;
  }
  ctrl->server_pid        = static_cast<int64_t>(getpid());
  ctrl->slot_count        = slot_count_;
  ctrl->slot_buffer_bytes = slot_buffer_bytes_;
  ctrl->ready_queue_count = ready_queue_count_;
  ctrl->reserved1         = 0;
  ctrl->next_request_id   = 1;
  ctrl->fatal_status      = 0;
  ctrl->request_doorbell  = 0;
  ctrl->free_doorbell     = 0;
  ctrl->active_clients    = 0;
  std::memset(ctrl->reserved, 0, sizeof(ctrl->reserved));

  for (uint32_t free_queue_id = 0; free_queue_id < ready_queue_count_;
       ++free_queue_id) {
    LocalShmQueueInitialize(free_queue_header(free_queue_id),
                            free_queue_cells(free_queue_id),
                            slot_count_);
  }
  for (uint32_t ready_queue_id = 0; ready_queue_id < ready_queue_count_;
       ++ready_queue_id) {
    LocalShmQueueInitialize(ready_queue_header(ready_queue_id),
                            ready_queue_cells(ready_queue_id),
                            slot_count_);
  }

  for (uint32_t slot_id = 0; slot_id < slot_count_; ++slot_id) {
    auto* header              = slot_header(slot_id);
    header->state             = static_cast<uint32_t>(LocalSlotState::kFree);
    header->opcode            = static_cast<uint32_t>(LocalOpcode::kInvalid);
    header->status_code       = static_cast<uint32_t>(LocalStatusCode::kOk);
    header->client_id         = 0;
    header->request_id        = 0;
    header->client_pid        = 0;
    header->table_name_len    = 0;
    header->key_count         = 0;
    header->embedding_dim     = 0;
    header->learning_rate     = 0.0f;
    header->input_bytes       = 0;
    header->output_bytes      = 0;
    header->server_seen_epoch = ctrl->server_epoch;
    header->user_tag          = 0;
    header->client_enqueue_timestamp_ns = 0;
    header->server_dequeue_timestamp_ns = 0;
    header->server_backend_duration_us  = 0;
    header->completion_doorbell         = 0;
    header->error_message_len           = 0;
    header->completion_waiters.store(0, std::memory_order_relaxed);
    std::memset(header->reserved, 0, sizeof(header->reserved));
    std::memset(slot_payload(slot_id), 0, slot_buffer_bytes_);
    const uint32_t free_queue_id = slot_id % ready_queue_count_;
    CHECK(LocalShmQueueEnqueue(free_queue_header(free_queue_id),
                               free_queue_cells(free_queue_id),
                               slot_id));
  }

  // Publish magic only after control metadata, queues, and slots are fully
  // initialized so concurrent Attach() callers never observe partial state.
  __atomic_store_n(&ctrl->magic, kLocalShmMagic, __ATOMIC_RELEASE);

  return true;
}

bool LocalShmRegion::Attach(const std::string& region_name,
                            uint32_t expected_slot_count,
                            uint32_t expected_slot_buffer_bytes,
                            uint32_t expected_ready_queue_count) {
  Close();
  region_name_ = NormalizeRegionName(region_name);
  fd_          = shm_open(region_name_.c_str(), O_RDWR, 0666);
  if (fd_ < 0) {
    LOG(ERROR) << "shm_open attach failed for " << region_name_ << ": "
               << std::strerror(errno);
    return false;
  }

  struct stat st {};
  if (fstat(fd_, &st) != 0) {
    LOG(ERROR) << "fstat failed for " << region_name_ << ": "
               << std::strerror(errno);
    Close();
    return false;
  }
  if (st.st_size < static_cast<off_t>(sizeof(LocalShmControlBlock))) {
    LOG(ERROR) << "LocalShmRegion attach failed for " << region_name_
               << ": file too small (" << st.st_size << " bytes)";
    Close();
    return false;
  }
  if (!MapRegion(fd_, static_cast<std::size_t>(st.st_size))) {
    Close();
    return false;
  }
  const auto* ctrl = control();
  if (__atomic_load_n(&ctrl->magic, __ATOMIC_ACQUIRE) != kLocalShmMagic) {
    LOG(ERROR) << "LocalShmRegion attach validation failed for " << region_name_
               << ": bad magic";
    Close();
    return false;
  }
  slot_count_        = ctrl->slot_count;
  slot_buffer_bytes_ = ctrl->slot_buffer_bytes;
  ready_queue_count_ = ctrl->ready_queue_count;
  if (ctrl->version != kLocalShmVersion) {
    LOG(ERROR) << "LocalShmRegion attach version mismatch for " << region_name_
               << ": expected " << kLocalShmVersion << ", found "
               << ctrl->version
               << "; restart the local_shm server after upgrading";
    Close();
    return false;
  }
  std::size_t required_bytes = 0;
  if (!TryTotalRegionBytes(slot_count_,
                           slot_buffer_bytes_,
                           ready_queue_count_,
                           &required_bytes) ||
      static_cast<std::size_t>(st.st_size) < required_bytes) {
    LOG(ERROR) << "LocalShmRegion attach failed for " << region_name_
               << ": file size " << st.st_size << " is smaller than required "
               << required_bytes << " bytes";
    Close();
    return false;
  }
  if (!ValidateGeometry(expected_slot_count,
                        expected_slot_buffer_bytes,
                        expected_ready_queue_count)) {
    Close();
    return false;
  }
  return true;
}

void LocalShmRegion::Close() {
  if (base_ != nullptr && mapped_size_ > 0) {
    munmap(base_, mapped_size_);
  }
  if (fd_ >= 0) {
    close(fd_);
  }
  if (unlink_on_close_ && !region_name_.empty()) {
    if (shm_unlink(region_name_.c_str()) != 0 && errno != ENOENT) {
      LOG(WARNING) << "shm_unlink failed for " << region_name_ << ": "
                   << std::strerror(errno);
    }
  }
  base_              = nullptr;
  fd_                = -1;
  mapped_size_       = 0;
  slot_count_        = 0;
  slot_buffer_bytes_ = 0;
  ready_queue_count_ = 0;
  unlink_on_close_   = false;
  region_name_.clear();
}

LocalShmControlBlock* LocalShmRegion::control() {
  return reinterpret_cast<LocalShmControlBlock*>(base_);
}

const LocalShmControlBlock* LocalShmRegion::control() const {
  return reinterpret_cast<const LocalShmControlBlock*>(base_);
}

LocalShmQueueHeader* LocalShmRegion::queue_header(LocalQueueKind kind) {
  auto* bytes = reinterpret_cast<uint8_t*>(base_) +
                QueueHeaderOffset(kind, ready_queue_count_);
  return reinterpret_cast<LocalShmQueueHeader*>(bytes);
}

const LocalShmQueueHeader*
LocalShmRegion::queue_header(LocalQueueKind kind) const {
  const auto* bytes = reinterpret_cast<const uint8_t*>(base_) +
                      QueueHeaderOffset(kind, ready_queue_count_);
  return reinterpret_cast<const LocalShmQueueHeader*>(bytes);
}

LocalShmQueueCell* LocalShmRegion::queue_cells(LocalQueueKind kind) {
  auto* bytes = reinterpret_cast<uint8_t*>(base_) +
                QueueCellArrayOffset(slot_count_, kind, ready_queue_count_);
  return reinterpret_cast<LocalShmQueueCell*>(bytes);
}

const LocalShmQueueCell*
LocalShmRegion::queue_cells(LocalQueueKind kind) const {
  const auto* bytes =
      reinterpret_cast<const uint8_t*>(base_) +
      QueueCellArrayOffset(slot_count_, kind, ready_queue_count_);
  return reinterpret_cast<const LocalShmQueueCell*>(bytes);
}

LocalShmQueueHeader* LocalShmRegion::free_queue_header(uint32_t free_queue_id) {
  CHECK_LT(free_queue_id, ready_queue_count_);
  auto* bytes = reinterpret_cast<uint8_t*>(base_) +
                FreeQueueHeaderOffset(free_queue_id, ready_queue_count_);
  return reinterpret_cast<LocalShmQueueHeader*>(bytes);
}

const LocalShmQueueHeader*
LocalShmRegion::free_queue_header(uint32_t free_queue_id) const {
  CHECK_LT(free_queue_id, ready_queue_count_);
  const auto* bytes = reinterpret_cast<const uint8_t*>(base_) +
                      FreeQueueHeaderOffset(free_queue_id, ready_queue_count_);
  return reinterpret_cast<const LocalShmQueueHeader*>(bytes);
}

LocalShmQueueCell* LocalShmRegion::free_queue_cells(uint32_t free_queue_id) {
  CHECK_LT(free_queue_id, ready_queue_count_);
  auto* bytes =
      reinterpret_cast<uint8_t*>(base_) +
      FreeQueueCellsOffset(slot_count_, free_queue_id, ready_queue_count_);
  return reinterpret_cast<LocalShmQueueCell*>(bytes);
}

const LocalShmQueueCell*
LocalShmRegion::free_queue_cells(uint32_t free_queue_id) const {
  CHECK_LT(free_queue_id, ready_queue_count_);
  const auto* bytes =
      reinterpret_cast<const uint8_t*>(base_) +
      FreeQueueCellsOffset(slot_count_, free_queue_id, ready_queue_count_);
  return reinterpret_cast<const LocalShmQueueCell*>(bytes);
}

LocalShmQueueHeader*
LocalShmRegion::ready_queue_header(uint32_t ready_queue_id) {
  CHECK_LT(ready_queue_id, ready_queue_count_);
  auto* bytes = reinterpret_cast<uint8_t*>(base_) +
                ReadyQueueHeaderOffset(ready_queue_id, ready_queue_count_);
  return reinterpret_cast<LocalShmQueueHeader*>(bytes);
}

const LocalShmQueueHeader*
LocalShmRegion::ready_queue_header(uint32_t ready_queue_id) const {
  CHECK_LT(ready_queue_id, ready_queue_count_);
  const auto* bytes =
      reinterpret_cast<const uint8_t*>(base_) +
      ReadyQueueHeaderOffset(ready_queue_id, ready_queue_count_);
  return reinterpret_cast<const LocalShmQueueHeader*>(bytes);
}

LocalShmQueueCell* LocalShmRegion::ready_queue_cells(uint32_t ready_queue_id) {
  CHECK_LT(ready_queue_id, ready_queue_count_);
  auto* bytes =
      reinterpret_cast<uint8_t*>(base_) +
      ReadyQueueCellsOffset(slot_count_, ready_queue_id, ready_queue_count_);
  return reinterpret_cast<LocalShmQueueCell*>(bytes);
}

const LocalShmQueueCell*
LocalShmRegion::ready_queue_cells(uint32_t ready_queue_id) const {
  CHECK_LT(ready_queue_id, ready_queue_count_);
  const auto* bytes =
      reinterpret_cast<const uint8_t*>(base_) +
      ReadyQueueCellsOffset(slot_count_, ready_queue_id, ready_queue_count_);
  return reinterpret_cast<const LocalShmQueueCell*>(bytes);
}

LocalShmSlotHeader* LocalShmRegion::slot_header(uint32_t slot_id) {
  CHECK_LT(slot_id, slot_count_);
  auto* bytes = reinterpret_cast<uint8_t*>(base_) +
                SlotHeadersOffset(slot_count_, ready_queue_count_) +
                sizeof(LocalShmSlotHeader) * static_cast<std::size_t>(slot_id);
  return reinterpret_cast<LocalShmSlotHeader*>(bytes);
}

const LocalShmSlotHeader* LocalShmRegion::slot_header(uint32_t slot_id) const {
  CHECK_LT(slot_id, slot_count_);
  const auto* bytes =
      reinterpret_cast<const uint8_t*>(base_) +
      SlotHeadersOffset(slot_count_, ready_queue_count_) +
      sizeof(LocalShmSlotHeader) * static_cast<std::size_t>(slot_id);
  return reinterpret_cast<const LocalShmSlotHeader*>(bytes);
}

uint8_t* LocalShmRegion::slot_payload(uint32_t slot_id) {
  CHECK_LT(slot_id, slot_count_);
  return reinterpret_cast<uint8_t*>(base_) +
         SlotPayloadOffset(
             slot_count_, slot_buffer_bytes_, slot_id, ready_queue_count_);
}

const uint8_t* LocalShmRegion::slot_payload(uint32_t slot_id) const {
  CHECK_LT(slot_id, slot_count_);
  return reinterpret_cast<const uint8_t*>(base_) +
         SlotPayloadOffset(
             slot_count_, slot_buffer_bytes_, slot_id, ready_queue_count_);
}

bool LocalShmRegion::MapRegion(int fd, std::size_t mapped_size) {
  void* mapped =
      mmap(nullptr, mapped_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    LOG(ERROR) << "mmap failed: " << std::strerror(errno);
    base_ = nullptr;
    return false;
  }
  base_        = mapped;
  mapped_size_ = mapped_size;
  return true;
}

bool LocalShmRegion::ValidateGeometry(
    uint32_t expected_slot_count,
    uint32_t expected_slot_buffer_bytes,
    uint32_t expected_ready_queue_count) const {
  if (expected_slot_count != 0 && expected_slot_count != slot_count_) {
    LOG(ERROR) << "slot_count mismatch: expected " << expected_slot_count
               << " actual " << slot_count_;
    return false;
  }
  if (expected_slot_buffer_bytes != 0 &&
      expected_slot_buffer_bytes != slot_buffer_bytes_) {
    LOG(ERROR) << "slot_buffer_bytes mismatch: expected "
               << expected_slot_buffer_bytes << " actual "
               << slot_buffer_bytes_;
    return false;
  }
  if (expected_ready_queue_count != 0 &&
      expected_ready_queue_count != ready_queue_count_) {
    LOG(ERROR) << "ready_queue_count mismatch: expected "
               << expected_ready_queue_count << " actual "
               << ready_queue_count_;
    return false;
  }
  return true;
}

} // namespace recstore
