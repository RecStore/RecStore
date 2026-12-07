#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "local_shm_protocol.h"

namespace recstore {

constexpr std::size_t kLocalShmAlignment = 64;

inline std::size_t
AlignUp(std::size_t value, std::size_t alignment = kLocalShmAlignment) {
  return (value + alignment - 1) / alignment * alignment;
}

inline std::size_t ControlBlockOffset() { return 0; }

inline std::size_t QueueHeadersOffset() {
  return AlignUp(sizeof(LocalShmControlBlock));
}

inline std::size_t TotalQueueCount(uint32_t ready_queue_count) {
  return static_cast<std::size_t>(ready_queue_count) * 2;
}

inline std::size_t QueueHeadersBytes(uint32_t ready_queue_count = 1) {
  return AlignUp(
      sizeof(LocalShmQueueHeader) * TotalQueueCount(ready_queue_count));
}

inline std::size_t QueueCellsOffset(uint32_t ready_queue_count = 1) {
  return QueueHeadersOffset() + QueueHeadersBytes(ready_queue_count);
}

inline std::size_t QueueCellsStrideBytes(uint32_t slot_count) {
  return AlignUp(
      sizeof(LocalShmQueueCell) * static_cast<std::size_t>(slot_count));
}

inline std::size_t
QueueCellsBytes(uint32_t slot_count, uint32_t ready_queue_count = 1) {
  return QueueCellsStrideBytes(slot_count) * TotalQueueCount(ready_queue_count);
}

inline std::size_t
QueueHeaderOffset(LocalQueueKind kind, uint32_t ready_queue_count = 1) {
  (void)ready_queue_count;
  return QueueHeadersOffset() +
         static_cast<std::size_t>(kind) * sizeof(LocalShmQueueHeader);
}

inline std::size_t QueueCellArrayOffset(
    uint32_t slot_count, LocalQueueKind kind, uint32_t ready_queue_count = 1) {
  return QueueCellsOffset(ready_queue_count) +
         static_cast<std::size_t>(kind) * QueueCellsStrideBytes(slot_count);
}

inline std::size_t ReadyQueueHeaderOffset(uint32_t ready_queue_id) {
  return QueueHeadersOffset() +
         sizeof(LocalShmQueueHeader) *
             static_cast<std::size_t>(1 + ready_queue_id);
}

inline std::size_t
FreeQueueHeaderOffset(uint32_t free_queue_id, uint32_t ready_queue_count = 1) {
  (void)ready_queue_count;
  return QueueHeadersOffset() +
         sizeof(LocalShmQueueHeader) * static_cast<std::size_t>(free_queue_id);
}

inline std::size_t FreeQueueCellsOffset(uint32_t slot_count,
                                        uint32_t free_queue_id,
                                        uint32_t ready_queue_count = 1) {
  return QueueCellsOffset(ready_queue_count) +
         QueueCellsStrideBytes(slot_count) *
             static_cast<std::size_t>(free_queue_id);
}

inline std::size_t
ReadyQueueHeaderOffset(uint32_t ready_queue_id, uint32_t ready_queue_count) {
  return QueueHeadersOffset() +
         sizeof(LocalShmQueueHeader) *
             static_cast<std::size_t>(ready_queue_count + ready_queue_id);
}

inline std::size_t ReadyQueueCellsOffset(uint32_t slot_count,
                                         uint32_t ready_queue_id,
                                         uint32_t ready_queue_count = 1) {
  return QueueCellsOffset(ready_queue_count) +
         QueueCellsStrideBytes(slot_count) *
             static_cast<std::size_t>(ready_queue_count + ready_queue_id);
}

inline std::size_t
SlotHeadersOffset(uint32_t slot_count, uint32_t ready_queue_count = 1) {
  return QueueCellsOffset(ready_queue_count) +
         QueueCellsBytes(slot_count, ready_queue_count);
}

inline std::size_t SlotHeadersBytes(uint32_t slot_count) {
  return AlignUp(
      sizeof(LocalShmSlotHeader) * static_cast<std::size_t>(slot_count));
}

inline std::size_t
SlotPayloadsOffset(uint32_t slot_count, uint32_t ready_queue_count = 1) {
  return SlotHeadersOffset(slot_count, ready_queue_count) +
         SlotHeadersBytes(slot_count);
}

inline std::size_t SlotPayloadOffset(
    uint32_t slot_count,
    uint32_t slot_buffer_bytes,
    uint32_t slot_id,
    uint32_t ready_queue_count = 1) {
  return SlotPayloadsOffset(slot_count, ready_queue_count) +
         static_cast<std::size_t>(slot_id) * AlignUp(slot_buffer_bytes);
}

inline std::size_t TotalRegionBytes(uint32_t slot_count,
                                    uint32_t slot_buffer_bytes,
                                    uint32_t ready_queue_count = 1) {
  return SlotPayloadsOffset(slot_count, ready_queue_count) +
         static_cast<std::size_t>(slot_count) * AlignUp(slot_buffer_bytes);
}

// Overflow-checked variant of TotalRegionBytes. Large geometries (for example
// many slots with multi-gigabyte payloads) can wrap size_t, which would make
// the caller create and mmap a region far smaller than requested. Returns
// false when the geometry cannot be represented as a size_t.
inline bool TryTotalRegionBytes(
    uint32_t slot_count,
    uint32_t slot_buffer_bytes,
    uint32_t ready_queue_count,
    std::size_t* total_bytes) {
  if (total_bytes == nullptr || slot_count == 0 || slot_buffer_bytes == 0 ||
      ready_queue_count == 0) {
    return false;
  }
  const auto align_up = [](unsigned __int128 value) {
    const unsigned __int128 alignment = kLocalShmAlignment;
    return (value + alignment - 1) / alignment * alignment;
  };
  const unsigned __int128 control_bytes =
      align_up(sizeof(LocalShmControlBlock));
  const unsigned __int128 total_queue_count =
      static_cast<unsigned __int128>(ready_queue_count) * 2;
  const unsigned __int128 queue_headers_bytes =
      align_up(sizeof(LocalShmQueueHeader) * total_queue_count);
  const unsigned __int128 queue_cells_bytes =
      align_up(sizeof(LocalShmQueueCell) *
               static_cast<unsigned __int128>(slot_count)) *
      total_queue_count;
  const unsigned __int128 slot_headers_bytes = align_up(
      sizeof(LocalShmSlotHeader) * static_cast<unsigned __int128>(slot_count));
  const unsigned __int128 payload_bytes =
      static_cast<unsigned __int128>(slot_count) *
      align_up(static_cast<unsigned __int128>(slot_buffer_bytes));
  const unsigned __int128 total =
      control_bytes + queue_headers_bytes + queue_cells_bytes +
      slot_headers_bytes + payload_bytes;
  if (total > std::numeric_limits<std::size_t>::max()) {
    return false;
  }
  *total_bytes = static_cast<std::size_t>(total);
  return true;
}

} // namespace recstore
