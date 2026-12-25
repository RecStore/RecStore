#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "storage/allocator/ssd/ssd_block_allocator.h"
#include "storage/io_backend/io_backend.h"

class SsdBuddyAllocator : public SsdBlockAllocator {
public:
  SsdBuddyAllocator(IOBackend* backend,
                    int min_block_size,
                    int num_levels,
                    uint64_t capacity_bytes,
                    uint64_t base_byte_offset)
      : backend_(backend),
        min_block_size_(min_block_size),
        num_levels_(num_levels),
        total_min_blocks_(capacity_bytes / min_block_size),
        base_byte_offset_(base_byte_offset) {
    if (backend_ == nullptr || min_block_size_ <= 0 || num_levels_ <= 0) {
      throw std::invalid_argument("invalid SsdBuddyAllocator config");
    }
    free_lists_.resize(num_levels_);
    const uint64_t max_block_min_units = uint64_t{1} << (num_levels_ - 1);
    for (uint64_t block = 1; block + max_block_min_units <= total_min_blocks_;
         block += max_block_min_units) {
      free_lists_.back().insert(block);
    }
  }

  uint64_t Alloc(size_t data_size) override {
    std::lock_guard<std::mutex> lock(mu_);
    const int level      = LevelFor(data_size);
    const uint64_t block = AllocAtLevel(level);
    if (block != kInvalidHandle) {
      allocated_levels_.emplace(block, level);
    }
    return block;
  }

  void Free(uint64_t block_addr) override {
    if (block_addr == kInvalidHandle || block_addr == 0) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    const auto found = allocated_levels_.find(block_addr);
    if (found == allocated_levels_.end()) {
      return;
    }
    FreeAtLevel(block_addr, found->second);
    allocated_levels_.erase(found);
  }

  void Write(uint64_t block_addr, const void* data, size_t data_size) override {
    const int level = AllocationLevel(block_addr);
    const uint64_t capacity =
        (static_cast<uint64_t>(min_block_size_) << level) - kHeaderSize;
    if (data_size > capacity) {
      throw std::invalid_argument("SsdBuddyAllocator write exceeds block size");
    }
    WriteWithLevel(block_addr, level, data, data_size);
  }

  size_t Read(uint64_t block_addr, void* out_buf, size_t buf_size) override {
    const int level           = AllocationLevel(block_addr);
    const uint64_t block_size = static_cast<uint64_t>(min_block_size_) << level;
    const uint64_t byte_offset = BlockByteOffset(block_addr);
    const PageID_t start       = byte_offset / PAGE_SIZE;
    const uint64_t page_off    = byte_offset % PAGE_SIZE;
    const uint64_t pages = (page_off + block_size + PAGE_SIZE - 1) / PAGE_SIZE;
    std::vector<std::shared_lock<std::shared_mutex>> locks;
    LockStripesShared(start, pages, locks);
    char* buf     = backend_->AllocateBuffer(pages);
    size_t actual = 0;
    try {
      backend_->BatchReadPages({{start, buf, pages}});
      uint32_t data_size = 0;
      std::memcpy(&data_size, buf + page_off, sizeof(data_size));
      const size_t max_payload = static_cast<size_t>(block_size - kHeaderSize);
      const size_t clamped =
          std::min(static_cast<size_t>(data_size), max_payload);
      actual = std::min(buf_size, clamped);
      if (out_buf != nullptr && actual > 0) {
        std::memcpy(out_buf, buf + page_off + kHeaderSize, actual);
      }
    } catch (...) {
      backend_->FreeBuffer(buf);
      throw;
    }
    backend_->FreeBuffer(buf);
    return actual;
  }

  void BatchRead(const std::vector<ReadEntry>& entries,
                 std::vector<size_t>& out_sizes) override {
    out_sizes.assign(entries.size(), 0);
    if (entries.empty()) {
      return;
    }
    struct ReadPlan {
      size_t entry_idx  = 0;
      PageID_t start    = 0;
      uint64_t page_off = 0;
      uint64_t pages    = 0;
      size_t buf_offset = 0;
      size_t slot_cap   = 0;
    };
    std::vector<ReadPlan> plans;
    plans.reserve(entries.size());
    std::vector<uint64_t> stripe_ids;
    uint64_t total_pages = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].handle == 0 || entries[i].handle == kInvalidHandle) {
          continue;
        }
        const int level = allocated_levels_.at(entries[i].handle);
        const uint64_t block_size =
            static_cast<uint64_t>(min_block_size_) << level;
        const uint64_t byte_offset = BlockByteOffset(entries[i].handle);
        const PageID_t start       = byte_offset / PAGE_SIZE;
        const uint64_t page_off    = byte_offset % PAGE_SIZE;
        const uint64_t pages =
            (page_off + block_size + PAGE_SIZE - 1) / PAGE_SIZE;
        plans.push_back(
            {i,
             start,
             page_off,
             pages,
             total_pages,
             static_cast<size_t>(block_size - kHeaderSize)});
        total_pages += pages;
        for (uint64_t p = 0; p < pages; ++p) {
          stripe_ids.push_back((start + p) & (kIoStripeCount - 1));
        }
      }
    }
    if (plans.empty()) {
      return;
    }
    std::sort(stripe_ids.begin(), stripe_ids.end());
    stripe_ids.erase(
        std::unique(stripe_ids.begin(), stripe_ids.end()), stripe_ids.end());
    std::vector<std::shared_lock<std::shared_mutex>> locks;
    locks.reserve(stripe_ids.size());
    for (uint64_t sid : stripe_ids) {
      locks.emplace_back(io_stripes_[sid]);
    }
    char* buf = backend_->AllocateBuffer(total_pages);
    std::vector<IOBackend::IOEntry> io_entries;
    io_entries.reserve(plans.size());
    for (const auto& plan : plans) {
      io_entries.push_back(
          {plan.start, buf + plan.buf_offset * PAGE_SIZE, plan.pages});
    }
    try {
      backend_->BatchReadPages(io_entries);
      for (const auto& plan : plans) {
        const char* slot   = buf + plan.buf_offset * PAGE_SIZE + plan.page_off;
        uint32_t data_size = 0;
        std::memcpy(&data_size, slot, sizeof(data_size));
        const size_t actual =
            std::min(static_cast<size_t>(data_size), plan.slot_cap);
        if (entries[plan.entry_idx].out_buf != nullptr && actual > 0) {
          std::memcpy(
              entries[plan.entry_idx].out_buf, slot + kHeaderSize, actual);
        }
        out_sizes[plan.entry_idx] = actual;
      }
    } catch (...) {
      backend_->FreeBuffer(buf);
      throw;
    }
    backend_->FreeBuffer(buf);
  }

  uint64_t AllocAndWrite(const void* data, size_t data_size) override {
    const uint64_t handle = Alloc(data_size);
    if (handle != kInvalidHandle) {
      Write(handle, data, data_size);
    }
    return handle;
  }

  size_t SlotCapacity(uint64_t block_addr) const override {
    if (block_addr == 0 || block_addr == kInvalidHandle) {
      return 0;
    }
    return (static_cast<uint64_t>(min_block_size_)
            << AllocationLevel(block_addr)) -
           kHeaderSize;
  }

  static constexpr int kHeaderSize = 8;

private:
  int AllocationLevel(uint64_t block_addr) const {
    std::lock_guard<std::mutex> lock(mu_);
    return allocated_levels_.at(block_addr);
  }

  int LevelFor(size_t data_size) const {
    const uint64_t needed = static_cast<uint64_t>(data_size) + kHeaderSize;
    for (int level = 0; level < num_levels_; ++level) {
      if ((static_cast<uint64_t>(min_block_size_) << level) >= needed) {
        return level;
      }
    }
    throw std::invalid_argument("SsdBuddyAllocator value too large");
  }

  uint64_t AllocAtLevel(int level) {
    for (int cur = level; cur < num_levels_; ++cur) {
      if (free_lists_[cur].empty()) {
        continue;
      }
      uint64_t block = *free_lists_[cur].begin();
      free_lists_[cur].erase(block);
      while (cur > level) {
        --cur;
        const uint64_t buddy = block + (uint64_t{1} << cur);
        free_lists_[cur].insert(buddy);
      }
      return block;
    }
    return kInvalidHandle;
  }

  void FreeAtLevel(uint64_t block, int level) {
    while (level + 1 < num_levels_) {
      // Handles are 1-based while buddy pairing is XOR on 0-based block
      // indices; arithmetic directly on the handle would pair 2 with 3.
      const uint64_t index = block - 1;
      const uint64_t buddy = (index ^ (uint64_t{1} << level)) + 1;
      auto it              = free_lists_[level].find(buddy);
      if (it == free_lists_[level].end()) {
        break;
      }
      free_lists_[level].erase(it);
      block = std::min(block, buddy);
      ++level;
    }
    free_lists_[level].insert(block);
  }

  uint64_t BlockByteOffset(uint64_t block_addr) const {
    return base_byte_offset_ + block_addr * min_block_size_;
  }

  void LockStripesShared(
      PageID_t start,
      uint64_t pages,
      std::vector<std::shared_lock<std::shared_mutex>>& locks) const {
    std::vector<uint64_t> ids;
    ids.reserve(std::min<uint64_t>(pages, kIoStripeCount));
    for (uint64_t p = 0; p < pages; ++p) {
      ids.push_back((start + p) & (kIoStripeCount - 1));
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    locks.reserve(ids.size());
    for (uint64_t id : ids) {
      locks.emplace_back(io_stripes_[id]);
    }
  }

  void LockStripesUnique(
      PageID_t start,
      uint64_t pages,
      std::vector<std::unique_lock<std::shared_mutex>>& locks) const {
    std::vector<uint64_t> ids;
    ids.reserve(std::min<uint64_t>(pages, kIoStripeCount));
    for (uint64_t p = 0; p < pages; ++p) {
      ids.push_back((start + p) & (kIoStripeCount - 1));
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    locks.reserve(ids.size());
    for (uint64_t id : ids) {
      locks.emplace_back(io_stripes_[id]);
    }
  }

  void WriteWithLevel(
      uint64_t block_addr, int level, const void* data, size_t data_size) {
    const uint64_t block_size = static_cast<uint64_t>(min_block_size_) << level;
    const uint64_t byte_offset = BlockByteOffset(block_addr);
    const PageID_t start       = byte_offset / PAGE_SIZE;
    const uint64_t page_off    = byte_offset % PAGE_SIZE;
    const uint64_t pages = (page_off + block_size + PAGE_SIZE - 1) / PAGE_SIZE;
    std::vector<std::unique_lock<std::shared_mutex>> locks;
    LockStripesUnique(start, pages, locks);
    char* buf            = backend_->AllocateBuffer(pages);
    const bool full_page = (page_off == 0) && (block_size >= PAGE_SIZE) &&
                           (kHeaderSize + data_size == pages * PAGE_SIZE);
    try {
      if (!full_page) {
        backend_->BatchReadPages({{start, buf, pages}});
      }
      const uint32_t n = static_cast<uint32_t>(data_size);
      const uint32_t l = static_cast<uint32_t>(level);
      std::memcpy(buf + page_off, &n, sizeof(n));
      std::memcpy(buf + page_off + sizeof(n), &l, sizeof(l));
      std::memcpy(buf + page_off + kHeaderSize, data, data_size);
      backend_->BatchWritePages({{start, buf, pages}});
    } catch (...) {
      backend_->FreeBuffer(buf);
      throw;
    }
    backend_->FreeBuffer(buf);
  }

  static constexpr uint64_t kIoStripeCount = 64;
  IOBackend* backend_;
  const int min_block_size_;
  const int num_levels_;
  const uint64_t total_min_blocks_;
  const uint64_t base_byte_offset_;
  mutable std::mutex mu_;
  mutable std::array<std::shared_mutex, kIoStripeCount> io_stripes_;
  std::vector<std::unordered_set<uint64_t>> free_lists_;
  // Allocation sizes exist before the first write and survive shorter rewrites.
  std::unordered_map<uint64_t, int> allocated_levels_;
};

FACTORY_REGISTER(
    SsdBlockAllocator,
    SSD_BUDDY,
    SsdBuddyAllocator,
    IOBackend*,
    int,
    int,
    uint64_t,
    uint64_t);
