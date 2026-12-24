#pragma once

#include <algorithm>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "base/factory.h"
#include "storage/allocator/ssd/ssd_buddy_allocator.h"
#include "storage/allocator/ssd/ssd_slab_allocator.h"
#include "storage/io_backend/io_backend.h"
#include "storage/value_store/value_store.h"

class SsdValueStore : public ValueStore {
public:
  explicit SsdValueStore(const BaseKVConfig& config) {
    const auto& v = config.json_config_.at("value");
    if (!v.contains("path") || v.at("path").get<std::string>().empty()) {
      throw std::invalid_argument(
          "SsdValueStore requires non-empty value.path");
    }
    const auto& ssd = v.at("ssd_allocator");
    const auto& io  = ssd.at("io");

    BaseKVConfig io_cfg        = config;
    auto& j                    = io_cfg.json_config_;
    j["io_backend_type"]       = io.value("type", "IOURING");
    j["file_path"]             = v.at("path").get<std::string>();
    j["queue_cnt"]             = io.value("queue_depth", 512);
    j["completion_poll_spins"] = io.value("completion_poll_spins", 8192);
    j["page_id_offset"] =
        io.value("base_offset_bytes", static_cast<uint64_t>(0)) / PAGE_SIZE;

    using IOF = base::Factory<IOBackend, const BaseKVConfig&>;
    io_backend_.reset(IOF::NewInstance(j.at("io_backend_type"), io_cfg));
    io_backend_->init();

    const std::string allocator_type = ssd.value("type", "SSD_SLAB");
    const uint64_t capacity_bytes    = ssd.at("capacity_bytes").get<uint64_t>();
    const uint64_t base_offset =
        ssd.value("base_offset_bytes", static_cast<uint64_t>(0));
    if (allocator_type == "SSD_SLAB") {
      std::vector<int> classes{128, 256, 512, 1024, 4096};
      if (ssd.contains("size_classes")) {
        classes = ssd.at("size_classes").get<std::vector<int>>();
      }
      allocator_.reset(new SsdSlabAllocator(
          io_backend_.get(), classes, capacity_bytes, base_offset));
    } else if (allocator_type == "SSD_BUDDY") {
      const int min_block = ssd.value("min_block_size", 128);
      const int max_block = ssd.value("max_block_size", 4096);
      int levels          = 1;
      for (int size = min_block; size < max_block; size <<= 1) {
        ++levels;
      }
      allocator_.reset(new SsdBuddyAllocator(
          io_backend_.get(), min_block, levels, capacity_bytes, base_offset));
    } else {
      throw std::invalid_argument("unknown SSD allocator: " + allocator_type);
    }
  }

  uint64_t Alloc(size_t size) override {
    const uint64_t handle = allocator_->Alloc(size);
    if (handle == SsdBlockAllocator::kInvalidHandle)
      return kValueHandleNone;
    live_allocs_.fetch_add(1, std::memory_order_relaxed);
    return handle;
  }

  void Write(uint64_t handle, const void* data, size_t size) override {
    if (handle != kValueHandleNone) {
      payload_written_bytes_.fetch_add(size, std::memory_order_relaxed);
      allocator_->Write(handle, data, size);
    }
  }

  uint64_t AllocAndWrite(const void* data, size_t size) override {
    payload_written_bytes_.fetch_add(size, std::memory_order_relaxed);
    const uint64_t handle = allocator_->AllocAndWrite(data, size);
    if (handle == SsdBlockAllocator::kInvalidHandle)
      return kValueHandleNone;
    live_allocs_.fetch_add(1, std::memory_order_relaxed);
    return handle;
  }

  size_t Read(uint64_t handle, void* out_buf, size_t buf_size) override {
    if (handle == kValueHandleNone) {
      return 0;
    }
    const size_t actual = allocator_->Read(handle, out_buf, buf_size);
    payload_read_bytes_.fetch_add(actual, std::memory_order_relaxed);
    return actual;
  }

  void Free(uint64_t handle) override {
    if (handle != kValueHandleNone) {
      allocator_->Free(handle);
      live_allocs_.fetch_sub(1, std::memory_order_relaxed);
    }
  }

  // Slots are allocated per value and only returned by Free/Retire.
  bool RetainsValueBytesUntilRetire() const override { return true; }

  size_t SlotCapacity(uint64_t handle) const override {
    return allocator_->SlotCapacity(handle);
  }

  void BatchWrite(const std::vector<uint64_t>& handles,
                  const std::vector<WriteSpec>& specs) override {
    if (handles.size() != specs.size()) {
      throw std::invalid_argument("SsdValueStore::BatchWrite size mismatch");
    }
    std::vector<uint64_t> raw_handles;
    std::vector<SsdBlockAllocator::WriteEntry> entries;
    for (size_t i = 0; i < handles.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        continue;
      }
      payload_written_bytes_.fetch_add(
          specs[i].size, std::memory_order_relaxed);
      raw_handles.push_back(handles[i]);
      entries.push_back({specs[i].data, specs[i].size});
    }
    allocator_->BatchWrite(raw_handles, entries);
  }

  void BatchRead(const std::vector<uint64_t>& handles,
                 std::vector<ReadResult>& out_results) override {
    constexpr size_t kMaxBatchIoEntries = 32768;
    out_results.resize(handles.size());
    std::vector<SsdBlockAllocator::ReadEntry> entries;
    std::vector<size_t> indices;
    entries.reserve(std::min(handles.size(), kMaxBatchIoEntries));
    indices.reserve(std::min(handles.size(), kMaxBatchIoEntries));
    auto flush = [&]() {
      std::vector<size_t> sizes;
      allocator_->BatchRead(entries, sizes);
      if (sizes.size() != indices.size()) {
        throw std::runtime_error(
            "SsdValueStore::BatchRead result size mismatch");
      }
      for (size_t i = 0; i < indices.size(); ++i) {
        payload_read_bytes_.fetch_add(sizes[i], std::memory_order_relaxed);
        out_results[indices[i]].data.resize(sizes[i]);
      }
      entries.clear();
      indices.clear();
    };
    for (size_t i = 0; i < handles.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        out_results[i].data.clear();
        continue;
      }
      out_results[i].data.resize(SlotCapacity(handles[i]));
      entries.push_back({handles[i], out_results[i].data.data()});
      indices.push_back(i);
      if (entries.size() == kMaxBatchIoEntries) {
        flush();
      }
    }
    if (!entries.empty()) {
      flush();
    }
  }

  std::vector<uint64_t>
  BatchAllocAndWrite(const std::vector<WriteSpec>& specs) override {
    constexpr size_t kMaxBatchIoEntries = 1024;
    std::vector<uint64_t> handles;
    handles.reserve(specs.size());
    try {
      for (size_t begin = 0; begin < specs.size();
           begin += kMaxBatchIoEntries) {
        const size_t end = std::min(begin + kMaxBatchIoEntries, specs.size());
        std::vector<SsdBlockAllocator::WriteEntry> entries;
        entries.reserve(end - begin);
        for (size_t i = begin; i < end; ++i) {
          entries.push_back({specs[i].data, specs[i].size});
        }
        std::vector<uint64_t> chunk_handles =
            allocator_->BatchAllocAndWrite(entries);
        for (size_t i = begin; i < end; ++i) {
          payload_written_bytes_.fetch_add(
              specs[i].size, std::memory_order_relaxed);
        }
        for (uint64_t handle : chunk_handles) {
          if (handle == SsdBlockAllocator::kInvalidHandle) {
            handles.push_back(kValueHandleNone);
          } else {
            live_allocs_.fetch_add(1, std::memory_order_relaxed);
            handles.push_back(handle);
          }
        }
      }
    } catch (...) {
      for (uint64_t handle : handles)
        Free(handle);
      throw;
    }
    return handles;
  }

  void
  ReadIntoWithWork(const std::vector<SsdBlockAllocator::ReadEntry>& entries,
                   std::vector<size_t>& out_sizes,
                   const std::function<void()>& work) {
    allocator_->BatchReadWithWork(entries, out_sizes, work);
    for (size_t size : out_sizes)
      payload_read_bytes_.fetch_add(size, std::memory_order_relaxed);
  }

  void ResetStats() override {
    io_backend_->ResetReadStats();
    io_backend_->ResetWriteStats();
    payload_read_bytes_.store(0, std::memory_order_relaxed);
    payload_written_bytes_.store(0, std::memory_order_relaxed);
  }

  std::string ExtraResultFields() const override {
    const auto stats  = io_backend_->GetReadStats();
    const auto writes = io_backend_->GetWriteStats();
    std::ostringstream out;
    out << " ssd_live_allocs=" << live_allocs_.load(std::memory_order_relaxed)
        << " layout_strategy=plain" << " layout_page_reads=" << stats.page_reads
        << " layout_bytes_read=" << stats.bytes_read
        << " layout_page_writes=" << writes.page_writes
        << " layout_bytes_written=" << writes.bytes_written
        << " layout_payload_bytes_read="
        << payload_read_bytes_.load(std::memory_order_relaxed)
        << " layout_payload_bytes_written="
        << payload_written_bytes_.load(std::memory_order_relaxed);
    if (const auto* slab =
            dynamic_cast<const SsdSlabAllocator*>(allocator_.get()))
      out << " ssd_joined_read_pages=" << slab->JoinedReadPages()
          << " ssd_inflight_read_pages=" << slab->InflightReadPages();
    return out.str();
  }

private:
  std::unique_ptr<IOBackend> io_backend_;
  std::unique_ptr<SsdBlockAllocator> allocator_;
  std::atomic<uint64_t> payload_read_bytes_{0};
  std::atomic<uint64_t> payload_written_bytes_{0};
  std::atomic<uint64_t> live_allocs_{0};
};

FACTORY_REGISTER(
    ValueStore, SSD_VALUE_STORE, SsdValueStore, const BaseKVConfig&);
