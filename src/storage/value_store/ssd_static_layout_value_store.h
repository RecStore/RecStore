#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <array>
#include <queue>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/factory.h"
#include "storage/io_backend/io_backend.h"
#include "storage/ssd_layout/ssd_layout.h"
#include "storage/value_store/value_store.h"

class SsdStaticLayoutValueStore : public ValueStore {
public:
  struct Stats {
    uint64_t logical_rows          = 0;
    uint64_t physical_copies       = 0;
    uint64_t page_reads            = 0;
    uint64_t page_writes           = 0;
    uint64_t requested_rows        = 0;
    uint64_t effective_rows        = 0;
    uint64_t bytes_read            = 0;
    uint64_t bytes_written         = 0;
    uint64_t payload_read_bytes    = 0;
    uint64_t payload_written_bytes = 0;
  };

  explicit SsdStaticLayoutValueStore(const BaseKVConfig& config) {
    const auto& value               = config.json_config_.at("value");
    const auto& layout              = value.at("ssd_layout");
    const std::string strategy_name = layout.at("strategy").get<std::string>();
    const auto strategy             = ssd_layout::ParseStrategy(strategy_name);
    if (strategy != ssd_layout::Strategy::kBandana &&
        strategy != ssd_layout::Strategy::kMaxEmbed) {
      throw std::invalid_argument(
          "SSD_STATIC_LAYOUT_VALUE_STORE requires bandana or maxembed");
    }
    const uint32_t row_size = static_cast<uint32_t>(
        value.at("default_value_size_hint").get<uint64_t>());
    artifact_ =
        ssd_layout::LoadArtifact(layout.at("mapping_path").get<std::string>());
    ssd_layout::CheckArtifact(artifact_, strategy, row_size);
    if (artifact_.page_size != PAGE_SIZE) {
      throw std::invalid_argument("SSD layout page size must equal PAGE_SIZE");
    }
    for (uint32_t index = 0; index < artifact_.keys.size(); ++index) {
      key_to_row_.emplace(artifact_.keys[index], index);
    }
    for (const auto& row : artifact_.copies) {
      copy_count_ += row.size();
    }

    const json io =
        value.contains("io")
            ? value.at("io")
            : value.value("ssd_allocator", json::object())
                  .value("io", json::object());
    BaseKVConfig io_config = config;
    auto& json             = io_config.json_config_;
    const uint64_t base_offset =
        io.value("base_offset_bytes", static_cast<uint64_t>(0));
    if (base_offset % PAGE_SIZE != 0) {
      throw std::invalid_argument(
          "SSD layout base offset must be page aligned");
    }
    page_id_offset_               = base_offset / PAGE_SIZE;
    json["io_backend_type"]       = io.value("type", "IOURING");
    json["file_path"]             = value.at("path").get<std::string>();
    json["queue_cnt"]             = io.value("queue_depth", 512);
    json["completion_poll_spins"] = io.value("completion_poll_spins", 8192);
    json["page_id_offset"]        = page_id_offset_;
    using IOF = base::Factory<IOBackend, const BaseKVConfig&>;
    io_backend_.reset(IOF::NewInstance(json.at("io_backend_type"), io_config));
    io_backend_->init();
  }

  ssd_layout::Strategy strategy() const { return artifact_.strategy; }
  uint64_t checksum() const { return artifact_.checksum; }
  Stats stats() const {
    Stats out;
    out.logical_rows    = artifact_.keys.size();
    out.physical_copies = copy_count_;
    out.page_reads      = page_reads_.load(std::memory_order_relaxed);
    out.page_writes     = page_writes_.load(std::memory_order_relaxed);
    out.requested_rows  = requested_rows_.load(std::memory_order_relaxed);
    out.effective_rows  = effective_rows_.load(std::memory_order_relaxed);
    out.bytes_read      = bytes_read_.load(std::memory_order_relaxed);
    out.bytes_written   = bytes_written_.load(std::memory_order_relaxed);
    out.payload_read_bytes =
        payload_read_bytes_.load(std::memory_order_relaxed);
    out.payload_written_bytes =
        payload_written_bytes_.load(std::memory_order_relaxed);
    return out;
  }

  uint64_t Alloc(size_t) override { return RejectAlloc(); }
  uint64_t AllocAndWrite(const void*, size_t) override { return RejectAlloc(); }
  std::vector<uint64_t>
  BatchAllocAndWrite(const std::vector<WriteSpec>&) override {
    throw std::invalid_argument(
        "SSD_STATIC_LAYOUT_VALUE_STORE placement is fixed");
  }
  uint64_t AllocAndWrite(uint64_t key, const void* data, size_t size) override {
    const uint64_t handle = HandleForKey(key);
    Write(handle, data, size);
    return handle;
  }
  std::vector<uint64_t>
  BatchAllocAndWrite(const std::vector<uint64_t>& keys,
                     const std::vector<WriteSpec>& specs) override {
    if (keys.size() != specs.size()) {
      throw std::invalid_argument("static SSD layout batch size mismatch");
    }
    std::vector<uint64_t> handles;
    handles.reserve(keys.size());
    for (uint64_t key : keys) {
      handles.push_back(HandleForKey(key));
    }
    BatchWrite(handles, specs);
    return handles;
  }
  ValueStore::LayoutId GetLayoutId() const override {
    return {static_cast<uint32_t>(artifact_.strategy), artifact_.checksum};
  }

  void Write(uint64_t handle, const void* data, size_t size) override {
    const auto& copies = CopiesOf(handle);
    if (size != artifact_.row_size) {
      throw std::invalid_argument("static SSD layout value size mismatch");
    }
    std::vector<RowPatch> patches;
    patches.reserve(copies.size());
    for (const auto& copy : copies) {
      patches.push_back({copy.page_id, copy.byte_offset, data, size});
    }
    ApplyPatches(patches);
  }

  void BatchWrite(const std::vector<uint64_t>& handles,
                  const std::vector<WriteSpec>& specs) override {
    if (handles.size() != specs.size()) {
      throw std::invalid_argument("static SSD layout batch size mismatch");
    }
    std::vector<RowPatch> patches;
    patches.reserve(handles.size());
    for (size_t i = 0; i < handles.size(); ++i) {
      if (specs[i].size != artifact_.row_size) {
        throw std::invalid_argument("static SSD layout value size mismatch");
      }
      for (const auto& copy : CopiesOf(handles[i])) {
        patches.push_back(
            {copy.page_id, copy.byte_offset, specs[i].data, specs[i].size});
      }
    }
    // One read-modify-write per page, not per row and replica: rows that
    // share a page (and every MaxEmbed replica page) otherwise rewrite the
    // same 4 KiB page once per row.
    ApplyPatches(patches);
  }

  size_t Read(uint64_t handle, void* out_buf, size_t buf_size) override {
    const auto& copies = CopiesOf(handle);
    if (buf_size < artifact_.row_size) {
      throw std::invalid_argument("static SSD layout read buffer is too small");
    }
    const auto& copy = copies.front();
    auto locked      = LockPages({copy.page_id}, false);
    ReadPage(copy, out_buf);
    requested_rows_.fetch_add(1, std::memory_order_relaxed);
    effective_rows_.fetch_add(1, std::memory_order_relaxed);
    payload_read_bytes_.fetch_add(
        artifact_.row_size, std::memory_order_relaxed);
    return artifact_.row_size;
  }

  void BatchRead(const std::vector<uint64_t>& handles,
                 std::vector<ReadResult>& out_results) override {
    out_results.resize(handles.size());
    std::vector<char> done(handles.size(), 1);
    std::vector<const std::vector<ssd_layout::Location>*> copies(
        handles.size());
    size_t remaining = 0;
    bool single_copy = artifact_.strategy == ssd_layout::Strategy::kBandana;
    for (size_t i = 0; i < handles.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        out_results[i].data.clear();
        continue;
      }
      copies[i] = &CopiesOf(handles[i]);
      done[i]   = 0;
      ++remaining;
      out_results[i].data.resize(artifact_.row_size);
      if (copies[i]->size() != 1) {
        single_copy = false;
      }
    }
    requested_rows_.fetch_add(remaining, std::memory_order_relaxed);
    payload_read_bytes_.fetch_add(
        remaining * artifact_.row_size, std::memory_order_relaxed);
    if (remaining == 0) {
      return;
    }

    struct Hit {
      uint32_t request;
      uint32_t byte_offset;
    };
    struct PagePlan {
      uint64_t page_id;
      std::vector<Hit> hits;
    };
    std::vector<PagePlan> plans;
    if (single_copy) {
      // Every request has exactly one replica: group requests by their only
      // page in one pass. No set cover is needed, so page selection is O(N).
      std::unordered_map<uint64_t, size_t> plan_of_page;
      for (size_t i = 0; i < handles.size(); ++i) {
        if (done[i]) {
          continue;
        }
        const auto& copy    = copies[i]->front();
        auto [it, inserted] = plan_of_page.emplace(copy.page_id, plans.size());
        if (inserted) {
          plans.push_back({copy.page_id, {}});
        }
        plans[it->second].hits.push_back(
            {static_cast<uint32_t>(i), copy.byte_offset});
      }
      effective_rows_.fetch_add(remaining, std::memory_order_relaxed);
    } else {
      // Greedy set cover over replica pages, but build the inverted index and
      // the cover counts once and update them lazily through a max-heap keyed
      // by (cover_count, -page_id). This reproduces the original selection
      // order exactly while replacing the per-round O(N) rescans.
      std::unordered_map<uint64_t, std::vector<Hit>> index;
      index.reserve(remaining * 2);
      std::unordered_map<uint64_t, uint32_t> cover;
      cover.reserve(remaining * 2);
      for (size_t i = 0; i < handles.size(); ++i) {
        if (done[i]) {
          continue;
        }
        const auto& row = *copies[i];
        for (size_t copy_index = 0; copy_index < row.size(); ++copy_index) {
          const auto& copy = row[copy_index];
          // Deliberate improvement over the baseline: several replicas of one
          // row can share a page, and cover counts distinct rows a page can
          // serve. Double-counting them could prefer a page that covers fewer
          // real rows and read a later, worse page as well.
          bool repeated_page = false;
          for (size_t prior = 0; prior < copy_index; ++prior) {
            if (row[prior].page_id == copy.page_id) {
              repeated_page = true;
              break;
            }
          }
          if (repeated_page) {
            continue;
          }
          index[copy.page_id].push_back(
              {static_cast<uint32_t>(i), copy.byte_offset});
          ++cover[copy.page_id];
        }
      }
      struct HeapItem {
        uint32_t count;
        uint64_t page_id;
      };
      struct HeapOrder {
        bool operator()(const HeapItem& a, const HeapItem& b) const {
          if (a.count != b.count) {
            return a.count < b.count;
          }
          return a.page_id > b.page_id;
        }
      };
      std::priority_queue<HeapItem, std::vector<HeapItem>, HeapOrder> queue;
      for (const auto& item : cover) {
        queue.push({item.second, item.first});
      }
      uint64_t assigned = 0;
      while (remaining > 0) {
        HeapItem best{};
        for (;;) {
          best = queue.top();
          queue.pop();
          const auto current = cover.find(best.page_id);
          if (current != cover.end() && current->second == best.count) {
            break;
          }
        }
        PagePlan plan{best.page_id, {}};
        for (const auto& hit : index[best.page_id]) {
          if (done[hit.request]) {
            continue;
          }
          plan.hits.push_back(hit);
          done[hit.request] = 1;
          --remaining;
          ++assigned;
          const auto& row = *copies[hit.request];
          for (size_t copy_index = 0; copy_index < row.size(); ++copy_index) {
            const auto& copy = row[copy_index];
            if (copy.page_id == best.page_id) {
              continue;
            }
            bool repeated_page = false;
            // Same same-row/same-page dedupe as the inverted-index build above.
            for (size_t prior = 0; prior < copy_index; ++prior) {
              if (row[prior].page_id == copy.page_id) {
                repeated_page = true;
                break;
              }
            }
            if (repeated_page) {
              continue;
            }
            auto current = cover.find(copy.page_id);
            if (current == cover.end() || current->second == 0) {
              continue;
            }
            --current->second;
            queue.push({current->second, copy.page_id});
          }
        }
        if (!plan.hits.empty()) {
          plans.push_back(std::move(plan));
        }
        cover[best.page_id] = 0;
      }
      effective_rows_.fetch_add(assigned, std::memory_order_relaxed);
    }

    // Read selected pages in bounded windows so page locks and scratch buffers
    // stay capped. Sorting gives the I/O backend sequential page access.
    std::sort(
        plans.begin(), plans.end(), [](const PagePlan& a, const PagePlan& b) {
          return a.page_id < b.page_id;
        });
    for (size_t begin = 0; begin < plans.size(); begin += kIoWindowPages) {
      const size_t end = std::min(plans.size(), begin + kIoWindowPages);
      std::vector<uint64_t> page_ids;
      page_ids.reserve(end - begin);
      for (size_t i = begin; i < end; ++i) {
        page_ids.push_back(plans[i].page_id);
      }
      auto locked = LockPages(std::move(page_ids), false);
      PageBuffers buffers(io_backend_.get());
      std::vector<char*> pages;
      pages.reserve(end - begin);
      std::vector<IOBackend::IOEntry> entries;
      entries.reserve(end - begin);
      for (size_t i = begin; i < end; ++i) {
        char* page = buffers.Allocate();
        pages.push_back(page);
        entries.push_back({plans[i].page_id + page_id_offset_, page, 1});
      }
      io_backend_->BatchReadPages(entries);
      page_reads_.fetch_add(entries.size(), std::memory_order_relaxed);
      bytes_read_.fetch_add(
          entries.size() * PAGE_SIZE, std::memory_order_relaxed);
      for (size_t i = begin; i < end; ++i) {
        const char* page = pages[i - begin];
        for (const auto& hit : plans[i].hits) {
          std::memcpy(out_results[hit.request].data.data(),
                      page + hit.byte_offset,
                      artifact_.row_size);
        }
      }
    }
  }

  void Free(uint64_t) override {}
  size_t SlotCapacity(uint64_t handle) const override {
    CopiesOf(handle);
    return artifact_.row_size;
  }

  void ResetStats() override {
    io_backend_->ResetReadStats();
    io_backend_->ResetWriteStats();
    page_reads_.store(0, std::memory_order_relaxed);
    page_writes_.store(0, std::memory_order_relaxed);
    requested_rows_.store(0, std::memory_order_relaxed);
    effective_rows_.store(0, std::memory_order_relaxed);
    bytes_read_.store(0, std::memory_order_relaxed);
    bytes_written_.store(0, std::memory_order_relaxed);
    payload_read_bytes_.store(0, std::memory_order_relaxed);
    payload_written_bytes_.store(0, std::memory_order_relaxed);
  }

  std::string ExtraResultFields() const override {
    const Stats snapshot = stats();
    const double rows_per_page =
        snapshot.page_reads == 0
            ? 0.0
            : static_cast<double>(snapshot.effective_rows) /
                  snapshot.page_reads;
    std::ostringstream out;
    out << " layout_strategy=" << ssd_layout::StrategyName(artifact_.strategy)
        << " layout_logical_rows=" << snapshot.logical_rows
        << " layout_physical_copies=" << snapshot.physical_copies
        << " layout_page_reads=" << snapshot.page_reads
        << " layout_page_writes=" << snapshot.page_writes
        << " layout_requested_rows=" << snapshot.requested_rows
        << " layout_effective_rows=" << snapshot.effective_rows
        << " layout_rows_per_page=" << rows_per_page
        << " layout_bytes_read=" << snapshot.bytes_read
        << " layout_bytes_written=" << snapshot.bytes_written
        << " layout_payload_bytes_read=" << snapshot.payload_read_bytes
        << " layout_payload_bytes_written=" << snapshot.payload_written_bytes;
    return out.str();
  }

private:
  static constexpr size_t kIoWindowPages = 256;

  struct PageLock {
    std::vector<std::shared_mutex*> mutexes;
    bool exclusive                       = false;
    PageLock()                           = default;
    PageLock(const PageLock&)            = delete;
    PageLock& operator=(const PageLock&) = delete;
    PageLock(PageLock&& other) noexcept : exclusive(other.exclusive) {
      mutexes.swap(other.mutexes);
    }
    ~PageLock() {
      for (auto it = mutexes.rbegin(); it != mutexes.rend(); ++it) {
        if (exclusive) {
          (*it)->unlock();
        } else {
          (*it)->unlock_shared();
        }
      }
    }
  };

  static uint64_t RejectAlloc() {
    throw std::invalid_argument(
        "SSD_STATIC_LAYOUT_VALUE_STORE placement is fixed");
  }

  uint64_t HandleForKey(uint64_t key) const {
    if (key > ssd_layout::kMaxKey) {
      throw std::invalid_argument("static SSD layout key is out of range");
    }
    return key + 1;
  }

  uint64_t DecodeKey(uint64_t handle) const {
    if (handle == kValueHandleNone || handle > ssd_layout::kMaxKey + 1) {
      throw std::invalid_argument("static SSD layout handle is invalid");
    }
    return handle - 1;
  }

  const std::vector<ssd_layout::Location>& CopiesOf(uint64_t handle) const {
    const auto found = key_to_row_.find(DecodeKey(handle));
    if (found == key_to_row_.end()) {
      throw std::invalid_argument("static SSD layout key is not mapped");
    }
    return artifact_.copies[found->second];
  }

  PageLock LockPages(std::vector<uint64_t> pages, bool exclusive) {
    std::vector<std::shared_mutex*> mutexes;
    mutexes.reserve(pages.size());
    for (uint64_t page : pages) {
      mutexes.push_back(&page_locks_[page % page_locks_.size()]);
    }
    std::sort(mutexes.begin(), mutexes.end());
    mutexes.erase(std::unique(mutexes.begin(), mutexes.end()), mutexes.end());
    PageLock locked;
    locked.exclusive = exclusive;
    locked.mutexes   = mutexes;
    for (auto* mutex : locked.mutexes) {
      if (exclusive) {
        mutex->lock();
      } else {
        mutex->lock_shared();
      }
    }
    return locked;
  }

  char* ReadRawPage(uint64_t page_id, bool count_read) {
    char* buffer = io_backend_->AllocateBuffer();
    io_backend_->BatchReadPages({{page_id + page_id_offset_, buffer, 1}});
    if (count_read) {
      page_reads_.fetch_add(1, std::memory_order_relaxed);
      bytes_read_.fetch_add(PAGE_SIZE, std::memory_order_relaxed);
    }
    return buffer;
  }

  void ReadPage(const ssd_layout::Location& copy, void* out) {
    char* page = ReadRawPage(copy.page_id, true);
    std::memcpy(out, page + copy.byte_offset, artifact_.row_size);
    io_backend_->FreeBuffer(page);
  }

  struct RowPatch {
    uint64_t page_id;
    uint32_t byte_offset;
    const void* data;
    size_t size;
  };

  struct PageBuffers {
    explicit PageBuffers(IOBackend* backend) : backend(backend) {}
    PageBuffers(const PageBuffers&)            = delete;
    PageBuffers& operator=(const PageBuffers&) = delete;
    ~PageBuffers() {
      for (char* buffer : buffers) {
        backend->FreeBuffer(buffer);
      }
    }
    char* Allocate() {
      char* buffer = backend->AllocateBuffer();
      buffers.push_back(buffer);
      return buffer;
    }
    IOBackend* backend;
    std::vector<char*> buffers;
  };

  static bool PageNeedsRead(
      const std::vector<RowPatch>& patches, size_t begin, size_t end) {
    uint64_t covered = 0;
    uint32_t reach   = 0;
    bool initialized = false;
    for (size_t i = begin; i < end; ++i) {
      const uint32_t lower = patches[i].byte_offset;
      const uint32_t upper = lower + static_cast<uint32_t>(patches[i].size);
      if (!initialized) {
        covered     = upper - lower;
        reach       = upper;
        initialized = true;
      } else if (lower > reach) {
        covered += upper - lower;
        reach = upper;
      } else if (upper > reach) {
        covered += upper - reach;
        reach = upper;
      }
    }
    return covered < PAGE_SIZE;
  }

  void ApplyPatches(std::vector<RowPatch>& patches) {
    if (patches.empty()) {
      return;
    }
    std::stable_sort(patches.begin(),
                     patches.end(),
                     [](const RowPatch& a, const RowPatch& b) {
                       return a.page_id != b.page_id
                                ? a.page_id < b.page_id
                                : a.byte_offset < b.byte_offset;
                     });
    struct PageSpan {
      uint64_t page_id;
      size_t begin;
      size_t end;
    };
    std::vector<PageSpan> spans;
    spans.reserve(patches.size());
    for (size_t i = 0; i < patches.size();) {
      const uint64_t page_id = patches[i].page_id;
      const size_t begin     = i;
      while (i < patches.size() && patches[i].page_id == page_id) {
        ++i;
      }
      spans.push_back({page_id, begin, i});
    }
    // Lock all target page stripes once across the whole patch batch so
    // concurrent writers cannot interleave across windows and leave MaxEmbed
    // replicas diverged on disk. page_locks_ has at most 64 stripes.
    std::vector<uint64_t> all_page_ids;
    all_page_ids.reserve(spans.size());
    for (const auto& span : spans) {
      all_page_ids.push_back(span.page_id);
    }
    auto locked = LockPages(std::move(all_page_ids), true);
    for (size_t begin = 0; begin < spans.size(); begin += kIoWindowPages) {
      const size_t end = std::min(spans.size(), begin + kIoWindowPages);
      PageBuffers buffers(io_backend_.get());
      std::vector<char*> pages;
      pages.reserve(end - begin);
      std::vector<IOBackend::IOEntry> read_entries;
      std::vector<IOBackend::IOEntry> write_entries;
      read_entries.reserve(end - begin);
      write_entries.reserve(end - begin);
      for (size_t i = begin; i < end; ++i) {
        char* page = buffers.Allocate();
        pages.push_back(page);
        const auto& span       = spans[i];
        const uint64_t io_page = span.page_id + page_id_offset_;
        write_entries.push_back({io_page, page, 1});
        if (PageNeedsRead(patches, span.begin, span.end)) {
          read_entries.push_back({io_page, page, 1});
        }
      }
      if (!read_entries.empty()) {
        io_backend_->BatchReadPages(read_entries);
      }
      for (size_t i = begin; i < end; ++i) {
        char* page       = pages[i - begin];
        const auto& span = spans[i];
        for (size_t patch = span.begin; patch < span.end; ++patch) {
          std::memcpy(page + patches[patch].byte_offset,
                      patches[patch].data,
                      patches[patch].size);
          payload_written_bytes_.fetch_add(
              patches[patch].size, std::memory_order_relaxed);
        }
      }
      io_backend_->BatchWritePages(write_entries);
      page_writes_.fetch_add(write_entries.size(), std::memory_order_relaxed);
      bytes_written_.fetch_add(
          write_entries.size() * PAGE_SIZE, std::memory_order_relaxed);
    }
  }

  ssd_layout::Artifact artifact_;
  std::unordered_map<uint64_t, uint32_t> key_to_row_;
  std::unique_ptr<IOBackend> io_backend_;
  uint64_t page_id_offset_ = 0;
  uint64_t copy_count_     = 0;
  std::array<std::shared_mutex, 64> page_locks_;
  std::atomic<uint64_t> page_reads_{0};
  std::atomic<uint64_t> page_writes_{0};
  std::atomic<uint64_t> requested_rows_{0};
  std::atomic<uint64_t> effective_rows_{0};
  std::atomic<uint64_t> bytes_read_{0};
  std::atomic<uint64_t> bytes_written_{0};
  std::atomic<uint64_t> payload_read_bytes_{0};
  std::atomic<uint64_t> payload_written_bytes_{0};
};

FACTORY_REGISTER(ValueStore,
                 SSD_STATIC_LAYOUT_VALUE_STORE,
                 SsdStaticLayoutValueStore,
                 const BaseKVConfig&);
