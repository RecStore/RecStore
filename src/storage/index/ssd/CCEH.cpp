#include "CCEH.h"
#include "../../io_backend/force_link.h"
#include "../utils/hash.h"
#include "../utils/util.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdio.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define f_seed 0xc70697UL
#define s_seed 0xc70697UL
// #define f_seed 0xc70f6907UL
// #define s_seed 0xc70f6907UL

using namespace std;

namespace {

using IOEntry = IOBackend::IOEntry;

// A bounded number of retries is enough for the batched paths: every retry
// means a concurrent split moved a segment between resolution and locking.
// After that we fall back to the single-key path, which already retries.
constexpr int kMaxBatchRetries = 8;

enum class InsertStatus { kUpdated, kInserted, kFull };

// Inserts or updates one key in a segment. The caller must hold the segment
// lock exclusively, so the SENTINEL handshake used by the lock-free CAS path is
// not needed: no reader can observe a partially written pair.
//
// The scan is two-phase: an existing copy of key wins over a free slot even
// when that copy lives later in the f_idx window or in the s_idx window. A
// single-pass scan would claim an earlier INVALID or stale f_idx slot, insert a
// duplicate copy there, hide the old value from BatchPutWithOld (which then
// leaks the old handle) and split the key's state across two slots.
InsertStatus TryInsertIntoSegment(
    Segment* segment, const Key_t& key, Value_t value, Value_t* old_value) {
  auto f_hash  = hash_funcs[0](&key, sizeof(Key_t), f_seed);
  auto f_idx   = (f_hash % Segment::kNumGroups) * kNumPairPerCacheLine;
  auto s_hash  = hash_funcs[2](&key, sizeof(Key_t), s_seed);
  auto s_idx   = (s_hash % Segment::kNumGroups) * kNumPairPerCacheLine;
  auto pattern = f_hash >> (8 * sizeof(f_hash) - segment->local_depth);

  // Phase 1: search both probe windows and record the first eligible slot.
  size_t free_loc         = 0;
  bool has_free           = false;
  const size_t windows[2] = {f_idx, s_idx};
  for (size_t window = 0; window < 2; ++window) {
    for (unsigned i = 0; i < kNumPairPerCacheLine * kNumCacheLine; ++i) {
      auto loc       = (windows[window] + i) % Segment::kNumSlot;
      auto storedKey = segment->bucket[loc].key;
      if (storedKey == key) {
        *old_value                 = segment->bucket[loc].value;
        segment->bucket[loc].value = value;
        mfence();
        return InsertStatus::kUpdated;
      }
      if (has_free || storedKey == SENTINEL)
        continue;
      if ((hash_funcs[0](&storedKey, sizeof(Key_t), f_seed) >>
           (8 * sizeof(f_hash) - segment->local_depth)) != pattern ||
          storedKey == INVALID) {
        free_loc = loc;
        has_free = true;
      }
    }
  }

  // Phase 2: key is absent from both windows, so the recorded slot is unused.
  if (!has_free)
    return InsertStatus::kFull;
  segment->bucket[free_loc].value = value;
  mfence();
  segment->bucket[free_loc].key = key;
  return InsertStatus::kInserted;
}

// Frees an AllocateBuffer() block on scope exit, so early returns and
// exceptions in the persistence and batch paths cannot leak a page buffer.
class ScopedIoBuffer {
public:
  ScopedIoBuffer(IOBackend* io, uint64_t page_count)
      : io_(io), buffer_(io->AllocateBuffer(page_count)) {}
  ~ScopedIoBuffer() { io_->FreeBuffer(buffer_); }
  ScopedIoBuffer(const ScopedIoBuffer&)            = delete;
  ScopedIoBuffer& operator=(const ScopedIoBuffer&) = delete;

  char* get() const { return buffer_; }
  char* page(uint64_t index) const { return buffer_ + index * PAGE_SIZE; }

private:
  IOBackend* io_;
  char* buffer_;
};

// Holds one buffer per page, allocated from the backend and freed on scope
// exit. Used by the helpers that write a set of whole pages in one batch.
class ScopedIoBufferList {
public:
  explicit ScopedIoBufferList(IOBackend* io) : io_(io) {}
  ~ScopedIoBufferList() {
    for (char* buffer : buffers_)
      io_->FreeBuffer(buffer);
  }
  ScopedIoBufferList(const ScopedIoBufferList&)            = delete;
  ScopedIoBufferList& operator=(const ScopedIoBufferList&) = delete;

  char* Add() {
    char* buffer = io_->AllocateBuffer();
    buffers_.push_back(buffer);
    return buffer;
  }

private:
  IOBackend* io_;
  std::vector<char*> buffers_;
};

// Pins a read-only page for the lifetime of a scope and unpins it exactly once,
// so early returns cannot leave the read pin behind.
class ScopedPagePin {
public:
  ScopedPagePin(IOBackend* io, PageID_t page_id)
      : io_(io), page_id_(page_id), page_(io->GetPage(page_id)) {}
  ~ScopedPagePin() { io_->Unpin(page_id_, page_, false); }
  ScopedPagePin(const ScopedPagePin&)            = delete;
  ScopedPagePin& operator=(const ScopedPagePin&) = delete;

  template <typename T>
  T* as() const {
    return static_cast<T*>(page_);
  }

private:
  IOBackend* io_;
  PageID_t page_id_;
  void* page_;
};

// Scans both fixed probe windows of a segment. The scan never stops at INVALID
// because cuckoo displacement and relocation can leave holes inside a window.
bool FindSegmentSlot(Segment* segment, const Key_t& key, size_t* loc) {
  auto f_hash = hash_funcs[0](&key, sizeof(Key_t), f_seed);
  auto f_idx  = (f_hash % Segment::kNumGroups) * kNumPairPerCacheLine;
  for (int i = 0; i < kNumPairPerCacheLine * kNumCacheLine; ++i) {
    const size_t slot = (f_idx + i) % Segment::kNumSlot;
    if (segment->bucket[slot].key == key) {
      *loc = slot;
      return true;
    }
  }
  auto s_hash = hash_funcs[2](&key, sizeof(Key_t), s_seed);
  auto s_idx  = (s_hash % Segment::kNumGroups) * kNumPairPerCacheLine;
  for (int i = 0; i < kNumPairPerCacheLine * kNumCacheLine; ++i) {
    const size_t slot = (s_idx + i) % Segment::kNumSlot;
    if (segment->bucket[slot].key == key) {
      *loc = slot;
      return true;
    }
  }
  return false;
}

bool ProbeSegment(Segment* segment, const Key_t& key, Value_t* value) {
  size_t loc = 0;
  if (!FindSegmentSlot(segment, key, &loc))
    return false;
  *value = segment->bucket[loc].value;
  return true;
}

struct PageKeyGroup {
  PageID_t page_id;
  std::vector<size_t> key_indices;
};

// One pending assignment. out_index is the position in the caller's arrays, so
// BatchPutWithOld can report the exact old value that a sequential Put at that
// position would have returned.
struct PendingPut {
  Key_t key;
  Value_t value;
  size_t out_index;
};

} // namespace

// Recovery is opt-in (DEFAULT OFF). main's open always starts a fresh index,
// and silently reloading an existing file desynchronises KVEngineComposite's
// checkpoint tracker, which starts empty when the engine is constructed.
// RECSTORE_CCEH_RECOVER overrides the JSON switch, using the repo convention
// that any value except "0"/"false"/"off" enables the flag.
bool RecoverIndexRequested(const BaseKVConfig& config) {
  bool enabled  = false;
  const auto& j = config.json_config_;
  if (j.contains("recover_index") && j.at("recover_index").is_boolean())
    enabled = j.at("recover_index").get<bool>();
  else if (j.contains("index") && j.at("index").is_object() &&
           j.at("index").contains("recover") &&
           j.at("index").at("recover").is_boolean())
    enabled = j.at("index").at("recover").get<bool>();

  const char* env = std::getenv("RECSTORE_CCEH_RECOVER");
  if (env != nullptr && env[0] != '\0') {
    const std::string value(env);
    enabled = !(value == "0" || value == "false" || value == "FALSE" ||
                value == "off" || value == "OFF");
  }
  return enabled;
}

class ExponentialBackoff {
public:
  ExponentialBackoff(int initial_us = 10, int max_us = 10000)
      : current_sleep_us(initial_us),
        max_sleep_us(max_us),
        eng(rd()),
        dist(0.5, 1.5) {}

  void wait() {
    std::this_thread::sleep_for(std::chrono::microseconds(
        static_cast<int>(current_sleep_us * dist(eng))));
    current_sleep_us = std::min(current_sleep_us * 2, max_sleep_us);
  }

private:
  int current_sleep_us;
  int max_sleep_us;
  std::random_device rd;
  std::mt19937 eng;
  std::uniform_real_distribution<> dist;
};

void Segment::execute_path(
    vector<pair<size_t, size_t>>& path, Key_t& key, Value_t value) {
  for (int i = path.size() - 1; i > 0; --i)
    bucket[path[i].first] = bucket[path[i - 1].first];
  bucket[path[0].first].value = value;
  mfence();
  bucket[path[0].first].key = key;
}

void Segment::execute_path(vector<pair<size_t, size_t>>& path, Pair _bucket) {
  int i = 0;
  int j = (i + 1) % 2;
  Pair temp[2];
  temp[0] = _bucket;
  for (auto p : path) {
    temp[j]         = bucket[p.first];
    bucket[p.first] = temp[i];
    i               = (i + 1) % 2;
    j               = (i + 1) % 2;
  }
}

vector<pair<size_t, size_t>> Segment::find_path(size_t target, size_t pattern) {
  vector<pair<size_t, size_t>> path;
  path.reserve(kCuckooThreshold);
  path.emplace_back(target, bucket[target].key);
  auto cur = target;
  int i    = 0;
  do {
    Key_t* key = &bucket[cur].key;
    if (*key == INVALID)
      break;
    auto f_hash = hash_funcs[0](key, sizeof(Key_t), f_seed);
    auto s_hash = hash_funcs[2](key, sizeof(Key_t), s_seed);
    if ((f_hash >> (8 * sizeof(f_hash) - local_depth)) != pattern)
      break;
    bool progressed = false;
    for (int j = 0; j < kNumPairPerCacheLine * kNumCacheLine; ++j) {
      auto f_idx =
          ((f_hash % kNumGroups) * kNumPairPerCacheLine + j) % kNumSlot;
      auto s_idx =
          ((s_hash % kNumGroups) * kNumPairPerCacheLine + j) % kNumSlot;
      if (f_idx == cur && s_idx != cur) {
        path.emplace_back(s_idx, bucket[s_idx].key);
        cur        = s_idx;
        progressed = true;
        break;
      } else if (s_idx == cur && f_idx != cur) {
        path.emplace_back(f_idx, bucket[f_idx].key);
        cur        = f_idx;
        progressed = true;
        break;
      }
    }
    if (!progressed) {
      path.resize(0);
      return path;
    }
    ++i;
  } while (i < kCuckooThreshold);

  if (i == kCuckooThreshold)
    path.resize(0);
  return path;
}

bool Segment::Insert4split(Key_t& key, Value_t value, size_t loc) {
  for (int i = 0; i < kNumPairPerCacheLine * kNumCacheLine; ++i) {
    auto slot = (loc + i) % kNumSlot;
    if (bucket[slot].key == INVALID) {
      bucket[slot].key   = key;
      bucket[slot].value = value;
      return true;
    }
  }
  return false;
}

namespace {

bool TryInsertOrCuckooForSplit(Segment* target, Pair& entry) {
  auto f_hash = hash_funcs[0](&entry.key, sizeof(Key_t), f_seed);
  auto f_base = (f_hash % Segment::kNumGroups) * kNumPairPerCacheLine;
  if (target->Insert4split(entry.key, entry.value, f_base))
    return true;
  auto s_hash = hash_funcs[2](&entry.key, sizeof(Key_t), s_seed);
  auto s_base = (s_hash % Segment::kNumGroups) * kNumPairPerCacheLine;
  if (target->Insert4split(entry.key, entry.value, s_base))
    return true;
  const size_t entry_pattern =
      f_hash >> (8 * sizeof(f_hash) - target->local_depth);
  const size_t bases[2] = {f_base, s_base};
  for (size_t base : bases) {
    for (int j = 0; j < kNumPairPerCacheLine * kNumCacheLine; ++j) {
      const size_t start = (base + j) % Segment::kNumSlot;
      auto cuckoo_path   = target->find_path(start, entry_pattern);
      if (!cuckoo_path.empty()) {
        target->execute_path(cuckoo_path, entry);
        return true;
      }
    }
  }
  return false;
}

} // namespace

PageID_t* Segment::Split(
    coroutine<void>::push_type& sink, int index, IOBackend* io_backend) {
  PageID_t* split = new PageID_t[2];
  split[0]        = io_backend->AllocatePage(sink, index);
  split[1]        = io_backend->AllocatePage(sink, index);
  auto new_seg1   = (Segment*)io_backend->GetPage(sink, index, split[0]);
  auto new_seg2   = (Segment*)io_backend->GetPage(sink, index, split[1]);
  new_seg1->initSegment(local_depth + 1);
  new_seg2->initSegment(local_depth + 1);
  auto pattern = ((size_t)1 << (sizeof(Key_t) * 8 - local_depth - 1));
  for (int i = 0; i < kNumSlot; ++i) {
    if (bucket[i].key == INVALID)
      continue;
    auto f_hash     = hash_funcs[0](&bucket[i].key, sizeof(Key_t), f_seed);
    Segment* target = (f_hash & pattern) ? new_seg2 : new_seg1;
    if (!TryInsertOrCuckooForSplit(target, bucket[i])) {
      io_backend->Unpin(sink, index, split[0], new_seg1, false);
      io_backend->Unpin(sink, index, split[1], new_seg2, false);
      delete[] split;
      throw std::runtime_error("CCEH segment split cuckoo failed");
    }
  }
  io_backend->Unpin(sink, index, split[0], new_seg1, true);
  io_backend->Unpin(sink, index, split[1], new_seg2, true);
  return split;
}

PageID_t* Segment::Split(IOBackend* io_backend) {
  PageID_t* split = new PageID_t[2];
  split[0]        = io_backend->AllocatePage();
  split[1]        = io_backend->AllocatePage();
  auto new_seg1   = (Segment*)io_backend->GetPage(split[0]);
  auto new_seg2   = (Segment*)io_backend->GetPage(split[1]);
  new_seg1->initSegment(local_depth + 1);
  new_seg2->initSegment(local_depth + 1);
  auto pattern = ((size_t)1 << (sizeof(Key_t) * 8 - local_depth - 1));
  for (int i = 0; i < kNumSlot; ++i) {
    if (bucket[i].key == INVALID)
      continue;
    auto f_hash     = hash_funcs[0](&bucket[i].key, sizeof(Key_t), f_seed);
    Segment* target = (f_hash & pattern) ? new_seg2 : new_seg1;
    if (!TryInsertOrCuckooForSplit(target, bucket[i])) {
      io_backend->Unpin(split[0], new_seg1, false);
      io_backend->Unpin(split[1], new_seg2, false);
      delete[] split;
      throw std::runtime_error("CCEH segment split cuckoo failed");
    }
  }
  io_backend->Unpin(split[0], new_seg1, true);
  io_backend->Unpin(split[1], new_seg2, true);
  return split;
}

CCEH::CCEH(const BaseKVConfig& config)
    : Index(config),
      segment_locks_(
          std::make_unique<SegmentLockStripe[]>(kSegmentLockStripes)) {
  static std::once_flag force_link_once;
  std::call_once(force_link_once, []() { ForceLinkIOBackends(); });

  using IOF = base::Factory<IOBackend, const BaseKVConfig&>;
  if (!config.json_config_.contains("io_backend_type"))
    LOG(FATAL) << "CCEH config missing 'io_backend_type'";
  std::string io_backend_type =
      config.json_config_.at("io_backend_type").get<std::string>();
  io_backend.reset(IOF::NewInstance(io_backend_type, config));
  io_backend->init();
  if (const char* raw = std::getenv("RECSTORE_CCEH_MAX_DEPTH")) {
    char* end         = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end != raw && parsed > 0) {
      max_depth_ = std::min<size_t>(
          static_cast<size_t>(parsed), DirectoryHeader::kMaxDepth);
    }
  }

  // IOURING always starts a new file at page 1 and derives the next free page
  // from the file size on reopen. Backends that honour page_id_offset start
  // their index region there.
  const bool iouring = io_backend_type == "IOURING";
  root_page_id       = iouring ? kRootPageId : io_backend->GetNextPageID();

  const size_t queue_depth = config.json_config_.value("queue_cnt", 512);
  batch_window_ = std::max<size_t>(1, std::min<size_t>(queue_depth / 2, 256));

  // Reopening an index file written by this version reloads the directory into
  // DRAM only when explicitly requested. By default the open creates a fresh
  // empty index, matching main. Recovery is driven by the fixed root page and
  // only applies to IOURING; files without a valid root page fall back to a
  // fresh directory instead of trusting a stale header.
  const bool recover = iouring && RecoverIndexRequested(config);
  // A non-recovery open never reads the old index, so drop its pages before
  // building the new directory instead of appending after the old file size.
  // index.path must be dedicated to this CCEH instance for that to be safe.
  if (!recover)
    io_backend->ResetStorage();
  if (!recover || !loadDirectoryCache())
    initCCEH(2);
  crashed = false;
}

PageID_t CCEH::allocatePageLocked() {
  PageID_t page_id = io_backend->GetNextPageID();
  io_backend->SetNextPageID(page_id + 1);
  return page_id;
}

PageID_t
CCEH::lookupSegmentLocked(const Key_t& key, size_t& x, size_t& depth) const {
  auto f_hash = hash_funcs[0](&key, sizeof(Key_t), f_seed);
  depth       = dir_cache_.depth;
  x           = f_hash >> (8 * sizeof(f_hash) - depth);
  if (x >= dir_cache_.capacity)
    return INVALID_PAGE;
  return dir_cache_.segments[x];
}

void CCEH::writeDirectoryHeaderAtLocked(
    PageID_t header_page_id,
    size_t depth,
    size_t capacity,
    const std::vector<PageID_t>& dir_page_ids) {
  CHECK_LE(dir_page_ids.size(), DirectoryHeader::kMaxDirectoryPages);
  CHECK_LE(depth, DirectoryHeader::kMaxDepth);
  ScopedIoBuffer buffer(io_backend.get(), 1);
  std::memset(buffer.get(), 0, PAGE_SIZE);
  auto* header     = reinterpret_cast<DirectoryHeader*>(buffer.get());
  header->depth    = depth;
  header->capacity = capacity;
  for (size_t i = 0; i < dir_page_ids.size(); ++i)
    header->dir_pages[i] = dir_page_ids[i];
  io_backend->WritePage(header_page_id, buffer.get());
}

void CCEH::persistDirectoryHeaderLocked() {
  writeDirectoryHeaderAtLocked(
      dir_header_page_id,
      dir_cache_.depth,
      dir_cache_.capacity,
      dir_cache_.dir_page_ids);
}

void CCEH::persistRootPageLocked(PageID_t header_page_id) {
  ScopedIoBuffer buffer(io_backend.get(), 1);
  std::memset(buffer.get(), 0, PAGE_SIZE);
  auto* root                = reinterpret_cast<RootPage*>(buffer.get());
  root->magic               = RootPage::kMagic;
  root->format_version      = RootPage::kFormatVersion;
  root->root_header_page_id = header_page_id;
  io_backend->WritePage(root_page_id, buffer.get());
}

void CCEH::writeDirectoryPageRangeLocked(size_t begin, size_t end) {
  if (begin >= end)
    return;
  const size_t first_page = begin / DirectoryPage::kNumPointers;
  const size_t last_page  = (end - 1) / DirectoryPage::kNumPointers;
  ScopedIoBufferList buffers(io_backend.get());
  std::vector<IOEntry> entries;
  entries.reserve(last_page - first_page + 1);
  for (size_t page = first_page; page <= last_page; ++page) {
    char* buffer = buffers.Add();
    std::memcpy(buffer,
                dir_cache_.segments.data() + page * DirectoryPage::kNumPointers,
                PAGE_SIZE);
    entries.push_back({dir_cache_.dir_page_ids[page], buffer, 1});
  }
  io_backend->BatchWritePages(entries);
}

void CCEH::writeDirectoryPagesLocked() {
  writeDirectoryPageRangeLocked(
      0, dir_cache_.page_count * DirectoryPage::kNumPointers);
}

void CCEH::normalSplitLocked(
    size_t x, size_t local_depth, PageID_t first, PageID_t second) {
  const size_t stride = size_t(1) << (dir_cache_.depth - local_depth);
  const size_t loc    = x - (x % stride);
  const size_t half   = stride / 2;

  auto write_range_from_snapshot =
      [&](size_t range_begin, size_t range_end, PageID_t value) {
        const size_t first_page = range_begin / DirectoryPage::kNumPointers;
        const size_t last_page  = (range_end - 1) / DirectoryPage::kNumPointers;
        ScopedIoBufferList buffers(io_backend.get());
        std::vector<IOEntry> entries;
        entries.reserve(last_page - first_page + 1);
        for (size_t page = first_page; page <= last_page; ++page) {
          char* buffer           = buffers.Add();
          const size_t page_base = page * DirectoryPage::kNumPointers;
          std::memcpy(
              buffer, dir_cache_.segments.data() + page_base, PAGE_SIZE);
          auto* seg_ptrs     = reinterpret_cast<PageID_t*>(buffer);
          const size_t start = std::max(range_begin, page_base) - page_base;
          const size_t stop =
              std::min(range_end, page_base + DirectoryPage::kNumPointers) -
              page_base;
          for (size_t i = start; i < stop; ++i)
            seg_ptrs[i] = value;
          entries.push_back({dir_cache_.dir_page_ids[page], buffer, 1});
        }
        io_backend->BatchWritePages(entries);
        for (size_t i = range_begin; i < range_end; ++i)
          dir_cache_.segments[i] = value;
      };

  if (loc / DirectoryPage::kNumPointers ==
      (loc + stride - 1) / DirectoryPage::kNumPointers) {
    // The whole split range lives in one directory page: write a snapshot
    // first so dir_cache_ never runs ahead of disk on I/O failure.
    const size_t page      = loc / DirectoryPage::kNumPointers;
    const size_t page_base = page * DirectoryPage::kNumPointers;
    ScopedIoBuffer buffer(io_backend.get(), 1);
    std::memcpy(
        buffer.get(), dir_cache_.segments.data() + page_base, PAGE_SIZE);
    auto* seg_ptrs = reinterpret_cast<PageID_t*>(buffer.get());
    for (size_t i = 0; i < half; ++i)
      seg_ptrs[loc + half + i - page_base] = second;
    for (size_t i = 0; i < half; ++i)
      seg_ptrs[loc + i - page_base] = first;
    std::vector<IOEntry> entries = {
        {dir_cache_.dir_page_ids[page], buffer.get(), 1}};
    io_backend->BatchWritePages(entries);
    for (size_t i = 0; i < half; ++i)
      dir_cache_.segments[loc + half + i] = second;
    for (size_t i = 0; i < half; ++i)
      dir_cache_.segments[loc + i] = first;
    return;
  }

  // Publish the second half first, then the first half, matching the order the
  // single-slot path used. Each affected directory page is written from a
  // snapshot before committing the DRAM mirror.
  write_range_from_snapshot(loc + half, loc + stride, second);
  mfence(); // ensure the second-half writes are visible before the first half
  write_range_from_snapshot(loc, loc + half, first);
}

void CCEH::expandDirectoryLocked(size_t x, PageID_t first, PageID_t second) {
  const size_t new_depth    = dir_cache_.depth + 1;
  const size_t new_capacity = size_t(1) << new_depth;
  CHECK_LE(new_depth, DirectoryHeader::kMaxDepth);

  // The header moves to a freshly allocated page, like main/#433. The root
  // pointer page is rewritten last, so it is the only page that switches the
  // visible directory.
  const PageID_t new_header_page_id = allocatePageLocked();
  const size_t new_page_count =
      (new_capacity + DirectoryPage::kNumPointers - 1) /
      DirectoryPage::kNumPointers;
  CHECK_LE(new_page_count, DirectoryHeader::kMaxDirectoryPages);

  std::vector<PageID_t> new_dir_page_ids(new_page_count);
  for (size_t i = 0; i < new_page_count; ++i)
    new_dir_page_ids[i] = allocatePageLocked();

  std::vector<PageID_t> new_segments(
      new_page_count * DirectoryPage::kNumPointers, 0);
  for (size_t i = 0; i < new_capacity; ++i) {
    const size_t old_i = i / 2;
    if (old_i == x)
      new_segments[i] = (i % 2 == 0) ? first : second;
    else
      new_segments[i] = dir_cache_.segments[old_i];
  }

  // New pages are written before the root switches to them, so a crash before
  // the root write leaves the old directory fully intact. The DRAM mirror is
  // committed only after every new page, the new header and the root pointer
  // are on disk, so an I/O failure here cannot leave dir_cache_ ahead of it.
  {
    const size_t window = std::max<size_t>(1, batch_window_);
    for (size_t begin = 0; begin < new_page_count; begin += window) {
      const size_t end = std::min(begin + window, new_page_count);
      ScopedIoBufferList buffers(io_backend.get());
      std::vector<IOEntry> entries;
      entries.reserve(end - begin);
      for (size_t page = begin; page < end; ++page) {
        char* buffer = buffers.Add();
        std::memcpy(buffer,
                    new_segments.data() + page * DirectoryPage::kNumPointers,
                    PAGE_SIZE);
        entries.push_back({new_dir_page_ids[page], buffer, 1});
      }
      io_backend->BatchWritePages(entries);
    }
  }

  writeDirectoryHeaderAtLocked(
      new_header_page_id, new_depth, new_capacity, new_dir_page_ids);
  persistRootPageLocked(new_header_page_id);

  dir_cache_.depth      = new_depth;
  dir_cache_.capacity   = new_capacity;
  dir_cache_.page_count = new_page_count;
  dir_cache_.dir_page_ids.swap(new_dir_page_ids);
  dir_cache_.segments.swap(new_segments);
  dir_header_page_id = new_header_page_id;
}

void CCEH::writeDirectoryHeaderAtAsyncLocked(
    coroutine<void>::push_type& sink,
    int index,
    PageID_t header_page_id,
    size_t depth,
    size_t capacity,
    const std::vector<PageID_t>& dir_page_ids) {
  CHECK_LE(dir_page_ids.size(), DirectoryHeader::kMaxDirectoryPages);
  CHECK_LE(depth, DirectoryHeader::kMaxDepth);
  ScopedIoBuffer buffer(io_backend.get(), 1);
  std::memset(buffer.get(), 0, PAGE_SIZE);
  auto* header     = reinterpret_cast<DirectoryHeader*>(buffer.get());
  header->depth    = depth;
  header->capacity = capacity;
  for (size_t i = 0; i < dir_page_ids.size(); ++i)
    header->dir_pages[i] = dir_page_ids[i];
  io_backend->WritePage(sink, index, header_page_id, buffer.get());
}

void CCEH::persistDirectoryHeaderAsyncLocked(coroutine<void>::push_type& sink,
                                             int index) {
  writeDirectoryHeaderAtAsyncLocked(
      sink,
      index,
      dir_header_page_id,
      dir_cache_.depth,
      dir_cache_.capacity,
      dir_cache_.dir_page_ids);
}

void CCEH::persistRootPageAsyncLocked(
    coroutine<void>::push_type& sink, int index, PageID_t header_page_id) {
  ScopedIoBuffer buffer(io_backend.get(), 1);
  std::memset(buffer.get(), 0, PAGE_SIZE);
  auto* root                = reinterpret_cast<RootPage*>(buffer.get());
  root->magic               = RootPage::kMagic;
  root->format_version      = RootPage::kFormatVersion;
  root->root_header_page_id = header_page_id;
  io_backend->WritePage(sink, index, root_page_id, buffer.get());
}

void CCEH::writeDirectoryPageRangeAsyncLocked(
    coroutine<void>::push_type& sink, int index, size_t begin, size_t end) {
  if (begin >= end)
    return;
  const size_t first_page = begin / DirectoryPage::kNumPointers;
  const size_t last_page  = (end - 1) / DirectoryPage::kNumPointers;
  ScopedIoBufferList buffers(io_backend.get());
  for (size_t page = first_page; page <= last_page; ++page) {
    char* buffer = buffers.Add();
    std::memcpy(buffer,
                dir_cache_.segments.data() + page * DirectoryPage::kNumPointers,
                PAGE_SIZE);
    io_backend->WritePage(sink, index, dir_cache_.dir_page_ids[page], buffer);
  }
}

void CCEH::normalSplitAsyncLocked(
    coroutine<void>::push_type& sink,
    int index,
    size_t x,
    size_t local_depth,
    PageID_t first,
    PageID_t second) {
  const size_t stride = size_t(1) << (dir_cache_.depth - local_depth);
  const size_t loc    = x - (x % stride);
  const size_t half   = stride / 2;

  auto write_range_from_snapshot = [&](size_t range_begin,
                                       size_t range_end,
                                       PageID_t value) {
    const size_t first_page = range_begin / DirectoryPage::kNumPointers;
    const size_t last_page  = (range_end - 1) / DirectoryPage::kNumPointers;
    ScopedIoBufferList buffers(io_backend.get());
    for (size_t page = first_page; page <= last_page; ++page) {
      char* buffer           = buffers.Add();
      const size_t page_base = page * DirectoryPage::kNumPointers;
      std::memcpy(buffer, dir_cache_.segments.data() + page_base, PAGE_SIZE);
      auto* seg_ptrs     = reinterpret_cast<PageID_t*>(buffer);
      const size_t start = std::max(range_begin, page_base) - page_base;
      const size_t stop =
          std::min(range_end, page_base + DirectoryPage::kNumPointers) -
          page_base;
      for (size_t i = start; i < stop; ++i)
        seg_ptrs[i] = value;
      io_backend->WritePage(sink, index, dir_cache_.dir_page_ids[page], buffer);
    }
    for (size_t i = range_begin; i < range_end; ++i)
      dir_cache_.segments[i] = value;
  };

  if (loc / DirectoryPage::kNumPointers ==
      (loc + stride - 1) / DirectoryPage::kNumPointers) {
    const size_t page      = loc / DirectoryPage::kNumPointers;
    const size_t page_base = page * DirectoryPage::kNumPointers;
    ScopedIoBuffer buffer(io_backend.get(), 1);
    std::memcpy(
        buffer.get(), dir_cache_.segments.data() + page_base, PAGE_SIZE);
    auto* seg_ptrs = reinterpret_cast<PageID_t*>(buffer.get());
    for (size_t i = 0; i < half; ++i)
      seg_ptrs[loc + half + i - page_base] = second;
    for (size_t i = 0; i < half; ++i)
      seg_ptrs[loc + i - page_base] = first;
    io_backend->WritePage(
        sink, index, dir_cache_.dir_page_ids[page], buffer.get());
    for (size_t i = 0; i < half; ++i)
      dir_cache_.segments[loc + half + i] = second;
    for (size_t i = 0; i < half; ++i)
      dir_cache_.segments[loc + i] = first;
    return;
  }

  write_range_from_snapshot(loc + half, loc + stride, second);
  mfence();
  write_range_from_snapshot(loc, loc + half, first);
}

void CCEH::expandDirectoryAsyncLocked(
    coroutine<void>::push_type& sink,
    int index,
    size_t x,
    PageID_t first,
    PageID_t second) {
  const size_t new_depth    = dir_cache_.depth + 1;
  const size_t new_capacity = size_t(1) << new_depth;
  CHECK_LE(new_depth, DirectoryHeader::kMaxDepth);

  const PageID_t new_header_page_id = io_backend->AllocatePage(sink, index);
  const size_t new_page_count =
      (new_capacity + DirectoryPage::kNumPointers - 1) /
      DirectoryPage::kNumPointers;
  CHECK_LE(new_page_count, DirectoryHeader::kMaxDirectoryPages);

  std::vector<PageID_t> new_dir_page_ids(new_page_count);
  for (size_t i = 0; i < new_page_count; ++i)
    new_dir_page_ids[i] = io_backend->AllocatePage(sink, index);

  std::vector<PageID_t> new_segments(
      new_page_count * DirectoryPage::kNumPointers, 0);
  for (size_t i = 0; i < new_capacity; ++i) {
    const size_t old_i = i / 2;
    if (old_i == x)
      new_segments[i] = (i % 2 == 0) ? first : second;
    else
      new_segments[i] = dir_cache_.segments[old_i];
  }

  for (size_t page = 0; page < new_page_count; ++page) {
    ScopedIoBuffer buffer(io_backend.get(), 1);
    std::memcpy(buffer.get(),
                new_segments.data() + page * DirectoryPage::kNumPointers,
                PAGE_SIZE);
    io_backend->WritePage(sink, index, new_dir_page_ids[page], buffer.get());
  }

  writeDirectoryHeaderAtAsyncLocked(
      sink,
      index,
      new_header_page_id,
      new_depth,
      new_capacity,
      new_dir_page_ids);
  persistRootPageAsyncLocked(sink, index, new_header_page_id);

  dir_cache_.depth      = new_depth;
  dir_cache_.capacity   = new_capacity;
  dir_cache_.page_count = new_page_count;
  dir_cache_.dir_page_ids.swap(new_dir_page_ids);
  dir_cache_.segments.swap(new_segments);
  dir_header_page_id = new_header_page_id;
}

bool CCEH::loadDirectoryCache() {
  const PageID_t next_page_id = io_backend->GetNextPageID();
  // At least the root page and one header page must already exist.
  if (next_page_id <= root_page_id + 1)
    return false;

  PageID_t header_page_id = INVALID_PAGE;
  bool root_valid         = false;
  {
    ScopedPagePin root_pin(io_backend.get(), root_page_id);
    auto* root     = root_pin.as<RootPage>();
    header_page_id = root->root_header_page_id;
    root_valid =
        root->magic == RootPage::kMagic &&
        root->format_version == RootPage::kFormatVersion &&
        header_page_id != 0 && header_page_id != INVALID_PAGE &&
        header_page_id != root_page_id && header_page_id < next_page_id;
  }
  if (!root_valid)
    return false;

  DirectoryCache loaded;
  size_t capacity   = 0;
  size_t page_count = 0;
  {
    ScopedPagePin header_pin(io_backend.get(), header_page_id);
    auto* header = header_pin.as<DirectoryHeader>();
    bool valid =
        header->depth >= 1 && header->depth <= DirectoryHeader::kMaxDepth;
    capacity   = valid ? (size_t(1) << header->depth) : 0;
    page_count = valid ? (capacity + DirectoryPage::kNumPointers - 1) /
                             DirectoryPage::kNumPointers
                       : 0;
    valid      = valid && header->capacity == capacity && page_count > 0 &&
            page_count <= DirectoryHeader::kMaxDirectoryPages;

    loaded.depth      = header->depth;
    loaded.capacity   = header->capacity;
    loaded.page_count = page_count;
    loaded.dir_page_ids.resize(page_count);
    for (size_t page = 0; valid && page < page_count; ++page) {
      const PageID_t id = header->dir_pages[page];
      valid             = id != 0 && id != INVALID_PAGE && id < next_page_id;
      loaded.dir_page_ids[page] = id;
    }
    if (!valid)
      return false;
  }

  loaded.segments.assign(page_count * DirectoryPage::kNumPointers, 0);
  std::vector<IOEntry> entries;
  entries.reserve(page_count);
  ScopedIoBuffer buffer(io_backend.get(), page_count);
  for (size_t page = 0; page < page_count; ++page)
    entries.push_back({loaded.dir_page_ids[page], buffer.page(page), 1});
  io_backend->BatchReadPages(entries);
  for (size_t page = 0; page < page_count; ++page)
    std::memcpy(loaded.segments.data() + page * DirectoryPage::kNumPointers,
                buffer.page(page),
                PAGE_SIZE);

  for (size_t i = 0; i < capacity; ++i) {
    const PageID_t id = loaded.segments[i];
    if (id == 0 || id == INVALID_PAGE || id >= next_page_id)
      return false;
  }

  dir_header_page_id = header_page_id;
  dir_cache_         = std::move(loaded);
  return true;
}

void CCEH::initCCEH(size_t initCap) {
  crashed = true;
  std::unique_lock<std::shared_mutex> dir_wr_lock(dir_mutex);
  // Reserve the fixed root page even for a brand new file, whose backend
  // starts its allocator at that page.
  if (io_backend->GetNextPageID() <= root_page_id)
    io_backend->SetNextPageID(root_page_id + 1);
  dir_header_page_id = allocatePageLocked();

  dir_cache_.clear();
  dir_cache_.depth    = static_cast<size_t>(log2(initCap));
  dir_cache_.capacity = size_t(1) << dir_cache_.depth;
  dir_cache_.page_count =
      (dir_cache_.capacity + DirectoryPage::kNumPointers - 1) /
      DirectoryPage::kNumPointers;
  dir_cache_.dir_page_ids.resize(dir_cache_.page_count);
  for (size_t page = 0; page < dir_cache_.page_count; ++page)
    dir_cache_.dir_page_ids[page] = allocatePageLocked();

  dir_cache_.segments.assign(
      dir_cache_.page_count * DirectoryPage::kNumPointers, 0);

  std::vector<IOEntry> entries;
  ScopedIoBufferList buffers(io_backend.get());
  for (size_t i = 0; i < dir_cache_.capacity; ++i) {
    const PageID_t segment_page_id = allocatePageLocked();
    dir_cache_.segments[i]         = segment_page_id;
    char* buffer                   = buffers.Add();
    std::memset(buffer, 0, PAGE_SIZE);
    reinterpret_cast<Segment*>(buffer)->initSegment(dir_cache_.depth);
    entries.push_back({segment_page_id, buffer, 1});
  }
  for (size_t page = 0; page < dir_cache_.page_count; ++page) {
    char* buffer = buffers.Add();
    std::memset(buffer, 0, PAGE_SIZE);
    std::memcpy(buffer,
                dir_cache_.segments.data() + page * DirectoryPage::kNumPointers,
                PAGE_SIZE);
    entries.push_back({dir_cache_.dir_page_ids[page], buffer, 1});
  }
  io_backend->BatchWritePages(entries);
  persistDirectoryHeaderLocked();
  persistRootPageLocked(dir_header_page_id);
  crashed = false;
}

size_t CCEH::segment_lock_stripe(PageID_t page_id) const {
  return static_cast<size_t>(page_id) & (kSegmentLockStripes - 1);
}

std::shared_mutex& CCEH::get_segment_lock(PageID_t page_id) const {
  return segment_locks_[segment_lock_stripe(page_id)].mutex;
}

Value_t CCEH::Put(coroutine<void>::push_type& sink,
                  int index,
                  Key_t key,
                  Value_t value,
                  unsigned tid) {
  ExponentialBackoff backoff;
  while (true) {
    PageID_t target_page_id;
    size_t x     = 0;
    size_t depth = 0;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      target_page_id = lookupSegmentLocked(key, x, depth);
    }
    if (target_page_id == INVALID_PAGE || target_page_id == 0) {
      backoff.wait();
      continue;
    }

    std::unique_lock<std::shared_mutex> seg_lock(
        get_segment_lock(target_page_id));
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      size_t check_x     = 0;
      size_t check_depth = 0;
      if (lookupSegmentLocked(key, check_x, check_depth) != target_page_id ||
          check_x != x) {
        backoff.wait();
        continue;
      }
      x     = check_x;
      depth = check_depth;
    }

    auto target_ptr =
        (Segment*)io_backend->GetPage(sink, index, target_page_id);
    Value_t old_value = kValueHandleNone;
    auto status = TryInsertIntoSegment(target_ptr, key, value, &old_value);
    if (status != InsertStatus::kFull) {
      io_backend->Unpin(sink, index, target_page_id, target_ptr, true);
      return status == InsertStatus::kUpdated ? old_value : kValueHandleNone;
    }

    const size_t target_local_depth = target_ptr->local_depth;
    std::unique_lock<std::shared_mutex> dir_wr_lock(
        dir_mutex, std::try_to_lock);
    if (!dir_wr_lock.owns_lock()) {
      io_backend->Unpin(sink, index, target_page_id, target_ptr, false);
      backoff.wait();
      continue;
    }
    size_t current_x     = 0;
    size_t current_depth = 0;
    if (lookupSegmentLocked(key, current_x, current_depth) != target_page_id ||
        target_ptr->local_depth != target_local_depth) {
      io_backend->Unpin(sink, index, target_page_id, target_ptr, false);
      backoff.wait();
      continue;
    }
    try {
      if (target_local_depth == dir_cache_.depth) {
        // Refuse an over-cap insert before Split(): the split allocates a
        // segment page the SSD backend cannot free, and returning
        // kValueHandleNone would look like a fresh insert to the caller and
        // quietly drop the row.
        if (!DirectoryHeader::CanExpand(dir_cache_.depth, max_depth_)) {
          const size_t dir_depth    = dir_cache_.depth;
          const size_t dir_capacity = dir_cache_.capacity;
          expansion_limit_hits_.fetch_add(1, std::memory_order_relaxed);
          RECSTORE_LOG_EVERY_MS(ERROR, 60000)
              << "CCEH directory expansion limit reached: depth=" << dir_depth
              << " capacity=" << dir_capacity << " key=" << key
              << "; refusing the write instead of dropping it";
          throw std::runtime_error("CCEH directory expansion limit reached");
        }
        std::unique_ptr<PageID_t[]> split(
            target_ptr->Split(sink, index, io_backend.get()));
        expandDirectoryAsyncLocked(sink, index, current_x, split[0], split[1]);
      } else {
        std::unique_ptr<PageID_t[]> split(
            target_ptr->Split(sink, index, io_backend.get()));
        normalSplitAsyncLocked(
            sink, index, current_x, target_local_depth, split[0], split[1]);
      }
    } catch (...) {
      io_backend->Unpin(sink, index, target_page_id, target_ptr, false);
      throw;
    }
    io_backend->Unpin(sink, index, target_page_id, target_ptr, false);
  }
}

Value_t CCEH::Put(Key_t key, Value_t value, unsigned tid) {
  ExponentialBackoff backoff;
  while (true) {
    PageID_t target_page_id;
    size_t x     = 0;
    size_t depth = 0;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      target_page_id = lookupSegmentLocked(key, x, depth);
    }
    if (target_page_id == INVALID_PAGE || target_page_id == 0) {
      backoff.wait();
      continue;
    }

    std::unique_lock<std::shared_mutex> seg_lock(
        get_segment_lock(target_page_id));
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      size_t check_x     = 0;
      size_t check_depth = 0;
      if (lookupSegmentLocked(key, check_x, check_depth) != target_page_id ||
          check_x != x) {
        backoff.wait();
        continue;
      }
      x     = check_x;
      depth = check_depth;
    }

    auto target_ptr   = (Segment*)io_backend->GetPage(target_page_id);
    Value_t old_value = kValueHandleNone;
    auto status = TryInsertIntoSegment(target_ptr, key, value, &old_value);
    if (status != InsertStatus::kFull) {
      io_backend->Unpin(target_page_id, target_ptr, true);
      return status == InsertStatus::kUpdated ? old_value : kValueHandleNone;
    }

    const size_t target_local_depth = target_ptr->local_depth;
    std::unique_lock<std::shared_mutex> dir_wr_lock(
        dir_mutex, std::try_to_lock);
    if (!dir_wr_lock.owns_lock()) {
      io_backend->Unpin(target_page_id, target_ptr, false);
      backoff.wait();
      continue;
    }
    size_t current_x     = 0;
    size_t current_depth = 0;
    if (lookupSegmentLocked(key, current_x, current_depth) != target_page_id ||
        target_ptr->local_depth != target_local_depth) {
      io_backend->Unpin(target_page_id, target_ptr, false);
      backoff.wait();
      continue;
    }
    try {
      if (target_local_depth == dir_cache_.depth) {
        // Same refusal as the coroutine path: the split allocates a segment
        // page the SSD backend cannot free, so a refused write must not leave
        // one behind or report success.
        if (!DirectoryHeader::CanExpand(dir_cache_.depth, max_depth_)) {
          const size_t dir_depth    = dir_cache_.depth;
          const size_t dir_capacity = dir_cache_.capacity;
          expansion_limit_hits_.fetch_add(1, std::memory_order_relaxed);
          RECSTORE_LOG_EVERY_MS(ERROR, 60000)
              << "CCEH directory expansion limit reached: depth=" << dir_depth
              << " capacity=" << dir_capacity << " key=" << key
              << "; refusing the write instead of dropping it";
          throw std::runtime_error("CCEH directory expansion limit reached");
        }
        std::unique_ptr<PageID_t[]> split(target_ptr->Split(io_backend.get()));
        expandDirectoryLocked(current_x, split[0], split[1]);
      } else {
        std::unique_ptr<PageID_t[]> split(target_ptr->Split(io_backend.get()));
        normalSplitLocked(current_x, target_local_depth, split[0], split[1]);
      }
    } catch (...) {
      io_backend->Unpin(target_page_id, target_ptr, false);
      throw;
    }
    io_backend->Unpin(target_page_id, target_ptr, false);
  }
}

DeleteStatus CCEH::Delete(Key_t& key, Value_t* old_value) {
  // Tombstone delete: clear the matching slot so later Gets miss it and Puts
  // can reuse it. Segment and directory pages are not reclaimed; the SSD
  // backend has no free-page path yet and one segment may be aliased by
  // several directory entries after a split. The caller still retires the
  // value slot once kDeleted is reported.
  ExponentialBackoff backoff;
  while (true) {
    PageID_t target_page_id;
    size_t x     = 0;
    size_t depth = 0;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      target_page_id = lookupSegmentLocked(key, x, depth);
    }
    if (target_page_id == INVALID_PAGE || target_page_id == 0) {
      backoff.wait();
      continue;
    }

    std::unique_lock<std::shared_mutex> seg_lock(
        get_segment_lock(target_page_id));
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      size_t check_x     = 0;
      size_t check_depth = 0;
      if (lookupSegmentLocked(key, check_x, check_depth) != target_page_id ||
          check_x != x) {
        backoff.wait();
        continue;
      }
    }

    auto target_ptr = (Segment*)io_backend->GetPage(target_page_id);
    size_t loc      = 0;
    if (!FindSegmentSlot(target_ptr, key, &loc)) {
      io_backend->Unpin(target_page_id, target_ptr, false);
      return DeleteStatus::kNotFound;
    }
    if (old_value != nullptr)
      *old_value = target_ptr->bucket[loc].value;
    target_ptr->bucket[loc].value = NONE;
    std::atomic_thread_fence(std::memory_order_release);
    target_ptr->bucket[loc].key = INVALID;
    io_backend->Unpin(target_page_id, target_ptr, true);
    return DeleteStatus::kDeleted;
  }
}

void CCEH::Get(coroutine<void>::push_type& sink,
               int index,
               Key_t key,
               Value_t& value,
               unsigned tid) {
  ExponentialBackoff backoff;
  while (true) {
    PageID_t target_page_id;
    size_t x     = 0;
    size_t depth = 0;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      target_page_id = lookupSegmentLocked(key, x, depth);
    }
    if (target_page_id == INVALID_PAGE || target_page_id == 0) {
      backoff.wait();
      continue;
    }

    std::shared_lock<std::shared_mutex> seg_lock(
        get_segment_lock(target_page_id));
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      size_t check_x     = 0;
      size_t check_depth = 0;
      if (lookupSegmentLocked(key, check_x, check_depth) != target_page_id ||
          check_x != x) {
        backoff.wait();
        continue;
      }
    }

    auto target_ptr =
        (Segment*)io_backend->GetPage(sink, index, target_page_id);
    const bool found = ProbeSegment(target_ptr, key, &value);
    io_backend->Unpin(sink, index, target_page_id, target_ptr, false);
    if (!found)
      value = NONE;
    return;
  }
}

void CCEH::Get(Key_t key, Value_t& value, unsigned tid) {
  ExponentialBackoff backoff;
  while (true) {
    PageID_t target_page_id;
    size_t x     = 0;
    size_t depth = 0;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      target_page_id = lookupSegmentLocked(key, x, depth);
    }
    if (target_page_id == INVALID_PAGE || target_page_id == 0) {
      backoff.wait();
      continue;
    }

    std::shared_lock<std::shared_mutex> seg_lock(
        get_segment_lock(target_page_id));
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      size_t check_x     = 0;
      size_t check_depth = 0;
      if (lookupSegmentLocked(key, check_x, check_depth) != target_page_id ||
          check_x != x) {
        backoff.wait();
        continue;
      }
    }

    auto target_ptr  = (Segment*)io_backend->GetPage(target_page_id);
    const bool found = ProbeSegment(target_ptr, key, &value);
    io_backend->Unpin(target_page_id, target_ptr, false);
    if (!found)
      value = NONE;
    return;
  }
}

void CCEH::BatchPut(
    base::ConstArray<Key_t> keys, Value_t* pointers, unsigned tid) {
  BatchPutImpl(keys, pointers, nullptr, tid);
}

void CCEH::BatchPutWithOld(base::ConstArray<Key_t> keys,
                           Value_t* pointers,
                           Value_t* old_pointers,
                           unsigned tid) {
  if (old_pointers == nullptr) {
    BatchPut(keys, pointers, tid);
    return;
  }
  BatchPutImpl(keys, pointers, old_pointers, tid);
}

void CCEH::BatchPutImpl(base::ConstArray<Key_t> keys,
                        Value_t* pointers,
                        Value_t* old_pointers,
                        unsigned tid) {
  const size_t key_count = static_cast<size_t>(keys.Size());
  if (key_count == 0)
    return;

  std::vector<PendingPut> pending;
  pending.reserve(key_count);
  if (old_pointers == nullptr) {
    // Collapse duplicates so the last assignment in the batch wins and every
    // unique key is applied at most once.
    std::unordered_map<Key_t, size_t> last_position;
    last_position.reserve(key_count * 2);
    for (size_t i = 0; i < key_count; ++i)
      last_position[keys[static_cast<int>(i)]] = i;
    for (size_t i = 0; i < key_count; ++i) {
      const Key_t key = keys[static_cast<int>(i)];
      if (last_position.find(key)->second == i)
        pending.push_back({key, pointers[i], i});
    }
  } else {
    // Keep every occurrence in input order: old_pointers[i] must match what a
    // sequential Put of the prefix ending at i would have returned. Occurrences
    // of one key share a segment group, so they are applied in order and the
    // last one still wins.
    for (size_t i = 0; i < key_count; ++i)
      pending.push_back({keys[static_cast<int>(i)], pointers[i], i});
  }

  ExponentialBackoff backoff;
  for (int attempt = 0; attempt < kMaxBatchRetries && !pending.empty();
       ++attempt) {
    std::unordered_map<PageID_t, std::vector<size_t>> group_map;
    std::vector<PendingPut> unresolved;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      for (size_t i = 0; i < pending.size(); ++i) {
        size_t x               = 0;
        size_t depth           = 0;
        const PageID_t page_id = lookupSegmentLocked(pending[i].key, x, depth);
        if (page_id == INVALID_PAGE || page_id == 0)
          unresolved.push_back(pending[i]);
        else
          group_map[page_id].push_back(i);
      }
    }

    std::vector<PageKeyGroup> groups;
    groups.reserve(group_map.size());
    for (auto& entry : group_map)
      groups.push_back({entry.first, std::move(entry.second)});
    std::sort(groups.begin(),
              groups.end(),
              [](const PageKeyGroup& lhs, const PageKeyGroup& rhs) {
                return lhs.page_id < rhs.page_id;
              });

    std::vector<PendingPut> retry;
    std::vector<PendingPut> fallback;
    for (size_t begin = 0; begin < groups.size(); begin += batch_window_) {
      const size_t end = std::min(begin + batch_window_, groups.size());
      std::vector<size_t> stripes;
      stripes.reserve(end - begin);
      for (size_t i = begin; i < end; ++i)
        stripes.push_back(segment_lock_stripe(groups[i].page_id));
      std::sort(stripes.begin(), stripes.end());
      stripes.erase(std::unique(stripes.begin(), stripes.end()), stripes.end());
      std::vector<std::unique_lock<std::shared_mutex>> locks;
      locks.reserve(stripes.size());
      for (size_t stripe : stripes)
        locks.emplace_back(segment_locks_[stripe].mutex);

      std::vector<PageKeyGroup*> valid;
      valid.reserve(end - begin);
      {
        std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
        for (size_t i = begin; i < end; ++i) {
          std::vector<size_t> keep;
          keep.reserve(groups[i].key_indices.size());
          for (size_t index : groups[i].key_indices) {
            size_t x     = 0;
            size_t depth = 0;
            const PageID_t current =
                lookupSegmentLocked(pending[index].key, x, depth);
            if (current == groups[i].page_id)
              keep.push_back(index);
            else
              retry.push_back(pending[index]);
          }
          groups[i].key_indices.swap(keep);
          if (!groups[i].key_indices.empty())
            valid.push_back(&groups[i]);
        }
      }

      if (!valid.empty()) {
        ScopedIoBuffer buffer(io_backend.get(), valid.size());
        std::vector<IOEntry> reads;
        reads.reserve(valid.size());
        for (size_t i = 0; i < valid.size(); ++i)
          reads.push_back({valid[i]->page_id, buffer.page(i), 1});
        io_backend->BatchReadPages(reads);

        std::vector<IOEntry> writes;
        writes.reserve(valid.size());
        for (size_t i = 0; i < valid.size(); ++i) {
          auto* segment   = (Segment*)buffer.page(i);
          bool full       = false;
          size_t position = 0;
          for (; position < valid[i]->key_indices.size(); ++position) {
            const PendingPut& item = pending[valid[i]->key_indices[position]];
            Value_t old_value      = kValueHandleNone;
            if (TryInsertIntoSegment(
                    segment, item.key, item.value, &old_value) ==
                InsertStatus::kFull) {
              full = true;
              break;
            }
            if (old_pointers != nullptr)
              old_pointers[item.out_index] = old_value;
          }
          if (!full) {
            writes.push_back({valid[i]->page_id, buffer.page(i), 1});
            continue;
          }
          // Keep the updates that did fit, then let a single Put split the
          // full segment; the keys behind the overflow are retried against
          // the new segments instead of being replayed one by one.
          if (position > 0)
            writes.push_back({valid[i]->page_id, buffer.page(i), 1});
          fallback.push_back(pending[valid[i]->key_indices[position]]);
          for (size_t rest = position + 1; rest < valid[i]->key_indices.size();
               ++rest)
            retry.push_back(pending[valid[i]->key_indices[rest]]);
        }
        if (!writes.empty())
          io_backend->BatchWritePages(writes);
      }
      locks.clear();
    }

    pending.clear();
    pending.insert(pending.end(), retry.begin(), retry.end());
    pending.insert(pending.end(), unresolved.begin(), unresolved.end());
    for (const auto& entry : fallback) {
      const Value_t old = Put(entry.key, entry.value, tid);
      if (old_pointers != nullptr)
        old_pointers[entry.out_index] = old;
    }
    if (!pending.empty())
      backoff.wait();
  }

  for (const auto& entry : pending) {
    const Value_t old = Put(entry.key, entry.value, tid);
    if (old_pointers != nullptr)
      old_pointers[entry.out_index] = old;
  }
}

void CCEH::BatchGet(
    base::ConstArray<Key_t> keys, Value_t* pointers, unsigned tid) {
  const size_t key_count = static_cast<size_t>(keys.Size());
  if (key_count == 0)
    return;

  std::vector<size_t> pending(key_count);
  for (size_t i = 0; i < key_count; ++i)
    pending[i] = i;

  ExponentialBackoff backoff;
  for (int attempt = 0; attempt < kMaxBatchRetries && !pending.empty();
       ++attempt) {
    std::unordered_map<PageID_t, std::vector<size_t>> group_map;
    std::vector<size_t> unresolved;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      for (size_t index : pending) {
        size_t x     = 0;
        size_t depth = 0;
        const PageID_t page_id =
            lookupSegmentLocked(keys[static_cast<int>(index)], x, depth);
        if (page_id == INVALID_PAGE || page_id == 0)
          unresolved.push_back(index);
        else
          group_map[page_id].push_back(index);
      }
    }

    std::vector<PageKeyGroup> groups;
    groups.reserve(group_map.size());
    for (auto& entry : group_map)
      groups.push_back({entry.first, std::move(entry.second)});
    std::sort(groups.begin(),
              groups.end(),
              [](const PageKeyGroup& lhs, const PageKeyGroup& rhs) {
                return lhs.page_id < rhs.page_id;
              });

    std::vector<size_t> retry;
    for (size_t begin = 0; begin < groups.size(); begin += batch_window_) {
      const size_t end = std::min(begin + batch_window_, groups.size());
      std::vector<size_t> stripes;
      stripes.reserve(end - begin);
      for (size_t i = begin; i < end; ++i)
        stripes.push_back(segment_lock_stripe(groups[i].page_id));
      std::sort(stripes.begin(), stripes.end());
      stripes.erase(std::unique(stripes.begin(), stripes.end()), stripes.end());
      std::vector<std::shared_lock<std::shared_mutex>> locks;
      locks.reserve(stripes.size());
      for (size_t stripe : stripes)
        locks.emplace_back(segment_locks_[stripe].mutex);

      std::vector<PageKeyGroup*> valid;
      valid.reserve(end - begin);
      {
        std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
        for (size_t i = begin; i < end; ++i) {
          std::vector<size_t> keep;
          keep.reserve(groups[i].key_indices.size());
          for (size_t index : groups[i].key_indices) {
            size_t x     = 0;
            size_t depth = 0;
            const PageID_t current =
                lookupSegmentLocked(keys[static_cast<int>(index)], x, depth);
            if (current == groups[i].page_id)
              keep.push_back(index);
            else
              retry.push_back(index);
          }
          groups[i].key_indices.swap(keep);
          if (!groups[i].key_indices.empty())
            valid.push_back(&groups[i]);
        }
      }

      if (!valid.empty()) {
        ScopedIoBuffer buffer(io_backend.get(), valid.size());
        std::vector<IOEntry> reads;
        reads.reserve(valid.size());
        for (size_t i = 0; i < valid.size(); ++i)
          reads.push_back({valid[i]->page_id, buffer.page(i), 1});
        io_backend->BatchReadPages(reads);

        for (size_t i = 0; i < valid.size(); ++i) {
          auto* segment = (Segment*)buffer.page(i);
          for (size_t index : valid[i]->key_indices) {
            Value_t value = NONE;
            if (!ProbeSegment(segment, keys[static_cast<int>(index)], &value))
              value = NONE;
            pointers[index] = value;
          }
        }
      }
      locks.clear();
    }

    pending.swap(retry);
    pending.insert(pending.end(), unresolved.begin(), unresolved.end());
    if (!pending.empty())
      backoff.wait();
  }

  for (size_t index : pending)
    Get(keys[static_cast<int>(index)], pointers[index], tid);
}

void CCEH::BatchDelete(base::ConstArray<Key_t> keys,
                       DeleteStatus* statuses,
                       Value_t* old_values,
                       unsigned /*tid*/) {
  const size_t key_count = static_cast<size_t>(keys.Size());
  if (key_count == 0)
    return;

  std::vector<size_t> pending(key_count);
  for (size_t i = 0; i < key_count; ++i)
    pending[i] = i;

  ExponentialBackoff backoff;
  for (int attempt = 0; attempt < kMaxBatchRetries && !pending.empty();
       ++attempt) {
    std::unordered_map<PageID_t, std::vector<size_t>> group_map;
    std::vector<size_t> unresolved;
    {
      std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
      for (size_t index : pending) {
        size_t x     = 0;
        size_t depth = 0;
        const PageID_t page_id =
            lookupSegmentLocked(keys[static_cast<int>(index)], x, depth);
        if (page_id == INVALID_PAGE || page_id == 0)
          unresolved.push_back(index);
        else
          group_map[page_id].push_back(index);
      }
    }

    std::vector<PageKeyGroup> groups;
    groups.reserve(group_map.size());
    for (auto& entry : group_map)
      groups.push_back({entry.first, std::move(entry.second)});
    std::sort(groups.begin(),
              groups.end(),
              [](const PageKeyGroup& lhs, const PageKeyGroup& rhs) {
                return lhs.page_id < rhs.page_id;
              });

    std::vector<size_t> retry;
    for (size_t begin = 0; begin < groups.size(); begin += batch_window_) {
      const size_t end = std::min(begin + batch_window_, groups.size());
      std::vector<size_t> stripes;
      stripes.reserve(end - begin);
      for (size_t i = begin; i < end; ++i)
        stripes.push_back(segment_lock_stripe(groups[i].page_id));
      std::sort(stripes.begin(), stripes.end());
      stripes.erase(std::unique(stripes.begin(), stripes.end()), stripes.end());
      std::vector<std::unique_lock<std::shared_mutex>> locks;
      locks.reserve(stripes.size());
      for (size_t stripe : stripes)
        locks.emplace_back(segment_locks_[stripe].mutex);

      std::vector<PageKeyGroup*> valid;
      valid.reserve(end - begin);
      {
        std::shared_lock<std::shared_mutex> dir_rd_lock(dir_mutex);
        for (size_t i = begin; i < end; ++i) {
          std::vector<size_t> keep;
          keep.reserve(groups[i].key_indices.size());
          for (size_t index : groups[i].key_indices) {
            size_t x     = 0;
            size_t depth = 0;
            const PageID_t current =
                lookupSegmentLocked(keys[static_cast<int>(index)], x, depth);
            if (current == groups[i].page_id)
              keep.push_back(index);
            else
              retry.push_back(index);
          }
          groups[i].key_indices.swap(keep);
          if (!groups[i].key_indices.empty())
            valid.push_back(&groups[i]);
        }
      }

      if (!valid.empty()) {
        ScopedIoBuffer buffer(io_backend.get(), valid.size());
        std::vector<IOEntry> reads;
        reads.reserve(valid.size());
        for (size_t i = 0; i < valid.size(); ++i)
          reads.push_back({valid[i]->page_id, buffer.page(i), 1});
        io_backend->BatchReadPages(reads);

        std::vector<IOEntry> writes;
        writes.reserve(valid.size());
        for (size_t i = 0; i < valid.size(); ++i) {
          auto* segment = (Segment*)buffer.page(i);
          bool dirty    = false;
          for (size_t index : valid[i]->key_indices) {
            size_t loc = 0;
            if (!FindSegmentSlot(
                    segment, keys[static_cast<int>(index)], &loc)) {
              if (statuses != nullptr)
                statuses[index] = DeleteStatus::kNotFound;
              if (old_values != nullptr)
                old_values[index] = NONE;
              continue;
            }
            if (old_values != nullptr)
              old_values[index] = segment->bucket[loc].value;
            if (statuses != nullptr)
              statuses[index] = DeleteStatus::kDeleted;
            segment->bucket[loc].value = NONE;
            std::atomic_thread_fence(std::memory_order_release);
            segment->bucket[loc].key = INVALID;
            dirty                    = true;
          }
          if (dirty)
            writes.push_back({valid[i]->page_id, buffer.page(i), 1});
        }
        if (!writes.empty())
          io_backend->BatchWritePages(writes);
      }
      locks.clear();
    }

    pending.swap(retry);
    pending.insert(pending.end(), unresolved.begin(), unresolved.end());
    if (!pending.empty())
      backoff.wait();
  }

  for (size_t index : pending) {
    Key_t key        = keys[static_cast<int>(index)];
    Value_t old_val  = NONE;
    DeleteStatus res = Delete(key, old_values != nullptr ? &old_val : nullptr);
    if (statuses != nullptr)
      statuses[index] = res;
    if (old_values != nullptr)
      old_values[index] = old_val;
  }
}
