#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstring>
#include <mutex>
#include <sstream>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "storage/value_store/dram_value_store.h"

// Handles contain a slot index and generation. Metadata slots have stable
// addresses and are recycled; readers never need a hash lookup or a shard lock.
class TieredClockValueStore final : public ValueStore {
public:
  TieredClockValueStore(
      DramValueStore* dram,
      ValueStore* ssd,
      uint64_t dram_limit,
      size_t shards,
      uint32_t min_misses,
      bool retain_backing_copies = true,
      bool frequency_admission   = false,
      bool cost_aware            = false,
      bool async_exchange        = false,
      size_t queue_entries       = 256,
      size_t queue_bytes         = 4 * 1024 * 1024)
      : dram_(dram),
        ssd_(ssd),
        limit_(dram_limit),
        shards_(shards),
        min_misses_(min_misses),
        fixed_(!ssd->GetLayoutId().plain()),
        retain_backing_(retain_backing_copies),
        frequency_admission_(frequency_admission),
        cost_aware_(cost_aware),
        async_exchange_(async_exchange),
        queue_entry_limit_(queue_entries),
        queue_byte_limit_(queue_bytes),
        chunks_(new std::atomic<Chunk*>[kChunkCount]) {
    if (fixed_ && !retain_backing_)
      throw std::invalid_argument(
          "releasing CLOCK backing copies requires a plain SSD layout");
    if (async_exchange_ && (queue_entry_limit_ == 0 || queue_byte_limit_ == 0))
      throw std::invalid_argument(
          "CLOCK exchange queue limits must be positive");
    for (size_t i = 0; i < kChunkCount; ++i)
      chunks_[i].store(nullptr);
    if (async_exchange_)
      exchange_worker_ = std::thread([this] { RunExchangeWorker(); });
  }

  ~TieredClockValueStore() override {
    if (exchange_worker_.joinable()) {
      {
        std::lock_guard<std::mutex> lock(exchange_mutex_);
        exchange_stopping_ = true;
      }
      exchange_ready_.notify_one();
      exchange_worker_.join();
    }
    for (size_t i = 0; i < kChunkCount; ++i)
      delete chunks_[i].load();
  }

  uint64_t Alloc(size_t size) override {
    if (fixed_)
      throw std::invalid_argument("CLOCK static placement requires a key");
    const size_t shard_id =
        allocation_shard_.fetch_add(1, std::memory_order_relaxed) %
        shards_.size();
    std::lock_guard<std::mutex> lock(shards_[shard_id].mutex);
    std::unique_lock<ValueMutex> entry_lock;
    Entry* entry = Create(shard_id, 0, false, size, entry_lock);
    return entry ? entry->handle : kValueHandleNone;
  }

  uint64_t AllocAndWrite(const void* data, size_t size) override {
    const uint64_t handle = Alloc(size);
    if (handle != kValueHandleNone) {
      try {
        Write(handle, data, size);
      } catch (...) {
        Free(handle);
        throw;
      }
    }
    return handle;
  }

  uint64_t AllocAndWrite(uint64_t key, const void* data, size_t size) override {
    ValidateSize(key, size);
    const size_t shard_id = key % shards_.size();
    Shard& shard          = shards_[shard_id];
    for (;;) {
      std::unique_lock<std::mutex> shard_lock(shard.mutex);
      auto found = shard.keys.find(key);
      if (found != shard.keys.end()) {
        const uint64_t handle = found->second;
        Entry* entry          = Locate(handle);
        shard_lock.unlock();
        std::lock_guard<ValueMutex> lock(entry->mutex);
        if (!Matches(*entry, handle))
          continue;
        WriteLocked(*entry, data, size);
        return handle;
      }
      std::unique_lock<ValueMutex> entry_lock;
      Entry* entry = Create(shard_id, key, true, size, entry_lock);
      if (!entry)
        return kValueHandleNone;
      shard_lock.unlock();
      try {
        WriteLocked(*entry, data, size);
      } catch (...) {
        FreeLocked(*entry);
        throw;
      }
      return entry->handle;
    }
  }

  using ValueStore::BatchAllocAndWrite;
  // Batch publish window: Create links each key into shard.keys as soon as its
  // slot is reserved, but the entry stays initialized=false until the whole
  // batch reaches WriteLockedBatch. Engine callers are safe because
  // KVEngineComposite::BatchPut publishes the index pointers only after this
  // method returns, while a keyed direct read that races an in-flight batch may
  // still observe initialized=false and miss until the batch completes.
  std::vector<uint64_t>
  BatchAllocAndWrite(const std::vector<uint64_t>& keys,
                     const std::vector<WriteSpec>& specs) override {
    if (keys.size() != specs.size())
      throw std::invalid_argument("CLOCK batch size mismatch");
    std::vector<uint64_t> handles(keys.size(), kValueHandleNone);
    if (keys.empty())
      return handles;
    for (size_t i = 0; i < keys.size(); ++i)
      ValidateSize(keys[i], specs[i].size);

    struct Item {
      uint64_t key            = 0;
      const WriteSpec* spec   = nullptr;
      uint64_t handle         = kValueHandleNone;
      uint64_t created_handle = kValueHandleNone;
      bool resolved           = false;
    };
    std::vector<Item> items;
    std::vector<std::vector<size_t>> positions;
    std::unordered_map<uint64_t, size_t> item_of_key;
    items.reserve(keys.size());
    positions.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      auto [found, inserted] = item_of_key.emplace(keys[i], items.size());
      if (inserted) {
        items.push_back(
            {keys[i], &specs[i], kValueHandleNone, kValueHandleNone, false});
        positions.emplace_back();
      } else {
        // Last write wins for a repeated key, but every position gets the same
        // handle, exactly like the sequential AllocAndWrite loop.
        items[found->second].spec = &specs[i];
      }
      positions[found->second].push_back(i);
    }

    for (;;) {
      std::vector<size_t> pending;
      for (size_t i = 0; i < items.size(); ++i)
        if (!items[i].resolved)
          pending.push_back(i);
      if (pending.empty())
        break;

      std::vector<Entry*> entries(items.size(), nullptr);
      std::vector<size_t> shard_ids;
      shard_ids.reserve(pending.size());
      for (size_t i : pending)
        shard_ids.push_back(items[i].key % shards_.size());
      std::sort(shard_ids.begin(), shard_ids.end());
      shard_ids.erase(
          std::unique(shard_ids.begin(), shard_ids.end()), shard_ids.end());
      std::vector<std::unique_lock<std::mutex>> shard_locks;
      shard_locks.reserve(shard_ids.size());
      for (size_t shard : shard_ids)
        shard_locks.emplace_back(shards_[shard].mutex);

      std::vector<std::unique_lock<ValueMutex>> created_locks;
      std::vector<size_t> pass_created;
      try {
        for (size_t i : pending) {
          const size_t shard_id = items[i].key % shards_.size();
          Shard& shard          = shards_[shard_id];
          const auto found      = shard.keys.find(items[i].key);
          if (found != shard.keys.end()) {
            entries[i]      = Locate(found->second);
            items[i].handle = found->second;
            continue;
          }
          // Create reserves a slot, allocates its backing store, links it into
          // CLOCK, and publishes the key. It returns the new entry exclusively
          // locked; the lock is dropped before the canonical re-lock below.
          std::unique_lock<ValueMutex> entry_lock;
          Entry* entry = Create(
              shard_id, items[i].key, true, items[i].spec->size, entry_lock);
          if (!entry) {
            items[i].handle   = kValueHandleNone;
            items[i].resolved = true;
            continue;
          }
          entries[i]              = entry;
          items[i].handle         = entry->handle;
          items[i].created_handle = entry->handle;
          pass_created.push_back(i);
          created_locks.push_back(std::move(entry_lock));
        }
      } catch (...) {
        // Release shard locks before FreeLocked re-acquires entry->shard.
        shard_locks.clear();
        // Fresh entries of this pass are still exclusively locked by
        // created_locks, so they can be retired without taking value locks.
        for (size_t i : pass_created) {
          Entry* entry = entries[i];
          if (entry && Matches(*entry, items[i].created_handle))
            FreeLocked(*entry);
          items[i].created_handle = kValueHandleNone;
        }
        // Drop this pass's entry locks before locking entries created by
        // earlier stale retries, so the rollback never inverts lock order.
        created_locks.clear();
        // Entries created by an earlier pass are no longer locked here. They
        // are still unpublished (initialized=false) and owned by this batch, so
        // re-lock them in canonical pointer order and retire any live handle.
        std::vector<size_t> leaked;
        for (size_t i = 0; i < items.size(); ++i)
          if (items[i].created_handle != kValueHandleNone)
            leaked.push_back(i);
        std::vector<Entry*> rollback;
        rollback.reserve(leaked.size());
        for (size_t i : leaked) {
          Entry* entry =
              entries[i] ? entries[i] : Locate(items[i].created_handle);
          if (entry)
            rollback.push_back(entry);
        }
        std::sort(rollback.begin(), rollback.end(), std::less<Entry*>{});
        rollback.erase(
            std::unique(rollback.begin(), rollback.end()), rollback.end());
        std::vector<std::unique_lock<ValueMutex>> rollback_locks;
        rollback_locks.reserve(rollback.size());
        for (Entry* entry : rollback)
          rollback_locks.emplace_back(entry->mutex);
        for (size_t i : leaked) {
          Entry* entry =
              entries[i] ? entries[i] : Locate(items[i].created_handle);
          if (entry && Matches(*entry, items[i].created_handle))
            FreeLocked(*entry);
          items[i].created_handle = kValueHandleNone;
        }
        throw;
      }
      shard_locks.clear();
      created_locks.clear();

      // Re-lock every candidate entry in pointer order. Every multi-entry path
      // sorts by Entry* before blocking, so this cannot form a cycle with
      // BatchWrite, BatchRead, or the exchange worker.
      std::vector<Entry*> unique_entries;
      unique_entries.reserve(pending.size());
      for (size_t i : pending)
        if (entries[i])
          unique_entries.push_back(entries[i]);
      std::sort(
          unique_entries.begin(), unique_entries.end(), std::less<Entry*>{});
      unique_entries.erase(
          std::unique(unique_entries.begin(), unique_entries.end()),
          unique_entries.end());
      std::vector<std::unique_lock<ValueMutex>> locks;
      locks.reserve(unique_entries.size());
      for (Entry* entry : unique_entries)
        locks.emplace_back(entry->mutex);

      // Re-validate every candidate (both existing and freshly created) because
      // created_locks were dropped before canonical pointer-order re-locking.
      bool stale = false;
      for (size_t i : pending) {
        if (items[i].resolved)
          continue;
        Entry* entry = entries[i];
        if (!entry || !Matches(*entry, items[i].handle)) {
          stale = true;
          break;
        }
      }
      if (stale) {
        // A concurrent Free retired a value between lookup/create and lock.
        // Drop every lock and resolve the keys again.
        continue;
      }

      std::vector<Entry*> write_entries;
      std::vector<const WriteSpec*> write_specs;
      write_entries.reserve(pending.size());
      write_specs.reserve(pending.size());
      for (size_t i : pending) {
        Entry* entry = entries[i];
        if (!entry || items[i].handle == kValueHandleNone)
          continue;
        write_entries.push_back(entry);
        write_specs.push_back(items[i].spec);
        items[i].resolved = true;
      }
      try {
        WriteLockedBatch(write_entries, write_specs);
      } catch (...) {
        // Roll back only entries created by this batch whose exact handle is
        // still live and exclusively locked in `locks`.
        for (size_t i : pending) {
          Entry* entry = entries[i];
          if (entry && items[i].created_handle != kValueHandleNone &&
              items[i].handle == items[i].created_handle &&
              Matches(*entry, items[i].created_handle)) {
            FreeLocked(*entry);
          }
        }
        throw;
      }
    }

    for (size_t i = 0; i < items.size(); ++i)
      for (size_t position : positions[i])
        handles[position] = items[i].handle;
    return handles;
  }

  void Write(uint64_t handle, const void* data, size_t size) override {
    Entry* entry = Locate(handle);
    if (!entry)
      return;
    std::lock_guard<ValueMutex> lock(entry->mutex);
    if (!Matches(*entry, handle))
      return;
    ValidateSize(entry->key, size);
    WriteLocked(*entry, data, size);
  }

  void BatchWrite(const std::vector<uint64_t>& handles,
                  const std::vector<WriteSpec>& specs) override {
    if (handles.size() != specs.size())
      throw std::invalid_argument("CLOCK batch size mismatch");
    if (handles.empty())
      return;
    // Keep only the last occurrence of each handle so a repeated handle is
    // never locked twice. kValueHandleNone has no entry and is skipped.
    std::unordered_map<uint64_t, size_t> last;
    last.reserve(handles.size());
    for (size_t i = 0; i < handles.size(); ++i)
      if (handles[i] != kValueHandleNone)
        last[handles[i]] = i;
    std::vector<size_t> order;
    order.reserve(last.size());
    for (const auto& item : last)
      order.push_back(item.second);
    std::sort(order.begin(), order.end());

    std::vector<Entry*> entries;
    std::vector<const WriteSpec*> write_specs;
    entries.reserve(order.size());
    write_specs.reserve(order.size());
    struct Candidate {
      Entry* entry;
      uint64_t handle;
      const WriteSpec* spec;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(order.size());
    for (size_t index : order) {
      Entry* entry = Locate(handles[index]);
      if (!entry) {
        batch_write_stale_skips_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      candidates.push_back({entry, handles[index], &specs[index]});
    }
    std::sort(candidates.begin(),
              candidates.end(),
              [](const Candidate& a, const Candidate& b) {
                return std::less<Entry*>{}(a.entry, b.entry);
              });
    std::vector<std::unique_lock<ValueMutex>> locks;
    locks.reserve(candidates.size());
    for (size_t begin = 0; begin < candidates.size();) {
      size_t end = begin + 1;
      while (end < candidates.size() &&
             candidates[end].entry == candidates[begin].entry)
        ++end;
      locks.emplace_back(candidates[begin].entry->mutex);
      for (size_t i = begin; i < end; ++i) {
        Entry* entry = candidates[i].entry;
        if (!Matches(*entry, candidates[i].handle)) {
          batch_write_stale_skips_.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        ValidateSize(entry->key, candidates[i].spec->size);
        entries.push_back(entry);
        write_specs.push_back(candidates[i].spec);
        break;
      }
      begin = end;
    }
    WriteLockedBatch(entries, write_specs);
  }

  // Number of stale handles BatchWrite has skipped: a handle whose slot was
  // never allocated, or one released before its entry lock was acquired.
  uint64_t batch_write_stale_skips() const {
    return batch_write_stale_skips_.load(std::memory_order_relaxed);
  }

  size_t Read(uint64_t handle, void* out, size_t capacity) override {
    Fast* fast = LocateFast(handle);
    if (!fast || !out)
      return 0;
    {
      ReadGuard guard(GetReader(), fast);
      if (fast->readable.load() == handle) {
        const size_t size = std::min(capacity, fast->size);
        std::memcpy(out, fast->direct, size);
        RecordHit(*fast, guard.reader);
        return size;
      }
    }
    Entry* entry = Locate(handle);
    std::lock_guard<ValueMutex> lock(entry->mutex);
    return Matches(*entry, handle) ? ReadLocked(*entry, out, capacity) : 0;
  }

  void ReadValue(uint64_t handle, std::string& out) override {
    Fast* fast = LocateFast(handle);
    if (!fast) {
      out.clear();
      return;
    }
    {
      ReadGuard guard(GetReader(), fast);
      if (fast->readable.load() == handle) {
        out.resize(fast->size);
        std::memcpy(out.data(), fast->direct, out.size());
        RecordHit(*fast, guard.reader);
        return;
      }
    }
    Entry* entry = Locate(handle);
    std::lock_guard<ValueMutex> lock(entry->mutex);
    if (!Matches(*entry, handle)) {
      out.clear();
      return;
    }
    out.resize(entry->size);
    out.resize(ReadLocked(*entry, out.data(), out.size()));
  }

  bool ReadFlatFixedRows(const uint64_t* handles,
                         size_t num_rows,
                         void* out_buf,
                         size_t row_bytes,
                         uint64_t* missing_rows) const override {
    if (!handles || !out_buf || row_bytes == 0)
      return false;
    auto* out        = static_cast<char*>(out_buf);
    uint64_t missing = 0;
    std::vector<uint64_t> pending;
    std::vector<size_t> rows;
    Reader& reader = GetReader();
    // Bound each read-side critical section so writers need wait for at most
    // 64 copies. One epoch publication covers all snapshots in that section.
    for (size_t begin = 0; begin < num_rows; begin += 64) {
      BatchReadGuard guard(reader);
      const size_t end = std::min(num_rows, begin + 64);
      std::array<Fast*, 64> snapshots;
      for (size_t i = begin; i < end; ++i) {
        Fast* fast =
            handles[i] == kValueHandleNone ? nullptr : LocateFast(handles[i]);
        snapshots[i - begin] = fast;
        if (fast)
          __builtin_prefetch(fast, 0, 1);
      }
      for (size_t i = begin; i < end; ++i) {
        if (handles[i] == kValueHandleNone) {
          std::memset(out + i * row_bytes, 0, row_bytes);
          ++missing;
          continue;
        }
        if (Fast* fast = snapshots[i - begin]) {
          if (fast->readable.load() == handles[i]) {
            if (fast->size != row_bytes)
              return false;
            std::memcpy(out + i * row_bytes, fast->direct, row_bytes);
            RecordHit(*fast, reader);
            continue;
          }
        }
        pending.push_back(handles[i]);
        rows.push_back(i);
      }
    }
    if (!pending.empty()) {
      std::vector<ReadResult> fetched;
      // Reading may promote SSD rows, just as the non-flat read API does.
      const_cast<TieredClockValueStore*>(this)->BatchRead(pending, fetched);
      for (size_t i = 0; i < rows.size(); ++i) {
        if (fetched[i].data.size() != row_bytes)
          return false;
        std::memcpy(
            out + rows[i] * row_bytes, fetched[i].data.data(), row_bytes);
      }
    }
    if (missing_rows)
      *missing_rows = missing;
    return true;
  }

  void BatchRead(const std::vector<uint64_t>& handles,
                 std::vector<ReadResult>& results) override {
    results.clear();
    results.resize(handles.size());
    // Copy resident rows before locking SSD misses: a slow SSD read must not
    // hold the locks of hot DRAM rows needed by other batches or writers.
    // Order remaining locks by metadata address, including recycled slots.
    constexpr size_t kBatch = 262144;
    for (size_t begin = 0; begin < handles.size(); begin += kBatch) {
      const size_t end = std::min(handles.size(), begin + kBatch);
      std::vector<Entry*> entries;
      std::vector<size_t> pending;
      Reader& reader = GetReader();
      for (size_t section = begin; section < end; section += 64) {
        BatchReadGuard guard(reader);
        for (size_t i = section; i < std::min(end, section + 64); ++i) {
          Fast* fast = LocateFast(handles[i]);
          if (!fast)
            continue;
          if (fast->readable.load() == handles[i]) {
            auto& data = results[i].data;
            data.resize(fast->size);
            std::memcpy(data.data(), fast->direct, data.size());
            RecordHit(*fast, reader);
            continue;
          }
          pending.push_back(i);
          entries.push_back(Locate(handles[i]));
        }
      }
      std::sort(entries.begin(), entries.end(), std::less<Entry*>{});
      entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
      std::vector<std::shared_lock<ValueMutex>> locks;
      for (Entry* entry : entries)
        locks.emplace_back(entry->mutex);
      std::vector<uint64_t> raw_handles, versions;
      std::vector<size_t> indices;
      for (size_t i : pending) {
        Entry* entry = Locate(handles[i]);
        if (!entry || !Matches(*entry, handles[i]) || !entry->initialized)
          continue;
        if (entry->ssd) {
          raw_handles.push_back(entry->raw);
          versions.push_back(entry->version);
          indices.push_back(i);
          ++GetReader().stats.misses;
          if (frequency_admission_)
            RecordAccess(GetReader());
        } else {
          auto& data = results[i].data;
          data.resize(entry->size);
          ReadLocked(*entry, data.data(), data.size());
        }
      }
      std::vector<ReadResult> fetched;
      if (!raw_handles.empty())
        ssd_->BatchRead(raw_handles, fetched);
      if (fetched.size() != indices.size())
        throw std::runtime_error("CLOCK batch result size mismatch");
      // Shared locks still protect the value versions read by this batch.
      // Promotion lock contention must not discard successful SSD demand.
      for (size_t i : indices)
        RecordSsdDemand(*Locate(handles[i]));
      // Readers share miss locks during I/O. Recheck versions after acquiring
      // exclusive promotion locks, then group demand-driven cold writebacks.
      locks.clear();
      std::vector<Exchange> exchanges;
      try {
        exchanges.reserve(indices.size());
        std::unordered_set<Entry*> scheduled;
        scheduled.reserve(indices.size());
        for (size_t j = 0; j < indices.size(); ++j) {
          const size_t i = indices[j];
          Entry& entry   = *Locate(handles[i]);
          auto& data     = fetched[j].data;
          if (scheduled.count(&entry))
            continue;
          std::unique_lock<ValueMutex> lock(entry.mutex, std::try_to_lock);
          if (!lock)
            continue;
          if (Matches(entry, handles[i]) && entry.ssd &&
              entry.version == versions[j]) {
            const auto count = exchanges.size();
            FinishRead(entry, data.data(), data.size(), &exchanges, &scheduled);
            if (exchanges.size() != count) {
              exchanges.back().hot_lock = std::move(lock);
              scheduled.insert(&entry);
              scheduled.insert(exchanges.back().cold);
            }
          }
        }
        FlushExchanges(exchanges);
      } catch (const std::exception&) {
        for (auto& exchange : exchanges)
          if (exchange.hot->ssd)
            ++GetReader().stats.failures;
      }
      for (auto& exchange : exchanges)
        if (exchange.allocated)
          ssd_->Free(exchange.dest);
      for (size_t j = 0; j < indices.size(); ++j)
        results[indices[j]] = std::move(fetched[j]);
    }
  }

  void Free(uint64_t handle) override {
    Entry* entry = Locate(handle);
    if (!entry)
      return;
    std::lock_guard<ValueMutex> lock(entry->mutex);
    if (Matches(*entry, handle))
      FreeLocked(*entry);
  }

  size_t SlotCapacity(uint64_t handle) const override {
    Entry* entry = Locate(handle);
    if (!entry)
      return 0;
    std::shared_lock<ValueMutex> lock(entry->mutex);
    return Matches(*entry, handle) ? entry->size : 0;
  }

  LayoutId GetLayoutId() const override { return ssd_->GetLayoutId(); }

  std::string ExtraResultFields() const override {
    const uint64_t residency = residency_.load(std::memory_order_relaxed);
    const uint64_t dram = residency & UINT32_MAX, ssd = residency >> 32;
    const uint64_t backed = backed_values_.load(std::memory_order_relaxed);
    size_t pending, pending_bytes, inflight, peak_entries, peak_bytes;
    {
      std::lock_guard<std::mutex> lock(exchange_mutex_);
      pending       = exchange_pending_.size();
      pending_bytes = exchange_pending_bytes_;
      inflight      = exchange_inflight_;
      peak_entries  = exchange_peak_entries_;
      peak_bytes    = exchange_peak_bytes_;
    }
    Counters stats;
    const uint64_t count = std::min<uint64_t>(next_slot_.load(), UINT32_MAX);
    {
      std::lock_guard<std::mutex> lock(registry_->mutex);
      stats.hits +=
          registry_->exited_stats.hits.load(std::memory_order_relaxed);
      stats.misses +=
          registry_->exited_stats.misses.load(std::memory_order_relaxed);
      stats.promotions +=
          registry_->exited_stats.promotions.load(std::memory_order_relaxed);
      stats.demotions +=
          registry_->exited_stats.demotions.load(std::memory_order_relaxed);
      stats.failures +=
          registry_->exited_stats.failures.load(std::memory_order_relaxed);
      stats.rejects +=
          registry_->exited_stats.rejects.load(std::memory_order_relaxed);
      stats.clean_evictions += registry_->exited_stats.clean_evictions.load(
          std::memory_order_relaxed);
      stats.writebacks +=
          registry_->exited_stats.writebacks.load(std::memory_order_relaxed);
      for (const auto& reader : registry_->readers) {
        const auto& counters = reader->stats;
        stats.hits += counters.hits.load(std::memory_order_relaxed);
        stats.misses += counters.misses.load(std::memory_order_relaxed);
        stats.promotions += counters.promotions.load(std::memory_order_relaxed);
        stats.demotions += counters.demotions.load(std::memory_order_relaxed);
        stats.failures += counters.failures.load(std::memory_order_relaxed);
        stats.rejects += counters.rejects.load(std::memory_order_relaxed);
        stats.clean_evictions +=
            counters.clean_evictions.load(std::memory_order_relaxed);
        stats.writebacks += counters.writebacks.load(std::memory_order_relaxed);
      }
    }
    std::ostringstream out;
    out << " tiered_cache_policy=clock tiered_clock_promote_min_misses="
        << min_misses_
        << " tiered_clock_retain_backing_copies=" << retain_backing_
        << " tiered_clock_frequency_admission=" << frequency_admission_
        << " tiered_clock_cost_aware=" << cost_aware_
        << " tiered_clock_async_exchange=" << async_exchange_
        << " tiered_clock_exchange_queue_entries=" << queue_entry_limit_
        << " tiered_clock_exchange_queue_bytes=" << queue_byte_limit_
        << " tiered_clock_exchange_pending=" << pending
        << " tiered_clock_exchange_pending_bytes=" << pending_bytes
        << " tiered_clock_exchange_inflight=" << inflight
        << " tiered_clock_exchange_peak_entries=" << peak_entries
        << " tiered_clock_exchange_peak_bytes=" << peak_bytes
        << " tiered_clock_exchange_enqueued=" << exchange_stats_.enqueued.load()
        << " tiered_clock_exchange_completed="
        << exchange_stats_.completed.load()
        << " tiered_clock_exchange_dropped=" << exchange_stats_.dropped.load()
        << " tiered_clock_exchange_deduplicated="
        << exchange_stats_.deduplicated.load()
        << " tiered_clock_exchange_busy=" << exchange_stats_.busy.load()
        << " tiered_clock_exchange_stale=" << exchange_stats_.stale.load()
        << " tiered_clock_exchange_failures=" << exchange_stats_.failures.load()
        << " tiered_dram_live_allocs=" << dram
        << " tiered_ssd_live_allocs=" << ssd
        << " tiered_live_allocs=" << dram + ssd << " tiered_ssd_live_ratio="
        << (dram + ssd ? double(ssd) / (dram + ssd) : 0)
        << " tiered_dram_bytes=" << dram_bytes_.load(std::memory_order_relaxed)
        << " tiered_dram_limit_bytes=" << limit_
        << " tiered_clock_backed_values=" << backed
        << " tiered_clock_entry_bytes=" << sizeof(Entry)
        << " tiered_clock_fast_bytes=" << sizeof(Fast)
        << " tiered_clock_metadata_bytes="
        << ((count + kChunkSize - 1) / kChunkSize) * sizeof(Chunk)
        << " tiered_clock_metadata_slots=" << count << " tiered_clock_hits="
        << stats.hits << " tiered_clock_misses=" << stats.misses
        << " tiered_clock_promotions=" << stats.promotions
        << " tiered_clock_demotions=" << stats.demotions
        << " tiered_clock_failures=" << stats.failures
        << " tiered_clock_admission_rejects=" << stats.rejects
        << " tiered_clock_clean_evictions=" << stats.clean_evictions
        << " tiered_clock_writebacks=" << stats.writebacks
        << " tiered_clock_batch_write_stale_skips="
        << batch_write_stale_skips_.load(std::memory_order_relaxed);
    return out.str();
  }

private:
  struct Counters {
    std::atomic<uint64_t> hits{0}, misses{0};
    std::atomic<uint64_t> promotions{0}, demotions{0}, failures{0}, rejects{0},
        clean_evictions{0}, writebacks{0};
  };
  struct Fast {
    std::atomic<uint64_t> readable{0};
    const char* direct = nullptr;
    size_t size        = 0;
    std::atomic<bool> referenced{false};
    std::atomic<uint8_t> heat{0};
    // Both modes fit in the original snapshot padding.
    std::atomic<uint32_t> frequency{0}; // Upper 24 bits: epoch; lower 8: count.
  };
  static_assert(sizeof(Fast) == 32, "compact resident snapshot");
  using ValueMutex = std::shared_mutex;
  struct Entry {
    ValueMutex mutex;
    Fast* fast         = nullptr;
    const char* direct = nullptr;
    size_t size        = 0;
    uint64_t backing   = kValueHandleNone;
    bool dirty         = false;
    uint64_t handle = 0, raw = 0, key = 0, version = 0;
    size_t capacity = 0, shard = 0;
    bool alive = false, ssd = false, keyed = false, initialized = false;
    std::atomic<uint32_t> misses{0};
    // Circular CLOCK links are metadata slot IDs, protected by shard.mutex.
    uint32_t previous = 0, next = 0;
  };
  struct Exchange {
    Entry* hot;
    Entry* cold;
    const void* data;
    uint64_t dest;
    bool allocated;
    bool writeback;
    std::unique_lock<ValueMutex> cold_lock;
    std::unique_lock<ValueMutex> hot_lock;
  };
  struct PendingExchange {
    uint64_t handle = 0, version = 0;
    std::string data;
  };
  struct ExchangeCounters {
    std::atomic<uint64_t> enqueued{0}, completed{0}, dropped{0},
        deduplicated{0}, busy{0}, stale{0}, failures{0};
  };
  // Readers publish a hazard before checking readable. Writers revoke
  // readable, then wait for existing hazards before changing the DRAM bytes
  // or metadata. Sequential consistency closes the publication/check race.
  // No shared read-side lock or reference-count RMW touches a hot value.
  struct alignas(64) Reader {
    std::atomic<Fast*> active{nullptr};
    std::atomic<uint64_t> batch_epoch{0};
    // Keep owner-only hit state beside publication fields in the first line.
    uint64_t hit_sequence       = 0;
    uint32_t accesses           = 0;
    const std::thread::id owner = std::this_thread::get_id();
    Counters stats;
  };
  struct ReadGuard {
    Reader& reader;
    ReadGuard(Reader& state, Fast* entry) : reader(state) {
      reader.active.store(entry);
    }
    ~ReadGuard() {
      reader.stats.hits.store(reader.hit_sequence, std::memory_order_relaxed);
      reader.active.store(nullptr, std::memory_order_release);
    }
  };
  struct BatchReadGuard {
    Reader& reader;
    const uint64_t end_epoch;
    explicit BatchReadGuard(Reader& state)
        : reader(state),
          end_epoch(state.batch_epoch.load(std::memory_order_relaxed) + 2) {
      reader.batch_epoch.store(end_epoch - 1);
    }
    ~BatchReadGuard() {
      reader.stats.hits.store(reader.hit_sequence, std::memory_order_relaxed);
      // The owner is the only writer; leaving needs no read-modify-write.
      reader.batch_epoch.store(end_epoch, std::memory_order_release);
    }
  };
  struct ReaderRegistry {
    mutable std::mutex mutex;
    std::vector<std::shared_ptr<Reader>> readers;
    Counters exited_stats;
  };
  static void AccumulateCounters(Counters& dst, const Counters& src) {
    dst.hits.fetch_add(
        src.hits.load(std::memory_order_relaxed), std::memory_order_relaxed);
    dst.misses.fetch_add(
        src.misses.load(std::memory_order_relaxed), std::memory_order_relaxed);
    dst.promotions.fetch_add(src.promotions.load(std::memory_order_relaxed),
                             std::memory_order_relaxed);
    dst.demotions.fetch_add(src.demotions.load(std::memory_order_relaxed),
                            std::memory_order_relaxed);
    dst.failures.fetch_add(src.failures.load(std::memory_order_relaxed),
                           std::memory_order_relaxed);
    dst.rejects.fetch_add(
        src.rejects.load(std::memory_order_relaxed), std::memory_order_relaxed);
    dst.clean_evictions.fetch_add(
        src.clean_evictions.load(std::memory_order_relaxed),
        std::memory_order_relaxed);
    dst.writebacks.fetch_add(src.writebacks.load(std::memory_order_relaxed),
                             std::memory_order_relaxed);
  }
  struct ReaderRegistration {
    std::weak_ptr<ReaderRegistry> registry;
    std::shared_ptr<Reader> reader;
    ReaderRegistration(std::weak_ptr<ReaderRegistry> reg,
                       std::shared_ptr<Reader> r)
        : registry(std::move(reg)), reader(std::move(r)) {}
    ReaderRegistration(ReaderRegistration&& other) noexcept
        : registry(std::move(other.registry)), reader(std::move(other.reader)) {
      other.registry.reset();
      other.reader.reset();
    }
    ReaderRegistration(const ReaderRegistration&)            = delete;
    ReaderRegistration& operator=(const ReaderRegistration&) = delete;
    ~ReaderRegistration() {
      if (auto reg = registry.lock()) {
        std::lock_guard<std::mutex> lock(reg->mutex);
        auto it = std::find(reg->readers.begin(), reg->readers.end(), reader);
        if (it != reg->readers.end()) {
          AccumulateCounters(reg->exited_stats, (*it)->stats);
          reg->readers.erase(it);
        }
      }
    }
  };
  Reader& GetReader() const {
    static thread_local std::unordered_map<uint64_t, ReaderRegistration> local;
    auto it = local.find(instance_);
    if (it == local.end()) {
      auto reader = std::make_shared<Reader>();
      {
        std::lock_guard<std::mutex> lock(registry_->mutex);
        registry_->readers.push_back(reader);
      }
      it = local
               .emplace(instance_,
                        ReaderRegistration{registry_, std::move(reader)})
               .first;
    }
    return *it->second.reader;
  }
  static constexpr uint32_t kHeatEpochMask = (1U << 24) - 1;
  static uint8_t HeatAt(uint32_t state, uint32_t epoch) {
    const uint32_t age = (epoch - (state >> 8)) & kHeatEpochMask;
    // A concurrent touch can publish the next epoch after a caller sampled it.
    return age > kHeatEpochMask / 2
             ? state & UINT8_MAX
             : (state & UINT8_MAX) >> std::min(age, 8U);
  }
  void RecordAccess(Reader& reader) const {
    // Publish one shared clock update per 1024 reads, including SSD misses.
    if (++reader.accesses != 1024)
      return;
    reader.accesses = 0;
    const uint64_t accesses =
        heat_accesses_.fetch_add(1024, std::memory_order_relaxed) + 1024;
    uint64_t next = next_heat_epoch_.load(std::memory_order_relaxed);
    if (accesses >= next &&
        next_heat_epoch_.compare_exchange_strong(
            next,
            accesses +
                std::max<uint64_t>(
                    1024, next_slot_.load(std::memory_order_relaxed) * 4),
            std::memory_order_relaxed))
      heat_epoch_.fetch_add(1, std::memory_order_relaxed);
  }
  static void LegacyTouch(Fast& entry, uint8_t credit = 1) {
    const auto heat = entry.heat.load(std::memory_order_relaxed);
    if (heat != UINT8_MAX)
      entry.heat.store(std::min<unsigned>(UINT8_MAX, heat + credit),
                       std::memory_order_relaxed);
    if (!entry.referenced.load(std::memory_order_relaxed))
      entry.referenced.store(true, std::memory_order_relaxed);
  }
  void Touch(Fast& entry, uint8_t hot_credit = 1) const {
    if (!frequency_admission_) {
      LegacyTouch(entry, hot_credit);
      return;
    }
    uint32_t state = entry.frequency.load(std::memory_order_relaxed);
    for (;;) {
      uint32_t epoch =
          heat_epoch_.load(std::memory_order_relaxed) & kHeatEpochMask;
      if (((epoch - (state >> 8)) & kHeatEpochMask) > kHeatEpochMask / 2)
        epoch = state >> 8;
      const unsigned aged_heat = HeatAt(state, epoch);
      const unsigned credit    = aged_heat < 64 ? 1 : hot_credit;
      if (credit == 0)
        break;
      const uint32_t heat = std::min<unsigned>(UINT8_MAX, aged_heat + credit);
      const uint32_t updated = (epoch << 8) | heat;
      if (state == updated || entry.frequency.compare_exchange_weak(
                                  state, updated, std::memory_order_relaxed))
        break;
    }
    if (!entry.referenced.load(std::memory_order_relaxed))
      entry.referenced.store(true, std::memory_order_relaxed);
  }
  void RecordHit(Fast& entry, Reader& reader) const {
    // Guards publish the owning thread's total once per read section.
    const uint64_t hits = ++reader.hit_sequence;
    if (!frequency_admission_) {
      // Mix adjacent counter bits before sampling so periodic batches do not
      // repeatedly credit the same position. No shared access clock is needed.
      const uint64_t sample = hits - 1;
      if ((((sample ^ (sample >> 4)) * 0x9e3779b97f4a7c15ULL) >> 60) == 0)
        LegacyTouch(entry, 16);
      return;
    }
    RecordAccess(reader);
    // Low-frequency residents count every hit. Above that boundary, use the
    // upper Weyl bits so periodic batches do not always sample one position.
    const uint8_t hot_credit =
        ((hits * 0x9e3779b97f4a7c15ULL) >> 60) == 0 ? 16 : 0;
    Touch(entry, hot_credit);
  }
  void SuspendReads(Entry& entry) {
    if (entry.fast->readable.exchange(0) == 0)
      return;
    std::lock_guard<std::mutex> lock(registry_->mutex);
    for (const auto& reader : registry_->readers) {
      const auto epoch = reader->batch_epoch.load();
      if (epoch & 1)
        while (reader->batch_epoch.load(std::memory_order_acquire) == epoch)
          std::this_thread::yield();
      while (reader->active.load() == entry.fast)
        std::this_thread::yield();
    }
  }
  // Revoke every resident snapshot first, then drain reader hazards once. This
  // turns N per-value epoch waits into a single wait for a batch write.
  void SuspendReads(const std::vector<Entry*>& entries) {
    std::vector<Fast*> revoked;
    revoked.reserve(entries.size());
    for (Entry* entry : entries) {
      if (entry->fast->readable.exchange(0) != 0)
        revoked.push_back(entry->fast);
    }
    if (revoked.empty())
      return;
    std::unordered_set<Fast*> pending(revoked.begin(), revoked.end());
    std::lock_guard<std::mutex> lock(registry_->mutex);
    for (const auto& reader : registry_->readers) {
      const auto epoch = reader->batch_epoch.load();
      if (epoch & 1)
        while (reader->batch_epoch.load(std::memory_order_acquire) == epoch)
          std::this_thread::yield();
      while (pending.count(reader->active.load()) != 0)
        std::this_thread::yield();
    }
  }
  struct BatchPublication {
    BatchPublication(TieredClockValueStore& owner,
                     const std::vector<Entry*>& values)
        : store(owner), entries(values) {
      store.SuspendReads(entries);
    }
    ~BatchPublication() {
      for (Entry* entry : entries) {
        if (entry->alive && entry->initialized && !entry->ssd) {
          entry->fast->direct = entry->direct;
          entry->fast->size   = entry->size;
          entry->fast->readable.store(entry->handle);
        }
      }
    }
    TieredClockValueStore& store;
    const std::vector<Entry*>& entries;
  };
  static void MarkWritten(Entry& entry, size_t size) {
    entry.fast->referenced = entry.initialized;
    entry.dirty            = !entry.ssd;
    entry.size             = size;
    entry.initialized      = true;
    entry.misses.store(0, std::memory_order_relaxed);
    ++entry.version;
  }
  // All entries are exclusively locked and in canonical address order. SSD
  // rows share one backend BatchWrite; DRAM rows share one epoch drain.
  void WriteLockedBatch(const std::vector<Entry*>& entries,
                        const std::vector<const WriteSpec*>& specs) {
    std::vector<size_t> dram_rows, ssd_rows, grown;
    std::vector<uint64_t> ssd_handles;
    std::vector<WriteSpec> ssd_specs;
    std::vector<Entry*> published;
    dram_rows.reserve(entries.size());
    ssd_rows.reserve(entries.size());
    grown.reserve(entries.size());
    ssd_handles.reserve(entries.size());
    ssd_specs.reserve(entries.size());
    published.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      Entry& entry      = *entries[i];
      const size_t size = specs[i]->size;
      if (size > entry.capacity) {
        grown.push_back(i);
      } else if (entry.ssd) {
        ssd_rows.push_back(i);
        ssd_handles.push_back(entry.raw);
        ssd_specs.push_back(*specs[i]);
        published.push_back(&entry);
      } else {
        dram_rows.push_back(i);
        published.push_back(&entry);
      }
    }
    BatchPublication publication(*this, published);
    if (!ssd_handles.empty())
      ssd_->BatchWrite(ssd_handles, ssd_specs);
    for (size_t i : ssd_rows)
      MarkWritten(*entries[i], specs[i]->size);
    for (size_t i : dram_rows) {
      Entry& entry = *entries[i];
      dram_->Write(entry.raw, specs[i]->data, specs[i]->size);
      MarkWritten(entry, specs[i]->size);
    }
    for (size_t i : grown)
      WriteLocked(*entries[i], specs[i]->data, specs[i]->size);
  }
  struct ReadPublication {
    Entry& entry;
    ReadPublication(TieredClockValueStore& store, Entry& value) : entry(value) {
      store.SuspendReads(entry);
    }
    ~ReadPublication() {
      if (entry.alive && entry.initialized && !entry.ssd) {
        entry.fast->direct = entry.direct;
        entry.fast->size   = entry.size;
        entry.fast->readable.store(entry.handle);
      }
    }
  };
  struct alignas(64) Shard {
    std::mutex mutex;
    std::unordered_map<uint64_t, uint64_t> keys;
    uint32_t clock_head = 0;
    uint32_t clock_size = 0;
    std::vector<uint32_t> free_slots;
  };
  static constexpr uint64_t kChunkSize  = 1ULL << 16;
  static constexpr uint64_t kChunkCount = 1ULL << 16;
  struct Chunk {
    Fast fast[kChunkSize];
    Entry entries[kChunkSize];
  };

  Fast* LocateFast(uint64_t handle) const {
    const uint32_t slot = static_cast<uint32_t>(handle);
    if (slot == 0)
      return nullptr;
    Chunk* chunk =
        chunks_[(slot - 1) / kChunkSize].load(std::memory_order_acquire);
    return chunk ? chunk->fast + (slot - 1) % kChunkSize : nullptr;
  }
  Entry* Locate(uint64_t handle) const {
    const uint32_t slot = static_cast<uint32_t>(handle);
    if (slot == 0)
      return nullptr;
    Chunk* chunk =
        chunks_[(slot - 1) / kChunkSize].load(std::memory_order_acquire);
    return chunk ? chunk->entries + (slot - 1) % kChunkSize : nullptr;
  }
  // Called with shard.mutex held. Stable slot IDs avoid per-resident heap
  // nodes.
  void LinkClock(Shard& shard, Entry& entry) {
    const uint32_t slot = static_cast<uint32_t>(entry.handle);
    if (shard.clock_head == 0) {
      entry.previous = entry.next = slot;
      shard.clock_head            = slot;
    } else {
      Entry& head    = *Locate(shard.clock_head);
      Entry& tail    = *Locate(head.previous);
      entry.previous = head.previous;
      entry.next     = shard.clock_head;
      tail.next      = slot;
      head.previous  = slot;
    }
    ++shard.clock_size;
  }
  void UnlinkClock(Shard& shard, Entry& entry) {
    if (entry.next == static_cast<uint32_t>(entry.handle)) {
      shard.clock_head = 0;
    } else {
      Locate(entry.previous)->next = entry.next;
      Locate(entry.next)->previous = entry.previous;
      if (shard.clock_head == static_cast<uint32_t>(entry.handle))
        shard.clock_head = entry.next;
    }
    entry.previous = entry.next = 0;
    --shard.clock_size;
  }
  void ReplaceClock(Shard& shard, Entry& cold, Entry& hot) {
    const uint32_t old_slot = static_cast<uint32_t>(cold.handle);
    const uint32_t new_slot = static_cast<uint32_t>(hot.handle);
    if (cold.next == old_slot) {
      hot.previous = hot.next = new_slot;
    } else {
      hot.previous                = cold.previous;
      hot.next                    = cold.next;
      Locate(cold.previous)->next = new_slot;
      Locate(cold.next)->previous = new_slot;
    }
    if (shard.clock_head == old_slot)
      shard.clock_head = new_slot;
    cold.previous = cold.next = 0;
  }
  static bool Matches(const Entry& entry, uint64_t handle) {
    return entry.alive && entry.handle == handle;
  }

  Entry* NewSlot(uint32_t& slot) {
    const uint64_t id = next_slot_.fetch_add(1, std::memory_order_relaxed);
    if (id >= UINT32_MAX)
      throw std::overflow_error("CLOCK metadata slots exhausted");
    slot                  = static_cast<uint32_t>(id + 1);
    const size_t chunk_id = id / kChunkSize;
    Chunk* chunk          = chunks_[chunk_id].load(std::memory_order_acquire);
    if (!chunk) {
      std::lock_guard<std::mutex> lock(directory_mutex_);
      chunk = chunks_[chunk_id].load(std::memory_order_relaxed);
      if (!chunk) {
        chunk = new Chunk;
        chunks_[chunk_id].store(chunk, std::memory_order_release);
      }
    }
    Entry* entry = chunk->entries + id % kChunkSize;
    entry->fast  = chunk->fast + id % kChunkSize;
    return entry;
  }

  void ValidateSize(uint64_t key, size_t size) const {
    if (fixed_ && (key == UINT64_MAX || ssd_->SlotCapacity(key + 1) != size))
      throw std::invalid_argument("CLOCK static row size/key mismatch");
  }

  uint64_t TryDram(size_t size) {
    uint64_t used = dram_bytes_.load(std::memory_order_relaxed);
    if (size > limit_ || used > limit_ - size)
      return kValueHandleNone;
    const uint64_t raw = dram_->Alloc(size);
    if (raw == kValueHandleNone)
      return raw;
    const size_t capacity = dram_->SlotCapacity(raw);
    while (capacity <= limit_ && used <= limit_ - capacity)
      if (dram_bytes_.compare_exchange_weak(
              used, used + capacity, std::memory_order_relaxed))
        return raw;
    dram_->Free(raw);
    return kValueHandleNone;
  }

  // Called with the shard lock. Only new/dead slots are locked in this order;
  // live-entry operations always release directory lookup locks first.
  Entry* Create(size_t shard_id,
                uint64_t key,
                bool keyed,
                size_t size,
                std::unique_lock<ValueMutex>& entry_lock) {
    Shard& shard = shards_[shard_id];
    uint32_t slot;
    Entry* entry;
    bool fresh = false;
    for (;;) {
      if (fresh || shard.free_slots.empty())
        entry = NewSlot(slot);
      else {
        slot = shard.free_slots.back();
        shard.free_slots.pop_back();
        entry = Locate(slot);
      }
      entry_lock = std::unique_lock<ValueMutex>(entry->mutex, std::try_to_lock);
      if (entry_lock)
        break;
      // A stale batch handle may still have this dead slot locked. Never wait
      // for a value lock while holding the CLOCK/key-directory lock.
      shard.free_slots.push_back(slot);
      fresh = true;
    }
    const uint64_t generation = (entry->handle >> 32) + 1;
    entry->handle             = (generation << 32) | slot;
    entry->key                = key;
    entry->keyed              = keyed;
    entry->size               = size;
    entry->shard              = shard_id;
    entry->backing            = kValueHandleNone;
    entry->dirty              = true;
    entry->initialized        = false;
    entry->fast->referenced   = false;
    entry->misses.store(0, std::memory_order_relaxed);
    entry->fast->heat      = 0;
    entry->fast->frequency = 0;
    entry->raw             = TryDram(size);
    entry->ssd             = entry->raw == kValueHandleNone;
    if (entry->ssd)
      entry->raw = fixed_ ? key + 1 : ssd_->Alloc(size);
    if (entry->raw == kValueHandleNone) {
      if (generation < UINT32_MAX)
        shard.free_slots.push_back(slot);
      return nullptr;
    }
    if (entry->ssd)
      entry->backing = entry->raw;
    entry->capacity = (entry->ssd ? ssd_ : dram_)->SlotCapacity(entry->raw);
    entry->direct   = entry->ssd ? nullptr : dram_->DirectPtr(entry->raw);
    bool linked     = false;
    try {
      if (!entry->ssd) {
        LinkClock(shard, *entry);
        linked = true;
      }
      if (keyed)
        shard.keys.emplace(key, entry->handle);
    } catch (...) {
      if (linked)
        UnlinkClock(shard, *entry);
      Release(*entry);
      if (generation < UINT32_MAX)
        shard.free_slots.push_back(slot);
      throw;
    }
    entry->alive = true;
    residency_.fetch_add(
        entry->ssd ? kSsdResident : 1, std::memory_order_relaxed);
    if (entry->backing != kValueHandleNone)
      backed_values_.fetch_add(1, std::memory_order_relaxed);
    return entry;
  }

  void Release(const Entry& entry) {
    if (entry.ssd)
      ssd_->Free(entry.raw);
    else {
      dram_->Free(entry.raw);
      dram_bytes_.fetch_sub(entry.capacity, std::memory_order_relaxed);
      if (entry.backing != kValueHandleNone)
        ssd_->Free(entry.backing);
    }
  }

  void FreeLocked(Entry& entry) {
    ReadPublication publication(*this, entry);
    Shard& shard = shards_[entry.shard];
    std::lock_guard<std::mutex> lock(shard.mutex);
    Release(entry);
    if (!entry.ssd)
      UnlinkClock(shard, entry);
    if (entry.keyed)
      shard.keys.erase(entry.key);
    entry.alive = false;
    residency_.fetch_sub(
        entry.ssd ? kSsdResident : 1, std::memory_order_relaxed);
    if (entry.backing != kValueHandleNone)
      backed_values_.fetch_sub(1, std::memory_order_relaxed);
    // Retire a slot permanently rather than wrap its generation (ABA).
    if ((entry.handle >> 32) < UINT32_MAX)
      shard.free_slots.push_back(static_cast<uint32_t>(entry.handle));
  }

  void WriteLocked(Entry& entry, const void* data, size_t size) {
    ReadPublication publication(*this, entry);
    if (size <= entry.capacity)
      (entry.ssd ? ssd_ : dram_)->Write(entry.raw, data, size);
    else {
      const uint64_t raw = ssd_->Alloc(size);
      if (raw == kValueHandleNone)
        throw std::runtime_error("CLOCK growth allocation failed");
      try {
        ssd_->Write(raw, data, size);
      } catch (...) {
        ssd_->Free(raw);
        throw;
      }
      std::lock_guard<std::mutex> lock(shards_[entry.shard].mutex);
      Release(entry);
      if (!entry.ssd) {
        UnlinkClock(shards_[entry.shard], entry);
        residency_.fetch_add(kSsdResident - 1, std::memory_order_relaxed);
      }
      if (entry.backing == kValueHandleNone)
        backed_values_.fetch_add(1, std::memory_order_relaxed);
      entry.raw      = raw;
      entry.backing  = raw;
      entry.direct   = nullptr;
      entry.capacity = ssd_->SlotCapacity(raw);
      entry.ssd      = true;
    }
    entry.dirty            = !entry.ssd;
    entry.size             = size;
    entry.fast->referenced = entry.initialized;
    entry.initialized      = true;
    entry.misses.store(0, std::memory_order_relaxed);
    ++entry.version;
  }

  size_t ReadLocked(Entry& entry, void* out, size_t capacity) {
    if (!entry.initialized || capacity == 0)
      return 0;
    const size_t bytes = std::min(capacity, entry.size);
    if (!entry.ssd) {
      Reader& reader = GetReader();
      reader.stats.hits.store(++reader.hit_sequence, std::memory_order_relaxed);
      if (frequency_admission_)
        RecordAccess(GetReader());
      Touch(*entry.fast);
      std::memcpy(out, entry.direct, bytes);
      return bytes;
    }
    ++GetReader().stats.misses;
    if (frequency_admission_)
      RecordAccess(GetReader());
    const size_t actual = ssd_->Read(entry.raw, out, bytes);
    RecordSsdDemand(entry);
    FinishRead(entry, out, actual);
    return actual;
  }

  void RecordSsdDemand(Entry& entry) {
    Touch(*entry.fast);
    uint32_t misses = entry.misses.load(std::memory_order_relaxed);
    while (misses < min_misses_) {
      if (entry.misses.compare_exchange_weak(
              misses, misses + 1, std::memory_order_relaxed)) {
        ++misses;
        break;
      }
    }
    if (misses < min_misses_)
      ++GetReader().stats.rejects;
  }

  void FinishRead(Entry& entry,
                  const void* data,
                  size_t size,
                  std::vector<Exchange>* exchanges            = nullptr,
                  const std::unordered_set<Entry*>* scheduled = nullptr) {
    if (entry.misses.load(std::memory_order_relaxed) < min_misses_ ||
        size != entry.size)
      return;
    if (async_exchange_)
      QueueExchange(entry, data, size);
    else
      Promote(entry, data, exchanges, scheduled);
  }

  void QueueExchange(const Entry& entry, const void* data, size_t size) {
    std::unique_lock<std::mutex> lock(exchange_mutex_, std::try_to_lock);
    if (!lock) {
      ++exchange_stats_.busy;
      return;
    }
    if (exchange_pending_.count(entry.handle)) {
      ++exchange_stats_.deduplicated;
      return;
    }
    if (exchange_stopping_ || exchange_pending_.size() >= queue_entry_limit_ ||
        size > queue_byte_limit_ - exchange_pending_bytes_) {
      ++exchange_stats_.dropped;
      return;
    }
    try {
      exchange_pending_.insert(entry.handle);
      try {
        exchange_queue_.push_back(
            {entry.handle,
             entry.version,
             std::string(static_cast<const char*>(data), size)});
      } catch (...) {
        exchange_pending_.erase(entry.handle);
        throw;
      }
      exchange_pending_bytes_ += size;
      exchange_peak_entries_ =
          std::max(exchange_peak_entries_, exchange_pending_.size());
      exchange_peak_bytes_ =
          std::max(exchange_peak_bytes_, exchange_pending_bytes_);
      ++exchange_stats_.enqueued;
    } catch (...) {
      ++exchange_stats_.failures;
      ++GetReader().stats.failures;
      return;
    }
    lock.unlock();
    exchange_ready_.notify_one();
  }

  void
  ProcessExchangeBatch(std::array<PendingExchange, 64>& jobs, size_t count) {
    Counters& counters    = GetReader().stats;
    const uint64_t before = counters.failures.load(std::memory_order_relaxed);
    std::vector<Exchange> exchanges;
    std::unordered_set<Entry*> scheduled;
    try {
      exchanges.reserve(count);
      scheduled.reserve(count * 2);
      for (size_t i = 0; i < count; ++i) {
        const auto& job = jobs[i];
        Entry* entry    = Locate(job.handle);
        if (!entry) {
          ++exchange_stats_.stale;
          continue;
        }
        if (scheduled.count(entry)) {
          ++exchange_stats_.busy;
          continue;
        }
        // Wait for the enqueuing reader only while no other value is locked.
        // Later jobs must not form a lock cycle with a concurrent BatchRead.
        std::unique_lock<ValueMutex> lock(entry->mutex, std::defer_lock);
        if (exchanges.empty())
          lock.lock();
        else if (!lock.try_lock()) {
          ++exchange_stats_.busy;
          continue;
        }
        if (!Matches(*entry, job.handle) || !entry->initialized ||
            !entry->ssd || entry->version != job.version ||
            entry->size != job.data.size()) {
          ++exchange_stats_.stale;
          continue;
        }
        const size_t previous = exchanges.size();
        // The request already counted this miss; only admission runs here.
        Promote(*entry, job.data.data(), &exchanges, &scheduled);
        if (exchanges.size() != previous) {
          exchanges.back().hot_lock = std::move(lock);
          scheduled.insert(entry);
          scheduled.insert(exchanges.back().cold);
        }
      }
      FlushExchanges(exchanges);
    } catch (...) {
      size_t failed = 0;
      for (const auto& exchange : exchanges)
        if (exchange.hot->ssd)
          ++failed;
      counters.failures.fetch_add(
          std::max<size_t>(1, failed), std::memory_order_relaxed);
    }
    for (auto& exchange : exchanges) {
      if (!exchange.allocated)
        continue;
      try {
        ssd_->Free(exchange.dest);
      } catch (...) {
        ++counters.failures;
      }
    }
    exchange_stats_.failures.fetch_add(
        counters.failures.load(std::memory_order_relaxed) - before,
        std::memory_order_relaxed);
  }

  void RunExchangeWorker() {
    for (;;) {
      std::array<PendingExchange, 64> jobs;
      size_t count = 0;
      try {
        {
          std::unique_lock<std::mutex> lock(exchange_mutex_);
          exchange_ready_.wait(lock, [this] {
            return exchange_stopping_ || !exchange_queue_.empty();
          });
          if (exchange_queue_.empty() && exchange_stopping_)
            return;
          count = std::min(jobs.size(), exchange_queue_.size());
          for (size_t i = 0; i < count; ++i) {
            jobs[i] = std::move(exchange_queue_.front());
            exchange_queue_.pop_front();
          }
          exchange_inflight_ += count;
        }
        ProcessExchangeBatch(jobs, count);
      } catch (...) {
        // Promotion is best-effort, but a worker failure must remain visible.
        ++exchange_stats_.failures;
        try {
          ++GetReader().stats.failures;
        } catch (...) {
          // The independent queue counter also covers reader allocation
          // failure.
        }
      }
      // ProcessExchangeBatch releases every value lock before queue
      // bookkeeping.
      std::lock_guard<std::mutex> lock(exchange_mutex_);
      for (size_t i = 0; i < count; ++i) {
        const size_t bytes = jobs[i].data.size();
        std::string{}.swap(jobs[i].data);
        exchange_pending_.erase(jobs[i].handle);
        exchange_pending_bytes_ -= bytes;
      }
      exchange_inflight_ -= count;
      exchange_stats_.completed.fetch_add(count, std::memory_order_relaxed);
    }
  }

  void Promote(Entry& hot,
               const void* data,
               std::vector<Exchange>* exchanges            = nullptr,
               const std::unordered_set<Entry*>* scheduled = nullptr) {
    Shard& shard = shards_[hot.shard];
    try {
      const uint64_t free_dram = TryDram(hot.size);
      if (free_dram != kValueHandleNone) {
        ReadPublication publication(*this, hot);
        std::lock_guard<std::mutex> lock(shard.mutex);
        LinkClock(shard, hot);
        dram_->Write(free_dram, data, hot.size);
        hot.direct   = dram_->DirectPtr(free_dram);
        hot.raw      = free_dram;
        hot.capacity = dram_->SlotCapacity(free_dram);
        hot.ssd      = false;
        residency_.fetch_sub(kSsdResident - 1, std::memory_order_relaxed);
        hot.fast->referenced = true;
        hot.misses.store(0, std::memory_order_relaxed);
        ++GetReader().stats.promotions;
        ReleasePromotedBacking(hot);
        return;
      }
      std::unique_lock<std::mutex> shard_lock(shard.mutex);
      // ponytail: bounded, shard-local CLOCK. Add cross-shard balancing only
      // if traces show usable victims concentrated in other shards.
      const size_t scans   = std::min<size_t>(64, size_t(shard.clock_size) * 2);
      Entry* victim        = nullptr;
      unsigned victim_heat = 0;
      bool victim_writeback = false;
      const uint32_t scan_epoch =
          cost_aware_ && frequency_admission_
              ? heat_epoch_.load(std::memory_order_relaxed) & kHeatEpochMask
              : 0;
      std::unique_lock<ValueMutex> victim_lock;
      for (size_t i = 0; i < scans; ++i) {
        Entry& cold      = *Locate(shard.clock_head);
        shard.clock_head = cold.next;
        if (&cold == victim || (scheduled && scheduled->count(&cold)))
          continue;
        std::unique_lock<ValueMutex> cold_lock(cold.mutex, std::try_to_lock);
        if (!cold_lock || !cold.initialized || cold.capacity < hot.size)
          continue;
        const bool writeback = cold.dirty || cold.backing == kValueHandleNone;
        unsigned cold_heat   = 0;
        if (!frequency_admission_) {
          if (cold.fast->referenced) {
            // Cost lookahead must not consume another resident's second chance.
            if (!victim) {
              cold.fast->referenced = false;
              cold.fast->heat.store(
                  cold.fast->heat.load(std::memory_order_relaxed) / 2,
                  std::memory_order_relaxed);
            }
            continue;
          }
          cold_heat = cold.fast->heat.load(std::memory_order_relaxed);
          if (cold_heat >= hot.fast->heat.load(std::memory_order_relaxed)) {
            if (!victim)
              cold.fast->heat.store(cold_heat / 2, std::memory_order_relaxed);
            continue;
          }
        } else {
          if (victim ? cold.fast->referenced.load(std::memory_order_relaxed)
                     : cold.fast->referenced.exchange(
                           false, std::memory_order_relaxed))
            continue;
          // Age both tiers in the same access window. Failed admission scans
          // must not erase a resident's history or preserve stale SSD heat.
          const uint32_t epoch =
              cost_aware_ ? scan_epoch
                          : heat_epoch_.load(std::memory_order_relaxed) &
                                kHeatEpochMask;
          cold_heat = HeatAt(
              cold.fast->frequency.load(std::memory_order_relaxed), epoch);
          const unsigned hot_heat = HeatAt(
              hot.fast->frequency.load(std::memory_order_relaxed), epoch);
          // Require a clear frequency advantage before paying for an exchange.
          // A threshold above 255 waits for aging rather than admitting a tie.
          if (hot_heat < cold_heat + std::max(1U, cold_heat / 4))
            continue;
        }
        if (cost_aware_) {
          // Prefer the coldest eligible resident; write cost breaks heat ties.
          if (victim &&
              (cold_heat > victim_heat ||
               (cold_heat == victim_heat && (writeback || !victim_writeback))))
            continue;
          victim_heat      = cold_heat;
          victim_writeback = writeback;
        }
        victim      = &cold;
        victim_lock = std::move(cold_lock);
        if (!cost_aware_ || (victim_heat == 0 && !victim_writeback))
          break;
      }
      if (!victim)
        return;
      Entry& cold = *victim;
      // Continue after the chosen victim, not the end of the lookahead scan.
      // Otherwise a full circle repeatedly gives the same slots priority.
      shard.clock_head = cold.next;
      // Only the selected value locks survive I/O. The retained victim never
      // crosses threads and is skipped if the bounded scan revisits it.
      shard_lock.unlock();
      uint64_t dest        = cold.backing;
      const bool writeback = cold.dirty || dest == kValueHandleNone;
      const bool allocated =
          writeback && !fixed_ &&
          (dest == kValueHandleNone || ssd_->SlotCapacity(dest) < cold.size);
      if (writeback) {
        if (fixed_)
          dest = cold.key + 1;
        else if (allocated)
          dest = ssd_->Alloc(cold.size);
        if (dest == kValueHandleNone) {
          ++GetReader().stats.failures;
          return;
        }
      }
      Exchange exchange{
          &hot,
          &cold,
          data,
          dest,
          allocated,
          writeback,
          std::move(victim_lock)};
      if (exchanges) {
        // Both foreground and worker batches reserve a slot per candidate.
        exchanges->push_back(std::move(exchange));
        return;
      }
      try {
        if (writeback)
          ssd_->Write(dest, cold.direct, cold.size);
        CommitExchange(exchange);
      } catch (...) {
        if (exchange.allocated)
          ssd_->Free(dest);
        throw;
      }
    } catch (const std::exception&) {
      ++GetReader().stats.failures;
    }
  }

  void FlushExchanges(std::vector<Exchange>& exchanges) {
    std::vector<uint64_t> handles;
    std::vector<WriteSpec> specs;
    for (const auto& exchange : exchanges)
      if (exchange.writeback) {
        handles.push_back(exchange.dest);
        specs.push_back({exchange.cold->direct, exchange.cold->size});
      }
    if (!handles.empty())
      ssd_->BatchWrite(handles, specs);
    for (auto& exchange : exchanges)
      CommitExchange(exchange);
  }

  void CommitExchange(Exchange& exchange) {
    Entry& hot                = *exchange.hot;
    Entry& cold               = *exchange.cold;
    const size_t ssd_capacity = ssd_->SlotCapacity(exchange.dest);
    if (exchange.writeback) {
      if (exchange.allocated && cold.backing != kValueHandleNone)
        ssd_->Free(cold.backing);
      if (cold.backing == kValueHandleNone)
        backed_values_.fetch_add(1, std::memory_order_relaxed);
      cold.backing       = exchange.dest;
      exchange.allocated = false;
      cold.dirty         = false;
      ++GetReader().stats.writebacks;
    } else {
      ++GetReader().stats.clean_evictions;
    }
    ReadPublication hot_publication(*this, hot);
    ReadPublication cold_publication(*this, cold);
    std::lock_guard<std::mutex> lock(shards_[hot.shard].mutex);
    const uint64_t raw    = cold.raw;
    const size_t capacity = cold.capacity;
    dram_->Write(raw, exchange.data, hot.size);
    cold.raw             = exchange.dest;
    cold.capacity        = ssd_capacity;
    cold.ssd             = true;
    hot.direct           = cold.direct;
    cold.direct          = nullptr;
    hot.raw              = raw;
    hot.capacity         = capacity;
    hot.ssd              = false;
    hot.fast->referenced = true;
    // Cost ranking must not bypass the per-residency readmission gate.
    cold.misses.store(0, std::memory_order_relaxed);
    hot.misses.store(0, std::memory_order_relaxed);
    ReplaceClock(shards_[hot.shard], cold, hot);
    ++GetReader().stats.demotions;
    ++GetReader().stats.promotions;
    ReleasePromotedBacking(hot);
  }

  void ReleasePromotedBacking(Entry& hot) {
    // The new DRAM copy is authoritative before the SSD slot can be reused.
    // Keeping only SSD-resident values on disk reduces scattered cold reads,
    // at the cost of writing every value that is later evicted from DRAM.
    if (!retain_backing_ && hot.backing != kValueHandleNone) {
      ssd_->Free(hot.backing);
      hot.backing = kValueHandleNone;
      backed_values_.fetch_sub(1, std::memory_order_relaxed);
    }
  }

  DramValueStore* dram_;
  ValueStore* ssd_;
  const uint64_t limit_;
  std::vector<Shard> shards_;
  const uint32_t min_misses_;
  const bool fixed_;
  const bool retain_backing_;
  const bool frequency_admission_;
  const bool cost_aware_;
  const bool async_exchange_;
  const size_t queue_entry_limit_, queue_byte_limit_;
  // Each half fits because no more than UINT32_MAX metadata slots exist.
  static constexpr uint64_t kSsdResident = 1ULL << 32;
  std::atomic<uint64_t> residency_{0}, backed_values_{0};
  mutable std::mutex exchange_mutex_;
  std::condition_variable exchange_ready_;
  std::deque<PendingExchange> exchange_queue_;
  std::unordered_set<uint64_t> exchange_pending_;
  size_t exchange_pending_bytes_ = 0, exchange_inflight_ = 0;
  size_t exchange_peak_entries_ = 0, exchange_peak_bytes_ = 0;
  bool exchange_stopping_ = false;
  ExchangeCounters exchange_stats_;
  std::thread exchange_worker_;
  std::unique_ptr<std::atomic<Chunk*>[]> chunks_;
  std::mutex directory_mutex_;
  std::atomic<uint64_t> next_slot_{0}, allocation_shard_{0}, dram_bytes_{0};
  // Stale handles skipped by BatchWrite (slot never allocated, or released
  // between Locate and the entry lock). Observability only; writes stay
  // best-effort like the single-handle Write path.
  std::atomic<uint64_t> batch_write_stale_skips_{0};
  inline static std::atomic<uint64_t> next_instance_{1};
  const uint64_t instance_ = next_instance_.fetch_add(1);
  mutable std::atomic<uint64_t> heat_accesses_{0}, next_heat_epoch_{1024};
  mutable std::atomic<uint32_t> heat_epoch_{0};
  std::shared_ptr<ReaderRegistry> registry_ =
      std::make_shared<ReaderRegistry>();
};
