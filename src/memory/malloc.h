#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/base.h"
#include "epoch_manager.h"

namespace base {
class MallocApi {
public:
  virtual char* New(int memory_size)                                      = 0;
  virtual bool Free(void* memory_data)                                    = 0;
  virtual void GetMallocsAppend(std::vector<char*>* mallocs_data) const   = 0;
  virtual void GetMallocsAppend(std::vector<int64>* mallocs_offset) const = 0;
  virtual void Initialize()                                               = 0;
  virtual char* GetMallocData(int64 offset) const                         = 0;
  virtual int GetMallocSize(int64 offset) const                           = 0;
  virtual int64 GetMallocOffset(const char* data) const                   = 0;
  virtual int GetMallocSize(const char* data) const                       = 0;
  virtual int64 DataBaseOffset() const { return 0; }
  virtual char* BackingData() const { return nullptr; }
  virtual int64 BackingSize() const { return 0; }
  virtual std::string GetInfo() const { return ""; }
  // Return the allocated prefix. Every slot remains independently freeable.
  virtual size_t NewBatch(int bytes, size_t count, char** out) {
    for (size_t i = 0; i < count; ++i) {
      out[i] = New(bytes);
      if (!out[i])
        return i;
    }
    return count;
  }
  virtual ~MallocApi() {}
  virtual uint64_t total_malloc() const                = 0;
  virtual bool Healthy() const                         = 0;
  virtual void AddMallocs4Recovery(int64_t shm_offset) = 0;

protected:
  MallocApi() {}

private:
  DISALLOW_COPY_AND_ASSIGN(MallocApi);
};

class ShmBaseRecycle {
public:
  virtual void Recycle(void* ptr) = 0;
  virtual ~ShmBaseRecycle() {}
};

class DirectRecycle : public ShmBaseRecycle {
public:
  explicit DirectRecycle(MallocApi* malloc) : malloc_(malloc) {}
  void Recycle(void* ptr) override { malloc_->Free(ptr); }

private:
  MallocApi* malloc_;
};

class DelayedRecycle : public ShmBaseRecycle {
public:
  explicit DelayedRecycle(MallocApi* malloc)
      : malloc_(malloc), delay_ts_(1000000) {}
  DelayedRecycle(MallocApi* malloc, int64 delay_ts)
      : malloc_(malloc), delay_ts_(delay_ts) {}
  ~DelayedRecycle() { Clear(); }
  void Recycle(void* ptr) override {
    char* data = reinterpret_cast<char*>(ptr);
    if (ptr) {
      recycle_ptr_.push(std::make_pair(base::GetTimestamp(), data));
    }
    int64 recyle_ts = base::GetTimestamp() - delay_ts_;
    while (recycle_ptr_.size() && recycle_ptr_.front().first < recyle_ts) {
      CHECK(malloc_->Free(recycle_ptr_.front().second))
          << recycle_ptr_.front().second;
      recycle_ptr_.pop();
    }
  }
  void Clear() {
    while (recycle_ptr_.size()) {
      CHECK(malloc_->Free(recycle_ptr_.front().second));
      recycle_ptr_.pop();
    }
  }
  int64 GetPendingNum() const { return recycle_ptr_.size(); }

  void SetDelayTs(int delay_ts) { delay_ts_ = delay_ts; }

private:
  std::queue<std::pair<int64, char*>> recycle_ptr_;
  MallocApi* malloc_;
  int64 delay_ts_;
};

class ThreadSafeDelayedRecycle : public ShmBaseRecycle {
private:
  struct ThreadRecycle {
    ~ThreadRecycle() { DCHECK(recycle_ptr_.empty()); }

    void RecycleLocked(MallocApi* malloc, void* ptr, int64 delay_ts) {
      char* data = reinterpret_cast<char*>(ptr);
      if (ptr) {
        recycle_ptr_.push(std::make_pair(base::GetTimestamp(), data));
      }
      int64 recycle_ts = base::GetTimestamp() - delay_ts;
      while (!recycle_ptr_.empty() && recycle_ptr_.front().first < recycle_ts) {
        CHECK(malloc->Free(recycle_ptr_.front().second))
            << recycle_ptr_.front().second;
        recycle_ptr_.pop();
      }
    }

    void DrainLocked(MallocApi* malloc) {
      while (!recycle_ptr_.empty()) {
        CHECK(malloc->Free(recycle_ptr_.front().second))
            << recycle_ptr_.front().second;
        recycle_ptr_.pop();
      }
    }

    std::mutex mu;
    std::queue<std::pair<int64, char*>> recycle_ptr_;
    int64 delay_ts = 1000000;
  };

  struct SharedState {
    explicit SharedState(MallocApi* malloc) : malloc(malloc) {}
    MallocApi* malloc;
    std::atomic<bool> alive{true};
    std::mutex mu;
    std::vector<std::shared_ptr<ThreadRecycle>> entries;
  };

  // Owned by each thread's TLS map and referenced by SharedState so the
  // recycler owner can reach and drain every thread's pending queue.
  struct TlsEntry {
    ~TlsEntry() {
      if (!state || !recycler) {
        return;
      }
      std::lock_guard<std::mutex> state_lock(state->mu);
      if (!state->alive.load(std::memory_order_acquire)) {
        return;
      }
      auto& entries = state->entries;
      entries.erase(
          std::remove(entries.begin(), entries.end(), recycler), entries.end());
      std::lock_guard<std::mutex> recycler_lock(recycler->mu);
      recycler->DrainLocked(state->malloc);
    }

    std::shared_ptr<SharedState> state;
    std::shared_ptr<ThreadRecycle> recycler;
  };

  using TlsMap = std::unordered_map<uint64_t, std::unique_ptr<TlsEntry>>;

  static uint64_t NextInstanceId() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
  }

  static TlsMap& LocalRecyclers() {
    thread_local TlsMap recyclers;
    return recyclers;
  }

public:
  explicit ThreadSafeDelayedRecycle(MallocApi* malloc)
      : ThreadSafeDelayedRecycle(malloc, 1000000) {}
  ThreadSafeDelayedRecycle(MallocApi* malloc, int64 delay_ts)
      : state_(std::make_shared<SharedState>(malloc)),
        instance_id_(NextInstanceId()),
        delay_ts_(delay_ts) {}
  ~ThreadSafeDelayedRecycle() override {
    std::vector<std::shared_ptr<ThreadRecycle>> entries;
    {
      std::lock_guard<std::mutex> state_lock(state_->mu);
      state_->alive.store(false, std::memory_order_release);
      entries.swap(state_->entries);
    }
    for (auto& entry : entries) {
      std::lock_guard<std::mutex> recycler_lock(entry->mu);
      entry->DrainLocked(state_->malloc);
    }
    state_->malloc = nullptr;
  }

  void Recycle(void* ptr) override {
    ThreadRecycle* recycler = LocalRecycle();
    if (!recycler) {
      return;
    }
    std::lock_guard<std::mutex> g(recycler->mu);
    if (!state_->alive.load(std::memory_order_acquire)) {
      return;
    }
    recycler->RecycleLocked(state_->malloc, ptr, recycler->delay_ts);
  }

  int64 GetPendingNum() const {
    auto& recyclers = LocalRecyclers();
    auto it         = recyclers.find(instance_id_);
    if (it == recyclers.end()) {
      return 0;
    }
    auto& entry = it->second;
    std::lock_guard<std::mutex> g(entry->recycler->mu);
    if (!entry->state->alive.load(std::memory_order_acquire)) {
      return 0;
    }
    return entry->recycler->recycle_ptr_.size();
  }

  void SetDelayTs(int delay_ts) {
    delay_ts_.store(delay_ts, std::memory_order_relaxed);
    auto& recyclers = LocalRecyclers();
    auto it         = recyclers.find(instance_id_);
    if (it == recyclers.end()) {
      return;
    }
    auto& entry = it->second;
    std::lock_guard<std::mutex> g(entry->recycler->mu);
    if (entry->state->alive.load(std::memory_order_acquire)) {
      entry->recycler->delay_ts = delay_ts;
    }
  }

private:
  ThreadRecycle* LocalRecycle() const {
    auto& recyclers = LocalRecyclers();
    auto it         = recyclers.find(instance_id_);
    if (it != recyclers.end()) {
      return it->second->recycler.get();
    }
    for (auto entry = recyclers.begin(); entry != recyclers.end();) {
      if (!entry->second->state->alive.load(std::memory_order_acquire)) {
        entry = recyclers.erase(entry);
      } else {
        ++entry;
      }
    }
    auto recycler      = std::make_shared<ThreadRecycle>();
    recycler->delay_ts = delay_ts_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> state_lock(state_->mu);
    if (!state_->alive.load(std::memory_order_acquire)) {
      return nullptr;
    }
    state_->entries.push_back(recycler);
    auto entry      = std::make_unique<TlsEntry>();
    entry->state    = state_;
    entry->recycler = recycler;
    recyclers.emplace(instance_id_, std::move(entry));
    return recycler.get();
  }

  std::shared_ptr<SharedState> state_;
  uint64_t instance_id_;
  std::atomic<int64> delay_ts_;
};

class StdDelayedRecycle : public ShmBaseRecycle {
public:
  explicit StdDelayedRecycle() : delay_ts_(1000000) {}
  StdDelayedRecycle(int64 delay_ts) : delay_ts_(delay_ts) {}
  ~StdDelayedRecycle() { Clear(); }
  void Recycle(void* ptr) override {
    char* data = reinterpret_cast<char*>(ptr);
    if (ptr) {
      recycle_ptr_.push(std::make_pair(base::GetTimestamp(), data));
    }
    int64 recyle_ts = base::GetTimestamp() - delay_ts_;
    while (recycle_ptr_.size() && recycle_ptr_.front().first < recyle_ts) {
      delete recycle_ptr_.front().second;
      recycle_ptr_.pop();
    }
  }
  void Clear() {
    while (recycle_ptr_.size()) {
      delete recycle_ptr_.front().second;
      recycle_ptr_.pop();
    }
  }
  int64 GetPendingNum() const { return recycle_ptr_.size(); }

  void SetDelayTs(int delay_ts) { delay_ts_ = delay_ts; }

private:
  std::queue<std::pair<int64, char*>> recycle_ptr_;
  int64 delay_ts_;
};

class ShmEpochRecycle : public ShmBaseRecycle {
public:
  explicit ShmEpochRecycle(MallocApi* malloc) : malloc_(malloc) {
    epoch_manager_ = epoch::EpochManager::GetInstance();
  }
  ~ShmEpochRecycle() { Clear(); }
  void Recycle(void* ptr) {
    recycled_count++;
    epoch::Epoch removal_epoch = epoch_manager_->GetCurrentEpoch();
    char* data                 = reinterpret_cast<char*>(ptr);
    if (ptr) {
      recycle_ptr_.push(std::make_pair(removal_epoch, data));
    }

    if (recycled_count % 1000 == 0)
      epoch_manager_->BumpCurrentEpoch();
    while (recycle_ptr_.size() &&
           epoch_manager_->IsSafeToReclaim(recycle_ptr_.front().first)) {
      CHECK(malloc_->Free(recycle_ptr_.front().second))
          << recycle_ptr_.front().second;
      recycle_ptr_.pop();
    }
  }
  void Clear() {
    while (recycle_ptr_.size()) {
      CHECK(malloc_->Free(recycle_ptr_.front().second));
      recycle_ptr_.pop();
    }
  }
  int64 GetPendingNum() const { return recycle_ptr_.size(); }

private:
  MallocApi* malloc_;
  epoch::EpochManager* epoch_manager_;
  std::queue<std::pair<epoch::Epoch, char*>> recycle_ptr_;
  int64_t recycled_count = 0;
};

} // namespace base
