#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include "base/base.h"
#include "memory/allocators/persist_loop_slab_allocator.h"
#include "memory/allocators/r2_slab_allocator.h"
#include "storage/kv_engine/base_kv.h"
#include "storage/value_store/dram_value_store.h"

namespace {

// DramValueStore owns a ThreadSafeDelayedRecycle whose per-thread queues live
// in worker thread TLS. Destroying the store while workers are alive must
// drain those queues before the allocator goes away, and a new store reusing
// the same addresses must not be matched against the old TLS entries.
TEST(MemoryTlsLifecycleTest, WorkerRecyclerEntriesSurviveStoreDestruction) {
  constexpr int kThreads = 8;
  constexpr int kRounds  = 20;

  struct Control {
    std::mutex mu;
    std::condition_variable cv;
    DramValueStore* store = nullptr;
    int generation        = 0;
    int completed         = 0;
    bool stop             = false;
  };

  for (const char* allocator_type : {"R2_SLAB", "PERSIST_LOOP_SLAB"}) {
    SCOPED_TRACE(allocator_type);
    Control control;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&]() {
        int seen_generation = 0;
        for (;;) {
          DramValueStore* store = nullptr;
          int generation        = 0;
          {
            std::unique_lock<std::mutex> lock(control.mu);
            control.cv.wait(lock, [&]() {
              return control.stop || control.generation != seen_generation;
            });
            if (control.stop) {
              return;
            }
            store      = control.store;
            generation = control.generation;
          }
          seen_generation = generation;

          char payload[64];
          std::memset(payload, static_cast<char>(generation), sizeof(payload));
          const uint64_t handle =
              store->AllocAndWrite(payload, sizeof(payload));
          if (handle == kValueHandleNone) {
            failures.fetch_add(1, std::memory_order_relaxed);
          } else {
            char out[sizeof(payload)] = {};
            const size_t bytes        = store->Read(handle, out, sizeof(out));
            if (bytes != sizeof(payload) ||
                std::memcmp(out, payload, sizeof(payload)) != 0) {
              failures.fetch_add(1, std::memory_order_relaxed);
            }
            // Retire leaves a pending pointer in this thread's recycler queue
            // until the store is destroyed or this thread recycles again.
            store->Retire(handle);
          }

          {
            std::lock_guard<std::mutex> lock(control.mu);
            ++control.completed;
            control.cv.notify_all();
          }
        }
      });
    }

    for (int round = 0; round < kRounds; ++round) {
      const std::string path =
          "/tmp/recstore-tls-lifecycle-" + std::to_string(getpid()) + "/" +
          allocator_type + "-" + std::to_string(round);
      BaseKVConfig config;
      config.json_config_ = {
          {"value",
           {{"type", "DRAM_VALUE_STORE"},
            {"path", path},
            {"dram_allocator",
             {{"type", allocator_type}, {"capacity_bytes", 8ULL << 20}}}}}};
      auto store = std::make_unique<DramValueStore>(config);
      {
        std::lock_guard<std::mutex> lock(control.mu);
        control.store     = store.get();
        control.completed = 0;
        control.generation++;
        control.cv.notify_all();
      }
      {
        std::unique_lock<std::mutex> lock(control.mu);
        control.cv.wait(lock, [&]() { return control.completed == kThreads; });
        control.store = nullptr;
      }
      store.reset();
    }

    {
      std::lock_guard<std::mutex> lock(control.mu);
      control.stop = true;
      control.cv.notify_all();
    }
    for (auto& worker : workers) {
      worker.join();
    }
    EXPECT_EQ(failures.load(), 0);
  }
}

} // namespace
