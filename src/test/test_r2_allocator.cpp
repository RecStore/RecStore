#include <jemalloc/jemalloc.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "base/base.h"
#include "memory/allocators/r2/allocator_master.hh"
#include "memory/allocators/r2_slab_allocator.h"

namespace {

TEST(R2AllocatorTest, AllocationSizeAndFreeUseConfiguredJemallocPrefix) {
  // jemalloc is included first to exercise the public aliases' include order.
  std::vector<char> backing(16ULL << 20);
  r2::AllocatorMaster master;
  master.init(backing.data(), backing.size());
  auto* allocator = master.get_thread_allocator();
  ASSERT_NE(allocator, nullptr);
  void* allocation = allocator->alloc(128);
  ASSERT_NE(allocation, nullptr);
  EXPECT_TRUE(master.within_range(allocation));
  EXPECT_GE(je_malloc_usable_size(allocation), 128U);
  allocator->dealloc(allocation);
}

TEST(R2AllocatorTest, SmallConcurrentAllocationsFitInTightBackingMemory) {
  constexpr int kThreads   = 16;
  constexpr int kIters     = 10000;
  constexpr int kAllocSize = 128;
  constexpr uint64_t kRequestedBytes =
      static_cast<uint64_t>(kThreads) * kIters * kAllocSize;
  constexpr uint64_t kBackingBytes = kRequestedBytes * 3 / 2;

  std::vector<char> backing(kBackingBytes);
  r2::AllocatorMaster master;
  master.init(backing.data(), backing.size());

  std::atomic<uint64_t> failed_allocations{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&]() {
      r2::Allocator* allocator = master.get_thread_allocator();
      if (!allocator) {
        failed_allocations.fetch_add(kIters, std::memory_order_relaxed);
        return;
      }
      for (int i = 0; i < kIters; ++i) {
        if (!allocator->alloc(kAllocSize)) {
          failed_allocations.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  for (auto& worker : workers) {
    worker.join();
  }

  EXPECT_EQ(failed_allocations.load(), 0);
  EXPECT_LE(master.total_managed_mem() - master.memory_usblae(), kBackingBytes);
}

TEST(R2AllocatorTest, WorkerTlsAllocatorsDetachedOnMasterDestruction) {
  constexpr int kThreads = 8;
  constexpr int kRounds  = 20;
  alignas(r2::AllocatorMaster) unsigned char
      master_storage[sizeof(r2::AllocatorMaster)];
  std::vector<char> backing(8ULL << 20);

  struct Control {
    std::mutex mu;
    std::condition_variable cv;
    r2::AllocatorMaster* master = nullptr;
    int generation              = 0;
    int completed               = 0;
    bool stop                   = false;
  };
  Control control;
  std::atomic<int> failures{0};

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&]() {
      int seen_generation = 0;
      for (;;) {
        r2::AllocatorMaster* master = nullptr;
        int generation              = 0;
        {
          std::unique_lock<std::mutex> lock(control.mu);
          control.cv.wait(lock, [&]() {
            return control.stop || control.generation != seen_generation;
          });
          if (control.stop) {
            return;
          }
          master     = control.master;
          generation = control.generation;
        }
        seen_generation = generation;

        r2::Allocator* allocator = master->get_thread_allocator();
        if (!allocator) {
          failures.fetch_add(1, std::memory_order_relaxed);
        } else {
          for (int i = 0; i < 4; ++i) {
            void* ptr = allocator->alloc(128);
            if (!ptr || !master->within_range(ptr)) {
              failures.fetch_add(1, std::memory_order_relaxed);
            }
            allocator->dealloc(ptr);
          }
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
    auto* master = new (master_storage) r2::AllocatorMaster();
    master->init(backing.data(), backing.size());
    {
      std::lock_guard<std::mutex> lock(control.mu);
      control.master    = master;
      control.completed = 0;
      control.generation++;
      control.cv.notify_all();
    }
    {
      std::unique_lock<std::mutex> lock(control.mu);
      control.cv.wait(lock, [&]() { return control.completed == kThreads; });
      control.master = nullptr;
    }
    master->~AllocatorMaster();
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

} // namespace
