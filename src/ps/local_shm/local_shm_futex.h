#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#endif

namespace recstore {

constexpr int kLocalShmSpinIterations = 128;

inline void CpuPause() {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

int FutexWait(std::atomic<uint32_t>* addr,
              uint32_t expected,
              const struct timespec* timeout);

int FutexWake(std::atomic<uint32_t>* addr, int count);

inline int FutexWakeOne(std::atomic<uint32_t>* addr) {
  return FutexWake(addr, 1);
}

inline int FutexWakeAll(std::atomic<uint32_t>* addr) {
  return FutexWake(addr, 1 << 30);
}

// Wake only when at least one waiter is registered. Both publisher (store value
// -> seq_cst fence -> load waiters) and waiter (fetch_add waiters seq_cst ->
// re-check value) must participate so no wakeup can be lost.
inline void FutexWakeIfWaiters(std::atomic<uint32_t>* addr,
                               std::atomic<uint32_t>* waiters,
                               int count = 1) {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (waiters->load(std::memory_order_seq_cst) > 0) {
    FutexWake(addr, count);
  }
}

bool FutexWaitUntilValueChange(std::atomic<uint32_t>* addr,
                               uint32_t expected,
                               std::chrono::milliseconds timeout);

} // namespace recstore
