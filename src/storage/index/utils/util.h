#pragma once

#include <stdint.h>

#define CAS(_p, _u, _v)                                                        \
  (__atomic_compare_exchange_n(                                                \
      _p, _u, _v, false, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE))

// Store fence for the lock-free bucket update protocols (see CCEH).
inline void mfence(void) { asm volatile("mfence" ::: "memory"); }
