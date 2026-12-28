#include <gtest/gtest.h>

#include <limits>

#include "ps/local_shm/local_shm_queue.h"

namespace recstore {
namespace {

TEST(LocalShmQueueTest, RoundTripAndWrapAround) {
  constexpr uint32_t kCapacity = 4;
  LocalShmQueueHeader header{};
  LocalShmQueueCell cells[kCapacity]{};
  LocalShmQueueInitialize(&header, cells, kCapacity);

  for (uint32_t i = 0; i < kCapacity; ++i) {
    EXPECT_TRUE(LocalShmQueueEnqueue(&header, cells, 100 + i));
  }
  EXPECT_FALSE(LocalShmQueueEnqueue(&header, cells, 999));

  for (uint32_t i = 0; i < kCapacity; ++i) {
    uint32_t value = 0;
    ASSERT_TRUE(LocalShmQueueDequeue(&header, cells, &value));
    EXPECT_EQ(value, 100 + i);
  }
  uint32_t value = 0;
  EXPECT_FALSE(LocalShmQueueDequeue(&header, cells, &value));

  for (uint32_t i = 0; i < kCapacity; ++i) {
    EXPECT_TRUE(LocalShmQueueEnqueue(&header, cells, 200 + i));
  }
  for (uint32_t i = 0; i < kCapacity; ++i) {
    ASSERT_TRUE(LocalShmQueueDequeue(&header, cells, &value));
    EXPECT_EQ(value, 200 + i);
  }
}

TEST(LocalShmQueueTest, Uint32PositionWrapAround) {
  constexpr uint32_t kCapacity = 4;
  constexpr uint32_t kStartPos = std::numeric_limits<uint32_t>::max() - 1;
  LocalShmQueueHeader header{};
  LocalShmQueueCell cells[kCapacity]{};
  LocalShmQueueInitialize(&header, cells, kCapacity);
  header.enqueue_pos.store(kStartPos, std::memory_order_relaxed);
  header.dequeue_pos.store(kStartPos, std::memory_order_relaxed);
  for (uint32_t i = 0; i < kCapacity; ++i) {
    const uint32_t seq = kStartPos + i;
    cells[seq % kCapacity].sequence.store(seq, std::memory_order_relaxed);
  }

  for (uint32_t i = 0; i < kCapacity; ++i) {
    ASSERT_TRUE(LocalShmQueueEnqueue(&header, cells, 300 + i));
  }
  EXPECT_FALSE(LocalShmQueueEnqueue(&header, cells, 999));

  for (uint32_t i = 0; i < kCapacity; ++i) {
    uint32_t value = 0;
    ASSERT_TRUE(LocalShmQueueDequeue(&header, cells, &value));
    EXPECT_EQ(value, 300 + i);
  }
  uint32_t value = 0;
  EXPECT_FALSE(LocalShmQueueDequeue(&header, cells, &value));

  // Verify enqueue/dequeue continue working after both positions wrapped past
  // UINT32_MAX.
  EXPECT_LT(header.enqueue_pos.load(), kStartPos);
  ASSERT_TRUE(LocalShmQueueEnqueue(&header, cells, 400));
  ASSERT_TRUE(LocalShmQueueDequeue(&header, cells, &value));
  EXPECT_EQ(value, 400u);
}

} // namespace
} // namespace recstore
