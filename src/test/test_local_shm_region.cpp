#include <gtest/gtest.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include "ps/local_shm/local_shm_queue.h"
#include "ps/local_shm/local_shm_region.h"

namespace recstore {
namespace {

std::string UniqueRegionName() {
  static std::atomic<uint64_t> counter{0};
  return "recstore_local_shm_region_test_" + std::to_string(::getpid()) + "_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         "_" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
}

std::string NormalizeRegionNameForShm(const std::string& region_name) {
  if (!region_name.empty() && region_name.front() == '/') {
    return region_name;
  }
  return "/" + region_name;
}

TEST(LocalShmRegionTest, CreateAndAttachRegion) {
  const std::string region_name       = UniqueRegionName();
  constexpr uint32_t kSlotCount       = 4;
  constexpr uint32_t kSlotBytes       = 4096;
  constexpr uint32_t kReadyQueueCount = 3;

  ::shm_unlink(NormalizeRegionNameForShm(region_name).c_str());

  LocalShmRegion server_region;
  ASSERT_TRUE(server_region.Create(
      region_name, kSlotCount, kSlotBytes, kReadyQueueCount));
  ASSERT_TRUE(server_region.IsOpen());
  EXPECT_EQ(server_region.control()->magic, kLocalShmMagic);
  EXPECT_EQ(server_region.control()->slot_count, kSlotCount);
  EXPECT_EQ(server_region.control()->slot_buffer_bytes, kSlotBytes);
  EXPECT_EQ(server_region.control()->ready_queue_count, kReadyQueueCount);

  LocalShmRegion client_region;
  ASSERT_TRUE(client_region.Attach(
      region_name, kSlotCount, kSlotBytes, kReadyQueueCount));
  ASSERT_TRUE(client_region.IsOpen());
  EXPECT_EQ(client_region.control()->magic, kLocalShmMagic);
  EXPECT_NE(client_region.slot_header(0), nullptr);
  EXPECT_NE(client_region.slot_payload(0), nullptr);

  std::vector<uint32_t> seen;
  seen.reserve(kSlotCount);
  for (uint32_t free_queue_id = 0; free_queue_id < kReadyQueueCount;
       ++free_queue_id) {
    uint32_t slot_id = 0;
    while (LocalShmQueueDequeue(client_region.free_queue_header(free_queue_id),
                                client_region.free_queue_cells(free_queue_id),
                                &slot_id)) {
      EXPECT_EQ(slot_id % kReadyQueueCount, free_queue_id);
      seen.push_back(slot_id);
    }
  }
  EXPECT_EQ(seen.size(), static_cast<size_t>(kSlotCount));

  for (uint32_t free_queue_id = 0; free_queue_id < kReadyQueueCount;
       ++free_queue_id) {
    EXPECT_EQ(client_region.free_queue_header(free_queue_id)->waiters.load(),
              0u);
  }

  for (uint32_t ready_queue_id = 0; ready_queue_id < kReadyQueueCount;
       ++ready_queue_id) {
    EXPECT_EQ(client_region.ready_queue_header(ready_queue_id)->waiters.load(),
              0u);
    uint32_t slot_id = 0;
    EXPECT_FALSE(LocalShmQueueDequeue(
        client_region.ready_queue_header(ready_queue_id),
        client_region.ready_queue_cells(ready_queue_id),
        &slot_id));
  }

  client_region.Close();
  server_region.Close();
  ::shm_unlink(NormalizeRegionNameForShm(region_name).c_str());
}

TEST(LocalShmRegionTest, CreateRejectsGeometryLargerThanDevShm) {
  struct statvfs vfs {};
  ASSERT_EQ(statvfs("/dev/shm", &vfs), 0);
  const uint64_t available_bytes =
      static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
  constexpr uint32_t kSlotBytes = 64u * 1024u * 1024u;
  uint64_t required_slots       = 1u;
  const uint64_t min_slots      = available_bytes / kSlotBytes + 2;
  while (required_slots < min_slots &&
         required_slots <= (std::numeric_limits<uint32_t>::max() >> 1)) {
    required_slots <<= 1u;
  }
  if (required_slots < min_slots) {
    GTEST_SKIP() << "available /dev/shm is too large to exceed with uint32 "
                    "power-of-two slot_count";
  }

  const std::string region_name       = UniqueRegionName();
  const std::string shm_name          = NormalizeRegionNameForShm(region_name);
  const uint32_t slot_count           = static_cast<uint32_t>(required_slots);
  constexpr uint32_t kReadyQueueCount = 2;

  ::shm_unlink(shm_name.c_str());

  LocalShmRegion region;
  EXPECT_FALSE(
      region.Create(region_name, slot_count, kSlotBytes, kReadyQueueCount));
  EXPECT_FALSE(region.IsOpen());

  // The failed create must not leave an empty tmpfs entry behind.
  errno        = 0;
  const int fd = ::shm_open(shm_name.c_str(), O_RDWR, 0666);
  if (fd >= 0) {
    ::close(fd);
    ::shm_unlink(shm_name.c_str());
  }
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(errno, ENOENT);
}

TEST(LocalShmRegionTest, CreateOversizedRegionPreservesExistingRegion) {
  struct statvfs vfs {};
  ASSERT_EQ(statvfs("/dev/shm", &vfs), 0);
  const uint64_t block_size =
      vfs.f_frsize > 0 ? static_cast<uint64_t>(vfs.f_frsize)
                       : static_cast<uint64_t>(vfs.f_bsize);
  ASSERT_GT(block_size, 0u);
  const uint64_t available_bytes =
      static_cast<uint64_t>(vfs.f_bavail) * block_size;
  constexpr uint32_t kSlotBytes = 64u * 1024u * 1024u;
  uint64_t required_slots       = 1u;
  const uint64_t min_slots      = available_bytes / kSlotBytes + 2;
  while (required_slots < min_slots &&
         required_slots <= (std::numeric_limits<uint32_t>::max() >> 1)) {
    required_slots <<= 1u;
  }
  if (required_slots < min_slots) {
    GTEST_SKIP() << "available /dev/shm is too large to exceed with uint32 "
                    "power-of-two slot_count";
  }

  const std::string region_name       = UniqueRegionName();
  const std::string shm_name          = NormalizeRegionNameForShm(region_name);
  constexpr uint32_t kSlotCount       = 2;
  constexpr uint32_t kSmallSlotBytes  = 4096;
  constexpr uint32_t kReadyQueueCount = 1;

  ::shm_unlink(shm_name.c_str());

  LocalShmRegion server_region;
  ASSERT_TRUE(server_region.Create(
      region_name, kSlotCount, kSmallSlotBytes, kReadyQueueCount));

  // An oversized Create on an existing region must fail without unlinking the
  // region owned by another process.
  LocalShmRegion oversized_region;
  EXPECT_FALSE(oversized_region.Create(
      region_name,
      static_cast<uint32_t>(required_slots),
      kSlotBytes,
      kReadyQueueCount));
  EXPECT_FALSE(oversized_region.IsOpen());

  LocalShmRegion attached_region;
  EXPECT_TRUE(attached_region.Attach(
      region_name, kSlotCount, kSmallSlotBytes, kReadyQueueCount));
  EXPECT_EQ(attached_region.control()->magic, kLocalShmMagic);
  EXPECT_EQ(attached_region.control()->slot_count, kSlotCount);
  EXPECT_EQ(attached_region.control()->slot_buffer_bytes, kSmallSlotBytes);

  attached_region.Close();
  server_region.Close();
  ::shm_unlink(shm_name.c_str());
}

TEST(LocalShmRegionTest, CreateRejectsOverflowingGeometry) {
  const std::string region_name = UniqueRegionName();
  const std::string shm_name    = NormalizeRegionNameForShm(region_name);
  ::shm_unlink(shm_name.c_str());

  LocalShmRegion region;
  EXPECT_FALSE(region.Create(
      region_name,
      std::numeric_limits<uint32_t>::max(),
      std::numeric_limits<uint32_t>::max(),
      std::numeric_limits<uint32_t>::max()));
  EXPECT_FALSE(region.IsOpen());
  EXPECT_EQ(::shm_open(shm_name.c_str(), O_RDWR, 0666), -1);
}

TEST(LocalShmRegionTest, AttachRejectsVersionMismatch) {
  const std::string region_name       = UniqueRegionName();
  constexpr uint32_t kSlotCount       = 2;
  constexpr uint32_t kSlotBytes       = 4096;
  constexpr uint32_t kReadyQueueCount = 1;

  ::shm_unlink(NormalizeRegionNameForShm(region_name).c_str());

  LocalShmRegion server_region;
  ASSERT_TRUE(server_region.Create(
      region_name, kSlotCount, kSlotBytes, kReadyQueueCount));
  ASSERT_EQ(server_region.control()->version, kLocalShmVersion);

  // Simulate a region created by an older server: the attach must fail at
  // validation instead of failing later with an unknown opcode.
  server_region.control()->version = kLocalShmVersion - 1;

  LocalShmRegion client_region;
  EXPECT_FALSE(client_region.Attach(
      region_name, kSlotCount, kSlotBytes, kReadyQueueCount));
  EXPECT_FALSE(client_region.IsOpen());

  server_region.control()->version = kLocalShmVersion;
  EXPECT_TRUE(client_region.Attach(
      region_name, kSlotCount, kSlotBytes, kReadyQueueCount));

  client_region.Close();
  server_region.Close();
  ::shm_unlink(NormalizeRegionNameForShm(region_name).c_str());
}

TEST(LocalShmRegionTest, AttachRejectsTruncatedRegion) {
  const std::string region_name       = UniqueRegionName();
  const std::string shm_name          = NormalizeRegionNameForShm(region_name);
  constexpr uint32_t kSlotCount       = 2;
  constexpr uint32_t kSlotBytes       = 4096;
  constexpr uint32_t kReadyQueueCount = 1;

  ::shm_unlink(shm_name.c_str());
  const int fd = ::shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0666);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(::ftruncate(fd, 16), 0);
  ::close(fd);

  LocalShmRegion client_region;
  EXPECT_FALSE(client_region.Attach(
      region_name, kSlotCount, kSlotBytes, kReadyQueueCount));
  EXPECT_FALSE(client_region.IsOpen());

  ::shm_unlink(shm_name.c_str());
}

TEST(LocalShmRegionTest, CloseUnlinksWhenEnabled) {
  const std::string region_name       = UniqueRegionName();
  const std::string shm_name          = NormalizeRegionNameForShm(region_name);
  constexpr uint32_t kSlotCount       = 2;
  constexpr uint32_t kSlotBytes       = 4096;
  constexpr uint32_t kReadyQueueCount = 1;

  ::shm_unlink(shm_name.c_str());
  LocalShmRegion region;
  ASSERT_TRUE(
      region.Create(region_name, kSlotCount, kSlotBytes, kReadyQueueCount));
  region.SetUnlinkOnClose(true);
  region.Close();

  EXPECT_EQ(::shm_open(shm_name.c_str(), O_RDWR, 0666), -1);
}

} // namespace
} // namespace recstore
