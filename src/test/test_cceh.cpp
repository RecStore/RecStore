#include "storage/index/ssd/CCEH.h"
#include "storage/index/ssd/ssd_extendible_hash_index.h"
#include "test_io_uring_helper.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {
std::string GetDirectIOTestFilePath() {
  const std::filesystem::path dir =
      std::filesystem::current_path() / "test_cceh_data";
  return (dir / "test_cceh.db").string();
}

std::string GetWrapperIndexTestFilePath() {
  const std::filesystem::path dir =
      std::filesystem::current_path() / "test_cceh_data";
  return (dir / "test_cceh_wrapper.db").string();
}
} // namespace

// Workload sizes are bounded by I/O, not by the index: every Put issues about
// five single-page reads plus one page write and every Get three reads, and all
// of them are synchronous (CCEH::Put/Get use the non-coroutine IOBackend API).
// A CI runner sustains roughly 7k of those page I/Os per second, so the suite
// below costs ~60 s there; the sizes keep dozens of segment splits, the
// directory expansion from the initial depth 1 and 64-way concurrent inserts,
// while staying well inside the 600 s ctest budget instead of sitting at its
// edge like the previous 10k/100k/64x1000 sizes (~290 s).
constexpr int kSplitKeys                  = 4000;
constexpr int kDirectoryKeys              = 20000;
constexpr int kConcurrentThreads          = 64;
constexpr int kConcurrentInsertsPerThread = 250;

// Large batched workloads. `kBatchSize` matches the batch sizes used by the
// A/B benchmark; 12k keys force several segment splits and multiple directory
// doublings from the initial depth 1.
constexpr int kBatchKeys              = 12000;
constexpr int kBatchSize              = 500;
constexpr int kReopenKeys             = 4000;
constexpr int kConcurrentBatchThreads = 16;
constexpr int kConcurrentBatchKeys    = 400;
constexpr int kConcurrentBatchSize    = 100;

BaseKVConfig config{
    0,
    {{"io_backend_type", "IOURING"},
     {"page_id_offset", 0},
     {"queue_cnt", 512},
     {"file_path", GetDirectIOTestFilePath()}}};

class CCEHTest : public ::testing::Test {
protected:
  void SetUp() override {
    std::string reason;
    if (!test_utils::CanUseIoUring(&reason))
      GTEST_SKIP() << reason;

    const std::filesystem::path file_path =
        config.json_config_.at("file_path").get<std::string>();
    std::filesystem::create_directories(file_path.parent_path());
    std::remove(config.json_config_.at("file_path").get<std::string>().c_str());
  }
  void TearDown() override {
    std::remove(config.json_config_.at("file_path").get<std::string>().c_str());
  }
};

TEST_F(CCEHTest, SimpleInsertAndGet) {
  CCEH cceh(config);

  Key_t key     = 100;
  Value_t value = 200;
  cceh.Put(key, value, 0);

  Value_t ret_val;
  cceh.Get(key, ret_val, 0);
  EXPECT_EQ(ret_val, value);

  Key_t not_exist_key = 101;
  cceh.Get(not_exist_key, ret_val, 0);
  EXPECT_EQ(ret_val, NONE);
}

TEST_F(CCEHTest, DeleteIsExplicitlyUnsupported) {
  CCEH cceh(config);
  Key_t key = 100;
  // The SSD index has no page-free path; it must report "unsupported" rather
  // than "not found" so callers do not retire a value handle, and clear() must
  // not abort the process.
  EXPECT_FALSE(cceh.SupportsDelete());
  EXPECT_EQ(cceh.Delete(key), DeleteStatus::kUnsupported);
  EXPECT_EQ(cceh.DeleteUnsupportedCalls(), 1u);
}

TEST_F(CCEHTest, SsdIndexWrapperForwardsDeleteSupport) {
  // KVEngineComposite only ever sees the factory wrapper, so the engine's
  // delete-unsupported fast path depends on the wrapper forwarding
  // SupportsDelete() instead of inheriting the "true" default.
  BaseKVConfig wrapper_config{
      0,
      {{"index",
        {{"type", "SSD_EXTENDIBLE_HASH"},
         {"path", GetWrapperIndexTestFilePath()},
         {"io",
          {{"type", "IOURING"},
           {"queue_depth", 512},
           {"base_offset_bytes", 0}}}}}}};
  const std::string path = GetWrapperIndexTestFilePath();
  std::remove(path.c_str());
  {
    SsdExtendibleHashIndex index(wrapper_config);
    EXPECT_FALSE(index.SupportsDelete());
    Key_t key = 7;
    EXPECT_EQ(index.Delete(key), DeleteStatus::kUnsupported);
  }
  std::remove(path.c_str());
}

TEST(CCEHDirectoryLimit, ExpansionStopsAtMaxDepth) {
  // Depth 17 (131072 segments) is the last power-of-two directory that fits in
  // kMaxDirectoryPages; depth 18 would need 512 pages.
  EXPECT_TRUE(DirectoryHeader::CanExpand(16));
  EXPECT_FALSE(DirectoryHeader::CanExpand(17));
  EXPECT_FALSE(DirectoryHeader::CanExpand(18));
  // The test-only clamp is per instance and cannot exceed the real cap.
  EXPECT_FALSE(DirectoryHeader::CanExpand(2, 2));
}

TEST_F(CCEHTest, OverCapPutThrowsInsteadOfDroppingTheRow) {
  // Depth 2 makes the cap reachable in about a thousand inserts. The env
  // override is read once per CCEH instance, so later tests keep the default.
  setenv("RECSTORE_CCEH_MAX_DEPTH", "2", 1);
  CCEH cceh(config);
  unsetenv("RECSTORE_CCEH_MAX_DEPTH");

  constexpr int kAttempts = 4000;
  int inserted            = 0;
  bool refused            = false;
  Key_t refused_key       = 0;
  for (int i = 0; i < kAttempts; ++i) {
    const Key_t key = static_cast<Key_t>(5000000 + i);
    try {
      cceh.Put(key, 7, 0);
      ++inserted;
    } catch (const std::runtime_error&) {
      refused     = true;
      refused_key = key;
      break;
    }
  }
  EXPECT_TRUE(refused);
  EXPECT_GT(inserted, 0);
  EXPECT_EQ(cceh.ExpansionLimitHits(), 1u);

  Value_t got = 0;
  cceh.Get(refused_key, got, 0);
  EXPECT_EQ(got, NONE); // the refused row is not silently stored
  cceh.Get(5000000, got, 0);
  EXPECT_EQ(got, 7); // earlier rows stay readable
}

TEST_F(CCEHTest, SplitTest) {
  CCEH cceh(config);

  const int num_to_insert = kSplitKeys;
  std::vector<Key_t> keys;
  for (int i = 0; i < num_to_insert; ++i) {
    Key_t key = i;
    keys.push_back(key);
    cceh.Put(key, key * 2, 0);
  }

  for (const auto& key : keys) {
    Value_t ret_val;
    cceh.Get(key, ret_val, 0);
    EXPECT_EQ(ret_val, key * 2);
  }
}

TEST_F(CCEHTest, DirectoryExpansionTest) {
  CCEH cceh(config);

  const int num_to_insert = kDirectoryKeys;
  std::vector<Key_t> keys;
  for (int i = 0; i < num_to_insert; ++i) {
    Key_t key = i * 3;
    keys.push_back(key);
    cceh.Put(key, key * 2, 0);
  }

  for (const auto& key : keys) {
    Value_t ret_val;
    cceh.Get(key, ret_val, 0);
    if (ret_val != key * 2) {
      EXPECT_EQ(ret_val, key * 2) << "Failed for key: " << key;
    }
  }
}

TEST_F(CCEHTest, ConcurrentInsertTest) {
  CCEH cceh(config);

  std::vector<std::thread> threads;

  auto inserter_func = [&](int thread_id) {
    for (int i = 0; i < kConcurrentInsertsPerThread; ++i) {
      Key_t key = thread_id * kConcurrentInsertsPerThread + i;
      cceh.Put(key, key * 2, 0);
    }
  };

  for (int i = 0; i < kConcurrentThreads; ++i) {
    threads.emplace_back(inserter_func, i);
  }

  for (auto& t : threads) {
    t.join();
  }

  // Verification
  for (int i = 0; i < kConcurrentThreads * kConcurrentInsertsPerThread; ++i) {
    Key_t key = i;
    Value_t ret_val;
    cceh.Get(key, ret_val, 0);
    EXPECT_EQ(ret_val, key * 2);
  }
}

TEST_F(CCEHTest, BatchPutGetLargeWorkload) {
  CCEH cceh(config);

  std::vector<Key_t> keys(kBatchKeys);
  std::vector<Value_t> values(kBatchKeys);
  for (int i = 0; i < kBatchKeys; ++i) {
    keys[i]   = static_cast<Key_t>(i);
    values[i] = keys[i] * 3 + 7;
  }

  for (int start = 0; start < kBatchKeys; start += kBatchSize) {
    const int count = std::min(kBatchSize, kBatchKeys - start);
    cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                  values.data() + start,
                  0);
  }

  std::vector<Value_t> got(kBatchKeys, 0);
  cceh.BatchGet(
      base::ConstArray<Key_t>(keys.data(), kBatchKeys), got.data(), 0);
  int mismatches  = 0;
  Key_t first_bad = 0;
  for (int i = 0; i < kBatchKeys; ++i) {
    if (got[i] != values[i]) {
      if (mismatches == 0)
        first_bad = keys[i];
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0) << "first mismatching key " << first_bad;

  std::vector<Key_t> missing = {
      static_cast<Key_t>(kBatchKeys) + 1,
      static_cast<Key_t>(kBatchKeys) + 20000,
      0xdeadbeefULL};
  std::vector<Value_t> missing_out(missing.size(), 12345);
  cceh.BatchGet(base::ConstArray<Key_t>(missing.data(), missing.size()),
                missing_out.data(),
                0);
  for (Value_t value : missing_out)
    EXPECT_EQ(value, NONE);
}

TEST_F(CCEHTest, BatchPutDuplicateKeysLastWriteWins) {
  CCEH cceh(config);

  const std::vector<Key_t> keys = {11, 12, 11, 13, 12, 11, 14, 13};
  std::vector<Value_t> values   = {1, 2, 3, 4, 5, 6, 7, 8};
  cceh.BatchPut(
      base::ConstArray<Key_t>(keys.data(), keys.size()), values.data(), 0);

  const std::vector<Key_t> expected_keys    = {11, 12, 13, 14};
  const std::vector<Value_t> expected_value = {6, 5, 8, 7};
  for (size_t i = 0; i < expected_keys.size(); ++i) {
    Value_t value = 0;
    cceh.Get(expected_keys[i], value, 0);
    EXPECT_EQ(value, expected_value[i]) << "key " << expected_keys[i];
  }

  // A duplicate-heavy batch larger than one I/O window must still collapse to
  // one write per segment and keep the last assignment.
  const int repeats = 3;
  std::vector<Key_t> large_keys;
  std::vector<Value_t> large_values;
  for (int r = 0; r < repeats; ++r) {
    for (int i = 0; i < 300; ++i) {
      large_keys.push_back(static_cast<Key_t>(1000 + i));
      large_values.push_back(static_cast<Value_t>(r * 10000 + i));
    }
  }
  cceh.BatchPut(base::ConstArray<Key_t>(large_keys.data(), large_keys.size()),
                large_values.data(),
                0);
  for (int i = 0; i < 300; ++i) {
    Value_t value = 0;
    cceh.Get(static_cast<Key_t>(1000 + i), value, 0);
    EXPECT_EQ(value, static_cast<Value_t>((repeats - 1) * 10000 + i));
  }
}

TEST_F(CCEHTest, ReopenRecovery) {
  std::vector<Key_t> keys(kReopenKeys);
  std::vector<Value_t> values(kReopenKeys);
  for (int i = 0; i < kReopenKeys; ++i) {
    keys[i]   = static_cast<Key_t>(i * 5 + 3);
    values[i] = keys[i] * 11 + 1;
  }

  {
    CCEH cceh(config);
    for (int start = 0; start < kReopenKeys; start += kBatchSize) {
      const int count = std::min(kBatchSize, kReopenKeys - start);
      cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                    values.data() + start,
                    0);
    }
  }

  // Reopening must reload the exact directory the previous instance wrote.
  CCEH reopened(config);
  std::vector<Value_t> got(kReopenKeys, 0);
  reopened.BatchGet(
      base::ConstArray<Key_t>(keys.data(), kReopenKeys), got.data(), 0);
  int mismatches  = 0;
  Key_t first_bad = 0;
  for (int i = 0; i < kReopenKeys; ++i) {
    if (got[i] != values[i]) {
      if (mismatches == 0)
        first_bad = keys[i];
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0) << "first mismatching key " << first_bad;

  // The recovered index must stay writable and grow correctly.
  std::vector<Key_t> extra_keys;
  std::vector<Value_t> extra_values;
  for (int i = 0; i < 1000; ++i) {
    extra_keys.push_back(static_cast<Key_t>(1000000 + i));
    extra_values.push_back(static_cast<Value_t>(i * 13 + 2));
  }
  reopened.BatchPut(
      base::ConstArray<Key_t>(extra_keys.data(), extra_keys.size()),
      extra_values.data(),
      0);
  for (size_t i = 0; i < extra_keys.size(); ++i) {
    Value_t value = 0;
    reopened.Get(extra_keys[i], value, 0);
    EXPECT_EQ(value, extra_values[i]) << "key " << extra_keys[i];
  }

  // Reopen once more after the post-recovery writes.
  CCEH reopened_again(config);
  for (size_t i = 0; i < extra_keys.size(); i += 97) {
    Value_t value = 0;
    reopened_again.Get(extra_keys[i], value, 0);
    EXPECT_EQ(value, extra_values[i]) << "key " << extra_keys[i];
  }
  for (int i = 0; i < kReopenKeys; i += 101) {
    Value_t value = 0;
    reopened_again.Get(keys[i], value, 0);
    EXPECT_EQ(value, values[i]) << "key " << keys[i];
  }
}

TEST_F(CCEHTest, ConcurrentBatchAndSingleOps) {
  CCEH cceh(config);

  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  const int total_keys = kConcurrentBatchThreads * kConcurrentBatchKeys;

  for (int t = 0; t < kConcurrentBatchThreads; ++t) {
    threads.emplace_back([&, t]() {
      std::vector<Key_t> keys(kConcurrentBatchKeys);
      std::vector<Value_t> values(kConcurrentBatchKeys);
      for (int i = 0; i < kConcurrentBatchKeys; ++i) {
        keys[i]   = static_cast<Key_t>(t * kConcurrentBatchKeys + i);
        values[i] = keys[i] * 7 + 1;
      }

      for (int round = 0; round < 2; ++round) {
        for (int start = 0; start < kConcurrentBatchKeys;
             start += kConcurrentBatchSize) {
          const int count =
              std::min(kConcurrentBatchSize, kConcurrentBatchKeys - start);
          cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                        values.data() + start,
                        static_cast<unsigned>(t));
        }

        std::vector<Value_t> got(kConcurrentBatchKeys, 0);
        cceh.BatchGet(
            base::ConstArray<Key_t>(keys.data(), kConcurrentBatchKeys),
            got.data(),
            static_cast<unsigned>(t));
        for (int i = 0; i < kConcurrentBatchKeys; ++i) {
          if (got[i] != values[i])
            failures.fetch_add(1, std::memory_order_relaxed);
        }

        // Interleave single-key writes and reads with the batched traffic.
        for (int i = 0; i < 50; ++i) {
          const int slot   = (i * 31) % kConcurrentBatchKeys;
          Value_t expected = values[slot];
          if (round == 1)
            expected += 1000;
          cceh.Put(keys[slot], expected, static_cast<unsigned>(t));
          Value_t got_value = 0;
          cceh.Get(keys[slot], got_value, static_cast<unsigned>(t));
          if (got_value != expected)
            failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  for (auto& thread : threads)
    thread.join();

  EXPECT_EQ(failures.load(), 0);

  std::vector<Key_t> all_keys(total_keys);
  std::vector<Value_t> expected(total_keys);
  for (int t = 0; t < kConcurrentBatchThreads; ++t) {
    for (int i = 0; i < kConcurrentBatchKeys; ++i) {
      const int index = t * kConcurrentBatchKeys + i;
      all_keys[index] = static_cast<Key_t>(index);
      expected[index] = all_keys[index] * 7 + 1;
    }
    // The single-key phase in round 1 adds 1000 to 50 slots per thread; the
    // final assignment wins because each thread owns a disjoint key range.
    for (int i = 0; i < 50; ++i) {
      const int slot  = (i * 31) % kConcurrentBatchKeys;
      const int index = t * kConcurrentBatchKeys + slot;
      expected[index] += 1000;
    }
  }

  std::vector<Value_t> got(total_keys, 0);
  cceh.BatchGet(
      base::ConstArray<Key_t>(all_keys.data(), total_keys), got.data(), 0);
  int mismatches  = 0;
  Key_t first_bad = 0;
  for (int i = 0; i < total_keys; ++i) {
    if (got[i] != expected[i]) {
      if (mismatches == 0)
        first_bad = all_keys[i];
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0) << "first mismatching key " << first_bad;
}
