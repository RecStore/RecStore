#include "storage/index/ssd/CCEH.h"
#include "storage/index/ssd/ssd_extendible_hash_index.h"
#include "storage/index/utils/hash.h"
#include "test_io_uring_helper.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
// Same seeds as CCEH.cpp: the test has to reproduce the probe windows and the
// on-disk directory lookup to craft a segment layout by hand.
constexpr size_t kCcehFSeed = 0xc70697UL;
constexpr size_t kCcehSSeed = 0xc70697UL;

size_t CcehFHash(Key_t key) {
  return hash_funcs[0](&key, sizeof(Key_t), kCcehFSeed);
}

size_t CcehSHash(Key_t key) {
  return hash_funcs[2](&key, sizeof(Key_t), kCcehSSeed);
}

size_t CcehFIdx(Key_t key) {
  return (CcehFHash(key) % Segment::kNumGroups) * kNumPairPerCacheLine;
}

size_t CcehSIdx(Key_t key) {
  return (CcehSHash(key) % Segment::kNumGroups) * kNumPairPerCacheLine;
}

bool InProbeWindow(size_t loc, size_t window_start) {
  for (unsigned i = 0; i < kNumPairPerCacheLine * kNumCacheLine; ++i)
    if (loc == (window_start + i) % Segment::kNumSlot)
      return true;
  return false;
}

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

std::string UniqueTestFilePath(const std::string& tag) {
  const std::filesystem::path dir =
      std::filesystem::current_path() / "test_cceh_data";
  return (dir / ("test_cceh_" + tag + ".db")).string();
}

BaseKVConfig MakeConfig(const std::string& path, bool recover = false) {
  BaseKVConfig cfg{
      0,
      {{"io_backend_type", "IOURING"},
       {"page_id_offset", 0},
       {"queue_cnt", 512},
       {"file_path", path}}};
  if (recover)
    cfg.json_config_["recover_index"] = true;
  return cfg;
}

// Reads the fixed root pointer page (page 1) straight from the file.
RootPage ReadRootPage(const std::string& path) {
  RootPage root{};
  std::ifstream in(path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(kRootPageId) * PAGE_SIZE, std::ios::beg);
  in.read(reinterpret_cast<char*>(&root), sizeof(root));
  return root;
}

DirectoryHeader
ReadDirectoryHeader(const std::string& path, PageID_t header_page_id) {
  DirectoryHeader header{};
  std::ifstream in(path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(header_page_id) * PAGE_SIZE,
           std::ios::beg);
  in.read(reinterpret_cast<char*>(&header), sizeof(header));
  return header;
}

DirectoryPage ReadDirectoryPage(const std::string& path, PageID_t page_id) {
  DirectoryPage page{};
  std::ifstream in(path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(page_id) * PAGE_SIZE, std::ios::beg);
  in.read(reinterpret_cast<char*>(&page), sizeof(page));
  return page;
}

// Resolves the segment page that the on-disk directory maps `key` to, so a test
// can craft a segment layout without touching CCEH internals.
PageID_t ReadSegmentPageIdFor(const std::string& path, Key_t key) {
  const RootPage root = ReadRootPage(path);
  if (root.magic != RootPage::kMagic)
    return INVALID_PAGE;
  const DirectoryHeader header =
      ReadDirectoryHeader(path, root.root_header_page_id);
  if (header.depth == 0 || header.depth > DirectoryHeader::kMaxDepth)
    return INVALID_PAGE;
  const size_t x = CcehFHash(key) >> (8 * sizeof(size_t) - header.depth);
  const size_t dir_page_index = x / DirectoryPage::kNumPointers;
  if (dir_page_index >= DirectoryHeader::kMaxDirectoryPages)
    return INVALID_PAGE;
  const DirectoryPage pointers =
      ReadDirectoryPage(path, header.dir_pages[dir_page_index]);
  return pointers.segments[x % DirectoryPage::kNumPointers];
}

// Applies one BatchPutWithOld and checks every old handle against a model of
// the sequential Put semantics, then verifies the final values.
void ExpectBatchPutWithOldMatchesModel(
    CCEH& index,
    std::unordered_map<Key_t, Value_t>& model,
    std::vector<Key_t>& keys,
    std::vector<Value_t>& values) {
  ASSERT_EQ(keys.size(), values.size());
  std::vector<Value_t> old(keys.size(), 0x5eed5eedULL);
  index.BatchPutWithOld(
      base::ConstArray<Key_t>(keys.data(), keys.size()),
      values.data(),
      old.data(),
      0);

  for (size_t i = 0; i < keys.size(); ++i) {
    auto it = model.find(keys[i]);
    const Value_t expected_old =
        it == model.end() ? kValueHandleNone : it->second;
    EXPECT_EQ(old[i], expected_old) << "key=" << keys[i] << " index=" << i;
    model[keys[i]] = values[i];
  }

  std::vector<Key_t> unique_keys;
  std::unordered_set<Key_t> seen;
  for (Key_t key : keys)
    if (seen.insert(key).second)
      unique_keys.push_back(key);
  std::vector<Value_t> got(unique_keys.size(), 0xdeadbeefULL);
  index.BatchGet(
      base::ConstArray<Key_t>(unique_keys.data(), unique_keys.size()),
      got.data(),
      0);
  for (size_t i = 0; i < unique_keys.size(); ++i)
    EXPECT_EQ(got[i], model[unique_keys[i]]) << "key=" << unique_keys[i];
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

BaseKVConfig config = MakeConfig(GetDirectIOTestFilePath());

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

TEST_F(CCEHTest, DeleteTombstonesSlotAndAllowsReuse) {
  CCEH cceh(config);
  EXPECT_TRUE(cceh.SupportsDelete());

  Key_t key     = 100;
  Value_t value = 200;
  cceh.Put(key, value, 0);

  Value_t old = NONE;
  EXPECT_EQ(cceh.Delete(key, &old), DeleteStatus::kDeleted);
  EXPECT_EQ(old, value);

  Value_t got = 0;
  cceh.Get(key, got, 0);
  EXPECT_EQ(got, NONE);
  EXPECT_EQ(cceh.Delete(key), DeleteStatus::kNotFound);

  // The tombstoned slot is reusable by a later Put.
  cceh.Put(key, 300, 0);
  cceh.Get(key, got, 0);
  EXPECT_EQ(got, static_cast<Value_t>(300));

  Key_t missing = 987654;
  EXPECT_EQ(cceh.Delete(missing), DeleteStatus::kNotFound);
}

TEST_F(CCEHTest, DeleteAcrossSplitsPreservesOtherKeys) {
  CCEH cceh(config);

  const int num_keys = kSplitKeys;
  for (int i = 0; i < num_keys; ++i) {
    Key_t key = static_cast<Key_t>(i);
    cceh.Put(key, static_cast<Value_t>(key * 3 + 1), 0);
  }

  for (int i = 0; i < num_keys; i += 2) {
    Key_t key   = static_cast<Key_t>(i);
    Value_t old = NONE;
    EXPECT_EQ(cceh.Delete(key, &old), DeleteStatus::kDeleted) << "key " << i;
    EXPECT_EQ(old, static_cast<Value_t>(key * 3 + 1)) << "key " << i;
  }

  // More inserts force further splits; tombstones must not be relocated and
  // surviving entries must keep their values.
  for (int i = 0; i < 2000; ++i) {
    Key_t key = static_cast<Key_t>(10000 + i);
    cceh.Put(key, static_cast<Value_t>(key * 5 + 2), 0);
  }

  for (int i = 0; i < num_keys; ++i) {
    Key_t key   = static_cast<Key_t>(i);
    Value_t got = 0;
    cceh.Get(key, got, 0);
    if (i % 2 == 0) {
      EXPECT_EQ(got, NONE) << "deleted key " << i;
      EXPECT_EQ(cceh.Delete(key), DeleteStatus::kNotFound) << "key " << i;
    } else {
      EXPECT_EQ(got, static_cast<Value_t>(key * 3 + 1)) << "key " << i;
    }
  }
  for (int i = 0; i < 2000; ++i) {
    Key_t key   = static_cast<Key_t>(10000 + i);
    Value_t got = 0;
    cceh.Get(key, got, 0);
    EXPECT_EQ(got, static_cast<Value_t>(key * 5 + 2)) << "key " << key;
  }
}

TEST_F(CCEHTest, ConcurrentDisjointPutDeleteGet) {
  CCEH cceh(config);

  constexpr int kThreads       = 8;
  constexpr int kKeysPerThread = 256;
  std::atomic<int> failures{0};

  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      const Key_t base = static_cast<Key_t>(t * kKeysPerThread);
      for (int i = 0; i < kKeysPerThread; ++i) {
        Key_t key = base + static_cast<Key_t>(i);
        cceh.Put(
            key, static_cast<Value_t>(key * 2 + 1), static_cast<unsigned>(t));
      }
      for (int i = 0; i < kKeysPerThread; i += 2) {
        Key_t key   = base + static_cast<Key_t>(i);
        Value_t old = NONE;
        if (cceh.Delete(key, &old) != DeleteStatus::kDeleted ||
            old != static_cast<Value_t>(key * 2 + 1))
          failures.fetch_add(1, std::memory_order_relaxed);
      }
      for (int i = 1; i < kKeysPerThread; i += 2) {
        Key_t key   = base + static_cast<Key_t>(i);
        Value_t got = 0;
        cceh.Get(key, got, 0);
        if (got != static_cast<Value_t>(key * 2 + 1))
          failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& thread : threads)
    thread.join();

  EXPECT_EQ(failures.load(), 0);
  for (int t = 0; t < kThreads; ++t) {
    for (int i = 0; i < kKeysPerThread; ++i) {
      Key_t key   = static_cast<Key_t>(t * kKeysPerThread + i);
      Value_t got = 0;
      cceh.Get(key, got, 0);
      if (i % 2 == 0)
        EXPECT_EQ(got, NONE) << "key " << key;
      else
        EXPECT_EQ(got, static_cast<Value_t>(key * 2 + 1)) << "key " << key;
    }
  }
}

TEST_F(CCEHTest, SsdIndexWrapperForwardsDelete) {
  // KVEngineComposite only ever sees the factory wrapper, so deletion must
  // reach CCEH through it and report SupportsDelete().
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
    EXPECT_TRUE(index.SupportsDelete());
    Key_t key = 7;
    index.Put(key, 11, 0);
    Value_t old = NONE;
    EXPECT_EQ(index.Delete(key, &old), DeleteStatus::kDeleted);
    EXPECT_EQ(old, static_cast<Value_t>(11));
    Value_t got = 0;
    index.Get(key, got, 0);
    EXPECT_EQ(got, NONE);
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
  const std::string path = UniqueTestFilePath("reopen_opt_in");
  std::filesystem::remove(path);
  const BaseKVConfig recover_config = MakeConfig(path, true);

  std::vector<Key_t> keys(kReopenKeys);
  std::vector<Value_t> values(kReopenKeys);
  for (int i = 0; i < kReopenKeys; ++i) {
    keys[i]   = static_cast<Key_t>(i * 5 + 3);
    values[i] = keys[i] * 11 + 1;
  }

  {
    CCEH cceh(recover_config);
    for (int start = 0; start < kReopenKeys; start += kBatchSize) {
      const int count = std::min(kBatchSize, kReopenKeys - start);
      cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                    values.data() + start,
                    0);
    }
  }

  // The workload forces directory doublings, so the header must have migrated
  // away from the first allocated header page (page 2 on a fresh file). The
  // fixed root page has to point at the newest one.
  const RootPage root = ReadRootPage(path);
  ASSERT_EQ(root.magic, RootPage::kMagic);
  ASSERT_EQ(root.format_version, RootPage::kFormatVersion);
  ASSERT_GT(root.root_header_page_id, static_cast<PageID_t>(2));
  const DirectoryHeader header =
      ReadDirectoryHeader(path, root.root_header_page_id);
  ASSERT_GT(header.depth, static_cast<size_t>(1));

  // Reopening with recovery opted in must reload the exact directory the
  // previous instance wrote.
  {
    CCEH reopened(recover_config);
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
    CCEH reopened_again(recover_config);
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
  std::filesystem::remove(path);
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

TEST_F(CCEHTest, ReopenWithoutOptInStartsEmpty) {
  const std::string path = UniqueTestFilePath("reopen_default_off");
  std::filesystem::remove(path);
  const BaseKVConfig fresh_config = MakeConfig(path);

  std::vector<Key_t> keys(kReopenKeys);
  std::vector<Value_t> values(kReopenKeys);
  for (int i = 0; i < kReopenKeys; ++i) {
    keys[i]   = static_cast<Key_t>(i * 7 + 1);
    values[i] = keys[i] * 3 + 5;
  }
  {
    CCEH cceh(fresh_config);
    for (int start = 0; start < kReopenKeys; start += kBatchSize) {
      const int count = std::min(kBatchSize, kReopenKeys - start);
      cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                    values.data() + start,
                    0);
    }
  }

  // Default reopen matches main's open-creates-fresh-index semantics: the old
  // rows must not be resurrected behind KVEngineComposite's checkpoint tracker.
  CCEH reopened(fresh_config);
  std::vector<Value_t> got(kReopenKeys, 0xdeadbeefULL);
  reopened.BatchGet(
      base::ConstArray<Key_t>(keys.data(), kReopenKeys), got.data(), 0);
  for (int i = 0; i < kReopenKeys; ++i)
    EXPECT_EQ(got[i], kValueHandleNone) << "key " << keys[i];

  // The fresh directory must still accept writes and reads.
  const Key_t new_key = 0xabcdefULL;
  reopened.Put(new_key, 4242, 0);
  Value_t value = 0;
  reopened.Get(new_key, value, 0);
  EXPECT_EQ(value, static_cast<Value_t>(4242));
  std::filesystem::remove(path);
}

TEST_F(CCEHTest, NonRecoveryReopenReclaimsIndexFile) {
  const std::string path = UniqueTestFilePath("reset_region");
  std::filesystem::remove(path);
  const BaseKVConfig fresh_config = MakeConfig(path);

  uintmax_t empty_size = 0;
  {
    CCEH empty(fresh_config);
    empty_size = std::filesystem::file_size(path);
  }

  std::vector<Key_t> keys(kReopenKeys);
  std::vector<Value_t> values(kReopenKeys);
  for (int i = 0; i < kReopenKeys; ++i) {
    keys[i]   = static_cast<Key_t>(i * 7 + 1);
    values[i] = keys[i] * 3 + 5;
  }
  {
    CCEH cceh(fresh_config);
    for (int start = 0; start < kReopenKeys; start += kBatchSize) {
      const int count = std::min(kBatchSize, kReopenKeys - start);
      cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                    values.data() + start,
                    0);
    }
  }
  ASSERT_GT(std::filesystem::file_size(path), empty_size);

  // Reopening without recovery drops the old index pages instead of appending
  // the fresh directory after them.
  CCEH reopened(fresh_config);
  Value_t got = 0;
  reopened.Get(keys[0], got, 0);
  EXPECT_EQ(got, kValueHandleNone);
  EXPECT_EQ(std::filesystem::file_size(path), empty_size);

  reopened.Put(42, 77, 0);
  got = 0;
  reopened.Get(42, got, 0);
  EXPECT_EQ(got, static_cast<Value_t>(77));
  std::filesystem::remove(path);
}

TEST_F(CCEHTest, ReopenRecoveryViaEnvironmentOverride) {
  const std::string path = UniqueTestFilePath("reopen_env");
  std::filesystem::remove(path);
  const BaseKVConfig fresh_config = MakeConfig(path);

  std::vector<Key_t> keys(kReopenKeys);
  std::vector<Value_t> values(kReopenKeys);
  for (int i = 0; i < kReopenKeys; ++i) {
    keys[i]   = static_cast<Key_t>(i * 11 + 9);
    values[i] = keys[i] * 13 + 7;
  }
  {
    CCEH cceh(fresh_config);
    for (int start = 0; start < kReopenKeys; start += kBatchSize) {
      const int count = std::min(kBatchSize, kReopenKeys - start);
      cceh.BatchPut(base::ConstArray<Key_t>(keys.data() + start, count),
                    values.data() + start,
                    0);
    }
  }

  ASSERT_EQ(setenv("RECSTORE_CCEH_RECOVER", "1", 1), 0);
  {
    CCEH recovered(fresh_config);
    unsetenv("RECSTORE_CCEH_RECOVER");
    std::vector<Value_t> got(kReopenKeys, 0);
    recovered.BatchGet(
        base::ConstArray<Key_t>(keys.data(), kReopenKeys), got.data(), 0);
    int mismatches = 0;
    for (int i = 0; i < kReopenKeys; ++i)
      mismatches += got[i] == values[i] ? 0 : 1;
    EXPECT_EQ(mismatches, 0);
  }

  // The environment flag can also force recovery off over a JSON opt-in.
  ASSERT_EQ(setenv("RECSTORE_CCEH_RECOVER", "0", 1), 0);
  {
    BaseKVConfig opt_in                  = fresh_config;
    opt_in.json_config_["recover_index"] = true;
    CCEH fresh(opt_in);
    unsetenv("RECSTORE_CCEH_RECOVER");
    Value_t value = 0;
    fresh.Get(keys[0], value, 0);
    EXPECT_EQ(value, kValueHandleNone);
  }
  std::filesystem::remove(path);
}

TEST_F(CCEHTest, BatchPutWithOldFreshInsertsReturnNone) {
  CCEH cceh(config);
  std::unordered_map<Key_t, Value_t> model;

  std::vector<Key_t> keys(1000);
  std::vector<Value_t> values(1000);
  for (int i = 0; i < 1000; ++i) {
    keys[i]   = static_cast<Key_t>(i + 1);
    values[i] = static_cast<Value_t>(i) * 17 + 3;
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, keys, values);
}

TEST_F(CCEHTest, BatchPutWithOldOverwritesReturnPriorHandle) {
  CCEH cceh(config);
  std::unordered_map<Key_t, Value_t> model;

  std::vector<Key_t> keys(1000);
  std::vector<Value_t> first(1000);
  std::vector<Value_t> second(1000);
  for (int i = 0; i < 1000; ++i) {
    keys[i]   = static_cast<Key_t>(i * 3 + 11);
    first[i]  = static_cast<Value_t>(i) * 5 + 1;
    second[i] = static_cast<Value_t>(i) * 7 + 2;
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, keys, first);
  ExpectBatchPutWithOldMatchesModel(cceh, model, keys, second);
}

TEST_F(CCEHTest, BatchPutWithOldMixedFreshAndOverwrite) {
  CCEH cceh(config);
  std::unordered_map<Key_t, Value_t> model;

  std::vector<Key_t> seeded_keys;
  std::vector<Value_t> seeded_values;
  for (int i = 0; i < 600; ++i) {
    seeded_keys.push_back(static_cast<Key_t>(i * 2));
    seeded_values.push_back(static_cast<Value_t>(100000 + i));
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, seeded_keys, seeded_values);

  std::vector<Key_t> mixed_keys;
  std::vector<Value_t> mixed_values;
  for (int i = 0; i < 600; ++i) {
    mixed_keys.push_back(static_cast<Key_t>(i * 2)); // overwrite
    mixed_values.push_back(static_cast<Value_t>(200000 + i));
    mixed_keys.push_back(static_cast<Key_t>(i * 2 + 1)); // fresh
    mixed_values.push_back(static_cast<Value_t>(300000 + i));
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, mixed_keys, mixed_values);
}

TEST_F(CCEHTest, BatchPutWithOldDuplicateKeysMatchSequentialPut) {
  CCEH cceh(config);
  std::unordered_map<Key_t, Value_t> model;

  // Fresh keys appearing twice and three times in one batch: the old handle of
  // each occurrence is the value written by the previous occurrence.
  std::vector<Key_t> fresh_keys;
  std::vector<Value_t> fresh_values;
  for (int i = 0; i < 200; ++i) {
    const Key_t key = static_cast<Key_t>(5000 + i);
    fresh_keys.push_back(key);
    fresh_values.push_back(static_cast<Value_t>(i) + 1);
    fresh_keys.push_back(key);
    fresh_values.push_back(static_cast<Value_t>(i) + 1001);
    if (i % 3 == 0) {
      fresh_keys.push_back(key);
      fresh_values.push_back(static_cast<Value_t>(i) + 2001);
    }
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, fresh_keys, fresh_values);

  // Pre-existing keys duplicated 2x and 3x in one batch.
  std::vector<Key_t> seed_keys     = {9001, 9002, 9003};
  std::vector<Value_t> seed_values = {11, 22, 33};
  ExpectBatchPutWithOldMatchesModel(cceh, model, seed_keys, seed_values);

  std::vector<Key_t> dup_keys;
  std::vector<Value_t> dup_values;
  for (size_t i = 0; i < seed_keys.size(); ++i) {
    dup_keys.push_back(seed_keys[i]);
    dup_values.push_back(static_cast<Value_t>(100 + i));
    dup_keys.push_back(seed_keys[i]);
    dup_values.push_back(static_cast<Value_t>(200 + i));
    if (i != 1) {
      dup_keys.push_back(seed_keys[i]);
      dup_values.push_back(static_cast<Value_t>(300 + i));
    }
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, dup_keys, dup_values);

  // Mixed duplicates: fresh key repeated 3x inside an otherwise overwrite
  // batch.
  std::vector<Key_t> mixed_keys;
  std::vector<Value_t> mixed_values;
  for (size_t i = 0; i < seed_keys.size(); ++i) {
    mixed_keys.push_back(seed_keys[i]);
    mixed_values.push_back(static_cast<Value_t>(400 + i));
    if (i == 0) {
      for (int r = 0; r < 3; ++r) {
        mixed_keys.push_back(7777);
        mixed_values.push_back(static_cast<Value_t>(500 + r));
      }
    }
  }
  ExpectBatchPutWithOldMatchesModel(cceh, model, mixed_keys, mixed_values);
}

TEST_F(CCEHTest, BatchPutWithOldLargeBatchAcrossSplitsAndDoubling) {
  const std::string path = UniqueTestFilePath("batch_with_old_large");
  std::filesystem::remove(path);
  const BaseKVConfig large_config = MakeConfig(path, true);

  {
    CCEH cceh(large_config);
    std::unordered_map<Key_t, Value_t> model;

    // One 6000-key batch starts from depth 1, so splits and several directory
    // doublings happen while the batch is in flight.
    std::vector<Key_t> keys(6000);
    std::vector<Value_t> values(6000);
    for (int i = 0; i < 6000; ++i) {
      keys[i]   = static_cast<Key_t>(i);
      values[i] = static_cast<Value_t>(i) * 19 + 1;
    }
    ExpectBatchPutWithOldMatchesModel(cceh, model, keys, values);
    const RootPage root = ReadRootPage(path);
    ASSERT_EQ(root.magic, RootPage::kMagic);
    ASSERT_GT(root.root_header_page_id, static_cast<PageID_t>(2));

    // A second batch mixes overwrites of the same keys with fresh keys and
    // repeats; old handles must still describe the pre-write state.
    std::vector<Key_t> mixed_keys;
    std::vector<Value_t> mixed_values;
    for (int i = 0; i < 6000; ++i) {
      mixed_keys.push_back(static_cast<Key_t>(i));
      mixed_values.push_back(static_cast<Value_t>(i) * 23 + 2);
      if (i % 2 == 0) {
        mixed_keys.push_back(static_cast<Key_t>(1000000 + i));
        mixed_values.push_back(static_cast<Value_t>(i) + 7);
      }
      if (i % 5 == 0) {
        mixed_keys.push_back(static_cast<Key_t>(i));
        mixed_values.push_back(static_cast<Value_t>(i) * 29 + 3);
      }
    }
    ExpectBatchPutWithOldMatchesModel(cceh, model, mixed_keys, mixed_values);
  }

  CCEH reopened(large_config);
  Value_t value = 0;
  reopened.Get(static_cast<Key_t>(0), value, 0);
  EXPECT_EQ(value, static_cast<Value_t>(0) * 29 + 3);
  reopened.Get(static_cast<Key_t>(1), value, 0);
  EXPECT_EQ(value, static_cast<Value_t>(1) * 23 + 2);
  reopened.Get(static_cast<Key_t>(1000000), value, 0);
  EXPECT_EQ(value, static_cast<Value_t>(0) + 7);
  std::filesystem::remove(path);
}

// Regression test for the two-phase in-segment insert. A single-pass scan
// claimed the first free f_idx slot before it looked for an existing copy of
// the key later in the f_idx window or in the s_idx window, so updating a key
// that lives in s_idx inserted a duplicate, returned kValueHandleNone instead
// of the prior handle, and left the stale duplicate behind on delete.
//
// The index has no delete path yet, so the test crafts the same segment layout
// a delete or a split leaves behind (the key only in s_idx, its former f_idx
// slot INVALID) through the public I/O backend and then drives the real
// BatchPutWithOld path over it.
TEST_F(CCEHTest, BatchPutWithOldFindsKeyStoredInSecondaryWindow) {
  const std::string path =
      config.json_config_.at("file_path").get<std::string>();
  CCEH cceh(config);

  // Pick a key whose s_idx slot is outside its own f_idx window, so moving the
  // copy into s_idx cannot put it back into the f_idx probe window.
  Key_t key = 0;
  for (Key_t candidate = 1; candidate < 100000; ++candidate) {
    const size_t f_idx = CcehFIdx(candidate);
    const size_t s_idx = CcehSIdx(candidate);
    if (!InProbeWindow(s_idx, f_idx)) {
      key = candidate;
      break;
    }
  }
  ASSERT_NE(key, static_cast<Key_t>(0))
      << "no candidate key with a disjoint s_idx slot";

  const Value_t old_value = 0x1111;
  const Value_t new_value = 0x2222;
  cceh.Put(key, old_value, 0);
  Value_t got = 0;
  cceh.Get(key, got, 0);
  ASSERT_EQ(got, old_value);

  const PageID_t segment_page_id = ReadSegmentPageIdFor(path, key);
  ASSERT_NE(segment_page_id, INVALID_PAGE);
  const size_t s_idx = CcehSIdx(key);

  // Move the only stored copy of `key` into the s_idx window and leave its
  // former f_idx slot INVALID.
  size_t copies      = 0;
  size_t source_loc  = 0;
  Value_t stored_val = NONE;
  {
    auto* segment =
        static_cast<Segment*>(cceh.io_backend->GetPage(segment_page_id));
    ASSERT_NE(segment, nullptr);
    for (size_t loc = 0; loc < Segment::kNumSlot; ++loc) {
      if (segment->bucket[loc].key == key) {
        ++copies;
        source_loc = loc;
      }
    }
    if (copies == 1) {
      stored_val                        = segment->bucket[source_loc].value;
      segment->bucket[source_loc].key   = INVALID;
      segment->bucket[source_loc].value = NONE;
      segment->bucket[s_idx].key        = key;
      segment->bucket[s_idx].value      = stored_val;
    }
    cceh.io_backend->Unpin(segment_page_id, segment, copies == 1);
  }
  ASSERT_EQ(copies, 1u) << "key must be stored exactly once after Put";
  ASSERT_EQ(stored_val, old_value);
  ASSERT_TRUE(InProbeWindow(source_loc, CcehFIdx(key)));

  cceh.Get(key, got, 0);
  ASSERT_EQ(got, old_value) << "crafted s_idx layout must stay readable";

  Key_t batch_key         = key;
  Value_t batch_value     = new_value;
  Value_t batch_old_value = 0xbadbadbadULL;
  cceh.BatchPutWithOld(
      base::ConstArray<Key_t>(&batch_key, 1),
      &batch_value,
      &batch_old_value,
      0);

  EXPECT_EQ(batch_old_value, old_value)
      << "old handle of an s_idx key was lost";
  cceh.Get(key, got, 0);
  EXPECT_EQ(got, new_value);

  // Exactly one copy of the key may exist: a duplicate written into the empty
  // f_idx slot would shadow the s_idx copy. Clear the single copy afterwards to
  // emulate the delete this index does not support yet.
  size_t remaining = 0;
  size_t copy_loc  = 0;
  Value_t copy_val = NONE;
  {
    auto* segment =
        static_cast<Segment*>(cceh.io_backend->GetPage(segment_page_id));
    ASSERT_NE(segment, nullptr);
    for (size_t loc = 0; loc < Segment::kNumSlot; ++loc) {
      if (segment->bucket[loc].key == key) {
        ++remaining;
        copy_loc = loc;
      }
    }
    if (remaining == 1) {
      copy_val                        = segment->bucket[copy_loc].value;
      segment->bucket[copy_loc].key   = INVALID;
      segment->bucket[copy_loc].value = NONE;
    }
    cceh.io_backend->Unpin(segment_page_id, segment, remaining == 1);
  }
  EXPECT_EQ(remaining, 1u) << "BatchPutWithOld inserted a duplicate copy";
  EXPECT_EQ(copy_val, new_value);
  EXPECT_EQ(copy_loc, s_idx) << "the s_idx copy must be updated in place";

  cceh.Get(key, got, 0);
  EXPECT_EQ(got, NONE) << "a leftover duplicate copy survived the clear";
}

// Companion to BatchPutWithOldFindsKeyStoredInSecondaryWindow: if a key lives
// at the tail of its primary f_idx probe window while slot 0 of f_idx is
// INVALID, TryInsertIntoSegment must still update the existing entry in place
// instead of inserting a duplicate at slot 0 and dropping the prior handle.
TEST_F(CCEHTest, BatchPutWithOldHandlesKeyAtEndOfPrimaryProbeWindow) {
  const std::string path =
      config.json_config_.at("file_path").get<std::string>();
  CCEH cceh(config);

  const Key_t key         = 4242;
  const Value_t old_value = 0x3333;
  const Value_t new_value = 0x4444;
  cceh.Put(key, old_value, 0);

  const PageID_t segment_page_id = ReadSegmentPageIdFor(path, key);
  ASSERT_NE(segment_page_id, INVALID_PAGE);

  const size_t f_idx       = CcehFIdx(key);
  const size_t window_len  = kNumPairPerCacheLine * kNumCacheLine;
  const size_t target_tail = (f_idx + window_len - 1) % Segment::kNumSlot;

  size_t copies = 0;
  {
    auto* segment =
        static_cast<Segment*>(cceh.io_backend->GetPage(segment_page_id));
    ASSERT_NE(segment, nullptr);
    size_t source_loc = 0;
    for (size_t loc = 0; loc < Segment::kNumSlot; ++loc) {
      if (segment->bucket[loc].key == key) {
        ++copies;
        source_loc = loc;
      }
    }
    if (copies == 1) {
      segment->bucket[source_loc].key    = INVALID;
      segment->bucket[source_loc].value  = NONE;
      segment->bucket[f_idx].key         = INVALID;
      segment->bucket[f_idx].value       = NONE;
      segment->bucket[target_tail].key   = key;
      segment->bucket[target_tail].value = old_value;
    }
    cceh.io_backend->Unpin(segment_page_id, segment, copies == 1);
  }
  ASSERT_EQ(copies, 1u);

  Key_t batch_key         = key;
  Value_t batch_value     = new_value;
  Value_t batch_old_value = 0xdeadbeefULL;
  cceh.BatchPutWithOld(
      base::ConstArray<Key_t>(&batch_key, 1),
      &batch_value,
      &batch_old_value,
      0);

  EXPECT_EQ(batch_old_value, old_value);
  Value_t got = NONE;
  cceh.Get(key, got, 0);
  EXPECT_EQ(got, new_value);

  size_t remaining = 0;
  size_t found_loc = 0;
  {
    auto* segment =
        static_cast<Segment*>(cceh.io_backend->GetPage(segment_page_id));
    ASSERT_NE(segment, nullptr);
    for (size_t loc = 0; loc < Segment::kNumSlot; ++loc) {
      if (segment->bucket[loc].key == key) {
        ++remaining;
        found_loc = loc;
      }
    }
    cceh.io_backend->Unpin(segment_page_id, segment, false);
  }
  EXPECT_EQ(remaining, 1u) << "BatchPutWithOld created a duplicate at f_idx";
  EXPECT_EQ(found_loc, target_tail);
}

// Verify that commit-after-write directory expansion persists all directory
// pages, the relocated DirectoryHeader, and RootPage across reopen recovery,
// and that subsequent BatchPutWithOld calls see the recovered prior handles.
TEST_F(CCEHTest, DirectoryExpansionPersistsAcrossRecoveryAndBatchPutWithOld) {
  const std::string path = UniqueTestFilePath("expand_recovery");
  std::filesystem::remove(path);

  constexpr size_t kNumKeys = 16384;
  std::vector<Key_t> keys(kNumKeys);
  std::vector<Value_t> values(kNumKeys);
  for (size_t i = 0; i < kNumKeys; ++i) {
    keys[i]   = 100000 + i;
    values[i] = 1000 + i;
  }

  size_t expanded_depth      = 0;
  PageID_t expanded_hdr_page = INVALID_PAGE;
  {
    CCEH cceh(MakeConfig(path, /*recover=*/false));
    const RootPage initial_root = ReadRootPage(path);
    const DirectoryHeader initial_hdr =
        ReadDirectoryHeader(path, initial_root.root_header_page_id);

    cceh.BatchPut(
        base::ConstArray<Key_t>(keys.data(), keys.size()), values.data(), 0);

    const RootPage after_root = ReadRootPage(path);
    const DirectoryHeader after_hdr =
        ReadDirectoryHeader(path, after_root.root_header_page_id);
    expanded_depth    = after_hdr.depth;
    expanded_hdr_page = after_root.root_header_page_id;
    ASSERT_GT(after_hdr.depth, initial_hdr.depth)
        << "workload must force at least one directory expansion";
    ASSERT_NE(after_root.root_header_page_id, initial_root.root_header_page_id)
        << "directory expansion must relocate DirectoryHeader";
  }

  {
    CCEH recovered(MakeConfig(path, /*recover=*/true));
    const RootPage reopened_root = ReadRootPage(path);
    EXPECT_EQ(reopened_root.root_header_page_id, expanded_hdr_page);
    EXPECT_EQ(
        ReadDirectoryHeader(path, reopened_root.root_header_page_id).depth,
        expanded_depth);

    std::vector<Value_t> got(kNumKeys, NONE);
    recovered.BatchGet(
        base::ConstArray<Key_t>(keys.data(), keys.size()), got.data(), 0);
    for (size_t i = 0; i < kNumKeys; ++i) {
      ASSERT_EQ(got[i], values[i]) << "recovered mismatch at idx=" << i;
    }

    // Overwrite a slice via BatchPutWithOld and assert prior handles match.
    constexpr size_t kUpdateCount = 512;
    std::vector<Key_t> upd_keys(keys.begin(), keys.begin() + kUpdateCount);
    std::vector<Value_t> new_vals(kUpdateCount);
    std::vector<Value_t> old_vals(kUpdateCount, 0xbadULL);
    for (size_t i = 0; i < kUpdateCount; ++i) {
      new_vals[i] = 900000 + i;
    }
    recovered.BatchPutWithOld(
        base::ConstArray<Key_t>(upd_keys.data(), upd_keys.size()),
        new_vals.data(),
        old_vals.data(),
        0);
    for (size_t i = 0; i < kUpdateCount; ++i) {
      ASSERT_EQ(old_vals[i], values[i]) << "old handle mismatch at idx=" << i;
      Value_t v = NONE;
      recovered.Get(upd_keys[i], v, 0);
      ASSERT_EQ(v, new_vals[i]);
    }
  }

  std::filesystem::remove(path);
}

TEST_F(CCEHTest, BatchDeleteRemovesExistingAndReportsMissing) {
  const std::string path = UniqueTestFilePath("batch_delete");
  std::filesystem::remove(path);
  {
    CCEH cceh(MakeConfig(path, /*recover=*/false));
    constexpr size_t kNumKeys = 1024;
    std::vector<Key_t> keys(kNumKeys);
    std::vector<Value_t> values(kNumKeys);
    for (size_t i = 0; i < kNumKeys; ++i) {
      keys[i]   = 50000 + i;
      values[i] = 7000 + i;
    }
    cceh.BatchPut(
        base::ConstArray<Key_t>(keys.data(), keys.size()), values.data(), 0);

    std::vector<Key_t> del_keys;
    std::vector<Value_t> expected_old;
    std::vector<DeleteStatus> expected_status;
    for (size_t i = 0; i < kNumKeys; i += 2) {
      del_keys.push_back(keys[i]);
      expected_old.push_back(values[i]);
      expected_status.push_back(DeleteStatus::kDeleted);
    }
    del_keys.push_back(99999999ULL);
    expected_old.push_back(NONE);
    expected_status.push_back(DeleteStatus::kNotFound);

    std::vector<DeleteStatus> statuses(
        del_keys.size(), DeleteStatus::kNotFound);
    std::vector<Value_t> old_values(del_keys.size(), 0xbadULL);
    cceh.BatchDelete(base::ConstArray<Key_t>(del_keys.data(), del_keys.size()),
                     statuses.data(),
                     old_values.data(),
                     0);

    for (size_t i = 0; i < del_keys.size(); ++i) {
      EXPECT_EQ(statuses[i], expected_status[i]) << "idx=" << i;
      EXPECT_EQ(old_values[i], expected_old[i]) << "idx=" << i;
    }
    for (size_t i = 0; i < kNumKeys; ++i) {
      Value_t got = 0xbadULL;
      cceh.Get(keys[i], got, 0);
      if (i % 2 == 0) {
        EXPECT_EQ(got, NONE) << "deleted key still visible: " << keys[i];
      } else {
        EXPECT_EQ(got, values[i]) << "kept key mismatch: " << keys[i];
      }
    }
  }
  std::filesystem::remove(path);
}

TEST_F(CCEHTest, SegmentSplitCuckooDoesNotDropKeys) {
  const std::string path = UniqueTestFilePath("split_cuckoo");
  std::filesystem::remove(path);
  {
    CCEH cceh(MakeConfig(path, /*recover=*/false));
    constexpr size_t kNumKeys = 8192;
    std::vector<Key_t> keys(kNumKeys);
    std::vector<Value_t> values(kNumKeys);
    for (size_t i = 0; i < kNumKeys; ++i) {
      keys[i]   = 1 + i * 3;
      values[i] = 20000 + i;
    }
    cceh.BatchPut(
        base::ConstArray<Key_t>(keys.data(), keys.size()), values.data(), 0);
    std::vector<Value_t> got(kNumKeys, NONE);
    cceh.BatchGet(
        base::ConstArray<Key_t>(keys.data(), keys.size()), got.data(), 0);
    for (size_t i = 0; i < kNumKeys; ++i) {
      EXPECT_EQ(got[i], values[i]) << "key lost or corrupted at idx=" << i;
    }
  }
  std::filesystem::remove(path);
}