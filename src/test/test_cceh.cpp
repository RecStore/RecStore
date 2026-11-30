#include "storage/index/ssd/CCEH.h"
#include "test_io_uring_helper.h"
#include "gtest/gtest.h"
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
  // The SSD index has no page-free path; it must report a miss so callers do
  // not retire a value handle, and clear() must not abort the process.
  EXPECT_FALSE(cceh.Delete(key));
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
