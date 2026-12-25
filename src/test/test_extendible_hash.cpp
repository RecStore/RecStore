#include "storage/index/dram/extendible_hash.h"
#include <gtest/gtest.h>
#include <random>
#include <thread>
#include <chrono>
#include <unordered_map>
#include <vector>

BaseKVConfig config{0, {{"initial_capacity", 16}}};

class ExtendibleHashTest : public ::testing::Test {
protected:
  void SetUp() override { hash_table_ = new ExtendibleHash(config); }

  void TearDown() override { delete hash_table_; }

  ExtendibleHash* hash_table_;
};

// 基本插入和查找测试
TEST_F(ExtendibleHashTest, BasicInsertAndGet) {
  Key_t key1     = 123;
  Value_t value1 = 456;

  hash_table_->Put(key1, value1, 0);
  Value_t retrieved;
  hash_table_->Get(key1, retrieved, 0);

  EXPECT_EQ(retrieved, value1);
}

// 测试不存在的键
TEST_F(ExtendibleHashTest, GetNonExistentKey) {
  Key_t key = 999;
  Value_t retrieved;
  hash_table_->Get(key, retrieved, 0);

  EXPECT_EQ(retrieved, NONE);
}

// 测试键值覆盖
TEST_F(ExtendibleHashTest, KeyOverwrite) {
  Key_t key      = 100;
  Value_t value1 = 200;
  Value_t value2 = 300;

  hash_table_->Put(key, value1, 0);
  hash_table_->Put(key, value2, 0);

  Value_t retrieved;
  hash_table_->Get(key, retrieved, 0);
  EXPECT_EQ(retrieved, value2);
}

// 测试多个键值对
TEST_F(ExtendibleHashTest, MultipleInsertAndGet) {
  const int num_pairs = 100;
  std::vector<std::pair<Key_t, Value_t>> test_data;

  // 准备测试数据
  for (int i = 0; i < num_pairs; i++) {
    test_data.emplace_back(i, i * 10);
  }

  // 插入数据
  for (const auto& pair : test_data) {
    hash_table_->Put(pair.first, pair.second, 0);
  }

  // 验证数据
  for (const auto& pair : test_data) {
    Value_t retrieved;
    hash_table_->Get(pair.first, retrieved, 0);
    EXPECT_EQ(retrieved, pair.second) << "Failed for key " << pair.first;
  }
}

// 测试容量和利用率
TEST_F(ExtendibleHashTest, CapacityAndUtilization) {
  // 插入一些数据
  for (Key_t i = 1; i <= 10; i++) {
    hash_table_->Put(i, i * 2, 0);
  }

  size_t capacity    = hash_table_->Capacity();
  double utilization = hash_table_->Utilization();

  EXPECT_GT(capacity, 0);
  EXPECT_GE(utilization, 0.0);
  EXPECT_LE(utilization, 100.0);
}

// 测试扩容行为
TEST_F(ExtendibleHashTest, DirectoryExpansion) {
  const int num_keys = 1000;

  // 插入大量数据以触发扩容
  for (Key_t i = 1; i <= num_keys; i++) {
    hash_table_->Put(i, i, 0);
  }

  // 验证所有数据都能正确检索
  for (Key_t i = 1; i <= num_keys; i++) {
    Value_t retrieved;
    hash_table_->Get(i, retrieved, 0);
    EXPECT_EQ(retrieved, i) << "Failed for key " << i;
  }
}

// 测试随机数据
TEST_F(ExtendibleHashTest, RandomData) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<Key_t> key_dist(1, 10000);
  std::uniform_int_distribution<Value_t> value_dist(1, 100000);

  const int num_operations = 500;
  std::vector<std::pair<Key_t, Value_t>> inserted_data;

  for (int i = 0; i < num_operations; i++) {
    Key_t key     = key_dist(gen);
    Value_t value = value_dist(gen);

    hash_table_->Put(key, value, 0);
    inserted_data.emplace_back(key, value);
  }

  // 验证最后插入的值（因为可能有重复键）
  std::unordered_map<Key_t, Value_t> expected;
  for (const auto& pair : inserted_data) {
    expected[pair.first] = pair.second;
  }

  for (const auto& pair : expected) {
    Value_t retrieved;
    hash_table_->Get(pair.first, retrieved, 0);
    EXPECT_EQ(retrieved, pair.second);
  }
}

// 边界测试 - 特殊键值
TEST_F(ExtendibleHashTest, SpecialKeys) {
  // 测试0值
  hash_table_->Put(0, 42, 0);
  Value_t retrieved;
  hash_table_->Get(0, retrieved, 0);
  EXPECT_EQ(retrieved, 42);

  // 测试最大值
  Key_t max_key     = UINT64_MAX - 10; // 避免使用INVALID和SENTINEL
  Value_t max_value = UINT64_MAX - 10;
  hash_table_->Put(max_key, max_value, 0);
  hash_table_->Get(max_key, retrieved, 0);
  EXPECT_EQ(retrieved, max_value);
}

// 并发测试
TEST_F(ExtendibleHashTest, ConcurrentInsertAndGet) {
  const int num_threads           = 4;
  const int operations_per_thread = 100;
  std::vector<std::thread> threads;

  // 每个线程插入不同范围的键
  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back([this, t, operations_per_thread]() {
      Key_t start_key = t * operations_per_thread;
      for (int i = 0; i < operations_per_thread; i++) {
        Key_t key     = start_key + i;
        Value_t value = key * 2;
        hash_table_->Put(key, value, 0);
      }
    });
  }

  // 等待所有线程完成
  for (auto& thread : threads) {
    thread.join();
  }

  // 验证所有数据
  for (int t = 0; t < num_threads; t++) {
    Key_t start_key = t * operations_per_thread;
    for (int i = 0; i < operations_per_thread; i++) {
      Key_t key              = start_key + i;
      Value_t expected_value = key * 2;
      Value_t retrieved;
      hash_table_->Get(key, retrieved, 0);
      EXPECT_EQ(retrieved, expected_value) << "Thread " << t << ", key " << key;
    }
  }
}

// BatchPut takes one shared-lock acquisition per batch, but keys that land in
// a full block fall back to the split-capable single-key path.
TEST_F(ExtendibleHashTest, BatchPutFallsBackAcrossSplits) {
  constexpr int kBatch = 500;
  // One directory entry: the batch keeps hitting full blocks and must split.
  BaseKVConfig tight{0, {{"initial_capacity", 1}}};
  ExtendibleHash hash(tight);

  std::vector<Key_t> keys(kBatch);
  std::vector<Value_t> values(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    keys[i]   = static_cast<Key_t>(i);
    values[i] = static_cast<Value_t>(i * 7);
  }
  hash.BatchPut(base::ConstArray<Key_t>(keys), values.data(), 0);
  for (int i = 0; i < kBatch; ++i) {
    Value_t got = 0;
    hash.Get(keys[i], got, 0);
    EXPECT_EQ(got, values[i]) << "key=" << keys[i];
  }

  // Overwrite every key and check that the previous handles come back.
  std::vector<Value_t> new_values(kBatch);
  std::vector<Value_t> old_values(kBatch, 0);
  for (int i = 0; i < kBatch; ++i) {
    new_values[i] = static_cast<Value_t>(i + 1000);
  }
  hash.BatchPutWithOld(
      base::ConstArray<Key_t>(keys), new_values.data(), old_values.data(), 0);
  for (int i = 0; i < kBatch; ++i) {
    Value_t got = 0;
    hash.Get(keys[i], got, 0);
    EXPECT_EQ(got, new_values[i]) << "key=" << keys[i];
    EXPECT_EQ(old_values[i], values[i]) << "key=" << keys[i];
  }
}

// Fresh keys inserted via BatchPutWithOld must write kValueHandleNone even
// when the caller passes an uninitialized or reused old_pointers buffer.
TEST_F(ExtendibleHashTest, BatchPutWithOldInitializesFreshKeysToNone) {
  constexpr int kBatch        = 256;
  constexpr Value_t kSentinel = 0xDEADBEEF12345678ULL;
  BaseKVConfig tight{0, {{"initial_capacity", 1}}};
  ExtendibleHash hash(tight);

  // Pre-insert even keys so the batch mixes overwrites and fresh inserts.
  for (int i = 0; i < kBatch; i += 2) {
    Key_t k = static_cast<Key_t>(i);
    hash.Put(k, static_cast<Value_t>(i + 10), 0);
  }

  std::vector<Key_t> keys(kBatch);
  std::vector<Value_t> values(kBatch);
  std::vector<Value_t> old_values(kBatch, kSentinel);
  for (int i = 0; i < kBatch; ++i) {
    keys[i]   = static_cast<Key_t>(i);
    values[i] = static_cast<Value_t>(i + 1000);
  }

  hash.BatchPutWithOld(
      base::ConstArray<Key_t>(keys), values.data(), old_values.data(), 0);
  for (int i = 0; i < kBatch; ++i) {
    Value_t got = 0;
    hash.Get(keys[i], got, 0);
    EXPECT_EQ(got, values[i]) << "key=" << keys[i];
    if (i % 2 == 0) {
      EXPECT_EQ(old_values[i], static_cast<Value_t>(i + 10)) << "key=" << i;
    } else {
      EXPECT_EQ(old_values[i], kValueHandleNone) << "key=" << i;
    }
  }
}

// 内存使用测试
TEST_F(ExtendibleHashTest, MemoryUsage) {
  const int num_keys = 1000;

  // 插入数据前的容量
  size_t initial_capacity = hash_table_->Capacity();

  // 插入数据
  for (Key_t i = 1; i <= num_keys; i++) {
    hash_table_->Put(i, i, 0);
  }

  size_t final_capacity = hash_table_->Capacity();
  double utilization    = hash_table_->Utilization();

  // 验证容量增长
  EXPECT_GE(final_capacity, initial_capacity);

  // 验证利用率合理
  EXPECT_GT(utilization, 0.0);
  EXPECT_LE(utilization, 100.0);

  std::cout << "Memory usage test:\n";
  std::cout << "Initial capacity: " << initial_capacity << "\n";
  std::cout << "Final capacity: " << final_capacity << "\n";
  std::cout << "Utilization: " << utilization << "%\n";
}

// 哈希冲突测试
TEST_F(ExtendibleHashTest, HashCollisions) {
  // 使用会产生相同哈希值的键（这取决于具体的哈希函数实现）
  // 这里我们插入大量连续的键来增加冲突概率
  const int num_keys = 256; // 选择一个可能导致哈希冲突的数量

  for (Key_t i = 0; i < num_keys; i++) {
    hash_table_->Put(i, i * 3, 0);
  }

  // 验证所有键都能正确检索
  for (Key_t i = 0; i < num_keys; i++) {
    Value_t retrieved;
    hash_table_->Get(i, retrieved, 0);
    EXPECT_EQ(retrieved, i * 3) << "Failed for key " << i;
  }
}

// 16 threads filling a fresh directory keep landing on blocks that need a
// split, so the insert/split hand-off is exercised under contention.
TEST_F(ExtendibleHashTest, ConcurrentSplitsKeepAllKeys) {
  // One directory entry: every key starts in the same block, so all threads
  // contend on the same split.
  BaseKVConfig tight{0, {{"initial_capacity", 1}}};
  ExtendibleHash hash(tight);
  const int num_threads           = 16;
  const int operations_per_thread = 5000;
  std::vector<std::thread> threads;

  for (int t = 0; t < num_threads; t++) {
    threads.emplace_back([&hash, t, operations_per_thread]() {
      for (int i = 0; i < operations_per_thread; i++) {
        Key_t key = static_cast<Key_t>(t * operations_per_thread + i);
        hash.Put(key, key + 1, t);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  for (int t = 0; t < num_threads; t++) {
    for (int i = 0; i < operations_per_thread; i++) {
      Key_t key     = static_cast<Key_t>(t * operations_per_thread + i);
      Value_t value = 0;
      hash.Get(key, value, t);
      ASSERT_EQ(value, key + 1) << "key=" << key;
    }
  }
}
TEST(ExtendibleHashLeakTest, DestructionReleasesEveryBlock) {
  const int64_t live_before = Block::LiveBlockCount().load();
  {
    BaseKVConfig config{0, {{"initial_capacity", 16}}};
    ExtendibleHash hash(config);
    for (int i = 0; i < 20000; ++i) {
      Key_t key = static_cast<Key_t>(i);
      hash.Put(key, key + 1, 0);
    }
    // Every split used to leak the old block (and the two-pointer array); the
    // live count must match what the directory can still reach.
    EXPECT_EQ(Block::LiveBlockCount().load(),
              live_before + static_cast<int64_t>(hash.UniqueBlocks()));
  }
  EXPECT_EQ(Block::LiveBlockCount().load(), live_before);
}

// BatchGet holds one thread-local shard shared for a whole batch while
// BatchPutWithOld may need a split and therefore takes all 64 shards
// exclusively. Drive both at once against a directory that keeps doubling: if a
// structural writer missed a shard, or a reader kept reading a freed directory
// array / Block, this shows up as a wrong or missing value (or a crash).
TEST_F(ExtendibleHashTest, BatchReadersExcludeStructuralWriters) {
  BaseKVConfig tight{0, {{"initial_capacity", 1}}};
  ExtendibleHash hash(tight);
  constexpr int kStableKeys       = 4096;
  constexpr int kWriterCount      = 4;
  constexpr int kBatchSize        = 256;
  constexpr int kBatchesPerWriter = 48;

  // Immutable keys that readers hammer for the whole test. Their values never
  // change, so any mismatch is a torn read or a use-after-free of a block.
  for (int i = 0; i < kStableKeys; ++i) {
    Key_t key = static_cast<Key_t>(i);
    hash.Put(key, static_cast<Value_t>(key * 3 + 1), 0);
  }
  const size_t capacity_before = hash.Capacity();

  std::atomic<bool> stop{false};
  std::atomic<int> reader_mismatches{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < 3; ++r) {
    readers.emplace_back([&] {
      std::vector<Key_t> keys(kStableKeys);
      for (int i = 0; i < kStableKeys; ++i)
        keys[i] = static_cast<Key_t>(i);
      std::vector<Value_t> values(kStableKeys);
      while (!stop.load(std::memory_order_relaxed)) {
        hash.BatchGet(base::ConstArray<Key_t>(keys), values.data(), 0);
        for (int i = 0; i < kStableKeys; ++i) {
          if (values[i] != static_cast<Value_t>(static_cast<Key_t>(i) * 3 + 1))
            reader_mismatches.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  // Writers only insert fresh keys, which forces bucket splits and directory
  // doubling while the readers keep their batch lock held.
  std::vector<std::thread> writers;
  for (int w = 0; w < kWriterCount; ++w) {
    writers.emplace_back([&, w] {
      std::vector<Key_t> keys(kBatchSize);
      std::vector<Value_t> values(kBatchSize);
      std::vector<Value_t> old_values(kBatchSize, kValueHandleNone);
      for (int b = 0; b < kBatchesPerWriter; ++b) {
        for (int i = 0; i < kBatchSize; ++i) {
          Key_t key = static_cast<Key_t>(
              kStableKeys + (w * kBatchesPerWriter + b) * kBatchSize + i);
          keys[i]   = key;
          values[i] = static_cast<Value_t>(key * 5 + 2);
        }
        hash.BatchPutWithOld(
            base::ConstArray<Key_t>(keys), values.data(), old_values.data(), 0);
        for (int i = 0; i < kBatchSize; ++i)
          ASSERT_EQ(old_values[i], kValueHandleNone) << "key=" << keys[i];
      }
    });
  }
  for (auto& writer : writers)
    writer.join();
  stop.store(true, std::memory_order_relaxed);
  for (auto& reader : readers)
    reader.join();

  EXPECT_EQ(reader_mismatches.load(), 0);
  // Directory growth actually happened, so the writers did take the structural
  // path that the readers must be excluded from.
  EXPECT_GT(hash.Capacity(), capacity_before);
  for (int w = 0; w < kWriterCount; ++w) {
    for (int b = 0; b < kBatchesPerWriter; ++b) {
      for (int i = 0; i < kBatchSize; ++i) {
        Key_t key = static_cast<Key_t>(
            kStableKeys + (w * kBatchesPerWriter + b) * kBatchSize + i);
        Value_t value = 0;
        hash.Get(key, value, 0);
        ASSERT_EQ(value, static_cast<Value_t>(key * 5 + 2)) << "key=" << key;
      }
    }
  }
}

TEST_F(ExtendibleHashTest, ReadersStayValidWhileWritersSplit) {
  BaseKVConfig tight{0, {{"initial_capacity", 1}}};
  ExtendibleHash hash(tight);
  constexpr int kBaseKeys     = 4000;
  constexpr int kNewPerWriter = 20000;
  constexpr int kWriterCount  = 2;

  for (int i = 0; i < kBaseKeys; ++i) {
    Key_t key = static_cast<Key_t>(i);
    hash.Put(key, key * 3 + 1, 0);
  }

  std::atomic<bool> stop{false};
  std::atomic<int> mismatches{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < 2; ++r) {
    readers.emplace_back([&] {
      while (!stop.load(std::memory_order_relaxed)) {
        for (int i = 0; i < kBaseKeys; ++i) {
          Key_t key     = static_cast<Key_t>(i);
          Value_t value = 0;
          hash.Get(key, value, 0);
          if (value != static_cast<Value_t>(key * 3 + 1))
            mismatches.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  std::vector<std::thread> writers;
  for (int w = 0; w < kWriterCount; ++w) {
    writers.emplace_back([&, w] {
      for (int i = 0; i < kNewPerWriter; ++i) {
        Key_t key = static_cast<Key_t>(kBaseKeys + w * kNewPerWriter + i);
        hash.Put(key, key * 3 + 1, 0);
      }
    });
  }
  for (auto& writer : writers)
    writer.join();
  stop.store(true, std::memory_order_relaxed);
  for (auto& reader : readers)
    reader.join();

  EXPECT_EQ(mismatches.load(), 0);
  for (int w = 0; w < kWriterCount; ++w) {
    for (int i = 0; i < kNewPerWriter; ++i) {
      Key_t key     = static_cast<Key_t>(kBaseKeys + w * kNewPerWriter + i);
      Value_t value = 0;
      hash.Get(key, value, 0);
      ASSERT_EQ(value, static_cast<Value_t>(key * 3 + 1));
    }
  }
}

// The splitter must wait for the inserters already inside the block instead of
// giving up on the first failed CAS. With 16 threads the retry loop could never
// observe `sema == 0`, and a load of one million keys spun there forever
// (`Block::Split` returned nullptr, so every thread went back to RETRY). New
// inserters now step back on `splitting`, so the wait terminates.
TEST(ExtendibleHashBlockTest, SplitWaitsForActiveInserter) {
  const size_t slots = Block::kNumSlot;
  Block block(4);
  for (size_t i = 0; i < slots; ++i) {
    block._[i].key   = static_cast<Key_t>(i) + 1;
    block._[i].value = 1;
  }

  // An inserter is already inside the block when the split starts, and leaves
  // after 50 ms. Without the wait the splitter bails out immediately.
  __atomic_store_n(&block.sema, int64_t{1}, __ATOMIC_RELEASE);
  std::thread leaver([&block]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    __atomic_store_n(&block.sema, int64_t{0}, __ATOMIC_RELEASE);
  });
  const auto start  = std::chrono::steady_clock::now();
  Block** split     = block.Split();
  const auto waited = std::chrono::steady_clock::now() - start;
  leaver.join();

  ASSERT_NE(split, nullptr);
  EXPECT_GE(
      std::chrono::duration_cast<std::chrono::milliseconds>(waited).count(),
      40);
  delete split[0];
  delete split[1];
  delete[] split;
}

// The splitter must release the announcement when it returns, not only when it
// bails out. An in-place split keeps `this` as split[0] and the directory keeps
// pointing at it, so a stale flag makes every later insert return -2 and spin
// in `ExtendibleHash::Insert` forever.
TEST(ExtendibleHashBlockTest, SplitReleasesSplittingFlag) {
  Block block(4);
  for (size_t i = 0; i < Block::kNumSlot; ++i) {
    block._[i].key   = static_cast<Key_t>(i) + 1;
    block._[i].value = 1;
  }

  Block** split = block.Split();
  ASSERT_NE(split, nullptr);
  EXPECT_FALSE(block.splitting.load(std::memory_order_acquire));
  EXPECT_FALSE(split[0]->splitting.load(std::memory_order_acquire));
  delete split[0];
  delete split[1];
  delete[] split;
}

TEST(ExtendibleHashRegressionTest, NonPowerOfTwoInitialCapacityDoesNotSpin) {
  BaseKVConfig config;
  config.json_config_ = {{"initial_capacity", 1000}};
  ExtendibleHash index(config);

  for (Key_t key = 1; key <= 2000; ++key) {
    index.Put(key, key * 10, 0);
  }
  for (Key_t key = 1; key <= 2000; ++key) {
    Value_t value = 0;
    index.Get(key, value, 0);
    EXPECT_EQ(value, key * 10) << "key=" << key;
  }
}

TEST(ExtendibleHashRegressionTest, EmptyBatchGetAndBatchPutAreNoOps) {
  BaseKVConfig config;
  config.json_config_ = {{"initial_capacity", 16}};
  ExtendibleHash index(config);
  std::vector<Key_t> empty_keys;
  base::ConstArray<Key_t> keys_view(empty_keys);
  index.BatchGet(keys_view, nullptr, 0);
  index.BatchPut(keys_view, nullptr, 0);
  index.BatchPutWithOld(keys_view, nullptr, nullptr, 0);
  SUCCEED();
}

TEST(ExtendibleHashBlockTest, ConcurrentDuplicateInsertDoesNotDuplicateSlots) {
  Block block(4);
  constexpr int kThreads = 8;
  constexpr Key_t kKey   = 42;
  std::atomic<bool> go{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&block, &go, t]() {
      while (!go.load(std::memory_order_acquire)) {
      }
      Key_t key = kKey;
      block.Insert(key, static_cast<Value_t>(t + 1), 0, nullptr);
    });
  }
  go.store(true, std::memory_order_release);
  for (auto& th : threads) {
    th.join();
  }
  int matches = 0;
  for (size_t i = 0; i < Block::kNumSlot; ++i) {
    if (block._[i].key == kKey) {
      ++matches;
    }
  }
  EXPECT_EQ(matches, 1);
}
