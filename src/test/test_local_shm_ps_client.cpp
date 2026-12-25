#include <gtest/gtest.h>

#include <cstdlib>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/mman.h>

#include "base/json.h"
#include "base/tensor.h"
#define private public
#include "ps/local_shm/local_shm_client.h"
#undef private
#include "ps/local_shm/local_shm_queue.h"
#define private public
#include "ps/local_shm/local_shm_server.h"
#undef private

namespace recstore {
namespace {

std::string NormalizeRegionNameForShm(const std::string& region_name) {
  if (!region_name.empty() && region_name.front() == '/') {
    return region_name;
  }
  return "/" + region_name;
}

void RemoveRegionIfExists(const std::string& region_name) {
  ::shm_unlink(NormalizeRegionNameForShm(region_name).c_str());
}

std::string MakeUniqueRegionName(const std::string& prefix) {
  static std::atomic<uint64_t> counter{0};
  return prefix + "_" + std::to_string(::getpid()) + "_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         "_" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
}

class LocalShmPSClientTest : public ::testing::Test {
protected:
  // Runs the server on a worker thread and stops it before the test object is
  // torn down, so an ASSERT failure cannot leave a joinable thread behind.
  class RunningServer {
  public:
    explicit RunningServer(LocalShmParameterServer& server)
        : server_(server), thread_([&server]() { server.Run(); }) {}
    ~RunningServer() {
      server_.Stop();
      if (thread_.joinable()) {
        thread_.join();
      }
    }
    RunningServer(const RunningServer&)            = delete;
    RunningServer& operator=(const RunningServer&) = delete;

  private:
    LocalShmParameterServer& server_;
    std::thread thread_;
  };

  json MakeLocalShmConfig(
      const std::string& region_name,
      uint32_t ready_queue_count       = 1,
      uint32_t ready_queue_burst_limit = 8,
      uint32_t slot_count              = 8,
      uint32_t slot_buffer_bytes       = 1 << 20,
      uint64_t capacity                = 1024,
      uint64_t value_size_bytes        = 16,
      uint64_t dram_capacity_bytes     = 1024 * 16) {
    static std::atomic<uint64_t> storage_counter{0};
    const std::string storage_path =
        "/dev/shm/recstore_lshm_" + std::to_string(::getpid()) + "_" +
        std::to_string(storage_counter.fetch_add(1, std::memory_order_relaxed));
    cleanup_paths_.push_back(storage_path);
    cleanup_region_names_.push_back(region_name);
    std::error_code ec;
    std::filesystem::remove_all(storage_path, ec);
    RemoveRegionIfExists(region_name);
    return {
        {"cache_ps",
         {{"num_threads", 1},
          {"ps_type", "LOCAL_SHM"},
          {"base_kv_config",
           {{"capacity", capacity},
            {"index", {{"type", "DRAM_EXTENDIBLE_HASH"}}},
            {"value",
             {{"type", "DRAM_VALUE_STORE"},
              {"path", storage_path + "/value"},
              {"default_value_size_hint", value_size_bytes},
              {"dram_allocator",
               {{"type", "PERSIST_LOOP_SLAB"},
                {"capacity_bytes", dram_capacity_bytes}}}}}}}}},
        {"local_shm",
         {{"region_name", region_name},
          {"local_rank", 0},
          {"slot_count", slot_count},
          {"ready_queue_count", ready_queue_count},
          {"ready_queue_burst_limit", ready_queue_burst_limit},
          {"slot_buffer_bytes", slot_buffer_bytes},
          {"client_timeout_ms", 1000}}},
    };
  }

  void TearDown() override {
    std::error_code ec;
    for (const auto& path : cleanup_paths_) {
      std::filesystem::remove_all(path, ec);
    }
    for (const auto& region_name : cleanup_region_names_) {
      RemoveRegionIfExists(region_name);
    }
  }

private:
  std::vector<std::string> cleanup_paths_;
  std::vector<std::string> cleanup_region_names_;
};

TEST_F(LocalShmPSClientTest, StoragePathIsScopedToRegionName) {
  const auto config_a = MakeLocalShmConfig("recstore_local_shm_ps_client_a");
  const auto config_b = MakeLocalShmConfig("recstore_local_shm_ps_client_b");

  EXPECT_NE(config_a["cache_ps"]["base_kv_config"]["value"]["path"],
            config_b["cache_ps"]["base_kv_config"]["value"]["path"]);
}

TEST_F(LocalShmPSClientTest, FactoryClientTypeCanBeConstructed) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_factory"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });

  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  EXPECT_EQ(client.InitEmbeddingTable("table_a", {128, 4}), 0);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, InitCreatesOneRuntimePerReadyQueue) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_multi_queue"),
      /*ready_queue_count=*/2);
  LocalShmParameterServer server;

  server.Init(config);

  ASSERT_EQ(server.runtimes_.size(), 2u);
  ASSERT_NE(server.runtimes_[0], nullptr);
  ASSERT_NE(server.runtimes_[1], nullptr);
  EXPECT_EQ(server.runtimes_[0]->ready_queue_id_, 0u);
  EXPECT_EQ(server.runtimes_[1]->ready_queue_id_, 1u);
}

TEST_F(LocalShmPSClientTest,
       ExplicitNumThreadsOneKeepsDefaultReadyQueueCountAtOne) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_one_thread"));
  config["cache_ps"]["num_threads"] = 1;
  config["local_shm"].erase("ready_queue_count");

  LocalShmParameterServer server;
  server.Init(config);

  // An explicit num_threads must not be silently raised; the default ready
  // queue count is capped to it so every worker keeps a distinct CachePS tid.
  EXPECT_EQ(server.cache_ps_num_threads(), 1u);
  EXPECT_EQ(server.region_->ready_queue_count(), 1u);
  ASSERT_EQ(server.runtimes_.size(), 1u);

  RunningServer running(server);
  const auto resolved = server.runtimes_[0]->ready_queue_id_;
  EXPECT_EQ(resolved, 0u);
}

TEST_F(LocalShmPSClientTest,
       ExplicitReadyQueueCountAboveNumThreadsRaisesNumThreads) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_queue_above_threads"),
      /*ready_queue_count=*/4);
  config["cache_ps"]["num_threads"] = 2;

  LocalShmParameterServer server;
  server.Init(config);

  // Each ready queue runs a worker with its own tid, so an explicit but too
  // small num_threads is raised to the queue count instead of indexing out of
  // bounds in CachePS.
  EXPECT_EQ(server.region_->ready_queue_count(), 4u);
  EXPECT_EQ(server.cache_ps_num_threads(), 4u);
  ASSERT_EQ(server.runtimes_.size(), 4u);
}

TEST_F(LocalShmPSClientTest, ZeroNumThreadsIsClampedAndWrittenBack) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_zero_threads"));
  config["cache_ps"]["num_threads"] = 0;

  LocalShmParameterServer server;
  server.Init(config);

  // num_threads=0 is clamped to one worker and the clamp is written back so
  // CachePS never receives the raw zero.
  EXPECT_GE(server.cache_ps_num_threads(), 1u);
  EXPECT_EQ(server.cache_ps_num_threads(), 1u);
  EXPECT_EQ(server.region_->ready_queue_count(), 1u);
  ASSERT_EQ(server.runtimes_.size(), 1u);
}

TEST_F(LocalShmPSClientTest, DefaultSlotCountAutoGrowsPastExplicitQueueCount) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_auto_grow"),
      /*ready_queue_count=*/80,
      /*ready_queue_burst_limit=*/8,
      /*slot_count=*/8,
      /*slot_buffer_bytes=*/4096);
  // Omit slot_count so Init takes the auto-grow path.
  config["local_shm"].erase("slot_count");

  LocalShmParameterServer server;
  server.Init(config);

  // The default slot count grows to cover all 80 queues, so the queue/slot
  // mismatch warning never fires for auto-grown defaults.
  EXPECT_EQ(server.region_->ready_queue_count(), 80u);
  EXPECT_EQ(server.region_->slot_count(), 128u);
  ASSERT_EQ(server.runtimes_.size(), 80u);
}

TEST_F(LocalShmPSClientTest, ThreadReadyQueueShardingDefaultsOnAndCanBePinned) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_thread_queues"),
      /*ready_queue_count=*/4);
  LocalShmParameterServer server;
  server.Init(config);

  // Sharding is the default: extra threads spread over the ready queues while
  // the constructing thread keeps the resolved queue.
  LocalShmPSClient sharded_client(config["local_shm"]);
  EXPECT_TRUE(sharded_client.thread_ready_queue_sharding_);
  EXPECT_EQ(sharded_client.CurrentReadyQueueId(),
            sharded_client.ready_queue_id_);

  std::vector<uint32_t> sharded_observed(8, 0);
  std::vector<std::thread> sharded_threads;
  for (std::size_t i = 0; i < sharded_observed.size(); ++i) {
    sharded_threads.emplace_back([&sharded_client, &sharded_observed, i]() {
      sharded_observed[i] = sharded_client.CurrentReadyQueueId();
    });
  }
  for (auto& thread : sharded_threads) {
    thread.join();
  }
  for (const auto queue_id : sharded_observed) {
    EXPECT_LT(queue_id, 4u);
  }
  std::unordered_set<uint32_t> sharded_unique(
      sharded_observed.begin(), sharded_observed.end());
  EXPECT_GT(sharded_unique.size(), 1u);

  // An explicit opt-out keeps every thread on the resolved queue.
  config["local_shm"]["thread_ready_queue_sharding"] = false;
  LocalShmPSClient fixed_client(config["local_shm"]);
  const uint32_t fixed_queue = fixed_client.CurrentReadyQueueId();
  ASSERT_EQ(fixed_queue, fixed_client.ready_queue_id_);

  std::vector<uint32_t> fixed_observed(8, 0);
  std::vector<std::thread> fixed_threads;
  for (std::size_t i = 0; i < fixed_observed.size(); ++i) {
    fixed_threads.emplace_back([&fixed_client, &fixed_observed, i]() {
      fixed_observed[i] = fixed_client.CurrentReadyQueueId();
    });
  }
  for (auto& thread : fixed_threads) {
    thread.join();
  }
  for (const auto queue_id : fixed_observed) {
    EXPECT_EQ(queue_id, fixed_queue);
  }

  // Pinning a queue is a pin for the whole client, so sharding stays off.
  config["local_shm"].erase("thread_ready_queue_sharding");
  config["local_shm"]["ready_queue_index"] = 2;
  LocalShmPSClient pinned_client(config["local_shm"]);
  EXPECT_FALSE(pinned_client.thread_ready_queue_sharding_);
  EXPECT_EQ(pinned_client.ready_queue_id_, 2u);
}

TEST_F(LocalShmPSClientTest, LastRequestProfileCapturesTransportStages) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_profile"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_profile", {128, 4}), 0);

  std::vector<uint64_t> keys    = {1, 3};
  std::vector<float> value_flat = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  base::RecTensor values(value_flat.data(), {2, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);

  std::vector<float> readback(8, 0.0f);
  base::RecTensor read_t(readback.data(), {2, 4});
  ASSERT_EQ(client.GetParameter(key_array, read_t), 0);

  const auto profile = client.GetLastRequestProfile();
  EXPECT_EQ(profile.opcode, static_cast<uint32_t>(LocalOpcode::kGet));
  EXPECT_GT(profile.request_total_us, 0.0);
  EXPECT_GE(profile.acquire_slot_us, 0.0);
  EXPECT_GE(profile.enqueue_us, 0.0);
  EXPECT_GE(profile.wait_us, 0.0);
  EXPECT_GE(profile.release_us, 0.0);
  EXPECT_GE(profile.server_queue_wait_us, 0.0);
  EXPECT_GE(profile.server_backend_us, 0.0);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, RejectsMismatchedLearningRate) {
  const auto config =
      MakeLocalShmConfig(MakeUniqueRegionName("recstore_lr_guard"));
  LocalShmParameterServer server;
  server.Init(config);
  std::thread server_thread([&]() { server.Run(); });
  try {
    LocalShmPSClient client(config["local_shm"]);
    EXPECT_EQ(client.InitEmbeddingTable("lr_guard", {128, 4}), 0);
    std::vector<uint64_t> keys{7};
    std::vector<float> initial{1, 2, 3, 4}, grad{0.1f, 0.1f, 0.1f, 0.1f};
    base::ConstArray<uint64_t> key_array(keys);
    base::RecTensor values(initial.data(), {1, 4});
    base::RecTensor grads(grad.data(), {1, 4});
    EXPECT_EQ(client.PutParameter(key_array, values), 0);
    EXPECT_EQ(client.UpdateParameter("lr_guard", key_array, grads, 0.01f), 0);
    EXPECT_EQ(client.UpdateParameter("lr_guard", key_array, grads, 0.02f), -1);
    EXPECT_EQ(client.UpdateParameter("lr_guard", key_array, grads), 0);
  } catch (...) {
    server.Stop();
    server_thread.join();
    throw;
  }
  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest,
       SparseGradientCommitAggregatesBeforeUpdatingStorage) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_sparse_gradient_commit"));
  LocalShmParameterServer server;
  server.Init(config);
  std::thread server_thread([&]() { server.Run(); });
  try {
    LocalShmPSClient client(config["local_shm"]);
    EXPECT_EQ(client.InitEmbeddingTable("training", {128, 4}), 0);
    std::vector<uint64_t> keys{7};
    std::vector<float> initial{1, 2, 3, 4}, grad{2, 4, 6, 8};
    base::ConstArray<uint64_t> key_array(keys);
    base::RecTensor values(initial.data(), {1, 4});
    base::RecTensor grads(grad.data(), {1, 4});
    EXPECT_EQ(client.PutParameter(key_array, values), 0);
    SparseGradientCommitHeader h;
    h.session = 10;
    h.world   = 2;
    h.dim     = 4;
    h.divisor = 2;
    EXPECT_EQ(client.SparseGradientCommit("training", h, key_array, grads), -1);
    std::vector<float> result(4);
    EXPECT_EQ(client.GetParameterFlat(key_array, result.data(), 1, 4), 0);
    EXPECT_EQ(result, initial);
    h.rank = 1;
    EXPECT_EQ(client.SparseGradientCommit("training", h, key_array, grads), 0);
    EXPECT_EQ(client.GetParameterFlat(key_array, result.data(), 1, 4), 0);
    for (size_t i = 0; i < 4; ++i)
      EXPECT_NEAR(result[i], initial[i] - 0.01f * grad[i], 1e-6);
    EXPECT_EQ(client.SparseGradientCommit("training", h, key_array, grads), 0);
    h.kind = 1;
    base::RecTensor empty({0, 4}, base::DataType::FLOAT32);
    EXPECT_EQ(client.SparseGradientCommit(
                  "training", h, base::ConstArray<uint64_t>(nullptr, 0), empty),
              0);
  } catch (...) {
    server.Stop();
    server_thread.join();
    throw;
  }
  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, PrefetchOwnsKeysAndChunksLargerThanSlots) {
  auto config = MakeLocalShmConfig(MakeUniqueRegionName("recstore_prefetch"));
  config["local_shm"]["slot_buffer_bytes"] = 256;
  LocalShmParameterServer server;
  server.Init(config);
  std::thread server_thread([&]() { server.Run(); });
  try {
    LocalShmPSClient client(config["local_shm"]);
    EXPECT_EQ(client.InitEmbeddingTable("training", {128, 4}), 0);
    std::vector<uint64_t> keys(100);
    std::iota(keys.begin(), keys.end(), 0);
    base::RecTensor initial({100, 4}, base::DataType::FLOAT32);
    for (int i = 0; i < 400; ++i)
      initial.data_as<float>()[i] = i;
    EXPECT_EQ(client.PutParameter(keys, initial), 0);
    const auto id = client.PrefetchParameter(keys);
    std::fill(keys.begin(), keys.end(), 999);
    client.WaitForPrefetch(id);
    EXPECT_TRUE(client.IsPrefetchDone(id));
    base::RecTensor actual({0, 4}, base::DataType::FLOAT32);
    EXPECT_TRUE(client.GetPrefetchResult(id, actual));
    EXPECT_EQ(actual.shape(0), 100);
    for (int i = 0; i < 400; ++i)
      EXPECT_EQ(actual.data_as<float>()[i], i);
    EXPECT_FALSE(client.GetPrefetchResult(id, actual));
  } catch (...) {
    server.Stop();
    server_thread.join();
    throw;
  }
  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, DestructorDrainsInFlightPrefetches) {
  auto config =
      MakeLocalShmConfig(MakeUniqueRegionName("recstore_prefetch_destructor"));
  // Small slots force each prefetch GET into many round trips, and a short free
  // queue keeps the prefetch workers contending while the client is destroyed.
  config["local_shm"]["slot_buffer_bytes"] = 256;
  config["local_shm"]["slot_count"]        = 4;
  LocalShmParameterServer server;
  server.Init(config);
  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  try {
    LocalShmPSClient client(config["local_shm"]);
    EXPECT_EQ(client.InitEmbeddingTable("prefetch_teardown", {128, 4}), 0);
    std::vector<uint64_t> keys(128);
    std::iota(keys.begin(), keys.end(), 0);
    base::RecTensor values({128, 4}, base::DataType::FLOAT32);
    for (int i = 0; i < 128 * 4; ++i)
      values.data_as<float>()[i] = static_cast<float>(i);
    EXPECT_EQ(client.PutParameter(base::ConstArray<uint64_t>(keys), values), 0);
    for (int i = 0; i < 8; ++i)
      client.PrefetchParameter(base::ConstArray<uint64_t>(keys));
    EXPECT_EQ(client.prefetch_map_.size(), 8u);
    // The client is destroyed with all eight futures still unobserved. Its
    // destructor must wait for every async GET before destroying the
    // quarantine state those workers may still touch.
  } catch (...) {
    server.Stop();
    server_thread.join();
    throw;
  }
  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, LastRequestProfileCapturesOpcodePerRequestType) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_profile_opcode"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_profile_opcode", {128, 4}), 0);
  EXPECT_EQ(client.GetLastRequestProfile().opcode,
            static_cast<uint32_t>(LocalOpcode::kInitTable));

  std::vector<uint64_t> keys    = {7, 9};
  std::vector<float> value_flat = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  base::RecTensor values(value_flat.data(), {2, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);
  EXPECT_EQ(client.GetLastRequestProfile().opcode,
            static_cast<uint32_t>(LocalOpcode::kPut));

  std::vector<float> readback(8, 0.0f);
  ASSERT_EQ(client.GetParameterFlat(key_array, readback.data(), 2, 4), 0);
  EXPECT_EQ(client.GetLastRequestProfile().opcode,
            static_cast<uint32_t>(LocalOpcode::kGet));

  std::vector<float> grads = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
  ASSERT_EQ(client.UpdateParameterFlat(
                "table_profile_opcode", key_array, grads.data(), 2, 4),
            0);
  EXPECT_EQ(client.GetLastRequestProfile().opcode,
            static_cast<uint32_t>(LocalOpcode::kUpdateFlat));

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, ReleaseSlotDoesNotUseGlobalFreeDoorbell) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_free_queue_wait"),
      /*ready_queue_count=*/2);
  config["local_shm"]["thread_ready_queue_sharding"] = true;
  LocalShmParameterServer server;
  server.Init(config);
  LocalShmPSClient client(config["local_shm"]);

  ASSERT_TRUE(client.region_.IsOpen());
  auto* control = client.region_.control();
  ASSERT_NE(control, nullptr);
  EXPECT_EQ(control->free_doorbell.load(std::memory_order_acquire), 0u);

  const int slot = client.AcquireSlot();
  ASSERT_GE(slot, 0);
  client.ReleaseSlot(static_cast<uint32_t>(slot));

  EXPECT_EQ(control->free_doorbell.load(std::memory_order_acquire), 0u);
}

TEST_F(LocalShmPSClientTest, PutGetAndUpdateFlatRoundTrip) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_rw"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_b", {128, 4}), 0);

  std::vector<uint64_t> keys    = {1, 5};
  std::vector<float> value_flat = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  base::RecTensor values(value_flat.data(), {2, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);

  std::vector<float> readback(8, 0.0f);
  base::RecTensor read_t(readback.data(), {2, 4});
  ASSERT_EQ(client.GetParameter(key_array, read_t), 0);
  EXPECT_EQ(readback[0], 1.0f);
  EXPECT_EQ(readback[1], 2.0f);
  EXPECT_EQ(readback[4], 5.0f);
  EXPECT_EQ(readback[7], 8.0f);

  std::vector<float> grads = {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f};
  ASSERT_EQ(
      client.UpdateParameterFlat("table_b", key_array, grads.data(), 2, 4), 0);
  ASSERT_EQ(client.GetParameter(key_array, read_t), 0);
  EXPECT_FLOAT_EQ(readback[0], 0.99f);
  EXPECT_FLOAT_EQ(readback[1], 1.99f);
  EXPECT_FLOAT_EQ(readback[4], 4.98f);
  EXPECT_FLOAT_EQ(readback[7], 7.98f);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, UpdateParameterFlatInitializesMissingRows) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_update_missing"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_update_missing", {128, 4}), 0);

  std::vector<uint64_t> keys = {17};
  base::ConstArray<uint64_t> key_array(keys);
  std::vector<float> grads = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_EQ(client.UpdateParameterFlat(
                "table_update_missing", key_array, grads.data(), 1, 4),
            0);

  std::vector<float> readback(4, 0.0f);
  ASSERT_EQ(client.GetParameterFlat(key_array, readback.data(), 1, 4), 0);
  EXPECT_FLOAT_EQ(readback[0], -0.01f);
  EXPECT_FLOAT_EQ(readback[1], -0.02f);
  EXPECT_FLOAT_EQ(readback[2], -0.03f);
  EXPECT_FLOAT_EQ(readback[3], -0.04f);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, GetParameterFlatRoundTripUsesFixedEmbeddingDim) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_flat_get"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_flat", {128, 4}), 0);

  std::vector<uint64_t> keys    = {2, 6};
  std::vector<float> value_flat = {
      2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
  base::RecTensor values(value_flat.data(), {2, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);

  std::vector<float> readback(8, 0.0f);
  ASSERT_EQ(client.GetParameterFlat(key_array, readback.data(), 2, 4), 0);
  EXPECT_EQ(readback[0], 2.0f);
  EXPECT_EQ(readback[1], 3.0f);
  EXPECT_EQ(readback[4], 6.0f);
  EXPECT_EQ(readback[7], 9.0f);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, GetParameterFlatZerosMissingRowsOnly) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_flat_partial_hit"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_partial_hit", {128, 4}), 0);

  std::vector<uint64_t> put_keys = {2};
  std::vector<float> put_flat    = {2.0f, 3.0f, 4.0f, 5.0f};
  base::RecTensor put_values(put_flat.data(), {1, 4});
  base::ConstArray<uint64_t> put_key_array(put_keys);
  ASSERT_EQ(client.PutParameter(put_key_array, put_values), 0);

  std::vector<uint64_t> get_keys = {2, 999};
  base::ConstArray<uint64_t> get_key_array(get_keys);
  std::vector<float> readback(8, -1.0f);
  ASSERT_EQ(client.GetParameterFlat(get_key_array, readback.data(), 2, 4), 0);

  EXPECT_FLOAT_EQ(readback[0], 2.0f);
  EXPECT_FLOAT_EQ(readback[1], 3.0f);
  EXPECT_FLOAT_EQ(readback[2], 4.0f);
  EXPECT_FLOAT_EQ(readback[3], 5.0f);
  EXPECT_FLOAT_EQ(readback[4], 0.0f);
  EXPECT_FLOAT_EQ(readback[5], 0.0f);
  EXPECT_FLOAT_EQ(readback[6], 0.0f);
  EXPECT_FLOAT_EQ(readback[7], 0.0f);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, GetParameterFlatWithFoundReportsPerRowPresence) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_flat_found"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_found", {128, 4}), 0);

  std::vector<uint64_t> put_keys = {2};
  std::vector<float> put_flat    = {2.0f, 3.0f, 4.0f, 5.0f};
  base::RecTensor put_values(put_flat.data(), {1, 4});
  base::ConstArray<uint64_t> put_key_array(put_keys);
  ASSERT_EQ(client.PutParameter(put_key_array, put_values), 0);

  std::vector<uint64_t> get_keys = {2, 999};
  base::ConstArray<uint64_t> get_key_array(get_keys);
  std::vector<float> readback(8, -1.0f);
  std::vector<uint8_t> found(2, 0xFF);
  ASSERT_TRUE(client.GetParameterFlatWithFound(
      get_key_array, readback.data(), found.data(), 2, 4));

  EXPECT_EQ(found[0], 1);
  EXPECT_EQ(found[1], 0);
  EXPECT_FLOAT_EQ(readback[0], 2.0f);
  EXPECT_FLOAT_EQ(readback[3], 5.0f);
  EXPECT_FLOAT_EQ(readback[4], 0.0f);
  EXPECT_FLOAT_EQ(readback[7], 0.0f);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, TimedOutGetQuarantinesItsSlot) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_timeout"));
  config["local_shm"]["client_timeout_ms"] = 20;
  LocalShmParameterServer server;
  server.Init(config);
  // No server thread: every request times out, which is exactly the case that
  // used to hand the slot back while the server could still write into it.
  LocalShmPSClient client(config["local_shm"]);

  std::vector<uint64_t> keys = {1};
  base::ConstArray<uint64_t> key_array(keys);

  LocalShmFlatGetHandle first;
  ASSERT_EQ(client.SubmitGetParameterFlat(key_array, 1, 4, &first), 0);
  const uint32_t first_slot = first.slot_id;
  EXPECT_EQ(client.WaitGetParameterFlat(&first), -1);
  EXPECT_TRUE(first.quarantined);
  // A client-side timeout must not rewrite the shared status_code while the
  // server may still complete this slot.
  EXPECT_EQ(client.region_.slot_header(first_slot)->status_code,
            static_cast<uint32_t>(LocalStatusCode::kOk));
  client.ReleaseGetParameterFlat(&first);
  EXPECT_EQ(client.QuarantinedSlotCount(), 1u);
  // The request never reached the server (still kReady), so the slot must stay
  // quarantined instead of being recycled into the free queue.
  EXPECT_EQ(client.ReclaimQuarantinedSlots(), 0u);
  EXPECT_EQ(client.QuarantinedSlotCount(), 1u);

  LocalShmFlatGetHandle second;
  ASSERT_EQ(client.SubmitGetParameterFlat(key_array, 1, 4, &second), 0);
  EXPECT_NE(second.slot_id, first_slot);
  EXPECT_EQ(client.WaitGetParameterFlat(&second), -1);
  client.ReleaseGetParameterFlat(&second);
}

TEST_F(LocalShmPSClientTest, CompletedQuarantinedSlotReturnsToFreeQueue) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_reclaim"));
  config["local_shm"]["client_timeout_ms"] = 20;
  LocalShmParameterServer server;
  server.Init(config);
  LocalShmPSClient client(config["local_shm"]);

  std::vector<uint64_t> keys = {1};
  base::ConstArray<uint64_t> key_array(keys);

  LocalShmFlatGetHandle handle;
  ASSERT_EQ(client.SubmitGetParameterFlat(key_array, 1, 4, &handle), 0);
  const uint32_t slot_id    = handle.slot_id;
  const uint64_t request_id = handle.request_id;
  ASSERT_EQ(client.WaitGetParameterFlat(&handle), -1);
  client.ReleaseGetParameterFlat(&handle);
  ASSERT_EQ(client.QuarantinedSlotCount(), 1u);

  // Simulate the server finishing the abandoned request after the client gave
  // up: this is the state transition FinishWithStatus() performs. A real server
  // also consumes the ready-queue entry before this point, which is why
  // reclaiming on kDone/kError cannot double-process a request.
  auto* header = client.region_.slot_header(slot_id);
  ASSERT_EQ(header->request_id, request_id);
  header->status_code = static_cast<uint32_t>(LocalStatusCode::kOk);
  header->state.store(
      static_cast<uint32_t>(LocalSlotState::kDone), std::memory_order_release);

  EXPECT_EQ(client.ReclaimQuarantinedSlots(), 1u);
  EXPECT_EQ(client.QuarantinedSlotCount(), 0u);
  EXPECT_EQ(client.ReclaimedQuarantinedSlotCount(), 1u);
  EXPECT_EQ(header->state.load(std::memory_order_acquire),
            static_cast<uint32_t>(LocalSlotState::kFree));
  // A second sweep is a no-op.
  EXPECT_EQ(client.ReclaimQuarantinedSlots(), 0u);
}

TEST_F(LocalShmPSClientTest,
       SubmitWaitAndReleaseGetParameterFlatExposesSlotPayload) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_flat_handle"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_slot", {128, 4}), 0);

  std::vector<uint64_t> keys    = {9, 13};
  std::vector<float> value_flat = {
      9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
  base::RecTensor values(value_flat.data(), {2, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);

  LocalShmFlatGetHandle handle;
  ASSERT_EQ(client.SubmitGetParameterFlat(key_array, 2, 4, &handle), 0);
  ASSERT_NE(handle.slot_id, std::numeric_limits<uint32_t>::max());
  ASSERT_EQ(client.WaitGetParameterFlat(&handle), 0);
  ASSERT_NE(handle.values, nullptr);
  const void* client_payload_base  = nullptr;
  std::size_t client_payload_bytes = 0;
  ASSERT_TRUE(
      client.GetSlotPayloadRegion(&client_payload_base, &client_payload_bytes));
  auto* client_slot_payload =
      static_cast<const uint8_t*>(client_payload_base) +
      AlignUp(config["local_shm"]["slot_buffer_bytes"].get<uint32_t>()) *
          handle.slot_id;
  EXPECT_EQ(handle.values,
            reinterpret_cast<const float*>(
                client_slot_payload + sizeof(uint64_t) * keys.size()));
  ASSERT_EQ(handle.num_rows, 2);
  ASSERT_EQ(handle.embedding_dim, 4);
  ASSERT_EQ(handle.output_bytes, sizeof(float) * 8);

  EXPECT_FLOAT_EQ(handle.values[0], 9.0f);
  EXPECT_FLOAT_EQ(handle.values[1], 10.0f);
  EXPECT_FLOAT_EQ(handle.values[4], 13.0f);
  EXPECT_FLOAT_EQ(handle.values[7], 16.0f);

  client.ReleaseGetParameterFlat(&handle);
  EXPECT_EQ(handle.values, nullptr);
  EXPECT_EQ(handle.num_rows, 0);
  EXPECT_EQ(handle.embedding_dim, 0);
  EXPECT_EQ(handle.output_bytes, 0);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, GetParameterFlatRejectsMismatchedEmbeddingDim) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_flat_dim_mismatch"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_mismatch", {128, 4}), 0);

  std::vector<uint64_t> keys    = {7};
  std::vector<float> value_flat = {7.0f, 8.0f, 9.0f, 10.0f};
  base::RecTensor values(value_flat.data(), {1, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);

  std::vector<float> readback(3, 0.0f);
  EXPECT_EQ(client.GetParameterFlat(key_array, readback.data(), 1, 3), -1);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, UpdateParameterFlatRejectsMismatchedEmbeddingDim) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_update_dim_mismatch"));
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("table_update_mismatch", {128, 4}), 0);

  std::vector<uint64_t> keys    = {11};
  std::vector<float> value_flat = {1.0f, 2.0f, 3.0f, 4.0f};
  base::RecTensor values(value_flat.data(), {1, 4});
  base::ConstArray<uint64_t> key_array(keys);
  ASSERT_EQ(client.PutParameter(key_array, values), 0);

  std::vector<float> grads = {0.1f, 0.2f, 0.3f};
  EXPECT_EQ(client.UpdateParameterFlat(
                "table_update_mismatch", key_array, grads.data(), 1, 3),
            -1);

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, MultiClientUsesIndependentReadyQueues) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_multi"), 2);
  LocalShmParameterServer server;
  server.Init(config);

  std::thread server_thread([&]() { server.Run(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  json client0_config                 = config["local_shm"];
  json client1_config                 = config["local_shm"];
  client0_config["ready_queue_index"] = 0;
  client1_config["ready_queue_index"] = 1;

  LocalShmPSClient client0(client0_config);
  LocalShmPSClient client1(client1_config);
  ASSERT_EQ(client0.InitEmbeddingTable("table_c", {128, 4}), 0);

  std::thread worker0([&]() {
    std::vector<uint64_t> keys    = {1, 3};
    std::vector<float> value_flat = {
        1.0f, 1.0f, 1.0f, 1.0f, 3.0f, 3.0f, 3.0f, 3.0f};
    base::RecTensor values(value_flat.data(), {2, 4});
    base::ConstArray<uint64_t> key_array(keys);
    EXPECT_EQ(client0.PutParameter(key_array, values), 0);
    std::vector<float> readback(8, 0.0f);
    base::RecTensor read_t(readback.data(), {2, 4});
    EXPECT_EQ(client0.GetParameter(key_array, read_t), 0);
    EXPECT_FLOAT_EQ(readback[0], 1.0f);
    EXPECT_FLOAT_EQ(readback[4], 3.0f);
  });

  std::thread worker1([&]() {
    std::vector<uint64_t> keys    = {2, 4};
    std::vector<float> value_flat = {
        2.0f, 2.0f, 2.0f, 2.0f, 4.0f, 4.0f, 4.0f, 4.0f};
    base::RecTensor values(value_flat.data(), {2, 4});
    base::ConstArray<uint64_t> key_array(keys);
    EXPECT_EQ(client1.PutParameter(key_array, values), 0);
    std::vector<float> readback(8, 0.0f);
    base::RecTensor read_t(readback.data(), {2, 4});
    EXPECT_EQ(client1.GetParameter(key_array, read_t), 0);
    EXPECT_FLOAT_EQ(readback[0], 2.0f);
    EXPECT_FLOAT_EQ(readback[4], 4.0f);
  });

  worker0.join();
  worker1.join();

  server.Stop();
  server_thread.join();
}

TEST_F(LocalShmPSClientTest, LocalRankEnvironmentSelectsReadyQueue) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_ps_client_env"), 2);
  config["local_shm"].erase("local_rank");
  LocalShmRegion region;
  ASSERT_TRUE(region.Create(
      config["local_shm"]["region_name"].get<std::string>(), 8, 1 << 20, 2));

  ASSERT_EQ(::setenv("LOCAL_RANK", "1", 1), 0);
  LocalShmPSClient client(config["local_shm"]);

  std::vector<uint64_t> keys;
  base::ConstArray<uint64_t> key_array(keys);
  LocalShmFlatGetHandle handle;
  ASSERT_EQ(client.SubmitGetParameterFlat(key_array, 0, 4, &handle), 0);
  ASSERT_NE(handle.slot_id, LocalShmFlatGetHandle::kInvalidSlotId);

  uint32_t slot_id = 0;
  EXPECT_FALSE(LocalShmQueueDequeue(
      region.ready_queue_header(0), region.ready_queue_cells(0), &slot_id));
  ASSERT_TRUE(LocalShmQueueDequeue(
      region.ready_queue_header(1), region.ready_queue_cells(1), &slot_id));
  EXPECT_EQ(slot_id, handle.slot_id);

  client.ReleaseGetParameterFlat(&handle);
  ::unsetenv("LOCAL_RANK");
}

TEST_F(LocalShmPSClientTest, ServerDrainReadyQueueHonorsBurstLimit) {
  const auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_server_burst"), 2, 2);
  LocalShmRegion region;
  ASSERT_TRUE(region.Create(
      config["local_shm"]["region_name"].get<std::string>(), 8, 1 << 20, 2));

  for (uint32_t slot_id = 0; slot_id < 3; ++slot_id) {
    auto* header   = region.slot_header(slot_id);
    header->opcode = static_cast<uint32_t>(LocalOpcode::kInvalid);
    header->state.store(static_cast<uint32_t>(LocalSlotState::kReady),
                        std::memory_order_release);
    ASSERT_TRUE(LocalShmQueueEnqueue(
        region.ready_queue_header(0), region.ready_queue_cells(0), slot_id));
  }

  LocalShmStoreRuntime runtime(
      &region,
      nullptr,
      /*ready_queue_id=*/0,
      /*worker_tid=*/0,
      /*ready_queue_burst_limit=*/2);
  uint32_t processed = 0;
  EXPECT_TRUE(runtime.DrainReadyQueue(0, &processed));
  EXPECT_EQ(processed, 2U);

  EXPECT_EQ(region.slot_header(0)->state.load(std::memory_order_acquire),
            static_cast<uint32_t>(LocalSlotState::kError));
  EXPECT_EQ(region.slot_header(1)->state.load(std::memory_order_acquire),
            static_cast<uint32_t>(LocalSlotState::kError));
  EXPECT_EQ(region.slot_header(2)->state.load(std::memory_order_acquire),
            static_cast<uint32_t>(LocalSlotState::kReady));

  uint32_t remaining_slot_id = 0;
  EXPECT_TRUE(LocalShmQueueDequeue(
      region.ready_queue_header(0),
      region.ready_queue_cells(0),
      &remaining_slot_id));
  EXPECT_EQ(remaining_slot_id, 2U);
}

TEST_F(LocalShmPSClientTest, DefaultServerSpawnsOneWorkerPerReadyQueue) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_default_queues"));
  // Exercise the default path: no pinned queue geometry and no explicit
  // num_threads, which would cap the default queue count.
  config["cache_ps"].erase("num_threads");
  config["local_shm"].erase("ready_queue_count");
  config["local_shm"].erase("slot_count");
  // Keep the default 64-slot region well within Docker's 64 MiB /dev/shm.
  config["local_shm"]["slot_buffer_bytes"] = 4096;

  LocalShmParameterServer server;
  server.Init(config);

  const unsigned hardware_threads = std::thread::hardware_concurrency();
  const uint32_t expected         = std::max<uint32_t>(
      1, std::min<uint32_t>(8, std::max<uint32_t>(1, hardware_threads / 4)));
  EXPECT_EQ(server.region_->ready_queue_count(), expected);
  EXPECT_EQ(server.cache_ps_num_threads(), expected);
  ASSERT_EQ(server.runtimes_.size(), expected);
  EXPECT_GE(server.region_->slot_count(), expected);
  if (hardware_threads >= 8) {
    EXPECT_GT(server.region_->ready_queue_count(), 1u);
  }
}

TEST_F(LocalShmPSClientTest, ExplicitSingleReadyQueueOverrideIsRespected) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_single_queue"),
      1,
      /*ready_queue_burst_limit=*/8,
      /*slot_count=*/16);
  LocalShmParameterServer server;
  server.Init(config);

  EXPECT_EQ(server.region_->ready_queue_count(), 1u);
  ASSERT_EQ(server.runtimes_.size(), 1u);
}

TEST_F(LocalShmPSClientTest, LargeReadFansOutAcrossReadyQueues) {
  constexpr int64_t kDim      = 128;
  constexpr int64_t kReadRows = 50000;
  constexpr uint32_t kQueues  = 4;
  // 8 slots x 2 MiB = 16 MiB stays comfortably inside Docker's 64 MiB /dev/shm
  // while still fanning 50,000 rows out across all four ready queues.
  constexpr uint32_t kSlotBytes = 2u << 20;
  auto config                   = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_parallel_read"),
      kQueues,
      /*ready_queue_burst_limit=*/16,
      /*slot_count=*/8,
      kSlotBytes,
      /*capacity=*/65536,
      /*value_size_bytes=*/kDim * sizeof(float),
      /*dram_capacity_bytes=*/65536ull * kDim * sizeof(float));
  config["local_shm"]["client_timeout_ms"] = 30000;

  LocalShmParameterServer server;
  server.Init(config);
  RunningServer running_server(server);

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("fanout", {65536, kDim}), 0);

  const auto value_of = [](uint64_t key, int64_t col) {
    return static_cast<float>(key * 13 + static_cast<uint64_t>(col) * 7) *
           0.25f;
  };
  // Keys with key % 5 == 0 stay missing. Every present row is inserted once,
  // then a slice of them again with the same value: duplicate keys are legal
  // in a read batch and must not change the result.
  std::vector<uint64_t> put_keys;
  std::vector<float> put_values;
  put_keys.reserve(static_cast<std::size_t>(kReadRows));
  for (uint64_t key = 0; key < static_cast<uint64_t>(kReadRows); ++key) {
    if (key % 5 != 0) {
      put_keys.push_back(key);
    }
  }
  const std::size_t unique_rows = put_keys.size();
  put_values.reserve((unique_rows + 4000) * kDim);
  for (std::size_t row = 0; row < unique_rows; ++row) {
    const uint64_t key = put_keys[row];
    for (int64_t col = 0; col < kDim; ++col) {
      put_values.push_back(value_of(key, col));
    }
  }
  for (std::size_t dup = 1; dup <= 4000; ++dup) {
    const uint64_t key = put_keys[(dup * 37) % unique_rows];
    put_keys.push_back(key);
    for (int64_t col = 0; col < kDim; ++col) {
      put_values.push_back(value_of(key, col));
    }
  }
  const int64_t put_rows = static_cast<int64_t>(put_keys.size());
  // per_key = 8 + 128 * 4 = 520 bytes -> an 8 MiB slot holds ~16131 rows, so
  // the write below and the read batches span several slots.
  base::RecTensor put_tensor(put_values.data(), {put_rows, kDim});
  ASSERT_EQ(
      client.PutParameter(base::ConstArray<uint64_t>(put_keys), put_tensor), 0);

  std::vector<uint64_t> read_keys(static_cast<std::size_t>(kReadRows));
  std::iota(read_keys.begin(), read_keys.end(), 0);
  base::ConstArray<uint64_t> read_key_array(read_keys);
  std::vector<float> expected(static_cast<std::size_t>(kReadRows) * kDim);
  for (int64_t row = 0; row < kReadRows; ++row) {
    const uint64_t key = read_keys[static_cast<std::size_t>(row)];
    for (int64_t col = 0; col < kDim; ++col) {
      expected[static_cast<std::size_t>(row * kDim + col)] =
          key % 5 == 0 ? 0.0f : value_of(key, col);
    }
  }

  std::vector<uint32_t> dequeue_before(kQueues, 0);
  for (uint32_t q = 0; q < kQueues; ++q) {
    dequeue_before[q] = client.region_.ready_queue_header(q)->dequeue_pos.load(
        std::memory_order_acquire);
  }

  std::vector<float> readback(expected.size(), -1.0f);
  base::RecTensor read_t(readback.data(), {kReadRows, kDim});
  ASSERT_EQ(client.GetParameter(read_key_array, read_t), 0);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_FLOAT_EQ(readback[i], expected[i]) << "flat index " << i;
  }

  std::vector<uint32_t> dequeue_after(kQueues, 0);
  uint32_t advanced_queues = 0;
  for (uint32_t q = 0; q < kQueues; ++q) {
    dequeue_after[q] = client.region_.ready_queue_header(q)->dequeue_pos.load(
        std::memory_order_acquire);
    if (dequeue_after[q] > dequeue_before[q]) {
      ++advanced_queues;
    }
  }
  EXPECT_EQ(advanced_queues, kQueues);

  // Same batch through the flat path.
  std::fill(readback.begin(), readback.end(), -1.0f);
  ASSERT_EQ(
      client.GetParameterFlat(read_key_array, readback.data(), kReadRows, kDim),
      0);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_FLOAT_EQ(readback[i], expected[i]) << "flat index " << i;
  }

  // Same batch with the hit mask.
  std::fill(readback.begin(), readback.end(), -1.0f);
  std::vector<uint8_t> found(static_cast<std::size_t>(kReadRows), 0xFF);
  ASSERT_TRUE(client.GetParameterFlatWithFound(
      read_key_array, readback.data(), found.data(), kReadRows, kDim));
  for (int64_t row = 0; row < kReadRows; ++row) {
    const uint8_t expected_found =
        read_keys[static_cast<std::size_t>(row)] % 5 == 0 ? 0 : 1;
    ASSERT_EQ(found[static_cast<std::size_t>(row)], expected_found)
        << "row " << row;
  }
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_FLOAT_EQ(readback[i], expected[i]) << "flat index " << i;
  }
}

TEST_F(LocalShmPSClientTest, SmallFlatReadStaysOnOneReadyQueue) {
  auto config = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_small_read"),
      /*ready_queue_count=*/4,
      /*ready_queue_burst_limit=*/8,
      /*slot_count=*/8,
      /*slot_buffer_bytes=*/1 << 20,
      /*capacity=*/1024,
      /*value_size_bytes=*/8 * sizeof(float),
      /*dram_capacity_bytes=*/1024ull * 8 * sizeof(float));
  LocalShmParameterServer server;
  server.Init(config);
  RunningServer running_server(server);

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("small", {128, 8}), 0);

  std::vector<uint64_t> keys(512);
  std::iota(keys.begin(), keys.end(), 0);
  std::vector<float> values(keys.size() * 8);
  for (std::size_t row = 0; row < keys.size(); ++row) {
    for (int64_t col = 0; col < 8; ++col) {
      values[row * 8 + col] = static_cast<float>(row + col);
    }
  }
  base::RecTensor put_tensor(values.data(), {512, 8});
  ASSERT_EQ(client.PutParameter(base::ConstArray<uint64_t>(keys), put_tensor),
            0);

  std::vector<uint32_t> before(4, 0);
  for (uint32_t q = 0; q < 4; ++q) {
    before[q] = client.region_.ready_queue_header(q)->dequeue_pos.load(
        std::memory_order_acquire);
  }
  std::vector<float> readback(values.size(), -1.0f);
  ASSERT_EQ(client.GetParameterFlat(
                base::ConstArray<uint64_t>(keys), readback.data(), 512, 8),
            0);
  EXPECT_EQ(readback, values);

  uint32_t advanced_queues = 0;
  for (uint32_t q = 0; q < 4; ++q) {
    const uint32_t after =
        client.region_.ready_queue_header(q)->dequeue_pos.load(
            std::memory_order_acquire);
    if (after > before[q]) {
      ++advanced_queues;
    }
  }
  EXPECT_EQ(advanced_queues, 1u);
}

TEST_F(LocalShmPSClientTest, ConcurrentReadersSurviveTinySlotPool) {
  constexpr int64_t kDim     = 128;
  constexpr int64_t kRows    = 20000;
  constexpr uint32_t kQueues = 4;
  constexpr uint32_t kSlots  = 8;
  constexpr int kThreads     = 8;
  constexpr int kIterations  = 3;
  auto config                = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_slot_pressure"),
      kQueues,
      /*ready_queue_burst_limit=*/8,
      kSlots,
      /*slot_buffer_bytes=*/2u << 20,
      /*capacity=*/65536,
      /*value_size_bytes=*/kDim * sizeof(float),
      /*dram_capacity_bytes=*/65536ull * kDim * sizeof(float));
  config["local_shm"]["client_timeout_ms"] = 5000;

  LocalShmParameterServer server;
  server.Init(config);
  RunningServer running_server(server);

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("pressure", {65536, kDim}), 0);

  std::vector<uint64_t> keys(static_cast<std::size_t>(kRows));
  std::iota(keys.begin(), keys.end(), 0);
  std::vector<float> values(static_cast<std::size_t>(kRows) * kDim);
  for (int64_t row = 0; row < kRows; ++row) {
    for (int64_t col = 0; col < kDim; ++col) {
      values[static_cast<std::size_t>(row * kDim + col)] =
          static_cast<float>(row) + static_cast<float>(col) * 0.5f;
    }
  }
  base::RecTensor put_tensor(values.data(), {kRows, kDim});
  ASSERT_EQ(client.PutParameter(base::ConstArray<uint64_t>(keys), put_tensor),
            0);

  std::atomic<int> failures{0};
  std::vector<std::thread> readers;
  readers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    readers.emplace_back([&client, &keys, &values, &failures]() {
      std::vector<float> readback(values.size(), -1.0f);
      std::vector<uint8_t> found(keys.size(), 0xFF);
      for (int iteration = 0; iteration < kIterations; ++iteration) {
        base::RecTensor read_t(readback.data(), {kRows, kDim});
        if (client.GetParameter(base::ConstArray<uint64_t>(keys), read_t) !=
            0) {
          failures.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (readback != values) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        std::fill(readback.begin(), readback.end(), -1.0f);
        if (!client.GetParameterFlatWithFound(
                base::ConstArray<uint64_t>(keys),
                readback.data(),
                found.data(),
                kRows,
                kDim)) {
          failures.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (readback != values) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        for (const uint8_t hit : found) {
          if (hit != 1) {
            failures.fetch_add(1, std::memory_order_relaxed);
            break;
          }
        }
      }
    });
  }
  for (auto& reader : readers) {
    reader.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

TEST_F(LocalShmPSClientTest, ChunkedPutKeepsLastWriteWinsForDuplicateKeys) {
  constexpr int64_t kRows = 1000;
  constexpr int64_t kDim  = 4;
  auto config             = MakeLocalShmConfig(
      MakeUniqueRegionName("recstore_local_shm_put_lww"),
      /*ready_queue_count=*/1,
      /*ready_queue_burst_limit=*/8,
      /*slot_count=*/8,
      /*slot_buffer_bytes=*/2048,
      /*capacity=*/4096,
      /*value_size_bytes=*/kDim * sizeof(float),
      /*dram_capacity_bytes=*/4096ull * kDim * sizeof(float));
  config["local_shm"]["client_timeout_ms"] = 30000;

  LocalShmParameterServer server;
  server.Init(config);
  RunningServer running_server(server);

  LocalShmPSClient client(config["local_shm"]);
  ASSERT_EQ(client.InitEmbeddingTable("lww", {4096, kDim}), 0);

  std::vector<uint64_t> keys(static_cast<std::size_t>(kRows));
  std::vector<float> values(static_cast<std::size_t>(kRows) * kDim);
  for (int64_t row = 0; row < kRows; ++row) {
    keys[static_cast<std::size_t>(row)] = static_cast<uint64_t>(row % 7);
    for (int64_t col = 0; col < kDim; ++col) {
      values[static_cast<std::size_t>(row * kDim + col)] =
          static_cast<float>(row);
    }
  }
  // per_key = 8 + 16 = 24 bytes, so 2048-byte slots force ~12 chunks and
  // duplicate keys land in different chunks.
  base::RecTensor put_tensor(values.data(), {kRows, kDim});
  ASSERT_EQ(client.PutParameter(base::ConstArray<uint64_t>(keys), put_tensor),
            0);

  std::vector<int64_t> last_row(7, -1);
  for (int64_t row = 0; row < kRows; ++row) {
    last_row[static_cast<std::size_t>(row % 7)] = row;
  }
  std::vector<uint64_t> read_keys = {0, 1, 2, 3, 4, 5, 6};
  std::vector<float> readback(read_keys.size() * kDim, -1.0f);
  ASSERT_EQ(client.GetParameterFlat(base::ConstArray<uint64_t>(read_keys),
                                    readback.data(),
                                    static_cast<int64_t>(read_keys.size()),
                                    kDim),
            0);
  for (std::size_t key = 0; key < read_keys.size(); ++key) {
    for (int64_t col = 0; col < kDim; ++col) {
      EXPECT_FLOAT_EQ(
          readback[key * kDim + col], static_cast<float>(last_row[key]))
          << "key " << key << " col " << col;
    }
  }
}

} // namespace
} // namespace recstore
