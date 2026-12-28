#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/json.h"
#include "ps/base/dist_sharded_client.h"
#include "brpc_ps_client.h"

using json = nlohmann::json;

namespace recstore {

/**
 * @brief Distributed bRPC parameter-server client
 *
 * Many-to-many connections; routes keys to shards via a hash function.
 * Server list and hash method come from JSON config. All logic lives in
 * DistributedShardedClient<BRPCParameterClient>.
 */
class DistributedBRPCParameterClient
    : public DistributedShardedClient<BRPCParameterClient> {
public:
  explicit DistributedBRPCParameterClient(json config)
      : DistributedShardedClient<BRPCParameterClient>(
            std::move(config), "BRPC") {}

  ~DistributedBRPCParameterClient() override {
    std::unordered_map<uint64_t, std::future<int>> pending;
    {
      std::lock_guard<std::mutex> lk(async_update_mu_);
      pending.swap(pending_updates_);
    }
    for (auto& kv : pending) {
      if (kv.second.valid()) {
        kv.second.wait();
      }
    }
  }

  uint64_t SubmitUpdateParameterAsync(
      const std::string& table_name,
      const base::ConstArray<uint64_t>& keys,
      const base::RecTensor& grads,
      float learning_rate = 0.0f) override {
    if (keys.Size() == 0) {
      const uint64_t id =
          next_update_id_.fetch_add(1, std::memory_order_relaxed);
      std::promise<int> done;
      done.set_value(0);
      std::lock_guard<std::mutex> lk(async_update_mu_);
      pending_updates_.emplace(id, done.get_future());
      return id;
    }
    if (grads.dtype() != base::DataType::FLOAT32 || grads.dim() != 2 ||
        grads.shape(0) != static_cast<int64_t>(keys.Size()) ||
        grads.data() == nullptr) {
      throw std::invalid_argument(
          "SubmitUpdateParameterAsync: keys and grads shape mismatch");
    }
    std::vector<uint64_t> owned_keys(keys.Data(), keys.Data() + keys.Size());
    const int64_t rows = grads.shape(0);
    const int64_t cols = grads.shape(1);
    base::RecTensor owned_grads({rows, cols}, base::DataType::FLOAT32);
    std::memcpy(owned_grads.data_as<float>(),
                grads.data_as<float>(),
                static_cast<std::size_t>(rows) *
                    static_cast<std::size_t>(cols) * sizeof(float));
    auto fut = std::async(
        std::launch::async,
        [this,
         table_name,
         owned_keys  = std::move(owned_keys),
         owned_grads = std::move(owned_grads),
         learning_rate]() {
          return this->UpdateParameter(
              table_name,
              base::ConstArray<uint64_t>(owned_keys),
              owned_grads,
              learning_rate);
        });
    const uint64_t id = next_update_id_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(async_update_mu_);
    pending_updates_.emplace(id, std::move(fut));
    return id;
  }

  int WaitUpdateParameter(uint64_t update_id) override {
    std::future<int> fut;
    {
      std::lock_guard<std::mutex> lk(async_update_mu_);
      auto it = pending_updates_.find(update_id);
      if (it == pending_updates_.end()) {
        throw std::runtime_error(
            "Invalid bRPC async update_id: " + std::to_string(update_id));
      }
      fut = std::move(it->second);
      pending_updates_.erase(it);
    }
    return fut.get();
  }

private:
  std::mutex async_update_mu_;
  std::atomic<uint64_t> next_update_id_{1};
  std::unordered_map<uint64_t, std::future<int>> pending_updates_;
};

} // namespace recstore
