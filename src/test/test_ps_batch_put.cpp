#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <brpc/controller.h>

#include "ps/base/cache_ps_impl.h"
#include "ps/base/parameters.h"
#include "ps/brpc/brpc_ps_server.h"

namespace recstore {
namespace {

// Engine double that records how PutParameter reaches BaseKV. A batched path
// must arrive as one BatchPut call; a per-key path shows up as N Put calls.
class RecordingKV : public BaseKV {
public:
  RecordingKV() : BaseKV(BaseKVConfig{}) {}

  void Get(const uint64_t key, std::string& value, unsigned) override {
    auto it = store_.find(key);
    if (it == store_.end()) {
      value.clear();
      return;
    }
    value = it->second;
  }

  void Put(const uint64_t key,
           const std::string_view& value,
           unsigned tid) override {
    (void)tid;
    ++put_calls;
    store_[key] = std::string(value);
  }

  void BatchPut(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned tid) override {
    (void)tid;
    ++batch_put_calls;
    batch_sizes.push_back(keys.Size());
    if (throw_on_batch_put) {
      throw std::invalid_argument("BaseKV::BatchPut keys/values size mismatch");
    }
    ASSERT_NE(values, nullptr);
    ASSERT_EQ(static_cast<int>(values->size()), keys.Size());
    for (int i = 0; i < keys.Size(); ++i) {
      const auto& row = (*values)[i];
      store_[keys[i]] =
          std::string(reinterpret_cast<const char*>(row.Data()),
                      static_cast<std::size_t>(row.Size()) * sizeof(float));
    }
  }

  void BatchGet(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned) override {
    scratch_.clear();
    scratch_.resize(keys.Size());
    values->clear();
    values->reserve(keys.Size());
    for (int i = 0; i < keys.Size(); ++i) {
      auto it = store_.find(keys[i]);
      if (it == store_.end()) {
        values->emplace_back();
        continue;
      }
      scratch_[i].resize(it->second.size() / sizeof(float));
      std::memcpy(scratch_[i].data(), it->second.data(), it->second.size());
      values->emplace_back(
          scratch_[i].data(), static_cast<int>(scratch_[i].size()));
    }
  }

  bool LoadCheckpoint(const std::string&, const std::string&) override {
    return load_checkpoint_result;
  }

  uint64_t CheckpointRecordCount() const override { return 0; }

  int put_calls       = 0;
  int batch_put_calls = 0;
  std::vector<int> batch_sizes;
  bool load_checkpoint_result = true;
  bool throw_on_batch_put     = false;
  std::unordered_map<uint64_t, std::string> store_;

private:
  std::vector<std::vector<float>> scratch_;
};

// Engine that only implements the pure virtual API, so BatchPut exercises the
// BaseKV default fallback instead of an override.
class DefaultBatchPutKV : public BaseKV {
public:
  DefaultBatchPutKV() : BaseKV(BaseKVConfig{}) {}

  void Get(const uint64_t key, std::string& value, unsigned) override {
    auto it = store_.find(key);
    value   = it == store_.end() ? std::string() : it->second;
  }

  void
  Put(const uint64_t key, const std::string_view& value, unsigned) override {
    store_[key] = std::string(value);
  }

  void BatchGet(base::ConstArray<uint64_t> keys,
                std::vector<base::ConstArray<float>>* values,
                unsigned) override {
    values->clear();
    values->resize(keys.Size());
  }

  std::unordered_map<uint64_t, std::string> store_;
};

std::string
CompressRows(const std::vector<std::pair<uint64_t, std::vector<float>>>& rows) {
  ParameterCompressor compressor;
  float dummy = 0.0f;
  for (const auto& row : rows) {
    const int dim = static_cast<int>(row.second.size());
    ParameterPack pack(row.first, dim, dim == 0 ? &dummy : row.second.data());
    compressor.AddItem(pack, nullptr);
  }
  std::string block;
  compressor.ToBlock(&block);
  return block;
}

TEST(PSBatchPutTest, CachePSPutParameterCallsBatchPutOnce) {
  auto engine     = std::make_unique<RecordingKV>();
  RecordingKV* kv = engine.get();
  CachePS cache_ps(json::object(), std::move(engine));

  const std::string payload =
      CompressRows({{11, {1.0f, 2.0f}}, {12, {3.0f, 4.0f}}});
  const auto* reader =
      reinterpret_cast<const ParameterCompressReader*>(payload.data());
  ASSERT_TRUE(reader->Valid(static_cast<int>(payload.size())));

  cache_ps.PutParameter(reader, 0);

  EXPECT_EQ(kv->batch_put_calls, 1);
  EXPECT_EQ(kv->put_calls, 0);
  ASSERT_EQ(kv->batch_sizes.size(), 1u);
  EXPECT_EQ(kv->batch_sizes[0], 2);

  std::string value;
  kv->Get(11, value, 0);
  ASSERT_EQ(value.size(), 2 * sizeof(float));
  const float* first = reinterpret_cast<const float*>(value.data());
  EXPECT_FLOAT_EQ(first[0], 1.0f);
  EXPECT_FLOAT_EQ(first[1], 2.0f);
  kv->Get(12, value, 0);
  ASSERT_EQ(value.size(), 2 * sizeof(float));
  const float* second = reinterpret_cast<const float*>(value.data());
  EXPECT_FLOAT_EQ(second[0], 3.0f);
  EXPECT_FLOAT_EQ(second[1], 4.0f);
}

TEST(PSBatchPutTest, DefaultBatchPutSizeMismatchThrows) {
  DefaultBatchPutKV kv;
  std::vector<uint64_t> keys           = {41, 42};
  std::vector<std::vector<float>> rows = {{1.0f, 2.0f}};
  std::vector<base::ConstArray<float>> slices;
  for (const auto& row : rows) {
    slices.emplace_back(row.data(), static_cast<int>(row.size()));
  }

  // A mismatch must fail loudly so PutParameter cannot report success after
  // dropping writes; the transport handlers map this exception to an error.
  EXPECT_THROW(kv.BatchPut(base::ConstArray<uint64_t>(keys), &slices, 0),
               std::invalid_argument);
  EXPECT_THROW(kv.BatchPut(base::ConstArray<uint64_t>(keys), nullptr, 0),
               std::invalid_argument);
  EXPECT_TRUE(kv.store_.empty());
}

TEST(PSBatchPutTest, CachePSPutParameterEmptyReaderIsNoOp) {
  auto engine     = std::make_unique<RecordingKV>();
  RecordingKV* kv = engine.get();
  CachePS cache_ps(json::object(), std::move(engine));

  const std::string payload = CompressRows({});
  // An empty compressor emits nothing, so build the smallest valid flat
  // reader (size = 0) by hand.
  char empty_reader[sizeof(int)] = {};
  const auto* reader =
      reinterpret_cast<const ParameterCompressReader*>(empty_reader);
  ASSERT_TRUE(reader->Valid(static_cast<int>(sizeof(empty_reader))));
  ASSERT_EQ(reader->item_size(), 0);

  cache_ps.PutParameter(reader, 0);
  cache_ps.PutParameter(
      static_cast<const ParameterCompressReader*>(nullptr), 0);

  EXPECT_EQ(kv->batch_put_calls, 0);
  EXPECT_EQ(kv->put_calls, 0);
  EXPECT_TRUE(kv->store_.empty());

  // An empty batch must not mark the checkpoint dirty: a fresh server can
  // still accept a checkpoint load without the "unsaved updates" rejection.
  const std::string metadata =
      R"({"identity":{"model":"t"},"checkpoint_id":"ckpt-1"})";
  EXPECT_NO_THROW(cache_ps.LoadCheckpoint("/tmp/unused", metadata));
}

TEST(PSBatchPutTest, CachePSPutParameterMarksCheckpointDirty) {
  auto engine = std::make_unique<RecordingKV>();
  CachePS cache_ps(json::object(), std::move(engine));

  const std::string payload = CompressRows({{21, {5.0f}}});
  const auto* reader =
      reinterpret_cast<const ParameterCompressReader*>(payload.data());
  ASSERT_TRUE(reader->Valid(static_cast<int>(payload.size())));

  cache_ps.PutParameter(reader, 0);

  const std::string metadata =
      R"({"identity":{"model":"t"},"checkpoint_id":"ckpt-1"})";
  EXPECT_THROW(cache_ps.LoadCheckpoint("/tmp/unused", metadata),
               std::runtime_error);
}

TEST(PSBatchPutTest, BRPCServicePutParameterWritesBatchOnce) {
  auto engine     = std::make_unique<RecordingKV>();
  RecordingKV* kv = engine.get();
  CachePS cache_ps(json::object(), std::move(engine));
  BRPCParameterServiceImpl service(&cache_ps);

  const std::string payload = CompressRows(
      {{31, {1.0f, 2.0f}}, {32, {3.0f, 4.0f}}, {33, {5.0f, 6.0f}}});
  recstoreps_brpc::PutParameterRequest request;
  request.set_parameter_value(payload);
  recstoreps_brpc::PutParameterResponse response;
  brpc::Controller controller;

  service.PutParameter(&controller, &request, &response, nullptr);

  EXPECT_FALSE(controller.Failed()) << controller.ErrorText();
  EXPECT_EQ(kv->batch_put_calls, 1);
  EXPECT_EQ(kv->put_calls, 0);
  ASSERT_EQ(kv->batch_sizes.size(), 1u);
  EXPECT_EQ(kv->batch_sizes[0], 3);

  std::string value;
  kv->Get(33, value, 0);
  ASSERT_EQ(value.size(), 2 * sizeof(float));
  const float* row = reinterpret_cast<const float*>(value.data());
  EXPECT_FLOAT_EQ(row[0], 5.0f);
  EXPECT_FLOAT_EQ(row[1], 6.0f);
}

TEST(PSBatchPutTest, BRPCServicePutParameterFailsWhenEngineThrows) {
  auto engine            = std::make_unique<RecordingKV>();
  RecordingKV* kv        = engine.get();
  kv->throw_on_batch_put = true;
  CachePS cache_ps(json::object(), std::move(engine));
  BRPCParameterServiceImpl service(&cache_ps);

  const std::string payload = CompressRows({{51, {7.0f, 8.0f}}});
  recstoreps_brpc::PutParameterRequest request;
  request.set_parameter_value(payload);
  recstoreps_brpc::PutParameterResponse response;
  brpc::Controller controller;

  service.PutParameter(&controller, &request, &response, nullptr);

  // A rejected batch must surface as an RPC error, not as success with a
  // dropped write, and it must not mark the checkpoint dirty.
  EXPECT_TRUE(controller.Failed());
  EXPECT_EQ(kv->batch_put_calls, 1);
  EXPECT_TRUE(kv->store_.empty());
  const std::string metadata =
      R"({"identity":{"model":"t"},"checkpoint_id":"ckpt-1"})";
  EXPECT_NO_THROW(cache_ps.LoadCheckpoint("/tmp/unused", metadata));
}

TEST(PSBatchPutTest, BRPCServicePutParameterRejectsInvalidPayload) {
  auto engine     = std::make_unique<RecordingKV>();
  RecordingKV* kv = engine.get();
  CachePS cache_ps(json::object(), std::move(engine));
  BRPCParameterServiceImpl service(&cache_ps);

  recstoreps_brpc::PutParameterRequest request;
  // A zeroed reader header with a trailing byte: Valid() rejects it without
  // reading past the buffer.
  request.set_parameter_value(std::string(5, '\0'));
  recstoreps_brpc::PutParameterResponse response;
  brpc::Controller controller;

  service.PutParameter(&controller, &request, &response, nullptr);

  EXPECT_TRUE(controller.Failed());
  EXPECT_EQ(kv->batch_put_calls, 0);
  EXPECT_EQ(kv->put_calls, 0);
}

} // namespace
} // namespace recstore
