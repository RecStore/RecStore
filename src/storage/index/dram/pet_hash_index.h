#pragma once

#include <memory>
#include <new>
#include <stdexcept>

#include "base/factory.h"
#include "storage/index/index.h"
#include "storage/nvm/pet_kv/pet_hash.h"

class DramPetHashIndex : public Index {
public:
  explicit DramPetHashIndex(const BaseKVConfig& config) : Index(config) {
    if (config.json_config_.contains("index")) {
      prefetch_distance_ =
          config.json_config_.at("index").value("prefetch_distance", 16);
    }
    if (prefetch_distance_ < 0 || prefetch_distance_ > 64) {
      throw std::invalid_argument("prefetch_distance must be in [0, 64]");
    }
    const uint64_t capacity =
        config.json_config_.at("capacity").get<uint64_t>();
    const size_t bytes =
        base::PetHash<Key_t, Value_t, false>::MemorySize(capacity);
    void* mem = nullptr;
    if (posix_memalign(&mem, 64, bytes) != 0 || mem == nullptr) {
      throw std::bad_alloc();
    }
    impl_ = new (mem) base::PetHash<Key_t, Value_t, false>();
    impl_->Initialize(capacity);
  }

  ~DramPetHashIndex() override {
    if (impl_ != nullptr) {
      impl_->~PetHash<Key_t, Value_t, false>();
      std::free(impl_);
      impl_ = nullptr;
    }
  }

  void Get(Key_t key, Value_t& pointer, unsigned tid) override {
    (void)tid;
    auto [value, exists] = impl_->Get(key);
    pointer              = exists ? value : NONE;
  }

  Value_t Put(Key_t key, Value_t pointer, unsigned tid) override {
    (void)tid;
    Value_t old_handle = kValueHandleNone;
    impl_->Set(key, pointer, nullptr, false, &old_handle);
    return old_handle;
  }

  void BatchGet(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    (void)tid;
    auto* hash         = impl_;
    const int distance = prefetch_distance_;
    for (int i = 0; i < keys.Size() && i < distance; ++i) {
      hash->HintPrefetch(keys[i], /*second_line=*/true);
    }
    for (int i = 0; i < keys.Size(); ++i) {
      if (distance != 0 && keys.Size() - i > distance) {
        hash->HintPrefetch(keys[i + distance], /*second_line=*/true);
      }
      auto [value, exists] = hash->Get(keys[i]);
      pointers[i]          = exists ? value : NONE;
    }
  }

  void BatchPut(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    (void)tid;
    impl_->BatchSet(keys, pointers, nullptr, prefetch_distance_);
  }

  void BatchPutWithOld(base::ConstArray<Key_t> keys,
                       Value_t* pointers,
                       Value_t* old_pointers,
                       unsigned tid) override {
    (void)tid;
    impl_->BatchSet(keys, pointers, old_pointers, prefetch_distance_);
  }

  void BatchInsertKnownAbsent(
      base::ConstArray<Key_t> keys, Value_t* pointers, unsigned tid) override {
    (void)tid;
    impl_->BatchSetNew(keys, pointers);
  }

  DeleteStatus Delete(Key_t& key, Value_t* old_value = nullptr) override {
    return impl_->Delete(key, old_value)
             ? DeleteStatus::kDeleted
             : DeleteStatus::kNotFound;
  }
  double Utilization() override {
    const uint64_t capacity = impl_->Capacity();
    if (capacity == 0)
      return 0.0;
    return static_cast<double>(impl_->Size()) / static_cast<double>(capacity) *
           100.0;
  }
  size_t Capacity() override { return impl_->Capacity(); }

private:
  int prefetch_distance_                      = 16;
  base::PetHash<Key_t, Value_t, false>* impl_ = nullptr;
};

FACTORY_REGISTER(Index, DRAM_PET_HASH, DramPetHashIndex, const BaseKVConfig&);
