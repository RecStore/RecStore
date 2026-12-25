#pragma once

#include <memory>
#include <new>

#include "base/factory.h"
#include "storage/index/index.h"
#include "storage/nvm/pet_kv/pet_hash.h"

class DramPetHashIndex : public Index {
public:
  explicit DramPetHashIndex(const BaseKVConfig& config) : Index(config) {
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
    constexpr int kPrefetchDistance = 16;
    for (int i = 0; i < keys.Size() && i < kPrefetchDistance; ++i) {
      impl_->HintPrefetch(keys[i]);
    }
    for (int i = 0; i < keys.Size(); ++i) {
      if (keys.Size() - i > kPrefetchDistance) {
        impl_->HintPrefetch(keys[i + kPrefetchDistance]);
      }
      auto [value, exists] = impl_->Get(keys[i]);
      pointers[i]          = exists ? value : NONE;
    }
  }

  void BatchPut(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    (void)tid;
    impl_->BatchSet(keys, pointers);
  }

  void BatchPutWithOld(base::ConstArray<Key_t> keys,
                       Value_t* pointers,
                       Value_t* old_pointers,
                       unsigned tid) override {
    (void)tid;
    impl_->BatchSet(keys, pointers, old_pointers);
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
  base::PetHash<Key_t, Value_t, false>* impl_ = nullptr;
};

FACTORY_REGISTER(Index, DRAM_PET_HASH, DramPetHashIndex, const BaseKVConfig&);
