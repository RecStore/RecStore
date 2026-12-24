#pragma once

#include <memory>

#include "base/factory.h"
#include "storage/index/dram/extendible_hash.h"

class DramExtendibleHashIndex : public Index {
public:
  explicit DramExtendibleHashIndex(const BaseKVConfig& config)
      : Index(config), impl_(std::make_unique<ExtendibleHash>(config)) {}

  void Get(Key_t key, Value_t& pointer, unsigned tid) override {
    impl_->Get(key, pointer, tid);
  }

  Value_t Put(Key_t key, Value_t pointer, unsigned tid) override {
    return impl_->Put(key, pointer, tid);
  }

  void BatchGet(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    impl_->BatchGet(keys, pointers, tid);
  }

  void BatchPut(base::ConstArray<Key_t> keys,
                Value_t* pointers,
                unsigned tid) override {
    impl_->BatchPut(keys, pointers, tid);
  }

  void BatchPutWithOld(base::ConstArray<Key_t> keys,
                       Value_t* pointers,
                       Value_t* old_pointers,
                       unsigned tid) override {
    impl_->BatchPutWithOld(keys, pointers, old_pointers, tid);
  }

  DeleteStatus Delete(Key_t& key, Value_t* old_value = nullptr) override {
    return impl_->Delete(key, old_value);
  }
  double Utilization() override { return impl_->Utilization(); }
  size_t Capacity() override { return impl_->Capacity(); }

private:
  std::unique_ptr<ExtendibleHash> impl_;
};

FACTORY_REGISTER(Index, DRAM, DramExtendibleHashIndex, const BaseKVConfig&);
FACTORY_REGISTER(
    Index, DRAM_EXTENDIBLE_HASH, DramExtendibleHashIndex, const BaseKVConfig&);
