#pragma once

#include <memory>
#include <stdexcept>

#include "base/factory.h"
#include "storage/kv_engine/base_kv.h"
#include "storage/kv_engine/engine_selector.h"

namespace base {

// Builds a BaseKV from a full engine config. Callers that need a different
// index, value store, allocator or engine only change the config; neither the
// embedding table nor the Python binding needs to know the concrete type.
inline std::unique_ptr<BaseKV> BuildKVEngine(BaseKVConfig config) {
  auto resolved = ResolveEngine(std::move(config));
  std::unique_ptr<BaseKV> engine(
      Factory<BaseKV, const BaseKVConfig&>::NewInstance(
          resolved.engine, resolved.cfg));
  if (!engine) {
    throw std::runtime_error("failed to create KV engine: " + resolved.engine);
  }
  return engine;
}

} // namespace base
