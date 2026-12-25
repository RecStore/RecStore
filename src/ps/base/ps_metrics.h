#pragma once

#include <cstdint>

namespace recstore {

struct PSMetricsSnapshot {
  uint64_t get_requests = 0;
  uint64_t put_requests = 0;
  uint64_t get_keys     = 0;
  uint64_t put_keys     = 0;
  uint64_t get_bytes    = 0;
  uint64_t put_bytes    = 0;
  double elapsed_s      = 0.0;

  double OverallQps() const {
    return elapsed_s > 0.0
             ? static_cast<double>(get_requests + put_requests) / elapsed_s
             : 0.0;
  }

  double OverallThroughputMbps() const {
    return elapsed_s > 0.0
             ? (static_cast<double>(get_bytes + put_bytes) /
                (1024.0 * 1024.0)) /
                   elapsed_s
             : 0.0;
  }
};

} // namespace recstore
