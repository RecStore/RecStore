// Standalone local_shm read/write benchmark used by the multi-queue A/B runs.
// It talks to a real `local_shm_ps_server` through the client library and
// prints one JSON line per measured run, so baseline and optimized shared
// libraries can be swapped through LD_LIBRARY_PATH without recompiling.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "base/array.h"
#include "base/json.h"
#include "base/tensor.h"
#include "ps/local_shm/local_shm_client.h"

namespace {

struct Options {
  std::string region         = "recstore_local_ps";
  std::string table          = "default";
  std::string mode           = "get";
  int64_t keys               = 20000;
  int64_t dim                = 128;
  int threads                = 1;
  int iterations             = 10;
  int warmup                 = 2;
  int64_t num_embeddings     = 0;
  bool no_sharding           = false;
  bool ready_queue_index_set = false;
  uint32_t ready_queue_index = 0;
  int64_t seed               = 1;
};

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    const auto next = [&](const char* name) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", name);
        std::exit(2);
      }
      return std::string(argv[++i]);
    };
    if (arg.rfind("--region=", 0) == 0) {
      options.region = arg.substr(9);
    } else if (arg.rfind("--table=", 0) == 0) {
      options.table = arg.substr(8);
    } else if (arg.rfind("--mode=", 0) == 0) {
      options.mode = arg.substr(7);
    } else if (arg.rfind("--keys=", 0) == 0) {
      options.keys = std::stoll(arg.substr(7));
    } else if (arg.rfind("--dim=", 0) == 0) {
      options.dim = std::stoll(arg.substr(6));
    } else if (arg.rfind("--threads=", 0) == 0) {
      options.threads = std::stoi(arg.substr(10));
    } else if (arg.rfind("--iterations=", 0) == 0) {
      options.iterations = std::stoi(arg.substr(13));
    } else if (arg.rfind("--warmup=", 0) == 0) {
      options.warmup = std::stoi(arg.substr(9));
    } else if (arg.rfind("--num-embeddings=", 0) == 0) {
      options.num_embeddings = std::stoll(arg.substr(17));
    } else if (arg.rfind("--ready-queue-index=", 0) == 0) {
      options.ready_queue_index =
          static_cast<uint32_t>(std::stoul(arg.substr(20)));
      options.ready_queue_index_set = true;
    } else if (arg == "--no-sharding") {
      options.no_sharding = true;
    } else if (arg.rfind("--seed=", 0) == 0) {
      options.seed = std::stoll(arg.substr(7));
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      std::exit(2);
    }
  }
  return options;
}

double NowUs() {
  return std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

float ValueAt(uint64_t key, int64_t col) {
  return static_cast<float>(key) * 0.5f + static_cast<float>(col) * 0.25f;
}

json MakeClientConfig(const Options& options) {
  json config = {
      {"region_name", options.region}, {"client_timeout_ms", 120000}};
  if (options.ready_queue_index_set) {
    config["ready_queue_index"] = options.ready_queue_index;
  }
  if (options.no_sharding) {
    config["thread_ready_queue_sharding"] = false;
  }
  return config;
}

std::vector<uint64_t> MakeKeys(const Options& options) {
  std::vector<uint64_t> keys(static_cast<std::size_t>(options.keys));
  std::iota(keys.begin(), keys.end(), 0);
  return keys;
}

bool FillTable(recstore::LocalShmPSClient& client, const Options& options) {
  const int64_t num_embeddings =
      options.num_embeddings > 0 ? options.num_embeddings : options.keys;
  const recstore::EmbeddingTableConfig table_config{
      static_cast<uint64_t>(num_embeddings),
      static_cast<uint64_t>(options.dim),
      0};
  if (client.InitEmbeddingTable(options.table, table_config) < 0) {
    std::fprintf(stderr, "InitEmbeddingTable failed\n");
    return false;
  }
  std::vector<uint64_t> keys = MakeKeys(options);
  const std::size_t rows     = keys.size();
  // Fill in bounded pieces so the tool also works with modest slot buffers.
  constexpr int64_t kFillChunk = 16384;
  std::vector<float> values(static_cast<std::size_t>(kFillChunk) *
                            static_cast<std::size_t>(options.dim));
  for (int64_t start = 0; start < options.keys; start += kFillChunk) {
    const int64_t rows_chunk =
        std::min<int64_t>(kFillChunk, options.keys - start);
    for (int64_t row = 0; row < rows_chunk; ++row) {
      const uint64_t key = static_cast<uint64_t>(start + row);
      for (int64_t col = 0; col < options.dim; ++col) {
        values[static_cast<std::size_t>(row * options.dim + col)] =
            ValueAt(key, col);
      }
    }
    base::ConstArray<uint64_t> chunk_keys(
        keys.data() + start, static_cast<int>(rows_chunk));
    base::RecTensor chunk_values(values.data(), {rows_chunk, options.dim});
    if (client.PutParameter(chunk_keys, chunk_values) != 0) {
      std::fprintf(stderr,
                   "PutParameter failed at row %lld\n",
                   static_cast<long long>(start));
      return false;
    }
  }
  (void)rows;
  return true;
}

struct ThreadResult {
  std::vector<double> samples_us;
  double checksum  = 0.0;
  int64_t failures = 0;
};

void ReadLoop(const Options& options,
              recstore::LocalShmPSClient* client,
              const std::vector<uint64_t>& keys,
              bool warmup,
              int thread_id,
              ThreadResult* result) {
  const std::size_t rows = keys.size();
  std::vector<float> values(rows * static_cast<std::size_t>(options.dim), 0.0f);
  std::vector<uint8_t> found(rows, 0);
  base::ConstArray<uint64_t> key_array(keys);
  const int iterations = warmup ? options.warmup : options.iterations;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const double start = NowUs();
    int rc             = 0;
    if (options.mode == "get") {
      base::RecTensor read_t(values.data(), {options.keys, options.dim});
      rc = client->GetParameter(key_array, read_t);
    } else if (options.mode == "get_flat") {
      rc = client->GetParameterFlat(
          key_array, values.data(), options.keys, options.dim);
    } else if (options.mode == "get_found") {
      rc =
          client->GetParameterFlatWithFound(
              key_array, values.data(), found.data(), options.keys, options.dim)
              ? 0
              : -1;
    } else {
      std::fprintf(stderr, "unsupported mode %s\n", options.mode.c_str());
      std::exit(2);
    }
    const double elapsed = NowUs() - start;
    if (rc != 0) {
      ++result->failures;
      continue;
    }
    if (!warmup) {
      result->samples_us.push_back(elapsed);
    }
    // Cheap integrity check: the value depends only on the key and column.
    double checksum = 0.0;
    for (std::size_t row = 0; row < rows; row += 97) {
      checksum += values[row * options.dim];
    }
    if (options.mode == "get_found") {
      for (std::size_t row = 0; row < rows; ++row) {
        if (found[row] != 1) {
          checksum += 1.0e9;
          break;
        }
      }
    }
    if (result->checksum == 0.0) {
      result->checksum = checksum;
    } else if (std::fabs(checksum - result->checksum) > 1e-3) {
      ++result->failures;
    }
  }
  (void)thread_id;
}

double Percentile(std::vector<double> sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  std::sort(sorted.begin(), sorted.end());
  const std::size_t index = static_cast<std::size_t>(
      std::min<double>(sorted.size() - 1, p * (sorted.size() - 1)));
  return sorted[index];
}

} // namespace

int main(int argc, char** argv) {
  const Options options = ParseOptions(argc, argv);
  recstore::LocalShmPSClient client(MakeClientConfig(options));

  if (options.mode == "init") {
    if (!FillTable(client, options)) {
      return 1;
    }
    std::printf("{\"mode\":\"init\",\"keys\":%lld,\"dim\":%lld,\"ok\":true}\n",
                static_cast<long long>(options.keys),
                static_cast<long long>(options.dim));
    return 0;
  }

  const std::vector<uint64_t> keys = MakeKeys(options);
  // Warm up with a single-threaded pass before the measured rounds.
  for (int t = 0; t < options.threads; ++t) {
    ThreadResult warm;
    ReadLoop(options, &client, keys, /*warmup=*/true, t, &warm);
    if (warm.failures != 0) {
      std::fprintf(stderr, "warmup failed\n");
      return 1;
    }
  }

  std::vector<ThreadResult> results(static_cast<std::size_t>(options.threads));
  std::atomic<bool> failed{false};
  const double wave_start = NowUs();
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(options.threads));
  for (int t = 0; t < options.threads; ++t) {
    threads.emplace_back([&, t]() {
      ReadLoop(options,
               &client,
               keys,
               /*warmup=*/false,
               t,
               &results[static_cast<std::size_t>(t)]);
      if (results[static_cast<std::size_t>(t)].failures != 0) {
        failed.store(true);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  const double wave_us = NowUs() - wave_start;

  std::vector<double> samples;
  double checksum = 0.0;
  for (const auto& result : results) {
    samples.insert(
        samples.end(), result.samples_us.begin(), result.samples_us.end());
    if (checksum == 0.0) {
      checksum = result.checksum;
    }
  }
  const double mean_us =
      samples.empty()
          ? 0.0
          : std::accumulate(samples.begin(), samples.end(), 0.0) /
                static_cast<double>(samples.size());
  const std::size_t total_ops = samples.size();
  const double total_keys =
      static_cast<double>(total_ops) * static_cast<double>(options.keys);
  std::printf(
      "{\"mode\":\"%s\",\"keys\":%lld,\"dim\":%lld,\"threads\":%d,"
      "\"iterations\":%d,\"warmup\":%d,\"ops\":%zu,\"wall_us\":%.1f,"
      "\"mean_us\":%.3f,\"p50_us\":%.3f,\"p95_us\":%.3f,\"p99_us\":%.3f,"
      "\"ops_per_s\":%.1f,\"key_ops_per_s\":%.1f,\"checksum\":%.3f,"
      "\"failed\":%s}\n",
      options.mode.c_str(),
      static_cast<long long>(options.keys),
      static_cast<long long>(options.dim),
      options.threads,
      options.iterations,
      options.warmup,
      total_ops,
      wave_us,
      mean_us,
      Percentile(samples, 0.50),
      Percentile(samples, 0.95),
      Percentile(samples, 0.99),
      wave_us > 0.0 ? static_cast<double>(total_ops) * 1e6 / wave_us : 0.0,
      wave_us > 0.0 ? total_keys * 1e6 / wave_us : 0.0,
      checksum,
      failed.load() ? "true" : "false");
  return failed.load() ? 1 : 0;
}
