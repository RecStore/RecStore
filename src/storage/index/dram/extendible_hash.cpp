#include "extendible_hash.h"
#include "../utils/hash.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <unordered_set>

namespace {

// Off by default: the counters are diagnostic and cost atomics per insert.
const bool g_hash_counters_enabled = []() {
  const char* env = std::getenv("RECSTORE_EXTENDIBLE_HASH_COUNTERS");
  return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0 &&
         std::strcmp(env, "false") != 0;
}();

std::atomic<uint64_t> g_insert_calls{0};
std::atomic<uint64_t> g_split_calls{0};
std::atomic<uint64_t> g_split_ns{0};

} // namespace

void GetExtendibleHashInsertCounters(ExtendibleHashInsertCounters* out) {
  if (out == nullptr) {
    return;
  }
  out->insert_calls = g_insert_calls.load(std::memory_order_relaxed);
  out->split_calls  = g_split_calls.load(std::memory_order_relaxed);
  out->split_ns     = g_split_ns.load(std::memory_order_relaxed);
}

static inline uint64_t mypow(uint64_t x, unsigned int y) noexcept {
  if (x == 2) {
    if (y >= 64)
      return std::numeric_limits<uint64_t>::max();
    return (1ULL << y);
  }

  if (x && ((x & (x - 1)) == 0)) {
    unsigned k     = __builtin_ctzll(x);
    unsigned shift = k * 1u * y;
    if (shift >= 64)
      return std::numeric_limits<uint64_t>::max();
    return (1ULL << shift);
  }

  uint64_t base = x, res = 1;
  unsigned e = y;
  while (e) {
    if (e & 1)
      res *= base;
    e >>= 1;
    if (e)
      base *= base;
  }
  return res;
}

size_t Block::numElem(void) {
  size_t sum = 0;
  for (unsigned i = 0; i < kNumSlot; ++i) {
    if (_[i].key != INVALID)
      sum++;
  }
  return sum;
}

int Block::Insert(
    Key_t& key, Value_t value, size_t key_hash, Value_t* old_value) {
#ifdef INPLACE
  if (sema == -1)
    return -2;
#  ifdef LSB
  if ((key_hash & (size_t)mypow(2, local_depth) - 1) != pattern)
    return -2;
#  else
  if ((key_hash >> (8 * sizeof(key_hash) - local_depth)) != pattern)
    return -2;
#  endif
  auto lock = sema;
  int ret   = -1;
  if (lock < 0)
    return -2;
  while (!CAS(&sema, &lock, lock + 1)) {
    lock = sema;
    if (lock < 0)
      return -2;
  }
  Key_t LOCK = INVALID;
  for (unsigned i = 0; i < kNumSlot; ++i) {
#  ifdef LSB
    if ((h(&_[i].key, sizeof(Key_t)) & (size_t)mypow(2, local_depth) - 1) !=
        pattern) {
#  else
    if ((h(&_[i].key, sizeof(Key_t)) >> (8 * sizeof(key_hash) - local_depth)) !=
        pattern) {
#  endif
      _[i].key = INVALID;
      // auto invalid = _[slot].key;
      // CAS(&_[slot].key, &invalid, INVALID);
    }
    if (CAS(&_[i].key, &LOCK, SENTINEL)) {
      _[i].value = value;
      // Publish the value before the key. x86 stores are ordered, so a
      // compiler barrier is enough: readers only match a fully written key.
      std::atomic_thread_fence(std::memory_order_release);
      _[i].key = key;
      ret      = i;
      break;
    } else {
      LOCK = INVALID;
    }
  }
  lock = sema;
  while (!CAS(&sema, &lock, lock - 1)) {
    lock = sema;
  }
  return ret;
#else
  if (sema == -1)
    return -2;
  // A split has already been announced: do not join the inserter count, or the
  // splitter waits for a count that keeps growing.
  if (splitting.load(std::memory_order_acquire))
    return -2;
#  ifdef LSB
  if ((key_hash & (size_t)mypow(2, local_depth) - 1) != pattern)
    return -2;
#  else
  if ((key_hash >> (8 * sizeof(key_hash) - local_depth)) != pattern)
    return -2;
#  endif
  auto lock = sema;
  if (lock < 0)
    return -2;
  int ret = -1;
  while (!CAS(&sema, &lock, lock + 1)) {
    lock = sema;
    if (lock < 0)
      return -2;
  }
  while (insert_lock.test_and_set(std::memory_order_acquire)) {
#  if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#  endif
  }
  for (unsigned i = 0; i < kNumSlot; ++i) {
    if (_[i].key == key) {
      Value_t previous =
          __atomic_exchange_n(&_[i].value, value, __ATOMIC_ACQ_REL);
      if (old_value != nullptr) {
        *old_value = previous;
      }
      ret = i;
      insert_lock.clear(std::memory_order_release);
      lock = sema;
      while (!CAS(&sema, &lock, lock - 1)) {
        lock = sema;
      }
      return ret;
    }
  }
  Key_t LOCK = INVALID;
  for (unsigned i = 0; i < kNumSlot; ++i) {
    if (CAS(&_[i].key, &LOCK, SENTINEL)) {
      _[i].value = value;
      // Publish the value before the key. x86 stores are ordered, so a
      // compiler barrier is enough: readers only match a fully written key.
      std::atomic_thread_fence(std::memory_order_release);
      _[i].key = key;
      ret      = i;
      break;
    } else {
      LOCK = INVALID;
    }
  }
  insert_lock.clear(std::memory_order_release);
  lock = sema;
  while (!CAS(&sema, &lock, lock - 1)) {
    lock = sema;
  }
  return ret;
#endif
}

void Block::Insert4split(Key_t& key, Value_t value) {
  for (unsigned i = 0; i < kNumSlot; ++i) {
    if (_[i].key == INVALID) {
      _[i].key   = key;
      _[i].value = value;
      return;
    }
  }
}

Block** Block::Split(void) {
  using namespace std;
  // Announce first, then wait for the inserters already inside to leave. New
  // inserters back off on `splitting`, so the count drains: the old code only
  // tried CAS(sema, 0, -1) once and returned nullptr, which let a stream of
  // inserters starve the splitter (16-thread loads spun here forever).
  if (splitting.exchange(true, std::memory_order_acq_rel))
    return nullptr;
  // Wait for the count to reach zero: `CAS` compares against the expected
  // value, so `lock` must be reset to 0 on every retry. Any positive count
  // means an inserter is still inside the block.
  int64_t lock = 0;
  while (!CAS(&sema, &lock, -1)) {
    if (lock < 0) {
      // Already retired by another owner (or a stale pointer): nothing to do.
      splitting.store(false, std::memory_order_release);
      return nullptr;
    }
    lock = 0;
    std::this_thread::yield();
  }

#ifdef INPLACE
  Block** split = new Block*[2];
  split[0]      = this;
  split[1]      = new Block(local_depth + 1);

  for (unsigned i = 0; i < kNumSlot; ++i) {
    auto key_hash = h(&_[i].key, sizeof(Key_t));
#  ifdef LSB
    if (key_hash & ((size_t)1 << local_depth)) {
#  else
    if (key_hash & ((size_t)1 << ((sizeof(Key_t) * 8 - local_depth - 1)))) {
#  endif
      split[1]->Insert4split(_[i].key, _[i].value);
    }
  }

  local_depth = local_depth + 1;

  // Release the announcement for the owner. In-place splits keep `this` as
  // split[0] and the directory keeps pointing at it, so a stale `splitting`
  // would make every later insert return -2 and spin in `Insert` forever. The
  // caller republishes `sema` right after, and `sema == -1` already holds the
  // block for the whole directory update, so releasing here is safe.
  splitting.store(false, std::memory_order_release);
  return split;
#else
  Block** split = new Block*[2];
  split[0]      = new Block(local_depth + 1);
  split[1]      = new Block(local_depth + 1);

  for (unsigned i = 0; i < kNumSlot; ++i) {
    auto key_hash = h(&_[i].key, sizeof(Key_t));
#  ifdef LSB
    if (key_hash & ((size_t)1 << (local_depth))) {
#  else
    if (key_hash & ((size_t)1 << ((sizeof(Key_t) * 8 - local_depth - 1)))) {
#  endif
      split[1]->Insert4split(_[i].key, _[i].value);
    } else {
      split[0]->Insert4split(_[i].key, _[i].value);
    }
  }

  splitting.store(false, std::memory_order_release);
  return split;
#endif
}

bool Block::Delete(Key_t& key, Value_t* old_value) {
  if (sema == -1)
    return false;

  int64_t lock = sema;
  if (lock < 0)
    return false;
  while (!CAS(&sema, &lock, lock + 1)) {
    lock = sema;
    if (lock < 0)
      return false;
  }

  bool found = false;
  for (unsigned i = 0; i < kNumSlot; ++i) {
    if (_[i].key == key) {
      if (old_value != nullptr)
        *old_value = _[i].value;
      _[i].key = INVALID;
      found    = true;
      break;
    }
  }

  lock = sema;
  while (!CAS(&sema, &lock, lock - 1)) {
    lock = sema;
  }
  return found;
}

ExtendibleHash::ExtendibleHash(const BaseKVConfig& config)
    : Index(config),
      dir{[&config]() -> size_t {
        if (!config.json_config_.contains("initial_capacity")) {
          LOG(WARNING) << "ExtendibleHash config missing 'initial_capacity'";
          return 1;
        }
        const size_t init_cap =
            config.json_config_.at("initial_capacity").get<size_t>();
        if (init_cap == 0) {
          LOG(WARNING)
              << "ExtendibleHash config has invalid 'initial_capacity'=0";
          return 1;
        }
        size_t rounded = 1;
        while (rounded < init_cap &&
               rounded <= (std::numeric_limits<size_t>::max() >> 1)) {
          rounded <<= 1;
        }
        if (rounded != init_cap) {
          LOG(WARNING) << "ExtendibleHash rounding 'initial_capacity' from "
                       << init_cap << " to power of two " << rounded;
        }
        return rounded;
      }()},
      global_depth{0} {
  // Customize based on config, e.g.
  LOG(INFO) << "DRAM index init";
  size_t depth = 0;
  while ((size_t{1} << depth) < dir.capacity) {
    ++depth;
  }
  global_depth = depth;
  for (size_t i = 0; i < dir.capacity; ++i) {
    dir._[i]          = new Block(global_depth);
    dir._[i]->pattern = i;
  }
}

ExtendibleHash::~ExtendibleHash() {
  std::unordered_set<Block*> unique;
  for (size_t i = 0; i < dir.capacity; ++i) {
    if (dir._[i] != nullptr)
      unique.insert(dir._[i]);
  }
  for (Block* block : unique)
    delete block;
  // ~Directory() releases dir._.
}

size_t ExtendibleHash::UniqueBlocks() const {
  auto guards = LockAllShared();
  std::unordered_set<Block*> unique;
  for (size_t i = 0; i < dir.capacity; ++i) {
    if (dir._[i] != nullptr)
      unique.insert(dir._[i]);
  }
  return unique.size();
}

void Directory::LSBUpdate(
    size_t local_depth,
    size_t global_depth,
    size_t dir_cap,
    size_t x,
    Block** s) {
  size_t depth_diff = global_depth - local_depth;
  if (depth_diff == 0) {
    if ((x % dir_cap) >= dir_cap / 2) {
      _[x - dir_cap / 2] = s[0];
      _[x]               = s[1];
    } else {
      _[x]               = s[0];
      _[x + dir_cap / 2] = s[1];
    }
  } else {
    if ((x % dir_cap) >= dir_cap / 2) {
      LSBUpdate(local_depth + 1, global_depth, dir_cap / 2, x - dir_cap / 2, s);
      LSBUpdate(local_depth + 1, global_depth, dir_cap / 2, x, s);
    } else {
      LSBUpdate(local_depth + 1, global_depth, dir_cap / 2, x, s);
      LSBUpdate(local_depth + 1, global_depth, dir_cap / 2, x + dir_cap / 2, s);
    }
  }
  return;
}

Value_t ExtendibleHash::Insert(Key_t& key, Value_t value) {
  using namespace std;
  if (g_hash_counters_enabled) {
    g_insert_calls.fetch_add(1, std::memory_order_relaxed);
  }
  auto key_hash     = h(&key, sizeof(key));
  Value_t old_value = kValueHandleNone;

  for (;;) {
    // Fast path: a shared shard lock keeps readers and inserters running
    // concurrently but excludes every structural writer.
    size_t x;
    {
      std::shared_lock<std::shared_mutex> lock(ShardFor(key_hash));
      // Read the index only under the lock: the directory may have grown
      // before the lock was taken, and dir.capacity is not atomic.
      x              = DirectoryIndex(key_hash);
      Block* target  = dir._[x];
      const auto ret = target->Insert(key, value, key_hash, &old_value);
      if (ret > -1) {
        return old_value;
      }
      if (ret == -2) {
        // Stale pointer or a split that completed just before we locked.
        continue;
      }
    }

    // Slow path: the block is full. Take every shard exclusively so the old
    // block and the old directory array can be freed the moment they are
    // unlinked: no reader can still hold them.
    auto shards = LockAllExclusive();

    const auto split_start =
        g_hash_counters_enabled
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
    x             = DirectoryIndex(key_hash);
    Block* target = dir._[x];
    auto ret      = target->Insert(key, value, key_hash, &old_value);
    if (ret > -1) {
      return old_value;
    }
    if (ret == -2) {
      continue;
    }

    Block** s = target->Split();
    if (g_hash_counters_enabled) {
      g_split_calls.fetch_add(1, std::memory_order_relaxed);
      g_split_ns.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - split_start)
                  .count()),
          std::memory_order_relaxed);
    }
    if (s == nullptr) {
      // Another thread owns the split; give it the CPU it needs to finish.
      std::this_thread::yield();
      continue;
    }

#ifdef LSB
    s[0]->pattern = (key_hash % (size_t)mypow(2, s[0]->local_depth - 1));
    s[1]->pattern = s[0]->pattern + (size_t{1} << (s[0]->local_depth - 1));
#else
    s[0]->pattern =
        (key_hash >> (8 * sizeof(key_hash) - s[0]->local_depth + 1)) << 1;
    s[1]->pattern =
        ((key_hash >> (8 * sizeof(key_hash) - s[1]->local_depth + 1)) << 1) + 1;
#endif

    // Directory management
    while (!dir.Acquire()) {
    }
    { // CRITICAL SECTION - directory update
#ifdef LSB
      x = (key_hash % dir.capacity);
#else
      x = (key_hash >> (8 * sizeof(key_hash) - global_depth));
#endif
#ifdef INPLACE
      if (dir._[x]->local_depth - 1 < global_depth) { // normal split
#else
      if (dir._[x]->local_depth < global_depth) { // normal split
#endif
#ifdef LSB
        dir.LSBUpdate(s[0]->local_depth, global_depth, dir.capacity, x, s);
#else
        unsigned depth_diff = global_depth - s[0]->local_depth;
        if (depth_diff == 0) {
          if (x % 2 == 0) {
            dir._[x + 1] = s[1];
            dir._[x]     = s[0];
          } else {
            dir._[x]     = s[1];
            dir._[x - 1] = s[0];
          }
        } else {
          int chunk_size = mypow(2, global_depth - (s[0]->local_depth - 1));
          x              = x - (x % chunk_size);
          for (unsigned i = 0; i < chunk_size / 2; ++i) {
            dir._[x + chunk_size / 2 + i] = s[1];
          }
#  ifndef INPLACE
          for (unsigned i = 0; i < chunk_size / 2; ++i) {
            dir._[x + i] = s[0];
          }
#  endif
        }
#endif
      } else { // directory doubling
        auto d    = dir._;
        auto _dir = new Block*[dir.capacity * 2];
#ifdef LSB
        memcpy(_dir, d, sizeof(Block*) * dir.capacity);
        memcpy(_dir + dir.capacity, d, sizeof(Block*) * dir.capacity);
        _dir[x]                = s[0];
        _dir[x + dir.capacity] = s[1];
#else
        for (unsigned i = 0; i < dir.capacity; ++i) {
          if (i == x) {
            _dir[2 * i]     = s[0];
            _dir[2 * i + 1] = s[1];
          } else {
            _dir[2 * i]     = d[i];
            _dir[2 * i + 1] = d[i];
          }
        }
#endif
        // Every reader is excluded by the exclusive shard locks, so the lock
        // release publishes the new directory; no flush is needed in DRAM.
        dir._ = _dir;
        dir.capacity *= 2;
        global_depth += 1;
        // Safe: every reader is excluded by the exclusive shard locks.
        delete[] d;
      }
#ifdef INPLACE
      s[0]->sema = 0;
#endif
    } // End of critical section
    while (!dir.Release()) {
    }

    // s only held the two new pointers; readers never observe it.
    delete[] s;
#ifndef INPLACE
    // Non-in-place splits replace the old block in every directory slot that
    // used to point at it; no reader can still reference it under the
    // exclusive shard locks.
    delete target;
#endif
    // Loop: the key still has to land in one of the new blocks.
  }
}

// This function does not allow resizing
bool ExtendibleHash::InsertOnly(Key_t& key, Value_t value) {
  auto key_hash = h(&key, sizeof(key));
  std::shared_lock<std::shared_mutex> lock(ShardFor(key_hash));
  auto x   = DirectoryIndex(key_hash);
  auto ret = dir._[x]->Insert(key, value, key_hash);
  if (ret > -1) {
    return true;
  }

  return false;
}

DeleteStatus ExtendibleHash::Delete(Key_t& key, Value_t* old_value) {
  auto key_hash = h(&key, sizeof(key));
  std::shared_lock<std::shared_mutex> lock(ShardFor(key_hash));
  auto x        = DirectoryIndex(key_hash);
  Block* target = dir._[x];
  bool success  = target->Delete(key, old_value);

  if (!success && target->sema == -1) {
    std::this_thread::yield();
    x       = (key_hash % dir.capacity);
    success = dir._[x]->Delete(key, old_value);
  }
  return success ? DeleteStatus::kDeleted : DeleteStatus::kNotFound;
}

size_t ExtendibleHash::DirectoryIndex(size_t key_hash) const {
#ifdef LSB
  return key_hash % dir.capacity;
#else
  return key_hash >> (8 * sizeof(key_hash) - global_depth);
#endif
}

Value_t ExtendibleHash::ExtractWithHash(Key_t& key, size_t key_hash) {
  std::shared_lock<std::shared_mutex> lock(ShardFor(key_hash));
  return ExtractWithHashUnlocked(key, key_hash);
}

Value_t ExtendibleHash::ExtractWithHashUnlocked(Key_t& key, size_t key_hash) {
  // Memory model: this reader issues no acquire barrier on the directory or
  // bucket loads. Writers publish with std::atomic_thread_fence(release) after
  // storing _[i].value and before storing _[i].key (or with an ACQ_REL exchange
  // on overwrite), but a release fence alone does not synchronize-with a plain
  // load, so the pairing is only sound on x86 TSO: loads are not reordered with
  // other loads and stores become visible in program order, so a matching key
  // implies the value store already landed. Any non-x86 port needs a dedicated
  // acquire/memory-model audit before trusting this path -- either acquire
  // loads on `dir._[x]` / `_[i].key` here or release stores on the writer side.
  auto x = DirectoryIndex(key_hash);

  auto dir_ = dir._[x];

#ifdef INPLACE
  auto sema = dir._[x]->sema;
  while (!CAS(&dir._[x]->sema, &sema, sema + 1)) {
    sema = dir._[x]->sema;
  }
#endif

  for (unsigned i = 0; i < Block::kNumSlot; ++i) {
    if (dir_->_[i].key == key) {
#ifdef INPLACE
      sema = dir._[x]->sema;
      while (!CAS(&dir._[x]->sema, &sema, sema - 1)) {
        sema = dir._[x]->sema;
      }
#endif
      return dir_->_[i].value;
    }
  }

#ifdef INPLACE
  sema = dir._[x]->sema;
  while (!CAS(&dir._[x]->sema, &sema, sema - 1)) {
    sema = dir._[x]->sema;
  }
#endif
  return NONE;
}

Value_t ExtendibleHash::Extract(Key_t& key) {
  auto key_hash = h(&key, sizeof(key));
  return ExtractWithHash(key, key_hash);
}

// Debugging function
Value_t ExtendibleHash::FindAnyway(Key_t& key) {
  using namespace std;
  auto guards = LockAllShared();
  for (size_t i = 0; i < dir.capacity; ++i) {
    for (size_t j = 0; j < Block::kNumSlot; ++j) {
      if (dir._[i]->_[j].key == key) {
        auto key_hash = h(&key, sizeof(key));
        auto x        = (key_hash >> (8 * sizeof(key_hash) - global_depth));
        return dir._[i]->_[j].value;
      }
    }
  }
  return NONE;
}

// Not accurate
double ExtendibleHash::Utilization(void) {
  auto guards = LockAllShared();
  size_t sum  = 0;
  std::unordered_map<Block*, bool> set;
  for (size_t i = 0; i < dir.capacity; ++i) {
    set[dir._[i]] = true;
  }
  for (auto& elem : set) {
    for (unsigned i = 0; i < Block::kNumSlot; ++i) {
      if (elem.first->_[i].key != INVALID)
        sum++;
    }
  }
  return ((double)sum) / ((double)set.size() * Block::kNumSlot) * 100.0;
}

void Directory::SanityCheck(void* addr) {
  using namespace std;
  for (unsigned i = 0; i < capacity; ++i) {
    if (_[i] == addr) {
      cout << i << " " << _[i]->sema << endl;
      exit(1);
    }
  }
}

size_t ExtendibleHash::Capacity(void) {
  auto guards = LockAllShared();
  std::unordered_map<Block*, bool> set;
  for (size_t i = 0; i < dir.capacity; ++i) {
    set[dir._[i]] = true;
  }
  return set.size() * Block::kNumSlot;
}

void ExtendibleHash::Get(Key_t key, Value_t& pointer, unsigned tid) {
  pointer = Extract(key);
}

Value_t ExtendibleHash::Put(Key_t key, Value_t pointer, unsigned tid) {
  return Insert(key, static_cast<Value_t>(pointer));
}

namespace {

// Pick one stable shard per OS thread for batch shared locks. This is sound
// only because of the structural-writer invariant in the header: every
// directory growth / bucket split / table resize takes all kShardCount (64)
// shards exclusively in ascending order, so one shared shard excludes all of
// them without touching all 64 locks on the read path.
size_t BatchShardIndex() {
  static std::atomic<size_t> next_shard{0};
  thread_local const size_t shard =
      next_shard.fetch_add(1, std::memory_order_relaxed);
  return shard;
}

} // namespace

void ExtendibleHash::BatchGet(
    base::ConstArray<Key_t> keys, Value_t* pointers, unsigned tid) {
  (void)tid;
  if (keys.Size() == 0) {
    return;
  }
  if (pointers == nullptr) {
    LOG(FATAL) << "Invalid pointers array";
  }
  // One shared shard lock for the whole batch: structural writers acquire all
  // shards exclusively (see the header invariant), so one thread-local shard
  // lock excludes every split.
  std::shared_lock<std::shared_mutex> lock(ShardFor(BatchShardIndex()));
  for (size_t i = 0; i < keys.Size(); ++i) {
    Key_t key     = keys[static_cast<int>(i)];
    auto key_hash = h(&key, sizeof(key));
    pointers[i]   = ExtractWithHashUnlocked(key, key_hash);
  }
}

void ExtendibleHash::BatchPut(
    base::ConstArray<Key_t> keys, Value_t* pointers, unsigned tid) {
  BatchPutImpl(keys, pointers, nullptr, tid);
}

void ExtendibleHash::BatchPutWithOld(
    base::ConstArray<Key_t> keys,
    Value_t* pointers,
    Value_t* old_pointers,
    unsigned tid) {
  BatchPutImpl(keys, pointers, old_pointers, tid);
}

// One shared shard lock for the whole batch. A key that lands in a full block
// (or races a split) goes through Put(), which takes all shard locks
// exclusively and can grow the directory; the rest stay on the fast path.
void ExtendibleHash::BatchPutImpl(
    base::ConstArray<Key_t> keys,
    Value_t* pointers,
    Value_t* old_pointers,
    unsigned tid) {
  if (keys.Size() == 0) {
    return;
  }
  if (pointers == nullptr) {
    LOG(FATAL) << "Invalid pointers array";
  }
  const size_t shard_idx = BatchShardIndex();
  size_t i               = 0;
  while (i < keys.Size()) {
    {
      std::shared_lock<std::shared_mutex> lock(ShardFor(shard_idx));
      for (; i < keys.Size(); ++i) {
        if (old_pointers != nullptr) {
          // Block::Insert only writes *old_value on overwrite; fresh inserts
          // must still report kValueHandleNone even with uninitialized buffers.
          old_pointers[i] = kValueHandleNone;
        }
        Key_t key      = keys[i];
        auto key_hash  = h(&key, sizeof(key));
        const auto ret = dir._[DirectoryIndex(key_hash)]->Insert(
            key,
            pointers[i],
            key_hash,
            old_pointers != nullptr ? &old_pointers[i] : nullptr);
        if (ret < 0) {
          break;
        }
      }
    }
    if (i < keys.Size()) {
      Key_t key         = keys[i];
      Value_t old_value = Put(key, pointers[i], tid);
      if (old_pointers != nullptr) {
        old_pointers[i] = old_value;
      }
      ++i;
    }
  }
}
