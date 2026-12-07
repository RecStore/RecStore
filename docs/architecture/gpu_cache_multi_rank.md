# Native GPU cache: single-rank scope and the multi-rank invalidation protocol

The native GPU cache (`RecStoreClient.enable_gpu_cache`, `rs_demo
--enable-native-gpu-cache`) is a per-process HBM replica of table rows. It keeps
the cache coherent by invalidating or write-through-updating the keys it owns on
every local write. Two enabled ranks break that invariant, so
`resolve_native_gpu_cache_capacity` rejects `world_size != 1` and any BagPipe
cache configuration instead of enabling it.

## Why one rank

A rank only learns about its own writes. If rank 0 updates key `k` through the
PS and refreshes its cache row, rank 1 still serves the previous row: nothing
tells rank 1 that `k` changed, and there is no version to compare against. The
same applies to the reverse direction, and to fills that race an update: a
lookup that misses can read the PS before a peer's write lands and insert the
older row afterwards.

Per-key invalidation from the writer is not enough either. The cache stores one
row per key for the whole table, but the writer may be updating only its own
shard or a locally reduced gradient. Two ranks invalidating each other's rows
would still leave a window where the row they read was produced from a partial
gradient, and it would discard the residency that makes the cache useful.

The supported multi-rank path is the BagPipe cache (`--enable-gpu-cache`), which
already owns the missing pieces: ranks exchange the ID set, apply the same
aggregated increment to every replica, keep a dirty flag for rows that advanced
past the PS, and persist through eviction writeback. The native cache has none
of that machinery, so it stays single-rank.

## What a multi-rank native cache needs

1. **Table version.** The PS stamps every table with a monotonic version and
   increments it on any accepted write. A cache row carries the version it was
   filled from, and a hit is only valid when the row version is not older than
   the table version observed at lookup time.
2. **Invalidation channel.** Writers publish `(table, key, version)` to the
   other ranks (broadcast, or pull-on-version-change). A rank drops or downgrades
   the row before serving it, and re-fills with the version it read.
3. **Versioned fill.** The fill path must carry the version of the bytes it
   fetched and refuse to insert a row that is older than what the cache or the
   table already reached, which closes the read-then-write race.
4. **Single writer or aggregated increments.** The value that reaches the PS and
   the value applied to a replica must be the same increment, as in the BagPipe
   aggregation protocol. Replaying per-rank gradients in place over the cache
   diverges the replicas even with perfect invalidation.

Until 1-4 exist, keep `world_size == 1` for the native cache and use BagPipe
for multi-rank training. The single-rank write-through path is also limited to
unique-key SGD, because it replays `value -= lr * grad` on resident rows and
relies on the cache row and the PS row starting equal.

## Operating notes for the single-rank cache

- **Read mode.** The cache pays off with `--read-mode direct`, which pulls the
  whole flat batch synchronously. That response has to fit one local_shm slot:
  a 4096-batch with 26 features and dim 128 is about 54.5 MB, well above the
  default 8 MiB `slot_buffer_bytes`, so raise it (for example 128 MiB) before
  enabling the native cache. The default `--read-mode prefetch` already
  materializes batches ahead of the step, so the native cache is neutral on
  `prefetch`.
- **Write-through scope.** Write-through is enabled only for a single-rank
  `local_shm` `SparseSGD` flat update. It also needs a single-threaded step with
  no cache fill between `EmbUpdateCached` and
  `ApplySgdUpdateBestEffortGpuCache`; a fill that reads the already updated PS
  row would then receive the same increment twice. Continuous mode keeps
  per-key invalidation for that reason.
- **Prefetch and write-through.** Write-through also requires no cross-step
  lookahead prefetch: `read_mode == "direct"` or `prefetch_depth == 0`.
  Lookahead reads the pre-update PS rows for step `t + d` before step `t`
  applies its update, and the later prefill replaces resident rows with that
  older snapshot. Because write-through never invalidates, the cache would stay
  permanently behind the PS. `--read-mode prefetch` with `prefetch_depth > 0`
  therefore keeps per-key invalidation, and so does the `--continuous` mode.
- **Duplicate keys.** `sgd_update_kernel` applies `value -= lr * grad` once per
  input row under the per-set warp mutex; it does not aggregate duplicates.
  `SparseSGD` aggregates duplicate keys before the update, so a difference
  against the PS comes from reduction/rounding order, not from summing first on
  the cache side.
