# KVEngineComposite

`KVEngineComposite` 是 RecStore 的**默认** KV 实现：用工厂分别创建 `Index` 与 `ValueStore`，在 `BaseKV` 层完成 Get/Put/BatchGet/BatchPut/BulkLoad 编排。

- 存储层总览：[index.md](./index.md)
- `BaseKV` 与其他 `engine_type`：[basekv.md](./basekv.md)

## 代码入口

| 文件 | 内容 |
|------|------|
| `src/storage/kv_engine/engine_composite.h` | 实现与 `FACTORY_REGISTER` |
| `src/storage/index/` | `Index` 实现 |
| `src/storage/value_store/` | `ValueStore` 实现 |
| `src/storage/io_backend/` | `IOBackend`（SSD value / SSD 索引） |
| `src/memory/allocators/` | DRAM `MallocApi` |
| `src/storage/allocator/ssd/` | SSD slab / buddy |

## 内部分层

```mermaid
graph TD
    Composite[KVEngineComposite]
    Composite --> Index[Index]
    Composite --> VS[ValueStore]
    VS --> DramAlloc[DRAM MallocApi]
    VS --> SsdAlloc[SsdBlockAllocator]
    VS --> IO[IOBackend]
    Index --> IOIdx[IOBackend 仅 SSD 索引]
```

**写路径**：`ValueStore::AllocAndWrite` → `Index::Put`（得到旧 handle）→ 退休旧版本。默认沿用 `ValueStore::Retire`；启用顶层 `read_epochs=true` 后，复制读取持有 epoch，后台线程等待读者退出后释放旧槽位。`read_epoch_retire_limit_rows` 限制待回收行数，写入在获取发布锁前等待回收；`DrainBackgroundWork` 排空并传播后台异常。此模式不提供借用行指针、RDMA backing 或静态原地 SGD，调用方须使用复制读取和 COW 更新。HPS 默认启用该模式，也可通过 `HpsRecStoreBackendParams::read_epochs` 关闭。

**读路径**：`Index::Get` / `BatchGet` → `DirectPtr` 或 `Read` / `BatchRead`。`BatchGet` 的返回视图要么是调用线程 `thread_local` 的复制缓冲，要么是槽位上的零拷贝视图，两者都不能跨调用保留；契约见 [basekv.md](./basekv.md) 的 `BatchGet` 输出缓冲生命周期一节。

`BatchPut` 合并同一批次内的重复 key，以最后一次赋值为准，仍通过批量分配与写入路径发布。`BatchGetFlat` 可通过调用者提供的 `found` 数组区分缺失 key 与全零值；HPS 在行宽、步长和对齐匹配时直接写入平坦输出，其余情况保留逐行复制路径。缺失回调在释放内部读锁后执行，允许回调重新进入后端。

固定宽度、普通 SSD 布局可设置 `value.tiering.flat_read_mode="overlap"`：先提交 SSD 读取，再校验和复制 DRAM 行，最后等待完成。默认 `generic` 保持原路径，`serial` 用于相同输出路径的串行对照；CLOCK、读缓存、静态 SSD 布局和在线交换保留原有读取逻辑。页锁与读 epoch 覆盖完整操作，DRAM 复制异常会先排空已提交 I/O，再传播到调用者。此选项不改变 SSD 行格式。

## 配置骨架

```json
{
  "engine_type": "KVEngineComposite",
  "capacity": 1000000,
  "index": { "type": "DRAM_PET_HASH" },
  "value": {
    "type": "DRAM_VALUE_STORE",
    "default_value_size_hint": 512,
    "path": "/dev/shm/recstore_kv/value",
    "dram_allocator": {
      "type": "CONCURRENT_SLAB_MEMORY_POOL",
      "capacity_bytes": 512000000
    }
  }
}
```

省略 `engine_type` 时，`ResolveEngine` 仍解析为 `KVEngineComposite`。

### 顶层字段

| 字段 | 说明 |
|------|------|
| `capacity` | 必填；索引容量估计，`DRAM_PET_HASH` 用于分配表 |
| `index` | 必填；至少 `index.type` |
| `value` | 必填；至少 `value.type`、`value.default_value_size_hint`，并按类型提供 allocator / path |

字段校验分布在各组件构造函数（如 `DramValueStore` 要求非空 `value.path` 与 `dram_allocator`）。集成测试见 `KVEngineCompositeConfigTest`（`src/test/test_kvengine.cpp`）。

---

## Index（`index.type`）

工厂：`Factory<Index, const BaseKVConfig&>`，注册于 `src/storage/index/`。

| `index.type` | 实现类 | 额外配置 | 说明 |
|--------------|--------|----------|------|
| `DRAM_EXTENDIBLE_HASH` | `DramExtendibleHashIndex` | — | 可扩展 hash；别名 `DRAM` |
| `DRAM_UNORDERED_MAP` | `DramUnorderedMapIndex` | — | `unordered_map` + 读写锁 |
| `DRAM_PET_HASH` | `DramPetHashIndex` | 依赖 `capacity` | PetHash，BatchGet 带 prefetch hint |
| `SSD_EXTENDIBLE_HASH` | `SsdExtendibleHashIndex` | `index.path`、`index.io` | CCEH；别名 `SSD` |
| `SSD` | 同上 | 同上 | 与 `SSD_EXTENDIBLE_HASH` 相同 |

`DRAM_PET_HASH` 的桶映射由 `PetHash::Hash()` 混合全部 64 位 key 决定。`PetKV` 复用的持久化模式 `PetHash<..., Persistence=true>` 头部带格式版本（`kFormatVersion`）；布局或哈希变更后旧共享内存映像会被 `Valid()` 拒绝，`PetKV` 重建字典并清空旧 value 池，升级时需清理旧 shm 目录。

SSD 索引创建 `IOBackend` 前的配置映射：

| 嵌套字段 | 映射到 `BaseKVConfig` |
|----------|------------------------|
| `index.path` | `file_path` |
| `index.io.type` | `io_backend_type`（默认 `IOURING`） |
| `index.io.queue_depth` | `queue_cnt` |
| `index.io.base_offset_bytes / PAGE_SIZE` | `page_id_offset` |
| `index.recover` | `recover_index` |

`index.recover` 默认 `false`：每次打开都新建空目录，与主干的 open-creates-fresh 语义一致。非恢复打开会把 `index.path` 文件截断到 `index.io.base_offset_bytes` 再重建目录，因此 `index.path` 必须只归这一个 CCEH 实例使用，不能与其它索引或 value 文件共用；恢复打开不会截断。`KVEngineComposite` 不支持开启 CCEH 恢复：其 checkpoint 追踪器在构造时为空，只记录经 `Put` 写入的 key，无法枚举恢复出的已有 key。因此当索引为 `SSD` / `SSD_EXTENDIBLE_HASH` 且恢复被请求（`index.recover=true`、顶层 `recover_index=true` 或 `RECSTORE_CCEH_RECOVER` 启用恢复）时，构造会抛 `std::invalid_argument`；显式 `recover=false` 和默认配置保持可用。直接使用 `CCEH`（不经 `KVEngineComposite`）时，恢复仅在 IOURING 生效：打开会读取固定根指针页并恢复已有目录，环境变量 `RECSTORE_CCEH_RECOVER=0/1` 可覆盖 JSON 开关，文件为空或根页 magic/版本不匹配时回退到空目录。

实践上 SSD 索引常与 `SSD_VALUE_STORE` 联调（见 `test_kvengine` 笛卡尔用例对 SSD 组合的 skip 规则）；DRAM 索引与三种 value store 均可组合。

### CCEH 的删除与目录上限

`SsdExtendibleHashIndex`（CCEH）没有页回收路径，但支持 tombstone 删除：

- **删除只清索引槽，不释放索引页。** `Index::Delete` 返回 `kDeleted` / `kNotFound`，命中时把该槽标记为空并带出被删的 value handle；`KVEngineComposite` 在同一次加锁查找里拿到 handle 并退休它，`BatchDelete` 与 `clear()` 因此能回收 value slot。段页和目录页只增不减：后端还没有 `FreePage`，且 split 后多个目录项可能指向同一段。`Index::Delete` 的旧签名仍可用；`SupportsDelete()` 现为 `true`。未启用 `read_epochs` 时，调用方不要让同一 key 的读与删并发；启用后 `RetireHandles` 延迟到读者退出再释放槽位。
- **目录有容量上限。** 目录每翻倍一次才扩容：`kMaxDirectoryPages = 510` 允许 510 个目录页，depth 17 用 256 页，再翻倍到 depth 18 需要 512 页，超限。所以最后一个可用深度是 17：131072 个 segment × 255 slot ≈ **33.4M keys**（`510 × 512 = 261120` 的数组名义上限靠翻倍到不了）。超过上限的 `Put` 会抛 `std::runtime_error` 并把 `CCEH::ExpansionLimitHits()` 加一；`KVEngineComposite` 捕获后释放为这次写分配的 value slot 再抛出，调用方看到失败，不会出现"写成功但行丢了"。

测试可以用 `RECSTORE_CCEH_MAX_DEPTH`（只在 CCEH 构造时读取一次，上限仍是 17）把目录压到浅层，在几千次插入内触到上限。

---

## ValueStore（`value.type`）

工厂：`Factory<ValueStore, const BaseKVConfig&>`。

| `value.type` | 实现类 | 说明 |
|--------------|--------|------|
| `DRAM_VALUE_STORE` | `DramValueStore` | 需非空 `value.path`、`value.dram_allocator` |
| `SSD_VALUE_STORE` | `SsdValueStore` | 需非空 `value.path`、`value.ssd_allocator`（含 `io`） |
| `SSD_STATIC_LAYOUT_VALUE_STORE` | `SsdStaticLayoutValueStore` | 固定 Bandana/MaxEmbed 布局，见下文 |
| `TIERED_VALUE_STORE` | `HybridValueStore` | 需 `dram_allocator` + `ssd_allocator`；无顶层 `value.path` |

### 组合与字段约束

| Index（常见） | `DRAM_VALUE_STORE` | `SSD_VALUE_STORE` | `TIERED_VALUE_STORE` |
|---------------|:------------------:|:-----------------:|:--------------------:|
| DRAM 三类 | 支持 | 支持 | 支持 |
| `SSD` / `SSD_EXTENDIBLE_HASH` | 不推荐 | 支持（测试重点） | 需自行验证 |

| `value.type` | 字段约束 |
|--------------|-------------|
| `DRAM_VALUE_STORE` | `dram_allocator` 必填；不接受 `ssd_allocator` |
| `SSD_VALUE_STORE` | `ssd_allocator` 必填；不接受 `dram_allocator`；文件路径为 `value.path` |
| `TIERED_VALUE_STORE` | 两者必填；SSD 路径在 `ssd_allocator.path`；DRAM 路径可选 `dram_allocator.path`（常为 `/dev/shm/...`） |

**Tiering**：默认按 DRAM 高水位优先安放，超出部分进入 SSD。`lru` 提供 SSD 读缓存，`clock` 支持冷热交换和可选的后台回写，`adaptive` 按工作集估计选择策略，见[分层安放与读缓存](#tiered-placement-cache)。

不同 SSD 比例下的端到端吞吐与拆分见[混合存储（DRAM+SSD）端到端基准](../performance/tiered-e2e.md)。

---

## IOBackend（`*.io.type`）

| `io.type` | 实现 |
|-----------|------|
| `IOURING` | `IoUringBackend` |
| `SPDK` | `SpdkBackend` |

`SsdValueStore`（及 tiered 的 SSD 子配置）映射关系：

| 嵌套字段 | `IOBackend` 字段 |
|----------|------------------|
| `value.path` 或 `ssd_allocator.path` | `file_path` |
| `io.queue_depth` | `queue_cnt` |
| `io.base_offset_bytes / PAGE_SIZE` | `page_id_offset` |
| `io.type` | 工厂名 |

新后端需链接进 `force_link`（见 `kv_engine_register.cc`）。

---

## DRAM Allocator（`value.dram_allocator.type`）

`Factory<MallocApi, const std::string&, int64, const std::string&>`。仓库默认配置使用 **`CONCURRENT_SLAB_MEMORY_POOL`**；若省略 `dram_allocator.type`，`DramValueStore` 在代码中会回退到 **`R2_SLAB`**。

| `type` | 实现 | 别名 |
|--------|------|------|
| `PERSIST_LOOP_SLAB` | `PersistLoopShmMalloc` | `PersistLoopShmMalloc` |
| `R2_SLAB` | `R2alloc` | `R2ShmMalloc` |
| `CONCURRENT_SLAB_MEMORY_POOL` | `ConcurrentSlabMemoryPoolMalloc` | — |
| `PERSIST_MEMORY_POOL` | `PersistMemoryPoolMalloc` | — |

必填：`capacity_bytes`。遗留别名见 `memory/allocators/allocator_factory.h`（如 `PERSIST_LOOP_SHM_MALLOC`）。

`CONCURRENT_SLAB_MEMORY_POOL` 支持可选 `size_classes`（正整数数组，单位字节）。尺寸类含 8 字节元数据头，
请求 `r` 由第一个满足 `class >= 8 + r` 的档位承接；默认
`[8+32, 8+64, 8+80, 8+128, 8+272, 8+512, 8+1024]`，其中 `8 + dim*4` 两档服务 dim 20 / dim 68 的行，
避免被抬到 136 / 520。类表最大档决定可支持的 value 尺寸上限（默认 1024 字节），更宽的行需要显式列进
`size_classes`。其他 DRAM 分配器没有注册带 `size_classes` 的工厂，配置该字段会抛 `std::invalid_argument`。

### Value 长度按表固定

`ValueStore::SlotCapacity` 是槽容量，不是写入长度：`R2_SLAB` 直接返回 jemalloc 的可用尺寸档，
40 字节的行会读到 48 字节（#449）。

表的所有者让引擎知道真实长度：`SparseTensor::init` 为每个 tensor tag 调用
`BaseKV::RegisterTableValueSize(tag, shape[1] * sizeof(float))`，`tag` 即键高 8 位。
`KVEngineComposite` 据此在 `Get`、`BatchGet`、`BatchGetFlat` 与 `ReadValueByHandle` 中只返回注册长度；
槽容量小于注册长度、或写入字节数与注册长度不一致时抛错（`std::runtime_error` /
`std::invalid_argument`）。没有注册的 tag（独立 KV 用法、基准测试）保持旧行为，长度仍取槽容量。

因此默认 DRAM 分配器不需要在 value 前存长度头，也不会因 `+8` 字节头把 2 的幂次维度抬进下一个 jemalloc 档。

---

## SSD Allocator（`value.ssd_allocator.type`）

`SsdValueStore` 内联构造；默认 **`SSD_SLAB`**。静态 Bandana/MaxEmbed 布局不使用这两个 allocator。

| `type` | 实现 | 主要字段 |
|--------|------|----------|
| `SSD_SLAB` | `SsdSlabAllocator` | `capacity_bytes`；可选 `size_classes`（默认 128…4096）；`base_offset_bytes` |
| `SSD_BUDDY` | `SsdBuddyAllocator` | `capacity_bytes`；`min_block_size` / `max_block_size`；`base_offset_bytes` |

均需嵌套 `io` 对象。`plain` 是省略 `value.ssd_layout` 或显式 `"strategy": "plain"` 的现有 `SSD_VALUE_STORE`。

## 静态 SSD 布局

`SSD_STATIC_LAYOUT_VALUE_STORE` 直接保存 `key -> [(page, offset), ...]`。handle 是 `key + 1`，`0` 仍表示缺失；默认分层模式在 SSD handle 上加最高位，CLOCK 则使用独立逻辑 handle。key 必须小于 `2^63-1`。

| `value.ssd_layout.strategy` | 含义 |
|-----------------------------|------|
| `bandana` | 每个 key 一个固定页槽 |
| `maxembed` | 每个 key 一个 primary 槽，外加预算内的副本页 |

离线命令是 `recstore_ssd_layout partition|replicate|shrink|inspect`。`bandana` 只跑 partition；`maxembed` 在 partition 之后跑 replicate，需要更低副本率时再 shrink。运行时加载 artifact，并要求 `strategy` 和 `default_value_size_hint` 与文件一致。输入和 artifact 字节布局见 [ssd_layout.md](https://github.com/RecStore/RecStore/blob/main/src/storage/ssd_layout/ssd_layout.md)。

固定槽位不会 `Alloc` 或 `Free`。更新覆盖该 key 的全部副本；mapping 中没有的 key、变长 value 会直接失败。换 strategy 或 artifact 不能热切换，必须用空 engine 重新 `BulkLoad` 或 `LoadCheckpoint`。

Checkpoint v3 在原 metadata 之外保存 strategy 和 artifact checksum。v2 checkpoint 只能恢复到 plain engine；identity 不一致时拒绝加载，不会静默退回 plain。

`TIERED_VALUE_STORE` 可以把静态 store 当作 SSD 子 store。DRAM 选择仍是现有高水位：`dram_bytes_reserved + size <= capacity * high_watermark_ratio`。

## 分层安放与读缓存 { #tiered-placement-cache }

DRAM 装不下全部 value 时，这一层决定三件事：新 value 放哪、读过的 value 要不要另存一份、运行中怎么冷热互换。

| 概念 | 一句话 |
|------|--------|
| 安放 | value 首次写入时落 DRAM 还是 SSD |
| 高水位 | 安放可用的 DRAM 比例，默认 `0.85` |
| 缓存 | 从 DRAM 预扣一块，专门存 SSD 读结果 |
| 晋升 | SSD value 被读到门槛次数后进入 DRAM |
| 交换 | 用新晋 value 换掉 DRAM 中较冷的 value |

### 安放

默认策略 `none` 只做安放：写到高水位为止落 DRAM，其余落 SSD，之后不再移动。

`dram_keys_path` 把"先到先得"换成显式名单：文件是排序去重的 native `uint64` key，名单内的 key 可以用满高水位，名单外的 key 直接落 SSD。它只在 plain 布局、且没有启用 CLOCK 时生效，只决定首次写入的落点（表初始化、新行分配），不改变之后的驻留位置。名单应覆盖一个 epoch 会读到的全部行；只覆盖一部分时，漏掉的行每次访问都要付 SSD 读延迟，覆盖越差越慢。

`tools/benchmarks/build_tiered_dram_profile.py` 从稀疏特征文件生成名单：按运行时的 `abs(id) % cardinality` 折叠、用 `--profile-end` 截取历史窗口，输出 fused 或连续编码的排序去重 `uint64` 列表。`--dram-rows` 设为 DRAM 预算行数（`0.85 * capacity * dram_multiplier`），用默认 `density` 填满预算；只收窗口内出现的 key 会欠填预算，覆盖率明显更低。能扫完整 epoch 时扫完整 epoch，只拿历史窗口时窗口外新出现的行无法预先放入 DRAM，在仓库 DLRM 基准上覆盖率约 95%、吞吐比完整扫描低约 25%。

### 缓存

`lru` 从 DRAM 容量中预扣 `cache_budget_ratio` 作缓存，主安放上限变成 `high_watermark_ratio * (capacity - budget)`。主安放与缓存共用同一块 DRAM：写入同步更新缓存，释放 value 时缓存失效；正数 `expected_dram_bytes` 不超过原始高水位时不预留缓存，实际退化为 `none`。

缓存只对重复读有用。单次扫描或复用不足时，它占用的预算只会压低主安放。

### 交换

`clock` 不预扣缓存，DRAM 与 SSD 共享整个高水位预算，按访问热度在线交换。

SSD value 达到晋升门槛后，CLOCK 在同一分片里找较冷的 value 复用其 DRAM 槽位，每次最多检查 64 个候选，逻辑 handle 在交换期间不变。批量 SSD 读成功后先记录访问需求再尝试晋升：锁繁忙不会丢失已完成读取的需求，失败的 I/O 不获得晋升计数。

默认保留晋升 value 的 SSD 副本：未修改的副本被淘汰时无需回写，初始 DRAM value 或修改过的 value 先写回 SSD 再复用槽位；回写失败时保留原安放。关闭 `retain_backing_copies` 可释放 SSD 槽位，但之后每次淘汰都要重写。

`clock_cost_aware` 先比热度再比是否需要回写，不会为省写入而淘汰更热的数据。`clock_frequency_admission` 让两层访问频率按同一周期衰减，候选需要足够的频率优势才交换。`clock_async_exchange` 把候选放进有界队列由后台执行，队列满或锁繁忙时跳过本次晋升、后续访问可重试；SSD 需求读本身仍要等 I/O。两个队列上限必须为正数，包含正在执行的候选，额外缓冲区不计入 resident value 预算。

CLOCK 的 DRAM 命中使用快照与读取者保护：批量路径预取元数据并每 64 行发布一次读取状态，写入、释放和淘汰等待相关读取者结束。此模式不提供直接 value 指针或 RDMA 行地址，调用方走复制路径。

### 选哪个

| 策略 | 行为 |
|------|------|
| `none`（默认） | 只做安放，超出高水位进 SSD，不交换 |
| `lru` | 预扣缓存存放 SSD 读结果，不淘汰已安放的 value |
| `clock` | DRAM 与 SSD 按热度交换，共享整个高水位预算 |
| `adaptive` | 构造时按 `expected_dram_bytes` 选择直接 DRAM、LRU 或 CLOCK |

跨 step 有明显重复访问、活跃集装得进 DRAM 剩余预算时用 `clock`；只做一次扫描或没有复用时用 `none`，否则只剩交换开销。`lru` 只缓存 SSD 读结果，收益取决于重复读能否弥补它占用的预算。

`adaptive` 在选择时看工作集估计：放得下走直接读；溢出不超过估计工作集的 0.1% 用 LRU；其余用 CLOCK。工作集未知或会继续增长时保持 `expected_dram_bytes=0`，避免低估后停留在不做交换的策略。

库与 benchmark server 模板默认 `none`，`rs_demo` 的 tiered 配置默认 `clock`。

### 字段

跨 step 重复访问明显、且活跃行装得进 DRAM 剩余预算时用 `clock`；活跃集超过 DRAM 容量、只做一次扫描
或没有复用时用 `none`，此时 `clock` 只剩交换开销。
`lru` 只缓存 SSD 读结果、不改变主放置，收益取决于重复读能否弥补它占用的 DRAM 预算。
`rs_demo` 的 tiered 配置默认 `clock`，库与 benchmark server 模板默认 `none`。

字段位于 `value.tiering`：

| 字段 | 默认 | 含义 |
|------|------|------|
| `high_watermark_ratio` | `0.85` | DRAM 安放水位 |
| `dram_keys_path` | 空 | 排序去重的 native `uint64` key 名单，指定首次写入时优先放 DRAM 的 key；仅 plain 布局 |
| `cache_budget_ratio` | `0.05` | LRU 缓存预留比例，范围 `(0, 1]`；CLOCK 不使用此预留 |
| `cache_shards` | `16` | 缓存或 CLOCK 分片数 |
| `promote_min_misses` | `2` | SSD value 达到晋升条件所需的成功读取次数 |
| `expected_dram_bytes` | `0` | 完整工作集经 allocator 档位取整后的 value 字节数；`0` 表示未知 |
| `retain_backing_copies` | `true` | CLOCK 晋升后保留 SSD 副本；仅 plain 布局可关闭 |
| `clock_frequency_admission` | `false` | 使用共同衰减周期比较 DRAM 与 SSD 数据的访问频率 |
| `clock_cost_aware` | `false` | 在热度相同时，优先淘汰已有有效 SSD 副本、无需回写的 value |
| `clock_async_exchange` | `false` | 由后台线程执行 CLOCK 交换与回写 |
| `clock_exchange_queue_entries` | `256` | 后台交换中等待和执行的候选总数上限 |
| `clock_exchange_queue_bytes` | `4194304` | 上述候选的 value 缓冲区总字节上限 |

### 观测与基准

`benchmark_kv_engine --load_order=PATH` 接受覆盖 `[0, record_count)` 的无头二进制 uint64 排列，按历史热度从高到低加载；初始安放不固定后续驻留位置。生成顺序时只使用历史请求，不使用评估窗口的数据。

基准程序兼容 `--tiering_cache_policy`、`--tiering_cache_budget_ratio`、`--tiering_promote_min_misses` 及 `--tiered_*` 别名，同名参数指定不同值会报错；`--tiering_cache_shards` 控制分片数，CLOCK 扩展参数使用 `--tiered_clock_*`。

真实访问回放用 `--distribution=trace --access_trace=PATH`，`--warmup_access_trace=PATH` 指定独立预热窗口；trace 是无头二进制 uint64 key 流，每个工作线程顺序循环回放自己的连续片段。

比较安放策略时保持相同的 value DRAM 预算，并单独记录元数据、临时缓冲区和 RSS。`tiered_dram_live_allocs`、`tiered_ssd_live_allocs` 是当前主驻留数量，SSD 副本不算额外驻留；`tiered_clock_metadata_bytes` 只统计元数据数组；`tiered_clock_promotions` 是完成的晋升次数，`tiered_clock_writebacks` 是成功回写的 value 次数。

异步交换基准在阶段边界等待队列排空，`YCSB_RUN_MAINTENANCE` 同时给出排空耗时和包含该耗时的吞吐。大批量读取可合并相邻页并复用其他批次尚未完成的页读取，但会增加临时内存；延迟直方图溢出时，饱和的分位数桶只能作为下界。

---

## 配置样例

**DRAM + DRAM（仓库默认组合）**

与上面的配置骨架相同。

**DRAM + SSD**

```json
{
  "capacity": 1000000,
  "index": { "type": "DRAM_UNORDERED_MAP" },
  "value": {
    "type": "SSD_VALUE_STORE",
    "default_value_size_hint": 512,
    "path": "/data/recstore/value_pages.db",
    "ssd_allocator": {
      "type": "SSD_BUDDY",
      "capacity_bytes": 512000000,
      "min_block_size": 128,
      "max_block_size": 65536,
      "io": {
        "type": "IOURING",
        "queue_depth": 512,
        "base_offset_bytes": 4096
      }
    }
  }
}
```

**DRAM + tiered**

```json
{
  "capacity": 1000000,
  "index": { "type": "DRAM_EXTENDIBLE_HASH" },
  "value": {
    "type": "TIERED_VALUE_STORE",
    "default_value_size_hint": 512,
    "dram_allocator": {
      "type": "PERSIST_LOOP_SLAB",
      "capacity_bytes": 128000000,
      "path": "/dev/shm/recstore_data/tiered_dram"
    },
    "ssd_allocator": {
      "type": "SSD_BUDDY",
      "capacity_bytes": 512000000,
      "path": "/data/recstore/tiered_value_pages.db",
      "min_block_size": 128,
      "max_block_size": 65536,
      "io": {
        "type": "IOURING",
        "queue_depth": 512,
        "base_offset_bytes": 4096
      }
    },
    "tiering": {
      "high_watermark_ratio": 0.85,
      "cache_policy": "none",
      "cache_budget_ratio": 0.05,
      "promote_min_misses": 2,
      "cache_shards": 16
    }
  }
}
```

**SSD index + SSD value**

```json
{
  "capacity": 1000000,
  "index": {
    "type": "SSD_EXTENDIBLE_HASH",
    "path": "/data/recstore/index_pages.db",
    "io": {
      "type": "IOURING",
      "queue_depth": 512,
      "base_offset_bytes": 0
    }
  },
  "value": {
    "type": "SSD_VALUE_STORE",
    "default_value_size_hint": 512,
    "path": "/data/recstore/value_pages.db",
    "ssd_allocator": {
      "type": "SSD_SLAB",
      "capacity_bytes": 512000000,
      "size_classes": [128, 256, 512, 1024, 4096],
      "io": {
        "type": "IOURING",
        "queue_depth": 512,
        "base_offset_bytes": 4096
      }
    }
  }
}
```

---

## 扩展指南

[新增 Index、ValueStore 与 IOBackend](../dev/feature/storage.md)。
