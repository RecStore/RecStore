# PS 模块：gRPC / bRPC 与分布式接口说明


---

## 1. Proto 与包名

| 项 | gRPC | bRPC |
|----|------|------|
| 文件 | `proto/ps.proto` | `proto/ps_brpc.proto` |
| `package` | `recstoreps` | `recstoreps_brpc` |
| 生成服务 | `grpc::Service`（`ps.grpc.pb.h`） | `cc_generic_services = true`，同步 `Rpc` 方法（`ps_brpc.pb.h`） |



```protobuf
service ParameterService {
  rpc GetParameter(GetParameterRequest) returns (GetParameterResponse);
  rpc Command(CommandRequest) returns (CommandResponse);
  rpc PutParameter(PutParameterRequest) returns (PutParameterResponse);
  rpc UpdateParameter(UpdateParameterRequest) returns (UpdateParameterResponse);
  rpc InitEmbeddingTable(InitEmbeddingTableRequest) returns (InitEmbeddingTableResponse);
}
```

---

## 2. RPC 请求 / 响应字段与服务端实现

服务端实现中，gRPC 为 `ParameterServiceImpl`（`grpc/grpc_ps_server.cpp`），bRPC 为 `BRPCParameterServiceImpl`（`brpc/brpc_ps_server.cpp`）。二者均持有 `CachePS* cache_ps_`

---

### 2.1 `GetParameter`

**Proto（`GetParameterRequest` / `GetParameterResponse`）**

| 字段 | 方向 | Proto 类型 | 服务端使用说明 |
|------|------|------------|----------------|
| `keys` | 请求 | `optional bytes` | 必填。解释为连续 `uint64_t`，长度须为 `8` 的倍数。 |
| `model_name` | 请求 | `optional bytes` | 当前服务端未读取，不影响处理。 |
| `perf` | 请求 | `optional bool` | 若为真则打 perf / 计时分支。 |
| `keys` | 响应 | `optional bytes` | **当前服务端未设置**。 |

**gRPC 处理函数**（`grpc/grpc_ps_server.cpp`）

```cpp
grpc::Status GetParameter(grpc::ServerContext* context,
                          const recstoreps::GetParameterRequest* request,
                          recstoreps::GetParameterResponse* reply) override;
```

- `base::ConstArray<uint64_t> keys_array(request->keys());` —— 即用 `ConstArray` 对 `std::string`（bytes）的构造函数，按 `sizeof(uint64_t)` 定长切 key。
- `cache_ps_->GetParameterRun2Completion(keys_array, packs, /*tid=*/0);`
- `ParameterCompressor::ToBlock` 后 `reply->mutable_parameter_value()->swap(blocks[0]);`

**bRPC 处理函数**（`brpc/brpc_ps_server.cpp`）

```cpp
void GetParameter(google::protobuf::RpcController* controller,
                  const recstoreps_brpc::GetParameterRequest* request,
                  recstoreps_brpc::GetParameterResponse* response,
                  google::protobuf::Closure* done);
```

- `ExtractPayloadBytes(cntl, request->keys(), ...)`：若 `request_attachment()` 非空则优先用附件，否则用 `request->keys()`；再 `keys_array.SetData(keys_data, keys_size)`，且校验 `keys_size % sizeof(uint64_t) == 0`。
- 同样 `cache_ps_->GetParameterRun2Completion(keys_array, packs, 0);`
- 结果：`compressor.AppendToIOBuf(&cntl->response_attachment());`（大块走 IOBuf，而非仅填 `response` 的 bytes 字段）。

**`CachePS` 调用**（`base/cache_ps_impl.h`）

```cpp
bool GetParameterRun2Completion(key_t key, ParameterPack& pack, int tid);        
bool GetParameterRun2Completion(base::ConstArray<uint64_t> keys,
                                std::vector<ParameterPack>& packs,
                                int tid);
```


---

### 2.2 `PutParameter`

**Proto**

| 字段 | 方向 | Proto 类型 | 说明 |
|------|------|------------|------|
| `parameter_value` | 请求 | `optional bytes` | 整块缓冲区视为 `ParameterCompressReader` 布局（与 `ParameterCompressItem` 序列一致）。 |
| `sucess` | 响应 | `optional bool` | 拼写与 proto 一致。**当前 gRPC / bRPC 服务端均未调用 `set_sucess`**，成功时仅返回 RPC 成功；不要依赖该字段。 |

**gRPC**

```cpp
grpc::Status PutParameter(grpc::ServerContext* context,
                          const recstoreps::PutParameterRequest* request,
                          recstoreps::PutParameterResponse* reply) override;
```

- `reader = reinterpret_cast<const ParameterCompressReader*>(request->parameter_value().data());`
- 对 `i in [0, reader->item_size())`：`cache_ps_->PutSingleParameter(reader->item(i), /*tid=*/0);`

**bRPC**

```cpp
void PutParameter(google::protobuf::RpcController* controller,
                  const recstoreps_brpc::PutParameterRequest* request,
                  recstoreps_brpc::PutParameterResponse* response,
                  google::protobuf::Closure* done);
```

- `ExtractPayloadBytes(cntl, request->parameter_value(), ...)` 得到 `payload_data` / `payload_size`。
- `reader = reinterpret_cast<const ParameterCompressReader*>(payload_data);`
- `reader->Valid(payload_size)` 不通过则打日志并返回。
- 同样循环 `cache_ps_->PutSingleParameter(reader->item(i), 0);`

**`CachePS`**

```cpp
void PutSingleParameter(const ParameterCompressItem* item, int tid);
```


---

### 2.3 `UpdateParameter`

**Proto**

| 字段 | 类型 | 说明 |
|------|------|------|
| `table_name` | `string` | 与 `InitEmbeddingTable` 注册的表名一致。 |
| `gradients` | `optional bytes` | 与 Put 相同布局的压缩梯度批次。 |
| `success` | `optional bool` | 服务端 `reply->set_success(...)`。 |

**gRPC**

```cpp
grpc::Status UpdateParameter(grpc::ServerContext* context,
                             const recstoreps::UpdateParameterRequest* request,
                             recstoreps::UpdateParameterResponse* reply) override;
```

- `table_name = request->table_name();`
- `reader = reinterpret_cast<const ParameterCompressReader*>(request->gradients().data());`（**无** `Valid`）
- `success = cache_ps_->UpdateParameter(table_name, reader, /*tid=*/0);`
- `reply->set_success(success);`，异常时 `set_success(false)`。

**bRPC**

```cpp
void UpdateParameter(google::protobuf::RpcController* controller,
                     const recstoreps_brpc::UpdateParameterRequest* request,
                     recstoreps_brpc::UpdateParameterResponse* reply,
                     google::protobuf::Closure* done);
```

- `gradients` 经 `ExtractPayloadBytes`；`reader->Valid(payload_size)` 不通过则抛错并 `set_success(false)`。
- 同样 `cache_ps_->UpdateParameter(table_name, reader, 0)` → `reply->set_success(success)`。

**`CachePS`**

```cpp
bool UpdateParameter(const std::string& table_name,
                     const ParameterCompressReader* reader,
                     unsigned tid);
```

需已 `InitTable`；内部 `optimizer_->Update(table_name, reader, tid)`（`optimizer/optimizer.cpp`）。

---

### 2.4 `InitEmbeddingTable`

**Proto**

| 字段 | 类型 | 说明 |
|------|------|------|
| `table_name` | `string` | 逻辑表名。 |
| `config_payload` | `optional bytes` | UTF-8 JSON，需含 `num_embeddings`、`embedding_dim`（与 `EmbeddingTableConfig::Serialize()` 一致）。 |
| `success` | `optional bool` | 解析失败或缺 `config_payload` 时为 `false`。 |

**gRPC**

```cpp
grpc::Status InitEmbeddingTable(
    grpc::ServerContext* context,
    const recstoreps::InitEmbeddingTableRequest* request,
    recstoreps::InitEmbeddingTableResponse* reply) override;
```

- `request->has_config_payload()` 为假 → `reply->set_success(false)`。
- `nlohmann::json::parse(request->config_payload());` 取 `uint64_t num_embeddings`、`embedding_dim`（`cfg.value("num_embeddings", 0)` 等）。
- `init_success = cache_ps_->InitTable(request->table_name(), num_embeddings, embedding_dim);`
- `reply->set_success(init_success);`

**bRPC**：同上逻辑，签名为 `InitEmbeddingTable(RpcController*, const InitEmbeddingTableRequest*, InitEmbeddingTableResponse*, Closure*)`。

**`CachePS`**

```cpp
bool InitTable(const std::string& table_name,
               uint64_t num_embeddings,
               uint64_t embedding_dim);
```

首次会创建默认 `SGD(0.01)` 并 `optimizer_->Init(..., base_kv_.get())`（见 `cache_ps_impl.h`）。

---

### 2.5 `Command`

| 字段 | 含义 |
|------|------|
| `command` | 枚举：`CLEAR_PS`、`RELOAD_PS`、`LOAD_FAKE_DATA`、`DUMP_FAKE_DATA` |
| `arg1` / `arg2` / `arg3` | `repeated bytes`，按具体命令解析 |
| `reply` | 文本回复 |

**实现要点**：见 **§5.2** 表中 `Command` 各行；`LOAD_FAKE_DATA` / `DUMP_FAKE_DATA` 主要为带宽压测，不读写 `BaseKV`。

---

## 3. 统一入口：`ps_server`

- 源码：`ps_server.cpp`。
- 读取 `--config_path`（文件不存在时可回退 `--brpc_config_path`）。
- 从 `cache_ps.ps_type` 取值（大小写不敏感）：`GRPC` → 工厂键 `GRPCParameterServer`；`BRPC` → `BRPCParameterServer`。
- 流程：`Factory<BaseParameterServer>::NewInstance(...)` → `Init(config)` → `Run()`。

---

## 4. 服务端实现：单进程多监听（单分片 / 多分片）

### 4.1 gRPC — `GRPCParameterServer`（`grpc/grpc_ps_server.cpp`）

| 模式 | 条件 | 监听与存储 |
|------|------|------------|
| 单分片 | `cache_ps.num_shards` 缺省或 `≤ 1` | 固定 `0.0.0.0:15000`；单个 `CachePS(config_["cache_ps"])` |
| 多分片 | `num_shards > 1` 且提供 `cache_ps.servers`（长度等于 `num_shards`） | 每个元素 `{host, port, shard}` 一线程：`ServerBuilder` 监听 `host:port`；从 `cache_ps` 拷贝出 `shard_config`，若存在 `base_kv_config.path` 则追加 `_{shard}` 避免路径冲突；每线程独立 `CachePS` + `ParameterServiceImpl` |

### 4.2 bRPC — `BRPCParameterServer`（`brpc/brpc_ps_server.cpp`）

| 模式 | 条件 | 监听与存储 |
|------|------|------------|
| 单分片 | 同上 | `0.0.0.0:` + `FLAGS_brpc_server_port`（默认 15000）；单个 `CachePS` |
| 多分片 | 同上 | 每 shard 一线程监听 `host:port`；当前实现每线程使用**同一份** `config_["cache_ps"]` 构造 `CachePS`（**未**像 gRPC 那样自动改写 `path` 后缀），部署时需自行避免多进程数据目录冲突 |

**工厂注册**：

- `FACTORY_REGISTER(BaseParameterServer, GRPCParameterServer, GRPCParameterServer)`
- `FACTORY_REGISTER(BaseParameterServer, BRPCParameterServer, BRPCParameterServer)`

---

## 5. 服务端核心：`CachePS` 与存储层 `BaseKV`

gRPC / bRPC 的 `ParameterServiceImpl` / `BRPCParameterServiceImpl` 不直接碰 KV 引擎，统一通过 **`CachePS`**（`base/cache_ps_impl.h`）访问 **`BaseKV`**
### 5.1 `CachePS` 如何创建存储引擎

构造时从 `cache_ps` JSON 读取：

- `num_threads` → `BaseKVConfig::num_threads_`
- `base_kv_config` → `BaseKVConfig::json_config_`

随后 `base::ResolveEngine(kv_config)` 根据 `index_type` / `value_type` 等解析具体引擎名，再通过 `base::Factory<BaseKV, const BaseKVConfig&>::NewInstance(engine, cfg)` 创建 **`std::unique_ptr<BaseKV> base_kv_`**。引擎注册与配置字段说明见 `base_kv.h` 顶部注释（`path`、`value_size`、HYBRID 的 `shmcapacity`/`ssdcapacity` 等）。



### 5.2 RPC → `CachePS` → 存储 / 优化器（调用链）

以下对 **gRPC 与 bRPC 服务端** 一致（实现代码对称）。

| RPC / 分支 | `CachePS` 入口 | 进一步调用 | 说明 |
|------------|----------------|------------|------|
| **GetParameter** | `GetParameterRun2Completion(keys, packs, tid)` | `base_kv_->BatchGet(keys, &values, tid)`，再组装 `ParameterPack` → `ParameterCompressor` 回包 | 只读 **原始 uint64 key**，不经 `SparseTensor` 打 tag。 |
| **PutParameter** | `PutSingleParameter(item, tid)`（按条循环） | `base_kv_->Put(key, string_view(embedding bytes), tid)` | 与 Get 相同，**直连 `BaseKV`**，key 无 optimizer tag。 |
| **InitEmbeddingTable** | `InitTable(table_name, num_embeddings, embedding_dim)` | 懒创建 `SGD(0.01)`（若尚无 `optimizer_`），再 `optimizer_->Init({table_name}, config, base_kv_.get())` | `SGD::Init` 为每张表创建 `SparseTensor`，把 **`BaseKV*`** 存进 tensor，供后续 Update 使用。 |
| **UpdateParameter** | `UpdateParameter(table_name, reader, tid)` | `optimizer_->Update(table_name, reader, tid)` | 经 `SparseTensor` 对 key 做 **tag 拼接** 后再 `BatchGet` / `Put`（见 `optimizer/optimizer.cpp`）。 |
| **Command `CLEAR_PS`** | `Clear()` | `base_kv_->clear()` | 清空 KV。 |
| **Command `RELOAD_PS`** | `Initialize(arg1, arg2)` | 当前实现内 `LoadCkpt` **为空实现**（直接 `return true`），**未**调用 `base_kv_` 加载检查点 | 若需真实重载，要在 `CachePS::LoadCkpt` 中接存储层 API。 |
| **Command `LOAD_FAKE_DATA`** | — | **不访问** `BaseKV` | 服务端按 `arg1` 中 `int64_t` 字节数生成随机 `reply` 载荷，测下行带宽。 |
| **Command `DUMP_FAKE_DATA`** | — | **不访问** `BaseKV` | 客户端上行 payload 由框架接收，服务端 `reply` 确认，测上行带宽。 |




---




## 6. 分布式客户端（跨 shard 路由）

### 6.1 配置 JSON

顶层对象需包含 `distributed_client`（也可将整份配置传入，构造器会抽取该段），例如：

```json
{
  "distributed_client": {
    "num_shards": 2,
    "hash_method": "city_hash",
    "max_keys_per_request": 16384,
    "max_payload_bytes_per_request": 1048576,
    "servers": [
      {"host": "127.0.0.1", "port": 15000, "shard": 0},
      {"host": "127.0.0.1", "port": 15001, "shard": 1}
    ]
  }
}
```

| 字段 | 类型 | 默认值 | 含义 |
|------|------|--------|------|
| `servers` | 数组 | （必填） | 每项含 `host`、`port`、`shard`；`shard` 为逻辑分片号，用于与 `GetShardId` 结果对应。 |
| `num_shards` | 整数 | （必填） | 参与取模的分片数，必须 `> 0`。`servers` 的 `shard` 必须恰好覆盖 `0 .. num_shards-1` 且不重复；缺失、重复或越界在构造时抛 `std::invalid_argument`。 |
| `hash_method` | 字符串 | `"city_hash"` | `"city_hash"` → `GetHash(key) % num_shards_`（`base/hash.h`）；`"simple_mod"` → `key % num_shards_`。 |
| `max_keys_per_request` | 整数 | `16384` | 发往单个 shard 的每个 RPC 最多携带的 key 数；超出时按序切块，块内顺序保留，多个分片之间并行。显式配置的小值仍会生效（用于测试/限制单请求大小）。 |
| `max_payload_bytes_per_request` | 整数 | `1048576` | 单个 RPC 的近似字节预算，`EffectiveChunkKeys` 取 `max_keys_per_request` 与 `预算 / 行字节数` 的较小值；小于 `65536` 时告警并钳到 64 KiB。跨主机高 RTT 部署可调大，本机可调小。 |

路由约定：`shard_id = f(key) % num_shards`，其中 `f` 由 `hash_method` 决定。Get / Put / Update 先 `PartitionKeys` 得到每个分片的 key 及原始下标，再对非空分片并发调用底层单机客户端，最后按原始下标写回**与输入 keys 相同顺序**的输出。只有一个分片有数据时直接在调用线程执行；`num_shards == 1` 时跳过分区与搬运，直接按块读写调用方缓冲区。

单个 RPC 的 key 数取 `max_keys_per_request` 与字节预算的较小值，避免大 embedding 维触达 bRPC 默认 64 MiB 的请求体上限。

`max_keys_per_request` 的新默认值 `16384` 只在配置省略该字段时生效：仓库自带 `recstore_config.json` 显式写了 `500`，`model_zoo/criteo_kaggle/recstore_config.json` 写了 `65536`。`SparseGradientCommit` 的跨分片并行与 shard 内 chunk 顺序不依赖 `max_keys_per_request`，shipped 配置的 `500` 也能获得并行收益（实测 100K key 约 3.24x）；1 MiB 字节预算在 key 上限足够大时才会进一步减少单 shard RPC 数。`GRPCParameterClient::GetParameter` 使用每次调用的 `CompletionQueue` 保证并发安全，极小批量高频调用会多一次创建/销毁开销；若 profiling 证明显著可再池化。

---

### 6.2 `DistributedGRPCParameterClient`（`grpc/dist_grpc_ps_client.*`）

- **工厂键**：`distributed_grpc` — `FACTORY_REGISTER(BasePSClient, distributed_grpc, DistributedGRPCParameterClient, json)`。
- **内部结构**：`std::vector<std::unique_ptr<GRPCParameterClient>> clients_`，`shard_to_client_index_[shard] → clients_` 下标；构造时对每个 `ServerConfig` 生成 `{"host","port","shard"}` 的 JSON 并 `make_unique<GRPCParameterClient>`。

### 6.3 `DistributedBRPCParameterClient`（`brpc/dist_brpc_ps_client.*`）

- **工厂键**：`distributed_brpc` — `FACTORY_REGISTER(BasePSClient, distributed_brpc, DistributedBRPCParameterClient, json)`。
- **内部结构**：与 gRPC 版对称，底层为 `BRPCParameterClient`。分片、分区、合并、`std::async` 并发模式与 **§6.4 / §6.5** 描述一致。

---

### 6.4 对外接口

两类分布式客户端均 **`public` 继承 `recstore::BasePSClient`**。

**实现 `BasePSClient` 的方法（签名见 `ps/base/base_client.h`）**

| 方法 | 分布式行为概要 |
|------|----------------|
| `GetParameter(keys, values)` | 按 shard 分区后并发读，再按原始下标写回 `values`。 |
| `GetParameterFlatWithFound(keys, values, found, rows, dim)` | 同上，并回填每行的命中掩码。 |
| `PutParameter(keys, values)` | 按 shard 分区并 gather 对应行后并发写，任一分片失败则返回 -1。 |
| `UpdateParameter(table, keys, grads, lr)` | 按 shard 分区并 gather 梯度行后并发更新。 |
| `SparseGradientCommit(table, h, keys, grads)` | 按 shard 分区梯度并**并发**提交；空分片也发送一个空包作为 end marker；返回各分片 committed step 的最小值（负错误码原样透传）。 |
| `InitEmbeddingTable(table, config)` | **广播**：每个 shard 都建同名表，任一失败或 tag 不一致则返回 -1。 |
| `Command(PSCommand)` | **广播**：每个底层 client 异步 `Command(command)`，仅等待完成。 |

**扩展接口（头文件中声明，非 `BasePSClient` 虚函数）**

| 方法 | 说明 |
|------|------|
| `int shard_count() const` | 返回构造时的 `num_shards_`。 |
| `bool ClearPS()` | 对所有 shard 异步 `ClearPS()`，**全部 true** 才返回 `true`。 |
| `bool LoadFakeData(int64_t n)` / `bool DumpFakeData(int64_t n)` | 各 shard 各调一遍。 |
| `bool LoadCkpt(model_paths, emb_paths)` | 各 shard 并行 `LoadCkpt`；全成功才 `true`。 |

**私有辅助（实现思路，不对外）**

- `GetShardId(uint64_t key) const`：哈希或取模得到 `0 .. num_shards_-1`。
- `PartitionKeys(keys, keys_by_shard, indices_by_shard, active_shards)`：写入调用方提供的局部缓冲区，不在客户端实例上保留可变状态，因此同一实例可被多线程并发调用。
- `EffectiveChunkKeys(dim)`：`max_keys_per_request` 与字节预算的较小值。
- `RunShards(shards, fn)`：第一个分片在调用线程执行，其余分片各由一个 `std::async` 执行；单分片或多分片中只有一个活跃分片时不创建线程。

---

### 6.5 客户端侧实现要点

1. **单 key 归属唯一 shard**：任意 key 只发往一个 `GRPCParameterClient` / `BRPCParameterClient`，避免双写。
2. **并行度**：按 shard 维度并发，空分片跳过。`BRPCParameterClient` 的 Get/Put/Update/Exchange 全部使用每次调用的局部 request/controller/stub，channel 本身线程安全；`GRPCParameterClient` 的 Get 使用每次调用的局部请求缓冲与 CompletionQueue（stub 线程安全），因此同一分片客户端可被并发调用。
3. **分片内顺序**：单个分片超过 `max_keys_per_request` 时按序切块并**串行**发送，保证 `SparseGradientCommit` 的 chunk 顺序。
4. **顺序恢复**：分片返回的行顺序与发往该分片的子 key 顺序一致；用 `indices_by_shard[shard][i] → original_index` 写回 `values[original_index]`。


---


## 7. 测试方法

### 7.1 C++ 集成测试（CTest）

在已配置并编译的 `build/` 目录下，下列目标依赖**本机已有 PS 进程**在测试配置的地址/端口上监听（测试源码里多为 `127.0.0.1:15000` 或双端口 15000/15001 等，与 `grpc_ps_client_test.cpp`、`dist_grpc_ps_client_test.cpp`、`brpc_ps_client_test.cpp`、`dist_brpc_ps_client_test.cpp` 一致）：

```bash
cd build
ctest -R grpc_ps_client_test -VV
ctest -R dist_grpc_ps_client_test -VV
ctest -R brpc_ps_client_test -VV
ctest -R dist_brpc_ps_client_test -VV
```



## 8. 文档与代码索引

| 内容 | 位置 |
|------|------|
| PS 侧缓存与 KV 封装 | `ps/base/cache_ps_impl.h` |
| gRPC proto | `proto/ps.proto` |
| bRPC proto | `proto/ps_brpc.proto` |
| gRPC 服务端 | `grpc/grpc_ps_server.cpp` |
| bRPC 服务端 | `brpc/brpc_ps_server.cpp` |
| gRPC 单机客户端 | `grpc/grpc_ps_client.*` |
| gRPC 分布式客户端 | `grpc/dist_grpc_ps_client.*` |
| bRPC 单机客户端 | `brpc/brpc_ps_client.*` |
| bRPC 分布式客户端 | `brpc/dist_brpc_ps_client.*` |
| 进程入口 | `ps_server.cpp` |
