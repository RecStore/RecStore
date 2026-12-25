#include "ps/rdma/raw_verbs_transport.h"

#include <arpa/inet.h>

#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "ps/rdma/control_plane.h"
#include "base/log.h"

namespace petps {
namespace {

constexpr std::uint32_t kRawVerbsPsn = 3185;
constexpr int kRawVerbsCqDepth       = 4096;
constexpr int kRawVerbsRecvDepth     = 1024;

std::string IbvError(const char* op) { return std::string(op) + " failed"; }

std::string GidString(const ibv_gid& gid) {
  char text[INET6_ADDRSTRLEN] = {};
  return inet_ntop(AF_INET6, gid.raw, text, sizeof(text)) == nullptr
           ? "invalid"
           : text;
}

std::string QpCreateError(const RawVerbsConfig& config, int node) {
  return "ibv_create_qp failed: likely insufficient RDMA QP resources "
         "(global_id=" +
         std::to_string(config.global_id) +
         ", local_lane=" + std::to_string(config.local_lane) +
         ", remote_lane=" + std::to_string(config.remote_lane) +
         ", node=" + std::to_string(node) +
         ", num_servers=" + std::to_string(config.num_servers) +
         ", num_clients=" + std::to_string(config.num_clients) +
         "). Reduce --client-count or --qps-per-client-per-shard.";
}

// Opt-in RDMA wire trace for offline NIC bandwidth reconstruction.
//
// RECSTORE_RDMA_WIRE_TRACE=<path> appends one JSONL record per posted work
// request; RECSTORE_RDMA_WIRE_TRACE_TAG labels the writer (default: pid). The
// `node` field is the peer global node id, so client requests and server
// responses can be separated after the run. Disabled by default: the hot path
// costs one null check.
class RdmaWireTrace {
public:
  static RdmaWireTrace& Instance() {
    static RdmaWireTrace instance;
    return instance;
  }

  void Record(const char* op, int self, int node, std::size_t bytes) {
    if (file_ == nullptr) {
      return;
    }
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    const auto stamp =
        static_cast<unsigned long long>(now.tv_sec) * 1000000000ull +
        static_cast<unsigned long long>(now.tv_nsec);
    char line[224];
    const int written = std::snprintf(
        line,
        sizeof(line),
        "{\"t\":%llu,\"tag\":\"%s\",\"pid\":%d,\"op\":\"%s\","
        "\"self\":%d,\"node\":%d,\"bytes\":%llu}\n",
        stamp,
        tag_.c_str(),
        static_cast<int>(getpid()),
        op,
        self,
        node,
        static_cast<unsigned long long>(bytes));
    if (written <= 0) {
      return;
    }
    // snprintf returns the *would-be* length; anything that did not fit in
    // `line` would read past the buffer here. kMaxTagLen keeps this
    // unreachable in practice; if it ever trips, drop the record instead of
    // emitting a truncated (invalid) JSONL line.
    if (static_cast<std::size_t>(written) >= sizeof(line)) {
      return;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    buffer_.append(line, static_cast<std::size_t>(written));
    // The PS server is killed rather than shut down cleanly, so a purely
    // size-triggered flush silently drops whatever sits in the buffer at
    // exit. A time budget bounds that loss to kFlushIntervalNs of posts.
    if (buffer_.size() >= kFlushBytes ||
        stamp - last_flush_ns_ >= kFlushIntervalNs) {
      FlushLocked();
      last_flush_ns_ = stamp;
    }
  }

  ~RdmaWireTrace() {
    std::lock_guard<std::mutex> guard(mutex_);
    FlushLocked();
    if (file_ != nullptr) {
      std::fclose(file_);
    }
  }

private:
  RdmaWireTrace() {
    const char* path = std::getenv("RECSTORE_RDMA_WIRE_TRACE");
    if (path == nullptr || *path == '\0') {
      return;
    }
    const char* tag = std::getenv("RECSTORE_RDMA_WIRE_TRACE_TAG");
    tag_ = (tag != nullptr && *tag != '\0') ? tag : std::to_string(getpid());
    // Keep every record inside `line[224]` in Record(); the fixed fields
    // already take ~90 bytes at their widest.
    if (tag_.size() > kMaxTagLen) {
      tag_.resize(kMaxTagLen);
    }
    file_ = std::fopen(path, "a");
  }

  void FlushLocked() {
    if (file_ != nullptr && !buffer_.empty()) {
      std::fwrite(buffer_.data(), 1, buffer_.size(), file_);
      std::fflush(file_);
    }
    buffer_.clear();
  }

  static constexpr std::size_t kMaxTagLen  = 64;
  static constexpr std::size_t kFlushBytes = 256 * 1024;
  // 100ms worth of posts is negligible to lose at process kill time.
  static constexpr unsigned long long kFlushIntervalNs = 100ull * 1000 * 1000;
  std::FILE* file_                                     = nullptr;
  std::string tag_;
  std::string buffer_;
  unsigned long long last_flush_ns_ = 0;
  std::mutex mutex_;
};

struct OpenedRawVerbsDevice {
  ibv_context* context = nullptr;
  int gid_index        = -1;
  ibv_port_attr port_attr{};
  ibv_gid gid{};
};

OpenedRawVerbsDevice OpenDeviceExplicit(const RawVerbsConfig& config) {
  // ibv_fork_init must be called before any other libibverbs API.
  // It sets MADV_DONTFORK on all mmap'd regions (CQ/QP memory) so that
  // forked child processes (e.g. DataLoader workers) don't inherit them.
  // Without this, child exit corrupts the parent's RDMA state.
  static const bool fork_init_done = []() {
    ibv_fork_init();
    return true;
  }();
  (void)fork_init_done;

  int device_count     = 0;
  ibv_device** devices = ibv_get_device_list(&device_count);
  if (devices == nullptr || device_count == 0) {
    throw std::runtime_error("no RDMA devices found");
  }
  for (int i = 0; i < device_count; ++i) {
    if (config.device_name != ibv_get_device_name(devices[i]))
      continue;
    ibv_context* candidate = ibv_open_device(devices[i]);
    if (candidate == nullptr)
      throw std::runtime_error("ibv_open_device failed");
    ibv_port_attr port_attr{};
    if (ibv_query_port(candidate, config.port_num, &port_attr) != 0 ||
        port_attr.state != IBV_PORT_ACTIVE) {
      ibv_close_device(candidate);
      throw std::runtime_error("configured RDMA port is not active");
    }
    const bool is_ib = port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND;
    if ((config.fabric_mode == recstore::RdmaFabricMode::kIb) != is_ib) {
      ibv_close_device(candidate);
      throw std::runtime_error(
          "configured RDMA fabric mode does not match link layer");
    }
    ibv_gid gid{};
    if (ibv_query_gid(candidate, config.port_num, config.gid_index, &gid) !=
        0) {
      ibv_close_device(candidate);
      throw std::runtime_error("configured RDMA gid_index is unavailable");
    }
    if (!is_ib) {
      std::ifstream type_input(
          std::string("/sys/class/infiniband/") + config.device_name +
          "/ports/" + std::to_string(config.port_num) + "/gid_attrs/types/" +
          std::to_string(config.gid_index));
      std::string gid_type;
      std::getline(type_input, gid_type);
      const std::string expected =
          config.fabric_mode == recstore::RdmaFabricMode::kRocEv1
              ? "RoCE v1"
              : "RoCE v2";
      if (gid_type != expected) {
        ibv_close_device(candidate);
        throw std::runtime_error(
            "configured RDMA GID type does not match fabric mode");
      }
    }
    ibv_free_device_list(devices);
    return {candidate, config.gid_index, port_attr, gid};
  }
  ibv_free_device_list(devices);
  throw std::runtime_error("configured RDMA device was not found");
}

void ModifyQpToInit(ibv_qp* qp, std::uint8_t port) {
  ibv_qp_attr attr{};
  attr.qp_state        = IBV_QPS_INIT;
  attr.port_num        = port;
  attr.pkey_index      = 0;
  attr.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_ATOMIC;
  const int flags =
      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
  if (ibv_modify_qp(qp, &attr, flags) != 0) {
    throw std::runtime_error(IbvError("ibv_modify_qp INIT"));
  }
}

void FillAhAttr(
    ibv_ah_attr* ah_attr,
    std::uint16_t remote_lid,
    const std::uint8_t* remote_gid,
    int local_gid_index,
    std::uint8_t port,
    recstore::RdmaFabricMode mode,
    std::uint8_t hop_limit,
    std::uint8_t traffic_class,
    std::uint32_t flow_label) {
  std::memset(ah_attr, 0, sizeof(*ah_attr));
  ah_attr->dlid          = remote_lid;
  ah_attr->sl            = 0;
  ah_attr->src_path_bits = 0;
  ah_attr->port_num      = port;
  if (remote_gid != nullptr && mode != recstore::RdmaFabricMode::kIb) {
    ah_attr->is_global = 1;
    std::memcpy(&ah_attr->grh.dgid, remote_gid, 16);
    ah_attr->grh.sgid_index    = local_gid_index;
    ah_attr->grh.hop_limit     = hop_limit;
    ah_attr->grh.traffic_class = traffic_class;
    ah_attr->grh.flow_label    = flow_label;
  }
}

void ModifyQpToRtr(
    ibv_qp* qp,
    const RawVerbsNodeMeta& remote,
    int local_gid_index,
    std::uint8_t port,
    recstore::RdmaFabricMode mode,
    std::uint8_t hop_limit,
    std::uint8_t traffic_class,
    std::uint32_t flow_label) {
  ibv_port_attr port_attr{};
  if (ibv_query_port(qp->context, port, &port_attr) != 0) {
    throw std::runtime_error(IbvError("ibv_query_port for active MTU"));
  }
  ibv_qp_attr attr{};
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = static_cast<ibv_mtu>(
      std::min(static_cast<int>(port_attr.active_mtu),
               static_cast<int>(remote.active_mtu)));
  attr.dest_qp_num        = remote.qpn;
  attr.rq_psn             = remote.psn;
  attr.max_dest_rd_atomic = 16;
  attr.min_rnr_timer      = 12;
  FillAhAttr(
      &attr.ah_attr,
      remote.lid,
      remote.gid,
      local_gid_index,
      port,
      mode,
      hop_limit,
      traffic_class,
      flow_label);
  const int flags =
      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
  if (ibv_modify_qp(qp, &attr, flags) != 0) {
    throw std::runtime_error(IbvError("ibv_modify_qp RTR"));
  }
}

void ModifyQpToRts(ibv_qp* qp) {
  ibv_qp_attr attr{};
  attr.qp_state      = IBV_QPS_RTS;
  attr.sq_psn        = kRawVerbsPsn;
  attr.timeout       = 14;
  attr.retry_cnt     = 7;
  attr.rnr_retry     = 7;
  attr.max_rd_atomic = 16;
  const int flags =
      IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
      IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC;
  if (ibv_modify_qp(qp, &attr, flags) != 0) {
    throw std::runtime_error(IbvError("ibv_modify_qp RTS"));
  }
}

} // namespace

std::string
DescribeRawVerbsCompletionError(const RawVerbsCompletionError& error) {
  return std::string("raw verbs CQ error: ") + ibv_wc_status_str(error.status) +
         " class=" + RawVerbsErrorClassToString(error.error_class) +
         " wr_id=" + std::to_string(error.wr_id) +
         " opcode=" + std::to_string(static_cast<int>(error.opcode));
}

RawVerbsCompletionException::RawVerbsCompletionException(
    const RawVerbsCompletionError& error, const std::string& context)
    : std::runtime_error(DescribeRawVerbsCompletionError(error) +
                         (context.empty() ? std::string() : " " + context)),
      error_(error) {}

struct RawVerbsTransport::Impl {
  explicit Impl(const RawVerbsConfig& c)
      : config(c), allocator(c.local_region_bytes, c.allocation_start_offset) {}

  RawVerbsConfig config;
  ibv_context* context = nullptr;
  int gid_index        = -1;
  ibv_pd* pd           = nullptr;
  ibv_cq* cq           = nullptr;
  ibv_mr* local_mr     = nullptr;
  std::vector<ibv_mr*> extra_mrs;
  void* local_base        = nullptr;
  bool owns_local_base    = false;
  std::size_t local_bytes = 0;
  RawVerbsRegionAllocator allocator;
  std::vector<RawVerbsNodeMeta> metas;
  std::vector<RawVerbsRemoteMemory> remotes;
  std::vector<ibv_qp*> qps;
  std::vector<std::uint32_t> max_inline_data_per_node;
  // SGEs per WR the device actually granted at QP creation, per peer node.
  std::vector<std::uint32_t> max_send_sge_per_node;
  // Per-peer lane generation this side publishes. Indexed by node id.
  std::vector<std::uint64_t> lane_generations;
  // One control-plane channel shared by Publish()/Connect()/RefreshPeerMeta().
  std::unique_ptr<RdmaControlPlaneClient> control_plane;
  std::mutex cq_mutex; // Serializes CQ access across drains and wait harvests.
  ibv_wc wc_batch[kRawVerbsPollBatchSize] = {};
  RawVerbsCompletionBatchCursor batch_cursor;
};

RawVerbsTransport::RawVerbsTransport(const RawVerbsConfig& config)
    : impl_(std::make_unique<Impl>(config)) {
  if (config.device_name.empty() || config.port_num == 0 ||
      config.gid_index < 0) {
    throw std::invalid_argument(
        "RDMA device_name, port_num, and gid_index are required");
  }
  const auto opened = OpenDeviceExplicit(config);
  impl_->context    = opened.context;
  impl_->gid_index  = opened.gid_index;
  if (config.local_lane == 0) {
    const char* role = config.connect_to_servers ? "client" : "server";
    LOG(INFO)
        << "component=rdma_verbs event=fabric_ready" << " role=" << role
        << " node_id=" << config.global_id << " device=" << config.device_name
        << " port=" << static_cast<int>(config.port_num)
        << " gid_index=" << config.gid_index << " gid=" << GidString(opened.gid)
        << " link_layer="
        << (opened.port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND
                ? "ib"
                : "ethernet")
        << " active_mtu_bytes="
        << (128 << static_cast<int>(opened.port_attr.active_mtu));
  }
  impl_->pd = ibv_alloc_pd(impl_->context);
  if (impl_->pd == nullptr) {
    throw std::runtime_error("ibv_alloc_pd failed");
  }
  impl_->cq =
      ibv_create_cq(impl_->context, kRawVerbsCqDepth, nullptr, nullptr, 0);
  if (impl_->cq == nullptr) {
    throw std::runtime_error("ibv_create_cq failed");
  }

  impl_->local_bytes = config.local_region_bytes;
  impl_->local_base  = reinterpret_cast<void*>(config.local_base_addr);
  if (impl_->local_base == nullptr) {
    const int rc = posix_memalign(&impl_->local_base, 4096, impl_->local_bytes);
    if (rc != 0) {
      throw std::runtime_error("posix_memalign failed for raw verbs region");
    }
    impl_->owns_local_base = true;
  }
  impl_->local_mr = ibv_reg_mr(
      impl_->pd,
      impl_->local_base,
      impl_->local_bytes,
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
          IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC);
  if (impl_->local_mr == nullptr) {
    throw std::runtime_error("ibv_reg_mr failed");
  }
  if (config.reserved_region_bytes != 0) {
    impl_->allocator.SetReservedRegion(
        {config.reserved_region_offset, config.reserved_region_bytes});
  }

  const int node_count = config.num_servers + config.num_clients;
  impl_->qps.resize(static_cast<std::size_t>(node_count), nullptr);
  impl_->max_inline_data_per_node.assign(
      static_cast<std::size_t>(node_count), 0);
  impl_->max_send_sge_per_node.assign(static_cast<std::size_t>(node_count), 0);
  impl_->lane_generations.assign(static_cast<std::size_t>(node_count), 0);
  for (int node = 0; node < node_count; ++node) {
    if (!ShouldRawVerbsConnectToNode(config, node)) {
      continue;
    }
    ibv_qp_init_attr init_attr{};
    init_attr.send_cq             = impl_->cq;
    init_attr.recv_cq             = impl_->cq;
    init_attr.qp_type             = IBV_QPT_RC;
    init_attr.cap.max_send_wr     = 1024;
    init_attr.cap.max_recv_wr     = kRawVerbsRecvDepth;
    init_attr.cap.max_send_sge    = 32;
    init_attr.cap.max_recv_sge    = 1;
    init_attr.cap.max_inline_data = config.max_inline_data;
    ibv_qp* qp                    = ibv_create_qp(impl_->pd, &init_attr);
    if (qp == nullptr) {
      throw std::runtime_error(QpCreateError(config, node));
    }
    impl_->qps[static_cast<std::size_t>(node)] = qp;
    impl_->max_inline_data_per_node[static_cast<std::size_t>(node)] =
        init_attr.cap.max_inline_data;
    // ibv_create_qp() writes the granted caps back, which may be lower than the
    // requested values. A WR carrying more SGEs than the granted max_send_sge
    // is rejected with EINVAL, so remember the negotiated value.
    impl_->max_send_sge_per_node[static_cast<std::size_t>(node)] =
        init_attr.cap.max_send_sge;
  }
}

RawVerbsTransport::~RawVerbsTransport() {
  if (!impl_) {
    return;
  }
  for (ibv_qp* qp : impl_->qps) {
    if (qp != nullptr) {
      ibv_destroy_qp(qp);
    }
  }
  if (impl_->local_mr != nullptr) {
    ibv_dereg_mr(impl_->local_mr);
  }
  for (ibv_mr* mr : impl_->extra_mrs) {
    if (mr != nullptr) {
      ibv_dereg_mr(mr);
    }
  }
  if (impl_->cq != nullptr) {
    ibv_destroy_cq(impl_->cq);
  }
  if (impl_->pd != nullptr) {
    ibv_dealloc_pd(impl_->pd);
  }
  if (impl_->context != nullptr) {
    ibv_close_device(impl_->context);
  }
  if (impl_->owns_local_base && impl_->local_base != nullptr) {
    free(impl_->local_base);
  }
}

namespace {
bool MrContains(ibv_mr* mr, const void* ptr, std::size_t bytes) {
  if (mr == nullptr) {
    return false;
  }
  const auto begin    = reinterpret_cast<std::uintptr_t>(ptr);
  const auto end      = begin + bytes;
  const auto mr_begin = reinterpret_cast<std::uintptr_t>(mr->addr);
  const auto mr_end   = mr_begin + static_cast<std::uintptr_t>(mr->length);
  return begin >= mr_begin && end >= begin && end <= mr_end;
}
} // namespace

ibv_mr*
RawVerbsTransport::FindLocalMr(const void* ptr, std::size_t bytes) const {
  if (impl_->local_mr != nullptr && MrContains(impl_->local_mr, ptr, bytes)) {
    return impl_->local_mr;
  }
  for (ibv_mr* mr : impl_->extra_mrs) {
    if (MrContains(mr, ptr, bytes)) {
      return mr;
    }
  }
  return nullptr;
}

void RawVerbsTransport::RegisterMemoryRegion(void* base, std::size_t bytes) {
  if (base == nullptr || bytes == 0) {
    return;
  }
  if (FindLocalMr(base, bytes) != nullptr) {
    return;
  }
  ibv_mr* mr = ibv_reg_mr(
      impl_->pd,
      base,
      bytes,
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
          IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC);
  if (mr == nullptr) {
    throw std::runtime_error("ibv_reg_mr failed for extra raw verbs region");
  }
  impl_->extra_mrs.push_back(mr);
}

void* RawVerbsTransport::AllocateRegistered(std::size_t bytes) {
  const std::uint64_t offset = impl_->allocator.Allocate(bytes);
  return static_cast<char*>(impl_->local_base) + offset;
}

std::uint64_t RawVerbsTransport::SaveAllocationState() const {
  return impl_->allocator.Checkpoint();
}

void RawVerbsTransport::RestoreAllocationState(std::uint64_t checkpoint) {
  impl_->allocator.Restore(checkpoint);
}

GlobalAddress RawVerbsTransport::LocalAddress(void* ptr) const {
  const auto base = reinterpret_cast<std::uintptr_t>(impl_->local_base);
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  if (addr < base || addr >= base + impl_->local_bytes) {
    throw std::runtime_error("pointer outside raw verbs local region");
  }
  return GlobalAddress{
      static_cast<std::uint16_t>(impl_->config.global_id),
      impl_->config.region_origin_offset +
          static_cast<std::uint64_t>(addr - base),
  };
}

void* RawVerbsTransport::LocalPointer(GlobalAddress address) const {
  if (address.nodeID != impl_->config.global_id) {
    throw std::runtime_error(
        "raw verbs local pointer requested for remote node");
  }
  const std::uint64_t origin = impl_->config.region_origin_offset;
  if (address.offset < origin ||
      address.offset - origin >= impl_->local_bytes) {
    throw std::runtime_error("raw verbs local offset outside region");
  }
  return static_cast<char*>(impl_->local_base) + (address.offset - origin);
}

RawVerbsNodeMeta RawVerbsTransport::LocalMeta() const {
  ibv_port_attr port_attr{};
  if (ibv_query_port(impl_->context, impl_->config.port_num, &port_attr) != 0) {
    throw std::runtime_error("ibv_query_port failed");
  }
  ibv_gid gid{};
  if (ibv_query_gid(
          impl_->context, impl_->config.port_num, impl_->gid_index, &gid) !=
      0) {
    throw std::runtime_error("ibv_query_gid failed");
  }
  RawVerbsNodeMeta meta{};
  meta.node_id = static_cast<std::uint16_t>(impl_->config.global_id);
  meta.logical_id =
      impl_->config.global_id < impl_->config.num_servers
          ? impl_->config.global_id
          : impl_->config.global_id - impl_->config.num_servers;
  meta.lid  = port_attr.lid;
  meta.psn  = kRawVerbsPsn;
  meta.rkey = impl_->local_mr->rkey;
  // Peers address this lane with global offsets, so publish the base that
  // makes `base_addr + offset` land inside the locally allocated slice.
  meta.base_addr = reinterpret_cast<std::uint64_t>(impl_->local_base) -
                   impl_->config.region_origin_offset;
  meta.deployment_id        = impl_->config.deployment_id;
  meta.deployment_epoch     = impl_->config.deployment_epoch;
  meta.configuration_digest = impl_->config.configuration_digest;
  meta.fabric_digest        = impl_->config.fabric_digest;
  meta.protocol_version     = impl_->config.protocol_version;
  meta.node_role            = static_cast<std::uint8_t>(
      impl_->config.global_id < impl_->config.num_servers
          ? recstore::RdmaNodeRole::kServer
          : recstore::RdmaNodeRole::kClient);
  meta.port_num   = impl_->config.port_num;
  meta.link_layer = static_cast<std::uint8_t>(
      port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND
          ? IBV_LINK_LAYER_INFINIBAND
          : IBV_LINK_LAYER_ETHERNET);
  meta.gid_index   = impl_->config.gid_index;
  meta.active_mtu  = port_attr.active_mtu;
  meta.fabric_mode = static_cast<std::uint8_t>(impl_->config.fabric_mode);
  std::memcpy(meta.gid, &gid, sizeof(meta.gid));
  return meta;
}

namespace {
RdmaControlPlaneEndpoint
MakeControlPlaneEndpoint(const RawVerbsConfig& config) {
  return RdmaControlPlaneEndpoint{
      config.control_plane_host,
      config.control_plane_port,
      config.control_plane_timeout_ms,
      config.deployment_id,
      config.deployment_epoch,
      config.protocol_version,
      config.configuration_digest,
      config.fabric_digest,
  };
}

// Fetches and validates `node`'s published metadata over the transport's shared
// control-plane channel. Shared by the initial Connect() handshake and the
// RefreshPeerMeta() re-read.
RawVerbsNodeMeta FetchPeerMetaFromControlPlane(
    RdmaControlPlaneClient& control_plane,
    const RawVerbsConfig& config,
    int node,
    int timeout_ms) {
  const RawVerbsNodeMeta meta = control_plane.GetMeta(
      node,
      config.remote_lane,
      config.global_id,
      config.local_lane,
      timeout_ms > 0 ? timeout_ms : config.control_plane_timeout_ms);
  ValidateRawVerbsPeerMeta(config, node, meta);
  return meta;
}
} // namespace

RdmaControlPlaneClient& RawVerbsTransport::ControlPlane() {
  if (impl_->control_plane == nullptr) {
    impl_->control_plane = std::make_unique<RdmaControlPlaneClient>(
        MakeControlPlaneEndpoint(impl_->config));
  }
  return *impl_->control_plane;
}

void RawVerbsTransport::Publish() {
  const int node_count = impl_->config.num_servers + impl_->config.num_clients;
  const RawVerbsNodeMeta local          = LocalMeta();
  RdmaControlPlaneClient& control_plane = ControlPlane();
  for (int node = 0; node < node_count; ++node) {
    if (!ShouldRawVerbsConnectToNode(impl_->config, node)) {
      continue;
    }
    RawVerbsNodeMeta peer_local = local;
    peer_local.qpn = impl_->qps[static_cast<std::size_t>(node)]->qp_num;
    peer_local.lane_generation =
        impl_->lane_generations[static_cast<std::size_t>(node)];
    control_plane.PublishMeta(
        impl_->config.global_id,
        impl_->config.local_lane,
        node,
        impl_->config.remote_lane,
        peer_local);
  }
}

void RawVerbsTransport::Connect() {
  const int node_count = impl_->config.num_servers + impl_->config.num_clients;
  const RawVerbsNodeMeta local = LocalMeta();
  impl_->metas.assign(static_cast<std::size_t>(node_count), RawVerbsNodeMeta{});
  impl_->remotes.assign(
      static_cast<std::size_t>(node_count), RawVerbsRemoteMemory{});

  for (int node = 0; node < node_count; ++node) {
    if (node == impl_->config.global_id) {
      impl_->metas[static_cast<std::size_t>(node)]   = local;
      impl_->remotes[static_cast<std::size_t>(node)] = RawVerbsRemoteMemory{
          local.node_id,
          local.base_addr,
          local.rkey,
      };
      continue;
    }
    if (!ShouldRawVerbsConnectToNode(impl_->config, node)) {
      continue;
    }
    const RawVerbsNodeMeta meta =
        FetchPeerMetaFromControlPlane(ControlPlane(), impl_->config, node, -1);
    impl_->metas[static_cast<std::size_t>(node)]   = meta;
    impl_->remotes[static_cast<std::size_t>(node)] = RawVerbsRemoteMemory{
        meta.node_id,
        meta.base_addr,
        meta.rkey,
    };
  }

  for (int node = 0; node < node_count; ++node) {
    if (!ShouldRawVerbsConnectToNode(impl_->config, node)) {
      continue;
    }
    ibv_qp* qp = impl_->qps[static_cast<std::size_t>(node)];
    ModifyQpToInit(qp, impl_->config.port_num);
    ModifyQpToRtr(
        qp,
        impl_->metas[static_cast<std::size_t>(node)],
        impl_->gid_index,
        impl_->config.port_num,
        impl_->config.fabric_mode,
        impl_->config.hop_limit,
        impl_->config.traffic_class,
        impl_->config.flow_label);
    ModifyQpToRts(qp);
    for (int i = 0; i < kRawVerbsRecvDepth; ++i) {
      ibv_recv_wr wr{};
      ibv_recv_wr* bad_wr = nullptr;
      wr.wr_id            = static_cast<std::uint64_t>(node);
      wr.sg_list          = nullptr;
      wr.num_sge          = 0;
      if (ibv_post_recv(qp, &wr, &bad_wr) != 0) {
        throw std::runtime_error("ibv_post_recv failed");
      }
    }
  }
}

void RawVerbsTransport::PublishAndConnect() {
  Publish();
  Connect();
}

void RawVerbsTransport::RebuildQp(std::uint16_t node_id) {
  if (node_id >= impl_->qps.size() ||
      impl_->qps[static_cast<std::size_t>(node_id)] == nullptr ||
      !ShouldRawVerbsConnectToNode(impl_->config, node_id)) {
    throw std::runtime_error("raw verbs rebuild: node is not connected");
  }
  ibv_qp* qp = impl_->qps[static_cast<std::size_t>(node_id)];

  // Serialize with CQ polling. Reset first: the transition flushes every
  // outstanding WR on the QP (and its receive queue), and the resulting
  // completions join the earlier failure completions already parked in the CQ.
  std::lock_guard<std::mutex> guard(impl_->cq_mutex);
  impl_->batch_cursor.Reset(impl_->wc_batch, 0);
  ibv_qp_attr reset_attr{};
  reset_attr.qp_state = IBV_QPS_RESET;
  if (ibv_modify_qp(qp, &reset_attr, IBV_QP_STATE) != 0) {
    throw std::runtime_error(IbvError("ibv_modify_qp RESET"));
  }
  // Drop those completions so none is misattributed to a fresh submit. Callers
  // only rebuild a QP whose CQ carries no other poster, so the drain cannot
  // discard another peer QP's completions.
  while (true) {
    const int drained =
        ibv_poll_cq(impl_->cq, kRawVerbsPollBatchSize, impl_->wc_batch);
    if (drained < 0) {
      throw std::runtime_error("ibv_poll_cq failed during raw verbs rebuild");
    }
    if (drained == 0) {
      break;
    }
  }

  ModifyQpToInit(qp, impl_->config.port_num);
  ModifyQpToRtr(
      qp,
      impl_->metas[static_cast<std::size_t>(node_id)],
      impl_->gid_index,
      impl_->config.port_num,
      impl_->config.fabric_mode,
      impl_->config.hop_limit,
      impl_->config.traffic_class,
      impl_->config.flow_label);
  ModifyQpToRts(qp);
  // Reset flushed the receive queue; re-arm it so incoming doorbells land.
  for (int i = 0; i < kRawVerbsRecvDepth; ++i) {
    ibv_recv_wr wr{};
    ibv_recv_wr* bad_wr = nullptr;
    wr.wr_id            = static_cast<std::uint64_t>(node_id);
    wr.sg_list          = nullptr;
    wr.num_sge          = 0;
    if (ibv_post_recv(qp, &wr, &bad_wr) != 0) {
      throw std::runtime_error("ibv_post_recv failed during rebuild");
    }
  }
}

std::uint64_t RawVerbsTransport::LaneGeneration(std::uint16_t node_id) const {
  if (node_id >= impl_->lane_generations.size()) {
    throw std::runtime_error("raw verbs generation: node out of range");
  }
  return impl_->lane_generations[static_cast<std::size_t>(node_id)];
}

std::uint64_t RawVerbsTransport::AdvanceLaneGeneration(std::uint16_t node_id) {
  const std::uint64_t next = LaneGeneration(node_id) + 1;
  impl_->lane_generations[static_cast<std::size_t>(node_id)] = next;
  Publish();
  return next;
}

RawVerbsNodeMeta
RawVerbsTransport::RefreshPeerMeta(std::uint16_t node_id, int timeout_ms) {
  if (node_id >= impl_->qps.size() ||
      !ShouldRawVerbsConnectToNode(impl_->config, node_id)) {
    throw std::runtime_error("raw verbs peer meta: node is not connected");
  }
  const RawVerbsNodeMeta meta = FetchPeerMetaFromControlPlane(
      ControlPlane(), impl_->config, node_id, timeout_ms);
  impl_->metas[static_cast<std::size_t>(node_id)]   = meta;
  impl_->remotes[static_cast<std::size_t>(node_id)] = RawVerbsRemoteMemory{
      meta.node_id,
      meta.base_addr,
      meta.rkey,
  };
  return meta;
}

void RawVerbsTransport::Write(
    const void* local,
    GlobalAddress remote,
    std::size_t bytes,
    std::uint64_t wr_id,
    bool signaled) {
  if (remote.nodeID >= impl_->remotes.size()) {
    throw std::runtime_error("raw verbs write remote node out of range");
  }
  ibv_sge sge{};
  sge.addr         = reinterpret_cast<std::uint64_t>(local);
  sge.length       = static_cast<std::uint32_t>(bytes);
  ibv_mr* local_mr = FindLocalMr(local, bytes);
  if (local_mr == nullptr) {
    throw std::runtime_error("raw verbs write local buffer is not registered");
  }
  sge.lkey = local_mr->lkey;
  ibv_send_wr wr{};
  wr.wr_id      = wr_id;
  wr.opcode     = IBV_WR_RDMA_WRITE;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  if (bytes > 0 &&
      bytes <= impl_->max_inline_data_per_node[static_cast<std::size_t>(
                   remote.nodeID)]) {
    wr.send_flags |= IBV_SEND_INLINE;
  }
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.wr.rdma.remote_addr =
      impl_->remotes[remote.nodeID].base_addr + remote.offset;
  wr.wr.rdma.rkey     = impl_->remotes[remote.nodeID].rkey;
  ibv_send_wr* bad_wr = nullptr;
  if (ibv_post_send(impl_->qps[remote.nodeID], &wr, &bad_wr) != 0) {
    throw std::runtime_error("ibv_post_send write failed");
  }
  RdmaWireTrace::Instance().Record(
      "write", impl_->config.global_id, remote.nodeID, bytes);
}

void RawVerbsTransport::WriteSg(
    base::ConstArray<RawVerbsSge> sges,
    GlobalAddress remote,
    std::uint64_t wr_id,
    bool signaled) {
  if (remote.nodeID >= impl_->remotes.size()) {
    throw std::runtime_error("raw verbs write-sg remote node out of range");
  }
  if (sges.Size() == 0) {
    return;
  }
  constexpr std::size_t kStackSges = 32;
  std::array<ibv_sge, kStackSges> stack_sges;
  std::vector<ibv_sge> heap_sges;
  ibv_sge* verbs_sges = stack_sges.data();
  if (static_cast<std::size_t>(sges.Size()) > kStackSges) {
    heap_sges.reserve(static_cast<std::size_t>(sges.Size()));
    verbs_sges = nullptr;
  }
  std::size_t sge_count = 0;
  for (const auto& entry : sges) {
    if (entry.bytes == 0) {
      continue;
    }
    if (entry.bytes > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("raw verbs write-sg entry too large");
    }
    ibv_mr* local_mr = FindLocalMr(entry.data, entry.bytes);
    if (local_mr == nullptr) {
      throw std::runtime_error(
          "raw verbs write-sg local buffer is not registered");
    }
    ibv_sge sge{};
    sge.addr   = reinterpret_cast<std::uint64_t>(entry.data);
    sge.length = static_cast<std::uint32_t>(entry.bytes);
    sge.lkey   = local_mr->lkey;
    if (verbs_sges != nullptr) {
      verbs_sges[sge_count++] = sge;
    } else {
      heap_sges.push_back(sge);
    }
  }
  if (verbs_sges == nullptr) {
    verbs_sges = heap_sges.data();
    sge_count  = heap_sges.size();
  }
  if (sge_count == 0) {
    return;
  }
  std::size_t total_sg_bytes = 0;
  for (std::size_t i = 0; i < sge_count; ++i) {
    total_sg_bytes += verbs_sges[i].length;
  }
  ibv_send_wr wr{};
  wr.wr_id      = wr_id;
  wr.opcode     = IBV_WR_RDMA_WRITE;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wr.sg_list    = verbs_sges;
  wr.num_sge    = static_cast<int>(sge_count);
  wr.wr.rdma.remote_addr =
      impl_->remotes[remote.nodeID].base_addr + remote.offset;
  wr.wr.rdma.rkey     = impl_->remotes[remote.nodeID].rkey;
  ibv_send_wr* bad_wr = nullptr;
  if (ibv_post_send(impl_->qps[remote.nodeID], &wr, &bad_wr) != 0) {
    throw std::runtime_error("ibv_post_send write-sg failed");
  }
  RdmaWireTrace::Instance().Record(
      "write_sg", impl_->config.global_id, remote.nodeID, total_sg_bytes);
}

void RawVerbsTransport::WriteWithImm(
    const void* local,
    GlobalAddress remote,
    std::size_t bytes,
    std::uint32_t imm_data,
    std::uint64_t wr_id,
    bool signaled) {
  if (remote.nodeID >= impl_->remotes.size()) {
    throw std::runtime_error(
        "raw verbs write-with-imm remote node out of range");
  }
  ibv_sge sge{};
  sge.addr   = reinterpret_cast<std::uint64_t>(local);
  sge.length = static_cast<std::uint32_t>(bytes);
  sge.lkey   = impl_->local_mr->lkey;
  ibv_send_wr wr{};
  wr.wr_id      = wr_id;
  wr.opcode     = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.imm_data   = htonl(imm_data);
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  if (bytes > 0 &&
      bytes <= impl_->max_inline_data_per_node[static_cast<std::size_t>(
                   remote.nodeID)]) {
    wr.send_flags |= IBV_SEND_INLINE;
  }
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.wr.rdma.remote_addr =
      impl_->remotes[remote.nodeID].base_addr + remote.offset;
  wr.wr.rdma.rkey     = impl_->remotes[remote.nodeID].rkey;
  ibv_send_wr* bad_wr = nullptr;
  if (ibv_post_send(impl_->qps[remote.nodeID], &wr, &bad_wr) != 0) {
    throw std::runtime_error("ibv_post_send write-with-imm failed");
  }
  RdmaWireTrace::Instance().Record(
      "write_imm", impl_->config.global_id, remote.nodeID, bytes);
}

void RawVerbsTransport::Read(
    void* local,
    GlobalAddress remote,
    std::size_t bytes,
    std::uint64_t wr_id,
    bool signaled) {
  if (remote.nodeID >= impl_->remotes.size()) {
    throw std::runtime_error("raw verbs read remote node out of range");
  }
  ibv_sge sge{};
  sge.addr   = reinterpret_cast<std::uint64_t>(local);
  sge.length = static_cast<std::uint32_t>(bytes);
  sge.lkey   = impl_->local_mr->lkey;
  ibv_send_wr wr{};
  wr.wr_id      = wr_id;
  wr.opcode     = IBV_WR_RDMA_READ;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wr.sg_list    = &sge;
  wr.num_sge    = 1;
  wr.wr.rdma.remote_addr =
      impl_->remotes[remote.nodeID].base_addr + remote.offset;
  wr.wr.rdma.rkey     = impl_->remotes[remote.nodeID].rkey;
  ibv_send_wr* bad_wr = nullptr;
  if (ibv_post_send(impl_->qps[remote.nodeID], &wr, &bad_wr) != 0) {
    throw std::runtime_error("ibv_post_send read failed");
  }
  RdmaWireTrace::Instance().Record(
      "read", impl_->config.global_id, remote.nodeID, bytes);
}

void RawVerbsTransport::SendDoorbell(
    std::uint16_t node_id, std::uint32_t imm_data, std::uint64_t wr_id) {
  if (node_id >= impl_->qps.size()) {
    throw std::runtime_error("raw verbs doorbell remote node out of range");
  }
  ibv_send_wr wr{};
  wr.opcode           = IBV_WR_SEND_WITH_IMM;
  wr.imm_data         = htonl(imm_data);
  wr.send_flags       = IBV_SEND_SIGNALED;
  wr.wr_id            = wr_id;
  wr.sg_list          = nullptr;
  wr.num_sge          = 0;
  ibv_send_wr* bad_wr = nullptr;
  if (ibv_post_send(impl_->qps[node_id], &wr, &bad_wr) != 0) {
    throw std::runtime_error("ibv_post_send doorbell failed");
  }
}

RawVerbsPollOutcome RawVerbsTransport::TryPoll(RawVerbsCompletion* completion,
                                               RawVerbsCompletionError* error) {
  std::lock_guard<std::mutex> guard(impl_->cq_mutex);
  if (!impl_->batch_cursor.HasCachedCompletion()) {
    const int n =
        ibv_poll_cq(impl_->cq, kRawVerbsPollBatchSize, impl_->wc_batch);
    if (n < 0) {
      throw std::runtime_error("ibv_poll_cq failed");
    }
    if (n == 0) {
      return RawVerbsPollOutcome::kEmpty;
    }
    impl_->batch_cursor.Reset(impl_->wc_batch, n);
  }
  ibv_wc& wc = *impl_->batch_cursor.TakeCachedCompletion();
  if (wc.status != IBV_WC_SUCCESS) {
    error->status      = wc.status;
    error->wr_id       = wc.wr_id;
    error->opcode      = wc.opcode;
    error->error_class = ClassifyRawVerbsCompletionStatus(wc.status);
    return RawVerbsPollOutcome::kError;
  }
  if (completion != nullptr) {
    completion->wr_id    = wc.wr_id;
    completion->opcode   = wc.opcode;
    completion->has_imm  = (wc.wc_flags & IBV_WC_WITH_IMM) != 0;
    completion->imm_data = completion->has_imm ? ntohl(wc.imm_data) : 0;
  }
  if (wc.opcode == IBV_WC_RECV || wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
    const std::uint16_t node_id = static_cast<std::uint16_t>(wc.wr_id);
    ibv_recv_wr wr{};
    ibv_recv_wr* bad_wr = nullptr;
    wr.wr_id            = node_id;
    wr.sg_list          = nullptr;
    wr.num_sge          = 0;
    if (node_id < impl_->qps.size() &&
        ibv_post_recv(impl_->qps[node_id], &wr, &bad_wr) != 0) {
      throw std::runtime_error("ibv_post_recv repost failed");
    }
  }
  return RawVerbsPollOutcome::kCompletion;
}

bool RawVerbsTransport::Poll(RawVerbsCompletion* completion, int timeout_ms) {
  const auto deadline =
      timeout_ms > 0
          ? std::chrono::steady_clock::now() +
                std::chrono::milliseconds(timeout_ms)
          : std::chrono::steady_clock::time_point::max();
  while (true) {
    RawVerbsCompletionError error;
    const RawVerbsPollOutcome outcome = TryPoll(completion, &error);
    if (outcome == RawVerbsPollOutcome::kCompletion) {
      return true;
    }
    if (outcome == RawVerbsPollOutcome::kError) {
      throw RawVerbsCompletionException(error);
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
}

std::uint32_t RawVerbsTransport::max_inline_data(std::uint16_t node_id) const {
  if (node_id >= impl_->max_inline_data_per_node.size()) {
    throw std::runtime_error("raw verbs inline query remote node out of range");
  }
  return impl_->max_inline_data_per_node[static_cast<std::size_t>(node_id)];
}

std::uint32_t RawVerbsTransport::max_send_sge(std::uint16_t node_id) const {
  if (node_id >= impl_->max_send_sge_per_node.size()) {
    throw std::runtime_error("raw verbs sge query remote node out of range");
  }
  return impl_->max_send_sge_per_node[static_cast<std::size_t>(node_id)];
}

} // namespace petps
