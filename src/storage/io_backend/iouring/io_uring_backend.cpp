#include "../io_backend.h"
#include <cerrno>
#include <exception>

thread_local int pending = 0;
thread_local std::vector<std::unique_ptr<coroutine<void>::pull_type>> coros;
#include <algorithm>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <liburing.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include "base/factory.h"
#include "storage/kv_engine/base_kv.h"

class IoUringBackend : public IOBackend {
private:
  std::string file_path;
  int fd;
  int completion_poll_spins_;

  static char* AllocateAligned(size_t bytes) {
    void* ptr = nullptr;
    int rc    = posix_memalign(&ptr, PAGE_SIZE, bytes);
    if (rc != 0 || ptr == nullptr) {
      throw std::runtime_error(
          "Failed to allocate aligned buffer, rc=" + std::to_string(rc));
    }
    // AllocateBuffer's contract is a zero-filled buffer; callers rely on
    // untouched page tails being zero.
    std::memset(ptr, 0, bytes);
    return reinterpret_cast<char*>(ptr);
  }

  struct ThreadQpair {
    struct io_uring qpair;
    bool initialized      = false;
    unsigned ring_entries = 0;
    ThreadQpair()         = default;
    ~ThreadQpair() { release(); }

    static ThreadQpair& instance() {
      static thread_local ThreadQpair thread_qpair;
      return thread_qpair;
    }

    struct io_uring* get(int queue_size, unsigned* capacity = nullptr) {
      if (!initialized) {
        int ret = io_uring_queue_init(queue_size, &qpair, 0);
        if (ret < 0)
          throw std::runtime_error(
              "Failed to initialize thread-local io_uring: " +
              std::string(strerror(-ret)));
        ring_entries = qpair.sq.ring_entries;
        initialized  = true;
      }
      if (capacity != nullptr) {
        *capacity = ring_entries;
      }
      return &qpair;
    }

    void release() {
      if (initialized) {
        io_uring_queue_exit(&qpair);
        initialized  = false;
        ring_entries = 0;
      }
    }
  };
  struct io_uring* get_thread_ring(unsigned* capacity = nullptr) {
    ThreadQpair& thread_qpair = ThreadQpair::instance();
    return thread_qpair.get(queue_cnt, capacity);
  }

  void ReadPageAsync(coroutine<void>::push_type& sink,
                     uint64_t index,
                     PageID_t page_id,
                     char* buffer) override {
    struct io_uring* ring    = get_thread_ring();
    struct io_uring_sqe* sqe = io_uring_get_sqe(ring);
    CHECK_NE(sqe, nullptr) << "Failed to get SQE for read operation";
    pending++;
    io_uring_prep_read(sqe, fd, buffer, PAGE_SIZE, page_id * PAGE_SIZE);
    sqe->user_data = index;
    submit();
    sink();
  }
  void ReadPageSync(PageID_t page_id, char* buffer) override {
    struct io_uring* ring = get_thread_ring();
    size_t offset         = 0;
    while (offset < PAGE_SIZE) {
      struct io_uring_sqe* sqe = io_uring_get_sqe(ring);
      CHECK_NE(sqe, nullptr) << "Failed to get SQE for sync read operation";
      const unsigned len = static_cast<unsigned>(PAGE_SIZE - offset);
      io_uring_prep_read(
          sqe, fd, buffer + offset, len, page_id * PAGE_SIZE + offset);
      int ret = io_uring_submit_and_wait(ring, 1);
      CHECK_GE(ret, 0) << "Failed to submit sync read operation: " +
                              std::string(strerror(-ret));
      struct io_uring_cqe* cqe = nullptr;
      ret                      = io_uring_wait_cqe(ring, &cqe);
      CHECK_GE(ret, 0) << "Failed to wait CQE for sync read: " +
                              std::string(strerror(-ret));
      CHECK_NE(cqe, nullptr);
      CHECK_GE(cqe->res, 0)
          << "Sync read failed: " + std::string(strerror(-cqe->res));
      const size_t got = std::min<size_t>(static_cast<size_t>(cqe->res), len);
      io_uring_cqe_seen(ring, cqe);
      if (got == 0) {
        // Reading past EOF yields zeros, matching a zero-initialized file.
        std::memset(buffer + offset, 0, len);
        break;
      }
      offset += got;
    }
  }

  void WritePageAsync(coroutine<void>::push_type& sink,
                      uint64_t index,
                      PageID_t page_id,
                      char* buffer) override {
    struct io_uring* ring    = get_thread_ring();
    struct io_uring_sqe* sqe = io_uring_get_sqe(ring);
    CHECK_NE(sqe, nullptr) << "Failed to get SQE for write operation";
    pending++;
    RecordWritePages(1);
    io_uring_prep_write(sqe, fd, buffer, PAGE_SIZE, page_id * PAGE_SIZE);
    sqe->user_data = index;
    submit();
    sink();
  }
  void WritePageSync(PageID_t page_id, char* buffer) override {
    struct io_uring* ring = get_thread_ring();
    RecordWritePages(1);
    size_t offset = 0;
    while (offset < PAGE_SIZE) {
      struct io_uring_sqe* sqe = io_uring_get_sqe(ring);
      CHECK_NE(sqe, nullptr) << "Failed to get SQE for sync write operation";
      const unsigned len = static_cast<unsigned>(PAGE_SIZE - offset);
      io_uring_prep_write(
          sqe, fd, buffer + offset, len, page_id * PAGE_SIZE + offset);
      int ret = io_uring_submit_and_wait(ring, 1);
      CHECK_GE(ret, 0) << "Failed to submit sync write operation: " +
                              std::string(strerror(-ret));
      struct io_uring_cqe* cqe = nullptr;
      ret                      = io_uring_wait_cqe(ring, &cqe);
      CHECK_GE(ret, 0) << "Failed to wait CQE for sync write: " +
                              std::string(strerror(-ret));
      CHECK_NE(cqe, nullptr);
      CHECK_GE(cqe->res, 0)
          << "Sync write failed: " + std::string(strerror(-cqe->res));
      CHECK_GT(cqe->res, 0) << "Sync write made no progress";
      const size_t wrote = std::min<size_t>(static_cast<size_t>(cqe->res), len);
      io_uring_cqe_seen(ring, cqe);
      offset += wrote;
    }
  }

public:
  IoUringBackend(const BaseKVConfig& config) : IOBackend(config), fd(-1) {
    file_path = config.json_config_.at("file_path").get<std::string>();
    completion_poll_spins_ =
        config.json_config_.value("completion_poll_spins", 8192);
    if (completion_poll_spins_ < 0 || completion_poll_spins_ > 1000000) {
      throw std::invalid_argument(
          "completion_poll_spins must be in [0, 1000000]");
    }
  }
  ~IoUringBackend() {
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
    if (empty_page) {
      std::free(empty_page);
      empty_page = nullptr;
    }
  }

  void init() override {
    bool exists = (access(file_path.c_str(), F_OK) != -1);
    fd =
        open(file_path.c_str(), O_RDWR | O_CREAT | O_DIRECT, S_IRUSR | S_IWUSR);
    if (fd < 0) {
      const int err = errno;
      throw std::runtime_error(
          "Failed to open file: " + file_path + ", errno=" +
          std::to_string(err) + ", detail=" + std::string(strerror(err)));
    }
    if (exists) {
      struct stat file_stat;
      fstat(fd, &file_stat);
      next_page_id = file_stat.st_size / PAGE_SIZE;
    } else {
      next_page_id = 1;
    }
    empty_page = AllocateAligned(PAGE_SIZE);
    std::memset(empty_page, 0, PAGE_SIZE);
  }

  void ResetStorage() override {
    if (fd >= 0) {
      const off_t length = static_cast<off_t>(page_id_offset_) * PAGE_SIZE;
      if (ftruncate(fd, length) != 0) {
        const int err = errno;
        throw std::runtime_error(
            "Failed to truncate file: " + file_path + ", errno=" +
            std::to_string(err) + ", detail=" + std::string(strerror(err)));
      }
    }
    IOBackend::ResetStorage();
  }

  char* AllocateBuffer() override { return AllocateAligned(PAGE_SIZE); }
  char* AllocateBuffer(uint64_t page_count) override {
    return AllocateAligned(PAGE_SIZE * page_count);
  }
  void FreeBuffer(char* buf) override { std::free(buf); }

  void* GetPage(coroutine<void>::push_type& sink,
                uint64_t index,
                PageID_t page_id) override {
    char* buffer = AllocateBuffer();
    ReadPageAsync(sink, index, page_id, buffer);
    return buffer;
  }
  void* GetPage(PageID_t page_id) override {
    char* buffer = AllocateBuffer();
    ReadPageSync(page_id, buffer);
    return buffer;
  }

  void Unpin(coroutine<void>::push_type& sink,
             uint64_t index,
             PageID_t page_id,
             void* page_data,
             bool is_dirty) override {
    if (is_dirty)
      WritePage(sink, index, page_id, reinterpret_cast<char*>(page_data));
    FreeBuffer(reinterpret_cast<char*>(page_data));
  }

  void Unpin(PageID_t page_id, void* page_data, bool is_dirty) override {
    if (is_dirty)
      WritePageSync(page_id, reinterpret_cast<char*>(page_data));
    FreeBuffer(reinterpret_cast<char*>(page_data));
  }

  void PollCompletion() override {
    struct io_uring* ring = get_thread_ring();
    struct io_uring_cqe* cqe;
    int ret = io_uring_peek_cqe(ring, &cqe);
    if (ret == -EAGAIN)
      return; // No completion events
    else if (ret < 0)
      throw std::runtime_error(
          "Failed to peek CQE: " + std::string(strerror(-ret)));
    int id = cqe->user_data;
    pending--;
    io_uring_cqe_seen(ring, cqe);
    if (coros[id] && *coros[id])
      (*coros[id])();
    return;
  }

  void submit() override {
    struct io_uring* ring = get_thread_ring();
    int ret               = io_uring_submit(ring);
    CHECK_GE(ret, 0) << "Failed to submit io_uring operation: " +
                            std::string(strerror(-ret));
  }

  void BatchWritePages(const std::vector<IOEntry>& entries) override {
    RecordWrite(entries);
    BatchIO(entries, true);
  }

  void BatchReadPages(const std::vector<IOEntry>& entries) override {
    RecordRead(entries);
    BatchIO(entries, false);
  }

  void BatchReadPagesWithWork(const std::vector<IOEntry>& entries,
                              const std::function<void()>& work) override {
    RecordRead(entries);
    BatchIO(entries, false, work);
  }

private:
  void BatchIO(const std::vector<IOEntry>& entries,
               bool write,
               const std::function<void()>& work = {}) {
    if (entries.empty()) {
      if (work)
        work();
      return;
    }
    unsigned ring_entries = 0;
    struct io_uring* ring = get_thread_ring(&ring_entries);
    const int ring_window =
        ring_entries > 0
            ? static_cast<int>(std::max<unsigned>(ring_entries / 2, 1))
            : std::max(queue_cnt / 2, 1);
    // A thread may reuse a ring initialized by a smaller queue_cnt; never ask
    // for more SQEs than the live ring can hold.
    const int max_inflight =
        std::max(1, std::min(std::max(queue_cnt / 2, 1), ring_window));
    bool work_pending = static_cast<bool>(work);
    std::exception_ptr work_error;
    std::vector<size_t> offset(entries.size(), 0);
    std::vector<size_t> remaining(entries.size(), 0);
    std::deque<size_t> ready;
    size_t completed = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
      remaining[i] = entries[i].page_count * PAGE_SIZE;
      if (remaining[i] == 0) {
        ++completed;
      } else {
        ready.push_back(i);
      }
    }
    int inflight = 0;

    auto submit_ready = [&]() {
      while (!work_error && !ready.empty() && inflight < max_inflight) {
        const size_t index = ready.front();
        ready.pop_front();
        const auto& e            = entries[index];
        struct io_uring_sqe* sqe = io_uring_get_sqe(ring);
        CHECK_NE(sqe, nullptr) << "Failed to get SQE for batch I/O";
        const unsigned len = static_cast<unsigned>(std::min<size_t>(
            remaining[index],
            static_cast<size_t>(std::numeric_limits<unsigned>::max())));
        const uint64_t pos = e.page_id * PAGE_SIZE + offset[index];
        char* const data   = e.buffer + offset[index];
        if (write) {
          io_uring_prep_write(sqe, fd, data, len, pos);
        } else {
          io_uring_prep_read(sqe, fd, data, len, pos);
        }
        sqe->user_data = index;
        ++inflight;
      }
      // A partial submission leaves SQ entries pending. Never submit an empty
      // queue while waiting for completions.
      while (io_uring_sq_ready(ring) > 0) {
        submit();
      }
    };

    while (completed < entries.size()) {
      submit_ready();
      if (work_pending) {
        work_pending = false;
        try {
          work();
        } catch (...) {
          work_error = std::current_exception();
        }
      }
      if (work_error && inflight == 0)
        std::rethrow_exception(work_error);
      struct io_uring_cqe* cqe = nullptr;
      int ret                  = -EAGAIN;
      for (int spin = 0; spin < completion_poll_spins_ && ret == -EAGAIN;
           ++spin) {
        ret = io_uring_peek_cqe(ring, &cqe);
      }
      if (ret == -EAGAIN) {
        CHECK_GT(inflight, 0)
            << "Failed to wait for batch I/O without "
               "submitted requests";
        do {
          // Zero spins keeps the non-polling bounded-window path. Preserve
          // upstream's partial-submission handling and configurable polling.
          ret = io_uring_wait_cqe_nr(
              ring, &cqe, completion_poll_spins_ == 0 ? inflight : 1);
        } while (ret == -EINTR);
      }
      CHECK_GE(ret, 0) << "Failed to wait for batch I/O: " << strerror(-ret);
      do {
        CHECK_GE(cqe->res, 0) << "Batch I/O failed: " << strerror(-cqe->res);
        const size_t index    = static_cast<size_t>(cqe->user_data);
        const size_t expected = remaining[index];
        if (cqe->res == 0) {
          CHECK(!write) << "Batch write made no progress";
          // Reading past EOF yields zeros for the unread tail.
          std::memset(entries[index].buffer + offset[index], 0, expected);
          remaining[index] = 0;
        } else {
          const size_t progressed =
              std::min<size_t>(static_cast<size_t>(cqe->res), expected);
          offset[index] += progressed;
          remaining[index] -= progressed;
        }
        io_uring_cqe_seen(ring, cqe);
        --inflight;
        if (remaining[index] == 0) {
          ++completed;
        } else {
          ready.push_back(index);
        }
      } while (inflight > 0 && io_uring_peek_cqe(ring, &cqe) == 0);
      if (work_error && inflight == 0)
        std::rethrow_exception(work_error);
    }
  }
};

extern "C" void RecStoreForceLinkIoUringBackend() {}

FACTORY_REGISTER(IOBackend, IOURING, IoUringBackend, const BaseKVConfig&);
