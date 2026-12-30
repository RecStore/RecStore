#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "storage/index/index.h"

class ValueStore {
public:
  struct ReadResult {
    std::vector<char> data;
  };

  struct WriteSpec {
    const void* data;
    size_t size;
  };

  struct DirectFixedRow {
    const char* data = nullptr;
    size_t size      = 0;
    bool missing     = false;
  };

  virtual ~ValueStore() = default;

  virtual uint64_t Alloc(size_t size) = 0;
  // Allocate fixed-size rows and expose writable addresses. On failure the
  // caller owns every nonempty handle, including a row without a direct view.
  virtual bool
  AllocBatch(size_t bytes, size_t count, uint64_t* handles, char** rows) {
    for (size_t i = 0; i < count; ++i) {
      handles[i] = Alloc(bytes);
      if (handles[i] == kValueHandleNone)
        return false;
      rows[i] = const_cast<char*>(DirectPtr(handles[i]));
      if (!rows[i])
        return false;
    }
    return true;
  }
  virtual void Write(uint64_t handle, const void* data, size_t size)   = 0;
  virtual uint64_t AllocAndWrite(const void* data, size_t size)        = 0;
  virtual size_t Read(uint64_t handle, void* out_buf, size_t buf_size) = 0;
  virtual void ReadValue(uint64_t handle, std::string& value) {
    if (handle == kValueHandleNone) {
      value.clear();
      return;
    }
    value.resize(SlotCapacity(handle));
    if (const char* ptr = DirectPtr(handle)) {
      std::memcpy(value.data(), ptr, value.size());
    } else {
      value.resize(Read(handle, value.data(), value.size()));
    }
  }
  virtual void Free(uint64_t handle) = 0;
  virtual void Retire(uint64_t handle) { Free(handle); }
  // True when a handle keeps its bytes until Retire() releases them, that is,
  // updates allocate a new handle instead of rewriting the old one in place.
  // Checkpoints snapshot handles and read them after dropping the write lock
  // only for such stores, and keep the lock across the dump for others.
  virtual bool RetainsValueBytesUntilRetire() const { return false; }
  virtual const char* DirectPtr(uint64_t handle) const { return nullptr; }
  virtual char* RDMABackingData() const { return nullptr; }
  virtual size_t RDMABackingSize() const { return 0; }
  virtual size_t SlotCapacity(uint64_t handle) const = 0;
  virtual void BatchWrite(const std::vector<uint64_t>& handles,
                          const std::vector<WriteSpec>& specs) {
    if (handles.size() != specs.size()) {
      throw std::invalid_argument("BatchWrite size mismatch");
    }
    for (size_t i = 0; i < handles.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        continue;
      }
      Write(handles[i], specs[i].data, specs[i].size);
    }
  }

  virtual void BatchRead(const std::vector<uint64_t>& handles,
                         std::vector<ReadResult>& out_results) {
    out_results.resize(handles.size());
    for (size_t i = 0; i < handles.size(); ++i) {
      if (handles[i] == kValueHandleNone) {
        out_results[i].data.clear();
        continue;
      }
      const size_t cap = SlotCapacity(handles[i]);
      out_results[i].data.resize(cap);
      const size_t actual = Read(
          handles[i], out_results[i].data.data(), out_results[i].data.size());
      out_results[i].data.resize(actual);
    }
  }

  virtual bool ReadFlatFixedRows(
      const uint64_t* handles,
      size_t num_rows,
      void* out_buf,
      size_t row_bytes,
      uint64_t* missing_rows) const {
    (void)handles;
    (void)num_rows;
    (void)out_buf;
    (void)row_bytes;
    (void)missing_rows;
    return false;
  }

  // Same as ReadFlatFixedRows for stores whose caller guarantees that every
  // handle points at a slot of at least row_bytes (table-level fixed width
  // registered and validated at write time). Stores without a cheaper path
  // keep the validating implementation.
  virtual bool ReadFlatFixedRowsTrusted(
      const uint64_t* handles,
      size_t num_rows,
      void* out_buf,
      size_t row_bytes,
      uint64_t* missing_rows) const {
    return ReadFlatFixedRows(
        handles, num_rows, out_buf, row_bytes, missing_rows);
  }

  virtual bool ReadFlatFixedRowSlices(
      const uint64_t* handles,
      size_t num_rows,
      void* out_buf,
      size_t stored_row_bytes,
      size_t source_offset_bytes,
      size_t output_row_bytes,
      uint64_t* missing_rows,
      int64_t* missing_positions = nullptr) const {
    (void)handles;
    (void)num_rows;
    (void)out_buf;
    (void)stored_row_bytes;
    (void)source_offset_bytes;
    (void)output_row_bytes;
    (void)missing_rows;
    (void)missing_positions;
    return false;
  }

  virtual bool GetDirectFixedRows(
      const uint64_t* handles,
      size_t num_rows,
      size_t row_bytes,
      DirectFixedRow* rows,
      uint64_t* missing_rows) const {
    (void)handles;
    (void)num_rows;
    (void)row_bytes;
    (void)rows;
    (void)missing_rows;
    return false;
  }

  virtual std::vector<uint64_t>
  BatchAllocAndWrite(const std::vector<WriteSpec>& specs) {
    std::vector<uint64_t> handles;
    handles.reserve(specs.size());
    for (const auto& spec : specs) {
      handles.push_back(AllocAndWrite(spec.data, spec.size));
    }
    return handles;
  }

  virtual uint64_t AllocAndWrite(uint64_t key, const void* data, size_t size) {
    (void)key;
    return AllocAndWrite(data, size);
  }

  virtual std::vector<uint64_t> BatchAllocAndWrite(
      const std::vector<uint64_t>& keys, const std::vector<WriteSpec>& specs) {
    if (keys.size() != specs.size()) {
      throw std::invalid_argument("BatchAllocAndWrite size mismatch");
    }
    if (GetLayoutId().plain()) {
      return BatchAllocAndWrite(specs);
    }
    std::vector<uint64_t> handles;
    handles.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      handles.push_back(AllocAndWrite(keys[i], specs[i].data, specs[i].size));
    }
    return handles;
  }

  struct LayoutId {
    uint32_t strategy = 0;
    uint64_t checksum = 0;
    bool plain() const { return strategy == 0; }
  };

  virtual LayoutId GetLayoutId() const { return {}; }

  virtual void ResetStats() {}
  virtual std::string GetInfo() const { return "(no info)"; }
  virtual std::string ExtraResultFields() const { return ""; }
};
