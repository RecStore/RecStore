#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ps/base/parameters.h"

namespace {

std::string
CompressRows(const std::vector<std::pair<uint64_t, std::vector<float>>>& rows) {
  ParameterCompressor compressor;
  float dummy = 0.0f;
  for (const auto& row : rows) {
    const int dim = static_cast<int>(row.second.size());
    ParameterPack pack(row.first, dim, dim == 0 ? &dummy : row.second.data());
    compressor.AddItem(pack, nullptr);
  }
  std::string block;
  compressor.ToBlock(&block);
  return block;
}

const ParameterCompressReader* ReaderOf(const std::string& block) {
  return reinterpret_cast<const ParameterCompressReader*>(block.data());
}

} // namespace

TEST(ParameterCompressTest, FlatCopyMarksMissingRows) {
  const std::string block =
      CompressRows({{7, {1.0f, 2.0f}}, {8, {}}, {9, {3.0f, 4.0f}}});
  const auto* reader = ReaderOf(block);
  ASSERT_TRUE(reader->Valid(static_cast<int>(block.size())));
  ASSERT_EQ(reader->item_size(), 3);

  std::vector<float> values(6, -1.0f);
  std::vector<uint8_t> found(3, 0xff);

  CopyCompressItemsToFlat(reader, values.data(), 2, 0, found.data());

  EXPECT_EQ(found, (std::vector<uint8_t>{1, 0, 1}));
  EXPECT_FLOAT_EQ(values[0], 1.0f);
  EXPECT_FLOAT_EQ(values[1], 2.0f);
  EXPECT_FLOAT_EQ(values[2], 0.0f);
  EXPECT_FLOAT_EQ(values[3], 0.0f);
  EXPECT_FLOAT_EQ(values[4], 3.0f);
  EXPECT_FLOAT_EQ(values[5], 4.0f);
}

TEST(ParameterCompressTest, FlatCopyWithoutMaskKeepsLegacyValues) {
  const std::string block =
      CompressRows({{7, {1.0f, 2.0f}}, {8, {}}, {9, {3.0f, 4.0f}}});
  const auto* reader = ReaderOf(block);

  std::vector<float> values(6, -1.0f);
  CopyCompressItemsToFlat(reader, values.data(), 2, 0, nullptr);

  EXPECT_FLOAT_EQ(values[0], 1.0f);
  EXPECT_FLOAT_EQ(values[2], 0.0f);
  EXPECT_FLOAT_EQ(values[4], 3.0f);
}

TEST(ParameterCompressTest, RejectsMalformedFlatItemPackets) {
  const std::string block =
      CompressRows({{7, {1.0f, 2.0f}}, {8, {}}, {9, {3.0f, 4.0f}}});

  EXPECT_FALSE(ReaderOf(block)->Valid(0));
  EXPECT_FALSE(ReaderOf(block)->Valid(3));
  EXPECT_FALSE(ReaderOf(block)->Valid(static_cast<int>(block.size()) - 1));

  // Negative item count.
  std::string negative = block;
  int bad_size         = -1;
  std::memcpy(negative.data(), &bad_size, sizeof(int));
  EXPECT_FALSE(ReaderOf(negative)->Valid(static_cast<int>(negative.size())));

  // Huge item count must fail the overflow-safe bounds check.
  std::string huge = block;
  bad_size         = 1 << 30;
  std::memcpy(huge.data(), &bad_size, sizeof(int));
  EXPECT_FALSE(ReaderOf(huge)->Valid(static_cast<int>(huge.size())));

  // A positive count whose offset table does not fit in the packet.
  std::string truncated =
      block.substr(0, sizeof(ParameterCompressReader) + sizeof(int));
  bad_size = 10;
  std::memcpy(truncated.data(), &bad_size, sizeof(int));
  EXPECT_FALSE(ReaderOf(truncated)->Valid(static_cast<int>(truncated.size())));

  // Out-of-order (decreasing) offsets.
  std::string unsorted = block;
  auto* offsets =
      reinterpret_cast<int*>(unsorted.data() + sizeof(ParameterCompressReader));
  ASSERT_EQ(
      offsets[0],
      static_cast<int>(sizeof(ParameterCompressItem) + 2 * sizeof(float)));
  ASSERT_EQ(offsets[1],
            static_cast<int>(sizeof(ParameterCompressItem) + 2 * sizeof(float) +
                             sizeof(ParameterCompressItem)));
  ASSERT_EQ(
      offsets[2],
      static_cast<int>(2 * (sizeof(ParameterCompressItem) + 2 * sizeof(float)) +
                       sizeof(ParameterCompressItem)));
  std::swap(offsets[0], offsets[1]);
  EXPECT_FALSE(ReaderOf(unsorted)->Valid(static_cast<int>(unsorted.size())));
}

TEST(ParameterCompressTest, RejectsMalformedFlatKVPackets) {
  using Reader = FlatKVCompressReader<ParameterCompressItem>;
  std::string kv_block;
  {
    FlatKVCompressor<ParameterCompressItem> compressor;
    ParameterCompressItem item{};
    item.key = 7;
    item.dim = 0;
    compressor.AddItem(7, item, nullptr);
    std::vector<std::string> blocks;
    compressor.ToBlock(&blocks);
    ASSERT_EQ(blocks.size(), 1u);
    kv_block = blocks.front();
  }
  ASSERT_FALSE(kv_block.empty());
  const auto* reader = reinterpret_cast<const Reader*>(kv_block.data());
  ASSERT_TRUE(reader->Valid(static_cast<int>(kv_block.size())));
  EXPECT_FALSE(reader->Valid(0));
  EXPECT_FALSE(reader->Valid(3));
  EXPECT_FALSE(reader->Valid(static_cast<int>(kv_block.size()) - 1));

  std::string negative = kv_block;
  int bad_size         = -1;
  std::memcpy(negative.data(), &bad_size, sizeof(int));
  EXPECT_FALSE(reinterpret_cast<const Reader*>(negative.data())
                   ->Valid(static_cast<int>(negative.size())));

  std::string huge = kv_block;
  bad_size         = 1 << 30;
  std::memcpy(huge.data(), &bad_size, sizeof(int));
  EXPECT_FALSE(reinterpret_cast<const Reader*>(huge.data())
                   ->Valid(static_cast<int>(huge.size())));

  // The nested value reader must agree with the outer key count.
  std::string mismatch = kv_block;
  auto* nested         = reinterpret_cast<int*>(
      mismatch.data() + sizeof(Reader) + sizeof(uint64_t));
  ASSERT_EQ(*nested, 1);
  *nested = 2;
  EXPECT_FALSE(reinterpret_cast<const Reader*>(mismatch.data())
                   ->Valid(static_cast<int>(mismatch.size())));
}

TEST(ParameterCompressTest, FlatCopyWritesMaskAtRowOffset) {
  const std::string block = CompressRows({{7, {1.0f, 2.0f}}, {8, {}}});
  const auto* reader      = ReaderOf(block);

  std::vector<float> values(8, -1.0f);
  std::vector<uint8_t> found(4, 0xff);

  CopyCompressItemsToFlat(reader, values.data(), 2, 2, found.data());

  EXPECT_EQ(found, (std::vector<uint8_t>{0xff, 0xff, 1, 0}));
  EXPECT_FLOAT_EQ(values[0], -1.0f);
  EXPECT_FLOAT_EQ(values[4], 1.0f);
  EXPECT_FLOAT_EQ(values[5], 2.0f);
  EXPECT_FLOAT_EQ(values[6], 0.0f);
  EXPECT_FLOAT_EQ(values[7], 0.0f);
}
