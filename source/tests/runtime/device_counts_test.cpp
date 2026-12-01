#include "hal/hal.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>

namespace {

using vernon::hal::checkedCounts;
using vernon::hal::DeviceCounts;
using vernon::hal::deviceCounts;

// A TensorView record: its 8-byte address at 0, an element offset at 8 and a first stride at 16.
struct Record {
    std::array<uint8_t, 24> bytes{};

    template <typename T> void put(size_t at, T value) { std::memcpy(bytes.data() + at, &value, sizeof(value)); }
};

TEST(DeviceCounts, AddressAloneIsTheFirstCount) {
    Record record;
    record.put<uint64_t>(0, 0x1000);
    DeviceCounts counts;
    counts.address = 0;

    auto address = deviceCounts(counts, record.bytes.data(), record.bytes.size());
    ASSERT_TRUE(address.isOk());
    EXPECT_EQ(address.value(), 0x1000u);
}

TEST(DeviceCounts, ElementOffsetAdvancesByWholeCounts) {
    Record record;
    record.put<uint64_t>(0, 0x1000);
    record.put<int64_t>(8, 5);
    record.put<int32_t>(16, 1);
    DeviceCounts counts;
    counts.address = 0;
    counts.offset = 8;
    counts.offsetBytes = 8;
    counts.stride = 16;
    counts.strideBytes = 4;

    auto address = deviceCounts(counts, record.bytes.data(), record.bytes.size());
    ASSERT_TRUE(address.isOk());
    EXPECT_EQ(address.value(), 0x1000u + 5 * sizeof(uint32_t));
}

TEST(DeviceCounts, NarrowOffsetIsSignExtended) {
    Record record;
    record.put<uint64_t>(0, 0x1000);
    record.put<int32_t>(8, -2);
    DeviceCounts counts;
    counts.address = 0;
    counts.offset = 8;
    counts.offsetBytes = 4;

    auto address = deviceCounts(counts, record.bytes.data(), record.bytes.size());
    ASSERT_TRUE(address.isOk());
    EXPECT_EQ(address.value(), 0x1000u - 2 * sizeof(uint32_t));
}

TEST(DeviceCounts, RejectsStridedCounts) {
    Record record;
    record.put<int64_t>(16, 2);
    DeviceCounts counts;
    counts.address = 0;
    counts.stride = 16;
    counts.strideBytes = 8;

    auto address = deviceCounts(counts, record.bytes.data(), record.bytes.size());
    ASSERT_FALSE(address.isOk());
    EXPECT_EQ(address.error(), "its workgroup counts are not contiguous");
}

TEST(DeviceCounts, RejectsFieldsOutsideTheRecord) {
    Record record;
    const std::string outside = "its workgroup counts lie outside its record";

    DeviceCounts address;
    address.address = 20;
    auto addressResult = deviceCounts(address, record.bytes.data(), record.bytes.size());
    ASSERT_FALSE(addressResult.isOk());
    EXPECT_EQ(addressResult.error(), outside);

    DeviceCounts offset;
    offset.address = 0;
    offset.offset = 20;
    offset.offsetBytes = 8;
    auto offsetResult = deviceCounts(offset, record.bytes.data(), record.bytes.size());
    ASSERT_FALSE(offsetResult.isOk());
    EXPECT_EQ(offsetResult.error(), outside);

    DeviceCounts width;
    width.address = 0;
    width.stride = 16;
    width.strideBytes = 2;
    auto widthResult = deviceCounts(width, record.bytes.data(), record.bytes.size());
    ASSERT_FALSE(widthResult.isOk());
    EXPECT_EQ(widthResult.error(), outside);
}

TEST(DeviceCounts, UnitAxesAcceptOneWorkgroupOrAnEmptyGrid) {
    DeviceCounts counts;
    counts.address = 0;
    counts.unitAxes[1] = true;

    const uint32_t one[3]{7, 1, 3};
    EXPECT_TRUE(checkedCounts(counts, one).isOk());
    const uint32_t empty[3]{7, 4, 0};
    EXPECT_TRUE(checkedCounts(counts, empty).isOk());

    const uint32_t wide[3]{7, 2, 3};
    auto result = checkedCounts(counts, wide);
    ASSERT_FALSE(result.isOk());
    EXPECT_EQ(result.error(), "its device workgroup count on axis y must equal 1 for its lane-exclusive stores");
}

} // namespace
