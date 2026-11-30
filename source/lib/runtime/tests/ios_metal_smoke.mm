#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "VernonHal.h"

#include <array>
#include <cstdint>
#include <cstring>

namespace {

bool check(VernonHalStatus status, const char *what) {
    if (status == VERNON_HAL_OK)
        return true;
    const VernonStringView error = vernonHalGetLastError();
    NSLog(@"%s failed: %.*s", what, static_cast<int>(error.size), error.data ? error.data : "");
    return false;
}

// A host round trip through a buffer of every home the device has; a unified buffer also shows the bytes mapped.
bool testBuffers(VernonHalDevice *device) {
    constexpr std::array<uint32_t, 4> source{0x12345678u, 2u, 3u, 0xabcdef01u};
    const uint32_t memories = vernonHalDeviceGetMemories(device);
    for (VernonHalMemory memory :
         {VERNON_HAL_MEMORY_DEVICE, VERNON_HAL_MEMORY_UPLOAD, VERNON_HAL_MEMORY_READBACK, VERNON_HAL_MEMORY_UNIFIED}) {
        if (!(memories & (1u << memory)))
            continue;
        VernonHalBufferDescriptor descriptor{};
        descriptor.struct_size = sizeof(descriptor);
        descriptor.size = sizeof(source);
        descriptor.usage = VERNON_HAL_BUFFER_STORAGE;
        descriptor.memory = memory;
        VernonHalBuffer *buffer = nullptr;
        if (!check(vernonHalCreateBuffer(device, &descriptor, &buffer), "vernonHalCreateBuffer"))
            return false;
        std::array<uint32_t, source.size()> destination{};
        const VernonHalBufferWrite write{0, source.data(), sizeof(source)};
        const VernonHalBufferRead read{0, destination.data(), sizeof(destination)};
        bool success = check(vernonHalBufferWrite(buffer, &write, 1), "vernonHalBufferWrite") &&
                       check(vernonHalBufferRead(buffer, &read, 1), "vernonHalBufferRead") && destination == source;
        if (success && memory == VERNON_HAL_MEMORY_UNIFIED) {
            void *mapped = nullptr;
            success = check(vernonHalBufferMap(buffer, &mapped), "vernonHalBufferMap") &&
                      std::memcmp(mapped, source.data(), sizeof(source)) == 0;
        }
        vernonHalDestroyBuffer(buffer);
        if (!success)
            return false;
    }
    return true;
}

bool testImageAndSampler(VernonHalDevice *device) {
    VernonImageDescriptor descriptor{};
    descriptor.dimension = VERNON_TEXTURE_2D;
    descriptor.extent = {4, 4, 1};
    descriptor.format = VERNON_TEXTURE_RGBA8_UNORM;
    descriptor.mip_level_count = 1;
    descriptor.array_layer_count = 1;
    descriptor.sample_count = 1;
    descriptor.usage = VERNON_IMAGE_SAMPLED | VERNON_IMAGE_TRANSFER_SOURCE | VERNON_IMAGE_TRANSFER_DESTINATION;
    VernonHalImage *image = nullptr;
    if (!check(vernonHalCreateImage(device, &descriptor, &image), "vernonHalCreateImage"))
        return false;

    std::array<uint8_t, 4 * 4 * 4> source{};
    for (size_t index = 0; index < source.size(); ++index)
        source[index] = static_cast<uint8_t>(index * 3);
    VernonHalImageRegion region{};
    region.aspect = VERNON_IMAGE_ASPECT_COLOR;
    region.width = descriptor.extent.width;
    region.height = descriptor.extent.height;
    region.depth = 1;
    region.data_format = VERNON_HAL_IMAGE_DATA_RGBA;
    region.data_type = VERNON_HAL_IMAGE_DATA_UINT8;
    std::array<uint8_t, source.size()> destination{};
    const VernonHalImageWrite write{region, source.data()};
    const VernonHalImageRead read{region, destination.data(), destination.size()};
    bool success = check(vernonHalImageWrite(image, &write, 1), "vernonHalImageWrite") &&
                   check(vernonHalImageRead(image, &read, 1), "vernonHalImageRead") && destination == source;

    VernonHalSamplerDescriptor samplerDescriptor{};
    samplerDescriptor.struct_size = sizeof(samplerDescriptor);
    samplerDescriptor.min_filter = VERNON_HAL_FILTER_NEAREST;
    samplerDescriptor.mag_filter = VERNON_HAL_FILTER_LINEAR;
    samplerDescriptor.mip_filter = VERNON_HAL_FILTER_NEAREST;
    samplerDescriptor.address_u = VERNON_HAL_ADDRESS_REPEAT;
    samplerDescriptor.address_v = VERNON_HAL_ADDRESS_CLAMP_TO_EDGE;
    samplerDescriptor.address_w = VERNON_HAL_ADDRESS_MIRRORED_REPEAT;
    samplerDescriptor.max_anisotropy = 1.0f;
    VernonHalSampler *sampler = nullptr;
    success = check(vernonHalCreateSampler(device, &samplerDescriptor, &sampler), "vernonHalCreateSampler") && success;
    if (sampler)
        vernonHalDestroySampler(sampler);
    return check(vernonHalDestroyImage(image), "vernonHalDestroyImage") && success;
}

} // namespace

int main() {
    @autoreleasepool {
        VernonHalDeviceDescriptor descriptor{};
        descriptor.struct_size = sizeof(descriptor);
        descriptor.backend = VERNON_RUNTIME_METAL;
        VernonHalDevice *device = nullptr;
        // The HAL needs Tier 2 argument buffers, which the iOS simulator's device lacks; there the Runtime must start
        // and reject the device as unsupported.
        id<MTLDevice> system = MTLCreateSystemDefaultDevice();
        if (system && system.argumentBuffersSupport < MTLArgumentBuffersTier2) {
            const bool rejected = vernonHalCreateDevice(&descriptor, &device) == VERNON_HAL_UNSUPPORTED && !device;
            NSLog(@"Vernon iOS Metal smoke test %@", rejected ? @"passed: the Tier 1 device is rejected as unsupported"
                                                              : @"failed: the Tier 1 device is not rejected");
            return rejected ? 0 : 3;
        }
        if (!check(vernonHalCreateDevice(&descriptor, &device), "vernonHalCreateDevice"))
            return 1;
        const bool success = testBuffers(device) && testImageAndSampler(device);
        const bool destroyed = check(vernonHalDestroyDevice(device), "vernonHalDestroyDevice");
        NSLog(@"Vernon iOS Metal smoke test %@", success && destroyed ? @"passed" : @"failed");
        return success && destroyed ? 0 : 2;
    }
}
