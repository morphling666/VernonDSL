#include "VernonHal.h"

#include "VernonFormats.hpp"
#include "VernonSchedule.h"
#include "hal/cuda/cuda_device.h"
#include "hal/opengl/opengl_resources.h"
#include "hal/opengl/opengl_state.h"
#include "hal/resources.h"
#include "hal/vulkan/vulkan_resources.h"
#include "runtime/runtime_dispatch.h"

#if defined(VERNON_HAS_CUDA_RUNTIME)
#include "hal/cuda/cuda_state.h"
#endif
#if defined(VERNON_HAS_VULKAN_RUNTIME)
#include "hal/vulkan/vulkan_state.h"
#endif
#if defined(VERNON_HAS_DIRECTX12_RUNTIME)
#include "hal/d3d12/d3d12_resources.h"
#include "hal/d3d12/d3d12_state.h"
#endif
#if defined(VERNON_HAS_METAL_RUNTIME)
#include "hal/metal/metal_resources.h"
#include "hal/metal/metal_state.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <string_view>

namespace {

using vernon::hal::Failure;

thread_local std::string lastError;

VernonHalStatus report(VernonHalStatus status, const std::string &message) noexcept {
    try {
        lastError = message;
    } catch (...) {
        lastError.clear();
    }
    return status;
}

VernonHalStatus report(const Failure &failure) noexcept { return report(failure.status, failure.message); }

VernonHalStatus invalid(const char *message) noexcept { return report(VERNON_HAL_INVALID_ARGUMENT, message); }

template <typename Body> VernonHalStatus boundary(Body &&body) noexcept {
    try {
        return body();
    } catch (const std::bad_alloc &) {
        return report(VERNON_HAL_RESOURCE_EXHAUSTED, "out of memory");
    } catch (...) {
        return report(VERNON_HAL_INTERNAL_ERROR, "an unexpected exception reached the HAL boundary");
    }
}

// The flags VERNON_HAL_VALIDATION adds to every device; read at each creation, so a process may set it at any time.
// An unknown word still adds VALIDATION, so a misspelled setting checks more rather than less.
uint32_t environmentFlags() {
    const char *value = std::getenv("VERNON_HAL_VALIDATION");
    if (!value)
        return 0;
    uint32_t flags = 0;
    std::string_view rest(value);
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string_view word = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
        if (word.empty() || word == "0")
            continue;
        flags |= VERNON_HAL_DEVICE_VALIDATION;
        if (word == "require")
            flags |= VERNON_HAL_DEVICE_REQUIRE_VALIDATION_LAYER;
        else if (word == "gpu")
            flags |= VERNON_HAL_DEVICE_GPU_ASSISTED_VALIDATION;
    }
    return flags;
}

std::string runtimeError(const VernonRuntimeContext *context, const char *what) {
    std::string message = what;
    const VernonStringView detail = vernonRuntimeGetLastError(context);
    if (detail.data && detail.size)
        message += ": " + std::string(detail.data, detail.size);
    return message;
}

// A Vulkan device owns its instance and device through one state, which its resources, its runtime context and the
// HAL device that the runtime creates on first use share. Its labels follow VK_EXT_debug_utils, whatever the flags.
VernonHalStatus createVulkanDevice(const VernonHalDeviceDescriptor &descriptor, VernonHalDevice &device) {
#if defined(VERNON_HAS_VULKAN_RUNTIME)
    if (descriptor.flags & VERNON_HAL_DEVICE_FORCE_SOFTWARE)
        return report(VERNON_HAL_UNSUPPORTED, "Vulkan devices have no software fallback");
    auto state = std::make_shared<vernon::hal::vulkan::DeviceState>();
    {
        std::lock_guard<std::mutex> guard(state->mutex);
        std::string error;
        if (!state->initialize(descriptor.device_index, descriptor.flags, error))
            return report(VERNON_HAL_UNSUPPORTED, "cannot create the device: " + error);
    }
    device.resources = vernon::hal::createVulkanResources(state);
    if (!device.resources)
        return report(VERNON_HAL_RESOURCE_EXHAUSTED, "cannot allocate the device");
    auto runtime =
        vernon::runtime::createRuntimeContextForHal(VERNON_RUNTIME_VULKAN, [&](VernonRuntimeContext &context) {
            return vernon::runtime::initializeVulkanBackend(context, state);
        });
    if (runtime.isErr())
        return report(VERNON_HAL_INTERNAL_ERROR, "cannot create the device's runtime");
    device.runtime = std::move(runtime).value().release();
    return VERNON_HAL_OK;
#else
    (void)descriptor;
    (void)device;
    return report(VERNON_HAL_UNSUPPORTED, "VernonRuntime was built without Vulkan support");
#endif
}

// A DirectX 12 device owns its D3D12 device through one state, which its resources, its runtime context and the HAL
// device that the runtime creates on first use share. FORCE_SOFTWARE selects the WARP adapter.
VernonHalStatus createDirectX12Device(const VernonHalDeviceDescriptor &descriptor, VernonHalDevice &device) {
#if defined(VERNON_HAS_DIRECTX12_RUNTIME)
    auto state = std::make_shared<vernon::hal::d3d12::DeviceState>();
    {
        std::lock_guard<std::mutex> guard(state->mutex);
        std::string error;
        if (!state->initialize(descriptor.device_index, descriptor.flags, error))
            return report(VERNON_HAL_UNSUPPORTED, "cannot create the device: " + error);
    }
    device.resources = vernon::hal::createDirectX12Resources(state);
    if (!device.resources)
        return report(VERNON_HAL_RESOURCE_EXHAUSTED, "cannot allocate the device");
    auto runtime =
        vernon::runtime::createRuntimeContextForHal(VERNON_RUNTIME_DIRECTX12, [&](VernonRuntimeContext &context) {
            return vernon::runtime::initializeDirectX12Backend(context, state);
        });
    if (runtime.isErr())
        return report(VERNON_HAL_INTERNAL_ERROR, "cannot create the device's runtime");
    device.runtime = std::move(runtime).value().release();
    return VERNON_HAL_OK;
#else
    (void)descriptor;
    (void)device;
    return report(VERNON_HAL_UNSUPPORTED, "VernonRuntime was built without DirectX 12 support");
#endif
}

// A Metal device owns its MTLDevice and command queue through one state, which its resources, its runtime context and
// the HAL device that the runtime creates on first use share. Metal has no software device.
VernonHalStatus createMetalDevice(const VernonHalDeviceDescriptor &descriptor, VernonHalDevice &device) {
#if defined(VERNON_HAS_METAL_RUNTIME)
    auto state = std::make_shared<vernon::hal::metal::DeviceState>();
    {
        std::lock_guard<std::mutex> guard(state->mutex);
        std::string error;
        if (!state->initialize(descriptor.device_index, descriptor.flags, error))
            return report(VERNON_HAL_UNSUPPORTED, "cannot create the device: " + error);
    }
    device.resources = vernon::hal::createMetalResources(state);
    if (!device.resources)
        return report(VERNON_HAL_RESOURCE_EXHAUSTED, "cannot allocate the device");
    auto runtime =
        vernon::runtime::createRuntimeContextForHal(VERNON_RUNTIME_METAL, [&](VernonRuntimeContext &context) {
            return vernon::runtime::initializeMetalBackend(context, state);
        });
    if (runtime.isErr())
        return report(VERNON_HAL_INTERNAL_ERROR, "cannot create the device's runtime");
    device.runtime = std::move(runtime).value().release();
    return VERNON_HAL_OK;
#else
    (void)descriptor;
    (void)device;
    return report(VERNON_HAL_UNSUPPORTED, "VernonRuntime was built without Metal support");
#endif
}

// A CUDA device owns its CUDA state, which its HAL device, its resources and its runtime context share.
VernonHalStatus createCudaDevice(const VernonHalDeviceDescriptor &descriptor, VernonHalDevice &device) {
#if defined(VERNON_HAS_CUDA_RUNTIME)
    auto state = std::make_shared<vernon::hal::cuda::DeviceState>();
    const vernon::hal::cuda::Result status = state->initialize(descriptor.device_index);
    if (status != vernon::hal::cuda::kSuccess)
        return report(VERNON_HAL_UNSUPPORTED,
                      "cannot create the device: " + vernon::hal::cuda::describeResult(status, "CUDA device creation"));
    const bool labels = (descriptor.flags & (VERNON_HAL_DEVICE_LABELS | VERNON_HAL_DEVICE_VALIDATION)) != 0;
    std::shared_ptr<vernon::hal::Device> hal(vernon::hal::createCudaDevice(state, labels).release());
    device.resources = vernon::hal::createCudaResources(state);
    if (!hal || !device.resources)
        return report(VERNON_HAL_RESOURCE_EXHAUSTED, "cannot allocate the device");
    auto runtime = vernon::runtime::createRuntimeContextForHal(VERNON_RUNTIME_CUDA, [&](VernonRuntimeContext &context) {
        return vernon::runtime::initializeCudaBackend(context, hal, *state);
    });
    if (runtime.isErr())
        return report(VERNON_HAL_INTERNAL_ERROR, "cannot create the device's runtime");
    device.runtime = std::move(runtime).value().release();
    return VERNON_HAL_OK;
#else
    (void)descriptor;
    (void)device;
    return report(VERNON_HAL_UNSUPPORTED, "VernonRuntime was built without CUDA support");
#endif
}

// An OpenGL device adopts the host's context through one state, which its resources, its runtime context and the HAL
// device that the runtime creates on first use share.
VernonHalStatus createOpenGLDevice(const VernonHalDeviceDescriptor &descriptor, VernonHalDevice &device) {
    if (!descriptor.opengl)
        return invalid("an OpenGL device adopts a context");
    std::shared_ptr<vernon::hal::opengl::DeviceState> state = vernon::hal::opengl::createDeviceState();
    {
        std::lock_guard<std::mutex> guard(state->mutex);
        std::string error;
        if (!state->initialize(*descriptor.opengl, descriptor.backend == VERNON_RUNTIME_OPENGL_ES, descriptor.flags,
                               error))
            return report(VERNON_HAL_UNSUPPORTED, "cannot create the device: " + error);
    }
    device.resources = vernon::hal::createOpenGLResources(state);
    if (!device.resources)
        return report(VERNON_HAL_RESOURCE_EXHAUSTED, "cannot allocate the device");
    auto runtime = vernon::runtime::createRuntimeContextForHal(descriptor.backend, [&](VernonRuntimeContext &context) {
        return vernon::runtime::initializeOpenGLBackend(context, state);
    });
    if (runtime.isErr())
        return report(VERNON_HAL_INTERNAL_ERROR, "cannot create the device's runtime");
    device.runtime = std::move(runtime).value().release();
    return VERNON_HAL_OK;
}

bool fits(uint64_t offset, uint64_t size, uint64_t total) { return offset <= total && size <= total - offset; }

bool inside(const VernonImageDescriptor &image, const VernonHalImageRegion &region) {
    if (region.mip_level >= image.mip_level_count || region.array_layer >= image.array_layer_count || !region.width ||
        !region.height || !region.depth || !region.aspect)
        return false;
    const auto extent = [&](uint32_t size) { return std::max<uint32_t>(1, size >> region.mip_level); };
    return fits(region.offset_x, region.width, extent(image.extent.width)) &&
           fits(region.offset_y, region.height, extent(image.extent.height)) &&
           fits(region.offset_z, region.depth, extent(image.extent.depth));
}

} // namespace

extern "C" {

VernonStringView vernonHalGetLastError(void) { return VernonStringView{lastError.data(), lastError.size()}; }

VernonHalStatus vernonHalCreateDevice(const VernonHalDeviceDescriptor *requested, VernonHalDevice **output) {
    return boundary([&] {
        if (!output)
            return invalid("the device has no output");
        *output = nullptr;
        if (!requested || requested->struct_size < sizeof(*requested))
            return invalid("the device descriptor is invalid");
        VernonHalDeviceDescriptor effective = *requested;
        effective.flags |= environmentFlags();
        const VernonHalDeviceDescriptor *descriptor = &effective;
        if ((descriptor->flags &
             (VERNON_HAL_DEVICE_REQUIRE_VALIDATION_LAYER | VERNON_HAL_DEVICE_GPU_ASSISTED_VALIDATION)) &&
            !(descriptor->flags & VERNON_HAL_DEVICE_VALIDATION))
            return invalid("REQUIRE_VALIDATION_LAYER and GPU_ASSISTED_VALIDATION need VALIDATION");
        auto device = std::make_unique<VernonHalDevice>();
        device->backend = descriptor->backend;
        if (descriptor->backend == VERNON_RUNTIME_CPU) {
            if (descriptor->opengl)
                return invalid("only an OpenGL device adopts a context");
            VernonRuntimeCreateOptions options{};
            options.struct_size = sizeof(options);
            options.device_index = descriptor->device_index;
            device->runtime = vernonRuntimeCreateWithOptions(VERNON_RUNTIME_CPU, &options);
            if (!device->runtime)
                return report(VERNON_HAL_INTERNAL_ERROR, runtimeError(nullptr, "cannot create the CPU runtime"));
            device->resources = vernon::hal::createCpuResources();
        } else if (descriptor->backend == VERNON_RUNTIME_CUDA) {
            if (descriptor->opengl)
                return invalid("only an OpenGL device adopts a context");
            if (const VernonHalStatus status = createCudaDevice(*descriptor, *device); status != VERNON_HAL_OK)
                return status;
        } else if (descriptor->backend == VERNON_RUNTIME_OPENGL || descriptor->backend == VERNON_RUNTIME_OPENGL_ES) {
            if (const VernonHalStatus status = createOpenGLDevice(*descriptor, *device); status != VERNON_HAL_OK)
                return status;
        } else if (descriptor->backend == VERNON_RUNTIME_VULKAN) {
            if (descriptor->opengl)
                return invalid("only an OpenGL device adopts a context");
            if (const VernonHalStatus status = createVulkanDevice(*descriptor, *device); status != VERNON_HAL_OK)
                return status;
        } else if (descriptor->backend == VERNON_RUNTIME_DIRECTX12) {
            if (descriptor->opengl)
                return invalid("only an OpenGL device adopts a context");
            if (const VernonHalStatus status = createDirectX12Device(*descriptor, *device); status != VERNON_HAL_OK)
                return status;
        } else if (descriptor->backend == VERNON_RUNTIME_METAL) {
            if (descriptor->opengl)
                return invalid("only an OpenGL device adopts a context");
            if (const VernonHalStatus status = createMetalDevice(*descriptor, *device); status != VERNON_HAL_OK)
                return status;
        } else {
            return invalid("the backend is unknown");
        }
        if (!device->resources) {
            (void)vernonRuntimeDestroy(device->runtime);
            return report(VERNON_HAL_RESOURCE_EXHAUSTED, "cannot allocate the device");
        }
        *output = device.release();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalDestroyDevice(VernonHalDevice *device) {
    return boundary([&] {
        if (!device)
            return invalid("the device is null");
        if (device->objects.load())
            return invalid("the device still has objects");
        // The runtime goes first: it fails, leaving the device whole, while schedules remain linked on it.
        if (vernonRuntimeDestroy(device->runtime) != VERNON_STATUS_OK)
            return report(VERNON_HAL_INVALID_ARGUMENT, runtimeError(device->runtime, "cannot destroy the runtime"));
        device->resources.reset();
        delete device;
        return VERNON_HAL_OK;
    });
}

VernonRuntimeBackend vernonHalDeviceGetBackend(const VernonHalDevice *device) {
    return device ? device->backend : VERNON_RUNTIME_CPU;
}

VernonRuntimeContext *vernonHalDeviceGetRuntime(VernonHalDevice *device) { return device ? device->runtime : nullptr; }

VernonHalStatus vernonHalDeviceGetFormatCapabilities(VernonHalDevice *device, VernonTextureFormat format,
                                                     uint32_t *capabilities) {
    return boundary([&] {
        if (!device || !capabilities)
            return invalid("the device or the output is null");
        auto queried = device->resources->formatCapabilities(format);
        if (queried.isErr())
            return report(queried.error());
        *capabilities = queried.value();
        return VERNON_HAL_OK;
    });
}

uint32_t vernonHalDeviceGetMemories(const VernonHalDevice *device) {
    return device ? device->resources->memories() : 0;
}

VernonHalStatus vernonHalDeviceWait(VernonHalDevice *device, uint64_t point) {
    return boundary([&] {
        if (!device)
            return invalid("the device is null");
        if (vernonScheduleWait(device->runtime, point) != VERNON_STATUS_OK)
            return report(VERNON_HAL_INTERNAL_ERROR, runtimeError(device->runtime, "the device failed the submission"));
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalCreateBuffer(VernonHalDevice *device, const VernonHalBufferDescriptor *descriptor,
                                      VernonHalBuffer **output) {
    return boundary([&] {
        if (!output)
            return invalid("the buffer has no output");
        *output = nullptr;
        constexpr uint32_t kUsage = VERNON_HAL_BUFFER_UNIFORM | VERNON_HAL_BUFFER_STORAGE | VERNON_HAL_BUFFER_VERTEX |
                                    VERNON_HAL_BUFFER_INDEX | VERNON_HAL_BUFFER_INDIRECT;
        if (!device || !descriptor || descriptor->struct_size < sizeof(*descriptor) || !descriptor->size ||
            (descriptor->usage & ~kUsage) || descriptor->memory > VERNON_HAL_MEMORY_UNIFIED)
            return invalid("the buffer descriptor is invalid");
        if (!(device->resources->memories() & (1u << descriptor->memory)))
            return report(VERNON_HAL_UNSUPPORTED, "the device has no memory of the buffer's home");
        auto created = device->resources->createBuffer(*descriptor);
        if (created.isErr())
            return report(created.error());
        VernonHalBuffer *buffer = std::move(created).value().release();
        buffer->device = device;
        buffer->descriptor = *descriptor;
        ++device->objects;
        *output = buffer;
        return VERNON_HAL_OK;
    });
}

void vernonHalDestroyBuffer(VernonHalBuffer *buffer) {
    if (!buffer)
        return;
    --buffer->device->objects;
    delete buffer;
}

uint64_t vernonHalBufferGetSize(const VernonHalBuffer *buffer) { return buffer ? buffer->descriptor.size : 0; }

VernonHalStatus vernonHalBufferWrite(VernonHalBuffer *buffer, const VernonHalBufferWrite *writes, size_t write_count) {
    return boundary([&] {
        if (!buffer || (write_count && !writes))
            return invalid("the buffer or its writes are null");
        for (size_t index = 0; index < write_count; ++index)
            if ((writes[index].size && !writes[index].source) ||
                !fits(writes[index].offset, writes[index].size, buffer->descriptor.size))
                return invalid("a write lies outside the buffer or has no source");
        auto written = buffer->device->resources->write(*buffer, writes, write_count);
        return written.isErr() ? report(written.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalBufferRead(VernonHalBuffer *buffer, const VernonHalBufferRead *reads, size_t read_count) {
    return boundary([&] {
        if (!buffer || (read_count && !reads))
            return invalid("the buffer or its reads are null");
        for (size_t index = 0; index < read_count; ++index)
            if ((reads[index].size && !reads[index].destination) ||
                !fits(reads[index].offset, reads[index].size, buffer->descriptor.size))
                return invalid("a read lies outside the buffer or has no destination");
        auto read = buffer->device->resources->read(*buffer, reads, read_count);
        return read.isErr() ? report(read.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalBufferGetAddress(const VernonHalBuffer *buffer, void **output) {
    return boundary([&] {
        if (!buffer || !output)
            return invalid("the buffer or the output is null");
        *output = nullptr;
        auto address = buffer->device->resources->address(*buffer);
        if (address.isErr())
            return report(address.error());
        *output = address.value();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalBufferMap(VernonHalBuffer *buffer, void **output) {
    return boundary([&] {
        if (!buffer || !output)
            return invalid("the buffer or the output is null");
        *output = nullptr;
        if (buffer->descriptor.memory != VERNON_HAL_MEMORY_UNIFIED)
            return invalid("only a unified buffer is mapped");
        auto mapped = buffer->device->resources->map(*buffer);
        if (mapped.isErr())
            return report(mapped.error());
        *output = mapped.value();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalCreateImage(VernonHalDevice *device, const VernonImageDescriptor *descriptor,
                                     VernonHalImage **output) {
    return boundary([&] {
        if (!output)
            return invalid("the image has no output");
        *output = nullptr;
        if (!device || !descriptor)
            return invalid("the device or the image descriptor is null");
        auto created = device->resources->createImage(*descriptor);
        if (created.isErr())
            return report(created.error());
        VernonHalImage *image = std::move(created).value().release();
        image->device = device;
        image->descriptor = *descriptor;
        ++device->objects;
        *output = image;
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalDestroyImage(VernonHalImage *image) {
    return boundary([&] {
        if (!image)
            return invalid("the image is null");
        if (image->surface)
            return invalid("a surface's image belongs to the surface");
        if (image->views.load())
            return invalid("the image still has views");
        --image->device->objects;
        delete image;
        return VERNON_HAL_OK;
    });
}

const VernonImageDescriptor *vernonHalImageGetDescriptor(const VernonHalImage *image) {
    return image ? &image->descriptor : nullptr;
}

VernonHalStatus vernonHalImageWrite(VernonHalImage *image, const VernonHalImageWrite *writes, size_t write_count) {
    return boundary([&] {
        if (!image || (write_count && !writes))
            return invalid("the image or its writes are null");
        for (size_t index = 0; index < write_count; ++index)
            if (!writes[index].source || !inside(image->descriptor, writes[index].region))
                return invalid("a write lies outside the image or has no source");
        auto written = image->device->resources->write(*image, writes, write_count);
        return written.isErr() ? report(written.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalImageRead(VernonHalImage *image, const VernonHalImageRead *reads, size_t read_count) {
    return boundary([&] {
        if (!image || (read_count && !reads))
            return invalid("the image or its reads are null");
        for (size_t index = 0; index < read_count; ++index)
            if (!reads[index].destination || !inside(image->descriptor, reads[index].region))
                return invalid("a read lies outside the image or has no destination");
        auto read = image->device->resources->read(*image, reads, read_count);
        return read.isErr() ? report(read.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalImageGenerateMipmaps(VernonHalImage *image) {
    return boundary([&] {
        if (!image)
            return invalid("the image is null");
        // Filtering blocks would need a GPU encoder, so a compressed image's levels come from the host.
        if (vernon::formats::find(image->descriptor.format)->compressed())
            return report(VERNON_HAL_UNSUPPORTED, "a compressed image cannot generate its mipmaps");
        auto generated = image->device->resources->generateMipmaps(*image);
        return generated.isErr() ? report(generated.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalCreateImageView(VernonHalImage *image, const VernonImageViewDescriptor *descriptor,
                                         VernonHalImageView **output) {
    return boundary([&] {
        if (!output)
            return invalid("the view has no output");
        *output = nullptr;
        if (!image || !descriptor)
            return invalid("the image or the view descriptor is null");
        auto created = image->device->resources->createView(*image, *descriptor);
        if (created.isErr())
            return report(created.error());
        VernonHalImageView *view = std::move(created).value().release();
        view->image = image;
        view->descriptor = *descriptor;
        ++image->views;
        ++image->device->objects;
        *output = view;
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalDestroyImageView(VernonHalImageView *view) {
    return boundary([&] {
        if (!view)
            return invalid("the view is null");
        VernonHalImage *image = view->image;
        if (image->surface)
            return invalid("a surface image's view belongs to the surface");
        --image->views;
        --image->device->objects;
        delete view;
        return VERNON_HAL_OK;
    });
}

VernonHalImage *vernonHalImageViewGetImage(const VernonHalImageView *view) { return view ? view->image : nullptr; }

VernonHalDevice *vernonHalBufferGetDevice(const VernonHalBuffer *buffer) { return buffer ? buffer->device : nullptr; }

VernonHalDevice *vernonHalImageGetDevice(const VernonHalImage *image) { return image ? image->device : nullptr; }

VernonHalDevice *vernonHalSamplerGetDevice(const VernonHalSampler *sampler) {
    return sampler ? sampler->device : nullptr;
}

VernonHalStatus vernonHalCreateSampler(VernonHalDevice *device, const VernonHalSamplerDescriptor *descriptor,
                                       VernonHalSampler **output) {
    return boundary([&] {
        if (!output)
            return invalid("the sampler has no output");
        *output = nullptr;
        if (!device || !descriptor || descriptor->struct_size < sizeof(*descriptor))
            return invalid("the sampler descriptor is invalid");
        const auto filter = [](VernonHalFilter value) {
            return value == VERNON_HAL_FILTER_NEAREST || value == VERNON_HAL_FILTER_LINEAR;
        };
        const auto address = [](VernonHalAddressMode value) {
            return value == VERNON_HAL_ADDRESS_REPEAT || value == VERNON_HAL_ADDRESS_CLAMP_TO_EDGE ||
                   value == VERNON_HAL_ADDRESS_MIRRORED_REPEAT;
        };
        if (!filter(descriptor->min_filter) || !filter(descriptor->mag_filter) || !filter(descriptor->mip_filter) ||
            !address(descriptor->address_u) || !address(descriptor->address_v) || !address(descriptor->address_w) ||
            !std::isfinite(descriptor->max_anisotropy) || descriptor->max_anisotropy < 0.0f ||
            descriptor->max_anisotropy > 16.0f)
            return invalid("the sampler filter, address mode or anisotropy is out of range");
        auto created = device->resources->createSampler(*descriptor);
        if (created.isErr())
            return report(created.error());
        VernonHalSampler *sampler = std::move(created).value().release();
        sampler->device = device;
        sampler->descriptor = *descriptor;
        ++device->objects;
        *output = sampler;
        return VERNON_HAL_OK;
    });
}

void vernonHalDestroySampler(VernonHalSampler *sampler) {
    if (!sampler)
        return;
    --sampler->device->objects;
    delete sampler;
}

VernonHalStatus vernonHalCreateSurface(VernonHalDevice *device, const VernonHalSurfaceDescriptor *descriptor,
                                       VernonHalSurface **output) {
    return boundary([&] {
        if (!output)
            return invalid("the surface has no output");
        *output = nullptr;
        if (!device || !descriptor || descriptor->struct_size < sizeof(*descriptor))
            return invalid("the surface descriptor is invalid");
        if (descriptor->window_system != VERNON_HAL_WINDOW_SYSTEM_DEFAULT &&
            descriptor->window_system != VERNON_HAL_WINDOW_SYSTEM_XLIB &&
            descriptor->window_system != VERNON_HAL_WINDOW_SYSTEM_WAYLAND)
            return invalid("the surface names an unknown window system");
        auto created = device->resources->createSurface(*descriptor);
        if (created.isErr())
            return report(created.error());
        VernonHalSurface *surface = std::move(created).value().release();
        surface->device = device;
        ++device->objects;
        *output = surface;
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalDestroySurface(VernonHalSurface *surface) {
    return boundary([&] {
        if (!surface)
            return invalid("the surface is null");
        if (surface->acquired)
            return invalid("the surface has an acquired image");
        --surface->device->objects;
        delete surface;
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalSurfaceGetCapabilities(VernonHalSurface *surface, VernonHalSurfaceCapabilities *output) {
    return boundary([&] {
        if (!surface || !output)
            return invalid("the surface or the output is null");
        auto queried = surface->device->resources->capabilities(*surface);
        if (queried.isErr())
            return report(queried.error());
        *output = queried.value();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalSurfaceConfigure(VernonHalSurface *surface,
                                          const VernonHalSurfaceConfiguration *configuration) {
    return boundary([&] {
        if (!surface || !configuration || configuration->struct_size < sizeof(*configuration))
            return invalid("the surface configuration is invalid");
        if (surface->acquired)
            return invalid("the surface has an acquired image");
        if (!configuration->width || !configuration->height)
            return invalid("the surface's extent is zero");
        if (!(configuration->usage & VERNON_IMAGE_COLOR_ATTACHMENT))
            return invalid("a surface's images are color attachments");
        if (configuration->present_mode > VERNON_HAL_PRESENT_IMMEDIATE)
            return invalid("the present mode is unknown");
        auto queried = surface->device->resources->capabilities(*surface);
        if (queried.isErr())
            return report(queried.error());
        const VernonHalSurfaceCapabilities &capabilities = queried.value();
        const VernonTextureFormat *formatsEnd = capabilities.formats + capabilities.format_count;
        if (std::find(capabilities.formats, formatsEnd, configuration->format) == formatsEnd)
            return report(VERNON_HAL_UNSUPPORTED, "the surface cannot present the format");
        if (configuration->usage & ~capabilities.usage)
            return report(VERNON_HAL_UNSUPPORTED, "the surface's images cannot have the usage");
        if (!(capabilities.present_modes & (1u << configuration->present_mode)))
            return report(VERNON_HAL_UNSUPPORTED, "the surface cannot present in the mode");
        if (configuration->image_count < capabilities.min_image_count ||
            (capabilities.max_image_count && configuration->image_count > capabilities.max_image_count))
            return report(VERNON_HAL_UNSUPPORTED, "the surface cannot have the image count");
        auto configured = surface->device->resources->configure(*surface, *configuration);
        return configured.isErr() ? report(configured.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalSurfaceAcquire(VernonHalSurface *surface, VernonHalSurfaceImage *output) {
    return boundary([&] {
        if (!surface || !output)
            return invalid("the surface or the output is null");
        if (surface->acquired)
            return invalid("the surface already has an acquired image");
        auto acquired = surface->device->resources->acquire(*surface);
        if (acquired.isErr())
            return report(acquired.error());
        surface->acquired = true;
        *output = acquired.value();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalSurfacePresent(VernonHalSurface *surface) {
    return boundary([&] {
        if (!surface)
            return invalid("the surface is null");
        if (!surface->acquired)
            return invalid("the surface has no acquired image");
        surface->acquired = false;
        auto presented = surface->device->resources->present(*surface);
        return presented.isErr() ? report(presented.error()) : VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalReferenceBuffer(const VernonHalBuffer *buffer, uint64_t offset, uint64_t size,
                                         VernonRuntimeProviderResourceReference *output) {
    return boundary([&] {
        if (!buffer || !output)
            return invalid("the buffer or the output is null");
        if (!fits(offset, size, buffer->descriptor.size))
            return invalid("the referenced range lies outside the buffer");
        VernonHalDevice &device = *buffer->device;
        auto made = device.resources->reference(*device.runtime, *buffer, offset, size);
        if (made.isErr())
            return report(made.error());
        *output = made.value();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalReferenceImageView(const VernonHalImageView *view,
                                            VernonRuntimeProviderResourceReference *output) {
    return boundary([&] {
        if (!view || !output)
            return invalid("the view or the output is null");
        VernonHalDevice &device = *view->image->device;
        auto made = device.resources->reference(*device.runtime, *view);
        if (made.isErr())
            return report(made.error());
        *output = made.value();
        return VERNON_HAL_OK;
    });
}

VernonHalStatus vernonHalReferenceSampler(const VernonHalSampler *sampler,
                                          VernonRuntimeProviderResourceReference *output) {
    return boundary([&] {
        if (!sampler || !output)
            return invalid("the sampler or the output is null");
        VernonHalDevice &device = *sampler->device;
        auto made = device.resources->reference(*device.runtime, *sampler);
        if (made.isErr())
            return report(made.error());
        *output = made.value();
        return VERNON_HAL_OK;
    });
}

} // extern "C"
