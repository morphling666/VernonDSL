#include "hal/native_images.h"

#include "VernonFormats.hpp"
#include "runtime/graphics_scope_materializer.h"
#include "runtime/image_rules.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>

namespace vernon::hal {
namespace {

using runtime::compatibleViewDimension;
using runtime::maximumMipLevels;
using runtime::validImageShape;

std::mutex undefinedMutex;
std::vector<uint64_t> undefinedImages;
// Whether `undefinedImages` may hold any image, read without the lock on the submission path.
std::atomic<bool> anyUndefinedImage{false};

// The host bytes of one texel of `aspect`: a packed depth-stencil texel, one aspect of a depth-stencil format, or a
// whole texel of any other; zero when the data layout does not match.
size_t texelBytes(VernonTextureFormat format, uint32_t aspect, VernonHalImageDataFormat dataFormat,
                  VernonHalImageDataType dataType) {
    const formats::Format *entry = formats::find(format);
    if (!entry)
        return 0;
    const bool whole = static_cast<int>(entry->dataFormat) == static_cast<int>(dataFormat) &&
                       static_cast<int>(entry->dataType) == static_cast<int>(dataType);
    if (whole)
        return aspect == entry->aspects() ? entry->pixelBytes : 0;
    if (!formats::hasDepth(format) || !formats::hasStencil(format))
        return 0;
    if (aspect == VERNON_IMAGE_ASPECT_DEPTH && dataFormat == VERNON_HAL_IMAGE_DATA_DEPTH &&
        dataType == VERNON_HAL_IMAGE_DATA_FLOAT32)
        return sizeof(float);
    if (aspect == VERNON_IMAGE_ASPECT_STENCIL && dataFormat == VERNON_HAL_IMAGE_DATA_STENCIL &&
        dataType == VERNON_HAL_IMAGE_DATA_UINT8)
        return 1;
    return 0;
}

const NativeView *liveView(const VernonRuntimeProviderResourceReference &reference, uint64_t identity) {
    return reference.identity == identity ? nativeViews().find(reference.resource.value) : nullptr;
}

} // namespace

Serials<NativeView> &nativeViews() {
    static Serials<NativeView> instance;
    return instance;
}

Serials<void> &nativeSamplers() {
    static Serials<void> instance;
    return instance;
}

uint64_t nextImageSerial() {
    static std::atomic<uint64_t> next{1};
    return next++;
}

bool describeNativeView(const VernonRuntimeProviderResourceReference &reference,
                        VernonRuntimeProviderImageDescription &description) {
    if ((reference.identity & kReferenceKindMask) != kNativeViewReference ||
        description.struct_size < sizeof(description))
        return false;
    const NativeView *view = nativeViews().find(reference.resource.value);
    if (!view)
        return false;
    description.image = view->image;
    description.view = view->view;
    description.parent_identity = view->image_serial;
    description.resource_kind = VERNON_RUNTIME_PROVIDER_IMAGE_VIEW;
    return true;
}

void markUndefined(uint64_t image) {
    std::lock_guard<std::mutex> guard(undefinedMutex);
    if (std::find(undefinedImages.begin(), undefinedImages.end(), image) == undefinedImages.end())
        undefinedImages.push_back(image);
    anyUndefinedImage = true;
}

void forgetUndefined(const uint64_t *images, size_t count) {
    if (!count || !anyUndefinedImage)
        return;
    std::lock_guard<std::mutex> guard(undefinedMutex);
    for (size_t index = 0; index < count; ++index)
        undefinedImages.erase(std::remove(undefinedImages.begin(), undefinedImages.end(), images[index]),
                              undefinedImages.end());
    anyUndefinedImage = !undefinedImages.empty();
}

bool anyUndefined(const uint64_t *images, size_t count) {
    if (!count || !anyUndefinedImage)
        return false;
    std::lock_guard<std::mutex> guard(undefinedMutex);
    for (size_t index = 0; index < count; ++index)
        if (std::find(undefinedImages.begin(), undefinedImages.end(), images[index]) != undefinedImages.end())
            return true;
    return false;
}

bool validImage(const VernonImageDescriptor &image) {
    constexpr uint32_t usages = VERNON_IMAGE_SAMPLED | VERNON_IMAGE_STORAGE | VERNON_IMAGE_COLOR_ATTACHMENT |
                                VERNON_IMAGE_DEPTH_STENCIL_ATTACHMENT | VERNON_IMAGE_TRANSFER_SOURCE |
                                VERNON_IMAGE_TRANSFER_DESTINATION;
    const formats::Format *format = formats::find(image.format);
    if (!format || !validImageShape(image))
        return false;
    // D3D12 needs whole blocks at the base level, and only ASTC's sliced 3D extension stores 3D blocks.
    if (format->compressed() && (image.dimension == VERNON_TEXTURE_3D || image.extent.width % format->blockWidth != 0 ||
                                 image.extent.height % format->blockHeight != 0 ||
                                 (image.usage & (VERNON_IMAGE_STORAGE | VERNON_IMAGE_COLOR_ATTACHMENT)) != 0))
        return false;
    const bool depth = formats::hasDepth(image.format);
    return image.mip_level_count != 0 && image.mip_level_count <= maximumMipLevels(image) && image.sample_count == 1 &&
           (image.usage & ~usages) == 0 && !(depth && (image.usage & VERNON_IMAGE_COLOR_ATTACHMENT)) &&
           !(!depth && (image.usage & VERNON_IMAGE_DEPTH_STENCIL_ATTACHMENT));
}

bool validView(const VernonImageDescriptor &image, const VernonImageViewDescriptor &view) {
    const VernonImageSubresourceRange &range = view.subresources;
    return formats::find(view.format) && formats::viewCompatible(image.format, view.format) && range.aspects != 0 &&
           (range.aspects & ~formats::aspects(image.format)) == 0 && range.mip_level_count != 0 &&
           range.array_layer_count != 0 && range.base_mip_level < image.mip_level_count &&
           range.mip_level_count <= image.mip_level_count - range.base_mip_level &&
           range.base_array_layer < image.array_layer_count &&
           range.array_layer_count <= image.array_layer_count - range.base_array_layer &&
           compatibleViewDimension(image.dimension, view.dimension, range.base_array_layer, range.array_layer_count);
}

std::optional<size_t> regionBytes(const VernonImageDescriptor &image, const VernonHalImageRegion &region) {
    const bool packed = region.aspect == (VERNON_IMAGE_ASPECT_DEPTH | VERNON_IMAGE_ASPECT_STENCIL);
    const size_t texel = texelBytes(image.format, region.aspect, region.data_format, region.data_type);
    if (!texel || (image.dimension != VERNON_TEXTURE_3D && (region.offset_z != 0 || region.depth != 1)))
        return std::nullopt;
    const formats::Format &format = *formats::find(image.format);
    if (format.compressed()) {
        // A region covers whole blocks; only at the level's edge may its last block hang past the level.
        const auto aligned = [&](uint32_t offset, uint32_t size, uint32_t block, uint32_t extent) {
            const uint32_t level = (std::max)(extent >> region.mip_level, 1u);
            return offset % block == 0 && (size % block == 0 || offset + size == level);
        };
        if (!aligned(region.offset_x, region.width, format.blockWidth, image.extent.width) ||
            !aligned(region.offset_y, region.height, format.blockHeight, image.extent.height))
            return std::nullopt;
        const size_t blocks = size_t{(region.width + format.blockWidth - 1) / format.blockWidth} *
                              ((region.height + format.blockHeight - 1) / format.blockHeight) * region.depth;
        return blocks * texel;
    }
    const size_t texels = size_t{region.width} * region.height * region.depth;
    if (texels > (std::numeric_limits<size_t>::max)() / kPackedDepthStencilBytes)
        return std::nullopt;
    return texels * (packed ? kPackedDepthStencilBytes : texel);
}

Result<ScopeImages, std::string> checkRenderScope(const runtime::GraphicsRenderScope &scope, uint64_t identity) {
    using Checked = Result<ScopeImages, std::string>;
    const auto failure = [](std::string message) { return Checked{err(std::move(message))}; };
    ScopeImages images;
    const auto attachment = [&](const VernonRuntimeProviderResourceReference &reference, uint32_t usage,
                                bool preserved) -> const NativeView * {
        const NativeView *view = liveView(reference, identity);
        if (!view || !(view->image.usage & usage) || view->view.subresources.mip_level_count != 1 ||
            view->view.subresources.array_layer_count != 1 ||
            view->view.subresources.aspects != formats::aspects(view->view.format))
            return nullptr;
        const uint32_t mip = view->view.subresources.base_mip_level;
        if (scope.width > std::max(view->image.extent.width >> mip, 1u) ||
            scope.height > std::max(view->image.extent.height >> mip, 1u))
            return nullptr;
        if (preserved)
            images.readImages.push_back(view->image_serial);
        images.attachmentImages.push_back(view->image_serial);
        return view;
    };
    for (const VernonRuntimeProviderColorAttachment &color : scope.colors) {
        const NativeView *view = attachment(color.view, VERNON_IMAGE_COLOR_ATTACHMENT,
                                            color.load_operation == VERNON_RUNTIME_PROVIDER_LOAD_PRESERVE);
        if (!view)
            return failure("a color attachment is destroyed or cannot be rendered to");
        images.colors.push_back(view);
    }
    if (scope.depth) {
        const VernonRuntimeProviderDepthStencilAttachment &depth = *scope.depth;
        images.depth = attachment(depth.view, VERNON_IMAGE_DEPTH_STENCIL_ATTACHMENT,
                                  depth.depth_load_operation == VERNON_RUNTIME_PROVIDER_LOAD_PRESERVE ||
                                      depth.stencil_load_operation == VERNON_RUNTIME_PROVIDER_LOAD_PRESERVE);
        if (!images.depth)
            return failure("the depth attachment is destroyed or cannot be rendered to");
        images.stencil = formats::hasStencil(images.depth->view.format);
        if (!images.stencil && depth.stencil_load_operation == VERNON_RUNTIME_PROVIDER_LOAD_CLEAR)
            return failure("the depth attachment clears a stencil it does not have");
    }
    for (const VernonRuntimeProviderResourceReference &reference : scope.reads.images) {
        const NativeView *view = liveView(reference, identity);
        if (!view || !(view->image.usage & VERNON_IMAGE_SAMPLED))
            return failure("a sampled image is destroyed or cannot be sampled");
        images.reads.push_back(view);
        images.readImages.push_back(view->image_serial);
    }
    return Checked{ok(std::move(images))};
}

} // namespace vernon::hal
