#include "hal/vulkan/vulkan_driver.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <vulkan/vulkan_win32.h>
#elif defined(__APPLE__)
#include <vulkan/vulkan_metal.h>
#elif defined(__linux__) && !defined(__ANDROID__)
// vulkan_xlib.h names Xlib's types without including <X11/Xlib.h>. They are declared here as Xlib declares them, so the
// Runtime builds without the X11 headers; no translation unit that includes Xlib may include this one.
typedef struct _XDisplay Display;
typedef unsigned long Window;
typedef unsigned long VisualID;
#include <vulkan/vulkan_wayland.h>
#include <vulkan/vulkan_xlib.h>
#endif

#include <cstddef>

namespace vernon::hal::vulkan {
namespace {

std::string driverFailure(const char *constructor, VkResult result) {
    return std::string(constructor) + " failed with Vulkan error " + std::to_string(static_cast<int>(result));
}

const char *windowSystemName(VernonHalWindowSystem system) {
    switch (system) {
    case VERNON_HAL_WINDOW_SYSTEM_DEFAULT:
        return "the default window system";
    case VERNON_HAL_WINDOW_SYSTEM_XLIB:
        return "X11";
    case VERNON_HAL_WINDOW_SYSTEM_WAYLAND:
        return "Wayland";
    }
    return "an unknown window system";
}

} // namespace

VernonHalStatus createPlatformSurface(VkInstance instance, const SurfaceSystemSet &enabled,
                                      const VernonHalSurfaceDescriptor &descriptor, VkSurfaceKHR &surface,
                                      std::string &error) {
    size_t index = 0;
    while (index < surfaceSystems.size() && surfaceSystems[index].system != descriptor.window_system)
        ++index;
    if (index == surfaceSystems.size()) {
        error =
            std::string("Vulkan on this platform presents no windows of ") + windowSystemName(descriptor.window_system);
        return VERNON_HAL_UNSUPPORTED;
    }
    if (!enabled[index]) {
        error = std::string("the Vulkan loader offers no ") + surfaceSystems[index].extension;
        return VERNON_HAL_UNSUPPORTED;
    }
    [[maybe_unused]] const PFN_vkVoidFunction constructor = driver().createPlatformSurface[index];
    [[maybe_unused]] VkResult result = VK_ERROR_EXTENSION_NOT_PRESENT;
#if defined(_WIN32)
    if (!descriptor.native.win32_window) {
        error = "the surface has no window";
        return VERNON_HAL_INVALID_ARGUMENT;
    }
    VkWin32SurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    info.hinstance = GetModuleHandleW(nullptr);
    info.hwnd = static_cast<HWND>(descriptor.native.win32_window);
    result = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(constructor)(instance, &info, nullptr, &surface);
#elif defined(__APPLE__)
    if (!descriptor.native.metal_layer) {
        error = "the surface has no CAMetalLayer";
        return VERNON_HAL_INVALID_ARGUMENT;
    }
    VkMetalSurfaceCreateInfoEXT info{VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT};
    info.pLayer = static_cast<const CAMetalLayer *>(descriptor.native.metal_layer);
    result = reinterpret_cast<PFN_vkCreateMetalSurfaceEXT>(constructor)(instance, &info, nullptr, &surface);
#elif defined(__linux__) && !defined(__ANDROID__)
    if (descriptor.window_system == VERNON_HAL_WINDOW_SYSTEM_XLIB) {
        if (!descriptor.native.xlib.display || !descriptor.native.xlib.window) {
            error = "the X11 surface has no display or window";
            return VERNON_HAL_INVALID_ARGUMENT;
        }
        VkXlibSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR};
        info.dpy = static_cast<Display *>(descriptor.native.xlib.display);
        info.window = static_cast<Window>(descriptor.native.xlib.window);
        result = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR>(constructor)(instance, &info, nullptr, &surface);
    } else {
        if (!descriptor.native.wayland.display || !descriptor.native.wayland.surface) {
            error = "the Wayland surface has no display or surface";
            return VERNON_HAL_INVALID_ARGUMENT;
        }
        VkWaylandSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR};
        info.display = static_cast<wl_display *>(descriptor.native.wayland.display);
        info.surface = static_cast<wl_surface *>(descriptor.native.wayland.surface);
        result = reinterpret_cast<PFN_vkCreateWaylandSurfaceKHR>(constructor)(instance, &info, nullptr, &surface);
    }
#else
    (void)instance;
    (void)surface;
#endif
    if (result != VK_SUCCESS) {
        error = driverFailure(surfaceSystems[index].constructor, result);
        return VERNON_HAL_INTERNAL_ERROR;
    }
    return VERNON_HAL_OK;
}

} // namespace vernon::hal::vulkan
