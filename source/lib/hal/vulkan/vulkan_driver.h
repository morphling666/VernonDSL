#ifndef VERNON_HAL_VULKAN_DRIVER_H
#define VERNON_HAL_VULKAN_DRIVER_H

#include "VernonHal.h"
#include "platform/platform_library.h"

#include <vulkan/vulkan.h>

#include <array>
#include <mutex>
#include <string>

namespace vernon::hal::vulkan {

// A window system the device presents to: the instance extension that creates its surfaces and that extension's
// constructor.
struct SurfaceSystem {
    VernonHalWindowSystem system;
    const char *extension;
    const char *constructor;
};

// The window systems of the platform's windows; empty where the device presents none. A device enables every one the
// loader offers, since which one a window uses is only known when its surface is created.
#if defined(_WIN32)
inline constexpr std::array<SurfaceSystem, 1> surfaceSystems{
    {{VERNON_HAL_WINDOW_SYSTEM_DEFAULT, "VK_KHR_win32_surface", "vkCreateWin32SurfaceKHR"}}};
#elif defined(__APPLE__)
inline constexpr std::array<SurfaceSystem, 1> surfaceSystems{
    {{VERNON_HAL_WINDOW_SYSTEM_DEFAULT, "VK_EXT_metal_surface", "vkCreateMetalSurfaceEXT"}}};
#elif defined(__linux__) && !defined(__ANDROID__)
inline constexpr std::array<SurfaceSystem, 2> surfaceSystems{
    {{VERNON_HAL_WINDOW_SYSTEM_XLIB, "VK_KHR_xlib_surface", "vkCreateXlibSurfaceKHR"},
     {VERNON_HAL_WINDOW_SYSTEM_WAYLAND, "VK_KHR_wayland_surface", "vkCreateWaylandSurfaceKHR"}}};
#else
inline constexpr std::array<SurfaceSystem, 0> surfaceSystems{};
#endif

// Which entries of `surfaceSystems` an instance enabled.
using SurfaceSystemSet = std::array<bool, surfaceSystems.size()>;

struct Driver {
    bool load();
    bool loadInstance(VkInstance instance);
    bool loadDevice(VkDevice device);

    platform::PlatformLibrary library;
    std::mutex mutex;
    std::string error;
    bool attempted{};
    bool available{};
    PFN_vkGetInstanceProcAddr getInstanceProcAddr{};
    PFN_vkEnumerateInstanceExtensionProperties enumerateInstanceExtensionProperties{};
    PFN_vkEnumerateInstanceLayerProperties enumerateInstanceLayerProperties{};
    PFN_vkCreateInstance createInstance{};
    PFN_vkDestroyInstance destroyInstance{};
    PFN_vkEnumeratePhysicalDevices enumeratePhysicalDevices{};
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getPhysicalDeviceQueueFamilyProperties{};
    PFN_vkGetPhysicalDeviceProperties getPhysicalDeviceProperties{};
    PFN_vkGetPhysicalDeviceMemoryProperties getPhysicalDeviceMemoryProperties{};
    PFN_vkGetPhysicalDeviceFormatProperties getPhysicalDeviceFormatProperties{};
    PFN_vkGetPhysicalDeviceImageFormatProperties getPhysicalDeviceImageFormatProperties{};
    PFN_vkGetPhysicalDeviceFeatures2 getPhysicalDeviceFeatures2{};
    PFN_vkGetPhysicalDeviceProperties2 getPhysicalDeviceProperties2{};
    PFN_vkEnumerateDeviceExtensionProperties enumerateDeviceExtensionProperties{};
    PFN_vkCreateDevice createDevice{};
    PFN_vkGetDeviceProcAddr getDeviceProcAddr{};
    PFN_vkDestroyDevice destroyDevice{};
    PFN_vkDeviceWaitIdle deviceWaitIdle{};
    PFN_vkGetDeviceQueue getDeviceQueue{};
    PFN_vkCreateCommandPool createCommandPool{};
    PFN_vkDestroyCommandPool destroyCommandPool{};
    PFN_vkAllocateCommandBuffers allocateCommandBuffers{};
    PFN_vkFreeCommandBuffers freeCommandBuffers{};
    PFN_vkResetCommandBuffer resetCommandBuffer{};
    PFN_vkBeginCommandBuffer beginCommandBuffer{};
    PFN_vkEndCommandBuffer endCommandBuffer{};
    PFN_vkQueueSubmit queueSubmit{};
    PFN_vkQueueWaitIdle queueWaitIdle{};
    PFN_vkCreateFence createFence{};
    PFN_vkDestroyFence destroyFence{};
    PFN_vkWaitForFences waitForFences{};
    PFN_vkResetFences resetFences{};
    PFN_vkGetFenceStatus getFenceStatus{};
    PFN_vkCreateBuffer createBuffer{};
    PFN_vkDestroyBuffer destroyBuffer{};
    PFN_vkGetBufferMemoryRequirements getBufferMemoryRequirements{};
    PFN_vkAllocateMemory allocateMemory{};
    PFN_vkFreeMemory freeMemory{};
    PFN_vkBindBufferMemory bindBufferMemory{};
    PFN_vkMapMemory mapMemory{};
    PFN_vkUnmapMemory unmapMemory{};
    PFN_vkCmdCopyBuffer cmdCopyBuffer{};
    PFN_vkCreateShaderModule createShaderModule{};
    PFN_vkDestroyShaderModule destroyShaderModule{};
    PFN_vkCreateDescriptorSetLayout createDescriptorSetLayout{};
    PFN_vkDestroyDescriptorSetLayout destroyDescriptorSetLayout{};
    PFN_vkCreatePipelineLayout createPipelineLayout{};
    PFN_vkDestroyPipelineLayout destroyPipelineLayout{};
    PFN_vkCreateComputePipelines createComputePipelines{};
    PFN_vkDestroyPipeline destroyPipeline{};
    PFN_vkCreateDescriptorPool createDescriptorPool{};
    PFN_vkDestroyDescriptorPool destroyDescriptorPool{};
    PFN_vkResetDescriptorPool resetDescriptorPool{};
    PFN_vkAllocateDescriptorSets allocateDescriptorSets{};
    PFN_vkFreeDescriptorSets freeDescriptorSets{};
    PFN_vkUpdateDescriptorSets updateDescriptorSets{};
    PFN_vkCmdBindPipeline cmdBindPipeline{};
    PFN_vkCmdBindDescriptorSets cmdBindDescriptorSets{};
    PFN_vkCmdDispatch cmdDispatch{};
    PFN_vkCmdDispatchIndirect cmdDispatchIndirect{};
    PFN_vkCreateImage createImage{};
    PFN_vkDestroyImage destroyImage{};
    PFN_vkGetImageMemoryRequirements getImageMemoryRequirements{};
    PFN_vkBindImageMemory bindImageMemory{};
    PFN_vkCreateImageView createImageView{};
    PFN_vkDestroyImageView destroyImageView{};
    PFN_vkCreateSampler createSampler{};
    PFN_vkDestroySampler destroySampler{};
    PFN_vkCreateRenderPass createRenderPass{};
    PFN_vkDestroyRenderPass destroyRenderPass{};
    PFN_vkCreateFramebuffer createFramebuffer{};
    PFN_vkDestroyFramebuffer destroyFramebuffer{};
    PFN_vkCreateGraphicsPipelines createGraphicsPipelines{};
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier{};
    PFN_vkCmdCopyBufferToImage cmdCopyBufferToImage{};
    PFN_vkCmdCopyImageToBuffer cmdCopyImageToBuffer{};
    PFN_vkCmdCopyImage cmdCopyImage{};
    PFN_vkCmdBlitImage cmdBlitImage{};
    PFN_vkCmdBeginRenderPass cmdBeginRenderPass{};
    PFN_vkCmdEndRenderPass cmdEndRenderPass{};
    PFN_vkCmdClearAttachments cmdClearAttachments{};
    PFN_vkCmdBeginRendering cmdBeginRendering{};
    PFN_vkCmdEndRendering cmdEndRendering{};
    PFN_vkCmdSetViewport cmdSetViewport{};
    PFN_vkCmdSetScissor cmdSetScissor{};
    PFN_vkCmdSetStencilReference cmdSetStencilReference{};
    PFN_vkCmdBindVertexBuffers cmdBindVertexBuffers{};
    PFN_vkCmdBindIndexBuffer cmdBindIndexBuffer{};
    PFN_vkCmdDraw cmdDraw{};
    PFN_vkCmdDrawIndexed cmdDrawIndexed{};
    PFN_vkCmdDrawIndexedIndirect cmdDrawIndexedIndirect{};
    // Null unless the device enabled VK_KHR_draw_indirect_count.
    PFN_vkCmdDrawIndexedIndirectCount cmdDrawIndexedIndirectCount{};
    PFN_vkCmdPushConstants cmdPushConstants{};
    PFN_vkCreateQueryPool createQueryPool{};
    PFN_vkDestroyQueryPool destroyQueryPool{};
    PFN_vkCmdResetQueryPool cmdResetQueryPool{};
    PFN_vkCmdWriteTimestamp cmdWriteTimestamp{};
    PFN_vkGetQueryPoolResults getQueryPoolResults{};
    PFN_vkCreateSemaphore createSemaphore{};
    PFN_vkDestroySemaphore destroySemaphore{};
    // Null unless the instance enabled VK_KHR_surface.
    PFN_vkDestroySurfaceKHR destroySurface{};
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR getPhysicalDeviceSurfaceSupport{};
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR getPhysicalDeviceSurfaceCapabilities{};
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR getPhysicalDeviceSurfaceFormats{};
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR getPhysicalDeviceSurfacePresentModes{};
    // The constructor of each of `surfaceSystems`, meaningful only where the instance enabled its extension: the loader
    // may return a function for one it did not. Their types need the platforms' headers, which only
    // createPlatformSurface includes.
    std::array<PFN_vkVoidFunction, surfaceSystems.size()> createPlatformSurface{};
    // Null unless the device enabled VK_KHR_swapchain.
    PFN_vkCreateSwapchainKHR createSwapchain{};
    PFN_vkDestroySwapchainKHR destroySwapchain{};
    PFN_vkGetSwapchainImagesKHR getSwapchainImages{};
    PFN_vkAcquireNextImageKHR acquireNextImage{};
    PFN_vkQueuePresentKHR queuePresent{};
};

Driver &driver();

// Creates a surface for the window `descriptor` names (an HWND on Windows, a CAMetalLayer on Apple platforms, an X11 or
// Wayland window on Linux) with the extension of its window system. Returns VERNON_HAL_UNSUPPORTED for a window system
// not among `enabled`, VERNON_HAL_INVALID_ARGUMENT for a missing handle and VERNON_HAL_INTERNAL_ERROR when the driver
// fails, with `error` saying why.
VernonHalStatus createPlatformSurface(VkInstance instance, const SurfaceSystemSet &enabled,
                                      const VernonHalSurfaceDescriptor &descriptor, VkSurfaceKHR &surface,
                                      std::string &error);

} // namespace vernon::hal::vulkan

#endif
