#include "glfw_context_owner.h"

#include <GLFW/glfw3.h>
#if defined(_WIN32)
#define GLFW_EXPOSE_NATIVE_WIN32
#endif
#if defined(VERNON_GLFW_X11)
#define GLFW_EXPOSE_NATIVE_X11
#endif
#if defined(VERNON_GLFW_WAYLAND)
#define GLFW_EXPOSE_NATIVE_WAYLAND
#endif
#if defined(_WIN32) || defined(VERNON_GLFW_X11) || defined(VERNON_GLFW_WAYLAND)
#include <GLFW/glfw3native.h>
#endif

#include <climits>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>

namespace vernon::host {
namespace {

std::mutex glfwMutex;
size_t glfwOwnerCount = 0;

std::string glfwError(const char *fallback) {
    const char *description = nullptr;
    glfwGetError(&description);
    return description ? description : fallback;
}

} // namespace

GlfwContextOwner::GlfwContextOwner(GlfwContextApi api, uint16_t major, uint16_t minor, uint32_t windowWidth,
                                   uint32_t windowHeight)
    : major_(major), minor_(minor) {
    if (major < 2)
        throw std::invalid_argument("invalid OpenGL context version");
    if (!windowWidth || !windowHeight || windowWidth > INT_MAX || windowHeight > INT_MAX)
        throw std::invalid_argument("invalid OpenGL context window size");

    std::lock_guard<std::mutex> lock(glfwMutex);
    if (glfwOwnerCount == 0 && glfwInit() != GLFW_TRUE)
        throw std::runtime_error(glfwError("GLFW initialization failed"));

    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CLIENT_API, api == GlfwContextApi::OpenGLES ? GLFW_OPENGL_ES_API : GLFW_OPENGL_API);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, major);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, minor);
    if (api == GlfwContextApi::OpenGL && major >= 3)
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#if defined(__APPLE__)
    if (api == GlfwContextApi::OpenGL && major >= 3)
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    GLFWwindow *window =
        glfwCreateWindow(static_cast<int>(windowWidth), static_cast<int>(windowHeight), "VernonDSL", nullptr, nullptr);
    if (!window) {
        const std::string error = glfwError("GLFW context creation failed");
        if (glfwOwnerCount == 0)
            glfwTerminate();
        throw std::runtime_error(error);
    }
    window_ = window;
    ++glfwOwnerCount;
    glfwMakeContextCurrent(window);
}

GlfwContextOwner::~GlfwContextOwner() {
    if (!window_)
        return;
    std::lock_guard<std::mutex> lock(glfwMutex);
    auto *window = static_cast<GLFWwindow *>(window_);
    if (glfwGetCurrentContext() == window)
        glfwMakeContextCurrent(nullptr);
    glfwDestroyWindow(window);
    if (--glfwOwnerCount == 0)
        glfwTerminate();
}

VernonOpenGLContextCallbacks GlfwContextOwner::callbacks() noexcept {
    VernonOpenGLContextCallbacks result{};
    result.struct_size = sizeof(result);
    result.user_data = this;
    result.make_current = &makeCurrent;
    result.get_proc_address = &getProcAddress;
    result.api_version_major = major_;
    result.api_version_minor = minor_;
    return result;
}

VernonOpenGLSurfaceCallbacks GlfwContextOwner::surfaceCallbacks() noexcept {
    VernonOpenGLSurfaceCallbacks result{};
    result.struct_size = sizeof(result);
    result.user_data = this;
    result.make_current = &makeCurrent;
    result.swap_interval = &swapInterval;
    result.swap_buffers = &swapBuffers;
    result.drawable_size = &drawableSize;
    return result;
}

void GlfwContextOwner::makeCurrent(void *userData) {
    auto *owner = static_cast<GlfwContextOwner *>(userData);
    glfwMakeContextCurrent(static_cast<GLFWwindow *>(owner->window_));
}

void *GlfwContextOwner::getProcAddress(void *, const char *name) {
    return reinterpret_cast<void *>(glfwGetProcAddress(name));
}

void GlfwContextOwner::swapInterval(void *, int32_t interval) { glfwSwapInterval(interval); }

void GlfwContextOwner::swapBuffers(void *userData) {
    glfwSwapBuffers(static_cast<GLFWwindow *>(static_cast<GlfwContextOwner *>(userData)->window_));
}

void GlfwContextOwner::drawableSize(void *userData, uint32_t *width, uint32_t *height) {
    int framebufferWidth = 0;
    int framebufferHeight = 0;
    glfwGetFramebufferSize(static_cast<GLFWwindow *>(static_cast<GlfwContextOwner *>(userData)->window_),
                           &framebufferWidth, &framebufferHeight);
    *width = static_cast<uint32_t>(framebufferWidth);
    *height = static_cast<uint32_t>(framebufferHeight);
}

GlfwWindowOwner::GlfwWindowOwner(uint32_t width, uint32_t height) {
    if (!width || !height || width > INT_MAX || height > INT_MAX)
        throw std::invalid_argument("invalid window size");
    std::lock_guard<std::mutex> lock(glfwMutex);
    if (glfwOwnerCount == 0 && glfwInit() != GLFW_TRUE)
        throw std::runtime_error(glfwError("GLFW initialization failed"));
    glfwDefaultWindowHints();
#if defined(__linux__)
    // X11 and Wayland compositors release no presented buffer of an unmapped window, so a second FIFO present to a
    // hidden window blocks inside vkQueuePresentKHR forever.
    glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);
#else
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
#endif
    glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    // The framebuffer measures the window in points, the units of `resize`.
    glfwWindowHint(GLFW_COCOA_RETINA_FRAMEBUFFER, GLFW_FALSE);
    GLFWwindow *window =
        glfwCreateWindow(static_cast<int>(width), static_cast<int>(height), "VernonDSL", nullptr, nullptr);
    glfwDefaultWindowHints();
    if (!window) {
        const std::string error = glfwError("GLFW window creation failed");
        if (glfwOwnerCount == 0)
            glfwTerminate();
        throw std::runtime_error(error);
    }
    window_ = window;
    ++glfwOwnerCount;
}

GlfwWindowOwner::~GlfwWindowOwner() {
    std::lock_guard<std::mutex> lock(glfwMutex);
    glfwDestroyWindow(static_cast<GLFWwindow *>(window_));
    if (--glfwOwnerCount == 0)
        glfwTerminate();
}

void *GlfwWindowOwner::win32Window() const noexcept {
#if defined(_WIN32)
    return glfwGetWin32Window(static_cast<GLFWwindow *>(window_));
#else
    return nullptr;
#endif
}

#if !defined(__APPLE__)
void *GlfwWindowOwner::metalLayer() noexcept { return nullptr; }
#endif

bool GlfwWindowOwner::describeSurface(VernonHalSurfaceDescriptor &descriptor) noexcept {
    auto *window = static_cast<GLFWwindow *>(window_);
    (void)window;
#if defined(VERNON_GLFW_X11)
    if (glfwGetPlatform() == GLFW_PLATFORM_X11) {
        descriptor.window_system = VERNON_HAL_WINDOW_SYSTEM_XLIB;
        descriptor.native.xlib.display = glfwGetX11Display();
        descriptor.native.xlib.window = glfwGetX11Window(window);
        return true;
    }
#endif
#if defined(VERNON_GLFW_WAYLAND)
    if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND) {
        descriptor.window_system = VERNON_HAL_WINDOW_SYSTEM_WAYLAND;
        descriptor.native.wayland.display = glfwGetWaylandDisplay();
        descriptor.native.wayland.surface = glfwGetWaylandWindow(window);
        return true;
    }
#endif
    if (void *hwnd = win32Window()) {
        descriptor.window_system = VERNON_HAL_WINDOW_SYSTEM_DEFAULT;
        descriptor.native.win32_window = hwnd;
        return true;
    }
    if (void *layer = metalLayer()) {
        descriptor.window_system = VERNON_HAL_WINDOW_SYSTEM_DEFAULT;
        descriptor.native.metal_layer = layer;
        return true;
    }
    return false;
}

void GlfwWindowOwner::resize(uint32_t width, uint32_t height) {
    auto *window = static_cast<GLFWwindow *>(window_);
    glfwSetWindowSize(window, static_cast<int>(width), static_cast<int>(height));
    for (int attempt = 0; attempt < 100; ++attempt) {
        int current = 0;
        int currentHeight = 0;
        glfwGetFramebufferSize(window, &current, &currentHeight);
        if (current == static_cast<int>(width) && currentHeight == static_cast<int>(height))
            return;
        // An X server applies the resize asynchronously; polling alone can give up before it does.
        glfwWaitEventsTimeout(0.01);
    }
}

} // namespace vernon::host
