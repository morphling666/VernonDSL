#include "glfw_context_owner.h"

#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>

#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

namespace vernon::host {

void *GlfwWindowOwner::metalLayer() noexcept {
    NSView *view = [glfwGetCocoaWindow(static_cast<GLFWwindow *>(window_)) contentView];
    if (![view.layer isKindOfClass:[CAMetalLayer class]]) {
        // A layer-hosting view: the layer is set before the view wants one, and AppKit keeps its bounds those of the
        // view.
        [view setLayer:[CAMetalLayer layer]];
        [view setWantsLayer:YES];
    }
    return (__bridge void *)view.layer;
}

} // namespace vernon::host
