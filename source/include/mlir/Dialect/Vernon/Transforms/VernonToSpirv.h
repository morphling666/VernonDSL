#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir::vernon {

enum class SpirvInterfaceAbi {
    Vulkan,
    // Inline uniforms share the Vulkan push-constant block, which SPIRV-Cross emits as the root-constant cbuffer.
    DirectX,
    // Inline uniforms stay loose UniformConstant variables, which OpenGL and Metal bind natively.
    NativeUniforms,
};

std::unique_ptr<Pass> createVernonToSPIRVPass(SpirvInterfaceAbi abi = SpirvInterfaceAbi::Vulkan);

// Rewrites GLSL.std.450 Asin in a spirv.module as atan2(x, sqrt((1 - x) * (1 + x))), the formula Vulkan derives
// Asin's precision from. GLSL leaves the precision of asin undefined, and Mesa's is a polynomial whose absolute error
// reaches 3.9e-4, about 6000 ULP for small results, so OpenGL targets run this before SPIRV-Cross emits GLSL.
std::unique_ptr<Pass> createVernonExpandSpirvAsinPass();

void registerVernonToSPIRVPass();

} // namespace mlir::vernon
