#ifndef MLIR_DIALECT_VERNON_TRANSFORMS_VERNONPROMOTELOCALTENSORS_H
#define MLIR_DIALECT_VERNON_TRANSFORMS_VERNONPROMOTELOCALTENSORS_H

#include <memory>

namespace mlir {
class Pass;

namespace vernon {

/// Holds each dynamically indexed local Tensor Value in one per-invocation private array and expands every other
/// `tensor.insert` into register form (specs/compiler/local_value_lowering.md). `useSpirv` selects `Function` storage
/// class SPIR-V variables instead of LLVM allocas.
std::unique_ptr<Pass> createVernonPromoteLocalTensorsPass(bool useSpirv = false);
void registerVernonPromoteLocalTensorsPass();

} // namespace vernon
} // namespace mlir

#endif
