#ifndef MLIR_DIALECT_VERNON_TRANSFORMS_VERNONLOWERSYNCHRONIZATION_H_
#define MLIR_DIALECT_VERNON_TRANSFORMS_VERNONLOWERSYNCHRONIZATION_H_

#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/IR/Builders.h"

#include <memory>

namespace mlir {
class Pass;

namespace vernon {

// One step of a subgroup reduction, which the CPU and the CUDA lowering share.
Value combineSubgroupValues(OpBuilder &builder, Location location, SubgroupReduction reduction, Value left,
                            Value right);

std::unique_ptr<Pass> createVernonLowerCPUSynchronizationPass();
void registerVernonLowerCPUSynchronizationPass();
// `ballotOnlySubgroups` builds shuffle and min/max from ballot and add, the subgroup operations that SPIR-V to
// OpenGL GLSL translation supports.
std::unique_ptr<Pass> createVernonLowerGPUSynchronizationPass(bool spirv = false, bool ballotOnlySubgroups = false);
void registerVernonLowerGPUSynchronizationPass();

} // namespace vernon
} // namespace mlir

#endif
