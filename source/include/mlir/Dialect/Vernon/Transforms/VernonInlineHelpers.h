#ifndef MLIR_DIALECT_VERNON_TRANSFORMS_VERNONLINEHELPERS_H
#define MLIR_DIALECT_VERNON_TRANSFORMS_VERNONLINEHELPERS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include <memory>

namespace mlir {
class Pass;

namespace vernon {

// Inlines every helper call and erases the helpers, leaving entries and Program graphs.
LogicalResult inlineVernonHelpers(ModuleOp module);

std::unique_ptr<Pass> createVernonInlineHelpersPass();
void registerVernonInlineHelpersPass();

} // namespace vernon
} // namespace mlir

#endif
