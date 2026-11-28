#ifndef MLIR_DIALECT_VERNON_TRANSFORMS_VERNONINLINEHELPERS_H
#define MLIR_DIALECT_VERNON_TRANSFORMS_VERNONINLINEHELPERS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include <memory>

namespace mlir {
class Pass;

namespace vernon {

// Which helpers called from more than one site stay functions. Only a helper whose every operation and every type
// crossing its signature the call-aware lowerings handle can stay; differentiated modules and Program graphs keep
// none, since their passes read one function's body.
enum class KeptHelpers {
    None,
    Shared,
    // Shared helpers only entries call; whatever they call is inlined into them.
    EntryCalled,
};

// Inlines helper calls and erases the helpers no call names, leaving entries, Program graphs and the kept helpers.
LogicalResult inlineVernonHelpers(ModuleOp module, KeptHelpers keptHelpers = KeptHelpers::None);

std::unique_ptr<Pass> createVernonInlineHelpersPass(KeptHelpers keptHelpers = KeptHelpers::None);
void registerVernonInlineHelpersPass();

} // namespace vernon
} // namespace mlir

#endif
