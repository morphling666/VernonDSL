#ifndef MLIR_DIALECT_VERNON_TRANSFORMS_VERNONVALIDATION_H_
#define MLIR_DIALECT_VERNON_TRANSFORMS_VERNONVALIDATION_H_

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <limits>

namespace mlir::vernon {

std::unique_ptr<Pass> createVernonValidatePass();
void registerVernonValidatePass();

/// The workgroup storage an entry allocates, summed in walk order. An allocation without a physical storage plan, or
/// one that would take the sum past `limit`, is listed rather than counted.
struct WorkgroupStorageUse {
    uint64_t bytes{};
    llvm::SmallVector<Operation *> unplanned;
    llvm::SmallVector<Operation *> overLimit;
};
WorkgroupStorageUse measureWorkgroupStorage(func::FuncOp entry, ModuleOp module,
                                            uint64_t limit = std::numeric_limits<uint64_t>::max());

} // namespace mlir::vernon

#endif // MLIR_DIALECT_VERNON_TRANSFORMS_VERNONVALIDATION_H_
