//===- Vernon.h - Vernon dialect ---------------------------------*- C++
//-*-===//
//
// Part of the Vernon DSL Project
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_VERNON_IR_VERNON_H_
#define MLIR_DIALECT_VERNON_IR_VERNON_H_

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <optional>

//===----------------------------------------------------------------------===//
// Vernon Dialect
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Vernon/IR/VernonDialect.h.inc"

//===----------------------------------------------------------------------===//
// Vernon Dialect Types
//===----------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/Vernon/IR/VernonTypes.h.inc"

namespace mlir::vernon {

/// Returns the zero-based vector index for an XYZW or RGBA component alias.
std::optional<unsigned> decodeSwizzleComponent(char component);

/// How `vernon.subgroup_reduce` combines; the U-prefixed reductions compare integers as unsigned.
enum class SubgroupReduction { Add, Min, Max, UMin, UMax };

/// The reduction a `kind` attribute names: add, min, max, umin, or umax.
std::optional<SubgroupReduction> parseSubgroupReduction(llvm::StringRef kind);

} // namespace mlir::vernon

//===----------------------------------------------------------------------===//
// Vernon Dialect Operations
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mlir/Dialect/Vernon/IR/VernonOps.h.inc"

namespace mlir::vernon {

/// The subgroup operations that exchange values among the invocations of a subgroup, so that all of them take part.
inline bool isSubgroupCollective(Operation *operation) {
    return isa<SubgroupReduceOp, SubgroupShuffleOp, SubgroupCountOp>(operation);
}

inline bool isSubgroupOperation(Operation *operation) {
    return isSubgroupCollective(operation) || isa<SubgroupSizeOp, SubgroupLaneOp>(operation);
}

} // namespace mlir::vernon

#endif // MLIR_DIALECT_VERNON_IR_VERNON_H_
