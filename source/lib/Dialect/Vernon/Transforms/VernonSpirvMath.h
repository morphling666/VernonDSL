#pragma once

#include "mlir/IR/Builders.h"

namespace mlir::vernon {

FailureOr<Value> lowerAtan2ToSpirv(Location location, Type resultType, Value y, Value x, OpBuilder &builder);
Value lowerRemFToSpirv(Location location, Value dividend, Value divisor, OpBuilder &builder);
FailureOr<Value> lowerTruncToSpirv(Location location, Type resultType, Value value, OpBuilder &builder);
Value lowerIsFiniteToSpirv(Location location, Value value, OpBuilder &builder);

} // namespace mlir::vernon
