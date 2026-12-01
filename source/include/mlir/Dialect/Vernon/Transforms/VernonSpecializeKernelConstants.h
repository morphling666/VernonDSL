#ifndef MLIR_DIALECT_VERNON_TRANSFORMS_VERNONSPECIALIZEKERNELCONSTANTS_H
#define MLIR_DIALECT_VERNON_TRANSFORMS_VERNONSPECIALIZEKERNELCONSTANTS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::vernon {

/// One scalar of a host constant, in the order `value_leaves` lists a Value's leaves: Struct fields in declaration
/// order, Tuple elements in order, and Tensor, Vector and Matrix elements row-major.
struct KernelHostConstantLeaf {
    enum class Kind { Integer, Float, Boolean };

    Kind kind = Kind::Integer;
    int64_t integer = 0;
    double floating = 0.0;
    bool boolean = false;
};

/// A host-static kernel parameter captured on a Program compute node: the scalars of the canonical host Value, which
/// the kernel argument's type assembles.
struct KernelHostConstant {
    std::string name;
    std::vector<KernelHostConstantLeaf> leaves;
};

/// Replaces matching entry arguments with constants built from their leaves and erases them: `arith.constant` for a
/// scalar or a scalar Tensor, Vector or Matrix, and `vernon.struct_create` / `vernon.tuple_create` over their members.
/// Resources, builtins, and Tensors of aggregates cannot be specialized.
LogicalResult specializeKernelHostConstants(func::FuncOp entry, ArrayRef<KernelHostConstant> constants);

} // namespace mlir::vernon

#endif
