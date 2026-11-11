#include "mlir/Dialect/Vernon/Transforms/VernonSpecializeKernelConstants.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/Dialect/Vernon/IR/VernonAttrs.h"
#include "mlir/Dialect/Vernon/IR/VernonValueAbi.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::vernon {
namespace {

using Leaf = KernelHostConstantLeaf;

bool isResourceType(Type type) { return isa<TensorViewType, TextureType, SamplerType>(type); }

// Signless integers carry no signedness; the host already range-checked the leaf against its logical dtype, so the
// bits only have to fit.
LogicalResult fitsInteger(IntegerType type, int64_t value) {
    const unsigned width = type.getWidth();
    if (width == 1)
        return success(value == 0 || value == 1);
    if (type.isUnsigned()) {
        if (value < 0)
            return failure();
        return success(APInt(64, static_cast<uint64_t>(value)).isIntN(width));
    }
    const bool fitsSigned = APInt(64, value, /*isSigned=*/true).isSignedIntN(width);
    if (type.isSigned() || value < 0)
        return success(fitsSigned);
    return success(fitsSigned || APInt(64, static_cast<uint64_t>(value)).isIntN(width));
}

class ConstantBuilder {
public:
    ConstantBuilder(OpBuilder &builder, Location location, ModuleOp module, const KernelHostConstant &constant)
        : builder_(builder), location_(location), module_(module), constant_(constant) {}

    FailureOr<Value> build(Type type) {
        FailureOr<Value> value = assemble(type);
        if (failed(value))
            return failure();
        if (next_ != constant_.leaves.size())
            return error() << "has " << constant_.leaves.size() << " scalars but kernel argument type " << type
                           << " takes " << next_;
        return value;
    }

private:
    InFlightDiagnostic error() { return emitError(location_) << "host constant '" << constant_.name << "' "; }

    FailureOr<Attribute> scalar(Type type) {
        if (next_ >= constant_.leaves.size())
            return error() << "has too few scalars for kernel argument type " << type;
        const Leaf &leaf = constant_.leaves[next_++];
        if (auto integerType = dyn_cast<IntegerType>(type)) {
            int64_t value = leaf.integer;
            if (leaf.kind == Leaf::Kind::Boolean) {
                if (integerType.getWidth() != 1)
                    return error() << "is a boolean where kernel argument type is " << type;
                value = leaf.boolean ? 1 : 0;
            } else if (leaf.kind != Leaf::Kind::Integer) {
                return error() << "is not an integer for kernel argument type " << type;
            }
            if (failed(fitsInteger(integerType, value)))
                return error() << "does not fit kernel argument type " << type;
            return Attribute(IntegerAttr::get(integerType, value));
        }
        if (auto floatType = dyn_cast<FloatType>(type)) {
            if (leaf.kind != Leaf::Kind::Float)
                return error() << "is not a float for kernel argument type " << type;
            return Attribute(FloatAttr::get(floatType, leaf.floating));
        }
        return error() << "cannot specialize kernel argument type " << type;
    }

    FailureOr<Value> assemble(Type type) {
        if (isa<IntegerType, FloatType>(type)) {
            FailureOr<Attribute> attribute = scalar(type);
            if (failed(attribute))
                return failure();
            return arith::ConstantOp::create(builder_, location_, cast<TypedAttr>(*attribute)).getResult();
        }
        if (auto shaped = dyn_cast<ShapedType>(type); shaped && isa<RankedTensorType, VectorType>(type)) {
            if (!shaped.hasStaticShape() || !isa<IntegerType, FloatType>(shaped.getElementType()))
                return error() << "cannot specialize kernel argument type " << type;
            SmallVector<Attribute> elements;
            elements.reserve(shaped.getNumElements());
            for (int64_t index = 0; index < shaped.getNumElements(); ++index) {
                FailureOr<Attribute> element = scalar(shaped.getElementType());
                if (failed(element))
                    return failure();
                elements.push_back(*element);
            }
            return arith::ConstantOp::create(builder_, location_, DenseElementsAttr::get(shaped, elements)).getResult();
        }
        if (auto structure = dyn_cast<StructType>(type)) {
            auto fields = resolveStructFields(structure, module_);
            if (failed(fields))
                return error() << "has no declaration for kernel argument struct " << type;
            SmallVector<Value> members;
            for (Type field : fields->second) {
                FailureOr<Value> member = assemble(field);
                if (failed(member))
                    return failure();
                members.push_back(*member);
            }
            return StructCreateOp::create(builder_, location_, type, members, structure.getName()).getResult();
        }
        if (auto tuple = dyn_cast<TupleType>(type)) {
            SmallVector<Value> members;
            for (Type element : tuple.getTypes()) {
                FailureOr<Value> member = assemble(element);
                if (failed(member))
                    return failure();
                members.push_back(*member);
            }
            return TupleCreateOp::create(builder_, location_, tuple, members).getResult();
        }
        return error() << "cannot specialize kernel argument type " << type;
    }

    OpBuilder &builder_;
    Location location_;
    ModuleOp module_;
    const KernelHostConstant &constant_;
    size_t next_ = 0;
};

} // namespace

LogicalResult specializeKernelHostConstants(func::FuncOp entry, ArrayRef<KernelHostConstant> constants) {
    if (constants.empty())
        return success();
    if (entry.isExternal() || !llvm::hasSingleElement(entry.getBody()))
        return entry.emitError("kernel host-constant specialization requires a defined single-block function");

    llvm::StringMap<unsigned> argumentsByName;
    for (BlockArgument argument : entry.getArguments()) {
        if (entry.getArgAttr(argument.getArgNumber(), kBuiltinAttrName))
            continue;
        auto sourceName = entry.getArgAttrOfType<StringAttr>(argument.getArgNumber(), "vernon.source_name");
        if (!sourceName || sourceName.getValue().empty())
            continue;
        if (!argumentsByName.try_emplace(sourceName.getValue(), argument.getArgNumber()).second)
            return entry.emitError() << "kernel argument source name '" << sourceName.getValue() << "' is not unique";
    }

    llvm::BitVector erase(entry.getNumArguments(), false);
    mlir::Block &block = entry.getBody().front();
    OpBuilder builder(&block, block.begin());
    auto module = entry->getParentOfType<ModuleOp>();
    for (const KernelHostConstant &constant : constants) {
        if (constant.name.empty())
            return entry.emitError("kernel host constant has an empty name");
        auto found = argumentsByName.find(constant.name);
        if (found == argumentsByName.end())
            return entry.emitError() << "kernel has no argument to specialize for host constant '" << constant.name
                                     << "'";
        const unsigned index = found->second;
        if (erase.test(index))
            return entry.emitError() << "host constant '" << constant.name << "' is specified more than once";
        Type type = entry.getArgument(index).getType();
        if (isResourceType(type))
            return entry.emitError() << "host constant '" << constant.name << "' cannot specialize a resource argument";
        FailureOr<Value> materialized = ConstantBuilder(builder, entry.getLoc(), module, constant).build(type);
        if (failed(materialized))
            return failure();
        entry.getArgument(index).replaceAllUsesWith(*materialized);
        erase.set(index);
    }
    if (erase.any() && failed(entry.eraseArguments(erase)))
        return entry.emitError("failed to erase specialized kernel host constants");
    return success();
}

} // namespace mlir::vernon
