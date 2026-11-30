#include "VernonSpirvMath.h"

#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/Vernon/Transforms/VernonToSpirv.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::vernon {

FailureOr<Value> lowerAtan2ToSpirv(Location location, Type resultType, Value y, Value x, OpBuilder &builder) {
    auto elementType = dyn_cast<FloatType>(getElementTypeOrSelf(resultType));
    if (!elementType)
        return failure();

    auto floatConstant = [&](double value) -> Value {
        Attribute attribute = builder.getFloatAttr(elementType, value);
        if (auto vectorType = dyn_cast<mlir::VectorType>(resultType))
            attribute = DenseElementsAttr::get(vectorType, cast<TypedAttr>(attribute));
        return spirv::ConstantOp::create(builder, location, resultType, cast<TypedAttr>(attribute));
    };
    Type integerElementType = builder.getIntegerType(elementType.getWidth());
    Type integerType = integerElementType;
    if (auto vectorType = dyn_cast<mlir::VectorType>(resultType))
        integerType = mlir::VectorType::get(vectorType.getShape(), integerElementType);
    auto integerConstant = [&](const APInt &value) -> Value {
        Attribute attribute = builder.getIntegerAttr(integerElementType, value);
        if (auto vectorType = dyn_cast<mlir::VectorType>(integerType))
            attribute = DenseElementsAttr::get(vectorType, cast<TypedAttr>(attribute));
        return spirv::ConstantOp::create(builder, location, integerType, cast<TypedAttr>(attribute));
    };
    auto signBit = [&](Value value) -> Value {
        Value bits = spirv::BitcastOp::create(builder, location, integerType, value);
        Value mask = integerConstant(APInt::getSignMask(elementType.getWidth()));
        Value zero = integerConstant(APInt::getZero(elementType.getWidth()));
        Value sign = spirv::BitwiseAndOp::create(builder, location, bits, mask);
        return spirv::INotEqualOp::create(builder, location, sign, zero);
    };

    Value zero = floatConstant(0.0);
    Value piOverFour = floatConstant(0.78539816339744830962);
    Value pi = floatConstant(3.14159265358979323846);
    Value yNegative = signBit(y);
    Value xNegative = signBit(x);
    Value absoluteY = spirv::GLFAbsOp::create(builder, location, resultType, y);
    Value absoluteX = spirv::GLFAbsOp::create(builder, location, resultType, x);
    Value ratio = spirv::FDivOp::create(builder, location, absoluteY, absoluteX);
    Value angle = spirv::GLAtanOp::create(builder, location, resultType, ratio);
    Value bothInfinite = spirv::LogicalAndOp::create(builder, location, spirv::IsInfOp::create(builder, location, y),
                                                     spirv::IsInfOp::create(builder, location, x));
    angle = spirv::SelectOp::create(builder, location, resultType, bothInfinite, piOverFour, angle);
    Value reflected = spirv::FSubOp::create(builder, location, pi, angle);
    angle = spirv::SelectOp::create(builder, location, resultType, xNegative, reflected, angle);
    Value negativeAngle = spirv::FSubOp::create(builder, location, zero, angle);
    angle = spirv::SelectOp::create(builder, location, resultType, yNegative, negativeAngle, angle);

    Value negativePi = spirv::FSubOp::create(builder, location, zero, pi);
    Value signedPi = spirv::SelectOp::create(builder, location, resultType, yNegative, negativePi, pi);
    Value zeroResult = spirv::SelectOp::create(builder, location, resultType, xNegative, signedPi, y);
    Value yIsZero = spirv::FOrdEqualOp::create(builder, location, y, zero);
    Value xIsNan = spirv::IsNanOp::create(builder, location, x);
    Value useZeroResult =
        spirv::LogicalAndOp::create(builder, location, yIsZero, spirv::LogicalNotOp::create(builder, location, xIsNan));
    return spirv::SelectOp::create(builder, location, resultType, useZeroResult, zeroResult, angle).getResult();
}

Value lowerRemFToSpirv(Location location, Value dividend, Value divisor, OpBuilder &builder) {
    // GLSL, HLSL and MSL define fmod through x - y * trunc(x / y). That is NaN for an infinite divisor, where C's fmod
    // returns a finite dividend unchanged, and Vulkan leaves an infinite dividend, a zero divisor and NaN operands
    // undefined, where C's fmod is NaN; MoltenVK returns a finite fmod(inf, y) on some Metal compilers. The operands
    // are classified by their magnitude bits because a driver's fast-math mode may fold float compares and OpIsInf.
    Type type = dividend.getType();
    auto elementType = cast<FloatType>(getElementTypeOrSelf(type));
    const llvm::fltSemantics &semantics = elementType.getFloatSemantics();
    const unsigned width = elementType.getWidth();
    Type integerElementType = builder.getIntegerType(width);
    Type integerType = integerElementType;
    if (auto vectorType = dyn_cast<mlir::VectorType>(type))
        integerType = mlir::VectorType::get(vectorType.getShape(), integerElementType);
    auto constant = [&](Type constantType, Attribute attribute) -> Value {
        if (auto vectorType = dyn_cast<mlir::VectorType>(constantType))
            attribute = DenseElementsAttr::get(vectorType, cast<TypedAttr>(attribute));
        return spirv::ConstantOp::create(builder, location, constantType, cast<TypedAttr>(attribute));
    };
    auto integerConstant = [&](const APInt &value) {
        return constant(integerType, builder.getIntegerAttr(integerElementType, value));
    };
    auto magnitude = [&](Value value) -> Value {
        Value bits = spirv::BitcastOp::create(builder, location, integerType, value);
        return spirv::BitwiseAndOp::create(builder, location, bits, integerConstant(APInt::getSignedMaxValue(width)));
    };
    Value infinity = integerConstant(APFloat::getInf(semantics).bitcastToAPInt());
    Value dividendMagnitude = magnitude(dividend);
    Value divisorMagnitude = magnitude(divisor);
    Value remainder = spirv::FRemOp::create(builder, location, dividend, divisor);
    Value divisorInfinite = spirv::IEqualOp::create(builder, location, divisorMagnitude, infinity);
    remainder = spirv::SelectOp::create(builder, location, type, divisorInfinite, dividend, remainder);
    Value dividendNotFinite = spirv::UGreaterThanEqualOp::create(builder, location, dividendMagnitude, infinity);
    Value divisorNan = spirv::UGreaterThanOp::create(builder, location, divisorMagnitude, infinity);
    Value divisorZero =
        spirv::IEqualOp::create(builder, location, divisorMagnitude, integerConstant(APInt::getZero(width)));
    Value undefined = spirv::LogicalOrOp::create(
        builder, location, dividendNotFinite, spirv::LogicalOrOp::create(builder, location, divisorNan, divisorZero));
    Value nan = constant(type, builder.getFloatAttr(elementType, APFloat::getQNaN(semantics)));
    return spirv::SelectOp::create(builder, location, type, undefined, nan, remainder).getResult();
}

FailureOr<Value> lowerTruncToSpirv(Location location, Type resultType, Value value, OpBuilder &builder) {
    // The MLIR SPIR-V dialect has no GLSL.std.450 Trunc. floor(|x|) is exact, and the sign bit restored from x keeps
    // trunc(-0.5) == -0.0.
    auto elementType = dyn_cast<FloatType>(getElementTypeOrSelf(resultType));
    if (!elementType)
        return failure();
    Type integerElementType = builder.getIntegerType(elementType.getWidth());
    Type integerType = integerElementType;
    Attribute mask = builder.getIntegerAttr(integerElementType, APInt::getSignMask(elementType.getWidth()));
    if (auto vectorType = dyn_cast<mlir::VectorType>(resultType)) {
        integerType = mlir::VectorType::get(vectorType.getShape(), integerElementType);
        mask = DenseElementsAttr::get(cast<mlir::VectorType>(integerType), cast<TypedAttr>(mask));
    }
    Value magnitude = spirv::GLFloorOp::create(builder, location, resultType,
                                               spirv::GLFAbsOp::create(builder, location, resultType, value));
    Value sign =
        spirv::BitwiseAndOp::create(builder, location, spirv::BitcastOp::create(builder, location, integerType, value),
                                    spirv::ConstantOp::create(builder, location, integerType, cast<TypedAttr>(mask)));
    Value bits = spirv::BitwiseOrOp::create(builder, location,
                                            spirv::BitcastOp::create(builder, location, integerType, magnitude), sign);
    return spirv::BitcastOp::create(builder, location, resultType, bits).getResult();
}

Value lowerIsFiniteToSpirv(Location location, Value value, OpBuilder &builder) {
    // OpIsFinite needs the Kernel capability, which Vulkan does not have.
    Value special = spirv::LogicalOrOp::create(builder, location, spirv::IsNanOp::create(builder, location, value),
                                               spirv::IsInfOp::create(builder, location, value));
    return spirv::LogicalNotOp::create(builder, location, special);
}

namespace {

struct ExpandSpirvAsinPass : public PassWrapper<ExpandSpirvAsinPass, OperationPass<spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandSpirvAsinPass)

    void runOnOperation() override {
        SmallVector<spirv::GLAsinOp> asins;
        getOperation().walk([&](spirv::GLAsinOp asin) { asins.push_back(asin); });
        for (spirv::GLAsinOp asin : asins) {
            OpBuilder builder(asin);
            const Location location = asin.getLoc();
            const Type type = asin->getResult(0).getType();
            const Value x = asin->getOperand(0);
            // (1 - x) * (1 + x) rather than 1 - x * x: 1 - x is exact for |x| in [0.5, 1], where 1 - x * x cancels.
            const Value one = spirv::ConstantOp::getOne(type, location, builder);
            const Value radicand =
                spirv::FMulOp::create(builder, location, spirv::FSubOp::create(builder, location, one, x),
                                      spirv::FAddOp::create(builder, location, one, x));
            const Value root = spirv::GLSqrtOp::create(builder, location, type, radicand);
            FailureOr<Value> angle = lowerAtan2ToSpirv(location, type, x, root, builder);
            if (failed(angle)) {
                asin.emitError("cannot expand GLSL.std.450 Asin of this type");
                return signalPassFailure();
            }
            asin->replaceAllUsesWith(ValueRange{*angle});
            asin->erase();
        }
    }
};

} // namespace

std::unique_ptr<Pass> createVernonExpandSpirvAsinPass() { return std::make_unique<ExpandSpirvAsinPass>(); }

} // namespace mlir::vernon
