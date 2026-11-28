#include "mlir/Dialect/Vernon/Transforms/VernonToGPU.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/Dialect/Vernon/IR/VernonAttrs.h"
#include "mlir/Dialect/Vernon/IR/VernonMetadataAbi.h"
#include "mlir/Dialect/Vernon/Transforms/VernonAggregateStorage.h"
#include "mlir/Dialect/Vernon/Transforms/VernonConvertGPUToSPIRV.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerAccumulation.h"
#include "mlir/Dialect/Vernon/Transforms/VernonStorageProjection.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"

#include <limits>

namespace mlir::vernon {
namespace {

LogicalResult publishWorkgroupReduction(ReduceSumOp reduce, OpBuilder &builder, Value storage, ValueRange indices,
                                        Value reduced) {
    Value zero = arith::ConstantIndexOp::create(builder, reduce.getLoc(), 0);
    Value leader;
    for (gpu::Dimension dimension : {gpu::Dimension::x, gpu::Dimension::y, gpu::Dimension::z}) {
        Value thread = gpu::ThreadIdOp::create(builder, reduce.getLoc(), dimension);
        Value component = arith::CmpIOp::create(builder, reduce.getLoc(), arith::CmpIPredicate::eq, thread, zero);
        leader = leader ? arith::AndIOp::create(builder, reduce.getLoc(), leader, component).getResult() : component;
    }
    scf::IfOp publish = scf::IfOp::create(builder, reduce.getLoc(), leader, false);
    OpBuilder publishBuilder(publish.getThenRegion().front().getTerminator());
    OperationState state(reduce.getLoc(), AtomicOp::getOperationName());
    state.addOperands(storage);
    state.addOperands(indices);
    state.addOperands(reduced);
    state.addTypes(reduced.getType());
    state.addAttribute("atomic_kind", publishBuilder.getStringAttr("add"));
    state.addAttribute("ordering", publishBuilder.getStringAttr("relaxed"));
    if (Attribute implementation = reduce->getAttr(kAtomicImplementationAttrName))
        state.addAttribute(kAtomicImplementationAttrName, implementation);
    publishBuilder.create(state);
    return success();
}

// Reduces a floating scalar, a static Tensor of them, or a Tuple of either one scalar at a time, so a Value
// gradient of any derivative type takes the same workgroup tree a scalar does.
FailureOr<Value> reduceScalars(OpBuilder &builder, Location location, Value value,
                               llvm::function_ref<FailureOr<Value>(Value)> reduceScalar) {
    Type type = value.getType();
    if (isa<FloatType>(type))
        return reduceScalar(value);
    if (auto tensor = dyn_cast<RankedTensorType>(type); tensor && tensor.hasStaticShape()) {
        SmallVector<Value> elements;
        for (int64_t linear = 0; linear < tensor.getNumElements(); ++linear) {
            SmallVector<Value> indices(tensor.getRank());
            int64_t remainder = linear;
            for (int64_t axis = tensor.getRank() - 1; axis >= 0; --axis) {
                indices[axis] = arith::ConstantIndexOp::create(builder, location, remainder % tensor.getDimSize(axis));
                remainder /= tensor.getDimSize(axis);
            }
            Value element = tensor::ExtractOp::create(builder, location, value, indices);
            FailureOr<Value> reduced = reduceScalars(builder, location, element, reduceScalar);
            if (failed(reduced))
                return failure();
            elements.push_back(*reduced);
        }
        return tensor::FromElementsOp::create(builder, location, tensor, elements).getResult();
    }
    if (auto tuple = dyn_cast<TupleType>(type)) {
        SmallVector<Value> members;
        for (auto [index, memberType] : llvm::enumerate(tuple.getTypes())) {
            OperationState get(location, TupleGetOp::getOperationName());
            get.addOperands(value);
            get.addTypes(memberType);
            get.addAttribute("index", builder.getI64IntegerAttr(static_cast<int64_t>(index)));
            FailureOr<Value> reduced =
                reduceScalars(builder, location, builder.create(get)->getResult(0), reduceScalar);
            if (failed(reduced))
                return failure();
            members.push_back(*reduced);
        }
        OperationState create(location, TupleCreateOp::getOperationName());
        create.addOperands(members);
        create.addTypes(tuple);
        return builder.create(create)->getResult(0);
    }
    return failure();
}

LogicalResult lowerWorkgroupReduction(ReduceSumOp reduce, OpBuilder &builder, IRMapping &mapping,
                                      bool useSpirvWorkgroupReduction) {
    auto strategy = reduce->getAttrOfType<StringAttr>(kAccumulationStrategyAttrName);
    if (!strategy || strategy.getValue() != kWorkgroupReductionAccumulationStrategy)
        return failure();
    Value value = mapping.lookupOrNull(reduce.getValue());
    Value storage = mapping.lookupOrNull(reduce.getStorage());
    SmallVector<Value> indices;
    for (Value index : reduce.getIndices()) {
        Value mapped = mapping.lookupOrNull(index);
        if (!mapped)
            return reduce.emitError("workgroup reduction index is not mapped");
        indices.push_back(mapped);
    }
    if (!value || !storage)
        return reduce.emitError("workgroup reduction operands are not mapped");
    const Location location = reduce.getLoc();
    if (!useSpirvWorkgroupReduction) {
        auto add = gpu::AllReduceOperationAttr::get(builder.getContext(), gpu::AllReduceOperation::ADD);
        FailureOr<Value> reduced = reduceScalars(builder, location, value, [&](Value scalar) -> FailureOr<Value> {
            return gpu::AllReduceOp::create(builder, location, scalar, add, /*uniform=*/true).getResult();
        });
        if (failed(reduced))
            return reduce.emitError("workgroup reduction requires floating-point scalars");
        return publishWorkgroupReduction(reduce, builder, storage, indices, *reduced);
    }

    auto kernel = dyn_cast<gpu::GPUFuncOp>(builder.getInsertionBlock()->getParentOp());
    DenseI32ArrayAttr workgroup = kernel ? kernel.getKnownBlockSizeAttr() : DenseI32ArrayAttr{};
    if (!kernel || !workgroup || workgroup.size() != 3)
        return reduce.emitError("workgroup reduction requires a statically sized GPU kernel");
    uint64_t laneCount = 1;
    for (int32_t extent : workgroup.asArrayRef()) {
        if (extent <= 0)
            return reduce.emitError("workgroup reduction requires positive workgroup dimensions");
        if (laneCount > std::numeric_limits<uint64_t>::max() / static_cast<uint32_t>(extent))
            return reduce.emitError("workgroup reduction lane count overflows");
        laneCount *= static_cast<uint32_t>(extent);
    }
    if (laneCount > std::numeric_limits<unsigned>::max())
        return reduce.emitError("workgroup reduction lane count exceeds the SPIR-V array limit");
    gpu::GPUModuleOp gpuModule = kernel->getParentOfType<gpu::GPUModuleOp>();
    if (!gpuModule)
        return reduce.emitError("workgroup reduction has no enclosing GPU module");
    Value threadX = gpu::ThreadIdOp::create(builder, location, gpu::Dimension::x);
    Value threadY = gpu::ThreadIdOp::create(builder, location, gpu::Dimension::y);
    Value threadZ = gpu::ThreadIdOp::create(builder, location, gpu::Dimension::z);
    Value linear = arith::AddIOp::create(
        builder, location, threadX,
        arith::MulIOp::create(
            builder, location,
            arith::AddIOp::create(
                builder, location, threadY,
                arith::MulIOp::create(builder, location, threadZ,
                                      arith::ConstantIndexOp::create(builder, location, workgroup.asArrayRef()[1]))),
            arith::ConstantIndexOp::create(builder, location, workgroup.asArrayRef()[0])));
    bool reducedBefore = false;
    const auto reduceScalar = [&](Value scalar) -> FailureOr<Value> {
        Type type = scalar.getType();
        const unsigned elementBytes = type.getIntOrFloatBitWidth() / 8;
        auto arrayType = spirv::ArrayType::get(type, static_cast<unsigned>(laneCount), elementBytes);
        auto pointerType = spirv::PointerType::get(arrayType, spirv::StorageClass::Workgroup);
        const std::string globalName =
            (Twine("__vernon_workgroup_reduce_") + kernel.getName() + "_f" + Twine(type.getIntOrFloatBitWidth())).str();
        spirv::GlobalVariableOp global;
        for (spirv::GlobalVariableOp candidate : gpuModule.getOps<spirv::GlobalVariableOp>())
            if (candidate.getSymName() == globalName) {
                global = candidate;
                break;
            }
        if (global && global.getType() != pointerType) {
            reduce.emitError("reused workgroup reduction scratch has an incompatible type");
            return failure();
        }
        if (!global) {
            OpBuilder globalBuilder(kernel);
            global = spirv::GlobalVariableOp::create(globalBuilder, location, pointerType, globalName,
                                                     FlatSymbolRefAttr(), IntegerAttr(), IntegerAttr(), IntegerAttr(),
                                                     StringAttr(), spirv::LinkageAttributesAttr());
        }
        Value buffer = spirv::AddressOfOp::create(builder, location, global);
        auto load = [&](OpBuilder &loadBuilder, Value index) -> Value {
            Value converted = arith::IndexCastUIOp::create(loadBuilder, location, loadBuilder.getI32Type(), index);
            Value pointer = spirv::AccessChainOp::create(loadBuilder, location, buffer, ValueRange{converted});
            return spirv::LoadOp::create(loadBuilder, location, pointer);
        };
        auto store = [&](OpBuilder &storeBuilder, Value stored, Value index) {
            Value converted = arith::IndexCastUIOp::create(storeBuilder, location, storeBuilder.getI32Type(), index);
            Value pointer = spirv::AccessChainOp::create(storeBuilder, location, buffer, ValueRange{converted});
            spirv::StoreOp::create(storeBuilder, location, pointer, stored);
        };
        // Every lane reads the previous scalar's sum from slot 0 before any lane overwrites the scratch.
        if (reducedBefore)
            gpu::BarrierOp::create(builder, location);
        reducedBefore = true;
        store(builder, scalar, linear);
        gpu::BarrierOp::create(builder, location);
        uint64_t span = 1;
        while (span < laneCount)
            span *= 2;
        for (uint64_t offset = span / 2; offset; offset /= 2) {
            Value offsetValue = arith::ConstantIndexOp::create(builder, location, offset);
            Value peer = arith::AddIOp::create(builder, location, linear, offsetValue);
            Value active = arith::AndIOp::create(
                builder, location,
                arith::CmpIOp::create(builder, location, arith::CmpIPredicate::ult, linear, offsetValue),
                arith::CmpIOp::create(builder, location, arith::CmpIPredicate::ult, peer,
                                      arith::ConstantIndexOp::create(builder, location, laneCount)));
            scf::IfOp accumulate = scf::IfOp::create(builder, location, active, false);
            OpBuilder accumulateBuilder(accumulate.getThenRegion().front().getTerminator());
            Value left = load(accumulateBuilder, linear);
            Value right = load(accumulateBuilder, peer);
            Value sum = arith::AddFOp::create(accumulateBuilder, location, left, right);
            store(accumulateBuilder, sum, linear);
            gpu::BarrierOp::create(builder, location);
        }
        return load(builder, arith::ConstantIndexOp::create(builder, location, 0));
    };
    FailureOr<Value> reduced = reduceScalars(builder, location, value, reduceScalar);
    if (failed(reduced))
        return reduce.emitError("workgroup reduction requires floating-point scalars");
    return publishWorkgroupReduction(reduce, builder, storage, indices, *reduced);
}

Type convertStorageLeaf(Type type, bool useSpirvStorage) {
    if (!useSpirvStorage)
        return MemRefType::get({ShapedType::kDynamic}, type);
    return MemRefType::get({ShapedType::kDynamic}, type, AffineMap(),
                           spirv::StorageClassAttr::get(type.getContext(), spirv::StorageClass::StorageBuffer));
}

bool isWordBufferScalar(Type type) {
    if (!type.isIntOrFloat())
        return false;
    const unsigned width = type.getIntOrFloatBitWidth();
    return width == 1 || width == 8 || width == 16 || width == 32 || width == 64;
}

// Struct, Tuple, and aggregate Tensor Values reach a GPU kernel as one buffer of 32-bit words holding their
// canonical bytes, so each scalar is extracted from the words that contain it. Canonical alignment equals scalar
// size, so a sub-word scalar (bool is one byte) never straddles a word and a 64-bit scalar starts on a word.
FailureOr<SmallVector<Value>> loadWordBufferScalars(Value words, uint64_t recordByteOffset,
                                                    const ValueAbiLayout &layout, OpBuilder &builder,
                                                    Location location) {
    constexpr uint64_t wordBytes = sizeof(uint32_t);
    auto loadWord = [&](uint64_t wordIndex) -> Value {
        Value index = arith::ConstantIndexOp::create(builder, location, static_cast<int64_t>(wordIndex));
        return memref::LoadOp::create(builder, location, words, index);
    };
    SmallVector<Value> scalars;
    for (const ValueAbiLeaf &leaf : layout.leaves) {
        if (!isWordBufferScalar(leaf.scalarType))
            return failure();
        const unsigned width = leaf.scalarType.getIntOrFloatBitWidth();
        const uint64_t scalarBytes = std::max<uint64_t>(width / 8, 1);
        for (uint64_t scalar = 0; scalar < leaf.scalarCount; ++scalar) {
            const uint64_t byteOffset = recordByteOffset + leaf.byteOffset + scalar * scalarBytes;
            const uint64_t byteInWord = byteOffset % wordBytes;
            if (scalarBytes >= wordBytes ? byteInWord != 0 : byteInWord + scalarBytes > wordBytes)
                return failure();
            Value bits;
            if (width == 64) {
                Type i64 = builder.getI64Type();
                Value low = arith::ExtUIOp::create(builder, location, i64, loadWord(byteOffset / wordBytes));
                Value high = arith::ExtUIOp::create(builder, location, i64, loadWord(byteOffset / wordBytes + 1));
                Value shiftedHigh = arith::ShLIOp::create(builder, location, high,
                                                          arith::ConstantIntOp::create(builder, location, 32, 64));
                bits = arith::OrIOp::create(builder, location, shiftedHigh, low);
            } else {
                bits = loadWord(byteOffset / wordBytes);
                if (byteInWord != 0)
                    bits = arith::ShRUIOp::create(
                        builder, location, bits,
                        arith::ConstantIntOp::create(builder, location, static_cast<int64_t>(byteInWord) * 8, 32));
                if (width == 1) {
                    Value byte = arith::AndIOp::create(builder, location, bits,
                                                       arith::ConstantIntOp::create(builder, location, 0xff, 32));
                    bits = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::ne, byte,
                                                 arith::ConstantIntOp::create(builder, location, 0, 32));
                } else if (width < 32) {
                    bits = arith::TruncIOp::create(builder, location, builder.getIntegerType(width), bits);
                }
            }
            if (isa<FloatType>(leaf.scalarType))
                bits = arith::BitcastOp::create(builder, location, leaf.scalarType, bits);
            scalars.push_back(bits);
        }
    }
    return scalars;
}

struct PhysicalLoadConversion final : OpConversionPattern<PhysicalLoadOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PhysicalLoadOp op, OneToNOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        if (!llvm::hasSingleElement(adaptor.getIndex()))
            return rewriter.notifyMatchFailure(op, "expected one converted physical index");
        auto module = op->getParentOfType<ModuleOp>();
        FailureOr<ValueAbiLayout> layout = getValueStorageLayout(op.getResult().getType(), module);
        if (failed(layout) || adaptor.getStorage().size() != layout->leaves.size())
            return rewriter.notifyMatchFailure(op, "TensorView storage expansion does not match its value ABI");
        FailureOr<Value> value =
            loadAggregateRecordFromStorages(op.getResult().getType(), adaptor.getStorage(), adaptor.getIndex().front(),
                                            *layout, module, rewriter, op.getLoc(), AggregateStorageBackend::MemRef);
        if (failed(value))
            return failure();
        rewriter.replaceOp(op, *value);
        return success();
    }
};

struct PhysicalStoreConversion final : OpConversionPattern<PhysicalStoreOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PhysicalStoreOp op, OneToNOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        if (!llvm::hasSingleElement(adaptor.getIndex()) || !llvm::hasSingleElement(adaptor.getValue()))
            return rewriter.notifyMatchFailure(op, "expected scalar converted store index and value");
        auto module = op->getParentOfType<ModuleOp>();
        FailureOr<ValueAbiLayout> layout = getValueStorageLayout(op.getValue().getType(), module);
        if (failed(layout) || adaptor.getStorage().size() != layout->leaves.size())
            return rewriter.notifyMatchFailure(op, "TensorView storage expansion does not match its value ABI");
        if (failed(storeAggregateRecordToStorages(op.getValue().getType(), adaptor.getStorage(),
                                                  adaptor.getIndex().front(), adaptor.getValue().front(), *layout,
                                                  module, rewriter, op.getLoc(), AggregateStorageBackend::MemRef)))
            return failure();
        rewriter.eraseOp(op);
        return success();
    }
};

struct PhysicalAtomicConversion final : OpConversionPattern<PhysicalAtomicOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PhysicalAtomicOp op, OneToNOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        if (!llvm::hasSingleElement(adaptor.getIndex()) || !llvm::hasSingleElement(adaptor.getValue()))
            return rewriter.notifyMatchFailure(op, "expected one converted physical index and value");
        Type valueType = op.getValue().getType();
        if (valueType.isIntOrFloat()) {
            if (!llvm::hasSingleElement(adaptor.getStorage()))
                return rewriter.notifyMatchFailure(op, "scalar atomic TensorView storage must lower to one memref");
            arith::AtomicRMWKind kind =
                op.getAtomicKind() == "add"
                    ? (isa<FloatType>(valueType) ? arith::AtomicRMWKind::addf : arith::AtomicRMWKind::addi)
                : op.getAtomicKind() == "min"  ? arith::AtomicRMWKind::mins
                : op.getAtomicKind() == "max"  ? arith::AtomicRMWKind::maxs
                : op.getAtomicKind() == "umin" ? arith::AtomicRMWKind::minu
                : op.getAtomicKind() == "umax" ? arith::AtomicRMWKind::maxu
                                               : arith::AtomicRMWKind::assign;
            auto replacement = memref::AtomicRMWOp::create(rewriter, op.getLoc(), kind, adaptor.getValue().front(),
                                                           adaptor.getStorage().front(), adaptor.getIndex().front());
            if (Attribute implementation = op->getAttr(kAtomicImplementationAttrName))
                replacement->setAttr(kAtomicImplementationAttrName, implementation);
            rewriter.replaceOp(op, replacement.getResult());
            return success();
        }
        if (op.getAtomicKind() != "add")
            return rewriter.notifyMatchFailure(op, "aggregate TensorView atomic currently supports add");
        auto module = op->getParentOfType<ModuleOp>();
        FailureOr<ValueAbiLayout> layout = getValueStorageLayout(valueType, module);
        if (failed(layout) || adaptor.getStorage().size() != layout->leaves.size())
            return rewriter.notifyMatchFailure(op, "TensorView storage expansion does not match its value ABI");
        FailureOr<Value> old = atomicAddAggregateRecordToStorages(
            valueType, adaptor.getStorage(), adaptor.getIndex().front(), adaptor.getValue().front(), *layout, module,
            rewriter, op.getLoc(), AggregateStorageBackend::MemRef, op->getAttr(kAtomicImplementationAttrName));
        if (failed(old))
            return failure();
        rewriter.replaceOp(op, *old);
        return success();
    }
};

void addStorageLeafConversions(TypeConverter &converter, ModuleOp module, bool useSpirvStorage) {
    converter.addConversion([](Type type) { return type; });
    converter.addConversion([module, useSpirvStorage](TensorViewType view, SmallVectorImpl<Type> &converted) {
        FailureOr<ValueAbiLayout> layout = getValueStorageLayout(view.getElementType(), module);
        if (failed(layout) || layout->leaves.empty())
            return failure();
        for (const ValueAbiLeaf &leaf : layout->leaves)
            converted.push_back(convertStorageLeaf(leaf.scalarType, useSpirvStorage));
        return success();
    });
}

// Replaces each TensorView argument of `function` with its storage leaves, and passes the leaves to the helpers it
// calls with views.
LogicalResult convertStorageToLeaves(Operation *function, TypeConverter &converter) {
    MLIRContext *context = function->getContext();
    RewritePatternSet patterns(context);
    patterns.add<PhysicalLoadConversion, PhysicalStoreConversion, PhysicalAtomicConversion>(converter, context);
    populateFunctionOpInterfaceTypeConversionPattern<gpu::GPUFuncOp>(patterns, converter);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, converter);
    populateCallOpTypeConversionPattern(patterns, converter);
    populateReturnOpTypeConversionPattern(patterns, converter);

    ConversionTarget target(*context);
    auto isNonResourceStorage = [](Value storage) {
        while (auto cast = storage.getDefiningOp<UnrealizedConversionCastOp>()) {
            if (cast.getInputs().size() != 1)
                break;
            storage = cast.getInputs().front();
        }
        return !isa<BlockArgument>(storage);
    };
    target.addDynamicallyLegalOp<PhysicalLoadOp>(
        [&](PhysicalLoadOp op) { return isNonResourceStorage(op.getStorage()); });
    target.addDynamicallyLegalOp<PhysicalStoreOp>(
        [&](PhysicalStoreOp op) { return isNonResourceStorage(op.getStorage()); });
    target.addDynamicallyLegalOp<PhysicalAtomicOp>(
        [&](PhysicalAtomicOp op) { return isNonResourceStorage(op.getStorage()); });
    target.addDynamicallyLegalOp<gpu::GPUFuncOp>(
        [&](gpu::GPUFuncOp op) { return converter.isSignatureLegal(op.getFunctionType()); });
    target.addDynamicallyLegalOp<func::FuncOp>(
        [&](func::FuncOp op) { return converter.isSignatureLegal(op.getFunctionType()); });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>([&](Operation *op) { return converter.isLegal(op); });
    target.addIllegalOp<ReduceSumOp, ScatterAddOp>();
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    return applyPartialConversion(function, target, std::move(patterns));
}

struct VernonToGPUPass : public PassWrapper<VernonToGPUPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VernonToGPUPass)

    VernonToGPUPass() = default;
    VernonToGPUPass(bool useSpirvStorage, bool useSpirvWorkgroupReduction) : VernonToGPUPass() {
        this->useSpirvStorage = useSpirvStorage;
        this->useSpirvWorkgroupReduction = useSpirvWorkgroupReduction;
    }
    VernonToGPUPass(const VernonToGPUPass &other) : PassWrapper(other) {}

    StringRef getArgument() const final { return "vernon-to-gpu"; }
    StringRef getDescription() const final { return "Outline Vernon compute entries as MLIR GPU kernels"; }
    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<arith::ArithDialect, gpu::GPUDialect, memref::MemRefDialect, scf::SCFDialect,
                        spirv::SPIRVDialect, tensor::TensorDialect>();
    }

    void runOnOperation() override {
        ModuleOp module = getOperation();
        SmallVector<func::FuncOp> computeEntries;
        for (func::FuncOp function : module.getOps<func::FuncOp>()) {
            auto stage = function->getAttrOfType<StringAttr>(kStageAttrName);
            if (function->hasAttr(kEntryAttrName) && stage && stage.getValue() == "compute")
                computeEntries.push_back(function);
        }
        if (computeEntries.empty())
            return;

        OpBuilder topBuilder(module.getContext());
        topBuilder.setInsertionPointToEnd(module.getBody());
        auto gpuModule = gpu::GPUModuleOp::create(topBuilder, module.getLoc(), "vernon_kernels");
        SmallVector<Attribute> reflectedStructs;
        for (StructDeclOp declaration : module.getOps<StructDeclOp>()) {
            SmallVector<Attribute> fields;
            for (Attribute fieldAttribute : declaration.getFields()) {
                StringRef spelling = cast<StringAttr>(fieldAttribute).getValue();
                const size_t separator = spelling.find(':');
                Type fieldType = separator == StringRef::npos
                                     ? Type{}
                                     : parseType(spelling.drop_front(separator + 1), module.getContext());
                if (!fieldType) {
                    declaration.emitError("cannot preserve struct field types for GPU lowering");
                    return signalPassFailure();
                }
                fields.push_back(TypeAttr::get(fieldType));
            }
            reflectedStructs.push_back(DictionaryAttr::get(
                module.getContext(),
                {topBuilder.getNamedAttr("name", topBuilder.getStringAttr(declaration.getSymName())),
                 topBuilder.getNamedAttr("fields", topBuilder.getArrayAttr(fields))}));
        }
        gpuModule->setAttr("vernon.struct_definitions", topBuilder.getArrayAttr(reflectedStructs));
        if (useSpirvStorage) {
            auto targetTriple = spirv::VerCapExtAttr::get(spirv::Version::V_1_3, {spirv::Capability::Shader},
                                                          llvm::ArrayRef<spirv::Extension>(), module.getContext());
            gpuModule->setAttr(
                spirv::getTargetEnvAttrName(),
                spirv::TargetEnvAttr::get(targetTriple, spirv::getDefaultResourceLimits(module.getContext()),
                                          spirv::ClientAPI::Vulkan, spirv::Vendor::Unknown, spirv::DeviceType::Unknown,
                                          spirv::TargetEnvAttr::kUnknownDeviceID));
        }
        OpBuilder moduleBuilder = OpBuilder::atBlockBegin(gpuModule.getBody());

        // Helpers preparation kept are called by the kernels' bodies, so they move into the kernels' symbol table.
        SmallVector<func::FuncOp> helpers;
        OpBuilder helperBuilder = OpBuilder::atBlockEnd(gpuModule.getBody());
        for (func::FuncOp function : module.getOps<func::FuncOp>())
            if (!function->hasAttr(kEntryAttrName) && !function.isDeclaration()) {
                auto helper = cast<func::FuncOp>(helperBuilder.clone(*function));
                if (!useSpirvStorage) {
                    // LLVM inlines each into its callers, so the kernels' code is the fully inlined code.
                    helper->setAttr("llvm.linkage",
                                    LLVM::LinkageAttr::get(module.getContext(), LLVM::Linkage::Internal));
                    helper->setAttr("always_inline", helperBuilder.getUnitAttr());
                }
                helpers.push_back(helper);
            }

        for (func::FuncOp source : computeEntries) {
            if (failed(appendTensorViewMetadataArgument(source))) {
                source.emitError("cannot materialize aggregate TensorView metadata input");
                return signalPassFailure();
            }
            FailureOr<std::shared_ptr<const SemanticMetadataPlan>> semanticMetadata = getSemanticMetadataPlan(source);
            const MetadataPhysicalProfile metadataProfile = useSpirvStorage
                                                                ? MetadataPhysicalProfile::PortableShaderMetadataI32
                                                                : MetadataPhysicalProfile::CudaKernelMetadata;
            // Runtime packs Tensor-by-value bytes with the profile it selects per backend, so the prologue must
            // reload them with the same strides; native matrices are column-major only in the std430 layout.
            const PhysicalAbiProfile inlineTensorProfile = useSpirvStorage
                                                               ? PhysicalAbiProfile::VulkanStd430StorageBuffer
                                                               : PhysicalAbiProfile::CudaKernelParameter;
            if (failed(semanticMetadata)) {
                source.emitError("cannot build target TensorView metadata ABI plan");
                return signalPassFailure();
            }
            struct InlineTensorArgument {
                unsigned sourceIndex;
                unsigned kernelIndex;
                RankedTensorType type;
            };
            SmallVector<Type> kernelArgumentTypes;
            DenseMap<unsigned, std::pair<unsigned, unsigned>> sourceArgumentRanges;
            SmallVector<InlineTensorArgument> inlineTensorArguments;
            DenseMap<unsigned, Type> aggregateValueArguments;
            SmallVector<unsigned> resourceArguments;
            std::optional<unsigned> metadataSourceIndex;
            std::optional<unsigned> metadataKernelIndex;
            DictionaryAttr metadataKernelAttrs;
            for (auto [index, type] : llvm::enumerate(source.getArgumentTypes())) {
                InterfaceAttrs attrs = parseInterfaceAttrs(source.getArgAttrDict(index));
                auto kind = dyn_cast_if_present<StringAttr>(attrs.kind);
                if (source.getArgAttr(index, kTensorMetadataCarrierAttrName)) {
                    if (metadataKernelIndex || (*semanticMetadata)->empty()) {
                        source.emitError("has a malformed aggregate TensorView metadata carrier");
                        return signalPassFailure();
                    }
                    unsigned kernelIndex = kernelArgumentTypes.size();
                    SmallVector<Type> members((*semanticMetadata)->getFieldCount(),
                                              useSpirvStorage ? static_cast<Type>(moduleBuilder.getI32Type())
                                                              : static_cast<Type>(moduleBuilder.getI64Type()));
                    kernelArgumentTypes.push_back(TupleType::get(source.getContext(), members));
                    sourceArgumentRanges[index] = {kernelIndex, 1};
                    metadataSourceIndex = index;
                    metadataKernelIndex = kernelIndex;
                    if (useSpirvStorage)
                        resourceArguments.push_back(kernelIndex);
                    continue;
                }
                if (!attrs.builtin && isa<TensorType, StructType, TupleType>(type)) {
                    auto tensor = dyn_cast<TensorType>(type);
                    FailureOr<ValueAbiLayout> layout =
                        getValueStorageLayout(tensor ? tensor.getElementType() : type, module);
                    if (failed(layout) || layout->leaves.empty() ||
                        !llvm::all_of(layout->leaves,
                                      [](const ValueAbiLeaf &leaf) { return isWordBufferScalar(leaf.scalarType); })) {
                        source.emitError() << "cannot lower aggregate Value argument #" << index
                                           << ": its leaves must be bool or 8-, 16-, 32-, or 64-bit scalars";
                        return signalPassFailure();
                    }
                    unsigned kernelIndex = kernelArgumentTypes.size();
                    kernelArgumentTypes.push_back(convertStorageLeaf(moduleBuilder.getI32Type(), useSpirvStorage));
                    resourceArguments.push_back(kernelIndex);
                    sourceArgumentRanges[index] = {kernelIndex, 1};
                    aggregateValueArguments[index] = type;
                    continue;
                }
                if (!attrs.builtin) {
                    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
                        FailureOr<ByteTransportPlan> layout = getByteTransportPlan(tensor, module, inlineTensorProfile);
                        if (failed(layout) ||
                            layout->root->byteStrides.size() != static_cast<size_t>(tensor.getRank())) {
                            source.emitError() << "compute Tensor-by-value argument #" << index
                                               << " must have a positive static shape and scalar element type";
                            return signalPassFailure();
                        }
                        unsigned kernelIndex = kernelArgumentTypes.size();
                        kernelArgumentTypes.push_back(convertStorageLeaf(tensor.getElementType(), useSpirvStorage));
                        resourceArguments.push_back(kernelIndex);
                        inlineTensorArguments.push_back({static_cast<unsigned>(index), kernelIndex, tensor});
                        continue;
                    }
                }
                if (kind && kind.getValue() == "resource") {
                    if (isa<TextureType, SamplerType>(type)) {
                        unsigned kernelIndex = kernelArgumentTypes.size();
                        kernelArgumentTypes.push_back(type);
                        resourceArguments.push_back(kernelIndex);
                        sourceArgumentRanges[index] = {kernelIndex, 1};
                        continue;
                    }
                    auto view = dyn_cast<TensorViewType>(type);
                    FailureOr<ValueAbiLayout> layout = view ? getValueStorageLayout(view.getElementType(), module)
                                                            : FailureOr<ValueAbiLayout>(failure());
                    if (!view || failed(layout) || layout->leaves.empty()) {
                        source.emitError() << "cannot lower compute resource argument #" << index << " type " << type;
                        return signalPassFailure();
                    }
                    unsigned kernelIndex = kernelArgumentTypes.size();
                    kernelArgumentTypes.push_back(view);
                    resourceArguments.push_back(kernelIndex);
                    sourceArgumentRanges[index] = {kernelIndex, 1};
                } else if (!attrs.builtin && (type.isIntOrIndexOrFloat() || isa<mlir::VectorType>(type))) {
                    unsigned kernelIndex = kernelArgumentTypes.size();
                    kernelArgumentTypes.push_back(type);
                    sourceArgumentRanges[index] = {kernelIndex, 1};
                }
            }
            auto functionType = moduleBuilder.getFunctionType(kernelArgumentTypes, TypeRange{});
            auto kernel = gpu::GPUFuncOp::create(moduleBuilder, source.getLoc(), source.getSymName(), functionType);
            kernel->setAttr(gpu::GPUDialect::getKernelFuncAttrName(), moduleBuilder.getUnitAttr());
            for (const auto &[sourceIndex, range] : sourceArgumentRanges) {
                for (StringRef name : {"vernon.autodiff_role", "vernon.autodiff_source"})
                    if (Attribute value = source.getArgAttr(sourceIndex, name))
                        for (unsigned offset = 0; offset < range.second; ++offset)
                            kernel.setArgAttr(range.first + offset, name, value);
                if (auto texture = dyn_cast<TextureType>(source.getArgument(sourceIndex).getType()))
                    kernel.setArgAttr(range.first, kResourceAccessAttrName,
                                      moduleBuilder.getStringAttr(texture.getAccess()));
            }
            if (metadataKernelIndex) {
                uint32_t physicalOrdinal = 0;
                if (useSpirvStorage) {
                    for (unsigned index = 0; index < *metadataKernelIndex; ++index) {
                        if (auto view = dyn_cast<TensorViewType>(kernelArgumentTypes[index])) {
                            FailureOr<ValueAbiLayout> layout = getValueStorageLayout(view.getElementType(), module);
                            if (failed(layout) || layout->leaves.empty() ||
                                layout->leaves.size() > std::numeric_limits<uint32_t>::max() - physicalOrdinal)
                                return signalPassFailure();
                            physicalOrdinal += static_cast<uint32_t>(layout->leaves.size());
                        } else {
                            if (physicalOrdinal == std::numeric_limits<uint32_t>::max())
                                return signalPassFailure();
                            ++physicalOrdinal;
                        }
                    }
                } else {
                    if (!metadataSourceIndex)
                        return signalPassFailure();
                    FailureOr<uint32_t> cudaOrdinal =
                        getCudaMetadataKernelParameterOrdinal(source, *metadataSourceIndex);
                    if (failed(cudaOrdinal))
                        return signalPassFailure();
                    physicalOrdinal = *cudaOrdinal;
                }
                MetadataNativeLocation nativeLocation;
                if (useSpirvStorage) {
                    nativeLocation.descriptorSet = 0;
                    nativeLocation.binding = physicalOrdinal;
                } else {
                    nativeLocation.kernelParameterOrdinal = physicalOrdinal;
                }
                FailureOr<std::shared_ptr<const PhysicalMetadataPlan>> physicalMetadata =
                    getPhysicalMetadataPlan(**semanticMetadata, metadataProfile, nativeLocation);
                if (failed(physicalMetadata)) {
                    source.emitError("TensorView metadata aggregate exceeds the selected target ABI");
                    return signalPassFailure();
                }
                metadataKernelAttrs = moduleBuilder.getDictionaryAttr({
                    moduleBuilder.getNamedAttr(kTensorMetadataCarrierAttrName, moduleBuilder.getUnitAttr()),
                    moduleBuilder.getNamedAttr(
                        kTensorMetadataProfileAttrName,
                        moduleBuilder.getStringAttr(stringifyMetadataPhysicalProfile(metadataProfile))),
                });
                for (NamedAttribute attribute : metadataKernelAttrs)
                    kernel.setArgAttr(*metadataKernelIndex, attribute.getName(), attribute.getValue());
            }
            if (auto workgroup = source->getAttrOfType<DenseI32ArrayAttr>(kWorkgroupSizeAttrName)) {
                kernel.setKnownBlockSizeAttr(workgroup);
                kernel->setAttr(spirv::getEntryPointABIAttrName(),
                                spirv::getEntryPointABIAttr(source.getContext(), workgroup.asArrayRef()));
            }
            Block *entry = &kernel.front();
            OpBuilder bodyBuilder = OpBuilder::atBlockBegin(entry);
            IRMapping mapping;
            for (auto [sourceIndex, range] : sourceArgumentRanges) {
                Value first = entry->getArgument(range.first);
                auto aggregate = aggregateValueArguments.find(sourceIndex);
                if (aggregate != aggregateValueArguments.end()) {
                    auto tensor = dyn_cast<TensorType>(aggregate->second);
                    Type elementType = tensor ? tensor.getElementType() : aggregate->second;
                    FailureOr<ValueAbiLayout> layout = getValueStorageLayout(elementType, module);
                    if (failed(layout) || layout->alignment == 0)
                        return signalPassFailure();
                    const uint64_t recordStride = llvm::alignTo(layout->size, layout->alignment);
                    int64_t elementCount = 1;
                    if (tensor)
                        for (int64_t dimension : tensor.getShape())
                            elementCount *= dimension;
                    SmallVector<Value> elements;
                    for (int64_t index = 0; index < elementCount; ++index) {
                        FailureOr<SmallVector<Value>> scalars = loadWordBufferScalars(
                            first, static_cast<uint64_t>(index) * recordStride, *layout, bodyBuilder, source.getLoc());
                        FailureOr<Value> element = failed(scalars)
                                                       ? FailureOr<Value>(failure())
                                                       : buildAggregateValueFromScalars(elementType, *scalars, module,
                                                                                        bodyBuilder, source.getLoc());
                        if (failed(element)) {
                            source.emitError() << "cannot rebuild aggregate Value argument #" << sourceIndex;
                            return signalPassFailure();
                        }
                        elements.push_back(*element);
                    }
                    if (!tensor) {
                        mapping.map(source.getArgument(sourceIndex), elements.front());
                        continue;
                    }
                    OperationState state(source.getLoc(), IntrinsicOp::getOperationName());
                    state.addOperands(elements);
                    state.addTypes(tensor);
                    state.addAttribute("name", bodyBuilder.getStringAttr("construct"));
                    mapping.map(source.getArgument(sourceIndex), bodyBuilder.create(state)->getResult(0));
                    continue;
                }
                auto view = dyn_cast<TensorViewType>(source.getArgument(sourceIndex).getType());
                if (!view) {
                    mapping.map(source.getArgument(sourceIndex), first);
                    continue;
                }
                mapping.map(source.getArgument(sourceIndex), first);
            }
            for (const InlineTensorArgument &inlineTensor : inlineTensorArguments) {
                RankedTensorType tensor = inlineTensor.type;
                FailureOr<ByteTransportPlan> layout = getByteTransportPlan(tensor, module, inlineTensorProfile);
                if (failed(layout) || layout->root->byteStrides.size() != static_cast<size_t>(tensor.getRank()))
                    return signalPassFailure();
                const uint64_t elementSize = std::max<uint64_t>(tensor.getElementType().getIntOrFloatBitWidth() / 8, 1);
                SmallVector<Value> elements;
                elements.reserve(tensor.getNumElements());
                for (int64_t linear = 0; linear < tensor.getNumElements(); ++linear) {
                    int64_t remaining = linear;
                    uint64_t byteOffset = 0;
                    for (int64_t dimension = tensor.getRank(); dimension-- > 0;) {
                        const uint64_t index = remaining % tensor.getDimSize(dimension);
                        remaining /= tensor.getDimSize(dimension);
                        byteOffset += index * layout->root->byteStrides[dimension];
                    }
                    Value elementIndex =
                        arith::ConstantIndexOp::create(bodyBuilder, source.getLoc(), byteOffset / elementSize);
                    elements.push_back(memref::LoadOp::create(
                        bodyBuilder, source.getLoc(), entry->getArgument(inlineTensor.kernelIndex), elementIndex));
                }
                mapping.map(source.getArgument(inlineTensor.sourceIndex),
                            tensor::FromElementsOp::create(bodyBuilder, source.getLoc(), tensor, elements));
            }

            for (auto [index, argument] : llvm::enumerate(source.getArguments())) {
                if (mapping.contains(argument))
                    continue;
                InterfaceAttrs attrs = parseInterfaceAttrs(source.getArgAttrDict(index));
                auto builtin = dyn_cast_if_present<StringAttr>(attrs.builtin);
                if (!builtin || (builtin.getValue() != "global_invocation_id" &&
                                 builtin.getValue() != "local_invocation_id" && builtin.getValue() != "workgroup_id")) {
                    source.emitError() << "compute argument #" << index
                                       << " is neither a resource nor a supported builtin";
                    return signalPassFailure();
                }
                auto createId = [&](gpu::Dimension dimension) -> Value {
                    if (builtin.getValue() == "local_invocation_id")
                        return gpu::ThreadIdOp::create(bodyBuilder, source.getLoc(), dimension);
                    if (builtin.getValue() == "workgroup_id")
                        return gpu::BlockIdOp::create(bodyBuilder, source.getLoc(), dimension);
                    return gpu::GlobalIdOp::create(bodyBuilder, source.getLoc(), dimension);
                };
                if (auto tensorType = dyn_cast<RankedTensorType>(argument.getType())) {
                    if (tensorType.getRank() != 1 || tensorType.getDimSize(0) != 3 ||
                        !tensorType.getElementType().isInteger(32)) {
                        source.emitError() << builtin.getValue() << " Tensor must have type tensor<3xi32>";
                        return signalPassFailure();
                    }
                    SmallVector<Value> components;
                    for (gpu::Dimension dimension : {gpu::Dimension::x, gpu::Dimension::y, gpu::Dimension::z}) {
                        Value id = createId(dimension);
                        components.push_back(arith::IndexCastUIOp::create(bodyBuilder, source.getLoc(),
                                                                          tensorType.getElementType(), id));
                    }
                    mapping.map(argument,
                                tensor::FromElementsOp::create(bodyBuilder, source.getLoc(), tensorType, components));
                } else {
                    Value globalId = createId(gpu::Dimension::x);
                    if (!argument.getType().isIndex())
                        globalId =
                            arith::IndexCastUIOp::create(bodyBuilder, source.getLoc(), argument.getType(), globalId);
                    mapping.map(argument, globalId);
                }
            }

            // A TensorView's strides are kernel parameters, so every access multiplies by them. On CUDA the body is
            // emitted twice under a uniform branch on whether every innermost stride is 1, and the first copy reads
            // those strides as the constant 1. Both copies compute the same addresses. Workgroup storage reserved at
            // the body's top level is reserved once, before the branch. Kernels with barriers, nested workgroup
            // storage or workgroup reductions keep one copy: their lowering assumes the body is the function's.
            SmallVector<int64_t> unitStrideMembers;
            if (unitStrideVersions && !useSpirvStorage && metadataKernelIndex && metadataSourceIndex) {
                bool versionable = true;
                source.walk([&](Operation *operation) {
                    if (isa<BarrierOp>(operation) ||
                        (isa<WorkgroupAllocOp>(operation) && operation->getBlock() != &source.front()) ||
                        (isa<ReduceSumOp>(operation) && operation->hasAttr(kAccumulationStrategyAttrName)))
                        versionable = false;
                });
                for (const SemanticMetadataField &field : (*semanticMetadata)->getFields()) {
                    if (!versionable || field.identity.kind != MetadataFieldKind::Stride || !field.identity.dimension ||
                        field.identity.argumentIndex >= source.getNumArguments())
                        continue;
                    auto view = dyn_cast<TensorViewType>(source.getArgumentTypes()[field.identity.argumentIndex]);
                    if (view && *field.identity.dimension + 1 == view.getShape().size())
                        unitStrideMembers.push_back(field.ordinal);
                }
            }
            scf::IfOp unitStrides;
            if (!unitStrideMembers.empty()) {
                Value carrier = entry->getArgument(*metadataKernelIndex);
                auto carrierType = cast<TupleType>(carrier.getType());
                Value allUnit;
                for (int64_t member : unitStrideMembers) {
                    OperationState state(source.getLoc(), TupleGetOp::getOperationName());
                    state.addOperands(carrier);
                    state.addTypes(carrierType.getType(member));
                    state.addAttribute("index", bodyBuilder.getI64IntegerAttr(member));
                    Value stride = bodyBuilder.create(state)->getResult(0);
                    Value one = arith::ConstantOp::create(bodyBuilder, source.getLoc(),
                                                          bodyBuilder.getIntegerAttr(stride.getType(), 1));
                    Value unit =
                        arith::CmpIOp::create(bodyBuilder, source.getLoc(), arith::CmpIPredicate::eq, stride, one);
                    allUnit = allUnit ? arith::AndIOp::create(bodyBuilder, source.getLoc(), allUnit, unit) : unit;
                }
                for (Operation &operation : source.front())
                    if (isa<WorkgroupAllocOp>(operation))
                        bodyBuilder.clone(operation, mapping);
                unitStrides = scf::IfOp::create(bodyBuilder, source.getLoc(), allUnit, /*withElseRegion=*/true);
                for (Region *region : {&unitStrides.getThenRegion(), &unitStrides.getElseRegion()}) {
                    OpBuilder branchBuilder = OpBuilder::atBlockTerminator(&region->front());
                    IRMapping branchMapping = mapping;
                    for (Operation &operation : source.front())
                        if (!isa<func::ReturnOp, WorkgroupAllocOp>(operation))
                            branchBuilder.clone(operation, branchMapping);
                }
                gpu::ReturnOp::create(bodyBuilder, source.getLoc());
            } else {
                for (Operation &operation : source.front()) {
                    if (isa<func::ReturnOp>(operation)) {
                        gpu::ReturnOp::create(bodyBuilder, operation.getLoc());
                        continue;
                    }
                    if (auto reduce = dyn_cast<ReduceSumOp>(operation);
                        reduce && reduce->hasAttr(kAccumulationStrategyAttrName)) {
                        if (failed(lowerWorkgroupReduction(reduce, bodyBuilder, mapping, useSpirvWorkgroupReduction)))
                            return signalPassFailure();
                        continue;
                    }
                    bodyBuilder.clone(operation, mapping);
                }
            }
            if (failed(materializeTensorViewProjections(kernel)))
                return signalPassFailure();
            if (unitStrides) {
                const llvm::DenseSet<int64_t> members(unitStrideMembers.begin(), unitStrideMembers.end());
                SmallVector<TupleGetOp> unitReads;
                unitStrides.getThenRegion().walk([&](TupleGetOp read) {
                    auto input = dyn_cast<BlockArgument>(read.getInput());
                    if (input && input.getOwner() == &kernel.front() && input.getArgNumber() == *metadataKernelIndex &&
                        members.contains(read.getIndex()))
                        unitReads.push_back(read);
                });
                for (TupleGetOp read : unitReads) {
                    OpBuilder readBuilder(read);
                    Type type = read.getResult().getType();
                    Value one =
                        type.isIndex()
                            ? arith::ConstantIndexOp::create(readBuilder, read.getLoc(), 1).getResult()
                            : arith::ConstantOp::create(readBuilder, read.getLoc(), readBuilder.getIntegerAttr(type, 1))
                                  .getResult();
                    read.getResult().replaceAllUsesWith(one);
                    read.erase();
                }
            }
            SmallVector<TupleGetOp> nestedMetadataReads;
            kernel.walk([&](TupleGetOp read) {
                auto input = dyn_cast<BlockArgument>(read.getInput());
                if (input && input.getOwner() == &kernel.front() &&
                    kernel.getArgAttr(input.getArgNumber(), kTensorMetadataCarrierAttrName) &&
                    read.getResult().getType().isIndex())
                    nestedMetadataReads.push_back(read);
            });
            for (TupleGetOp read : nestedMetadataReads) {
                auto carrierType = cast<TupleType>(read.getInput().getType());
                if (read.getIndex() < 0 || static_cast<size_t>(read.getIndex()) >= carrierType.size()) {
                    read.emitError("references an invalid nested TensorView metadata member");
                    return signalPassFailure();
                }
                OpBuilder readBuilder(read);
                OperationState state(read.getLoc(), TupleGetOp::getOperationName());
                state.addOperands(read.getInput());
                state.addTypes(carrierType.getType(read.getIndex()));
                state.addAttribute("index", readBuilder.getI64IntegerAttr(read.getIndex()));
                Value member = readBuilder.create(state)->getResult(0);
                Value logical =
                    arith::IndexCastOp::create(readBuilder, read.getLoc(), readBuilder.getIndexType(), member);
                read.getResult().replaceAllUsesWith(logical);
                read.erase();
            }

            TypeConverter storageConverter;
            addStorageLeafConversions(storageConverter, module, useSpirvStorage);
            if (llvm::any_of(kernelArgumentTypes, [](Type type) { return isa<TensorViewType>(type); }) &&
                failed(convertStorageToLeaves(kernel, storageConverter)))
                return signalPassFailure();

            SmallVector<std::pair<unsigned, unsigned>> convertedArgumentRanges;
            unsigned convertedIndex = 0;
            for (Type type : kernelArgumentTypes) {
                SmallVector<Type> convertedTypes;
                if (failed(storageConverter.convertTypes(type, convertedTypes)))
                    return signalPassFailure();
                convertedArgumentRanges.emplace_back(convertedIndex, convertedTypes.size());
                convertedIndex += convertedTypes.size();
            }
            if (metadataKernelIndex) {
                auto [first, count] = convertedArgumentRanges[*metadataKernelIndex];
                if (count != 1 || first >= kernel.getNumArguments()) {
                    source.emitError("metadata carrier did not preserve one aggregate GPU argument");
                    return signalPassFailure();
                }
                for (unsigned index = 0; index < kernel.getNumArguments(); ++index)
                    for (NamedAttribute attribute : metadataKernelAttrs)
                        kernel.removeArgAttr(index, attribute.getName());
                for (NamedAttribute attribute : metadataKernelAttrs)
                    kernel.setArgAttr(first, attribute.getName(), attribute.getValue());
            }
            for (unsigned originalIndex : resourceArguments) {
                if (originalIndex >= convertedArgumentRanges.size()) {
                    source.emitError() << "resource argument index " << originalIndex
                                       << " exceeds converted kernel signature size " << convertedArgumentRanges.size();
                    return signalPassFailure();
                }
                auto [first, count] = convertedArgumentRanges[originalIndex];
                for (unsigned offset = 0; offset < count; ++offset) {
                    const unsigned index = first + offset;
                    if (index >= kernel.getNumArguments()) {
                        source.emitError() << "converted resource argument index " << index
                                           << " exceeds kernel argument count " << kernel.getNumArguments();
                        return signalPassFailure();
                    }
                    kernel.setArgAttr(index, spirv::getInterfaceVarABIAttrName(),
                                      spirv::getInterfaceVarABIAttr(0, index, std::nullopt, source.getContext()));
                }
            }
            if (useSpirvStorage) {
                auto setStorageAccess = [&](unsigned originalIndex, StringRef access) {
                    auto [first, count] = convertedArgumentRanges[originalIndex];
                    for (unsigned offset = 0; offset < count; ++offset)
                        kernel.setArgAttr(first + offset, kResourceAccessAttrName, moduleBuilder.getStringAttr(access));
                };
                for (auto [index, type] : llvm::enumerate(kernelArgumentTypes))
                    if (auto view = dyn_cast<TensorViewType>(type))
                        setStorageAccess(index, view.getAccess());
                for (const InlineTensorArgument &inlineTensor : inlineTensorArguments)
                    setStorageAccess(inlineTensor.kernelIndex, "read");
                for (const auto &aggregate : aggregateValueArguments)
                    setStorageAccess(sourceArgumentRanges[aggregate.first].first, "read");
                for (unsigned index = 0; index < kernel.getNumArguments(); ++index) {
                    if (kernel.getArgAttr(index, spirv::getInterfaceVarABIAttrName()))
                        continue;
                    std::optional<spirv::StorageClass> storageClass;
                    if (kernel.getArgument(index).getType().isIntOrIndexOrFloat()) {
                        storageClass = spirv::StorageClass::StorageBuffer;
                        kernel.setArgAttr(index, kResourceAccessAttrName, moduleBuilder.getStringAttr("read"));
                    }
                    kernel.setArgAttr(index, spirv::getInterfaceVarABIAttrName(),
                                      spirv::getInterfaceVarABIAttr(0, index, storageClass, source.getContext()));
                }
            }

            if (failed(lowerGpuAggregateWorkgroupStorage(kernel, module)))
                return signalPassFailure();
        }

        TypeConverter storageConverter;
        addStorageLeafConversions(storageConverter, module, useSpirvStorage);
        for (func::FuncOp helper : helpers)
            if (failed(expandTensorViewMetadataCarrier(helper, gpuModule)) ||
                failed(convertStorageToLeaves(helper, storageConverter)))
                return signalPassFailure();
    }

    Option<bool> useSpirvStorage{*this, "use-spirv-storage", llvm::cl::desc("Use SPIR-V storage-buffer ABI types"),
                                 llvm::cl::init(false)};
    Option<bool> useSpirvWorkgroupReduction{
        *this, "use-spirv-workgroup-reduction",
        llvm::cl::desc("Lower workgroup reductions to explicit SPIR-V shared-memory trees"), llvm::cl::init(false)};
    Option<bool> unitStrideVersions{
        *this, "unit-stride-versions",
        llvm::cl::desc("On CUDA, add a copy of each kernel body that reads innermost TensorView strides as 1"),
        llvm::cl::init(true)};
};

} // namespace

std::unique_ptr<Pass> createVernonToGPUPass(bool useSpirvStorage, bool useSpirvWorkgroupReduction) {
    return std::make_unique<VernonToGPUPass>(useSpirvStorage, useSpirvWorkgroupReduction);
}

void registerVernonToGPUPass() { PassRegistration<VernonToGPUPass>(); }

} // namespace mlir::vernon
