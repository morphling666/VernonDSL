#include "mlir/Dialect/Vernon/Transforms/VernonLowerSynchronization.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerAccumulation.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::vernon {

Value combineSubgroupValues(OpBuilder &builder, Location location, SubgroupReduction reduction, Value left,
                            Value right) {
    const bool floating = isa<FloatType>(left.getType());
    switch (reduction) {
    case SubgroupReduction::Add:
        return floating ? arith::AddFOp::create(builder, location, left, right).getResult()
                        : arith::AddIOp::create(builder, location, left, right).getResult();
    case SubgroupReduction::Min:
        return floating ? arith::MinNumFOp::create(builder, location, left, right).getResult()
                        : arith::MinSIOp::create(builder, location, left, right).getResult();
    case SubgroupReduction::Max:
        return floating ? arith::MaxNumFOp::create(builder, location, left, right).getResult()
                        : arith::MaxSIOp::create(builder, location, left, right).getResult();
    case SubgroupReduction::UMin:
        return arith::MinUIOp::create(builder, location, left, right);
    case SubgroupReduction::UMax:
        return arith::MaxUIOp::create(builder, location, left, right);
    }
    llvm_unreachable("unknown subgroup reduction");
}

namespace {

Value constantI32(OpBuilder &builder, Location location, int64_t value) {
    return arith::ConstantOp::create(builder, location, builder.getI32IntegerAttr(static_cast<int32_t>(value)));
}

// CUDA warps are the subgroups. Every lane of a warp is present because workgroups hold whole subgroups and the
// operations sit in workgroup-uniform control flow, so each `.sync` operation names the full warp.
Value cudaShuffle(OpBuilder &builder, Location location, Value value, Value offset, NVVM::ShflKind kind) {
    Value mask = constantI32(builder, location, -1);
    Value clamp = constantI32(builder, location, 0x1f);
    auto shuffle32 = [&](Value word) {
        return NVVM::ShflOp::create(builder, location, word.getType(), mask, word, offset, clamp, kind, UnitAttr())
            .getResult();
    };
    if (value.getType().getIntOrFloatBitWidth() == 32)
        return shuffle32(value);
    Type i32 = builder.getI32Type();
    Type i64 = builder.getI64Type();
    Value bits = value.getType().isF64() ? arith::BitcastOp::create(builder, location, i64, value).getResult() : value;
    Value low = arith::TruncIOp::create(builder, location, i32, bits);
    Value high = arith::TruncIOp::create(
        builder, location, i32,
        arith::ShRUIOp::create(builder, location, bits, arith::ConstantIntOp::create(builder, location, 32, 64)));
    Value joined = arith::OrIOp::create(
        builder, location, arith::ExtUIOp::create(builder, location, i64, shuffle32(low)),
        arith::ShLIOp::create(builder, location, arith::ExtUIOp::create(builder, location, i64, shuffle32(high)),
                              arith::ConstantIntOp::create(builder, location, 32, 64)));
    return value.getType().isF64() ? arith::BitcastOp::create(builder, location, value.getType(), joined).getResult()
                                   : joined;
}

Value lowerCudaSubgroup(OpBuilder &builder, Operation *operation) {
    Location location = operation->getLoc();
    Type i32 = builder.getI32Type();
    if (isa<SubgroupSizeOp>(operation))
        return constantI32(builder, location, 32);
    if (isa<SubgroupLaneOp>(operation))
        return NVVM::LaneIdOp::create(builder, location, i32);
    if (auto shuffle = dyn_cast<SubgroupShuffleOp>(operation))
        return cudaShuffle(builder, location, shuffle.getValue(), shuffle.getLane(), NVVM::ShflKind::idx);
    if (auto reduce = dyn_cast<SubgroupReduceOp>(operation)) {
        // Each butterfly step combines a lane with its partner in the order (own, partner), and every combiner is
        // commutative, so all lanes end with the same bits.
        Value value = reduce.getValue();
        for (int64_t offset = 16; offset; offset /= 2) {
            Value partner =
                cudaShuffle(builder, location, value, constantI32(builder, location, offset), NVVM::ShflKind::bfly);
            value = combineSubgroupValues(builder, location, reduce.getReduction(), value, partner);
        }
        return value;
    }
    auto count = cast<SubgroupCountOp>(operation);
    Value ballot = NVVM::VoteSyncOp::create(builder, location, i32, constantI32(builder, location, -1), count.getFlag(),
                                            NVVM::VoteSyncKind::ballot);
    if (count.getExclusive()) {
        Value lane = NVVM::LaneIdOp::create(builder, location, i32);
        Value below = arith::SubIOp::create(
            builder, location, arith::ShLIOp::create(builder, location, constantI32(builder, location, 1), lane),
            constantI32(builder, location, 1));
        ballot = arith::AndIOp::create(builder, location, ballot, below);
    }
    return LLVM::CtPopOp::create(builder, location, i32, ballot);
}

template <typename Reduction> Value spirvReduce(OpBuilder &builder, Location location, Value value) {
    return Reduction::create(builder, location, value.getType(), spirv::Scope::Subgroup, spirv::GroupOperation::Reduce,
                             value, Value());
}

Value spirvLane(OpBuilder &builder, Location location) {
    return arith::IndexCastUIOp::create(builder, location, builder.getI32Type(),
                                        gpu::LaneIdOp::create(builder, location, IntegerAttr()));
}

Value spirvBallotCount(OpBuilder &builder, Location location, Value flag, spirv::GroupOperation operation) {
    Type i32 = builder.getI32Type();
    Value ballot = spirv::GroupNonUniformBallotOp::create(builder, location, VectorType::get({4}, i32),
                                                          spirv::Scope::Subgroup, flag);
    return spirv::GroupNonUniformBallotBitCountOp::create(builder, location, i32, spirv::Scope::Subgroup, operation,
                                                          ballot);
}

// GLSL for OpenGL translates only ballot and add among the subgroup operations, so shuffle and min/max are built from
// ballots. Shuffle sends the value one bit per ballot, and each lane extracts its source lane's bit.
Value ballotOnlyShuffle(OpBuilder &builder, Location location, Value value, Value lane) {
    Type type = value.getType();
    Type i32 = builder.getI32Type();
    Value bits = isa<FloatType>(type) ? arith::BitcastOp::create(builder, location, i32, value).getResult() : value;
    Value one = constantI32(builder, location, 1);
    Value zero = constantI32(builder, location, 0);
    Value word = arith::ShRUIOp::create(builder, location, lane, constantI32(builder, location, 5));
    Value offset = arith::AndIOp::create(builder, location, lane, constantI32(builder, location, 31));
    Value result = zero;
    for (int64_t bit = 0; bit < 32; ++bit) {
        Value shift = constantI32(builder, location, bit);
        Value digit =
            arith::AndIOp::create(builder, location, arith::ShRUIOp::create(builder, location, bits, shift), one);
        Value set = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::ne, digit, zero);
        Value ballot = spirv::GroupNonUniformBallotOp::create(builder, location, VectorType::get({4}, i32),
                                                              spirv::Scope::Subgroup, set);
        Value source = spirv::CompositeExtractOp::create(builder, location, ballot, ArrayRef<int32_t>{3});
        for (int32_t index = 2; index >= 0; --index) {
            Value here = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::eq, word,
                                               constantI32(builder, location, index));
            source = arith::SelectOp::create(
                builder, location, here,
                spirv::CompositeExtractOp::create(builder, location, ballot, ArrayRef<int32_t>{index}), source);
        }
        Value received =
            arith::AndIOp::create(builder, location, arith::ShRUIOp::create(builder, location, source, offset), one);
        result =
            arith::OrIOp::create(builder, location, result, arith::ShLIOp::create(builder, location, received, shift));
    }
    return isa<FloatType>(type) ? arith::BitcastOp::create(builder, location, type, result).getResult() : result;
}

// Min and max map each value to a u32 key whose unsigned order matches the requested order, then pick the smallest
// key one bit at a time from the top: a bit of the result is 1 only when no remaining candidate has a 0 there.
Value ballotOnlyReduce(OpBuilder &builder, Location location, Value value, SubgroupReduction reduction) {
    Type type = value.getType();
    Type i32 = builder.getI32Type();
    const bool floating = isa<FloatType>(type);
    const bool maximum = reduction == SubgroupReduction::Max || reduction == SubgroupReduction::UMax;
    const bool signedInteger = reduction == SubgroupReduction::Min || reduction == SubgroupReduction::Max;
    Value signBit = constantI32(builder, location, INT32_MIN);
    Value allOnes = constantI32(builder, location, -1);
    Value key = floating ? arith::BitcastOp::create(builder, location, i32, value).getResult() : value;
    if (floating) {
        Value negative = arith::ShRSIOp::create(builder, location, key, constantI32(builder, location, 31));
        key = arith::XOrIOp::create(builder, location, key, arith::OrIOp::create(builder, location, negative, signBit));
    } else if (signedInteger) {
        key = arith::XOrIOp::create(builder, location, key, signBit);
    }
    if (maximum)
        key = arith::XOrIOp::create(builder, location, key, allOnes);
    Value result = constantI32(builder, location, 0);
    Value candidate = arith::ConstantIntOp::create(builder, location, 1, 1);
    Value one = constantI32(builder, location, 1);
    Value zero = constantI32(builder, location, 0);
    for (int64_t bit = 31; bit >= 0; --bit) {
        Value shift = constantI32(builder, location, bit);
        Value digit =
            arith::AndIOp::create(builder, location, arith::ShRUIOp::create(builder, location, key, shift), one);
        Value digitZero = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::eq, digit, zero);
        Value zeros =
            spirvBallotCount(builder, location, arith::AndIOp::create(builder, location, candidate, digitZero),
                             spirv::GroupOperation::Reduce);
        Value resultOne = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::eq, zeros, zero);
        result =
            arith::OrIOp::create(builder, location, result,
                                 arith::SelectOp::create(builder, location, resultOne,
                                                         arith::ShLIOp::create(builder, location, one, shift), zero));
        candidate = arith::AndIOp::create(builder, location, candidate,
                                          arith::XOrIOp::create(builder, location, digitZero, resultOne));
    }
    if (maximum)
        result = arith::XOrIOp::create(builder, location, result, allOnes);
    if (floating) {
        Value positive = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::slt, result, zero);
        result = arith::SelectOp::create(builder, location, positive,
                                         arith::XOrIOp::create(builder, location, result, signBit),
                                         arith::XOrIOp::create(builder, location, result, allOnes));
        return arith::BitcastOp::create(builder, location, type, result);
    }
    if (signedInteger)
        result = arith::XOrIOp::create(builder, location, result, signBit);
    return result;
}

Value lowerSpirvSubgroup(OpBuilder &builder, Operation *operation, bool ballotOnly) {
    Location location = operation->getLoc();
    Type i32 = builder.getI32Type();
    if (isa<SubgroupSizeOp>(operation))
        return arith::IndexCastUIOp::create(builder, location, i32,
                                            gpu::SubgroupSizeOp::create(builder, location, IntegerAttr()));
    if (isa<SubgroupLaneOp>(operation))
        return spirvLane(builder, location);
    if (auto shuffle = dyn_cast<SubgroupShuffleOp>(operation); shuffle && ballotOnly)
        return ballotOnlyShuffle(builder, location, shuffle.getValue(), shuffle.getLane());
    if (auto reduce = dyn_cast<SubgroupReduceOp>(operation);
        reduce && ballotOnly && reduce.getReduction() != SubgroupReduction::Add)
        return ballotOnlyReduce(builder, location, reduce.getValue(), reduce.getReduction());
    if (auto shuffle = dyn_cast<SubgroupShuffleOp>(operation))
        return spirv::GroupNonUniformShuffleOp::create(builder, location, shuffle.getType(), spirv::Scope::Subgroup,
                                                       shuffle.getValue(), shuffle.getLane());
    if (auto reduce = dyn_cast<SubgroupReduceOp>(operation)) {
        Value value = reduce.getValue();
        const bool floating = isa<FloatType>(value.getType());
        switch (reduce.getReduction()) {
        case SubgroupReduction::Add:
            return floating ? spirvReduce<spirv::GroupNonUniformFAddOp>(builder, location, value)
                            : spirvReduce<spirv::GroupNonUniformIAddOp>(builder, location, value);
        case SubgroupReduction::Min:
            return floating ? spirvReduce<spirv::GroupNonUniformFMinOp>(builder, location, value)
                            : spirvReduce<spirv::GroupNonUniformSMinOp>(builder, location, value);
        case SubgroupReduction::Max:
            return floating ? spirvReduce<spirv::GroupNonUniformFMaxOp>(builder, location, value)
                            : spirvReduce<spirv::GroupNonUniformSMaxOp>(builder, location, value);
        case SubgroupReduction::UMin:
            return spirvReduce<spirv::GroupNonUniformUMinOp>(builder, location, value);
        case SubgroupReduction::UMax:
            return spirvReduce<spirv::GroupNonUniformUMaxOp>(builder, location, value);
        }
        llvm_unreachable("unknown subgroup reduction");
    }
    auto count = cast<SubgroupCountOp>(operation);
    return spirvBallotCount(builder, location, count.getFlag(),
                            count.getExclusive() ? spirv::GroupOperation::ExclusiveScan
                                                 : spirv::GroupOperation::Reduce);
}

struct LowerGpuSynchronizationPass final : PassWrapper<LowerGpuSynchronizationPass, OperationPass<>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGpuSynchronizationPass)

    LowerGpuSynchronizationPass() = default;
    LowerGpuSynchronizationPass(bool spirv, bool ballotOnly) {
        spirvTarget = spirv;
        ballotOnlySubgroups = ballotOnly;
    }
    LowerGpuSynchronizationPass(const LowerGpuSynchronizationPass &other) : PassWrapper(other) {}

    StringRef getArgument() const final { return "vernon-lower-gpu-synchronization"; }
    StringRef getDescription() const final {
        return "Lower workgroup storage, barriers and subgroup operations to NVVM or SPIR-V";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<gpu::GPUDialect, LLVM::LLVMDialect, memref::MemRefDialect, NVVM::NVVMDialect,
                        spirv::SPIRVDialect>();
    }

    void runOnOperation() override {
        Operation *root = getOperation();
        IRRewriter rewriter(root->getContext());
        WalkResult projectionCheck = root->walk([&](Operation *operation) {
            if (!isa<LoadOp, StoreOp, AtomicOp>(operation))
                return WalkResult::advance();
            Value storage = isa<StoreOp>(operation) ? operation->getOperand(1) : operation->getOperand(0);
            auto view = dyn_cast<TensorViewType>(storage.getType());
            if (!view || view.getAddressSpace() != "workgroup")
                return WalkResult::advance();
            operation->emitError("workgroup storage operation reached synchronization lowering before projection");
            return WalkResult::interrupt();
        });
        if (projectionCheck.wasInterrupted())
            return signalPassFailure();

        SmallVector<WorkgroupAllocOp> allocations;
        SmallVector<PhysicalLoadOp> physicalLoads;
        SmallVector<PhysicalStoreOp> physicalStores;
        SmallVector<PhysicalAtomicOp> physicalAtomics;
        SmallVector<BarrierOp> barriers;
        root->walk([&](WorkgroupAllocOp op) { allocations.push_back(op); });
        root->walk([&](PhysicalLoadOp op) {
            if (cast<TensorViewType>(op.getStorage().getType()).getAddressSpace() == "workgroup")
                physicalLoads.push_back(op);
        });
        root->walk([&](PhysicalStoreOp op) {
            if (cast<TensorViewType>(op.getStorage().getType()).getAddressSpace() == "workgroup")
                physicalStores.push_back(op);
        });
        root->walk([&](PhysicalAtomicOp op) {
            if (cast<TensorViewType>(op.getStorage().getType()).getAddressSpace() == "workgroup")
                physicalAtomics.push_back(op);
        });
        root->walk([&](BarrierOp op) { barriers.push_back(op); });

        DenseMap<Value, Value> loweredStorage;
        for (WorkgroupAllocOp op : allocations) {
            TensorViewType type = op.getResult().getType();
            if (type.getAddressSpace() != "workgroup") {
                op.emitError("expected a workgroup TensorView result type");
                return signalPassFailure();
            }
            Attribute memorySpace;
            if (spirvTarget)
                memorySpace = spirv::StorageClassAttr::get(root->getContext(), spirv::StorageClass::Workgroup);
            else
                memorySpace = gpu::AddressSpaceAttr::get(root->getContext(), gpu::AddressSpace::Workgroup);
            int64_t elementCount = 1;
            for (int64_t extent : type.getShape())
                elementCount *= extent;
            MemRefType memref =
                MemRefType::get({elementCount}, type.getElementType(), MemRefLayoutAttrInterface{}, memorySpace);
            Value replacement;
            if (spirvTarget) {
                rewriter.setInsertionPoint(op);
                replacement = memref::AllocOp::create(rewriter, op.getLoc(), memref);
            } else {
                gpu::GPUFuncOp function = op->getParentOfType<gpu::GPUFuncOp>();
                if (!function) {
                    op.emitError("workgroup allocation must be inside a GPU function");
                    return signalPassFailure();
                }
                const unsigned attributionIndex = function.getNumWorkgroupAttributions();
                replacement = function.addWorkgroupAttribution(memref, op.getLoc());
                // Aggregate leaves can be vectorized after this pass.  Give
                // shared globals the maximum portable vector alignment so an
                // adjacent byte-sized leaf cannot leave a vector load based
                // at only scalar alignment on NVPTX.
                function.setWorkgroupAttributionAttr(attributionIndex, LLVM::LLVMDialect::getAlignAttrName(),
                                                     rewriter.getI64IntegerAttr(16));
            }
            loweredStorage.insert({op.getResult(), replacement});
        }
        auto requireAllocation = [&](Operation *operation, Value storage) {
            if (loweredStorage.find(storage) != loweredStorage.end())
                return true;
            operation->emitError("workgroup storage must originate from vernon.workgroup_alloc");
            signalPassFailure();
            return false;
        };
        for (PhysicalLoadOp op : physicalLoads)
            if (!requireAllocation(op, op.getStorage()))
                return;
        for (PhysicalStoreOp op : physicalStores)
            if (!requireAllocation(op, op.getStorage()))
                return;
        for (PhysicalAtomicOp op : physicalAtomics)
            if (!requireAllocation(op, op.getStorage()))
                return;
        for (PhysicalLoadOp op : physicalLoads) {
            rewriter.setInsertionPoint(op);
            rewriter.replaceOpWithNewOp<memref::LoadOp>(op, loweredStorage.lookup(op.getStorage()), op.getIndex());
        }
        for (PhysicalStoreOp op : physicalStores) {
            rewriter.setInsertionPoint(op);
            memref::StoreOp::create(rewriter, op.getLoc(), op.getValue(), loweredStorage.lookup(op.getStorage()),
                                    op.getIndex());
            rewriter.eraseOp(op);
        }
        for (PhysicalAtomicOp op : physicalAtomics) {
            arith::AtomicRMWKind kind = op.getAtomicKind() == "add"
                                            ? (isa<FloatType>(op.getValue().getType()) ? arith::AtomicRMWKind::addf
                                                                                       : arith::AtomicRMWKind::addi)
                                        : op.getAtomicKind() == "min"  ? arith::AtomicRMWKind::mins
                                        : op.getAtomicKind() == "max"  ? arith::AtomicRMWKind::maxs
                                        : op.getAtomicKind() == "umin" ? arith::AtomicRMWKind::minu
                                        : op.getAtomicKind() == "umax" ? arith::AtomicRMWKind::maxu
                                                                       : arith::AtomicRMWKind::assign;
            rewriter.setInsertionPoint(op);
            auto replacement = memref::AtomicRMWOp::create(rewriter, op.getLoc(), kind, op.getValue(),
                                                           loweredStorage.lookup(op.getStorage()), op.getIndex());
            if (Attribute implementation = op->getAttr(kAtomicImplementationAttrName))
                replacement->setAttr(kAtomicImplementationAttrName, implementation);
            rewriter.replaceOp(op, replacement.getResult());
        }
        for (WorkgroupAllocOp op : allocations)
            rewriter.eraseOp(op);
        for (BarrierOp op : barriers) {
            rewriter.setInsertionPoint(op);
            if (spirvTarget && op.getScope() == "device") {
                // The workgroup's invocations synchronize, and the device memory they wrote before it, as well as
                // their workgroup memory, is visible to them after it. CUDA's and the CPU's workgroup barrier
                // already orders device memory within the workgroup.
                auto workgroup = spirv::Scope::Workgroup;
                auto semantics = spirv::MemorySemantics::AcquireRelease | spirv::MemorySemantics::WorkgroupMemory |
                                 spirv::MemorySemantics::UniformMemory;
                rewriter.replaceOpWithNewOp<spirv::ControlBarrierOp>(op, workgroup, workgroup, semantics);
            } else {
                rewriter.replaceOpWithNewOp<gpu::BarrierOp>(op);
            }
        }
        SmallVector<Operation *> subgroupOperations;
        root->walk([&](Operation *operation) {
            if (isSubgroupOperation(operation))
                subgroupOperations.push_back(operation);
        });
        for (Operation *operation : subgroupOperations) {
            auto reduce = dyn_cast<SubgroupReduceOp>(operation);
            const bool emulated = ballotOnlySubgroups && (isa<SubgroupShuffleOp>(operation) ||
                                                          (reduce && reduce.getReduction() != SubgroupReduction::Add));
            if (emulated && operation->getOperand(0).getType().getIntOrFloatBitWidth() != 32) {
                operation->emitError("this target builds subgroup shuffles and min/max reductions from 32-bit "
                                     "ballots, so they take i32 or f32 values");
                return signalPassFailure();
            }
        }
        for (Operation *operation : subgroupOperations) {
            rewriter.setInsertionPoint(operation);
            rewriter.replaceOp(operation, spirvTarget ? lowerSpirvSubgroup(rewriter, operation, ballotOnlySubgroups)
                                                      : lowerCudaSubgroup(rewriter, operation));
        }
    }

    Option<bool> spirvTarget{*this, "spirv", llvm::cl::desc("Lower to SPIR-V instead of NVVM"), llvm::cl::init(false)};
    Option<bool> ballotOnlySubgroups{*this, "ballot-only-subgroups",
                                     llvm::cl::desc("Build shuffle and min/max from ballot and add"),
                                     llvm::cl::init(false)};
};

} // namespace

std::unique_ptr<Pass> createVernonLowerGPUSynchronizationPass(bool spirv, bool ballotOnlySubgroups) {
    return std::make_unique<LowerGpuSynchronizationPass>(spirv, ballotOnlySubgroups);
}

void registerVernonLowerGPUSynchronizationPass() { PassRegistration<LowerGpuSynchronizationPass>(); }

} // namespace mlir::vernon
