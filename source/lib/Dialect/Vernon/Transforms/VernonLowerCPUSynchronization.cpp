#include "mlir/Dialect/Vernon/Transforms/VernonLowerSynchronization.h"

#include "VernonCpuWorkgroupABI.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/Dialect/Vernon/IR/VernonAttrs.h"
#include "mlir/Dialect/Vernon/IR/VernonValueAbi.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace mlir::vernon {
namespace {

// Marks the subgroup emulation's scratch, which the portable workgroup storage limit does not count: GPU targets
// exchange subgroup values without workgroup storage.
constexpr llvm::StringLiteral kSubgroupScratchAttrName = "vernon.subgroup_scratch";

struct CpuAllocation {
    uint64_t site{};
    uint64_t elementBytes{};
    uint64_t totalBytes{};
    uint64_t alignment{};
};

struct CpuSynchronizationOps {
    SmallVector<WorkgroupAllocOp> allocations;
    SmallVector<PhysicalLoadOp> loads;
    SmallVector<PhysicalStoreOp> stores;
    SmallVector<PhysicalAtomicOp> atomics;
    SmallVector<BarrierOp> barriers;
};

LogicalResult collectCpuSynchronizationOps(Operation *root, CpuSynchronizationOps &ops) {
    WalkResult projectionCheck = root->walk([&](Operation *operation) {
        if (!isa<LoadOp, StoreOp, AtomicOp>(operation))
            return WalkResult::advance();
        Value storage = isa<StoreOp>(operation) ? operation->getOperand(1) : operation->getOperand(0);
        auto view = dyn_cast<TensorViewType>(storage.getType());
        if (!view || view.getAddressSpace() != "workgroup")
            return WalkResult::advance();
        operation->emitError("workgroup storage operation reached CPU synchronization lowering before projection");
        return WalkResult::interrupt();
    });
    if (projectionCheck.wasInterrupted())
        return failure();

    root->walk([&](WorkgroupAllocOp op) { ops.allocations.push_back(op); });
    root->walk([&](PhysicalLoadOp op) {
        if (cast<TensorViewType>(op.getStorage().getType()).getAddressSpace() == "workgroup")
            ops.loads.push_back(op);
    });
    root->walk([&](PhysicalStoreOp op) {
        if (cast<TensorViewType>(op.getStorage().getType()).getAddressSpace() == "workgroup")
            ops.stores.push_back(op);
    });
    root->walk([&](PhysicalAtomicOp op) {
        if (cast<TensorViewType>(op.getStorage().getType()).getAddressSpace() == "workgroup")
            ops.atomics.push_back(op);
    });
    root->walk([&](BarrierOp op) { ops.barriers.push_back(op); });
    return success();
}

func::FuncOp declareCpuHelper(ModuleOp module, StringRef name, FunctionType type) {
    if (Operation *existing = SymbolTable::lookupSymbolIn(module, name))
        return dyn_cast<func::FuncOp>(existing);
    OpBuilder builder(module.getBodyRegion());
    builder.setInsertionPointToStart(module.getBody());
    func::FuncOp function = func::FuncOp::create(builder, module.getLoc(), name, type);
    function.setPrivate();
    function->setAttr("llvm.linkage", LLVM::LinkageAttr::get(module.getContext(), LLVM::Linkage::External));
    return function;
}

// A CPU subgroup is 32 consecutive workgroup-linear lanes. Each collective operation publishes the lane's value in
// workgroup scratch, waits at a barrier, reads its subgroup's values in lane order, and waits again so that the next
// operation cannot overwrite a value a peer has yet to read. Validation guarantees whole subgroups and
// workgroup-uniform control flow, so every lane reaches both barriers.
LogicalResult expandCpuSubgroups(func::FuncOp function, IRRewriter &rewriter, func::FuncOp laneHelper) {
    constexpr int64_t subgroupSize = 32;
    SmallVector<Operation *> operations;
    unsigned scratchBits = 32;
    function.walk([&](Operation *operation) {
        if (!isSubgroupOperation(operation))
            return;
        operations.push_back(operation);
        if (isa<SubgroupReduceOp, SubgroupShuffleOp>(operation))
            scratchBits = std::max(scratchBits, operation->getOperand(0).getType().getIntOrFloatBitWidth());
    });
    if (operations.empty())
        return success();
    auto workgroup = function->getAttrOfType<DenseI32ArrayAttr>(kWorkgroupSizeAttrName);
    if (!workgroup || workgroup.size() != 3)
        return function.emitError("CPU subgroup emulation requires a static workgroup size");
    int64_t lanes = 1;
    for (int32_t extent : workgroup.asArrayRef())
        lanes *= extent;

    Location location = function.getLoc();
    Type bitsType = rewriter.getIntegerType(scratchBits);
    WorkgroupAllocOp scratch;
    auto index = [&](int64_t value) { return arith::ConstantIndexOp::create(rewriter, location, value).getResult(); };
    auto toBits = [&](Value value) -> Value {
        Type type = value.getType();
        if (type.isInteger(1))
            value = arith::ExtUIOp::create(rewriter, location, rewriter.getI32Type(), value);
        else if (isa<FloatType>(type))
            value = arith::BitcastOp::create(rewriter, location, rewriter.getIntegerType(type.getIntOrFloatBitWidth()),
                                             value);
        if (value.getType() != bitsType)
            value = arith::ExtUIOp::create(rewriter, location, bitsType, value);
        return value;
    };
    auto fromBits = [&](OpBuilder &builder, Value bits, Type type) -> Value {
        const unsigned width = type.isInteger(1) ? 32 : type.getIntOrFloatBitWidth();
        if (width != scratchBits)
            bits = arith::TruncIOp::create(builder, location, builder.getIntegerType(width), bits);
        return isa<FloatType>(type) ? arith::BitcastOp::create(builder, location, type, bits).getResult() : bits;
    };
    for (Operation *operation : operations) {
        rewriter.setInsertionPoint(operation);
        if (isa<SubgroupSizeOp>(operation)) {
            rewriter.replaceOp(
                operation,
                arith::ConstantOp::create(rewriter, location, rewriter.getI32IntegerAttr(subgroupSize)).getResult());
            continue;
        }
        Value linear = arith::IndexCastUIOp::create(
            rewriter, location, rewriter.getIndexType(),
            func::CallOp::create(rewriter, location, laneHelper, ValueRange{}).getResult(0));
        Value lane = arith::RemUIOp::create(rewriter, location, linear, index(subgroupSize));
        if (isa<SubgroupLaneOp>(operation)) {
            rewriter.replaceOp(
                operation, arith::IndexCastUIOp::create(rewriter, location, rewriter.getI32Type(), lane).getResult());
            continue;
        }
        if (!scratch) {
            OpBuilder entry = OpBuilder::atBlockBegin(&function.getBody().front());
            scratch = WorkgroupAllocOp::create(
                entry, location,
                TensorViewType::get(rewriter.getContext(), bitsType, {lanes}, "read_write", "workgroup"));
            scratch->setAttr(kSubgroupScratchAttrName, rewriter.getUnitAttr());
        }
        Value base = arith::SubIOp::create(rewriter, location, linear, lane);
        PhysicalStoreOp::create(rewriter, location, toBits(operation->getOperand(0)), scratch, linear);
        BarrierOp::create(rewriter, location, "acquire_release", "workgroup");
        Type type = operation->getResult(0).getType();
        Value result;
        auto load = [&](OpBuilder &builder, Value position) {
            return PhysicalLoadOp::create(builder, location, bitsType, scratch, position).getResult();
        };
        if (auto shuffle = dyn_cast<SubgroupShuffleOp>(operation)) {
            Value source = arith::IndexCastUIOp::create(rewriter, location, rewriter.getIndexType(), shuffle.getLane());
            source = arith::AddIOp::create(rewriter, location, base,
                                           arith::RemUIOp::create(rewriter, location, source, index(subgroupSize)));
            result = fromBits(rewriter, load(rewriter, source), type);
        } else if (auto reduce = dyn_cast<SubgroupReduceOp>(operation)) {
            Value first = fromBits(rewriter, load(rewriter, base), type);
            auto loop =
                scf::ForOp::create(rewriter, location, index(1), index(subgroupSize), index(1), ValueRange{first});
            OpBuilder body = OpBuilder::atBlockBegin(loop.getBody());
            Value peer =
                fromBits(body, load(body, arith::AddIOp::create(body, location, base, loop.getInductionVar())), type);
            scf::YieldOp::create(
                body, location,
                combineSubgroupValues(body, location, reduce.getReduction(), loop.getRegionIterArg(0), peer));
            result = loop.getResult(0);
        } else {
            auto count = cast<SubgroupCountOp>(operation);
            Value zero = arith::ConstantOp::create(rewriter, location, rewriter.getI32IntegerAttr(0));
            auto loop =
                scf::ForOp::create(rewriter, location, index(0), count.getExclusive() ? lane : index(subgroupSize),
                                   index(1), ValueRange{zero});
            OpBuilder body = OpBuilder::atBlockBegin(loop.getBody());
            Value flag = fromBits(body, load(body, arith::AddIOp::create(body, location, base, loop.getInductionVar())),
                                  rewriter.getI32Type());
            scf::YieldOp::create(body, location,
                                 arith::AddIOp::create(body, location, loop.getRegionIterArg(0), flag).getResult());
            result = loop.getResult(0);
        }
        BarrierOp::create(rewriter, location, "acquire_release", "workgroup");
        rewriter.replaceOp(operation, result);
    }
    return success();
}

FailureOr<DenseMap<Value, CpuAllocation>> planCpuAllocations(SmallVectorImpl<WorkgroupAllocOp> &allocations) {
    constexpr uint64_t allocationAlignment = 16;
    constexpr uint64_t storageLimit = kMaxWorkgroupStorageLimit;
    DenseMap<Value, CpuAllocation> result;
    uint64_t nextOffset = 0;
    for (auto [site, op] : llvm::enumerate(allocations)) {
        TensorViewType type = op.getResult().getType();
        Type elementType = type.getElementType();
        if (!elementType.isIntOrFloat()) {
            op.emitError("CPU workgroup storage must be projected to scalar integer or floating-point leaves");
            return failure();
        }
        const uint64_t elementBytes = std::max<uint64_t>(1, (elementType.getIntOrFloatBitWidth() + 7) / 8);
        uint64_t elementCount = 1;
        for (int64_t extent : type.getShape()) {
            if (extent <= 0 || elementCount > UINT64_MAX / static_cast<uint64_t>(extent)) {
                op.emitError("CPU workgroup storage size overflows");
                return failure();
            }
            elementCount *= static_cast<uint64_t>(extent);
        }
        if (elementCount > UINT64_MAX / elementBytes) {
            op.emitError("CPU workgroup storage byte size overflows");
            return failure();
        }
        const uint64_t totalBytes = elementCount * elementBytes;
        if (op->hasAttr(kSubgroupScratchAttrName)) {
            result.insert({op.getResult(), CpuAllocation{site, elementBytes, totalBytes, allocationAlignment}});
            continue;
        }
        if (nextOffset > UINT64_MAX - (allocationAlignment - 1)) {
            op.emitError("CPU workgroup storage alignment overflows");
            return failure();
        }
        nextOffset = (nextOffset + allocationAlignment - 1) & ~(allocationAlignment - 1);
        if (nextOffset > storageLimit || totalBytes > storageLimit - nextOffset) {
            op.emitError() << "combined CPU workgroup storage exceeds the CPU's " << storageLimit / 1024
                           << " KiB limit";
            return failure();
        }
        nextOffset += totalBytes;
        result.insert({op.getResult(), CpuAllocation{site, elementBytes, totalBytes, allocationAlignment}});
    }
    return result;
}

class CpuSynchronizationLowering {
public:
    CpuSynchronizationLowering(Operation *root, IRRewriter &rewriter, func::FuncOp addressHelper)
        : root(root), rewriter(rewriter), addressHelper(addressHelper) {}

    // Establishes every allocation before the body runs, so an allocation failure skips the whole body. With
    // barriers, the preflight ends in its own phase, after which the runtime seals the workgroup's allocation sites;
    // without them, lanes never wait on each other, so the phase would only make the entry yield. The arena does not
    // move once allocated, so the body addresses storage from the preflight's base addresses.
    LogicalResult preflight(const DenseMap<Value, CpuAllocation> &allocations, func::FuncOp barrierHelper,
                            bool hasBarriers) {
        if (allocations.empty())
            return success();
        auto function = dyn_cast<func::FuncOp>(root);
        if (!function || !function.getBody().hasOneBlock() || function.getNumResults() != 0)
            return root->emitError("CPU workgroup allocation preflight requires a single-block void compute entry");

        // Static stack slots stay in the entry block ahead of the preflight: its barrier becomes the coroutine's first
        // suspend, and LLVM's coroutine split breaks an alloca that follows a suspend point.
        Block &entry = function.getBody().front();
        SmallVector<Operation *> stackSlots;
        llvm::SmallPtrSet<Operation *, 16> kept;
        for (Operation &operation : entry.without_terminator()) {
            auto slot = dyn_cast<LLVM::AllocaOp>(operation);
            if (!slot)
                continue;
            Operation *size = slot.getArraySize().getDefiningOp();
            if (!size || size->getBlock() != &entry || !size->hasTrait<OpTrait::ConstantLike>())
                continue;
            if (kept.insert(size).second)
                stackSlots.push_back(size);
            kept.insert(slot);
            stackSlots.push_back(slot);
        }
        SmallVector<Operation *> bodyOperations;
        for (Operation &operation : entry.without_terminator())
            if (!kept.contains(&operation))
                bodyOperations.push_back(&operation);
        for (Operation *operation : llvm::reverse(stackSlots))
            operation->moveBefore(&entry, entry.begin());
        if (stackSlots.empty())
            rewriter.setInsertionPointToStart(&entry);
        else
            rewriter.setInsertionPointAfter(stackSlots.back());
        Location location = function.getLoc();
        Type i64 = rewriter.getI64Type();
        auto constant = [&](uint64_t value) {
            return arith::ConstantOp::create(rewriter, location, i64,
                                             rewriter.getI64IntegerAttr(static_cast<int64_t>(value)));
        };
        Value ready = arith::ConstantOp::create(rewriter, location, rewriter.getI1Type(), rewriter.getBoolAttr(true));
        SmallVector<CpuAllocation> plan;
        plan.reserve(allocations.size());
        for (const auto &entry : allocations)
            plan.push_back(entry.second);
        llvm::sort(plan, [](const CpuAllocation &left, const CpuAllocation &right) { return left.site < right.site; });
        for (const CpuAllocation &allocation : plan) {
            Value raw = func::CallOp::create(rewriter, location, addressHelper,
                                             ValueRange{constant(allocation.site), constant(allocation.totalBytes),
                                                        constant(allocation.alignment), constant(0)})
                            .getResult(0);
            Value allocated = arith::CmpIOp::create(rewriter, location, arith::CmpIPredicate::ne, raw, constant(0));
            ready = arith::AndIOp::create(rewriter, location, ready, allocated);
            bases[allocation.site] = raw;
        }
        if (hasBarriers)
            func::CallOp::create(rewriter, location, barrierHelper,
                                 ValueRange{constant(std::numeric_limits<uint64_t>::max())});
        scf::IfOp execute = scf::IfOp::create(rewriter, location, ready, false);
        Operation *yield = execute.getThenRegion().front().getTerminator();
        for (Operation *operation : bodyOperations)
            operation->moveBefore(yield);
        return success();
    }

    LogicalResult lower(const CpuSynchronizationOps &ops, const DenseMap<Value, CpuAllocation> &allocations,
                        func::FuncOp barrierHelper) {
        this->allocations = &allocations;
        for (PhysicalLoadOp op : ops.loads) {
            FailureOr<Value> pointer = address(op, op.getStorage(), op.getIndex());
            if (failed(pointer))
                return failure();
            rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, op.getResult().getType(), *pointer);
        }
        for (PhysicalStoreOp op : ops.stores) {
            FailureOr<Value> pointer = address(op, op.getStorage(), op.getIndex());
            if (failed(pointer))
                return failure();
            rewriter.setInsertionPoint(op);
            LLVM::StoreOp::create(rewriter, op.getLoc(), op.getValue(), *pointer);
            rewriter.eraseOp(op);
        }
        for (PhysicalAtomicOp op : ops.atomics) {
            FailureOr<Value> pointer = address(op, op.getStorage(), op.getIndex());
            if (failed(pointer))
                return failure();
            const bool floating = isa<FloatType>(op.getValue().getType());
            LLVM::AtomicBinOp kind = op.getAtomicKind() == "add"
                                         ? (floating ? LLVM::AtomicBinOp::fadd : LLVM::AtomicBinOp::add)
                                     : op.getAtomicKind() == "min"  ? LLVM::AtomicBinOp::min
                                     : op.getAtomicKind() == "max"  ? LLVM::AtomicBinOp::max
                                     : op.getAtomicKind() == "umin" ? LLVM::AtomicBinOp::umin
                                     : op.getAtomicKind() == "umax" ? LLVM::AtomicBinOp::umax
                                                                    : LLVM::AtomicBinOp::xchg;
            rewriter.replaceOpWithNewOp<LLVM::AtomicRMWOp>(op, kind, *pointer, op.getValue(),
                                                           LLVM::AtomicOrdering::monotonic);
        }
        for (WorkgroupAllocOp op : ops.allocations)
            rewriter.eraseOp(op);
        for (size_t site = 0; site < ops.barriers.size(); ++site) {
            BarrierOp op = ops.barriers[site];
            rewriter.setInsertionPoint(op);
            auto siteValue = arith::ConstantOp::create(rewriter, op.getLoc(), rewriter.getI64Type(),
                                                       rewriter.getI64IntegerAttr(static_cast<int64_t>(site)));
            func::CallOp::create(rewriter, op.getLoc(), barrierHelper, ValueRange{siteValue});
            rewriter.eraseOp(op);
        }
        return success();
    }

private:
    FailureOr<Value> address(Operation *operation, Value storage, Value index) {
        const auto found = allocations->find(storage);
        if (found == allocations->end()) {
            operation->emitError("workgroup storage must originate from vernon.workgroup_alloc");
            return failure();
        }
        const CpuAllocation allocation = found->second;
        rewriter.setInsertionPoint(operation);
        Type i64 = rewriter.getI64Type();
        auto constant = [&](uint64_t value) {
            return arith::ConstantOp::create(rewriter, operation->getLoc(), i64,
                                             rewriter.getI64IntegerAttr(static_cast<int64_t>(value)));
        };
        Value physicalIndex = arith::IndexCastOp::create(rewriter, operation->getLoc(), i64, index);
        Value offset =
            arith::MulIOp::create(rewriter, operation->getLoc(), physicalIndex, constant(allocation.elementBytes));
        const auto base = bases.find(allocation.site);
        if (base == bases.end()) {
            operation->emitError("CPU workgroup storage has no preflight allocation");
            return failure();
        }
        Value raw = arith::AddIOp::create(rewriter, operation->getLoc(), base->second, offset);
        return LLVM::IntToPtrOp::create(rewriter, operation->getLoc(), LLVM::LLVMPointerType::get(root->getContext()),
                                        raw)
            .getResult();
    }

    Operation *root;
    IRRewriter &rewriter;
    func::FuncOp addressHelper;
    const DenseMap<Value, CpuAllocation> *allocations{};
    DenseMap<uint64_t, Value> bases;
};

struct LowerCpuSynchronizationPass final : PassWrapper<LowerCpuSynchronizationPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerCpuSynchronizationPass)

    StringRef getArgument() const override { return "vernon-lower-cpu-synchronization"; }
    StringRef getDescription() const override {
        return "Lower CPU workgroup storage and barriers to the workgroup runtime helpers";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect, scf::SCFDialect>();
    }

    void runOnOperation() override {
        ModuleOp module = getOperation();
        IRRewriter rewriter(module.getContext());
        Type i64 = rewriter.getI64Type();
        func::FuncOp addressHelper = declareCpuHelper(module, VERNON_CPU_WORKGROUP_ADDRESS_SYMBOL,
                                                      rewriter.getFunctionType({i64, i64, i64, i64}, {i64}));
        func::FuncOp barrierHelper =
            declareCpuHelper(module, VERNON_CPU_WORKGROUP_BARRIER_SYMBOL, rewriter.getFunctionType({i64}, {}));
        if (!addressHelper || !barrierHelper) {
            module.emitError("CPU workgroup helper declaration conflicts with an existing symbol");
            return signalPassFailure();
        }
        SmallVector<func::FuncOp> functions(module.getOps<func::FuncOp>());
        for (func::FuncOp function : functions) {
            if (function.isDeclaration())
                continue;
            const bool usesSubgroups = function
                                           .walk([](Operation *operation) {
                                               return isSubgroupCollective(operation) || isa<SubgroupLaneOp>(operation)
                                                          ? WalkResult::interrupt()
                                                          : WalkResult::advance();
                                           })
                                           .wasInterrupted();
            // Declared only for kernels that call it: the CPU wrapper keeps per-lane state for any kernel that does.
            func::FuncOp laneHelper = usesSubgroups ? declareCpuHelper(module, VERNON_CPU_WORKGROUP_LANE_SYMBOL,
                                                                       rewriter.getFunctionType({}, {i64}))
                                                    : func::FuncOp();
            if ((usesSubgroups && !laneHelper) || failed(expandCpuSubgroups(function, rewriter, laneHelper)))
                return signalPassFailure();
            CpuSynchronizationOps ops;
            if (failed(collectCpuSynchronizationOps(function, ops)))
                return signalPassFailure();
            FailureOr<DenseMap<Value, CpuAllocation>> allocations = planCpuAllocations(ops.allocations);
            if (failed(allocations))
                return signalPassFailure();
            CpuSynchronizationLowering lowering(function, rewriter, addressHelper);
            if (failed(lowering.preflight(*allocations, barrierHelper, !ops.barriers.empty())))
                return signalPassFailure();
            if (failed(lowering.lower(ops, *allocations, barrierHelper)))
                return signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<Pass> createVernonLowerCPUSynchronizationPass() {
    return std::make_unique<LowerCpuSynchronizationPass>();
}

void registerVernonLowerCPUSynchronizationPass() { PassRegistration<LowerCpuSynchronizationPass>(); }

} // namespace mlir::vernon
