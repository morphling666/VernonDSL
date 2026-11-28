#include "mlir/Dialect/Vernon/Transforms/VernonInlineHelpers.h"

#include "VernonCpuLoweringUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::vernon {
namespace {

bool isRoot(func::FuncOp function) {
    return function->hasAttr("vernon.entry") || function->hasAttr("vernon_program.graph");
}

bool passesHelperType(Type type) {
    if (isa<IntegerType, FloatType, IndexType>(type))
        return true;
    // A local value crosses a call as a first-class LLVM aggregate; even after LLVM inlines the call, a large one
    // leaves insert/extract chains that optimization and instruction selection handle slowly.
    constexpr int64_t kMaximumPassedElements = 16;
    if (auto vector = dyn_cast<VectorType>(type))
        return vector.hasStaticShape() && vector.getNumElements() <= kMaximumPassedElements &&
               passesHelperType(vector.getElementType());
    if (auto tensor = dyn_cast<RankedTensorType>(type))
        return tensor.hasStaticShape() && tensor.getNumElements() <= kMaximumPassedElements &&
               passesHelperType(tensor.getElementType());
    if (auto tuple = dyn_cast<TupleType>(type))
        return llvm::all_of(tuple.getTypes(), passesHelperType);
    if (isa<StructType>(type))
        return true;
    // Workgroup views are planned per entry by the synchronization lowering.
    if (auto view = dyn_cast<TensorViewType>(type))
        return view.getAddressSpace() == "device";
    return false;
}

bool keepsHelperOperation(Operation *operation) {
    if (isa<func::CallOp, func::ReturnOp>(operation) || !isa<VernonDialect>(operation->getDialect()))
        return true;
    if (auto intrinsic = dyn_cast<IntrinsicOp>(operation))
        return classifyCpuIntrinsic(intrinsic.getName()) == CpuIntrinsicKind::SharedValue;
    return isa<StructCreateOp, StructGetOp, TupleCreateOp, TupleGetOp, TensorGetOp, SwizzleOp, GetShapeOp, LoadOp,
               StoreOp, AtomicOp, PhysicalLoadOp, PhysicalStoreOp, PhysicalAtomicOp>(operation);
}

// `vernon.ad.*` function attributes such as the planning policy configure differentiation and appear on every
// Program stage; differentiated code is what carries `vernon.autodiff_*` roles and gradients.
bool hasAutodiffMarker(ArrayRef<NamedAttribute> attributes) {
    return llvm::any_of(attributes, [](NamedAttribute attribute) {
        return attribute.getName().getValue().starts_with("vernon.autodiff");
    });
}

bool keepsAnyHelper(ModuleOp module) {
    if (module->hasAttr("vernon.ad_profile") || hasAutodiffMarker(module->getAttrs()))
        return false;
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
        if (function->hasAttr("vernon_program.graph") || hasAutodiffMarker(function->getAttrs()))
            return false;
        for (ArrayAttr attributes : {function.getArgAttrsAttr(), function.getResAttrsAttr()})
            if (attributes && llvm::any_of(attributes.getAsRange<DictionaryAttr>(), [](DictionaryAttr dictionary) {
                    return dictionary && hasAutodiffMarker(dictionary.getValue());
                }))
                return false;
    }
    return !module
                .walk([](Operation *operation) {
                    StringRef name = operation->getName().getStringRef();
                    return name.starts_with("vernon.ad.") || name.starts_with("vernon.cpu_ad.")
                               ? WalkResult::interrupt()
                               : WalkResult::advance();
                })
                .wasInterrupted();
}

class HelperInliner {
public:
    HelperInliner(ModuleOp module, KeptHelpers keptHelpers)
        : module(module), keptHelpers(keepsAnyHelper(module) ? keptHelpers : KeptHelpers::None) {}

    LogicalResult run() {
        module.walk([&](func::CallOp call) {
            ++callSites[call.getCalleeAttr().getAttr()];
            if (auto caller = call->getParentOfType<func::FuncOp>(); caller && !isRoot(caller))
                calledFromHelpers.insert(call.getCalleeAttr().getAttr());
        });
        for (func::FuncOp function : module.getOps<func::FuncOp>())
            if (failed(inlineCalls(function)))
                return failure();
        for (func::FuncOp function : llvm::make_early_inc_range(module.getOps<func::FuncOp>()))
            if (!isRoot(function) && !kept.contains(function))
                function.erase();
        return success();
    }

private:
    enum class State { InProgress, Inlined };

    // Called after `helper`'s own calls are resolved, so the calls left in it name helpers it keeps.
    bool keeps(func::FuncOp helper) {
        if (keptHelpers == KeptHelpers::None || callSites.lookup(helper.getSymNameAttr()) < 2 ||
            (keptHelpers == KeptHelpers::EntryCalled && calledFromHelpers.contains(helper.getSymNameAttr())) ||
            !llvm::all_of(helper.getArgumentTypes(), passesHelperType) ||
            !llvm::all_of(helper.getResultTypes(), passesHelperType))
            return false;
        return !helper.getBody()
                    .walk([](Operation *operation) {
                        return keepsHelperOperation(operation) ? WalkResult::advance() : WalkResult::interrupt();
                    })
                    .wasInterrupted();
    }

    // Callees are resolved first, so each call clones a body free of the calls it does not keep once.
    LogicalResult inlineCalls(func::FuncOp function) {
        if (const auto state = states.find(function); state != states.end())
            return success(state->second == State::Inlined);
        states[function] = State::InProgress;
        SmallVector<func::CallOp> calls;
        function.walk([&](func::CallOp call) { calls.push_back(call); });
        for (func::CallOp call : calls) {
            func::FuncOp callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
            if (!callee)
                return call.emitError() << "cannot resolve helper '" << call.getCallee() << "'";
            if (callee->hasAttr("vernon.entry"))
                return call.emitError("Vernon entry functions cannot be called");
            if (const auto state = states.find(callee); state != states.end() && state->second == State::InProgress)
                return call.emitError("recursive helper calls are forbidden");
            if (!llvm::hasSingleElement(callee.getBody()))
                return call.emitError("helper inlining requires a single function block");
            auto returnOp = dyn_cast<func::ReturnOp>(callee.front().getTerminator());
            if (!returnOp)
                return call.emitError("helper function has no func.return terminator");
            if (failed(inlineCalls(callee)))
                return failure();
            if (const auto decision = keepDecisions.try_emplace(callee, false); decision.second)
                decision.first->second = keeps(callee);
            if (keepDecisions.lookup(callee)) {
                kept.insert(callee);
                continue;
            }

            IRMapping mapping;
            mapping.map(callee.getArguments(), call.getOperands());
            OpBuilder builder(call);
            for (Operation &operation : callee.front().without_terminator())
                builder.clone(operation, mapping);
            SmallVector<Value> replacements;
            for (Value value : returnOp.getOperands())
                replacements.push_back(mapping.lookupOrDefault(value));
            call->replaceAllUsesWith(replacements);
            call.erase();
        }
        states[function] = State::Inlined;
        return success();
    }

    ModuleOp module;
    const KeptHelpers keptHelpers;
    DenseMap<Operation *, State> states;
    DenseMap<Attribute, unsigned> callSites;
    DenseSet<Attribute> calledFromHelpers;
    DenseMap<Operation *, bool> keepDecisions;
    DenseSet<Operation *> kept;
};

struct VernonInlineHelpersPass final : PassWrapper<VernonInlineHelpersPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VernonInlineHelpersPass)

    VernonInlineHelpersPass() = default;
    explicit VernonInlineHelpersPass(KeptHelpers keptHelpers) { this->keptHelpers = keptHelpers; }
    VernonInlineHelpersPass(const VernonInlineHelpersPass &other) : PassWrapper(other) {}

    StringRef getArgument() const final { return "vernon-inline-helpers"; }
    StringRef getDescription() const final { return "Inline shared Vernon helper functions into their callers"; }

    void runOnOperation() override {
        if (failed(inlineVernonHelpers(getOperation(), keptHelpers)))
            signalPassFailure();
    }

    Option<KeptHelpers> keptHelpers{
        *this, "kept-helpers", llvm::cl::desc("Which helpers called from several sites stay functions"),
        llvm::cl::init(KeptHelpers::None),
        llvm::cl::values(
            clEnumValN(KeptHelpers::None, "none", "Inline every helper"),
            clEnumValN(KeptHelpers::Shared, "shared", "Keep every shared helper"),
            clEnumValN(KeptHelpers::EntryCalled, "entry-called", "Keep shared helpers only entries call"))};
};

} // namespace

LogicalResult inlineVernonHelpers(ModuleOp module, KeptHelpers keptHelpers) {
    return HelperInliner(module, keptHelpers).run();
}

std::unique_ptr<Pass> createVernonInlineHelpersPass(KeptHelpers keptHelpers) {
    return std::make_unique<VernonInlineHelpersPass>(keptHelpers);
}

void registerVernonInlineHelpersPass() { PassRegistration<VernonInlineHelpersPass>(); }

} // namespace mlir::vernon
