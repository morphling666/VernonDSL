#include "mlir/Dialect/Vernon/Transforms/VernonInlineHelpers.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::vernon {
namespace {

bool isRoot(func::FuncOp function) {
    return function->hasAttr("vernon.entry") || function->hasAttr("vernon_program.graph");
}

class HelperInliner {
public:
    explicit HelperInliner(ModuleOp module) : module(module) {}

    LogicalResult run() {
        for (func::FuncOp function : module.getOps<func::FuncOp>())
            if (failed(inlineCalls(function)))
                return failure();
        for (func::FuncOp function : llvm::make_early_inc_range(module.getOps<func::FuncOp>()))
            if (!isRoot(function))
                function.erase();
        return success();
    }

private:
    enum class State { InProgress, Inlined };

    // Callees are inlined into first, so each call clones a call-free body once.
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
    DenseMap<Operation *, State> states;
};

struct VernonInlineHelpersPass final : PassWrapper<VernonInlineHelpersPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VernonInlineHelpersPass)

    StringRef getArgument() const final { return "vernon-inline-helpers"; }
    StringRef getDescription() const final { return "Inline shared Vernon helper functions into their callers"; }

    void runOnOperation() override {
        if (failed(inlineVernonHelpers(getOperation())))
            signalPassFailure();
    }
};

} // namespace

LogicalResult inlineVernonHelpers(ModuleOp module) { return HelperInliner(module).run(); }

std::unique_ptr<Pass> createVernonInlineHelpersPass() { return std::make_unique<VernonInlineHelpersPass>(); }

void registerVernonInlineHelpersPass() { PassRegistration<VernonInlineHelpersPass>(); }

} // namespace mlir::vernon
