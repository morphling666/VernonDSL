#include "compiler_frontend.h"

#include "compiler_reflection.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/Dialect/Vernon/Transforms/VernonCpuPipeline.h"
#include "mlir/Dialect/Vernon/Transforms/VernonGPUProfileABI.h"
#include "mlir/Dialect/Vernon/Transforms/VernonGraphicsBindings.h"
#include "mlir/Dialect/Vernon/Transforms/VernonInlineHelpers.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerGPUAutodiff.h"
#include "mlir/Dialect/Vernon/Transforms/VernonStorageProjection.h"
#include "mlir/Dialect/Vernon/Transforms/VernonValidation.h"
#include "mlir/Dialect/VernonProgram/IR/VernonProgram.h"
#include "mlir/Dialect/VernonProgram/Transforms/VernonProgramExecutable.h"
#include "mlir/Dialect/VernonProgram/Transforms/VernonProgramImplementation.h"
#include "mlir/Dialect/VernonProgram/Transforms/VernonProgramVjp.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <mutex>
#include <new>
#include <string>
#include <utility>

namespace vernon::compiler {

namespace {

constexpr llvm::StringLiteral kLogicalArgumentOriginAttr = "vernon.internal.logical_argument_origin";
constexpr llvm::StringLiteral kLogicalResultOriginAttr = "vernon.internal.logical_result_origin";

using StructFieldTypes = llvm::StringMap<llvm::SmallVector<mlir::Type>>;

// A struct type names its declaration, so its fields are reached through `structs`; `active` breaks malformed
// self-referencing declarations, which the verifier reports separately.
bool containsFloat(mlir::Type type, unsigned width, const StructFieldTypes &structs, llvm::StringSet<> &active) {
    auto contains = [&](mlir::Type nested) { return containsFloat(nested, width, structs, active); };
    if (auto floatType = mlir::dyn_cast<mlir::FloatType>(type))
        return floatType.getWidth() == width;
    if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type))
        return contains(shaped.getElementType());
    if (auto tensor = mlir::dyn_cast<mlir::vernon::TensorType>(type))
        return contains(tensor.getElementType());
    if (auto view = mlir::dyn_cast<mlir::vernon::TensorViewType>(type))
        return contains(view.getElementType());
    if (auto tuple = mlir::dyn_cast<mlir::TupleType>(type))
        return llvm::any_of(tuple.getTypes(), contains);
    if (auto function = mlir::dyn_cast<mlir::FunctionType>(type))
        return llvm::any_of(function.getInputs(), contains) || llvm::any_of(function.getResults(), contains);
    if (auto structType = mlir::dyn_cast<mlir::vernon::StructType>(type)) {
        const auto fields = structs.find(structType.getName());
        if (fields == structs.end() || !active.insert(structType.getName()).second)
            return false;
        const bool found = llvm::any_of(fields->second, contains);
        active.erase(structType.getName());
        return found;
    }
    return false;
}

const LogicalEntryModel *findLogicalEntry(const LogicalReflectionModel &logical, llvm::StringRef name) {
    for (const LogicalEntryModel &entry : logical.entries)
        if (entry.name == name)
            return &entry;
    return nullptr;
}

} // namespace

bool moduleUsesFloat(mlir::ModuleOp module, unsigned width) {
    // Declarations count only through a used struct type: a module may declare a struct for another target.
    StructFieldTypes structs;
    for (mlir::vernon::StructDeclOp declaration : module.getOps<mlir::vernon::StructDeclOp>()) {
        auto &fields = structs[declaration.getSymName()];
        for (mlir::Attribute fieldAttribute : declaration.getFields()) {
            llvm::StringRef spelling = mlir::cast<mlir::StringAttr>(fieldAttribute).getValue();
            const size_t separator = spelling.find(':');
            if (separator == llvm::StringRef::npos)
                continue;
            if (mlir::Type fieldType = mlir::parseType(spelling.drop_front(separator + 1), module.getContext()))
                fields.push_back(fieldType);
        }
    }
    llvm::StringSet<> active;
    auto contains = [&](mlir::Type type) { return containsFloat(type, width, structs, active); };
    bool uses = false;
    module.walk([&](mlir::Operation *operation) {
        uses = uses || llvm::any_of(operation->getOperandTypes(), contains) ||
               llvm::any_of(operation->getResultTypes(), contains);
        for (mlir::Region &region : operation->getRegions())
            for (mlir::Block &block : region)
                uses = uses || llvm::any_of(block.getArgumentTypes(), contains);
        return uses ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
    });
    return uses;
}

class CompilerFrontend {
public:
    CompilerFrontend() {
        static std::once_flag initializeLLVM;
        std::call_once(initializeLLVM, [] {
            llvm::InitializeAllTargetInfos();
            llvm::InitializeAllTargets();
            llvm::InitializeAllTargetMCs();
            llvm::InitializeAllAsmPrinters();
            llvm::InitializeAllAsmParsers();
        });
        mlir::DialectRegistry registry;
        mlir::registerAllDialects(registry);
        mlir::registerAllExtensions(registry);
        mlir::registerAllToLLVMIRTranslations(registry);
        mlir::vernon::registerVernonCpuPipelineDialects(registry);
        registry.insert<mlir::vernon::VernonDialect>();
        registry.insert<mlir::vernon::program::VernonProgramDialect>();
        context.appendDialectRegistry(registry);
    }

    mlir::MLIRContext context;
};

CompilerFrontend *createCompilerFrontend() { return new (std::nothrow) CompilerFrontend(); }

void destroyCompilerFrontend(CompilerFrontend *frontend) { delete frontend; }

mlir::MLIRContext &compilerMlirContext(CompilerFrontend &frontend) { return frontend.context; }

PreparedModule::PreparedModule(mlir::OwningOpRef<mlir::ModuleOp> module, LogicalReflectionModel logicalReflection)
    : module_(std::move(module)), logicalReflection_(std::move(logicalReflection)) {}

mlir::MLIRContext &PreparedModule::context() { return *module_->getContext(); }

mlir::OwningOpRef<mlir::ModuleOp> PreparedModule::clone() {
    return mlir::OwningOpRef<mlir::ModuleOp>(mlir::cast<mlir::ModuleOp>(module_->clone()));
}

mlir::ModuleOp PreparedModule::logicalModule() const { return *module_; }

const LogicalReflectionModel &PreparedModule::logicalReflection() const { return logicalReflection_; }

TargetPreparationProvenance::TargetPreparationProvenance(mlir::ModuleOp module, const LogicalReflectionModel &logical)
    : logical_(&logical) {
    for (mlir::func::FuncOp function : module.getOps<mlir::func::FuncOp>()) {
        const LogicalEntryModel *entry = findLogicalEntry(logical, function.getSymName());
        if (!entry)
            continue;
        mlir::Builder builder(function.getContext());
        for (unsigned index = 0; index < std::min<unsigned>(function.getNumArguments(), entry->arguments.size());
             ++index)
            function.setArgAttr(index, kLogicalArgumentOriginAttr, builder.getI64IntegerAttr(index));
        for (unsigned index = 0; index < std::min<unsigned>(function.getNumResults(), entry->results.size()); ++index)
            function.setResultAttr(index, kLogicalResultOriginAttr, builder.getI64IntegerAttr(index));
    }
}

mlir::LogicalResult TargetPreparationProvenance::mapArgument(mlir::func::FuncOp function, unsigned physicalIndex,
                                                             unsigned logicalIndex) {
    const LogicalEntryModel *entry = logical_ ? findLogicalEntry(*logical_, function.getSymName()) : nullptr;
    if (!entry || physicalIndex >= function.getNumArguments() || logicalIndex >= entry->arguments.size())
        return function.emitError("cannot record logical origin for target-prepared argument");
    function.setArgAttr(physicalIndex, kLogicalArgumentOriginAttr,
                        mlir::Builder(function.getContext()).getI64IntegerAttr(logicalIndex));
    return mlir::success();
}

mlir::LogicalResult TargetPreparationProvenance::mapResult(mlir::func::FuncOp function, unsigned physicalIndex,
                                                           unsigned logicalIndex) {
    const LogicalEntryModel *entry = logical_ ? findLogicalEntry(*logical_, function.getSymName()) : nullptr;
    if (!entry || physicalIndex >= function.getNumResults() || logicalIndex >= entry->results.size())
        return function.emitError("cannot record logical origin for target-prepared result");
    function.setResultAttr(physicalIndex, kLogicalResultOriginAttr,
                           mlir::Builder(function.getContext()).getI64IntegerAttr(logicalIndex));
    return mlir::success();
}

mlir::FailureOr<std::vector<PhysicalEntryProvenance>> TargetPreparationProvenance::resolve(mlir::ModuleOp module) {
    std::vector<PhysicalEntryProvenance> resolved;
    bool invalid = false;
    for (mlir::func::FuncOp function : module.getOps<mlir::func::FuncOp>()) {
        if (!function->getAttrOfType<mlir::StringAttr>("vernon.stage"))
            continue;
        PhysicalEntryProvenance entry;
        entry.name = function.getSymName().str();
        entry.arguments.resize(function.getNumArguments());
        entry.results.resize(function.getNumResults());
        const LogicalEntryModel *logicalEntry = logical_ ? findLogicalEntry(*logical_, function.getSymName()) : nullptr;
        for (unsigned index = 0; index < function.getNumArguments(); ++index) {
            mlir::IntegerAttr origin = function.getArgAttrOfType<mlir::IntegerAttr>(index, kLogicalArgumentOriginAttr);
            if (origin) {
                const int64_t logicalIndex = origin.getInt();
                if (!logicalEntry || logicalIndex < 0 ||
                    static_cast<uint64_t>(logicalIndex) >= logicalEntry->arguments.size()) {
                    function.emitError() << "argument #" << index << " has an invalid logical provenance index";
                    invalid = true;
                } else {
                    const LogicalValueModel &logicalValue = logicalEntry->arguments[logicalIndex];
                    entry.arguments[index] =
                        LogicalValueOrigin{static_cast<unsigned>(logicalIndex), logicalValue.sourcePath};
                }
            }
            function.removeArgAttr(index, kLogicalArgumentOriginAttr);
        }
        for (unsigned index = 0; index < function.getNumResults(); ++index) {
            if (auto origin = function.getResultAttrOfType<mlir::IntegerAttr>(index, kLogicalResultOriginAttr)) {
                const int64_t logicalIndex = origin.getInt();
                if (!logicalEntry || logicalIndex < 0 ||
                    static_cast<uint64_t>(logicalIndex) >= logicalEntry->results.size()) {
                    function.emitError() << "result #" << index << " has an invalid logical provenance index";
                    invalid = true;
                } else {
                    const LogicalValueModel &logicalValue = logicalEntry->results[logicalIndex];
                    entry.results[index] =
                        LogicalValueOrigin{static_cast<unsigned>(logicalIndex), logicalValue.sourcePath};
                }
            }
            function.removeResultAttr(index, kLogicalResultOriginAttr);
        }
        resolved.push_back(std::move(entry));
    }
    if (invalid)
        return mlir::failure();
    return resolved;
}

mlir::LogicalResult preparePortableTargetModule(mlir::ModuleOp module, TargetPreparationProvenance &,
                                                mlir::vernon::KeptHelpers keptHelpers) {
    if (mlir::failed(mlir::vernon::materializeGPUAutodiffProfileBindings(module)) ||
        mlir::failed(mlir::vernon::materializeGraphicsResourceBindings(module)))
        return mlir::failure();
    mlir::PassManager passManager(module.getContext());
    passManager.addPass(mlir::vernon::createVernonInlineHelpersPass(keptHelpers));
    passManager.addPass(mlir::vernon::createVernonLowerGPUAutodiffPass());
    if (mlir::failed(passManager.run(module)))
        return mlir::failure();
    return mlir::vernon::materializeTensorViewProjections(module);
}

mlir::FailureOr<mlir::vernon::GraphicsBindingRequests>
collectPreparedGraphicsBindingRequests(PreparedModule &prepared, std::string &diagnostics) {
    mlir::OwningOpRef<mlir::ModuleOp> module = prepared.clone();
    mlir::ScopedDiagnosticHandler handler(
        module->getContext(), [&](mlir::Diagnostic &diagnostic) { appendDiagnostic(diagnostics, diagnostic); });
    // Argument indices in the requests must match the module that
    // preparePortableTargetModule plans, so the same bindings materialize first.
    if (mlir::failed(mlir::vernon::materializeGPUAutodiffProfileBindings(*module)))
        return mlir::failure();
    return mlir::vernon::collectGraphicsBindingRequests(*module);
}

mlir::FailureOr<TargetPreparationResult> prepareTargetModule(PreparedModule &prepared, const TargetPreparer &preparer) {
    TargetPreparationResult result;
    result.module = prepared.clone();
    TargetPreparationProvenance provenance(*result.module, prepared.logicalReflection());
    if (!preparer || mlir::failed(preparer(*result.module, provenance)))
        return mlir::failure();
    // Preparation may validate barriers again, so the uniformity assertions it reads go only after it.
    llvm::SmallVector<mlir::vernon::WorkgroupUniformOp> assertions;
    result.module->walk([&](mlir::vernon::WorkgroupUniformOp assertion) { assertions.push_back(assertion); });
    for (mlir::vernon::WorkgroupUniformOp assertion : assertions) {
        assertion.getResult().replaceAllUsesWith(assertion.getValue());
        assertion.erase();
    }
    mlir::FailureOr<std::vector<PhysicalEntryProvenance>> resolved = provenance.resolve(*result.module);
    if (mlir::failed(resolved))
        return mlir::failure();
    result.provenance = std::move(*resolved);
    result.entries = buildPhysicalEntryModels(*result.module, result.provenance);
    return result;
}

static VernonStatus prepareVerifiedModule(CompilerFrontend &frontend, mlir::OwningOpRef<mlir::ModuleOp> module,
                                          PreparedModulePtr &prepared, std::vector<Artifact> &artifacts,
                                          std::string &reflection, std::string &diagnostics) {
    mlir::PassManager passManager(&frontend.context);
    bool hasProgramGraph = false;
    module->walk([&](mlir::func::FuncOp function) { hasProgramGraph |= function->hasAttr("vernon_program.graph"); });
    std::optional<mlir::vernon::program::ProgramVjpOptions> programVjp;
    if (auto wrt = (*module)->getAttrOfType<mlir::ArrayAttr>("vernon_program.vjp_wrt")) {
        mlir::vernon::program::ProgramVjpOptions options;
        mlir::func::FuncOp primal;
        bool multiplePrimals = false;
        module->walk([&](mlir::func::FuncOp function) {
            if (auto graph = function->getAttrOfType<mlir::StringAttr>("vernon_program.graph");
                graph && graph.getValue() == "primal") {
                multiplePrimals |= static_cast<bool>(primal);
                if (!primal)
                    primal = function;
            }
        });
        if (!primal || multiplePrimals) {
            (*module).emitError("Program VJP request requires one primal graph");
            return VERNON_STATUS_VERIFICATION_ERROR;
        }
        llvm::SmallVector<llvm::StringRef> publicPaths;
        for (mlir::Attribute value : wrt) {
            auto name = mlir::dyn_cast<mlir::StringAttr>(value);
            if (!name) {
                (*module).emitError("Program VJP wrt paths must be strings");
                return VERNON_STATUS_VERIFICATION_ERROR;
            }
            publicPaths.push_back(name.getValue());
        }
        mlir::FailureOr<llvm::SmallVector<unsigned>> indices =
            mlir::vernon::program::resolveProgramWrtBoundaryIndices(primal, publicPaths);
        if (mlir::failed(indices))
            return VERNON_STATUS_VERIFICATION_ERROR;
        options.wrtBoundaryIndices = std::move(*indices);
        if (options.wrtBoundaryIndices.size() == publicPaths.size()) {
            for (llvm::StringRef path : publicPaths)
                options.wrtBoundaryPaths.push_back(path.str());
        } else {
            auto names = primal->getAttrOfType<mlir::ArrayAttr>("vernon_program.argument_names");
            for (unsigned index : options.wrtBoundaryIndices) {
                auto source = primal.getArgAttrOfType<mlir::StringAttr>(index, "vernon.source_name");
                if (!source && names && index < names.size())
                    source = mlir::dyn_cast<mlir::StringAttr>(names[index]);
                if (!source || source.getValue().empty()) {
                    (*module).emitError("Program VJP selected boundary has no public path");
                    return VERNON_STATUS_VERIFICATION_ERROR;
                }
                options.wrtBoundaryPaths.push_back(source.getValue().str());
            }
        }
        if (auto outputs = (*module)->getAttrOfType<mlir::ArrayAttr>("vernon_program.vjp_outputs")) {
            publicPaths.clear();
            for (mlir::Attribute value : outputs) {
                auto name = mlir::dyn_cast<mlir::StringAttr>(value);
                if (!name) {
                    (*module).emitError("Program VJP output paths must be strings");
                    return VERNON_STATUS_VERIFICATION_ERROR;
                }
                publicPaths.push_back(name.getValue());
            }
            mlir::FailureOr<llvm::SmallVector<unsigned>> outputIndices =
                mlir::vernon::program::resolveProgramCotangentBoundaryIndices(primal, publicPaths);
            if (mlir::failed(outputIndices))
                return VERNON_STATUS_VERIFICATION_ERROR;
            options.cotangentBoundaryIndices = std::move(*outputIndices);
            if (options.cotangentBoundaryIndices.size() != publicPaths.size()) {
                (*module).emitError("Program VJP does not support selecting multiple paths from one output");
                return VERNON_STATUS_VERIFICATION_ERROR;
            }
            for (llvm::StringRef path : publicPaths)
                options.cotangentBoundaryPaths.push_back(path.str());
        }
        programVjp = std::move(options);
    }
    if (hasProgramGraph) {
        if (programVjp)
            passManager.addPass(mlir::vernon::program::createVernonProgramVjpPass(std::move(*programVjp)));
        passManager.addPass(mlir::vernon::program::createVernonProgramSelectImplementationsPass());
        passManager.addPass(mlir::vernon::program::createVernonProgramBuildExecutablePass());
    }
    passManager.addPass(mlir::vernon::createVernonValidatePass());
    if (mlir::failed(passManager.run(*module)))
        return VERNON_STATUS_VERIFICATION_ERROR;

    std::string canonicalModule;
    llvm::raw_string_ostream artifactStream(canonicalModule);
    module->print(artifactStream, mlir::OpPrintingFlags().enableDebugInfo(false));
    artifacts.push_back(Artifact{"module.mlir", std::move(canonicalModule)});

    mlir::OwningOpRef<mlir::ModuleOp> reflectionModule(mlir::cast<mlir::ModuleOp>(module->clone()));
    mlir::PassManager reflectionPassManager(&frontend.context);
    reflectionPassManager.addPass(mlir::vernon::createVernonInlineHelpersPass());
    if (mlir::failed(reflectionPassManager.run(*reflectionModule)) ||
        mlir::failed(mlir::vernon::materializeGraphicsResourceBindings(*reflectionModule)))
        return VERNON_STATUS_VERIFICATION_ERROR;
    mlir::FailureOr<LogicalReflectionModel> logicalReflection = buildLogicalReflectionModel(*module);
    if (mlir::failed(logicalReflection))
        return VERNON_STATUS_VERIFICATION_ERROR;
    TargetPreparationProvenance provenance(*reflectionModule, *logicalReflection);
    mlir::FailureOr<std::vector<PhysicalEntryProvenance>> resolved = provenance.resolve(*reflectionModule);
    if (mlir::failed(resolved))
        return VERNON_STATUS_VERIFICATION_ERROR;
    std::vector<PhysicalEntryModel> physicalEntries = buildPhysicalEntryModels(*reflectionModule, *resolved);
    mlir::FailureOr<std::string> builtReflection =
        buildReflection(*reflectionModule, *logicalReflection, physicalEntries, *resolved);
    if (mlir::failed(builtReflection))
        return VERNON_STATUS_VERIFICATION_ERROR;
    reflection = std::move(*builtReflection);
    mlir::OwningOpRef<mlir::ModuleOp> targetNeutralModule(mlir::cast<mlir::ModuleOp>(module->clone()));
    prepared.reset(new (std::nothrow) PreparedModule(std::move(targetNeutralModule), std::move(*logicalReflection)));
    if (!prepared) {
        diagnostics = "failed to allocate prepared compiler module";
        return VERNON_STATUS_INTERNAL_ERROR;
    }
    return VERNON_STATUS_OK;
}

static VernonStatus parseAndVerifyMlir(CompilerFrontend &frontend, const char *source, size_t sourceSize,
                                       mlir::OwningOpRef<mlir::ModuleOp> &module) {
    llvm::StringRef text(source ? source : "", sourceSize);
    mlir::ParserConfig parserConfig(&frontend.context, /*verifyAfterParse=*/false);
    module = mlir::parseSourceString<mlir::ModuleOp>(text, parserConfig);
    if (!module)
        return VERNON_STATUS_PARSE_ERROR;
    if (mlir::failed(mlir::verify(*module)))
        return VERNON_STATUS_VERIFICATION_ERROR;
    return VERNON_STATUS_OK;
}

VernonStatus verifyMlir(CompilerFrontend &frontend, const char *source, size_t sourceSize, std::string &diagnostics) {
    mlir::ScopedDiagnosticHandler handler(
        &frontend.context, [&](mlir::Diagnostic &diagnostic) { appendDiagnostic(diagnostics, diagnostic); });
    mlir::OwningOpRef<mlir::ModuleOp> module;
    return parseAndVerifyMlir(frontend, source, sourceSize, module);
}

VernonStatus prepareMlir(CompilerFrontend &frontend, const char *source, size_t sourceSize, PreparedModulePtr &prepared,
                         std::vector<Artifact> &artifacts, std::string &reflection, std::string &diagnostics) {
    mlir::ScopedDiagnosticHandler handler(
        &frontend.context, [&](mlir::Diagnostic &diagnostic) { appendDiagnostic(diagnostics, diagnostic); });
    mlir::OwningOpRef<mlir::ModuleOp> module;
    if (VernonStatus status = parseAndVerifyMlir(frontend, source, sourceSize, module); status != VERNON_STATUS_OK)
        return status;
    return prepareVerifiedModule(frontend, std::move(module), prepared, artifacts, reflection, diagnostics);
}

VernonStatus prepareProgramModule(CompilerFrontend &frontend, mlir::OwningOpRef<mlir::ModuleOp> module,
                                  PreparedModulePtr &prepared, std::vector<Artifact> &artifacts,
                                  std::string &reflection, std::string &diagnostics) {
    mlir::ScopedDiagnosticHandler handler(
        &frontend.context, [&](mlir::Diagnostic &diagnostic) { appendDiagnostic(diagnostics, diagnostic); });
    if (!module) {
        diagnostics = "Program module must be valid";
        return VERNON_STATUS_INVALID_ARGUMENT;
    }
    if (mlir::failed(mlir::verify(*module)))
        return VERNON_STATUS_VERIFICATION_ERROR;
    return prepareVerifiedModule(frontend, std::move(module), prepared, artifacts, reflection, diagnostics);
}

} // namespace vernon::compiler
