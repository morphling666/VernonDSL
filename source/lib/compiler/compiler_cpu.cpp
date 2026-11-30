#include "compiler_cpu.h"

#include "VernonCpuAbiWrapper.h"
#include "VernonCpuHalfConversion.h"
#include "VernonCpuWorkgroupABI.h"
#include "compiler_frontend.h"
#include "compiler_host.h"
#include "compiler_reflection.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/Dialect/Vernon/IR/VernonAttrs.h"
#include "mlir/Dialect/Vernon/IR/VernonMetadataAbi.h"
#include "mlir/Dialect/Vernon/IR/VernonValueAbi.h"
#include "mlir/Dialect/Vernon/Transforms/VernonCpuPipeline.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/RTDyldMemoryManager.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Memory.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

void *registeredCpuHelperAddress(const VernonCpuRuntimeHelpers *helpers, llvm::StringRef name) {
    if (!helpers)
        return nullptr;
    if (name == VERNON_CPU_WORKGROUP_ADDRESS_SYMBOL)
        return reinterpret_cast<void *>(helpers->workgroup_address);
    if (name == VERNON_CPU_LANE_ADDRESS_SYMBOL)
        return reinterpret_cast<void *>(helpers->lane_address);
    if (name == VERNON_CPU_WORKGROUP_BARRIER_SYMBOL)
        return reinterpret_cast<void *>(helpers->workgroup_barrier);
    if (name == VERNON_CPU_WORKGROUP_LANE_SYMBOL)
        return reinterpret_cast<void *>(helpers->workgroup_lane);
    return nullptr;
}

VernonStatus ignoreJitStaticCpuEntries(const VernonStaticCpuEntry *, size_t) { return VERNON_STATUS_OK; }

} // namespace

namespace vernon::compiler {

class CpuExecutionState {
public:
    std::unique_ptr<llvm::orc::LLJIT> jit;
    std::map<std::string, VernonCpuEntryPoint, std::less<>> entries;
    std::map<std::string, VernonCpuChunkEntryPoint, std::less<>> chunkEntries;
};

void CpuExecutionStateDeleter::operator()(CpuExecutionState *state) const { delete state; }

namespace {

mlir::FailureOr<llvm::SmallVector<llvm::StringRef>> logicalDtypes(mlir::DictionaryAttr attributes) {
    llvm::SmallVector<llvm::StringRef> result;
    if (!attributes)
        return result;
    if (auto dtypes = attributes.getAs<mlir::ArrayAttr>("vernon.abi_leaf_dtypes")) {
        for (mlir::Attribute attribute : dtypes) {
            auto dtype = mlir::dyn_cast<mlir::StringAttr>(attribute);
            if (!dtype)
                return mlir::failure();
            result.push_back(dtype.getValue());
        }
        if (!result.empty())
            return result;
    }
    if (auto sugar = attributes.getAs<mlir::StringAttr>("vernon.dtype"); sugar && !sugar.getValue().empty())
        result.push_back(sugar.getValue());
    return result;
}

bool captureCpuAbiMetadata(mlir::ModuleOp module, std::vector<vernon::CpuAbiWrapperMetadata> &entries,
                           llvm::StringRef moduleHash, std::string &diagnostics) {
    for (mlir::func::FuncOp function : module.getOps<mlir::func::FuncOp>()) {
        if (!function->hasAttr("vernon.entry"))
            continue;

        vernon::CpuAbiWrapperMetadata metadata;
        metadata.internalFunctionSymbol = function.getSymName().str();
        metadata.exportedWrapperSymbol = "__vernon_cpu_" + moduleHash.str() + "_" + function.getSymName().str();
        metadata.argumentsSize = 0;
        metadata.requiresTextureCallbacks = false;
        metadata.requiresPhases = false;
        function.walk([&](mlir::vernon::IntrinsicOp intrinsic) {
            metadata.requiresTextureCallbacks |= intrinsic.getName() == "texture_sample";
        });
        // The CPU lowering emulates each collective subgroup operation with barriers.
        function.walk([&](mlir::Operation *operation) {
            metadata.requiresPhases |=
                mlir::isa<mlir::vernon::BarrierOp, mlir::vernon::SubgroupReduceOp, mlir::vernon::SubgroupShuffleOp,
                          mlir::vernon::SubgroupCountOp>(operation);
        });

        for (unsigned index = 0; index < function.getNumArguments(); ++index) {
            mlir::Type type = function.getArgumentTypes()[index];
            mlir::DictionaryAttr attrs = function.getArgAttrDict(index);
            mlir::FailureOr<llvm::SmallVector<llvm::StringRef>> dtypes = logicalDtypes(attrs);
            if (mlir::failed(dtypes)) {
                diagnostics = "malformed CPU ABI dtype metadata in entry '" + function.getSymName().str() + "'";
                return false;
            }
            const bool metadataCarrier = attrs.get(mlir::vernon::kTensorMetadataCarrierAttrName) != nullptr;
            const bool tensorView = mlir::isa<mlir::vernon::TensorViewType>(type);
            std::optional<mlir::vernon::CpuCallPlan> valuePlan;
            if (!tensorView && !metadataCarrier)
                if (mlir::FailureOr<mlir::vernon::CpuCallPlan> plan =
                        mlir::vernon::getCpuCallPlan(type, module, *dtypes);
                    mlir::succeeded(plan))
                    valuePlan = std::move(*plan);
            const vernon::CpuAbiArgumentKind kind = tensorView        ? vernon::CpuAbiArgumentKind::TensorView
                                                    : metadataCarrier ? vernon::CpuAbiArgumentKind::MetadataCarrier
                                                    : valuePlan       ? vernon::CpuAbiArgumentKind::CanonicalValue
                                                                      : vernon::CpuAbiArgumentKind::OpaqueScalar;
            uint64_t size = 0;
            uint64_t alignment = 0;
            std::vector<vernon::CpuCallLanePacking> metadataLanes;
            std::vector<vernon::CpuCallLanePacking> innermostStrides;
            if (metadataCarrier) {
                auto dataLayout = module->getAttrOfType<mlir::StringAttr>("llvm.data_layout");
                mlir::FailureOr<std::shared_ptr<const mlir::vernon::SemanticMetadataPlan>> semantic =
                    mlir::vernon::getSemanticMetadataPlan(function);
                if (!dataLayout || mlir::failed(semantic)) {
                    diagnostics =
                        "cannot plan CPU TensorView metadata ABI in entry '" + function.getSymName().str() + "'";
                    return false;
                }
                const uint32_t indexBits = llvm::DataLayout(dataLayout.getValue()).getPointerSizeInBits();
                mlir::FailureOr<std::shared_ptr<const mlir::vernon::PhysicalMetadataPlan>> physical =
                    mlir::vernon::getPhysicalMetadataPlan(
                        **semantic, mlir::vernon::MetadataPhysicalProfile::HostMetadata, {}, indexBits);
                if (mlir::failed(physical)) {
                    diagnostics =
                        "cannot materialize CPU TensorView metadata ABI in entry '" + function.getSymName().str() + "'";
                    return false;
                }
                size = (*physical)->getBlockSize();
                alignment = (*physical)->getAbiAlignment();
                for (const mlir::vernon::PhysicalMetadataMember &member : (*physical)->getMembers()) {
                    metadataLanes.push_back({member.byteOffset, member.size});
                    if (member.semanticOrdinal >= (*semantic)->getFields().size())
                        continue;
                    const mlir::vernon::MetadataFieldIdentity &field =
                        (*semantic)->getFields()[member.semanticOrdinal].identity;
                    if (field.kind != mlir::vernon::MetadataFieldKind::Stride || !field.dimension ||
                        field.argumentIndex >= function.getNumArguments())
                        continue;
                    auto view =
                        mlir::dyn_cast<mlir::vernon::TensorViewType>(function.getArgumentTypes()[field.argumentIndex]);
                    if (view && *field.dimension + 1 == view.getShape().size())
                        innermostStrides.push_back({member.byteOffset, member.size});
                }
            } else if (valuePlan) {
                size = valuePlan->layout.size;
                alignment = valuePlan->layout.alignment;
            } else if (tensorView || mlir::vernon::isCpuOpaqueAbiType(type)) {
                mlir::FailureOr<mlir::vernon::BackendInterfaceAbiPlan> interface =
                    mlir::vernon::getBackendInterfaceAbiPlan(type, module, mlir::vernon::PhysicalAbiProfile::HostValue);
                const auto *resource =
                    mlir::succeeded(interface) ? std::get_if<mlir::vernon::ResourceBindingPlan>(&*interface) : nullptr;
                const auto *bytes =
                    mlir::succeeded(interface) ? std::get_if<mlir::vernon::ByteTransportPlan>(&*interface) : nullptr;
                if ((!resource || resource->handleSize == 0) && (!bytes || !bytes->root)) {
                    diagnostics =
                        "unsupported explicit CPU ABI contract in entry '" + function.getSymName().str() + "'";
                    return false;
                }
                size = resource ? resource->handleSize : bytes->root->size;
                alignment = resource ? resource->handleAlignment : bytes->root->alignment;
            } else {
                std::string spelling;
                llvm::raw_string_ostream stream(spelling);
                type.print(stream);
                diagnostics = "CPU ABI argument #" + std::to_string(index) + " of type " + stream.str() +
                              " has neither a canonical Value plan nor an opaque scalar contract in entry '" +
                              function.getSymName().str() + "'";
                return false;
            }
            metadata.argumentsSize = llvm::alignTo(metadata.argumentsSize, alignment);
            const auto builtin = attrs.getAs<mlir::StringAttr>("vernon.builtin");
            vernon::CpuAbiArgumentPacking packing{
                metadata.argumentsSize, size, kind, 0, builtin ? builtin.getValue().str() : std::string{}, {}, {}};
            if (packing.kind == vernon::CpuAbiArgumentKind::TensorView) {
                auto view = mlir::cast<mlir::vernon::TensorViewType>(type);
                packing.tensorRank = static_cast<uint32_t>(view.getShape().size());
                mlir::FailureOr<mlir::vernon::ValueAbiLayout> layout =
                    mlir::vernon::getValueStorageLayout(view.getElementType(), module);
                if (mlir::failed(layout)) {
                    diagnostics =
                        "invalid aggregate TensorView layout in CPU entry '" + function.getSymName().str() + "'";
                    return false;
                }
                for (const mlir::vernon::ValueAbiLeaf &leaf : layout->leaves)
                    packing.tensorLeafElementSizes.push_back(
                        std::max<uint64_t>(leaf.scalarType.getIntOrFloatBitWidth() / 8, 1));
            } else if (metadataCarrier) {
                packing.callLanes = std::move(metadataLanes);
                for (const vernon::CpuCallLanePacking &stride : innermostStrides)
                    metadata.innermostStrides.push_back({packing.offset + stride.offset, stride.size});
            } else if (packing.kind == vernon::CpuAbiArgumentKind::CanonicalValue) {
                for (const mlir::vernon::CpuCallLane &lane : valuePlan->lanes) {
                    const mlir::vernon::ValueAbiLeaf &leaf = valuePlan->layout.leaves[lane.leafIndex];
                    const uint64_t scalarSize = std::max<uint64_t>(leaf.scalarType.getIntOrFloatBitWidth() / 8, 1);
                    packing.callLanes.push_back({leaf.byteOffset + lane.scalarIndex * scalarSize, scalarSize});
                }
            } else {
                packing.callLanes.push_back({0, packing.size});
            }
            metadata.sourceArguments.push_back(packing);
            metadata.argumentsSize += packing.size;
        }

        if (function.getNumResults() == 0) {
            metadata.resultsSize = 0;
        } else {
            if (function.getNumResults() > 1) {
                diagnostics = "CPU entry '" + function.getSymName().str() + "' has more than one result";
                return false;
            }
            mlir::FailureOr<llvm::SmallVector<llvm::StringRef>> dtypes = logicalDtypes(function.getResultAttrDict(0));
            if (mlir::failed(dtypes)) {
                diagnostics = "malformed CPU ABI result dtype metadata in entry '" + function.getSymName().str() + "'";
                return false;
            }
            mlir::FailureOr<mlir::vernon::CpuCallPlan> plan =
                mlir::vernon::getCpuCallPlan(function.getResultTypes()[0], module, *dtypes);
            if (mlir::failed(plan)) {
                diagnostics =
                    "CPU ABI result has no canonical Value plan in entry '" + function.getSymName().str() + "'";
                return false;
            }
            metadata.resultsSize = plan->layout.size;
            for (const mlir::vernon::CpuCallLane &lane : plan->lanes) {
                const mlir::vernon::ValueAbiLeaf &leaf = plan->layout.leaves[lane.leafIndex];
                const uint64_t scalarSize = std::max<uint64_t>(leaf.scalarType.getIntOrFloatBitWidth() / 8, 1);
                metadata.resultCallLanes.push_back({leaf.byteOffset + lane.scalarIndex * scalarSize, scalarSize});
            }
        }
        entries.push_back(std::move(metadata));
    }
    if (entries.empty()) {
        diagnostics = "module has no CPU entry points";
        return false;
    }
    return true;
}

std::string cpuObjectFilename(const llvm::Triple &triple) {
    if (triple.isWasm())
        return "module.wasm.o";
    return triple.isOSBinFormatCOFF() ? "module.obj" : "module.o";
}

// Each IR rewrite of our own is verified before anything consumes it: the optimizer and the object emitter assume
// valid input, and addPassesToEmitFile adds no verifier of its own.
bool verifyLlvmModule(const llvm::Module &module, llvm::StringRef producer, std::string &diagnostics) {
    std::string details;
    llvm::raw_string_ostream stream(details);
    if (!llvm::verifyModule(module, &stream))
        return true;
    diagnostics = (producer + " produced invalid LLVM IR: " + details).str();
    return false;
}

bool emitCpuObject(llvm::Module &module, const std::vector<vernon::CpuAbiWrapperMetadata> &entries,
                   llvm::TargetMachine &targetMachine, std::string &object, std::string &diagnostics) {
    std::unique_ptr<llvm::Module> codegenModule = llvm::CloneModule(module);
    if (llvm::Error error = vernon::emitCpuStaticRegistration(*codegenModule, entries)) {
        diagnostics = llvm::toString(std::move(error));
        return false;
    }
    if (!verifyLlvmModule(*codegenModule, "CPU static registration", diagnostics))
        return false;
    llvm::SmallVector<char> bytes;
    llvm::raw_svector_ostream stream(bytes);
    llvm::legacy::PassManager passManager;
    if (targetMachine.addPassesToEmitFile(passManager, stream, nullptr, llvm::CodeGenFileType::ObjectFile)) {
        diagnostics = "selected CPU target cannot emit a relocatable object";
        return false;
    }
    passManager.run(*codegenModule);
    object.assign(bytes.begin(), bytes.end());
    if (object.empty()) {
        diagnostics = "CPU TargetMachine emitted an empty relocatable object";
        return false;
    }
    return true;
}

constexpr const char *kCpuRuntimeHelpers[] = {VERNON_CPU_WORKGROUP_ADDRESS_SYMBOL, VERNON_CPU_LANE_ADDRESS_SYMBOL,
                                              VERNON_CPU_WORKGROUP_BARRIER_SYMBOL, VERNON_CPU_WORKGROUP_LANE_SYMBOL};

struct CpuJitEntry {
    std::string internalSymbol;
    std::string exportedSymbol;
    bool chunked{};
};

// RuntimeDyld resolves a COFF object's image-relative relocations (its unwind tables) against its lowest section and
// its RIP-relative ones across sections, so an object's sections must lie within 2 GB of each other; an image-relative
// overflow aborts the process and a RIP-relative one is silently truncated. LLJIT's default SectionMemoryManager maps
// each kind of section separately, and once the process has grown those mappings can land gigabytes apart. This
// manager maps one block per object: code, then read-only data, then read-write data.
class ContiguousSectionMemoryManager final : public llvm::RTDyldMemoryManager {
public:
    ContiguousSectionMemoryManager() = default;
    ContiguousSectionMemoryManager(const ContiguousSectionMemoryManager &) = delete;
    ContiguousSectionMemoryManager &operator=(const ContiguousSectionMemoryManager &) = delete;

    ~ContiguousSectionMemoryManager() override {
        if (block.base())
            llvm::sys::Memory::releaseMappedMemory(block);
    }

    bool needsToReserveAllocationSpace() override { return true; }

    void reserveAllocationSpace(uintptr_t codeSize, llvm::Align codeAlign, uintptr_t roDataSize,
                                llvm::Align roDataAlign, uintptr_t rwDataSize, llvm::Align rwDataAlign) override {
        const uint64_t page = llvm::sys::Process::getPageSizeEstimate();
        // The sizes pad every section to its kind's largest alignment; the extra alignment covers the first one.
        const auto span = [page](uintptr_t size, llvm::Align align) {
            return llvm::alignTo(size + align.value(), page);
        };
        const uint64_t codeSpan = span(codeSize, codeAlign);
        const uint64_t roDataSpan = span(roDataSize, roDataAlign);
        const uint64_t rwDataSpan = span(rwDataSize, rwDataAlign);
        std::error_code error;
        block =
            llvm::sys::Memory::allocateMappedMemory(codeSpan + roDataSpan + rwDataSpan, nullptr,
                                                    llvm::sys::Memory::MF_READ | llvm::sys::Memory::MF_WRITE, error);
        if (error || !block.base()) {
            block = llvm::sys::MemoryBlock();
            return;
        }
        auto *base = static_cast<uint8_t *>(block.base());
        code = Region{base, base + codeSpan, base};
        roData = Region{code.end, code.end + roDataSpan, code.end};
        rwData = Region{roData.end, roData.end + rwDataSpan, roData.end};
    }

    uint8_t *allocateCodeSection(uintptr_t size, unsigned alignment, unsigned, llvm::StringRef) override {
        return code.take(size, alignment);
    }

    uint8_t *allocateDataSection(uintptr_t size, unsigned alignment, unsigned, llvm::StringRef,
                                 bool readOnly) override {
        return (readOnly ? roData : rwData).take(size, alignment);
    }

    bool finalizeMemory(std::string *message) override {
        if (!block.base())
            return false;
        llvm::sys::MemoryBlock codeBlock(code.begin, static_cast<size_t>(code.end - code.begin));
        llvm::sys::MemoryBlock roDataBlock(roData.begin, static_cast<size_t>(roData.end - roData.begin));
        std::error_code error =
            llvm::sys::Memory::protectMappedMemory(codeBlock, llvm::sys::Memory::MF_READ | llvm::sys::Memory::MF_EXEC);
        if (!error)
            error = llvm::sys::Memory::protectMappedMemory(roDataBlock, llvm::sys::Memory::MF_READ);
        if (error) {
            if (message)
                *message = error.message();
            return true;
        }
        llvm::sys::Memory::InvalidateInstructionCache(codeBlock.base(), codeBlock.allocatedSize());
        return false;
    }

private:
    struct Region {
        uint8_t *begin{};
        uint8_t *end{};
        uint8_t *next{};

        // Null when the reservation failed or does not hold the section, which RuntimeDyld reports as an error.
        uint8_t *take(uintptr_t size, unsigned alignment) {
            if (!next)
                return nullptr;
            const uint64_t at = llvm::alignTo(reinterpret_cast<uint64_t>(next), llvm::Align(std::max(alignment, 1U)));
            if (at + size > reinterpret_cast<uint64_t>(end))
                return nullptr;
            next = reinterpret_cast<uint8_t *>(at + size);
            return reinterpret_cast<uint8_t *>(at);
        }
    };

    llvm::sys::MemoryBlock block;
    Region code;
    Region roData;
    Region rwData;
};

llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> createCoffObjectLayer(llvm::orc::ExecutionSession &session) {
    auto layer = std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(
        session, [](const llvm::MemoryBuffer &) { return std::make_unique<ContiguousSectionMemoryManager>(); });
    // As LLJIT's own COFF layer: COFF objects do not mark their symbols' linkage as ORC expects.
    layer->setOverrideObjectFlagsWithResponsibilityFlags(true);
    layer->setAutoClaimResponsibilityForObjectSymbols(true);
    return std::unique_ptr<llvm::orc::ObjectLayer>(std::move(layer));
}

// The JIT that runs `object` in this process, with `usedHelpers` the runtime helpers the object calls; each must be
// registered.
bool jitCpuObject(const std::string &object, const llvm::Triple &triple, llvm::orc::JITTargetMachineBuilder host,
                  const llvm::DataLayout &dataLayout, const std::vector<CpuJitEntry> &entries,
                  const std::vector<const char *> &usedHelpers, const VernonCpuRuntimeHelpers *runtimeHelpers,
                  CpuExecutionStatePtr &execution, std::string &diagnostics) {
    llvm::orc::LLJITBuilder builder;
    builder.setJITTargetMachineBuilder(std::move(host)).setDataLayout(dataLayout);
    if (triple.isOSBinFormatCOFF())
        builder.setObjectLinkingLayerCreator(createCoffObjectLayer);
    auto createdJit = builder.create();
    if (!createdJit) {
        diagnostics = llvm::toString(createdJit.takeError());
        return false;
    }
    CpuExecutionStatePtr nextExecution(new CpuExecutionState());
    nextExecution->jit = std::move(*createdJit);
    llvm::orc::SymbolMap helperSymbols;
    for (const char *registry : {vernon::cpuStaticRegistrationSymbol, vernon::cpuStaticUnregistrationSymbol})
        helperSymbols[nextExecution->jit->mangleAndIntern(registry)] = {
            llvm::orc::ExecutorAddr::fromPtr(&ignoreJitStaticCpuEntries), llvm::JITSymbolFlags::Exported};
    if (triple.isOSWindows()) {
        static int windowsFltused;
        helperSymbols[nextExecution->jit->mangleAndIntern("_fltused")] = {
            llvm::orc::ExecutorAddr::fromPtr(&windowsFltused), llvm::JITSymbolFlags::Exported};
    }
    for (const char *helper : usedHelpers) {
        void *address = registeredCpuHelperAddress(runtimeHelpers, helper);
        if (!address) {
            diagnostics = std::string("CPU JIT requires runtime helper '") + helper +
                          "' but no explicit helper address is available";
            return false;
        }
        helperSymbols[nextExecution->jit->mangleAndIntern(helper)] = {llvm::orc::ExecutorAddr::fromPtr(address),
                                                                      llvm::JITSymbolFlags::Exported};
    }
    if (llvm::Error error =
            nextExecution->jit->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(helperSymbols)))) {
        diagnostics = llvm::toString(std::move(error));
        return false;
    }
    auto processSymbols = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(dataLayout.getGlobalPrefix());
    if (!processSymbols) {
        diagnostics = llvm::toString(processSymbols.takeError());
        return false;
    }
    nextExecution->jit->getMainJITDylib().addGenerator(std::move(*processSymbols));
    if (llvm::Error error = nextExecution->jit->addObjectFile(
            llvm::MemoryBuffer::getMemBufferCopy(object, cpuObjectFilename(triple)))) {
        diagnostics = llvm::toString(std::move(error));
        return false;
    }
    for (const CpuJitEntry &entry : entries) {
        auto symbol = nextExecution->jit->lookup(entry.exportedSymbol);
        if (!symbol) {
            diagnostics = llvm::toString(symbol.takeError());
            return false;
        }
        nextExecution->entries.emplace(entry.internalSymbol, symbol->toPtr<VernonCpuEntryPoint>());
        if (!entry.chunked)
            continue;
        auto chunk = nextExecution->jit->lookup(vernon::cpuChunkEntrySymbol(entry.exportedSymbol));
        if (!chunk) {
            diagnostics = llvm::toString(chunk.takeError());
            return false;
        }
        nextExecution->chunkEntries.emplace(entry.internalSymbol, chunk->toPtr<VernonCpuChunkEntryPoint>());
    }
    execution = std::move(nextExecution);
    return true;
}

} // namespace

CpuCompileResult compileCpu(PreparedModule &prepared, const CpuCodegenOptions &options,
                            std::vector<Artifact> &artifacts, std::string &reflection, std::string &diagnostics,
                            const VernonCpuRuntimeHelpers *runtimeHelpers, CpuExecutionStatePtr &execution) {
    mlir::MLIRContext &context = prepared.context();
    mlir::ScopedDiagnosticHandler handler(
        &context, [&](mlir::Diagnostic &diagnostic) { appendDiagnostic(diagnostics, diagnostic); });
    mlir::FailureOr<TargetPreparationResult> preparedTarget =
        prepareTargetModule(prepared, [&](mlir::ModuleOp module, TargetPreparationProvenance &) {
            mlir::PassManager preparation(&context);
            mlir::vernon::buildVernonCpuPreparationPipeline(preparation);
            return preparation.run(module);
        });
    if (mlir::failed(preparedTarget))
        return CpuCompileResult::VerificationFailure;
    mlir::OwningOpRef<mlir::ModuleOp> sourceModule = std::move(preparedTarget->module);

    const bool hostTarget = options.targetTriple.empty();
    const std::string targetTriple =
        llvm::Triple::normalize(hostTarget ? llvm::sys::getDefaultTargetTriple() : options.targetTriple);
    const llvm::Triple parsedTriple(targetTriple);
    const bool supportedWasmTarget = parsedTriple.getArch() == llvm::Triple::wasm32 && parsedTriple.isOSEmscripten();
    if (!parsedTriple.isArch64Bit() && !supportedWasmTarget) {
        diagnostics = "CPU relocatable objects require a 64-bit native target or wasm32-unknown-emscripten";
        return CpuCompileResult::CodegenFailure;
    }
    std::string lookupError;
    const llvm::Target *target = llvm::TargetRegistry::lookupTarget(parsedTriple, lookupError);
    if (!target) {
        diagnostics = "CPU target '" + targetTriple + "' is unavailable: " + lookupError;
        return CpuCompileResult::CodegenFailure;
    }
    // "native" is the CPU this process runs on, for objects the JIT loads here; an object meant to be stored names its
    // processor, or targets the triple's baseline.
    std::string processor = options.cpu;
    std::string features = options.features;
    if (processor == "native") {
        if (!hostTarget) {
            diagnostics = "the 'native' CPU processor requires the host target";
            return CpuCompileResult::CodegenFailure;
        }
        processor = llvm::sys::getHostCPUName().str();
        const std::string hostFeatures = hostCpuFeatures();
        features = features.empty() ? hostFeatures : hostFeatures + "," + features;
    }
    llvm::TargetOptions targetOptions;
    // ELF otherwise places the registration constructors in the legacy .ctors section.
    targetOptions.UseInitArray = true;
    std::unique_ptr<llvm::TargetMachine> objectTargetMachine(
        target->createTargetMachine(parsedTriple, processor, features, targetOptions, llvm::Reloc::PIC_));
    if (!objectTargetMachine) {
        diagnostics = "failed to create TargetMachine for '" + targetTriple + "'";
        return CpuCompileResult::CodegenFailure;
    }
    const llvm::DataLayout dataLayout = objectTargetMachine->createDataLayout();
    sourceModule->getOperation()->setAttr(mlir::LLVM::LLVMDialect::getDataLayoutAttrName(),
                                          mlir::StringAttr::get(&context, dataLayout.getStringRepresentation()));
    sourceModule->getOperation()->setAttr(mlir::LLVM::LLVMDialect::getTargetTripleAttrName(),
                                          mlir::StringAttr::get(&context, targetTriple));

    mlir::FailureOr<std::string> targetReflection =
        buildReflection(*sourceModule, prepared.logicalReflection(), preparedTarget->entries,
                        preparedTarget->provenance, mlir::vernon::MetadataPhysicalProfile::HostMetadata);
    if (mlir::failed(targetReflection))
        return CpuCompileResult::CodegenFailure;
    reflection = std::move(*targetReflection);

    llvm::Expected<llvm::json::Value> parsedReflection = llvm::json::parse(reflection);
    llvm::json::Object *reflectionRoot = parsedReflection ? parsedReflection->getAsObject() : nullptr;
    std::optional<llvm::StringRef> moduleHash =
        reflectionRoot ? reflectionRoot->getString("module_hash") : std::nullopt;
    if (!moduleHash || moduleHash->empty()) {
        diagnostics = "CPU reflection is missing its module hash";
        return CpuCompileResult::CodegenFailure;
    }
    std::vector<vernon::CpuAbiWrapperMetadata> entries;
    if (!captureCpuAbiMetadata(*sourceModule, entries, *moduleHash, diagnostics))
        return CpuCompileResult::CodegenFailure;
    mlir::PassManager passManager(&context);
    mlir::vernon::buildVernonCpuLoweringPipeline(passManager);
    if (mlir::failed(passManager.run(*sourceModule)))
        return CpuCompileResult::CodegenFailure;

    auto llvmContext = std::make_unique<llvm::LLVMContext>();
    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(*sourceModule, *llvmContext);
    if (!llvmModule) {
        diagnostics = "failed to translate lowered CPU MLIR to LLVM IR";
        return CpuCompileResult::CodegenFailure;
    }
    llvmModule->setDataLayout(dataLayout);
    llvmModule->setTargetTriple(llvm::Triple(targetTriple));
    if (llvm::Error error = vernon::defineCpuTextureSampleHelper(*llvmModule)) {
        diagnostics = llvm::toString(std::move(error));
        return CpuCompileResult::CodegenFailure;
    }
    for (const vernon::CpuAbiWrapperMetadata &entry : entries) {
        if (llvm::Error error = vernon::emitCpuAbiWrapper(*llvmModule, entry)) {
            diagnostics = llvm::toString(std::move(error));
            return CpuCompileResult::CodegenFailure;
        }
    }
    if (!verifyLlvmModule(*llvmModule, "CPU ABI wrapper emission", diagnostics))
        return CpuCompileResult::CodegenFailure;
    {
        llvm::LoopAnalysisManager loopAnalyses;
        llvm::FunctionAnalysisManager functionAnalyses;
        llvm::CGSCCAnalysisManager cgsccAnalyses;
        llvm::ModuleAnalysisManager moduleAnalyses;
        llvm::PassBuilder passBuilder(objectTargetMachine.get());
        passBuilder.registerModuleAnalyses(moduleAnalyses);
        passBuilder.registerCGSCCAnalyses(cgsccAnalyses);
        passBuilder.registerFunctionAnalyses(functionAnalyses);
        passBuilder.registerLoopAnalyses(loopAnalyses);
        passBuilder.crossRegisterProxies(loopAnalyses, functionAnalyses, cgsccAnalyses, moduleAnalyses);
        llvm::ModulePassManager optimization = passBuilder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2);
        optimization.run(*llvmModule, moduleAnalyses);
    }
    if (llvm::Error error = vernon::lowerCpuHalfConversions(*llvmModule, *objectTargetMachine)) {
        diagnostics = llvm::toString(std::move(error));
        return CpuCompileResult::CodegenFailure;
    }
    if (!verifyLlvmModule(*llvmModule, "CPU f16 legalization", diagnostics))
        return CpuCompileResult::CodegenFailure;
    std::string object;
    if (!emitCpuObject(*llvmModule, entries, *objectTargetMachine, object, diagnostics))
        return CpuCompileResult::CodegenFailure;

    CpuExecutionStatePtr nextExecution;
    std::vector<const char *> usedHelpers;
    bool runtimeHelpersAvailable = true;
    for (const char *helper : kCpuRuntimeHelpers) {
        llvm::Function *declaration = llvmModule->getFunction(helper);
        if (!declaration || declaration->use_empty())
            continue;
        usedHelpers.push_back(helper);
        runtimeHelpersAvailable &= registeredCpuHelperAddress(runtimeHelpers, helper) != nullptr;
    }
    if (hostTarget && runtimeHelpersAvailable) {
        std::vector<CpuJitEntry> jitEntries;
        for (const vernon::CpuAbiWrapperMetadata &entry : entries)
            jitEntries.push_back({entry.internalFunctionSymbol, entry.exportedWrapperSymbol,
                                  llvmModule->getFunction(vernon::cpuChunkEntrySymbol(entry)) != nullptr});
        auto host = llvm::orc::JITTargetMachineBuilder::detectHost();
        if (!host) {
            diagnostics = llvm::toString(host.takeError());
            return CpuCompileResult::CodegenFailure;
        }
        if (!jitCpuObject(object, parsedTriple, std::move(*host), dataLayout, jitEntries, usedHelpers, runtimeHelpers,
                          nextExecution, diagnostics))
            return CpuCompileResult::CodegenFailure;
    }
    artifacts.clear();
    artifacts.push_back(Artifact{cpuObjectFilename(parsedTriple), std::move(object)});
    if (!setCpuReflectionSymbols(reflection, entries)) {
        diagnostics = "compiler produced invalid CPU reflection metadata";
        return CpuCompileResult::CodegenFailure;
    }
    execution = std::move(nextExecution);
    return CpuCompileResult::Success;
}

CpuCompileResult loadCpuObject(const std::string &object, const std::string &reflection,
                               const VernonCpuRuntimeHelpers *runtimeHelpers, CpuExecutionStatePtr &execution,
                               std::string &diagnostics) {
    llvm::Expected<llvm::json::Value> parsed = llvm::json::parse(reflection);
    if (!parsed) {
        diagnostics = "cached CPU reflection is not JSON: " + llvm::toString(parsed.takeError());
        return CpuCompileResult::VerificationFailure;
    }
    const llvm::json::Object *root = parsed->getAsObject();
    const llvm::json::Object *target = root ? root->getObject("target") : nullptr;
    const llvm::json::Object *targetOptions = target ? target->getObject("options") : nullptr;
    const std::optional<llvm::StringRef> triple = targetOptions ? targetOptions->getString("triple") : std::nullopt;
    const llvm::json::Array *reflectedEntries = root ? root->getArray("entries") : nullptr;
    if (!triple || !reflectedEntries) {
        diagnostics = "cached CPU reflection has no target triple or entries";
        return CpuCompileResult::VerificationFailure;
    }
    // compileCpu JITs an object compiled with no triple given, whose reflection names the normalized default triple.
    // The reflection does not say whether the triple was given, so an object compiled for the host's triple by name
    // is JIT-ed here too; it runs here all the same.
    if (*triple != llvm::Triple::normalize(llvm::sys::getDefaultTargetTriple()))
        return CpuCompileResult::Success;
    std::vector<CpuJitEntry> entries;
    for (const llvm::json::Value &value : *reflectedEntries) {
        const llvm::json::Object *entry = value.getAsObject();
        const std::optional<llvm::StringRef> name = entry ? entry->getString("name") : std::nullopt;
        const std::optional<llvm::StringRef> symbol = entry ? entry->getString("symbol") : std::nullopt;
        if (!name || !symbol) {
            diagnostics = "cached CPU reflection has an entry without its symbol";
            return CpuCompileResult::VerificationFailure;
        }
        entries.push_back({name->str(), symbol->str()});
    }
    auto host = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!host) {
        diagnostics = llvm::toString(host.takeError());
        return CpuCompileResult::CodegenFailure;
    }
    llvm::Expected<llvm::DataLayout> dataLayout = host->getDefaultDataLayoutForTarget();
    if (!dataLayout) {
        diagnostics = llvm::toString(dataLayout.takeError());
        return CpuCompileResult::CodegenFailure;
    }
    llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> file =
        llvm::object::ObjectFile::createObjectFile(llvm::MemoryBufferRef(object, "cached CPU object"));
    if (!file) {
        diagnostics = "cached CPU object is unreadable: " + llvm::toString(file.takeError());
        return CpuCompileResult::VerificationFailure;
    }
    // The helpers the object calls are its undefined symbols, as the uses of their declarations were in its module;
    // an entry has a chunk entry when the object defines one.
    std::vector<const char *> usedHelpers;
    llvm::StringSet<> defined;
    bool runtimeHelpersAvailable = true;
    const char prefix = dataLayout->getGlobalPrefix();
    for (const llvm::object::SymbolRef &symbol : (*file)->symbols()) {
        llvm::Expected<uint32_t> flags = symbol.getFlags();
        llvm::Expected<llvm::StringRef> symbolName = symbol.getName();
        if (!flags || !symbolName) {
            if (!flags)
                llvm::consumeError(flags.takeError());
            if (!symbolName)
                llvm::consumeError(symbolName.takeError());
            continue;
        }
        llvm::StringRef bare = *symbolName;
        if (prefix && bare.starts_with(llvm::StringRef(&prefix, 1)))
            bare = bare.drop_front();
        if (!(*flags & llvm::object::SymbolRef::SF_Undefined)) {
            defined.insert(bare);
            continue;
        }
        for (const char *helper : kCpuRuntimeHelpers)
            if (bare == helper && llvm::find(usedHelpers, helper) == usedHelpers.end()) {
                usedHelpers.push_back(helper);
                runtimeHelpersAvailable &= registeredCpuHelperAddress(runtimeHelpers, helper) != nullptr;
            }
    }
    if (!runtimeHelpersAvailable)
        return CpuCompileResult::Success;
    for (CpuJitEntry &entry : entries)
        entry.chunked = defined.contains(vernon::cpuChunkEntrySymbol(entry.exportedSymbol));
    if (!jitCpuObject(object, llvm::Triple(*triple), std::move(*host), *dataLayout, entries, usedHelpers,
                      runtimeHelpers, execution, diagnostics))
        return CpuCompileResult::CodegenFailure;
    return CpuCompileResult::Success;
}

VernonCpuEntryPoint findCpuEntry(const CpuExecutionState *execution, std::string_view name) {
    if (!execution)
        return nullptr;
    auto entry = execution->entries.find(name);
    return entry == execution->entries.end() ? nullptr : entry->second;
}

VernonCpuChunkEntryPoint findCpuChunkEntry(const CpuExecutionState *execution, std::string_view name) {
    if (!execution)
        return nullptr;
    auto entry = execution->chunkEntries.find(name);
    return entry == execution->chunkEntries.end() ? nullptr : entry->second;
}

} // namespace vernon::compiler
