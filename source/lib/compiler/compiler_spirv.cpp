#include "compiler_spirv.h"

#include "VernonProgramCapabilities.h"
#include "compiler_dispatch.h"
#include "compiler_frontend.h"
#include "compiler_reflection.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/SPIRV/Transforms/Passes.h"
#include "mlir/Dialect/Vernon/Transforms/VernonConvertGPUToSPIRV.h"
#include "mlir/Dialect/Vernon/Transforms/VernonExpandFloorCeilDivision.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerAccumulation.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerGPUTensors.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerMulOverflowChecks.h"
#include "mlir/Dialect/Vernon/Transforms/VernonLowerSynchronization.h"
#include "mlir/Dialect/Vernon/Transforms/VernonPromoteLocalTensors.h"
#include "mlir/Dialect/Vernon/Transforms/VernonSpirvMarkers.h"
#include "mlir/Dialect/Vernon/Transforms/VernonToGPU.h"
#include "mlir/Dialect/Vernon/Transforms/VernonToSpirv.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/SPIRV/Serialization.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vernon::compiler_detail {
namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint16_t kOpConstant = 43;
constexpr uint16_t kOpConstantComposite = 44;
constexpr uint16_t kOpImage = 100;
constexpr uint16_t kOpImageQuerySizeLod = 103;
constexpr uint16_t kOpIAdd = 128;

uint16_t wordCount(uint32_t instruction) { return static_cast<uint16_t>(instruction >> 16); }

uint16_t opcode(uint32_t instruction) { return static_cast<uint16_t>(instruction); }

bool allConstituentsEqual(llvm::ArrayRef<uint32_t> words, size_t offset,
                          const llvm::DenseMap<uint32_t, uint32_t> &constantValues, uint32_t expected) {
    if (wordCount(words[offset]) < 4)
        return false;
    for (size_t index = offset + 3; index < offset + wordCount(words[offset]); ++index) {
        const auto value = constantValues.find(words[index]);
        if (value == constantValues.end() || value->second != expected)
            return false;
    }
    return true;
}

} // namespace

bool materializeImageQuerySizeLod(llvm::SmallVectorImpl<uint32_t> &words, size_t expectedReplacementCount,
                                  std::string &diagnostics) {
    if (words.size() < 5 || words[0] != kSpirvMagic) {
        diagnostics = "serialized SPIR-V has an invalid header";
        return false;
    }
    const uint32_t idBound = words[3];
    const auto validId = [idBound](uint32_t id) { return id != 0 && id < idBound; };

    llvm::SmallVector<size_t> instructions;
    llvm::DenseMap<uint32_t, uint32_t> constantValues;
    for (size_t cursor = 5; cursor < words.size();) {
        const uint16_t count = wordCount(words[cursor]);
        if (count == 0 || cursor + count > words.size()) {
            diagnostics = "serialized SPIR-V instruction stream is malformed";
            return false;
        }
        instructions.push_back(cursor);
        if (opcode(words[cursor]) == kOpConstant && count == 4) {
            if (!validId(words[cursor + 2])) {
                diagnostics = "texture-size marker constant has an invalid result ID";
                return false;
            }
            constantValues[words[cursor + 2]] = words[cursor + 3];
        }
        cursor += count;
    }

    llvm::DenseSet<uint32_t> resultMarkersA;
    llvm::DenseSet<uint32_t> resultMarkersB;
    for (const size_t offset : instructions) {
        if (opcode(words[offset]) != kOpConstantComposite)
            continue;
        const uint32_t resultId = words[offset + 2];
        if (!validId(resultId)) {
            diagnostics = "texture-size composite marker has an invalid result ID";
            return false;
        }
        if (allConstituentsEqual(words, offset, constantValues, mlir::vernon::kImageQueryResultMarkerA))
            resultMarkersA.insert(resultId);
        if (allConstituentsEqual(words, offset, constantValues, mlir::vernon::kImageQueryResultMarkerB))
            resultMarkersB.insert(resultId);
    }

    llvm::DenseSet<size_t> scalarMarkerInstructions;
    llvm::SmallVector<size_t> resultMarkerInstructions;
    for (const size_t offset : instructions) {
        if (opcode(words[offset]) != kOpIAdd || wordCount(words[offset]) != 5)
            continue;
        const auto left = constantValues.find(words[offset + 3]);
        const auto right = constantValues.find(words[offset + 4]);
        if ((left != constantValues.end() && left->second == mlir::vernon::kImageQueryLodMarker) ||
            (right != constantValues.end() && right->second == mlir::vernon::kImageQueryLodMarker))
            scalarMarkerInstructions.insert(offset);

        const bool hasA = resultMarkersA.contains(words[offset + 3]) || resultMarkersA.contains(words[offset + 4]);
        const bool hasB = resultMarkersB.contains(words[offset + 3]) || resultMarkersB.contains(words[offset + 4]);
        if (hasA && hasB)
            resultMarkerInstructions.push_back(offset);
    }

    llvm::DenseSet<size_t> consumedScalarMarkers;
    size_t replacementCount = 0;
    for (const size_t resultOffset : resultMarkerInstructions) {
        const auto position = std::find(instructions.begin(), instructions.end(), resultOffset);
        if (position == instructions.end() || std::distance(instructions.begin(), position) < 2) {
            diagnostics = "texture-size result marker has no image/lod prefix";
            return false;
        }
        const size_t lodOffset = *(position - 1);
        const size_t imageOffset = *(position - 2);
        if (!scalarMarkerInstructions.contains(lodOffset) || opcode(words[imageOffset]) != kOpImage ||
            wordCount(words[imageOffset]) != 4) {
            diagnostics = "texture-size marker sequence is malformed";
            return false;
        }

        const uint32_t imageId = words[imageOffset + 2];
        const auto left = constantValues.find(words[lodOffset + 3]);
        const uint32_t lodId = left != constantValues.end() && left->second == mlir::vernon::kImageQueryLodMarker
                                   ? words[lodOffset + 4]
                                   : words[lodOffset + 3];
        const uint32_t lodResultId = words[lodOffset + 2];
        const uint32_t resultId = words[resultOffset + 2];
        if (!validId(words[imageOffset + 1]) || !validId(imageId) || !validId(words[imageOffset + 3]) ||
            !validId(words[lodOffset + 1]) || !validId(lodResultId) || !validId(lodId) ||
            !validId(words[resultOffset + 1]) || !validId(resultId) || imageId == lodResultId || imageId == resultId ||
            lodResultId == resultId) {
            diagnostics = "texture-size marker contains invalid image, lod, or "
                          "result IDs";
            return false;
        }

        words[resultOffset] = (static_cast<uint32_t>(5) << 16) | kOpImageQuerySizeLod;
        words[resultOffset + 3] = imageId;
        words[resultOffset + 4] = lodId;
        consumedScalarMarkers.insert(lodOffset);
        ++replacementCount;
    }

    if (replacementCount != expectedReplacementCount || replacementCount != resultMarkerInstructions.size() ||
        consumedScalarMarkers.size() != scalarMarkerInstructions.size()) {
        diagnostics = "texture-size marker replacement count mismatch";
        return false;
    }
    return true;
}

} // namespace vernon::compiler_detail

namespace vernon::compiler {
namespace {

mlir::spirv::TargetEnvAttr targetEnv(mlir::MLIRContext *context, bool requireF32AtomicAdd) {
    // Only the storage formats a device reports are ever bound, so the extended ones are always available to shaders.
    // The subgroup capabilities are allowed, not required: SPIRVUpdateVCE declares only those a module's operations
    // use.
    llvm::SmallVector<mlir::spirv::Capability> capabilities{mlir::spirv::Capability::Shader,
                                                            mlir::spirv::Capability::StorageImageExtendedFormats,
                                                            mlir::spirv::Capability::GroupNonUniform,
                                                            mlir::spirv::Capability::GroupNonUniformArithmetic,
                                                            mlir::spirv::Capability::GroupNonUniformBallot,
                                                            mlir::spirv::Capability::GroupNonUniformShuffle};
    llvm::SmallVector<mlir::spirv::Extension> extensions;
    if (requireF32AtomicAdd) {
        capabilities.push_back(mlir::spirv::Capability::AtomicFloat32AddEXT);
        extensions.push_back(mlir::spirv::Extension::SPV_EXT_shader_atomic_float_add);
    }
    auto triple = mlir::spirv::VerCapExtAttr::get(mlir::spirv::Version::V_1_3, capabilities, extensions, context);
    return mlir::spirv::TargetEnvAttr::get(
        triple, mlir::spirv::getDefaultResourceLimits(context), mlir::spirv::ClientAPI::Vulkan,
        mlir::spirv::Vendor::Unknown, mlir::spirv::DeviceType::Unknown, mlir::spirv::TargetEnvAttr::kUnknownDeviceID);
}

struct AttachGpuSpirvTargetPass
    : public mlir::PassWrapper<AttachGpuSpirvTargetPass, mlir::OperationPass<mlir::gpu::GPUModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AttachGpuSpirvTargetPass)

    explicit AttachGpuSpirvTargetPass(bool requireF32AtomicAdd) : requireF32AtomicAdd(requireF32AtomicAdd) {}
    AttachGpuSpirvTargetPass(const AttachGpuSpirvTargetPass &other)
        : PassWrapper(other), requireF32AtomicAdd(other.requireF32AtomicAdd) {}

    void runOnOperation() override {
        getOperation()->setAttr(mlir::spirv::getTargetEnvAttrName(), targetEnv(&getContext(), requireF32AtomicAdd));
    }

    bool requireF32AtomicAdd{};
};

struct AttachSpirvTargetPass
    : public mlir::PassWrapper<AttachSpirvTargetPass, mlir::OperationPass<mlir::spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AttachSpirvTargetPass)

    explicit AttachSpirvTargetPass(bool requireF32AtomicAdd) : requireF32AtomicAdd(requireF32AtomicAdd) {}
    AttachSpirvTargetPass(const AttachSpirvTargetPass &other)
        : PassWrapper(other), requireF32AtomicAdd(other.requireF32AtomicAdd) {}

    void runOnOperation() override {
        mlir::spirv::ModuleOp module = getOperation();
        module->setAttr(mlir::spirv::getTargetEnvAttrName(), targetEnv(module.getContext(), requireF32AtomicAdd));
    }

    bool requireF32AtomicAdd{};
};

// Reads members of a composite built from its members directly, so a struct or array built only to be read is never
// materialized. HLSL needs this: SPIRV-Cross assigns an initializer list to a struct or array temporary it hoists out
// of the block that builds it, and HLSL accepts an initializer list only in a declaration.
struct ForwardCompositeMembersPass
    : public mlir::PassWrapper<ForwardCompositeMembersPass, mlir::OperationPass<mlir::spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ForwardCompositeMembersPass)

    void runOnOperation() override {
        llvm::SmallVector<mlir::spirv::CompositeExtractOp> extracts;
        getOperation().walk([&](mlir::spirv::CompositeExtractOp extract) { extracts.push_back(extract); });
        llvm::SmallVector<mlir::Operation *> constructs;
        llvm::DenseSet<mlir::Operation *> seen;
        for (mlir::spirv::CompositeExtractOp extract : extracts) {
            const llvm::SmallVector<int32_t> indices =
                llvm::map_to_vector(extract.getIndices(), [](mlir::Attribute index) {
                    return static_cast<int32_t>(mlir::cast<mlir::IntegerAttr>(index).getInt());
                });
            mlir::Value composite = extract.getComposite();
            size_t consumed = 0;
            // A vector construct may take vectors as constituents, so only one with a constituent per member is read
            // through.
            while (consumed < indices.size()) {
                auto construct = composite.getDefiningOp<mlir::spirv::CompositeConstructOp>();
                if (!construct || construct.getConstituents().size() !=
                                      mlir::cast<mlir::spirv::CompositeType>(construct.getType()).getNumElements())
                    break;
                if (seen.insert(construct).second)
                    constructs.push_back(construct);
                composite = construct.getConstituents()[indices[consumed++]];
            }
            if (consumed == 0)
                continue;
            if (consumed < indices.size()) {
                mlir::OpBuilder builder(extract);
                composite = mlir::spirv::CompositeExtractOp::create(builder, extract.getLoc(), composite,
                                                                    llvm::ArrayRef(indices).drop_front(consumed));
            }
            extract.replaceAllUsesWith(composite);
            extract.erase();
        }
        // A construct whose members are constructs becomes unused only after the outer one is erased.
        for (bool erased = true; erased;) {
            erased = false;
            for (mlir::Operation *&construct : constructs)
                if (construct && construct->use_empty()) {
                    construct->erase();
                    construct = nullptr;
                    erased = true;
                }
        }
    }
};

// Builds a struct or array that leaves its block, through a branch or a use in another block, member by member in a
// function variable and loads it. SPIRV-Cross declares such a value ahead of its block and assigns it there, and HLSL
// accepts an initializer list only in a declaration; the loaded value is assigned from the variable instead.
struct StoreEscapingCompositesPass
    : public mlir::PassWrapper<StoreEscapingCompositesPass, mlir::OperationPass<mlir::spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StoreEscapingCompositesPass)

    void runOnOperation() override {
        llvm::SmallVector<mlir::spirv::CompositeConstructOp> escaping;
        getOperation().walk([&](mlir::spirv::CompositeConstructOp construct) {
            if (!mlir::isa<mlir::spirv::ArrayType, mlir::spirv::StructType>(construct.getType()))
                return;
            const bool escapes = llvm::any_of(construct->getUsers(), [&](mlir::Operation *user) {
                return user->getBlock() != construct->getBlock() || user->hasTrait<mlir::OpTrait::IsTerminator>();
            });
            if (escapes && construct->getParentOfType<mlir::spirv::FuncOp>())
                escaping.push_back(construct);
        });
        for (mlir::spirv::CompositeConstructOp construct : escaping) {
            const mlir::Location location = construct.getLoc();
            auto function = construct->getParentOfType<mlir::spirv::FuncOp>();
            mlir::OpBuilder entry = mlir::OpBuilder::atBlockBegin(&function.front());
            mlir::Value variable = mlir::spirv::VariableOp::create(
                entry, location,
                mlir::spirv::PointerType::get(construct.getType(), mlir::spirv::StorageClass::Function),
                mlir::spirv::StorageClass::Function, /*initializer=*/nullptr);
            mlir::OpBuilder builder(construct);
            const mlir::Type index = builder.getI32Type();
            for (auto [member, value] : llvm::enumerate(construct.getConstituents())) {
                mlir::Value position = mlir::spirv::ConstantOp::create(
                    builder, location, index, builder.getI32IntegerAttr(static_cast<int32_t>(member)));
                mlir::Value pointer = mlir::spirv::AccessChainOp::create(builder, location, variable, position);
                mlir::spirv::StoreOp::create(builder, location, pointer, value);
            }
            construct.replaceAllUsesWith(mlir::spirv::LoadOp::create(builder, location, variable).getResult());
            construct.erase();
        }
    }
};

// NVIDIA's OpenGL compiler (driver 610.88) narrows an unsigned truncation to 8 or 16 bits (`x & 0xFFFF`,
// `x % 65536`, `(x << 16) >> 16`) and then drops it when it takes `x` to fit already, as after a product of masked
// operands or a floor division, so `((a & 1023) * (b & 1023)) & 65535` yields the whole product. The truncation
// spelled `x ^ (x & ~mask)` is computed correctly. Nothing folds SPIR-V before serialization, so the spelling reaches
// the driver. The driver also assembles the mask from disjoint selections such as `(x & 65534) | (x & 1)`, so those
// are respelled too.
struct SplitNarrowingTruncationsPass
    : public mlir::PassWrapper<SplitNarrowingTruncationsPass, mlir::OperationPass<mlir::spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SplitNarrowingTruncationsPass)

    static std::optional<uint64_t> constantInteger(mlir::Value value) {
        auto constant = value.getDefiningOp<mlir::spirv::ConstantOp>();
        if (!constant)
            return std::nullopt;
        mlir::Attribute attribute = constant.getValue();
        if (auto elements = mlir::dyn_cast<mlir::DenseIntElementsAttr>(attribute); elements && elements.isSplat())
            attribute = elements.getSplatValue<mlir::IntegerAttr>();
        auto integer = mlir::dyn_cast<mlir::IntegerAttr>(attribute);
        if (!integer || integer.getValue().getActiveBits() > 64)
            return std::nullopt;
        return integer.getValue().getZExtValue();
    }

    // A value and the constant mask its bits are selected by: `x & mask`, or disjoint such selections of one `x`
    // joined by `|`, `^` or `+`, which the driver recombines into one mask.
    static std::optional<std::pair<mlir::Value, uint64_t>> maskedBits(mlir::Operation *operation) {
        if (!operation || operation->getNumOperands() != 2)
            return std::nullopt;
        const mlir::Value left = operation->getOperand(0);
        const mlir::Value right = operation->getOperand(1);
        if (mlir::isa<mlir::spirv::BitwiseAndOp>(operation)) {
            if (std::optional<uint64_t> mask = constantInteger(right))
                return std::pair{left, *mask};
            if (std::optional<uint64_t> mask = constantInteger(left))
                return std::pair{right, *mask};
            return std::nullopt;
        }
        if (!mlir::isa<mlir::spirv::BitwiseOrOp, mlir::spirv::BitwiseXorOp, mlir::spirv::IAddOp>(operation))
            return std::nullopt;
        const auto leftBits = maskedBits(left.getDefiningOp());
        const auto rightBits = maskedBits(right.getDefiningOp());
        if (!leftBits || !rightBits || leftBits->first != rightBits->first || (leftBits->second & rightBits->second))
            return std::nullopt;
        return std::pair{leftBits->first, leftBits->second | rightBits->second};
    }

    // The truncated value and the number of low bits it keeps.
    static std::optional<std::pair<mlir::Value, unsigned>> truncation(mlir::Operation *operation) {
        auto element = mlir::dyn_cast<mlir::IntegerType>(mlir::getElementTypeOrSelf(operation->getResultTypes()[0]));
        if (!element || element.getWidth() <= 16)
            return std::nullopt;
        const mlir::Value left = operation->getOperand(0);
        const mlir::Value right = operation->getOperand(1);
        if (const auto masked = maskedBits(operation)) {
            if (masked->second == 0xFF || masked->second == 0xFFFF)
                return std::pair{masked->first, static_cast<unsigned>(llvm::popcount(masked->second))};
        } else if (mlir::isa<mlir::spirv::UModOp>(operation)) {
            const std::optional<uint64_t> divisor = constantInteger(right);
            if (divisor == 0x100 || divisor == 0x10000)
                return std::pair{left, static_cast<unsigned>(llvm::countr_zero(*divisor))};
        } else if (auto shift = left.getDefiningOp<mlir::spirv::ShiftLeftLogicalOp>();
                   shift && mlir::isa<mlir::spirv::ShiftRightLogicalOp>(operation)) {
            const std::optional<uint64_t> amount = constantInteger(right);
            if (amount && amount < element.getWidth() && constantInteger(shift->getOperand(1)) == amount &&
                (element.getWidth() - *amount == 8 || element.getWidth() - *amount == 16))
                return std::pair{shift->getOperand(0), static_cast<unsigned>(element.getWidth() - *amount)};
        }
        return std::nullopt;
    }

    void runOnOperation() override {
        llvm::SmallVector<std::pair<mlir::Operation *, std::pair<mlir::Value, unsigned>>> truncations;
        getOperation().walk([&](mlir::Operation *operation) {
            if (operation->getNumOperands() != 2 || operation->getNumResults() != 1)
                return;
            if (std::optional<std::pair<mlir::Value, unsigned>> truncated = truncation(operation))
                truncations.emplace_back(operation, *truncated);
        });
        for (auto [operation, truncated] : truncations) {
            auto [value, bits] = truncated;
            mlir::OpBuilder builder(operation);
            const mlir::Location location = operation->getLoc();
            const mlir::Type type = operation->getResultTypes()[0];
            const mlir::Type element = mlir::getElementTypeOrSelf(type);
            mlir::Attribute high =
                builder.getIntegerAttr(element, ~llvm::APInt::getLowBitsSet(element.getIntOrFloatBitWidth(), bits));
            if (auto vector = mlir::dyn_cast<mlir::VectorType>(type))
                high = mlir::DenseElementsAttr::get(vector, high);
            mlir::Value highBits = mlir::spirv::BitwiseAndOp::create(
                builder, location, value, mlir::spirv::ConstantOp::create(builder, location, type, high));
            operation->replaceAllUsesWith(mlir::spirv::BitwiseXorOp::create(builder, location, value, highBits));
            llvm::SmallVector<mlir::Operation *> dead = {operation};
            while (!dead.empty()) {
                mlir::Operation *next = dead.pop_back_val();
                llvm::SmallVector<mlir::Value> operands(next->getOperands());
                next->erase();
                for (mlir::Value operand : operands)
                    if (mlir::Operation *selection = operand.getDefiningOp();
                        selection && selection->use_empty() &&
                        mlir::isa<mlir::spirv::BitwiseAndOp, mlir::spirv::BitwiseOrOp, mlir::spirv::BitwiseXorOp,
                                  mlir::spirv::IAddOp>(selection))
                        dead.push_back(selection);
            }
        }
    }
};

// Must run after SPIRVUpdateVCE, which rewrites the triple from MLIR's type and op capability interfaces. Those
// interfaces miss sampled arrayed cube images, and OpImageQuerySizeLod is only materialized after serialization.
struct RequireImageCapabilitiesPass
    : public mlir::PassWrapper<RequireImageCapabilitiesPass, mlir::OperationPass<mlir::spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RequireImageCapabilitiesPass)

    void runOnOperation() override {
        mlir::spirv::ModuleOp module = getOperation();
        std::optional<mlir::spirv::VerCapExtAttr> triple = module.getVceTriple();
        if (!triple) {
            module.emitError("SPIR-V module has no version/capability/extension triple");
            return signalPassFailure();
        }
        llvm::SetVector<mlir::spirv::Capability> capabilities(triple->getCapabilities().begin(),
                                                              triple->getCapabilities().end());
        module.walk([&](mlir::spirv::GlobalVariableOp variable) {
            auto pointer = mlir::dyn_cast<mlir::spirv::PointerType>(variable.getType());
            auto sampled = pointer ? mlir::dyn_cast<mlir::spirv::SampledImageType>(pointer.getPointeeType()) : nullptr;
            auto image = sampled ? mlir::dyn_cast<mlir::spirv::ImageType>(sampled.getImageType()) : nullptr;
            if (image && image.getDim() == mlir::spirv::Dim::Cube &&
                image.getArrayedInfo() == mlir::spirv::ImageArrayedInfo::Arrayed)
                capabilities.insert(mlir::spirv::Capability::SampledCubeArray);
        });
        if (auto count = module->getAttrOfType<mlir::IntegerAttr>(mlir::vernon::kImageQueryExpectedCountAttr);
            count && count.getInt() > 0)
            capabilities.insert(mlir::spirv::Capability::ImageQuery);
        const llvm::SmallVector<mlir::spirv::Extension> extensions(triple->getExtensions().begin(),
                                                                   triple->getExtensions().end());
        module.setVceTripleAttr(mlir::spirv::VerCapExtAttr::get(triple->getVersion(), capabilities.getArrayRef(),
                                                                extensions, module.getContext()));
    }
};

} // namespace

bool compileSpirv(PreparedModule &prepared, const TargetProfile &profile, std::vector<Artifact> &artifacts,
                  std::string &reflection, std::string &diagnostics) {
    mlir::MLIRContext &context = prepared.context();
    const VernonTarget target = profile.target;
    mlir::ScopedDiagnosticHandler handler(
        &context, [&](mlir::Diagnostic &diagnostic) { appendDiagnostic(diagnostics, diagnostic); });
    mlir::FailureOr<TargetPreparationResult> preparedTarget =
        prepareTargetModule(prepared, [](mlir::ModuleOp module, TargetPreparationProvenance &provenance) {
            return preparePortableTargetModule(module, provenance);
        });
    if (mlir::failed(preparedTarget))
        return false;
    mlir::OwningOpRef<mlir::ModuleOp> module = std::move(preparedTarget->module);
    {
        mlir::PassManager passManager(&context);
        passManager.addPass(mlir::vernon::createVernonLowerAccumulationPass(profile.accumulation));
        passManager.addPass(mlir::vernon::createVernonVerifyGeneratedAccumulationPass(profile.accumulation));
        if (mlir::failed(passManager.run(*module)))
            return false;
    }
    mlir::FailureOr<std::string> targetReflection =
        buildReflection(*module, prepared.logicalReflection(), preparedTarget->entries, preparedTarget->provenance,
                        mlir::vernon::MetadataPhysicalProfile::PortableShaderMetadataI32);
    if (mlir::failed(targetReflection))
        return false;
    reflection = std::move(*targetReflection);
    bool requiresRuntimeContractViolation = false;
    module->walk([&](mlir::cf::AssertOp) { requiresRuntimeContractViolation = true; });
    if (requiresRuntimeContractViolation) {
        diagnostics = "SPIR-V targets do not support dynamic range steps because they cannot report the required "
                      "runtime contract violation for step=0";
        return false;
    }
    for (const auto &[width, id] :
         {std::pair{16u, program_capabilities::Id::GpuF16}, std::pair{64u, program_capabilities::Id::SpirvF64}}) {
        if (!moduleUsesFloat(module.get(), width))
            continue;
        const program_capabilities::Entry &capability = program_capabilities::get(id);
        diagnostics = std::string(capability.diagnosticCode) + ": " + std::string(capability.diagnostic);
        return false;
    }

    {
        mlir::PassManager passManager(&context);
        passManager.addNestedPass<mlir::func::FuncOp>(mlir::createForToWhileLoopPass());
        passManager.addPass(mlir::vernon::createVernonToGPUPass(true, true));
        if (mlir::failed(passManager.run(*module)))
            return false;
    }
    bool requireF32AtomicAdd = false;
    module->walk([&](mlir::Operation *operation) {
        auto implementation = operation->getAttrOfType<mlir::StringAttr>(mlir::vernon::kAtomicImplementationAttrName);
        requireF32AtomicAdd |= implementation && implementation.getValue() == mlir::vernon::kNativeAtomicImplementation;
    });
    {
        mlir::PassManager passManager(&context);
        passManager.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::vernon::createVernonLowerGPUSynchronizationPass(
            true, target == VERNON_TARGET_OPENGL || target == VERNON_TARGET_OPENGL_ES));
        passManager.addNestedPass<mlir::gpu::GPUModuleOp>(
            std::make_unique<AttachGpuSpirvTargetPass>(requireF32AtomicAdd));
        passManager.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::vernon::createVernonPromoteLocalTensorsPass(true));
        passManager.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::vernon::createVernonLowerGPUTensorsPass(true));
        passManager.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::vernon::createVernonLowerMulOverflowChecksPass());
        passManager.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::vernon::createVernonExpandFloorCeilDivisionPass());
        passManager.addNestedPass<mlir::func::FuncOp>(mlir::vernon::createVernonExpandFloorCeilDivisionPass());
        passManager.addPass(mlir::vernon::createVernonConvertGPUToSPIRVPass());
        passManager.addPass(mlir::vernon::createVernonToSPIRVPass(
            target == VERNON_TARGET_VULKAN    ? mlir::vernon::SpirvInterfaceAbi::Vulkan
            : target == VERNON_TARGET_DIRECTX ? mlir::vernon::SpirvInterfaceAbi::DirectX
                                              : mlir::vernon::SpirvInterfaceAbi::NativeUniforms));
        passManager.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<ForwardCompositeMembersPass>());
        if (target == VERNON_TARGET_DIRECTX)
            passManager.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<StoreEscapingCompositesPass>());
        if (target == VERNON_TARGET_OPENGL || target == VERNON_TARGET_OPENGL_ES) {
            passManager.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<SplitNarrowingTruncationsPass>());
            passManager.addNestedPass<mlir::spirv::ModuleOp>(mlir::vernon::createVernonExpandSpirvAsinPass());
        }
        passManager.addNestedPass<mlir::spirv::ModuleOp>(mlir::spirv::createSPIRVLowerABIAttributesPass());
        passManager.addNestedPass<mlir::spirv::ModuleOp>(mlir::vernon::createVernonDecorateNonWritableStoragePass());
        passManager.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<AttachSpirvTargetPass>(requireF32AtomicAdd));
        passManager.addNestedPass<mlir::spirv::ModuleOp>(mlir::spirv::createSPIRVUpdateVCEPass());
        passManager.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<RequireImageCapabilitiesPass>());
        if (mlir::failed(passManager.run(*module)))
            return false;
    }

    llvm::SmallVector<mlir::spirv::ModuleOp> spirvModules;
    module->walk([&](mlir::spirv::ModuleOp spirvModule) { spirvModules.push_back(spirvModule); });
    if (spirvModules.empty()) {
        diagnostics = "module has no graphics or compute entry points for Vulkan";
        return false;
    }

    artifacts.clear();
    for (auto [index, spirvModule] : llvm::enumerate(spirvModules)) {
        size_t expectedImageQueryCount = 0;
        if (auto count = spirvModule->getAttrOfType<mlir::IntegerAttr>(mlir::vernon::kImageQueryExpectedCountAttr)) {
            if (count.getInt() < 0) {
                diagnostics = "texture-size query count cannot be negative";
                return false;
            }
            expectedImageQueryCount = static_cast<size_t>(count.getInt());
            spirvModule->removeAttr(mlir::vernon::kImageQueryExpectedCountAttr);
        }
        llvm::SmallVector<uint32_t> words;
        if (mlir::failed(mlir::spirv::serialize(spirvModule, words)))
            return false;
        if (!vernon::compiler_detail::materializeImageQuerySizeLod(words, expectedImageQueryCount, diagnostics))
            return false;
        std::string binary(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t));
        std::string name = spirvModules.size() == 1 ? "module.spv" : "module_" + std::to_string(index) + ".spv";
        artifacts.push_back(Artifact{std::move(name), std::move(binary)});
    }
    return true;
}

} // namespace vernon::compiler
