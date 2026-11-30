#include "VernonCompiler.h"
#include "VernonCpuWorkgroupABI.h"
#include "VernonVersions.h"
#include "backend_test_matrix.h"
#include "compiler_artifacts.h"
#include "compiler_program_stage.h"
#include "compiler_target_test_utils.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/COFF.h"
#include "llvm/Object/COFF.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/thread.h"

#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdio.h>
#include <string.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

TEST(CompilerBackendTestMatrix, EnumeratesCanonicalCompilerRuntimePairs) {
    ASSERT_EQ(vernon::tests::backendTestMatrix.size(), 7u);
    EXPECT_EQ(vernon::tests::backendTestMatrix.front().name, "CPU");
    EXPECT_EQ(vernon::tests::backendTestMatrix.back().name, "OpenGLES");

    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    vernon::tests::BackendTestRequirements requirements;
    requirements.compute = true;
    const vernon::tests::BackendProbeResult cpu =
        vernon::tests::probeCompilerBackend(compiler, vernon::tests::backendTestMatrix.front(), requirements);
    EXPECT_TRUE(cpu.available()) << cpu.reason;

    requirements.graphics = true;
    const vernon::tests::BackendProbeResult cuda =
        vernon::tests::probeCompilerBackend(compiler, vernon::tests::backendTestMatrix[1], requirements);
    EXPECT_EQ(cuda.kind, vernon::tests::BackendProbeKind::CapabilityUnsupported);
    EXPECT_NE(cuda.reason.find("graphics"), std::string::npos);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerProgramAbi, RejectsGraphicsDtypeMismatchBeforeRuntime) {
    llvm::json::Array shape{int64_t{2}};
    llvm::json::Object compiled{{"kind", "value"}, {"dtype", "i32"}, {"shape", llvm::json::Array{int64_t{2}}}};
    const vernon::compiler::ProgramEndpointExpectation expected{
        llvm::StringRef("f32"), &shape, nullptr, nullptr, {}, false, false};
    std::string error;
    EXPECT_FALSE(vernon::compiler::verifyProgramEndpointAbi(expected, compiled, error));
    EXPECT_NE(error.find("dtype"), std::string::npos);
}

// COFF folds duplicate definitions through COMDAT sections rather than weak
// symbols; every other object format marks the definition weak.
static bool isFoldableDefinition(const llvm::object::SymbolRef &symbol) {
    llvm::Expected<uint32_t> flags = symbol.getFlags();
    if (!flags) {
        llvm::consumeError(flags.takeError());
        return false;
    }
    if ((*flags & llvm::object::SymbolRef::SF_Weak) != 0)
        return true;
    const auto *coff = llvm::dyn_cast<llvm::object::COFFObjectFile>(symbol.getObject());
    if (coff == nullptr)
        return false;
    llvm::Expected<llvm::object::section_iterator> section = symbol.getSection();
    if (!section) {
        llvm::consumeError(section.takeError());
        return false;
    }
    return *section != coff->section_end() &&
           (coff->getCOFFSection(**section)->Characteristics & llvm::COFF::IMAGE_SCN_LNK_COMDAT) != 0;
}

static void expectSelfRegisteringCpuObject(VernonStringView object, const char *constructorSection) {
    llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> parsed = llvm::object::ObjectFile::createObjectFile(
        llvm::MemoryBufferRef(llvm::StringRef(object.data, object.size), "module"));
    ASSERT_TRUE(static_cast<bool>(parsed)) << llvm::toString(parsed.takeError());
    size_t entryDefinitions = 0;
    bool importsRegistration = false;
    bool importsUnregistration = false;
    for (const llvm::object::SymbolRef &symbol : (*parsed)->symbols()) {
        llvm::Expected<llvm::StringRef> name = symbol.getName();
        ASSERT_TRUE(static_cast<bool>(name)) << llvm::toString(name.takeError());
        llvm::Expected<uint32_t> flags = symbol.getFlags();
        ASSERT_TRUE(static_cast<bool>(flags)) << llvm::toString(flags.takeError());
        const bool undefined = (*flags & llvm::object::SymbolRef::SF_Undefined) != 0;
        // Mach-O prefixes C symbols with an underscore.
        const llvm::StringRef unprefixed = name->starts_with("_v") ? name->drop_front() : *name;
        if (undefined && unprefixed == "vernonRuntimeRegisterStaticCpuEntries")
            importsRegistration = true;
        if (undefined && unprefixed == "vernonRuntimeUnregisterStaticCpuEntries")
            importsUnregistration = true;
        if (!undefined && (*flags & llvm::object::SymbolRef::SF_Global) != 0 && unprefixed.contains("_vernon_cpu_")) {
            ++entryDefinitions;
            EXPECT_TRUE(isFoldableDefinition(symbol)) << name->str();
        }
    }
    EXPECT_GT(entryDefinitions, 0u);
    EXPECT_TRUE(importsRegistration);
    EXPECT_TRUE(importsUnregistration);
    if (constructorSection == nullptr)
        return;
    bool hasConstructorSection = false;
    for (const llvm::object::SectionRef &section : (*parsed)->sections()) {
        llvm::Expected<llvm::StringRef> name = section.getName();
        ASSERT_TRUE(static_cast<bool>(name)) << llvm::toString(name.takeError());
        hasConstructorSection = hasConstructorSection || *name == constructorSection;
    }
    EXPECT_TRUE(hasConstructorSection) << constructorSection;
}

static int view_contains(VernonStringView value, const char *needle) {
    const size_t needle_size = strlen(needle);
    if (needle_size == 0 || needle_size > value.size)
        return 0;
    for (size_t index = 0; index + needle_size <= value.size; ++index) {
        if (memcmp(value.data + index, needle, needle_size) == 0)
            return 1;
    }
    return 0;
}

static VernonStatus invoke_cpu_range(VernonCpuEntryPoint entry, const VernonCpuInvocation &lane,
                                     size_t localLinear = 0) {
    VernonCpuRange range{};
    range.struct_size = sizeof(range);
    range.arguments = lane.arguments;
    range.arguments_size = lane.arguments_size;
    range.results = lane.results;
    range.results_size = lane.results_size;
    range.textures = lane.textures;
    range.grid[0] = range.grid[1] = range.grid[2] = 1;
    range.workgroup[0] = static_cast<uint32_t>(localLinear + 1);
    range.workgroup[1] = range.workgroup[2] = 1;
    range.lane_begin = localLinear;
    range.lane_end = localLinear + 1;
    const VernonCpuInvocation invocation{&range, VERNON_CPU_RANGE_ARGUMENTS_SIZE, nullptr, 0, nullptr};
    return entry(&invocation);
}

TEST(CompilerArtifacts, RejectsInvalidReflectionBeforePublishingArtifacts) {
    std::string reflection = "not-json";
    std::string diagnostics;
    const std::vector<vernon::compiler::Artifact> artifacts;
    EXPECT_FALSE(vernon::compiler::addArtifactTable(reflection, diagnostics, artifacts,
                                                    vernon::compiler::MetalCompileOptions{}));
    EXPECT_NE(diagnostics.find("not valid JSON"), std::string::npos);
}

static int views_equal(VernonStringView left, VernonStringView right) {
    return left.size == right.size && (left.size == 0 || memcmp(left.data, right.data, left.size) == 0);
}

static bool json_contains_capture(const nlohmann::json &value) {
    if (value.is_object()) {
        if (value.contains("capture"))
            return true;
        for (auto it = value.begin(); it != value.end(); ++it)
            if (json_contains_capture(it.value()))
                return true;
    } else if (value.is_array()) {
        for (const auto &element : value)
            if (json_contains_capture(element))
                return true;
    }
    return false;
}

static std::string canonical_sha256(const nlohmann::json &value) {
    llvm::SHA256 hash;
    hash.update(value.dump());
    return llvm::toHex(hash.final(), true);
}

static void sample_texture(void *user_data, uintptr_t texture, float u, float v, float out_rgba[4]) {
    const float bias = *(const float *)user_data;
    out_rgba[0] = u;
    out_rgba[1] = v;
    out_rgba[2] = (float)texture;
    out_rgba[3] = bias;
}

TEST(CompilerCApi, ReflectsTypedProgramValueBindings) {
    static const char module[] = R"mlir(
module {
  func.func @forward(
      %source: tensor<4xf32> {
        vernon.source_name = "source"
      })
      -> (tensor<4xf32> {
        vernon.source_name = "output"
      })
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%source) {
      callee = "Square.square",
      grid = array<i64: 4, 1, 1>,
      operand_names = ["source"],
      result_names = ["output"]
    } : (tensor<4xf32>) -> tensor<4xf32>
    func.return %result : tensor<4xf32>
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *analyzed = vernonCompilerValidateMlir(compiler, module, strlen(module));
    ASSERT_NE(analyzed, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(analyzed), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(analyzed).data, vernonCompileResultGetDiagnostics(analyzed).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(analyzed);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &node = reflection.at("program_plan").at("graphs").at(0).at("nodes").at(0);
    ASSERT_EQ(node.at("bindings").size(), 2u);
    EXPECT_EQ(node.at("bindings").at(0), nlohmann::json({{"parameter", "source"}, {"value", 0}}));
    EXPECT_EQ(node.at("bindings").at(1), nlohmann::json({{"parameter", "output"}, {"value", 1}}));

    vernonCompileResultDestroy(analyzed);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, ReflectsBackwardCapturesAsSharedForwardValues) {
    static const char module[] = R"mlir(
module {
  func.func @forward(%source: tensor<4xf32> {vernon.source_name = "source"
  })
      -> (tensor<4xf32> {                         })
      attributes {vernon_program.graph = "forward"} {
    %result = "vernon_program.compute"(%source) {
      callee = "Square.square", grid = array<i64: 4, 1, 1>,
      operand_names = ["source"], result_names = ["output"]
    } : (tensor<4xf32>) -> tensor<4xf32>
    func.return %result : tensor<4xf32>
  }
  func.func @backward(
      %source: tensor<4xf32> {vernon_program.capture_forward_value = 0 : i32
      },
      %output: tensor<4xf32> {vernon_program.capture_forward_value = 1 : i32
      },
      %output_cotangent: tensor<4xf32> {vernon.source_name = "output_cotangent"
      })
      -> (tensor<4xf32> {                         })
      attributes {vernon_program.graph = "backward"} {
    %gradient = "vernon_program.compute"(%source, %output, %output_cotangent) {
      callee = "Square.backward", grid = array<i64: 4, 1, 1>,
      operand_names = ["source", "output", "output_cotangent"], result_names = ["source_gradient"]
    } : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %gradient : tensor<4xf32>
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *analyzed = vernonCompilerValidateMlir(compiler, module, strlen(module));
    ASSERT_NE(analyzed, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(analyzed), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(analyzed).data, vernonCompileResultGetDiagnostics(analyzed).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(analyzed);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &execution = reflection.at("program_plan");
    ASSERT_EQ(execution.at("values").size(), 4u);
    ASSERT_EQ(execution.at("graphs").size(), 2u);
    const nlohmann::json &backward = execution.at("graphs").at(1);
    EXPECT_EQ(backward.at("arguments"), nlohmann::json::array({2}));
    EXPECT_EQ(backward.at("nodes").at(0).at("operands"), nlohmann::json::array({0, 1, 2}));

    vernonCompileResultDestroy(analyzed);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, PlansKernelCompileRequestsBeforeImplementationsAreProvided) {
    static const char program[] = R"mlir(
module {
  func.func @forward(%source: f32 {vernon.source_name = "source"})
      -> (f32 {vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%source) {
      callee = "Module.square",
      grid = array<i64: 1, 1, 1>,
      operand_names = ["source"],
      result_names = ["output"]
    } : (f32) -> f32
    func.return %result : f32
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(planned);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    ASSERT_EQ(reflection.at("kernel_compile_requests").size(), 1u);
    const nlohmann::json &request = reflection.at("kernel_compile_requests").at(0);
    EXPECT_EQ(request.at("id"), "forward:0");
    EXPECT_EQ(request.at("implementation_hint"), "Module.square");
    EXPECT_EQ(request.at("kind"), "compute");
    EXPECT_EQ(request.at("nodes"), nlohmann::json::array({0}));
    EXPECT_FALSE(request.at("region_mlir").get<std::string>().empty());
    EXPECT_EQ(reflection.at("program_plan").at("graphs").at(0).at("nodes").at(0).at("stage"), "forward:0");

    static const char implementation[] = R"mlir(
module {
  func.func @square(
      %source: f32 {
        vernon.interface = "input",
        vernon.location = 0 : i64,
        vernon.source_name = "source"
      }) -> (
      f32 {
        vernon.interface = "output",
        vernon.location = 0 : i64,
        vernon.source_name = "output"
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    return %source : f32
  }
})mlir";
    VernonCompileResult *compiled =
        vernonCompilerCompileMlir(compiler, implementation, strlen(implementation), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);
    const VernonStringView compiledReflection = vernonCompileResultGetReflection(compiled);
    const std::string requestId = "forward:0";
    const std::string stageId = "compiled/square";
    const std::string entry = "square";
    const VernonCompiledKernel kernel{{requestId.data(), requestId.size()},
                                      {stageId.data(), stageId.size()},
                                      {entry.data(), entry.size()},
                                      compiledReflection};
    VernonCompileResult *finalized =
        vernonCompilerFinalizeProgram(compiler, reflected.data, reflected.size, &kernel, 1);
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView finalizedReflection = vernonCompileResultGetReflection(finalized);
    const nlohmann::json finalizedJson =
        nlohmann::json::parse(finalizedReflection.data, finalizedReflection.data + finalizedReflection.size);
    EXPECT_FALSE(finalizedJson.contains("program"));
    EXPECT_FALSE(finalizedJson.contains("compiled_kernels"));
    EXPECT_FALSE(finalizedJson.contains("kernel_compile_requests"));
    const nlohmann::json &canonical = finalizedJson.at("canonical_program");
    ASSERT_EQ(canonical.at("graphs").size(), 1u);
    EXPECT_EQ(canonical.at("parameters"), nlohmann::json::array());
    EXPECT_EQ(canonical.at("storages"), nlohmann::json::array());
    EXPECT_EQ(canonical.at("graphs").at(0).at("nodes").at(0).at("accesses"), nlohmann::json::array());
    EXPECT_EQ(canonical.at("graphs").at(0).at("nodes").at(0).at("operation").at("workgroups"),
              nlohmann::json::array({1, 1, 1}));
    EXPECT_FALSE(canonical.contains("signature"));
    const nlohmann::json &abi = canonical.at("abi");
    ASSERT_EQ(abi.at("boundary_slots").size(), 2u);
    const nlohmann::json &inputValue = canonical.at("values").at(0);
    const nlohmann::json &outputValue = canonical.at("values").at(1);
    EXPECT_EQ(abi.at("boundary_slots").at(0), nlohmann::json({{"id", 0},
                                                              {"path", "source"},
                                                              {"value", 0},
                                                              {"role", "input"},
                                                              {"direction", "input"},
                                                              {"category", "value"},
                                                              {"access", "read"},
                                                              {"logical_type", inputValue.at("type")},
                                                              {"outer_shape", inputValue.at("shape")},
                                                              {"alias_owner", "value:0"},
                                                              {"value_layout", inputValue.at("value_layout")}}));
    EXPECT_EQ(abi.at("boundary_slots").at(1), nlohmann::json({{"id", 1},
                                                              {"path", "output"},
                                                              {"value", 1},
                                                              {"role", "output"},
                                                              {"direction", "output"},
                                                              {"category", "value"},
                                                              {"access", "write"},
                                                              {"logical_type", outputValue.at("type")},
                                                              {"outer_shape", outputValue.at("shape")},
                                                              {"alias_owner", "value:1"},
                                                              {"value_layout", outputValue.at("value_layout")},
                                                              {"publication", "commit_after_success"}}));
    EXPECT_TRUE(abi.at("derivative_projections").empty());
    const nlohmann::json &contract = finalizedJson.at("stage_contracts").at(requestId);
    EXPECT_EQ(contract.at("operation"), "compute");
    EXPECT_EQ(canonical.at("stages").at(requestId).at("contract_hash"), canonical_sha256(contract));

    nlohmann::json mismatchedReflection =
        nlohmann::json::parse(compiledReflection.data, compiledReflection.data + compiledReflection.size);
    mismatchedReflection.at("entries").at(0)["stage"] = "vertex";
    const std::string mismatchedBytes = mismatchedReflection.dump();
    const VernonCompiledKernel mismatchedKernel{
        {requestId.data(), requestId.size()},
        {stageId.data(), stageId.size()},
        {entry.data(), entry.size()},
        {mismatchedBytes.data(), mismatchedBytes.size()},
    };
    VernonCompileResult *mismatched =
        vernonCompilerFinalizeProgram(compiler, reflected.data, reflected.size, &mismatchedKernel, 1);
    ASSERT_NE(mismatched, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(mismatched), VERNON_STATUS_VERIFICATION_ERROR);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(mismatched), "does not match"));
    vernonCompileResultDestroy(mismatched);

    nlohmann::json reorderedPlan = reflection;
    nlohmann::json &planValues = reorderedPlan.at("program_plan").at("values");
    ASSERT_GE(planValues.size(), 2u);
    std::swap(planValues.at(0), planValues.at(1));
    const std::string reorderedBytes = reorderedPlan.dump();
    VernonCompileResult *reordered =
        vernonCompilerFinalizeProgram(compiler, reorderedBytes.data(), reorderedBytes.size(), &kernel, 1);
    ASSERT_NE(reordered, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(reordered), VERNON_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(reordered), "does not have id 0"));
    vernonCompileResultDestroy(reordered);

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(compiled);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, FinalizesMultiNodeComputeGraphAsOneCanonicalProgram) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %source: !vernon.tensor_view<f32, [4], "read", "device"> {
        vernon.source_name = "source"})
      -> (!vernon.tensor_view<f32, [4], "read_write", "device"> {
        vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %middle = "vernon_program.compute"(%source) {
      callee = "Module.copy", grid = array<i64: 4, 1, 1>,
      operand_names = ["source"], result_names = ["output"]
    } : (!vernon.tensor_view<f32, [4], "read", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    %output = "vernon_program.compute"(%middle) {
      callee = "Module.copy", grid = array<i64: 4, 1, 1>,
      operand_names = ["source"], result_names = ["output"]
    } : (!vernon.tensor_view<f32, [4], "read_write", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    func.return %output : !vernon.tensor_view<f32, [4], "read_write", "device">
  }
})mlir";
    static const char implementation[] = R"mlir(
module {
  func.func @copy(
      %source: !vernon.tensor_view<f32, [4], "read", "device"> {
        vernon.interface = "resource", vernon.source_name = "source",
        vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %output: !vernon.tensor_view<f32, [4], "write", "device"> {
        vernon.interface = "resource", vernon.source_name = "output",
        vernon.set = 0 : i64, vernon.binding = 1 : i64
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    return
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    VernonCompileResult *compiled =
        vernonCompilerCompileMlir(compiler, implementation, strlen(implementation), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);

    const VernonStringView plannedReflection = vernonCompileResultGetReflection(planned);
    const VernonStringView compiledReflection = vernonCompileResultGetReflection(compiled);
    const nlohmann::json compiledJson =
        nlohmann::json::parse(compiledReflection.data, compiledReflection.data + compiledReflection.size);
    const nlohmann::json &metadata = compiledJson.at("entries").at(0).at("metadata_carrier");
    EXPECT_EQ(metadata.at("profile"), "host_metadata");
    EXPECT_EQ(metadata.at("carrier"), "cpu_call_frame");
    EXPECT_EQ(metadata.at("representation"), sizeof(void *) == 8 ? "i64" : "i32");
    EXPECT_EQ(metadata.at("interface_plan").at("canonical_layout_hash").get<std::string>().size(), 64u);
    EXPECT_FALSE(metadata.contains("parameter_ordinal"));
    EXPECT_EQ(metadata.dump().find("tensor_view_descriptor"), std::string::npos);
    EXPECT_EQ(metadata.dump().find("\"signed\""), std::string::npos);
    const std::string firstRequest = "forward:0";
    const std::string secondRequest = "forward:1";
    const std::string sharedStage = "compiled/shared-copy";
    const std::string entry = "copy";
    const VernonCompiledKernel kernels[] = {
        {{firstRequest.data(), firstRequest.size()},
         {sharedStage.data(), sharedStage.size()},
         {entry.data(), entry.size()},
         compiledReflection},
        {{secondRequest.data(), secondRequest.size()},
         {sharedStage.data(), sharedStage.size()},
         {entry.data(), entry.size()},
         compiledReflection},
    };
    VernonCompileResult *finalized = vernonCompilerFinalizeProgram(compiler, plannedReflection.data,
                                                                   plannedReflection.size, kernels, std::size(kernels));
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(finalized);
    const nlohmann::json result = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &canonical = result.at("canonical_program");
    ASSERT_EQ(canonical.at("graphs").size(), 1u);
    ASSERT_EQ(canonical.at("graphs").at(0).at("nodes").size(), 2u);
    EXPECT_EQ(canonical.at("graphs").at(0).at("nodes").at(0).at("stage"), firstRequest);
    EXPECT_EQ(canonical.at("graphs").at(0).at("nodes").at(1).at("stage"), secondRequest);
    EXPECT_FALSE(canonical.at("graphs").at(0).at("nodes").at(0).contains("dependencies"));
    EXPECT_FALSE(canonical.at("graphs").at(0).at("nodes").at(1).contains("dependencies"));
    EXPECT_EQ(canonical.at("values").at(1).at("origin").at("node"), 0);
    EXPECT_EQ(canonical.at("values").at(2).at("origin").at("node"), 1);
    EXPECT_EQ(canonical.at("values").at(1).at("storage"), canonical.at("storages").at(1).at("id"));
    EXPECT_FALSE(result.contains("program"));
    EXPECT_EQ(result.at("stage_contracts").size(), 2u);
    EXPECT_EQ(canonical.at("stages").at(firstRequest).at("contract_hash"),
              canonical_sha256(result.at("stage_contracts").at(firstRequest)));
    EXPECT_EQ(canonical.at("stages").at(secondRequest).at("contract_hash"),
              canonical_sha256(result.at("stage_contracts").at(secondRequest)));
    EXPECT_TRUE(result.at("stage_contracts")
                    .at(firstRequest)
                    .at("reflection")
                    .at("metadata_carriers")
                    .at("compute")
                    .contains("fields"));
    EXPECT_TRUE(result.at("target_implementations")
                    .at(firstRequest)
                    .at("metadata_carriers")
                    .at("compute")
                    .contains("interface_plan"));

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(compiled);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, FinalizesGraphicsProgramWithCanonicalAttachmentContract) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %target: !vernon.texture<"2d", f32, "rgba8_unorm", "read_write"> {
        vernon.source_name = "target"
      }) -> (!vernon.texture<"2d", f32, "rgba8_unorm", "read_write"> {
        vernon.source_name = "target"
      }) attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.target"],
        vernon_program.result_names = ["output.target"]
      } {
    %updated = "vernon_program.graphics"(%target) {
      callee = "draw",
      topology = "triangle_list",
      operand_names = [],
      result_names = ["target"],
      vernon_program.control_slots = array<i64: 1, 2, 3>,
      vernon_program.graphics_state = "{\"color_blends\":[],\"depth_stencil\":{\"back\":{\"compare\":\"ALWAYS\",\"depth_fail\":\"KEEP\",\"pass_operation\":\"KEEP\",\"stencil_fail\":\"KEEP\"},\"depth_compare\":\"LESS\",\"depth_test\":false,\"depth_write\":false,\"front\":{\"compare\":\"ALWAYS\",\"depth_fail\":\"KEEP\",\"pass_operation\":\"KEEP\",\"stencil_fail\":\"KEEP\"},\"stencil_read_mask\":255,\"stencil_test\":false,\"stencil_write_mask\":255},\"rasterization\":{\"cull_mode\":\"NONE\",\"depth_bias_constant\":0.0,\"depth_bias_slope\":0.0,\"depth_clamp\":false,\"front_face\":\"COUNTER_CLOCKWISE\"}}"
    } : (!vernon.texture<"2d", f32, "rgba8_unorm", "read_write">)
        -> !vernon.texture<"2d", f32, "rgba8_unorm", "read_write">
    func.return %updated : !vernon.texture<"2d", f32, "rgba8_unorm", "read_write">
  }
})mlir";
    static const char vertexReflection[] = R"json({
      "entries": [
        {
          "name": "vertex_main",
          "stage": "vertex",
          "arguments": [],
          "results": [
            {
              "index": 0,
              "type": "tensor<4xf32>",
              "vernon.interface": "output",
              "vernon.builtin": "position"
            }
          ]
        }
      ],
      "required_features": ["vertex_feature"],
      "implementation": {
        "target": "metal",
        "metadata": {"resource_slots": [{
          "entry_point": "vertex_main", "stage": "vertex", "kind": "buffer", "name": "vertices",
          "set": 0, "binding": 0, "argument_buffer_index": 0, "member_id": 0,
          "direct_buffer_index": 4294967295, "count": 1
        }]}
      },
      "target": {"kind": "metal", "options": {}},
      "program_version": 1
    })json";
    static const char fragmentReflection[] = R"json({
      "entries": [
        {
          "name": "fragment_main",
          "stage": "fragment",
          "arguments": [],
          "results": [
            {
              "index": 0,
              "type": "tensor<4xf32>",
              "vernon.interface": "output",
              "vernon.location": 0
            }
          ]
        }
      ],
      "required_features": ["fragment_feature", "vertex_feature"],
      "implementation": {
        "target": "metal",
        "metadata": {"resource_slots": [{
          "entry_point": "fragment_main", "stage": "fragment", "kind": "texture", "name": "albedo",
          "set": 0, "binding": 1, "argument_buffer_index": 0, "member_id": 1,
          "direct_buffer_index": 4294967295, "count": 1
        }]}
      },
      "target": {"kind": "metal", "options": {}},
      "program_version": 1
    })json";
    static const char mismatchedFragmentReflection[] = R"json({
      "entries": [{
        "name": "fragment_main",
        "stage": "fragment",
        "arguments": [],
        "results": [{
          "index": 0,
          "type": "tensor<4xf32>",
          "vernon.interface": "output",
          "vernon.location": 0
        }]
      }],
      "required_features": [],
      "implementation": {"target": "vulkan", "metadata": {}},
      "target": {"kind": "vulkan", "options": {}},
      "program_version": 1
    })json";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView plannedReflection = vernonCompileResultGetReflection(planned);
    const std::string requestId = "forward:0";
    const std::string stageId = "compiled/draw";
    const std::string vertexEntry = "vertex_main";
    const std::string fragmentEntry = "fragment_main";
    const VernonCompiledKernel compiled[]{
        {{requestId.data(), requestId.size()},
         {stageId.data(), stageId.size()},
         {vertexEntry.data(), vertexEntry.size()},
         {vertexReflection, strlen(vertexReflection)}},
        {{requestId.data(), requestId.size()},
         {stageId.data(), stageId.size()},
         {fragmentEntry.data(), fragmentEntry.size()},
         {fragmentReflection, strlen(fragmentReflection)}},
    };
    const uint64_t targetShape[]{64, 32};
    const VernonProgramShapeFact shape{
        {requestId.data(), requestId.size()}, {"target", strlen("target")}, targetShape, std::size(targetShape)};
    const VernonCompiledKernel duplicateRoles[]{compiled[0], compiled[0]};
    VernonCompileResult *duplicate = vernonCompilerFinalizeProgramWithShapes(
        compiler, plannedReflection.data, plannedReflection.size, duplicateRoles, std::size(duplicateRoles), &shape, 1);
    ASSERT_NE(duplicate, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(duplicate), VERNON_STATUS_VERIFICATION_ERROR);
    vernonCompileResultDestroy(duplicate);

    nlohmann::json unknownMetadataJson = nlohmann::json::parse(vertexReflection);
    unknownMetadataJson["implementation"]["metadata"]["unknown"] = nlohmann::json::array();
    const std::string unknownMetadataText = unknownMetadataJson.dump();
    VernonCompiledKernel unknownMetadata[]{compiled[0], compiled[1]};
    unknownMetadata[0].reflection = {unknownMetadataText.data(), unknownMetadataText.size()};
    VernonCompileResult *unknown =
        vernonCompilerFinalizeProgramWithShapes(compiler, plannedReflection.data, plannedReflection.size,
                                                unknownMetadata, std::size(unknownMetadata), &shape, 1);
    ASSERT_NE(unknown, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(unknown), VERNON_STATUS_VERIFICATION_ERROR);
    vernonCompileResultDestroy(unknown);

    VernonCompiledKernel mismatchedTarget[]{compiled[0], compiled[1]};
    mismatchedTarget[1].reflection = {mismatchedFragmentReflection, strlen(mismatchedFragmentReflection)};
    VernonCompileResult *mismatched =
        vernonCompilerFinalizeProgramWithShapes(compiler, plannedReflection.data, plannedReflection.size,
                                                mismatchedTarget, std::size(mismatchedTarget), &shape, 1);
    ASSERT_NE(mismatched, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(mismatched), VERNON_STATUS_VERIFICATION_ERROR);
    vernonCompileResultDestroy(mismatched);

    VernonCompileResult *finalized = vernonCompilerFinalizeProgramWithShapes(
        compiler, plannedReflection.data, plannedReflection.size, compiled, std::size(compiled), &shape, 1);
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(finalized);
    const nlohmann::json result = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &canonical = result.at("canonical_program");
    const nlohmann::json &node = canonical.at("graphs").at(0).at("nodes").at(0);
    EXPECT_EQ(canonical.at("stages").at(requestId).at("operation"), "graphics");
    EXPECT_EQ(node.at("accesses").at(0).at("tag"), "attachment");
    EXPECT_EQ(node.at("operation").at("tag"), "graphics");
    EXPECT_EQ(node.at("operation").at("render_pass").at("control"), 1);
    EXPECT_EQ(node.at("operation").at("render_pass").at("colors").at(0).at("formats"),
              nlohmann::json::array({"rgba8_unorm"}));
    EXPECT_EQ(node.at("operation").at("draw").at("control"), 2);
    EXPECT_EQ(node.at("operation").at("dynamic_state").at("control"), 3);
    EXPECT_FALSE(node.at("operation").contains("render_area"));
    const nlohmann::json &targetAbi = canonical.at("abi").at("boundary_slots").at(0);
    EXPECT_EQ(targetAbi.at("role"), "input");
    EXPECT_EQ(targetAbi.at("access"), "read_write");
    const size_t targetValue = targetAbi.at("value").get<size_t>();
    const size_t targetStorage = canonical.at("values").at(targetValue).at("storage").get<size_t>();
    EXPECT_EQ(canonical.at("values").at(targetValue).at("shape"), nlohmann::json::array({64, 32}));
    EXPECT_EQ(canonical.at("storages").at(targetStorage).at("descriptor").at("tag"), "image");
    const nlohmann::json &contract = result.at("stage_contracts").at(requestId);
    EXPECT_EQ(contract.at("operation"), "graphics");
    EXPECT_EQ(contract.at("reflection").at("graphics").at("topology"), "triangle_list");
    EXPECT_EQ(contract.at("reflection").at("graphics").at("fragment_outputs").at(0).at("location"), 0);
    EXPECT_EQ(contract.at("reflection").at("required_features"),
              nlohmann::json::array({"fragment_feature", "vertex_feature"}));
    EXPECT_EQ(canonical.at("stages").at(requestId).at("contract_hash"), canonical_sha256(contract));
    EXPECT_EQ(result.at("target_implementations").at(requestId).at("target"), "metal");
    EXPECT_EQ(result.at("target_implementations").at(requestId).at("metadata").at("resource_slots").size(), 2u);
    EXPECT_EQ(canonical.dump().find("metal_"), std::string::npos);

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, FinalizesDynamicComputeControlsFromCanonicalProgram) {
    static const char kernel[] = R"mlir(
module {
  func.func @increment(
      %values: !vernon.tensor_view<f32, [-1], "read_write", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "values",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      },
      %id: tensor<3xi32> {
        vernon.interface = "input",
        vernon.builtin = "global_invocation_id",
                vernon.abi_leaf_dtypes = ["u32"]
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    return
  }
})mlir";
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %values: !vernon.tensor_view<f32, [-1], "read_write", "device"> {
        vernon.source_name = "values"},
      %groups_x: i32 {vernon.source_name = "groups_x",                       vernon.abi_leaf_dtypes = ["u32"]},
      %groups_y: i32 {vernon.source_name = "groups_y",                       vernon.abi_leaf_dtypes = ["u32"]},
      %groups_z: i32 {vernon.source_name = "groups_z",                       vernon.abi_leaf_dtypes = ["u32"]})
      -> (!vernon.tensor_view<f32, [-1], "read_write", "device"> {
        vernon.source_name = "values"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.values", "input.groups_x", "input.groups_y", "input.groups_z"],
        vernon_program.result_names = ["output.values"]
      } {
    %result = "vernon_program.compute"(%values) {
      callee = "increment",
      grid = array<i64: 1, 1, 1>,
      vernon_program.grid_control_arguments = array<i64: 1, 2, 3>,
      operand_names = ["values"],
      result_names = ["values"],
      vernon_program.operand_accesses = ["read_write"],
      vernon_program.result_resource_sources = array<i64: 0>
    } : (!vernon.tensor_view<f32, [-1], "read_write", "device">)
        -> !vernon.tensor_view<f32, [-1], "read_write", "device">
    func.return %result : !vernon.tensor_view<f32, [-1], "read_write", "device">
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(planned);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &execution = reflection.at("program_plan");
    const nlohmann::json &graph = execution.at("graphs").at(0);
    const nlohmann::json &node = graph.at("nodes").at(0);
    ASSERT_EQ(reflection.at("kernel_compile_requests").size(), 1u);
    const nlohmann::json &request = reflection.at("kernel_compile_requests").at(0);
    EXPECT_EQ(request.at("implementation_hint"), "increment");
    EXPECT_NE(request.at("region_mlir").get<std::string>().find("vernon_program.compute"), std::string::npos);
    EXPECT_EQ(request.at("bindings"), nlohmann::json::array({{{"parameter", "values"}, {"value", 0}}}));
    EXPECT_EQ(graph.at("arguments"), nlohmann::json::array({0, 1, 2, 3}));
    EXPECT_EQ(node.at("operands"), nlohmann::json::array({0, 1, 2, 3}));
    EXPECT_EQ(node.at("bindings"), nlohmann::json::array({{{"parameter", "values"}, {"value", 0}}}));
    ASSERT_EQ(node.at("resources").size(), 1u);
    EXPECT_EQ(node.at("resources").at(0), nlohmann::json({{"value", 0}, {"access", "read_write"}, {"after", 4}}));
    EXPECT_EQ(node.at("results"), nlohmann::json::array({4}));
    EXPECT_EQ(node.at("grid"),
              nlohmann::json::array(
                  {{{"control", {{"value", 1}}}}, {{"control", {{"value", 2}}}}, {{"control", {{"value", 3}}}}}));
    EXPECT_EQ(request.at("grid"), node.at("grid"));

    VernonCompileResult *compiled = vernonCompilerCompileMlir(compiler, kernel, strlen(kernel), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);
    const VernonStringView compiledReflection = vernonCompileResultGetReflection(compiled);
    const std::string requestId = request.at("id").get<std::string>();
    const std::string stageId = "compiled/increment";
    const std::string entry = "increment";
    const VernonCompiledKernel compiledKernel{{requestId.data(), requestId.size()},
                                              {stageId.data(), stageId.size()},
                                              {entry.data(), entry.size()},
                                              compiledReflection};
    VernonCompileResult *finalized =
        vernonCompilerFinalizeProgram(compiler, reflected.data, reflected.size, &compiledKernel, 1);
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView finalizedReflection = vernonCompileResultGetReflection(finalized);
    const nlohmann::json finalizedJson =
        nlohmann::json::parse(finalizedReflection.data, finalizedReflection.data + finalizedReflection.size);
    const nlohmann::json &canonical = finalizedJson.at("canonical_program");
    ASSERT_EQ(canonical.at("storages").size(), 1u);
    EXPECT_EQ(canonical.at("storages").at(0).at("initial_value"), 0);
    EXPECT_EQ(canonical.at("storages").at(0).at("descriptor").at("byte_length"), 0);
    EXPECT_FALSE(canonical.contains("shape_symbols"));
    EXPECT_FALSE(canonical.contains("shape_constraints"));
    EXPECT_FALSE(canonical.contains("alias_preconditions"));
    EXPECT_EQ(canonical.at("values").at(0).at("shape"), nlohmann::json::array({-1}));
    EXPECT_EQ(canonical.at("storages").at(0).at("mutability"), "mutable");
    EXPECT_EQ(canonical.at("values").at(0).at("storage"), 0);
    EXPECT_EQ(canonical.at("values").at(4).at("storage"), 0);
    EXPECT_EQ(canonical.at("values").at(0).at("origin"),
              nlohmann::json({{"tag", "argument"}, {"graph", "forward"}, {"slot", 0}}));
    EXPECT_EQ(canonical.at("values").at(4).at("origin"),
              nlohmann::json({{"tag", "node_result"}, {"graph", "forward"}, {"node", 0}}));
    const nlohmann::json &canonicalNode = canonical.at("graphs").at(0).at("nodes").at(0);
    EXPECT_EQ(canonicalNode.at("accesses"),
              nlohmann::json::array(
                  {{{"tag", "write"}, {"storage", 0}, {"before", 0}, {"after", 4}, {"access", "read_write"}}}));
    EXPECT_EQ(canonicalNode.at("operation").at("workgroups"), node.at("grid"));
    EXPECT_EQ(canonical.at("stages").at(requestId).at("contract_hash"),
              canonical_sha256(finalizedJson.at("stage_contracts").at(requestId)));

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(compiled);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, EmitsCanonicalUnsignedProgramSemanticType) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %budget: tensor<3xi32> {
        vernon.source_name = "budget",
        vernon.abi_leaf_dtypes = ["u32"]
      })
      -> (tensor<3xi32> {
        vernon.source_name = "output",
        vernon.abi_leaf_dtypes = ["u32"]
      })
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.budget"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%budget) {
      callee = "Identity.copy",
      grid = array<i64: 1, 1, 1>,
      operand_names = ["source"],
      result_names = ["output"],
      vernon_program.result_abi_leaf_dtypes = [["u32"]]
    } : (tensor<3xi32>) -> tensor<3xi32>
    func.return %result : tensor<3xi32>
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *analyzed = vernonCompilerValidateMlir(compiler, program, strlen(program));
    ASSERT_NE(analyzed, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(analyzed), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(analyzed).data, vernonCompileResultGetDiagnostics(analyzed).size);
    const VernonStringView reflection = vernonCompileResultGetReflection(analyzed);
    const nlohmann::json reflected = nlohmann::json::parse(reflection.data, reflection.data + reflection.size);
    const nlohmann::json &value = reflected.at("program_plan").at("values").at(0);
    EXPECT_EQ(value.at("type"), "tensor<3xu32>");
    EXPECT_EQ(value.at("value_layout").at("logical_type"), "tensor<3xu32>");
    ASSERT_EQ(value.at("value_layout").at("leaves").size(), 1u);
    EXPECT_EQ(value.at("value_layout").at("leaves").at(0).at("dtype"), "u32");
    vernonCompileResultDestroy(analyzed);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, EmitsCanonicalNestedProgramSemanticType) {
    static const char program[] = R"mlir(
module {
  "vernon.struct"() {
    abi_leaf_dtypes = ["u32", "f32"],
    fields = ["id:i32", "weights:tensor<2xf32>"],
    sym_name = "Payload"
  } : () -> ()
  func.func @forward(
      %payload: !vernon.struct<"Payload"> {
        vernon.source_name = "payload",
        vernon.abi_leaf_dtypes = ["u32", "f32"]
      })
      -> (!vernon.struct<"Payload"> {
        vernon.source_name = "output",
        vernon.abi_leaf_dtypes = ["u32", "f32"]
      })
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.payload"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%payload) {
      callee = "Identity.copy",
      grid = array<i64: 1, 1, 1>,
      operand_names = ["source"],
      result_names = ["output"],
      vernon_program.result_abi_leaf_dtypes = [["u32", "f32"]]
    } : (!vernon.struct<"Payload">) -> !vernon.struct<"Payload">
    func.return %result : !vernon.struct<"Payload">
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *analyzed = vernonCompilerValidateMlir(compiler, program, strlen(program));
    ASSERT_NE(analyzed, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(analyzed), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(analyzed).data, vernonCompileResultGetDiagnostics(analyzed).size);
    const VernonStringView reflection = vernonCompileResultGetReflection(analyzed);
    const nlohmann::json reflected = nlohmann::json::parse(reflection.data, reflection.data + reflection.size);
    const nlohmann::json &value = reflected.at("program_plan").at("values").at(0);
    constexpr const char *expected = "struct<id:u32,weights:tensor<2xf32>>";
    EXPECT_EQ(value.at("type"), expected);
    EXPECT_EQ(value.at("value_layout").at("logical_type"), expected);
    const nlohmann::json &leaves = value.at("value_layout").at("leaves");
    ASSERT_EQ(leaves.size(), 2u);
    EXPECT_EQ(leaves.at(0).at("dtype"), "u32");
    EXPECT_EQ(leaves.at(1).at("dtype"), "f32");
    vernonCompileResultDestroy(analyzed);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, RejectsProgramDtypeStorageMismatch) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %value: tensor<3xi32> {
        vernon.source_name = "value",
        vernon.abi_leaf_dtypes = ["f32"]
      }) attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.value"]
      } {
    func.return
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *analyzed = vernonCompilerValidateMlir(compiler, program, strlen(program));
    ASSERT_NE(analyzed, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(analyzed), VERNON_STATUS_VERIFICATION_ERROR);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(analyzed),
                              "cannot derive canonical executable Program semantic type"));
    vernonCompileResultDestroy(analyzed);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, RejectsKernelStorageEffectDeclarationConflicts) {
    static const char kernel[] = R"mlir(
module {
  func.func @invalid(
      %values: !vernon.tensor_view<f32, [4], "read", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "values",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>,
        vernon.storage_effects = [{owner = "values", kind = "write", region = "whole"}]
      } {
    return
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerCompileMlir(compiler, kernel, strlen(kernel), VERNON_TARGET_CPU);
    ASSERT_NE(planned, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_VERIFICATION_ERROR);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(planned), "conflicts with declared access"));
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, FinalizesOwnedDynamicZerosLikeFromLikeSource) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %source: !vernon.tensor_view<f32, [-1, -1], "read", "device"> {
        vernon.source_name = "source"})
      -> (!vernon.tensor_view<f32, [-1, -1], "read_write", "device"> {
        vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %buffer = "vernon.intrinsic"(%source) {name = "zeros_like"
    }
        : (!vernon.tensor_view<f32, [-1, -1], "read", "device">)
        -> !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
    %result = "vernon_program.compute"(%source, %buffer) {
      callee = "Module.copy", grid = array<i64: 1, 1, 1>,
      operand_names = ["source", "output"], result_names = ["output"],
      vernon_program.operand_accesses = ["read", "write"],
      vernon_program.result_resource_sources = array<i64: 1>
    } : (!vernon.tensor_view<f32, [-1, -1], "read", "device">,
         !vernon.tensor_view<f32, [-1, -1], "read_write", "device">)
        -> !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
    func.return %result : !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
  }
})mlir";
    static const char implementation[] = R"mlir(
module {
  func.func @copy(
      %source: !vernon.tensor_view<f32, [-1, -1], "read", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "source",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      },
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "output",
        vernon.set = 0 : i64,
        vernon.binding = 1 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    return
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView plannedReflection = vernonCompileResultGetReflection(planned);
    const nlohmann::json reflection =
        nlohmann::json::parse(plannedReflection.data, plannedReflection.data + plannedReflection.size);
    const nlohmann::json &values = reflection.at("program_plan").at("values");
    bool foundLike = false;
    for (const auto &value : values) {
        if (value.contains("like")) {
            foundLike = true;
            EXPECT_EQ(value.at("like"), 0);
            EXPECT_EQ(value.at("shape"), nlohmann::json::array({-1, -1}));
        }
    }
    EXPECT_TRUE(foundLike);
    ASSERT_EQ(reflection.at("kernel_compile_requests").size(), 1u);
    const nlohmann::json &request = reflection.at("kernel_compile_requests").at(0);
    EXPECT_FALSE(request.contains("kind") && request.at("kind") == "storage");

    VernonCompileResult *compiled =
        vernonCompilerCompileMlir(compiler, implementation, strlen(implementation), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);
    const VernonStringView compiledReflection = vernonCompileResultGetReflection(compiled);
    const std::string requestId = request.at("id").get<std::string>();
    const std::string stageId = "compiled/copy";
    const std::string entry = "copy";
    const VernonCompiledKernel kernel{{requestId.data(), requestId.size()},
                                      {stageId.data(), stageId.size()},
                                      {entry.data(), entry.size()},
                                      compiledReflection};
    VernonCompileResult *finalized =
        vernonCompilerFinalizeProgram(compiler, plannedReflection.data, plannedReflection.size, &kernel, 1);
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView finalizedReflection = vernonCompileResultGetReflection(finalized);
    const nlohmann::json finalizedJson =
        nlohmann::json::parse(finalizedReflection.data, finalizedReflection.data + finalizedReflection.size);
    const nlohmann::json &canonical = finalizedJson.at("canonical_program");
    ASSERT_GE(canonical.at("storages").size(), 2u);
    bool foundOwnedDyn = false;
    for (const auto &storage : canonical.at("storages")) {
        if (storage.at("ownership") != "owned")
            continue;
        foundOwnedDyn = true;
        EXPECT_TRUE(storage.at("descriptor").at("byte_length").is_array());
        EXPECT_EQ(storage.at("descriptor").at("byte_length"),
                  nlohmann::json::array({{{"dimension", {{"control", {{"value", 0}}}, {"axis", 0}}}},
                                         {{"dimension", {{"control", {{"value", 0}}}, {"axis", 1}}}}}));
        EXPECT_NE(storage.at("descriptor").at("byte_length"), 0);
        EXPECT_FALSE(json_contains_capture(storage.at("descriptor")));
    }
    EXPECT_TRUE(foundOwnedDyn);
    bool foundDynValue = false;
    for (const auto &value : canonical.at("values")) {
        if (value.at("shape") == nlohmann::json::array({-1, -1}))
            foundDynValue = true;
        EXPECT_FALSE(value.contains("like"));
    }
    EXPECT_TRUE(foundDynValue);
    EXPECT_FALSE(canonical.contains("shape_symbols"));
    EXPECT_FALSE(canonical.contains("shape_constraints"));
    EXPECT_FALSE(canonical.contains("alias_preconditions"));

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(compiled);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, PlansFromValuesWithoutLike) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %source: !vernon.tensor_view<f32, [4], "read", "device"> {
        vernon.source_name = "source"})
      -> (!vernon.tensor_view<f32, [4], "read_write", "device"> {
        vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %buffer = "vernon.intrinsic"(%source) {name = "from_values"
    }
        : (!vernon.tensor_view<f32, [4], "read", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    %result = "vernon_program.compute"(%source, %buffer) {
      callee = "Module.copy", grid = array<i64: 1, 1, 1>,
      operand_names = ["source", "output"], result_names = ["output"],
      vernon_program.operand_accesses = ["read", "write"],
      vernon_program.result_resource_sources = array<i64: 1>
    } : (!vernon.tensor_view<f32, [4], "read", "device">,
         !vernon.tensor_view<f32, [4], "read_write", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    func.return %result : !vernon.tensor_view<f32, [4], "read_write", "device">
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView plannedReflection = vernonCompileResultGetReflection(planned);
    const nlohmann::json reflection =
        nlohmann::json::parse(plannedReflection.data, plannedReflection.data + plannedReflection.size);
    for (const auto &value : reflection.at("program_plan").at("values"))
        EXPECT_FALSE(value.contains("like"));

    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, FinalizesBackwardZerosLikeFromCapturedNodeResult) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %source: !vernon.tensor_view<f32, [-1, -1], "read", "device"> {
        vernon.source_name = "source"})
      -> (!vernon.tensor_view<f32, [-1, -1], "read_write", "device"> {
        vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %buffer = "vernon.intrinsic"(%source) {name = "zeros_like"
    }
        : (!vernon.tensor_view<f32, [-1, -1], "read", "device">)
        -> !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
    %result = "vernon_program.compute"(%source, %buffer) {
      callee = "Module.copy", grid = array<i64: 1, 1, 1>,
      operand_names = ["source", "output"], result_names = ["output"],
      vernon_program.operand_accesses = ["read", "write"],
      vernon_program.result_resource_sources = array<i64: 1>
    } : (!vernon.tensor_view<f32, [-1, -1], "read", "device">,
         !vernon.tensor_view<f32, [-1, -1], "read_write", "device">)
        -> !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
    func.return %result : !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
  }
  func.func @backward(
      %output: !vernon.tensor_view<f32, [-1, -1], "read", "device">
          {vernon_program.capture_forward_value = 2 : i32
                      },
      %cotangent: !vernon.tensor_view<f32, [-1, -1], "read", "device">
          {vernon.source_name = "output"})
      -> (!vernon.tensor_view<f32, [-1, -1], "read_write", "device"> {
        vernon.source_name = "source"})
      attributes {
        vernon_program.graph = "backward",
        vernon_program.argument_names = ["cotangent.output"],
        vernon_program.result_names = ["gradient.source"]
      } {
    %buffer = "vernon.intrinsic"(%output) {name = "zeros_like"
    }
        : (!vernon.tensor_view<f32, [-1, -1], "read", "device">)
        -> !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
    %gradient = "vernon_program.compute"(%cotangent, %buffer) {
      callee = "Module.copy", grid = array<i64: 1, 1, 1>,
      operand_names = ["source", "output"], result_names = ["output"],
      vernon_program.operand_accesses = ["read", "write"],
      vernon_program.result_resource_sources = array<i64: 1>
    } : (!vernon.tensor_view<f32, [-1, -1], "read", "device">,
         !vernon.tensor_view<f32, [-1, -1], "read_write", "device">)
        -> !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
    func.return %gradient : !vernon.tensor_view<f32, [-1, -1], "read_write", "device">
  }
})mlir";
    static const char implementation[] = R"mlir(
module {
  func.func @copy(
      %source: !vernon.tensor_view<f32, [-1, -1], "read", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "source",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      },
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "output",
        vernon.set = 0 : i64,
        vernon.binding = 1 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    return
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView plannedReflection = vernonCompileResultGetReflection(planned);
    const nlohmann::json reflection =
        nlohmann::json::parse(plannedReflection.data, plannedReflection.data + plannedReflection.size);
    ASSERT_EQ(reflection.at("kernel_compile_requests").size(), 2u);
    VernonCompileResult *compiled =
        vernonCompilerCompileMlir(compiler, implementation, strlen(implementation), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);
    const VernonStringView compiledReflection = vernonCompileResultGetReflection(compiled);
    const std::string forwardId = reflection.at("kernel_compile_requests").at(0).at("id").get<std::string>();
    const std::string backwardId = reflection.at("kernel_compile_requests").at(1).at("id").get<std::string>();
    const std::string stageId = "compiled/copy";
    const std::string entry = "copy";
    const VernonCompiledKernel kernels[2] = {{
                                                 {forwardId.data(), forwardId.size()},
                                                 {stageId.data(), stageId.size()},
                                                 {entry.data(), entry.size()},
                                                 compiledReflection,
                                             },
                                             {
                                                 {backwardId.data(), backwardId.size()},
                                                 {stageId.data(), stageId.size()},
                                                 {entry.data(), entry.size()},
                                                 compiledReflection,
                                             }};
    VernonCompileResult *finalized =
        vernonCompilerFinalizeProgram(compiler, plannedReflection.data, plannedReflection.size, kernels, 2);
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView finalizedReflection = vernonCompileResultGetReflection(finalized);
    const nlohmann::json finalizedJson =
        nlohmann::json::parse(finalizedReflection.data, finalizedReflection.data + finalizedReflection.size);
    const nlohmann::json &canonical = finalizedJson.at("canonical_program");
    bool foundForwardArgument = false;
    bool foundBackwardCapture = false;
    for (const auto &storage : canonical.at("storages")) {
        if (storage.at("ownership") != "owned") {
            EXPECT_FALSE(json_contains_capture(storage.at("descriptor")));
            continue;
        }
        const nlohmann::json &byteLength = storage.at("descriptor").at("byte_length");
        ASSERT_TRUE(byteLength.is_array());
        const int64_t initial = storage.at("initial_value").get<int64_t>();
        const std::string graph = canonical.at("values").at(initial).at("origin").at("graph").get<std::string>();
        if (graph == "forward") {
            foundForwardArgument = true;
            EXPECT_EQ(byteLength, nlohmann::json::array({{{"dimension", {{"control", {{"value", 0}}}, {"axis", 0}}}},
                                                         {{"dimension", {{"control", {{"value", 0}}}, {"axis", 1}}}}}));
            EXPECT_FALSE(json_contains_capture(byteLength));
        } else {
            foundBackwardCapture = true;
            EXPECT_EQ(byteLength, nlohmann::json::array({{{"dimension", {{"control", {{"value", 2}}}, {"axis", 0}}}},
                                                         {{"dimension", {{"control", {{"value", 2}}}, {"axis", 1}}}}}));
            EXPECT_FALSE(json_contains_capture(byteLength));
        }
    }
    EXPECT_TRUE(foundForwardArgument);
    EXPECT_TRUE(foundBackwardCapture);
    ASSERT_EQ(canonical.at("graphs").size(), 2u);
    EXPECT_TRUE(canonical.at("graphs").at(0).at("captures").empty());
    bool capturedNodeResult = false;
    for (const auto &capture : canonical.at("graphs").at(1).at("captures"))
        if (capture.at("value") == 2)
            capturedNodeResult = true;
    EXPECT_TRUE(capturedNodeResult);
    const nlohmann::json &projections = canonical.at("abi").at("derivative_projections");
    ASSERT_EQ(projections.size(), 2u);
    EXPECT_EQ(projections.at(0).at("derivative"), nlohmann::json({{"slot", 2}, {"path", "output"}}));
    EXPECT_EQ(projections.at(0).at("primal"), nlohmann::json({{"slot", 1}, {"path", "output"}}));
    EXPECT_TRUE(projections.at(0).at("value_path").empty());
    EXPECT_EQ(projections.at(1).at("derivative"), nlohmann::json({{"slot", 3}, {"path", "source"}}));
    EXPECT_EQ(projections.at(1).at("primal"), nlohmann::json({{"slot", 0}, {"path", "source"}}));

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(compiled);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, PlansProgramVjpAndFanInFromPrimalProgram) {
    static const char program[] = R"mlir(
module attributes {vernon_program.vjp_wrt = ["source"]} {
  func.func @primal(%source: !vernon.tensor_view<f32, [4], "read", "device"> {
      vernon.source_name = "source"})
      -> (!vernon.tensor_view<f32, [4], "read_write", "device"> {
            vernon.source_name = "left"},
          !vernon.tensor_view<f32, [4], "read_write", "device"> {
            vernon.source_name = "right"})
      attributes {
        vernon_program.graph = "primal"
      } {
    %left = "vernon_program.compute"(%source) {
      callee = "Module.left", grid = array<i64: 1, 1, 1>,
      operand_names = ["source"], result_names = ["output"]
    } : (!vernon.tensor_view<f32, [4], "read", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    %right = "vernon_program.compute"(%source) {
      callee = "Module.right", grid = array<i64: 1, 1, 1>,
      operand_names = ["source"], result_names = ["output"]
    } : (!vernon.tensor_view<f32, [4], "read", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    func.return %left, %right : !vernon.tensor_view<f32, [4], "read_write", "device">,
                                !vernon.tensor_view<f32, [4], "read_write", "device">
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(planned);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &graphs = reflection.at("program_plan").at("graphs");
    ASSERT_EQ(graphs.size(), 2u);
    EXPECT_EQ(graphs.at(0).at("direction"), "forward");
    EXPECT_EQ(graphs.at(1).at("direction"), "backward");
    const nlohmann::json &requests = reflection.at("kernel_compile_requests");
    // The fan-in add writes a zeroed allocation of the backward graph, which is the public gradient without a copy.
    ASSERT_EQ(requests.size(), 7u);
    EXPECT_TRUE(std::any_of(requests.begin(), requests.end(), [](const nlohmann::json &request) {
        return request.at("implementation_hint") == "vernon.builtin.add";
    }));
    EXPECT_TRUE(std::any_of(requests.begin(), requests.end(), [](const nlohmann::json &request) {
        const auto hint = request.at("implementation_hint").get<std::string>();
        return hint.size() >= 18 && hint.compare(hint.size() - 18, 18, ".forward_with_tape") == 0;
    }));
    EXPECT_TRUE(std::any_of(requests.begin(), requests.end(), [](const nlohmann::json &request) {
        const auto hint = request.at("implementation_hint").get<std::string>();
        return hint.size() >= 4 && hint.compare(hint.size() - 4, 4, ".vjp") == 0;
    }));
    EXPECT_EQ(reflection.at("program_plan").at("values").size(), 17u);
    const nlohmann::json &signature = reflection.at("program_plan").at("signature");
    EXPECT_EQ(signature.at("inputs"), nlohmann::json::array({{{"value", 0}, {"path", "source"}}}));
    EXPECT_EQ(signature.at("outputs"),
              nlohmann::json::array({{{"value", 1}, {"path", "left"}}, {{"value", 3}, {"path", "right"}}}));
    EXPECT_EQ(signature.at("cotangents"),
              nlohmann::json::array({{{"value", 5}, {"path", "left"}}, {{"value", 6}, {"path", "right"}}}));
    EXPECT_EQ(signature.at("gradients"), nlohmann::json::array({{{"value", 16}, {"path", "source"}}}));
    EXPECT_EQ(signature.at("captures"), nlohmann::json::array({0, 1, 2, 3, 4}));

    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, ReflectsHiddenCpuTapeAllocatorBuiltin) {
    static const char module[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  func.func @forward(
      %allocator: index {
        vernon.interface = "input",
        vernon.builtin = "ad_tape_allocator"
      }) -> (
      f32 {
        vernon.interface = "output",
        vernon.location = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    %zero = arith.constant 0.0 : f32
    return %zero : f32
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *compiled = vernonCompilerCompileMlir(compiler, module, strlen(module), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);
    const VernonStringView reflected = vernonCompileResultGetReflection(compiled);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &entry = reflection.at("entries").at(0);
    const nlohmann::json &allocator = entry.at("arguments").at(0);
    EXPECT_EQ(allocator.at("kind"), "builtin");
    EXPECT_EQ(allocator.at("builtin"), "ad_tape_allocator");
    EXPECT_EQ(allocator.at("physical_layouts").at("host_value").at("kind"), "cpu_call");
    EXPECT_FALSE(
        allocator.at("physical_layouts").at("host_value").at("canonical_layout_hash").get<std::string>().empty());
    EXPECT_EQ(allocator.at("physical_layouts").at("host_value").at("root").at("kind"), "scalar");
    EXPECT_EQ(allocator.at("physical_layouts").at("host_value").at("root").at("size"), sizeof(void *));
    EXPECT_EQ(entry.at("physical_layouts").at("host_value").at("packed_arguments_size"), sizeof(void *));
    EXPECT_EQ(entry.at("results").size(), 1u);
    EXPECT_EQ(entry.at("results").at(0).at("physical_layouts").at("host_value").at("root").at("size"), sizeof(float));
    EXPECT_EQ(entry.at("physical_layouts").at("host_value").at("packed_results_size"), sizeof(float));

    vernonCompileResultDestroy(compiled);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, FinalizeProgramKeepsTapeAllocatorOnKernelAbi) {
    static const char program[] = R"mlir(
module {
  func.func @forward(
      %values: !vernon.tensor_view<f32, [4], "read_write", "device"> {
        vernon.source_name = "values"})
      -> (!vernon.tensor_view<f32, [4], "read_write", "device"> {
        vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.values"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%values) {
      callee = "Module.increment", grid = array<i64: 1, 1, 1>,
      operand_names = ["values"], result_names = ["values"],
      vernon_program.operand_accesses = ["read_write"],
      vernon_program.result_resource_sources = array<i64: 0>
    } : (!vernon.tensor_view<f32, [4], "read_write", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    func.return %result : !vernon.tensor_view<f32, [4], "read_write", "device">
  }
})mlir";
    static const char implementation[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  func.func @increment(
      %values: !vernon.tensor_view<f32, [4], "read_write", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "values",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      },
      %allocator: index {
        vernon.interface = "input",
        vernon.builtin = "ad_tape_allocator"
      },
      %id: tensor<3xi32> {
        vernon.interface = "input",
        vernon.builtin = "global_invocation_id",
                vernon.abi_leaf_dtypes = ["u32"]
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    return
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *planned = vernonCompilerPlanProgram(compiler, program, strlen(program));
    ASSERT_NE(planned, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(planned), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(planned).data, vernonCompileResultGetDiagnostics(planned).size);
    const VernonStringView plannedReflection = vernonCompileResultGetReflection(planned);
    const nlohmann::json plannedJson =
        nlohmann::json::parse(plannedReflection.data, plannedReflection.data + plannedReflection.size);
    ASSERT_EQ(plannedJson.at("kernel_compile_requests").size(), 1u);
    const std::string requestId = plannedJson.at("kernel_compile_requests").at(0).at("id").get<std::string>();

    VernonCompileResult *compiled =
        vernonCompilerCompileMlir(compiler, implementation, strlen(implementation), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);
    const VernonStringView compiledReflection = vernonCompileResultGetReflection(compiled);
    const nlohmann::json compiledJson =
        nlohmann::json::parse(compiledReflection.data, compiledReflection.data + compiledReflection.size);
    const nlohmann::json &compiledArgs = compiledJson.at("entries").at(0).at("arguments");
    ASSERT_EQ(compiledArgs.size(), 3u);
    EXPECT_EQ(compiledArgs.at(1).at("builtin"), "ad_tape_allocator");
    EXPECT_FALSE(compiledArgs.at(1).contains("value_layout"));
    EXPECT_EQ(compiledArgs.at(1).at("physical_layouts").at("host_value").at("root").at("size"), sizeof(void *));
    EXPECT_EQ(compiledArgs.at(2).at("builtin"), "global_invocation_id");

    const std::string stageId = "compiled/increment";
    const std::string entry = "increment";
    const VernonCompiledKernel kernel{{requestId.data(), requestId.size()},
                                      {stageId.data(), stageId.size()},
                                      {entry.data(), entry.size()},
                                      compiledReflection};
    VernonCompileResult *finalized =
        vernonCompilerFinalizeProgram(compiler, plannedReflection.data, plannedReflection.size, &kernel, 1);
    ASSERT_NE(finalized, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(finalized), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(finalized).data, vernonCompileResultGetDiagnostics(finalized).size);
    const VernonStringView finalizedReflection = vernonCompileResultGetReflection(finalized);
    const nlohmann::json finalizedJson =
        nlohmann::json::parse(finalizedReflection.data, finalizedReflection.data + finalizedReflection.size);
    const nlohmann::json &endpoints =
        finalizedJson.at("stage_contracts").at(requestId).at("reflection").at("endpoints");
    for (const auto &endpoint : endpoints) {
        EXPECT_NE(endpoint.value("builtin", ""), "ad_tape_allocator");
        EXPECT_NE(endpoint.value("builtin", ""), "global_invocation_id");
        EXPECT_NE(endpoint.value("interface", ""), "system_value");
    }
    ASSERT_TRUE(finalizedJson.contains("target_implementations"));
    ASSERT_TRUE(finalizedJson.at("target_implementations").contains(requestId));
    bool sawTapeAllocator = false;
    bool sawPackedTensor = false;
    for (const auto &endpoint : finalizedJson.at("target_implementations").at(requestId).at("endpoints")) {
        EXPECT_NE(endpoint.value("builtin", ""), "global_invocation_id");
        if (endpoint.contains("packed_frame_offset"))
            EXPECT_TRUE(endpoint.at("packed_frame_offset").is_number_integer());
        if (endpoint.value("builtin", "") == "ad_tape_allocator") {
            sawTapeAllocator = true;
            ASSERT_TRUE(endpoint.contains("interface_plan"));
            EXPECT_EQ(endpoint.at("interface_plan").at("kind"), "cpu_call");
            EXPECT_EQ(endpoint.at("interface_plan").at("profile"), "host_value");
            EXPECT_TRUE(endpoint.at("interface_plan").contains("frame_offset"));
            EXPECT_EQ(endpoint.at("interface_plan").at("root").at("size"), sizeof(void *));
            continue;
        }
        if (endpoint.value("index", -1) == 0) {
            sawPackedTensor = true;
            ASSERT_TRUE(endpoint.contains("packed_frame_offset"));
        }
    }
    EXPECT_TRUE(sawTapeAllocator);
    EXPECT_TRUE(sawPackedTensor);

    vernonCompileResultDestroy(finalized);
    vernonCompileResultDestroy(compiled);
    vernonCompileResultDestroy(planned);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, RejectsInvalidHiddenCpuTapeAllocatorAbi) {
    static const char module[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  func.func @forward(
      %allocator: f32 {
        vernon.interface = "input",
        vernon.builtin = "ad_tape_allocator"
      }) -> (
      f32 {
        vernon.interface = "output",
        vernon.location = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    return %allocator : f32
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_NE(compiler, nullptr);
    VernonCompileResult *compiled = vernonCompilerCompileMlir(compiler, module, strlen(module), VERNON_TARGET_CPU);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_VERIFICATION_ERROR);
    const VernonStringView diagnostics = vernonCompileResultGetDiagnostics(compiled);
    EXPECT_NE(std::string(diagnostics.data, diagnostics.size).find("ad_tape_allocator must have index type"),
              std::string::npos);

    vernonCompileResultDestroy(compiled);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, CpuCanonicalAbiRoundTripsNestedVectorThreeAggregateTensor) {
    static const char module[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  "vernon.struct"() {
    abi_leaf_dtypes = ["f32", "i32"],
    fields = ["direction:tensor<3xf32>", "id:i32"],
    sym_name = "Payload"
  } : () -> ()
  func.func @roundtrip(
      %value: !vernon.tensor<!vernon.struct<"Payload">, [2]> {


                vernon.interface = "input",
        vernon.location = 0 : i64
      }) -> (!vernon.tensor<!vernon.struct<"Payload">, [2]> {


                vernon.interface = "output",
        vernon.location = 0 : i64
      }) attributes {vernon.entry, vernon.stage = "fragment"} {
    return %value : !vernon.tensor<!vernon.struct<"Payload">, [2]>
  }
})mlir";
    struct Payload {
        float direction[3];
        int32_t id;
    };
    static_assert(sizeof(Payload) == 16);

    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_TRUE(compiler);
    VernonCompileResult *compiled = vernonCompilerCompileMlir(compiler, module, strlen(module), VERNON_TARGET_CPU);
    ASSERT_TRUE(compiled);
    if (vernonCompileResultGetStatus(compiled) != VERNON_STATUS_OK) {
        VernonStringView diagnostics = vernonCompileResultGetDiagnostics(compiled);
        fprintf(stderr, "%.*s\n", static_cast<int>(diagnostics.size), diagnostics.data);
    }
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK);
    const VernonStringView reflected = vernonCompileResultGetReflection(compiled);
    const nlohmann::json reflection = nlohmann::json::parse(reflected.data, reflected.data + reflected.size);
    const nlohmann::json &entry = reflection.at("entries").at(0);
    const nlohmann::json &entryHost = entry.at("physical_layouts").at("host_value");
    const nlohmann::json &argumentHost = entry.at("arguments").at(0).at("physical_layouts").at("host_value");
    const nlohmann::json &resultHost = entry.at("results").at(0).at("physical_layouts").at("host_value");
    EXPECT_EQ(entryHost.at("packed_arguments_size"), 32);
    EXPECT_EQ(entryHost.at("packed_results_size"), 32);
    EXPECT_EQ(argumentHost.at("kind"), "cpu_call");
    EXPECT_EQ(resultHost.at("kind"), "cpu_call");
    EXPECT_TRUE(argumentHost.contains("canonical_layout_hash"));
    EXPECT_TRUE(resultHost.contains("canonical_layout_hash"));
    EXPECT_TRUE(entry.at("arguments").at(0).contains("value_layout"));
    EXPECT_TRUE(entry.at("arguments").at(0).contains("element_layout"));

    VernonCpuEntryPoint roundtrip = vernonCompileResultGetCpuEntry(compiled, "roundtrip", 9);
    ASSERT_TRUE(roundtrip);
    const Payload input[2] = {{{1.0f, 2.0f, 3.0f}, 7}, {{4.0f, 5.0f, 6.0f}, 11}};
    Payload output[2]{};
    VernonCpuInvocation invocation = {input, sizeof(input), output, sizeof(output), nullptr};
    ASSERT_EQ(invoke_cpu_range(roundtrip, invocation), VERNON_STATUS_OK);
    EXPECT_EQ(memcmp(input, output, sizeof(input)), 0);

    for (std::string_view triple : {"x86_64-pc-windows-msvc", "arm64-apple-ios17.0"}) {
        VernonCompileOptions options{};
        options.struct_size = sizeof(options);
        options.target = VERNON_TARGET_CPU;
        options.as.cpu.triple = {triple.data(), triple.size()};
        VernonCompileResult *cross = vernonCompilerCompileMlirWithOptions(compiler, module, strlen(module), &options);
        ASSERT_TRUE(cross);
        EXPECT_EQ(vernonCompileResultGetStatus(cross), VERNON_STATUS_OK);
        vernonCompileResultDestroy(cross);
    }

    vernonCompileResultDestroy(compiled);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, CpuHalfConversionsAreSelfContainedAndIeeeCompliant) {
    static const char module[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  func.func @extend_f32(
      %value: f16 {vernon.interface = "input", vernon.location = 0 : i64
      }) ->
      (f32 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.extf %value : f16 to f32
    return %result : f32
  }
  func.func @truncate_f32(
      %value: f32 {vernon.interface = "input", vernon.location = 0 : i64
      }) ->
      (f16 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.truncf %value : f32 to f16
    return %result : f16
  }
  func.func @extend_f64(
      %value: f16 {vernon.interface = "input", vernon.location = 0 : i64
      }) ->
      (f64 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.extf %value : f16 to f64
    return %result : f64
  }
  func.func @truncate_f64(
      %value: f64 {vernon.interface = "input", vernon.location = 0 : i64
      }) ->
      (f16 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.truncf %value : f64 to f16
    return %result : f16
  }
  func.func private @extend_vector2(%value: vector<2xf16>) -> vector<2xf32> {
    %result = arith.extf %value : vector<2xf16> to vector<2xf32>
    return %result : vector<2xf32>
  }
  func.func @square_f16(
      %value: f16 {vernon.interface = "input", vernon.location = 0 : i64
      }) ->
      (f16 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.mulf %value, %value : f16
    return %result : f16
  }
})mlir";
    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_TRUE(compiler);
    VernonCompileResult *compiled = vernonCompilerCompileMlir(compiler, module, strlen(module), VERNON_TARGET_CPU);
    ASSERT_TRUE(compiled);
    ASSERT_EQ(vernonCompileResultGetStatus(compiled), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(compiled).data, vernonCompileResultGetDiagnostics(compiled).size);

    VernonCpuEntryPoint extendF32 = vernonCompileResultGetCpuEntry(compiled, "extend_f32", 10);
    VernonCpuEntryPoint truncateF32 = vernonCompileResultGetCpuEntry(compiled, "truncate_f32", 12);
    VernonCpuEntryPoint extendF64 = vernonCompileResultGetCpuEntry(compiled, "extend_f64", 10);
    VernonCpuEntryPoint truncateF64 = vernonCompileResultGetCpuEntry(compiled, "truncate_f64", 12);
    VernonCpuEntryPoint squareF16 = vernonCompileResultGetCpuEntry(compiled, "square_f16", 10);
    ASSERT_TRUE(extendF32);
    ASSERT_TRUE(truncateF32);
    ASSERT_TRUE(extendF64);
    ASSERT_TRUE(truncateF64);
    ASSERT_TRUE(squareF16);

    const auto extend32 = [&](uint16_t input) {
        uint32_t output = 0;
        VernonCpuInvocation invocation{&input, sizeof(input), &output, sizeof(output), nullptr};
        EXPECT_EQ(invoke_cpu_range(extendF32, invocation), VERNON_STATUS_OK);
        return output;
    };
    EXPECT_EQ(extend32(0x0000), 0x00000000u);
    EXPECT_EQ(extend32(0x8000), 0x80000000u);
    EXPECT_EQ(extend32(0x0001), 0x33800000u);
    EXPECT_EQ(extend32(0x03ff), 0x387fc000u);
    EXPECT_EQ(extend32(0x83ff), 0xb87fc000u);
    EXPECT_EQ(extend32(0x0400), 0x38800000u);
    EXPECT_EQ(extend32(0x3c00), 0x3f800000u);
    EXPECT_EQ(extend32(0x7c00), 0x7f800000u);
    EXPECT_EQ(extend32(0xfc00), 0xff800000u);
    EXPECT_EQ(extend32(0x7e00), 0x7fc00000u);

    const auto truncate32 = [&](uint32_t input) {
        uint16_t output = 0;
        VernonCpuInvocation invocation{&input, sizeof(input), &output, sizeof(output), nullptr};
        EXPECT_EQ(invoke_cpu_range(truncateF32, invocation), VERNON_STATUS_OK);
        return output;
    };
    EXPECT_EQ(truncate32(0x00000000), 0x0000);
    EXPECT_EQ(truncate32(0x80000000), 0x8000);
    EXPECT_EQ(truncate32(0x33000000), 0x0000);
    EXPECT_EQ(truncate32(0x33000001), 0x0001);
    EXPECT_EQ(truncate32(0x33800000), 0x0001);
    EXPECT_EQ(truncate32(0x387fc000), 0x03ff);
    EXPECT_EQ(truncate32(0x387fe000), 0x0400);
    EXPECT_EQ(truncate32(0x3f800000), 0x3c00);
    EXPECT_EQ(truncate32(0x477fe000), 0x7bff);
    EXPECT_EQ(truncate32(0x477ff000), 0x7c00);
    EXPECT_EQ(truncate32(0x7f800000), 0x7c00);
    EXPECT_EQ(truncate32(0xff800000), 0xfc00);
    EXPECT_EQ(truncate32(0x7fc00000), 0x7e00);
    EXPECT_EQ(truncate32(0x3f801000), 0x3c00);
    EXPECT_EQ(truncate32(0x3f803000), 0x3c02);

    uint16_t halfOne = 0x3c00;
    uint64_t doubleOne = 0;
    VernonCpuInvocation extendDoubleInvocation{&halfOne, sizeof(halfOne), &doubleOne, sizeof(doubleOne), nullptr};
    EXPECT_EQ(invoke_cpu_range(extendF64, extendDoubleInvocation), VERNON_STATUS_OK);
    EXPECT_EQ(doubleOne, 0x3ff0000000000000ull);
    uint64_t doubleSmallestHalf = 0x3e70000000000000ull;
    uint16_t smallestHalf = 0;
    VernonCpuInvocation truncateDoubleInvocation{&doubleSmallestHalf, sizeof(doubleSmallestHalf), &smallestHalf,
                                                 sizeof(smallestHalf), nullptr};
    EXPECT_EQ(invoke_cpu_range(truncateF64, truncateDoubleInvocation), VERNON_STATUS_OK);
    EXPECT_EQ(smallestHalf, 0x0001);
    uint16_t halfOnePointFive = 0x3e00;
    uint16_t halfSquare = 0;
    VernonCpuInvocation squareInvocation{&halfOnePointFive, sizeof(halfOnePointFive), &halfSquare, sizeof(halfSquare),
                                         nullptr};
    EXPECT_EQ(invoke_cpu_range(squareF16, squareInvocation), VERNON_STATUS_OK);
    EXPECT_EQ(halfSquare, 0x4080);

    VernonCompileOptions options{};
    options.struct_size = sizeof(options);
    options.target = VERNON_TARGET_CPU;
    constexpr std::string_view linuxTriple = "x86_64-unknown-linux-gnu";
    options.as.cpu.triple = {linuxTriple.data(), linuxTriple.size()};
    VernonCompileResult *linuxResult = vernonCompilerCompileMlirWithOptions(compiler, module, strlen(module), &options);
    ASSERT_TRUE(linuxResult);
    ASSERT_EQ(vernonCompileResultGetStatus(linuxResult), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(linuxResult).data, vernonCompileResultGetDiagnostics(linuxResult).size);
    VernonStringView object = vernonCompileResultGetArtifactData(linuxResult, 0);
    EXPECT_FALSE(view_contains(object, "__extendhfsf2"));
    EXPECT_FALSE(view_contains(object, "__extendhfdf2"));
    EXPECT_FALSE(view_contains(object, "__truncsfhf2"));
    EXPECT_FALSE(view_contains(object, "__truncdfhf2"));
    EXPECT_FALSE(view_contains(object, "__mulhf3"));
    EXPECT_TRUE(view_contains(object, "__vernon_cpu_f16_to_f32_bits"));

    constexpr std::string_view windowsTriple = "x86_64-pc-windows-msvc";
    options.as.cpu.triple = {windowsTriple.data(), windowsTriple.size()};
    VernonCompileResult *windows = vernonCompilerCompileMlirWithOptions(compiler, module, strlen(module), &options);
    ASSERT_TRUE(windows);
    ASSERT_EQ(vernonCompileResultGetStatus(windows), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(windows).data, vernonCompileResultGetDiagnostics(windows).size);
    VernonStringView windowsObject = vernonCompileResultGetArtifactData(windows, 0);
    EXPECT_FALSE(view_contains(windowsObject, "__extendhfsf2"));
    EXPECT_FALSE(view_contains(windowsObject, "__extendhfdf2"));
    EXPECT_FALSE(view_contains(windowsObject, "__truncsfhf2"));
    EXPECT_FALSE(view_contains(windowsObject, "__truncdfhf2"));
    EXPECT_FALSE(view_contains(windowsObject, "__mulhf3"));

    constexpr std::string_view appleTriple = "arm64-apple-macosx14.0";
    options.as.cpu.triple = {appleTriple.data(), appleTriple.size()};
    VernonCompileResult *apple = vernonCompilerCompileMlirWithOptions(compiler, module, strlen(module), &options);
    ASSERT_TRUE(apple);
    ASSERT_EQ(vernonCompileResultGetStatus(apple), VERNON_STATUS_OK)
        << std::string(vernonCompileResultGetDiagnostics(apple).data, vernonCompileResultGetDiagnostics(apple).size);
    VernonStringView appleObject = vernonCompileResultGetArtifactData(apple, 0);
    EXPECT_FALSE(view_contains(appleObject, "__vernon_cpu_f16_to_f32_bits"));
    EXPECT_FALSE(view_contains(appleObject, "__extendhfsf2"));
    EXPECT_FALSE(view_contains(appleObject, "__extendhfdf2"));
    EXPECT_FALSE(view_contains(appleObject, "__truncsfhf2"));
    EXPECT_FALSE(view_contains(appleObject, "__truncdfhf2"));
    EXPECT_FALSE(view_contains(appleObject, "__mulhf3"));

    constexpr std::string_view avx512Fp16 = "+avx512fp16";
    options.as.cpu.triple = {linuxTriple.data(), linuxTriple.size()};
    options.as.cpu.features = {avx512Fp16.data(), avx512Fp16.size()};
    VernonCompileResult *nativeX86 = vernonCompilerCompileMlirWithOptions(compiler, module, strlen(module), &options);
    ASSERT_TRUE(nativeX86);
    ASSERT_EQ(vernonCompileResultGetStatus(nativeX86), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(nativeX86).data, vernonCompileResultGetDiagnostics(nativeX86).size);
    VernonStringView nativeX86Object = vernonCompileResultGetArtifactData(nativeX86, 0);
    EXPECT_FALSE(view_contains(nativeX86Object, "__vernon_cpu_f16_to_f32_bits"));
    EXPECT_FALSE(view_contains(nativeX86Object, "__extendhfsf2"));
    EXPECT_FALSE(view_contains(nativeX86Object, "__extendhfdf2"));
    EXPECT_FALSE(view_contains(nativeX86Object, "__truncsfhf2"));
    EXPECT_FALSE(view_contains(nativeX86Object, "__truncdfhf2"));
    EXPECT_FALSE(view_contains(nativeX86Object, "__mulhf3"));

    static const char unsupportedModule[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  func.func @integer_to_half(
      %value: i32 {vernon.interface = "input", vernon.location = 0 : i64,
                   vernon.abi_leaf_dtypes = ["i32"]
                   }) ->
      (f16 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.sitofp %value : i32 to f16
    return %result : f16
  }
})mlir";
    options.as.cpu.features = {};
    VernonCompileResult *unsupported =
        vernonCompilerCompileMlirWithOptions(compiler, unsupportedModule, strlen(unsupportedModule), &options);
    ASSERT_TRUE(unsupported);
    EXPECT_NE(vernonCompileResultGetStatus(unsupported), VERNON_STATUS_OK);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(unsupported), "unsupported by software legalization"));

    static const char collisionModule[] = R"mlir(
module attributes {)mlir" VERNON_MLIR_VERSION_ATTRIBUTES R"mlir(} {
  func.func private @__vernon_cpu_f16_to_f32_bits(%value: f32) -> f32 {
    return %value : f32
  }
  func.func @extend_with_collision(
      %value: f16 {vernon.interface = "input", vernon.location = 0 : i64
      }) ->
      (f32 {vernon.interface = "output", vernon.location = 0 : i64
      })
      attributes {vernon.entry, vernon.stage = "compute",
                  vernon.workgroup_size = array<i32: 1, 1, 1>} {
    %result = arith.extf %value : f16 to f32
    return %result : f32
  }
})mlir";
    VernonCompileResult *collision =
        vernonCompilerCompileMlirWithOptions(compiler, collisionModule, strlen(collisionModule), &options);
    ASSERT_TRUE(collision);
    EXPECT_EQ(vernonCompileResultGetStatus(collision), VERNON_STATUS_OK) << std::string(
        vernonCompileResultGetDiagnostics(collision).data, vernonCompileResultGetDiagnostics(collision).size);

    vernonCompileResultDestroy(collision);
    vernonCompileResultDestroy(unsupported);
    vernonCompileResultDestroy(nativeX86);
    vernonCompileResultDestroy(apple);
    vernonCompileResultDestroy(windows);
    vernonCompileResultDestroy(linuxResult);
    vernonCompileResultDestroy(compiled);
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, ValidatesAndCompilesAllTargets) {
    static const char module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                 "  func.func @vertex_main("
                                 "%position: vector<3xf32> {vernon.interface = \"input\", "
                                 "vernon.location = 0 : i64"
                                 "}) attributes {vernon.entry, "
                                 "vernon.stage = \"vertex\"} {\n"
                                 "    return\n"
                                 "  }\n"
                                 "}\n";
    static const char invalid_module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                         "  func.func @compute_main() attributes {vernon.entry, "
                                         "vernon.stage = \"compute\"} {\n"
                                         "    return\n"
                                         "  }\n"
                                         "}\n";
    static const char cpu_module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                     "  func.func @add_vectors("
                                     "%left: tensor<4xf32> {vernon.interface = \"input\", "
                                     "vernon.location = 0 : i64"
                                     "}, "
                                     "%right: tensor<4xf32> {vernon.interface = \"input\", "
                                     "vernon.location = 1 : i64"
                                     "}) -> "
                                     "(tensor<4xf32> {vernon.interface = \"output\", "
                                     "vernon.location = 0 : i64"
                                     "}) attributes {vernon.entry, "
                                     "vernon.stage = \"fragment\"} {\n"
                                     "    %sum = arith.addf %left, %right : tensor<4xf32>\n"
                                     "    return %sum : tensor<4xf32>\n"
                                     "  }\n"
                                     "}\n";
    static const char cpu_intrinsic_module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                               "  func.func @normal_score("
                                               "%normal: tensor<3xf32> {vernon.interface = \"input\", "
                                               "vernon.location = 0 : i64"
                                               "}, "
                                               "%light: tensor<3xf32> {vernon.interface = \"input\", "
                                               "vernon.location = 1 : i64"
                                               "}) -> "
                                               "(f32 {vernon.interface = \"output\", vernon.location = 0 : i64"
                                               "}) "
                                               "attributes {vernon.entry, vernon.stage = \"fragment\"} {\n"
                                               "    %unit = \"vernon.intrinsic\"(%normal) "
                                               "{name = \"normalize\"} : (tensor<3xf32>) -> tensor<3xf32>\n"
                                               "    %score = \"vernon.intrinsic\"(%unit, %light) "
                                               "{name = \"dot\"} : (tensor<3xf32>, tensor<3xf32>) -> f32\n"
                                               "    return %score : f32\n"
                                               "  }\n"
                                               "}\n";
    static const char cpu_large_vector_module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                                  "  func.func @add_large(%left: tensor<20xf32> "
                                                  "{vernon.interface = \"input\", vernon.location = 0 : i64"
                                                  "}, "
                                                  "%right: tensor<20xf32> "
                                                  "{vernon.interface = \"input\", vernon.location = 1 : i64"
                                                  "}) -> "
                                                  "(tensor<20xf32> {vernon.interface = \"output\", "
                                                  "vernon.location = 0 : i64"
                                                  "}) attributes "
                                                  "{vernon.entry, vernon.stage = \"fragment\"} {\n"
                                                  "    %sum = arith.addf %left, %right : tensor<20xf32>\n"
                                                  "    return %sum : tensor<20xf32>\n"
                                                  "  }\n"
                                                  "}\n";
    static const char cpu_unknown_intrinsic_module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                                       "  func.func @unknown_cpu(%value: f32 "
                                                       "{vernon.interface = \"input\", vernon.location = 0 : i64"
                                                       "}) -> "
                                                       "(f32 {vernon.interface = \"output\", "
                                                       "vernon.location = 0 : i64"
                                                       "}) attributes "
                                                       "{vernon.entry, vernon.stage = \"fragment\"} {\n"
                                                       "    %result = \"vernon.intrinsic\"(%value) "
                                                       "{name = \"not_a_cpu_intrinsic\"} : (f32) -> f32\n"
                                                       "    return %result : f32\n"
                                                       "  }\n"
                                                       "}\n";
    static const char cpu_compute_module[] =
        "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
        "  func.func @increment("
        "%values: !vernon.tensor_view<f32, [3], \"read_write\", \"device\"> "
        "{vernon.interface = \"resource\", vernon.set = 0 : i64, "
        "vernon.binding = 0 : i64"
        "}, "
        "%id: tensor<3xi32> {vernon.interface = \"input\", "
        "vernon.builtin = \"global_invocation_id\", "
        "vernon.abi_leaf_dtypes = [\"u32\"]}) attributes {vernon.entry, "
        "vernon.stage = \"compute\", "
        "vernon.workgroup_size = array<i32: 8, 1, 1>} {\n"
        "    %zero = arith.constant 0 : index\n"
        "    %id_i32 = tensor.extract %id[%zero] : tensor<3xi32>\n"
        "    %id_x = arith.index_castui %id_i32 : i32 to index\n"
        "    %value = \"vernon.load\"(%values, %id_x) : "
        "(!vernon.tensor_view<f32, [3], \"read_write\", \"device\">, index) -> f32\n"
        "    %one = arith.constant 1.0 : f32\n"
        "    %sum = arith.addf %value, %one : f32\n"
        "    \"vernon.store\"(%sum, %values, %id_x) : "
        "(f32, !vernon.tensor_view<f32, [3], \"read_write\", \"device\">, index) -> ()\n"
        "    return\n"
        "  }\n"
        "}\n";
    static const char cuda_while_module[] =
        "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
        "  func.func @loop(%values: !vernon.tensor_view<f32, [1], \"read_write\", \"device\"> "
        "{vernon.interface = \"resource\", vernon.set = 0 : i64, "
        "vernon.binding = 0 : i64"
        "}, "
        "%phase: f32 "
        "{vernon.interface = \"input\", vernon.location = 1 : i64"
        "}) "
        "attributes {vernon.entry, "
        "vernon.stage = \"compute\", "
        "vernon.workgroup_size = array<i32: 1, 1, 1>} {\n"
        "    %true = arith.constant true\n"
        "    scf.if %true {\n"
        "      %minus_point_eight = arith.constant -8.000000e-01 : f32\n"
        "      %cosine = math.cos %phase : f32\n"
        "      %point_two = arith.constant 2.000000e-01 : f32\n"
        "      %imaginary = arith.mulf %cosine, %point_two : f32\n"
        "      %c = \"vernon.intrinsic\"(%minus_point_eight, %imaginary) "
        "{name = \"construct\"} : (f32, f32) -> tensor<2xf32>\n"
        "      %point_one = arith.constant 1.000000e-01 : f32\n"
        "      %z = \"vernon.intrinsic\"(%point_one, %point_two) "
        "{name = \"construct\"} : (f32, f32) -> tensor<2xf32>\n"
        "      %initial = arith.constant 0 : i32\n"
        "      %result, %final = scf.while "
        "(%iteration = %initial, %value = %z) : "
        "(i32, tensor<2xf32>) -> (i32, tensor<2xf32>) {\n"
        "        %squared = \"vernon.intrinsic\"(%value, %value) "
        "{name = \"dot\"} : (tensor<2xf32>, tensor<2xf32>) -> f32\n"
        "        %length = math.sqrt %squared : f32\n"
        "        %radius = arith.constant 2.000000e+01 : f32\n"
        "        %inside = arith.cmpf olt, %length, %radius : f32\n"
        "        %limit = arith.constant 4 : i32\n"
        "        %below_limit = arith.cmpi slt, %iteration, %limit : i32\n"
        "        %condition = arith.andi %inside, %below_limit : i1\n"
        "        scf.condition(%condition) %iteration, %value "
        ": i32, tensor<2xf32>\n"
        "      } do {\n"
        "        ^bb0(%iteration: i32, %value: tensor<2xf32>):\n"
        "        %one = arith.constant 1 : i32\n"
        "        %next = arith.addi %iteration, %one : i32\n"
        "        scf.yield %next, %c : i32, tensor<2xf32>\n"
        "      }\n"
        "      %index = arith.constant 0 : index\n"
        "      %value = arith.sitofp %result : i32 to f32\n"
        "      \"vernon.store\"(%value, %values, %index) : "
        "(f32, !vernon.tensor_view<f32, [1], \"read_write\", \"device\">, index) -> ()\n"
        "      scf.yield\n"
        "    } else {\n"
        "      scf.yield\n"
        "    }\n"
        "    return\n"
        "  }\n"
        "}\n";
    static const char cuda_rank_three_tensor_module[] =
        "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
        "  func.func @tensor3(%values: !vernon.tensor_view<f32, [1], \"read_write\", \"device\"> "
        "{vernon.interface = \"resource\", vernon.set = 0 : i64, "
        "vernon.binding = 0 : i64"
        "}) attributes {vernon.entry, "
        "vernon.stage = \"compute\", "
        "vernon.workgroup_size = array<i32: 1, 1, 1>} {\n"
        "    %ones = arith.constant dense<1.0> : tensor<2x3x4xf32>\n"
        "    %two = arith.constant 2.0 : f32\n"
        "    %twos = tensor.splat %two : tensor<2x3x4xf32>\n"
        "    %sum = arith.addf %ones, %twos : tensor<2x3x4xf32>\n"
        "    %i = arith.constant 1 : index\n"
        "    %j = arith.constant 2 : index\n"
        "    %k = arith.constant 3 : index\n"
        "    %value = tensor.extract %sum[%i, %j, %k] "
        ": tensor<2x3x4xf32>\n"
        "    %index = arith.constant 0 : index\n"
        "    \"vernon.store\"(%value, %values, %index) : "
        "(f32, !vernon.tensor_view<f32, [1], \"read_write\", \"device\">, index) -> ()\n"
        "    return\n"
        "  }\n"
        "}\n";
    static const char cuda_dynamic_local_tensor_module[] =
        "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
        "  func.func @dynamic_local("
        "%values: !vernon.tensor_view<f32, [1], \"read_write\", \"device\"> "
        "{vernon.interface = \"resource\", vernon.set = 0 : i64, "
        "vernon.binding = 0 : i64"
        "}) attributes {vernon.entry, "
        "vernon.stage = \"compute\", "
        "vernon.workgroup_size = array<i32: 1, 1, 1>} {\n"
        "    %size = arith.constant 4 : index\n"
        "    %value = tensor.empty(%size) : tensor<?xf32>\n"
        "    %index = arith.constant 0 : index\n"
        "    %element = tensor.extract %value[%index] : tensor<?xf32>\n"
        "    \"vernon.store\"(%element, %values, %index) : "
        "(f32, !vernon.tensor_view<f32, [1], \"read_write\", \"device\">, index) -> ()\n"
        "    return\n"
        "  }\n"
        "}\n";
    static const char cpu_texture_module[] = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                                             "  func.func @sample_color("
                                             "%texture: !vernon.texture<\"2d\", f32, \"unknown\", \"sampled\"> "
                                             "{vernon.interface = \"resource\", vernon.set = 0 : i64, "
                                             "vernon.binding = 0 : i64"
                                             "}, "
                                             "%sampler: !vernon.sampler {vernon.interface = \"resource\", "
                                             "vernon.set = 0 : i64, vernon.binding = 1 : i64"
                                             "}, "
                                             "%uv: tensor<2xf32> {vernon.interface = \"input\", "
                                             "vernon.location = 0 : i64"
                                             "}) -> "
                                             "(tensor<4xf32> {vernon.interface = \"output\", "
                                             "vernon.location = 0 : i64"
                                             "}) attributes {vernon.entry, "
                                             "vernon.stage = \"fragment\"} {\n"
                                             "    %color = \"vernon.intrinsic\"(%texture, %sampler, %uv) "
                                             "{name = \"texture_sample\"} : "
                                             "(!vernon.texture<\"2d\", f32, \"unknown\", \"sampled\">, "
                                             "!vernon.sampler, tensor<2xf32>) "
                                             "-> tensor<4xf32>\n"
                                             "    return %color : tensor<4xf32>\n"
                                             "  }\n"
                                             "}\n";

    VernonCompilerContext *context = vernonCompilerCreate();
    ASSERT_TRUE(context != NULL);
    auto queryCapabilities = [&](VernonTarget target) {
        VernonTargetCapabilities capabilities{};
        capabilities.struct_size = sizeof(capabilities);
        capabilities.abi_version = VERNON_TARGET_CAPABILITIES_VERSION;
        EXPECT_EQ(vernonCompilerQueryTargetCapabilities(context, target, &capabilities), VERNON_STATUS_OK);
        return capabilities;
    };
    VernonTargetCapabilities vulkan = queryCapabilities(VERNON_TARGET_VULKAN);
    ASSERT_TRUE(vulkan.available && vulkan.supports_graphics);
    ASSERT_TRUE(vulkan.supports_device_storage_atomics && !vulkan.supports_f32_device_atomic_add);
    ASSERT_TRUE(!vulkan.supports_dynamic_range_step && !vulkan.supports_f16 && !vulkan.supports_f64 &&
                !vulkan.supports_f64_device_atomic_add);
    EXPECT_TRUE(vulkan.supports_compute_texture_binding);
    EXPECT_TRUE(vulkan.supports_non_r32_read_write_storage_images);
    VernonTargetCapabilities invalidCapabilities{};
    invalidCapabilities.struct_size = sizeof(invalidCapabilities);
    EXPECT_EQ(vernonCompilerQueryTargetCapabilities(context, VERNON_TARGET_VULKAN, &invalidCapabilities),
              VERNON_STATUS_INVALID_ARGUMENT);
    VernonTargetCapabilities cuda = queryCapabilities(VERNON_TARGET_CUDA);
    ASSERT_TRUE(cuda.available && cuda.supports_compute && !cuda.supports_graphics);
    ASSERT_TRUE(cuda.supports_device_storage_atomics && cuda.supports_f32_device_atomic_add);
    ASSERT_TRUE(cuda.supports_dynamic_range_step && !cuda.supports_f16 && cuda.supports_f64 &&
                !cuda.supports_f64_device_atomic_add);
    VernonTargetCapabilities cpu = queryCapabilities(VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu.available && cpu.supports_graphics && cpu.supports_compute);
    ASSERT_TRUE(cpu.supports_device_storage_atomics && cpu.supports_f32_device_atomic_add);
    ASSERT_TRUE(cpu.supports_dynamic_range_step && cpu.supports_f16 && cpu.supports_f64 &&
                cpu.supports_f64_device_atomic_add);
    VernonTargetCapabilities opengl = queryCapabilities(VERNON_TARGET_OPENGL);
    VernonTargetCapabilities opengles = queryCapabilities(VERNON_TARGET_OPENGL_ES);
    VernonTargetCapabilities metal = queryCapabilities(VERNON_TARGET_METAL);
    ASSERT_TRUE(opengl.supports_device_storage_atomics && opengles.supports_device_storage_atomics &&
                metal.supports_device_storage_atomics);
    ASSERT_TRUE(!opengl.supports_f32_device_atomic_add && !opengles.supports_f32_device_atomic_add &&
                !metal.supports_f32_device_atomic_add);
    EXPECT_TRUE(opengl.supports_non_r32_read_write_storage_images);
    EXPECT_FALSE(opengles.supports_non_r32_read_write_storage_images);
    EXPECT_TRUE(metal.supports_non_r32_read_write_storage_images);
    VernonTargetCapabilities directx = queryCapabilities(VERNON_TARGET_DIRECTX);
    if (directx.available)
        ASSERT_TRUE(directx.supports_graphics && directx.supports_compute && directx.supports_device_storage_atomics &&
                    !directx.supports_f32_device_atomic_add);

    VernonCompileResult *validation = vernonCompilerValidateMlir(context, module, strlen(module));
    ASSERT_TRUE(validation != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(validation) == VERNON_STATUS_OK);

    VernonStringView reflection = vernonCompileResultGetReflection(validation);
    ASSERT_TRUE(reflection.data != NULL);
    ASSERT_TRUE(reflection.size != 0);
    ASSERT_TRUE(reflection.data[0] == '{');
    ASSERT_TRUE(vernonCompileResultGetCpuEntry(validation, "vertex_main", 11) == NULL);
    vernonCompileResultDestroy(validation);

    VernonCompileResult *invalid = vernonCompilerValidateMlir(context, invalid_module, strlen(invalid_module));
    ASSERT_TRUE(invalid != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(invalid) == VERNON_STATUS_VERIFICATION_ERROR);
    vernonCompileResultDestroy(invalid);

    VernonCompileResult *parse_error = vernonCompilerValidateMlir(context, "not mlir", 8);
    ASSERT_TRUE(parse_error != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(parse_error) == VERNON_STATUS_PARSE_ERROR);
    ASSERT_TRUE(vernonCompileResultGetDiagnostics(parse_error).size != 0);
    vernonCompileResultDestroy(parse_error);

    VernonCompileOptions directx_options{};
    directx_options.struct_size = sizeof(directx_options);
    directx_options.target = VERNON_TARGET_DIRECTX;
    if (!vernon::tests::unavailableDirectXTarget(context, VERNON_TARGET_DIRECTX)) {
        VernonCompileResult *compile =
            vernonCompilerCompileMlir(context, module, strlen(module), VERNON_TARGET_DIRECTX);
        ASSERT_TRUE(compile != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(compile) == VERNON_STATUS_OK);
        ASSERT_TRUE(vernonCompileResultGetArtifactCount(compile) == 1);
        VernonStringView directx_name = vernonCompileResultGetArtifactName(compile, 0);
        ASSERT_TRUE(view_contains(directx_name, "vertex_main.vert.dxil"));
        VernonStringView dxil = vernonCompileResultGetArtifactData(compile, 0);
        ASSERT_TRUE(dxil.size >= 4);
        ASSERT_TRUE(std::memcmp(dxil.data, "DXBC", 4) == 0);
        VernonStringView directx_reflection = vernonCompileResultGetReflection(compile);
        ASSERT_TRUE(view_contains(directx_reflection, "\"kind\":\"directx\""));
        ASSERT_TRUE(view_contains(directx_reflection, "\"format\":\"dxil\""));
        ASSERT_TRUE(view_contains(directx_reflection, "\"shader_model\":60"));
        vernonCompileResultDestroy(compile);

        directx_options.as.directx.shader_model = 60;
        VernonCompileResult *directx_sm60 =
            vernonCompilerCompileMlirWithOptions(context, module, strlen(module), &directx_options);
        ASSERT_TRUE(directx_sm60 != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(directx_sm60) == VERNON_STATUS_OK);
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(directx_sm60), "\"shader_model\":60"));
        vernonCompileResultDestroy(directx_sm60);
    }
    directx_options.as.directx.shader_model = 55;
    VernonCompileResult *invalid_directx_options =
        vernonCompilerCompileMlirWithOptions(context, module, strlen(module), &directx_options);
    ASSERT_TRUE(invalid_directx_options != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(invalid_directx_options) == VERNON_STATUS_INVALID_ARGUMENT);
    vernonCompileResultDestroy(invalid_directx_options);

    VernonCompileResult *vulkan_compile =
        vernonCompilerCompileMlir(context, module, strlen(module), VERNON_TARGET_VULKAN);
    ASSERT_TRUE(vulkan_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(vulkan_compile) == VERNON_STATUS_OK);
    ASSERT_TRUE(vernonCompileResultGetArtifactCount(vulkan_compile) == 1);
    VernonStringView name = vernonCompileResultGetArtifactName(vulkan_compile, 0);
    ASSERT_TRUE(name.size == strlen("module.spv"));
    ASSERT_TRUE(memcmp(name.data, "module.spv", name.size) == 0);
    VernonStringView spirv = vernonCompileResultGetArtifactData(vulkan_compile, 0);
    uint32_t magic = 0;
    ASSERT_TRUE(spirv.size >= sizeof(magic));
    memcpy(&magic, spirv.data, sizeof(magic));
    ASSERT_TRUE(magic == 0x07230203u);
    VernonStringView vulkan_reflection = vernonCompileResultGetReflection(vulkan_compile);
    const std::string compilerVersion =
        "\"compiler_contract_version\":" + std::to_string(VERNON_COMPILER_CONTRACT_VERSION);
    const std::string pipelineVersion = "\"program_version\":" + std::to_string(VERNON_PROGRAM_VERSION);
    ASSERT_TRUE(view_contains(vulkan_reflection, compilerVersion.c_str()));
    ASSERT_TRUE(view_contains(vulkan_reflection, pipelineVersion.c_str()));
    ASSERT_TRUE(view_contains(vulkan_reflection, "\"kind\":\"vulkan\""));
    ASSERT_TRUE(view_contains(vulkan_reflection, "\"entry_point\":\"vertex_main\""));
    ASSERT_TRUE(view_contains(vulkan_reflection, "\"filename\":\"module.spv\""));

    VernonCompileResult *repeated_vulkan_compile =
        vernonCompilerCompileMlir(context, module, strlen(module), VERNON_TARGET_VULKAN);
    ASSERT_TRUE(repeated_vulkan_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(repeated_vulkan_compile) == VERNON_STATUS_OK);
    ASSERT_TRUE(vernonCompileResultGetArtifactCount(repeated_vulkan_compile) == 1);
    ASSERT_TRUE(views_equal(name, vernonCompileResultGetArtifactName(repeated_vulkan_compile, 0)));
    ASSERT_TRUE(views_equal(spirv, vernonCompileResultGetArtifactData(repeated_vulkan_compile, 0)));
    ASSERT_TRUE(views_equal(vulkan_reflection, vernonCompileResultGetReflection(repeated_vulkan_compile)));
    vernonCompileResultDestroy(repeated_vulkan_compile);
    vernonCompileResultDestroy(vulkan_compile);

    if (opengl.available) {
        VernonCompileOptions options{};
        options.struct_size = sizeof(options);
        options.target = VERNON_TARGET_OPENGL;
        options.as.opengl.version = 450;
        VernonCompileResult *opengl_compile =
            vernonCompilerCompileMlirWithOptions(context, cpu_module, strlen(cpu_module), &options);
        ASSERT_TRUE(opengl_compile != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(opengl_compile) == VERNON_STATUS_OK);
        VernonStringView glsl = vernonCompileResultGetArtifactData(opengl_compile, 0);
        ASSERT_TRUE(glsl.size >= strlen("#version 450"));
        ASSERT_TRUE(memcmp(glsl.data, "#version 450", strlen("#version 450")) == 0);
        VernonStringView opengl_reflection = vernonCompileResultGetReflection(opengl_compile);
        ASSERT_TRUE(view_contains(opengl_reflection, "\"kind\":\"opengl\""));
        ASSERT_TRUE(view_contains(opengl_reflection, "\"version\":450"));
        ASSERT_TRUE(view_contains(opengl_reflection, "\"format\":\"glsl\""));
        vernonCompileResultDestroy(opengl_compile);

        options.target = static_cast<VernonTarget>(UINT32_MAX);
        VernonCompileResult *invalid_options =
            vernonCompilerCompileMlirWithOptions(context, module, strlen(module), &options);
        ASSERT_TRUE(invalid_options != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(invalid_options) == VERNON_STATUS_INVALID_ARGUMENT);
        vernonCompileResultDestroy(invalid_options);
    }

    if (opengles.available) {
        VernonCompileOptions options{};
        options.struct_size = sizeof(options);
        options.target = VERNON_TARGET_OPENGL_ES;
        options.as.opengl.version = 310;
        VernonCompileResult *opengles_compile =
            vernonCompilerCompileMlirWithOptions(context, cpu_module, strlen(cpu_module), &options);
        ASSERT_TRUE(opengles_compile != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(opengles_compile) == VERNON_STATUS_OK);
        VernonStringView glsl = vernonCompileResultGetArtifactData(opengles_compile, 0);
        ASSERT_TRUE(glsl.size >= strlen("#version 310 es"));
        ASSERT_TRUE(memcmp(glsl.data, "#version 310 es", strlen("#version 310 es")) == 0);
        vernonCompileResultDestroy(opengles_compile);
    }

    VernonCompileResult *vulkan_compute_compile =
        vernonCompilerCompileMlir(context, cpu_compute_module, strlen(cpu_compute_module), VERNON_TARGET_VULKAN);
    ASSERT_TRUE(vulkan_compute_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(vulkan_compute_compile) == VERNON_STATUS_OK);
    ASSERT_TRUE(vernonCompileResultGetArtifactCount(vulkan_compute_compile) == 1);
    vernonCompileResultDestroy(vulkan_compute_compile);

    std::string vulkan_f16_module(cpu_compute_module);
    for (size_t position = 0; (position = vulkan_f16_module.find("f32", position)) != std::string::npos; position += 3)
        vulkan_f16_module.replace(position, 3, "f16");
    VernonCompileResult *vulkan_f16_compile =
        vernonCompilerCompileMlir(context, vulkan_f16_module.data(), vulkan_f16_module.size(), VERNON_TARGET_VULKAN);
    ASSERT_TRUE(vulkan_f16_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(vulkan_f16_compile) == VERNON_STATUS_INTERNAL_ERROR);
    ASSERT_TRUE(view_contains(vernonCompileResultGetDiagnostics(vulkan_f16_compile), "do not currently support f16"));
    vernonCompileResultDestroy(vulkan_f16_compile);

    VernonCompileResult *cuda_f16_compile =
        vernonCompilerCompileMlir(context, vulkan_f16_module.data(), vulkan_f16_module.size(), VERNON_TARGET_CUDA);
    ASSERT_TRUE(cuda_f16_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cuda_f16_compile) == VERNON_STATUS_INTERNAL_ERROR);
    ASSERT_TRUE(view_contains(vernonCompileResultGetDiagnostics(cuda_f16_compile), "do not currently support f16"));
    vernonCompileResultDestroy(cuda_f16_compile);

    VernonCompileResult *cuda_compile =
        vernonCompilerCompileMlir(context, cpu_compute_module, strlen(cpu_compute_module), VERNON_TARGET_CUDA);
    ASSERT_TRUE(cuda_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cuda_compile) == VERNON_STATUS_OK);
    VernonStringView ptx = vernonCompileResultGetArtifactData(cuda_compile, 0);
    ASSERT_TRUE(ptx.size != 0);
    ASSERT_TRUE(strstr(ptx.data, ".version") != NULL);
    vernonCompileResultDestroy(cuda_compile);

    VernonCompileResult *cuda_while_compile =
        vernonCompilerCompileMlir(context, cuda_while_module, strlen(cuda_while_module), VERNON_TARGET_CUDA);
    ASSERT_TRUE(cuda_while_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cuda_while_compile) == VERNON_STATUS_OK);
    VernonStringView while_ptx = vernonCompileResultGetArtifactData(cuda_while_compile, 0);
    ASSERT_TRUE(while_ptx.size != 0);
    ASSERT_TRUE(view_contains(while_ptx, ".version"));
    ASSERT_TRUE(view_contains(while_ptx, "cos.approx"));
    ASSERT_TRUE(view_contains(while_ptx, "sqrt.rn"));
    ASSERT_TRUE(!view_contains(while_ptx, "__nv_"));
    vernonCompileResultDestroy(cuda_while_compile);

    if (metal.available) {
        VernonCompileResult *metal_compute =
            vernonCompilerCompileMlir(context, cuda_while_module, strlen(cuda_while_module), VERNON_TARGET_METAL);
        ASSERT_TRUE(metal_compute != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(metal_compute) == VERNON_STATUS_OK);
        VernonStringView metal_source = vernonCompileResultGetArtifactData(metal_compute, 0);
        ASSERT_TRUE(view_contains(metal_source, "kernel void loop"));
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(metal_compute), "\"kind\":\"metal\""));
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(metal_compute), "\"platform\":\"macos\""));
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(metal_compute), "\"version\":[2,4]"));
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(metal_compute), "\"minimum_os_version\":[11,0]"));
        vernonCompileResultDestroy(metal_compute);

        VernonCompileOptions ios_options{};
        ios_options.struct_size = sizeof(ios_options);
        ios_options.target = VERNON_TARGET_METAL;
        ios_options.as.metal.platform = VERNON_METAL_PLATFORM_IOS;
        VernonCompileResult *ios_metal_compute =
            vernonCompilerCompileMlirWithOptions(context, cuda_while_module, strlen(cuda_while_module), &ios_options);
        ASSERT_TRUE(ios_metal_compute != NULL);
        ASSERT_TRUE(vernonCompileResultGetStatus(ios_metal_compute) == VERNON_STATUS_OK);
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(ios_metal_compute), "\"platform\":\"ios\""));
        ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(ios_metal_compute), "\"version\":[2,4]"));
        ASSERT_TRUE(
            view_contains(vernonCompileResultGetReflection(ios_metal_compute), "\"minimum_os_version\":[15,0]"));
        vernonCompileResultDestroy(ios_metal_compute);
    }

    VernonCompileResult *cuda_rank_three_compile = vernonCompilerCompileMlir(
        context, cuda_rank_three_tensor_module, strlen(cuda_rank_three_tensor_module), VERNON_TARGET_CUDA);
    ASSERT_TRUE(cuda_rank_three_compile != NULL);
    if (vernonCompileResultGetStatus(cuda_rank_three_compile) != VERNON_STATUS_OK) {
        VernonStringView diagnostics = vernonCompileResultGetDiagnostics(cuda_rank_three_compile);
        fprintf(stderr, "%.*s\n", (int)diagnostics.size, diagnostics.data);
    }
    ASSERT_TRUE(vernonCompileResultGetStatus(cuda_rank_three_compile) == VERNON_STATUS_OK);
    ASSERT_TRUE(vernonCompileResultGetArtifactCount(cuda_rank_three_compile) == 1);
    vernonCompileResultDestroy(cuda_rank_three_compile);

    VernonCompileResult *cuda_dynamic_local_compile = vernonCompilerCompileMlir(
        context, cuda_dynamic_local_tensor_module, strlen(cuda_dynamic_local_tensor_module), VERNON_TARGET_CUDA);
    ASSERT_TRUE(cuda_dynamic_local_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cuda_dynamic_local_compile) != VERNON_STATUS_OK);
    ASSERT_TRUE(
        view_contains(vernonCompileResultGetDiagnostics(cuda_dynamic_local_compile), "dynamic local value Tensor"));
    vernonCompileResultDestroy(cuda_dynamic_local_compile);

    VernonCompileResult *cpu_compile =
        vernonCompilerCompileMlir(context, cpu_module, strlen(cpu_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_compile) == VERNON_STATUS_OK);
#if defined(_WIN32)
    ASSERT_TRUE(view_contains(vernonCompileResultGetArtifactName(cpu_compile, 0), "module.obj"));
#else
    ASSERT_TRUE(view_contains(vernonCompileResultGetArtifactName(cpu_compile, 0), "module.o"));
#endif
    ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(cpu_compile), "__vernon_cpu_"));
    ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(cpu_compile), "_add_vectors"));
#if defined(_WIN32)
    expectSelfRegisteringCpuObject(vernonCompileResultGetArtifactData(cpu_compile, 0), ".CRT$XCU");
#elif defined(__APPLE__)
    expectSelfRegisteringCpuObject(vernonCompileResultGetArtifactData(cpu_compile, 0), "__mod_init_func");
#else
    expectSelfRegisteringCpuObject(vernonCompileResultGetArtifactData(cpu_compile, 0), ".init_array");
#endif
    VernonCpuEntryPoint add_vectors = vernonCompileResultGetCpuEntry(cpu_compile, "add_vectors", 11);
    ASSERT_TRUE(add_vectors != NULL);
    float cpu_arguments[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float cpu_results[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    VernonCpuInvocation invocation = {cpu_arguments, sizeof(cpu_arguments), cpu_results, sizeof(cpu_results), NULL};
    ASSERT_TRUE(invoke_cpu_range(add_vectors, invocation) == VERNON_STATUS_OK);
    ASSERT_TRUE(cpu_results[0] == 6.0f && cpu_results[1] == 8.0f);
    ASSERT_TRUE(cpu_results[2] == 10.0f && cpu_results[3] == 12.0f);
    invocation.arguments_size = 0;
    ASSERT_TRUE(invoke_cpu_range(add_vectors, invocation) == VERNON_STATUS_INVALID_ARGUMENT);
    invocation.arguments_size = sizeof(cpu_arguments);
    invocation.results_size = 0;
    ASSERT_TRUE(invoke_cpu_range(add_vectors, invocation) == VERNON_STATUS_INVALID_ARGUMENT);
    invocation.results_size = sizeof(cpu_results);
    invocation.results = NULL;
    ASSERT_TRUE(invoke_cpu_range(add_vectors, invocation) == VERNON_STATUS_INVALID_ARGUMENT);
    ASSERT_TRUE(add_vectors(NULL) == VERNON_STATUS_INVALID_ARGUMENT);
    vernonCompileResultDestroy(cpu_compile);

    const char *ios_triple = "arm64-apple-ios17.0";
    VernonCompileOptions ios_options = {0};
    ios_options.struct_size = sizeof(ios_options);
    ios_options.target = VERNON_TARGET_CPU;
    ios_options.as.cpu.triple.data = ios_triple;
    ios_options.as.cpu.triple.size = strlen(ios_triple);
    VernonCompileResult *ios_cpu_compile =
        vernonCompilerCompileMlirWithOptions(context, cpu_module, strlen(cpu_module), &ios_options);
    ASSERT_TRUE(ios_cpu_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(ios_cpu_compile) == VERNON_STATUS_OK);
    VernonStringView ios_object = vernonCompileResultGetArtifactData(ios_cpu_compile, 0);
    ASSERT_TRUE(ios_object.size > 4);
    ASSERT_TRUE((unsigned char)ios_object.data[0] == 0xcf);
    ASSERT_TRUE((unsigned char)ios_object.data[1] == 0xfa);
    ASSERT_TRUE((unsigned char)ios_object.data[2] == 0xed);
    ASSERT_TRUE((unsigned char)ios_object.data[3] == 0xfe);
    expectSelfRegisteringCpuObject(ios_object, "__mod_init_func");
    ASSERT_TRUE(vernonCompileResultGetCpuEntry(ios_cpu_compile, "add_vectors", 11) == NULL);
    vernonCompileResultDestroy(ios_cpu_compile);

    const char *wasm_triple = "wasm32-unknown-emscripten";
    VernonCompileOptions wasm_options = {0};
    wasm_options.struct_size = sizeof(wasm_options);
    wasm_options.target = VERNON_TARGET_CPU;
    wasm_options.as.cpu.triple = {wasm_triple, strlen(wasm_triple)};
    VernonCompileResult *wasm_cpu_compile =
        vernonCompilerCompileMlirWithOptions(context, cpu_module, strlen(cpu_module), &wasm_options);
    ASSERT_TRUE(wasm_cpu_compile != NULL);
    ASSERT_EQ(vernonCompileResultGetStatus(wasm_cpu_compile), VERNON_STATUS_OK)
        << std::string(vernonCompileResultGetDiagnostics(wasm_cpu_compile).data,
                       vernonCompileResultGetDiagnostics(wasm_cpu_compile).size);
    ASSERT_TRUE(view_contains(vernonCompileResultGetArtifactName(wasm_cpu_compile, 0), "module.wasm.o"));
    VernonStringView wasm_object = vernonCompileResultGetArtifactData(wasm_cpu_compile, 0);
    ASSERT_TRUE(wasm_object.size > 8);
    ASSERT_TRUE((unsigned char)wasm_object.data[0] == 0x00);
    ASSERT_TRUE((unsigned char)wasm_object.data[1] == 0x61);
    ASSERT_TRUE((unsigned char)wasm_object.data[2] == 0x73);
    ASSERT_TRUE((unsigned char)wasm_object.data[3] == 0x6d);
    // Wasm records constructors in the linking metadata, not in a section.
    expectSelfRegisteringCpuObject(wasm_object, nullptr);
    ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(wasm_cpu_compile), "wasm32-unknown-emscripten"));
    ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(wasm_cpu_compile), "__vernon_cpu_"));
    ASSERT_TRUE(vernonCompileResultGetCpuEntry(wasm_cpu_compile, "add_vectors", 11) == NULL);
    vernonCompileResultDestroy(wasm_cpu_compile);

    VernonCompileResult *wasm_tensor_compile =
        vernonCompilerCompileMlirWithOptions(context, cpu_compute_module, strlen(cpu_compute_module), &wasm_options);
    ASSERT_NE(wasm_tensor_compile, nullptr);
    ASSERT_EQ(vernonCompileResultGetStatus(wasm_tensor_compile), VERNON_STATUS_OK)
        << std::string(vernonCompileResultGetDiagnostics(wasm_tensor_compile).data,
                       vernonCompileResultGetDiagnostics(wasm_tensor_compile).size);
    const VernonStringView wasm_tensor_reflection = vernonCompileResultGetReflection(wasm_tensor_compile);
    const nlohmann::json wasm_tensor_json =
        nlohmann::json::parse(wasm_tensor_reflection.data, wasm_tensor_reflection.data + wasm_tensor_reflection.size);
    const nlohmann::json &wasm_tensor_host =
        wasm_tensor_json.at("entries").at(0).at("arguments").at(0).at("physical_layouts").at("host_value");
    EXPECT_EQ(wasm_tensor_host.at("resource_kind"), "host_pointer");
    EXPECT_EQ(wasm_tensor_host.at("size"), 4);
    EXPECT_EQ(wasm_tensor_host.at("alignment"), 4);
    EXPECT_EQ(wasm_tensor_json.at("entries").at(0).at("physical_layouts").at("host_value").at("packed_arguments_size"),
              28);
    vernonCompileResultDestroy(wasm_tensor_compile);

    VernonCompileResult *cpu_large_compile =
        vernonCompilerCompileMlir(context, cpu_large_vector_module, strlen(cpu_large_vector_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_large_compile != NULL);
    if (vernonCompileResultGetStatus(cpu_large_compile) != VERNON_STATUS_OK) {
        VernonStringView diagnostics = vernonCompileResultGetDiagnostics(cpu_large_compile);
        fprintf(stderr, "%.*s\n", (int)diagnostics.size, diagnostics.data);
    }
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_large_compile) == VERNON_STATUS_OK);
    VernonCpuEntryPoint add_large = vernonCompileResultGetCpuEntry(cpu_large_compile, "add_large", 9);
    ASSERT_TRUE(add_large != NULL);
    float large_arguments[40];
    float large_results[20] = {0};
    for (size_t index = 0; index < 20; ++index) {
        large_arguments[index] = (float)index;
        large_arguments[index + 20] = 2.0f;
    }
    VernonCpuInvocation large_invocation = {large_arguments, sizeof(large_arguments), large_results,
                                            sizeof(large_results), NULL};
    ASSERT_TRUE(invoke_cpu_range(add_large, large_invocation) == VERNON_STATUS_OK);
    ASSERT_TRUE(large_results[0] == 2.0f && large_results[19] == 21.0f);
    vernonCompileResultDestroy(cpu_large_compile);

    VernonCompileResult *cpu_unknown_compile = vernonCompilerCompileMlir(
        context, cpu_unknown_intrinsic_module, strlen(cpu_unknown_intrinsic_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_unknown_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_unknown_compile) != VERNON_STATUS_OK);
    ASSERT_TRUE(view_contains(vernonCompileResultGetDiagnostics(cpu_unknown_compile), "not_a_cpu_intrinsic"));
    ASSERT_TRUE(view_contains(vernonCompileResultGetDiagnostics(cpu_unknown_compile), "unknown_cpu"));
    vernonCompileResultDestroy(cpu_unknown_compile);

    VernonCompileResult *cpu_intrinsic_compile =
        vernonCompilerCompileMlir(context, cpu_intrinsic_module, strlen(cpu_intrinsic_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_intrinsic_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_intrinsic_compile) == VERNON_STATUS_OK);
    ASSERT_TRUE(view_contains(vernonCompileResultGetReflection(cpu_intrinsic_compile), "\"packed_arguments_size\":24"));
    VernonCpuEntryPoint normal_score = vernonCompileResultGetCpuEntry(cpu_intrinsic_compile, "normal_score", 12);
    ASSERT_TRUE(normal_score != NULL);
    float intrinsic_arguments[6] = {0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 1.0f};
    float intrinsic_result = 0.0f;
    VernonCpuInvocation intrinsic_invocation = {intrinsic_arguments, sizeof(intrinsic_arguments), &intrinsic_result,
                                                sizeof(intrinsic_result), NULL};
    ASSERT_TRUE(invoke_cpu_range(normal_score, intrinsic_invocation) == VERNON_STATUS_OK);
    ASSERT_TRUE(intrinsic_result == 1.0f);
    vernonCompileResultDestroy(cpu_intrinsic_compile);

    VernonCompileResult *cpu_compute_compile =
        vernonCompilerCompileMlir(context, cpu_compute_module, strlen(cpu_compute_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_compute_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_compute_compile) == VERNON_STATUS_OK);
    VernonCpuEntryPoint increment = vernonCompileResultGetCpuEntry(cpu_compute_compile, "increment", 9);
    ASSERT_TRUE(increment != NULL);
    float compute_values[3] = {2.0f, 4.0f, 6.0f};
    struct RankOneTensorMetadata {
        int64_t offset;
        int64_t extent;
        int64_t stride;
    };
    struct {
        float *values;
        uint32_t id[3];
        RankOneTensorMetadata metadata;
    } compute_arguments = {compute_values, {1, 0, 0}, {0, 3, 1}};
    VernonCpuInvocation compute_invocation = {&compute_arguments, sizeof(compute_arguments), NULL, 0, NULL};
    ASSERT_TRUE(invoke_cpu_range(increment, compute_invocation, 1) == VERNON_STATUS_OK);
    ASSERT_TRUE(compute_values[0] == 2.0f && compute_values[1] == 5.0f && compute_values[2] == 6.0f);
    vernonCompileResultDestroy(cpu_compute_compile);

    VernonCompileResult *cpu_scf_compile =
        vernonCompilerCompileMlir(context, cuda_while_module, strlen(cuda_while_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_scf_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_scf_compile) == VERNON_STATUS_OK);
    VernonCpuEntryPoint loop = vernonCompileResultGetCpuEntry(cpu_scf_compile, "loop", 4);
    ASSERT_TRUE(loop != NULL);
    float loop_values[1] = {0.0f};
    struct {
        float *values;
        float phase;
        RankOneTensorMetadata metadata;
    } loop_arguments = {loop_values, 0.0f, {0, 1, 1}};
    VernonCpuInvocation loop_invocation = {&loop_arguments, sizeof(loop_arguments), NULL, 0, NULL};
    ASSERT_TRUE(invoke_cpu_range(loop, loop_invocation) == VERNON_STATUS_OK);
    ASSERT_TRUE(loop_values[0] == 4.0f);
    vernonCompileResultDestroy(cpu_scf_compile);

    VernonCompileResult *cpu_texture_compile =
        vernonCompilerCompileMlir(context, cpu_texture_module, strlen(cpu_texture_module), VERNON_TARGET_CPU);
    ASSERT_TRUE(cpu_texture_compile != NULL);
    ASSERT_TRUE(vernonCompileResultGetStatus(cpu_texture_compile) == VERNON_STATUS_OK);
    VernonCpuEntryPoint sample_color = vernonCompileResultGetCpuEntry(cpu_texture_compile, "sample_color", 12);
    ASSERT_TRUE(sample_color != NULL);
    struct {
        uintptr_t texture;
        uintptr_t sampler;
        float uv[2];
    } texture_arguments = {3, 0, {0.25f, 0.75f}};
    float texture_result[4] = {0};
    float texture_bias = 0.5f;
    VernonCpuTextureCallbacks texture_callbacks = {&texture_bias, sample_texture, NULL};
    VernonCpuInvocation texture_invocation = {&texture_arguments, sizeof(texture_arguments), texture_result,
                                              sizeof(texture_result), &texture_callbacks};
    ASSERT_TRUE(invoke_cpu_range(sample_color, texture_invocation) == VERNON_STATUS_OK);
    ASSERT_TRUE(texture_result[0] == 0.25f && texture_result[1] == 0.75f);
    ASSERT_TRUE(texture_result[2] == 3.0f && texture_result[3] == 0.5f);
    texture_invocation.textures = NULL;
    ASSERT_TRUE(invoke_cpu_range(sample_color, texture_invocation) == VERNON_STATUS_INVALID_ARGUMENT);
    vernonCompileResultDestroy(cpu_texture_compile);

    vernonCompilerDestroy(context);
}

TEST(CompilerCApi, CompilesDeepControlFlowFromASmallStackThread) {
    // SPIRV-Cross proves a loop variable unused after the loop by recursively walking every block from the loop's merge
    // block, one frame per block. Each scf.if after the loop stores, so it stays a branch.
    constexpr int branchCount = 2000;
    const std::string viewType = "!vernon.tensor_view<f32, [1], \"read_write\", \"device\">";
    std::string module = "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} {\n"
                         "  func.func @deep(%values: " +
                         viewType +
                         " {vernon.interface = \"resource\", vernon.set = 0 : i64, vernon.binding = 0 : i64}) "
                         "attributes {vernon.entry, vernon.stage = \"compute\", "
                         "vernon.workgroup_size = array<i32: 1, 1, 1>} {\n"
                         "    %zero = arith.constant 0 : index\n"
                         "    %one = arith.constant 1 : index\n"
                         "    %four = arith.constant 4 : index\n"
                         "    %threshold = arith.constant 0.0 : f32\n"
                         "    %acc0 = scf.for %i = %zero to %four step %one iter_args(%sum = %threshold) -> (f32) {\n"
                         "      %loaded = \"vernon.load\"(%values, %zero) : (" +
                         viewType +
                         ", index) -> f32\n"
                         "      %next = arith.addf %sum, %loaded : f32\n"
                         "      scf.yield %next : f32\n"
                         "    }\n";
    for (int branch = 0; branch < branchCount; ++branch) {
        const std::string index = std::to_string(branch);
        const std::string next = std::to_string(branch + 1);
        module += "    %v" + index + " = \"vernon.load\"(%values, %zero) : (" + viewType + ", index) -> f32\n";
        module += "    %c" + index + " = arith.cmpf ogt, %v" + index + ", %threshold : f32\n";
        module += "    %acc" + next + " = scf.if %c" + index + " -> (f32) {\n";
        module += "      %s" + index + " = arith.addf %acc" + index + ", %v" + index + " : f32\n";
        module += "      \"vernon.store\"(%s" + index + ", %values, %zero) : (f32, " + viewType + ", index) -> ()\n";
        module += "      scf.yield %s" + index + " : f32\n";
        module += "    } else {\n";
        module += "      scf.yield %acc" + index + " : f32\n";
        module += "    }\n";
    }
    module += "    \"vernon.store\"(%acc" + std::to_string(branchCount) + ", %values, %zero) : (f32, " + viewType +
              ", index) -> ()\n"
              "    return\n"
              "  }\n"
              "}\n";

    VernonCompilerContext *compiler = vernonCompilerCreate();
    ASSERT_TRUE(compiler);
    vernon::tests::BackendTestRequirements requirements;
    requirements.compute = true;
    for (const vernon::tests::BackendTestRow &backend : vernon::tests::backendTestMatrix) {
        const vernon::tests::BackendProbeResult probe =
            vernon::tests::probeCompilerBackend(compiler, backend, requirements);
        if (!probe.available()) {
            EXPECT_TRUE(probe.skippable()) << probe.reason;
            continue;
        }
        SCOPED_TRACE(backend.name);
        VernonCompileResult *result = nullptr;
        llvm::thread caller(std::optional<unsigned>(256u << 10), [&] {
            result = vernonCompilerCompileMlir(compiler, module.data(), module.size(), backend.compiler);
        });
        caller.join();
        ASSERT_TRUE(result);
        EXPECT_EQ(vernonCompileResultGetStatus(result), VERNON_STATUS_OK) << std::string_view(
            vernonCompileResultGetDiagnostics(result).data, vernonCompileResultGetDiagnostics(result).size);
        vernonCompileResultDestroy(result);
    }
    vernonCompilerDestroy(compiler);
}

TEST(CompilerCApi, IgnoresOptionalInputVersionMetadata) {
    VernonCompilerContext *context = vernonCompilerCreate();
    ASSERT_TRUE(context);
    const char missing[] = "module { func.func @empty() { return } }";
    VernonCompileResult *result = vernonCompilerValidateMlir(context, missing, strlen(missing));
    ASSERT_TRUE(result);
    EXPECT_EQ(vernonCompileResultGetStatus(result), VERNON_STATUS_OK);
    vernonCompileResultDestroy(result);

    const std::string unsupported = "module attributes {vernon.compiler_contract_version = " +
                                    std::to_string(VERNON_COMPILER_CONTRACT_VERSION + 1) +
                                    " : i64, vernon.program_version = " + std::to_string(VERNON_PROGRAM_VERSION + 1) +
                                    " : i64} { func.func @empty() { return } }";
    result = vernonCompilerValidateMlir(context, unsupported.data(), unsupported.size());
    ASSERT_TRUE(result);
    EXPECT_EQ(vernonCompileResultGetStatus(result), VERNON_STATUS_OK);
    vernonCompileResultDestroy(result);

    const char previous[] = "module attributes {vernon.compiler_contract_version = 11 : i64, "
                            "vernon.program_version = 15 : i64} { func.func @empty() { return } }";
    result = vernonCompilerValidateMlir(context, previous, strlen(previous));
    ASSERT_TRUE(result);
    EXPECT_EQ(vernonCompileResultGetStatus(result), VERNON_STATUS_OK);
    vernonCompileResultDestroy(result);

    const char obsoleteAbi[] =
        "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} { "
        "\"vernon.struct\"() {sym_name = \"Old\", fields = [\"value:i32\"], abi_size = 4 : i64} : () -> () "
        "}";
    result = vernonCompilerValidateMlir(context, obsoleteAbi, strlen(obsoleteAbi));
    ASSERT_TRUE(result);
    EXPECT_EQ(vernonCompileResultGetStatus(result), VERNON_STATUS_VERIFICATION_ERROR);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(result), "obsolete frontend-authored Value ABI"));
    vernonCompileResultDestroy(result);

    const char obsoleteTensorViewAbi[] =
        "module attributes {" VERNON_MLIR_VERSION_ATTRIBUTES "} { "
        "func.func @main(%value: !vernon.tensor_view<f32, [1], \"read\", \"device\"> "
        "{vernon.abi_size = 4 : i64, vernon.interface = \"resource\", vernon.set = 0 : i64, "
        "vernon.binding = 0 : i64}) attributes {vernon.entry, vernon.stage = \"compute\", "
        "vernon.workgroup_size = array<i32: 1, 1, 1>} { return } "
        "}";
    result = vernonCompilerValidateMlir(context, obsoleteTensorViewAbi, strlen(obsoleteTensorViewAbi));
    ASSERT_TRUE(result);
    EXPECT_EQ(vernonCompileResultGetStatus(result), VERNON_STATUS_VERIFICATION_ERROR);
    EXPECT_TRUE(view_contains(vernonCompileResultGetDiagnostics(result), "retired duplicated Value ABI metadata"));
    vernonCompileResultDestroy(result);
    vernonCompilerDestroy(context);
}
