#include "native_program.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <thread>

std::string nativeStringView(VernonStringView view) {
    return view.data ? std::string(view.data, view.size) : std::string();
}

VernonTargetCapabilities queryTargetCapabilities(VernonTarget target) {
    Compiler compiler;
    VernonTargetCapabilities capabilities{};
    capabilities.struct_size = sizeof(capabilities);
    capabilities.abi_version = VERNON_TARGET_CAPABILITIES_VERSION;
    if (vernonCompilerQueryTargetCapabilities(compiler.context, target, &capabilities) != VERNON_STATUS_OK)
        throw std::runtime_error("cannot query compiler target capabilities");
    return capabilities;
}

bool targetAvailable(VernonTarget target) { return queryTargetCapabilities(target).available != 0; }

nb::dict targetCapabilities(VernonTarget target) {
    const VernonTargetCapabilities capabilities = queryTargetCapabilities(target);
    nb::dict result;
    result["available"] = capabilities.available != 0;
    result["graphics"] = capabilities.supports_graphics != 0;
    result["compute"] = capabilities.supports_compute != 0;
    result["device_storage_atomics"] = capabilities.supports_device_storage_atomics != 0;
    result["f32_device_atomic_add"] = capabilities.supports_f32_device_atomic_add != 0;
    result["dynamic_range_step"] = capabilities.supports_dynamic_range_step != 0;
    result["f16"] = capabilities.supports_f16 != 0;
    result["f64"] = capabilities.supports_f64 != 0;
    result["f64_device_atomic_add"] = capabilities.supports_f64_device_atomic_add != 0;
    result["compute_texture_binding"] = capabilities.supports_compute_texture_binding != 0;
    result["non_r32_read_write_storage_images"] = capabilities.supports_non_r32_read_write_storage_images != 0;
    return result;
}

nb::list planValueAbi(const std::string &moduleText, const std::vector<std::string> &logicalDtypes) {
    std::vector<VernonStringView> dtypes;
    dtypes.reserve(logicalDtypes.size());
    for (const std::string &dtype : logicalDtypes)
        dtypes.push_back({dtype.data(), dtype.size()});
    std::unique_ptr<VernonPythonValueAbiPlan, decltype(&vernonCompilerDestroyPythonValueAbiPlan)> plan(
        vernonCompilerPlanPythonValueAbi({moduleText.data(), moduleText.size()}, dtypes.data(), dtypes.size()),
        &vernonCompilerDestroyPythonValueAbiPlan);
    if (!plan)
        throw std::bad_alloc();
    const VernonPythonValueAbiPlanView view = vernonCompilerGetPythonValueAbiPlanView(plan.get());
    if (view.status != VERNON_STATUS_OK) {
        const std::string diagnostics = nativeStringView(view.diagnostics);
        throw std::invalid_argument(diagnostics.empty() ? "native Value ABI planning failed" : diagnostics);
    }

    nb::list nodes;
    for (size_t index = 0; index < view.node_count; ++index) {
        const VernonPythonValueAbiNodeView &node = view.nodes[index];
        std::vector<uint64_t> offsets;
        if (node.field_count)
            offsets.assign(node.field_offsets, node.field_offsets + node.field_count);
        nb::object elementStride = nb::none();
        if (node.has_element_stride)
            elementStride = nb::int_(node.element_stride);
        nodes.append(nb::make_tuple(node.byte_size, node.alignment, std::move(offsets), std::move(elementStride)));
    }
    return nodes;
}

std::unique_ptr<StructuredVjp> buildStructuredVjp(const std::string &moduleText, const std::string &entry,
                                                  const std::vector<std::string> &wrtPaths,
                                                  const std::vector<std::string> &outputPaths,
                                                  const std::string &forwardSymbol, const std::string &backwardSymbol) {
    std::vector<VernonStringView> paths;
    paths.reserve(wrtPaths.size());
    for (const std::string &path : wrtPaths)
        paths.push_back({path.data(), path.size()});
    std::vector<VernonStringView> outputs;
    outputs.reserve(outputPaths.size());
    for (const std::string &path : outputPaths)
        outputs.push_back({path.data(), path.size()});
    auto view = [](const std::string &value) { return VernonStringView{value.data(), value.size()}; };
    VernonPythonStructuredVjp *result = vernonCompilerBuildPythonStructuredVjp(
        view(moduleText), view(entry), paths.data(), paths.size(), outputs.data(), outputs.size(), view(forwardSymbol),
        view(backwardSymbol));
    if (!result)
        throw std::bad_alloc();
    std::unique_ptr<StructuredVjp> transformedResult = std::make_unique<StructuredVjp>(result);
    VernonPythonStructuredVjpView transformed = transformedResult->current();
    if (transformed.status != VERNON_STATUS_OK) {
        std::string diagnostics = nativeStringView(transformed.diagnostics);
        throw std::invalid_argument(diagnostics.empty() ? "structured VJP transform failed" : diagnostics);
    }
    return transformedResult;
}

std::pair<std::string, std::string> buildProgramBuiltin(const std::string &operation, const std::string &elementType,
                                                        uint32_t rank, const std::vector<std::string> &leafDtypes) {
    std::vector<VernonStringView> leaves;
    leaves.reserve(leafDtypes.size());
    for (const std::string &leaf : leafDtypes)
        leaves.push_back({leaf.data(), leaf.size()});
    VernonPythonProgramBuiltin *result = vernonCompilerBuildPythonProgramBuiltin(
        {operation.data(), operation.size()}, {elementType.data(), elementType.size()}, rank, leaves.data(),
        leaves.size());
    if (!result)
        throw std::bad_alloc();
    const VernonPythonProgramBuiltinView view = vernonCompilerGetPythonProgramBuiltinView(result);
    const std::string diagnostics = nativeStringView(view.diagnostics);
    const std::string entry = nativeStringView(view.entry);
    const std::string module = nativeStringView(view.module);
    vernonCompilerDestroyPythonProgramBuiltin(result);
    if (view.status != VERNON_STATUS_OK)
        throw std::invalid_argument(diagnostics.empty() ? "Program built-in lowering failed" : diagnostics);
    return {entry, module};
}

std::vector<std::string> overwrittenStorageArguments(const std::string &moduleText, const std::string &entry) {
    VernonPythonOverwrittenStorage *result =
        vernonCompilerFindOverwrittenStorage({moduleText.data(), moduleText.size()}, {entry.data(), entry.size()});
    if (!result)
        throw std::bad_alloc();
    const VernonPythonOverwrittenStorageView view = vernonCompilerGetOverwrittenStorageView(result);
    std::vector<std::string> arguments;
    for (size_t index = 0; index < view.argument_count; ++index)
        arguments.push_back(nativeStringView(view.arguments[index]));
    const std::string diagnostics = nativeStringView(view.diagnostics);
    const VernonStatus status = view.status;
    vernonCompilerDestroyOverwrittenStorage(result);
    if (status != VERNON_STATUS_OK)
        throw std::invalid_argument(diagnostics.empty() ? "overwritten Storage analysis failed" : diagnostics);
    return arguments;
}

std::string specializeKernelHostConstants(const std::string &moduleText, const std::string &entry,
                                          const std::vector<std::string> &names, const nb::list &values) {
    if (names.size() != values.size())
        throw std::invalid_argument("kernel host-constant names and values must have the same length");
    std::vector<VernonStringView> nameViews;
    nameViews.reserve(names.size());
    for (const std::string &name : names)
        nameViews.push_back({name.data(), name.size()});
    std::vector<size_t> leafCounts;
    std::vector<int32_t> kinds;
    std::vector<int64_t> integers;
    std::vector<double> floats;
    leafCounts.reserve(values.size());
    for (nb::handle constant : values) {
        size_t count = 0;
        for (nb::handle leaf : constant) {
            ++count;
            if (nb::isinstance<nb::bool_>(leaf)) {
                kinds.push_back(2);
                integers.push_back(nb::cast<bool>(leaf) ? 1 : 0);
                floats.push_back(0.0);
            } else if (nb::isinstance<nb::int_>(leaf)) {
                kinds.push_back(0);
                integers.push_back(nb::cast<int64_t>(leaf));
                floats.push_back(0.0);
            } else if (nb::isinstance<nb::float_>(leaf)) {
                kinds.push_back(1);
                integers.push_back(0);
                floats.push_back(nb::cast<double>(leaf));
            } else {
                throw std::invalid_argument("kernel host constant leaves must be bool, int, or float");
            }
        }
        leafCounts.push_back(count);
    }
    auto view = [](const std::string &value) { return VernonStringView{value.data(), value.size()}; };
    std::unique_ptr<VernonPythonSpecializedKernel, decltype(&vernonCompilerDestroySpecializedKernel)> result(
        vernonCompilerSpecializeKernelHostConstants(view(moduleText), view(entry), nameViews.data(), leafCounts.data(),
                                                    names.size(), kinds.data(), integers.data(), floats.data(),
                                                    kinds.size()),
        &vernonCompilerDestroySpecializedKernel);
    if (!result)
        throw std::bad_alloc();
    const VernonPythonSpecializedKernelView specialized = vernonCompilerGetSpecializedKernelView(result.get());
    if (specialized.status != VERNON_STATUS_OK) {
        const std::string diagnostics = nativeStringView(specialized.diagnostics);
        throw std::invalid_argument(diagnostics.empty() ? "kernel host-constant specialization failed" : diagnostics);
    }
    return nativeStringView(specialized.module);
}

CpuTargetOptionStrings parseCpuTargetOptions(const nb::dict &targetOptions) {
    for (auto item : targetOptions) {
        const std::string key = nb::cast<std::string>(item.first);
        if (key != "triple" && key != "processor" && key != "features")
            throw std::invalid_argument("unknown option '" + key + "' for CPU target");
    }
    auto readString = [&](const char *name) {
        return targetOptions.contains(name) ? nb::cast<std::string>(targetOptions[name]) : std::string();
    };
    return {readString("triple"), readString("processor"), readString("features")};
}

namespace {

struct OwnedCompileOptions {
    VernonCompileOptions value{};
    CpuTargetOptionStrings cpu;
    std::string platform;

    void refresh() {
        if (value.target == VERNON_TARGET_CPU) {
            value.as.cpu.triple = VernonStringView{cpu.triple.data(), cpu.triple.size()};
            value.as.cpu.processor = VernonStringView{cpu.processor.data(), cpu.processor.size()};
            value.as.cpu.features = VernonStringView{cpu.features.data(), cpu.features.size()};
        }
    }
};

OwnedCompileOptions parseCompileOptions(VernonTarget target, const nb::dict &targetOptions) {
    auto readString = [&](const char *name) {
        return targetOptions.contains(name) ? nb::cast<std::string>(targetOptions[name]) : std::string();
    };
    auto rejectUnknown = [&](std::initializer_list<std::string_view> allowed) {
        for (auto item : targetOptions) {
            const std::string key = nb::cast<std::string>(item.first);
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                throw std::invalid_argument("unknown option '" + key + "' for selected target");
        }
    };
    OwnedCompileOptions parsed;
    parsed.value.struct_size = sizeof(parsed.value);
    parsed.value.target = target;
    if (target == VERNON_TARGET_CPU) {
        parsed.cpu = parseCpuTargetOptions(targetOptions);
    } else if (target == VERNON_TARGET_OPENGL || target == VERNON_TARGET_OPENGL_ES) {
        rejectUnknown({"version"});
        parsed.value.as.opengl.version =
            targetOptions.contains("version") ? nb::cast<uint32_t>(targetOptions["version"]) : 0;
    } else if (target == VERNON_TARGET_METAL) {
        rejectUnknown({"platform"});
        parsed.platform = readString("platform");
        parsed.value.as.metal.platform = parsed.platform.empty() || parsed.platform == "macos"
                                             ? VERNON_METAL_PLATFORM_MACOS
                                         : parsed.platform == "ios" ? VERNON_METAL_PLATFORM_IOS
                                                                    : static_cast<VernonMetalPlatform>(UINT32_MAX);
    } else if (target == VERNON_TARGET_DIRECTX) {
        rejectUnknown({"shader_model"});
        parsed.value.as.directx.shader_model =
            targetOptions.contains("shader_model") ? nb::cast<uint32_t>(targetOptions["shader_model"]) : 0;
    } else {
        rejectUnknown({});
    }
    parsed.refresh();
    return parsed;
}

} // namespace

std::unique_ptr<CompiledProgram> compileProgramResult(Compiler &compiler, const std::string &mlir, VernonTarget target,
                                                      const nb::dict &targetOptions,
                                                      const std::string &graphicsBindingLayout) {
    OwnedCompileOptions options = parseCompileOptions(target, targetOptions);
    options.value.graphics_binding_layout =
        VernonStringView{graphicsBindingLayout.data(), graphicsBindingLayout.size()};
    options.refresh();
    return std::make_unique<CompiledProgram>(
        vernonCompilerCompileMlirWithOptions(compiler.context, mlir.data(), mlir.size(), &options.value), target);
}

std::unique_ptr<CompiledProgram> loadCompiledResult(Compiler &compiler, VernonTarget target,
                                                    const std::string &reflection,
                                                    const std::vector<std::pair<std::string, nb::bytes>> &artifacts) {
    std::vector<VernonStringView> names;
    std::vector<VernonStringView> data;
    names.reserve(artifacts.size());
    data.reserve(artifacts.size());
    for (const auto &[name, bytes] : artifacts) {
        names.push_back(VernonStringView{name.data(), name.size()});
        data.push_back(VernonStringView{bytes.c_str(), bytes.size()});
    }
    return std::make_unique<CompiledProgram>(
        vernonCompilerLoadCompiled(compiler.context, target, VernonStringView{reflection.data(), reflection.size()},
                                   names.data(), data.data(), artifacts.size()),
        target);
}

std::unique_ptr<CompiledProgram> linkGraphicsBindingsResult(Compiler &compiler,
                                                            const std::vector<std::string> &modules) {
    std::vector<VernonStringView> views;
    views.reserve(modules.size());
    for (const std::string &module : modules)
        views.push_back(VernonStringView{module.data(), module.size()});
    return std::make_unique<CompiledProgram>(
        vernonCompilerLinkGraphicsBindings(compiler.context, views.data(), views.size()), VERNON_TARGET_CPU);
}

std::unique_ptr<CompiledProgram> planProgramResult(Compiler &compiler, const std::string &program) {
    return std::make_unique<CompiledProgram>(
        vernonCompilerPlanProgram(compiler.context, program.data(), program.size()), VERNON_TARGET_CPU);
}

std::unique_ptr<CompiledProgram>
finalizeProgramResult(Compiler &compiler, const std::string &plan,
                      const std::vector<std::tuple<std::string, std::string, std::string, std::string>> &inputs,
                      const std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>>> &inputShapes) {
    std::vector<VernonCompiledKernel> kernels;
    kernels.reserve(inputs.size());
    for (const auto &[requestId, stageId, entry, reflection] : inputs)
        kernels.push_back({{requestId.data(), requestId.size()},
                           {stageId.data(), stageId.size()},
                           {entry.data(), entry.size()},
                           {reflection.data(), reflection.size()}});
    std::vector<VernonProgramShapeFact> shapeFacts;
    shapeFacts.reserve(inputShapes.size());
    for (const auto &[requestId, parameter, extents] : inputShapes)
        shapeFacts.push_back({{requestId.data(), requestId.size()},
                              {parameter.data(), parameter.size()},
                              extents.data(),
                              extents.size()});
    return std::make_unique<CompiledProgram>(
        vernonCompilerFinalizeProgramWithShapes(compiler.context, plan.data(), plan.size(), kernels.data(),
                                                kernels.size(), shapeFacts.data(), shapeFacts.size()),
        VERNON_TARGET_CPU);
}

std::unique_ptr<CompiledProgram> analyzeProgramResult(Compiler &compiler, const std::string &mlir) {
    return std::make_unique<CompiledProgram>(vernonCompilerValidateMlir(compiler.context, mlir.data(), mlir.size()),
                                             VERNON_TARGET_CPU);
}

std::unique_ptr<CompiledProgram> verifyProgramResult(Compiler &compiler, const std::string &mlir) {
    return std::make_unique<CompiledProgram>(vernonCompilerVerifyPythonMlir(compiler.context, mlir.data(), mlir.size()),
                                             VERNON_TARGET_CPU);
}

std::vector<std::unique_ptr<CompiledProgram>>
compileProgramResults(const std::vector<std::pair<std::string, std::string>> &modules, VernonTarget target,
                      const nb::dict &targetOptions, uint32_t jobs) {
    // The options are read while the GIL is held; each worker copies them, so `refresh` repoints its views.
    const OwnedCompileOptions parsed = parseCompileOptions(target, targetOptions);
    std::vector<std::unique_ptr<CompiledProgram>> results(modules.size());
    std::vector<std::exception_ptr> failures(modules.size());
    std::atomic<size_t> next{0};
    const size_t available = jobs ? jobs : std::max(1u, std::thread::hardware_concurrency());
    const size_t workers = std::min(available, modules.size());
    {
        nb::gil_scoped_release release;
        // A worker compiles in its own MLIR context, which it reuses for every module it takes.
        auto work = [&] {
            Compiler compiler;
            OwnedCompileOptions options = parsed;
            options.refresh();
            for (size_t index = next++; index < modules.size(); index = next++) {
                const auto &[mlir, layout] = modules[index];
                options.value.graphics_binding_layout = VernonStringView{layout.data(), layout.size()};
                const auto start = std::chrono::steady_clock::now();
                try {
                    results[index] = std::make_unique<CompiledProgram>(
                        vernonCompilerCompileMlirWithOptions(compiler.context, mlir.data(), mlir.size(),
                                                             &options.value),
                        target);
                    results[index]->seconds =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                } catch (...) {
                    failures[index] = std::current_exception();
                }
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(workers > 0 ? workers - 1 : 0);
        for (size_t worker = 1; worker < workers; ++worker)
            threads.emplace_back(work);
        if (workers > 0)
            work();
        for (std::thread &thread : threads)
            thread.join();
    }
    for (const std::exception_ptr &failure : failures)
        if (failure)
            std::rethrow_exception(failure);
    return results;
}

ProgramParameterMetadata parameterMetadata(const VernonProgramParameterView &view) {
    ProgramParameterMetadata result;
    result.slot = view.slot;
    result.name = nativeStringView(view.name);
    result.kind = view.kind;
    result.elementByteSize = view.element_layout.byte_size;
    result.elementAlignment = view.element_layout.alignment;
    result.layoutHash = nativeStringView(view.element_layout.layout_hash);
    if (view.element_layout.leaf_count)
        result.elementLeaves.assign(view.element_layout.leaves,
                                    view.element_layout.leaves + view.element_layout.leaf_count);
    result.access = view.access;
    if (view.rank)
        result.shape.assign(view.static_shape, view.static_shape + view.rank);
    return result;
}

ProgramParameterMetadata slotParameterMetadata(VernonProgramExecutable *executable, uint32_t slot) {
    VernonProgramParameterView view{};
    const VernonProgramBoundaryRole roles[] = {
        VERNON_PROGRAM_BOUNDARY_INPUT,
        VERNON_PROGRAM_BOUNDARY_OUTPUT,
        VERNON_PROGRAM_BOUNDARY_COTANGENT,
        VERNON_PROGRAM_BOUNDARY_GRADIENT,
    };
    for (VernonProgramBoundaryRole role : roles) {
        const size_t boundaryCount = vernonRuntimeProgramExecutableGetBoundaryCount(executable, role);
        for (size_t index = 0; index < boundaryCount; ++index)
            if (vernonRuntimeProgramExecutableGetBoundaryByIndex(executable, role, index, &view) == VERNON_STATUS_OK &&
                view.slot == slot && view.kind != VERNON_PROGRAM_IMAGE)
                return parameterMetadata(view);
    }
    const size_t count = vernonRuntimeProgramExecutableGetParameterCount(executable);
    for (size_t index = 0; index < count; ++index) {
        if (vernonRuntimeProgramExecutableGetParameterByIndex(executable, index, &view) == VERNON_STATUS_OK &&
            view.slot == slot) {
            ProgramParameterMetadata metadata = parameterMetadata(view);
            if (view.kind == VERNON_PROGRAM_IMAGE) {
                VernonProgramImageConstraintView constraint{};
                constraint.struct_size = sizeof(constraint);
                if (vernonRuntimeProgramExecutableGetImageConstraintByParameterIndex(executable, index, &constraint) !=
                    VERNON_STATUS_OK)
                    throw std::runtime_error("cannot query executable image constraint");
                metadata.imageBindingRole = constraint.binding_role;
                metadata.storageImageFormat = constraint.storage_format;
            }
            return metadata;
        }
    }
    throw std::invalid_argument("unknown executable parameter slot " + std::to_string(slot));
}

const char *numpyDtypeName(VernonDataType dtype) {
    if (dtype == VERNON_DATA_BOOL)
        return "bool_";
    if (dtype == VERNON_DATA_U8)
        return "uint8";
    if (dtype == VERNON_DATA_I32)
        return "int32";
    if (dtype == VERNON_DATA_U32)
        return "uint32";
    if (dtype == VERNON_DATA_F16)
        return "float16";
    if (dtype == VERNON_DATA_F32)
        return "float32";
    if (dtype == VERNON_DATA_F64)
        return "float64";
    throw std::invalid_argument("Python autodiff Value dtype is unsupported");
}

size_t autodiffDtypeSize(VernonDataType dtype) {
    if (dtype == VERNON_DATA_BOOL || dtype == VERNON_DATA_U8)
        return 1;
    if (dtype == VERNON_DATA_F16)
        return 2;
    if (dtype == VERNON_DATA_I32 || dtype == VERNON_DATA_U32 || dtype == VERNON_DATA_F32)
        return 4;
    if (dtype == VERNON_DATA_F64)
        return 8;
    throw std::invalid_argument("Python autodiff Value dtype is unsupported");
}

VernonDataType autodiffTangentDtype(VernonDataType primal) {
    return primal == VERNON_DATA_F16 ? VERNON_DATA_F32 : primal;
}

std::string formatShape(const std::vector<uint64_t> &shape) {
    std::string result = "[";
    for (size_t index = 0; index < shape.size(); ++index) {
        if (index)
            result += ", ";
        result += std::to_string(shape[index]);
    }
    return result + "]";
}
