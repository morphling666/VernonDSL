// libFuzzer target for the compiler C API. An input's first line names a call and its target, and the rest is its
// payload, whose parts are separated by "\n----\n" lines:
//   validate | plan                          MLIR
//   compile <target> [version]               MLIR [---- graphics binding layout]
//   load <target>                            reflection (---- artifact name ---- artifact data)*
//   link                                     module reflection (---- module reflection)*
//   finalize                                 plan (---- request id ---- stage id ---- entry ---- reflection)*
// Untrusted input may be rejected, but every call must return a result with a known status, and a rejection must say
// why. A backend's rejection of a well-formed module is reported as an internal error too, so that status is no
// finding.

#include "compiler_c_api_fuzz.h"

#include "VernonCompiler.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>

namespace {

struct NamedTarget {
    std::string_view name;
    VernonTarget target;
};

constexpr std::array<NamedTarget, 7> kTargets{{{"cpu", VERNON_TARGET_CPU},
                                               {"opengl", VERNON_TARGET_OPENGL},
                                               {"opengles", VERNON_TARGET_OPENGL_ES},
                                               {"vulkan", VERNON_TARGET_VULKAN},
                                               {"metal", VERNON_TARGET_METAL},
                                               {"directx", VERNON_TARGET_DIRECTX},
                                               {"cuda", VERNON_TARGET_CUDA}}};
constexpr std::string_view kSeparator = "\n----\n";

VernonStringView view(std::string_view text) { return {text.data(), text.size()}; }

std::string_view text(VernonStringView value) { return {value.data, value.size}; }

std::vector<std::string_view> parts(std::string_view payload) {
    std::vector<std::string_view> result;
    for (size_t start = 0;;) {
        const size_t end = payload.find(kSeparator, start);
        result.push_back(payload.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start));
        if (end == std::string_view::npos)
            return result;
        start = end + kSeparator.size();
    }
}

std::vector<std::string_view> words(std::string_view line) {
    std::vector<std::string_view> result;
    for (size_t start = 0; start < line.size();) {
        const size_t end = std::min(line.find(' ', start), line.size());
        if (end > start)
            result.push_back(line.substr(start, end - start));
        start = end + 1;
    }
    return result;
}

const NamedTarget *findTarget(const std::vector<std::string_view> &header) {
    if (header.size() < 2)
        return nullptr;
    for (const NamedTarget &target : kTargets)
        if (target.name == header[1])
            return &target;
    return nullptr;
}

[[noreturn]] void fail(std::string_view call, std::string_view problem, std::string_view diagnostics) {
    std::fprintf(stderr, "%.*s: %.*s\n%.*s\n", static_cast<int>(call.size()), call.data(),
                 static_cast<int>(problem.size()), problem.data(), static_cast<int>(diagnostics.size()),
                 diagnostics.data());
    std::abort();
}

// Checks what every result promises and reads each view it returns, so the sanitizers see a bad one.
size_t touch(VernonStringView value) {
    size_t sum = 0;
    for (size_t index = 0; index < value.size; ++index)
        sum += static_cast<unsigned char>(value.data[index]);
    return sum;
}

void check(std::string_view call, VernonCompileResult *result) {
    if (result == nullptr)
        fail(call, "returned no result", "");
    const VernonStatus status = vernonCompileResultGetStatus(result);
    const std::string_view diagnostics = text(vernonCompileResultGetDiagnostics(result));
    if (status < VERNON_STATUS_OK || status > VERNON_STATUS_NOT_READY)
        fail(call, "returned an unknown status", diagnostics);
    if (status != VERNON_STATUS_OK && diagnostics.empty())
        fail(call, "failed without a diagnostic", "");
    volatile size_t sum =
        touch(vernonCompileResultGetReflection(result)) + touch(vernonCompileResultGetArtifact(result));
    for (size_t index = 0; index < vernonCompileResultGetArtifactCount(result); ++index)
        sum = sum + touch(vernonCompileResultGetArtifactName(result, index)) +
              touch(vernonCompileResultGetArtifactData(result, index));
    vernonCompileResultDestroy(result);
}

VernonCompileOptions compileOptions(const NamedTarget &target, const std::vector<std::string_view> &header,
                                    std::string_view layout) {
    uint32_t number = 0;
    if (header.size() > 2)
        std::from_chars(header[2].data(), header[2].data() + header[2].size(), number);
    VernonCompileOptions options{};
    options.struct_size = sizeof(VernonCompileOptions);
    options.target = target.target;
    if (target.target == VERNON_TARGET_OPENGL || target.target == VERNON_TARGET_OPENGL_ES)
        options.as.opengl.version = number;
    else if (target.target == VERNON_TARGET_DIRECTX)
        options.as.directx.shader_model = number;
    else if (target.target == VERNON_TARGET_METAL)
        options.as.metal.platform = number % 2 == 0 ? VERNON_METAL_PLATFORM_MACOS : VERNON_METAL_PLATFORM_IOS;
    options.graphics_binding_layout = view(layout);
    return options;
}

void run(VernonCompilerContext *context, std::string_view input) {
    const size_t newline = input.find('\n');
    const std::vector<std::string_view> header = words(input.substr(0, newline));
    const std::string_view payload = newline == std::string_view::npos ? "" : input.substr(newline + 1);
    if (header.empty())
        return;
    const std::string_view call = header[0];
    const std::vector<std::string_view> inputs = parts(payload);
    if (call == "validate") {
        check(call, vernonCompilerValidateMlir(context, payload.data(), payload.size()));
    } else if (call == "plan") {
        check(call, vernonCompilerPlanProgram(context, payload.data(), payload.size()));
    } else if (call == "compile") {
        if (const NamedTarget *target = findTarget(header)) {
            const VernonCompileOptions options = compileOptions(*target, header, inputs.size() > 1 ? inputs[1] : "");
            check(call, vernonCompilerCompileMlirWithOptions(context, inputs[0].data(), inputs[0].size(), &options));
        }
    } else if (call == "load") {
        if (const NamedTarget *target = findTarget(header)) {
            std::vector<VernonStringView> names;
            std::vector<VernonStringView> data;
            for (size_t index = 1; index + 1 < inputs.size(); index += 2) {
                names.push_back(view(inputs[index]));
                data.push_back(view(inputs[index + 1]));
            }
            check(call, vernonCompilerLoadCompiled(context, target->target, view(inputs[0]), names.data(), data.data(),
                                                   names.size()));
        }
    } else if (call == "link") {
        std::vector<VernonStringView> modules;
        for (std::string_view module : inputs)
            modules.push_back(view(module));
        check(call, vernonCompilerLinkGraphicsBindings(context, modules.data(), modules.size()));
    } else if (call == "finalize") {
        std::vector<VernonCompiledKernel> kernels;
        for (size_t index = 1; index + 3 < inputs.size(); index += 4)
            kernels.push_back(
                {view(inputs[index]), view(inputs[index + 1]), view(inputs[index + 2]), view(inputs[index + 3])});
        check(call, vernonCompilerFinalizeProgram(context, inputs[0].data(), inputs[0].size(), kernels.data(),
                                                  kernels.size()));
    }
}

VernonCompilerContext *sharedContext() {
    static VernonCompilerContext *context = vernonCompilerCreate();
    return context;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    run(sharedContext(), std::string_view(reinterpret_cast<const char *>(data), size));
    return 0;
}

namespace vernon::fuzz {

std::vector<std::string> compilerCApiSeeds(std::string_view mlir) {
    std::vector<std::string> seeds{"validate\n" + std::string(mlir), "plan\n" + std::string(mlir)};
    VernonCompilerContext *context = sharedContext();
    for (const NamedTarget &target : kTargets) {
        const std::string header = std::string(target.name);
        seeds.push_back("compile " + header + "\n" + std::string(mlir));
        VernonCompileResult *compiled = vernonCompilerCompileMlir(context, mlir.data(), mlir.size(), target.target);
        if (compiled != nullptr && vernonCompileResultGetStatus(compiled) == VERNON_STATUS_OK) {
            std::string load = "load " + header + "\n" + std::string(text(vernonCompileResultGetReflection(compiled)));
            for (size_t index = 0; index < vernonCompileResultGetArtifactCount(compiled); ++index)
                load +=
                    std::string(kSeparator) + std::string(text(vernonCompileResultGetArtifactName(compiled, index))) +
                    std::string(kSeparator) + std::string(text(vernonCompileResultGetArtifactData(compiled, index)));
            seeds.push_back(std::move(load));
            if (target.target == VERNON_TARGET_VULKAN)
                seeds.push_back("link\n" + std::string(text(vernonCompileResultGetReflection(compiled))));
        }
        vernonCompileResultDestroy(compiled);
    }
    VernonCompileResult *planned = vernonCompilerPlanProgram(context, mlir.data(), mlir.size());
    if (planned != nullptr && vernonCompileResultGetStatus(planned) == VERNON_STATUS_OK)
        seeds.push_back("finalize\n" + std::string(text(vernonCompileResultGetReflection(planned))));
    vernonCompileResultDestroy(planned);
    return seeds;
}

} // namespace vernon::fuzz
