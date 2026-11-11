#ifndef VERNON_C_COMPILER_H
#define VERNON_C_COMPILER_H

#include "VernonCommon.h"
#include "VernonCpuWorkgroupABI.h"

#if defined(VERNON_DSL_COMPILER_STATIC)
#define VERNON_DSL_CAPI
#elif defined(_WIN32) && defined(VERNON_DSL_COMPILER_BUILD)
#define VERNON_DSL_CAPI __declspec(dllexport)
#elif defined(_WIN32)
#define VERNON_DSL_CAPI __declspec(dllimport)
#else
#define VERNON_DSL_CAPI
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VernonCompilerContext VernonCompilerContext;
typedef struct VernonCompileResult VernonCompileResult;

typedef struct VernonCpuRuntimeHelpers {
    size_t struct_size;
    uint64_t (*workgroup_address)(uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t (*lane_address)(uint64_t, uint64_t, uint64_t, uint64_t);
    void (*workgroup_barrier)(uint64_t);
    uint64_t (*workgroup_lane)(void);
} VernonCpuRuntimeHelpers;

VERNON_DSL_CAPI VernonStatus vernonCompilerRegisterCpuRuntimeHelpers(VernonCompilerContext *context,
                                                                     const VernonCpuRuntimeHelpers *helpers);

typedef enum VernonTarget {
    VERNON_TARGET_CPU = 0,
    VERNON_TARGET_OPENGL = 1,
    VERNON_TARGET_OPENGL_ES = 2,
    VERNON_TARGET_VULKAN = 3,
    VERNON_TARGET_METAL = 4,
    VERNON_TARGET_DIRECTX = 5,
    VERNON_TARGET_CUDA = 6
} VernonTarget;

#define VERNON_TARGET_CAPABILITIES_VERSION 1

typedef struct VernonTargetCapabilities {
    /* Set to sizeof(VernonTargetCapabilities). */
    uint32_t struct_size;
    uint32_t abi_version;
    uint8_t available;
    uint8_t supports_graphics;
    uint8_t supports_compute;
    uint8_t supports_device_storage_atomics;
    uint8_t supports_f32_device_atomic_add;
    uint8_t supports_dynamic_range_step;
    uint8_t supports_f16;
    uint8_t supports_f64;
    uint8_t supports_f64_device_atomic_add;
    uint8_t supports_compute_texture_binding;
    uint8_t supports_non_r32_read_write_storage_images;
    /* Reserved for future use; initialize all elements to zero. */
    uint8_t reserved[5];
} VernonTargetCapabilities;

typedef enum VernonMetalPlatform { VERNON_METAL_PLATFORM_MACOS = 0, VERNON_METAL_PLATFORM_IOS = 1 } VernonMetalPlatform;

typedef struct VernonCpuCompileOptions {
    /*
     * LLVM target triple. Empty selects the compiler host triple. Examples:
     * "x86_64-pc-windows-msvc" and "arm64-apple-ios17.0".
     */
    VernonStringView triple;
    /* Empty selects the target's generic processor. */
    VernonStringView processor;
    /* Comma-separated LLVM target features, for example "+neon". */
    VernonStringView features;
} VernonCpuCompileOptions;

typedef struct VernonOpenGLCompileOptions {
    /* Zero selects the target default. Encoded as a three-digit GLSL version. */
    uint32_t version;
} VernonOpenGLCompileOptions;

typedef struct VernonMetalCompileOptions {
    VernonMetalPlatform platform;
} VernonMetalCompileOptions;

typedef struct VernonDirectXCompileOptions {
    /*
     * HLSL Shader Model encoded as major * 10 + minor. Zero selects Shader
     * Model 6.0. DirectX runtime artifacts require 6.0+.
     */
    uint32_t shader_model;
} VernonDirectXCompileOptions;

typedef union VernonTargetCompileOptions {
    VernonCpuCompileOptions cpu;
    VernonOpenGLCompileOptions opengl;
    VernonMetalCompileOptions metal;
    VernonDirectXCompileOptions directx;
} VernonTargetCompileOptions;

typedef struct VernonCompileOptions {
    /* Set to sizeof(VernonCompileOptions). */
    uint32_t struct_size;
    VernonTarget target;
    VernonTargetCompileOptions as;
    /*
     * One layout from vernonCompilerLinkGraphicsBindings, for the module being
     * compiled. Empty plans the module alone. Callers built before this member
     * existed pass the shorter struct_size and plan the module alone.
     */
    VernonStringView graphics_binding_layout;
} VernonCompileOptions;

typedef struct VernonCompiledKernel {
    VernonStringView request_id;
    VernonStringView stage_id;
    VernonStringView entry;
    VernonStringView reflection;
} VernonCompiledKernel;

/* Graphics image/attachment extents only. Compute TensorView dyn extents are
 * resolved at bind from the borrowed buffer; do not pass them as shape facts. */
typedef struct VernonProgramShapeFact {
    VernonStringView request_id;
    VernonStringView parameter;
    const uint64_t *extents;
    size_t rank;
} VernonProgramShapeFact;

VERNON_DSL_CAPI VernonCompilerContext *vernonCompilerCreate(void);
VERNON_DSL_CAPI void vernonCompilerDestroy(VernonCompilerContext *context);

VERNON_DSL_CAPI VernonStatus vernonCompilerQueryTargetCapabilities(const VernonCompilerContext *context,
                                                                   VernonTarget target,
                                                                   VernonTargetCapabilities *capabilities);

// Parses and verifies textual MLIR and returns deterministic reflection data.
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerValidateMlir(VernonCompilerContext *context, const char *source,
                                                                size_t source_size);

// Unimplemented targets return UNSUPPORTED_TARGET, never placeholder code.
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerCompileMlir(VernonCompilerContext *context, const char *source,
                                                               size_t source_size, VernonTarget target);
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerCompileMlirWithOptions(VernonCompilerContext *context,
                                                                          const char *source, size_t source_size,
                                                                          const VernonCompileOptions *options);
/*
 * The result vernonCompilerCompileMlirWithOptions gave for `target` with this
 * reflection and these artifacts, rebuilt without compiling: a host CPU
 * object gets its entries again. The inputs must come from such a result of
 * this same compiler build, for this machine when the target options left the
 * triple or processor to it.
 */
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerLoadCompiled(VernonCompilerContext *context, VernonTarget target,
                                                                VernonStringView reflection,
                                                                const VernonStringView *artifact_names,
                                                                const VernonStringView *artifact_data,
                                                                size_t artifact_count);
/*
 * Assigns generated set-0 bindings across the graphics modules of one pipeline.
 * Reflection is a JSON object whose `layouts` array holds one layout per
 * module, in input order.
 * A Program Value read by several modules under the same source name, kind and
 * type gets the same bindings in each.
 */
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerLinkGraphicsBindings(VernonCompilerContext *context,
                                                                        const VernonStringView *modules,
                                                                        size_t module_count);
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerPlanProgram(VernonCompilerContext *context, const char *program,
                                                               size_t program_size);
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerFinalizeProgram(VernonCompilerContext *context, const char *plan,
                                                                   size_t plan_size,
                                                                   const VernonCompiledKernel *kernels,
                                                                   size_t kernel_count);
VERNON_DSL_CAPI VernonCompileResult *
vernonCompilerFinalizeProgramWithShapes(VernonCompilerContext *context, const char *plan, size_t plan_size,
                                        const VernonCompiledKernel *kernels, size_t kernel_count,
                                        const VernonProgramShapeFact *shape_facts, size_t shape_fact_count);

VERNON_DSL_CAPI void vernonCompileResultDestroy(VernonCompileResult *result);
VERNON_DSL_CAPI VernonStatus vernonCompileResultGetStatus(const VernonCompileResult *result);
VERNON_DSL_CAPI VernonStringView vernonCompileResultGetDiagnostics(const VernonCompileResult *result);
VERNON_DSL_CAPI VernonStringView vernonCompileResultGetArtifact(const VernonCompileResult *result);
VERNON_DSL_CAPI size_t vernonCompileResultGetArtifactCount(const VernonCompileResult *result);
VERNON_DSL_CAPI VernonStringView vernonCompileResultGetArtifactName(const VernonCompileResult *result, size_t index);
VERNON_DSL_CAPI VernonStringView vernonCompileResultGetArtifactData(const VernonCompileResult *result, size_t index);
VERNON_DSL_CAPI VernonStringView vernonCompileResultGetReflection(const VernonCompileResult *result);
VERNON_DSL_CAPI VernonCpuEntryPoint vernonCompileResultGetCpuEntry(const VernonCompileResult *result,
                                                                   const char *entry_name, size_t entry_name_size);
/* The entry's chunk entry, or null when the kernel has none (see VernonCpuChunk). */
VERNON_DSL_CAPI VernonCpuChunkEntryPoint vernonCompileResultGetCpuChunkEntry(const VernonCompileResult *result,
                                                                             const char *entry_name,
                                                                             size_t entry_name_size);

#ifdef __cplusplus
}
#endif

#endif // VERNON_C_COMPILER_H
