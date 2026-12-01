#pragma once

#include "VernonCompiler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VernonPythonValueAbiPlan VernonPythonValueAbiPlan;
typedef struct VernonPythonStructuredVjp VernonPythonStructuredVjp;
typedef struct VernonPythonProgramBuiltin VernonPythonProgramBuiltin;

typedef struct VernonPythonValueAbiNodeView {
    uint64_t byte_size;
    uint64_t alignment;
    const uint64_t *field_offsets;
    size_t field_count;
    uint64_t element_stride;
    uint8_t has_element_stride;
} VernonPythonValueAbiNodeView;

typedef struct VernonPythonValueAbiPlanView {
    VernonStatus status;
    VernonStringView diagnostics;
    const VernonPythonValueAbiNodeView *nodes;
    size_t node_count;
} VernonPythonValueAbiPlanView;

typedef struct VernonPythonNamedMetricView {
    VernonStringView name;
    uint64_t value;
} VernonPythonNamedMetricView;

typedef struct VernonPythonStructuredVjpView {
    VernonStatus status;
    VernonStringView diagnostics;
    VernonStringView forward_module;
    VernonStringView backward_module;
    uint64_t tape_bytes;
    uint64_t active_operation_count;
    uint64_t recomputation_cost;
    const VernonStringView *derivative_rules;
    size_t derivative_rule_count;
    const VernonStringView *required_primal_paths;
    size_t required_primal_path_count;
    const VernonPythonNamedMetricView *source_kind_counts;
    size_t source_kind_count;
    const VernonPythonNamedMetricView *cost_components;
    size_t cost_component_count;
    VernonStringView selected_policy;
    uint32_t whole_dispatch_retention_permitted;
} VernonPythonStructuredVjpView;

typedef struct VernonPythonProgramBuiltinView {
    VernonStatus status;
    VernonStringView diagnostics;
    VernonStringView entry;
    VernonStringView module;
} VernonPythonProgramBuiltinView;

/*
 * Private bridge for the in-tree Python extension. It is exported from the
 * compiler DLL but is not installed and is not part of the public C ABI.
 */
VERNON_DSL_CAPI VernonCompileResult *vernonCompilerVerifyPythonMlir(VernonCompilerContext *context, const char *source,
                                                                    size_t source_size);

VERNON_DSL_CAPI VernonPythonValueAbiPlan *vernonCompilerPlanPythonValueAbi(VernonStringView module,
                                                                           const VernonStringView *logical_dtypes,
                                                                           size_t logical_dtype_count);
VERNON_DSL_CAPI void vernonCompilerDestroyPythonValueAbiPlan(VernonPythonValueAbiPlan *plan);
VERNON_DSL_CAPI VernonPythonValueAbiPlanView
vernonCompilerGetPythonValueAbiPlanView(const VernonPythonValueAbiPlan *plan);

VERNON_DSL_CAPI VernonPythonStructuredVjp *
vernonCompilerBuildPythonStructuredVjp(VernonStringView module, VernonStringView entry,
                                       const VernonStringView *wrt_paths, size_t wrt_path_count,
                                       const VernonStringView *output_paths, size_t output_path_count,
                                       VernonStringView forward_symbol, VernonStringView backward_symbol);
VERNON_DSL_CAPI VernonStatus vernonCompilerFinalizePythonStructuredVjp(VernonPythonStructuredVjp *result,
                                                                       VernonStringView profiles_identity);
VERNON_DSL_CAPI void vernonCompilerDestroyPythonStructuredVjp(VernonPythonStructuredVjp *result);
VERNON_DSL_CAPI VernonPythonStructuredVjpView
vernonCompilerGetPythonStructuredVjpView(const VernonPythonStructuredVjp *result);

VERNON_DSL_CAPI VernonPythonProgramBuiltin *
vernonCompilerBuildPythonProgramBuiltin(VernonStringView operation, VernonStringView element_type, uint32_t rank,
                                        const VernonStringView *leaf_dtypes, size_t leaf_dtype_count);
VERNON_DSL_CAPI void vernonCompilerDestroyPythonProgramBuiltin(VernonPythonProgramBuiltin *result);
VERNON_DSL_CAPI VernonPythonProgramBuiltinView
vernonCompilerGetPythonProgramBuiltinView(const VernonPythonProgramBuiltin *result);

typedef struct VernonPythonSpecializedKernel VernonPythonSpecializedKernel;

typedef struct VernonPythonSpecializedKernelView {
    VernonStatus status;
    VernonStringView diagnostics;
    VernonStringView module;
} VernonPythonSpecializedKernelView;

// Constant `i` is named `names[i]` and owns the next `leaf_counts[i]` leaves of `kinds`, `integers` and `floats`, in
// constant order; a leaf kind is 0 for an integer, 1 for a float and 2 for a boolean, whose value is `integers`.
VERNON_DSL_CAPI VernonPythonSpecializedKernel *vernonCompilerSpecializeKernelHostConstants(
    VernonStringView module, VernonStringView entry, const VernonStringView *names, const size_t *leaf_counts,
    size_t count, const int32_t *kinds, const int64_t *integers, const double *floats, size_t leaf_count);
VERNON_DSL_CAPI void vernonCompilerDestroySpecializedKernel(VernonPythonSpecializedKernel *result);
VERNON_DSL_CAPI VernonPythonSpecializedKernelView
vernonCompilerGetSpecializedKernelView(const VernonPythonSpecializedKernel *result);

typedef struct VernonPythonOverwrittenStorage VernonPythonOverwrittenStorage;

typedef struct VernonPythonOverwrittenStorageView {
    VernonStatus status;
    VernonStringView diagnostics;
    const VernonStringView *arguments;
    size_t argument_count;
} VernonPythonOverwrittenStorageView;

/* The source names of the entry's TensorView arguments of which one invocation may store an element over an earlier
 * write of its own; the structured VJP consumes their output cotangents. */
VERNON_DSL_CAPI VernonPythonOverwrittenStorage *vernonCompilerFindOverwrittenStorage(VernonStringView module,
                                                                                     VernonStringView entry);
VERNON_DSL_CAPI void vernonCompilerDestroyOverwrittenStorage(VernonPythonOverwrittenStorage *result);
VERNON_DSL_CAPI VernonPythonOverwrittenStorageView
vernonCompilerGetOverwrittenStorageView(const VernonPythonOverwrittenStorage *result);

typedef struct VernonPythonHostObject VernonPythonHostObject;

typedef struct VernonPythonHostObjectView {
    VernonStatus status;
    VernonStringView diagnostics;
    VernonStringView object;
    VernonStringView triple;
    VernonStringView optimized_ir;
} VernonPythonHostObjectView;

VERNON_DSL_CAPI VernonStringView vernonCompilerDefaultHostTriple(void);
/* The CPU the "native" CPU processor compiles for: its name, a space, and its sorted features. */
VERNON_DSL_CAPI VernonStringView vernonCompilerNativeCpu(void);
VERNON_DSL_CAPI VernonPythonHostObject *vernonCompilerCompilePythonHost(VernonStringView ir, VernonStringView triple,
                                                                        VernonStringView cpu,
                                                                        VernonStringView features);
VERNON_DSL_CAPI void vernonCompilerDestroyPythonHostObject(VernonPythonHostObject *result);
VERNON_DSL_CAPI VernonPythonHostObjectView vernonCompilerGetPythonHostObjectView(const VernonPythonHostObject *result);

#ifdef __cplusplus
}
#endif
