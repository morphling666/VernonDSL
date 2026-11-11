#pragma once

#include "VernonCompiler.h"
#include "compiler_internal.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace vernon::compiler {

class PreparedModule;

enum class CpuCompileResult { Success, VerificationFailure, CodegenFailure };

CpuCompileResult compileCpu(PreparedModule &prepared, const CpuCodegenOptions &options,
                            std::vector<Artifact> &artifacts, std::string &reflection, std::string &diagnostics,
                            const VernonCpuRuntimeHelpers *runtimeHelpers, CpuExecutionStatePtr &execution);

// The execution compileCpu gives the relocatable `object` it emitted with `reflection`, without compiling again.
CpuCompileResult loadCpuObject(const std::string &object, const std::string &reflection,
                               const VernonCpuRuntimeHelpers *runtimeHelpers, CpuExecutionStatePtr &execution,
                               std::string &diagnostics);

VernonCpuEntryPoint findCpuEntry(const CpuExecutionState *execution, std::string_view name);
VernonCpuChunkEntryPoint findCpuChunkEntry(const CpuExecutionState *execution, std::string_view name);

} // namespace vernon::compiler
