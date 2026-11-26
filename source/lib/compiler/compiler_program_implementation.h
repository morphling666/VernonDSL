#ifndef VERNON_COMPILER_PROGRAM_IMPLEMENTATION_H
#define VERNON_COMPILER_PROGRAM_IMPLEMENTATION_H

#include "llvm/Support/JSON.h"

#include <string>

namespace vernon::compiler {

// Rewrites the request's node to the operands and resources its compiled entry binds. The node's dependencies and the
// signature's captures go stale; the caller rebuilds them once every request is normalized, since rebuilding per
// request makes finalization quadratic in the node count.
bool normalizeProgramImplementationAbi(llvm::json::Object &execution, llvm::json::Object &request,
                                       const llvm::json::Object &compiledEntry, std::string &error);

} // namespace vernon::compiler

#endif
