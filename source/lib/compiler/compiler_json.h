#ifndef VERNON_COMPILER_JSON_H
#define VERNON_COMPILER_JSON_H

#include "llvm/Support/JSON.h"

#include <cstdint>
#include <string>

namespace vernon::compiler {

llvm::json::Array copyJsonArray(const llvm::json::Array &source);
llvm::json::Object copyJsonObject(const llvm::json::Object &source);

/* A Program's values are stored by id: `values[i]` has id `i`, which `validateProgramValueIds` checks once where a
 * Program enters finalization, so a lookup is an index rather than a scan. */
const llvm::json::Object *programValueById(const llvm::json::Array &values, int64_t id);
bool validateProgramValueIds(const llvm::json::Array &values, std::string &error);

std::string canonicalJsonSha256(const llvm::json::Value &value);

} // namespace vernon::compiler

#endif
