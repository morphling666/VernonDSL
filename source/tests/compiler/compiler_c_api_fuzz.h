#ifndef VERNON_TESTS_COMPILER_C_API_FUZZ_H
#define VERNON_TESTS_COMPILER_C_API_FUZZ_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

namespace vernon::fuzz {

// Fuzz inputs for one MLIR module: each C API call on it, and calls on what those return (loading its compiled
// artifacts, finalizing its Program plan).
std::vector<std::string> compilerCApiSeeds(std::string_view mlir);

} // namespace vernon::fuzz

#endif // VERNON_TESTS_COMPILER_C_API_FUZZ_H
