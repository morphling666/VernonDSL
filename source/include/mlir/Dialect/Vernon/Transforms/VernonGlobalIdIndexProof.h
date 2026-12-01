#pragma once

// Decision procedure for ordinary-write injectivity:
// specs/compiler/invocation_index_ownership.md

#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::vernon {

enum class IndexOwnershipDomain {
    None,
    Invocation,
    Workgroup,
};

struct GlobalIdAffineIndex {
    std::array<int64_t, 3> coefficients{};
    int64_t constant{};
    // Launch-uniform values with their nonzero coefficients, sorted by value: every invocation of a launch adds the
    // same amount, so they shift the index without deciding injectivity, and two indices agree only with equal terms.
    SmallVector<std::pair<Value, int64_t>, 1> uniformTerms;
    unsigned dimension{};
    bool scalarGlobalId{};
    IndexOwnershipDomain domain{IndexOwnershipDomain::Invocation};

    bool operator==(const GlobalIdAffineIndex &other) const;
};

using GlobalIdAffineIndexTuple = SmallVector<GlobalIdAffineIndex>;

struct MixedRadixExtent {
    Value shapeSource;
    int64_t value{};

    bool operator==(const MixedRadixExtent &other) const;
};

struct ConditionalIndexProof {
    GlobalIdAffineIndexTuple normalizedIndices;
    std::array<bool, 3> coveredAxes{};
    SmallVector<unsigned> unitGridAxes;
    IndexOwnershipDomain ownership{IndexOwnershipDomain::None};
    std::optional<GlobalIdAffineIndex> mixedRadixLinear;
    SmallVector<MixedRadixExtent> mixedRadixExtents;

    bool operator==(const ConditionalIndexProof &other) const;
    bool operator!=(const ConditionalIndexProof &other) const { return !(*this == other); }
};

std::optional<GlobalIdAffineIndex> normalizeGlobalIdAffineIndex(Value value);

bool usesScalarGlobalInvocationId(ValueRange values);

std::optional<ConditionalIndexProof> proveInvocationOwnedIndex(ValueRange indices);
std::optional<ConditionalIndexProof> proveStrictInvocationOwnedIndex(ValueRange indices);
std::optional<ConditionalIndexProof> proveLeaderGuardedWorkgroupOwnedIndex(Operation *operation, ValueRange indices);
std::optional<ConditionalIndexProof> proveLaneStridedWorkgroupOwnedIndex(Operation *operation, ValueRange indices);

} // namespace mlir::vernon
