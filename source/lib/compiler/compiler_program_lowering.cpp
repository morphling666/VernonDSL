#include "compiler_program_lowering.h"

#include "compiler_json.h"
#include "compiler_program_compute.h"
#include "compiler_program_graphics.h"

#include <set>
#include <utility>

namespace vernon::compiler {
namespace {

bool canonicalComputeClosure(const llvm::json::Array &rawValues, const llvm::json::Array &storages,
                             const llvm::json::Array &bindings, const llvm::json::Array &accesses,
                             const llvm::json::Array &workgroups, llvm::json::Array &operands,
                             llvm::json::Array &results, std::string &error) {
    std::set<int64_t> operandIds;
    std::set<int64_t> resultIds;
    for (const llvm::json::Value &bindingValue : bindings) {
        const llvm::json::Object *binding = bindingValue.getAsObject();
        if (!binding)
            return error = "canonical compute binding is not an object", false;
        if (binding->getString("tag") != "value")
            continue;
        const llvm::json::Array *projections = binding->getArray("projections");
        if (!projections)
            return error = "canonical compute value binding has no projections", false;
        for (const llvm::json::Value &projectionValue : *projections) {
            const llvm::json::Object *projection = projectionValue.getAsObject();
            const std::optional<int64_t> value = projection ? projection->getInteger("value") : std::nullopt;
            const std::optional<llvm::StringRef> direction =
                projection ? projection->getString("direction") : std::nullopt;
            if (!value || (direction != "input" && direction != "result"))
                return error = "canonical compute value binding has an invalid projection", false;
            (direction == "input" ? operandIds : resultIds).insert(*value);
        }
    }
    for (const llvm::json::Value &accessValue : accesses) {
        const llvm::json::Object *access = accessValue.getAsObject();
        const std::optional<llvm::StringRef> tag = access ? access->getString("tag") : std::nullopt;
        if (!tag)
            return error = "canonical compute resource access has no tag", false;
        if (*tag == "read") {
            if (const std::optional<int64_t> value = access->getInteger("value"))
                operandIds.insert(*value);
            else
                return error = "canonical compute read access has no Value", false;
        } else if (*tag == "write" || *tag == "attachment") {
            const std::optional<int64_t> before = access->getInteger("before");
            const std::optional<int64_t> after = access->getInteger("after");
            if (!before || !after)
                return error = "canonical compute write access has incomplete Storage SSA", false;
            operandIds.insert(*before);
            resultIds.insert(*after);
        } else if (*tag == "initialize") {
            const std::optional<int64_t> after = access->getInteger("after");
            const std::optional<int64_t> storage = access->getInteger("storage");
            if (!after || !storage || *storage < 0 || static_cast<size_t>(*storage) >= storages.size())
                return error = "canonical compute initialize access is invalid", false;
            resultIds.insert(*after);
            const llvm::json::Object *storageRow = storages[static_cast<size_t>(*storage)].getAsObject();
            const std::optional<int64_t> initial = storageRow ? storageRow->getInteger("initial_value") : std::nullopt;
            const llvm::json::Object *initialValue = initial ? programValueById(rawValues, *initial) : nullptr;
            const llvm::json::Object *origin = initialValue ? initialValue->getObject("origin") : nullptr;
            if (initial && origin && origin->getString("tag") == "allocation")
                operandIds.insert(*initial);
        } else {
            return error = "canonical compute resource access has an unsupported tag", false;
        }
        if (const std::optional<int64_t> view = access->getInteger("view"))
            operandIds.insert(*view);
    }
    for (const llvm::json::Value &componentValue : workgroups)
        if (const llvm::json::Object *component = componentValue.getAsObject())
            if (const llvm::json::Object *control = component->getObject("control"))
                if (const std::optional<int64_t> value = control->getInteger("value"))
                    operandIds.insert(*value);
    for (int64_t value : operandIds)
        operands.emplace_back(value);
    for (int64_t value : resultIds)
        results.emplace_back(value);
    return true;
}

// The node's read access of the Value its dispatch reads its workgroup counts from, added unless a kernel argument
// already reads it. A write of the Value by the same node would race the dispatch's read of its counts.
std::optional<int64_t> countsAccess(int64_t counts, const std::map<int64_t, ProgramLogicalResource> &resources,
                                    llvm::json::Array &accesses, std::optional<llvm::StringRef> node,
                                    std::string &error) {
    const std::string name = "compute node '" + node.value_or("").str() + "'";
    for (auto [index, accessValue] : llvm::enumerate(accesses)) {
        const llvm::json::Object *access = accessValue.getAsObject();
        if (!access)
            continue;
        if (access->getString("tag") == "read" && access->getInteger("value") == counts)
            return static_cast<int64_t>(index);
        if (access->getInteger("before") == counts) {
            error = name + " writes the Value it reads its workgroup counts from";
            return std::nullopt;
        }
    }
    const auto resource = resources.find(counts);
    if (resource == resources.end() || resource->second.access != "read" || resource->second.storage < 0) {
        error = name + " reads its workgroup counts from no read-only Storage";
        return std::nullopt;
    }
    accesses.emplace_back(
        llvm::json::Object{{"tag", "read"}, {"storage", resource->second.storage}, {"value", counts}});
    return static_cast<int64_t>(accesses.size() - 1);
}

llvm::json::Object programTargetImplementation(const CanonicalProgramStage &compiled, llvm::json::Array endpoints,
                                               const ProgramModuleMetadataCarriers &metadataCarriers) {
    llvm::json::Object implementation{
        {"target", compiled.targetImplementation.target},
        {"metadata", copyJsonObject(compiled.targetImplementation.metadata)},
        {"endpoints", std::move(endpoints)},
    };
    if (!metadataCarriers.empty())
        implementation["metadata_carriers"] = physicalProgramMetadataCarriers(metadataCarriers);
    return implementation;
}

} // namespace

bool lowerCanonicalProgramStages(const llvm::json::Array &rawValues, const std::vector<CanonicalProgramGraph> &graphs,
                                 ProgramResourceIndex &resourceIndex, llvm::json::Array &storages,
                                 CanonicalProgramLoweringPlan &plan, std::string &error) {
    auto &compiledByRequest = resourceIndex.compiledByRequest;
    auto &resourcesByStage = resourceIndex.resourcesByStage;
    for (const CanonicalProgramGraph &graph : graphs) {
        llvm::json::Array &canonicalNodes = plan.nodesByGraph[graph.name];
        for (const llvm::json::Object *node : graph.nodes) {
            const std::string logicalStage = node->getString("stage")->str();
            const CanonicalProgramStage &compiled = *compiledByRequest[logicalStage];
            const llvm::StringRef requestId = compiled.requestId;
            const llvm::json::Object &compiledReflection = compiled.portableReflection;
            const llvm::json::Array *nodeOperands = node->getArray("operands");
            const llvm::json::Array *nodeResults = node->getArray("results");
            const llvm::json::Array *rawBindings = node->getArray("bindings");
            const llvm::json::Array *workgroups = node->getArray("grid");
            std::map<int64_t, ProgramLogicalResource> &resources = resourcesByStage[compiled.requestId];
            ProgramNodeBindingIndex boundValues;
            if (!indexProgramNodeBindings(*rawBindings, boundValues, error))
                return false;

            if (node->getString("kind") == "render") {
                ProgramGraphicsInterfacePlan graphicsPlan;
                if (!buildCanonicalGraphicsInterfaces(compiledReflection, rawValues, storages, boundValues, resources,
                                                      graphicsPlan, error))
                    return false;
                if (!applyProgramStorageUsageRequirements(storages, graphicsPlan.storageUsageRequirements, error))
                    return false;
                llvm::json::Array attachmentConstraints;
                llvm::json::Object operation;
                if (!buildCanonicalGraphicsOperation(*node, rawValues, storages, boundValues, resources,
                                                     graphicsPlan.fragmentOutputs.json(), graphicsPlan.vertexCountValue,
                                                     graphicsPlan.accessByValue, graphicsPlan.accesses.json(),
                                                     attachmentConstraints, operation, error))
                    return false;
                llvm::json::Array requiredFeatures;
                if (const llvm::json::Array *rawFeatures = compiledReflection.getArray("required_features"))
                    requiredFeatures = copyJsonArray(*rawFeatures);
                llvm::json::Object stageContract;
                if (!buildCanonicalGraphicsStageContract(*node, std::move(requiredFeatures), graphicsPlan,
                                                         std::move(attachmentConstraints), stageContract, error))
                    return false;
                const std::string contractHash = canonicalJsonSha256(llvm::json::Value(copyJsonObject(stageContract)));
                plan.stageContracts[requestId] = std::move(stageContract);
                if (!graphicsPlan.implementationEndpoints.empty() || !compiled.targetImplementation.metadata.empty() ||
                    !graphicsPlan.metadataCarriers.empty())
                    plan.targetImplementations[requestId] = programTargetImplementation(
                        compiled, graphicsPlan.implementationEndpoints.take(), graphicsPlan.metadataCarriers);
                plan.stages[requestId] = llvm::json::Object{{"operation", "graphics"}, {"contract_hash", contractHash}};

                llvm::json::Array operands;
                llvm::json::Array results;
                if (!canonicalProgramValueIds(*nodeOperands, DuplicateProgramValuePolicy::CollapseOperandUses, operands,
                                              error) ||
                    !canonicalProgramValueIds(*nodeResults, DuplicateProgramValuePolicy::Reject, results, error))
                    return false;
                canonicalNodes.emplace_back(llvm::json::Object{{"id", node->getInteger("id").value_or(0)},
                                                               {"name", node->getString("name").value_or("").str()},
                                                               {"stage", requestId.str()},
                                                               {"operands", std::move(operands)},
                                                               {"results", std::move(results)},
                                                               {"bindings", graphicsPlan.endpointBindings.take()},
                                                               {"accesses", graphicsPlan.accesses.take()},
                                                               {"operation", std::move(operation)}});
                continue;
            }

            const auto computeModule = compiled.modules.find("compute");
            if (computeModule == compiled.modules.end()) {
                error = "canonical compute stage has no compute module";
                return false;
            }
            const llvm::json::Object &compiledEntry = computeModule->second.entry;
            int64_t nextSlot = 0;
            if (!prepareCanonicalComputeInterface(compiledEntry, rawValues, boundValues, nextSlot, error))
                return false;
            ProgramComputeEndpointPlan computePlan;
            if (!buildCanonicalComputeEndpoints(compiledEntry, rawValues, storages, boundValues, resources, nextSlot,
                                                computePlan, error) ||
                !applyProgramStorageUsageRequirements(storages, computePlan.storageUsageRequirements, error))
                return false;
            llvm::json::Object stageContract;
            if (!buildCanonicalComputeStageContract(compiledEntry, compiledReflection, computePlan.endpoints.take(),
                                                    computePlan.metadataCarriers, stageContract, error))
                return false;
            const std::string contractHash = canonicalJsonSha256(llvm::json::Value(copyJsonObject(stageContract)));
            plan.stageContracts[requestId] = std::move(stageContract);
            if (!computePlan.implementationEndpoints.empty() || !compiled.targetImplementation.metadata.empty() ||
                !computePlan.metadataCarriers.empty())
                plan.targetImplementations[requestId] = programTargetImplementation(
                    compiled, computePlan.implementationEndpoints.take(), computePlan.metadataCarriers);
            plan.stages[requestId] = llvm::json::Object{{"operation", "compute"}, {"contract_hash", contractHash}};
            llvm::json::Object operation{{"tag", "compute"}, {"workgroups", copyJsonArray(*workgroups)}};
            if (std::optional<int64_t> counts = node->getInteger("workgroup_counts")) {
                std::optional<int64_t> access =
                    countsAccess(*counts, resources, computePlan.accesses.json(), node->getString("name"), error);
                if (!access)
                    return false;
                operation["workgroup_counts"] = *access;
            }
            llvm::json::Array operands;
            llvm::json::Array results;
            if (!canonicalComputeClosure(rawValues, storages, computePlan.endpointBindings.json(),
                                         computePlan.accesses.json(), *workgroups, operands, results, error))
                return false;
            canonicalNodes.emplace_back(llvm::json::Object{{"id", node->getInteger("id").value_or(0)},
                                                           {"name", node->getString("name").value_or("").str()},
                                                           {"stage", requestId.str()},
                                                           {"operands", std::move(operands)},
                                                           {"results", std::move(results)},
                                                           {"bindings", computePlan.endpointBindings.take()},
                                                           {"accesses", computePlan.accesses.take()},
                                                           {"operation", std::move(operation)}});
        }
    }
    return true;
}

} // namespace vernon::compiler
