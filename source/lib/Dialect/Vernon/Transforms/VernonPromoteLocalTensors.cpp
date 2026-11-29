#include "mlir/Dialect/Vernon/Transforms/VernonPromoteLocalTensors.h"

#include "VernonTensorElementAccess.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vernon/IR/Vernon.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::vernon {
namespace {

bool isPromotableType(Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape() && tensor.getElementType().isIntOrFloat() &&
           tensor.getNumElements() > kNativeVectorElementLimit;
}

class ValueUnion {
public:
    Value find(Value value) {
        auto found = parents.try_emplace(value, value).first;
        if (found->second == value)
            return value;
        Value root = find(found->second);
        parents[value] = root;
        return root;
    }

    void join(Value first, Value second) {
        Value a = find(first);
        Value b = find(second);
        if (a != b)
            parents[a] = b;
    }

private:
    llvm::DenseMap<Value, Value> parents;
};

bool isTensor(Value value) { return isa<RankedTensorType>(value.getType()); }

/// Joins the values one Tensor position of structured control flow carries, so a web follows a Value through loops
/// and branches.
void linkStructuredValues(Operation *operation, ValueUnion &webs) {
    if (auto insert = dyn_cast<tensor::InsertOp>(operation)) {
        webs.join(insert.getDest(), insert.getResult());
        return;
    }
    if (auto loop = dyn_cast<scf::ForOp>(operation)) {
        auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
        for (auto [index, init] : llvm::enumerate(loop.getInitArgs())) {
            if (!isTensor(init))
                continue;
            webs.join(init, loop.getRegionIterArgs()[index]);
            webs.join(init, yield.getOperand(index));
            webs.join(init, loop.getResult(index));
        }
        return;
    }
    if (auto branch = dyn_cast<scf::IfOp>(operation)) {
        for (auto [index, result] : llvm::enumerate(branch.getResults())) {
            if (!isTensor(result))
                continue;
            webs.join(result, branch.thenYield().getOperand(index));
            if (!branch.getElseRegion().empty())
                webs.join(result, branch.elseYield().getOperand(index));
        }
        return;
    }
    if (auto loop = dyn_cast<scf::WhileOp>(operation)) {
        scf::ConditionOp condition = loop.getConditionOp();
        scf::YieldOp yield = loop.getYieldOp();
        for (auto [index, init] : llvm::enumerate(loop.getInits())) {
            if (!isTensor(init))
                continue;
            webs.join(init, loop.getBeforeArguments()[index]);
            webs.join(init, yield.getOperand(index));
        }
        for (auto [index, forwarded] : llvm::enumerate(condition.getArgs())) {
            if (!isTensor(forwarded))
                continue;
            webs.join(forwarded, loop.getAfterArguments()[index]);
            webs.join(forwarded, loop.getResult(index));
        }
    }
}

/// Whether `operation` defines or receives `value` as one of the positions `linkStructuredValues` joins.
bool isLinkedDefinition(Value value) {
    if (auto result = dyn_cast<OpResult>(value))
        return isa<tensor::InsertOp, scf::ForOp, scf::IfOp, scf::WhileOp>(result.getOwner());
    auto argument = cast<BlockArgument>(value);
    Operation *owner = argument.getOwner()->getParentOp();
    if (isa<scf::ForOp>(owner))
        return argument.getArgNumber() > 0;
    return isa<scf::WhileOp>(owner);
}

enum class UseKind { Read, Insert, Loop, Structural, Escape };

UseKind classifyUse(OpOperand &use) {
    Operation *owner = use.getOwner();
    if (auto insert = dyn_cast<tensor::InsertOp>(owner))
        return use.getOperandNumber() == insert.getDestMutable().getOperandNumber() ? UseKind::Insert : UseKind::Escape;
    if (isa<tensor::ExtractOp>(owner))
        return UseKind::Read;
    if (isa<scf::ForOp>(owner))
        return use.getOperandNumber() >= 3 ? UseKind::Loop : UseKind::Escape;
    if (isa<scf::WhileOp>(owner))
        return UseKind::Loop;
    if (isa<scf::ConditionOp>(owner))
        return UseKind::Structural;
    if (isa<scf::YieldOp>(owner) && isa<scf::ForOp, scf::IfOp, scf::WhileOp>(owner->getParentOp()))
        return UseKind::Structural;
    return UseKind::Escape;
}

/// Whether `use` runs before `clobber` in every execution reaching both, or never in the same one. Operations in the
/// two branches of one `scf.if` are exclusive; an operation enclosing the clobber runs around it.
bool runsBefore(Operation *use, Operation *clobber) {
    for (Operation *ancestor = clobber; ancestor; ancestor = ancestor->getParentOp()) {
        Block *block = ancestor->getBlock();
        if (!block)
            return false;
        Operation *useAncestor = block->findAncestorOpInBlock(*use);
        if (!useAncestor)
            continue;
        if (useAncestor != ancestor)
            return useAncestor->isBeforeInBlock(ancestor);
        if (ancestor == clobber || useAncestor == use)
            return false;
        return isa<scf::IfOp>(ancestor);
    }
    return false;
}

/// Whether `clobber` runs at most once per definition of `value`: only branches lie between them, no loop.
bool runsOncePerDefinition(Operation *clobber, Value value) {
    Region *definition = value.getParentRegion();
    for (Operation *operation = clobber; operation->getParentRegion() != definition;) {
        Operation *parent = operation->getParentOp();
        if (!parent || !isa<scf::IfOp>(parent))
            return false;
        operation = parent;
    }
    return true;
}

bool hasDynamicIndex(RankedTensorType type, ValueRange indices) {
    return !constantLinearIndex(type.getShape(), indices).has_value();
}

struct Web {
    SmallVector<Value> members;
};

/// Elements per vector of a SPIR-V private array. Apple's shader compiler drops stores to a dynamically indexed
/// Function array of scalars once it fully unrolls the loops around them, and keeps those of an array of vectors.
constexpr int64_t kSpirvLanes = 4;

class PrivateArray {
public:
    PrivateArray(FunctionOpInterface function, RankedTensorType type, bool useSpirv) : type(type), useSpirv(useSpirv) {
        Location location = function.getLoc();
        OpBuilder builder = OpBuilder::atBlockBegin(&function.getFunctionBody().front());
        const auto count = static_cast<unsigned>(type.getNumElements());
        if (useSpirv) {
            auto lanes = VectorType::get({kSpirvLanes}, type.getElementType());
            auto array = spirv::ArrayType::get(lanes, static_cast<unsigned>((count + kSpirvLanes - 1) / kSpirvLanes));
            storage = spirv::VariableOp::create(builder, location,
                                                spirv::PointerType::get(array, spirv::StorageClass::Function),
                                                spirv::StorageClass::Function, /*initializer=*/nullptr)
                          ->getResult(0);
        } else {
            arrayType = LLVM::LLVMArrayType::get(type.getElementType(), count);
            Value one = LLVM::ConstantOp::create(builder, location, builder.getI64Type(), builder.getI64IntegerAttr(1));
            storage = LLVM::AllocaOp::create(builder, location, LLVM::LLVMPointerType::get(builder.getContext()),
                                             arrayType, one)
                          .getResult();
        }
    }

    /// The operation defining the array, after which initialization in the entry block must go.
    Operation *allocation() const { return storage.getDefiningOp(); }

    Value load(OpBuilder &builder, Location location, Value linear) const {
        Value element = pointer(builder, location, linear);
        if (useSpirv)
            return spirv::LoadOp::create(builder, location, element)->getResult(0);
        return LLVM::LoadOp::create(builder, location, type.getElementType(), element).getResult();
    }

    Value load(OpBuilder &builder, Location location, int64_t linear) const {
        return load(builder, location, arith::ConstantIndexOp::create(builder, location, linear));
    }

    void store(OpBuilder &builder, Location location, Value linear, Value value) const {
        Value element = pointer(builder, location, linear);
        if (useSpirv)
            spirv::StoreOp::create(builder, location, element, value);
        else
            LLVM::StoreOp::create(builder, location, value, element);
    }

    void store(OpBuilder &builder, Location location, int64_t linear, Value value) const {
        store(builder, location, arith::ConstantIndexOp::create(builder, location, linear), value);
    }

    /// The register value of the whole array, for an op that consumes the Tensor as one Value.
    Value materialize(OpBuilder &builder, Location location) const {
        SmallVector<Value> elements;
        for (int64_t index = 0; index < type.getNumElements(); ++index)
            elements.push_back(load(builder, location, index));
        return tensor::FromElementsOp::create(builder, location, type, elements);
    }

private:
    Value pointer(OpBuilder &builder, Location location, Value linear) const {
        if (useSpirv) {
            Value lanes = arith::ConstantIndexOp::create(builder, location, kSpirvLanes);
            Value vector = arith::DivUIOp::create(builder, location, linear, lanes);
            Value lane = arith::RemUIOp::create(builder, location, linear, lanes);
            Value indices[] = {arith::IndexCastOp::create(builder, location, builder.getI32Type(), vector),
                               arith::IndexCastOp::create(builder, location, builder.getI32Type(), lane)};
            return spirv::AccessChainOp::create(builder, location, storage, ValueRange(indices))->getResult(0);
        }
        Value index = arith::IndexCastOp::create(builder, location, builder.getI64Type(), linear);
        return LLVM::GEPOp::create(builder, location, LLVM::LLVMPointerType::get(builder.getContext()), arrayType,
                                   storage, ArrayRef<LLVM::GEPArg>{0, index})
            .getResult();
    }

    RankedTensorType type;
    bool useSpirv;
    Type arrayType;
    Value storage;
};

/// The array slot `indices` select, element 0 when an axis is out of range, and whether every axis is in range, as
/// `index` and `i1` values. A signed index was already wrapped by the frontend, so a negative one compares above every
/// extent as unsigned.
std::pair<Value, Value> boundedSlot(OpBuilder &builder, Location location, RankedTensorType type, ValueRange indices) {
    Value inBounds = arith::ConstantIntOp::create(builder, location, 1, 1);
    for (auto [extent, index] : llvm::zip_equal(type.getShape(), indices)) {
        Value limit = arith::ConstantIndexOp::create(builder, location, extent);
        Value below = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::ult, index, limit);
        inBounds = arith::AndIOp::create(builder, location, inBounds, below);
    }
    Value linear = linearTensorIndex(location, type.getShape(), indices, builder);
    Value zero = arith::ConstantIndexOp::create(builder, location, 0);
    return {arith::SelectOp::create(builder, location, inBounds, linear, zero), inBounds};
}

class FunctionPromotion {
public:
    FunctionPromotion(FunctionOpInterface function, bool useSpirv) : function(function), useSpirv(useSpirv) {}

    LogicalResult run() {
        forwardAggregateElements();
        ValueUnion webs;
        SmallVector<Value> tensors;
        function.walk([&](Operation *operation) {
            for (Region &region : operation->getRegions())
                for (Block &block : region)
                    for (BlockArgument argument : block.getArguments())
                        if (isTensor(argument))
                            tensors.push_back(argument);
            for (Value result : operation->getResults())
                if (isTensor(result))
                    tensors.push_back(result);
            linkStructuredValues(operation, webs);
        });
        llvm::MapVector<Value, Web> grouped;
        for (Value value : tensors)
            grouped[webs.find(value)].members.push_back(value);

        for (auto &entry : grouped)
            if (shouldPromote(entry.second))
                promote(entry.second);
        expandRegisterInserts();
        removeCarriedPositions();
        for (Operation *operation : deadOperations)
            operation->erase();
        for (Value placeholder : placeholders) {
            if (!placeholder.use_empty())
                return placeholder.getDefiningOp()->emitError("promoted local Tensor still has a register use");
            placeholder.getDefiningOp()->erase();
        }
        return success();
    }

private:
    /// An inlined helper returning several Values packs them in a Tuple the caller unpacks at once. Reading the
    /// element straight from its constructor keeps each Tensor in its caller's web: a `tuple_get` would be a second
    /// root and the `tuple_create` an escape, and either keeps the web out of a private array.
    void forwardAggregateElements() {
        SmallVector<Operation *> reads;
        llvm::SetVector<Operation *> constructors;
        function.walk([&](Operation *operation) {
            Operation *constructor = nullptr;
            int64_t index = 0;
            if (auto get = dyn_cast<TupleGetOp>(operation)) {
                constructor = get.getInput().getDefiningOp<TupleCreateOp>();
                index = static_cast<int64_t>(get.getIndex());
            } else if (auto get = dyn_cast<StructGetOp>(operation)) {
                constructor = get.getInput().getDefiningOp<StructCreateOp>();
                index = static_cast<int64_t>(get.getIndex());
            }
            if (!constructor || index < 0 || index >= static_cast<int64_t>(constructor->getNumOperands()))
                return;
            Value element = constructor->getOperand(static_cast<unsigned>(index));
            if (element.getType() != operation->getResult(0).getType())
                return;
            operation->getResult(0).replaceAllUsesWith(element);
            reads.push_back(operation);
            constructors.insert(constructor);
        });
        for (Operation *read : reads)
            read->erase();
        // A nested constructor is used by the enclosing one, which the walk visits later.
        for (Operation *constructor : llvm::reverse(constructors))
            if (constructor->use_empty())
                constructor->erase();
    }

    bool shouldPromote(const Web &web) {
        auto type = cast<RankedTensorType>(web.members.front().getType());
        if (!isPromotableType(type))
            return false;
        bool dynamic = false;
        unsigned roots = 0;
        for (Value member : web.members) {
            if (!isLinkedDefinition(member))
                ++roots;
            for (OpOperand &use : member.getUses()) {
                Operation *owner = use.getOwner();
                if (auto read = dyn_cast<tensor::ExtractOp>(owner))
                    dynamic |= hasDynamicIndex(type, read.getIndices());
                else if (auto insert = dyn_cast<tensor::InsertOp>(owner))
                    dynamic |= hasDynamicIndex(type, insert.getIndices());
            }
        }
        if (!dynamic || roots != 1)
            return false;
        for (Value member : web.members) {
            for (OpOperand &clobberUse : member.getUses()) {
                const UseKind kind = classifyUse(clobberUse);
                if (kind != UseKind::Insert && kind != UseKind::Loop)
                    continue;
                Operation *clobber = clobberUse.getOwner();
                if (!runsOncePerDefinition(clobber, member))
                    return false;
                for (OpOperand &use : member.getUses())
                    if (&use != &clobberUse && !runsBefore(use.getOwner(), clobber))
                        return false;
            }
        }
        return true;
    }

    void promote(const Web &web) {
        auto type = cast<RankedTensorType>(web.members.front().getType());
        PrivateArray array(function, type, useSpirv);
        OpBuilder builder(function.getContext());
        builder.setInsertionPointToStart(&function.getFunctionBody().front());
        Value placeholder = tensor::EmptyOp::create(builder, function.getLoc(), type.getShape(), type.getElementType());
        placeholders.push_back(placeholder);

        llvm::SmallPtrSet<Operation *, 16> initialization;
        for (Value member : web.members) {
            if (!isLinkedDefinition(member))
                initialize(array, member, initialization);
        }
        for (Value member : web.members) {
            for (OpOperand &use : llvm::make_early_inc_range(member.getUses())) {
                Operation *owner = use.getOwner();
                if (initialization.contains(owner))
                    continue;
                builder.setInsertionPoint(owner);
                switch (classifyUse(use)) {
                case UseKind::Read: {
                    auto read = cast<tensor::ExtractOp>(owner);
                    read.getResult().replaceAllUsesWith(readElement(builder, array, type, read));
                    deadOperations.insert(read);
                    break;
                }
                case UseKind::Insert: {
                    auto insert = cast<tensor::InsertOp>(owner);
                    writeElement(builder, array, type, insert);
                    deadOperations.insert(insert);
                    break;
                }
                case UseKind::Escape:
                    use.set(array.materialize(builder, owner->getLoc()));
                    break;
                case UseKind::Loop:
                case UseKind::Structural:
                    break;
                }
            }
        }
        for (Value member : web.members)
            member.replaceUsesWithIf(placeholder,
                                     [&](OpOperand &use) { return !initialization.contains(use.getOwner()); });
        for (Value member : web.members)
            if (Operation *root = member.getDefiningOp(); root && !isLinkedDefinition(member))
                if (isMemoryEffectFree(root) || isConstruct(root))
                    deadRoots.push_back(root);
    }

    static bool isConstruct(Operation *operation) {
        auto intrinsic = dyn_cast<IntrinsicOp>(operation);
        return intrinsic && intrinsic.getName() == "construct";
    }

    void initialize(const PrivateArray &array, Value root, llvm::SmallPtrSetImpl<Operation *> &initialization) {
        auto type = cast<RankedTensorType>(root.getType());
        OpBuilder builder(function.getContext());
        Operation *definition = root.getDefiningOp();
        Block *owner = definition ? nullptr : cast<BlockArgument>(root).getOwner();
        if (definition)
            builder.setInsertionPointAfter(definition);
        else if (owner == array.allocation()->getBlock())
            builder.setInsertionPointAfter(array.allocation());
        else
            builder.setInsertionPointToStart(owner);
        Location location = root.getLoc();
        if (definition && (isConstruct(definition) || isa<tensor::FromElementsOp>(definition)) &&
            definition->getNumOperands() == static_cast<unsigned>(type.getNumElements())) {
            for (auto [index, element] : llvm::enumerate(definition->getOperands()))
                array.store(builder, location, static_cast<int64_t>(index), element);
            return;
        }
        if (auto constant = definition ? dyn_cast<arith::ConstantOp>(definition) : arith::ConstantOp{}) {
            if (auto elements = dyn_cast<DenseElementsAttr>(constant.getValue())) {
                for (auto [index, element] : llvm::enumerate(elements.getValues<Attribute>())) {
                    Value scalar = arith::ConstantOp::create(builder, location, cast<TypedAttr>(element));
                    array.store(builder, location, static_cast<int64_t>(index), scalar);
                }
                return;
            }
        }
        for (const SmallVector<int64_t> &coordinate : enumerateCoordinates(type.getShape())) {
            SmallVector<Value> indices;
            for (int64_t index : coordinate)
                indices.push_back(arith::ConstantIndexOp::create(builder, location, index));
            auto element = tensor::ExtractOp::create(builder, location, root, indices);
            initialization.insert(element);
            array.store(builder, location, linearOf(type.getShape(), coordinate), element);
        }
    }

    static Value readElement(OpBuilder &builder, const PrivateArray &array, RankedTensorType type,
                             tensor::ExtractOp read) {
        Location location = read.getLoc();
        if (std::optional<int64_t> linear = constantLinearIndex(type.getShape(), read.getIndices()))
            return array.load(builder, location, *linear);
        return array.load(builder, location, boundedSlot(builder, location, type, read.getIndices()).first);
    }

    static void writeElement(OpBuilder &builder, const PrivateArray &array, RankedTensorType type,
                             tensor::InsertOp insert) {
        Location location = insert.getLoc();
        if (std::optional<int64_t> linear = constantLinearIndex(type.getShape(), insert.getIndices())) {
            array.store(builder, location, *linear, insert.getScalar());
            return;
        }
        auto [slot, inBounds] = boundedSlot(builder, location, type, insert.getIndices());
        Value old = array.load(builder, location, slot);
        Value value = arith::SelectOp::create(builder, location, inBounds, insert.getScalar(), old);
        array.store(builder, location, slot, value);
    }

    /// An unpromoted update rebuilds the register Tensor: each element is the old one unless the index selects it.
    void expandRegisterInserts() {
        SmallVector<tensor::InsertOp> inserts;
        function.walk([&](tensor::InsertOp insert) {
            if (!deadOperations.contains(insert))
                inserts.push_back(insert);
        });
        for (tensor::InsertOp insert : inserts) {
            auto type = cast<RankedTensorType>(insert.getType());
            OpBuilder builder(insert);
            Location location = insert.getLoc();
            std::optional<int64_t> linear = constantLinearIndex(type.getShape(), insert.getIndices());
            SmallVector<Value> elements;
            for (const SmallVector<int64_t> &coordinate : enumerateCoordinates(type.getShape())) {
                SmallVector<Value> indices;
                for (int64_t index : coordinate)
                    indices.push_back(arith::ConstantIndexOp::create(builder, location, index));
                Value old = tensor::ExtractOp::create(builder, location, insert.getDest(), indices);
                if (linear) {
                    elements.push_back(linearOf(type.getShape(), coordinate) == *linear ? insert.getScalar() : old);
                    continue;
                }
                Value selected = arith::ConstantIntOp::create(builder, location, 1, 1);
                for (auto [actual, expected] : llvm::zip_equal(insert.getIndices(), indices)) {
                    Value equal = arith::CmpIOp::create(builder, location, arith::CmpIPredicate::eq, actual, expected);
                    selected = arith::AndIOp::create(builder, location, selected, equal);
                }
                elements.push_back(arith::SelectOp::create(builder, location, selected, insert.getScalar(), old));
            }
            Value rebuilt = tensor::FromElementsOp::create(builder, location, type, elements);
            insert.getResult().replaceAllUsesWith(rebuilt);
            insert.erase();
        }
    }

    bool isPlaceholder(Value value) const { return llvm::is_contained(placeholders, value); }

    /// Rebuilds `operation` with `operands` and `results`, moving its regions, its properties and attributes.
    static Operation *rebuild(Operation *operation, ValueRange operands, TypeRange results) {
        OpBuilder builder(operation);
        OperationState state(operation->getLoc(), operation->getName());
        state.addOperands(operands);
        state.addTypes(results);
        state.propertiesAttr = operation->getPropertiesAsAttribute();
        state.addAttributes(llvm::to_vector(operation->getDiscardableAttrs()));
        for (Region &region : operation->getRegions())
            state.addRegion()->takeBody(region);
        return builder.create(state);
    }

    static void eraseOperands(Operation *operation, ArrayRef<unsigned> positions, unsigned offset = 0) {
        for (unsigned position : llvm::reverse(positions))
            operation->eraseOperand(position + offset);
    }

    static void eraseArguments(Block &block, ArrayRef<unsigned> positions, unsigned offset = 0) {
        for (unsigned position : llvm::reverse(positions))
            block.eraseArgument(position + offset);
    }

    static void replaceKeptResults(Operation *original, Operation *rebuilt, ArrayRef<unsigned> dropped) {
        unsigned next = 0;
        for (auto [index, result] : llvm::enumerate(original->getResults())) {
            if (llvm::is_contained(dropped, static_cast<unsigned>(index)))
                continue;
            result.replaceAllUsesWith(rebuilt->getResult(next++));
        }
        original->erase();
    }

    /// Drops the Tensor positions of promoted webs from structured control flow. Their region arguments and results
    /// have no uses left, and their yields pass the web's placeholder.
    void removeCarriedPositions() {
        SmallVector<Operation *> carriers;
        function.walk([&](Operation *operation) {
            if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(operation))
                carriers.push_back(operation);
        });
        for (Operation *operation : carriers) {
            if (auto loop = dyn_cast<scf::ForOp>(operation)) {
                SmallVector<unsigned> dropped;
                SmallVector<Value> operands = {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()};
                SmallVector<Type> results;
                for (auto [index, init] : llvm::enumerate(loop.getInitArgs())) {
                    if (isPlaceholder(init)) {
                        dropped.push_back(static_cast<unsigned>(index));
                        continue;
                    }
                    operands.push_back(init);
                    results.push_back(init.getType());
                }
                if (dropped.empty())
                    continue;
                eraseOperands(loop.getBody()->getTerminator(), dropped);
                eraseArguments(*loop.getBody(), dropped, 1);
                replaceKeptResults(loop, rebuild(loop, operands, results), dropped);
            } else if (auto branch = dyn_cast<scf::IfOp>(operation)) {
                SmallVector<unsigned> dropped;
                SmallVector<Type> results;
                for (auto [index, result] : llvm::enumerate(branch.getResults())) {
                    if (isPlaceholder(branch.thenYield().getOperand(index))) {
                        dropped.push_back(static_cast<unsigned>(index));
                        continue;
                    }
                    results.push_back(result.getType());
                }
                if (dropped.empty())
                    continue;
                eraseOperands(branch.thenYield(), dropped);
                if (!branch.getElseRegion().empty())
                    eraseOperands(branch.elseYield(), dropped);
                replaceKeptResults(branch, rebuild(branch, branch->getOperands(), results), dropped);
            } else if (auto loop = dyn_cast<scf::WhileOp>(operation)) {
                SmallVector<unsigned> droppedBefore;
                SmallVector<Value> operands;
                for (auto [index, init] : llvm::enumerate(loop.getInits())) {
                    if (isPlaceholder(init))
                        droppedBefore.push_back(static_cast<unsigned>(index));
                    else
                        operands.push_back(init);
                }
                SmallVector<unsigned> droppedAfter;
                SmallVector<Type> results;
                for (auto [index, forwarded] : llvm::enumerate(loop.getConditionOp().getArgs())) {
                    if (isPlaceholder(forwarded))
                        droppedAfter.push_back(static_cast<unsigned>(index));
                    else
                        results.push_back(forwarded.getType());
                }
                if (droppedBefore.empty() && droppedAfter.empty())
                    continue;
                eraseOperands(loop.getYieldOp(), droppedBefore);
                eraseArguments(loop.getBefore().front(), droppedBefore);
                eraseOperands(loop.getConditionOp(), droppedAfter, 1);
                eraseArguments(loop.getAfter().front(), droppedAfter);
                replaceKeptResults(loop, rebuild(loop, operands, results), droppedAfter);
            }
        }
        for (Operation *root : deadRoots)
            if (root->use_empty())
                deadOperations.insert(root);
    }

    static SmallVector<SmallVector<int64_t>> enumerateCoordinates(ArrayRef<int64_t> shape) {
        SmallVector<SmallVector<int64_t>> coordinates = {{}};
        for (int64_t extent : shape) {
            SmallVector<SmallVector<int64_t>> next;
            for (const SmallVector<int64_t> &prefix : coordinates)
                for (int64_t index = 0; index < extent; ++index) {
                    next.push_back(prefix);
                    next.back().push_back(index);
                }
            coordinates = std::move(next);
        }
        return coordinates;
    }

    static int64_t linearOf(ArrayRef<int64_t> shape, ArrayRef<int64_t> coordinate) {
        int64_t linear = 0;
        for (auto [extent, index] : llvm::zip_equal(shape, coordinate))
            linear = linear * extent + index;
        return linear;
    }

    FunctionOpInterface function;
    bool useSpirv;
    SmallVector<Value> placeholders;
    SmallVector<Operation *> deadRoots;
    llvm::SetVector<Operation *> deadOperations;
};

struct VernonPromoteLocalTensorsPass final : PassWrapper<VernonPromoteLocalTensorsPass, OperationPass<>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VernonPromoteLocalTensorsPass)

    VernonPromoteLocalTensorsPass() = default;
    explicit VernonPromoteLocalTensorsPass(bool useSpirv) { this->useSpirv = useSpirv; }
    VernonPromoteLocalTensorsPass(const VernonPromoteLocalTensorsPass &other) : PassWrapper(other) {}

    StringRef getArgument() const final { return "vernon-promote-local-tensors"; }
    StringRef getDescription() const final {
        return "Hold dynamically indexed local Tensor Values in per-invocation private arrays";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<arith::ArithDialect, LLVM::LLVMDialect, scf::SCFDialect, spirv::SPIRVDialect,
                        tensor::TensorDialect>();
    }

    void runOnOperation() override {
        SmallVector<FunctionOpInterface> functions;
        getOperation()->walk([&](FunctionOpInterface function) {
            if (!function.isExternal())
                functions.push_back(function);
        });
        for (FunctionOpInterface function : functions)
            if (failed(FunctionPromotion(function, useSpirv).run()))
                return signalPassFailure();
    }

    Option<bool> useSpirv{*this, "spirv", llvm::cl::desc("Allocate Function storage class SPIR-V variables"),
                          llvm::cl::init(false)};
};

} // namespace

std::unique_ptr<Pass> createVernonPromoteLocalTensorsPass(bool useSpirv) {
    return std::make_unique<VernonPromoteLocalTensorsPass>(useSpirv);
}

void registerVernonPromoteLocalTensorsPass() { PassRegistration<VernonPromoteLocalTensorsPass>(); }

} // namespace mlir::vernon
