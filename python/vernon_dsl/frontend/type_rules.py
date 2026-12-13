"""Single authoritative type taxonomy and legality rules for VernonDSL.

Enforces the four disjoint tiers defined in `specs/language/unified_contract.md` §1:
  1. PURE_SSA        -- Scalars, @vd.enum (IntEnum i32), Tensor/Vector/Matrix[SSA, shape],
                        Tuple[SSA, ...], Pure-SSA @vd.struct (GPU + Host portable)
  2. GPU_PARAMS      -- @vd.params (GPU kernel/pipeline entry parameter bundles)
  3. DEVICE_STORAGE  -- TensorView[SSA, shape, access], workgroup_storage[SSA, shape]
     DEVICE_RESOURCE -- Texture*, Sampler
  4. HOST_VALUE      -- @vd.handle, Host-only @vd.struct (immutable C-ABI value holding handles/Optional)
     HOST_RUNTIME    -- TensorStorage[SSA, shape], list, dict, str, Optional, @vd.host class (mutable places)
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from enum import Enum

from .model import ConcreteType

StructFieldLookup = Callable[[str], tuple[ConcreteType, ...]]

DEVICE_STORAGE_KINDS = frozenset({"tensor_view", "tensor_view_abi", "tensor_storage"})
DEVICE_RESOURCE_KINDS = frozenset({"texture", "sampler"})
DEVICE_ONLY_KINDS = DEVICE_STORAGE_KINDS | DEVICE_RESOURCE_KINDS
HOST_OWNED_KINDS = frozenset({"str", "list", "dict", "storage"})


class TypeTier(Enum):
    PURE_SSA = "pure_ssa"
    DEVICE_STORAGE = "device_storage"
    DEVICE_RESOURCE = "device_resource"
    HOST_VALUE = "host_value"
    HOST_RUNTIME = "host_runtime"


def is_pure_ssa_value(
    value_type: ConcreteType,
    struct_fields: StructFieldLookup | None = None,
    *,
    host_only_structs: Collection[str] = (),
    allow_f16: bool = True,
    _active: frozenset[str] = frozenset(),
) -> bool:
    """Return whether `value_type` is a Pure SSA Value (compile-time fixed size, GPU+Host portable).

    Pure SSA Values are recursively closed under:
      - Scalars (f16 gated by `allow_f16`)
      - @vd.enum (C-style IntEnum, fixed i32)
      - Tensor/Vector/Matrix[SSA, static_shape]
      - Tuple[SSA, ...]
      - @vd.struct whose fields are all recursively Pure SSA Values (not in `host_only_structs`)

    Handles, Optional, Host-only @vd.struct (holding handles or Optional), mutable @vd.host classes,
    str, list, dict, TensorStorage, TensorView, Texture, and Sampler are NEVER Pure SSA Values.
    """
    if value_type.kind == "scalar":
        return allow_f16 or value_type.name != "f16"
    if value_type.kind == "enum":
        return True
    if value_type.kind == "tensor":
        element = value_type.arguments[0] if value_type.arguments else None
        return isinstance(element, ConcreteType) and is_pure_ssa_value(
            element,
            struct_fields,
            host_only_structs=host_only_structs,
            allow_f16=allow_f16,
            _active=_active,
        )
    if value_type.kind == "tuple":
        return all(
            isinstance(item, ConcreteType)
            and is_pure_ssa_value(
                item,
                struct_fields,
                host_only_structs=host_only_structs,
                allow_f16=allow_f16,
                _active=_active,
            )
            for item in value_type.arguments
        )
    if value_type.kind == "struct":
        if value_type.name in host_only_structs:
            return False
        if value_type.name in _active:
            return False
        if struct_fields is None:
            return True
        next_active = _active | {value_type.name}
        return all(
            is_pure_ssa_value(
                field,
                struct_fields,
                host_only_structs=host_only_structs,
                allow_f16=allow_f16,
                _active=next_active,
            )
            for field in struct_fields(value_type.name)
        )
    return False


def is_host_value(
    value_type: ConcreteType,
    struct_fields: StructFieldLookup | None = None,
    *,
    place_structs: Collection[str] = (),
    _active: frozenset[str] = frozenset(),
) -> bool:
    """Return whether `value_type` is a valid Host Value (immutable, copyable, non-memory-owning).

    Host Values comprise:
      - All Pure SSA Values (except f16), including Tensor[SSA, shape] with Struct/Tuple/Enum elements
      - @vd.handle (opaque 64-bit native handle)
      - @vd.struct (not in `place_structs`) whose fields are all recursively Host Values or Optional[Host Value]
      - Tuple of Host Values

    Note: `Tensor[T, shape]` still requires `T` to be a Pure SSA Value — handles, Host-only @vd.struct,
    Optional, and mutable @vd.host classes are NEVER valid Tensor elements.
    """
    if value_type.kind in DEVICE_ONLY_KINDS or value_type.kind in HOST_OWNED_KINDS:
        return False
    if value_type.kind == "scalar":
        return value_type.name != "f16"
    if value_type.kind in {"handle", "enum"}:
        return True
    if value_type.kind == "variant":
        return value_type.name not in place_structs
    if value_type.kind == "tensor":
        element = value_type.arguments[0] if value_type.arguments else None
        return isinstance(element, ConcreteType) and is_pure_ssa_value(
            element,
            struct_fields,
            host_only_structs=place_structs,
            allow_f16=False,
            _active=_active,
        )
    if value_type.kind == "tuple":
        return all(
            isinstance(item, ConcreteType)
            and is_host_value(
                item,
                struct_fields,
                place_structs=place_structs,
                _active=_active,
            )
            for item in value_type.arguments
        )
    if value_type.kind == "struct":
        if value_type.name in place_structs or value_type.name in _active:
            return False
        if struct_fields is None:
            return True
        next_active = _active | {value_type.name}
        for field in struct_fields(value_type.name):
            if field.kind == "optional":
                inner = field.arguments[0] if field.arguments else None
                if not isinstance(inner, ConcreteType) or not is_host_value(
                    inner,
                    struct_fields,
                    place_structs=place_structs,
                    _active=next_active,
                ):
                    return False
                continue
            if not is_host_value(
                field,
                struct_fields,
                place_structs=place_structs,
                _active=next_active,
            ):
                return False
        return True
    return False


def is_struct_field(
    value_type: ConcreteType,
    struct_fields: StructFieldLookup | None = None,
    *,
    place_structs: Collection[str] = (),
) -> bool:
    """Return whether `value_type` is legal as a field of an immutable `@vd.struct`."""
    if value_type.kind == "optional":
        inner = value_type.arguments[0] if value_type.arguments else None
        return isinstance(inner, ConcreteType) and is_host_value(
            inner,
            struct_fields,
            place_structs=place_structs,
        )
    return is_host_value(
        value_type,
        struct_fields,
        place_structs=place_structs,
    )


def classify_type_tier(
    value_type: ConcreteType,
    struct_fields: StructFieldLookup | None = None,
    *,
    place_structs: Collection[str] = (),
) -> TypeTier:
    """Classify a `ConcreteType` into its unified contract tier."""
    if value_type.kind in DEVICE_STORAGE_KINDS:
        return TypeTier.DEVICE_STORAGE
    if value_type.kind in DEVICE_RESOURCE_KINDS:
        return TypeTier.DEVICE_RESOURCE
    if value_type.kind in HOST_OWNED_KINDS or value_type.kind in {"optional", "none", "host_error"}:
        return TypeTier.HOST_RUNTIME
    if value_type.kind == "handle":
        return TypeTier.HOST_VALUE
    if value_type.kind == "variant":
        if value_type.name in place_structs:
            return TypeTier.HOST_RUNTIME
        return TypeTier.HOST_VALUE
    if value_type.kind == "struct":
        if value_type.name in place_structs:
            return TypeTier.HOST_RUNTIME
        if not is_pure_ssa_value(value_type, struct_fields, host_only_structs=place_structs):
            return TypeTier.HOST_VALUE
        return TypeTier.PURE_SSA
    return TypeTier.PURE_SSA


__all__ = [
    "DEVICE_ONLY_KINDS",
    "DEVICE_RESOURCE_KINDS",
    "DEVICE_STORAGE_KINDS",
    "HOST_OWNED_KINDS",
    "StructFieldLookup",
    "TypeTier",
    "classify_type_tier",
    "is_host_value",
    "is_pure_ssa_value",
    "is_struct_field",
]
