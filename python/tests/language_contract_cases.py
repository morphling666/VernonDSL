from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Final

from vernon_dsl.shader_contracts import (
    ATOMIC_OPERATION_NAMES,
    BUILTIN_CONTRACTS,
    GENERATED_INTERFACE_CONTRACTS,
)

DEVICE_REGIONS: Final = frozenset({"compute", "vertex", "fragment", "func"})
ENTRY_REGIONS: Final = frozenset({"compute", "vertex", "fragment"})
KNOWN_REGIONS: Final = DEVICE_REGIONS | {"host"}
KNOWN_CAPABILITIES: Final = frozenset(
    {
        "compute",
        "graphics",
        "storage_buffers",
        "device_storage_atomics",
        "f32_atomic_add",
        "f64_atomic_add",
        "texture_sampler",
        "storage_texture",
        "workgroup_memory",
        "program_vjp",
    }
)


@dataclass(frozen=True)
class MlirOracle:
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    counts: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class AcceptanceRequirements:
    compute: bool = False
    graphics: bool = False
    storage_buffers: bool = False
    storage_texture: bool = False
    device_atomics: bool = False
    f32_atomic_add: bool = False
    texture_sampler_operations: bool = False
    program_vjp: bool = False


class RuntimeOracleKind(Enum):
    FLOAT_BUFFER = "float_buffer"
    SAMPLED_PIXEL = "sampled_pixel"
    SPECIALIZATION_PIXELS = "specialization_pixels"
    TYPE_SPECIALIZATION_PIXELS = "type_specialization_pixels"
    FORMAT_SPECIALIZATION_PIXELS = "format_specialization_pixels"
    STORAGE_TEXEL = "storage_texel"
    COMPUTE_SAMPLED_TEXELS = "compute_sampled_texels"
    TEXEL_FETCH = "texel_fetch"
    STRUCTURED_VIEW = "structured_view"
    SYNCHRONIZATION = "synchronization"
    MODULE_VJP = "module_vjp"
    REUSED_STAGE = "reused_stage"
    TENSOR_VIEW_CHAIN = "tensor_view_chain"
    DYNAMIC_SHAPE_GRID = "dynamic_shape_grid"
    NO_TAPE_VJP = "no_tape_vjp"
    REDUCTION_VJP = "reduction_vjp"
    STATIC_VJP = "static_vjp"
    DYNAMIC_VJP = "dynamic_vjp"
    FAN_OUT_VJP = "fan_out_vjp"
    GRAPHICS_TRIANGLE = "graphics_triangle"
    MIXED_COMPUTE_GRAPHICS = "mixed_compute_graphics"
    SIGNED_STRIDE_VJP = "signed_stride_vjp"
    FRAGMENT_DISCARD = "fragment_discard"


class AcceptanceSuite(Enum):
    LANGUAGE_CONTRACT = "language_contract"
    SYNCHRONIZATION = "synchronization"
    MODULE_PROGRAM = "module_program"
    GPU_AUTODIFF = "gpu_autodiff"
    MODULE_GRAPHICS = "module_graphics"


@dataclass(frozen=True)
class RuntimeOracle:
    """`parameter` names the Program parameter the oracle binds: the buffer it reads back for buffer oracles, and
    the Texture whose texels it uploads for TEXEL_FETCH.
    For SPECIALIZATION_PIXELS, `specialization` names a u32 specialization and `expected` holds one
    (value, red channel) pair per cooked variant; the runtime resolves and renders each variant.
    For TYPE_SPECIALIZATION_PIXELS, `specialization` names a type specialization, `variant_values` holds
    the type identity of each cooked variant, and `expected` holds the matching red channels.
    For FORMAT_SPECIALIZATION_PIXELS, `specialization` names a format specialization, `variant_values` holds the
    color target format of each cooked variant, which the runtime renders into, and `expected` holds the matching
    red channels."""

    kind: RuntimeOracleKind
    expected: tuple[int | float, ...]
    parameter: str = "output"
    grid: tuple[int, int, int] = (1, 1, 1)
    specialization: str = ""
    variant_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind in {
            RuntimeOracleKind.TYPE_SPECIALIZATION_PIXELS,
            RuntimeOracleKind.FORMAT_SPECIALIZATION_PIXELS,
        }:
            if not self.variant_values or len(self.variant_values) != len(self.expected):
                raise ValueError(f"{self.kind.value} oracle needs one expected red channel per variant value")
        elif self.variant_values:
            raise ValueError(f"{self.kind.value} oracle does not take variant values")


@dataclass(frozen=True)
class LanguageContractAcceptance:
    id: str
    contract_ids: frozenset[str]
    asset_reference: str
    requirements: AcceptanceRequirements
    oracle: RuntimeOracle
    suite: AcceptanceSuite = AcceptanceSuite.LANGUAGE_CONTRACT


@dataclass(frozen=True)
class LanguageContractCase:
    contract_id: str
    name: str
    source_construct: str
    source: str
    valid_regions: frozenset[str]
    invalid_regions: frozenset[str]
    capabilities: frozenset[str]
    expected_diagnostic: str | None
    expected: object | None = None

    @property
    def id(self) -> str:
        return f"{self.contract_id}/{self.name}"


def _valid_type(
    contract_id: str,
    name: str,
    source: str,
    expected_mlir: str,
    *,
    regions: frozenset[str] = DEVICE_REGIONS,
    capabilities: frozenset[str] = frozenset(),
) -> LanguageContractCase:
    return LanguageContractCase(
        contract_id,
        name,
        source,
        source,
        regions,
        frozenset(),
        capabilities,
        None,
        expected_mlir,
    )


def _invalid_type(
    contract_id: str,
    name: str,
    source: str,
    diagnostic: str,
) -> LanguageContractCase:
    return LanguageContractCase(
        contract_id,
        name,
        source,
        source,
        frozenset(),
        DEVICE_REGIONS,
        frozenset(),
        diagnostic,
    )


def _invalid_source(
    contract_id: str,
    name: str,
    source_construct: str,
    source: str,
    diagnostic: str,
    *,
    valid_regions: frozenset[str] = frozenset(),
    invalid_regions: frozenset[str] = DEVICE_REGIONS,
    capabilities: frozenset[str] = frozenset(),
) -> LanguageContractCase:
    return LanguageContractCase(
        contract_id,
        name,
        source_construct,
        source,
        valid_regions,
        invalid_regions,
        capabilities,
        diagnostic,
    )


def _valid_source(
    contract_id: str,
    name: str,
    source_construct: str,
    source: str,
    *,
    valid_regions: frozenset[str],
    capabilities: frozenset[str],
    expected: object | None = None,
) -> LanguageContractCase:
    return LanguageContractCase(
        contract_id,
        name,
        source_construct,
        source,
        valid_regions,
        DEVICE_REGIONS - valid_regions,
        capabilities,
        None,
        expected,
    )


def _invalid_body(
    contract_id: str,
    name: str,
    source_construct: str,
    body: str,
    diagnostic: str,
) -> LanguageContractCase:
    return _invalid_source(
        contract_id,
        name,
        source_construct,
        "from vernon_dsl import *\n" + body,
        diagnostic,
    )


TYPE_PARSER_VALID_CASES: Final = (
    _valid_type("LANG-SCALAR-001", "f32", "f32", "f32"),
    _valid_type("LANG-SCALAR-001", "float-alias", "float", "f32"),
    _valid_type("LANG-STRUCT-001", "nominal-record", "Record", '!vernon.struct<"Record">'),
    _valid_type(
        "LANG-RESOURCE-001",
        "sampler",
        "Sampler",
        "!vernon.sampler",
        capabilities=frozenset({"texture_sampler"}),
    ),
    _valid_type("LANG-TENSOR-001", "static-tensor", "Tensor[f32, (2, 4)]", "tensor<2x4xf32>"),
    _valid_type("LANG-TENSOR-004", "vector-alias", "Vector[f16, 4]", "tensor<4xf16>"),
    _valid_type("LANG-TENSOR-004", "matrix-alias", "Matrix[f32, 3, 3]", "tensor<3x3xf32>"),
    _valid_type(
        "LANG-VIEW-001",
        "dynamic-read-view",
        "TensorView[f32, (dyn,), read]",
        '!vernon.tensor_view<f32, [-1], "read", "device">',
        regions=frozenset({"compute", "func"}),
        capabilities=frozenset({"storage_buffers"}),
    ),
    _valid_type(
        "LANG-VIEW-001",
        "mixed-shape-read-write-view",
        "TensorView[f32, (4, dyn), read_write]",
        '!vernon.tensor_view<f32, [4, -1], "read_write", "device">',
        regions=frozenset({"compute", "func"}),
        capabilities=frozenset({"storage_buffers"}),
    ),
    _valid_type(
        "LANG-RESOURCE-002",
        "sampled-cube-type",
        'Texture["cube", f32]',
        '!vernon.texture<"cube", f32, "unknown", "sampled">',
        capabilities=frozenset({"texture_sampler"}),
    ),
)

TYPE_PARSER_INVALID_CASES: Final = (
    _invalid_type("LANG-ENTRY-002", "none-outside-result", "None", "None is only valid"),
    _invalid_type("LANG-INTERFACE-001", "annotated-arity", "Annotated[f32]", "Annotated requires"),
    _invalid_type("LANG-SCALAR-001", "unknown-type", "Missing", "unknown DSL type"),
    _invalid_type("LANG-TENSOR-001", "missing-shape", "Tensor[f32]", "Tensor requires"),
    _invalid_type("LANG-TENSOR-001", "zero-shape", "Tensor[f32, 0]", "positive integer"),
    _invalid_type("LANG-TENSOR-001", "boolean-shape", "Tensor[f32, True]", "positive integer"),
    _invalid_type("LANG-TENSOR-001", "none-shape", "Tensor[f32, (None, 4)]", "positive integer"),
    _invalid_type(
        "LANG-LEGACY-001",
        "vec-constructor",
        "vec[3, f32]",
        "unknown DSL type constructor",
    ),
    _invalid_type(
        "LANG-LEGACY-001",
        "mat-constructor",
        "mat[2, 3, f64]",
        "unknown DSL type constructor",
    ),
    _invalid_type(
        "LANG-LEGACY-001",
        "vec2-constructor",
        "vec2[f32]",
        "unknown DSL type constructor",
    ),
    _invalid_type(
        "LANG-LEGACY-001",
        "mat4-constructor",
        "mat4[f32]",
        "unknown DSL type constructor",
    ),
    _invalid_type("LANG-TENSOR-004", "vector-arity", "Vector[f32, f64, 2]", "Vector requires"),
    _invalid_type(
        "LANG-TUPLE-001",
        "resource-element",
        "Tuple[Sampler]",
        "Tuple elements must be ABI-stable",
    ),
    _invalid_type(
        "LANG-TENSOR-001",
        "resource-element",
        "Tensor[Sampler, 2]",
        "Tensor element type must be an ABI-stable",
    ),
    _invalid_type(
        "LANG-STORAGE-001",
        "storage-arity",
        "TensorStorage[f32, f32]",
        "TensorStorage requires an element type",
    ),
    _invalid_type(
        "LANG-STORAGE-001",
        "resource-storage-element",
        "TensorStorage[Sampler]",
        "TensorStorage element type must be an ABI-stable",
    ),
    _invalid_type(
        "LANG-LEGACY-001",
        "buffer-constructor",
        "Buffer[f32]",
        "unknown DSL type constructor 'Buffer'",
    ),
    _invalid_type("LANG-VIEW-001", "missing-shape", "TensorView[f32, read]", "TensorView requires"),
    _invalid_type("LANG-VIEW-001", "scalar-shape", "TensorView[f32, 1, read]", "TensorView shape"),
    _invalid_type(
        "LANG-VIEW-001",
        "unknown-access",
        "TensorView[f32, (dyn,), missing]",
        "TensorView access",
    ),
    _invalid_type("LANG-RESOURCE-002", "texture-arity", "Texture[f32]", "Texture requires"),
    _invalid_type(
        "LANG-RESOURCE-002",
        "non-storage-format",
        'Texture["2d", rgba8_srgb, write]',
        "unsupported storage texture format",
    ),
    _invalid_type(
        "LANG-RESOURCE-002",
        "unsupported-dimension",
        'Texture["1d", f32]',
        "texture dimension",
    ),
    _invalid_type(
        "LANG-RESOURCE-002",
        "dynamic-dimension",
        "Texture[value(), f32]",
        "string literal or name",
    ),
    _invalid_type(
        "LANG-SCALAR-001",
        "unknown-constructor",
        "Unknown[f32]",
        "unknown DSL type constructor",
    ),
)

METADATA_VALID_CASES: Final = tuple(
    LanguageContractCase(
        "LANG-INTERFACE-001",
        name,
        source,
        source,
        ENTRY_REGIONS,
        frozenset(),
        frozenset({"graphics"}),
        None,
        expected,
    )
    for name, source, expected in (
        ("inferred-attribute", "Annotated[f32, attribute()]", ("attribute", (-1, 0))),
        ("located-attribute", "Annotated[f32, attribute(3)]", ("attribute", (3, 0))),
        (
            "divisor-attribute",
            "Annotated[f32, attribute(divisor=2)]",
            ("attribute", (-1, 2)),
        ),
        (
            "located-divisor-attribute",
            "Annotated[f32, attribute(location=3, divisor=2)]",
            ("attribute", (3, 2)),
        ),
        (
            "position-builtin",
            'Annotated[f32, builtin("position")]',
            ("builtin", ("position",)),
        ),
        ("inferred-uniform", "Annotated[f32, uniform()]", ("uniform", (-1, -1))),
        ("set-only-resource", "Annotated[Sampler, resource(set=1)]", ("resource", (1, -1))),
        ("binding-only-uniform", "Annotated[f32, uniform(binding=2)]", ("uniform", (-1, 2))),
        (
            "bound-uniform",
            "Annotated[f32, uniform(set=1, binding=2)]",
            ("uniform", (1, 2)),
        ),
        ("varying", "Annotated[f32, varying()]", ("varying", ())),
        (
            "linear-varying",
            "Annotated[f32, varying(Interpolation.LINEAR)]",
            ("varying", ("noperspective",)),
        ),
        (
            "flat-varying-keyword",
            "Annotated[f32, vd.varying(interpolation=vd.Interpolation.FLAT)]",
            ("varying", ("flat",)),
        ),
        ("default-varying-none", "Annotated[f32, varying(None)]", ("varying", ())),
        (
            "bound-resource",
            "Annotated[f32, resource(set=1, binding=2)]",
            ("resource", (1, 2)),
        ),
    )
)

METADATA_INVALID_CASES: Final = tuple(
    _invalid_type("LANG-INTERFACE-001", name, source, diagnostic)
    for name, source, diagnostic in (
        ("non-call", "Annotated[f32, marker]", "metadata must be a call"),
        ("unknown", "Annotated[f32, unknown()]", "unknown annotation metadata"),
        (
            "removed-location",
            "Annotated[f32, location(0)]",
            "unknown annotation metadata",
        ),
        (
            "removed-instance",
            "Annotated[f32, instance(location=0)]",
            "unknown annotation metadata",
        ),
        (
            "varying-arity",
            "Annotated[f32, varying(Interpolation.FLAT, Interpolation.FLAT)]",
            "wrong number",
        ),
        ("varying-literal-interpolation", "Annotated[f32, varying(1)]", "vd.Interpolation"),
        ("varying-unknown-interpolation", "Annotated[f32, varying(Interpolation.CENTROID)]", "vd.Interpolation"),
        ("varying-sampling", "Annotated[f32, varying(sampling=1)]", "accepts only interpolation"),
        (
            "negative-divisor",
            "Annotated[f32, attribute(divisor=-1)]",
            "integer or string",
        ),
        (
            "expanded-resource-options",
            "Annotated[f32, resource(**opts)]",
            r"\*\*kwargs",
        ),
        ("string-set", "Annotated[f32, uniform(set='a')]", "set and binding must be non-negative"),
        (
            "builtin-keyword",
            "Annotated[f32, builtin(value=0)]",
            "does not accept keyword",
        ),
        (
            "string-attribute-location",
            "Annotated[f32, attribute('position')]",
            "location must be non-negative",
        ),
        (
            "string-attribute-divisor",
            "Annotated[f32, attribute(0, 'instance')]",
            "divisor must be non-negative",
        ),
    )
)

BUILTIN_NAMES_BY_CONTRACT: Final = (
    ("LANG-BUILTIN-POSITION", "position"),
    ("LANG-BUILTIN-VERTEX-INDEX", "vertex_index"),
    ("LANG-BUILTIN-INSTANCE-INDEX", "instance_index"),
    ("LANG-BUILTIN-FRAG-COORD", "frag_coord"),
    ("LANG-BUILTIN-FRONT-FACING", "front_facing"),
    ("LANG-BUILTIN-GLOBAL-ID", "global_invocation_id"),
    ("LANG-BUILTIN-LOCAL-ID", "local_invocation_id"),
    ("LANG-BUILTIN-WORKGROUP-ID", "workgroup_id"),
)

BUILTIN_INVALID_CASES: Final = (
    LanguageContractCase(
        "LANG-BUILTIN-POSITION",
        "unknown-name",
        'builtin("mystery")',
        """
from vernon_dsl import *
@vertex
def main(value: Annotated[u32, builtin("mystery")]) -> Vector[f32, 4]:
    return Vector([0.0, 0.0, 0.0, 1.0])
""",
        frozenset(),
        DEVICE_REGIONS,
        frozenset({"graphics"}),
        "unknown builtin 'mystery'",
    ),
    LanguageContractCase(
        "LANG-BUILTIN-VERTEX-INDEX",
        "fragment-input",
        'builtin("vertex_index")',
        """
from vernon_dsl import *
@fragment
def main(value: Annotated[u32, builtin("vertex_index")]) -> Vector[f32, 4]:
    return Vector([0.0, 0.0, 0.0, 1.0])
""",
        frozenset({"vertex"}),
        frozenset({"compute", "fragment", "func"}),
        frozenset({"graphics"}),
        "requires a vertex input",
    ),
    LanguageContractCase(
        "LANG-BUILTIN-VERTEX-INDEX",
        "vertex-output",
        'builtin("vertex_index")',
        """
from vernon_dsl import *
@vertex
def main() -> Annotated[u32, builtin("vertex_index")]:
    return 0
""",
        frozenset({"vertex"}),
        frozenset({"compute", "fragment", "func"}),
        frozenset({"graphics"}),
        "requires a vertex input",
    ),
    LanguageContractCase(
        "LANG-BUILTIN-GLOBAL-ID",
        "wrong-type",
        'builtin("global_invocation_id")',
        """
from vernon_dsl import *
@kernel(workgroup_size=(1, 1, 1))
def main(gid: Annotated[u32, builtin("global_invocation_id")]) -> None:
    pass
""",
        frozenset({"compute"}),
        frozenset({"vertex", "fragment", "func"}),
        frozenset({"compute"}),
        r"requires type Tensor\[u32, \(3,\)\], but argument 'gid' has type u32",
    ),
    LanguageContractCase(
        "LANG-BUILTIN-POSITION",
        "missing-output",
        "vertex position output",
        """
from vernon_dsl import *
@vertex
def main() -> Vector[f32, 3]:
    return Vector([0.0, 0.0, 0.0])
""",
        frozenset({"vertex"}),
        frozenset({"compute", "fragment", "func"}),
        frozenset({"graphics"}),
        r"builtin 'position' requires type Tensor\[f32, \(4,\)\], but result has type Tensor\[f32, \(3,\)\]",
    ),
)

TEXTURE_OPERATION_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-RESOURCE-002",
        "sampled-dimension",
        'Texture["1d", f32]',
        """
from vernon_dsl import *
@fragment
def sample(image: Texture["1d", f32]) -> f32:
    return 0.0
""",
        "texture dimension must be one of",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT",
        "cube-coordinate-rank",
        "texture_sample cube coordinates",
        """
from vernon_dsl import *
@fragment
def sample(image: Texture["cube", f32], sampler: Sampler,
           uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample(image, sampler, uv)
""",
        "3-component",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-RESOURCE-002",
        "cube-storage",
        'Texture["cube", rgba32_float, write]',
        """
from vernon_dsl import *
@kernel
def bad(image: Texture["cube", rgba32_float, write]) -> None:
    pass
""",
        "storage Texture dimension",
        capabilities=frozenset({"compute", "storage_texture"}),
    ),
    _invalid_source(
        "LANG-RESOURCE-002",
        "cube-array-storage",
        'Texture["cube_array", rgba32_float, write]',
        """
from vernon_dsl import *
@kernel
def bad(image: Texture["cube_array", rgba32_float, write]) -> None:
    pass
""",
        "storage Texture dimension",
        capabilities=frozenset({"compute", "storage_texture"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT",
        "cube-array-coordinate-rank",
        "texture_sample cube_array coordinates",
        """
from vernon_dsl import *
@fragment
def sample(image: Texture["cube_array", f32], sampler: Sampler,
           direction: Vector[f32, 3]) -> Vector[f32, 4]:
    return texture_sample(image, sampler, direction)
""",
        "4-component",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-IMPLICIT",
        "vertex-without-lod",
        "texture_sample(texture, coordinates)",
        """
from vernon_dsl import *
@vertex
def main(image: Texture["2d", f32], uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample(image, uv)
""",
        "without lod",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-LOD",
        "integer-lod",
        "texture_sample(texture, coordinates, integer_lod)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32], uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample(image, uv, 1)
""",
        "floating-point scalar",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-BIAS",
        "vertex",
        "texture_sample_bias(texture, sampler, coordinates, bias)",
        """
from vernon_dsl import *
@vertex
def main(image: Texture["2d", f32], sampler: Sampler,
         uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample_bias(image, sampler, uv, -0.5)
""",
        "supported only in fragment shaders",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-BIAS",
        "implicit-sampler",
        "texture_sample_bias(texture, coordinates, bias)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32], uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample_bias(image, uv, -0.5)
""",
        "requires a sampled texture, sampler, coordinates, and bias",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-BIAS",
        "integer-bias",
        "texture_sample_bias(texture, sampler, coordinates, integer_bias)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32], sampler: Sampler,
         uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample_bias(image, sampler, uv, 1)
""",
        "floating-point scalar",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SIZE",
        "floating-lod",
        "texture_size(texture, floating_lod)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32]) -> Vector[u32, 2]:
    return texture_size(image, 1.0)
""",
        "integer scalar",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT",
        "compute-without-lod",
        "texture_sample(texture, sampler, coordinates)",
        """
from vernon_dsl import *
@kernel(workgroup_size=(1, 1, 1))
def main(image: Texture["2d", f32], sampler: Sampler,
         uv: Vector[f32, 2]) -> None:
    color = texture_sample(image, sampler, uv)
""",
        "without lod.*fragment shaders",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"compute", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT",
        "mixed-sampler-mode",
        "mixed implicit and explicit texture_sample",
        """
from vernon_dsl import *
@fragment
def main(
    image: Annotated[Texture["2d", f32], resource(set=0, binding=0)],
    sampler: Annotated[Sampler, resource(set=0, binding=1)],
    uv: Vector[f32, 2],
) -> Vector[f32, 4]:
    implicit_value = texture_sample(image, uv)
    explicit_value = texture_sample(image, sampler, uv)
    return implicit_value + explicit_value
""",
        "both implicit and explicit sampler forms",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT",
        "mixed-sampler-mode-through-helper",
        "explicit texture_sample in a helper mixed with implicit sampling in the entry",
        """
from vernon_dsl import *
@func
def filtered(image: Texture["2d", f32], sampler: Sampler, uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample(image, sampler, uv)
@fragment
def main(
    image: Annotated[Texture["2d", f32], resource(set=0, binding=0)],
    sampler: Annotated[Sampler, resource(set=0, binding=1)],
    uv: Vector[f32, 2],
) -> Vector[f32, 4]:
    implicit_value = texture_sample(image, uv)
    return implicit_value + filtered(image, sampler, uv)
""",
        "texture parameter 'image' cannot be sampled through both implicit and explicit sampler forms",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-FETCH",
        "cube-fetch",
        "texture_load(cube_texture, coordinates)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["cube", f32], texel: Vector[i32, 3]) -> Vector[f32, 4]:
    return texture_load(image, texel)
""",
        "texture_load cannot address texels of a cube texture",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-FETCH",
        "floating-coordinates",
        "texture_load(texture, floating_coordinates)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", u32], uv: Vector[f32, 2]) -> u32:
    return texture_load(image, uv)[0]
""",
        "coordinates for a 2d texture must be a 2-component integer vector",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-FETCH",
        "compute-fetch",
        "texture_load(sampled_texture, coordinates) in compute",
        """
from vernon_dsl import *
@kernel(workgroup_size=(1, 1, 1))
def main(image: Texture["2d", u32], output: TensorView[u32, (1,), write]) -> None:
    output[0] = texture_load(image, Vector([0, 0]))[0]
""",
        "texture_load from a sampled texture is supported only in graphics stages",
        valid_regions=frozenset({"vertex", "fragment"}),
        invalid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-FETCH",
        "integer-sample",
        "texture_sample(integer_texture, coordinates)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", u32], uv: Vector[f32, 2]) -> Vector[u32, 4]:
    return texture_sample(image, uv)
""",
        "integer textures are read with texture_load, not texture_sample",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-TEXTURE-STORAGE",
        "sampled-store",
        "texture_store(sampled_texture, coordinates, value)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32], texel: Vector[i32, 2]) -> Vector[f32, 4]:
    texture_store(image, texel, Vector([1.0, 1.0, 1.0, 1.0]))
    return Vector([1.0, 1.0, 1.0, 1.0])
""",
        "texture_store requires a storage Texture",
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _invalid_source(
        "LANG-INTERFACE-001",
        "kernel-resource-binding",
        "kernel Resource with resource(set, binding)",
        """
from vernon_dsl import *
@kernel
def main(image: Annotated[Texture["2d", rgba32_float, write], resource(set=1, binding=0)]) -> None:
    texture_store(image, Vector([0, 0]), Vector([1.0, 1.0, 1.0, 1.0]))
""",
        "kernel parameters bind in argument order",
        capabilities=frozenset({"compute", "storage_texture"}),
    ),
)

TEXTURE_OPERATION_VALID_CASES: Final = tuple(
    _valid_source(
        "LANG-RESOURCE-002",
        f"sampled-{dimension}",
        f'Texture["{dimension}", f32]',
        f"""
from vernon_dsl import *

@fragment
def sample(
    image: Annotated[Texture["{dimension}", f32], resource(set=0, binding=0)],
    sampler: Annotated[Sampler, resource(set=0, binding=1)],
    uv: Vector[f32, {rank}],
) -> Vector[f32, 4]:
    return texture_sample(image, sampler, uv)
""",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected=f'!vernon.texture<"{dimension}", f32, "unknown", "sampled">',
    )
    for dimension, rank in (("2d", 2), ("3d", 3), ("cube", 3), ("2d_array", 3), ("cube_array", 4))
) + (
    _valid_source(
        "LANG-TEXTURE-STORAGE",
        "array-layer-store",
        "texture_store(write_array_texture, coordinate_and_layer, value)",
        """
from vernon_dsl import *

@kernel
def store(
    image: Texture["2d_array", rgba32_float, write],
    coordinate: Vector[i32, 3],
    value: Vector[f32, 4],
) -> None:
    texture_store(image, coordinate, value)
""",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_texture"}),
        expected='!vernon.texture<"2d_array", f32, "rgba32_float", "write">',
    ),
    _valid_source(
        "LANG-TEXTURE-SIZE",
        "array-layer-count",
        "texture_size(array_texture)",
        """
from vernon_dsl import *
@fragment
def main(layers: Texture["2d_array", f32], cubes: Texture["cube_array", f32]) -> Vector[u32, 3]:
    return texture_size(layers) + texture_size(cubes, 1)
""",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected="-> tensor<3xi32>",
    ),
    _valid_source(
        "LANG-TEXTURE-STORAGE",
        "three-dimensional-store",
        "texture_store(write_texture, coordinate, value)",
        """
from vernon_dsl import *

@kernel
def store(
    image: Texture["3d", rgba32_float, write],
    coordinate: Vector[i32, 3],
    value: Vector[f32, 4],
) -> None:
    texture_store(image, coordinate, value)
""",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_texture"}),
        expected='!vernon.texture<"3d", f32, "rgba32_float", "write">',
    ),
    _valid_source(
        "LANG-TEXTURE-STORAGE",
        "integer-load-store",
        "texture_store(r32_uint_texture, coordinate, texture_load(r32_uint_texture, coordinate) + 1)",
        """
from vernon_dsl import *

@kernel
def increment(
    image: Texture["2d", r32_uint, read_write],
    coordinate: Vector[i32, 2],
) -> None:
    value = texture_load(image, coordinate)
    texture_store(image, coordinate, value + Vector([u32(1), u32(0), u32(0), u32(0)]))
""",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_texture"}),
        expected='!vernon.texture<"2d", i32, "r32_uint", "read_write">',
    ),
    _valid_source(
        "LANG-TEXTURE-FETCH",
        "integer-fetch",
        "texture_load(sampled_texture, coordinates)",
        """
from vernon_dsl import *

@fragment
def main(
    identifiers: Annotated[Texture["2d", u32], resource(set=0, binding=0)],
    layers: Annotated[Texture["2d_array", f32], resource(set=0, binding=1)],
    pixel: Annotated[Vector[f32, 4], builtin("frag_coord")],
) -> u32:
    texel = Vector([i32(pixel.x), i32(pixel.y)])
    shade = texture_load(layers, Vector([texel.x, texel.y, 1]))
    return texture_load(identifiers, texel)[0] + u32(shade.x)
""",
        valid_regions=frozenset({"vertex", "fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected='(!vernon.texture<"2d", i32, "unknown", "sampled">, tensor<2xi32>) -> tensor<4xi32>',
    ),
    _valid_source(
        "LANG-COLOR-TARGET",
        "unsigned-output",
        "fragment result of an unsigned integer target",
        """
from vernon_dsl import *
@fragment
def main(pixel: Annotated[Vector[f32, 4], builtin("frag_coord")]) -> u32:
    return u32(pixel.x)
""",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected='(i32 {vernon.interface = "output", vernon.location = 0 : i64, vernon.abi_leaf_dtypes = ["u32"]})',
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT-LOD",
        "vertex",
        "texture_sample(texture, sampler, coordinates, lod)",
        """
from vernon_dsl import *
@vertex
def main(image: Texture["2d", f32], sampler: Sampler,
         uv: Vector[f32, 2]) -> Vector[f32, 4]:
    height = texture_sample(image, sampler, uv, 0.0)
    return Vector([uv, height.x, 1.0])
""",
        valid_regions=frozenset({"vertex"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT-LOD",
        "compute",
        "texture_sample(texture, sampler, coordinates, lod)",
        """
from vernon_dsl import *
@kernel(workgroup_size=(1, 1, 1))
def main(image: Texture["2d", f32], sampler: Sampler) -> None:
    color = texture_sample(image, sampler, Vector([0.0, 0.0]), 0.0)
""",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "texture_sampler"}),
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT-LOD",
        "fragment",
        "texture_sample(texture, sampler, coordinates, lod)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32], sampler: Sampler,
         uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample(image, sampler, uv, 0.0)
""",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-BIAS",
        "fragment",
        "texture_sample_bias(texture, sampler, coordinates, bias)",
        """
from vernon_dsl import *
@fragment
def main(image: Texture["2d", f32], sampler: Sampler,
         uv: Vector[f32, 2]) -> Vector[f32, 4]:
    return texture_sample_bias(image, sampler, uv, -0.5)
""",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
    ),
)

ATOMIC_INVALID_CASES: Final = tuple(
    _invalid_source(
        "LANG-ATOMIC-001",
        f"readonly-{operation}",
        f"{operation}(read_only_view, index, value)",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def bad(values: TensorView[i32, (dyn,), read]) -> None:\n"
        f"    {operation}(values, 0, 1)\n",
        "requires a writable TensorView",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"device_storage_atomics"}),
    )
    for operation in sorted(ATOMIC_OPERATION_NAMES)
) + (
    _invalid_source(
        "LANG-ATOMIC-001",
        "unnamed-owner",
        "atomic_add(conditional_view, index, value)",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def bad(values: TensorView[i32, (dyn,), read_write]) -> None:\n"
        "    atomic_add(values if True else values, 0, 1)\n",
        "requires a named storage owner",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"device_storage_atomics"}),
    ),
)
READONLY_ATOMIC_INVALID_CASES: Final = tuple(case for case in ATOMIC_INVALID_CASES if case.name.startswith("readonly-"))

WORKGROUP_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-WORKGROUP-001",
        "physical-limit",
        "aggregate workgroup_storage over 64 KiB",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Tiny:\n"
        "    first: bool\n"
        "    second: bool\n"
        "    third: bool\n"
        "@kernel\n"
        "def main() -> None:\n"
        "    values = workgroup_storage(Tiny, shape=(21846,))\n",
        "64 KiB, the most workgroup storage any target allows",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
    ),
    _invalid_source(
        "LANG-WORKGROUP-001",
        "combined-physical-limit",
        "combined workgroup_storage over 64 KiB",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(flag: bool) -> None:\n"
        "    first = workgroup_storage(i32, shape=(8193,))\n"
        "    if flag:\n"
        "        second = workgroup_storage(i32, shape=(8193,))\n",
        "64 KiB, the most workgroup storage any target allows",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
    ),
    _invalid_source(
        "LANG-BARRIER-001",
        "fragment-region",
        "workgroup_barrier() in fragment",
        "from vernon_dsl import *\n@fragment\ndef bad() -> None:\n    workgroup_barrier()\n",
        "only in compute kernels",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"workgroup_memory"}),
    ),
    _invalid_source(
        "LANG-WORKGROUP-001",
        "zero-extent",
        "workgroup_storage zero extent",
        "from vernon_dsl import *\n@kernel\ndef bad() -> None:\n    values = workgroup_storage(f32, shape=(0,))\n",
        "positive compile-time integers",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
    ),
)

FRAGMENT_DISCARD_VALID_CASES: Final = (
    _valid_source(
        "LANG-DISCARD-001",
        "non-uniform-fragment",
        "discard_fragment() in a fragment branch",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(opacity: f32) -> Vector[f32, 4]:\n"
        "    if opacity < 0.5:\n"
        "        discard_fragment()\n"
        "    return Vector([1.0, 0.0, 0.0, 1.0])\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected=MlirOracle(
            required=("scf.if", 'vernon.stage = "fragment"'),
            counts=(('"vernon.discard_fragment"', 1),),
        ),
    ),
    _valid_source(
        "LANG-DISCARD-001",
        "return-or-discard",
        "a branch that discards instead of returning",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(opacity: f32) -> Vector[f32, 4]:\n"
        "    if opacity < 0.5:\n"
        "        discard_fragment()\n"
        "    else:\n"
        "        return Vector([1.0, 0.0, 0.0, 1.0])\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected=MlirOracle(required=("func.return",), counts=(('"vernon.discard_fragment"', 1),)),
    ),
    _valid_source(
        "LANG-DISCARD-002",
        "loop-and-helper",
        "discard_fragment() in a loop body and in a helper",
        "from vernon_dsl import *\n"
        "@func\n"
        "def drop(opacity: f32) -> None:\n"
        "    if opacity < 0.25:\n"
        "        discard_fragment()\n"
        "@fragment\n"
        "def main(opacity: f32) -> Vector[f32, 4]:\n"
        "    for index in range(3):\n"
        "        if opacity < f32(index) * 0.25:\n"
        "            discard_fragment()\n"
        "    drop(opacity)\n"
        "    return Vector([1.0, 0.0, 0.0, 1.0])\n",
        valid_regions=frozenset({"fragment", "func"}),
        capabilities=frozenset({"graphics"}),
        expected=MlirOracle(
            required=("scf.for", "func.call @drop"),
            counts=(('"vernon.discard_fragment"', 2),),
        ),
    ),
    _valid_source(
        "LANG-DISCARD-003",
        "unreachable-statements",
        "statements after discard_fragment() in the same block",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(opacity: f32) -> Vector[f32, 4]:\n"
        "    color = Vector([1.0, 0.0, 0.0, 1.0])\n"
        "    if opacity < 0.5:\n"
        "        discard_fragment()\n"
        "        color = Vector([0.0, 0.0, 7.0, 1.0])\n"
        "    return color\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected=MlirOracle(required=('"vernon.discard_fragment"',), forbidden=("7.0",)),
    ),
)

FRAGMENT_DISCARD_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-DISCARD-001",
        "vertex-entry",
        "discard_fragment() in a vertex entry",
        "from vernon_dsl import *\n"
        "@vertex\n"
        "def main() -> Vector[f32, 4]:\n"
        "    discard_fragment()\n"
        "    return Vector([0.0, 0.0, 0.0, 1.0])\n",
        r"discard_fragment\(\) is not available in this shader stage",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-DISCARD-001",
        "compute-entry",
        "discard_fragment() in a compute entry",
        "from vernon_dsl import *\n@kernel\ndef main() -> None:\n    discard_fragment()\n",
        r"discard_fragment\(\) is not available in this shader stage",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"compute"}),
    ),
    _invalid_source(
        "LANG-DISCARD-001",
        "arguments",
        "discard_fragment(value)",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main() -> Vector[f32, 4]:\n"
        "    discard_fragment(1)\n"
        "    return Vector([0.0, 0.0, 0.0, 1.0])\n",
        "discard_fragment does not accept arguments",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-DISCARD-001",
        "value-use",
        "value = discard_fragment()",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main() -> Vector[f32, 4]:\n"
        "    value = discard_fragment()\n"
        "    return Vector([0.0, 0.0, 0.0, 1.0])\n",
        "void function call cannot be assigned",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"compute", "vertex", "func"}),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-DISCARD-001",
        "shared-function",
        "discard_fragment() in @func(shared=True)",
        "from vernon_dsl import *\n@func(shared=True)\ndef drop() -> None:\n    discard_fragment()\n",
        "shared function 'drop' uses device-only operation 'discard_fragment'",
        valid_regions=frozenset({"fragment"}),
        invalid_regions=frozenset({"host", "func"}),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-DISCARD-002",
        "helper-from-vertex",
        "a discarding helper reached from a vertex entry",
        "from vernon_dsl import *\n"
        "@func\n"
        "def drop() -> None:\n"
        "    discard_fragment()\n"
        "@vertex\n"
        "def main() -> Vector[f32, 4]:\n"
        "    drop()\n"
        "    return Vector([0.0, 0.0, 0.0, 1.0])\n",
        r"discard_fragment\(\) is not available in this shader stage",
        valid_regions=frozenset({"fragment", "func"}),
        invalid_regions=frozenset({"compute", "vertex"}),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-DISCARD-002",
        "helper-from-compute",
        "a discarding helper reached from a compute entry",
        "from vernon_dsl import *\n"
        "@func\n"
        "def drop() -> None:\n"
        "    discard_fragment()\n"
        "@kernel\n"
        "def main() -> None:\n"
        "    drop()\n",
        r"discard_fragment\(\) is not available in this shader stage",
        valid_regions=frozenset({"fragment", "func"}),
        invalid_regions=frozenset({"compute", "vertex"}),
        capabilities=frozenset({"compute"}),
    ),
)

SYNCHRONIZATION_VALID_CASES: Final = (
    _valid_source(
        "LANG-PAIR-007",
        "workgroup-atomic-contention",
        "device/workgroup floating atomic_add contention",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(4, 1, 1))\n"
        "def main(\n"
        "    device: TensorView[f32, (dyn,), read_write],\n"
        "    local_id: Annotated[Vector[u32, 3], builtin('local_invocation_id')],\n"
        ") -> None:\n"
        "    shared = workgroup_storage(f32, shape=(1,))\n"
        "    if local_id[0] == 0:\n"
        "        shared[0] = 0.0\n"
        "    workgroup_barrier()\n"
        "    atomic_add(shared, 0, 1.0)\n"
        "    workgroup_barrier()\n"
        "    if local_id[0] == 0:\n"
        "        atomic_add(device, 1, shared[0])\n"
        "    atomic_add(device, 0, 1.0)\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "workgroup_memory", "f32_atomic_add", "device_storage_atomics"}),
        expected=(
            'atomic_kind = "add"',
            'scope = "workgroup"',
            'scope = "device"',
            "vernon.workgroup_size = array<i32: 4, 1, 1>",
        ),
    ),
    _valid_source(
        "LANG-ATOMIC-001",
        "workgroup-operations",
        "all integer atomic operations on workgroup storage",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(output: TensorView[i32, (dyn,), write]) -> None:\n"
        "    signed = workgroup_storage(i32, shape=(4,))\n"
        "    unsigned = workgroup_storage(u32, shape=(2,))\n"
        "    signed[0] = 4\n"
        "    unsigned[0] = u32(4)\n"
        "    workgroup_barrier()\n"
        "    added = atomic_add(signed, 0, 1)\n"
        "    minimum = atomic_min(signed, 1, 2)\n"
        "    maximum = atomic_max(signed, 2, 3)\n"
        "    exchanged = atomic_exchange(signed, 3, 4)\n"
        "    unsigned_minimum = atomic_min(unsigned, 0, 2)\n"
        "    unsigned_maximum = atomic_max(unsigned, 1, 3)\n"
        "    output[0] = added + minimum + maximum + exchanged\n"
        "    storage_barrier()\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
        expected=(
            'atomic_kind = "add"',
            'atomic_kind = "min"',
            'atomic_kind = "max"',
            'atomic_kind = "exchange"',
            'atomic_kind = "umin"',
            'atomic_kind = "umax"',
        ),
    ),
    _valid_source(
        "LANG-WORKGROUP-001",
        "rank-zero",
        "rank-zero workgroup_storage",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def scalar_shared(output: TensorView[f32, (), write]) -> None:\n"
        "    value = workgroup_storage(f32, shape=())\n"
        "    value[()] = 3.0\n"
        "    workgroup_barrier()\n"
        "    output[()] = value[()]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
    ),
    _valid_source(
        "LANG-ATOMIC-001",
        "device-storage-operations",
        "integer TensorView atomic operations",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(\n"
        "    signed: TensorView[i32, (dyn,), read_write],\n"
        "    unsigned: TensorView[u32, (dyn,), read_write],\n"
        ") -> None:\n"
        "    added = atomic_add(signed, 0, 1)\n"
        "    minimum = atomic_min(signed, 1, 2)\n"
        "    maximum = atomic_max(signed, 2, 3)\n"
        "    exchanged = atomic_exchange(signed, 3, 4)\n"
        "    unsigned_minimum = atomic_min(unsigned, 0, 2)\n"
        "    unsigned_maximum = atomic_max(unsigned, 1, 3)\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "device_storage_atomics"}),
    ),
)

TENSOR_VIEW_VALID_CASES: Final = (
    _valid_source(
        "LANG-VIEW-001",
        "shape-and-access-matrix",
        "TensorView rank and access declarations",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def shapes(\n"
        "    scalar: TensorView[f32, (), read_write],\n"
        "    static: TensorView[f32, (4, 8), read],\n"
        "    dynamic: TensorView[f32, (dyn,), read],\n"
        "    mixed: TensorView[f32, (dyn, 4), read],\n"
        ") -> None:\n"
        "    scalar[()] = scalar[()] + 1.0\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _valid_source(
        "LANG-VIEW-006",
        "rank-two-load",
        "ranked TensorView load",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def read(value: TensorView[f32, (dyn, dyn), read]) -> f32:\n"
        "    return value[0, 0]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _valid_source(
        "LANG-TENSOR-005",
        "tensor-and-view-shape",
        "Tensor and TensorView .shape",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def extents(\n"
        "    output: TensorView[f32, (dyn, dyn), write],\n"
        "    tile: Tensor[f32, (2, 5)],\n"
        "    vec: Vector[f32, 3],\n"
        "    mat: Matrix[f32, 2, 4],\n"
        ") -> None:\n"
        "    output[output.shape[0], tile.shape[1]] = f32(vec.shape[0]) + f32(mat.shape[1])\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _valid_source(
        "LANG-VIEW-004",
        "layout-not-specialization",
        "dynamic TensorView invocation layout",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def read(output: TensorView[f32, (1,), write], value: TensorView[f32, (2, dyn), read]) -> None:\n"
        "    output[0] = value[1, 2]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
)

TENSOR_VIEW_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-VIEW-001",
        "non-tuple-shape",
        "TensorView scalar shape",
        "from vernon_dsl import *\n@kernel\ndef removed(value: TensorView[f32, 1, read]) -> None:\n    pass\n",
        "shape must be a tuple",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _invalid_source(
        "LANG-STORAGE-001",
        "device-annotation",
        "TensorStorage device annotation",
        "from vernon_dsl import *\n@kernel\ndef bad(value: TensorStorage[f32]) -> None:\n    pass\n",
        "host-runtime owner",
        valid_regions=frozenset({"host"}),
        invalid_regions=DEVICE_REGIONS,
    ),
    _invalid_source(
        "LANG-VIEW-006",
        "write-only-load",
        "load from write-only TensorView",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def bad(value: TensorView[f32, (dyn,), write]) -> f32:\n"
        "    return value[0]\n",
        "write-only TensorView",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _invalid_source(
        "LANG-TENSOR-005",
        "rank-zero-shape",
        "rank-zero TensorView .shape",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def bad(value: TensorView[f32, (), read_write]) -> None:\n"
        "    extent = value.shape\n",
        "shape requires rank >= 1",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
)

DISPATCH_CONTRACT_CASES: Final = (
    _valid_source(
        "LANG-DISPATCH-001",
        "dynamic-grid",
        "runtime grid=(x, y, z)",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def fill(output: TensorView[f32, (dyn,), write], value: f32) -> None:\n"
        "    output[0] = value\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute"}),
        expected=(3, 2, 1),
    ),
    _invalid_source(
        "LANG-DISPATCH-001",
        "zero-grid-axis",
        "runtime grid=(3, 0, 1)",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def fill(output: TensorView[f32, (dyn,), write], value: f32) -> None:\n"
        "    output[0] = value\n",
        "grid must contain three positive integers",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset(),
        capabilities=frozenset({"compute"}),
    ),
)

_PROGRAM_VJP_ASSET_SOURCE: Final = """
import vernon_dsl as vd

@vd.kernel
def compute(
    value: vd.TensorView[vd.f32, (1,), vd.read],
    loss: vd.TensorView[vd.f32, (1,), vd.write],
) -> None:
    loss[0] = value[0] * value[0]

asset = vd.program_asset(
    id="compute/vjp",
    program=vd.ad.vjp(compute, wrt=("value",), outputs=("loss",)),
)
"""

PROGRAM_AUTODIFF_CASES: Final = (
    _valid_source(
        "LANG-PROGRAM-001",
        "module-composition",
        "initialized Module composition",
        """
import vernon_dsl as vd

@vd.kernel
def copy(source: vd.TensorView[vd.f32, (1,), vd.read],
         output: vd.TensorView[vd.f32, (1,), vd.write]) -> None:
    output[0] = source[0]

class Copy(vd.Module):
    def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
        output = vd.storage.zeros_like(source)
        copy(source, output, grid=(1, 1, 1))
        return output

asset = vd.program_asset(id="module/copy", program=Copy())
""",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute"}),
    ),
    _valid_source(
        "LANG-PROGRAM-002",
        "captured-table",
        "a Tensor kernel argument from Module state",
        """
import vernon_dsl as vd

@vd.kernel
def offset(source: vd.TensorView[vd.f32, (3,), vd.read],
           output: vd.TensorView[vd.f32, (3,), vd.write],
           table: vd.Tensor[vd.f32, (3,)]) -> None:
    for i in vd.static(range(3)):
        output[i] = source[i] + table[i]

class Offset(vd.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table = (1.0, 2.0, 3.0)

    def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
        output = vd.storage.zeros_like(source)
        offset(source, output, self.table, grid=(1, 1, 1))
        return output

asset = vd.program_asset(id="module/offset", program=Offset())
""",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute"}),
    ),
    _valid_source(
        "LANG-AD-001",
        "canonical-capture",
        "vd.ad.vjp(program, wrt=..., outputs=...)",
        _PROGRAM_VJP_ASSET_SOURCE,
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "program_vjp"}),
    ),
    _invalid_source(
        "LANG-AD-004",
        "graphics-tuple",
        "vd.ad.vjp((vertex, fragment), ...)",
        """
import vernon_dsl as vd

@vd.vertex
def vertex(value: vd.f32) -> vd.f32:
    return value

@vd.fragment
def fragment(value: vd.f32) -> vd.f32:
    return value

vd.ad.vjp((vertex, fragment), wrt=("value",))
""",
        r"must use vd\.pipeline",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment"}),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-AD-001",
        "missing-storage-output",
        "VJP without writable Storage objective",
        """
import vernon_dsl as vd

@vd.kernel
def compute(value: vd.f32) -> None:
    pass

vd.ad.vjp(compute, wrt=("value",))
""",
        "requires non-empty writable Storage outputs",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset(),
        capabilities=frozenset({"compute", "program_vjp"}),
    ),
)

TENSOR_ELEMENT_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-TENSOR-001",
        "storage-element",
        "Tensor[TensorView[...], ...]",
        "from vernon_dsl import *\n"
        "@func\n"
        "def bad(value: Tensor[TensorView[f32, (dyn,), read], (2,)]) -> None:\n"
        "    pass\n",
        "Storage 'TensorView'",
    ),
    _invalid_source(
        "LANG-TENSOR-001",
        "texture-element",
        "Tensor[Texture[...], ...]",
        'from vernon_dsl import *\n@func\ndef bad(value: Tensor[Texture["2d", f32], (2,)]) -> None:\n    pass\n',
        "Resource 'Texture'",
    ),
    _invalid_source(
        "LANG-TENSOR-001",
        "sampler-element",
        "Tensor[Sampler, ...]",
        "from vernon_dsl import *\n@func\ndef bad(value: Tensor[Sampler, (2,)]) -> None:\n    pass\n",
        "Resource 'Sampler'",
    ),
)

STRUCT_FIELD_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-STRUCT-001",
        "storage-field",
        "Struct TensorView field",
        "from vernon_dsl import *\n@struct\nclass Bad:\n    data: TensorView[f32, (dyn,), read]\n",
        "Struct field 'Bad.data' must be an ABI-stable Value",
    ),
    _invalid_source(
        "LANG-STRUCT-001",
        "recursive-field",
        "recursive Struct field",
        "from vernon_dsl import *\n@struct\nclass Recursive:\n    next: Recursive\n",
        "Struct field 'Recursive.next' must be an ABI-stable Value",
    ),
)

SCALAR_CONVERSION_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-SCALAR-002",
        "f64-to-f32",
        "implicit f64 to f32",
        "from vernon_dsl import *\n@func\ndef bad(value: f64) -> f32:\n    return value\n",
        "unsafe implicit conversion from f64 to f32",
    ),
    _invalid_source(
        "LANG-SCALAR-002",
        "f32-to-i32",
        "implicit f32 to i32",
        "from vernon_dsl import *\n@func\ndef bad(value: f32) -> i32:\n    return value\n",
        "unsafe implicit conversion from f32 to i32",
    ),
    _invalid_source(
        "LANG-SCALAR-002",
        "mixed-signedness",
        "dynamic i32/u32 arithmetic",
        "from vernon_dsl import *\n@func\ndef bad(left: i32, right: u32) -> i32:\n    return left + right\n",
        "no safe common type",
    ),
    _invalid_source(
        "LANG-SCALAR-003",
        "bool-arithmetic",
        "bool addition",
        "from vernon_dsl import *\n@func\ndef bad(left: bool, right: bool) -> bool:\n    return left + right\n",
        "unsupported binary operation",
    ),
)

HELPER_SPECIALIZATION_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-HELPER-001",
        "annotated-argument",
        "partially annotated helper argument",
        "from vernon_dsl import *\n"
        "@func\n"
        "def helper(value: i32):\n"
        "    return value\n"
        "@fragment\n"
        "def main(value: f32) -> i32:\n"
        "    return helper(value)\n",
        "cannot pass f32 as i32",
        valid_regions=frozenset({"func", "fragment"}),
        invalid_regions=frozenset(),
        capabilities=frozenset({"graphics"}),
    ),
    _invalid_source(
        "LANG-HELPER-001",
        "annotated-result",
        "partially annotated helper result",
        "from vernon_dsl import *\n"
        "@func\n"
        "def helper(value) -> i32:\n"
        "    return value\n"
        "@fragment\n"
        "def main(value: f32) -> i32:\n"
        "    return helper(value)\n",
        "cannot return f32 as i32",
        valid_regions=frozenset({"func", "fragment"}),
        invalid_regions=frozenset(),
        capabilities=frozenset({"graphics"}),
    ),
)

TUPLE_INDEX_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-TUPLE-001",
        "dynamic-index",
        "Tuple dynamic index",
        "from vernon_dsl import *\n@func\ndef bad(pair: Tuple[f32, i32], index: i32) -> f32:\n    return pair[index]\n",
        "Tuple indexing requires an integer literal",
    ),
    _invalid_source(
        "LANG-TUPLE-001",
        "out-of-bounds-index",
        "Tuple out-of-bounds index",
        "from vernon_dsl import *\n@func\ndef bad(pair: Tuple[f32, i32], index: i32) -> f32:\n    return pair[2]\n",
        "Tuple index is out of bounds",
    ),
)

ENTRY_SIGNATURE_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-ENTRY-002",
        "unannotated-parameter",
        "entry parameter without annotation",
        "from vernon_dsl import *\n@kernel\ndef main(value) -> None:\n    pass\n",
        "entry argument 'value' requires a type annotation",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment"}),
        capabilities=frozenset({"compute"}),
    ),
    _invalid_source(
        "LANG-ENTRY-002",
        "unannotated-result",
        "entry result without annotation",
        "from vernon_dsl import *\n@kernel\ndef main(value: f32):\n    pass\n",
        "entry function 'main' requires a result annotation",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment"}),
        capabilities=frozenset({"compute"}),
    ),
)

INFERENCE_STATEMENT_INVALID_CASES: Final = (
    _invalid_body(
        "LANG-ENTRY-002",
        "void-helper-return-value",
        "value return from void helper",
        "@func\ndef bad(value: f32) -> None:\n    return value\n"
        "@fragment\ndef main(value: f32) -> f32:\n    bad(value)\n    return value\n",
        "void function.*returns a value",
    ),
    _invalid_body(
        "LANG-ENTRY-002",
        "missing-return",
        "value helper without return",
        "@func\ndef bad(value: f32) -> f32:\n    value + 1\n"
        "@fragment\ndef main(value: f32) -> f32:\n    return bad(value)\n",
        "requires a return value",
    ),
    _invalid_body(
        "LANG-ENTRY-002",
        "empty-value-return",
        "empty return from value helper",
        "@func\ndef bad(value: f32) -> f32:\n    return\n"
        "@fragment\ndef main(value: f32) -> f32:\n    return bad(value)\n",
        "requires a return value",
    ),
    _invalid_body(
        "LANG-CONTROL-001",
        "scalar-destructuring",
        "destructuring a scalar",
        "@fragment\ndef main(value: f32) -> f32:\n    left, right = value\n    return value\n",
        "assignment target",
    ),
    _invalid_body(
        "LANG-SEM-001",
        "value-store",
        "indexed assignment through a Value",
        "@fragment\ndef main(value: f32) -> f32:\n    value[0] = 1\n    return value\n",
        "writable Storage",
    ),
    _invalid_body(
        "LANG-SCALAR-002",
        "annotated-assignment",
        "unsafe annotated assignment",
        "@fragment\ndef main(value: f32) -> f32:\n    result: i32 = value\n    return value\n",
        "cannot infer assignment",
    ),
    _invalid_body(
        "LANG-SCALAR-003",
        "augmented-assignment",
        "incompatible augmented assignment",
        "@fragment\ndef main(value: f32) -> f32:\n    value += True\n    return value\n",
        "augmented assignment",
    ),
    _invalid_body(
        "LANG-CONTROL-001",
        "python-list",
        "arbitrary Python list expression",
        "@fragment\ndef main(value: f32) -> f32:\n    result = [value]\n    return value\n",
        "cannot infer expression syntax",
    ),
    _invalid_body(
        "LANG-TENSOR-005",
        "floating-index",
        "floating Tensor index",
        "@fragment\ndef main(value: Vector[f32, 2], index: f32) -> f32:\n    return value[index]\n",
        "index must be an integer",
    ),
)

INFERENCE_CALL_INVALID_CASES: Final = (
    _invalid_body(
        "LANG-SCALAR-003",
        "bool-tensor-condition",
        "bool Tensor as an if condition",
        "@fragment\ndef main(left: Vector[f32, 2], right: Vector[f32, 2]) -> f32:\n"
        "    if left < right:\n        return 1.0\n    return 0.0\n",
        "no single truth value",
    ),
    _invalid_body(
        "LANG-SCALAR-003",
        "chained-tensor-comparison",
        "chained Tensor comparison",
        "@fragment\ndef main(left: Vector[f32, 2], right: Vector[f32, 2]) -> f32:\n"
        "    return select(left < right < left, left, right)[0]\n",
        "Tensor comparisons cannot be chained",
    ),
    _invalid_body(
        "LANG-MATH-001",
        "any-non-bool",
        "any of a float",
        "@fragment\ndef main(value: f32) -> f32:\n    return 1.0 if any(value) else 0.0\n",
        "requires one bool or bool Tensor argument",
    ),
    _invalid_body(
        "LANG-MATH-001",
        "select-shape",
        "select with a mask of another shape",
        "@fragment\ndef main(mask: Vector[f32, 3], value: Vector[f32, 2]) -> f32:\n"
        "    return select(mask < 0.0, value, value)[0]\n",
        "needs values of its shape",
    ),
    _invalid_body(
        "LANG-MATH-001",
        "integer-fma",
        "fma of integers",
        "@fragment\ndef main(value: i32) -> f32:\n    return f32(fma(value, value, value))\n",
        "fma requires three floating-point arguments",
    ),
    _invalid_body(
        "LANG-ENTRY-002",
        "helper-arity",
        "helper call arity",
        "@func\ndef helper(value: f32) -> f32:\n    return value\n"
        "@fragment\ndef main(value: f32) -> f32:\n    return helper()\n",
        "expects 1 arguments",
    ),
    _invalid_body(
        "LANG-HELPER-001",
        "helper-argument",
        "incompatible helper argument",
        "@func\ndef helper(value: i32) -> i32:\n    return value\n"
        "@fragment\ndef main(value: f32) -> i32:\n    return helper(value)\n",
        "cannot pass",
    ),
    _invalid_body(
        "LANG-GENERATED-RESOLUTION",
        "arguments",
        "resolution(value)",
        "@fragment\ndef main(value: f32) -> f32:\n    return resolution(value)[0]\n",
        "does not accept arguments",
    ),
    _invalid_body(
        "LANG-STRUCT-001",
        "constructor-arity",
        "Struct constructor arity",
        "@struct\nclass Pair:\n    x: f32\n    y: f32\n"
        "@fragment\ndef main(value: f32) -> f32:\n    return Pair(value).x\n",
        "constructor requires 2",
    ),
    _invalid_body(
        "LANG-TENSOR-003",
        "empty-vector",
        "empty Vector constructor",
        "@fragment\ndef main(value: f32) -> f32:\n    return Vector([])[0]\n",
        "requires a non-empty sequence literal",
    ),
    _invalid_body(
        "LANG-TENSOR-003",
        "mixed-vector",
        "incompatible Vector elements",
        "@fragment\ndef main(value: f32) -> f32:\n    return Vector([value, True])[0]\n",
        "elements have incompatible types",
    ),
    _invalid_body(
        "LANG-MATMUL-001",
        "arity",
        "matmul(value)",
        "@fragment\ndef main(value: f32) -> f32:\n    return matmul(value)\n",
        "matmul requires two",
    ),
    _invalid_body(
        "LANG-MATMUL-001",
        "scalar-left",
        "matmul scalar left operand",
        "@fragment\ndef main(value: f32) -> f32:\n    return matmul(value, value)\n",
        "left operand must be a non-scalar Tensor",
    ),
    _invalid_body(
        "LANG-MATMUL-001",
        "scalar-right",
        "matmul scalar right operand",
        "@fragment\ndef main(value: Matrix[f32, 2, 2]) -> f32:\n    return matmul(value, 1)\n",
        "right operand must be a non-scalar Tensor",
    ),
    _invalid_body(
        "LANG-HELPER-001",
        "unknown-call",
        "unknown(value)",
        "@fragment\ndef main(value: f32) -> f32:\n    return unknown(value)\n",
        "cannot infer call",
    ),
    _invalid_body(
        "LANG-LEGACY-001",
        "vec2-call",
        "vec2(value, value)",
        "@fragment\ndef main(value: f32) -> f32:\n    return vec2(value, value)[0]\n",
        "cannot infer call to 'vec2'",
    ),
)

LEGACY_FRONTEND_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-LEGACY-001",
        "array-constructor",
        "Array[f32, 4]",
        "from vernon_dsl import *\n@func\ndef main(value: Array[f32, 4]) -> f32:\n    return 0.0\n",
        "unknown DSL type constructor 'Array'",
    ),
    _invalid_source(
        "LANG-LEGACY-001",
        "compute-decorator",
        "@compute",
        "from vernon_dsl import *\n@compute\ndef main(value: f32) -> f32:\n    return value\n",
        "unknown DSL decorator 'compute'",
    ),
    _invalid_source(
        "LANG-LEGACY-001",
        "workgroup-array",
        "workgroup_array(4)",
        "from vernon_dsl import *\n@kernel\ndef main() -> None:\n    values = workgroup_array(4)\n",
        "cannot infer call to 'workgroup_array'",
    ),
)

REMOVED_PUBLIC_NAMES: Final = (
    "vec",
    "mat",
    "vec2",
    "vec3",
    "vec4",
    "mat2",
    "mat3",
    "mat4",
)

_RAW_BUILTIN_SOURCE = """
from vernon_dsl import *
@vertex
def vertex_main(
    vertex: Annotated[u32, builtin("vertex_index")],
    instance: Annotated[u32, builtin("instance_index")],
) -> Annotated[Vector[f32, 4], builtin("position")]:
    return Vector([0.0, 0.0, 0.0, 1.0])
@fragment
def fragment_main(
    coordinate: Annotated[Vector[f32, 4], builtin("frag_coord")],
    facing: Annotated[bool, builtin("front_facing")],
) -> Vector[f32, 4]:
    return coordinate
@kernel(workgroup_size=(1, 1, 1))
def compute_main(
    global_id: Annotated[Vector[u32, 3], builtin("global_invocation_id")],
    local_id: Annotated[Vector[u32, 3], builtin("local_invocation_id")],
    group_id: Annotated[Vector[u32, 3], builtin("workgroup_id")],
) -> None:
    pass
"""

RAW_BUILTIN_VALID_CASES: Final = tuple(
    _valid_source(
        contract_id,
        "registered-interface",
        f'builtin("{builtin_name}")',
        _RAW_BUILTIN_SOURCE,
        valid_regions=frozenset(stage for stage, _ in BUILTIN_CONTRACTS[builtin_name].uses),
        capabilities=frozenset({"compute", "graphics"}),
        expected=f'vernon.builtin = "{builtin_name}"',
    )
    for contract_id, builtin_name in BUILTIN_NAMES_BY_CONTRACT
)

_GENERATED_BUILTIN_SOURCE = """
from vernon_dsl import *
@vertex
def vertex_main(position: Vector[f32, 4]) -> Vector[f32, 4]:
    vertex = vertex_id()
    instance = instance_id()
    return position
@fragment
def fragment_main() -> Vector[f32, 4]:
    size = resolution()
    coordinate = fragment_coord()
    facing = front_facing()
    return coordinate
"""

GENERATED_BUILTIN_VALID_CASES: Final = tuple(
    _valid_source(
        contract_id,
        "registered-operation",
        operation,
        _GENERATED_BUILTIN_SOURCE,
        valid_regions=frozenset({GENERATED_INTERFACE_CONTRACTS[operation.removesuffix("()")].stage}),
        capabilities=frozenset({"graphics"}),
        expected=expected,
    )
    for contract_id, operation, expected in (
        ("LANG-GENERATED-RESOLUTION", "resolution()", 'vernon.implicit = "resolution"'),
        (
            "LANG-GENERATED-FRAGMENT-COORD",
            "fragment_coord()",
            'vernon.builtin = "frag_coord"',
        ),
        (
            "LANG-GENERATED-FRONT-FACING",
            "front_facing()",
            'vernon.builtin = "front_facing"',
        ),
        ("LANG-GENERATED-VERTEX-ID", "vertex_id()", 'vernon.builtin = "vertex_index"'),
        (
            "LANG-GENERATED-INSTANCE-ID",
            "instance_id()",
            'vernon.builtin = "instance_index"',
        ),
    )
)

CORE_FRONTEND_IR_SOURCE_CASES: Final = (
    _valid_source(
        "LANG-SEM-001",
        "category-model",
        "Tensor Value load and TensorView Storage write",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write], value: Tensor[f32, (2,)]) -> None:\n"
        "    output[0] = value[0]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected='"vernon.store"',
    ),
    _valid_source(
        "LANG-TENSOR-002",
        "normalized-shape",
        "Tensor[Tensor[f32, (3,)], (8,)]",
        "from vernon_dsl import *\n"
        "@func\n"
        "def identity(value: Tensor[Tensor[f32, (3,)], (8,)]) -> Tensor[f32, (8, 3)]:\n"
        "    return value\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="tensor<8x3xf32>",
    ),
    _valid_source(
        "LANG-ABI-001",
        "portable-aggregate",
        "Struct and Tensor aggregate ABI leaves",
        "from vernon_dsl import *\n@struct\nclass Vertex:\n    position: Tensor[f32, (3,)]\n    weight: f64\n",
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset(),
        expected='abi_leaf_dtypes = ["f32", "f64"]',
    ),
    _valid_source(
        "LANG-VIEW-002",
        "inferred-address-space",
        "device parameter and workgroup-local TensorView",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write]) -> None:\n"
        "    local = workgroup_storage(f32, shape=(1,))\n"
        "    local[0] = 1.0\n"
        "    output[0] = local[0]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "workgroup_memory"}),
        expected='"workgroup"',
    ),
    _valid_source(
        "LANG-VIEW-007",
        "aggregate-aos-projection",
        "TensorView[Vertex, (dyn,), read_write]",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Vertex:\n"
        "    position: Vector[f32, 3]\n"
        "    weight: f32\n"
        "@kernel\n"
        "def main(values: TensorView[Vertex, (dyn,), read_write]) -> None:\n"
        "    value = values[0]\n"
        "    values[0] = value\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected='!vernon.struct<"Vertex">',
    ),
    _valid_source(
        "LANG-EFFECT-001",
        "structured-effects",
        "parameter-owned read and write effects",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write], source: TensorView[f32, (dyn,), read]) -> None:\n"
        "    output[0] = source[0]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected="vernon.storage_effects",
    ),
    _valid_source(
        "LANG-ATOMIC-002",
        "floating-add",
        "atomic_add(f32 TensorView)",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(values: TensorView[f32, (dyn,), read_write]) -> None:\n"
        "    previous = atomic_add(values, 0, 1.0)\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "f32_atomic_add"}),
        expected='atomic_kind = "add"',
    ),
    _valid_source(
        "LANG-ENTRY-001",
        "registered-stages",
        "@kernel, @vertex, and @fragment",
        "from vernon_dsl import *\n"
        "@kernel\ndef compute_main() -> None:\n    pass\n"
        "@vertex\n"
        "def vertex_main(value: Vector[f32, 4]) -> Annotated[Vector[f32, 4], builtin('position')]:\n"
        "    return value\n"
        "@fragment\ndef fragment_main(value: f32) -> f32:\n    return value\n",
        valid_regions=frozenset({"compute", "vertex", "fragment"}),
        capabilities=frozenset({"compute", "graphics"}),
        expected="vernon.entry",
    ),
    _valid_source(
        "LANG-HELPER-002",
        "shared-pure-helper",
        "@func(shared=True)",
        "from vernon_dsl import *\n"
        "@func(shared=True)\n"
        "def square(value: f32) -> f32:\n"
        "    return value * value\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write]) -> None:\n"
        "    output[0] = square(2.0)\n",
        valid_regions=frozenset({"host", "compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected="vernon.shared",
    ),
    _valid_source(
        "LANG-CONTROL-002",
        "lazy-conditional",
        "and/or and conditional expression",
        "from vernon_dsl import *\n"
        "@func\n"
        "def choose(a: bool, b: bool, left: f32, right: f32) -> f32:\n"
        "    enabled = a and b\n"
        "    return left if enabled else right\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="scf.if",
    ),
    _valid_source(
        "LANG-CONTROL-003",
        "dynamic-range",
        "range(start, stop, step)",
        "from vernon_dsl import *\n"
        "@func\n"
        "def total(start: i32, stop: i32, step: i32) -> i32:\n"
        "    result = 0\n"
        "    for index in range(start, stop, step):\n"
        "        result += index\n"
        "    return result\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="cf.assert",
    ),
    _valid_source(
        "LANG-CONTROL-004",
        "structured-exits",
        "break, continue, and early return",
        "from vernon_dsl import *\n"
        "@func\n"
        "def search(limit: i32) -> i32:\n"
        "    result = 0\n"
        "    for index in range(limit):\n"
        "        if index == 2:\n"
        "            continue\n"
        "        if index > 4:\n"
        "            break\n"
        "        result = index\n"
        "    return result\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="vernon.loop_control_index",
    ),
    _valid_source(
        "LANG-MATH-001",
        "portable-math",
        "acos, atan2, floor, dot, and norm",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(y: f32, x: f32, value: Vector[f32, 2]) -> f32:\n"
        "    return acos(clamp(x, -1.0, 1.0)) + atan2(y, x) + floor(y) + value.norm()\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected="math.atan2",
    ),
)

FRONTEND_BOUNDARY_CASES: Final = (
    _invalid_source(
        "LANG-INTEROP-001",
        "not-a-source-type",
        "RawBuffer in authored source",
        "from vernon_dsl import *\n@kernel\ndef main(value: RawBuffer) -> None:\n    pass\n",
        "unknown DSL type 'RawBuffer'",
        invalid_regions=DEVICE_REGIONS,
    ),
    _invalid_source(
        "LANG-SUBGROUP-001",
        "fragment-region",
        "subgroup_add() in fragment",
        "from vernon_dsl import *\n@fragment\ndef bad() -> None:\n    total = subgroup_add(1)\n",
        "supported only in compute kernels",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute"}),
    ),
    _invalid_source(
        "LANG-SUBGROUP-001",
        "bool-value",
        "subgroup_add() of a bool",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(32, 1, 1))\n"
        "def bad(output: TensorView[u32, (dyn,), write]) -> None:\n"
        "    output[0] = subgroup_add(True)\n",
        "takes an i32, u32, f32 or f64 value",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute"}),
    ),
    _invalid_source(
        "LANG-TENSOR-003",
        "constructor-extent",
        "tensor.zeros(f32, (0,))",
        "from vernon_dsl import *\n@func\ndef main() -> f32:\n    return tensor.zeros(f32, (0,))[0]\n",
        "vd.tensor.zeros extents must be positive compile-time integers",
    ),
    _invalid_source(
        "LANG-TENSOR-003",
        "constructor-keywords",
        "tensor.zeros(dtype=f32, shape=(2,))",
        "from vernon_dsl import *\n@func\ndef main() -> f32:\n    return tensor.zeros(dtype=f32, shape=(2,))[0]\n",
        r"a Tensor constructor is spelled vd.tensor.zeros\(T, shape\)",
    ),
    _invalid_source(
        "LANG-STORAGE-001",
        "device-allocation",
        "storage.zeros() in a kernel",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(1, 1, 1))\n"
        "def main(output: TensorView[f32, (dyn,), write]) -> None:\n"
        "    lanes = storage.zeros(dtype=f32, shape=(2,))\n"
        "    output[0] = 1.0\n",
        "vd.storage.zeros allocates storage, which only host code does",
    ),
    _invalid_source(
        "LANG-TENSOR-006",
        "element-assignment",
        "value[0] = x on a Tensor Value",
        "from vernon_dsl import *\n"
        "@func\ndef main(value: Vector[f32, 3]) -> f32:\n    value[0] = 1.0\n    return value[0]\n",
        r"is a Tensor value, which is never written into; build a new one with value = value.at\[0\].set\(x\)",
    ),
    _invalid_source(
        "LANG-TENSOR-006",
        "unknown-update",
        "value.at[0].mul(2.0)",
        "from vernon_dsl import *\n"
        "@func\ndef main(value: Vector[f32, 3]) -> f32:\n    return value.at[0].mul(2.0)[0]\n",
        r"\.at\[\.\.\.\] has set\(x\) and add\(x\), not mul",
    ),
    _invalid_source(
        "LANG-TENSOR-006",
        "bool-add",
        "value.at[0].add(True) of bool elements",
        "from vernon_dsl import *\n"
        "@func\ndef main(value: Vector[bool, 3]) -> bool:\n    return value.at[0].add(True)[0]\n",
        r"\.at\[\.\.\.\]\.add needs numeric elements",
    ),
    _invalid_source(
        "LANG-VIEW-008",
        "selection-shape",
        "output[e] = a[e][0] stores a row into a 2x2 selection",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(64, 1, 1))\n"
        "def main(\n"
        "    a: TensorView[f32, (dyn, 2, 2), read],\n"
        "    output: TensorView[f32, (dyn, 2, 2), write],\n"
        "    gid: Annotated[Vector[u32, 3], builtin('global_invocation_id')],\n"
        ") -> None:\n"
        "    output[gid[0]] = a[gid[0]][0]\n",
        r"cannot store Tensor\[f32, \(2,\)\] into a selection of Tensor\[f32, \(2, 2\)\]",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _invalid_source(
        "LANG-DISPATCH-002",
        "scatter-value",
        "x = scatter(...)",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(64, 1, 1))\n"
        "def main(\n"
        "    output: TensorView[f32, (dyn,), write],\n"
        "    gid: Annotated[Vector[u32, 3], builtin('global_invocation_id')],\n"
        ") -> None:\n"
        "    x = scatter(output, gid[0], 1.0)\n",
        "scatter is a statement and has no value",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _invalid_source(
        "LANG-DISPATCH-002",
        "scatter-workgroup",
        "scatter into workgroup storage",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(64, 1, 1))\n"
        "def main(\n"
        "    output: TensorView[f32, (dyn,), write],\n"
        "    lane: Annotated[Vector[u32, 3], builtin('local_invocation_id')],\n"
        ") -> None:\n"
        "    shared = workgroup_storage(f32, shape=(64,))\n"
        "    scatter(shared, 63 - lane[0], 1.0)\n"
        "    workgroup_barrier()\n"
        "    output[lane[0]] = shared[lane[0]]\n",
        "scatter requires device TensorView storage",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
    ),
    _invalid_source(
        "LANG-CONTROL-005",
        "source-string",
        "static(range(4)) compiled from a source string",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(values: Vector[f32, 4]) -> f32:\n"
        "    total = 0.0\n"
        "    for i in static(range(4)):\n"
        "        total = total + values[i]\n"
        "    return total\n",
        "vd.static loops expand when a module is loaded",
        invalid_regions=frozenset({"func"}),
    ),
    _invalid_source(
        "LANG-BARRIER-002",
        "non-scalar",
        "workgroup_uniform() of a vector",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(4, 1, 1))\n"
        "def main(\n"
        "    output: TensorView[u32, (dyn,), write],\n"
        "    group: Annotated[Vector[u32, 3], builtin('workgroup_id')],\n"
        ") -> None:\n"
        "    output[0] = workgroup_uniform(group)[0]\n",
        "workgroup_uniform takes a scalar value",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute"}),
    ),
    _invalid_source(
        "LANG-BARRIER-002",
        "fragment-region",
        "workgroup_uniform() in fragment",
        "from vernon_dsl import *\n@fragment\ndef main(value: f32) -> f32:\n    return workgroup_uniform(value)\n",
        "workgroup_uniform is supported only in compute kernels",
        valid_regions=frozenset({"compute"}),
        invalid_regions=frozenset({"vertex", "fragment", "func"}),
        capabilities=frozenset({"compute"}),
    ),
)

HOST_CONTRACT_CASES: Final = (
    _valid_source(
        "LANG-VIEW-003",
        "strict-direct-binding",
        "TensorStorage.view shape, dtype, access, and layout validation",
        "TensorStorage.view(shape=(4,), access=read_write)",
        valid_regions=frozenset({"host"}),
        capabilities=frozenset({"storage_buffers"}),
        expected="strict_binding",
    ),
    _valid_source(
        "LANG-VIEW-005",
        "alias-lifetime-proof",
        "overlapping writable TensorView dispatch borrows",
        "TensorStorage.view()[slice_a], TensorStorage.view()[slice_b]",
        valid_regions=frozenset({"host"}),
        capabilities=frozenset({"storage_buffers"}),
        expected="overlap",
    ),
    _valid_source(
        "LANG-DISPATCH-003",
        "counts-operand",
        "mark(marks, grid=groups) in a Module forward",
        "mark(marks, grid=groups)",
        valid_regions=frozenset({"host"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected="workgroup_counts",
    ),
    _invalid_source(
        "LANG-DISPATCH-003",
        "counts-type",
        "counts of i32 elements or of four elements",
        "mark(marks, grid=signed)",
        "must be three u32",
        invalid_regions=frozenset({"host"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
    _invalid_source(
        "LANG-DISPATCH-003",
        "written-counts",
        "counts the sized call writes",
        "write_groups(count, groups, grid=groups)",
        "the buffer its dispatch reads its device workgroup counts from",
        invalid_regions=frozenset({"host"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
    ),
)

_VJP_STORAGE_SOURCE = """
import vernon_dsl as vd
@vd.kernel
def objective(
    value: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    loss: vd.TensorView[vd.f32, (1,), vd.write],
) -> None:
    loss[0] = value[0] * value[0]
"""

_VJP_CONTROL_SOURCE = """
import vernon_dsl as vd
@vd.func
def bounded(value: vd.f32, stop: vd.i32) -> vd.f32:
    result = value
    for index in range(2):
        if index == stop:
            return result
        result = result * value
    return result
@vd.kernel
def objective(
    value: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    stop: vd.i32,
    loss: vd.TensorView[vd.f32, (1,), vd.write],
) -> None:
    loss[0] = bounded(value[0], stop)
"""

_MODULE_FAN_OUT_SOURCE = """
from dataclasses import dataclass
import vernon_dsl as vd

@vd.kernel
def square(
    source: vd.TensorView[vd.f32, (1,), vd.read],
    output: vd.TensorView[vd.f32, (1,), vd.write],
) -> None:
    output[0] = source[0] * source[0]

@vd.kernel
def cube(
    source: vd.TensorView[vd.f32, (1,), vd.read],
    output: vd.TensorView[vd.f32, (1,), vd.write],
) -> None:
    output[0] = source[0] * source[0] * source[0]

@dataclass
class Branches:
    square: vd.TensorStorage
    cube: vd.TensorStorage

class FanOut(vd.Module):
    def forward(self, source: vd.TensorStorage) -> Branches:
        squared = vd.storage.empty_like(source)
        cubed = vd.storage.empty_like(source)
        square(source, squared, grid=(1, 1, 1))
        cube(source, cubed, grid=(1, 1, 1))
        return Branches(squared, cubed)

asset = vd.program_asset(
    id="module/fan-out-vjp",
    program=vd.ad.vjp(FanOut(), wrt=("source",), outputs=("square", "cube")),
)
"""

SPECIALIZED_FRONTEND_IR_CASES: Final = (
    _valid_source(
        "LANG-SPECIALIZE-001",
        "feature-identity",
        'feature("DOUBLE")',
        "from vernon_dsl import *\n"
        'DOUBLE = feature("DOUBLE")\n'
        "@fragment\n"
        "def main(value: f32) -> f32:\n"
        "    if DOUBLE:\n"
        "        return value * 2.0\n"
        "    return value\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected="vernon.features",
    ),
    _valid_source(
        "LANG-AD-002",
        "storage-leaves",
        "VJP of TensorView load and store leaves",
        _VJP_STORAGE_SOURCE,
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "program_vjp"}),
        expected="owned_gradient_storage",
    ),
    _valid_source(
        "LANG-AD-003",
        "accepted-control-flow",
        "VJP through supported structured control flow",
        _VJP_CONTROL_SOURCE,
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "program_vjp"}),
        expected="replayed_control_flow",
    ),
    _valid_source(
        "LANG-AD-004",
        "first-order-compute-vjp",
        "first-order compute Program VJP",
        _PROGRAM_VJP_ASSET_SOURCE,
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "program_vjp"}),
        expected="first_order_vjp",
    ),
    _valid_source(
        "LANG-SPECIALIZE-001",
        "sized-local-tensor",
        "N * (N + 1) // 2 sizes a Tensor and a static range",
        "from vernon_dsl import *\n"
        'N = specialization("N", i32)\n'
        "@kernel(workgroup_size=(1, 1, 1))\n"
        "def main(values: TensorView[f32, (dyn,), read], sums: TensorView[f32, (dyn,), write]) -> None:\n"
        "    packed = tensor.zeros(f32, (N * (N + 1) // 2,))\n"
        "    for i in range(N):\n"
        "        packed = packed.at[i].set(values[i])\n"
        "    total = 0.0\n"
        "    for k in static(range(N * (N + 1) // 2)):\n"
        "        total = total + packed[k]\n"
        "    sums[0] = total\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected=MlirOracle(required=("tensor<15xf32>",), counts=(("arith.addf", 15),)),
    ),
    _valid_source(
        "LANG-CONTROL-005",
        "triangular-expansion",
        "for j in static(range(i)) inside for i in static(range(4))",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(values: Vector[f32, 4]) -> f32:\n"
        "    total = 0.0\n"
        "    for i in static(range(4)):\n"
        "        for j in static(range(i)):\n"
        "            total = total + values[i] * values[j]\n"
        "    return total\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected=MlirOracle(forbidden=("scf.for",), counts=(("arith.mulf", 6),)),
    ),
)

# `vd.static` expands when a source file is loaded, so these compile from a file.
STATIC_LOOP_INVALID_CASES: Final = (
    _invalid_source(
        "LANG-CONTROL-005",
        "not-a-range",
        "static(4)",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(values: Vector[f32, 4]) -> f32:\n"
        "    total = 0.0\n"
        "    for i in static(4):\n"
        "        total = total + values[i]\n"
        "    return total\n",
        r"vd.static takes one range\(\.\.\.\)",
        invalid_regions=frozenset({"func"}),
    ),
    _invalid_source(
        "LANG-CONTROL-005",
        "runtime-bound",
        "static(range(n)) of a parameter n",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(values: Vector[f32, 4], n: i32) -> f32:\n"
        "    total = 0.0\n"
        "    for i in static(range(n)):\n"
        "        total = total + values[i]\n"
        "    return total\n",
        "vd.static range bounds must be compile-time expressions",
        invalid_regions=frozenset({"func"}),
    ),
)

PAIRWISE_IR_SOURCE_CASES: Final = (
    _valid_source(
        "LANG-PAIR-001",
        "nested-tensor-struct-boundary",
        "Tensor[StructWithTensor, (2,)]",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Box:\n"
        "    value: Tensor[f32, (3,)]\n"
        "@func\n"
        "def identity(value: Tensor[Box, (2,)]) -> Tensor[Box, (2,)]:\n"
        "    return value\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected=(
            '!vernon.tensor<!vernon.struct<"Box">, [2]>',
            'fields = ["value:tensor<3xf32>"]',
        ),
    ),
    _valid_source(
        "LANG-PAIR-002",
        "aggregate-dynamic-descriptor",
        "dynamic TensorView of aggregate elements",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Pair:\n"
        "    left: f32\n"
        "    right: f32\n"
        "@kernel\n"
        "def main(values: TensorView[Pair, (dyn,), read_write]) -> None:\n"
        "    values[0] = values[1]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected='!vernon.tensor_view<!vernon.struct<"Pair">, [-1], "read_write", "device">',
    ),
    _valid_source(
        "LANG-PAIR-005",
        "helper-entry-effects",
        "effectful helper called from compute entry",
        "from vernon_dsl import *\n"
        "@func\n"
        "def copy(output: TensorView[f32, (dyn,), write], source: TensorView[f32, (dyn,), read]) -> None:\n"
        "    output[0] = source[0]\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write], source: TensorView[f32, (dyn,), read]) -> None:\n"
        "    copy(output, source)\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected=(
            "vernon.storage_effects",
            "func.call @copy",
            '"vernon.load"',
            '"vernon.store"',
        ),
    ),
    _valid_source(
        "LANG-PAIR-006",
        "aggregate-workgroup-barrier",
        "aggregate workgroup storage, barrier, and non-zero index",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Pair:\n"
        "    left: i32\n"
        "    right: f32\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write]) -> None:\n"
        "    values = workgroup_storage(Pair, shape=(2, 3))\n"
        "    values[1, 2] = Pair(7, 2.5)\n"
        "    workgroup_barrier()\n"
        "    output[0] = values[1, 2].right\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "workgroup_memory"}),
        expected=MlirOracle(
            required=(
                '!vernon.tensor_view<!vernon.struct<"Pair">, [2, 3], "read_write", "workgroup">',
                "arith.constant 1 : i32",
                "arith.constant 2 : i32",
                '"vernon.struct_get"',
            ),
            counts=(('"vernon.barrier"', 1),),
        ),
    ),
    _valid_source(
        "LANG-PAIR-008",
        "sampling-stage-sampler-mode",
        "implicit fragment sampling and explicit vertex LOD sampling",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def fragment_main(image: Texture['2d', f32], uv: Vector[f32, 2]) -> Vector[f32, 4]:\n"
        "    return texture_sample(image, uv)\n"
        "@vertex\n"
        "def vertex_main(image: Texture['2d', f32], sampler: Sampler, uv: Vector[f32, 2]) -> Vector[f32, 4]:\n"
        "    return texture_sample(image, sampler, uv, 0.0)\n",
        valid_regions=frozenset({"vertex", "fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected=MlirOracle(
            required=(
                "!vernon.sampler",
                'vernon.stage = "vertex"',
                'vernon.stage = "fragment"',
            ),
            counts=(
                ('name = "texture_sample"', 2),
                ('vernon.implicit = "sampler"', 1),
            ),
        ),
    ),
    _valid_source(
        "LANG-PAIR-009",
        "control-aggregate-value",
        "loop and conditional carrying Struct with Tensor field",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class State:\n"
        "    value: Tensor[f32, (2,)]\n"
        "@func\n"
        "def update(state: State, enabled: bool) -> State:\n"
        "    result = state\n"
        "    for index in range(2):\n"
        "        if enabled:\n"
        "            result = State(result.value + Tensor([1.0, 1.0]))\n"
        "    return result\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected=(
            '!vernon.struct<"State">',
            "scf.for",
            "scf.if",
            '"vernon.struct_create"',
        ),
    ),
    _valid_source(
        "LANG-PAIR-013",
        "carrier-portable-abi",
        "backend carrier packing of a portable aggregate ABI",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Payload:\n"
        "    value: f32\n"
        "    index: i32\n"
        "@kernel\n"
        "def main(values: TensorView[Payload, (dyn,), read_write]) -> None:\n"
        "    values[0] = values[1]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected='abi_leaf_dtypes = ["f32", "i32"]',
    ),
)

PAIRWISE_SPECIALIZED_CASES: Final = (
    _valid_source(
        "LANG-PAIR-003",
        "field-projection-alias-proof",
        "shared-owner writable field projections",
        "from vernon_dsl import *\n"
        "@struct\n"
        "class Vertex:\n"
        "    position: Vector[f32, 3]\n"
        "    weight: f64\n"
        "@kernel\n"
        "def main(values: TensorView[Vertex, (dyn,), read_write]) -> None:\n"
        "    values[0] = values[1]\n",
        valid_regions=frozenset({"host", "compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected='!vernon.struct<"Vertex">',
    ),
    _valid_source(
        "LANG-PAIR-004",
        "helper-feature-identity",
        "generic helper specialized under captured feature",
        "from vernon_dsl import *\n"
        "import helpers\n"
        'DOUBLE = feature("DOUBLE")\n'
        "@fragment\n"
        "def main(value: f32) -> f32:\n"
        "    selected = value\n"
        "    if DOUBLE:\n"
        "        selected = f32(helpers.identity(f64(value)))\n"
        "    else:\n"
        "        selected = helpers.identity(value)\n"
        "    return selected\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics"}),
        expected="func.func private @identity__",
    ),
    _valid_source(
        "LANG-PAIR-010",
        "vjp-structured-control",
        "VJP through bounded loop and early return",
        _VJP_CONTROL_SOURCE,
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "program_vjp"}),
        expected="replayed_control_flow",
    ),
    _valid_source(
        "LANG-PAIR-011",
        "vjp-signed-stride-view",
        "VJP over a dynamic TensorView whose runtime layout may have signed strides",
        _VJP_STORAGE_SOURCE,
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "program_vjp"}),
        expected="runtime_layout_absent_from_vjp_ir",
    ),
    _valid_source(
        "LANG-PAIR-012",
        "module-fan-in-out-versions",
        "Module fan-out and fan-in across Value and Storage versions",
        _MODULE_FAN_OUT_SOURCE,
        valid_regions=frozenset({"host", "compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "program_vjp"}),
        expected="captured_fan_out_vjp",
    ),
    _valid_source(
        "LANG-PAIR-014",
        "injectivity-dynamic-launch",
        "dynamic launch geometry with writable view injectivity",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn, dyn), write]) -> None:\n"
        "    output[0, 0] = 1.0\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected=("vernon.storage_effects", "indices = array<i64: 0, 0>"),
    ),
)

ADDITIONAL_FRONTEND_IR_SOURCE_CASES: Final = (
    _valid_source(
        "LANG-SCALAR-002",
        "contextual-conversion",
        "contextual literals and safe widening",
        "from vernon_dsl import *\n@func\ndef main(value: f64, count: i32) -> f64:\n    return value + count + 0.5\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="arith.sitofp",
    ),
    _valid_source(
        "LANG-SCALAR-003",
        "arithmetic-comparison-division",
        "typed arithmetic, comparison, and integer true division",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(left: i32, right: i32) -> f32:\n"
        "    value = left / right\n"
        "    if left < right:\n"
        "        value = value + 1.0\n"
        "    return value\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="arith.divf",
    ),
    _valid_source(
        "LANG-SCALAR-003",
        "float-floor-division",
        "float floor division",
        "from vernon_dsl import *\n@func\ndef main(value: f32, step: f32) -> f32:\n    return value // step\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="math.floor",
    ),
    _valid_source(
        "LANG-SCALAR-003",
        "elementwise-comparison",
        "Tensor comparison producing a bool Tensor",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(left: Vector[f32, 3], right: Vector[f32, 3]) -> Vector[f32, 3]:\n"
        "    return select(left < right, left, right)\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="tensor<3xi1>, tensor<3xf32>",
    ),
    _valid_source(
        "LANG-MATH-001",
        "integer-math",
        "integer abs, min, max, clamp, dot, and cross",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(left: Vector[i32, 3], right: Vector[i32, 3]) -> i32:\n"
        "    total = abs(min(left[0], right[0])) + max(left[1], 2) + clamp(left[2], -1, 1)\n"
        "    return total + dot(left, right) + cross(left, right)[0]\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="math.absi",
    ),
    _valid_source(
        "LANG-MATH-001",
        "bool-reductions",
        "any and all of a bool Tensor",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(left: Vector[f32, 3], right: Vector[f32, 3]) -> bool:\n"
        "    return any(left < right) and not all(left == right)\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="arith.ori",
    ),
    _valid_source(
        "LANG-TENSOR-003",
        "rectangular-constructors",
        "Tensor, Vector, and Matrix constructors",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(value: f32) -> Tensor[f32, (2,)]:\n"
        "    vector = Vector([value, 1.0])\n"
        "    matrix = Matrix([[1.0, 0.0], [0.0, 1.0]])\n"
        "    tensor = Tensor([value, 1.0])\n"
        "    return tensor + matmul(matrix, vector)\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected='name = "construct"',
    ),
    _valid_source(
        "LANG-TUPLE-001",
        "construct-index-destructure",
        "Tuple construction, constant indexing, and destructuring",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(value: f32) -> f32:\n"
        "    pair = (value, i32(2))\n"
        "    first, second = pair\n"
        "    return first + f32(second) + pair[0]\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected='"vernon.tuple_create"',
    ),
    _valid_source(
        "LANG-CONTROL-001",
        "structured-statements",
        "if, while, for, and assignment",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(limit: i32) -> i32:\n"
        "    result = 0\n"
        "    for index in range(limit):\n"
        "        if index > 2:\n"
        "            result += index\n"
        "    return result\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected="scf.for",
    ),
    _valid_source(
        "LANG-MATMUL-001",
        "matrix-vector",
        "matmul(Matrix, Vector)",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(matrix: Matrix[f32, 2, 2], vector: Vector[f32, 2]) -> Vector[f32, 2]:\n"
        "    return matmul(matrix, vector)\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected='name = "matmul"',
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-LOD",
        "floating-lod",
        "texture_sample(texture, coordinates, floating_lod)",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(image: Texture['2d', f32], uv: Vector[f32, 2]) -> Vector[f32, 4]:\n"
        "    return texture_sample(image, uv, 1.0)\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected='name = "texture_sample"',
    ),
    _valid_source(
        "LANG-TEXTURE-SIZE",
        "base-and-mip-size",
        "texture_size(texture) and texture_size(texture, lod)",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(image: Texture['2d', f32]) -> Vector[u32, 2]:\n"
        "    base = texture_size(image)\n"
        "    mip = texture_size(image, 1)\n"
        "    return base + mip\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected='name = "texture_size"',
    ),
    _valid_source(
        "LANG-LEGACY-001",
        "canonical-replacements",
        "TensorStorage, TensorView, Tensor, Vector, Matrix, and workgroup_storage",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(output: TensorView[f32, (dyn,), write]) -> None:\n"
        "    local = workgroup_storage(f32, shape=(1,))\n"
        "    output[0] = Vector([local[0]])[0]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "workgroup_memory"}),
        expected='"vernon.workgroup_alloc"',
    ),
    _valid_source(
        "LANG-BARRIER-001",
        "compute-barriers",
        "workgroup_barrier() and storage_barrier()",
        "from vernon_dsl import *\n@kernel\ndef main() -> None:\n    workgroup_barrier()\n    storage_barrier()\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "workgroup_memory"}),
        expected='"vernon.barrier"',
    ),
    _valid_source(
        "LANG-SUBGROUP-001",
        "compute-subgroup-operations",
        "every subgroup intrinsic in a 32-invocation workgroup",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(32, 1, 1))\n"
        "def main(\n"
        "    output: TensorView[u32, (dyn,), write],\n"
        "    gid: Annotated[Vector[u32, 3], builtin('global_invocation_id')],\n"
        ") -> None:\n"
        "    i = gid[0]\n"
        "    flag = i > 4\n"
        "    extremes = subgroup_min(i) + subgroup_max(i)\n"
        "    counts = subgroup_count(flag) + subgroup_exclusive_count(flag)\n"
        "    lanes = subgroup_shuffle(i, subgroup_lane() ^ 1) + subgroup_size()\n"
        "    output[i] = subgroup_add(i) + extremes + counts + lanes\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected=(
            '"vernon.subgroup_reduce"',
            'kind = "umin"',
            'kind = "umax"',
            '"vernon.subgroup_shuffle"',
            '"vernon.subgroup_count"',
            "exclusive",
            '"vernon.subgroup_lane"',
            '"vernon.subgroup_size"',
        ),
    ),
    _valid_source(
        "LANG-TENSOR-003",
        "value-constructors",
        "vd.tensor.eye, zeros and full",
        "from vernon_dsl import *\n"
        "@func\n"
        "def main(scale: f32) -> Matrix[f32, 3, 3]:\n"
        "    return tensor.eye(f32, 3) + tensor.zeros(f32, (3, 3)) + tensor.full(f32, (3, 3), scale)\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset(),
        expected=(
            "arith.constant dense<[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]> : tensor<3x3xf32>",
            "arith.constant dense<0.0> : tensor<3x3xf32>",
            '{name = "construct"}',
        ),
    ),
    _valid_source(
        "LANG-TENSOR-006",
        "dynamic-updates",
        "v.at[i].set(x) and v.at[i].add(x) at lane-dependent indices",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(64, 1, 1))\n"
        "def main(\n"
        "    output: TensorView[f32, (dyn,), write],\n"
        "    gid: Annotated[Vector[u32, 3], builtin('global_invocation_id')],\n"
        ") -> None:\n"
        "    lanes = tensor.zeros(f32, (8,))\n"
        "    for i in range(8):\n"
        "        lanes = lanes.at[(gid[0] + u32(i)) % 8].set(f32(i))\n"
        "    lanes = lanes.at[gid[0] % 8].add(1.0)\n"
        "    output[gid[0]] = lanes[gid[0] % 8]\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected="tensor.insert",
    ),
    _valid_source(
        "LANG-VIEW-008",
        "subtensor-load-store",
        "a[e] loads a 2x2 Tensor and output[e] stores one",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(64, 1, 1))\n"
        "def main(\n"
        "    a: TensorView[f32, (dyn, 2, 2), read],\n"
        "    output: TensorView[f32, (dyn, 2, 2), write],\n"
        "    gid: Annotated[Vector[u32, 3], builtin('global_invocation_id')],\n"
        ") -> None:\n"
        "    m = a[gid[0]]\n"
        "    output[gid[0]] = m * 2.0\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected=MlirOracle(
            required=('{name = "construct"} : (f32, f32, f32, f32) -> tensor<2x2xf32>',),
            counts=(('"vernon.store"', 4),),
        ),
    ),
    _valid_source(
        "LANG-DISPATCH-002",
        "scatter-permutation",
        "scatter(output, destinations[i], values[i])",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(64, 1, 1))\n"
        "def main(\n"
        "    destinations: TensorView[u32, (dyn,), read],\n"
        "    values: TensorView[f32, (dyn,), read],\n"
        "    output: TensorView[f32, (dyn,), write],\n"
        "    gid: Annotated[Vector[u32, 3], builtin('global_invocation_id')],\n"
        ") -> None:\n"
        "    i = gid[0]\n"
        "    if i < values.shape[0]:\n"
        "        scatter(output, destinations[i], values[i])\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected='{distinct} : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()',
    ),
    _valid_source(
        "LANG-BARRIER-002",
        "uniform-loop-bound",
        "workgroup_uniform(shared[0]) bounds a loop of barriers",
        "from vernon_dsl import *\n"
        "@kernel(workgroup_size=(4, 1, 1))\n"
        "def main(\n"
        "    totals: TensorView[i32, (dyn,), read],\n"
        "    output: TensorView[i32, (dyn,), write],\n"
        "    lane: Annotated[Vector[u32, 3], builtin('local_invocation_id')],\n"
        "    group: Annotated[Vector[u32, 3], builtin('workgroup_id')],\n"
        ") -> None:\n"
        "    shared = workgroup_storage(i32, shape=(1,))\n"
        "    if lane[0] == 0:\n"
        "        shared[0] = totals[group[0]]\n"
        "    workgroup_barrier()\n"
        "    count = workgroup_uniform(shared[0])\n"
        "    chunks = 0\n"
        "    for i in range(count):\n"
        "        workgroup_barrier()\n"
        "        chunks = chunks + 1\n"
        "    output[group[0] * 4 + lane[0]] = chunks\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers", "workgroup_memory"}),
        expected=('"vernon.workgroup_uniform"', '"vernon.barrier"'),
    ),
    _valid_source(
        "LANG-ENTRY-002",
        "annotated-signature",
        "fully annotated entry parameters and result",
        "from vernon_dsl import *\n"
        "@kernel\n"
        "def main(value: f32, output: TensorView[f32, (dyn,), write]) -> None:\n"
        "    output[0] = value\n",
        valid_regions=frozenset({"compute"}),
        capabilities=frozenset({"compute", "storage_buffers"}),
        expected="func.func @main",
    ),
    _valid_source(
        "LANG-HELPER-001",
        "deterministic-specialization",
        "unannotated pure helper specialization",
        "from vernon_dsl import *\n"
        "@func\n"
        "def identity(value):\n"
        "    return value\n"
        "@fragment\n"
        "def main(value: f32) -> f32:\n"
        "    return identity(value)\n",
        valid_regions=frozenset({"func", "fragment"}),
        capabilities=frozenset({"graphics"}),
        expected="func.func private @identity__",
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-IMPLICIT",
        "fragment",
        "texture_sample(texture, coordinates)",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(image: Texture['2d', f32], uv: Vector[f32, 2]) -> Vector[f32, 4]:\n"
        "    return texture_sample(image, uv)\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected='name = "texture_sample"',
    ),
    _valid_source(
        "LANG-TEXTURE-SAMPLE-EXPLICIT",
        "fragment",
        "texture_sample(texture, sampler, coordinates)",
        "from vernon_dsl import *\n"
        "@fragment\n"
        "def main(image: Texture['2d', f32], sampler: Sampler, uv: Vector[f32, 2]) -> Vector[f32, 4]:\n"
        "    return texture_sample(image, sampler, uv)\n",
        valid_regions=frozenset({"fragment"}),
        capabilities=frozenset({"graphics", "texture_sampler"}),
        expected='name = "texture_sample"',
    ),
)

HOST_API_CONTRACT_CASES: Final = (
    _valid_source(
        "LANG-STORAGE-001",
        "owning-storage",
        "TensorStorage owns mutable host/runtime storage",
        "import vernon_dsl as vd\nvalue = vd.storage.zeros(dtype=vd.f32, shape=(2,))\n",
        valid_regions=frozenset({"host"}),
        capabilities=frozenset({"storage_buffers"}),
        expected="TensorStorage",
    ),
    _valid_source(
        "LANG-INTEROP-001",
        "raw-buffer-boundary",
        "RawBuffer explicit byte-layout host interop",
        "import numpy as np\n"
        "import vernon_dsl as vd\n"
        "values = np.arange(12, dtype=np.float32).reshape(3, 4)\n"
        "backing = bytearray(values.tobytes())\n"
        "raw = vd.interop.RawBuffer.from_buffer(backing, alignment=4)\n"
        "value = raw.typed_view(\n"
        "    dtype=vd.f32,\n"
        "    shape=(3, 2),\n"
        "    byte_strides=(16, 4),\n"
        "    byte_offset=4,\n"
        "    access='read_write',\n"
        "    layout_units='bytes',\n"
        ")\n",
        valid_regions=frozenset({"host"}),
        capabilities=frozenset({"storage_buffers"}),
        expected="RawBuffer",
    ),
)

_CROSS_REGION_VALUE_SOURCE: Final = """
from vernon_dsl import *

@struct
class Payload:
    value: f32
    vector: Vector[f32, 4]

@func
def helper(value: f32, tensor: Tensor[f32, (2,)]) -> Payload:
    matrix = Matrix([[1.0, 0.0], [0.0, 1.0]])
    return Payload(value + tensor[0] + matrix[0, 0], Vector([value, 0.0, 0.0, 1.0]))

@kernel
def compute_main(output: TensorView[f32, (dyn,), write], value: f32) -> None:
    tensor = Tensor([value, 1.0])
    output[0] = helper(value, tensor).value

@vertex
def vertex_main(value: f32) -> Annotated[Vector[f32, 4], builtin("position")]:
    tensor = Tensor([value, 1.0])
    return helper(value, tensor).vector

@fragment
def fragment_main(value: f32) -> Vector[f32, 4]:
    tensor = Tensor([value, 1.0])
    return helper(value, tensor).vector
"""

_CROSS_REGION_RESOURCE_SOURCE: Final = """
from vernon_dsl import *

@func
def resource_helper(image: Texture["2d", f32], sampler: Sampler) -> None:
    pass

@kernel
def compute_main(
    output: TensorView[f32, (dyn,), write],
    image: Texture["2d", f32],
    sampler: Sampler,
) -> None:
    output[0] = texture_sample(image, sampler, Vector([0.0, 0.0]), 0.0)[0]

@vertex
def vertex_main(
    image: Texture["2d", f32],
    sampler: Sampler,
) -> Annotated[Vector[f32, 4], builtin("position")]:
    return texture_sample(image, sampler, Vector([0.0, 0.0]), 0.0)

@fragment
def fragment_main(image: Texture["2d", f32]) -> Vector[f32, 4]:
    return texture_sample(image, Vector([0.0, 0.0]))
"""

_CROSS_REGION_INTERFACE_SOURCE: Final = """
from vernon_dsl import *

@kernel
def compute_main(
    output: TensorView[u32, (dyn,), write],
    gid: Annotated[Vector[u32, 3], builtin("global_invocation_id")],
) -> None:
    output[0] = gid[0]

@vertex
def vertex_main(
    position: Annotated[Vector[f32, 4], attribute(location=0)],
    scale: Annotated[f32, uniform(set=0, binding=0)],
) -> Annotated[Vector[f32, 4], builtin("position")]:
    return position * scale

@fragment
def fragment_main(
    coordinate: Annotated[Vector[f32, 4], varying()],
    facing: Annotated[bool, builtin("front_facing")],
) -> Vector[f32, 4]:
    return coordinate
"""

CROSS_REGION_FRONTEND_IR_CASES: Final = (
    _valid_source(
        "LANG-SCALAR-001",
        "verified-all-regions",
        "f32 in helper and every entry region",
        _CROSS_REGION_VALUE_SOURCE,
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers"}),
        expected="f32",
    ),
    _valid_source(
        "LANG-TENSOR-001",
        "verified-all-regions",
        "static Tensor values in helper and every entry region",
        _CROSS_REGION_VALUE_SOURCE,
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers"}),
        expected="tensor<2xf32>",
    ),
    _valid_source(
        "LANG-TENSOR-004",
        "verified-all-regions",
        "Vector and Matrix aliases in helper and every entry region",
        _CROSS_REGION_VALUE_SOURCE,
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers"}),
        expected=("tensor<4xf32>", "tensor<2x2xf32>"),
    ),
    _valid_source(
        "LANG-STRUCT-001",
        "verified-all-regions",
        "Struct values in helper and every entry region",
        _CROSS_REGION_VALUE_SOURCE,
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers"}),
        expected='!vernon.struct<"Payload">',
    ),
    _valid_source(
        "LANG-RESOURCE-001",
        "verified-all-regions",
        "Texture and Sampler resources in helper and every entry region",
        _CROSS_REGION_RESOURCE_SOURCE,
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers", "texture_sampler"}),
        expected=("!vernon.texture", "!vernon.sampler"),
    ),
    _valid_source(
        "LANG-RESOURCE-002",
        "verified-all-regions",
        "sampled Texture type in helper and every entry region",
        _CROSS_REGION_RESOURCE_SOURCE,
        valid_regions=DEVICE_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers", "texture_sampler"}),
        expected='!vernon.texture<"2d", f32, "unknown", "sampled">',
    ),
    _valid_source(
        "LANG-INTERFACE-001",
        "verified-entry-regions",
        "legal interface metadata in compute, vertex, and fragment entries",
        _CROSS_REGION_INTERFACE_SOURCE,
        valid_regions=ENTRY_REGIONS,
        capabilities=frozenset({"compute", "graphics", "storage_buffers"}),
        expected=("vernon.builtin", "vernon.interface"),
    ),
    _valid_source(
        "LANG-VIEW-001",
        "verified-helper-region",
        "TensorView parameter in a helper region",
        "from vernon_dsl import *\n"
        "@func\n"
        "def first(values: TensorView[f32, (dyn,), read]) -> f32:\n"
        "    return values[0]\n",
        valid_regions=frozenset({"func"}),
        capabilities=frozenset({"storage_buffers"}),
        expected='!vernon.tensor_view<f32, [-1], "read", "device">',
    ),
)

FRONTEND_IR_SOURCE_CASES: Final = (
    CORE_FRONTEND_IR_SOURCE_CASES + ADDITIONAL_FRONTEND_IR_SOURCE_CASES + CROSS_REGION_FRONTEND_IR_CASES
)

LANGUAGE_CONTRACT_ACCEPTANCES: Final = (
    LanguageContractAcceptance(
        id="language_contract_compute",
        contract_ids=frozenset(
            {
                "LANG-SCALAR-001",
                "LANG-SCALAR-002",
                "LANG-SCALAR-003",
                "LANG-TENSOR-001",
                "LANG-TENSOR-002",
                "LANG-TENSOR-003",
                "LANG-TUPLE-001",
                "LANG-STRUCT-001",
                "LANG-ABI-001",
                "LANG-VIEW-001",
                "LANG-VIEW-002",
                "LANG-ENTRY-001",
                "LANG-HELPER-001",
                "LANG-CONTROL-001",
                "LANG-CONTROL-002",
                "LANG-CONTROL-003",
                "LANG-CONTROL-004",
                "LANG-MATH-001",
                "LANG-MATMUL-001",
                "LANG-BUILTIN-GLOBAL-ID",
                "LANG-PAIR-001",
                "LANG-PAIR-009",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_compute_asset.py:asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True),
        oracle=RuntimeOracle(
            RuntimeOracleKind.FLOAT_BUFFER,
            (3.0, 3.0, 5.0, 11.0, 2.0, 4.0, 2.0, 3.0, 4.0, 11.0, 6.0, 5.0, 3.0, 0.0, 6.0, 3.0, 4.0, 6.0),
        ),
    ),
    LanguageContractAcceptance(
        id="language_contract_graphics_raw",
        contract_ids=frozenset(
            {
                "LANG-ENTRY-001",
                "LANG-INTERFACE-001",
                "LANG-BUILTIN-POSITION",
                "LANG-BUILTIN-VERTEX-INDEX",
                "LANG-BUILTIN-INSTANCE-INDEX",
                "LANG-BUILTIN-FRAG-COORD",
                "LANG-BUILTIN-FRONT-FACING",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_graphics_asset.py:raw_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.GRAPHICS_TRIANGLE, (255, 64, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="language_contract_graphics_generated",
        contract_ids=frozenset(
            {
                "LANG-GENERATED-RESOLUTION",
                "LANG-GENERATED-FRAGMENT-COORD",
                "LANG-GENERATED-FRONT-FACING",
                "LANG-GENERATED-VERTEX-ID",
                "LANG-GENERATED-INSTANCE-ID",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_graphics_asset.py:generated_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.GRAPHICS_TRIANGLE, (255, 64, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="fragment_discard_checker",
        contract_ids=frozenset({"LANG-DISCARD-001", "LANG-GENERATED-FRAGMENT-COORD"}),
        asset_reference="source/tests/fixtures/fragment_discard_asset.py:checker_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.FRAGMENT_DISCARD, (255, 64, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="fragment_discard_loop_and_helper",
        contract_ids=frozenset({"LANG-DISCARD-002", "LANG-GENERATED-RESOLUTION"}),
        asset_reference="source/tests/fixtures/fragment_discard_asset.py:loop_and_helper_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.FRAGMENT_DISCARD, (255, 64, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="fragment_discard_unreachable",
        contract_ids=frozenset({"LANG-DISCARD-003"}),
        asset_reference="source/tests/fixtures/fragment_discard_asset.py:unreachable_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.FRAGMENT_DISCARD, (255, 64, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="sampled_texture",
        contract_ids=frozenset(
            {
                "LANG-RESOURCE-001",
                "LANG-RESOURCE-002",
                "LANG-INTERFACE-001",
                "LANG-TEXTURE-SAMPLE-EXPLICIT",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:explicit_asset",
        requirements=AcceptanceRequirements(graphics=True, texture_sampler_operations=True),
        oracle=RuntimeOracle(RuntimeOracleKind.SAMPLED_PIXEL, (255, 0, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="language_contract_texture_bias",
        contract_ids=frozenset({"LANG-TEXTURE-SAMPLE-BIAS"}),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:bias_asset",
        requirements=AcceptanceRequirements(graphics=True, texture_sampler_operations=True),
        oracle=RuntimeOracle(RuntimeOracleKind.SAMPLED_PIXEL, (255, 0, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="language_contract_texture_pair",
        contract_ids=frozenset(
            {
                "LANG-RESOURCE-001",
                "LANG-RESOURCE-002",
                "LANG-TEXTURE-SAMPLE-LOD",
                "LANG-TEXTURE-SAMPLE-EXPLICIT-LOD",
                "LANG-TEXTURE-SIZE",
                "LANG-PAIR-008",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:pair_asset",
        requirements=AcceptanceRequirements(graphics=True, texture_sampler_operations=True),
        oracle=RuntimeOracle(RuntimeOracleKind.SAMPLED_PIXEL, (255, 0, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="language_contract_texture_implicit",
        contract_ids=frozenset(
            {
                "LANG-RESOURCE-002",
                "LANG-TEXTURE-SAMPLE-IMPLICIT",
                "LANG-TEXTURE-SAMPLE-EXPLICIT-LOD",
                "LANG-PAIR-008",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:implicit_asset",
        requirements=AcceptanceRequirements(graphics=True, texture_sampler_operations=True),
        oracle=RuntimeOracle(RuntimeOracleKind.SAMPLED_PIXEL, (255, 0, 0, 255)),
    ),
    LanguageContractAcceptance(
        id="language_contract_specialization",
        contract_ids=frozenset({"LANG-SPECIALIZE-001", "LANG-PAIR-004"}),
        asset_reference="source/tests/fixtures/language_contract_graphics_asset.py:specialization_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.SPECIALIZATION_PIXELS, (1, 64, 2, 128), specialization="SCALE"),
    ),
    LanguageContractAcceptance(
        id="language_contract_type_specialization",
        contract_ids=frozenset({"LANG-SPECIALIZE-001", "LANG-PAIR-004"}),
        asset_reference="source/tests/fixtures/language_contract_graphics_asset.py:type_specialization_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(
            RuntimeOracleKind.TYPE_SPECIALIZATION_PIXELS,
            (255, 64),
            specialization="SURFACE",
            variant_values=(
                "source.tests.fixtures.language_contract_graphics_asset:Warm",
                "source.tests.fixtures.language_contract_graphics_asset:Cool",
            ),
        ),
    ),
    LanguageContractAcceptance(
        id="language_contract_format_specialization",
        contract_ids=frozenset({"LANG-SPECIALIZE-001", "LANG-COLOR-TARGET"}),
        asset_reference="source/tests/fixtures/language_contract_graphics_asset.py:format_specialization_asset",
        requirements=AcceptanceRequirements(graphics=True),
        # Red 0.25 stores as 64 in rgba8_unorm and, sRGB-encoded, as 137 in rgba8_srgb.
        oracle=RuntimeOracle(
            RuntimeOracleKind.FORMAT_SPECIALIZATION_PIXELS,
            (64, 137),
            specialization="TARGET",
            variant_values=("rgba8_unorm", "rgba8_srgb"),
        ),
    ),
    LanguageContractAcceptance(
        id="storage_texture",
        contract_ids=frozenset({"LANG-RESOURCE-002", "LANG-TEXTURE-STORAGE"}),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:storage_asset",
        requirements=AcceptanceRequirements(compute=True, storage_texture=True),
        oracle=RuntimeOracle(RuntimeOracleKind.STORAGE_TEXEL, (1.0, 1.0, 1.0, 1.0)),
    ),
    LanguageContractAcceptance(
        id="compute_sampled_texture",
        contract_ids=frozenset({"LANG-RESOURCE-002", "LANG-TEXTURE-SAMPLE-EXPLICIT-LOD"}),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:compute_sample_asset",
        requirements=AcceptanceRequirements(compute=True, texture_sampler_operations=True),
        oracle=RuntimeOracle(RuntimeOracleKind.COMPUTE_SAMPLED_TEXELS, (0.1, 0.3, 0.7, 1.0)),
    ),
    LanguageContractAcceptance(
        id="texel_fetch",
        contract_ids=frozenset({"LANG-TEXTURE-FETCH", "LANG-COLOR-TARGET"}),
        asset_reference="source/tests/fixtures/language_contract_texture_asset.py:fetch_asset",
        requirements=AcceptanceRequirements(graphics=True, texture_sampler_operations=True),
        oracle=RuntimeOracle(
            RuntimeOracleKind.TEXEL_FETCH,
            (
                0xFFFFFFFF,
                (1 << 24) + 1,
                (1 << 31) + 3,
                7,
                0,
                (1 << 24) + 5,
                0x89ABCDEF,
                11,
                0x7FFFFFFF,
                (1 << 25) + 1,
                13,
                0xFEDCBA98,
                17,
                (1 << 24) + 19,
                0x80000000,
                23,
            ),
            parameter="identifiers",
        ),
    ),
    LanguageContractAcceptance(
        id="synchronization",
        contract_ids=frozenset(
            {
                "LANG-WORKGROUP-001",
                "LANG-ATOMIC-001",
                "LANG-BARRIER-001",
                "LANG-BUILTIN-LOCAL-ID",
                "LANG-BUILTIN-WORKGROUP-ID",
            }
        ),
        asset_reference="source/tests/fixtures/synchronization_program_asset.py:asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True),
        oracle=RuntimeOracle(
            RuntimeOracleKind.SYNCHRONIZATION,
            (0, 1, 2, 3, 100, 101, 102, 103, 4, 104),
        ),
        suite=AcceptanceSuite.SYNCHRONIZATION,
    ),
    LanguageContractAcceptance(
        id="aggregate_publication",
        contract_ids=frozenset(
            {
                "LANG-WORKGROUP-001",
                "LANG-ATOMIC-001",
                "LANG-BARRIER-001",
                "LANG-VIEW-007",
                "LANG-PAIR-006",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_synchronization_asset.py:aggregate_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, f32_atomic_add=True),
        oracle=RuntimeOracle(RuntimeOracleKind.FLOAT_BUFFER, (2.5,)),
    ),
    LanguageContractAcceptance(
        id="floating_contention",
        contract_ids=frozenset(
            {
                "LANG-WORKGROUP-001",
                "LANG-ATOMIC-001",
                "LANG-ATOMIC-002",
                "LANG-BARRIER-001",
                "LANG-PAIR-007",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_synchronization_asset.py:floating_asset",
        requirements=AcceptanceRequirements(
            compute=True,
            storage_buffers=True,
            device_atomics=True,
            f32_atomic_add=True,
        ),
        oracle=RuntimeOracle(RuntimeOracleKind.FLOAT_BUFFER, (16.0, 16.0), parameter="device", grid=(4, 1, 1)),
    ),
    LanguageContractAcceptance(
        id="helper_contention",
        contract_ids=frozenset({"LANG-HELPER-001", "LANG-ATOMIC-002", "LANG-BARRIER-001"}),
        asset_reference="source/tests/fixtures/language_contract_synchronization_asset.py:helper_asset",
        requirements=AcceptanceRequirements(
            compute=True,
            storage_buffers=True,
            device_atomics=True,
            f32_atomic_add=True,
        ),
        oracle=RuntimeOracle(RuntimeOracleKind.FLOAT_BUFFER, (16.0, 16.0), parameter="device", grid=(4, 1, 1)),
    ),
    LanguageContractAcceptance(
        id="structured_view",
        contract_ids=frozenset(
            {
                "LANG-ABI-001",
                "LANG-VIEW-006",
                "LANG-VIEW-007",
                "LANG-INTEROP-001",
                "LANG-PAIR-002",
                "LANG-PAIR-003",
                "LANG-PAIR-005",
                "LANG-PAIR-013",
                "LANG-VIEW-003",
                "LANG-VIEW-005",
            }
        ),
        asset_reference="source/tests/fixtures/language_contract_view_asset.py:asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True),
        oracle=RuntimeOracle(RuntimeOracleKind.STRUCTURED_VIEW, (3.0, 5.0, 7.0, 10.0)),
    ),
    LanguageContractAcceptance(
        id="module_program",
        contract_ids=frozenset(
            {
                "LANG-SCALAR-001",
                "LANG-TENSOR-001",
                "LANG-STORAGE-001",
                "LANG-VIEW-001",
                "LANG-PROGRAM-001",
                "LANG-AD-001",
                "LANG-AD-002",
                "LANG-AD-004",
            }
        ),
        asset_reference="source/tests/fixtures/module_program_cooked_asset.py:asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.MODULE_VJP, (9.0, 6.0, 12.0)),
        suite=AcceptanceSuite.MODULE_PROGRAM,
    ),
    LanguageContractAcceptance(
        id="gpu_autodiff",
        contract_ids=frozenset({"LANG-AD-001", "LANG-AD-002"}),
        asset_reference="source/tests/fixtures/autodiff_gpu_no_tape_asset.py:asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.NO_TAPE_VJP, (4.0, 9.0, 25.0, 49.0, 4.0, 6.0, 10.0, 14.0)),
        suite=AcceptanceSuite.GPU_AUTODIFF,
    ),
    LanguageContractAcceptance(
        id="gpu_autodiff_non_power_of_two",
        contract_ids=frozenset({"LANG-AD-001", "LANG-AD-002"}),
        asset_reference="source/tests/fixtures/autodiff_gpu_non_power_of_two_asset.py:asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.REDUCTION_VJP, (2396288.0,)),
        suite=AcceptanceSuite.GPU_AUTODIFF,
    ),
    LanguageContractAcceptance(
        id="gpu_autodiff_static",
        contract_ids=frozenset({"LANG-AD-001", "LANG-AD-003"}),
        asset_reference="source/tests/fixtures/autodiff_gpu_tape_asset.py:static_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.STATIC_VJP, (2.5, 24.0, -26.0)),
        suite=AcceptanceSuite.GPU_AUTODIFF,
    ),
    LanguageContractAcceptance(
        id="gpu_autodiff_dynamic",
        contract_ids=frozenset({"LANG-AD-003", "LANG-CONTROL-004", "LANG-PAIR-010"}),
        asset_reference="source/tests/fixtures/autodiff_gpu_tape_asset.py:dynamic_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.DYNAMIC_VJP, (11.0, 104.0)),
        suite=AcceptanceSuite.GPU_AUTODIFF,
    ),
    LanguageContractAcceptance(
        id="signed_stride_vjp",
        contract_ids=frozenset({"LANG-AD-002", "LANG-VIEW-004", "LANG-PAIR-011"}),
        asset_reference="source/tests/fixtures/language_contract_vjp_asset.py:signed_stride_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.SIGNED_STRIDE_VJP, (13.0, 0.0, 4.0, 0.0, 6.0)),
    ),
    LanguageContractAcceptance(
        id="fan_out_vjp",
        contract_ids=frozenset({"LANG-PROGRAM-001", "LANG-AD-001", "LANG-PAIR-012"}),
        asset_reference="source/tests/fixtures/language_contract_vjp_asset.py:fan_out_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True, program_vjp=True),
        oracle=RuntimeOracle(RuntimeOracleKind.FAN_OUT_VJP, (4.0, 8.0, 28.0)),
    ),
    LanguageContractAcceptance(
        id="reused_stage",
        contract_ids=frozenset({"LANG-PROGRAM-001"}),
        asset_reference="source/tests/fixtures/module_architecture_program_asset.py:reused_stage_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True),
        oracle=RuntimeOracle(RuntimeOracleKind.REUSED_STAGE, (3.0, 4.0, 5.0, 6.0)),
        suite=AcceptanceSuite.MODULE_PROGRAM,
    ),
    LanguageContractAcceptance(
        id="tensor_view_chain",
        contract_ids=frozenset({"LANG-VIEW-001", "LANG-VIEW-002", "LANG-PROGRAM-001"}),
        asset_reference="source/tests/fixtures/module_architecture_program_asset.py:tensor_view_chain_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True),
        oracle=RuntimeOracle(RuntimeOracleKind.TENSOR_VIEW_CHAIN, (8.0,)),
        suite=AcceptanceSuite.MODULE_PROGRAM,
    ),
    LanguageContractAcceptance(
        id="dynamic_shape_grid",
        contract_ids=frozenset(
            {
                "LANG-TENSOR-005",
                "LANG-VIEW-004",
                "LANG-DISPATCH-001",
                "LANG-BUILTIN-GLOBAL-ID",
                "LANG-PAIR-014",
            }
        ),
        asset_reference="source/tests/fixtures/module_architecture_program_asset.py:dynamic_shape_grid_asset",
        requirements=AcceptanceRequirements(compute=True, storage_buffers=True),
        oracle=RuntimeOracle(RuntimeOracleKind.DYNAMIC_SHAPE_GRID, (2.0, 6.0)),
        suite=AcceptanceSuite.MODULE_PROGRAM,
    ),
    LanguageContractAcceptance(
        id="module_graphics",
        contract_ids=frozenset({"LANG-ENTRY-001", "LANG-INTERFACE-001", "LANG-BUILTIN-POSITION"}),
        asset_reference="source/tests/fixtures/module_graphics_program_asset.py:graphics_asset",
        requirements=AcceptanceRequirements(graphics=True),
        oracle=RuntimeOracle(RuntimeOracleKind.GRAPHICS_TRIANGLE, (255, 64, 0, 255)),
        suite=AcceptanceSuite.MODULE_GRAPHICS,
    ),
    LanguageContractAcceptance(
        id="module_mixed",
        contract_ids=frozenset({"LANG-ENTRY-001", "LANG-BUILTIN-GLOBAL-ID"}),
        asset_reference="source/tests/fixtures/module_graphics_program_asset.py:mixed_asset",
        requirements=AcceptanceRequirements(compute=True, graphics=True, storage_buffers=True),
        oracle=RuntimeOracle(RuntimeOracleKind.MIXED_COMPUTE_GRAPHICS, (255, 64, 0, 255)),
        suite=AcceptanceSuite.MODULE_GRAPHICS,
    ),
)

_LANGUAGE_CONTRACT_CASES: Final = (
    TYPE_PARSER_VALID_CASES
    + TYPE_PARSER_INVALID_CASES
    + METADATA_VALID_CASES
    + METADATA_INVALID_CASES
    + BUILTIN_INVALID_CASES
    + TEXTURE_OPERATION_VALID_CASES
    + TEXTURE_OPERATION_INVALID_CASES
    + ATOMIC_INVALID_CASES
    + WORKGROUP_INVALID_CASES
    + FRAGMENT_DISCARD_VALID_CASES
    + FRAGMENT_DISCARD_INVALID_CASES
    + SYNCHRONIZATION_VALID_CASES
    + TENSOR_VIEW_VALID_CASES
    + TENSOR_VIEW_INVALID_CASES
    + DISPATCH_CONTRACT_CASES
    + PROGRAM_AUTODIFF_CASES
    + TENSOR_ELEMENT_INVALID_CASES
    + STRUCT_FIELD_INVALID_CASES
    + SCALAR_CONVERSION_INVALID_CASES
    + HELPER_SPECIALIZATION_INVALID_CASES
    + TUPLE_INDEX_INVALID_CASES
    + ENTRY_SIGNATURE_INVALID_CASES
    + INFERENCE_STATEMENT_INVALID_CASES
    + INFERENCE_CALL_INVALID_CASES
    + LEGACY_FRONTEND_INVALID_CASES
    + RAW_BUILTIN_VALID_CASES
    + GENERATED_BUILTIN_VALID_CASES
    + FRONTEND_IR_SOURCE_CASES
    + FRONTEND_BOUNDARY_CASES
    + HOST_CONTRACT_CASES
    + SPECIALIZED_FRONTEND_IR_CASES
    + STATIC_LOOP_INVALID_CASES
    + PAIRWISE_IR_SOURCE_CASES
    + PAIRWISE_SPECIALIZED_CASES
    + HOST_API_CONTRACT_CASES
)


@dataclass(frozen=True)
class LanguageContractRegistry:
    cases: tuple[LanguageContractCase, ...]
    acceptances: tuple[LanguageContractAcceptance, ...]


LANGUAGE_CONTRACT_REGISTRY: Final = LanguageContractRegistry(
    cases=_LANGUAGE_CONTRACT_CASES,
    acceptances=LANGUAGE_CONTRACT_ACCEPTANCES,
)

CONTRACT_CASE_GROUPS: Final = {
    "TYPE_PARSER_VALID_CASES": TYPE_PARSER_VALID_CASES,
    "TYPE_PARSER_INVALID_CASES": TYPE_PARSER_INVALID_CASES,
    "METADATA_VALID_CASES": METADATA_VALID_CASES,
    "METADATA_INVALID_CASES": METADATA_INVALID_CASES,
    "BUILTIN_INVALID_CASES": BUILTIN_INVALID_CASES,
    "READONLY_ATOMIC_INVALID_CASES": READONLY_ATOMIC_INVALID_CASES,
    "FRAGMENT_DISCARD_VALID_CASES": FRAGMENT_DISCARD_VALID_CASES,
    "FRAGMENT_DISCARD_INVALID_CASES": FRAGMENT_DISCARD_INVALID_CASES,
    "RAW_BUILTIN_VALID_CASES": RAW_BUILTIN_VALID_CASES,
    "GENERATED_BUILTIN_VALID_CASES": GENERATED_BUILTIN_VALID_CASES,
    "FRONTEND_IR_SOURCE_CASES": FRONTEND_IR_SOURCE_CASES,
    "FRONTEND_BOUNDARY_CASES": FRONTEND_BOUNDARY_CASES,
    "STATIC_LOOP_INVALID_CASES": STATIC_LOOP_INVALID_CASES,
    "PAIRWISE_IR_SOURCE_CASES": PAIRWISE_IR_SOURCE_CASES,
    "TENSOR_ELEMENT_INVALID_CASES": TENSOR_ELEMENT_INVALID_CASES,
    "STRUCT_FIELD_INVALID_CASES": STRUCT_FIELD_INVALID_CASES,
    "SCALAR_CONVERSION_INVALID_CASES": SCALAR_CONVERSION_INVALID_CASES,
    "HELPER_SPECIALIZATION_INVALID_CASES": HELPER_SPECIALIZATION_INVALID_CASES,
    "TUPLE_INDEX_INVALID_CASES": TUPLE_INDEX_INVALID_CASES,
    "ENTRY_SIGNATURE_INVALID_CASES": ENTRY_SIGNATURE_INVALID_CASES,
    "INFERENCE_STATEMENT_INVALID_CASES": INFERENCE_STATEMENT_INVALID_CASES,
    "INFERENCE_CALL_INVALID_CASES": INFERENCE_CALL_INVALID_CASES,
    "LEGACY_FRONTEND_INVALID_CASES": LEGACY_FRONTEND_INVALID_CASES,
}


def cases_for_contract(contract_id: str) -> tuple[LanguageContractCase, ...]:
    return tuple(case for case in LANGUAGE_CONTRACT_REGISTRY.cases if case.contract_id == contract_id)


def case_by_id(case_id: str) -> LanguageContractCase:
    matches = tuple(case for case in LANGUAGE_CONTRACT_REGISTRY.cases if case.id == case_id)
    if len(matches) != 1:
        raise KeyError(case_id)
    return matches[0]


def audit_case_registry(inventory_contract_ids: frozenset[str] | None = None) -> None:
    ids = [case.id for case in LANGUAGE_CONTRACT_REGISTRY.cases]
    duplicates = sorted(case_id for case_id in set(ids) if ids.count(case_id) > 1)
    if duplicates:
        raise AssertionError(f"duplicate language contract case IDs: {duplicates}")
    builtin_names = {name for _, name in BUILTIN_NAMES_BY_CONTRACT}
    if builtin_names != BUILTIN_CONTRACTS.keys():
        raise AssertionError("language builtin cases do not match the canonical shader builtin registry")
    if inventory_contract_ids is not None:
        unknown_contract_ids = {case.contract_id for case in LANGUAGE_CONTRACT_REGISTRY.cases} - inventory_contract_ids
        if unknown_contract_ids:
            raise AssertionError(f"cases reference unknown contract IDs: {sorted(unknown_contract_ids)}")
    for case in LANGUAGE_CONTRACT_REGISTRY.cases:
        if not case.source_construct:
            raise AssertionError(f"{case.id} has no source construct")
        if not case.valid_regions and not case.invalid_regions:
            raise AssertionError(f"{case.id} has no applicable region")
        unknown_regions = (case.valid_regions | case.invalid_regions) - KNOWN_REGIONS
        if unknown_regions:
            raise AssertionError(f"{case.id} has unknown regions: {sorted(unknown_regions)}")
        unknown_capabilities = case.capabilities - KNOWN_CAPABILITIES
        if unknown_capabilities:
            raise AssertionError(f"{case.id} has unknown capabilities: {sorted(unknown_capabilities)}")
        if case.expected_diagnostic is None and not case.valid_regions:
            raise AssertionError(f"{case.id} has no expected diagnostic")
        if case.expected_diagnostic is not None:
            re.compile(case.expected_diagnostic)
