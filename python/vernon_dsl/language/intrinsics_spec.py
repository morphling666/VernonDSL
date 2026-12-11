"""Single authoritative registry of portable VernonDSL intrinsics shared by GPU and Host frontends.

Every portable math, classification, reduction, selection, and linear-algebra intrinsic is defined once here.
`frontend/inference_core.py`, `frontend/lowering.py`, `hostlang/frontend.py`, `hostlang/llvm_emitter.py`,
and `intrinsics.py` all align to this specification (see `specs/language/unified_contract.md` §2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MathIntrinsicSpec:
    """Signature specification for a portable math intrinsic."""

    name: str
    arity: int
    float_only: bool
    operand_desc: str


# Each math intrinsic's operand count, whether operands must be floating-point (else any numeric type),
# and what operand shape kind it accepts: "argument"/"arguments" take scalars or Tensors, the others Tensors only.
MATH_INTRINSICS: dict[str, MathIntrinsicSpec] = {
    **{
        name: MathIntrinsicSpec(name, 1, True, "argument")
        for name in (
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "tanh",
            "exp",
            "log",
            "sqrt",
            "rsqrt",
            "floor",
            "ceil",
            "round",
            "trunc",
        )
    },
    **{name: MathIntrinsicSpec(name, 1, False, "argument") for name in ("abs", "sign")},
    **{name: MathIntrinsicSpec(name, 2, True, "arguments") for name in ("atan2", "pow")},
    **{name: MathIntrinsicSpec(name, 2, False, "arguments") for name in ("min", "max")},
    "fma": MathIntrinsicSpec("fma", 3, True, "arguments"),
    "clamp": MathIntrinsicSpec("clamp", 3, False, "arguments"),
    "normalize": MathIntrinsicSpec("normalize", 1, True, "Tensor"),
    "norm": MathIntrinsicSpec("norm", 1, True, "Tensor"),
    "reflect": MathIntrinsicSpec("reflect", 2, True, "Tensors"),
    "dot": MathIntrinsicSpec("dot", 2, False, "Tensors"),
    "cross": MathIntrinsicSpec("cross", 2, False, "three-component vectors"),
}

# Tuple view used by inference for fast unpacking: (arity, float_only, operand_desc).
MATH_SIGNATURES: dict[str, tuple[int, bool, str]] = {
    name: (spec.arity, spec.float_only, spec.operand_desc) for name, spec in MATH_INTRINSICS.items()
}

CLASSIFICATION_INTRINSICS: frozenset[str] = frozenset({"isnan", "isfinite"})
REDUCTION_INTRINSICS: frozenset[str] = frozenset({"any", "all"})
SELECTION_INTRINSICS: frozenset[str] = frozenset({"select"})
LINALG_INTRINSICS: frozenset[str] = frozenset({"matmul"})

# Complete set of portable intrinsics supported identically in GPU kernels/pipelines AND HostLang.
PORTABLE_INTRINSICS: frozenset[str] = (
    frozenset(MATH_INTRINSICS)
    | CLASSIFICATION_INTRINSICS
    | REDUCTION_INTRINSICS
    | SELECTION_INTRINSICS
    | LINALG_INTRINSICS
)

__all__ = [
    "CLASSIFICATION_INTRINSICS",
    "LINALG_INTRINSICS",
    "MATH_INTRINSICS",
    "MATH_SIGNATURES",
    "MathIntrinsicSpec",
    "PORTABLE_INTRINSICS",
    "REDUCTION_INTRINSICS",
    "SELECTION_INTRINSICS",
]
