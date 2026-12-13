"""Lowers typed Host programs to textual LLVM IR.

Every Host function, exported or internal, has one convention: it returns an `i32` status, zero on success, takes
scalars and handles by value and aggregates by pointer, and writes its result through a trailing pointer. Each
operand is converted to the type its operation was typed at. Locals live in entry-block allocas that `mem2reg`
promotes.

Scalar rules, the same for every AOT target:

- integers wrap at their width (`add`, `sub`, `mul` without nsw/nuw);
- integer `/` is true division in floating point, `//` and `%` floor for signed and truncate for unsigned
  operands, a zero divisor fails with DIVISION_BY_ZERO, and MIN // -1 wraps to MIN;
- float to integer conversion truncates and saturates, NaN converting to zero (`fptosi.sat`, `fptoui.sat`), and
  float to bool is `fcmp une x, 0`, so NaN is true;
- float arithmetic rounds in the operand width and is never contracted into fused operations;
- float `%` takes the sign of the divisor as CPython does, and every comparison involving NaN is false, `!=`
  included (`fcmp one`), as in device code;
- `min`/`max` select by `olt`/`ogt`, so a NaN first operand yields the second;
- index and range-step failures return INDEX_OUT_OF_RANGE and INVALID_RANGE_STEP.

Transcendental functions call the platform libm and are only as portable as it is.

The C ABI of externs is lowered here because LLVM leaves aggregate argument passing to the frontend. The only
by-value aggregate is a str argument, `{const char *, uint64_t}`; handles are single-field structs that every
supported ABI passes as their uint64_t.

A list or str class field is a `%vh.list` record, `{data, size, capacity}`, and a dict field a `%vh.dict` record,
which only VernonRuntime's dict functions change, given the type's `vh.dict_layout` constant. A TensorStorage field
or local is a `{data, [rank x i64] shape}` record of dense row-major elements. Growing and creating call
VernonRuntime with the allocator in the module's `vh.allocator` slot, and a type owning memory gets a generated
`vh.fini.<type>`; a module using no container references neither.
"""

from __future__ import annotations

import ast
import itertools
import struct
from dataclasses import dataclass

from ..frontend.model import ConcreteType
from ..frontend.type_solver import common_type, resolve_variant_member
from ..language.ast_utils import call_name, dotted_name, tensor_update_parts
from ..language.slicing import AxisIndex, AxisRange, AxisSelection, is_slicing, plan_selection
from .format_spec import FormatSpec, parse_format_spec, spec_text, value_kind
from .layout import (
    OWNED_KINDS,
    TRANSFERRED_KINDS,
    StructFields,
    dict_entry,
    layout,
    members,
    pack,
    storage_rank,
    tensor_count,
    transfer_record,
    variant_layout,
)
from .model import (
    ExternAbi,
    HostConstTable,
    HostExtern,
    HostFunctionInfo,
    HostProgram,
    HostStatus,
    HostVariant,
    reached_nodes,
)
from .values import element_of, key_of, literal_value

_BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.Pow: "pow",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
    ast.LShift: "shl",
    ast.RShift: "shr",
}
_COMPARE = {ast.Eq: "eq", ast.NotEq: "noteq", ast.Lt: "lt", ast.LtE: "lte", ast.Gt: "gt", ast.GtE: "gte"}
_FLOAT_PREDICATES = {"eq": "oeq", "noteq": "one", "lt": "olt", "lte": "ole", "gt": "ogt", "gte": "oge"}
_SIGNED_PREDICATES = {"eq": "eq", "noteq": "ne", "lt": "slt", "lte": "sle", "gt": "sgt", "gte": "sge"}
_UNSIGNED_PREDICATES = {"eq": "eq", "noteq": "ne", "lt": "ult", "lte": "ule", "gt": "ugt", "gte": "uge"}
_SWIZZLE = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}
_CAST_NAMES = frozenset({"bool", "int", "float", "i32", "u32", "i64", "u64", "f32", "f64"})
_LLVM_SCALARS = {"bool": "i1", "i32": "i32", "u32": "i32", "i64": "i64", "u64": "i64", "f32": "float", "f64": "double"}
_BITS = {"i32": 32, "u32": 32, "i64": 64, "u64": 64}
# Locals holding a record the function owns, zeroed at entry and released by every exit.
_OWNED_LOCAL_KINDS = frozenset({"str", "storage", "list", "dict"})


def _is_niche_opt(value_type: ConcreteType) -> bool:
    return value_type.kind == "optional" and element_of(value_type).kind == "handle"


def _is_owned_opt(value_type: ConcreteType) -> bool:
    return value_type.kind == "optional" and element_of(value_type).kind == "str"


_UNARY_INTRINSICS = {
    "sqrt": "sqrt",
    "floor": "floor",
    "ceil": "ceil",
    # rint rounds half to even in the default rounding mode; roundeven needs SSE4.1 and the MSVC CRT has no roundevenf.
    "round": "rint",
    "trunc": "trunc",
    "sin": "sin",
    "cos": "cos",
    "exp": "exp",
    "log": "log",
}
_LIBM = {
    "acos": ("acosf", "acos"),
    "asin": ("asinf", "asin"),
    "atan": ("atanf", "atan"),
    "tan": ("tanf", "tan"),
    "tanh": ("tanhf", "tanh"),
    "atan2": ("atan2f", "atan2"),
}
_UNARY_FLOAT = frozenset({"sqrt", "rsqrt", "floor", "ceil", "round", "trunc", "sin", "cos", "exp", "log", *_LIBM}) - {
    "atan2"
}


@dataclass(frozen=True)
class TargetAbi:
    """The C calling convention facts the emitter needs, derived from a normalized target triple."""

    triple: str
    kind: str

    @classmethod
    def from_triple(cls, triple: str) -> "TargetAbi":
        arch = triple.split("-", 1)[0]
        if arch in {"x86_64", "amd64"}:
            return cls(triple, "win64" if "windows" in triple or "win32" in triple else "sysv")
        if arch in {"aarch64", "arm64", "arm64e"}:
            return cls(triple, "aarch64")
        if arch == "wasm32":
            return cls(triple, "wasm32")
        raise ValueError(f"Host AOT does not support target '{triple}'")


def _is_float(name: str) -> bool:
    return name in {"f32", "f64"}


def _float_literal(value: float, name: str) -> str:
    # LLVM spells float constants as the hex of the equivalent double; f32 values are exactly representable there.
    return "0x%016X" % struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def _int_literal(value: int, name: str) -> str:
    bits = _BITS[name]
    value &= (1 << bits) - 1
    return str(value - (1 << bits) if value >= 1 << (bits - 1) else value)


def type_descriptor(value_type: ConcreteType) -> str:
    """The reflection descriptor symbol of a named type, which code references before the table is emitted."""

    return f'@"vh.type.{value_type.kind}.{value_type.name}"'


def _call_name(node: ast.Call) -> str:
    return call_name(node.func)


def _copied(node: ast.expr) -> ast.expr | None:
    """What a copy, `x.copy()` or `deepcopy(x)`, copies; None when `node` is no copy. Typing has resolved method
    calls on classes to helpers, so an attribute call `copy` is a container's."""

    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Attribute) and node.func.attr == "copy" and not node.args:
        return node.func.value
    if dotted_name(node.func) in {"deepcopy", "copy.deepcopy"} and len(node.args) == 1:
        return node.args[0]
    return None


class _ModuleFields:
    """Struct-field and variant-arm lookup shared by `ModuleEmitter`, `layout`, and `reflect`."""

    def __init__(
        self,
        fields_by_struct: dict[str, tuple[tuple[str, ConcreteType], ...]],
        variant_arms_by_name: dict[str, tuple[tuple[str, ConcreteType], ...]],
    ):
        self._fields = fields_by_struct
        self._variants = variant_arms_by_name

    def __call__(self, name: str) -> tuple[tuple[str, ConcreteType], ...]:
        return self._fields[name]

    def variant_arms(self, name: str) -> tuple[tuple[str, ConcreteType], ...]:
        return self._variants[name]


class ModuleEmitter:
    def __init__(self, abi: TargetAbi, prefix: str, asset_id: str | None = None, module_name: str | None = None):
        self.abi = abi
        self.prefix = prefix
        self.asset_id = asset_id
        self.module_name = module_name
        self.type_lines: dict[str, str] = {
            "vh.list": "%vh.list = type { i64, i64, i64 }",
            "vh.dict": "%vh.dict = type { i64, i64, i64, i64, i64, i64 }",
        }
        # The allocator slot the table's `allocator` points at: containers take memory from what it holds.
        self.global_lines: list[str] = ['@"vh.allocator" = internal global ptr null, align 8']
        self.declarations: dict[str, str] = {}
        self.function_text: dict[str, str] = {}
        self.exports: dict[str, str] = {}
        self.strings: dict[bytes, str] = {}
        self.fields_by_struct: dict[str, tuple[tuple[str, ConcreteType], ...]] = {}
        self.variants: dict[str, HostVariant] = {}
        self.variant_arms_by_name: dict[str, tuple[tuple[str, ConcreteType], ...]] = {}
        self.place_types: set[str] = set()
        self.fields = _ModuleFields(self.fields_by_struct, self.variant_arms_by_name)
        self.programs: list[HostProgram] = []
        # By program identity: the index that qualifies its internal function names, and its public symbols.
        self.program_index: dict[int, tuple[int, frozenset[str]]] = {}

    # Types.

    def memory_type(self, value_type: ConcreteType) -> str:
        kind = value_type.kind
        if kind == "scalar":
            return "i8" if value_type.name == "bool" else _LLVM_SCALARS[value_type.name]
        if kind == "handle":
            return "i64"
        if kind in {"enum", "host_error"}:
            return "i32"
        if kind == "optional":
            inner = element_of(value_type)
            if inner.kind == "handle":
                return "i64"
            return f"{{ i8, {self.memory_type(inner)} }}"
        if kind == "tensor":
            return f"[{tensor_count(value_type)} x {self.memory_type(element_of(value_type))}]"
        if kind == "struct":
            return f'%"struct.{value_type.name}"'
        if kind == "variant":
            return f'%"variant.{value_type.name}"'
        if kind == "tuple":
            return "{ " + ", ".join(self.memory_type(item) for item in members(value_type, self.fields)) + " }"
        if kind == "dict":
            return "%vh.dict"
        if kind == "storage":
            return f"{{ i64, [{storage_rank(value_type)} x i64] }}"
        if kind in OWNED_KINDS:
            return "%vh.list"
        raise ValueError(f"{value_type.spelling} has no Host representation")

    # Containers.

    def owns_memory(self, value_type: ConcreteType) -> bool:
        if value_type.kind in OWNED_KINDS:
            return True
        if value_type.kind == "optional":
            return self.owns_memory(element_of(value_type))
        if value_type.kind == "variant":
            return any(self.owns_memory(arm_type) for _, arm_type in self.variant_arms_by_name[value_type.name])
        return value_type.kind == "struct" and any(self.owns_memory(field) for _, field in self.fields(value_type.name))

    def is_owned_value(self, value_type: ConcreteType) -> bool:
        """Whether a value-semantics type (`Optional[T]` or owning non-place union) transitively owns heap memory."""
        if value_type.kind == "optional":
            inner = element_of(value_type)
            return inner.name not in self.place_types and self.owns_memory(inner)
        return value_type.kind == "variant" and value_type.name not in self.place_types and self.owns_memory(value_type)

    def element_layout(self, value_type: ConcreteType) -> tuple[int, int]:
        """The size and alignment of one element of a list, or of a str's bytes."""

        if value_type.kind == "str":
            return 1, 1
        element = layout(element_of(value_type), self.fields)
        return element.size, element.alignment

    def container_runtime(self, function: str) -> str:
        if function == "reserve":
            self.declare(
                "vernonRuntimeHostListReserve", "declare i32 @vernonRuntimeHostListReserve(ptr, i64, i64, i64, ptr)"
            )
            return "@vernonRuntimeHostListReserve"
        self.declare("vernonRuntimeHostListRelease", "declare void @vernonRuntimeHostListRelease(ptr, i64, i64, ptr)")
        return "@vernonRuntimeHostListRelease"

    def storage_runtime(self, function: str) -> str:
        """VernonRuntime's `vernonRuntimeHostStorage<function>`, declared on first use."""

        result, parameters = {
            "Allocate": ("i32", "ptr, i32, ptr, i64, i64, ptr"),
            "Release": ("void", "ptr, i32, i64, i64, ptr"),
            "Fill": ("void", "ptr, i32, ptr, i64"),
        }[function]
        name = f"vernonRuntimeHostStorage{function}"
        self.declare(name, f"declare {result} @{name}({parameters})")
        return f"@{name}"

    def storage_element_size(self, value_type: ConcreteType) -> int:
        """The size of a storage's element."""

        return layout(element_of(value_type), self.fields).size

    def storage_element_layout(self, value_type: ConcreteType) -> tuple[int, int]:
        """The (size, alignment) of a storage's element."""

        elem = layout(element_of(value_type), self.fields)
        return elem.size, elem.alignment

    def dict_runtime(self, function: str) -> str:
        """VernonRuntime's `vernonRuntimeHostDict<function>`, declared on first use."""

        result, parameters = {
            "Find": ("i64", "ptr, ptr, ptr"),
            "Insert": ("i32", "ptr, ptr, ptr, ptr, ptr"),
            "Remove": ("i32", "ptr, ptr, ptr, ptr"),
            "Clear": ("void", "ptr, ptr, ptr"),
            "Release": ("void", "ptr, ptr, ptr"),
        }[function]
        name = f"vernonRuntimeHostDict{function}"
        self.declare(name, f"declare {result} @{name}({parameters})")
        return f"@{name}"

    def dict_layout(self, value_type: ConcreteType) -> str:
        """The `VernonHostDictLayout` constant of a dict type, which every runtime call on its values passes."""

        name = f'@"vh.dict_layout.{value_type.spelling}"'
        if not any(line.startswith(name + " ") for line in self.global_lines):
            entry = layout(dict_entry(value_type), self.fields)
            key = key_of(value_type)
            values = (
                entry.size,
                entry.alignment,
                entry.offsets[1],
                layout(key, self.fields).size,
                entry.offsets[2],
                1 if key.kind == "str" else 0,
            )
            self.global_lines.append(
                f"{name} = private unnamed_addr constant [6 x i64] [{', '.join(f'i64 {item}' for item in values)}]"
                ", align 8"
            )
        return name

    def str_length_function(self) -> str:
        """`vh.str_len(ptr, i64) -> i64`: the code points of UTF-8 bytes, which Python's len counts: every byte
        but continuation bytes, 0b10xxxxxx."""

        name = '@"vh.str_len"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i64 {name}(ptr %data, i64 %size) {{\n"
                "entry:\n"
                "  br label %loop\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %entry ], [ %next, %body ]\n"
                "  %count = phi i64 [ 0, %entry ], [ %counted, %body ]\n"
                "  %done = icmp eq i64 %i, %size\n"
                "  br i1 %done, label %exit, label %body\n"
                "body:\n"
                "  %p = getelementptr i8, ptr %data, i64 %i\n"
                "  %byte = load i8, ptr %p\n"
                "  %top = and i8 %byte, -64\n"
                "  %starts = icmp ne i8 %top, -128\n"
                "  %step = zext i1 %starts to i64\n"
                "  %counted = add i64 %count, %step\n"
                "  %next = add i64 %i, 1\n"
                "  br label %loop\n"
                "exit:\n"
                "  ret i64 %count\n"
                "}\n"
            )
        return name

    def str_cmp_function(self) -> str:
        """`vh.str_cmp(ptr, i64, ptr, i64) -> i32`: -1, 0, or +1 in UTF-8 byte (= Unicode codepoint) order."""

        name = '@"vh.str_cmp"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %a, i64 %an, ptr %b, i64 %bn) {{\n"
                "entry:\n"
                "  %a_lt_b = icmp ult i64 %an, %bn\n"
                "  %min_n = select i1 %a_lt_b, i64 %an, i64 %bn\n"
                "  br label %loop\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %entry ], [ %next, %cont ]\n"
                "  %done = icmp eq i64 %i, %min_n\n"
                "  br i1 %done, label %len_cmp, label %body\n"
                "body:\n"
                "  %pa = getelementptr i8, ptr %a, i64 %i\n"
                "  %pb = getelementptr i8, ptr %b, i64 %i\n"
                "  %ca = load i8, ptr %pa\n"
                "  %cb = load i8, ptr %pb\n"
                "  %eq = icmp eq i8 %ca, %cb\n"
                "  br i1 %eq, label %cont, label %diff\n"
                "cont:\n"
                "  %next = add i64 %i, 1\n"
                "  br label %loop\n"
                "diff:\n"
                "  %lt = icmp ult i8 %ca, %cb\n"
                "  %r = select i1 %lt, i32 -1, i32 1\n"
                "  ret i32 %r\n"
                "len_cmp:\n"
                "  %eq_len = icmp eq i64 %an, %bn\n"
                "  br i1 %eq_len, label %same, label %len_diff\n"
                "same:\n"
                "  ret i32 0\n"
                "len_diff:\n"
                "  %r2 = select i1 %a_lt_b, i32 -1, i32 1\n"
                "  ret i32 %r2\n"
                "}\n"
            )
        return name

    def str_cp_offset_function(self) -> str:
        """`vh.str_cp_off(ptr, i64, i64) -> i64`: byte offset of the k-th UTF-8 code point (clamped to byte len)."""

        name = '@"vh.str_cp_off"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i64 {name}(ptr %data, i64 %size, i64 %target) {{\n"
                "entry:\n"
                "  %zero_or_neg = icmp sle i64 %target, 0\n"
                "  br i1 %zero_or_neg, label %ret0, label %loop\n"
                "ret0:\n"
                "  ret i64 0\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %entry ], [ %next, %step ]\n"
                "  %cp = phi i64 [ 0, %entry ], [ %cp_next, %step ]\n"
                "  %done = icmp uge i64 %i, %size\n"
                "  br i1 %done, label %ret_end, label %check\n"
                "check:\n"
                "  %p = getelementptr i8, ptr %data, i64 %i\n"
                "  %b = load i8, ptr %p\n"
                "  %top = and i8 %b, -64\n"
                "  %is_start = icmp ne i8 %top, -128\n"
                "  %hit = and i1 %is_start, true\n"
                "  %reached = icmp eq i64 %cp, %target\n"
                "  %found = and i1 %hit, %reached\n"
                "  br i1 %found, label %ret_i, label %step\n"
                "step:\n"
                "  %inc = zext i1 %is_start to i64\n"
                "  %cp_next = add i64 %cp, %inc\n"
                "  %next = add i64 %i, 1\n"
                "  br label %loop\n"
                "ret_i:\n"
                "  ret i64 %i\n"
                "ret_end:\n"
                "  ret i64 %size\n"
                "}\n"
            )
        return name

    def str_slice_bytes_function(self) -> str:
        """`vh.str_slice_cp(ptr, i64, i64, i64, ptr, ptr) -> i32`: copies codepoint slice [a, b) into out."""

        name = '@"vh.str_slice_cp"'
        if name not in self.function_text:
            off_fn = self.str_cp_offset_function()
            append_fn = self.str_runtime("")
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, i64 %a, i64 %b, ptr %out, ptr %alloc) {{\n"
                "entry:\n"
                "  %sz_p = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 0, ptr %sz_p\n"
                "  %empty = icmp sge i64 %a, %b\n"
                "  br i1 %empty, label %done, label %copy\n"
                "copy:\n"
                f"  %boff = call i64 {off_fn}(ptr %s, i64 %sn, i64 %a)\n"
                f"  %eoff = call i64 {off_fn}(ptr %s, i64 %sn, i64 %b)\n"
                "  %blen = sub i64 %eoff, %boff\n"
                "  %src = getelementptr i8, ptr %s, i64 %boff\n"
                f"  %st = call i32 {append_fn}(ptr %out, ptr %src, i64 %blen, ptr null, ptr %alloc)\n"
                "  ret i32 %st\n"
                "done:\n"
                "  ret i32 0\n"
                "}\n"
            )
        return name

    def intrinsic_declaration(self, name: str, line: str) -> str:
        self.declare(name, line)
        return f"@{name}"

    def str_runtime(self, kind: str) -> str:
        """VernonRuntime's `vernonRuntimeHostStrAppend<kind>`, which f-strings and `+` build strs with."""

        parameters = {
            "": "ptr, ptr, i64, ptr, ptr",
            "Integer": "ptr, i64, i32, ptr, ptr",
            "Float": "ptr, double, ptr, ptr",
        }
        name = f"vernonRuntimeHostStrAppend{kind}"
        self.declare(name, f"declare i32 @{name}({parameters[kind]})")
        return f"@{name}"

    def format_spec(self, spec: FormatSpec) -> str:
        """A `VernonHostFormatSpec` constant for `spec`, or null for the empty spec."""

        if spec.empty:
            return "null"
        values = (
            ord(spec.fill) if spec.fill else 0,
            ord(spec.align) if spec.align else 0,
            ord(spec.sign) if spec.sign else 0,
            ord(spec.type) if spec.type else 0,
            0,
            spec.width,
            spec.precision,
        )
        name = f'@"vh.format.{"_".join(str(value) for value in values)}"'
        if not any(line.startswith(name + " ") for line in self.global_lines):
            self.global_lines.append(
                f"{name} = private unnamed_addr constant {{ i32, i8, i8, i8, i8, i32, i32 }} "
                f"{{ i32 {values[0]}, i8 {values[1]}, i8 {values[2]}, i8 {values[3]}, i8 0, i32 {values[5]}, "
                f"i32 {values[6]} }}, align 4"
            )
        return name

    def str_equal_function(self) -> str:
        """`vh.str_eq(ptr, i64, ptr, i64) -> i1`: byte equality, as a loop rather than memcmp so a module needs no
        C library."""

        name = '@"vh.str_eq"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i1 {name}(ptr %a, i64 %an, ptr %b, i64 %bn) {{\n"
                "entry:\n"
                "  %same = icmp eq i64 %an, %bn\n"
                "  br i1 %same, label %loop, label %differ\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %entry ], [ %next, %body ]\n"
                "  %done = icmp eq i64 %i, %an\n"
                "  br i1 %done, label %equal, label %body\n"
                "body:\n"
                "  %pa = getelementptr i8, ptr %a, i64 %i\n"
                "  %pb = getelementptr i8, ptr %b, i64 %i\n"
                "  %ca = load i8, ptr %pa\n"
                "  %cb = load i8, ptr %pb\n"
                "  %next = add i64 %i, 1\n"
                "  %match = icmp eq i8 %ca, %cb\n"
                "  br i1 %match, label %loop, label %differ\n"
                "equal:\n"
                "  ret i1 true\n"
                "differ:\n"
                "  ret i1 false\n"
                "}\n"
            )
        return name

    def str_startswith_function(self) -> str:
        name = '@"vh.str_startswith"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i1 {name}(ptr %s, i64 %sn, ptr %p, i64 %pn) {{\n"
                "entry:\n"
                "  %ok = icmp uge i64 %sn, %pn\n"
                "  br i1 %ok, label %loop, label %no\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %entry ], [ %next, %body ]\n"
                "  %done = icmp eq i64 %i, %pn\n"
                "  br i1 %done, label %yes, label %body\n"
                "body:\n"
                "  %ps = getelementptr i8, ptr %s, i64 %i\n"
                "  %pp = getelementptr i8, ptr %p, i64 %i\n"
                "  %cs = load i8, ptr %ps\n"
                "  %cp = load i8, ptr %pp\n"
                "  %next = add i64 %i, 1\n"
                "  %eq = icmp eq i8 %cs, %cp\n"
                "  br i1 %eq, label %loop, label %no\n"
                "yes:\n"
                "  ret i1 true\n"
                "no:\n"
                "  ret i1 false\n"
                "}\n"
            )
        return name

    def str_endswith_function(self) -> str:
        name = '@"vh.str_endswith"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i1 {name}(ptr %s, i64 %sn, ptr %p, i64 %pn) {{\n"
                "entry:\n"
                "  %ok = icmp uge i64 %sn, %pn\n"
                "  br i1 %ok, label %prep, label %no\n"
                "prep:\n"
                "  %off = sub i64 %sn, %pn\n"
                "  br label %loop\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %prep ], [ %next, %body ]\n"
                "  %done = icmp eq i64 %i, %pn\n"
                "  br i1 %done, label %yes, label %body\n"
                "body:\n"
                "  %si = add i64 %off, %i\n"
                "  %ps = getelementptr i8, ptr %s, i64 %si\n"
                "  %pp = getelementptr i8, ptr %p, i64 %i\n"
                "  %cs = load i8, ptr %ps\n"
                "  %cp = load i8, ptr %pp\n"
                "  %next = add i64 %i, 1\n"
                "  %eq = icmp eq i8 %cs, %cp\n"
                "  br i1 %eq, label %loop, label %no\n"
                "yes:\n"
                "  ret i1 true\n"
                "no:\n"
                "  ret i1 false\n"
                "}\n"
            )
        return name

    def str_find_function(self) -> str:
        """`vh.str_find(ptr s, i64 sn, ptr sub, i64 subn) -> i32`: UTF-8 codepoint index of first match, or -1."""
        name = '@"vh.str_find"'
        if name not in self.function_text:
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, ptr %sub, i64 %subn) {{\n"
                "entry:\n"
                "  %empty = icmp eq i64 %subn, 0\n"
                "  br i1 %empty, label %ret0, label %checklen\n"
                "ret0:\n"
                "  ret i32 0\n"
                "checklen:\n"
                "  %fits = icmp uge i64 %sn, %subn\n"
                "  br i1 %fits, label %prep, label %notfound\n"
                "prep:\n"
                "  %limit = sub i64 %sn, %subn\n"
                "  br label %outer\n"
                "outer:\n"
                "  %pos = phi i64 [ 0, %prep ], [ %pos_next, %advance ]\n"
                "  %cp = phi i64 [ 0, %prep ], [ %cp_next, %advance ]\n"
                "  %inb = icmp ule i64 %pos, %limit\n"
                "  br i1 %inb, label %inner, label %notfound\n"
                "inner:\n"
                "  %j = phi i64 [ 0, %outer ], [ %j_next, %inner_body ]\n"
                "  %jdone = icmp eq i64 %j, %subn\n"
                "  br i1 %jdone, label %found, label %inner_body\n"
                "inner_body:\n"
                "  %si = add i64 %pos, %j\n"
                "  %ps = getelementptr i8, ptr %s, i64 %si\n"
                "  %pp = getelementptr i8, ptr %sub, i64 %j\n"
                "  %cs = load i8, ptr %ps\n"
                "  %csub = load i8, ptr %pp\n"
                "  %j_next = add i64 %j, 1\n"
                "  %jeq = icmp eq i8 %cs, %csub\n"
                "  br i1 %jeq, label %inner, label %advance\n"
                "advance:\n"
                "  %pcur = getelementptr i8, ptr %s, i64 %pos\n"
                "  %bcur = load i8, ptr %pcur\n"
                "  %masked = and i8 %bcur, -64\n"
                "  %is_lead = icmp ne i8 %masked, -128\n"
                "  %inc = zext i1 %is_lead to i64\n"
                "  %cp_next = add i64 %cp, %inc\n"
                "  %pos_next = add i64 %pos, 1\n"
                "  br label %outer\n"
                "found:\n"
                "  %res = trunc i64 %cp to i32\n"
                "  ret i32 %res\n"
                "notfound:\n"
                "  ret i32 -1\n"
                "}\n"
            )
        return name

    def str_strip_function(self) -> str:
        """`vh.str_strip(ptr s, i64 sn, ptr out, ptr alloc) -> i32`: copies ASCII-trimmed slice into `out`."""
        name = '@"vh.str_strip"'
        if name not in self.function_text:
            reserve = self.container_runtime("reserve")
            self.declare("llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)")
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, ptr %out, ptr %alloc) {{\n"
                "entry:\n"
                "  br label %lscan\n"
                "lscan:\n"
                "  %lo = phi i64 [ 0, %entry ], [ %lo_next, %lstep ]\n"
                "  %ldone = icmp eq i64 %lo, %sn\n"
                "  br i1 %ldone, label %empty, label %lcheck\n"
                "lcheck:\n"
                "  %lp = getelementptr i8, ptr %s, i64 %lo\n"
                "  %lc = load i8, ptr %lp\n"
                "  %lw1 = icmp eq i8 %lc, 32\n"
                "  %lw2 = icmp uge i8 %lc, 9\n"
                "  %lw3 = icmp ule i8 %lc, 13\n"
                "  %lw23 = and i1 %lw2, %lw3\n"
                "  %lws = or i1 %lw1, %lw23\n"
                "  br i1 %lws, label %lstep, label %rscan\n"
                "lstep:\n"
                "  %lo_next = add i64 %lo, 1\n"
                "  br label %lscan\n"
                "rscan:\n"
                "  %hi = phi i64 [ %sn, %lcheck ], [ %hi_prev, %rstep ]\n"
                "  %rdone = icmp ule i64 %hi, %lo\n"
                "  br i1 %rdone, label %empty, label %rcheck\n"
                "rcheck:\n"
                "  %hi_m1 = sub i64 %hi, 1\n"
                "  %rp = getelementptr i8, ptr %s, i64 %hi_m1\n"
                "  %rc = load i8, ptr %rp\n"
                "  %rw1 = icmp eq i8 %rc, 32\n"
                "  %rw2 = icmp uge i8 %rc, 9\n"
                "  %rw3 = icmp ule i8 %rc, 13\n"
                "  %rw23 = and i1 %rw2, %rw3\n"
                "  %rws = or i1 %rw1, %rw23\n"
                "  br i1 %rws, label %rstep, label %copy\n"
                "rstep:\n"
                "  %hi_prev = sub i64 %hi, 1\n"
                "  br label %rscan\n"
                "empty:\n"
                "  %esz = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 0, ptr %esz\n"
                "  ret i32 0\n"
                "copy:\n"
                "  %len = sub i64 %hi, %lo\n"
                f"  %st = call i32 {reserve}(ptr %out, i64 %len, i64 1, i64 1, ptr %alloc)\n"
                "  %ok = icmp eq i32 %st, 0\n"
                "  br i1 %ok, label %docopy, label %fail\n"
                "docopy:\n"
                "  %dst_i = load i64, ptr %out\n"
                "  %dst = inttoptr i64 %dst_i to ptr\n"
                "  %src = getelementptr i8, ptr %s, i64 %lo\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %len, i1 false)\n"
                "  %osz = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 %len, ptr %osz\n"
                "  ret i32 0\n"
                "fail:\n"
                "  ret i32 %st\n"
                "}\n"
            )
        return name

    def str_case_function(self) -> str:
        """`vh.str_case(ptr s, i64 sn, i1 upper, ptr out, ptr alloc) -> i32`: ASCII lower/upper copy into `out`."""
        name = '@"vh.str_case"'
        if name not in self.function_text:
            reserve = self.container_runtime("reserve")
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, i1 %upper, ptr %out, ptr %alloc) {{\n"
                "entry:\n"
                "  %empty = icmp eq i64 %sn, 0\n"
                "  br i1 %empty, label %ret_empty, label %alloc_blk\n"
                "ret_empty:\n"
                "  %esz = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 0, ptr %esz\n"
                "  ret i32 0\n"
                "alloc_blk:\n"
                f"  %st = call i32 {reserve}(ptr %out, i64 %sn, i64 1, i64 1, ptr %alloc)\n"
                "  %ok = icmp eq i32 %st, 0\n"
                "  br i1 %ok, label %prep, label %fail\n"
                "prep:\n"
                "  %dst_i = load i64, ptr %out\n"
                "  %dst = inttoptr i64 %dst_i to ptr\n"
                "  %lo_bound = select i1 %upper, i8 97, i8 65\n"
                "  %hi_bound = select i1 %upper, i8 122, i8 90\n"
                "  %delta = select i1 %upper, i8 -32, i8 32\n"
                "  br label %loop\n"
                "loop:\n"
                "  %i = phi i64 [ 0, %prep ], [ %next, %body ]\n"
                "  %done = icmp eq i64 %i, %sn\n"
                "  br i1 %done, label %finish, label %body\n"
                "body:\n"
                "  %sp = getelementptr i8, ptr %s, i64 %i\n"
                "  %dp = getelementptr i8, ptr %dst, i64 %i\n"
                "  %c = load i8, ptr %sp\n"
                "  %ge = icmp uge i8 %c, %lo_bound\n"
                "  %le = icmp ule i8 %c, %hi_bound\n"
                "  %in_rng = and i1 %ge, %le\n"
                "  %folded = add i8 %c, %delta\n"
                "  %outc = select i1 %in_rng, i8 %folded, i8 %c\n"
                "  store i8 %outc, ptr %dp\n"
                "  %next = add i64 %i, 1\n"
                "  br label %loop\n"
                "finish:\n"
                "  %osz = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 %sn, ptr %osz\n"
                "  ret i32 0\n"
                "fail:\n"
                "  ret i32 %st\n"
                "}\n"
            )
        return name

    def str_replace_function(self) -> str:
        """`vh.str_replace(ptr s, i64 sn, ptr old, i64 on, ptr nw, i64 nn, ptr out, ptr alloc) -> i32`."""
        name = '@"vh.str_replace"'
        if name not in self.function_text:
            reserve = self.container_runtime("reserve")
            self.declare("llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)")
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, ptr %old, i64 %on, ptr %nw, i64 %nn, ptr %out, ptr %alloc) {{\n"
                "entry:\n"
                "  %osz_ptr = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 0, ptr %osz_ptr\n"
                "  %old_empty = icmp eq i64 %on, 0\n"
                "  br i1 %old_empty, label %empty_old, label %scan\n"
                # When old == "", insert nw before every UTF-8 codepoint and once at end (matching Python).
                "empty_old:\n"
                "  br label %eo_loop\n"
                "eo_loop:\n"
                "  %eoi = phi i64 [ 0, %empty_old ], [ %eoi_next, %eo_wr_b ]\n"
                "  %eo_done = icmp eq i64 %eoi, %sn\n"
                "  br i1 %eo_done, label %eo_tail, label %eo_check\n"
                "eo_check:\n"
                "  %eop = getelementptr i8, ptr %s, i64 %eoi\n"
                "  %eob = load i8, ptr %eop\n"
                "  %eom = and i8 %eob, -64\n"
                "  %eo_lead = icmp ne i8 %eom, -128\n"
                "  br i1 %eo_lead, label %eo_ins, label %eo_emit_byte\n"
                "eo_ins:\n"
                "  %eo_cur = load i64, ptr %osz_ptr\n"
                "  %eo_need = add i64 %eo_cur, %nn\n"
                f"  %eo_st1 = call i32 {reserve}(ptr %out, i64 %eo_need, i64 1, i64 1, ptr %alloc)\n"
                "  %eo_ok1 = icmp eq i32 %eo_st1, 0\n"
                "  br i1 %eo_ok1, label %eo_cp_nw, label %eo_fail1\n"
                "eo_fail1:\n"
                "  ret i32 %eo_st1\n"
                "eo_cp_nw:\n"
                "  %eo_d1 = load i64, ptr %out\n"
                "  %eo_dp1 = inttoptr i64 %eo_d1 to ptr\n"
                "  %eo_dst1 = getelementptr i8, ptr %eo_dp1, i64 %eo_cur\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %eo_dst1, ptr %nw, i64 %nn, i1 false)\n"
                "  store i64 %eo_need, ptr %osz_ptr\n"
                "  br label %eo_emit_byte\n"
                "eo_emit_byte:\n"
                "  %eo_cur2 = load i64, ptr %osz_ptr\n"
                "  %eo_need2 = add i64 %eo_cur2, 1\n"
                f"  %eo_st2 = call i32 {reserve}(ptr %out, i64 %eo_need2, i64 1, i64 1, ptr %alloc)\n"
                "  %eo_ok2 = icmp eq i32 %eo_st2, 0\n"
                "  br i1 %eo_ok2, label %eo_wr_b, label %eo_fail2\n"
                "eo_fail2:\n"
                "  ret i32 %eo_st2\n"
                "eo_wr_b:\n"
                "  %eo_d2 = load i64, ptr %out\n"
                "  %eo_dp2 = inttoptr i64 %eo_d2 to ptr\n"
                "  %eo_dst2 = getelementptr i8, ptr %eo_dp2, i64 %eo_cur2\n"
                "  store i8 %eob, ptr %eo_dst2\n"
                "  store i64 %eo_need2, ptr %osz_ptr\n"
                "  %eoi_next = add i64 %eoi, 1\n"
                "  br label %eo_loop\n"
                "eo_tail:\n"
                "  %eo_tcur = load i64, ptr %osz_ptr\n"
                "  %eo_tneed = add i64 %eo_tcur, %nn\n"
                f"  %eo_tst = call i32 {reserve}(ptr %out, i64 %eo_tneed, i64 1, i64 1, ptr %alloc)\n"
                "  %eo_tok = icmp eq i32 %eo_tst, 0\n"
                "  br i1 %eo_tok, label %eo_tcp, label %eo_tfail\n"
                "eo_tfail:\n"
                "  ret i32 %eo_tst\n"
                "eo_tcp:\n"
                "  %eo_td = load i64, ptr %out\n"
                "  %eo_tdp = inttoptr i64 %eo_td to ptr\n"
                "  %eo_tdst = getelementptr i8, ptr %eo_tdp, i64 %eo_tcur\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %eo_tdst, ptr %nw, i64 %nn, i1 false)\n"
                "  store i64 %eo_tneed, ptr %osz_ptr\n"
                "  ret i32 0\n"
                # Standard non-empty old substring replace loop.
                "scan:\n"
                "  %pos = phi i64 [ 0, %entry ], [ %pos_match, %cp_new ], [ %pos_one, %cp_one ]\n"
                "  %done = icmp uge i64 %pos, %sn\n"
                "  br i1 %done, label %ret_ok, label %check_rem\n"
                "check_rem:\n"
                "  %rem = sub i64 %sn, %pos\n"
                "  %enough = icmp uge i64 %rem, %on\n"
                "  br i1 %enough, label %cmp_loop, label %emit_one\n"
                "cmp_loop:\n"
                "  %j = phi i64 [ 0, %check_rem ], [ %j_next, %cmp_body ]\n"
                "  %jdone = icmp eq i64 %j, %on\n"
                "  br i1 %jdone, label %emit_new, label %cmp_body\n"
                "cmp_body:\n"
                "  %si = add i64 %pos, %j\n"
                "  %ps = getelementptr i8, ptr %s, i64 %si\n"
                "  %po = getelementptr i8, ptr %old, i64 %j\n"
                "  %cs = load i8, ptr %ps\n"
                "  %co = load i8, ptr %po\n"
                "  %j_next = add i64 %j, 1\n"
                "  %jeq = icmp eq i8 %cs, %co\n"
                "  br i1 %jeq, label %cmp_loop, label %emit_one\n"
                "emit_new:\n"
                "  %cur_n = load i64, ptr %osz_ptr\n"
                "  %need_n = add i64 %cur_n, %nn\n"
                f"  %st_n = call i32 {reserve}(ptr %out, i64 %need_n, i64 1, i64 1, ptr %alloc)\n"
                "  %ok_n = icmp eq i32 %st_n, 0\n"
                "  br i1 %ok_n, label %cp_new, label %fail_n\n"
                "fail_n:\n"
                "  ret i32 %st_n\n"
                "cp_new:\n"
                "  %d_n = load i64, ptr %out\n"
                "  %dp_n = inttoptr i64 %d_n to ptr\n"
                "  %dst_n = getelementptr i8, ptr %dp_n, i64 %cur_n\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %dst_n, ptr %nw, i64 %nn, i1 false)\n"
                "  store i64 %need_n, ptr %osz_ptr\n"
                "  %pos_match = add i64 %pos, %on\n"
                "  br label %scan\n"
                "emit_one:\n"
                "  %cur_1 = load i64, ptr %osz_ptr\n"
                "  %need_1 = add i64 %cur_1, 1\n"
                f"  %st_1 = call i32 {reserve}(ptr %out, i64 %need_1, i64 1, i64 1, ptr %alloc)\n"
                "  %ok_1 = icmp eq i32 %st_1, 0\n"
                "  br i1 %ok_1, label %cp_one, label %fail_1\n"
                "fail_1:\n"
                "  ret i32 %st_1\n"
                "cp_one:\n"
                "  %d_1 = load i64, ptr %out\n"
                "  %dp_1 = inttoptr i64 %d_1 to ptr\n"
                "  %dst_1 = getelementptr i8, ptr %dp_1, i64 %cur_1\n"
                "  %sp_1 = getelementptr i8, ptr %s, i64 %pos\n"
                "  %b_1 = load i8, ptr %sp_1\n"
                "  store i8 %b_1, ptr %dst_1\n"
                "  store i64 %need_1, ptr %osz_ptr\n"
                "  %pos_one = add i64 %pos, 1\n"
                "  br label %scan\n"
                "ret_ok:\n"
                "  ret i32 0\n"
                "}\n"
            )
        return name

    def str_split_function(self) -> str:
        """`vh.str_split(ptr s, i64 sn, ptr sep, i64 sepn, ptr out, ptr alloc) -> i32`."""
        name = '@"vh.str_split"'
        if name not in self.function_text:
            reserve = self.container_runtime("reserve")
            self.declare("llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)")
            list_str = ConcreteType("list", "list", (ConcreteType("str", "str"),))
            elem_size, elem_align = self.element_layout(list_str)
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, ptr %sep, i64 %sepn, ptr %out, ptr %alloc) {{\n"
                "entry:\n"
                "  %empty_sep = icmp eq i64 %sepn, 0\n"
                "  br i1 %empty_sep, label %bad_sep, label %init\n"
                "bad_sep:\n"
                f"  ret i32 {int(HostStatus.INVALID_VALUE)}\n"
                "init:\n"
                "  %osz_ptr = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 0, ptr %osz_ptr\n"
                "  br label %scan\n"
                "scan:\n"
                "  %seg = phi i64 [ 0, %init ], [ %next_seg, %after_match ], [ %seg, %step_one ]\n"
                "  %pos = phi i64 [ 0, %init ], [ %next_seg, %after_match ], [ %pos_next, %step_one ]\n"
                "  %rem = sub i64 %sn, %pos\n"
                "  %can_match = icmp uge i64 %rem, %sepn\n"
                "  br i1 %can_match, label %cmp_loop, label %emit_tail\n"
                "cmp_loop:\n"
                "  %j = phi i64 [ 0, %scan ], [ %j_next, %cmp_body ]\n"
                "  %jdone = icmp eq i64 %j, %sepn\n"
                "  br i1 %jdone, label %emit_seg, label %cmp_body\n"
                "cmp_body:\n"
                "  %si = add i64 %pos, %j\n"
                "  %ps = getelementptr i8, ptr %s, i64 %si\n"
                "  %pp = getelementptr i8, ptr %sep, i64 %j\n"
                "  %cs = load i8, ptr %ps\n"
                "  %cp = load i8, ptr %pp\n"
                "  %j_next = add i64 %j, 1\n"
                "  %jeq = icmp eq i8 %cs, %cp\n"
                "  br i1 %jeq, label %cmp_loop, label %step_one\n"
                "step_one:\n"
                "  %pos_next = add i64 %pos, 1\n"
                "  br label %scan\n"
                "emit_seg:\n"
                "  %cur_n = load i64, ptr %osz_ptr\n"
                "  %grown_n = add i64 %cur_n, 1\n"
                f"  %st1 = call i32 {reserve}(ptr %out, i64 %grown_n, i64 {elem_size}, i64 {elem_align}, ptr %alloc)\n"
                "  %ok1 = icmp eq i32 %st1, 0\n"
                "  br i1 %ok1, label %seg_slot, label %fail1\n"
                "fail1:\n"
                "  ret i32 %st1\n"
                "seg_slot:\n"
                "  %od1 = load i64, ptr %out\n"
                "  %odp1 = inttoptr i64 %od1 to ptr\n"
                "  %slot1 = getelementptr %vh.list, ptr %odp1, i64 %cur_n\n"
                "  store %vh.list zeroinitializer, ptr %slot1\n"
                "  store i64 %grown_n, ptr %osz_ptr\n"
                "  %seg_len = sub i64 %pos, %seg\n"
                f"  %st2 = call i32 {reserve}(ptr %slot1, i64 %seg_len, i64 1, i64 1, ptr %alloc)\n"
                "  %ok2 = icmp eq i32 %st2, 0\n"
                "  br i1 %ok2, label %after_match, label %fail2\n"
                "fail2:\n"
                "  ret i32 %st2\n"
                "after_match:\n"
                "  %sd1 = load i64, ptr %slot1\n"
                "  %sdp1 = inttoptr i64 %sd1 to ptr\n"
                "  %src1 = getelementptr i8, ptr %s, i64 %seg\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %sdp1, ptr %src1, i64 %seg_len, i1 false)\n"
                "  %ssz1 = getelementptr %vh.list, ptr %slot1, i32 0, i32 1\n"
                "  store i64 %seg_len, ptr %ssz1\n"
                "  %next_seg = add i64 %pos, %sepn\n"
                "  br label %scan\n"
                "emit_tail:\n"
                "  %tcur = load i64, ptr %osz_ptr\n"
                "  %tgrown = add i64 %tcur, 1\n"
                f"  %tst1 = call i32 {reserve}(ptr %out, i64 %tgrown, i64 {elem_size}, i64 {elem_align}, ptr %alloc)\n"
                "  %tok1 = icmp eq i32 %tst1, 0\n"
                "  br i1 %tok1, label %tail_slot, label %tfail1\n"
                "tfail1:\n"
                "  ret i32 %tst1\n"
                "tail_slot:\n"
                "  %tod = load i64, ptr %out\n"
                "  %todp = inttoptr i64 %tod to ptr\n"
                "  %tslot = getelementptr %vh.list, ptr %todp, i64 %tcur\n"
                "  store %vh.list zeroinitializer, ptr %tslot\n"
                "  store i64 %tgrown, ptr %osz_ptr\n"
                "  %tlen = sub i64 %sn, %seg\n"
                f"  %tst2 = call i32 {reserve}(ptr %tslot, i64 %tlen, i64 1, i64 1, ptr %alloc)\n"
                "  %tok2 = icmp eq i32 %tst2, 0\n"
                "  br i1 %tok2, label %tail_cp, label %tfail2\n"
                "tfail2:\n"
                "  ret i32 %tst2\n"
                "tail_cp:\n"
                "  %tsd = load i64, ptr %tslot\n"
                "  %tsdp = inttoptr i64 %tsd to ptr\n"
                "  %tsrc = getelementptr i8, ptr %s, i64 %seg\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %tsdp, ptr %tsrc, i64 %tlen, i1 false)\n"
                "  %tssz = getelementptr %vh.list, ptr %tslot, i32 0, i32 1\n"
                "  store i64 %tlen, ptr %tssz\n"
                "  ret i32 0\n"
                "}\n"
            )
        return name

    def str_split_ws_function(self) -> str:
        """`vh.str_split_ws(ptr s, i64 sn, ptr out, ptr alloc) -> i32` (splits on runs of ASCII whitespace)."""
        name = '@"vh.str_split_ws"'
        if name not in self.function_text:
            reserve = self.container_runtime("reserve")
            self.declare("llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)")
            list_str = ConcreteType("list", "list", (ConcreteType("str", "str"),))
            elem_size, elem_align = self.element_layout(list_str)
            self.function_text[name] = (
                f"define internal i32 {name}(ptr %s, i64 %sn, ptr %out, ptr %alloc) {{\n"
                "entry:\n"
                "  %osz_ptr = getelementptr %vh.list, ptr %out, i32 0, i32 1\n"
                "  store i64 0, ptr %osz_ptr\n"
                "  br label %skip_ws\n"
                "skip_ws:\n"
                "  %pos = phi i64 [ 0, %entry ], [ %ws_next, %ws_step ], [ %end_pos, %after_emit ]\n"
                "  %at_end = icmp uge i64 %pos, %sn\n"
                "  br i1 %at_end, label %done, label %check_ws\n"
                "check_ws:\n"
                "  %wp = getelementptr i8, ptr %s, i64 %pos\n"
                "  %wb = load i8, ptr %wp\n"
                "  %is_sp = icmp eq i8 %wb, 32\n"
                "  %ge9 = icmp uge i8 %wb, 9\n"
                "  %le13 = icmp ule i8 %wb, 13\n"
                "  %is_ctl = and i1 %ge9, %le13\n"
                "  %is_ws = or i1 %is_sp, %is_ctl\n"
                "  br i1 %is_ws, label %ws_step, label %word_start\n"
                "ws_step:\n"
                "  %ws_next = add i64 %pos, 1\n"
                "  br label %skip_ws\n"
                "word_start:\n"
                "  br label %scan_word\n"
                "scan_word:\n"
                "  %end_pos = phi i64 [ %pos, %word_start ], [ %end_next, %word_step ]\n"
                "  %wend = icmp uge i64 %end_pos, %sn\n"
                "  br i1 %wend, label %emit_word, label %check_nonws\n"
                "check_nonws:\n"
                "  %np = getelementptr i8, ptr %s, i64 %end_pos\n"
                "  %nb = load i8, ptr %np\n"
                "  %nsp = icmp eq i8 %nb, 32\n"
                "  %nge9 = icmp uge i8 %nb, 9\n"
                "  %nle13 = icmp ule i8 %nb, 13\n"
                "  %nctl = and i1 %nge9, %nle13\n"
                "  %nws = or i1 %nsp, %nctl\n"
                "  br i1 %nws, label %emit_word, label %word_step\n"
                "word_step:\n"
                "  %end_next = add i64 %end_pos, 1\n"
                "  br label %scan_word\n"
                "emit_word:\n"
                "  %cur = load i64, ptr %osz_ptr\n"
                "  %grown = add i64 %cur, 1\n"
                f"  %st1 = call i32 {reserve}(ptr %out, i64 %grown, i64 {elem_size}, i64 {elem_align}, ptr %alloc)\n"
                "  %ok1 = icmp eq i32 %st1, 0\n"
                "  br i1 %ok1, label %slot_ready, label %fail1\n"
                "fail1:\n"
                "  ret i32 %st1\n"
                "slot_ready:\n"
                "  %od = load i64, ptr %out\n"
                "  %odp = inttoptr i64 %od to ptr\n"
                "  %slot = getelementptr %vh.list, ptr %odp, i64 %cur\n"
                "  store %vh.list zeroinitializer, ptr %slot\n"
                "  store i64 %grown, ptr %osz_ptr\n"
                "  %wlen = sub i64 %end_pos, %pos\n"
                f"  %st2 = call i32 {reserve}(ptr %slot, i64 %wlen, i64 1, i64 1, ptr %alloc)\n"
                "  %ok2 = icmp eq i32 %st2, 0\n"
                "  br i1 %ok2, label %after_emit, label %fail2\n"
                "fail2:\n"
                "  ret i32 %st2\n"
                "after_emit:\n"
                "  %sd = load i64, ptr %slot\n"
                "  %sdp = inttoptr i64 %sd to ptr\n"
                "  %src = getelementptr i8, ptr %s, i64 %pos\n"
                "  call void @llvm.memcpy.p0.p0.i64(ptr %sdp, ptr %src, i64 %wlen, i1 false)\n"
                "  %ssz = getelementptr %vh.list, ptr %slot, i32 0, i32 1\n"
                "  store i64 %wlen, ptr %ssz\n"
                "  br label %skip_ws\n"
                "done:\n"
                "  ret i32 0\n"
                "}\n"
            )
        return name

    def fini_function(self, value_type: ConcreteType) -> str:
        """The fini of a type that owns memory: it releases a list, str, dict or storage, or every such field of a
        class through its class fields, and leaves the records zeroed."""

        name = f'@"vh.fini.{value_type.spelling}"'
        if name in self.function_text:
            return name
        self.function_text[name] = ""
        lines = ["entry:"]
        if value_type.kind in {"list", "dict"} and self.owns_memory(element_of(value_type)):
            lines.append(f"  call void {self.release_elements_function(value_type)}(ptr %self)")
        if value_type.kind == "dict":
            lines.append('  %allocator = load ptr, ptr @"vh.allocator"')
            lines.append(
                f"  call void {self.dict_runtime('Release')}(ptr %self, ptr {self.dict_layout(value_type)}, "
                "ptr %allocator)"
            )
        elif value_type.kind == "storage":
            size, alignment = self.storage_element_layout(value_type)
            lines.append('  %allocator = load ptr, ptr @"vh.allocator"')
            lines.append(
                f"  call void {self.storage_runtime('Release')}(ptr %self, i32 {storage_rank(value_type)}, "
                f"i64 {size}, i64 {alignment}, ptr %allocator)"
            )
        elif value_type.kind == "optional" and self.owns_memory(element_of(value_type)):
            mem = self.memory_type(value_type)
            lines.append(f"  %inner = getelementptr {mem}, ptr %self, i32 0, i32 1")
            lines.append(f"  call void {self.fini_function(element_of(value_type))}(ptr %inner)")
            lines.append("  store i8 0, ptr %self")
        elif value_type.kind == "variant":
            vl = variant_layout(value_type.name, self.fields)
            mem = self.memory_type(value_type)
            arms = self.variant_arms_by_name[value_type.name]
            owning_arms = [(tag, at) for tag, (_, at) in enumerate(arms) if self.owns_memory(at)]
            if owning_arms:
                lines.append("  %tag = load i32, ptr %self")
                cases = "\n".join(f"    i32 {tag}, label %arm{tag}" for tag, _ in owning_arms)
                lines.append(f"  switch i32 %tag, label %done [\n{cases}\n  ]")
                for tag, at in owning_arms:
                    lines.append(f"arm{tag}:")
                    lines.append(f"  %p_{tag} = getelementptr inbounds i8, ptr %self, i64 {vl.payload_offset}")
                    lines.append(f"  call void {self.fini_function(at)}(ptr %p_{tag})")
                    lines.append("  br label %done")
                lines.append("done:")
            lines.append(f"  store {mem} zeroinitializer, ptr %self")
        elif value_type.kind in OWNED_KINDS:
            size, alignment = self.element_layout(value_type)
            release = self.container_runtime("release")
            lines.append('  %allocator = load ptr, ptr @"vh.allocator"')
            lines.append(f"  call void {release}(ptr %self, i64 {size}, i64 {alignment}, ptr %allocator)")
        else:
            for index, (_, field) in enumerate(self.fields(value_type.name)):
                if self.owns_memory(field):
                    lines.append(
                        f"  %f{index} = getelementptr {self.memory_type(value_type)}, ptr %self, i32 0, i32 {index}"
                    )
                    lines.append(f"  call void {self.fini_function(field)}(ptr %f{index})")
        lines.append("  ret void")
        self.function_text[name] = f"define internal void {name}(ptr %self) {{\n" + "\n".join(lines) + "\n}\n"
        return name

    def release_elements_function(self, value_type: ConcreteType) -> str:
        """Releases every element of a list, or every live value of a dict, of instances that own memory, leaving
        the container's records for the caller to empty or release."""

        name = f'@"vh.release_elements.{value_type.spelling}"'
        if name in self.function_text:
            return name
        self.function_text[name] = ""
        element = element_of(value_type)
        fini = self.fini_function(element)
        if value_type.kind == "list":
            memory, count = self.memory_type(element), "%size"
            lines = [
                "entry:",
                "  %size_pointer = getelementptr %vh.list, ptr %self, i32 0, i32 1",
                "  %size = load i64, ptr %size_pointer",
                "  %address = load i64, ptr %self",
                "  %data = inttoptr i64 %address to ptr",
                "  br label %loop",
                "loop:",
                "  %index = phi i64 [ 0, %entry ], [ %next, %step ]",
                f"  %done = icmp eq i64 %index, {count}",
                "  br i1 %done, label %exit, label %body",
                "body:",
                f"  %element = getelementptr {memory}, ptr %data, i64 %index",
                f"  call void {fini}(ptr %element)",
                "  br label %step",
            ]
        else:
            memory = self.memory_type(dict_entry(value_type))
            lines = [
                "entry:",
                "  %used_pointer = getelementptr %vh.dict, ptr %self, i32 0, i32 2",
                "  %used = load i64, ptr %used_pointer",
                "  %address = load i64, ptr %self",
                "  %data = inttoptr i64 %address to ptr",
                "  br label %loop",
                "loop:",
                "  %index = phi i64 [ 0, %entry ], [ %next, %step ]",
                "  %done = icmp eq i64 %index, %used",
                "  br i1 %done, label %exit, label %live",
                "live:",
                f"  %entry_pointer = getelementptr {memory}, ptr %data, i64 %index",
                "  %hash = load i64, ptr %entry_pointer",
                "  %removed = icmp eq i64 %hash, -1",
                "  br i1 %removed, label %step, label %body",
                "body:",
                f"  %element = getelementptr {memory}, ptr %entry_pointer, i32 0, i32 2",
                f"  call void {fini}(ptr %element)",
                "  br label %step",
            ]
        lines += ["step:", "  %next = add i64 %index, 1", "  br label %loop", "exit:", "  ret void"]
        self.function_text[name] = f"define internal void {name}(ptr %self) {{\n" + "\n".join(lines) + "\n}\n"
        return name

    def copy_function(self, value_type: ConcreteType) -> str:
        """`vh.copy.<type>(ptr %target, ptr %source) -> i32`, the deep copy of a type that owns memory into zeroed
        memory. It returns a status; a failed copy leaves the target holding what it copied so far, which the
        target's fini releases, so the target is zeroed before each part is copied into it."""

        name = f'@"vh.copy.{value_type.spelling}"'
        if name in self.function_text:
            return name
        self.function_text[name] = ""
        self.declare("llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)")
        self.declare("llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)")
        memory = self.memory_type(value_type)
        if value_type.kind == "storage":
            lines = self._copy_storage(value_type, memory)
        elif value_type.kind == "optional" and self.owns_memory(element_of(value_type)):
            inner = element_of(value_type)
            lines = [
                "entry:",
                "  %has = load i8, ptr %source",
                "  store i8 %has, ptr %target",
                "  %present = icmp ne i8 %has, 0",
                "  br i1 %present, label %do_copy, label %done",
                "do_copy:",
                f"  %t1 = getelementptr {memory}, ptr %target, i32 0, i32 1",
                f"  %s1 = getelementptr {memory}, ptr %source, i32 0, i32 1",
                f"  %st = call i32 {self.copy_function(inner)}(ptr %t1, ptr %s1)",
                "  ret i32 %st",
                "done:",
                "  ret i32 0",
            ]
        elif value_type.kind == "variant":
            vl = variant_layout(value_type.name, self.fields)
            arms = self.variant_arms_by_name[value_type.name]
            lines = [
                "entry:",
                f"  call void @llvm.memcpy.p0.p0.i64(ptr %target, ptr %source, i64 {vl.size}, i1 false)",
            ]
            owning_arms = [(tag, at) for tag, (_, at) in enumerate(arms) if self.owns_memory(at)]
            if owning_arms:
                lines.append("  %tag = load i32, ptr %source")
                cases = "\n".join(f"    i32 {tag}, label %arm{tag}" for tag, _ in owning_arms)
                lines.append(f"  switch i32 %tag, label %done [\n{cases}\n  ]")
                for tag, at in owning_arms:
                    fsize = layout(at, self.fields).size
                    lines += [
                        f"arm{tag}:",
                        f"  %t_{tag} = getelementptr inbounds i8, ptr %target, i64 {vl.payload_offset}",
                        f"  call void @llvm.memset.p0.i64(ptr %t_{tag}, i8 0, i64 {fsize}, i1 false)",
                        f"  %s_{tag} = getelementptr inbounds i8, ptr %source, i64 {vl.payload_offset}",
                        f"  %st_{tag} = call i32 {self.copy_function(at)}(ptr %t_{tag}, ptr %s_{tag})",
                        f"  %bad_{tag} = icmp ne i32 %st_{tag}, 0",
                        f"  br i1 %bad_{tag}, label %fail_{tag}, label %ok_{tag}",
                        f"fail_{tag}:",
                        f"  ret i32 %st_{tag}",
                        f"ok_{tag}:",
                        "  br label %done",
                    ]
                lines.append("done:")
            lines.append("  ret i32 0")
        elif value_type.kind == "dict":
            lines = self._copy_dict(value_type)
        elif value_type.kind in OWNED_KINDS:
            lines = self._copy_list(value_type)
        else:
            lines = [
                "entry:",
                f"  call void @llvm.memcpy.p0.p0.i64(ptr %target, ptr %source, i64 "
                f"{layout(value_type, self.fields).size}, i1 false)",
            ]
            owning = [
                (index, field)
                for index, (_, field) in enumerate(self.fields(value_type.name))
                if self.owns_memory(field)
            ]
            # Every owning field is emptied before any is copied: until then it holds the source's memory.
            for index, field in owning:
                lines.append(f"  %t{index} = getelementptr {memory}, ptr %target, i32 0, i32 {index}")
                lines.append(
                    f"  call void @llvm.memset.p0.i64(ptr %t{index}, i8 0, i64 {layout(field, self.fields).size}, "
                    "i1 false)"
                )
            for index, field in owning:
                lines += [
                    f"  %s{index} = getelementptr {memory}, ptr %source, i32 0, i32 {index}",
                    f"  %status{index} = call i32 {self.copy_function(field)}(ptr %t{index}, ptr %s{index})",
                    f"  %failed{index} = icmp ne i32 %status{index}, 0",
                    f"  br i1 %failed{index}, label %fail{index}, label %copied{index}",
                    f"fail{index}:",
                    f"  ret i32 %status{index}",
                    f"copied{index}:",
                ]
            lines.append("  ret i32 0")
        self.function_text[name] = (
            f"define internal i32 {name}(ptr %target, ptr %source) {{\n" + "\n".join(lines) + "\n}\n"
        )
        return name

    def _copy_storage(self, value_type: ConcreteType, memory: str) -> list[str]:
        rank = storage_rank(value_type)
        size, alignment = self.storage_element_layout(value_type)
        lines = [
            "entry:",
            f"  %shape = getelementptr {memory}, ptr %source, i32 0, i32 1",
            '  %allocator = load ptr, ptr @"vh.allocator"',
            f"  %status = call i32 {self.storage_runtime('Allocate')}(ptr %target, i32 {rank}, ptr %shape, "
            f"i64 {size}, i64 {alignment}, ptr %allocator)",
            "  %failed = icmp ne i32 %status, 0",
            "  br i1 %failed, label %fail, label %copy",
            "fail:",
            "  ret i32 %status",
            "copy:",
        ]
        count = f"{size}"
        for axis in range(rank):
            lines.append(f"  %extent{axis}.pointer = getelementptr [{rank} x i64], ptr %shape, i32 0, i32 {axis}")
            lines.append(f"  %extent{axis} = load i64, ptr %extent{axis}.pointer")
            lines.append(f"  %bytes{axis} = mul i64 {count}, %extent{axis}")
            count = f"%bytes{axis}"
        lines += [
            "  %source.address = load i64, ptr %source",
            "  %source.data = inttoptr i64 %source.address to ptr",
            "  %target.address = load i64, ptr %target",
            "  %target.data = inttoptr i64 %target.address to ptr",
            f"  call void @llvm.memcpy.p0.p0.i64(ptr %target.data, ptr %source.data, i64 {count}, i1 false)",
            "  ret i32 0",
        ]
        return lines

    def _copy_list(self, value_type: ConcreteType) -> list[str]:
        """A list or str: reserved at the source's size, then its elements copied. Elements that own memory are
        copied one at a time, each counted in the target's size before it is copied into."""

        size, alignment = self.element_layout(value_type)
        lines = [
            "entry:",
            "  %source.size.pointer = getelementptr %vh.list, ptr %source, i32 0, i32 1",
            "  %size = load i64, ptr %source.size.pointer",
            '  %allocator = load ptr, ptr @"vh.allocator"',
            f"  %status = call i32 {self.container_runtime('reserve')}(ptr %target, i64 %size, i64 {size}, "
            f"i64 {alignment}, ptr %allocator)",
            "  %failed = icmp ne i32 %status, 0",
            "  br i1 %failed, label %fail, label %reserved",
            "fail:",
            "  ret i32 %status",
            "reserved:",
            "  %source.address = load i64, ptr %source",
            "  %source.data = inttoptr i64 %source.address to ptr",
            "  %target.address = load i64, ptr %target",
            "  %target.data = inttoptr i64 %target.address to ptr",
            "  %target.size.pointer = getelementptr %vh.list, ptr %target, i32 0, i32 1",
        ]
        element = None if value_type.kind == "str" else element_of(value_type)
        if element is None or not self.owns_memory(element):
            lines += [
                f"  %bytes = mul i64 %size, {size}",
                "  call void @llvm.memcpy.p0.p0.i64(ptr %target.data, ptr %source.data, i64 %bytes, i1 false)",
                "  store i64 %size, ptr %target.size.pointer",
                "  ret i32 0",
            ]
            return lines
        memory = self.memory_type(element)
        return lines + [
            "  br label %loop",
            "loop:",
            "  %index = phi i64 [ 0, %reserved ], [ %next, %body ]",
            "  %done = icmp eq i64 %index, %size",
            "  br i1 %done, label %exit, label %body",
            "body:",
            f"  %target.element = getelementptr {memory}, ptr %target.data, i64 %index",
            f"  %source.element = getelementptr {memory}, ptr %source.data, i64 %index",
            f"  call void @llvm.memset.p0.i64(ptr %target.element, i8 0, i64 {size}, i1 false)",
            "  %next = add i64 %index, 1",
            "  store i64 %next, ptr %target.size.pointer",
            f"  %element.status = call i32 {self.copy_function(element)}(ptr %target.element, ptr %source.element)",
            "  %element.failed = icmp ne i32 %element.status, 0",
            "  br i1 %element.failed, label %element.fail, label %loop",
            "element.fail:",
            "  ret i32 %element.status",
            "exit:",
            "  ret i32 0",
        ]

    def _copy_dict(self, value_type: ConcreteType) -> list[str]:
        """Inserts each live entry's key in insertion order, then copies its value into the entry Insert zeroed.
        A str key's VhList record starts with the `{data, size}` view Insert takes."""

        entry = self.memory_type(dict_entry(value_type))
        element = element_of(value_type)
        lines = [
            "entry:",
            "  %out = alloca i64",
            "  %used.pointer = getelementptr %vh.dict, ptr %source, i32 0, i32 2",
            "  %used = load i64, ptr %used.pointer",
            "  %source.address = load i64, ptr %source",
            "  %source.data = inttoptr i64 %source.address to ptr",
            '  %allocator = load ptr, ptr @"vh.allocator"',
            "  br label %loop",
            "loop:",
            "  %index = phi i64 [ 0, %entry ], [ %next, %step ]",
            "  %done = icmp eq i64 %index, %used",
            "  br i1 %done, label %exit, label %live",
            "live:",
            f"  %source.entry = getelementptr {entry}, ptr %source.data, i64 %index",
            "  %hash = load i64, ptr %source.entry",
            "  %removed = icmp eq i64 %hash, -1",
            "  br i1 %removed, label %step, label %body",
            "body:",
            f"  %key = getelementptr {entry}, ptr %source.entry, i32 0, i32 1",
            f"  %status = call i32 {self.dict_runtime('Insert')}(ptr %target, ptr %key, "
            f"ptr {self.dict_layout(value_type)}, ptr %allocator, ptr %out)",
            "  %failed = icmp ne i32 %status, 0",
            "  br i1 %failed, label %fail, label %inserted",
            "fail:",
            "  ret i32 %status",
            "inserted:",
            "  %target.index = load i64, ptr %out",
            "  %target.address = load i64, ptr %target",
            "  %target.data = inttoptr i64 %target.address to ptr",
            f"  %target.entry = getelementptr {entry}, ptr %target.data, i64 %target.index",
            f"  %target.value = getelementptr {entry}, ptr %target.entry, i32 0, i32 2",
            f"  %source.value = getelementptr {entry}, ptr %source.entry, i32 0, i32 2",
        ]
        if self.owns_memory(element):
            lines += [
                f"  %value.status = call i32 {self.copy_function(element)}(ptr %target.value, ptr %source.value)",
                "  %value.failed = icmp ne i32 %value.status, 0",
                "  br i1 %value.failed, label %value.fail, label %step",
                "value.fail:",
                "  ret i32 %value.status",
            ]
        else:
            size = layout(element, self.fields).size
            lines += [
                f"  call void @llvm.memcpy.p0.p0.i64(ptr %target.value, ptr %source.value, i64 {size}, i1 false)",
                "  br label %step",
            ]
        return lines + ["step:", "  %next = add i64 %index, 1", "  br label %loop", "exit:", "  ret i32 0"]

    def register_type(self, value_type: ConcreteType) -> str:
        if value_type.kind == "scalar" and value_type.name == "bool":
            return "i1"
        return self.memory_type(value_type)

    def add_program(self, program: HostProgram) -> None:
        for name, host_struct in program.structs.items():
            existing = self.fields_by_struct.get(name)
            if existing is not None and existing != host_struct.fields:
                raise ValueError(f"Host programs disagree on the fields of Struct '{name}'")
            self.fields_by_struct[name] = host_struct.fields
        self.place_types.update(program.classes)
        for name, host_variant in program.variants.items():
            arm_spec = tuple((arm.name, arm.type) for arm in host_variant.arms)
            existing_v = self.variant_arms_by_name.get(name)
            if existing_v is not None and existing_v != arm_spec:
                raise ValueError(f"Host programs disagree on the arms of Union '{name}'")
            self.variants[name] = host_variant
            self.variant_arms_by_name[name] = arm_spec
            if program.is_place(ConcreteType("variant", name)):
                self.place_types.add(name)
        for name, host_struct in program.structs.items():
            body = ", ".join(self.memory_type(field) for _, field in host_struct.fields) or "i8"
            self.type_lines[name] = f'%"struct.{name}" = type {{ {body} }}'
        for name in program.variants:
            vl = variant_layout(name, self.fields)
            if vl.payload_size == 0:
                self.type_lines[f"variant.{name}"] = f'%"variant.{name}" = type {{ i32 }}'
            else:
                align_ty = {1: "i8", 2: "i16", 4: "i32", 8: "i64"}[vl.payload_alignment]
                count = vl.payload_size // vl.payload_alignment
                self.type_lines[f"variant.{name}"] = f'%"variant.{name}" = type {{ i32, [{count} x {align_ty}] }}'
        self.program_index[id(program)] = (len(self.programs), program.public_symbols())
        for symbol, info in program.functions.items():
            name = self.function_name(program, symbol)
            if name not in self.function_text:
                self.function_text[name] = _FunctionEmitter(self, program, info).emit()
        for name, info in program.exported():
            exported = self.prefix + name
            if exported not in self.exports:
                self.exports[exported] = self._export(info, exported)
        self.programs.append(program)

    def function_name(self, program: HostProgram, symbol: str) -> str:
        """The LLVM name of a function of `program`. Public symbols keep their name, which reflection and exports
        refer to; every other function is qualified by its program, because each source file names its own
        helpers and the frontend gives an imported one the same `__vernon_shared__` name in every program."""

        index, public = self.program_index[id(program)]
        return f'@"vh.{symbol}"' if symbol in public else f'@"vh.{index}.{symbol}"'

    def _export(self, info: HostFunctionInfo, exported: str) -> str:
        parameters = self.parameter_types(info.parameters, info.result)
        declared = ", ".join(f"{kind} %a{index}" for index, kind in enumerate(parameters))
        forwarded = ", ".join(f"{kind.split(' ')[0]} %a{index}" for index, kind in enumerate(parameters))
        return (
            f'define i32 @"{exported}"({declared}) {{\n'
            f'entry:\n  %status = call i32 @"vh.{info.symbol}"({forwarded})\n  ret i32 %status\n}}\n'
        )

    def parameter_types(
        self, parameters: tuple[tuple[str, ConcreteType], ...], result: ConcreteType | None
    ) -> list[str]:
        lowered = []
        for _, value_type in parameters:
            if value_type.kind == "scalar" and value_type.name == "bool":
                lowered.append("i1 zeroext")
            elif value_type.kind in {"scalar", "handle", "enum"} or _is_niche_opt(value_type):
                lowered.append(self.register_type(value_type))
            else:
                lowered.append("ptr")
        if result is not None:
            lowered.append("ptr")
        return lowered

    def declare(self, name: str, line: str) -> None:
        self.declarations.setdefault(name, line)

    def intrinsic(self, base: str, value_type: str, arity: int = 1) -> str:
        suffix = {"float": "f32", "double": "f64", "i32": "i32", "i64": "i64"}[value_type]
        name = f"llvm.{base}.{suffix}"
        operands = ", ".join([value_type] * arity)
        self.declare(name, f"declare {value_type} @{name}({operands})")
        return f"@{name}"

    def string(self, value: str) -> tuple[str, int]:
        data = value.encode("utf-8")
        name = self.strings.get(data)
        if name is None:
            name = f"@.vh.str.{len(self.strings)}"
            self.strings[data] = name
            escaped = "".join(
                chr(byte) if 0x20 <= byte < 0x7F and byte not in {0x22, 0x5C} else f"\\{byte:02X}" for byte in data
            )
            self.global_lines.append(
                f'{name} = private unnamed_addr constant [{len(data) + 1} x i8] c"{escaped}\\00", align 1'
            )
        return name, len(data)

    def _const_ir_type(self, value_type: ConcreteType) -> str:
        if value_type.kind == "str":
            return "{ ptr, i64 }"
        if _is_owned_opt(value_type):
            return "{ i8, { ptr, i64 } }"
        return self.memory_type(value_type)

    def _const_ir_literal(self, value: object, value_type: ConcreteType) -> str:
        if value_type.kind == "scalar":
            if value_type.name == "bool":
                return "1" if value else "0"
            if _is_float(value_type.name):
                return _float_literal(value, value_type.name)  # type: ignore[arg-type]
            return _int_literal(value, value_type.name)  # type: ignore[arg-type]
        if value_type.kind in {"enum", "handle"}:
            return str(int(value))  # type: ignore[arg-type]
        if value_type.kind == "str":
            data, size = self.string(str(value))
            return f"{{ ptr {data}, i64 {size} }}"
        if value_type.kind == "optional":
            if _is_niche_opt(value_type):
                return "0" if value is None else str(int(value))  # type: ignore[arg-type]
            if value is None:
                return "zeroinitializer"
            inner = element_of(value_type)
            return f"{{ i8 1, {self._const_ir_type(inner)} {self._const_ir_literal(value, inner)} }}"
        if value_type.kind == "variant":
            vl = variant_layout(value_type.name, self.fields)
            tag = int(value[0])  # type: ignore[index]
            if vl.payload_size == 0:
                return f"{{ i32 {tag} }}"
            raw = pack(value, value_type, self.fields)
            fmt, align_ty = {1: ("B", "i8"), 2: ("H", "i16"), 4: ("I", "i32"), 8: ("Q", "i64")}[vl.payload_alignment]
            count = vl.payload_size // vl.payload_alignment
            chunks = struct.unpack_from(f"<{count}{fmt}", raw, vl.payload_offset)
            items = ", ".join(f"{align_ty} {c}" for c in chunks)
            return f"{{ i32 {tag}, [{count} x {align_ty}] [ {items} ] }}"
        if value_type.kind in {"tuple", "struct"}:
            mtypes = members(value_type, self.fields)
            items = ", ".join(
                f"{self._const_ir_type(mt)} {self._const_ir_literal(v, mt)}"
                for v, mt in zip(value, mtypes, strict=True)  # type: ignore[arg-type]
            )
            return f"{{ {items} }}"
        raise TypeError(f"unsupported Final constant type {value_type.spelling}")

    def const_value_global(self, const: HostConstTable) -> str:
        name = f'@"vh.const.{const.name}"'
        if name not in self.declarations:
            ty = self._const_ir_type(const.value_type)
            lit = self._const_ir_literal(const.value, const.value_type)
            self.global_lines.append(f"{name} = private unnamed_addr constant {ty} {lit}")
            self.declarations[name] = ""
        return name

    def const_list_global(self, const: HostConstTable) -> tuple[str, str, int]:
        elem = element_of(const.value_type)
        elem_ty = self._const_ir_type(elem)
        count = len(const.value)
        name = f'@"vh.const.{const.name}"'
        if name not in self.declarations:
            if count == 0:
                self.global_lines.append(f"{name} = private unnamed_addr constant [0 x {elem_ty}] zeroinitializer")
            else:
                items = ", ".join(f"{elem_ty} {self._const_ir_literal(item, elem)}" for item in const.value)
                self.global_lines.append(f"{name} = private unnamed_addr constant [{count} x {elem_ty}] [ {items} ]")
            self.declarations[name] = ""
        return name, elem_ty, count

    def const_dict_globals(self, const: HostConstTable) -> tuple[str, str, str, str, str, int]:
        key_type, val_type = key_of(const.value_type), element_of(const.value_type)
        key_ty = self._const_ir_type(key_type)
        val_ty = self._const_ir_type(val_type)
        count = len(const.value)
        keys_name = f'@"vh.const.{const.name}.keys"'
        vals_name = f'@"vh.const.{const.name}.vals"'
        find_name = f'@"vh.const_find.{const.name}"'
        if find_name not in self.function_text:
            if count == 0:
                self.global_lines.append(f"{keys_name} = private unnamed_addr constant [0 x {key_ty}] zeroinitializer")
                self.global_lines.append(f"{vals_name} = private unnamed_addr constant [0 x {val_ty}] zeroinitializer")
            else:
                k_items = ", ".join(f"{key_ty} {self._const_ir_literal(k, key_type)}" for k, _ in const.value)
                v_items = ", ".join(f"{val_ty} {self._const_ir_literal(v, val_type)}" for _, v in const.value)
                self.global_lines.append(
                    f"{keys_name} = private unnamed_addr constant [{count} x {key_ty}] [ {k_items} ]"
                )
                self.global_lines.append(
                    f"{vals_name} = private unnamed_addr constant [{count} x {val_ty}] [ {v_items} ]"
                )
            if key_type.kind == "str":
                eq_fn = self.str_equal_function()
                self.function_text[find_name] = (
                    f"define internal i64 {find_name}(ptr %kdata, i64 %klen) {{\n"
                    "entry:\n"
                    "  br label %loop\n"
                    "loop:\n"
                    "  %i = phi i64 [ 0, %entry ], [ %next, %miss ]\n"
                    f"  %done = icmp eq i64 %i, {count}\n"
                    "  br i1 %done, label %not_found, label %check\n"
                    "check:\n"
                    f"  %kp = getelementptr [{count} x {{ ptr, i64 }}], ptr {keys_name}, i64 0, i64 %i\n"
                    "  %kd_p = getelementptr { ptr, i64 }, ptr %kp, i32 0, i32 0\n"
                    "  %kl_p = getelementptr { ptr, i64 }, ptr %kp, i32 0, i32 1\n"
                    "  %kd = load ptr, ptr %kd_p\n"
                    "  %kl = load i64, ptr %kl_p\n"
                    f"  %eq = call i1 {eq_fn}(ptr %kdata, i64 %klen, ptr %kd, i64 %kl)\n"
                    "  br i1 %eq, label %found, label %miss\n"
                    "found:\n"
                    "  ret i64 %i\n"
                    "miss:\n"
                    "  %next = add i64 %i, 1\n"
                    "  br label %loop\n"
                    "not_found:\n"
                    "  ret i64 -1\n"
                    "}\n"
                )
            else:
                self.function_text[find_name] = (
                    f"define internal i64 {find_name}({key_ty} %key) {{\n"
                    "entry:\n"
                    "  br label %loop\n"
                    "loop:\n"
                    "  %i = phi i64 [ 0, %entry ], [ %next, %miss ]\n"
                    f"  %done = icmp eq i64 %i, {count}\n"
                    "  br i1 %done, label %not_found, label %check\n"
                    "check:\n"
                    f"  %kp = getelementptr [{count} x {key_ty}], ptr {keys_name}, i64 0, i64 %i\n"
                    f"  %kv = load {key_ty}, ptr %kp\n"
                    f"  %eq = icmp eq {key_ty} %key, %kv\n"
                    "  br i1 %eq, label %found, label %miss\n"
                    "found:\n"
                    "  ret i64 %i\n"
                    "miss:\n"
                    "  %next = add i64 %i, 1\n"
                    "  br label %loop\n"
                    "not_found:\n"
                    "  ret i64 -1\n"
                    "}\n"
                )
        return keys_name, key_ty, vals_name, val_ty, find_name, count

    def extern_parameters(self, extern: HostExtern) -> list[tuple[str, str]]:
        """(lowering, LLVM parameter text) per extern parameter, in C ABI order, plus the status out pointer."""

        lowered: list[tuple[str, str]] = []
        free_integer_registers = 6
        parameters: list[ConcreteType | None] = [value_type for _, value_type in extern.parameters]
        if extern.type_argument is not None:
            parameters.insert(extern.type_argument[0], None)
        for value_type in parameters:
            if value_type is None:
                lowered.append(("type", "ptr"))
                free_integer_registers = max(free_integer_registers - 1, 0)
                continue
            if value_type.kind in TRANSFERRED_KINDS:
                # A str and a VhSpan are both `{pointer, uint64_t}`, passed alike.
                if self.abi.kind == "sysv":
                    # An aggregate of two INTEGER eightbytes goes in registers only if both fit; otherwise on the stack.
                    if free_integer_registers >= 2:
                        lowered.append(("str_pair", "ptr, i64"))
                        free_integer_registers -= 2
                    else:
                        lowered.append(("str_byval", "ptr byval({ ptr, i64 }) align 8"))
                elif self.abi.kind == "aarch64":
                    lowered.append(("str_array", "[2 x i64]"))
                elif self.abi.kind == "wasm32":
                    lowered.append(("str_byval", "ptr byval({ ptr, i64 }) align 8"))
                else:
                    lowered.append(("str_indirect", "ptr"))
                continue
            if value_type.kind == "scalar" and value_type.name == "bool":
                lowered.append(("value", "i1 zeroext"))
            elif value_type.kind in {"scalar", "handle", "enum"}:
                lowered.append(("value", self.register_type(value_type)))
            else:
                lowered.append(("pointer", "ptr"))
            if not (value_type.kind == "scalar" and _is_float(value_type.name)):
                free_integer_registers = max(free_integer_registers - 1, 0)
        if extern.abi == ExternAbi.STATUS and extern.result is not None:
            lowered.append(("out", "ptr"))
            if extern.result.kind in TRANSFERRED_KINDS:
                lowered.append(("allocator", "ptr"))
        return lowered

    def declare_extern(self, extern: HostExtern) -> None:
        parameters = ", ".join(text for _, text in self.extern_parameters(extern))
        if extern.abi == ExternAbi.STATUS:
            result = "i32"
        elif extern.result is None:
            result = "void"
        elif extern.result.kind == "scalar" and extern.result.name == "bool":
            result = "zeroext i1"
        else:
            result = self.register_type(extern.result)
        self.declare(extern.symbol, f'declare {result} @"{extern.symbol}"({parameters})')

    def text(self) -> str:
        from .reflect import emit_reflection

        emit_reflection(self)
        parts = [*self.type_lines.values(), "", *self.global_lines, "", *self.declarations.values(), ""]
        parts.extend(self.function_text.values())
        parts.extend(self.exports.values())
        return "\n".join(parts) + "\n"


class _FunctionEmitter:
    def __init__(self, module: ModuleEmitter, program: HostProgram, info: HostFunctionInfo):
        self.module = module
        self.program = program
        self.info = info
        self.lines: list[str] = []
        self.allocas: list[str] = []
        self.counter = 0
        self.slots: dict[str, str] = {}
        # Class-typed parameters: the instance pointer itself, never copied into a slot.
        self.places: dict[str, str] = {}
        # Each loop's continue and break labels, with the depth of `scopes` where its body starts.
        self.loops: list[tuple[str, str, int]] = []
        # The open `with` scopes, innermost last: each closer and the slot holding the handle it closes.
        self.scopes: list[tuple[HostExtern, str]] = []
        self.try_handlers: list[tuple[str, str, int]] = []
        self.terminated = False
        # Expressions already evaluated, by node identity: an augmented assignment's indices, which Python
        # evaluates once although the target is both read and written.
        self.evaluated: dict[int, str] = {}
        # The records the function owns, with their types: its str and storage locals and what its f-strings and +
        # build, which every exit releases. A function owning any returns through `vh.exit`, with its status in
        # `status_slot`.
        self.owned: list[tuple[str, ConcreteType]] = []
        self.cleanup = False
        self.status_slot = ""

    # Blocks and instructions.

    def temporary(self) -> str:
        self.counter += 1
        return f"%t{self.counter}"

    def label(self, hint: str) -> str:
        self.counter += 1
        return f"{hint}{self.counter}"

    def start(self, label: str) -> None:
        self.lines.append(f"{label}:")
        self.terminated = False

    def instruction(self, text: str) -> None:
        if self.terminated:
            # Code after break, continue, or return still has to sit in a block; it is unreachable.
            self.start(self.label("dead"))
        self.lines.append(f"  {text}")

    def value(self, text: str) -> str:
        result = self.temporary()
        self.instruction(f"{result} = {text}")
        return result

    def terminate(self, text: str) -> None:
        self.instruction(text)
        self.terminated = True

    def alloca(self, llvm_type: str) -> str:
        name = self.temporary()
        self.allocas.append(f"  {name} = alloca {llvm_type}")
        return name

    def branch_on(self, condition: str, true_label: str, false_label: str) -> None:
        self.terminate(f"br i1 {condition}, label %{true_label}, label %{false_label}")

    def jump(self, label: str) -> None:
        self.terminate(f"br label %{label}")

    def fail(self, status: str | int) -> None:
        if self.try_handlers:
            handler_label, handler_status, scope_depth = self.try_handlers[-1]
            for closer, slot in reversed(self.scopes[scope_depth:]):
                self.call_closer(closer, slot)
            self.instruction(f"store i32 {status}, ptr {handler_status}")
            self.jump(handler_label)
            return
        self.leave(status)

    def fail_if(self, condition: str, status: int) -> None:
        failed, passed = self.label("fail"), self.label("ok")
        self.branch_on(condition, failed, passed)
        self.start(failed)
        self.fail(status)
        self.start(passed)

    def propagate(self, status: str) -> None:
        failed = self.value(f"icmp ne i32 {status}, 0")
        bad, passed = self.label("fail"), self.label("ok")
        self.branch_on(failed, bad, passed)
        self.start(bad)
        self.fail(status)
        self.start(passed)

    def leave(self, status: str | int, scopes: list[tuple[HostExtern, str]] | None = None) -> None:
        """Returns `status`, through the exit block that releases the function's records when it owns any. The open
        `scopes` close first, innermost first: on a failure each closes and the failure stands; on success a closer's
        failure becomes the result, and the scopes outside it close as on any failure."""

        scopes = self.scopes if scopes is None else scopes
        if status == 0:
            self.close_scopes(scopes, 0)
        else:
            for closer, slot in reversed(scopes):
                self.call_closer(closer, slot)
        if not self.cleanup:
            self.terminate(f"ret i32 {status}")
            return
        self.instruction(f"store i32 {status}, ptr {self.status_slot}")
        self.jump("vh.exit")

    def close_scopes(self, scopes: list[tuple[HostExtern, str]], depth: int) -> None:
        """Closes `scopes[depth:]` innermost first on a successful path; a closer's failure leaves the function with
        its status, closing the scopes outside it."""

        for index in reversed(range(depth, len(scopes))):
            status = self.call_closer(*scopes[index])
            if status is not None:
                failed = self.value(f"icmp ne i32 {status}, 0")
                bad, passed = self.label("fail"), self.label("ok")
                self.branch_on(failed, bad, passed)
                self.start(bad)
                self.leave(status, scopes[:index])
                self.start(passed)

    def call_closer(self, closer: HostExtern, slot: str) -> str | None:
        """Calls `closer` on the handle in `slot`; its status, when its abi returns one."""

        module = self.module
        module.declare_extern(closer)
        handle_type = closer.parameters[0][1]
        handle = self.load(handle_type, slot)
        lowering, text = next(item for item in module.extern_parameters(closer) if item[0] != "type")
        argument = f"{text} {handle}" if lowering == "value" else f"ptr {self.spill(handle, handle_type)}"
        if closer.abi == ExternAbi.STATUS:
            return self.value(f'call i32 @"{closer.symbol}"({argument})')
        self.instruction(f'call void @"{closer.symbol}"({argument})')
        return None

    def owned_record(self, value_type: ConcreteType) -> str:
        """A str or storage record the function owns: empty from entry, so every exit can release it."""

        memory = self.module.memory_type(value_type)
        record = self.alloca(memory)
        self.allocas.append(f"  store {memory} zeroinitializer, ptr {record}")
        self.owned.append((record, value_type))
        return record

    def owned_str(self) -> str:
        return self.owned_record(ConcreteType("str", "str"))

    # Class instances: a function owns the instances its owned locals hold and the temporaries that new instances
    # are built in. Each starts zeroed and is released at every exit; a move zeroes its source, so releasing it again
    # does nothing.

    def instance_slot(self, value_type: ConcreteType) -> str:
        if self.module.owns_memory(value_type):
            return self.owned_record(value_type)
        memory = self.module.memory_type(value_type)
        slot = self.alloca(memory)
        self.allocas.append(f"  store {memory} zeroinitializer, ptr {slot}")
        return slot

    def size_of(self, value_type: ConcreteType) -> int:
        return layout(value_type, self.module.fields).size

    def release(self, address: str, value_type: ConcreteType) -> None:
        if self.module.owns_memory(value_type):
            self.instruction(f"call void {self.module.fini_function(value_type)}(ptr {address})")

    def move(self, target: str, source: str, value_type: ConcreteType) -> None:
        """Moves an instance into memory holding none, leaving the source zeroed: empty, with nothing to release."""

        size = self.size_of(value_type)
        self.memcpy(target, source, size)
        self.module.declare("llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)")
        self.instruction(f"call void @llvm.memset.p0.i64(ptr {source}, i8 0, i64 {size}, i1 false)")

    def copy_into(self, target: str, source: str, value_type: ConcreteType) -> None:
        """Deep-copies `source` into zeroed memory at `target`; a failure leaves a partial copy that releasing the
        target frees."""

        if self.module.owns_memory(value_type):
            self.propagate(self.value(f"call i32 {self.module.copy_function(value_type)}(ptr {target}, ptr {source})"))
        else:
            self.memcpy(target, source, self.size_of(value_type))

    def assign_copy(self, target: ast.expr, value: ast.expr) -> None:
        """Copies a list, dict or storage into a record of its own, then releases the target's and moves the copy
        in, so the copy may read the container it replaces and a failed one leaves the target as it was."""

        value_type = self.local_or_expression_type(value)
        copied = _copied(value)
        assert copied is not None
        source = self.storage_record(copied) if value_type.kind == "storage" else self.container(copied)
        built = self.owned_record(value_type)
        self.copy_into(built, source, value_type)
        record = self.storage_record(target) if value_type.kind == "storage" else self.container(target)
        self.release(record, value_type)
        self.move(record, built, value_type)

    def creates(self, node: ast.expr) -> bool:
        """Whether `node` evaluates to a new instance: a constructor, a call returning one, a pop or a deepcopy."""

        return isinstance(node, ast.Call) and self.program.is_place(self.info.expression_type(node))

    def instance(self, node: ast.expr, expected_type: ConcreteType | None = None) -> str:
        """The address of the new instance `node` evaluates to, which the caller moves or releases: an owned local
        moved out, a union upcast, or a temporary built by a constructor, a call or a pop."""

        value_type = self.info.expression_type(node)
        if expected_type is not None and expected_type != value_type and expected_type.kind == "variant":
            temporary = self.instance_slot(expected_type)
            self.store_union_upcast(temporary, node, expected_type)
            return temporary
        if isinstance(node, ast.IfExp):
            target_type = expected_type or value_type
            temporary = self.instance_slot(target_type)
            then_label, else_label, done = self.label("ifexp"), self.label("ifelse"), self.label("ifend")
            self.branch_on(self.condition(node.test), then_label, else_label)
            for label, branch in ((then_label, node.body), (else_label, node.orelse)):
                self.start(label)
                if target_type.kind == "variant":
                    self.store_union_upcast(temporary, branch, target_type)
                else:
                    self.move(temporary, self.instance(branch, target_type), target_type)
                self.jump(done)
            self.start(done)
            return temporary
        if isinstance(node, ast.Name):
            return self.slots[node.id]
        assert isinstance(node, ast.Call)
        temporary = self.instance_slot(value_type)
        if (copied := _copied(node)) is not None:
            source = self.instance(copied) if self.creates(copied) else self.place_address(copied)
            assert source is not None
            self.copy_into(temporary, source, value_type)
            return temporary
        if isinstance(node.func, ast.Attribute):
            container = node.func.value
            container_type = self.info.expression_type(container)
            if container_type.kind == "list":
                record, elem_ptr, index, size = self.list_pop_prepare(container, container_type, node)
                self.memcpy(temporary, elem_ptr, self.size_of(value_type))
                self.list_pop_finish(record, container_type, index, size)
                return temporary
            key = self.dict_key(node.args[0], container_type)
            index = self.dict_call("Find", container, key)
            self.fail_if(self.value(f"icmp slt i64 {index}, 0"), HostStatus.KEY_NOT_FOUND)
            self.memcpy(temporary, self.dict_member(container, index, 2), self.size_of(value_type))
            self.dict_call("Remove", container, key, self.allocator())
            return temporary
        name = _call_name(node)
        if name in self.program.functions:
            self.function_call(self.program.functions[name], node, temporary)
            return temporary
        init = self.module.function_name(self.program, self.program.classes[name].init)
        self.propagate(self.value(f"call i32 {init}(ptr {temporary})"))
        self.construct_fields(temporary, value_type, node)
        return temporary

    def construct_fields(self, address: str, class_type: ConcreteType, node: ast.Call) -> None:
        """Assigns the `field=value` keywords of a constructor, in order, into the new instance at `address`, which
        nothing else can reach yet. A failing value leaves the instance for the caller's release."""

        fields = self.module.fields(class_type.name)
        names = [name for name, _ in fields]
        memory = self.module.memory_type(class_type)
        for position, keyword in enumerate(node.keywords):
            assert keyword.arg is not None
            field_type = dict(fields)[keyword.arg]
            field = self.value(f"getelementptr {memory}, ptr {address}, i32 0, i32 {names.index(keyword.arg)}")
            if field_type.kind == "str":
                later = [item.value for item in node.keywords[position + 1 :]]
                data, size = self.stable_str_operand(keyword.value, later)
                self.copy_str(field, data, size)
            elif self.module.is_owned_value(field_type):
                self.store_owned_value(field, keyword.value, field_type)
            elif self.program.is_place(field_type):
                source = self.instance(keyword.value, field_type)
                self.release(field, field_type)
                self.move(field, source, field_type)
            else:
                self.store(self.typed(keyword.value, field_type), field_type, field)

    def assign_instance(self, target: ast.expr, value: ast.expr) -> None:
        """Binds a borrowed name, or moves a new instance into a place, releasing what the place held. The instance
        is built first, as Python evaluates the value before the target."""

        if isinstance(target, ast.Name) and self.info.class_locals.get(target.id) != "owned":
            address = self.place_address(value)
            assert address is not None
            self.instruction(f"store ptr {address}, ptr {self.slots[target.id]}")
            return
        target_type = self.target_slot_type(target)
        if target_type.kind == "none":
            target_type = self.info.expression_type(value)
        source = self.instance(value, target_type)
        address = self.slots[target.id] if isinstance(target, ast.Name) else self.place_address(target, True)
        assert address is not None
        self.release(address, target_type)
        self.move(address, source, target_type)

    # Memory and aggregates.

    def to_memory(self, value: str, value_type: ConcreteType) -> str:
        if value_type.kind == "scalar" and value_type.name == "bool":
            return self.value(f"zext i1 {value} to i8")
        return value

    def from_memory(self, value: str, value_type: ConcreteType) -> str:
        if value_type.kind == "scalar" and value_type.name == "bool":
            return self.value(f"icmp ne i8 {value}, 0")
        return value

    def store(self, value: str, value_type: ConcreteType, pointer: str) -> None:
        memory = self.to_memory(value, value_type)
        self.instruction(f"store {self.module.memory_type(value_type)} {memory}, ptr {pointer}")

    def load(self, value_type: ConcreteType, pointer: str) -> str:
        loaded = self.value(f"load {self.module.memory_type(value_type)}, ptr {pointer}")
        return self.from_memory(loaded, value_type)

    def spill(self, value: str, value_type: ConcreteType) -> str:
        pointer = self.alloca(self.module.memory_type(value_type))
        self.store(value, value_type, pointer)
        return pointer

    def member_types(self, value_type: ConcreteType) -> tuple[ConcreteType, ...]:
        if value_type.kind == "tensor":
            return (element_of(value_type),) * tensor_count(value_type)
        return members(value_type, self.module.fields)

    def extract(self, aggregate: str, value_type: ConcreteType, index: int) -> str:
        member = self.member_types(value_type)[index]
        item = self.value(f"extractvalue {self.module.memory_type(value_type)} {aggregate}, {index}")
        return self.from_memory(item, member)

    def build(self, value_type: ConcreteType, items: list[str]) -> str:
        memory = self.module.memory_type(value_type)
        member_types = self.member_types(value_type)
        if not member_types:
            return "zeroinitializer"
        aggregate = "poison"
        for index, (item, member) in enumerate(zip(items, member_types, strict=True)):
            stored = self.to_memory(item, member)
            aggregate = self.value(
                f"insertvalue {memory} {aggregate}, {self.module.memory_type(member)} {stored}, {index}"
            )
        return aggregate

    # Conversions.

    def convert(self, value: str, source: ConcreteType, target: ConcreteType) -> str:
        if source == target:
            return value
        if target.kind == "optional":
            inner = element_of(target)
            if source.kind == "none":
                return "0" if _is_niche_opt(target) else "zeroinitializer"
            if source.kind == "optional":
                src_inner = element_of(source)
                if _is_niche_opt(target) and _is_niche_opt(source):
                    return value
                has = self.extract(value, source, 0)
                present_label, absent_label, done = (
                    self.label("opt_some"),
                    self.label("opt_none"),
                    self.label("opt_end"),
                )
                slot = self.alloca(self.module.memory_type(target))
                self.branch_on(has, present_label, absent_label)
                self.start(present_label)
                converted = self.convert(self.extract(value, source, 1), src_inner, inner)
                self.store(self.build(target, ["true", converted]), target, slot)
                self.jump(done)
                self.start(absent_label)
                self.instruction(f"store {self.module.memory_type(target)} zeroinitializer, ptr {slot}")
                self.jump(done)
                self.start(done)
                return self.load(target, slot)
            wrapped = self.convert(value, source, inner)
            if _is_niche_opt(target):
                return wrapped
            return self.build(target, ["true", wrapped])
        if source.kind == "optional":
            inner = element_of(source)
            unwrapped = value if _is_niche_opt(source) else self.extract(value, source, 1)
            return self.convert(unwrapped, inner, target)
        if target.kind == "variant":
            host_variant = self.program.variants[target.name]
            vl = variant_layout(target.name, self.module.fields)
            mem = self.module.memory_type(target)
            slot = self.alloca(mem)
            self.instruction(f"store {mem} zeroinitializer, ptr {slot}")
            if source.kind == "variant":
                inner_hv = self.program.variants[source.name]
                inner_vl = variant_layout(source.name, self.module.fields)
                src_ptr = self.spill(value, source)
                src_tag = self.value(f"load i32, ptr {src_ptr}")
                done = self.label("upcast_done")
                default_lbl = self.label("upcast_unreach")
                arm_labels = [self.label(f"upcast_{arm.tag}") for arm in inner_hv.arms]
                cases = "\n".join(
                    f"    i32 {arm.tag}, label %{lbl}" for arm, lbl in zip(inner_hv.arms, arm_labels, strict=True)
                )
                self.terminate(f"switch i32 {src_tag}, label %{default_lbl} [\n{cases}\n  ]")
                self.start(default_lbl)
                self.terminate("unreachable")
                for arm, lbl in zip(inner_hv.arms, arm_labels, strict=True):
                    self.start(lbl)
                    dst_tag = host_variant.tag_of_type(arm.type)
                    assert dst_tag is not None
                    self.instruction(f"store i32 {dst_tag}, ptr {slot}")
                    if vl.arm_layouts[dst_tag].size > 0:
                        dst_p = self.value(f"getelementptr inbounds i8, ptr {slot}, i64 {vl.payload_offset}")
                        src_p = self.value(f"getelementptr inbounds i8, ptr {src_ptr}, i64 {inner_vl.payload_offset}")
                        self.memcpy(dst_p, src_p, vl.arm_layouts[dst_tag].size)
                    self.jump(done)
                self.start(done)
                return self.load(target, slot)
            tag = host_variant.tag_of_type(source)
            if tag is not None:
                arm_type = host_variant.arms[tag].type
            else:
                resolved = resolve_variant_member(source, tuple((arm.name, arm.type) for arm in host_variant.arms))
                assert resolved is not None, f"cannot upcast {source.spelling} to {target.spelling}"
                arm_name, arm_type = resolved
                tag = host_variant.arm_index(arm_name)
            converted = self.convert(value, source, arm_type)
            self.instruction(f"store i32 {tag}, ptr {slot}")
            if vl.arm_layouts[tag].size > 0:
                payload_ptr = self.value(f"getelementptr inbounds i8, ptr {slot}, i64 {vl.payload_offset}")
                self.store(converted, arm_type, payload_ptr)
            return self.load(target, slot)
        if target.kind == "tensor":
            target_element = element_of(target)
            if source.kind == "scalar":
                item = self.convert_scalar(value, source.name, target_element.name)
                return self.build(target, [item] * tensor_count(target))
            source_element = element_of(source)
            return self.build(
                target,
                [
                    self.convert_scalar(self.extract(value, source, index), source_element.name, target_element.name)
                    for index in range(tensor_count(target))
                ],
            )
        if target.kind == "scalar" and source.kind == "scalar":
            return self.convert_scalar(value, source.name, target.name)
        if target.kind == "scalar" and source.kind == "enum":
            return self.convert_scalar(value, "i32", target.name)
        if target.kind == "tuple" and source.kind == "tuple":
            sources = self.member_types(source)
            return self.build(
                target,
                [
                    self.convert(self.extract(value, source, index), item_source, item_target)
                    for index, (item_source, item_target) in enumerate(
                        zip(sources, self.member_types(target), strict=True)
                    )
                ],
            )
        raise TypeError(f"cannot convert {source.spelling} to {target.spelling}")

    def convert_scalar(self, value: str, source: str, target: str) -> str:
        if source == target:
            return value
        source_type, target_type = _LLVM_SCALARS[source], _LLVM_SCALARS[target]
        if target == "bool":
            if _is_float(source):
                return self.value(f"fcmp une {source_type} {value}, 0.0")
            return self.value(f"icmp ne {source_type} {value}, 0")
        if _is_float(target):
            if source == "bool":
                return self.value(f"uitofp i1 {value} to {target_type}")
            if _is_float(source):
                operation = "fpext" if target == "f64" else "fptrunc"
                return self.value(f"{operation} {source_type} {value} to {target_type}")
            operation = "uitofp" if source.startswith("u") else "sitofp"
            return self.value(f"{operation} {source_type} {value} to {target_type}")
        if _is_float(source):
            base = "fptoui.sat" if target.startswith("u") else "fptosi.sat"
            suffix = "f32" if source == "f32" else "f64"
            name = f"llvm.{base}.{target_type}.{suffix}"
            self.module.declare(name, f"declare {target_type} @{name}({source_type})")
            return self.value(f"call {target_type} @{name}({source_type} {value})")
        if source == "bool":
            return self.value(f"zext i1 {value} to {target_type}")
        if source_type == target_type:
            return value
        if _BITS[target] > _BITS[source]:
            operation = "zext" if source.startswith("u") else "sext"
            return self.value(f"{operation} {source_type} {value} to {target_type}")
        return self.value(f"trunc {source_type} {value} to {target_type}")

    # Functions and statements.

    def emit(self) -> str:
        info = self.info
        module = self.module
        parameters = module.parameter_types(info.parameters, info.result)
        declared = ", ".join(f"{kind} %a{index}" for index, kind in enumerate(parameters))
        self.start("entry")
        self.cleanup = _owns_records(info, self.program)
        if self.cleanup:
            self.status_slot = self.alloca("i32")
        for index, (name, value_type) in enumerate(info.parameters):
            if self.program.is_place(value_type) or value_type.kind in {"list", "dict"}:
                self.places[name] = f"%a{index}"
        for name, value_type in info.local_types.items():
            if name in self.places:
                continue
            class_local = info.class_locals.get(name)
            if class_local == "owned":
                self.slots[name] = self.instance_slot(value_type)
            elif class_local is not None:
                # A borrowed name or a loop's element holds the address of the instance it refers to.
                self.slots[name] = self.alloca("ptr")
            elif value_type.kind in _OWNED_LOCAL_KINDS or module.is_owned_value(value_type):
                self.slots[name] = self.owned_record(value_type)
            else:
                self.slots[name] = self.alloca(module.memory_type(value_type))
        if any(host_class.init == info.symbol for host_class in self.program.classes.values()):
            # Fields without a default, and a class field's padding, start zeroed.
            self_type = info.parameters[0][1]
            self.instruction(f"store {module.memory_type(self_type)} zeroinitializer, ptr {self.places['self']}")
            self.allocate_static_storages(self_type)
        for index, (name, value_type) in enumerate(info.parameters):
            if name in self.places:
                continue
            if value_type.kind in {"scalar", "handle", "enum"} or _is_niche_opt(value_type):
                self.store(f"%a{index}", value_type, self.slots[name])
            elif value_type.kind == "str":
                # The caller's view may read a field this function assigns, so the parameter is a copy.
                data = self.value(f"load ptr, ptr %a{index}")
                size_pointer = self.value(f"getelementptr inbounds {{ ptr, i64 }}, ptr %a{index}, i32 0, i32 1")
                self.copy_str(self.slots[name], data, self.value(f"load i64, ptr {size_pointer}"))
            elif module.is_owned_value(value_type):
                self.copy_into(self.slots[name], f"%a{index}", value_type)
            else:
                memory = module.memory_type(value_type)
                copied = self.value(f"load {memory}, ptr %a{index}")
                self.instruction(f"store {memory} {copied}, ptr {self.slots[name]}")
        self.block(info.source.body)
        if not self.terminated:
            self.leave(0)
        if self.cleanup:
            self.start("vh.exit")
            for record, value_type in self.owned:
                self.instruction(f"call void {module.fini_function(value_type)}(ptr {record})")
            self.terminate(f"ret i32 {self.value(f'load i32, ptr {self.status_slot}')}")
        body = [self.lines[0], *self.allocas, *self.lines[1:]]
        name = self.module.function_name(self.program, info.symbol)
        return f"define internal i32 {name}({declared}) {{\n" + "\n".join(body) + "\n}\n"

    @property
    def out_pointer(self) -> str:
        return f"%a{len(self.info.parameters)}"

    def block(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)
            # Inference types a block only up to its first jump, so what follows has no types to emit from.
            if isinstance(statement, (ast.Return, ast.Break, ast.Continue, ast.Raise)):
                break

    def statement(self, statement: ast.stmt) -> None:
        info = self.info
        # `[]` and `{}` empty a container field or local; non-empty displays build into a fresh container and move it in.
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(statement.value, ast.List):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
            if statement.value.elts:
                self.assign_list_display(target, statement.value)
            else:
                self.list_clear(target)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(statement.value, ast.ListComp):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
            self.assign_listcomp(target, statement.value)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(statement.value, ast.Dict):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
            if statement.value.keys:
                self.assign_dict_display(target, statement.value)
            else:
                self.dict_clear(target)
        elif (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and statement.value is not None
            and self.program.is_place(
                self.target_slot_type(statement.targets[0] if isinstance(statement, ast.Assign) else statement.target)
            )
        ):
            self.assign_instance(
                statement.targets[0] if isinstance(statement, ast.Assign) else statement.target, statement.value
            )
        elif (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and (extern := self.transferring_extern(statement.value)) is not None
        ):
            assert isinstance(statement.value, ast.Call)
            self.assign_extern_result(
                statement.targets[0] if isinstance(statement, ast.Assign) else statement.target,
                extern,
                statement.value,
            )
        elif isinstance(statement, ast.Expr) and self.creates(statement.value):
            self.release(self.instance(statement.value), info.expression_type(statement.value))
        elif (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and info.expression_type(statement.value).kind == "str"
        ):
            self.str_operand(statement.value)
        elif (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and self.module.is_owned_value(info.expression_type(statement.value))
        ):
            self.owned_value_address(statement.value, info.expression_type(statement.value))
        elif (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and info.expression_type(statement.value).kind in {"list", "dict"}
        ):
            self.materialize_container(statement.value)
        elif isinstance(statement, ast.Return) and info.result is not None and self.program.is_place(info.result):
            assert statement.value is not None
            self.move(self.out_pointer, self.instance(statement.value, info.result), info.result)
            self.leave(0)
        elif isinstance(statement, ast.Return) and info.result is not None and info.result.kind in {"list", "dict"}:
            assert statement.value is not None
            if (
                isinstance(statement.value, ast.Name)
                and statement.value.id in self.slots
                and statement.value.id not in self.places
            ):
                self.move(self.out_pointer, self.slots[statement.value.id], info.result)
            else:
                built = self.materialize_container(statement.value)
                self.move(self.out_pointer, built, info.result)
            self.leave(0)
        elif isinstance(statement, ast.Return) and info.result is not None and self.module.is_owned_value(info.result):
            assert statement.value is not None
            self.store_owned_value(self.out_pointer, statement.value, info.result)
            self.leave(0)
        elif isinstance(statement, ast.Return) and info.result is not None and info.result.kind == "str":
            assert statement.value is not None
            data, size = self.str_operand(statement.value)
            self.copy_str(self.out_pointer, data, size)
            self.leave(0)
        elif (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and statement.value is not None
            and self.module.is_owned_value(
                self.target_slot_type(statement.targets[0] if isinstance(statement, ast.Assign) else statement.target)
            )
        ):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
            self.assign_owned_value(target, statement.value, self.target_slot_type(target))
        elif isinstance(statement, ast.Assign) and info.expression_type(statement.value).kind == "str":
            self.assign_str(statement.targets[0], statement.value)
        elif (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and statement.value is not None
            and info.expression_type(statement.value).kind in {"list", "dict", "storage"}
            and _copied(statement.value) is not None
        ):
            self.assign_copy(
                statement.targets[0] if isinstance(statement, ast.Assign) else statement.target, statement.value
            )
        elif (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and statement.value is not None
            and info.expression_type(statement.value).kind in {"list", "dict"}
        ):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
            container_type = info.expression_type(statement.value)
            built = self.materialize_container(statement.value)
            record = self.container(target)
            self.release(record, container_type)
            self.move(record, built, container_type)
        elif (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and statement.value is not None
            and info.expression_type(statement.value).kind == "storage"
        ):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
            assert isinstance(statement.value, ast.Call)
            self.assign_storage(target, statement.value)
        elif isinstance(statement, ast.Delete):
            for target in statement.targets:
                assert isinstance(target, ast.Subscript)
                dict_type = info.expression_type(target.value)
                key = self.dict_key(target.slice, dict_type)
                if self.module.owns_memory(element_of(dict_type)):
                    index = self.dict_call("Find", target.value, key)
                    self.fail_if(self.value(f"icmp slt i64 {index}, 0"), HostStatus.KEY_NOT_FOUND)
                    self.release(self.dict_member(target.value, index, 2), element_of(dict_type))
                removed = self.dict_call("Remove", target.value, key, self.value('load ptr, ptr @"vh.allocator"'))
                self.fail_if(self.value(f"icmp eq i32 {removed}, 0"), HostStatus.KEY_NOT_FOUND)
        elif isinstance(statement, ast.Assign):
            value = self.expression(statement.value)
            self.assign(statement.targets[0], value, info.expression_type(statement.value))
        elif isinstance(statement, ast.AnnAssign):
            if statement.value is not None and info.expression_type(statement.value).kind == "str":
                self.assign_str(statement.target, statement.value)
            elif statement.value is not None:
                value = self.expression(statement.value)
                self.assign(statement.target, value, info.expression_type(statement.value))
        elif isinstance(statement, ast.AugAssign) and info.expression_type(statement.value).kind == "str":
            # Python reads the target before evaluating the operand, which may change it.
            joined = self.owned_str()
            self.instruction(f"store i64 0, ptr {self.list_size_pointer(joined)}")
            self.append_str(joined, statement.target)
            self.append_str(joined, statement.value)
            self.copy_str(self.str_record(statement.target, store=True), self.list_data(joined), self.list_size(joined))
        elif isinstance(statement, ast.AugAssign):
            target_type = info.expression_type(statement.target)
            if isinstance(statement.target, ast.Subscript) and (plan := self.selection_plan(statement.target)):
                for index in self.selection_index_nodes(plan):
                    self.evaluated[id(index)] = self.expression(index)
            elif isinstance(statement.target, ast.Subscript):
                indices = statement.target.slice
                for index in indices.elts if isinstance(indices, ast.Tuple) else [indices]:
                    if info.expression_type(index).kind != "str":
                        self.evaluated[id(index)] = self.expression(index)
            current = self.expression(statement.target)
            value = self.expression(statement.value)
            result = self.arithmetic(
                _BINARY[type(statement.op)],
                current,
                target_type,
                value,
                info.expression_type(statement.value),
                target_type,
            )
            self.assign(statement.target, result, target_type)
        elif isinstance(statement, ast.Expr):
            self.expression(statement.value)
        elif isinstance(statement, ast.Return):
            if statement.value is not None:
                assert info.result is not None
                value = self.typed(statement.value, info.result)
                self.store(value, info.result, self.out_pointer)
            self.leave(0)
        elif isinstance(statement, ast.If):
            then_label, else_label, done = self.label("then"), self.label("else"), self.label("endif")
            self.branch_on(self.condition(statement.test), then_label, else_label)
            self.start(then_label)
            self.block(statement.body)
            self.jump(done)
            self.start(else_label)
            self.block(statement.orelse)
            self.jump(done)
            self.start(done)
        elif isinstance(statement, ast.Match):
            self.match_statement(statement)
        elif isinstance(statement, ast.While):
            header, body, otherwise, done = (self.label(hint) for hint in ("while", "body", "whileelse", "endwhile"))
            self.jump(header)
            self.start(header)
            self.branch_on(self.condition(statement.test), body, otherwise)
            self.start(body)
            self.loops.append((header, done, len(self.scopes)))
            self.block(statement.body)
            self.loops.pop()
            self.jump(header)
            self.start(otherwise)
            self.block(statement.orelse)
            self.jump(done)
            self.start(done)
        elif isinstance(statement, ast.For):
            self.for_loop(statement)
        elif isinstance(statement, (ast.Break, ast.Continue)):
            latch, done, depth = self.loops[-1]
            self.close_scopes(self.scopes, depth)
            self.jump(done if isinstance(statement, ast.Break) else latch)
        elif isinstance(statement, ast.With):
            self.scoped(statement.items, statement.body)
        elif isinstance(statement, ast.Try):
            handler = statement.handlers[0]
            handler_status = self.alloca("i32")
            handler_label, done = self.label("except"), self.label("endtry")
            self.try_handlers.append((handler_label, handler_status, len(self.scopes)))
            self.block(statement.body)
            self.try_handlers.pop()
            if not self.terminated:
                self.jump(done)
            self.start(handler_label)
            if handler.name is not None:
                code = self.value(f"load i32, ptr {handler_status}")
                self.instruction(f"store i32 {code}, ptr {self.slots[handler.name]}")
            self.block(handler.body)
            if not self.terminated:
                self.jump(done)
            self.start(done)
        elif isinstance(statement, ast.Raise):
            assert isinstance(statement.exc, ast.Call)
            if statement.exc.args:
                raw = self.typed(statement.exc.args[0], ConcreteType("scalar", "i32"))
                is_zero = self.value(f"icmp eq i32 {raw}, 0")
                code: str | int = self.value(f"select i1 {is_zero}, i32 {int(HostStatus.INVALID_VALUE)}, i32 {raw}")
            else:
                code = int(HostStatus.INVALID_VALUE)
            self.fail(code)
        elif isinstance(statement, ast.Pass):
            return
        else:
            raise TypeError(f"unsupported Host statement {type(statement).__name__}")

    def match_pattern_constant(self, pattern: ast.pattern, subject_type: ConcreteType) -> int:
        assert isinstance(pattern, ast.MatchValue)
        if subject_type.kind == "enum":
            assert isinstance(pattern.value, ast.Attribute)
            return self.program.enums[subject_type.name].value(pattern.value.attr)
        node = pattern.value
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        assert isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant)
        assert isinstance(node.operand.value, int)
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value

    def match_statement(self, statement: ast.Match) -> None:
        subject_type = self.info.expression_type(statement.subject)
        if subject_type.kind == "variant":
            self.match_variant_statement(statement, subject_type)
            return
        subject = self.typed(statement.subject, subject_type)
        llvm_type = self.module.register_type(subject_type)
        done = self.label("endmatch")
        case_labels: list[str] = []
        arms: list[str] = []
        default_label = done
        for case in statement.cases:
            label = self.label("case")
            case_labels.append(label)
            if isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None and case.pattern.name is None:
                default_label = label
                continue
            alternatives = list(case.pattern.patterns) if isinstance(case.pattern, ast.MatchOr) else [case.pattern]
            for alt in alternatives:
                value = self.match_pattern_constant(alt, subject_type)
                arms.append(f"    {llvm_type} {value}, label %{label}")
        if arms:
            self.terminate(f"switch {llvm_type} {subject}, label %{default_label} [\n" + "\n".join(arms) + "\n  ]")
        else:
            self.jump(default_label)
        for label, case in zip(case_labels, statement.cases, strict=True):
            self.start(label)
            self.block(case.body)
            if not self.terminated:
                self.jump(done)
        self.start(done)

    def scoped(self, items: list[ast.withitem], body: list[ast.stmt]) -> None:
        """Runs `body` inside the scopes `items` open, the later ones nested in the earlier, as Python nests them.
        The opener's handle is evaluated once and kept, since its closer runs on every exit."""

        if not items:
            self.block(body)
            return
        item = items[0]
        call = item.context_expr
        assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        opener = self.program.externs[call.func.id]
        assert opener.closed_by is not None
        handle_type = opener.parameters[0][1]
        slot = self.alloca(self.module.memory_type(handle_type))
        handle = self.typed(call.args[0], handle_type)
        self.store(handle, handle_type, slot)
        self.evaluated[id(call.args[0])] = handle
        result = self.extern_call(opener, call)
        if item.optional_vars is not None:
            assert opener.result is not None
            self.assign(item.optional_vars, result, opener.result)
        self.scopes.append((self.program.externs[opener.closed_by], slot))
        self.scoped(items[1:], body)
        scope = self.scopes.pop()
        if not self.terminated:
            status = self.call_closer(*scope)
            if status is not None:
                self.propagate(status)

    def for_loop(self, statement: ast.For) -> None:
        if isinstance(statement.iter, ast.Call) and dotted_name(statement.iter.func) in {"enumerate", "zip"}:
            self.enum_zip_loop(statement)
            return
        counted = isinstance(statement.iter, ast.Call) and dotted_name(statement.iter.func) == "range"
        if not counted and self.info.expression_type(statement.iter).kind == "dict":
            self.dict_loop(statement)
            return
        if not counted:
            self.list_loop(statement)
            return
        assert isinstance(statement.target, ast.Name)
        i32 = ConcreteType("scalar", "i32")
        bounds = [self.typed(argument, i32) for argument in statement.iter.args]
        if len(bounds) == 1:
            start, stop, step = "0", bounds[0], "1"
        elif len(bounds) == 2:
            start, stop, step = bounds[0], bounds[1], "1"
        else:
            start, stop, step = bounds
        self.fail_if(self.value(f"icmp eq i32 {step}, 0"), HostStatus.INVALID_RANGE_STEP)
        induction = self.alloca("i32")
        self.instruction(f"store i32 {start}, ptr {induction}")
        header, body, latch, otherwise, done = (
            self.label(hint) for hint in ("for", "forbody", "forlatch", "forelse", "endfor")
        )
        self.jump(header)
        self.start(header)
        index = self.value(f"load i32, ptr {induction}")
        upward = self.value(f"icmp sgt i32 {step}, 0")
        below = self.value(f"icmp slt i32 {index}, {stop}")
        above = self.value(f"icmp sgt i32 {index}, {stop}")
        self.branch_on(self.value(f"select i1 {upward}, i1 {below}, i1 {above}"), body, otherwise)
        self.start(body)
        self.instruction(f"store i32 {index}, ptr {self.slots[statement.target.id]}")
        self.loops.append((latch, done, len(self.scopes)))
        self.block(statement.body)
        self.loops.pop()
        self.jump(latch)
        self.start(latch)
        current = self.value(f"load i32, ptr {induction}")
        self.instruction(f"store i32 {self.value(f'add i32 {current}, {step}')}, ptr {induction}")
        self.jump(header)
        self.start(otherwise)
        self.block(statement.orelse)
        self.jump(done)
        self.start(done)

    # Containers: a list or str is a `%vh.list` record in a class field, {data, size, capacity}.

    def container(self, node: ast.expr) -> str:
        address = self.place_address(node)
        if address is not None:
            return address
        return self.materialize_container(node)

    def materialize_container(self, node: ast.expr) -> str:
        """Evaluates any fresh list/dict expression into a newly owned record and returns its pointer."""
        container_type = self.info.expression_type(node)
        built = self.owned_record(container_type)
        self.release(built, container_type)
        if isinstance(node, ast.List):
            if node.elts:
                self._fill_list_display(built, container_type, node)
            return built
        if isinstance(node, ast.Dict):
            if node.keys:
                self._fill_dict_display(built, container_type, node)
            return built
        if isinstance(node, ast.ListComp):
            self._fill_listcomp(built, container_type, node)
            return built
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            self._fill_list_slice(built, container_type, node)
            return built
        if (copied := _copied(node)) is not None:
            source = self.container(copied)
            self.copy_into(built, source, container_type)
            return built
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and id(node.func.value) in self.info.expressions
                and self.info.expression_type(node.func.value).kind == "str"
                and node.func.attr == "split"
            ):
                s_data, s_size = self.stable_str_operand(node.func.value, list(node.args))
                if node.args:
                    p_data, p_size = self.str_operand(node.args[0])
                    fn = self.module.str_split_function()
                    status = self.value(
                        f"call i32 {fn}(ptr {s_data}, i64 {s_size}, ptr {p_data}, i64 {p_size}, "
                        f"ptr {built}, ptr {self.allocator()})"
                    )
                else:
                    fn = self.module.str_split_ws_function()
                    status = self.value(
                        f"call i32 {fn}(ptr {s_data}, i64 {s_size}, ptr {built}, ptr {self.allocator()})"
                    )
                self.propagate(status)
                return built
            if (extern := self.transferring_extern(node)) is not None:
                received = self.owned_record(transfer_record(container_type))
                self.release(received, transfer_record(container_type))
                self.extern_call(extern, node, received)
                if container_type.kind == "dict":
                    self.insert_entries(built, received, container_type)
                    self.release(received, transfer_record(container_type))
                    return built
                self.move(built, received, container_type)
                return built
            name = call_name(node.func)
            if name in self.program.functions:
                self.function_call(self.program.functions[name], node, out=built)
                return built
        raise TypeError(f"unsupported container expression {type(node).__name__}")

    def _fill_list_slice(self, built: str, list_type: ConcreteType, node: ast.Subscript) -> None:
        """Copies elements of `node.value[lower:upper:step]` into `built` with exact Python slice semantics."""
        assert isinstance(node.slice, ast.Slice)
        sl = node.slice
        element = element_of(list_type)
        # Evaluate source and slice bounds in source order.
        src = self.container(node.value)
        size = self.list_size(src)
        if sl.step is not None:
            step_t = self.info.expression_type(sl.step)
            step = self.convert_scalar(self.expression(sl.step), step_t.name, "i64")
        else:
            step = "1"
        self.fail_if(self.value(f"icmp eq i64 {step}, 0"), HostStatus.INVALID_RANGE_STEP)
        pos_step = self.value(f"icmp sgt i64 {step}, 0")
        size_m1 = self.value(f"sub i64 {size}, 1")
        if sl.lower is not None:
            lt = self.info.expression_type(sl.lower)
            low = self.convert_scalar(self.expression(sl.lower), lt.name, "i64")
            if not lt.name.startswith("u"):
                neg = self.value(f"icmp slt i64 {low}, 0")
                low = self.value(f"select i1 {neg}, i64 {self.value(f'add i64 {low}, {size}')}, i64 {low}")
            min_low = self.value(f"select i1 {pos_step}, i64 0, i64 -1")
            max_low = self.value(f"select i1 {pos_step}, i64 {size}, i64 {size_m1}")
            low = self.value(f"select i1 {self.value(f'icmp slt i64 {low}, {min_low}')}, i64 {min_low}, i64 {low}")
            low = self.value(f"select i1 {self.value(f'icmp sgt i64 {low}, {max_low}')}, i64 {max_low}, i64 {low}")
        else:
            low = self.value(f"select i1 {pos_step}, i64 0, i64 {size_m1}")
        if sl.upper is not None:
            ut = self.info.expression_type(sl.upper)
            high = self.convert_scalar(self.expression(sl.upper), ut.name, "i64")
            if not ut.name.startswith("u"):
                neg = self.value(f"icmp slt i64 {high}, 0")
                high = self.value(f"select i1 {neg}, i64 {self.value(f'add i64 {high}, {size}')}, i64 {high}")
            min_hi = self.value(f"select i1 {pos_step}, i64 0, i64 -1")
            max_hi = self.value(f"select i1 {pos_step}, i64 {size}, i64 {size_m1}")
            high = self.value(f"select i1 {self.value(f'icmp slt i64 {high}, {min_hi}')}, i64 {min_hi}, i64 {high}")
            high = self.value(f"select i1 {self.value(f'icmp sgt i64 {high}, {max_hi}')}, i64 {max_hi}, i64 {high}")
        else:
            high = self.value(f"select i1 {pos_step}, i64 {size}, i64 -1")

        idx_slot = self.alloca("i64")
        self.instruction(f"store i64 {low}, ptr {idx_slot}")
        header, body, done = self.label("slhdr"), self.label("slbody"), self.label("slend")
        self.jump(header)
        self.start(header)
        cur = self.value(f"load i64, ptr {idx_slot}")
        below = self.value(f"icmp slt i64 {cur}, {high}")
        above = self.value(f"icmp sgt i64 {cur}, {high}")
        self.branch_on(self.value(f"select i1 {pos_step}, i1 {below}, i1 {above}"), body, done)
        self.start(body)
        dst_size = self.list_size(built)
        grown = self.value(f"add i64 {dst_size}, 1")
        self.reserve(built, grown, list_type)
        src_elem = self.list_element(src, list_type, cur)
        dst_elem = self.list_element(built, list_type, dst_size)
        if element.kind == "str":
            self.instruction(f"store %vh.list zeroinitializer, ptr {dst_elem}")
            self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")
            self.copy_str(dst_elem, self.list_data(src_elem), self.list_size(src_elem))
        elif self.module.is_owned_value(element):
            self.instruction(f"store {self.module.memory_type(element)} zeroinitializer, ptr {dst_elem}")
            self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")
            self.copy_into(dst_elem, src_elem, element)
        else:
            self.store(self.load(element, src_elem), element, dst_elem)
            self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")
        self.instruction(f"store i64 {self.value(f'add i64 {cur}, {step}')}, ptr {idx_slot}")
        self.jump(header)
        self.start(done)

    def list_size_pointer(self, record: str) -> str:
        return self.value(f"getelementptr %vh.list, ptr {record}, i32 0, i32 1")

    def list_size(self, record: str) -> str:
        return self.value(f"load i64, ptr {self.list_size_pointer(record)}")

    def list_data(self, record: str) -> str:
        return self.value(f"inttoptr i64 {self.value(f'load i64, ptr {record}')} to ptr")

    def list_element(self, record: str, list_type: ConcreteType, index: str) -> str:
        element = self.module.memory_type(element_of(list_type))
        return self.value(f"getelementptr {element}, ptr {self.list_data(record)}, i64 {index}")

    def reserve(self, record: str, capacity: str, container_type: ConcreteType) -> None:
        size, alignment = self.module.element_layout(container_type)
        function = self.module.container_runtime("reserve")
        allocator = self.value('load ptr, ptr @"vh.allocator"')
        status = self.value(
            f"call i32 {function}(ptr {record}, i64 {capacity}, i64 {size}, i64 {alignment}, ptr {allocator})"
        )
        self.propagate(status)

    def list_index(self, node: ast.Subscript, record: str, list_type: ConcreteType) -> str:
        # The index is evaluated before the size and data are read, since evaluating it may grow the list.
        index_type = self.info.expression_type(node.slice)
        index = self.convert_scalar(self.expression(node.slice), index_type.name, "i64")
        size = self.list_size(record)
        if not index_type.name.startswith("u"):
            negative = self.value(f"icmp slt i64 {index}, 0")
            wrapped = self.value(f"add i64 {index}, {size}")
            index = self.value(f"select i1 {negative}, i64 {wrapped}, i64 {index}")
        self.fail_if(self.value(f"icmp uge i64 {index}, {size}"), HostStatus.INDEX_OUT_OF_RANGE)
        return self.list_element(record, list_type, index)

    def list_pop_prepare(
        self, container: ast.expr, list_type: ConcreteType, node: ast.Call
    ) -> tuple[str, str, str, str]:
        """Evaluates pop index (last element when omitted), checks bounds, and returns `(record, elem_ptr, index, size)`."""
        if node.args:
            index_type = self.info.expression_type(node.args[0])
            index = self.convert_scalar(self.expression(node.args[0]), index_type.name, "i64")
            record = self.container(container)
            size = self.list_size(record)
            if not index_type.name.startswith("u"):
                negative = self.value(f"icmp slt i64 {index}, 0")
                wrapped = self.value(f"add i64 {index}, {size}")
                index = self.value(f"select i1 {negative}, i64 {wrapped}, i64 {index}")
            self.fail_if(self.value(f"icmp uge i64 {index}, {size}"), HostStatus.INDEX_OUT_OF_RANGE)
        else:
            record = self.container(container)
            size = self.list_size(record)
            self.fail_if(self.value(f"icmp eq i64 {size}, 0"), HostStatus.INDEX_OUT_OF_RANGE)
            index = self.value(f"sub i64 {size}, 1")
        return record, self.list_element(record, list_type, index), index, size

    def list_pop_finish(self, record: str, list_type: ConcreteType, index: str, size: str) -> None:
        """Shifts elements after `index` left by one slot (when not popping the last element) and decrements size."""
        last = self.value(f"sub i64 {size}, 1")
        tail = self.value(f"sub i64 {last}, {index}")
        shift, done = self.label("popshift"), self.label("popdone")
        self.branch_on(self.value(f"icmp ugt i64 {tail}, 0"), shift, done)
        self.start(shift)
        elem_size, _ = self.module.element_layout(list_type)
        byte_count = self.value(f"mul i64 {tail}, {elem_size}")
        dst = self.list_element(record, list_type, index)
        src = self.list_element(record, list_type, self.value(f"add i64 {index}, 1"))
        self.module.declare("llvm.memmove.p0.p0.i64", "declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)")
        self.instruction(f"call void @llvm.memmove.p0.p0.i64(ptr {dst}, ptr {src}, i64 {byte_count}, i1 false)")
        self.jump(done)
        self.start(done)
        self.instruction(f"store i64 {last}, ptr {self.list_size_pointer(record)}")

    def list_method(self, node: ast.Call) -> str:
        assert isinstance(node.func, ast.Attribute)
        list_type = self.info.expression_type(node.func.value)
        element = element_of(list_type)
        if node.func.attr == "append":
            # Python evaluates the argument before appending, and evaluating it may change the list.
            if element.kind == "str":
                tmp = self.owned_str()
                data, str_size = self.str_operand(node.args[0])
                self.copy_str(tmp, data, str_size)
                record = self.container(node.func.value)
                size = self.list_size(record)
                grown = self.value(f"add i64 {size}, 1")
                self.reserve(record, grown, list_type)
                slot = self.list_element(record, list_type, size)
                self.instruction(f"store %vh.list zeroinitializer, ptr {slot}")
                self.move(slot, tmp, element)
                self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(record)}")
                return "poison"
            if self.module.is_owned_value(element):
                tmp = self.owned_record(element)
                self.store_owned_value(tmp, node.args[0], element)
                record = self.container(node.func.value)
                size = self.list_size(record)
                grown = self.value(f"add i64 {size}, 1")
                self.reserve(record, grown, list_type)
                slot = self.list_element(record, list_type, size)
                self.instruction(f"store {self.module.memory_type(element)} zeroinitializer, ptr {slot}")
                self.move(slot, tmp, element)
                self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(record)}")
                return "poison"
            instance = self.program.is_place(element)
            value = self.instance(node.args[0], element) if instance else self.typed(node.args[0], element)
            record = self.container(node.func.value)
            size = self.list_size(record)
            grown = self.value(f"add i64 {size}, 1")
            self.reserve(record, grown, list_type)
            if instance:
                self.move(self.list_element(record, list_type, size), value, element)
            else:
                self.store(value, element, self.list_element(record, list_type, size))
            self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(record)}")
            return "poison"
        if node.func.attr == "clear":
            self.list_clear(node.func.value)
            return "poison"
        record, elem_ptr, index, size = self.list_pop_prepare(node.func.value, list_type, node)
        value = self.load(element, elem_ptr)
        self.list_pop_finish(record, list_type, index, size)
        return value

    def enum_zip_loop(self, statement: ast.For) -> None:
        self._emit_enum_zip(
            statement.target, statement.iter, lambda _latch: self.block(statement.body), statement.orelse
        )

    def const_table_of(self, node: ast.expr) -> HostConstTable | None:
        if isinstance(node, ast.Name) and node.id in self.program.const_tables and node.id not in self.slots:
            return self.program.const_tables[node.id]
        return None

    def const_list_element_ptr(self, const: HostConstTable, index_node: ast.expr) -> tuple[str, ConcreteType]:
        gname, elem_ty, count = self.module.const_list_global(const)
        index_type = self.info.expression_type(index_node)
        index = self.convert_scalar(self.expression(index_node), index_type.name, "i64")
        if not index_type.name.startswith("u"):
            negative = self.value(f"icmp slt i64 {index}, 0")
            wrapped = self.value(f"add i64 {index}, {count}")
            index = self.value(f"select i1 {negative}, i64 {wrapped}, i64 {index}")
        self.fail_if(self.value(f"icmp uge i64 {index}, {count}"), HostStatus.INDEX_OUT_OF_RANGE)
        ptr = self.value(f"getelementptr [{count} x {elem_ty}], ptr {gname}, i64 0, i64 {index}")
        return ptr, element_of(const.value_type)

    def const_dict_find(self, const: HostConstTable, key_node: ast.expr) -> tuple[str, str, str, int, ConcreteType]:
        _, key_ty, vals_name, val_ty, find_name, count = self.module.const_dict_globals(const)
        key_type = key_of(const.value_type)
        if key_type.kind == "str":
            k_data, k_size = self.str_operand(key_node)
            idx = self.value(f"call i64 {find_name}(ptr {k_data}, i64 {k_size})")
        else:
            k_val = self.typed(key_node, key_type)
            idx = self.value(f"call i64 {find_name}({key_ty} {k_val})")
        return idx, vals_name, val_ty, count, element_of(const.value_type)

    def _load_const_str_view(self, view_ptr: str) -> tuple[str, str]:
        d_ptr = self.value(f"getelementptr {{ ptr, i64 }}, ptr {view_ptr}, i32 0, i32 0")
        l_ptr = self.value(f"getelementptr {{ ptr, i64 }}, ptr {view_ptr}, i32 0, i32 1")
        return self.value(f"load ptr, ptr {d_ptr}"), self.value(f"load i64, ptr {l_ptr}")

    def _setup_iter_source(self, source: ast.expr) -> tuple[str, tuple]:
        """Sets up iteration state for a `range(...)`, `list`, or `Final[list]` expression."""
        if isinstance(source, ast.Call) and dotted_name(source.func) == "range":
            i32 = ConcreteType("scalar", "i32")
            bounds = [self.typed(argument, i32) for argument in source.args]
            if len(bounds) == 1:
                start, stop, step = "0", bounds[0], "1"
            elif len(bounds) == 2:
                start, stop, step = bounds[0], bounds[1], "1"
            else:
                start, stop, step = bounds
            self.fail_if(self.value(f"icmp eq i32 {step}, 0"), HostStatus.INVALID_RANGE_STEP)
            induction = self.alloca("i32")
            self.instruction(f"store i32 {start}, ptr {induction}")
            return ("range", (induction, stop, step))
        if (const := self.const_table_of(source)) is not None:
            gname, elem_ty, count = self.module.const_list_global(const)
            position = self.alloca("i64")
            self.instruction(f"store i64 0, ptr {position}")
            return ("const_list", (gname, elem_ty, count, element_of(const.value_type), position))
        list_type = self.info.expression_type(source)
        record = self.container(source)
        position = self.alloca("i64")
        self.instruction(f"store i64 0, ptr {position}")
        return ("list", (record, list_type, position))

    def _source_has_next(self, kind: str, state: tuple) -> str:
        if kind == "range":
            induction, stop, step = state
            index = self.value(f"load i32, ptr {induction}")
            upward = self.value(f"icmp sgt i32 {step}, 0")
            below = self.value(f"icmp slt i32 {index}, {stop}")
            above = self.value(f"icmp sgt i32 {index}, {stop}")
            return self.value(f"select i1 {upward}, i1 {below}, i1 {above}")
        if kind == "const_list":
            _gname, _elem_ty, count, _element, position = state
            index = self.value(f"load i64, ptr {position}")
            return self.value(f"icmp ult i64 {index}, {count}")
        record, _list_type, position = state
        index = self.value(f"load i64, ptr {position}")
        return self.value(f"icmp ult i64 {index}, {self.list_size(record)}")

    def _source_bind(self, kind: str, state: tuple, target_name: str) -> None:
        if kind == "range":
            induction, _stop, _step = state
            index = self.value(f"load i32, ptr {induction}")
            self.instruction(f"store i32 {index}, ptr {self.slots[target_name]}")
            return
        if kind == "const_list":
            gname, elem_ty, count, element, position = state
            index = self.value(f"load i64, ptr {position}")
            address = self.value(f"getelementptr [{count} x {elem_ty}], ptr {gname}, i64 0, i64 {index}")
            if element.kind == "str":
                data, size = self._load_const_str_view(address)
                self.copy_str(self.slots[target_name], data, size)
            else:
                self.store(self.load(element, address), element, self.slots[target_name])
            return
        record, list_type, position = state
        index = self.value(f"load i64, ptr {position}")
        element = element_of(list_type)
        address = self.list_element(record, list_type, index)
        if element.kind == "str":
            self.copy_str(self.slots[target_name], self.list_data(address), self.list_size(address))
        elif self.module.is_owned_value(element):
            self.release(self.slots[target_name], element)
            self.copy_into(self.slots[target_name], address, element)
        elif self.program.is_place(element):
            self.instruction(f"store ptr {address}, ptr {self.slots[target_name]}")
        else:
            self.store(self.load(element, address), element, self.slots[target_name])

    def _source_advance(self, kind: str, state: tuple) -> None:
        if kind == "range":
            induction, _stop, step = state
            current = self.value(f"load i32, ptr {induction}")
            self.instruction(f"store i32 {self.value(f'add i32 {current}, {step}')}, ptr {induction}")
            return
        if kind == "const_list":
            _gname, _elem_ty, _count, _element, position = state
            current = self.value(f"load i64, ptr {position}")
            self.instruction(f"store i64 {self.value(f'add i64 {current}, 1')}, ptr {position}")
            return
        _record, _list_type, position = state
        current = self.value(f"load i64, ptr {position}")
        self.instruction(f"store i64 {self.value(f'add i64 {current}, 1')}, ptr {position}")

    def _emit_enum_zip(self, target: ast.expr, iterated: ast.expr, emit_body, orelse: list[ast.stmt]) -> None:
        assert isinstance(iterated, ast.Call) and isinstance(target, ast.Tuple)
        names = [item.id for item in target.elts]  # type: ignore[attr-defined]
        func_name = dotted_name(iterated.func)
        header, body, latch, otherwise, done = (
            self.label(hint) for hint in ("for", "forbody", "forlatch", "forelse", "endfor")
        )
        if func_name == "enumerate":
            i32 = ConcreteType("scalar", "i32")
            start = self.typed(iterated.args[1], i32) if len(iterated.args) == 2 else "0"
            counter = self.alloca("i32")
            self.instruction(f"store i32 {start}, ptr {counter}")
            src_kind, src_state = self._setup_iter_source(iterated.args[0])
            self.jump(header)
            self.start(header)
            self.branch_on(self._source_has_next(src_kind, src_state), body, otherwise)
            self.start(body)
            self.instruction(f"store i32 {self.value(f'load i32, ptr {counter}')}, ptr {self.slots[names[0]]}")
            self._source_bind(src_kind, src_state, names[1])
            self.loops.append((latch, done, len(self.scopes)))
            emit_body(latch)
            self.loops.pop()
            self.jump(latch)
            self.start(latch)
            cur_cnt = self.value(f"load i32, ptr {counter}")
            self.instruction(f"store i32 {self.value(f'add i32 {cur_cnt}, 1')}, ptr {counter}")
            self._source_advance(src_kind, src_state)
            self.jump(header)
        else:
            sources = [self._setup_iter_source(arg) for arg in iterated.args]
            self.jump(header)
            self.start(header)
            for idx, (src_kind, src_state) in enumerate(sources):
                next_check = body if idx + 1 == len(sources) else self.label("zipchk")
                self.branch_on(self._source_has_next(src_kind, src_state), next_check, otherwise)
                if idx + 1 < len(sources):
                    self.start(next_check)
            self.start(body)
            for (src_kind, src_state), name in zip(sources, names, strict=True):
                self._source_bind(src_kind, src_state, name)
            self.loops.append((latch, done, len(self.scopes)))
            emit_body(latch)
            self.loops.pop()
            self.jump(latch)
            self.start(latch)
            for src_kind, src_state in sources:
                self._source_advance(src_kind, src_state)
            self.jump(header)
        self.start(otherwise)
        self.block(orelse)
        self.jump(done)
        self.start(done)

    def assign_listcomp(self, target: ast.expr, comp: ast.ListComp) -> None:
        """Builds a list comprehension into a fresh record before replacing `target`."""
        list_type = self.local_or_expression_type(target)
        built = self.owned_record(list_type)
        self.release(built, list_type)
        self._fill_listcomp(built, list_type, comp)
        record = self.container(target)
        self.release(record, list_type)
        self.move(record, built, list_type)

    def _fill_listcomp(self, built: str, list_type: ConcreteType, comp: ast.ListComp) -> None:
        element = element_of(list_type)
        gen = comp.generators[0]

        def emit_item(latch: str) -> None:
            for cond in gen.ifs:
                passed = self.label("lcif")
                self.branch_on(self.condition(cond), passed, latch)
                self.start(passed)
            if element.kind == "str":
                tmp = self.owned_str()
                data, str_size = self.str_operand(comp.elt)
                self.copy_str(tmp, data, str_size)
                size = self.list_size(built)
                grown = self.value(f"add i64 {size}, 1")
                self.reserve(built, grown, list_type)
                slot = self.list_element(built, list_type, size)
                self.instruction(f"store %vh.list zeroinitializer, ptr {slot}")
                self.move(slot, tmp, element)
                self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")
            elif self.module.is_owned_value(element):
                tmp = self.owned_record(element)
                self.store_owned_value(tmp, comp.elt, element)
                size = self.list_size(built)
                grown = self.value(f"add i64 {size}, 1")
                self.reserve(built, grown, list_type)
                slot = self.list_element(built, list_type, size)
                self.instruction(f"store {self.module.memory_type(element)} zeroinitializer, ptr {slot}")
                self.move(slot, tmp, element)
                self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")
            elif self.program.is_place(element):
                source = self.instance(comp.elt, element)
                size = self.list_size(built)
                grown = self.value(f"add i64 {size}, 1")
                self.reserve(built, grown, list_type)
                self.move(self.list_element(built, list_type, size), source, element)
                self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")
            else:
                value = self.typed(comp.elt, element)
                size = self.list_size(built)
                grown = self.value(f"add i64 {size}, 1")
                self.reserve(built, grown, list_type)
                self.store(value, element, self.list_element(built, list_type, size))
                self.instruction(f"store i64 {grown}, ptr {self.list_size_pointer(built)}")

        iterated = gen.iter
        if isinstance(iterated, ast.Call) and dotted_name(iterated.func) in {"enumerate", "zip"}:
            self._emit_enum_zip(gen.target, iterated, emit_item, [])
        elif (
            not (isinstance(iterated, ast.Call) and dotted_name(iterated.func) == "range")
            and self.info.expression_type(iterated).kind == "dict"
        ):
            view = iterated.func.attr if isinstance(iterated, ast.Call) else "keys"  # type: ignore[attr-defined]
            container = iterated.func.value if isinstance(iterated, ast.Call) else iterated  # type: ignore[attr-defined]
            dict_type = self.info.expression_type(container)
            record = self.container(container)
            size_pointer = self.value(f"getelementptr %vh.dict, ptr {record}, i32 0, i32 1")
            used_pointer = self.value(f"getelementptr %vh.dict, ptr {record}, i32 0, i32 2")
            size = self.value(f"load i64, ptr {size_pointer}")
            position = self.alloca("i64")
            self.instruction(f"store i64 0, ptr {position}")
            header, live, body, latch, done = (
                self.label(hint) for hint in ("lcfor", "lcentry", "lcbody", "lclatch", "lcend")
            )
            self.jump(header)
            self.start(header)
            current = self.value(f"load i64, ptr {size_pointer}")
            self.fail_if(self.value(f"icmp ne i64 {current}, {size}"), HostStatus.CONTAINER_CHANGED)
            index = self.value(f"load i64, ptr {position}")
            used = self.value(f"load i64, ptr {used_pointer}")
            self.branch_on(self.value(f"icmp ult i64 {index}, {used}"), live, done)
            self.start(live)
            hash_pointer = self.dict_member(container, index, 0)
            removed = self.value(f"icmp eq i64 {self.value(f'load i64, ptr {hash_pointer}')}, -1")
            self.branch_on(removed, latch, body)
            self.start(body)
            if view == "items":
                assert isinstance(gen.target, ast.Tuple)
                names = [item.id for item in gen.target.elts]  # type: ignore[attr-defined]
                bound = [(names[0], 1, key_of(dict_type)), (names[1], 2, element_of(dict_type))]
            else:
                assert isinstance(gen.target, ast.Name)
                member = 1 if view == "keys" else 2
                bound = [(gen.target.id, member, key_of(dict_type) if member == 1 else element_of(dict_type))]
            for name, member, member_type in bound:
                pointer = self.dict_member(container, index, member)
                if member_type.kind == "str":
                    self.copy_str(self.slots[name], self.list_data(pointer), self.list_size(pointer))
                elif self.program.is_place(member_type):
                    self.instruction(f"store ptr {pointer}, ptr {self.slots[name]}")
                else:
                    self.store(self.load(member_type, pointer), member_type, self.slots[name])
            emit_item(latch)
            self.jump(latch)
            self.start(latch)
            cur = self.value(f"load i64, ptr {position}")
            self.instruction(f"store i64 {self.value(f'add i64 {cur}, 1')}, ptr {position}")
            self.jump(header)
            self.start(done)
        else:
            assert isinstance(gen.target, ast.Name)
            src_kind, src_state = self._setup_iter_source(iterated)
            header, body, latch, done = (self.label(hint) for hint in ("lcfor", "lcbody", "lclatch", "lcend"))
            self.jump(header)
            self.start(header)
            self.branch_on(self._source_has_next(src_kind, src_state), body, done)
            self.start(body)
            self._source_bind(src_kind, src_state, gen.target.id)
            emit_item(latch)
            self.jump(latch)
            self.start(latch)
            self._source_advance(src_kind, src_state)
            self.jump(header)
            self.start(done)

    def list_loop(self, statement: ast.For) -> None:
        # Like Python's list iterator, each step reads the current length and data, so the body may change the list.
        assert isinstance(statement.target, ast.Name)
        if (const := self.const_table_of(statement.iter)) is not None:
            gname, elem_ty, count = self.module.const_list_global(const)
            element = element_of(const.value_type)
            position = self.alloca("i64")
            self.instruction(f"store i64 0, ptr {position}")
            header, body, latch, otherwise, done = (
                self.label(hint) for hint in ("for", "forbody", "forlatch", "forelse", "endfor")
            )
            self.jump(header)
            self.start(header)
            index = self.value(f"load i64, ptr {position}")
            self.branch_on(self.value(f"icmp ult i64 {index}, {count}"), body, otherwise)
            self.start(body)
            address = self.value(f"getelementptr [{count} x {elem_ty}], ptr {gname}, i64 0, i64 {index}")
            if element.kind == "str":
                data, size = self._load_const_str_view(address)
                self.copy_str(self.slots[statement.target.id], data, size)
            else:
                self.store(self.load(element, address), element, self.slots[statement.target.id])
            self.loops.append((latch, done, len(self.scopes)))
            self.block(statement.body)
            self.loops.pop()
            self.jump(latch)
            self.start(latch)
            current = self.value(f"load i64, ptr {position}")
            self.instruction(f"store i64 {self.value(f'add i64 {current}, 1')}, ptr {position}")
            self.jump(header)
            self.start(otherwise)
            self.block(statement.orelse)
            self.jump(done)
            self.start(done)
            return
        list_type = self.info.expression_type(statement.iter)
        record = self.container(statement.iter)
        position = self.alloca("i64")
        self.instruction(f"store i64 0, ptr {position}")
        header, body, latch, otherwise, done = (
            self.label(hint) for hint in ("for", "forbody", "forlatch", "forelse", "endfor")
        )
        self.jump(header)
        self.start(header)
        index = self.value(f"load i64, ptr {position}")
        self.branch_on(self.value(f"icmp ult i64 {index}, {self.list_size(record)}"), body, otherwise)
        self.start(body)
        element = element_of(list_type)
        address = self.list_element(record, list_type, index)
        if element.kind == "str":
            self.copy_str(self.slots[statement.target.id], self.list_data(address), self.list_size(address))
        elif self.module.is_owned_value(element):
            self.release(self.slots[statement.target.id], element)
            self.copy_into(self.slots[statement.target.id], address, element)
        elif self.program.is_place(element):
            self.instruction(f"store ptr {address}, ptr {self.slots[statement.target.id]}")
        else:
            self.store(self.load(element, address), element, self.slots[statement.target.id])
        self.loops.append((latch, done, len(self.scopes)))
        self.block(statement.body)
        self.loops.pop()
        self.jump(latch)
        self.start(latch)
        current = self.value(f"load i64, ptr {position}")
        self.instruction(f"store i64 {self.value(f'add i64 {current}, 1')}, ptr {position}")
        self.jump(header)
        self.start(otherwise)
        self.block(statement.orelse)
        self.jump(done)
        self.start(done)

    # strs: a `%vh.list` of UTF-8 bytes. A str local or field is read in place. An f-string or + builds into a record
    # the function owns, one per expression, which reuses its memory each time the expression runs.

    def str_operand(self, node: ast.expr) -> tuple[str, str]:
        """The (data pointer, byte size) of a str expression."""

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            data, size = self.module.string(node.value)
            return data, str(size)
        if (const := self.const_table_of(node)) is not None and const.value_type.kind == "str":
            data, size = self.module.string(str(const.value))
            return data, str(size)
        if isinstance(node, ast.Subscript) and self.info.expression_type(node.value).kind == "str":
            s_data, s_size = self.str_operand(node.value)
            cp_len = self.value(f"call i64 {self.module.str_length_function()}(ptr {s_data}, i64 {s_size})")
            record = self.owned_str()
            if isinstance(node.slice, ast.Slice):
                if node.slice.lower is None:
                    lo = "0"
                else:
                    lt = self.info.expression_type(node.slice.lower)
                    lo = self.convert_scalar(self.expression(node.slice.lower), lt.name, "i64")
                    lo_neg = self.value(f"icmp slt i64 {lo}, 0")
                    lo = self.value(f"select i1 {lo_neg}, i64 {self.value(f'add i64 {lo}, {cp_len}')}, i64 {lo}")
                    lo_lt0 = self.value(f"icmp slt i64 {lo}, 0")
                    lo = self.value(f"select i1 {lo_lt0}, i64 0, i64 {lo}")
                    lo_gt = self.value(f"icmp sgt i64 {lo}, {cp_len}")
                    lo = self.value(f"select i1 {lo_gt}, i64 {cp_len}, i64 {lo}")
                if node.slice.upper is None:
                    hi = cp_len
                else:
                    ut = self.info.expression_type(node.slice.upper)
                    hi = self.convert_scalar(self.expression(node.slice.upper), ut.name, "i64")
                    hi_neg = self.value(f"icmp slt i64 {hi}, 0")
                    hi = self.value(f"select i1 {hi_neg}, i64 {self.value(f'add i64 {hi}, {cp_len}')}, i64 {hi}")
                    hi_lt0 = self.value(f"icmp slt i64 {hi}, 0")
                    hi = self.value(f"select i1 {hi_lt0}, i64 0, i64 {hi}")
                    hi_gt = self.value(f"icmp sgt i64 {hi}, {cp_len}")
                    hi = self.value(f"select i1 {hi_gt}, i64 {cp_len}, i64 {hi}")
            else:
                it = self.info.expression_type(node.slice)
                idx = self.convert_scalar(self.expression(node.slice), it.name, "i64")
                if not it.name.startswith("u"):
                    neg = self.value(f"icmp slt i64 {idx}, 0")
                    idx = self.value(f"select i1 {neg}, i64 {self.value(f'add i64 {idx}, {cp_len}')}, i64 {idx}")
                self.fail_if(self.value(f"icmp uge i64 {idx}, {cp_len}"), HostStatus.INDEX_OUT_OF_RANGE)
                lo = idx
                hi = self.value(f"add i64 {idx}, 1")
            st = self.value(
                f"call i32 {self.module.str_slice_bytes_function()}(ptr {s_data}, i64 {s_size}, "
                f"i64 {lo}, i64 {hi}, ptr {record}, ptr {self.allocator()})"
            )
            self.propagate(st)
            return self.list_data(record), self.list_size(record)
        if isinstance(node, ast.Subscript) and (const := self.const_table_of(node.value)) is not None:
            if const.value_type.kind == "list":
                ptr, _ = self.const_list_element_ptr(const, node.slice)
                return self._load_const_str_view(ptr)
            if const.value_type.kind == "dict":
                idx, vals_name, val_ty, count, _ = self.const_dict_find(const, node.slice)
                self.fail_if(self.value(f"icmp slt i64 {idx}, 0"), HostStatus.KEY_NOT_FOUND)
                ptr = self.value(f"getelementptr [{count} x {val_ty}], ptr {vals_name}, i64 0, i64 {idx}")
                return self._load_const_str_view(ptr)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and (const := self.const_table_of(node.func.value)) is not None
        ):
            idx, vals_name, val_ty, count, _ = self.const_dict_find(const, node.args[0])
            data_slot, size_slot = self.alloca("ptr"), self.alloca("i64")
            hit, miss, done = self.label("cdhit"), self.label("cdmiss"), self.label("cdend")
            self.branch_on(self.value(f"icmp sge i64 {idx}, 0"), hit, miss)
            self.start(hit)
            ptr = self.value(f"getelementptr [{count} x {val_ty}], ptr {vals_name}, i64 0, i64 {idx}")
            hd, hs = self._load_const_str_view(ptr)
            self.instruction(f"store ptr {hd}, ptr {data_slot}")
            self.instruction(f"store i64 {hs}, ptr {size_slot}")
            self.jump(done)
            self.start(miss)
            md, ms = self.str_operand(node.args[1])
            self.instruction(f"store ptr {md}, ptr {data_slot}")
            self.instruction(f"store i64 {ms}, ptr {size_slot}")
            self.jump(done)
            self.start(done)
            return self.value(f"load ptr, ptr {data_slot}"), self.value(f"load i64, ptr {size_slot}")
        if isinstance(node, ast.IfExp):
            data_slot, size_slot = self.alloca("ptr"), self.alloca("i64")
            then_label, else_label, done = self.label("ifexp"), self.label("ifelse"), self.label("ifend")
            self.branch_on(self.condition(node.test), then_label, else_label)
            for label, branch in ((then_label, node.body), (else_label, node.orelse)):
                self.start(label)
                data, size = self.str_operand(branch)
                self.instruction(f"store ptr {data}, ptr {data_slot}")
                self.instruction(f"store i64 {size}, ptr {size_slot}")
                self.jump(done)
            self.start(done)
            return self.value(f"load ptr, ptr {data_slot}"), self.value(f"load i64, ptr {size_slot}")
        if isinstance(node, (ast.JoinedStr, ast.BinOp)):
            record = self.owned_str()
            self.instruction(f"store i64 0, ptr {self.list_size_pointer(record)}")
            self.append_str(record, node)
        elif isinstance(node, ast.Call):
            str_type = ConcreteType("str", "str")
            if (
                isinstance(node.func, ast.Attribute)
                and id(node.func.value) in self.info.expressions
                and self.info.expression_type(node.func.value).kind == "list"
                and node.func.attr == "pop"
            ):
                list_type = self.info.expression_type(node.func.value)
                record = self.owned_str()
                self.release(record, str_type)
                container, elem_ptr, index, size = self.list_pop_prepare(node.func.value, list_type, node)
                self.move(record, elem_ptr, str_type)
                self.list_pop_finish(container, list_type, index, size)
            elif (
                isinstance(node.func, ast.Attribute)
                and id(node.func.value) in self.info.expressions
                and self.info.expression_type(node.func.value).kind == "str"
                and node.func.attr in {"strip", "lower", "upper", "replace"}
            ):
                record = self.owned_str()
                self.release(record, str_type)
                self.str_returning_method(node, record)
            elif (
                isinstance(node.func, ast.Attribute)
                and id(node.func.value) in self.info.expressions
                and self.info.expression_type(node.func.value).kind == "dict"
                and node.func.attr in {"get", "pop"}
            ):
                record = self.owned_str()
                self.release(record, str_type)
                self.dict_str_method(node, record)
            else:
                callee = self.program.functions[_call_name(node)]
                record = self.owned_str()
                self.release(record, str_type)
                self.function_call(callee, node, record)
        else:
            record = self.str_record(node)
        return self.list_data(record), self.list_size(record)

    def stable_str_operand(self, node: ast.expr, later: list[ast.expr]) -> tuple[str, str]:
        """A str operand that stays valid while `later` operands are evaluated: a call among them may assign the
        str field `node` reads in place, so the field is copied first."""

        if isinstance(node, ast.Attribute) and any(
            isinstance(item, ast.Call) for other in later for item in ast.walk(other)
        ):
            record = self.owned_str()
            self.instruction(f"store i64 0, ptr {self.list_size_pointer(record)}")
            self.append_str(record, node)
            return self.list_data(record), self.list_size(record)
        return self.str_operand(node)

    def str_record(self, node: ast.expr, store: bool = False) -> str:
        """The record of a str local, str field, or str element of a list or dict."""

        if isinstance(node, ast.Name) and node.id in self.slots:
            slot_type = self.info.local_types[node.id]
            if _is_owned_opt(slot_type):
                return self.value(
                    f"getelementptr {self.module.memory_type(slot_type)}, ptr {self.slots[node.id]}, i32 0, i32 1"
                )
            return self.slots[node.id]
        if isinstance(node, ast.Subscript):
            container_type = self.info.expression_type(node.value)
            if container_type.kind == "list":
                return self.list_index(node, self.container(node.value), container_type)
            if container_type.kind == "dict":
                return self.dict_value(node, store=store)
        return self.container(node)

    def target_slot_type(self, target: ast.expr) -> ConcreteType:
        if isinstance(target, ast.Name) and target.id in self.info.local_types:
            return self.info.local_types[target.id]
        if isinstance(target, ast.Subscript) and id(target.value) in self.info.expressions:
            container_type = self.info.expression_type(target.value)
            if container_type.kind in {"list", "dict"}:
                return element_of(container_type)
        if id(target) in self.info.expressions:
            return self.info.expression_type(target)
        return ConcreteType("none", "None")

    def store_union_upcast(self, dest: str, value: ast.expr, target_type: ConcreteType) -> None:
        """Initializes zeroed memory `dest` of union type `target_type` from `value` (member, sub-union, or IfExp)."""

        host_variant = self.program.variants[target_type.name]
        vl = variant_layout(target_type.name, self.module.fields)
        mem = self.module.memory_type(target_type)
        self.instruction(f"store {mem} zeroinitializer, ptr {dest}")
        if isinstance(value, ast.IfExp):
            then_label, else_label, done = self.label("ifexp"), self.label("ifelse"), self.label("ifend")
            self.branch_on(self.condition(value.test), then_label, else_label)
            for label, branch in ((then_label, value.body), (else_label, value.orelse)):
                self.start(label)
                self.store_union_upcast(dest, branch, target_type)
                self.jump(done)
            self.start(done)
            return
        value_type = self.info.expression_type(value)
        if value_type == target_type:
            if self.program.is_place(target_type):
                self.move(dest, self.instance(value, target_type), target_type)
            elif self.module.is_owned_value(target_type):
                self.store_owned_value(dest, value, target_type)
            else:
                self.store(self.typed(value, target_type), target_type, dest)
            return
        if value_type.kind == "variant":
            inner_hv = self.program.variants[value_type.name]
            inner_vl = variant_layout(value_type.name, self.module.fields)
            is_inner_place = self.program.is_place(value_type)
            if is_inner_place:
                src_ptr = self.instance(value, value_type)
            elif self.module.is_owned_value(value_type):
                src_ptr = self.owned_value_address(value, value_type)
            else:
                src_ptr = self.spill(self.typed(value, value_type), value_type)
            src_tag = self.value(f"load i32, ptr {src_ptr}")
            done = self.label("upcast_done")
            default_lbl = self.label("upcast_unreach")
            arm_labels = [self.label(f"upcast_{arm.tag}") for arm in inner_hv.arms]
            cases = "\n".join(
                f"    i32 {arm.tag}, label %{lbl}" for arm, lbl in zip(inner_hv.arms, arm_labels, strict=True)
            )
            self.terminate(f"switch i32 {src_tag}, label %{default_lbl} [\n{cases}\n  ]")
            self.start(default_lbl)
            self.terminate("unreachable")
            for arm, lbl in zip(inner_hv.arms, arm_labels, strict=True):
                self.start(lbl)
                dst_tag = host_variant.tag_of_type(arm.type)
                assert dst_tag is not None
                self.instruction(f"store i32 {dst_tag}, ptr {dest}")
                if vl.arm_layouts[dst_tag].size > 0:
                    dst_p = self.value(f"getelementptr inbounds i8, ptr {dest}, i64 {vl.payload_offset}")
                    src_p = self.value(f"getelementptr inbounds i8, ptr {src_ptr}, i64 {inner_vl.payload_offset}")
                    if is_inner_place:
                        self.move(dst_p, src_p, arm.type)
                    elif self.module.owns_memory(arm.type):
                        self.copy_into(dst_p, src_p, arm.type)
                    else:
                        self.memcpy(dst_p, src_p, vl.arm_layouts[dst_tag].size)
                self.jump(done)
            self.start(done)
            if is_inner_place:
                self.module.declare("llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)")
                self.instruction(
                    f"call void @llvm.memset.p0.i64(ptr {src_ptr}, i8 0, i64 {self.size_of(value_type)}, i1 false)"
                )
            return
        tag = host_variant.tag_of_type(value_type)
        if tag is not None:
            arm_type = host_variant.arms[tag].type
        else:
            resolved = resolve_variant_member(value_type, tuple((arm.name, arm.type) for arm in host_variant.arms))
            assert resolved is not None, f"cannot upcast {value_type.spelling} to {target_type.spelling}"
            arm_name, arm_type = resolved
            tag = host_variant.arm_index(arm_name)
        self.instruction(f"store i32 {tag}, ptr {dest}")
        if vl.arm_layouts[tag].size == 0:
            # Evaluate side-effect-free constructor if needed (empty struct); nothing to store.
            return
        payload_ptr = self.value(f"getelementptr inbounds i8, ptr {dest}, i64 {vl.payload_offset}")
        if arm_type.kind == "str":
            data, size = self.str_operand(value)
            self.copy_str(payload_ptr, data, size)
        elif self.program.is_place(arm_type):
            src = self.instance(value, arm_type)
            self.move(payload_ptr, src, arm_type)
        elif self.module.is_owned_value(arm_type):
            self.store_owned_value(payload_ptr, value, arm_type)
        else:
            self.store(self.typed(value, arm_type), arm_type, payload_ptr)

    def _bind_from_ptr(self, dst_name: str, src_ptr: str, value_type: ConcreteType, zero_size: bool = False) -> None:
        dst = self.slots[dst_name]
        if self.program.is_place(value_type):
            self.instruction(f"store ptr {src_ptr}, ptr {dst}")
        elif value_type.kind == "str":
            tmp = self.owned_str()
            self.copy_str(tmp, self.list_data(src_ptr), self.list_size(src_ptr))
            self.release(dst, value_type)
            self.move(dst, tmp, value_type)
        elif self.module.is_owned_value(value_type):
            tmp = self.owned_record(value_type)
            self.copy_into(tmp, src_ptr, value_type)
            self.release(dst, value_type)
            self.move(dst, tmp, value_type)
        elif zero_size:
            self.instruction(f"store {self.module.memory_type(value_type)} zeroinitializer, ptr {dst}")
        else:
            self.store(self.load(value_type, src_ptr), value_type, dst)

    def match_variant_statement(self, statement: ast.Match, subject_type: ConcreteType) -> None:
        host_variant = self.program.variants[subject_type.name]
        vl = variant_layout(subject_type.name, self.module.fields)
        if self.program.is_place(subject_type):
            if self.creates(statement.subject):
                subj_ptr = self.instance(statement.subject, subject_type)
            else:
                subj_ptr = self.place_address(statement.subject)
                assert subj_ptr is not None
        elif self.module.is_owned_value(subject_type):
            subj_ptr = self.owned_value_address(statement.subject, subject_type)
        else:
            subj_val = self.typed(statement.subject, subject_type)
            subj_ptr = self.alloca(self.module.memory_type(subject_type))
            self.store(subj_val, subject_type, subj_ptr)
        tag_val = self.value(f"load i32, ptr {subj_ptr}")
        done = self.label("endmatch")
        case_labels: list[str] = []
        switch_arms: list[str] = []
        default_label: str | None = None
        for case in statement.cases:
            label = self.label("case")
            case_labels.append(label)
            tags, _ = getattr(case, "_vernon_variant_match", ((), ()))
            if not tags:
                default_label = label
                continue
            for arm_tag in tags:
                switch_arms.append(f"    i32 {arm_tag}, label %{label}")
        if default_label is None:
            unreachable_label = self.label("match_unreachable")
            switch_default = unreachable_label
        else:
            unreachable_label = None
            switch_default = default_label
        if switch_arms:
            self.terminate(f"switch i32 {tag_val}, label %{switch_default} [\n" + "\n".join(switch_arms) + "\n  ]")
        else:
            self.jump(switch_default)
        if unreachable_label is not None:
            self.start(unreachable_label)
            self.terminate("unreachable")
        for label, case in zip(case_labels, statement.cases, strict=True):
            self.start(label)
            tags, bindings = getattr(case, "_vernon_variant_match", ((), ()))
            for var_name, fidx, var_type in bindings:
                if not tags:
                    self._bind_from_ptr(var_name, subj_ptr, var_type)
                else:
                    arm_tag = tags[0]
                    arm = host_variant.arms[arm_tag]
                    payload_ptr = self.value(f"getelementptr inbounds i8, ptr {subj_ptr}, i64 {vl.payload_offset}")
                    if fidx is None:
                        self._bind_from_ptr(
                            var_name,
                            payload_ptr,
                            var_type,
                            zero_size=(vl.arm_layouts[arm_tag].size == 0),
                        )
                    else:
                        arm_layout = layout(arm.type, self.module.fields)
                        fptr = self.value(
                            f"getelementptr inbounds i8, ptr {payload_ptr}, i64 {arm_layout.offsets[fidx]}"
                        )
                        self._bind_from_ptr(var_name, fptr, var_type)
            self.block(case.body)
            if not self.terminated:
                self.jump(done)
        self.start(done)

    def owned_value_address(self, node: ast.expr, target_type: ConcreteType, store: bool = False) -> str:
        """Returns a pointer to an owned value (`Optional[T]` or owning non-place union), materializing temporaries."""

        if isinstance(node, ast.Name) and node.id in self.slots:
            slot_type = self.info.local_types[node.id]
            if store or slot_type == target_type:
                return self.slots[node.id]
            if slot_type.kind == "optional" and target_type.kind == "variant" and element_of(slot_type) == target_type:
                return self.value(
                    f"getelementptr {self.module.memory_type(slot_type)}, ptr {self.slots[node.id]}, i32 0, i32 1"
                )
        if isinstance(node, ast.Subscript):
            container_type = self.info.expression_type(node.value)
            if store or element_of(container_type) == target_type:
                if container_type.kind == "list":
                    return self.list_index(node, self.container(node.value), container_type)
                if container_type.kind == "dict":
                    return self.dict_value(node, store=store)
        if store:
            return self.container(node)
        node_type = self.info.expression_type(node)
        if isinstance(node, ast.IfExp):
            record = self.owned_record(target_type)
            then_label, else_label, done = self.label("ifexp"), self.label("ifelse"), self.label("ifend")
            self.branch_on(self.condition(node.test), then_label, else_label)
            for label, branch in ((then_label, node.body), (else_label, node.orelse)):
                self.start(label)
                self.store_owned_value(record, branch, target_type)
                self.jump(done)
            self.start(done)
            return record
        if target_type.kind == "optional":
            inner = element_of(target_type)
            if node_type.kind == "none":
                return self.owned_record(target_type)
            if node_type != target_type:
                record = self.owned_record(target_type)
                inner_ptr = self.value(
                    f"getelementptr {self.module.memory_type(target_type)}, ptr {record}, i32 0, i32 1"
                )
                if inner.kind == "str":
                    data, size = self.str_operand(node)
                    self.copy_str(inner_ptr, data, size)
                else:
                    self.store_owned_value(inner_ptr, node, inner)
                self.instruction(f"store i8 1, ptr {record}")
                return record
        if target_type.kind == "variant" and node_type != target_type:
            record = self.owned_record(target_type)
            self.store_union_upcast(record, node, target_type)
            return record
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and id(node.func.value) in self.info.expressions
                and self.info.expression_type(node.func.value).kind == "dict"
                and node.func.attr in {"get", "pop"}
            ):
                container = node.func.value
                method = node.func.attr
                dict_type = self.info.expression_type(container)
                key = self.dict_key(node.args[0], dict_type)
                index = self.dict_call("Find", container, key)
                record = self.owned_record(target_type)
                self.release(record, target_type)
                if len(node.args) == 1:
                    self.fail_if(self.value(f"icmp slt i64 {index}, 0"), HostStatus.KEY_NOT_FOUND)
                    self.copy_into(record, self.dict_member(container, index, 2), target_type)
                    if method == "pop":
                        self.release(self.dict_member(container, index, 2), target_type)
                        self.dict_call("Remove", container, key, self.allocator())
                    return record
                hit, miss, done = self.label("dicthit"), self.label("dictmiss"), self.label("dictend")
                self.branch_on(self.value(f"icmp sge i64 {index}, 0"), hit, miss)
                self.start(hit)
                self.copy_into(record, self.dict_member(container, index, 2), target_type)
                if method == "pop":
                    self.release(self.dict_member(container, index, 2), target_type)
                    self.dict_call("Remove", container, key, self.allocator())
                self.jump(done)
                self.start(miss)
                self.store_owned_value(record, node.args[1], target_type)
                self.jump(done)
                self.start(done)
                return record
            callee = self.program.functions[_call_name(node)]
            record = self.owned_record(target_type)
            self.release(record, target_type)
            self.function_call(callee, node, record)
            return record
        return self.container(node)

    def store_owned_value(self, dest: str, value: ast.expr, target_type: ConcreteType) -> None:
        """Evaluates `value` into a fresh owned record, releases `dest`, and moves it in (alias-safe)."""

        tmp = self.owned_record(target_type)
        self.release(tmp, target_type)
        value_type = self.info.expression_type(value)
        if isinstance(value, ast.IfExp):
            then_label, else_label, done = self.label("ifexp"), self.label("ifelse"), self.label("ifend")
            self.branch_on(self.condition(value.test), then_label, else_label)
            for label, branch in ((then_label, value.body), (else_label, value.orelse)):
                self.start(label)
                self.store_owned_value(tmp, branch, target_type)
                self.jump(done)
            self.start(done)
        elif target_type.kind == "optional" and value_type.kind == "none":
            pass
        elif target_type.kind == "optional" and value_type != target_type:
            inner = element_of(target_type)
            inner_ptr = self.value(f"getelementptr {self.module.memory_type(target_type)}, ptr {tmp}, i32 0, i32 1")
            if inner.kind == "str":
                data, size = self.str_operand(value)
                self.copy_str(inner_ptr, data, size)
            else:
                self.store_owned_value(inner_ptr, value, inner)
            self.instruction(f"store i8 1, ptr {tmp}")
        elif target_type.kind == "variant" and value_type != target_type:
            self.store_union_upcast(tmp, value, target_type)
        elif (
            isinstance(value, ast.Call)
            and _call_name(value) in self.program.functions
            and self.info.expression_type(value) == target_type
        ):
            callee = self.program.functions[_call_name(value)]
            self.function_call(callee, value, tmp)
        else:
            source = self.owned_value_address(value, target_type)
            self.copy_into(tmp, source, target_type)
        self.release(dest, target_type)
        self.move(dest, tmp, target_type)

    def assign_owned_value(self, target: ast.expr, value: ast.expr, target_type: ConcreteType) -> None:
        tmp = self.owned_record(target_type)
        self.store_owned_value(tmp, value, target_type)
        dest = self.owned_value_address(target, target_type, store=True)
        self.release(dest, target_type)
        self.move(dest, tmp, target_type)

    def optional_has_value(self, node: ast.expr) -> str:
        value_type = self.info.expression_type(node)
        if value_type.kind == "none":
            return "false"
        if value_type.kind != "optional":
            if value_type.kind == "str":
                self.str_operand(node)
            elif self.module.is_owned_value(value_type):
                self.owned_value_address(node, value_type)
            else:
                self.expression(node)
            return "true"
        if _is_niche_opt(value_type):
            return self.value(f"icmp ne i64 {self.expression(node)}, 0")
        if self.module.is_owned_value(value_type):
            ptr = self.owned_value_address(node, value_type)
            tag = self.value(f"load i8, ptr {ptr}")
            return self.value(f"icmp ne i8 {tag}, 0")
        return self.extract(self.expression(node), value_type, 0)

    def optional_equal(self, left_node: ast.expr, right_node: ast.expr, opt_type: ConcreteType) -> str:
        inner = element_of(opt_type)
        if _is_niche_opt(opt_type):
            left = self.typed(left_node, opt_type)
            right = self.typed(right_node, opt_type)
            return self.value(f"icmp eq i64 {left}, {right}")
        slot = self.alloca("i1")
        if self.module.is_owned_value(opt_type):
            l_ptr = self.owned_value_address(left_node, opt_type)
            r_ptr = self.owned_value_address(right_node, opt_type)
            l_has = self.value(f"icmp ne i8 {self.value(f'load i8, ptr {l_ptr}')}, 0")
            r_has = self.value(f"icmp ne i8 {self.value(f'load i8, ptr {r_ptr}')}, 0")
            both = self.value(f"and i1 {l_has}, {r_has}")
            neither = self.value(f"and i1 {self.value(f'xor i1 {l_has}, true')}, {self.value(f'xor i1 {r_has}, true')}")
            cmp_label, fast_label, done = self.label("opt_eq"), self.label("opt_fast"), self.label("opt_done")
            self.branch_on(both, cmp_label, fast_label)
            self.start(cmp_label)
            mem = self.module.memory_type(opt_type)
            l_in = self.value(f"getelementptr {mem}, ptr {l_ptr}, i32 0, i32 1")
            r_in = self.value(f"getelementptr {mem}, ptr {r_ptr}, i32 0, i32 1")
            eq = self._ptrs_equal(l_in, r_in, inner)
            self.instruction(f"store i1 {eq}, ptr {slot}")
            self.jump(done)
            self.start(fast_label)
            self.instruction(f"store i1 {neither}, ptr {slot}")
            self.jump(done)
            self.start(done)
            return self.value(f"load i1, ptr {slot}")
        left = self.typed(left_node, opt_type)
        right = self.typed(right_node, opt_type)
        l_has = self.extract(left, opt_type, 0)
        r_has = self.extract(right, opt_type, 0)
        both = self.value(f"and i1 {l_has}, {r_has}")
        neither = self.value(f"and i1 {self.value(f'xor i1 {l_has}, true')}, {self.value(f'xor i1 {r_has}, true')}")
        cmp_label, fast_label, done = self.label("opt_eq"), self.label("opt_fast"), self.label("opt_done")
        self.branch_on(both, cmp_label, fast_label)
        self.start(cmp_label)
        lv = self.extract(left, opt_type, 1)
        rv = self.extract(right, opt_type, 1)
        eq = self.value_equal(lv, rv, inner)
        self.instruction(f"store i1 {eq}, ptr {slot}")
        self.jump(done)
        self.start(fast_label)
        self.instruction(f"store i1 {neither}, ptr {slot}")
        self.jump(done)
        self.start(done)
        return self.value(f"load i1, ptr {slot}")

    def _ptrs_equal(self, l_ptr: str, r_ptr: str, value_type: ConcreteType) -> str:
        """Structural equality on two pointers holding `value_type` (including str, Optional, and Variant)."""

        if value_type.kind == "str":
            return self.value(
                f"call i1 {self.module.str_equal_function()}(ptr {self.list_data(l_ptr)}, i64 {self.list_size(l_ptr)}, "
                f"ptr {self.list_data(r_ptr)}, i64 {self.list_size(r_ptr)})"
            )
        if value_type.kind == "variant":
            return self.variant_ptrs_equal(l_ptr, r_ptr, value_type)
        if value_type.kind == "optional":
            inner = element_of(value_type)
            if _is_niche_opt(value_type):
                lv = self.value(f"load i64, ptr {l_ptr}")
                rv = self.value(f"load i64, ptr {r_ptr}")
                return self.value(f"icmp eq i64 {lv}, {rv}")
            slot = self.alloca("i1")
            l_has = self.value(f"icmp ne i8 {self.value(f'load i8, ptr {l_ptr}')}, 0")
            r_has = self.value(f"icmp ne i8 {self.value(f'load i8, ptr {r_ptr}')}, 0")
            both = self.value(f"and i1 {l_has}, {r_has}")
            neither = self.value(f"and i1 {self.value(f'xor i1 {l_has}, true')}, {self.value(f'xor i1 {r_has}, true')}")
            cmp_label, fast_label, done = self.label("oeq"), self.label("ofast"), self.label("odone")
            self.branch_on(both, cmp_label, fast_label)
            self.start(cmp_label)
            mem = self.module.memory_type(value_type)
            l_in = self.value(f"getelementptr {mem}, ptr {l_ptr}, i32 0, i32 1")
            r_in = self.value(f"getelementptr {mem}, ptr {r_ptr}, i32 0, i32 1")
            self.instruction(f"store i1 {self._ptrs_equal(l_in, r_in, inner)}, ptr {slot}")
            self.jump(done)
            self.start(fast_label)
            self.instruction(f"store i1 {neither}, ptr {slot}")
            self.jump(done)
            self.start(done)
            return self.value(f"load i1, ptr {slot}")
        return self.value_equal(self.load(value_type, l_ptr), self.load(value_type, r_ptr), value_type)

    def variant_ptrs_equal(self, l_ptr: str, r_ptr: str, variant_type: ConcreteType) -> str:
        host_variant = self.program.variants[variant_type.name]
        vl = variant_layout(variant_type.name, self.module.fields)
        slot = self.alloca("i1")
        l_tag = self.value(f"load i32, ptr {l_ptr}")
        r_tag = self.value(f"load i32, ptr {r_ptr}")
        same_tag = self.value(f"icmp eq i32 {l_tag}, {r_tag}")
        dispatch, neq, done = self.label("veq_tag"), self.label("veq_neq"), self.label("veq_done")
        self.branch_on(same_tag, dispatch, neq)
        self.start(neq)
        self.instruction(f"store i1 false, ptr {slot}")
        self.jump(done)
        self.start(dispatch)
        arm_labels = [self.label(f"veq_arm{arm.tag}") for arm in host_variant.arms]
        default_lbl = self.label("veq_default")
        cases = "\n".join(
            f"    i32 {arm.tag}, label %{lbl}" for arm, lbl in zip(host_variant.arms, arm_labels, strict=True)
        )
        self.terminate(f"switch i32 {l_tag}, label %{default_lbl} [\n{cases}\n  ]")
        self.start(default_lbl)
        self.instruction(f"store i1 false, ptr {slot}")
        self.jump(done)
        for arm, lbl in zip(host_variant.arms, arm_labels, strict=True):
            self.start(lbl)
            if vl.arm_layouts[arm.tag].size == 0:
                eq = "true"
            else:
                lp = self.value(f"getelementptr inbounds i8, ptr {l_ptr}, i64 {vl.payload_offset}")
                rp = self.value(f"getelementptr inbounds i8, ptr {r_ptr}, i64 {vl.payload_offset}")
                eq = self._ptrs_equal(lp, rp, arm.type)
            self.instruction(f"store i1 {eq}, ptr {slot}")
            self.jump(done)
        self.start(done)
        return self.value(f"load i1, ptr {slot}")

    def variant_equal(self, left_node: ast.expr, right_node: ast.expr, variant_type: ConcreteType) -> str:
        if self.module.is_owned_value(variant_type):
            l_ptr = self.owned_value_address(left_node, variant_type)
            r_ptr = self.owned_value_address(right_node, variant_type)
        else:
            mem = self.module.memory_type(variant_type)
            l_ptr = self.alloca(mem)
            r_ptr = self.alloca(mem)
            self.store(self.typed(left_node, variant_type), variant_type, l_ptr)
            self.store(self.typed(right_node, variant_type), variant_type, r_ptr)
        return self.variant_ptrs_equal(l_ptr, r_ptr, variant_type)

    def value_equal(self, left: str, right: str, value_type: ConcreteType) -> str:
        if value_type.kind == "scalar":
            return self.compare_scalar("eq", left, right, value_type.name)
        if value_type.kind in {"handle", "enum"}:
            return self.value(f"icmp eq {self.module.memory_type(value_type)} {left}, {right}")
        if value_type.kind in {"variant", "optional"}:
            mem = self.module.memory_type(value_type)
            lp, rp = self.alloca(mem), self.alloca(mem)
            self.store(left, value_type, lp)
            self.store(right, value_type, rp)
            return self._ptrs_equal(lp, rp, value_type)
        acc = "true"
        for index, member in enumerate(self.member_types(value_type)):
            item_eq = self.value_equal(
                self.extract(left, value_type, index), self.extract(right, value_type, index), member
            )
            acc = self.value(f"and i1 {acc}, {item_eq}")
        return acc

    def append_str(self, record: str, node: ast.expr, spec: FormatSpec | None = None) -> None:
        """Appends the str expression `node` to `record`, which nothing in `node` reads, padded under `spec`."""

        if spec is None or spec.empty:
            if isinstance(node, ast.JoinedStr):
                for part in node.values:
                    if isinstance(part, ast.FormattedValue):
                        self.append_formatted(record, part)
                    else:
                        self.append_bytes(record, *self.str_operand(part))
                return
            if isinstance(node, ast.BinOp):
                self.append_str(record, node.left)
                self.append_str(record, node.right)
                return
        self.append_bytes(record, *self.str_operand(node), spec)

    def append_bytes(self, record: str, data: str, size: str, spec: FormatSpec | None = None) -> None:
        function = self.module.str_runtime("")
        format_spec = self.module.format_spec(spec or FormatSpec())
        status = self.value(
            f"call i32 {function}(ptr {record}, ptr {data}, i64 {size}, ptr {format_spec}, ptr {self.allocator()})"
        )
        self.propagate(status)

    def append_formatted(self, record: str, part: ast.FormattedValue) -> None:
        value_type = self.info.expression_type(part.value)
        kind = value_kind(value_type)
        assert kind is not None, "the Host validator admits only formattable replacement fields"
        spec = parse_format_spec(spec_text(part.format_spec) or "", kind)
        if kind == "str":
            self.append_str(record, part.value, spec)
            return
        value = self.typed(part.value, value_type)
        if kind == "bool":
            true_data, _ = self.module.string("True")
            false_data, _ = self.module.string("False")
            data = self.value(f"select i1 {value}, ptr {true_data}, ptr {false_data}")
            self.append_bytes(record, data, self.value(f"select i1 {value}, i64 4, i64 5"))
            return
        format_spec = self.module.format_spec(spec)
        if kind == "integer":
            name = "u64" if value_type.kind == "handle" else value_type.name
            signed = 0 if name.startswith("u") else 1
            bits = self.convert_scalar(value, name, "i64" if signed else "u64")
            text = f"ptr {record}, i64 {bits}, i32 {signed}, ptr {format_spec}, ptr {self.allocator()}"
            status = self.value(f"call i32 {self.module.str_runtime('Integer')}({text})")
        else:
            wide = self.convert_scalar(value, value_type.name, "f64")
            text = f"ptr {record}, double {wide}, ptr {format_spec}, ptr {self.allocator()}"
            status = self.value(f"call i32 {self.module.str_runtime('Float')}({text})")
        self.propagate(status)

    def copy_str(self, record: str, data: str, size: str) -> None:
        # Growing never happens when the source is the target itself, whose size is within its capacity, so the
        # source bytes stay valid; memmove covers the overlap.
        self.reserve(record, size, ConcreteType("str", "str"))
        memmove = self.module.intrinsic_declaration(
            "llvm.memmove.p0.p0.i64", "declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)"
        )
        self.instruction(f"call void {memmove}(ptr {self.list_data(record)}, ptr {data}, i64 {size}, i1 false)")
        self.instruction(f"store i64 {size}, ptr {self.list_size_pointer(record)}")

    def assign_str(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Subscript):
            # Evaluate and copy the value before resolving the subscript, because inserting a dict key can move
            # entries and invalidate pointers into the same dict.
            str_type = ConcreteType("str", "str")
            tmp = self.owned_str()
            data, size = self.str_operand(value)
            self.copy_str(tmp, data, size)
            dest = self.str_record(target, store=True)
            self.release(dest, str_type)
            self.move(dest, tmp, str_type)
            return
        data, size = self.str_operand(value)
        self.copy_str(self.str_record(target), data, size)

    def dict_str_method(self, node: ast.Call, record: str) -> None:
        assert isinstance(node.func, ast.Attribute)
        container, method = node.func.value, node.func.attr
        dict_type = self.info.expression_type(container)
        str_type = ConcreteType("str", "str")
        key = self.dict_key(node.args[0], dict_type)
        default_tmp = None
        if len(node.args) == 2:
            default_tmp = self.owned_str()
            d_data, d_size = self.str_operand(node.args[1])
            self.copy_str(default_tmp, d_data, d_size)
        index = self.dict_call("Find", container, key)
        if default_tmp is None:
            self.fail_if(self.value(f"icmp slt i64 {index}, 0"), HostStatus.KEY_NOT_FOUND)
            self.move(record, self.dict_member(container, index, 2), str_type)
            self.dict_call("Remove", container, key, self.allocator())
            return
        hit, miss, done = self.label("dicthit"), self.label("dictmiss"), self.label("dictend")
        self.branch_on(self.value(f"icmp sge i64 {index}, 0"), hit, miss)
        self.start(hit)
        value_ptr = self.dict_member(container, index, 2)
        if method == "pop":
            self.move(record, value_ptr, str_type)
            self.dict_call("Remove", container, key, self.allocator())
        else:
            self.copy_str(record, self.list_data(value_ptr), self.list_size(value_ptr))
        self.release(default_tmp, str_type)
        self.jump(done)
        self.start(miss)
        self.move(record, default_tmp, str_type)
        self.jump(done)
        self.start(done)

    def str_equal(self, left: ast.expr, right: ast.expr) -> str:
        left_data, left_size = self.stable_str_operand(left, [right])
        right_data, right_size = self.str_operand(right)
        equal = self.module.str_equal_function()
        return self.value(f"call i1 {equal}(ptr {left_data}, i64 {left_size}, ptr {right_data}, i64 {right_size})")

    def str_length(self, node: ast.expr) -> str:
        data, size = self.str_operand(node)
        return self.value(f"call i64 {self.module.str_length_function()}(ptr {data}, i64 {size})")

    def str_returning_method(self, node: ast.Call, record: str) -> None:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        s_data, s_size = self.stable_str_operand(node.func.value, list(node.args))
        if method == "strip":
            fn = self.module.str_strip_function()
            status = self.value(f"call i32 {fn}(ptr {s_data}, i64 {s_size}, ptr {record}, ptr {self.allocator()})")
            self.propagate(status)
            return
        if method in {"lower", "upper"}:
            fn = self.module.str_case_function()
            upper = "true" if method == "upper" else "false"
            status = self.value(
                f"call i32 {fn}(ptr {s_data}, i64 {s_size}, i1 {upper}, ptr {record}, ptr {self.allocator()})"
            )
            self.propagate(status)
            return
        assert method == "replace"
        o_data, o_size = self.stable_str_operand(node.args[0], [node.args[1]])
        n_data, n_size = self.str_operand(node.args[1])
        fn = self.module.str_replace_function()
        status = self.value(
            f"call i32 {fn}(ptr {s_data}, i64 {s_size}, ptr {o_data}, i64 {o_size}, "
            f"ptr {n_data}, i64 {n_size}, ptr {record}, ptr {self.allocator()})"
        )
        self.propagate(status)

    def str_scalar_method(self, node: ast.Call) -> str:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        s_data, s_size = self.stable_str_operand(node.func.value, list(node.args))
        a_data, a_size = self.str_operand(node.args[0])
        if method == "startswith":
            fn = self.module.str_startswith_function()
            return self.value(f"call i1 {fn}(ptr {s_data}, i64 {s_size}, ptr {a_data}, i64 {a_size})")
        if method == "endswith":
            fn = self.module.str_endswith_function()
            return self.value(f"call i1 {fn}(ptr {s_data}, i64 {s_size}, ptr {a_data}, i64 {a_size})")
        assert method == "find"
        fn = self.module.str_find_function()
        return self.value(f"call i32 {fn}(ptr {s_data}, i64 {s_size}, ptr {a_data}, i64 {a_size})")

    # Dicts: a `%vh.dict` record in a class field, changed only through VernonRuntime; entries are
    # `{ i64 hash, K key, V value }`, and a removed entry's hash is all ones.

    def dict_key(self, node: ast.expr, dict_type: ConcreteType) -> str:
        """A pointer to the key the runtime takes: the key's bytes, or a str key's `{ data, size }`."""

        key = key_of(dict_type)
        if key.kind != "str":
            return self.spill(self.typed(node, key), key)
        data, size = self.str_operand(node)
        view = self.alloca("{ i64, i64 }")
        self.instruction(f"store i64 {self.value(f'ptrtoint ptr {data} to i64')}, ptr {view}")
        size_slot = self.value(f"getelementptr {{ i64, i64 }}, ptr {view}, i32 0, i32 1")
        self.instruction(f"store i64 {size}, ptr {size_slot}")
        return view

    def dict_call(self, function: str, container: ast.expr, key: str | None, *rest: str) -> str:
        """Calls VernonRuntime's `vernonRuntimeHostDict<function>` on the dict field `container`, passing the
        key when the function takes one, the type's layout, then `rest`."""

        # A local's declaration is a store target, which typing records only as the local's type.
        if isinstance(container, ast.Name) and container.id in self.info.local_types:
            dict_type = self.info.local_types[container.id]
        else:
            dict_type = self.info.expression_type(container)
        arguments = [self.container(container), *([key] if key is not None else []), self.module.dict_layout(dict_type)]
        text = f"{self.module.dict_runtime(function)}({', '.join(f'ptr {item}' for item in (*arguments, *rest))})"
        result = {"Find": "i64", "Insert": "i32", "Remove": "i32"}.get(function)
        if result is None:
            self.instruction(f"call void {text}")
            return "poison"
        return self.value(f"call {result} {text}")

    def allocator(self) -> str:
        return self.value('load ptr, ptr @"vh.allocator"')

    def transfer_allocator(self) -> str:
        """The module's allocator, or VernonRuntime's default as an object: an extern filling an owned result
        never sees NULL, so a library linking another C runtime allocates from the heap that frees it."""

        installed = self.allocator()
        self.module.declare("vernonRuntimeHostDefaultAllocator", "declare ptr @vernonRuntimeHostDefaultAllocator()")
        default = self.value("call ptr @vernonRuntimeHostDefaultAllocator()")
        return self.value(f"select i1 {self.value(f'icmp eq ptr {installed}, null')}, ptr {default}, ptr {installed}")

    def dict_member(self, container: ast.expr, index: str, member: int) -> str:
        """The key (1) or value (2) of entry `index`, read after any call that may have moved the entries."""

        dict_type = self.info.expression_type(container)
        entries = self.value(f"inttoptr i64 {self.value(f'load i64, ptr {self.container(container)}')} to ptr")
        entry_type = self.module.memory_type(dict_entry(dict_type))
        entry = self.value(f"getelementptr {entry_type}, ptr {entries}, i64 {index}")
        return self.value(f"getelementptr {entry_type}, ptr {entry}, i32 0, i32 {member}")

    def dict_span(self, container: ast.expr) -> tuple[str, str]:
        """The data and size of a span of the dict's `{K key; V value;}` entries in insertion order, laid out in a
        list the function owns."""

        dict_type = self.local_or_expression_type(container)
        span_type = transfer_record(dict_type)
        pair = self.module.memory_type(element_of(span_type))
        key, value = key_of(dict_type), element_of(dict_type)
        span = self.owned_record(span_type)
        size_pointer = self.list_size_pointer(span)
        self.instruction(f"store i64 0, ptr {size_pointer}")
        record = self.container(container)
        self.reserve(
            span,
            self.value(f"load i64, ptr {self.value(f'getelementptr %vh.dict, ptr {record}, i32 0, i32 1')}"),
            span_type,
        )
        used = self.value(f"load i64, ptr {self.value(f'getelementptr %vh.dict, ptr {record}, i32 0, i32 2')}")
        position = self.alloca("i64")
        self.instruction(f"store i64 0, ptr {position}")
        header, live, copy, latch, done = (
            self.label(hint) for hint in ("span", "spanentry", "spancopy", "spannext", "spanend")
        )
        self.jump(header)
        self.start(header)
        index = self.value(f"load i64, ptr {position}")
        self.branch_on(self.value(f"icmp ult i64 {index}, {used}"), live, done)
        self.start(live)
        removed = self.value(f"icmp eq i64 {self.value(f'load i64, ptr {self.dict_member(container, index, 0)}')}, -1")
        self.branch_on(removed, latch, copy)
        self.start(copy)
        filled = self.value(f"load i64, ptr {size_pointer}")
        slot = self.value(f"getelementptr {pair}, ptr {self.list_data(span)}, i64 {filled}")
        self.memcpy(
            self.value(f"getelementptr {pair}, ptr {slot}, i32 0, i32 0"),
            self.dict_member(container, index, 1),
            self.size_of(key),
        )
        self.memcpy(
            self.value(f"getelementptr {pair}, ptr {slot}, i32 0, i32 1"),
            self.dict_member(container, index, 2),
            self.size_of(value),
        )
        self.instruction(f"store i64 {self.value(f'add i64 {filled}, 1')}, ptr {size_pointer}")
        self.jump(latch)
        self.start(latch)
        self.instruction(f"store i64 {self.value(f'add i64 {index}, 1')}, ptr {position}")
        self.jump(header)
        self.start(done)
        return self.list_data(span), self.value(f"load i64, ptr {size_pointer}")

    def transferring_extern(self, node: ast.expr | None) -> HostExtern | None:
        """The extern `node` calls when it returns a str, list or dict."""

        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return None
        extern = self.program.externs.get(node.func.id)
        if extern is None or extern.result is None or extern.result.kind not in TRANSFERRED_KINDS:
            return None
        return extern

    def assign_extern_result(self, target: ast.expr, extern: HostExtern, node: ast.Call) -> None:
        """Receives an extern's str, list or dict like a copy: into a record of its own, then releases the target's
        and moves the result in, so a failed call leaves the target as it was."""

        result = extern.result
        assert result is not None
        received = self.owned_record(transfer_record(result))
        self.extern_call(extern, node, received)
        built = received
        if result.kind == "dict":
            built = self.owned_record(result)
            self.insert_entries(built, received, result)
            # The entries record is reused by the next call, which finds it empty.
            self.release(received, transfer_record(result))
        record = self.str_record(target) if result.kind == "str" else self.container(target)
        self.release(record, result)
        self.move(record, built, result)

    def insert_entries(self, built: str, entries: str, dict_type: ConcreteType) -> None:
        """Inserts a list of `{K key; V value;}` entries into the empty dict `built` in order, so a repeated key keeps
        its last value."""

        entries_type = transfer_record(dict_type)
        pair = self.module.memory_type(element_of(entries_type))
        value = element_of(dict_type)
        entry_type = self.module.memory_type(dict_entry(dict_type))
        layout_name = self.module.dict_layout(dict_type)
        size = self.list_size(entries)
        position = self.alloca("i64")
        self.instruction(f"store i64 0, ptr {position}")
        header, body, done = (self.label(hint) for hint in ("insert", "insertentry", "insertend"))
        self.jump(header)
        self.start(header)
        index = self.value(f"load i64, ptr {position}")
        self.branch_on(self.value(f"icmp ult i64 {index}, {size}"), body, done)
        self.start(body)
        slot = self.value(f"getelementptr {pair}, ptr {self.list_data(entries)}, i64 {index}")
        out = self.alloca("i64")
        insert = self.module.dict_runtime("Insert")
        key_pointer = self.value(f"getelementptr {pair}, ptr {slot}, i32 0, i32 0")
        allocator = self.allocator()
        self.propagate(
            self.value(
                f"call i32 {insert}(ptr {built}, ptr {key_pointer}, ptr {layout_name}, ptr {allocator}, ptr {out})"
            )
        )
        entries_pointer = self.value(f"inttoptr i64 {self.value(f'load i64, ptr {built}')} to ptr")
        entry = self.value(
            f"getelementptr {entry_type}, ptr {entries_pointer}, i64 {self.value(f'load i64, ptr {out}')}"
        )
        self.memcpy(
            self.value(f"getelementptr {entry_type}, ptr {entry}, i32 0, i32 2"),
            self.value(f"getelementptr {pair}, ptr {slot}, i32 0, i32 1"),
            self.size_of(value),
        )
        self.instruction(f"store i64 {self.value(f'add i64 {index}, 1')}, ptr {position}")
        self.jump(header)
        self.start(done)

    def dict_value(self, node: ast.Subscript, store: bool) -> str:
        """The value of `node`'s key: an entry it is stored into is inserted if missing, and one read must exist."""

        key = self.dict_key(node.slice, self.info.expression_type(node.value))
        if store:
            out = self.alloca("i64")
            self.propagate(self.dict_call("Insert", node.value, key, self.allocator(), out))
            index = self.value(f"load i64, ptr {out}")
        else:
            index = self.dict_call("Find", node.value, key)
            self.fail_if(self.value(f"icmp slt i64 {index}, 0"), HostStatus.KEY_NOT_FOUND)
        return self.dict_member(node.value, index, 2)

    def release_elements(self, container: ast.expr) -> None:
        container_type = self.local_or_expression_type(container)
        if self.module.owns_memory(element_of(container_type)):
            function = self.module.release_elements_function(container_type)
            self.instruction(f"call void {function}(ptr {self.container(container)})")

    def local_or_expression_type(self, node: ast.expr) -> ConcreteType:
        # A local's declaration is a store target, which typing records only as the local's type.
        if isinstance(node, ast.Name) and node.id in self.info.local_types:
            return self.info.local_types[node.id]
        return self.info.expression_type(node)

    def list_clear(self, container: ast.expr) -> None:
        self.release_elements(container)
        self.instruction(f"store i64 0, ptr {self.list_size_pointer(self.container(container))}")

    def assign_list_display(self, target: ast.expr, display: ast.List) -> None:
        """Builds a non-empty list display into a fresh record before replacing the target, so expressions that read
        the target stay valid and an error leaves the target intact."""

        list_type = self.local_or_expression_type(target)
        built = self.owned_record(list_type)
        self.release(built, list_type)
        self._fill_list_display(built, list_type, display)
        record = self.container(target)
        self.release(record, list_type)
        self.move(record, built, list_type)

    def _fill_list_display(self, built: str, list_type: ConcreteType, display: ast.List) -> None:
        element = element_of(list_type)
        self.reserve(built, str(len(display.elts)), list_type)
        size_pointer = self.list_size_pointer(built)
        self.instruction(f"store i64 0, ptr {size_pointer}")
        for index, item in enumerate(display.elts):
            if self.program.is_place(element):
                source = self.instance(item, element)
                slot = self.list_element(built, list_type, str(index))
                self.move(slot, source, element)
                self.instruction(f"store i64 {index + 1}, ptr {size_pointer}")
            elif element.kind == "str":
                data, str_size = self.str_operand(item)
                slot = self.list_element(built, list_type, str(index))
                self.instruction(f"store %vh.list zeroinitializer, ptr {slot}")
                self.instruction(f"store i64 {index + 1}, ptr {size_pointer}")
                self.copy_str(slot, data, str_size)
            elif self.module.is_owned_value(element):
                slot = self.list_element(built, list_type, str(index))
                self.instruction(f"store {self.module.memory_type(element)} zeroinitializer, ptr {slot}")
                self.instruction(f"store i64 {index + 1}, ptr {size_pointer}")
                self.store_owned_value(slot, item, element)
            else:
                value = self.typed(item, element)
                slot = self.list_element(built, list_type, str(index))
                self.store(value, element, slot)
                self.instruction(f"store i64 {index + 1}, ptr {size_pointer}")

    def assign_dict_display(self, target: ast.expr, display: ast.Dict) -> None:
        """Builds a non-empty dict display into a fresh record before replacing the target, in source order."""

        dict_type = self.local_or_expression_type(target)
        built = self.owned_record(dict_type)
        self.release(built, dict_type)
        self._fill_dict_display(built, dict_type, display)
        record = self.container(target)
        self.release(record, dict_type)
        self.move(record, built, dict_type)

    def _fill_dict_display(self, built: str, dict_type: ConcreteType, display: ast.Dict) -> None:
        key_type, element = key_of(dict_type), element_of(dict_type)
        entry_type = self.module.memory_type(dict_entry(dict_type))
        layout_name = self.module.dict_layout(dict_type)
        insert = self.module.dict_runtime("Insert")
        for key_node, val_node in zip(display.keys, display.values, strict=True):
            assert key_node is not None
            if key_type.kind == "str":
                key_tmp = self.owned_str()
                k_data, k_size = self.str_operand(key_node)
                self.copy_str(key_tmp, k_data, k_size)
                key_ptr = key_tmp
            else:
                key_ptr = self.dict_key(key_node, dict_type)
            if self.program.is_place(element):
                val_source = self.instance(val_node, element)
            elif element.kind == "str":
                val_source = self.owned_str()
                v_data, v_size = self.str_operand(val_node)
                self.copy_str(val_source, v_data, v_size)
            elif self.module.is_owned_value(element):
                val_source = self.owned_record(element)
                self.store_owned_value(val_source, val_node, element)
            else:
                val_source = self.typed(val_node, element)
            out = self.alloca("i64")
            self.propagate(
                self.value(
                    f"call i32 {insert}(ptr {built}, ptr {key_ptr}, ptr {layout_name}, ptr {self.allocator()}, ptr {out})"
                )
            )
            entries = self.value(f"inttoptr i64 {self.value(f'load i64, ptr {built}')} to ptr")
            entry = self.value(f"getelementptr {entry_type}, ptr {entries}, i64 {self.value(f'load i64, ptr {out}')}")
            dest = self.value(f"getelementptr {entry_type}, ptr {entry}, i32 0, i32 2")
            if self.module.owns_memory(element):
                self.release(dest, element)
            if self.program.is_place(element) or element.kind == "str" or self.module.is_owned_value(element):
                self.move(dest, val_source, element)
            else:
                self.store(val_source, element, dest)

    def dict_clear(self, container: ast.expr) -> None:
        self.release_elements(container)
        self.dict_call("Clear", container, None, self.allocator())

    def dict_method(self, node: ast.Call) -> str:
        assert isinstance(node.func, ast.Attribute)
        container, method = node.func.value, node.func.attr
        if (const := self.const_table_of(container)) is not None and method == "get":
            idx, vals_name, val_ty, count, value_type = self.const_dict_find(const, node.args[0])
            default = self.typed(node.args[1], value_type)
            slot = self.alloca(self.module.memory_type(value_type))
            hit, miss, done = self.label("dicthit"), self.label("dictmiss"), self.label("dictend")
            self.branch_on(self.value(f"icmp sge i64 {idx}, 0"), hit, miss)
            self.start(hit)
            ptr = self.value(f"getelementptr [{count} x {val_ty}], ptr {vals_name}, i64 0, i64 {idx}")
            self.store(self.load(value_type, ptr), value_type, slot)
            self.jump(done)
            self.start(miss)
            self.store(default, value_type, slot)
            self.jump(done)
            self.start(done)
            return self.load(value_type, slot)
        if method == "clear":
            self.dict_clear(container)
            return "poison"
        value_type = element_of(self.info.expression_type(container))
        key = self.dict_key(node.args[0], self.info.expression_type(container))
        default = self.typed(node.args[1], value_type) if len(node.args) == 2 else None
        index = self.dict_call("Find", container, key)
        if default is None:
            self.fail_if(self.value(f"icmp slt i64 {index}, 0"), HostStatus.KEY_NOT_FOUND)
            value = self.load(value_type, self.dict_member(container, index, 2))
            self.dict_call("Remove", container, key, self.allocator())
            return value
        slot = self.alloca(self.module.memory_type(value_type))
        hit, miss, done = self.label("dicthit"), self.label("dictmiss"), self.label("dictend")
        self.branch_on(self.value(f"icmp sge i64 {index}, 0"), hit, miss)
        self.start(hit)
        self.store(self.load(value_type, self.dict_member(container, index, 2)), value_type, slot)
        if method == "pop":
            self.dict_call("Remove", container, key, self.allocator())
        self.jump(done)
        self.start(miss)
        self.store(default, value_type, slot)
        self.jump(done)
        self.start(done)
        return self.load(value_type, slot)

    def dict_contains(self, node: ast.Compare) -> str:
        container = node.comparators[0]
        if (const := self.const_table_of(container)) is not None:
            index, _, _, _, _ = self.const_dict_find(const, node.left)
            return self.value(f"icmp {'sge' if isinstance(node.ops[0], ast.In) else 'slt'} i64 {index}, 0")
        index = self.dict_call("Find", container, self.dict_key(node.left, self.info.expression_type(container)))
        return self.value(f"icmp {'sge' if isinstance(node.ops[0], ast.In) else 'slt'} i64 {index}, 0")

    def dict_loop(self, statement: ast.For) -> None:
        # Like Python's dict iterators, every step first fails if the dict's size changed since the loop began, and
        # reads the entries afresh, so a body that only assigns existing keys runs on.
        iterated = statement.iter
        view = iterated.func.attr if isinstance(iterated, ast.Call) else "keys"  # type: ignore[attr-defined]
        container = iterated.func.value if isinstance(iterated, ast.Call) else iterated  # type: ignore[attr-defined]
        if (const := self.const_table_of(container)) is not None:
            keys_name, key_ty, vals_name, val_ty, _, count = self.module.const_dict_globals(const)
            key_type, val_type = key_of(const.value_type), element_of(const.value_type)
            position = self.alloca("i64")
            self.instruction(f"store i64 0, ptr {position}")
            header, body, latch, otherwise, done = (
                self.label(hint) for hint in ("for", "forbody", "forlatch", "forelse", "endfor")
            )
            self.jump(header)
            self.start(header)
            index = self.value(f"load i64, ptr {position}")
            self.branch_on(self.value(f"icmp ult i64 {index}, {count}"), body, otherwise)
            self.start(body)
            if view == "items":
                assert isinstance(statement.target, ast.Tuple)
                names = [item.id for item in statement.target.elts]  # type: ignore[attr-defined]
                entries = [
                    (names[0], keys_name, key_ty, key_type),
                    (names[1], vals_name, val_ty, val_type),
                ]
            elif view == "keys":
                assert isinstance(statement.target, ast.Name)
                entries = [(statement.target.id, keys_name, key_ty, key_type)]
            else:
                assert isinstance(statement.target, ast.Name)
                entries = [(statement.target.id, vals_name, val_ty, val_type)]
            for target_name, gname, elem_ty, elem_type in entries:
                ptr = self.value(f"getelementptr [{count} x {elem_ty}], ptr {gname}, i64 0, i64 {index}")
                if elem_type.kind == "str":
                    d, s = self._load_const_str_view(ptr)
                    self.copy_str(self.slots[target_name], d, s)
                else:
                    self.store(self.load(elem_type, ptr), elem_type, self.slots[target_name])
            self.loops.append((latch, done, len(self.scopes)))
            self.block(statement.body)
            self.loops.pop()
            self.jump(latch)
            self.start(latch)
            current = self.value(f"load i64, ptr {position}")
            self.instruction(f"store i64 {self.value(f'add i64 {current}, 1')}, ptr {position}")
            self.jump(header)
            self.start(otherwise)
            self.block(statement.orelse)
            self.jump(done)
            self.start(done)
            return
        dict_type = self.info.expression_type(container)
        record = self.container(container)
        size_pointer = self.value(f"getelementptr %vh.dict, ptr {record}, i32 0, i32 1")
        used_pointer = self.value(f"getelementptr %vh.dict, ptr {record}, i32 0, i32 2")
        size = self.value(f"load i64, ptr {size_pointer}")
        position = self.alloca("i64")
        self.instruction(f"store i64 0, ptr {position}")
        header, live, body, latch, otherwise, done = (
            self.label(hint) for hint in ("for", "forentry", "forbody", "forlatch", "forelse", "endfor")
        )
        self.jump(header)
        self.start(header)
        current = self.value(f"load i64, ptr {size_pointer}")
        self.fail_if(self.value(f"icmp ne i64 {current}, {size}"), HostStatus.CONTAINER_CHANGED)
        index = self.value(f"load i64, ptr {position}")
        used = self.value(f"load i64, ptr {used_pointer}")
        self.branch_on(self.value(f"icmp ult i64 {index}, {used}"), live, otherwise)
        self.start(live)
        hash_pointer = self.dict_member(container, index, 0)
        removed = self.value(f"icmp eq i64 {self.value(f'load i64, ptr {hash_pointer}')}, -1")
        self.branch_on(removed, latch, body)
        self.start(body)
        if view == "items":
            assert isinstance(statement.target, ast.Tuple)
            names = [item.id for item in statement.target.elts]  # type: ignore[attr-defined]
            bound = [(names[0], 1, key_of(dict_type)), (names[1], 2, element_of(dict_type))]
        else:
            assert isinstance(statement.target, ast.Name)
            member = 1 if view == "keys" else 2
            bound = [(statement.target.id, member, key_of(dict_type) if member == 1 else element_of(dict_type))]
        for name, member, member_type in bound:
            pointer = self.dict_member(container, index, member)
            if member_type.kind == "str":
                # The key is copied, as Python binds the key object: the body may remove it from the dict.
                self.copy_str(self.slots[name], self.list_data(pointer), self.list_size(pointer))
                continue
            if self.module.is_owned_value(member_type):
                self.release(self.slots[name], member_type)
                self.copy_into(self.slots[name], pointer, member_type)
                continue
            if self.program.is_place(member_type):
                self.instruction(f"store ptr {pointer}, ptr {self.slots[name]}")
                continue
            self.store(self.load(member_type, pointer), member_type, self.slots[name])
        self.loops.append((latch, done, len(self.scopes)))
        self.block(statement.body)
        self.loops.pop()
        self.jump(latch)
        self.start(latch)
        current = self.value(f"load i64, ptr {position}")
        self.instruction(f"store i64 {self.value(f'add i64 {current}, 1')}, ptr {position}")
        self.jump(header)
        self.start(otherwise)
        self.block(statement.orelse)
        self.jump(done)
        self.start(done)

    # Storages: a `{data, [rank x i64] shape}` record in a class field or a local the function owns. Elements are
    # dense and row-major, and data is null when a storage has no elements.

    def storage_record(self, node: ast.expr) -> str:
        if isinstance(node, ast.Name) and node.id in self.slots:
            return self.slots[node.id]
        address = self.place_address(node)
        assert address is not None, "the Host validator admits storages only as fields and locals"
        return address

    def storage_extent(self, record: str, storage_type: ConcreteType, axis: int) -> str:
        memory = self.module.memory_type(storage_type)
        pointer = self.value(f"getelementptr {memory}, ptr {record}, i32 0, i32 1, i32 {axis}")
        return self.value(f"load i64, ptr {pointer}")

    def storage_data(self, record: str) -> str:
        return self.value(f"inttoptr i64 {self.value(f'load i64, ptr {record}')} to ptr")

    def storage_element(self, node: ast.Subscript) -> str:
        """The address of `s[i, j, ...]`: an index below zero counts from the end of its axis, as in numpy."""

        storage_type = self.info.expression_type(node.value)
        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        # Indices are evaluated before the record is read, since evaluating them may replace the storage.
        values = []
        for index_node in indices:
            index_type = self.info.expression_type(index_node)
            values.append((self.convert_scalar(self.expression(index_node), index_type.name, "i64"), index_type))
        record = self.storage_record(node.value)
        offset = "0"
        for axis, (index, index_type) in enumerate(values):
            extent = self.storage_extent(record, storage_type, axis)
            if not index_type.name.startswith("u"):
                negative = self.value(f"icmp slt i64 {index}, 0")
                wrapped = self.value(f"add i64 {index}, {extent}")
                index = self.value(f"select i1 {negative}, i64 {wrapped}, i64 {index}")
            self.fail_if(self.value(f"icmp uge i64 {index}, {extent}"), HostStatus.INDEX_OUT_OF_RANGE)
            scaled = self.value(f"mul i64 {offset}, {extent}")
            offset = self.value(f"add i64 {scaled}, {index}")
        element = self.module.memory_type(element_of(storage_type))
        return self.value(f"getelementptr {element}, ptr {self.storage_data(record)}, i64 {offset}")

    def storage_shape(self, node: ast.expr) -> str:
        """`s.shape`, a Tuple of i32 extents."""

        storage_type = self.info.expression_type(node)
        record = self.storage_record(node)
        extents = [
            self.value(f"trunc i64 {self.storage_extent(record, storage_type, axis)} to i32")
            for axis in range(storage_rank(storage_type))
        ]
        i32 = ConcreteType("scalar", "i32")
        return self.build(ConcreteType("tuple", "Tuple", (i32,) * len(extents)), extents)

    def assign_storage(self, target: ast.expr, creation: ast.Call) -> None:
        """Creates a storage into a record of its own, then releases the target's and moves the new one in, so the
        creation may read the storage it replaces and a failed one leaves the target as it was."""

        info = self.info
        storage_type = info.expression_type(creation)
        rank = storage_rank(storage_type)
        size = self.module.storage_element_size(storage_type)
        values = None
        if _call_name(creation).endswith("_like"):
            source = self.storage_record(creation.args[0])
            memory = self.module.memory_type(info.expression_type(creation.args[0]))
            shape = self.value(f"getelementptr {memory}, ptr {source}, i32 0, i32 1")
        elif _call_name(creation) == "storage.from_values":
            values_type = info.expression_type(creation.args[0])
            values = (self.spill(self.expression(creation.args[0]), values_type), tensor_count(values_type) * size)
            shape = self.alloca(f"[{rank} x i64]")
            extents = ", ".join(f"i64 {extent}" for extent in values_type.arguments[1:])
            self.instruction(f"store [{rank} x i64] [{extents}], ptr {shape}")
        else:
            shape_node = next(keyword.value for keyword in creation.keywords if keyword.arg == "shape")
            if isinstance(shape_node, ast.Tuple):
                extents = [self.typed_i64(item) for item in shape_node.elts]
            else:
                shape_type = info.expression_type(shape_node)
                aggregate = self.expression(shape_node)
                extents = [
                    self.convert_scalar(self.extract(aggregate, shape_type, axis), item.name, "i64")
                    for axis, item in enumerate(self.member_types(shape_type))
                ]
            shape = self.alloca(f"[{rank} x i64]")
            for axis, extent in enumerate(extents):
                pointer = self.value(f"getelementptr [{rank} x i64], ptr {shape}, i32 0, i32 {axis}")
                self.instruction(f"store i64 {extent}, ptr {pointer}")
        created = self.alloca(self.module.memory_type(storage_type))
        _, alignment = self.module.storage_element_layout(storage_type)
        status = self.value(
            f"call i32 {self.module.storage_runtime('Allocate')}(ptr {created}, i32 {rank}, ptr {shape}, "
            f"i64 {size}, i64 {alignment}, ptr {self.allocator()})"
        )
        self.propagate(status)
        if values is not None:
            self.memcpy(self.storage_data(created), *values)
        record = self.storage_record(target)
        self.instruction(f"call void {self.module.fini_function(storage_type)}(ptr {record})")
        memory = self.module.memory_type(storage_type)
        self.instruction(f"store {memory} {self.value(f'load {memory}, ptr {created}')}, ptr {record}")

    def typed_i64(self, node: ast.expr) -> str:
        return self.convert_scalar(self.expression(node), self.info.expression_type(node).name, "i64")

    def allocate_static_storages(self, self_type: ConcreteType) -> None:
        """An initializer gives each storage field of static extents its zeroed elements, unless the field's
        default creates them."""

        defaulted = {
            target.attr
            for statement in self.info.source.body
            if isinstance(statement, ast.Assign)
            for target in statement.targets
            if isinstance(target, ast.Attribute)
        }
        for index, (name, field) in enumerate(self.module.fields(self_type.name)):
            if field.kind != "storage" or name in defaulted or "?" in field.arguments[1]:  # type: ignore[operator]
                continue
            record = self.value(
                f"getelementptr {self.module.memory_type(self_type)}, ptr {self.places['self']}, i32 0, i32 {index}"
            )
            rank = storage_rank(field)
            shape = self.alloca(f"[{rank} x i64]")
            extents = ", ".join(f"i64 {extent}" for extent in field.arguments[1])  # type: ignore[union-attr]
            self.instruction(f"store [{rank} x i64] [{extents}], ptr {shape}")
            size, alignment = self.module.storage_element_layout(field)
            status = self.value(
                f"call i32 {self.module.storage_runtime('Allocate')}(ptr {record}, i32 {rank}, ptr {shape}, "
                f"i64 {size}, i64 {alignment}, ptr {self.allocator()})"
            )
            self.propagate(status)

    def storage_method(self, node: ast.Call) -> str:
        assert isinstance(node.func, ast.Attribute)
        storage_type = self.info.expression_type(node.func.value)
        element = element_of(storage_type)
        size = self.module.storage_element_size(storage_type)
        rank = storage_rank(storage_type)
        method = node.func.attr
        if method == "fill":
            value = self.spill(self.typed(node.args[0], element), element)
            record = self.storage_record(node.func.value)
            fill = self.module.storage_runtime("Fill")
            self.instruction(f"call void {fill}(ptr {record}, i32 {rank}, ptr {value}, i64 {size})")
            return "poison"
        if method == "copy_from_values":
            tensor_type = self.info.expression_type(node.args[0])
            source = self.spill(self.expression(node.args[0]), tensor_type)
            record = self.storage_record(node.func.value)
            for axis, extent in enumerate(tensor_type.arguments[1:]):
                differs = self.value(f"icmp ne i64 {self.storage_extent(record, storage_type, axis)}, {extent}")
                self.fail_if(differs, HostStatus.INVALID_SHAPE)
            self.memcpy(self.storage_data(record), source, tensor_count(tensor_type) * size)
            return "poison"
        result_type = self.info.expression_type(node)
        record = self.storage_record(node.func.value)
        copied = self.alloca(self.module.memory_type(result_type))
        self.memcpy(copied, self.storage_data(record), tensor_count(result_type) * size)
        return self.load(result_type, copied)

    def memcpy(self, target: str, source: str, size: int) -> None:
        self.module.declare("llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)")
        self.instruction(f"call void @llvm.memcpy.p0.p0.i64(ptr {target}, ptr {source}, i64 {size}, i1 false)")

    def place_address(self, node: ast.expr, store: bool = False) -> str | None:
        """The address of a field or element reached from a class-typed parameter; None for value expressions,
        which have no address of their own. With `store`, `node` is assigned, which inserts a missing dict key."""

        if isinstance(node, ast.Subscript) and self.info.expression_type(node.value).kind == "storage":
            return self.storage_element(node)
        if isinstance(node, ast.Name):
            if node.id in self.places:
                return self.places[node.id]
            local = self.info.local_types.get(node.id)
            if local is not None and local.kind in {"list", "dict"}:
                return self.slots[node.id]
            class_local = self.info.class_locals.get(node.id)
            if class_local == "owned":
                return self.slots[node.id]
            if class_local is not None:
                return self.value(f"load ptr, ptr {self.slots[node.id]}")
            return None
        if isinstance(node, ast.Attribute):
            base_type = self.info.expression_type(node.value)
            if base_type.kind != "struct":
                return None
            base = self.place_address(node.value)
            if base is None:
                return None
            index = [name for name, _ in self.module.fields(base_type.name)].index(node.attr)
            return self.value(f"getelementptr {self.module.memory_type(base_type)}, ptr {base}, i32 0, i32 {index}")
        if isinstance(node, ast.Subscript):
            if (const := self.const_table_of(node.value)) is not None:
                if const.value_type.kind == "list":
                    ptr, _ = self.const_list_element_ptr(const, node.slice)
                    return ptr
                if const.value_type.kind == "dict":
                    idx, vals_name, val_ty, count, _ = self.const_dict_find(const, node.slice)
                    self.fail_if(self.value(f"icmp slt i64 {idx}, 0"), HostStatus.KEY_NOT_FOUND)
                    return self.value(f"getelementptr [{count} x {val_ty}], ptr {vals_name}, i64 0, i64 {idx}")
            base_type = self.info.expression_type(node.value)
            if base_type.kind == "list":
                if isinstance(node.slice, ast.Slice):
                    return None
                return self.list_index(node, self.container(node.value), base_type)
            if base_type.kind == "dict":
                return self.dict_value(node, store)
            if base_type.kind != "tensor":
                return None
            base = self.place_address(node.value)
            if base is None:
                return None
            offset = self.flat_index(node, base_type)
            return self.value(f"getelementptr {self.module.memory_type(base_type)}, ptr {base}, i64 0, i64 {offset}")
        return None

    def place_type(self, node: ast.Attribute | ast.Subscript) -> ConcreteType:
        """The type of a store target, which typing records only for its base."""

        base_type = self.info.expression_type(node.value)
        if isinstance(node, ast.Attribute):
            return dict(self.module.fields(base_type.name))[node.attr]
        return element_of(base_type)

    def assign(self, target: ast.expr, value: str, value_type: ConcreteType) -> None:
        if isinstance(target, ast.Name):
            local_type = self.info.local_types[target.id]
            self.store(self.convert(value, value_type, local_type), local_type, self.slots[target.id])
        elif isinstance(target, (ast.Tuple, ast.List)):
            for index, (item, item_type) in enumerate(zip(target.elts, self.member_types(value_type), strict=True)):
                self.assign(item, self.extract(value, value_type, index), item_type)
        elif isinstance(target, ast.Subscript) and (plan := self.selection_plan(target)) is not None:
            storage_type = self.info.expression_type(target.value)
            self.scatter(self.storage_selection(target, plan), element_of(storage_type), value, value_type)
        elif isinstance(target, (ast.Attribute, ast.Subscript)) and (address := self.place_address(target, True)):
            target_type = self.place_type(target)
            self.store(self.convert(value, value_type, target_type), target_type, address)
        else:
            raise TypeError(f"unsupported Host assignment target {type(target).__name__}")

    # Expressions.

    def typed(self, node: ast.expr, target: ConcreteType) -> str:
        return self.convert(self.expression(node), self.info.expression_type(node), target)

    def condition(self, node: ast.expr) -> str:
        return self.typed(node, ConcreteType("scalar", "bool"))

    def expression(self, node: ast.expr) -> str:
        if id(node) in self.evaluated:
            return self.evaluated[id(node)]
        info = self.info
        result_type = info.expression_type(node)
        if isinstance(node, ast.Name):
            if (const := self.const_table_of(node)) is not None:
                return self.convert(
                    self.load(const.value_type, self.module.const_value_global(const)),
                    const.value_type,
                    result_type,
                )
            local_type = info.local_types[node.id]
            return self.convert(self.load(local_type, self.slots[node.id]), local_type, result_type)
        if isinstance(node, ast.Constant):
            if node.value is None:
                return "0"
            value = literal_value(node.value, result_type.name)
            if result_type.name == "bool":
                return "true" if value else "false"
            if _is_float(result_type.name):
                return _float_literal(value, result_type.name)
            return _int_literal(value, result_type.name)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.MatMult):
                return self.matmul_values(node.left, node.right, result_type)
            left = self.expression(node.left)
            right = self.expression(node.right)
            return self.arithmetic(
                _BINARY[type(node.op)],
                left,
                info.expression_type(node.left),
                right,
                info.expression_type(node.right),
                result_type,
            )
        if isinstance(node, ast.UnaryOp):
            operand = self.typed(node.operand, result_type)
            if isinstance(node.op, ast.Not):
                return self.value(f"xor i1 {operand}, true")
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.Invert):
                return self.elementwise(
                    result_type, [operand], lambda item, name: self.value(f"xor {_LLVM_SCALARS[name]} {item}, -1")
                )
            return self.elementwise(result_type, [operand], lambda item, name: self.negate(item, name))
        if isinstance(node, ast.BoolOp):
            slot = self.alloca("i1")
            done = self.label("boolend")
            short_circuit = isinstance(node.op, ast.Or)
            for value in node.values:
                condition = self.condition(value)
                self.instruction(f"store i1 {condition}, ptr {slot}")
                following = self.label("boolnext")
                if short_circuit:
                    self.branch_on(condition, done, following)
                else:
                    self.branch_on(condition, following, done)
                self.start(following)
            self.jump(done)
            self.start(done)
            return self.value(f"load i1, ptr {slot}")
        if isinstance(node, ast.IfExp):
            memory = self.module.memory_type(result_type)
            slot = self.alloca(memory)
            then_label, else_label, done = self.label("ifexp"), self.label("ifelse"), self.label("ifend")
            self.branch_on(self.condition(node.test), then_label, else_label)
            for label, branch in ((then_label, node.body), (else_label, node.orelse)):
                self.start(label)
                self.store(self.typed(branch, result_type), result_type, slot)
                self.jump(done)
            self.start(done)
            return self.load(result_type, slot)
        if isinstance(node, ast.Compare):
            return self.compare(node)
        if isinstance(node, ast.Tuple):
            return self.build(
                result_type,
                [
                    self.typed(item, item_type)
                    for item, item_type in zip(node.elts, self.member_types(result_type), strict=True)
                ],
            )
        if isinstance(node, ast.Subscript) and (plan := self.selection_plan(node)) is not None:
            if info.expression_type(node.value).kind == "storage":
                return self.gathered(result_type, element_of(result_type), self.storage_selection(node, plan))
            return self.tensor_selection(node, plan)
        if isinstance(node, ast.Attribute) and result_type.kind == "enum" and id(node.value) not in info.expressions:
            return _int_literal(self.program.enums[result_type.name].value(node.attr), "i32")
        if isinstance(node, (ast.Attribute, ast.Subscript)) and (address := self.place_address(node)):
            return self.load(result_type, address)
        if isinstance(node, ast.Subscript):
            value_type = info.expression_type(node.value)
            if value_type.kind == "tuple":
                idx = _const_int_slice(node.slice)
                if idx < 0:
                    idx += len(value_type.arguments)
                return self.extract(self.expression(node.value), value_type, idx)
            value = self.expression(node.value)
            offset = self.flat_index(node, value_type)
            pointer = self.spill(value, value_type)
            element = self.value(
                f"getelementptr {self.module.memory_type(value_type)}, ptr {pointer}, i64 0, i64 {offset}"
            )
            return self.load(element_of(value_type), element)
        if isinstance(node, ast.Attribute):
            value_type = info.expression_type(node.value)
            if value_type.kind == "host_error":
                return self.expression(node.value)
            if value_type.kind == "storage":
                return self.storage_shape(node.value)
            value = self.expression(node.value)
            if value_type.kind == "struct":
                names = [name for name, _ in self.module.fields(value_type.name)]
                return self.extract(value, value_type, names.index(node.attr))
            picked = [self.extract(value, value_type, _SWIZZLE[letter]) for letter in node.attr]
            return picked[0] if len(picked) == 1 else self.build(result_type, picked)
        if isinstance(node, ast.Call):
            return self.call(node, result_type)
        raise TypeError(f"unsupported Host expression {type(node).__name__}")

    def flat_index(self, node: ast.Subscript, tensor_type: ConcreteType) -> str:
        """The row-major element offset of `v[i, j, ...]` into a Tensor: an index below zero counts from the end of
        its axis, as in numpy, and one still outside the axis fails."""

        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        extents = [int(extent) for extent in tensor_type.arguments[1:]]  # type: ignore[arg-type]
        offset = "0"
        for index_node, extent in zip(indices, extents, strict=True):
            index_type = self.info.expression_type(index_node)
            index = self.convert_scalar(self.expression(index_node), index_type.name, "i64")
            if not index_type.name.startswith("u"):
                negative = self.value(f"icmp slt i64 {index}, 0")
                wrapped = self.value(f"add i64 {index}, {extent}")
                index = self.value(f"select i1 {negative}, i64 {wrapped}, i64 {index}")
            self.fail_if(self.value(f"icmp uge i64 {index}, {extent}"), HostStatus.INDEX_OUT_OF_RANGE)
            scaled = self.value(f"mul i64 {offset}, {extent}")
            offset = self.value(f"add i64 {scaled}, {index}")
        return offset

    def elementwise(self, result_type: ConcreteType, operands: list[str], operation) -> str:
        scalar = element_of(result_type).name
        if result_type.kind != "tensor":
            return operation(*operands, scalar)
        items = []
        for index in range(tensor_count(result_type)):
            parts = [self.extract(operand, result_type, index) for operand in operands]
            items.append(operation(*parts, scalar))
        return self.build(result_type, items)

    def negate(self, value: str, name: str) -> str:
        llvm_type = _LLVM_SCALARS[name]
        if _is_float(name):
            return self.value(f"fsub {llvm_type} 0.0, {value}")
        return self.value(f"sub {llvm_type} 0, {value}")

    def arithmetic(
        self,
        operation: str,
        left: str,
        left_type: ConcreteType,
        right: str,
        right_type: ConcreteType,
        result_type: ConcreteType,
    ) -> str:
        left = self.convert(left, left_type, result_type)
        right = self.convert(right, right_type, result_type)
        return self.elementwise(
            result_type, [left, right], lambda a, b, name: self.binary_scalar(operation, a, b, name)
        )

    def binary_scalar(self, operation: str, left: str, right: str, name: str) -> str:
        llvm_type = _LLVM_SCALARS[name]
        if _is_float(name):
            if operation in {"add", "sub", "mul", "div"}:
                instruction = {"add": "fadd", "sub": "fsub", "mul": "fmul", "div": "fdiv"}[operation]
                return self.value(f"{instruction} {llvm_type} {left}, {right}")
            if operation == "pow":
                function = self.module.intrinsic("pow", llvm_type, 2)
                return self.value(f"call {llvm_type} {function}({llvm_type} {left}, {llvm_type} {right})")
            if operation == "mod":
                return self.float_remainder(left, right, llvm_type)
            if operation == "floordiv":
                return self.float_floor_quotient(left, right, llvm_type)
            raise ValueError(f"unsupported float operation {operation}")
        if operation in {"add", "sub", "mul", "and", "or", "xor"}:
            return self.value(f"{operation} {llvm_type} {left}, {right}")
        if operation in {"shl", "shr"}:
            return self.shift(operation, left, right, name)
        if operation not in {"floordiv", "mod"}:
            raise ValueError(f"unsupported integer operation {operation}")
        self.fail_if(self.value(f"icmp eq {llvm_type} {right}, 0"), HostStatus.DIVISION_BY_ZERO)
        if name.startswith("u"):
            return self.value(f"{'udiv' if operation == 'floordiv' else 'urem'} {llvm_type} {left}, {right}")
        # sdiv and srem are undefined for MIN / -1; dividing by 1 instead and negating gives the wrapped quotient.
        minus_one = self.value(f"icmp eq {llvm_type} {right}, -1")
        divisor = self.value(f"select i1 {minus_one}, {llvm_type} 1, {llvm_type} {right}")
        remainder = self.value(f"srem {llvm_type} {left}, {divisor}")
        inexact = self.value(f"icmp ne {llvm_type} {remainder}, 0")
        signs = self.value(f"xor {llvm_type} {remainder}, {divisor}")
        opposite = self.value(f"icmp slt {llvm_type} {signs}, 0")
        adjust = self.value(f"and i1 {inexact}, {opposite}")
        if operation == "mod":
            adjusted = self.value(f"add {llvm_type} {remainder}, {divisor}")
            return self.value(f"select i1 {adjust}, {llvm_type} {adjusted}, {llvm_type} {remainder}")
        quotient = self.value(f"sdiv {llvm_type} {left}, {divisor}")
        floored = self.value(f"sub {llvm_type} {quotient}, 1")
        quotient = self.value(f"select i1 {adjust}, {llvm_type} {floored}, {llvm_type} {quotient}")
        negated = self.value(f"sub {llvm_type} 0, {left}")
        return self.value(f"select i1 {minus_one}, {llvm_type} {negated}, {llvm_type} {quotient}")

    def shift(self, operation: str, left: str, right: str, name: str) -> str:
        # LLVM shifts are poison from the bit width on; numpy defines them, and so does Host code: a left or
        # unsigned right shift by the width or more, or by a negative amount, is 0, and a signed right shift fills
        # with the sign. The unsigned compare also catches negative amounts.
        llvm_type = _LLVM_SCALARS[name]
        width = int(llvm_type[1:])
        oversized = self.value(f"icmp uge {llvm_type} {right}, {width}")
        if operation == "shr" and not name.startswith("u"):
            amount = self.value(f"select i1 {oversized}, {llvm_type} {width - 1}, {llvm_type} {right}")
            return self.value(f"ashr {llvm_type} {left}, {amount}")
        shifted = self.value(f"{'shl' if operation == 'shl' else 'lshr'} {llvm_type} {left}, {right}")
        return self.value(f"select i1 {oversized}, {llvm_type} 0, {llvm_type} {shifted}")

    def float_remainder(self, left: str, right: str, llvm_type: str) -> str:
        remainder = self.value(f"frem {llvm_type} {left}, {right}")
        nonzero = self.value(f"fcmp une {llvm_type} {remainder}, 0.0")
        remainder_negative = self.value(f"fcmp olt {llvm_type} {remainder}, 0.0")
        divisor_negative = self.value(f"fcmp olt {llvm_type} {right}, 0.0")
        differ = self.value(f"xor i1 {remainder_negative}, {divisor_negative}")
        adjusted = self.value(f"fadd {llvm_type} {remainder}, {right}")
        signed = self.value(f"select i1 {differ}, {llvm_type} {adjusted}, {llvm_type} {remainder}")
        copysign = self.module.intrinsic("copysign", llvm_type, 2)
        zero = self.value(f"call {llvm_type} {copysign}({llvm_type} 0.0, {llvm_type} {right})")
        return self.value(f"select i1 {nonzero}, {llvm_type} {signed}, {llvm_type} {zero}")

    def float_floor_quotient(self, left: str, right: str, llvm_type: str) -> str:
        # numpy npy_divmod; see _floored_float_quotient in the device frontend. A zero divisor gives left / right.
        quotient = self.value(f"fdiv {llvm_type} {left}, {right}")
        remainder = self.value(f"frem {llvm_type} {left}, {right}")
        difference = self.value(f"fsub {llvm_type} {left}, {remainder}")
        exact = self.value(f"fdiv {llvm_type} {difference}, {right}")
        nonzero = self.value(f"fcmp une {llvm_type} {remainder}, 0.0")
        remainder_negative = self.value(f"fcmp olt {llvm_type} {remainder}, 0.0")
        divisor_negative = self.value(f"fcmp olt {llvm_type} {right}, 0.0")
        differ = self.value(f"xor i1 {remainder_negative}, {divisor_negative}")
        shift = self.value(f"and i1 {nonzero}, {differ}")
        lowered = self.value(f"fsub {llvm_type} {exact}, 1.0")
        exact = self.value(f"select i1 {shift}, {llvm_type} {lowered}, {llvm_type} {exact}")
        floor = self.module.intrinsic("floor", llvm_type)
        floored = self.value(f"call {llvm_type} {floor}({llvm_type} {exact})")
        fraction = self.value(f"fsub {llvm_type} {exact}, {floored}")
        rounds_up = self.value(f"fcmp ogt {llvm_type} {fraction}, 0.5")
        raised = self.value(f"fadd {llvm_type} {floored}, 1.0")
        floored = self.value(f"select i1 {rounds_up}, {llvm_type} {raised}, {llvm_type} {floored}")
        copysign = self.module.intrinsic("copysign", llvm_type, 2)
        zero = self.value(f"call {llvm_type} {copysign}({llvm_type} 0.0, {llvm_type} {quotient})")
        nonzero_quotient = self.value(f"fcmp une {llvm_type} {exact}, 0.0")
        result = self.value(f"select i1 {nonzero_quotient}, {llvm_type} {floored}, {llvm_type} {zero}")
        divisor_zero = self.value(f"fcmp oeq {llvm_type} {right}, 0.0")
        return self.value(f"select i1 {divisor_zero}, {llvm_type} {quotient}, {llvm_type} {result}")

    def compare_scalar(self, operation: str, left: str, right: str, name: str) -> str:
        llvm_type = _LLVM_SCALARS[name]
        if _is_float(name):
            return self.value(f"fcmp {_FLOAT_PREDICATES[operation]} {llvm_type} {left}, {right}")
        predicates = _UNSIGNED_PREDICATES if name.startswith("u") or name == "bool" else _SIGNED_PREDICATES
        return self.value(f"icmp {predicates[operation]} {llvm_type} {left}, {right}")

    def compare(self, node: ast.Compare) -> str:
        if isinstance(node.ops[0], (ast.In, ast.NotIn)):
            return self.dict_contains(node)
        if isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            left_type = self.info.expression_type(node.left)
            right_type = self.info.expression_type(node.comparators[0])
            if left_type.kind == "none" and right_type.kind == "none":
                is_none = "true"
            elif right_type.kind == "none":
                is_none = self.value(f"xor i1 {self.optional_has_value(node.left)}, true")
            else:
                is_none = self.value(f"xor i1 {self.optional_has_value(node.comparators[0])}, true")
            return is_none if isinstance(node.ops[0], ast.Is) else self.value(f"xor i1 {is_none}, true")
        operation = _COMPARE[type(node.ops[0])]
        typed = self.info.expressions[id(node)]
        common = typed.operand_types[0] if typed.operand_types else self.info.expression_type(node.left)
        if common.kind == "optional":
            equal = self.optional_equal(node.left, node.comparators[0], common)
            return equal if operation == "eq" else self.value(f"xor i1 {equal}, true")
        if common.kind == "variant":
            equal = self.variant_equal(node.left, node.comparators[0], common)
            return equal if operation == "eq" else self.value(f"xor i1 {equal}, true")
        if self.info.expression_type(node.left).kind == "str":
            if operation in {"eq", "noteq"}:
                equal = self.str_equal(node.left, node.comparators[0])
                return equal if operation == "eq" else self.value(f"xor i1 {equal}, true")
            l_data, l_size = self.stable_str_operand(node.left, [node.comparators[0]])
            r_data, r_size = self.str_operand(node.comparators[0])
            cmp_val = self.value(
                f"call i32 {self.module.str_cmp_function()}(ptr {l_data}, i64 {l_size}, ptr {r_data}, i64 {r_size})"
            )
            pred = {"lt": "slt", "lte": "sle", "gt": "sgt", "gte": "sge"}[operation]
            return self.value(f"icmp {pred} i32 {cmp_val}, 0")
        left = self.typed(node.left, common)
        right = self.typed(node.comparators[0], common)
        if common.kind in {"handle", "enum"}:
            width = self.module.memory_type(common)
            return self.value(f"icmp {'eq' if operation == 'eq' else 'ne'} {width} {left}, {right}")
        if common.kind == "tensor":
            scalar = element_of(common).name
            items = [
                self.compare_scalar(
                    operation, self.extract(left, common, index), self.extract(right, common, index), scalar
                )
                for index in range(tensor_count(common))
            ]
            return self.build(self.info.expression_type(node), items)
        return self.compare_scalar(operation, left, right, common.name)

    # Calls.

    # Selections: numpy-style indices with slices into a Tensor value or a TensorStorage (see language/slicing.py).
    # Each axis evaluates to a checked position, constant positions (a `range`), or a window `(start, length)`;
    # a window start is clamped into a Tensor value and checked against a storage.

    def selection_plan(self, node: ast.Subscript) -> list[AxisSelection] | None:
        """The plan of a subscript that selects more than one element, or None for an element or a non-tensor."""

        container = self.info.expression_type(node.value)
        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        extents = self.selection_extents(container)
        if extents is None or not (is_slicing(indices, len(extents)) or len(indices) > len(extents)):
            return None
        return plan_selection(node, indices, extents)

    @staticmethod
    def selection_extents(container: ConcreteType) -> list[int | None] | None:
        if container.kind == "tensor":
            return [int(extent) for extent in container.arguments[1:]]  # type: ignore[arg-type]
        if container.kind == "storage":
            return [extent if isinstance(extent, int) else None for extent in container.arguments[1]]  # type: ignore[union-attr]
        return None

    @staticmethod
    def selection_index_nodes(plan: list[AxisSelection]) -> list[ast.expr]:
        return [
            axis.node if isinstance(axis, AxisIndex) else axis.start for axis in plan if not isinstance(axis, AxisRange)
        ]

    def selection_axes(
        self, plan: list[AxisSelection], extents: list[str], clamp: bool, raw: list[tuple[str, bool]]
    ) -> list[str | range | tuple[str, int]]:
        raw_values = iter(raw)
        axes: list[str | range | tuple[str, int]] = []
        for axis, extent in zip(plan, extents, strict=True):
            if isinstance(axis, AxisRange):
                axes.append(range(axis.start, axis.start + axis.step * axis.length, axis.step))
                continue
            index, signed = next(raw_values)
            if signed:
                negative = self.value(f"icmp slt i64 {index}, 0")
                wrapped = self.value(f"add i64 {index}, {extent}")
                index = self.value(f"select i1 {negative}, i64 {wrapped}, i64 {index}")
            if isinstance(axis, AxisIndex):
                self.fail_if(self.value(f"icmp uge i64 {index}, {extent}"), HostStatus.INDEX_OUT_OF_RANGE)
                axes.append(index)
            elif clamp:
                last = self.value(f"sub i64 {extent}, {axis.length}")
                below = self.value(f"icmp slt i64 {index}, 0")
                index = self.value(f"select i1 {below}, i64 0, i64 {index}")
                above = self.value(f"icmp sgt i64 {index}, {last}")
                axes.append((self.value(f"select i1 {above}, i64 {last}, i64 {index}"), axis.length))
            else:
                end = self.value(f"add i64 {index}, {axis.length}")
                before = self.value(f"icmp slt i64 {index}, 0")
                after = self.value(f"icmp sgt i64 {end}, {extent}")
                self.fail_if(self.value(f"or i1 {before}, {after}"), HostStatus.INDEX_OUT_OF_RANGE)
                axes.append((index, axis.length))
        return axes

    def selection_raw(self, plan: list[AxisSelection]) -> list[tuple[str, bool]]:
        """The index and window start values, in source order, as i64 with their signedness."""

        raw = []
        for node in self.selection_index_nodes(plan):
            index_type = self.info.expression_type(node)
            raw.append(
                (
                    self.convert_scalar(self.expression(node), index_type.name, "i64"),
                    not index_type.name.startswith("u"),
                )
            )
        return raw

    def selection_offsets(self, axes: list[str | range | tuple[str, int]], extents: list[str]) -> list[str]:
        """The row-major element offsets of the selection, in the order of the selected Tensor's elements."""

        options: list[list[str]] = []
        for axis in axes:
            if isinstance(axis, range):
                options.append([str(position) for position in axis])
            elif isinstance(axis, tuple):
                start, length = axis
                options.append([start, *(self.value(f"add i64 {start}, {offset}") for offset in range(1, length))])
            else:
                options.append([axis])
        offsets = []
        for coordinate in itertools.product(*options):
            offset = "0"
            for position, extent in zip(coordinate, extents, strict=True):
                offset = self.value(f"add i64 {self.value(f'mul i64 {offset}, {extent}')}, {position}")
            offsets.append(offset)
        return offsets

    def gathered(self, result_type: ConcreteType, element: ConcreteType, pointers: list[str]) -> str:
        items = [self.load(element, pointer) for pointer in pointers]
        return self.build(result_type, items) if result_type.kind == "tensor" else items[0]

    def tensor_selection(self, node: ast.Subscript, plan: list[AxisSelection]) -> str:
        """`v[...]` with slices: a Tensor of the selected elements, or one element."""

        tensor_type = self.info.expression_type(node.value)
        memory = self.module.memory_type(tensor_type)
        pointer = self.spill(self.expression(node.value), tensor_type)
        extents = [str(extent) for extent in tensor_type.arguments[1:]]
        axes = self.selection_axes(plan, extents, True, self.selection_raw(plan))
        pointers = [
            self.value(f"getelementptr {memory}, ptr {pointer}, i64 0, i64 {offset}")
            for offset in self.selection_offsets(axes, extents)
        ]
        return self.gathered(self.info.expression_type(node), element_of(tensor_type), pointers)

    def storage_selection(self, node: ast.Subscript, plan: list[AxisSelection]) -> list[str]:
        """The element addresses `s[...]` with slices selects. Indices are evaluated before the record is read, as
        for an element."""

        storage_type = self.info.expression_type(node.value)
        raw = self.selection_raw(plan)
        record = self.storage_record(node.value)
        extents = [self.storage_extent(record, storage_type, axis) for axis in range(storage_rank(storage_type))]
        axes = self.selection_axes(plan, extents, False, raw)
        element = self.module.memory_type(element_of(storage_type))
        data = self.storage_data(record)
        return [
            self.value(f"getelementptr {element}, ptr {data}, i64 {offset}")
            for offset in self.selection_offsets(axes, extents)
        ]

    def scatter(
        self, pointers: list[str], element: ConcreteType, value: str, value_type: ConcreteType, add: bool = False
    ) -> None:
        """Stores a scalar into every selected element, or a Tensor of the selection's shape element by element."""

        if value_type.kind == "tensor":
            block_type = ConcreteType("tensor", "Tensor", (element, *value_type.arguments[1:]))
            block = self.spill(self.convert(value, value_type, block_type), block_type)
            memory = self.module.memory_type(block_type)
            sources = [
                self.load(element, self.value(f"getelementptr {memory}, ptr {block}, i64 0, i64 {index}"))
                for index in range(len(pointers))
            ]
        else:
            sources = [self.convert(value, value_type, element)] * len(pointers)
        for pointer, source in zip(pointers, sources, strict=True):
            if add:
                old = self.load(element, pointer)
                source = self.arithmetic(_BINARY[ast.Add], old, element, source, element, element)
            self.store(source, element, pointer)

    def tensor_update(self, node: ast.Call, tensor_node: ast.expr, indices: list[ast.expr], method: str) -> str:
        """`v.at[...].set(x)` or `.add(x)`: a copy of `v` with the selected elements replaced. The receiver, the
        indices and the value are evaluated in that order, as Python evaluates them."""

        tensor_type = self.info.expression_type(tensor_node)
        element = element_of(tensor_type)
        memory = self.module.memory_type(tensor_type)
        copy = self.spill(self.expression(tensor_node), tensor_type)
        assert isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Subscript)
        plan = plan_selection(node.func.value, indices, self.selection_extents(tensor_type) or [])
        extents = [str(extent) for extent in tensor_type.arguments[1:]]
        axes = self.selection_axes(plan, extents, True, self.selection_raw(plan))
        pointers = [
            self.value(f"getelementptr {memory}, ptr {copy}, i64 0, i64 {offset}")
            for offset in self.selection_offsets(axes, extents)
        ]
        value = self.expression(node.args[0])
        self.scatter(pointers, element, value, self.info.expression_type(node.args[0]), add=method == "add")
        return self.load(tensor_type, copy)

    def struct_replace(self, node: ast.Call, struct_type: ConcreteType) -> str:
        """`replace(p, f=x, ...)`: `p` with the named fields changed, evaluated in source order."""

        struct = self.expression(node.args[0])
        fields = self.program.structs[struct_type.name].fields
        changes = {keyword.arg: self.typed(keyword.value, dict(fields)[keyword.arg]) for keyword in node.keywords}
        return self.build(
            struct_type,
            [
                changes[name] if name in changes else self.extract(struct, struct_type, index)
                for index, (name, _) in enumerate(fields)
            ],
        )

    def call(self, node: ast.Call, result_type: ConcreteType) -> str:
        name = _call_name(node)
        program = self.program
        if (update := tensor_update_parts(node)) is not None:
            return self.tensor_update(node, *update)
        if name == "replace" and name not in program.functions and result_type.kind == "struct":
            return self.struct_replace(node, result_type)
        if isinstance(node.func, ast.Attribute) and id(node.func.value) in self.info.expressions:
            receiver = self.info.expression_type(node.func.value).kind
            if receiver == "list":
                return self.list_method(node)
            if receiver == "dict":
                return self.dict_method(node)
            if receiver == "storage":
                return self.storage_method(node)
            if receiver == "str":
                return self.str_scalar_method(node)
        if name == "len" and isinstance(node.func, ast.Name):
            if (const := self.const_table_of(node.args[0])) is not None and const.value_type.kind in {"list", "dict"}:
                return str(len(const.value))
            measured = self.info.expression_type(node.args[0])
            if measured.kind == "str":
                size = self.str_length(node.args[0])
            elif measured.kind == "storage":
                size = self.storage_extent(self.storage_record(node.args[0]), measured, 0)
            else:
                # A list's and a dict's size are both their record's second i64.
                size = self.list_size(self.container(node.args[0]))
            return self.value(f"trunc i64 {size} to i32")
        if name in program.externs:
            return self.extern_call(program.externs[name], node)
        if name in program.functions:
            return self.function_call(program.functions[name], node)
        if name in program.structs:
            fields = program.structs[name].fields
            # Positional values, then keywords, evaluate in source order, as Python does.
            values = {
                field_name: self.typed(argument, field)
                for argument, (field_name, field) in zip(node.args, fields, strict=False)
            }
            types = dict(fields)
            for keyword in node.keywords:
                assert keyword.arg is not None
                values[keyword.arg] = self.typed(keyword.value, types[keyword.arg])
            return self.build(result_type, [values[field_name] for field_name, _ in fields])
        if name in program.handles:
            return "0"
        if name in _CAST_NAMES:
            return self.typed(node.args[0], result_type)
        if name in {"tensor.zeros", "tensor.full", "tensor.eye"}:
            return self.tensor_constructor(name, node, result_type)
        if name in {"Vector", "Matrix", "Tensor"}:
            return self.aggregate(node, result_type)
        if name == "Tuple":
            return self.build(
                result_type,
                [
                    self.typed(item, item_type)
                    for item, item_type in zip(node.args, self.member_types(result_type), strict=True)
                ],
            )
        return self.intrinsic(name, node, result_type)

    def function_call(self, callee: HostFunctionInfo, node: ast.Call, out: str | None = None) -> str:
        """Calls a Host function. A class result is built in `out`, which holds no instance; a new instance passed
        as an argument lives in a temporary, released after the call."""

        arguments = []
        temporaries = []
        for position, (argument, (_, parameter)) in enumerate(zip(node.args, callee.parameters, strict=True)):
            if parameter.kind == "str":
                data, size = self.stable_str_operand(argument, node.args[position + 1 :])
                view = self.alloca("{ ptr, i64 }")
                self.instruction(f"store ptr {data}, ptr {view}")
                size_pointer = self.value(f"getelementptr inbounds {{ ptr, i64 }}, ptr {view}, i32 0, i32 1")
                self.instruction(f"store i64 {size}, ptr {size_pointer}")
                arguments.append(f"ptr {view}")
                continue
            if self.program.is_place(parameter):
                if self.info.expression_type(argument) != parameter or self.creates(argument):
                    address = self.instance(argument, parameter)
                    temporaries.append((address, parameter))
                else:
                    address = self.place_address(argument)
                assert address is not None, "the Host validator admits only places and new instances as instances"
                arguments.append(f"ptr {address}")
                continue
            if parameter.kind in {"list", "dict"}:
                arguments.append(f"ptr {self.container(argument)}")
                continue
            if self.module.is_owned_value(parameter):
                tmp = self.owned_record(parameter)
                self.store_owned_value(tmp, argument, parameter)
                arguments.append(f"ptr {tmp}")
                continue
            value = self.typed(argument, parameter)
            if parameter.kind in {"scalar", "handle", "enum"} or _is_niche_opt(parameter):
                arguments.append(f"{self.module.register_type(parameter)} {value}")
            else:
                arguments.append(f"ptr {self.spill(value, parameter)}")
        out_result = callee.result is not None and (
            self.program.is_place(callee.result)
            or callee.result.kind in {"str", "list", "dict"}
            or self.module.is_owned_value(callee.result)
        )
        assert (out is not None) == out_result, "a class or str result is built where the caller says"
        if callee.result is not None:
            if out is None:
                out = self.alloca(self.module.memory_type(callee.result))
            arguments.append(f"ptr {out}")
        callee_name = self.module.function_name(self.program, callee.symbol)
        status = self.value(f"call i32 {callee_name}({', '.join(arguments)})")
        self.propagate(status)
        for address, parameter in temporaries:
            self.release(address, parameter)
        if out is None or callee.result is None or out_result:
            return "poison"
        return self.load(callee.result, out)

    def extern_call(self, extern: HostExtern, node: ast.Call, received: str | None = None) -> str:
        """Calls `extern`; one returning a str, list or dict fills `received`, an empty record of its
        `transfer_record` type."""

        module = self.module
        module.declare_extern(extern)
        lowerings = [item for item in module.extern_parameters(extern) if item[0] != "type"]
        arguments: list[str] = []
        # Instances the call moves into the callee, which takes their bytes whatever its status.
        moved: list[tuple[str, ConcreteType]] = []
        for position, (argument, (_, parameter), (lowering, text)) in enumerate(
            zip(node.args, extern.parameters, lowerings, strict=False)
        ):
            if self.program.is_place(parameter):
                address = self.instance(argument, parameter)
                moved.append((address, parameter))
                arguments.append(f"ptr {address}")
                continue
            if parameter.kind in TRANSFERRED_KINDS:
                if parameter.kind == "str":
                    data, size = self.stable_str_operand(argument, node.args[position + 1 :])
                elif parameter.kind == "dict":
                    data, size = self.dict_span(argument)
                else:
                    record = self.container(argument)
                    data, size = self.list_data(record), self.list_size(record)
                if lowering == "str_pair":
                    arguments.append(f"ptr {data}, i64 {size}")
                elif lowering == "str_array":
                    address = self.value(f"ptrtoint ptr {data} to i64")
                    first = self.value(f"insertvalue [2 x i64] poison, i64 {address}, 0")
                    arguments.append(f"[2 x i64] {self.value(f'insertvalue [2 x i64] {first}, i64 {size}, 1')}")
                else:
                    slot = self.alloca("{ ptr, i64 }")
                    pair = self.value(f"insertvalue {{ ptr, i64 }} poison, ptr {data}, 0")
                    pair = self.value(f"insertvalue {{ ptr, i64 }} {pair}, i64 {size}, 1")
                    self.instruction(f"store {{ ptr, i64 }} {pair}, ptr {slot}")
                    arguments.append(f"{text} {slot}")
                continue
            value = self.typed(argument, parameter)
            if lowering == "value":
                arguments.append(f"{text} {value}")
            else:
                arguments.append(f"ptr {self.spill(value, parameter)}")
        if extern.type_argument is not None:
            index, bound = extern.type_argument
            arguments.insert(index, f"ptr {type_descriptor(ConcreteType('struct', bound))}")
        if extern.abi == ExternAbi.STATUS:
            out = None
            if extern.result is not None and extern.result.kind in TRANSFERRED_KINDS:
                assert received is not None, "the Host validator admits these results only as assigned values"
                out = received
                arguments.append(f"ptr {out}, ptr {self.transfer_allocator()}")
            elif extern.result is not None:
                out = self.alloca(module.memory_type(extern.result))
                arguments.append(f"ptr {out}")
            status = self.value(f'call i32 @"{extern.symbol}"({", ".join(arguments)})')
            self.forget(moved)
            # On failure `received` is the function's own record, which its exit releases.
            self.propagate(status)
            if out is None or extern.result is None or out is received:
                return "poison"
            return self.load(extern.result, out)
        if extern.result is None:
            self.instruction(f'call void @"{extern.symbol}"({", ".join(arguments)})')
            self.forget(moved)
            return "poison"
        result_type = module.register_type(extern.result)
        attribute = "zeroext " if result_type == "i1" else ""
        result = self.value(f'call {attribute}{result_type} @"{extern.symbol}"({", ".join(arguments)})')
        self.forget(moved)
        return result

    def forget(self, moved: list[tuple[str, ConcreteType]]) -> None:
        """Zeroes instances a callee took, so the exits releasing their memory release nothing."""

        if not moved:
            return
        self.module.declare("llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)")
        for address, value_type in moved:
            size = self.size_of(value_type)
            self.instruction(f"call void @llvm.memset.p0.i64(ptr {address}, i8 0, i64 {size}, i1 false)")

    def aggregate(self, node: ast.Call, result_type: ConcreteType) -> str:
        element = element_of(result_type)
        rank = len(result_type.arguments) - 1
        items: list[str] = []

        def flatten(literal: ast.expr, depth: int) -> None:
            if depth < rank and isinstance(literal, (ast.List, ast.Tuple)):
                for item in literal.elts:
                    flatten(item, depth + 1)
                return
            item_type = self.info.expression_type(literal)
            if item_type.kind == "tensor" and item_type != element:
                target = ConcreteType("tensor", "Tensor", (element, *item_type.arguments[1:]))
                value = self.typed(literal, target)
                items.extend(self.extract(value, target, index) for index in range(tensor_count(target)))
            else:
                items.append(self.typed(literal, element))

        flatten(node.args[0], 0)
        if len(items) == 1 and tensor_count(result_type) != 1:
            items = items * tensor_count(result_type)
        return self.build(result_type, items)

    def intrinsic(self, name: str, node: ast.Call, result_type: ConcreteType) -> str:
        info = self.info
        arguments = list(node.args)
        if isinstance(node.func, ast.Attribute) and name in {"norm", "normalize"} and not arguments:
            arguments = [node.func.value]
        if name in {"any", "all"}:
            value_type = info.expression_type(arguments[0])
            value = self.typed(arguments[0], value_type)
            if value_type.kind != "tensor":
                return value
            combined = self.extract(value, value_type, 0)
            for index in range(1, tensor_count(value_type)):
                item = self.extract(value, value_type, index)
                combined = self.value(f"{'or' if name == 'any' else 'and'} i1 {combined}, {item}")
            return combined
        if name == "select":
            condition_type = info.expression_type(arguments[0])
            condition = self.typed(arguments[0], condition_type)
            true_value, false_value = (self.typed(argument, result_type) for argument in arguments[1:])
            llvm_type = _LLVM_SCALARS[element_of(result_type).name]
            if result_type.kind != "tensor":
                return self.value(f"select i1 {condition}, {llvm_type} {true_value}, {llvm_type} {false_value}")
            items = []
            for index in range(tensor_count(result_type)):
                picked = (
                    self.extract(condition, condition_type, index) if condition_type.kind == "tensor" else condition
                )
                when_true = self.extract(true_value, result_type, index)
                when_false = self.extract(false_value, result_type, index)
                items.append(self.value(f"select i1 {picked}, {llvm_type} {when_true}, {llvm_type} {when_false}"))
            return self.build(result_type, items)
        if name == "matmul":
            return self.matmul_values(arguments[0], arguments[1], result_type)
        if name in {"dot", "norm", "normalize", "cross", "reflect"}:
            vector_type = info.expression_type(arguments[0])
            if len(arguments) == 2:
                vector_type = _common_tensor(vector_type, info.expression_type(arguments[1]))
            vectors = [self.typed(argument, vector_type) for argument in arguments]
            scalar = element_of(vector_type).name
            count = tensor_count(vector_type)
            components = [[self.extract(vector, vector_type, index) for index in range(count)] for vector in vectors]

            def multiply(a: str, b: str) -> str:
                return self.binary_scalar("mul", a, b, scalar)

            def subtract(a: str, b: str) -> str:
                return self.binary_scalar("sub", a, b, scalar)

            if name == "cross":
                (a0, a1, a2), (b0, b1, b2) = components
                return self.build(
                    vector_type,
                    [
                        subtract(multiply(a1, b2), multiply(a2, b1)),
                        subtract(multiply(a2, b0), multiply(a0, b2)),
                        subtract(multiply(a0, b1), multiply(a1, b0)),
                    ],
                )
            left = components[0]
            right = components[1] if name in {"dot", "reflect"} else components[0]
            total = multiply(left[0], right[0])
            for a, b in zip(left[1:], right[1:], strict=True):
                total = self.binary_scalar("add", total, multiply(a, b), scalar)
            if name == "dot":
                return total
            if name == "reflect":
                two = _float_literal(2.0, scalar)
                scale = multiply(two, total)
                return self.build(
                    vector_type,
                    [subtract(d_item, multiply(scale, n_item)) for d_item, n_item in zip(left, right, strict=True)],
                )
            length = self.unary_scalar("sqrt", total, scalar)
            if name == "norm":
                return length
            return self.build(vector_type, [self.binary_scalar("div", item, length, scalar) for item in left])
        if name in {"isnan", "isfinite"}:
            value_type = info.expression_type(arguments[0])
            value = self.typed(arguments[0], value_type)
            scalar = element_of(value_type).name
            if value_type.kind != "tensor":
                return self.classify(name, value, scalar)
            items = [
                self.classify(name, self.extract(value, value_type, index), scalar)
                for index in range(tensor_count(value_type))
            ]
            return self.build(result_type, items)
        values = [self.typed(argument, result_type) for argument in arguments]
        if name in _UNARY_FLOAT or name in {"abs", "sign"}:
            return self.elementwise(result_type, values, lambda value, scalar: self.unary_scalar(name, value, scalar))
        if name == "fma":
            return self.elementwise(
                result_type,
                values,
                lambda a, b, c, scalar: self.value(
                    f"call {_LLVM_SCALARS[scalar]} {self.module.intrinsic('fma', _LLVM_SCALARS[scalar], 3)}"
                    f"({_LLVM_SCALARS[scalar]} {a}, {_LLVM_SCALARS[scalar]} {b}, {_LLVM_SCALARS[scalar]} {c})"
                ),
            )
        if name in {"min", "max", "pow", "atan2"}:
            return self.elementwise(
                result_type, values, lambda left, right, scalar: self.binary_intrinsic(name, left, right, scalar)
            )
        if name == "clamp":
            return self.elementwise(
                result_type,
                values,
                lambda value, low, high, scalar: self.binary_intrinsic(
                    "min", self.binary_intrinsic("max", value, low, scalar), high, scalar
                ),
            )
        raise TypeError(f"Host code cannot call '{name}'")

    def classify(self, name: str, value: str, scalar: str) -> str:
        """isnan or isfinite of one float."""

        llvm_type = _LLVM_SCALARS[scalar]
        if name == "isnan":
            return self.value(f"fcmp uno {llvm_type} {value}, {value}")
        magnitude = self.value(f"call {llvm_type} {self.module.intrinsic('fabs', llvm_type)}({llvm_type} {value})")
        return self.value(f"fcmp one {llvm_type} {magnitude}, 0x7FF0000000000000")

    def tensor_constructor(self, name: str, node: ast.Call, result_type: ConcreteType) -> str:
        """`vd.tensor.zeros(T, shape)`, `vd.tensor.full(T, shape, value)`, or `vd.tensor.eye(T, n)`."""

        if name == "tensor.zeros":
            return "zeroinitializer"
        elem = element_of(result_type)
        if name == "tensor.full":
            fill = self.typed(node.args[2], elem)
            return self.build(result_type, [fill] * tensor_count(result_type))
        # tensor.eye(T, n)
        size = int(result_type.arguments[1])  # type: ignore[arg-type]
        if elem.name == "bool":
            zero, one = "false", "true"
        elif _is_float(elem.name):
            zero, one = _float_literal(0.0, elem.name), _float_literal(1.0, elem.name)
        else:
            zero, one = "0", "1"
        items = [one if row == col else zero for row in range(size) for col in range(size)]
        return self.build(result_type, items)

    def matmul_values(self, left_node: ast.expr, right_node: ast.expr, result_type: ConcreteType) -> str:
        """Matrix/vector multiplication (`matmul(a, b)` or `a @ b`), matching GPU `lowering.py` and numpy semantics."""

        info = self.info
        left_type = info.expression_type(left_node)
        right_type = info.expression_type(right_node)
        scalar_type = element_of(result_type) if result_type.kind == "tensor" else result_type
        scalar = scalar_type.name
        left_target = ConcreteType("tensor", "Tensor", (scalar_type, *left_type.arguments[1:]))
        right_target = ConcreteType("tensor", "Tensor", (scalar_type, *right_type.arguments[1:]))
        left_val = self.typed(left_node, left_target)
        right_val = self.typed(right_node, right_target)
        l_items = [self.extract(left_val, left_target, idx) for idx in range(tensor_count(left_target))]
        r_items = [self.extract(right_val, right_target, idx) for idx in range(tensor_count(right_target))]
        l_shape = tuple(int(dim) for dim in left_type.arguments[1:])  # type: ignore[arg-type]
        r_shape = tuple(int(dim) for dim in right_type.arguments[1:])  # type: ignore[arg-type]
        l_eff = (1, l_shape[0]) if len(l_shape) == 1 else l_shape
        r_eff = (r_shape[0], 1) if len(r_shape) == 1 else r_shape
        l_batch, r_batch = l_eff[:-2], r_eff[:-2]
        max_batch = max(len(l_batch), len(r_batch))
        l_bpad = (1,) * (max_batch - len(l_batch)) + l_batch
        r_bpad = (1,) * (max_batch - len(r_batch)) + r_batch
        out_batch = tuple(max(a, b) for a, b in zip(l_bpad, r_bpad, strict=True))
        m_dim, k_dim, n_dim = l_eff[-2], l_eff[-1], r_eff[-1]

        def strides(shape: tuple[int, ...]) -> tuple[int, ...]:
            out: list[int] = [1] * len(shape)
            acc = 1
            for i in range(len(shape) - 1, -1, -1):
                out[i] = acc
                acc *= shape[i]
            return tuple(out)

        l_strides = strides(l_bpad + (m_dim, k_dim))
        r_strides = strides(r_bpad + (k_dim, n_dim))

        from itertools import product

        out_items: list[str] = []
        batch_ranges = [range(d) for d in out_batch]
        for b_idx in product(*batch_ranges) if batch_ranges else [()]:
            l_base = sum((i if d > 1 else 0) * s for i, d, s in zip(b_idx, l_bpad, l_strides[:-2], strict=True))
            r_base = sum((i if d > 1 else 0) * s for i, d, s in zip(b_idx, r_bpad, r_strides[:-2], strict=True))
            for m in range(m_dim):
                for n in range(n_dim):
                    acc = self.binary_scalar(
                        "mul",
                        l_items[l_base + m * l_strides[-2]],
                        r_items[r_base + n * r_strides[-1]],
                        scalar,
                    )
                    for k in range(1, k_dim):
                        prod = self.binary_scalar(
                            "mul",
                            l_items[l_base + m * l_strides[-2] + k * l_strides[-1]],
                            r_items[r_base + k * r_strides[-2] + n * r_strides[-1]],
                            scalar,
                        )
                        acc = self.binary_scalar("add", acc, prod, scalar)
                    out_items.append(acc)
        if result_type.kind != "tensor":
            return out_items[0]
        return self.build(result_type, out_items)

    def sign_scalar(self, value: str, scalar: str) -> str:
        """numpy's sign: 1, -1 or 0, with NaN kept."""

        llvm_type = _LLVM_SCALARS[scalar]
        if _is_float(scalar):
            positive = self.value(f"fcmp ogt {llvm_type} {value}, 0.0")
            negative = self.value(f"fcmp olt {llvm_type} {value}, 0.0")
            unordered = self.value(f"fcmp uno {llvm_type} {value}, {value}")
            rest = self.value(f"select i1 {unordered}, {llvm_type} {value}, {llvm_type} 0.0")
            rest = self.value(f"select i1 {negative}, {llvm_type} -1.0, {llvm_type} {rest}")
            return self.value(f"select i1 {positive}, {llvm_type} 1.0, {llvm_type} {rest}")
        if scalar.startswith("u"):
            positive = self.value(f"icmp ugt {llvm_type} {value}, 0")
            return self.value(f"select i1 {positive}, {llvm_type} 1, {llvm_type} 0")
        positive = self.value(f"icmp sgt {llvm_type} {value}, 0")
        negative = self.value(f"icmp slt {llvm_type} {value}, 0")
        rest = self.value(f"select i1 {negative}, {llvm_type} -1, {llvm_type} 0")
        return self.value(f"select i1 {positive}, {llvm_type} 1, {llvm_type} {rest}")

    def unary_scalar(self, name: str, value: str, scalar: str) -> str:
        llvm_type = _LLVM_SCALARS[scalar]
        if name == "sign":
            return self.sign_scalar(value, scalar)
        if name == "rsqrt" and _is_float(scalar):
            root = self.unary_scalar("sqrt", value, scalar)
            return self.value(f"fdiv {llvm_type} 1.0, {root}")
        if not _is_float(scalar):
            if name != "abs":
                raise ValueError(f"{name} requires floating-point operands")
            # `i1 false`: abs(MIN) wraps to MIN instead of being poison.
            self.module.declare(f"llvm.abs.{llvm_type}", f"declare {llvm_type} @llvm.abs.{llvm_type}({llvm_type}, i1)")
            return self.value(f"call {llvm_type} @llvm.abs.{llvm_type}({llvm_type} {value}, i1 false)")
        if name == "abs":
            function = self.module.intrinsic("fabs", llvm_type)
        elif name in _LIBM:
            function = self.libm(name, llvm_type, 1)
        else:
            function = self.module.intrinsic(_UNARY_INTRINSICS[name], llvm_type)
        return self.value(f"call {llvm_type} {function}({llvm_type} {value})")

    def libm(self, name: str, llvm_type: str, arity: int) -> str:
        symbol = _LIBM[name][0 if llvm_type == "float" else 1]
        operands = ", ".join([llvm_type] * arity)
        self.module.declare(symbol, f"declare {llvm_type} @{symbol}({operands})")
        return f"@{symbol}"

    def binary_intrinsic(self, name: str, left: str, right: str, scalar: str) -> str:
        llvm_type = _LLVM_SCALARS[scalar]
        if name in {"min", "max"}:
            picked = self.compare_scalar("lt" if name == "min" else "gt", left, right, scalar)
            return self.value(f"select i1 {picked}, {llvm_type} {left}, {llvm_type} {right}")
        if name == "pow":
            function = self.module.intrinsic("pow", llvm_type, 2)
        else:
            function = self.libm(name, llvm_type, 2)
        return self.value(f"call {llvm_type} {function}({llvm_type} {left}, {llvm_type} {right})")


def _const_int_slice(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    raise TypeError(f"tuple index must be an integer literal, got {type(node).__name__}")


def _program_owns_value(value_type: ConcreteType, program: HostProgram) -> bool:
    if value_type.kind == "optional":
        inner = element_of(value_type)
        return inner.kind in OWNED_KINDS or _program_owns_value(inner, program)
    if value_type.kind == "variant":
        hv = program.variants.get(value_type.name)
        if hv is None:
            return False
        return any(arm.type.kind in OWNED_KINDS or _program_owns_value(arm.type, program) for arm in hv.arms)
    if value_type.kind == "struct":
        hs = program.structs.get(value_type.name)
        if hs is None:
            return False
        return any(ft.kind in OWNED_KINDS or _program_owns_value(ft, program) for _, ft in hs.fields)
    return False


def _owns_records(info: HostFunctionInfo, program: HostProgram) -> bool:
    """Whether a function needs records of its own: a str, storage, list or dict local, an instance an owned local
    or a temporary holds, or a str expression other than a literal, which an f-string or + builds into, or which a
    field is copied into before a call could change it."""

    if any(
        value_type.kind in _OWNED_LOCAL_KINDS or _program_owns_value(value_type, program)
        for value_type in info.local_types.values()
    ):
        return True
    if info.result is not None and _program_owns_value(info.result, program):
        return True
    if any(_program_owns_value(t, program) for _, t in info.parameters):
        return True
    if "owned" in info.class_locals.values():
        return True

    def owns(node: ast.AST) -> bool:
        if isinstance(node, (ast.List, ast.ListComp, ast.Dict)):
            return True
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            return True
        # The span of a dict passed to an extern is laid out in a list of the function's own.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in program.externs:
            if any(parameter.kind == "dict" for _, parameter in program.externs[node.func.id].parameters):
                return True
        if isinstance(node, ast.Call):
            callee_name = _call_name(node)
            if callee_name in program.functions and any(
                _program_owns_value(pt, program) for _, pt in program.functions[callee_name].parameters
            ):
                return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and id(node.func.value) in info.expressions
            and info.expression_type(node.func.value).kind == "list"
            and (
                element_of(info.expression_type(node.func.value)).kind == "str"
                or _program_owns_value(element_of(info.expression_type(node.func.value)), program)
            )
        ):
            return True
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Attribute)
            and id(node.targets[0].value) in info.expressions
        ):
            base_t = info.expression_type(node.targets[0].value)
            if base_t.kind == "struct" and base_t.name in program.structs:
                ft = dict(program.structs[base_t.name].fields).get(node.targets[0].attr)
                if ft is not None and _program_owns_value(ft, program):
                    return True
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and id(node.targets[0].value) in info.expressions
        ):
            base_t = info.expression_type(node.targets[0].value)
            if base_t.kind in {"list", "dict"} and (
                element_of(base_t).kind == "str" or _program_owns_value(element_of(base_t), program)
            ):
                return True
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and id(node.value) in info.expressions
            and (
                info.expression_type(node.value).kind == "str"
                or _program_owns_value(info.expression_type(node.value), program)
            )
        ):
            return True
        if id(node) not in info.expressions:
            return False
        value_type = info.expression_type(node)  # type: ignore[arg-type]
        if value_type.kind == "str":
            return not isinstance(node, ast.Constant)
        if _program_owns_value(value_type, program):
            return True
        # A container copy and an extern's container result are built in records of the function's own.
        if isinstance(node, ast.Call) and value_type.kind in {"list", "dict"}:
            return True
        return isinstance(node, ast.Call) and program.is_place(value_type)

    return any(owns(node) for node in reached_nodes(info.source.body))


def _common_tensor(left: ConcreteType, right: ConcreteType) -> ConcreteType:
    if left == right:
        return left
    common = common_type(left, right)
    if not isinstance(common, ConcreteType):
        raise TypeError(f"no common type for {left.spelling} and {right.spelling}")
    return common


def emit_llvm(
    programs: list[HostProgram],
    abi: TargetAbi,
    prefix: str,
    asset_id: str | None = None,
    module_name: str | None = None,
) -> str:
    module = ModuleEmitter(abi, prefix, asset_id, module_name)
    for program in programs:
        module.add_program(program)
    return module.text()


__all__ = ["ModuleEmitter", "TargetAbi", "emit_llvm", "StructFields"]
