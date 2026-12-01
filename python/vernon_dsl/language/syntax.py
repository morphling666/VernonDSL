import re

from .stage_registry import ENTRY_DECORATORS

# Host functions run on the CPU host, never as a shader stage; externs declare C functions Host code calls.
HOST_FUNCTION_DECORATORS = frozenset({"host", "extern"})
FUNCTION_DECORATORS = ENTRY_DECORATORS | {"func"} | HOST_FUNCTION_DECORATORS


def library_symbol(library: tuple[str, int], function: str) -> str:
    """The C symbol `vd.library(name, version)` gives an extern declared without `symbol=`."""

    return f"{library[0]}_v{library[1]}_{function}"


def snake_case(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def handle_method_name(handle: str, method: str) -> str:
    """The C name of an extern declared in `@handle` class `handle`'s body, as `World.destroy` is `world_destroy`."""

    return f"{snake_case(handle)}_{method}"


# Each device Tensor Value constructor's argument count and spelling.
VALUE_CONSTRUCTORS: dict[str, tuple[int, str]] = {
    "tensor.zeros": (2, "tensor.zeros(T, shape)"),
    "tensor.full": (3, "tensor.full(T, shape, value)"),
    "tensor.eye": (2, "tensor.eye(T, n)"),
}
# The host and Module TensorStorage allocations.
STORAGE_CREATIONS = frozenset(
    {"storage.zeros", "storage.empty", "storage.zeros_like", "storage.empty_like", "storage.from_values"}
)

INTRINSIC_METHODS = frozenset(
    {
        "norm",
        "normalize",
    }
)
GENERATED_BUILTINS = frozenset(
    {
        "fragment_coord",
        "front_facing",
        "instance_id",
        "resolution",
        "vertex_id",
    }
)
