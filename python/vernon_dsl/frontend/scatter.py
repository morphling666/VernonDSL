"""`scatter(storage, index, value)` statements, rewritten to the indexed store they are before type inference."""

from __future__ import annotations

import ast
from collections.abc import Callable

from ..diagnostics import CompileError
from ..language.ast_utils import call_name

DISTINCT_ATTRIBUTE = "vernon_distinct"


def _is_scatter(call: ast.Call, shadowed: bool) -> bool:
    return not shadowed and call_name(call.func) == "scatter"


def is_distinct_store(target: ast.AST) -> bool:
    return bool(getattr(target, DISTINCT_ATTRIBUTE, False))


def rewrite_scatters(module: ast.Module, error: Callable[[ast.AST, str], CompileError]) -> ast.Module:
    """Each `scatter(out, index, value)` statement becomes `out[index] = value` with the subscript marked distinct,
    so inference, storage effects and autodiff see the ordinary store; only its emission differs."""
    shadowed = any(isinstance(node, ast.FunctionDef) and node.name == "scatter" for node in module.body)

    class Rewriter(ast.NodeTransformer):
        def visit_Expr(self, node: ast.Expr) -> ast.AST:
            call = node.value
            if not isinstance(call, ast.Call) or not _is_scatter(call, shadowed):
                return self.generic_visit(node)
            if len(call.args) != 3 or call.keywords:
                raise error(call, "scatter requires storage, index, and value")
            storage, index, value = call.args
            if not isinstance(storage, (ast.Name, ast.Attribute)):
                raise error(storage, "scatter requires a TensorView name or params field")
            target = ast.Subscript(value=storage, slice=index, ctx=ast.Store())
            setattr(target, DISTINCT_ATTRIBUTE, True)
            assignment = ast.Assign(targets=[target], value=value)
            ast.copy_location(target, call)
            ast.copy_location(assignment, node)
            return assignment

        def visit_Call(self, node: ast.Call) -> ast.AST:
            if _is_scatter(node, shadowed):
                raise error(node, "scatter is a statement and has no value")
            return self.generic_visit(node)

    return Rewriter().visit(module)
