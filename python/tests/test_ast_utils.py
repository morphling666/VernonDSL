from __future__ import annotations

import ast
import copy
import unittest
from dataclasses import dataclass, field

from vernon_dsl.language.ast_utils import clone_tree, detach_shared_nodes


@dataclass
class _Fact:
    name: str
    values: list[int] = field(default_factory=list)


class _CopyHooks:
    def __deepcopy__(self, memo: dict[int, object]) -> _CopyHooks:
        copied = type(self).__new__(type(self))
        copied.__dict__.update(copy.deepcopy(self.__dict__, memo))
        copied.copied_by_hook = True
        return copied


@dataclass
class _HookedFact(_CopyHooks):
    name: str


class CloneTreeTest(unittest.TestCase):
    def test_a_shared_node_stays_shared_in_the_copy(self) -> None:
        tree = ast.parse("x + 1")
        shared = tree.body[0].value.left
        tree.body.append(ast.Expr(shared))
        tree._vernon_fact = _Fact("tree", [1, 2])

        copied = clone_tree(tree)

        self.assertIsNot(copied, tree)
        self.assertIs(copied.body[0].value.left, copied.body[1].value)
        self.assertIsNot(copied.body[1].value, shared)
        self.assertIs(copied.body[0].value.left.ctx, shared.ctx)
        self.assertEqual(copied._vernon_fact, tree._vernon_fact)
        self.assertIsNot(copied._vernon_fact.values, tree._vernon_fact.values)

    def test_a_dataclass_with_inherited_copy_hooks_copies_through_them(self) -> None:
        copied = clone_tree([_HookedFact("hooked")])
        self.assertEqual(copied[0].name, "hooked")
        self.assertTrue(copied[0].copied_by_hook)

    def test_detaching_copies_a_node_reached_twice(self) -> None:
        tree = ast.parse("x + 1")
        shared = tree.body[0].value.left
        tree.body.append(ast.Expr(shared))

        detach_shared_nodes(tree)

        self.assertIsNot(tree.body[1].value, tree.body[0].value.left)
        self.assertEqual(ast.dump(tree.body[1].value), ast.dump(shared))


if __name__ == "__main__":
    unittest.main()
