"""Keep direct imports and st.nn on the same native classes and signatures."""

import ast
from pathlib import Path
from typing import TYPE_CHECKING
import unittest

import spiraltorch as st
from spiraltorch.nn import (
    ProjectedQueryMixture,
    QueryGeometryAdamW,
    QueryGeometryContext,
    QueryGeometryLoss,
    QueryGeometryRouter,
)

if TYPE_CHECKING:
    from typing import assert_type

    def _query_consumer(base: st.NativeCausalLm) -> None:
        gate = base.query_geometry(
            0, [0.0, 0.1], curvature=-1.0, radius=0.8, raw_gain=0.0, decay=0.5
        )
        assert_type(gate, QueryGeometryRouter)
        assert_type(gate.prefill([1]), QueryGeometryContext)
        loss = gate.qkv_loss_gradients([1, 2], [1, 2])
        assert_type(loss, QueryGeometryLoss)
        opt = gate.adamw(0.9, 0.999, 1e-5)
        assert_type(opt, QueryGeometryAdamW)
        advanced = opt.step(loss, 0.1, 0.1, 0.0, 0.0)
        assert_type(advanced.router(), QueryGeometryRouter)
        # Catch a missing stub silently turning the imported type into Any.
        opt.step(gate, 0.1, 0.1, 0.0, 0.0)  # type: ignore[arg-type]


class TestNnDirectImports(unittest.TestCase):
    def test_query_types_are_native_aliases(self):
        for cls in (
            ProjectedQueryMixture,
            QueryGeometryRouter,
            QueryGeometryContext,
            QueryGeometryLoss,
            QueryGeometryAdamW,
        ):
            self.assertIs(cls, getattr(st.nn, cls.__name__))

    def test_direct_stub_reuses_facade_types(self):
        package = Path(__file__).resolve().parents[1] / "spiraltorch"
        root = ast.parse((package / "__init__.pyi").read_text(encoding="utf-8"))
        facade = next(
            n
            for n in root.body
            if isinstance(n, ast.ClassDef) and n.name == "_NnModule"
        )
        direct = ast.parse((package / "nn.pyi").read_text(encoding="utf-8"))
        names = {
            node.targets[0].id: node.value
            for node in direct.body
            if isinstance(node, ast.Assign)
        }
        for item in facade.body:
            if isinstance(item, ast.FunctionDef):
                name = item.name
            elif isinstance(item, ast.AnnAssign):
                name = item.target.id
                if isinstance(item.annotation, ast.Subscript):
                    ref = item.annotation.slice
                    if not isinstance(ref, ast.Name):  # Python 3.8 wraps the index
                        ref = ref.value
                    self.assertEqual(names[name].value.id, "_st")
                    self.assertEqual(names[name].attr, ref.id)
                    continue
            else:
                continue
            self.assertEqual(names[name].value.value.id, "_st")
            self.assertEqual(names[name].value.attr, "_NnModule")
            self.assertEqual(names[name].attr, name)


if __name__ == "__main__":
    unittest.main()
