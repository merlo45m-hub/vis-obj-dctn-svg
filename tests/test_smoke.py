import asyncio
import pathlib
import py_compile
import unittest

from orchestrator.tools import Tool, ToolRegistry


class ToolRegistrySmokeTest(unittest.TestCase):
    def _registry(self, fn, required=("x",)):
        registry = ToolRegistry()
        registry.register(Tool(name="t", description="test", function=fn,
                               parameters={"type": "object",
                                           "properties": {"x": {"type": "number"}},
                                           "required": list(required)}))
        return registry

    def test_async_tool(self):
        seen = {}
        async def echo(**kwargs):
            seen.update(kwargs)
            return {"ok": True}
        result = asyncio.run(self._registry(echo).execute("t", {"x": 2}))
        self.assertTrue(result.success)
        self.assertEqual(result.data, {"ok": True})
        self.assertEqual(seen, {"x": 2})
    def test_missing_required(self):
        async def echo(**kwargs):
            return {"ok": True}
        result = asyncio.run(self._registry(echo).execute("t", {}))
        self.assertFalse(result.success)
        self.assertIn("Missing required parameter: x", result.error)

    def test_exception_is_contained(self):
        async def boom(**kwargs):
            raise RuntimeError("boom")
        result = asyncio.run(self._registry(boom, required=()).execute("t", {}))
        self.assertFalse(result.success)
        self.assertIn("boom", result.error)

    def test_mcp_pipeline_compiles(self):
        path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "mcp_pipeline.py"
        py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()