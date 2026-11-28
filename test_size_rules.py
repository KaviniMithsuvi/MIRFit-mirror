"""Offline test of original size function, without webcam or external imports."""
import ast
import unittest
from pathlib import Path

class SizeRulesTest(unittest.TestCase):
    def test_thresholds(self):
        path = Path(__file__).resolve().parents[1] / "src" / "mirror9.py"
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("SMALL_MAX_PIXELS", "MEDIUM_MAX_PIXELS") for t in n.targets)) or (isinstance(n, ast.FunctionDef) and n.name == "get_tshirt_size")]
        scope = {}
        exec(compile(ast.Module(body=nodes, **({"type_ignores": []} if "type_ignores" in ast.Module._fields else {})), str(path), "exec"), scope)
        classify = scope["get_tshirt_size"]
        for width, size in [(149.9,"S"),(150,"M"),(179.9,"M"),(180,"L"),(194,"L"),(221,"L")]:
            self.assertEqual(classify(width), "Size: " + size)
