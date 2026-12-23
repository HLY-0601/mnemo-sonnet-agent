"""Regression tests: sandbox escape + calculator magnitude (2026-12-23)."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sea.util import run_isolated, safe_eval

class TestCalculator(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(safe_eval("(17 + 88) * 4"), 420)
        self.assertEqual(safe_eval("2 ** 10"), 1024)
    def test_nested_container_rejected(self):
        with self.assertRaises(ValueError):
            safe_eval("[[0]*100000]*100000")
    def test_huge_power_rejected(self):
        with self.assertRaises(ValueError):
            safe_eval("9 ** 9 ** 9")
        with self.assertRaises(ValueError):
            safe_eval("10 ** 1000")
    def test_names_and_calls_rejected(self):
        for expr in ("__import__('os')", "x + 1", "'a' * 100000"):
            with self.assertRaises((ValueError, SyntaxError)):
                safe_eval(expr)

class TestIsolatedExec(unittest.TestCase):
    def test_print(self):
        ok, _, out = run_isolated("print(1+1)")
        self.assertTrue(ok); self.assertEqual(out.strip(), "2")
    def test_import_os_blocked(self):
        ok, _, out = run_isolated("import os; print(os.getcwd())")
        self.assertFalse(ok)
    def test_escape_via_subclasses_cannot_read_files(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("SECRET"); secret = f.name
        code = ("subs = ().__class__.__base__.__subclasses__()\n"
                "imp = [c for c in subs if c.__name__ == '_wrap_close'][0]"
                ".__init__.__globals__['__builtins__']\n"
                "imp = imp['__import__'] if isinstance(imp, dict) else imp.__import__\n"
                f"print(imp('io').open({secret!r}).read())\n")
        ok, _, out = run_isolated(code)
        self.assertNotIn("SECRET", out)
        os.unlink(secret)
    def test_timeout_kills_loop(self):
        ok, _, out = run_isolated("while True: pass", timeout=2)
        self.assertFalse(ok)
    def test_entry_call(self):
        ok, result, _ = run_isolated("def run(a, b=1):\n    return a + b",
                                     entry="run", kwargs={"a": 40, "b": 2})
        self.assertTrue(ok); self.assertEqual(result, 42)
    def test_network_blocked(self):
        code = ("subs = ().__class__.__base__.__subclasses__()\n"
                "imp = [c for c in subs if c.__name__ == '_wrap_close'][0]"
                ".__init__.__globals__['__builtins__']\n"
                "imp = imp['__import__'] if isinstance(imp, dict) else imp.__import__\n"
                "s = imp('socket').socket(); s.settimeout(2); "
                "s.connect(('1.1.1.1', 53)); print('CONNECTED')\n")
        ok, _, out = run_isolated(code, timeout=5)
        self.assertNotIn("CONNECTED", out)

if __name__ == "__main__":
    unittest.main()
