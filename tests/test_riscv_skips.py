"""Run with ``python3 -m unittest discover tools``, needs pytest."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import riscv_skips  # noqa: E402


class TestLoad(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skips.toml"
            path.write_text(text)
            return riscv_skips.load(path)

    def test_repo_list_is_valid(self):
        riscv_skips.load(riscv_skips.REPO_SKIPS_FILE)

    def test_valid(self):
        skips, excludes = self.load(
            '[[skip]]\nreason = "a"\ntests = ["test/d/test_a.py::A::b[x y]"]\n'
            '[[exclude]]\nreason = "b"\nfiles = ["d/test_c"]\n'
        )
        self.assertEqual(skips, {"test/d/test_a.py::A::b[x y]": "a"})
        self.assertEqual(excludes, {"d/test_c": "b"})

    def test_invalid(self):
        for text in (
            '[[skip]]\ntests = ["test/test_a.py::A::b"]',
            '[[skip]]\nreason = " "\ntests = ["test/test_a.py::A::b"]',
            '[[skip]]\nreason = "a"\ntests = ["test/test_a.py"]',
            '[[skip]]\nreason = "a"\ntests = ["test_a.py::A::b"]',
            '[[skip]]\nreason = "a"\ntests = "test/test_a.py::A::b"',
            '[[skip]]\nreason = "a"\ntests = ["test/test_a.py::b", "test/test_a.py::b"]',
            '[[skips]]\nreason = "a"\ntests = []',
        ):
            with self.subTest(text), self.assertRaises(ValueError):
                self.load(text)


class TestPlugin(unittest.TestCase):
    def test_skips_exact_tests_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test/test-reports").mkdir(parents=True)
            (root / "pytest.ini").write_text("[pytest]\n")
            (root / "test/test_a.py").write_text(
                "import unittest\n"
                "class TestA(unittest.TestCase):\n"
                "    def test_x(self): 1 / 0\n"
                "    def test_x_cpu(self): pass\n"
                "class TestAB(TestA): test_x = lambda self: None\n"
            )
            (root / "riscv_skips.py").write_text((TOOLS / "riscv_skips.py").read_text())
            (root / "riscv_skips.toml").write_text(
                '[[skip]]\nreason = "broken"\ntests = ['
                '"test/test_a.py::TestA::test_x", "test/test_a.py::TestA::test_gone",'
                '"test/test_other.py::test_x"]\n'
            )
            env = {**os.environ, "PYTEST_PLUGINS": "riscv_skips", "PYTHONPATH": tmp}
            command = [sys.executable, "-m", "pytest", "-rs", "test_a.py"]

            def run(*args):
                return subprocess.run(
                    [*command, *args], cwd=root / "test", env=env, capture_output=True, text=True
                )

            # Entries that -k leaves out are not stale
            result = run("-k", "TestA")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("3 passed, 1 skipped", result.stdout)
            self.assertIn("Skipped on riscv64: broken", result.stdout)
            log = root / "test/test-reports/riscv-skips.log"
            self.assertEqual(
                log.read_text(),
                "stale\ttest/test_a.py::TestA::test_gone\n"
                "applied\ttest/test_a.py::TestA::test_x\n",
            )
            log.unlink()
            run("-k", "TestAB")
            self.assertEqual(log.read_text(), "stale\ttest/test_a.py::TestA::test_gone\n")

            (root / "riscv_skips.toml").write_text("[[skip]]\n")
            self.assertNotEqual(run().returncode, 0)


if __name__ == "__main__":
    unittest.main()
