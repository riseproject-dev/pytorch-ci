"""Run with ``python3 -m unittest discover tools``."""

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from summarize_test_reports import (  # noqa: E402
    MAX_MESSAGE,
    Summary,
    normalize,
    shorten,
    to_markdown,
)


def case(name, *children, cls="TestA", file="d/test_a.py"):
    return f'<testcase classname="{cls}" name="{name}" file="{file}">{"".join(children)}</testcase>'


def fail(tag="failure", message="AssertionError: 1.5 != 2"):
    return f'<{tag} message="{message}">Traceback</{tag}>'


class TestSummary(unittest.TestCase):
    def summarize(self, files, listed=()):
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in files.items():
                path = Path(tmp) / "shard-1" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            summary = Summary()
            summary.add_dir(Path(tmp))
            return summary.result(list(listed))

    def report(self, *cases):
        return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"

    def test_retries(self):
        directory = "python-pytest/d.test_a"
        rerun = fail("rerun")
        result = self.summarize(
            {
                f"{directory}/1.xml": self.report(
                    case("bad", rerun, rerun, fail()),
                    case("new_process", rerun, rerun, fail()),
                    case("same_process", rerun),
                    case("good"),
                    case("skip", '<skipped message="no"/>'),
                    case("function", fail(message="AssertionError: 3 != 4"), cls="test_a", file="d.py"),
                ),
                f"{directory}/2.xml": self.report(case("bad", fail()), case("new_process")),
            }
        )
        self.assertEqual(
            result["failed"],
            [
                {
                    "message": "AssertionError: N != N",
                    "count": 2,
                    "tests": ["test/d/test_a.py::TestA::bad", "test/d/test_a.py::function"],
                }
            ],
        )
        self.assertEqual(
            result["flaky"][0]["tests"],
            ["test/d/test_a.py::TestA::new_process", "test/d/test_a.py::TestA::same_process"],
        )
        self.assertEqual(result["totals"]["skipped"], 1)
        self.assertEqual(result["totals"]["reported"], 6)

    def test_crashes_and_truncation(self):
        result = self.summarize(
            {
                "test_a_1.1_00_.log": "Got exit code -11 (SIGSEGV)\n"
                "FAILED CONSISTENTLY: test/test_a.py::A::crash\n"
                "The following tests failed and then succeeded when run in a new process"
                "['test/test_a.py::A::once']\n",
                "test_b_1.1_00_.log": "ImportError: no foo\nGot exit code 1\n"
                "No stepcurrent file found. Either\n",
                "test_c_1.1_00_toprint.log": "",
                "python-pytest/test_d/1.xml": f"<testsuite>{case('good')}<testcase",
                "python-pytest/test_e/1.xml": '<!DOCTYPE a [<!ENTITY b "c">]><a>&b;</a>',
                "riscv-skips.log": "stale\ttest/test_a.py::gone\napplied\ttest/test_a.py::x\n",
            },
            listed=["test/test_a.py::gone", "test/test_a.py::x", "test/test_z.py::y"],
        )
        self.assertEqual(
            {g["message"]: g["tests"] for g in result["crashed"]},
            {
                "exit code -11 (SIGSEGV)": ["test/test_a.py::A::crash"],
                "no test ran, exit code 1: ImportError: no foo": ["test_b_1.1_00_.log"],
            },
        )
        self.assertEqual(result["flaky"][0]["tests"], ["test/test_a.py::A::once"])
        self.assertEqual(len(result["incomplete"]), 3)
        self.assertEqual(result["totals"]["reported"], 1)
        self.assertEqual(result["stale skips"], ["test/test_a.py::gone"])
        self.assertEqual(result["unused skips"], ["test/test_a.py::gone", "test/test_z.py::y"])

    def test_time_limit_is_not_flaky(self):
        def attempts(test, *codes):
            for code in codes:
                yield f"Got exit code {code}\n"
                if code == 124:
                    yield f"TIMED OUT: test/test_a.py::A::{test}\n"

        tests = [f"test/test_a.py::A::{name}" for name in ("slow", "crash", "both")]
        result = self.summarize(
            {
                "test_a_1.1_00_.log": "".join(
                    [
                        *attempts("slow", 124, 0),
                        *attempts("crash", "-11 (SIGSEGV)", 0),
                        *attempts("both", 124, "-11 (SIGSEGV)", 0),
                        *attempts("hang", 124, 124, 124),
                        "FAILED CONSISTENTLY: test/test_a.py::A::hang\n",
                        "The following tests failed and then succeeded when run in a "
                        f"new process{tests}\n",
                    ]
                )
            }
        )
        self.assertEqual(result["cut off"][0]["tests"], tests[:1])
        self.assertEqual(result["flaky"][0]["tests"], sorted(tests[1:]))
        self.assertEqual(result["crashed"][0]["message"], "timed out")

    def test_output_is_short_and_inert(self):
        cases = [
            case(f"t{i}{'x' * 999}", fail(message=f"E{chr(65 + i)}: `@user` &lt;b&gt;&#10;z"))
            for i in range(26)
        ]
        result = self.summarize({"python-pytest/d.test_a/1.xml": self.report(*cases)})
        markdown = to_markdown(shorten(result))
        self.assertIn("- 1x `EA: '@user' <b>`", markdown)
        self.assertIn("and 11 more, see `--all`", markdown)
        self.assertLess(len(markdown), 7000)

    def test_normalize(self):
        self.assertEqual(
            normalize("\nRuntimeError:\n  float32 at 0x7f1 took 1.5e-05s, 3 in /tmp/tmpab1/x"),
            "RuntimeError: float32 at ADDR took Ns, N in /tmp/PATH",
        )
        self.assertEqual(len(normalize("x" * 999)), MAX_MESSAGE)


if __name__ == "__main__":
    unittest.main()
