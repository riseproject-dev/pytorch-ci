#!/usr/bin/env python3
"""Tests for aggregate_test_times.py: python3 tests/test_aggregate_test_times.py

Set PYTORCH_ROOT to a pytorch/pytorch checkout to also test against the real
run_test.py.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import aggregate_test_times as att  # noqa: E402


ENV = att.DEFAULT_BUILD_ENVIRONMENT
RESOLVER = {"test_a": "test_a", "export.test_b": "export/test_b"}

RUN_TEST = """
import torch
from collections.abc import Sequence
from missing_module import something

CI_SERIAL_LIST = ["test_serial"]
XDIST_FILES = ["test_xdist"]
CUSTOM_HANDLERS = {"test_custom": something}

def must_serial(file: str | Sequence) -> bool:
    return file in CI_SERIAL_LIST or file in XDIST_FILES or file in CUSTOM_HANDLERS

def serial_file_xdist_workers(file, options, num_procs: int = NUM_PROCS) -> int:
    if file not in XDIST_FILES or torch.accelerator.is_available():
        return 1
    return num_procs

def do_sharding(options, selected, times: Sequence[str], class_times, sort_by_time=True):
    return calculate_shards(
        options.shard[1], selected, times, class_times,
        must_serial=must_serial,
        sort_by_time=sort_by_time,
        xdist_workers=lambda file: serial_file_xdist_workers(file, options),
    )[options.shard[0] - 1]

def main():
    batch = TestBatch("tests to run", include, False)
"""

TEST_SELECTIONS = """
NUM_PROCS = NUM_PROCS_FOR_SHARDING_CALC = 3

class ShardJob:
    pass

def calculate_shards(num_shards, tests, times, class_times, must_serial, sort_by_time, xdist_workers):
    assert not sort_by_time
    total = sum(
        times[t] / xdist_workers(t) / (1 if must_serial(t) else NUM_PROCS) for t in tests
    )
    return [(total / num_shards, [])] * num_shards
"""


class TmpDirTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, path: str, content: str = "") -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)


class AggregateTest(TmpDirTest):
    def report(
        self,
        run: str,
        shard: int,
        name: str,
        cases: dict[str, float],
        sub_shard: str | None = "1.1",
        log_suffix: str = "_.log",
    ) -> None:
        """One pytest process: its XML and the log of its sub-shard."""
        artifact = f"{run}/{ENV}-test-{shard}"
        uid = f"{len(list(self.root.rglob('*'))):016x}"
        xml = "".join(
            f'<testcase file="{name}.py" classname="T" name="{case}" time="{time}"/>'
            for case, time in cases.items()
        )
        self.write(
            f"{artifact}/python-pytest/{name}/{name}-{uid}.xml",
            f"<testsuites><testsuite>{xml}</testsuite></testsuites>",
        )
        if sub_shard:
            self.write(f"{artifact}/{name}_{sub_shard}_{uid}{log_suffix}")

    def collect(self, path: str = ".") -> dict[str, float]:
        return att.collect(self.root / path, RESOLVER)

    def test_sums_sub_shards_and_takes_median_of_runs(self) -> None:
        for run, time in ("1", 10.0), ("2", 12.0), ("3", 20.0):
            self.report(run, 1, "export.test_b", {"x": time}, "1.2")
            self.report(run, 2, "export.test_b", {"y": time}, "2.2")
        self.assertEqual(self.collect(), {"export/test_b": 24.0})

    def test_retries_do_not_make_healthy_runs_look_truncated(self) -> None:
        cases = {f"t{i}": 1.0 for i in range(10)}
        for _ in range(3):
            self.report("1", 1, "test_a", cases)
        self.report("2", 1, "test_a", cases)
        self.report("3", 1, "test_a", cases)
        self.assertEqual(self.collect(), {"test_a": 10.0})

    def test_retry_time_is_kept(self) -> None:
        self.report("1", 1, "test_a", {"ok": 1.0, "bad": 5.0})
        self.report("1", 1, "test_a", {"bad": 5.0})
        self.assertEqual(self.collect(), {"test_a": 11.0})

    def test_serial_and_parallel_pass_of_one_sub_shard(self) -> None:
        self.report("1", 1, "test_a", {"x": 6.0})
        self.report("1", 1, "test_a", {"serial": 2.0})
        self.assertEqual(self.collect(), {"test_a": 8.0})

    def test_killed_processes_are_read_from_the_log(self) -> None:
        self.report("1", 1, "test_a", {"slow": 50.0, "last": 3.0}, None)
        self.report("1", 1, "export.test_b", {"x": 1.0})
        xml = next(self.root.rglob("test_a-*.xml")).name
        stored = "Test results will be stored in test-reports/python-pytest/test_a"
        log = f"""{stored}/test_a-killed.xml
test_a.py::T::one PASSED [10.5000s] [ 10%]
test_a.py::T::two some output
SKIPPED [0.5000s] (no reason) [ 20%]
test_a.py::T::three ('RERUN', {{'yellow': True}}) [2.0000s] [ 30%]
test_a.py::T::three XFAIL [1.0000s] [ 30%]
test_a.py::T::slow Command took >30min, returning 124 (test_a 1/1)
Got exit code 124
TIMED OUT: test/test_a.py::T::slow
Retrying single test...
{stored}/{xml}
test_a.py::T::slow PASSED [49.0000s] [100%]
test_a.py::T::last PASSED [3.0000s] [100%]
{stored}/test_a-hang.xml
test_a.py::T::hang Command took >30min, returning 124 (test_a 1/1)
Got exit code 124
FAILED CONSISTENTLY: test/test_a.py::T::hang
"""
        self.write(f"1/{ENV}-test-1/test_a_1.1_00_.log", log)
        # Not a finished sub-shard
        self.write(f"1/{ENV}-test-1/test_a_1.1_01_toprint.log", log.replace("-", "+"))
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            observation = att.aggregate_run(self.root / "1")["test_a"]
        self.assertEqual(observation, att.Observation(67.0, 5, 1.0))
        self.assertIn("1 test(s) never finished", stderr.getvalue())
        self.assertIn("test/test_a.py::T::hang", stderr.getvalue())

    def test_scales_up_missing_sub_shards(self) -> None:
        self.report("1", 1, "test_a", {"x": 10.0}, "1.4")
        self.report("1", 2, "test_a", {"y": 12.0}, "3.4")
        self.assertAlmostEqual(self.collect()["test_a"], 44.0)

    def test_prefers_complete_runs(self) -> None:
        self.report("1", 1, "test_a", {"x": 10.0}, "1.2")
        self.report("1", 2, "test_a", {"y": 30.0}, "2.2")
        self.report("2", 1, "test_a", {"x": 11.0}, "1.2")
        self.assertAlmostEqual(self.collect()["test_a"], 40.0)

    def test_drops_file_that_never_finished(self) -> None:
        self.report("1", 1, "test_a", {"x": 1.0}, log_suffix="_toprint.log")
        self.report("1", 1, "export.test_b", {"x": 1.0})
        self.assertEqual(self.collect(), {"export/test_b": 1.0})

    def test_file_run_twice(self) -> None:
        self.report("1", 1, "test_a", {"x": 10.0})
        self.report("1", 5, "test_a", {"x": 12.0})
        self.assertEqual(self.collect(), {"test_a": 11.0})

    def test_without_logs(self) -> None:
        self.report("1", 1, "test_a", {"x": 10.0}, None)
        self.assertEqual(self.collect(), {"test_a": 10.0})

    def test_session_time_and_skips(self) -> None:
        path = self.root / "test_a" / "test_a-1.xml"
        self.write(
            "test_a/test_a-1.xml",
            """<testsuites><testsuite time="50">
            <testcase file="test_a.py" classname="T" name="x" time="10"/>
            <testcase file="test_a.py" classname="T" name="slow" time="30"/>
            </testsuite></testsuites>""",
        )
        self.assertEqual(att.parse_report(path)[0], 50.0)
        seconds, cases = att.parse_report(path, {"test/test_a.py::T::slow"})
        self.assertEqual((seconds, len(cases)), (20.0, 2))

    def test_root_is_a_single_run(self) -> None:
        self.report("1", 1, "test_a", {"x": 10.0}, "1.2")
        self.report("1", 2, "test_a", {"y": 30.0}, "2.2")
        self.assertAlmostEqual(self.collect("1")["test_a"], 40.0)


class CompareTest(unittest.TestCase):
    def test_other_steps_are_split_from_the_residual(self) -> None:
        hour = 3600.0
        lines = att.compare(
            [4 * hour + att.OTHER_STEPS[1], 4 * hour, 4 * hour, 4 * hour],
            {1: 7 * hour, 3: 5 * hour, 4: 5 * hour},
        )
        self.assertEqual(len(lines), 6)
        self.assertIn("+1.33h", lines[1])
        self.assertEqual(lines[-1], "shard 1, outside run_test.py: about +2.00h")

    def test_only_shards_with_other_steps(self) -> None:
        self.assertIn("can't split", att.compare([1.0, 1.0], {1: 2.0})[-1])


class CommandLineTest(TmpDirTest):
    """Runs the script on a minimal stand-in for a PyTorch checkout."""

    times = {"test_a": 9.0, "test_serial": 10.0, "test_custom": 1.0, "test_xdist": 6.0}

    def setUp(self) -> None:
        super().setUp()
        self.write("pt/tools/__init__.py")
        self.write("pt/tools/testing/__init__.py")
        tests = sorted(self.times)
        self.write("pt/tools/testing/discover_tests.py", f"TESTS = {tests}\n")
        self.write("pt/tools/testing/test_run.py", "ShardedTest = TestRun = str\n")
        self.write("pt/tools/testing/test_selections.py", TEST_SELECTIONS)
        self.write("pt/test/run_test.py", RUN_TEST)
        self.write("pt/test/test_a.py")
        self.write(
            "times.json", json.dumps({ENV: {"default": {**self.times, "gone": 99.0}}})
        )
        self.write("actual.json", '{"1": 20, "2": 10}')

    def run_script(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, att.__file__, "--pytorch", "pt", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    def test_refresh(self) -> None:
        self.write(
            "artifacts/1/x-test-1/python-pytest/test_a/a.xml",
            '<testsuite><testcase name="x" time="12"/></testsuite>',
        )
        args = ["--artifacts", "artifacts", "--merge-into", "times.json"]
        result = self.run_script(*args, "--output", "times.json", "--report")
        self.assertEqual(result.returncode, 0, result.stderr)
        written = json.loads((self.root / "times.json").read_text())
        # 12 s of tests, 60 s to start pytest and 25 s for the process of the pool
        self.assertEqual(written, {ENV: {"default": {**self.times, "test_a": 97.0}}})

        result = self.run_script(*args, "--exclusions", "--budget-hours", "0.0011")
        self.assertEqual(result.returncode, 0, result.stderr)
        # (97/3 + 10 + 1 + 6/3) / 10 shards = 4.5s, budget 3.96s
        self.assertEqual(result.stdout, "test_a\n")

    def test_sparse_checkout_without_tests(self) -> None:
        (self.root / "pt/test/test_a.py").unlink()
        result = self.run_script("--artifacts", ".")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pt has no test files", result.stderr)

    def test_estimate_follows_run_test(self) -> None:
        code = (
            "import sys, json, pathlib, aggregate_test_times as att;"
            "print(att.shard_estimates(json.loads(sys.argv[1]), 2, pathlib.Path('pt')))"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", code, json.dumps(self.times)],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(Path(att.__file__).parent)},
            text=True,
        )
        # 9/3 (parallel) + 10 (serial) + 1 (custom handler) + 6/3 (xdist)
        self.assertEqual(json.loads(out), [8.0, 8.0])

    def test_fails_when_run_test_changes(self) -> None:
        args = ["--compare", "actual.json", "--times", "times.json", "--num-shards", "2"]
        self.assertEqual(self.run_script(*args).returncode, 0)
        for old, new, message in (
            ("CI_SERIAL_LIST = ", "RENAMED = ", "'CI_SERIAL_LIST'"),
            ("def do_sharding(", "def shard(", "'do_sharding'"),
            ("CUSTOM_HANDLERS = ", "HANDLERS = ", "CUSTOM_HANDLERS"),
            ('"tests to run"', '"tests"', "TestBatch"),
            ("torch.accelerator", "torch.gpu", "gpu"),
            ("\ndef must", "\nif x: XDIST_FILES.append('test_a')\ndef must", "modify"),
        ):
            with self.subTest(old):
                self.assertIn(old, RUN_TEST)
                self.write("pt/test/run_test.py", RUN_TEST.replace(old, new))
                result = self.run_script(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_compare_rejects_bad_input(self) -> None:
        self.write("actual.json", '{"11": 20}')
        result = self.run_script("--compare", "actual.json", "--times", "times.json")
        self.assertIn("shards between 1 and 10", result.stderr)

    def test_artifacts_required(self) -> None:
        self.assertEqual(self.run_script().returncode, 2)


@unittest.skipUnless(os.environ.get("PYTORCH_ROOT"), "PYTORCH_ROOT is not set")
class RealRunTestTest(unittest.TestCase):
    @mock.patch.object(att, "OTHER_STEPS", {})
    def test_estimates(self) -> None:
        root = Path(os.environ["PYTORCH_ROOT"])
        estimate = att.load_do_sharding(root)
        # Default pool of 3, a CI_SERIAL_LIST file, one under xdist, a handler
        self.assertEqual(estimate({"a": 9.0, "b": 9.0, "c": 9.0}, 1), [9.0])
        self.assertEqual(estimate({"test_fx": 9.0, "test_dispatch": 9.0}, 1), [18.0])
        self.assertEqual(estimate({"test_nn": 9.0, "test_torch": 9.0}, 1), [6.0])
        self.assertEqual(estimate({"doctests": 9.0, "test_gpu_trace": 9.0}, 1), [18.0])
        # The same shards with other times: a and b are on different shards
        times = {"a": 9.0, "b": 8.0}
        self.assertEqual(estimate(times, 2, {"a": 5.0}), [5.0, 8.0])

    def test_overhead_is_counted_per_piece(self) -> None:
        root = Path(os.environ["PYTORCH_ROOT"])
        estimate = att.load_do_sharding(root)
        from tools.testing import test_selections
        from tools.testing.test_run import TestRun

        single, pool = att.PROCESS_START, att.PROCESS_START + att.POOL_START
        limit = att.THRESHOLD
        for name, seconds, pieces, expected in (
            ("a", 10.0, 1, 10 + pool),
            ("a", limit - pool, 1, limit),
            ("a", limit - pool + 1.0, 2, limit + 1 + pool),
            ("a", 9000.0, 6, 9000 + 6 * pool),
            ("test_dispatch", 10.0, 1, 10 + single),
            # Under xdist: two processes, and divided by 3 workers when sharding
            ("test_nn", 10.0, 1, 3 * (10 + 2 * single)),
        ):
            with self.subTest(name=name, seconds=seconds):
                times = estimate.add_overhead({name: seconds})
                self.assertEqual(times, {name: expected})
                split = test_selections.get_with_pytest_shard(
                    [TestRun(name)],
                    times,
                    {},
                    xdist_workers=lambda name: 3 if name == "test_nn" else 1,
                )
                self.assertEqual(len(split), pieces)

    def test_other_steps_get_fewer_tests(self) -> None:
        root = Path(os.environ["PYTORCH_ROOT"])
        times = {f"test_{i}": 600.0 for i in range(100)}
        with mock.patch.object(att, "OTHER_STEPS", {1: 3000}):
            shards = att.load_do_sharding(root)(times, 2)
        # 100 tests in a pool of 3 take 20000 s, and the other steps 3000 s
        self.assertAlmostEqual(shards[0], 11500, delta=600)
        self.assertAlmostEqual(shards[1], 11500, delta=600)

    def test_bad_splits_are_avoided(self) -> None:
        estimate = att.load_do_sharding(Path(os.environ["PYTORCH_ROOT"]))
        times = {"a": 5000.0, "b": 5000.0}  # 3 pieces
        with mock.patch.object(att, "BAD_SPLITS", {"a": {3, 4}}):
            result = estimate.add_overhead(times)
        self.assertEqual(result, {"a": 4 * att.THRESHOLD + 1, "b": 5255.0})

    def test_ci_gives_the_same_shards(self) -> None:
        """The edits of ci.yml and OTHER_STEPS have the same effect."""
        root = Path(os.environ["PYTORCH_ROOT"])
        workflow = Path(__file__).parents[1] / ".github/workflows/ci.yml"
        script = re.search(
            r"(?m)^ +sed -i -e 's/\^class ShardJob(?:.*\\\n)+.*test_selections\.py$",
            workflow.read_text(),
        )[0]
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp, "tools/testing/test_selections.py")
            copy.parent.mkdir(parents=True)
            copy.write_text((root / "tools/testing/test_selections.py").read_text())
            subprocess.run(["bash", "-ec", script], cwd=tmp, check=True)
            estimate = att.load_do_sharding(root)
            spec = importlib.util.spec_from_file_location("edited", copy)
            edited = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(edited)

        from tools.testing import test_selections

        edited.THRESHOLD = att.THRESHOLD
        times_file = Path(__file__).parents[1] / "test-times.json"
        times = json.loads(times_file.read_text())[ENV]["default"]
        original = test_selections.calculate_shards
        results = []

        def both(*args, **kwargs):
            results.extend([original(*args, **kwargs), edited.calculate_shards(*args, **kwargs)])
            return results[0]

        with mock.patch.object(test_selections, "calculate_shards", both):
            estimate(times, 10)
        ours, ci = (
            [(total, [str(test) for test in tests]) for total, tests in shards]
            for shards in results
        )
        self.assertEqual(ours, ci)

    def test_threshold_is_the_one_of_ci(self) -> None:
        workflow = Path(__file__).parents[1] / ".github/workflows/ci.yml"
        old, new = re.search(
            r"sed -i 's/\^(THRESHOLD = .*?) /(THRESHOLD = .*?) /' (?=tools/testing)",
            workflow.read_text(),
        ).groups()
        root = Path(os.environ["PYTORCH_ROOT"])
        source = (root / "tools/testing/test_selections.py").read_text()
        self.assertRegex(source, f"(?m)^{old} ")
        self.assertEqual(eval(new.split(" = ")[1]), att.THRESHOLD)


if __name__ == "__main__":
    unittest.main()
