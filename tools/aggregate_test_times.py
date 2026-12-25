#!/usr/bin/env python3
"""Build a RISC-V-native ``test-times.json`` from pytorch-ci test-report artifacts.

Upstream PyTorch balances test shards using per-file timings that
``test/run_test.py`` reads from ``.additional_ci_files/test-times.json``. 

This script builds the file from our own test-report XMLs instead, and from the
logs next to them for pytest processes that were killed before writing one. Point it at
one or more directories of downloaded ``*-test-*`` artifacts and it emits JSON in
the exact shape ``load_test_times_from_file`` expects:

    {"<BUILD_ENVIRONMENT>": {"<TEST_CONFIG>": {"test_ops_gradients": 4098.2}}}

With ``--exclusions`` it instead reports which test files must be dropped for a
given shard count to fit a wall-clock budget, using the sharding code of
PyTorch's ``run_test.py`` so the estimate matches what CI will actually do.

With ``--compare`` it checks an existing test-times.json against the shard job
durations of a finished run.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple


# A shard that times out or is cancelled still uploads its test-report artifact,
# and partial reports are the common case for us (of 86 recent completed ci.yml
# runs, only 3 succeeded). Those stubs hold a single testcase where a healthy run
# holds thousands: merging them naively gave test_foreach the observations
# [1373s, 1478s, 0.0s] -- a 402x spread whose median badly under-sizes the shard.
# So an observation is only trusted if it saw at least this fraction of the most
# testcases anyone has ever reported for that file. With the filter, worst-case
# cross-run spread drops to 1.76x and the typical spread is 1.08x.
MIN_CASE_RATIO = 0.8

# run_test.py leaves one "<file>_<i>.<n>_<hex>_.log" per pytest sub-shard it
# finished, and a "..._toprint.log" for one that was killed half way.
SHARD_LOG_RE = re.compile(r"(?P<file>.+)_(?P<shard>\d+)\.(?P<num_shards>\d+)_.*\.log")

# What such a log has of each pytest process: the XML it will write when it ends,
# and "<test> PASSED [1.2345s] [ 10%]" for each test. Without the time of setup and
# teardown, which only the XML has.
REPORT_RE = re.compile(r"Test results will be stored in (\S+\.xml)$")
RESULT_RE = re.compile(
    r"\b(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR|RERUN)(?:', \{[^}]*\}\))? "
    r"\[(\d+\.\d+)s\]"
)
TIMEOUT_EXIT_CODE = "Got exit code 124"
CONSISTENT = "FAILED CONSISTENTLY: "

# Shards on which test.sh runs more than run_test.py (C++ tests, custom ops, ...).
SHARDS_WITH_OTHER_STEPS = (1, 2)

DEFAULT_BUILD_ENVIRONMENT = "pytorch-linux-noble-riscv64-py3.12-gcc14"
DEFAULT_TEST_CONFIG = "default"


class Observation(NamedTuple):
    """What one CI run tells us about one test file."""

    seconds: float
    cases: int
    # Fraction of the file's pytest sub-shards that finished in this run.
    coverage: float


def load_known_tests(pytorch_root: Path) -> list[str]:
    """The canonical test-file list, straight from PyTorch's own discovery."""
    sys.path.insert(0, str(pytorch_root))
    try:
        from tools.testing.discover_tests import TESTS  # noqa: PLC0415
    except ImportError as e:
        raise SystemExit(
            f"could not import tools.testing.discover_tests from {pytorch_root}: {e}\n"
            "Pass --pytorch pointing at a pytorch/pytorch checkout."
        ) from e
    # Without the files, TESTS only has a few hardcoded names, and we would drop
    # the times of all others.
    if not any((pytorch_root / "test" / f"{test}.py").is_file() for test in TESTS):
        raise SystemExit(
            f"{pytorch_root} has no test files. If it is a sparse checkout, add test/."
        )
    return list(TESTS)


def sanitize_file_name(file: str) -> str:
    """Mirror of ``run_test.py``'s ``sanitize_file_name``."""
    return file.replace("\\", ".").replace("/", ".").replace(" ", "_")


def build_name_resolver(known_tests: list[str]) -> dict[str, str]:
    """Map a report directory name back to the test name ``run_test.py`` uses.

    Report directories are named after the *invoking file* run through
    ``sanitize_file_name``, which is lossy: ``/``, ``\\`` and spaces all collapse
    to ``.``, so ``export/test_sparse`` becomes ``export.test_sparse`` and cannot
    be inverted by string surgery. Resolve against the real test list instead --
    guessing would silently produce keys that never match anything.
    """
    resolver: dict[str, str] = {}
    for test in known_tests:
        resolver.setdefault(sanitize_file_name(test), test)
    return resolver


def parse_report(path: Path) -> tuple[float, set[tuple[str | None, ...]]]:
    """Total ``testcase`` time and distinct testcases in one report."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        print(f"warning: skipping unparseable report {path}: {e}", file=sys.stderr)
        return 0.0, set()

    total = 0.0
    cases = set()
    for case in root.iter("testcase"):
        try:
            total += float(case.get("time") or 0.0)
        except ValueError:
            pass
        cases.add((case.get("file"), case.get("classname"), case.get("name")))
    return total, cases


def parse_log(
    path: Path,
) -> tuple[dict[tuple[str, str], tuple[float, int]], list[str]]:
    """Time and number of tests per pytest process, and tests that never finished.

    Processes are identified by the directory and name of their XML. A process that
    is killed by the time limit or crashes does not write it, but the tests that it
    completed are done: run_test.py continues after them. The test that was running
    has no time here. If it passes when retried, that process has it.

    Tests that hit the limit on every attempt are returned separately.
    """
    processes: dict[tuple[str, str], tuple[float, int]] = {}
    never_finished = []
    process = ("", "")
    timed_out = False
    with path.open(errors="replace") as f:
        for line in f:
            if match := REPORT_RE.match(line):
                report = Path(match[1])
                process = (report.parent.name, report.name)
                processes[process] = (0.0, 0)
            elif line.startswith("Got exit code "):
                timed_out = line.startswith(TIMEOUT_EXIT_CODE)
            elif line.startswith(CONSISTENT) and timed_out:
                never_finished.append(line.removeprefix(CONSISTENT).strip())
            # The summary of failures at the end repeats their times
            elif process in processes and not line.startswith("FAILED ["):
                for status, seconds in RESULT_RE.findall(line):
                    total, count = processes[process]
                    # A rerun is part of the time of its test, as in the XML
                    count += status != "RERUN"
                    processes[process] = (total + float(seconds), count)
    return processes, never_finished


def artifact_name(run_dir: Path, path: Path) -> str:
    """The artifact (one per CI shard) that ``path`` was downloaded from."""
    parts = path.relative_to(run_dir).parts
    return parts[0] if len(parts) > 1 else ""


def finished_coverage(run_dir: Path) -> dict[str, float]:
    """Fraction of each file's pytest sub-shards that finished in this run.

    The sub-shards of a file are spread over the CI shards, so a run where some
    of those were cancelled or not requested only has a part of the file. The
    result is above 1 for a file that ran more than once (test.sh runs
    lazy/test_ts_opinfo an extra time on shard 1).
    """
    started: set[str] = set()
    # A set, as the serial and parallel passes of a sub-shard have a log each
    finished: set[tuple[str, str, int, int]] = set()
    for log in run_dir.rglob("*.log"):
        match = SHARD_LOG_RE.fullmatch(log.name)
        if not match:
            continue
        name = match["file"]
        started.add(name)
        if not log.name.endswith("_toprint.log"):
            finished.add(
                (
                    name,
                    artifact_name(run_dir, log),
                    int(match["shard"]),
                    int(match["num_shards"]),
                )
            )

    coverage = dict.fromkeys(started, 0.0)
    for name, _, _, num_shards in finished:
        coverage[name] += 1 / num_shards
    return coverage


def aggregate_run(run_dir: Path) -> dict[str, Observation]:
    """Aggregate every report under one CI run into per-invoking-file totals.

    Sibling XMLs in the same directory are *summed*: ``run_test.py`` writes one
    report per pytest process, and those cover disjoint slices of the file.
    (Medians across runs come later -- conflating the two axes either halves or
    doubles every number.)

    The exception is a failing test, which is retried in new processes and so is
    in several reports. Its time is summed too, as the shard did spend it (and
    upstream does the same), but it counts as one testcase. Otherwise a run with
    many failures would make healthy runs look truncated.

    Processes without a report are taken from the logs, see ``parse_log``. A test
    that never finishes within the time limit is not counted: it is to be skipped,
    and as an ordinary time it would be spread over all sub-shards of the file.

    For files run under xdist this is the total over the workers, which is what
    ``calculate_shards`` expects: it divides by the number of workers itself.
    """
    times: dict[str, float] = defaultdict(float)
    cases: dict[str, set[tuple[str | None, ...]]] = defaultdict(set)
    reported: set[tuple[str, str, str]] = set()

    for report in run_dir.rglob("*.xml"):
        invoking = report.parent.name
        if not invoking:
            continue
        artifact = artifact_name(run_dir, report)
        seconds, report_cases = parse_report(report)
        times[invoking] += seconds
        cases[invoking].update((artifact, *case) for case in report_cases)
        if report_cases:
            reported.add((artifact, invoking, report.name))

    never_finished: set[str] = set()
    for log in run_dir.rglob("*.log"):
        # finished_coverage does not count the sub-shard of a "_toprint.log" either
        if not SHARD_LOG_RE.fullmatch(log.name) or log.name.endswith("_toprint.log"):
            continue
        artifact = artifact_name(run_dir, log)
        processes, tests = parse_log(log)
        never_finished.update(tests)
        for (invoking, name), (seconds, count) in processes.items():
            if (artifact, invoking, name) not in reported:
                times[invoking] += seconds
                cases[invoking].update((artifact, name, str(i)) for i in range(count))
    if never_finished:
        print(
            f"warning: {run_dir.name}: {len(never_finished)} test(s) never finished "
            "within the time limit and are not counted, skip them: "
            f"{' '.join(sorted(never_finished))}",
            file=sys.stderr,
        )

    # A file whose every report is empty tells us nothing -- a crashed or skipped
    # invocation, not a fast one. Dropping it here keeps it out of the merge
    # entirely, rather than letting a 0.0s "measurement" through and under-sizing
    # a shard. (75 of 572 directories in run 30213211196 look like this.)
    #
    # Files without logs (some custom handlers) are assumed to be complete.
    coverage = finished_coverage(run_dir)
    return {
        name: Observation(times[name], len(cases[name]), coverage.get(name, 1.0))
        for name in times
        if cases[name]
    }


def discover_run_dirs(artifacts_root: Path) -> list[Path]:
    """Find the per-run directories holding downloaded artifacts.

    ``refresh-test-times.yml`` downloads into ``artifacts/<run-id>/``, but a
    single hand-downloaded run is also useful, so fall back to treating the root
    itself as one run. That includes a root that holds the artifacts of one run:
    taking each for a run would give the median of a file's slices, not their sum.
    """
    run_dirs = sorted(d for d in artifacts_root.iterdir() if d.is_dir())
    if any(re.search(r"-test-\d+$|^python-(py|unit)test$", d.name) for d in run_dirs):
        return [artifacts_root]
    if run_dirs and any(d.rglob("*.xml") for d in run_dirs):
        return run_dirs
    return [artifacts_root]


def merge_observations(
    per_run: dict[str, list[Observation]],
) -> tuple[dict[str, float], int, list[str]]:
    """Collapse per-run observations into one time per file, dropping stubs.

    Runs that have all of a file are preferred. Without any, scale up what there
    is: tests are assigned to sub-shards by hash, so a sub-shard is a fair sample.
    Also returns the number of dropped observations and the scaled files.
    """
    merged: dict[str, float] = {}
    dropped = 0
    scaled = []

    for name, observations in per_run.items():
        usable = [o for o in observations if o.coverage > 0]
        complete = [o for o in usable if o.coverage > 0.999]
        candidates = [
            (o.seconds / o.coverage, o.cases / o.coverage) for o in complete or usable
        ]
        max_cases = max((count for _, count in candidates), default=0)
        kept = [
            seconds
            for seconds, count in candidates
            if count >= MIN_CASE_RATIO * max_cases
        ]
        dropped += len(observations) - len(kept)
        # Median, not mean: one pathological run should not move the estimate.
        if kept:
            merged[name] = statistics.median(kept)
            if not complete:
                scaled.append(name)

    return merged, dropped, sorted(scaled)


def collect(artifacts_root: Path, resolver: dict[str, str]) -> dict[str, float]:
    """Parse every run under ``artifacts_root`` into resolved per-file times."""
    per_run: dict[str, list[Observation]] = defaultdict(list)
    unresolved: set[str] = set()
    run_dirs = discover_run_dirs(artifacts_root)

    for run_dir in run_dirs:
        run_totals = aggregate_run(run_dir)
        if not run_totals:
            continue
        for sanitized, observation in run_totals.items():
            real_name = resolver.get(sanitized)
            if real_name is None:
                unresolved.add(sanitized)
                continue
            per_run[real_name].append(observation)
        print(
            f"{run_dir.name}: {len(run_totals)} invoking files, "
            f"{sum(o.seconds for o in run_totals.values()) / 3600:.1f}h",
            file=sys.stderr,
        )

    for name in sorted(unresolved):
        # Emitting the key anyway would look like data while matching nothing.
        print(f"warning: no test matches report dir {name!r}, dropping", file=sys.stderr)

    merged, dropped, scaled = merge_observations(per_run)
    print(
        f"\nmerged {len(merged)} files from {len(run_dirs)} run(s), "
        f"{sum(merged.values()) / 3600:.1f}h summed, "
        f"{dropped} truncated observation(s) dropped",
        file=sys.stderr,
    )
    if scaled:
        print(
            f"warning: {len(scaled)} file(s) never ran in full, scaled up from "
            f"the sub-shards that did: {' '.join(scaled)}",
            file=sys.stderr,
        )
    return merged


def load_existing(path: Path, build_env: str, test_config: str) -> dict[str, float]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        print(f"warning: ignoring unreadable {path}: {e}", file=sys.stderr)
        return {}
    return data.get(build_env, {}).get(test_config, {})


def drop_unknown(times: dict[str, float], known_tests: list[str]) -> dict[str, float]:
    """Drop files that PyTorch no longer has, which would be carried forever."""
    known = set(known_tests)
    unknown = sorted(set(times) - known)
    if unknown:
        print(
            f"dropping {len(unknown)} file(s) not in this PyTorch: {' '.join(unknown)}",
            file=sys.stderr,
        )
    return {k: v for k, v in times.items() if k in known}


def load_definitions(
    path: Path, wanted: list[str], provided: dict[str, Any]
) -> dict[str, Any]:
    """Execute ``wanted`` functions of a Python file, and what they refer to.

    For ``run_test.py``, which can't be imported without a built torch. Exits if
    a name is neither defined at the top level of the file nor in ``provided``,
    so that a change upstream is an error here and not a wrong estimate.
    """
    tree = ast.parse(path.read_text(), str(path))
    definitions: dict[str, ast.stmt] = {}
    others: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            definitions[node.targets[0].id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            definitions[node.target.id] = node
        elif not isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef)):
            others.append(node)

    needed: set[str] = set()
    todo = list(wanted)
    while todo:
        name = todo.pop()
        if name in needed or name in provided or hasattr(builtins, name):
            continue
        if name not in definitions:
            raise SystemExit(
                f"{path} has no top-level definition of {name!r}. It was likely "
                f"restructured upstream: update load_do_sharding in {__file__}."
            )
        needed.add(name)
        node = definitions[name]
        for child in ast.walk(node):
            if isinstance(child, ast.arg):
                child.annotation = None
            elif isinstance(child, ast.FunctionDef):
                child.returns = None
        names = [n for n in ast.walk(node) if isinstance(n, ast.Name)]
        local = {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
        local |= {n.id for n in names if isinstance(n.ctx, ast.Store)}
        todo += [n.id for n in names if n.id not in local]

    # Such as ``if ...: CI_SERIAL_LIST.append(...)``, which we would miss
    for node in others:
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and child.id in needed:
                raise SystemExit(
                    f"{path}:{node.lineno} may modify {child.id!r}, which "
                    f"load_do_sharding in {__file__} does not support."
                )

    body = [n for n in tree.body if any(definitions[name] is n for name in needed)]
    namespace = dict(provided)
    exec(compile(ast.Module(body, []), str(path), "exec"), namespace)  # noqa: S102
    return namespace


def find_custom_handlers(tree: ast.Module) -> set[str]:
    """The keys of CUSTOM_HANDLERS. Its values are most of ``run_test.py``."""
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "CUSTOM_HANDLERS"
            and isinstance(node.value, ast.Dict)
        ):
            return {ast.literal_eval(key) for key in node.value.keys if key}
    raise SystemExit("run_test.py no longer has a CUSTOM_HANDLERS dict")


def find_sort_by_time(tree: ast.Module) -> bool:
    """Whether ``run_test.py`` sorts the tests it runs by time before sharding."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "TestBatch"
            and len(node.args) == 3
            and ast.unparse(node.args[0]) == "'tests to run'"
        ):
            return ast.literal_eval(node.args[2])
    raise SystemExit("run_test.py no longer has a TestBatch('tests to run', ...)")


def load_do_sharding(pytorch_root: Path) -> Any:
    """A function from test times to per-shard estimates, as in ``run_test.py``."""
    sys.path.insert(0, str(pytorch_root))
    # Our runners have no accelerator, so don't let an installed torch (or one
    # that fails to load, in a checkout without a build) have a say.
    sys.modules["torch"] = None  # type: ignore[assignment]
    from tools.testing import test_selections  # noqa: PLC0415
    from tools.testing.discover_tests import TESTS  # noqa: PLC0415
    from tools.testing.test_run import ShardedTest, TestRun  # noqa: PLC0415

    all_shards: list[tuple[float, list[Any]]] = []

    def calculate_shards(*args: Any, **kwargs: Any) -> list[tuple[float, list[Any]]]:
        # do_sharding returns one shard, but we want them all
        all_shards[:] = test_selections.calculate_shards(*args, **kwargs)
        return all_shards

    path = pytorch_root / "test" / "run_test.py"
    tree = ast.parse(path.read_text(), str(path))
    sort_by_time = find_sort_by_time(tree)
    do_sharding = load_definitions(
        path,
        ["do_sharding"],
        {
            "os": os,
            # Only what is needed on a machine without accelerator: anything else
            # is an AttributeError
            "torch": SimpleNamespace(
                accelerator=SimpleNamespace(is_available=lambda: False),
                version=SimpleNamespace(hip=None),
            ),
            "TEST_CUDA": False,
            "TESTS": TESTS,
            "ShardedTest": ShardedTest,
            "NUM_PROCS": test_selections.NUM_PROCS,
            "NUM_PROCS_FOR_SHARDING_CALC": test_selections.NUM_PROCS_FOR_SHARDING_CALC,
            "calculate_shards": calculate_shards,
            "CUSTOM_HANDLERS": find_custom_handlers(tree),
        },
    )["do_sharding"]

    def estimate(times: dict[str, float], num_shards: int) -> list[float]:
        options = SimpleNamespace(shard=[1, num_shards], pytest_xdist_workers=None)
        # run_test.py passes the tests in alphabetical order
        selected = [TestRun(name) for name in sorted(times)]
        all_shards.clear()
        do_sharding(options, selected, times, {}, sort_by_time=sort_by_time)
        if len(all_shards) != num_shards:
            raise SystemExit("run_test.py's do_sharding no longer uses calculate_shards")
        return [total for total, _ in all_shards]

    return estimate


def shard_estimates(
    times: dict[str, float],
    num_shards: int,
    pytorch_root: Path,
    excluded: set[str] | None = None,
) -> list[float]:
    """Per-shard time estimates from PyTorch's own sharding algorithm.

    Runs ``do_sharding`` of ``run_test.py`` rather than reimplementing it, so the
    numbers reflect the serial/parallel split, xdist and pytest sub-sharding that
    CI will apply.
    """
    excluded = excluded or set()
    kept_times = {k: v for k, v in times.items() if k not in excluded}
    return load_do_sharding(pytorch_root)(kept_times, num_shards)


def load_actual(path: Path, num_shards: int) -> dict[int, float]:
    """Read ``{"<shard>": <job duration in seconds>}``. May have only some shards."""
    try:
        actual = {int(k): float(v) for k, v in json.loads(path.read_text()).items()}
    except (OSError, ValueError, TypeError, AttributeError) as e:
        raise SystemExit(f"can't read shard durations from {path}: {e}") from e
    if not actual or not all(1 <= shard <= num_shards for shard in actual):
        raise SystemExit(f"{path} must have shards between 1 and {num_shards}")
    return actual


def compare(estimates: list[float], actual: dict[int, float]) -> list[str]:
    """Predicted and actual time per shard, as lines of a table.

    The estimates only cover the testcases that ``run_test.py`` runs. The residual
    is all the rest: job setup, starting a Python process per file, and on some
    shards the other steps of test.sh. For these, take the ratio of the other
    shards as what ``run_test.py`` really needs, and report what is beyond that.
    """
    lines = ["shard  predicted   actual  residual  ratio"]
    ratios = []
    for shard, seconds in sorted(actual.items()):
        predicted = estimates[shard - 1]
        ratio = seconds / predicted if predicted else float("nan")
        if predicted and shard not in SHARDS_WITH_OTHER_STEPS:
            ratios.append(ratio)
        lines.append(
            f"{shard:5}  {predicted / 3600:8.2f}h  {seconds / 3600:6.2f}h  "
            f"{(seconds - predicted) / 3600:+7.2f}h  {ratio:5.2f}"
        )
    if not ratios:
        lines.append("no shard that only runs run_test.py, can't split the residual")
        return lines

    typical = statistics.median(ratios)
    lines.append(f"median ratio of shards that only run run_test.py: {typical:.2f}")
    for shard in SHARDS_WITH_OTHER_STEPS:
        if shard in actual:
            other = actual[shard] - typical * estimates[shard - 1]
            lines.append(
                f"shard {shard}, outside run_test.py: about {other / 3600:+.2f}h"
            )
    return lines


def compute_exclusions(
    times: dict[str, float],
    num_shards: int,
    budget_hours: float,
    pytorch_root: Path,
) -> list[str]:
    """Greedily drop the slowest files until every shard fits the budget.

    The RISC-V cost distribution is flat -- the worst file is only ~4.5% of total
    measured time -- so there is no small set of pathological tests to remove.
    Dropping longest-first is what keeps the excluded count minimal.
    """
    budget_seconds = budget_hours * 3600
    excluded: set[str] = set()
    candidates = sorted(times, key=lambda name: times[name], reverse=True)
    estimate = load_do_sharding(pytorch_root)

    for name in candidates:
        estimates = estimate(
            {k: v for k, v in times.items() if k not in excluded}, num_shards
        )
        if estimates and max(estimates) <= budget_seconds:
            break
        excluded.add(name)
        print(
            f"  excluding {name} ({times[name] / 60:.1f}min), "
            f"worst shard now {max(estimates) / 3600:.2f}h",
            file=sys.stderr,
        )

    return sorted(excluded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts",
        type=Path,
        help="directory of downloaded test-report artifacts (artifacts/<run-id>/...), "
        "required unless --compare is used",
    )
    parser.add_argument(
        "--pytorch",
        type=Path,
        required=True,
        help="path to a pytorch/pytorch checkout (for the test list and sharding)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test-times.json"),
        help="where to write test-times.json (default: %(default)s)",
    )
    parser.add_argument(
        "--merge-into",
        type=Path,
        help="carry forward times from this existing file for files not measured now",
    )
    parser.add_argument(
        "--build-environment",
        default=DEFAULT_BUILD_ENVIRONMENT,
        help="top-level key; must match BUILD_ENVIRONMENT in CI (default: %(default)s)",
    )
    parser.add_argument(
        "--test-config",
        default=DEFAULT_TEST_CONFIG,
        help="inner key; must match TEST_CONFIG in CI (default: %(default)s)",
    )
    parser.add_argument(
        "--exclusions",
        action="store_true",
        help="print the files to exclude to fit the budget, instead of writing JSON",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=10,
        help="shard count for --exclusions, --report and --compare (default: %(default)s)",
    )
    parser.add_argument(
        "--budget-hours",
        type=float,
        default=5.0,
        help="per-shard wall-clock target for --exclusions (default: %(default)s)",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print per-shard estimates for the resulting times",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        metavar="ACTUAL",
        help="instead of aggregating, compare the estimates for --times with the "
        'durations of the test jobs of a run, a JSON file like {"1": 15600, ...} '
        "with seconds per shard",
    )
    parser.add_argument(
        "--times",
        type=Path,
        default=Path("test-times.json"),
        help="the test times that the --compare run used (default: %(default)s)",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        metavar="TEST",
        help="files that the --compare run excluded with TESTS_TO_EXCLUDE",
    )
    args = parser.parse_args()

    if args.compare:
        known_tests = load_known_tests(args.pytorch)
        times = drop_unknown(
            load_existing(args.times, args.build_environment, args.test_config),
            known_tests,
        )
        if not times:
            raise SystemExit(f"no usable test times found in {args.times}")
        actual = load_actual(args.compare, args.num_shards)
        estimates = shard_estimates(
            times, args.num_shards, args.pytorch, set(args.exclude)
        )
        print("\n".join(compare(estimates, actual)))
        return

    if not args.artifacts:
        parser.error("--artifacts is required without --compare")
    if not args.artifacts.is_dir():
        raise SystemExit(f"--artifacts {args.artifacts} is not a directory")

    known_tests = load_known_tests(args.pytorch)
    resolver = build_name_resolver(known_tests)
    times = collect(args.artifacts, resolver)

    if args.merge_into:
        existing = load_existing(
            args.merge_into, args.build_environment, args.test_config
        )
        existing = drop_unknown(existing, known_tests)
        carried = {k: v for k, v in existing.items() if k not in times}
        if carried:
            print(
                f"carrying forward {len(carried)} file(s) not measured this time",
                file=sys.stderr,
            )
        times = {**carried, **times}

    if not times:
        raise SystemExit("no usable test times found; refusing to write an empty file")

    if args.exclusions:
        print(
            f"fitting {len(times)} files into {args.num_shards} shards "
            f"under {args.budget_hours}h:",
            file=sys.stderr,
        )
        excluded = compute_exclusions(
            times, args.num_shards, args.budget_hours, args.pytorch
        )
        remaining = shard_estimates(times, args.num_shards, args.pytorch, set(excluded))
        print(
            f"\nexcluded {len(excluded)} of {len(times)} files; "
            f"worst shard {max(remaining) / 3600:.2f}h",
            file=sys.stderr,
        )
        # stdout stays machine-readable: exactly what TESTS_TO_EXCLUDE wants.
        print(" ".join(excluded))
        return

    payload: dict[str, Any] = {
        args.build_environment: {
            args.test_config: {k: round(v, 3) for k, v in sorted(times.items())}
        }
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.output} with {len(times)} files", file=sys.stderr)

    if args.report:
        estimates = shard_estimates(times, args.num_shards, args.pytorch)
        for i, total in enumerate(estimates, 1):
            print(f"  shard {i}/{args.num_shards}: {total / 3600:.2f}h", file=sys.stderr)
        print(f"  worst: {max(estimates) / 3600:.2f}h", file=sys.stderr)


if __name__ == "__main__":
    main()
