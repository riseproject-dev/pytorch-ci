#!/usr/bin/env python3
"""Summarise the test reports of one ci.yml run.

Point it at a directory of downloaded ``*-test-*`` artifacts, that is copies of
PyTorch's ``test/test-reports``:

    python-pytest/<test file, with dots>/*.xml   one per pytest process
    <test file>_<shard>_<random>_.log            output of a finished test file
    <test file>_<shard>_<random>_toprint.log     same, for one that did not finish

``run_test.py`` retries a failure in the same process first, which adds <rerun>
elements to its <testcase>, then twice in new processes, which adds reports. A
test failed if none of its attempts passed, and is flaky if one did. It is not
flaky if the only problem was the time limit of the process, which is for all of its
tests together: the one that happened to run when it was reached is retried too.

A process that crashes or times out writes no report, so these failures only
appear in the logs, and the tests that passed before a crash are not counted.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any


MAX_GROUPS = 15
MAX_TESTS = 3
MAX_MESSAGE = 160

ERROR_LINE = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)\b")
EXIT_CODE = re.compile(r"Got exit code (-?\d+(?: \(\w+\))?)$")
TIMED_OUT = "TIMED OUT: "
TIMEOUT_CODE = "124"
CONSISTENT = "FAILED CONSISTENTLY: "
RECOVERED = "The following tests failed and then succeeded when run in a new process"


def clean(text: str, limit: int = 300) -> str:
    """Untrusted text as one short line that is inert in a markdown code span."""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    text = text.replace("`", "'")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def normalize(message: str) -> str:
    """The first line of an error, without what varies between tests."""
    lines = [line for line in message.splitlines() if line.strip()] or ["(no message)"]
    line = lines[0][:2000]
    if line.rstrip().endswith(":") and len(lines) > 1:
        line += " " + lines[1][:2000]
    line = re.sub(r"0x[0-9a-fA-F]+", "ADDR", line)
    line = re.sub(r"/tmp/[^\s'\"]+", "/tmp/PATH", line)
    line = re.sub(r"(?<![\w.])\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", "N", line)
    return clean(line, MAX_MESSAGE)


def node_id(case: ET.Element, directory: str) -> str:
    """The pytest node id, as riscv_skips.toml wants it."""
    file, cls, name = (case.get(k) or "" for k in ("file", "classname", "name"))
    if not file.endswith(".py"):
        return f"{cls}::{name}"
    # PyTorch takes the last part of the module for a class if there is none
    module = f"{file[:-3]}/{cls}".removeprefix("test/")
    if module.replace("/", ".") == directory:
        return f"test/{module}.py::{name}"
    return f"test/{file}::{cls}::{name}"


class Summary:
    def __init__(self) -> None:
        # Per test: outcomes seen, and message of the last failed attempt
        self.outcomes: dict[str, set[str]] = defaultdict(set)
        self.messages: dict[str, str] = {}
        self.crashes: dict[str, str] = {}
        self.recovered: set[str] = set()
        self.timed_out: set[str] = set()
        self.incomplete: list[str] = []
        self.skips: dict[str, set[str]] = {"applied": set(), "stale": set()}

    def add_xml(self, path: Path, name: str) -> None:
        try:
            with path.open("rb") as f:
                # JUnit has none, and they can expand to a lot
                if b"<!DOCTYPE" in f.read(4096):
                    raise ET.ParseError("unexpected DOCTYPE")
            for _, case in ET.iterparse(path):
                if case.tag == "testcase":
                    self.add_case(case, node_id(case, path.parent.name))
                    case.clear()
        except (ET.ParseError, OSError, ValueError) as e:
            self.incomplete.append(f"{name}: {e}")

    def add_case(self, case: ET.Element, test: str) -> None:
        outcomes = self.outcomes[test]
        final = "passed"
        for child in case:
            if child.tag in ("failure", "error", "rerun"):
                self.messages[test] = normalize(child.get("message") or child.text or "")
                outcomes.add("failed")
            if child.tag in ("failure", "error"):
                final = "failed"
            elif child.tag == "skipped" and final == "passed":
                final = "skipped"
        outcomes.add(final)

    def add_log(self, path: Path, name: str) -> None:
        if path.name.endswith("_toprint.log"):
            self.incomplete.append(f"{name}: still running when the job stopped")
        code = error = running = ""
        codes: set[str] = set()  # of the attempts at the current test
        with path.open(errors="replace") as f:
            for line in f:
                if m := EXIT_CODE.match(line):
                    code = m[1]
                    if code != "0":
                        codes.add(code)
                        continue
                    if codes == {TIMEOUT_CODE}:
                        self.timed_out.add(running)
                    codes.clear()
                elif line.startswith(TIMED_OUT):
                    running = line.removeprefix(TIMED_OUT).strip()
                elif line.startswith(CONSISTENT):
                    reason = "timed out" if codes == {TIMEOUT_CODE} else f"exit code {code}"
                    self.crashes[line.removeprefix(CONSISTENT).strip()] = reason
                    codes.clear()
                elif line.startswith("No stepcurrent file found"):
                    self.crashes[path.name] = f"no test ran, exit code {code}: {error}"
                elif line.startswith(RECOVERED):
                    self.recovered.update(re.findall(r"'(test/[^']+)'", line))
                elif ERROR_LINE.match(line):
                    error = normalize(line)

    def add_skips(self, path: Path) -> None:
        for line in path.read_text(errors="replace").splitlines():
            status, _, test = line.partition("\t")
            if status in self.skips:
                self.skips[status].add(test)

    def add_dir(self, root: Path) -> None:
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            name = str(path.relative_to(root))
            if path.name == "riscv-skips.log":
                self.add_skips(path)
            elif path.suffix == ".xml":
                self.add_xml(path, name)
            elif path.suffix == ".log":
                self.add_log(path, name)

    def group(self, tests: dict[str, str]) -> list[dict[str, Any]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for test, message in tests.items():
            groups[clean(message, MAX_MESSAGE)].append(clean(test))
        return [
            {"message": message, "count": len(names), "tests": sorted(names)}
            for message, names in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0]))
        ]

    def result(self, listed: list[str]) -> dict[str, Any]:
        failed, flaky = {}, {}
        for test, outcomes in self.outcomes.items():
            if "failed" in outcomes:
                (flaky if "passed" in outcomes else failed)[test] = self.messages[test]
        # What the reports already explain is not a crash
        crashed = {t: m for t, m in self.crashes.items() if t not in failed}
        timed_out = {}
        for test in self.recovered - flaky.keys():
            if test in self.timed_out:
                timed_out[test] = "running when its process reached the time limit"
            else:
                flaky[test] = "crashed or timed out, then passed in a new process"
        for test in crashed:
            flaky.pop(test, None)
        return {
            "totals": {
                "reported": len(self.outcomes),
                "failed": len(failed),
                "crashed": len(crashed),
                "flaky": len(flaky),
                "cut off": len(timed_out),
                "skipped": sum(o == {"skipped"} for o in self.outcomes.values()),
                "riscv64 skips": len(self.skips["applied"]),
            },
            "failed": self.group(failed),
            "crashed": self.group(crashed),
            "flaky": self.group(flaky),
            "cut off": self.group(timed_out),
            "incomplete": [clean(name) for name in self.incomplete],
            "stale skips": sorted(clean(t) for t in self.skips["stale"]),
            "unused skips": [clean(t) for t in listed if t not in self.skips["applied"]],
        }


TITLES = {
    "failed": "Failed consistently",
    "crashed": "Crashed or timed out consistently",
    "flaky": "Flaky (passed when retried)",
    "cut off": "Cut off by the time limit of the process, then passed (not flaky)",
    "incomplete": "Truncated or unfinished",
    "stale skips": "Stale skips (no such test in the file)",
    "unused skips": "Unused skips (stale, or in a file or shard that is not in these reports)",
}


def shorten(result: dict[str, Any]) -> dict[str, Any]:
    """Cap the lists, saying how much is left out."""
    short: dict[str, Any] = {"totals": result["totals"], "omitted": {}}
    for key in TITLES:
        items = result[key][:MAX_GROUPS]
        if len(items) < len(result[key]):
            short["omitted"][key] = len(result[key]) - len(items)
        short[key] = [
            {**i, "tests": i["tests"][:MAX_TESTS]} if isinstance(i, dict) else i
            for i in items
        ]
    return short


def to_markdown(result: dict[str, Any]) -> str:
    lines = [", ".join(f"{count} {name}" for name, count in result["totals"].items())]
    for key, title in TITLES.items():
        if not result[key]:
            continue
        lines += ["", f"### {title}", ""]
        for item in result[key]:
            if isinstance(item, str):
                lines.append(f"- `{item}`")
                continue
            lines.append(f"- {item['count']}x `{item['message']}`")
            lines += [f"  - `{test}`" for test in item["tests"]]
            if more := item["count"] - len(item["tests"]):
                lines.append(f"  - and {more} more")
        if more := result.get("omitted", {}).get(key):
            lines.append(f"- and {more} more, see `--all`")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path, help="directory of downloaded artifacts of one run")
    parser.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    parser.add_argument("--all", action="store_true", help="list every group and test")
    parser.add_argument(
        "--skips", type=Path, help="riscv_skips.toml, to list its entries that were not used"
    )
    args = parser.parse_args()
    if not args.reports.is_dir():
        raise SystemExit(f"{args.reports} is not a directory")

    listed: list[str] = []
    if args.skips:
        groups = tomllib.loads(args.skips.read_text()).get("skip", [])
        listed = [test for group in groups for test in group["tests"]]

    summary = Summary()
    summary.add_dir(args.reports)
    if not summary.outcomes:
        print("warning: no test reports found", file=sys.stderr)
    result = summary.result(listed)
    if not args.all:
        result = shorten(result)
    print(json.dumps(result, indent=1) if args.json else to_markdown(result))


if __name__ == "__main__":
    main()
