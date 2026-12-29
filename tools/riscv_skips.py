#!/usr/bin/env python3
"""Skip the tests listed in ``riscv_skips.toml`` when running on riscv64.

This file is two things:

- A pytest plugin. ci.yml copies it, with the list, next to the installed torch
  and sets ``PYTEST_PLUGINS=riscv_skips``, so that every pytest process loads it,
  including the ones ``run_test.py`` and the tests themselves start.
- A command, which checks the list against a PyTorch checkout and prints the
  ``TESTS_TO_EXCLUDE=...`` line that ``.ci/pytorch/test.sh`` reads.

An entry that matches nothing in a file that was collected is stale. The plugin
records those, and the entries it applied, in ``test/test-reports/riscv-skips.log``.

PyTorch's own disabled-tests list still applies. It is not used for our entries
because it matches on a prefix of the class name whatever the file, ignores tests
which do not call ``TestCase.setUp``, and is downloaded again every 3 hours.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


# Where ci.yml copies the list for the plugin, and where it is in this repository
PLUGIN_SKIPS_FILE = Path(__file__).with_suffix(".toml")
REPO_SKIPS_FILE = Path(__file__).resolve().parents[1] / "riscv_skips.toml"
LOG_NAME = "riscv-skips.log"
NODE_ID = re.compile(r"(test/[\w/.-]+\.py)::\S.*")


def load(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """The ``{node id: reason}`` to skip and ``{file: reason}`` to exclude."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    if unknown := data.keys() - {"skip", "exclude"}:
        raise ValueError(f"{path}: unknown tables: {sorted(unknown)}")

    result: list[dict[str, str]] = []
    for table, key in (("skip", "tests"), ("exclude", "files")):
        reasons: dict[str, str] = {}
        for group in data.get(table, []):
            if group.keys() != {"reason", key}:
                raise ValueError(f"{path}: [[{table}]] needs `reason` and `{key}`: {group}")
            reason, names = group["reason"], group[key]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{path}: [[{table}]] has an empty reason: {names}")
            if not isinstance(names, list):
                raise ValueError(f"{path}: `{key}` must be a list: {names}")
            for name in names:
                if name in reasons:
                    raise ValueError(f"{path}: duplicate entry: {name}")
                if table == "skip" and not NODE_ID.fullmatch(name):
                    raise ValueError(f"{path}: not a node id (test/<file>.py::<test>): {name}")
                reasons[name] = " ".join(reason.split())
        result.append(reasons)
    return result[0], result[1]


class SkipPlugin:
    def __init__(self, config: pytest.Config, skips: dict[str, str]) -> None:
        self.config = config
        self.skips = skips

    def log(self, status: str, node_ids: list[str]) -> None:
        reports = self.config.rootpath / "test" / "test-reports"
        if node_ids and reports.is_dir():
            # Several processes append to it, keep it to one write
            with (reports / LOG_NAME).open("a") as f:
                f.write("".join(f"{status}\t{node_id}\n" for node_id in node_ids))

    # A wrapper, to see the tests before sharding and other filters drop some
    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[Any]) -> Iterator[None]:
        # Only whole files tell which entries are stale, not `file.py::test`
        if not any("::" in arg for arg in self.config.args):
            collected = {item.nodeid for item in items}
            files = {node_id.split("::")[0] for node_id in collected}
            self.log(
                "stale",
                [s for s in self.skips if s.split("::")[0] in files and s not in collected],
            )
        yield

    # Not a skip mark: PyTorch's conftest.py deselects the tests that have one, and
    # they would be missing from the reports.
    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: Any) -> None:
        if reason := self.skips.get(item.nodeid):
            self.log("applied", [item.nodeid])
            pytest.skip(f"Skipped on riscv64: {reason}")


def pytest_configure(config: pytest.Config) -> None:
    try:
        skips, _ = load(PLUGIN_SKIPS_FILE)
    except (OSError, ValueError) as e:
        raise pytest.UsageError(f"riscv_skips: {e}") from e
    config.pluginmanager.register(SkipPlugin(config, skips), "riscv_skips_plugin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pytorch", type=Path, required=True, help="path to a pytorch checkout")
    parser.add_argument("--skips", type=Path, default=REPO_SKIPS_FILE)
    args = parser.parse_args()

    skips, excludes = load(args.skips)
    sys.path.insert(0, str(args.pytorch))
    from tools.testing.discover_tests import TESTS  # noqa: PLC0415

    # Refs differ in which files they have, so a missing one is not an error. It
    # must be dropped though, as run_test.py rejects the files it does not know.
    for name in sorted({s.split("::")[0] for s in skips}):
        if not (args.pytorch / name).is_file():
            print(f"::warning::riscv_skips.toml: no such file, stale: {name}", file=sys.stderr)
    for name in excludes.keys() - set(TESTS):
        print(f"::warning::riscv_skips.toml: no such test file, stale: {name}", file=sys.stderr)
    print("TESTS_TO_EXCLUDE=" + " ".join(name for name in excludes if name in TESTS))


if __name__ == "__main__":
    main()
