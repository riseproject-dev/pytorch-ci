# Testing PyTorch on RISC-V

How the tests of `ci.yml` work on RISC-V, and what to know when they fail. The disabled tests
are in [disabled-tests.md](disabled-tests.md).

The tests pass with PyTorch b8d5de89be9232ac3e9822602cddff76b3621070, apart from the disabled ones.

## Runners

Tests run on `ubuntu-24.04-riscv-rvv`: SpacemiT K1 (X60, RVV 1.0), 8 cores, 16 GB RAM, no swap,
about 32 GB free disk. The builds to test run on `ubuntu-24.04-riscv-rva23-xlarge`. They are plain rv64gc, so
they run on the K1 too, but the PyTorch code itself is not vectorized.

A runner can lose its connection in the middle of a shard ("lost communication with the server").
That says nothing about the tests: use "Re-run failed jobs".

## Running the tests

Dispatch `ci.yml` with `test-runners=ubuntu-24.04-riscv-rvv`, and
`build-runners=ubuntu-24.04-riscv-rva23-xlarge` for a faster build. A shard takes about 10 h.

- `test-shards` picks a subset, such as `[3]`.
- `build-run-id` reuses the build of an earlier run of the same ref, kept for 14 days.
- A new dispatch cancels the run in progress for the same ref and the same `test-shards`. Runs of
  different `test-shards` go side by side, so a single shard can be fixed and started again
  without waiting for the others.

## Balancing the shards

`test-times.json` and the constants of `tools/aggregate_test_times.py` decide which tests go to
which shard. Changing them, or adding an `[[exclude]]` to `riscv_skips.toml`, moves tests between
shards, so run all shards again afterwards. `THRESHOLD` (length above which a file is split) and
`OTHER_STEPS` (time of the C++ and other tests of shards 1 and 2) must match `ci.yml`.

To check the estimates for a run against its job durations, using the
`test-times.json` and `TESTS_TO_EXCLUDE` (as `--exclude`) of that run:

```sh
gh run view "$id" --json jobs --jq '[.jobs[]
  | select(.conclusion == "success" or .conclusion == "failure")
  | {key: (.name | capture("riscv64-py3.12 \\((?<n>[0-9]+)\\)$").n),
     value: ((.completedAt | fromdate) - (.startedAt | fromdate))}] | from_entries' > actual.json
python3 tools/aggregate_test_times.py --pytorch pytorch --compare actual.json
```

`--measured new-times.json` keeps the shards of that run but estimates them with the
times it gave, which tells old times from a wrong model.

## Skipping tests

List them, with a reason, in `riscv_skips.toml`: single tests by exact node
id, or whole files. A pytest plugin (`tools/riscv_skips.py`) skips them. Entries
which match no test give a warning on the shard that ran their file.

To see what failed in a run:

    gh run download <run-id> -D reports -p '*-test-*'
    python3 tools/summarize_test_reports.py reports --skips riscv_skips.toml

## Good to know

- `ci.yml` edits a few PyTorch files before the tests, mostly to raise time limits that are too
  short for the K1. Each edit has a comment. `test.sh` fails on a modified checkout, so each edited
  file must also be in the `git update-index --assume-unchanged` line.
- A pytest process may take 90 min. `run_test.py` continues a longer one in a new process.
  `summarize_test_reports.py` lists the test it stopped as "cut off", which is not flaky.
- `test.sh` stops when Python tests fail, so the C++ tests of shards 1 and 2 only run when the
  Python tests of that shard pass.
- `riscv_skips.toml` only covers pytest. The C++ tests are binaries, and `test_custom_ops.py` and
  `test_custom_backend.py` (shard 2) run with unittest.
- A test process that crashes or times out writes no report, not even for the tests that passed
  before. `aggregate_test_times.py` takes their times from the logs, which lack setup and teardown,
  and leaves out tests that never finish, with a warning. `summarize_test_reports.py` does not count
  the tests that passed before a crash.
- The estimates do not include the setup of a job, about 30 min.
