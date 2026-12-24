# RISC-V testing: progress log

Working log for enabling PyTorch tests on the `ubuntu-24.04-riscv-rvv` runners.
All work happens on the `testing` branch.

Pinned PyTorch ref: `refs/tags/trunk/b8d5de89be9232ac3e9822602cddff76b3621070`
(last known good build, run 48547275755, 2026-12-10).

## Milestones

- [x] M0: `testing` branch, pinned PyTorch ref
- [x] M1: runner access (probe job in `ci.yml`)
- [ ] M2: tests running on RVV, even if red
- [ ] M3: green build and tests, twice
- [ ] M4: shard balancing (`tools/aggregate_test_times.py`)
- [ ] M5: README and summary of disabled tests

## Runners

`ubuntu-24.04-riscv-rvv`: SpacemiT K1 (X60, RVV 1.0), 8 cores, 16 GB RAM, no
swap, about 32 GB free disk, Docker 28. Builds stay on `ubuntu-24.04-riscv`.

## Running it

Dispatch `ci.yml` on `testing` with `enable-tests=true`. `shards` picks a subset
and `build-run-id` reuses the build of an earlier run of the same ref (kept 14
days). A new dispatch for a ref cancels the one in progress for that ref.

## Skipping tests

List them, with a reason, in `tools/riscv_skips.toml`: single tests by exact node
id, or whole files. A pytest plugin (`tools/riscv_skips.py`) skips them. Entries
which match no test give a warning on the shard that ran their file.

To see what failed in a run:

    gh run download <run-id> -D reports -p '*-test-*'
    python3 tools/summarize_test_reports.py reports --skips tools/riscv_skips.toml

## Known issues

- A test that crashes or times out leaves no report, and neither do the tests
  that passed before it in the same process. Crashes are only in the logs.
- `python test_custom_ops.py` and `test_custom_backend.py` (shard 2) run with
  unittest, and the C++ tests are binaries: `riscv_skips.toml` does not cover them.
- `aggregate_test_times.py` treats every file as serial when estimating shards;
  `run_test.py` runs most of them 3 at a time. Estimates are about 2.8x too high.

## Runs

| Date | Run | Purpose | Result |
| --- | --- | --- | --- |
| 2026-12-24 | 51628109887 | Probe the RVV label | Passed, picked up in about 1 min |
