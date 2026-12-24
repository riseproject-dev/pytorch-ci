# RISC-V testing: progress log

Working log for enabling PyTorch tests on the `ubuntu-24.04-riscv-rvv` runners.
All work happens on the `testing` branch.

Pinned PyTorch ref: `refs/tags/trunk/b8d5de89be9232ac3e9822602cddff76b3621070`
(last known good build, run 48547275755, 2026-12-10).

## Milestones

- [x] M0: `testing` branch, pinned PyTorch ref
- [ ] M1: runner access (probe job in `ci.yml`)
- [ ] M2: tests running on RVV, even if red
- [ ] M3: green build and tests, twice
- [ ] M4: shard balancing (`tools/aggregate_test_times.py`)
- [ ] M5: README and summary of disabled tests

## Known issues

- `aggregate_test_times.py` treats every file as serial when estimating shards;
  `run_test.py` runs most of them 3 at a time. Estimates are about 2.8x too high.

## Runs

| Date | Run | Purpose | Result |
| --- | --- | --- | --- |
