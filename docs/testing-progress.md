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

To check the estimates for a run against its job durations, using the
`test-times.json` and `TESTS_TO_EXCLUDE` (as `--exclude`) of that run:

```sh
gh run view "$id" --json jobs --jq '[.jobs[]
  | select(.conclusion == "success" or .conclusion == "failure")
  | {key: (.name | capture("riscv64-py3.12 \\((?<n>[0-9]+)\\)$").n),
     value: ((.completedAt | fromdate) - (.startedAt | fromdate))}] | from_entries' > actual.json
python3 tools/aggregate_test_times.py --pytorch pytorch --compare actual.json
```

## Known issues

- The estimates of `aggregate_test_times.py` only cover testcases. Job setup,
  Python startup and the C++ and other steps of `test.sh` on shards 1 and 2 come on
  top; `--compare` shows how much.
- A test process that crashes or times out writes no report, so `test-times.json`
  misses the tests that ran before the crash.

## Runs

| Date | Run | Purpose | Result |
| --- | --- | --- | --- |
| 2026-12-24 | 51628109887 | Probe the RVV label | Passed, picked up in about 1 min |
