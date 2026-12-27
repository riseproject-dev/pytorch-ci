# RISC-V testing: progress log

Working log for enabling PyTorch tests on the `ubuntu-24.04-riscv-rvv` runners.
All work happens on the `testing` branch.

Pinned PyTorch ref: `refs/tags/trunk/b8d5de89be9232ac3e9822602cddff76b3621070`
(last known good build, run 48547275755, 2026-12-10).

## Milestones

- [x] M0: `testing` branch, pinned PyTorch ref
- [x] M1: runner access
- [ ] M2: tests running on RVV, even if red
- [ ] M3: green build and tests, five clean runs in a row of each shard
- [ ] M4: shard balancing (`tools/aggregate_test_times.py`)
- [ ] M5: README and summary of disabled tests

## Runners

`ubuntu-24.04-riscv-rvv`: SpacemiT K1 (X60, RVV 1.0), 8 cores, 16 GB RAM, no
swap, about 32 GB free disk, Docker 28. Builds run on
`ubuntu-24.04-riscv-rva23-xlarge` (on `ubuntu-24.04-riscv` up to run 51631141269).

The runner scheduler allows `riseproject-dev` 40 workers across all pools, on
purpose. Shards can stay queued while K1 machines are free, for example when
`python-wheels` is busy. Nothing to fix here, they start when slots free up.

## Running it

Dispatch `ci.yml` on `testing` with `enable-tests=true`. `test-shards` picks a subset
and `build-run-id` reuses the build of an earlier run of the same ref (kept 14
days). A new dispatch for a ref cancels the one in progress for that ref and the
same `test-shards`.

Until all shards are green, each shard gets its own run (`test-shards=[3]`), so that
it can be fixed and started again, or re-run after a lost runner, without waiting for
the others. Never start a shard that is still running: that would cancel it.

A shard is done after five clean runs in a row, to root out flakiness:

- Clean means that the shard is green at the first attempt. A test that passes when
  run_test.py retries it is fine.
- A shard that fails is not clean, even if it passes when re-run: the failure is fixed
  or skipped, and the count of that shard starts again at 0. Fixes for other shards do
  not change it.
- A lost runner or a failed checkout says nothing about the tests: it does not reset the
  count, and the re-run counts as a new run.

| Shard | Clean runs in a row | Runs |
|---|---|---|
| 1 | 0 | |
| 2 | 0 | |
| 3 | 0 | |
| 4 | 0 | |
| 5 | 0 | |
| 6 | 0 | |
| 7 | 0 | |
| 8 | 0 | |
| 9 | 0 | |
| 10 | 0 | |

Do not use `[[exclude]]` in `riscv_skips.toml` or change `test-times.json` meanwhile:
both move tests between shards.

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
times it gave, which tells old times from a wrong model. Add `--threshold 600` for runs
from before `ci.yml` changed `THRESHOLD`, the length above which `run_test.py` splits a
file. It is 30 min now: a piece costs about 1.5 min to start.

## Skipping tests

List them, with a reason, in `tools/riscv_skips.toml`: single tests by exact node
id, or whole files. A pytest plugin (`tools/riscv_skips.py`) skips them. Entries
which match no test give a warning on the shard that ran their file.

To see what failed in a run:

    gh run download <run-id> -D reports -p '*-test-*'
    python3 tools/summarize_test_reports.py reports --skips tools/riscv_skips.toml

## Known issues

- RISC-V bugs found, to fix upstream: float to int64 casts of NaN and inf give
  INT64_MAX, where x86 gives INT64_MIN. `matrix_exp` of NaN hangs, and float16
  `histc` corrupts the heap. The tests are skipped, the bugs are still there.
- RISC-V gap: PyTorch reports an L1 cache size of 0, so Inductor's C++ GEMM template
  rejects it. About 18 more tests of `test_cpu_select_algorithm.py` should fail for
  this. A fallback in `aten/src/ATen/cpu/Utils.cpp` should fix them all (untested on
  a K1), but `ci.yml` applies no PyTorch patches today.
- `test.sh` stops when the Python tests fail, so the C++ tests of shards 1 and 2 have
  never run here. Expect new failures from them once the Python tests are green.
- `run_test.py` limits each pytest process to 30 min. On the K1 many pieces exceeded
  it and continued in a new process, and some opinfo tests never finished. `ci.yml`
  now raises it to 90 min (not tried yet). Tests cut off this way are not flaky:
  `summarize_test_reports.py` lists them as "cut off".
- The estimates of `aggregate_test_times.py` cover the pytest sessions and the start of
  their processes. Job setup (about 30 min) and the C++ and other steps of `test.sh` on
  shards 1 and 2 (98 and 36 min) come on top, and the sharding does not know them.
- A test process that crashes or times out writes no report, not even for the
  tests that passed before. `aggregate_test_times.py` takes their times from the
  logs, which lack setup and teardown. It leaves out tests that never finish within
  the limit, with a warning: skip them. `summarize_test_reports.py` does not count
  the tests that passed before a crash.
- `python test_custom_ops.py` and `test_custom_backend.py` (shard 2) run with
  unittest, and the C++ tests are binaries: `riscv_skips.toml` does not cover them.

## Runs

| Date | Run | Purpose | Result |
| --- | --- | --- | --- |
| 2026-12-24 | 51628109887 | Probe the RVV label | Passed, picked up in about 1 min |
| 2026-12-24 | 51628475124 | Build, then shard 3 on RVV | Failed in checkout: GitHub HTTP 429 |
| 2026-12-24 | 51631141269 | Build, then shard 3 on RVV | Build 1h48m. Shard 3: 11h53m (estimate was 4.3h), 195 test-file runs, 8 tests failed in 7 files, skipped with reasons |
| 2026-12-25 | 51748515266 | Other nine shards, build of 51631141269 | 1: 7h49m, 11 tests failed, C++ tests not reached. 4: about 11h30m, 7 failed. 8: 11h28m, 18 failed. The others were lost at about 15:23 UTC, when their K1 machines dropped off the network together. |
| 2026-12-25 | 51748515266, attempt 2 | "Re-run failed jobs" at 22:08 UTC: all nine shards, at the old commit 8cc31bf, so without the newer skips and time limit | Running. 4: lost at 03:21 UTC on 2026-12-26, when its machine stopped responding (already triaged from attempt 1). 1: lost the same way at 04:13 UTC, on iscas-k1-001 (also triaged already). Machines of the others: 2 k1-006, 5 k1-015, 6 k1-008, 7 k1-009, 8 k1-007, 9 k1-016, 10 k1-002. 9: 11h21m, 9 failed: 6 skipped, 2 caused by our test-times.json having no top-level default (fixed in ci.yml), 1 left to the longer time limit. 7: 11h42m, 14 failed. 8: 11h57m, the same 18 as in attempt 1. 10: 11h37m, 7 failed. 6: 12h37m, 27 failed, of which 21 hit a 45 s limit in test_fx_graph_runnable.py (ci.yml now raises it to 600 s). 2: 13h09m, 6 failed, C++ tests not reached. 5: cut off at 24h, 13.5h of it in test_typing (mypy without a compiled riscv64 wheel, 20 tests skipped), plus 4 failures in test_dataloader (60 s limit for a child process, ci.yml raises it to 300 s); serial tests not reached. All others triaged: 12 slow tests of shards 4 to 10 are estimated at 28 to 48 min and left to the longer limit |
| 2026-12-26 | 51924912955 | Build only, first on `ubuntu-24.04-riscv-rva23-xlarge`. Dispatched with the plain SHA as ref, so it does not cancel the run above | Passed in 26 min, with 99.96% sccache hits. All binaries are plain rv64gc, so they run on the K1s but have no vector code of their own. Artifact kept until 2027-01-09 |
| 2026-12-26 | 51949636123 | First full round: all ten shards at bc8291a, with 66 skips and all fixes, build of 51924912955 | Started at 12:45 UTC. Cannot be green: ci.yml's own edits of three PyTorch files made test.sh fail its clean checkout check after the Python tests (fixed for the next round with assume-unchanged). 1: 5h33m, 26653 tests reported, none failed, stopped by that check before the C++ tests. 4 (10h04m), 6 (9h59m, 1 flaky) and 10 (9h59m): no failed tests, only that check. The limits of 90 min per process and 600 s in test_fx_graph_runnable are enough. 5 (10h55m): only the 4 test_dataloader failures, not fixed yet in that commit; test_typing passed, its mypy step takes 66 min. 8 (10h36m): no failed tests, test_precompile was cut off at 90 min and passed when continued. 2 (11h39m): no failed tests, functorch/test_control_flow was cut off at 90 min and passed when continued. 9 (9h55m): no failed tests, functorch/test_vmap was cut off at 90 min and passed when continued. 7 (10h03m): no failed tests, functorch/test_control_flow was cut off at 90 min and passed when continued. 3 (10h27m): no failed tests. Not counted towards the five clean runs |
| 2026-12-26 | 51990575453 | One-off at 9ef9578: only what test.sh runs after the Python tests on shards 1 and 2 (C++ tests), past any failure. Its conclusion means nothing, read the log | Shard 1 part 2h04m with setup (test_api 20 min, static_runtime_test 57 min), shard 2 part 1h01m. About 3500 tests, 3 failed: StaticRuntime.QuantizedLinear, QuantizedLinearDynamicFp16 and QuantizedLinearReluDynamicFp16 (no quantized engine), now excluded in ci.yml. static_runtime_test needs more than the 30 minutes that run_test.py allows (3 h since 4f8f297) |
| 2026-12-26 | One run per shard | 1: 52008626950 (e9d6366). 5: 52019582085 (d9c27b3). 4: 52023107899, 10: 52023107714 (d9c27b3). 6: 52023200474 (6d04e5d). 8: 52026798916. 2: 52037232626. 9: 52040627434. 7: 52044041275. 3: 52047362281 | Running |
