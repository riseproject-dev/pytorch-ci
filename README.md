# pytorch-ci

Out-of-tree CI for PyTorch on RISC-V.

## Overview

This repository is a downstream CI for [pytorch/pytorch](https://github.com/pytorch/pytorch), registered as a [PyTorch Out-of-Tree CI](https://github.com/pytorch/pytorch/blob/main/.github/allowlist.yml#L40).

The relay mechanism is defined in [RFC #90](https://github.com/pytorch/rfcs/pull/90), which describes the Cross-Repo CI Relay (CRCR) architecture: GitHub webhooks from `pytorch/pytorch` are forwarded via `repository_dispatch` events to registered downstream repositories at increasing trust levels (L1–L4).

## Workflows

### `dispatch.yml` — Dispatch receiver

Listens for `repository_dispatch` (push) events forwarded by the CRCR relay from `pytorch/pytorch`:

- The `ciflow/riscv64` label is applied: triggers `ci.yml`, built on `ubuntu-24.04-riscv-rva23-xlarge` and tested on `ubuntu-24.04-riscv-rvv`
- A release tag (`v*.*.*`, `-rc*` included) is pushed: triggers `manywheel.yml`, built on `ubuntu-24.04-riscv-rva23-xlarge`

### `ci.yml` — Build and test pipeline

Triggered by the dispatch receiver (or manually via `workflow_dispatch`) with a `ref` of `pytorch/pytorch`. The other inputs are optional:

| Input | Default | Meaning |
|---|---|---|
| `build-runners` | `ubuntu-24.04-riscv` | Label of the runners to build on |
| `test-runners` | none | Label of the runners to test on. Without it, the tests are not run |
| `test-shards` | all ten | Shards to run, as a JSON list such as `[3]` |
| `build-run-id` | none | Skip the build and test the one of this earlier `ci.yml` run, of the same `ref` and at most 14 days old |

Starting the workflow again with the same `ref` and the same `test-shards` cancels the run in progress.

**`docker-builds` job** — Runs on `ubuntu-24.04`. Builds and pushes a cross-compilation Docker image (`pytorch-linux-noble-riscv64-py3.12-gcc14`) to GHCR, using QEMU + Docker Buildx. Skips the build if the image for the current `.ci/docker` tree hash already exists.

**`build` job** — Runs on the `build-runners` self-hosted runners. Checks out `pytorch/pytorch` at the given ref, then builds PyTorch inside the Docker container using `.ci/pytorch/build.sh`. Build artifacts (`dist/`, `build/lib`, `build/bin`) are uploaded as GitHub Actions artifacts with a 14-day retention.

**`test` job** — Runs on the `test-runners` self-hosted runners, in ten shards that run concurrently and take about 10 hours each on `ubuntu-24.04-riscv-rvv` (SpacemiT K1, 8 cores, 16 GB of RAM). Each shard downloads the build artifacts, installs the built wheel, and runs its slice of the test suite via `.ci/pytorch/test.sh` (mirroring `pytorch/pytorch`'s `_linux-test.yml`). The Test step first edits a few files of PyTorch with `sed`, mostly to raise time limits. Such an edit does nothing if its line changes upstream, so check them when moving to a newer PyTorch.

## Tests

- **Disabled tests** are listed with their reasons in `riscv_skips.toml`, and summarised in [docs/disabled-tests.md](docs/disabled-tests.md).
- **Failures**: `tools/summarize_test_reports.py` summarises the test reports of a run.
- **Shard balancing**: `test-times.json` has the test times measured on RISC-V, which PyTorch uses to spread the tests across the shards. `tools/aggregate_test_times.py` makes it from the test reports, and `refresh-test-times.yml` opens a pull request with new times every week.
- **Tests of the tools themselves** are in `tests/`: `python3 -m pytest tests`. Set `PYTORCH_ROOT` to a PyTorch checkout to also check them against its `run_test.py`.
- **How testing works on RISC-V**, and what to know when it fails: [docs/testing-process.md](docs/testing-process.md).

## Build caching

The build uses a custom [sccache](https://github.com/luhenry/sccache) binary with a Redis-backed distributed coordinator, allowing multiple concurrent RISC-V build jobs to share compilation work. The cache bucket is hosted on Scaleway Object Storage (`s3.fr-par.scw.cloud`).
