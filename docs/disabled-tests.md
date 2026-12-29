# Tests disabled on riscv64

86 Python tests and 4 C++ tests are not run. No test file is left out as a whole.

- Python tests: `riscv_skips.toml` has the exact names and the full reasons. They show up
  as skipped in the test reports. `ci.yml` warns about entries that no longer match a test.
- C++ tests: the Test step of `ci.yml` edits `.ci/pytorch/test.sh`, as the skip list only covers
  pytest.

Tested with PyTorch b8d5de89be9232ac3e9822602cddff76b3621070 on the SpacemiT K1.

## RISC-V problems to fix

The skips hide real problems here. Fix these first.

| Tests | Where | Problem |
|---|---|---|
| 4 | `test_linalg` | Hang: `matrix_exp` of a batch with a NaN matrix casts NaN to int64, which gives the maximum on RISC-V, and squares about 2^63 times |
| 3 | `test_decomp`, `test_meta`, `test_schema_check` | Heap corruption: `histc` of float16 with 8193 bins overflows to inf, and the cast to int64 gives a bin out of bounds |
| 26 | `inductor/test_aot_inductor_arrayref`, `inductor/test_cpu_select_algorithm` | `torch.cpu.get_capabilities()` reports an L1 cache size of 0, which Inductor's C++ GEMM template rejects. A fallback in `aten/src/ATen/cpu/Utils.cpp` should fix it (not tried) |
| 1 (C++) | Kineto `InitTest` | Hung once until its 3 h limit, and otherwise passes in 0.02 s. The cause is not known: a race when the process exits is only a guess, and it may not be specific to RISC-V |

## Allowed differences of RISC-V

The tests expect the results of x86 or ARM64, but C++ or IEEE 754 allows those of RISC-V.

| Tests | Where | Difference |
|---|---|---|
| 5 | `test_tensor_creation_ops` | inf and NaN converted to an integer give the maximum instead of the minimum |
| 7 | `test_torch`, `test_binary_ufuncs`, `test_unary_ufuncs`, `torch_np/numpy_tests/core/test_numeric` | Float conversions return the canonical NaN, so its sign and payload are lost |

## Missing from the riscv64 build

| Tests | Where | Needs |
|---|---|---|
| 2 | `inductor/test_cpu_repro`, `inductor/test_torchinductor_codegen_dynamic_shapes` | oneDNN |
| 4 | `export/test_converter`, `test_ao_sparsity` | A quantized engine (FBGEMM or QNNPACK) |
| 3 (C++) | `StaticRuntime.QuantizedLinear*` | A quantized engine (FBGEMM or QNNPACK) |
| 2 | `backends/xeon/test_launch` | An Intel Xeon |

## Limits of the tests

| Tests | Where | Limit |
|---|---|---|
| 5 | `test_nn`, `inductor/test_binary_folding`, `inductor/test_cpu_repro` | Rounding just over a tolerance set on x86 |
| 1 | `test_multiprocessing_spawn` | Must take under 20 s, and importing torch alone takes about 17 s on the K1 |
| 20 | `test_typing` | Passes, but type-checks PyTorch with mypy for 66 min. The result does not depend on the architecture |
| 1 | `spincli/test_spin` | The pyrefly type checker does not finish in 30 min |

## Not problems of RISC-V

| Tests | Where | Reason |
|---|---|---|
| 3 | `dynamo/test_dynamic_shapes`, `dynamo/test_functions`, `dynamo/test_nested_graph_breaks_wrapped` | Bug of CPython before 3.12.4. The image has 3.12.3 |
| 3 | `functorch/test_vmap`, `inductor/test_cpu_repro` | Pass, but are expected to fail |
