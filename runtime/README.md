# The SeeAI Runtime

## A virtual machine whose instruction set is *training*

SeeAI's runtime is a virtual machine whose opcodes happen to be forward
passes, gradients and optimizer steps — the **zero-dependency** half of the
product, vendored into every package and run on the device. The
[compiler](../compiler/README.md) already decided everything, so what's
left is deliberately boring: one pre-planned arena (a single 16
KiB-aligned allocation the loader makes, and the only memory the plan
addresses), one thread pool, four fixed programs (train, eval, merge, step),
and a dispatch loop. Its real job, beyond executing, is refusing to execute
anything it cannot first prove safe.

The subsystems are named in the vocabulary of virtual machines and operating
systems: host → loader → verifier → pipeline → dispatcher/executor →
gating → storage, with the profiler reporting throughout.

```
runtime/
  host/                   the package entry point (README)
    update_main.cc        the generated runner: flags, exit codes, cancellation,
                          raw-text ingest
    no_embedded_plan.cc   the empty plan symbols of the disk mode
  loader/                 plan load: seal, header, contracts, the arena (README)
    plan_loader           decode the plan, allocate the arena
    contract              the load-time boundary proofs
  verifier/               load-time bounds proof of every instruction
    plan_validator
  pipeline/               corpus decode and pipelined batch staging
    dataset               SDS load, shuffle/split, token records
    batch_pipeline        stage the next batch while this step computes
  dispatcher/             the train loop and the engine's phases
    update_engine         load -> train -> gate -> merge -> commit
  executor/               the kernels the dispatcher runs
    update_kernels.h      façade over the families below
    kernel_policy.h       the determinism + aliasing contract
    gemm elementwise activation normalization loss optimizer attention
    backend               the ExecutorBackend seam
    cpu_backend           the reference backend
    metal_backend         (Apple) the GPU backend, metal_kernels.h its kernels;
                          metal_backend_stub.cc elsewhere
    metal_gemm            (Apple) a GPU GEMM test harness, not vendored
  gating/                 the accept-or-refuse state (README)
    gate                  the best state, patience, the train-loss windows
  storage/                durable state — checkpoints, atomic commits
    checkpoint checkpoint_format.h durable_io
  profiler/               instrumentation and the runtime screen (README)
    runtime_screen step_timings.h kernel_profile.h energy_meter.h
  diagnostics/            errors, partitioned by process (diagnostic.h; the
                          module names are unit identifiers and do not move)
    feeding/ validating/ executing/ persisting/
```

## The update, phase by phase

Read `dispatcher/` as the spine: **load** (identity, integrity, and through
**`verifier/`** every operand of every instruction proven in bounds, so the
hot loop dispatches *blindly*), **train** (batches from **`pipeline/`**
through **`executor/`**), **gate**, **merge**, and **commit** through
**`storage/`** — sync, then atomic rename, so a power cut leaves the old
file or the new one, never a torn one.

Two contracts hold across all of it, and the tests pin both. The CPU backend
is **bitwise-deterministic** at any thread count (work is chunked by problem
shape, never by worker count); Metal is bitwise run-to-run on its device and
agrees with the CPU at tolerance. And every data-dependent index — a class
label, a token id — is proven inside its bound before anything executes.

## Where to go next

This is the map; the walkthrough — load-time validation as a safety proof,
stable kernels, deterministic parallelism, the pipeline, storage that
survives a power cut — is **[docs/runtime.md](../docs/runtime.md)**. The plan
format is in [docs/formats.md](../docs/formats.md), and each subsystem's
suite under [test/runtime/](../test/README.md).
