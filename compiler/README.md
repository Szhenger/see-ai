# The SeeML Compiler

## What Does it Mean to *Compile* Training?

Ordinarily, training a model is something you *run* — a framework interprets
your graph, allocates memory as it goes, and dispatches kernels on the fly.
SeeML's compiler moves all of that to the build host and decides it *once*:
it takes a frozen model plus a configuration ("adapt this with rank-8 LoRA,
cross-entropy, AdamW, 1,000 steps") and emits a `.seeu` **update plan** —
four flat programs (train, eval, merge, and the optimizer step on its own)
and every byte of memory layout the device will ever need. Everything a
compiler settles ahead of time is something that *cannot go wrong on the
device*.

Each subsystem is named for its role, each folder for the discipline of its
work: the frontend's are roles, the analysis phase's the fields of
mathematics that study what each does, the backend's the classic compiler
phases. Where a folder splits across files, one façade header is the only
include consumers need.

```
compiler/
  frontend/               SMF bytes -> verified forward SIR
    ingressor/            bounds-checked SMF load; the exporter's report, verified
    accountant/           the footprint lower bound and the memory gate
    topology/             whole-graph and per-op semantic checks
    computation/          op list -> the SIR computation graph
    egressor/             the SMF writer (the ingressor's inverse)
    tokenization/         the data path: raw text -> canonical SDS
    operator/             typed constructors for compound ops
    representation/       SIR itself (façade: sir.h)
  analysis/               forward SIR -> complete training program (façade:
                          update_passes.h; effects.h: the in-place ops)
    pass_manager.{h,cc}   runs the passes, re-verifies after each
    algebra/              LoRA grafting, merge program, the fusers, RoPE table,
                          segment mask
    calculus/             autodiff, rematerialization
    statistics/           attention tiling, precision assignment, quantization
    topology/             dead-code elimination
    optimization/         optimizer synthesis, the schedule and accumulation seed
  backend/                training program -> .seeu plan + native package
    architecture/         host detection, CPU and GPU tiling, kernel-policy table
    allocation/           arena binding
    selection/            instruction lowering
    assembly/             the persistent image, emit table, layout, blob and seal
    packaging/            the self-contained native package
  driver/                 the stages (update_compiler), every boundary's
                          contract (contract), the screens (statistics)
  diagnostics/            errors, partitioned by process (diagnostic.h, logger)
    tokenizing/ parsing/ passing/ updating/ architecting/ generating/
```

Read the folders top to bottom and you have the pipeline. Two things worth
internalizing: SIR ops carry dialect prefixes (`sc_mem.*` storage,
`sc_high.*` differentiable forward, `sc_low.*` synthesized adjoints and
steps), so you always know which layer you're in; and `driver/contract.h`
is where the compiler distrusts *itself*, catching a misused subsystem as a
compiler bug before it reaches the device.

## Where to Go Next

This is the map; the teaching — what an IR is, the linear algebra of LoRA,
autodiff, memory planning as register allocation, cache-aware tiling — is
**[docs/compiler.md](../docs/compiler.md)**. The formats are in
[docs/formats.md](../docs/formats.md), the runtime in
[docs/runtime.md](../docs/runtime.md), each subsystem's suite under
[test/compiler/](../test/README.md).
