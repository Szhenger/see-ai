# The SeeML Journey: From SeeC to SeeML

This is the project's git history: 635 commits from April 30,
2025 to the SeeML update compiler of July 2026. The work came in three
bursts (June 2025, May 2026, July 2026) between long quiet stretches, and
the project reinvented itself twice.

## Phase 1 — SeeC: a C compiler in C (April – July 2025)

The project began as "SeeCompiler": a C compiler written in C from
scratch, with a flat file layout (`lexer.c`, `token.c`, `parser.c`, `ast.c`,
`semantic.c`, `ir.c`, `codegen.c`), a Makefile, and small Python scripts
driving the tests.

- **May 2025** built the lexer and token machinery.
- **Late May – early June** added the parser and AST.
- **June 10** introduced the IR and code generator, emitting assembly
  (the demo pairs `hello.c` with `output.s`).

June 2025 was the repo's busiest month, 259 commits of mostly small
refinements. The phase culminated in "SeeCompiler Complete" (July 7) and
"Release Binary Done!" (July 11, 2025) — the commit tagged `v1.0.0`, the repo's
only release tag.

## Phase 2 — SeeC++: the rewrite and the quiet pivot (October 2025 – March 2026)

"SeeC++ Day 1!" (October 27, 2025) began a ground-up rewrite in C++, with
day-numbered diary commits and a `sourceCode/frontEnd` layout split into
include, source, and utility directories. Progress was sporadic — 29
commits in October, 8 in December, then a gap.

The pivot happened here, quietly: on **February 17, 2026** the
language-compiler files (lexer, parser, token, AST) were deleted, and on
**February 21** came "feat(frontend): implement MLIR-style ingress, shape
inference, and validation." The C compiler had become an **ML graph
compiler**, still named SeeC++. March 2026 initialized its middle-end and
backend.

## Phase 3 — The ML compiler buildout (May – June 2026)

May 2026, the second burst (160 commits), built a full ONNX-to-CPU
inference compiler:

- **Frontend:** a ProtobufReader for ONNX ingestion, a TypeBridge, "SIR" as
  the internal IR, shape inference, canonicalizer, constant folder,
  validator, and diagnostics engine.
- **Middle-end:** a PassManager with conv lowering, operator fusion,
  dead-code elimination, and weight folding.
- **Backend:** three CPU codegen targets (generic C, AVX-512, ARM NEON),
  plus arena mapper, offset binder, weight packer, serializer, and a
  runtime engine with Python bindings.

Discipline arrived alongside: CMake, `.clang-format` and `.clang-tidy`
(Google style), and in early June, tests and architecture documentation.

## Phase 4 — SeeML: the update compiler (July 2026)

On **July 12, 2026** SeeC++ became **SeeML**, and on July 16 "Engineer the
SeeML Model Update Compiler" removed the inference-pipeline sources and
reoriented the product around model updates and training — the README's
title then was "SeeML: An ML Update Compiler (How to Train Your Local
Model)".

The rest of July:

- Reorganization into the `{source, compiler, runtime, build, tool, test}`
  top level.
- A homegrown SeeTest framework with per-module suites.
- Hardening: integrity checks, gating, ops, int8.
- Hot-path optimization and parallelism.
- The late-July partitioning sweep: `compiler/frontend` into
  ingressor/parser/operator/representation, `compiler/analysis` into
  updater/algebra/calculus/reviewer, `compiler/backend` into
  trainer/architecture/tuner — with `runtime/` and `test/` mirroring it.

## Phase 5 — The adversarial audit and the great hardening (July 31, 2026)

Days after the sweep came a multi-agent adversarial review: fifteen reviewers
(one per subsystem slice, plus a concurrency specialist over the whole tree),
findings deduplicated, then each handed to a skeptic told to refute it by
reading — once by compiling and reproducing — the code. **34 bugs were
confirmed, none refuted**, across eight categories: memory safety, logic,
concurrency, error handling, I/O and persistence, API contracts, integer
arithmetic, and one defect in the test framework itself.

All 34 were fixed in one pass. The headline repairs:

- **Tied-weight merge corruption** (the one high-severity compiler bug): a
  frozen weight read by two MatMuls got two adapter pairs, *both* committed
  to the one file range — `W + Δ₁ + Δ₂`, a model the training graph never
  computed. Tied weights now share one pair, making the merge exact;
  `MergeBuilder` rejects duplicates.
- **Transactional plan loading**: a rejected re-`Load` left the engine
  half-mutated (dangling rodata, one plan's programs validated against
  another's arena). `Initialize` now validates into locals and
  commits only after every contract passes.
- **Windows durability**: `WriteFileDurable` gained a Win32 branch —
  checked writes, `FlushFileBuffers`, `MoveFileEx` replace — where CRT
  `rename` had failed every checkpoint overwrite after the first, unfsynced.
- **Exception-safe `ParallelFor`**: a throwing chunk body had been a
  cross-thread use-after-free of the stack-allocated job (or a straight
  `std::terminate` on a worker); exceptions are now rethrown on the
  submitting thread after the loop retires.
- **Contract closure**: batch proven nonzero, every I/O slot and operand
  ref element-aligned, label widths checked against the narrowest softmax
  in *any* program, `merged_` invalidated by training and checkpoint
  loads, overflow-proof bounds math in the dump tool, and `EXPECT_LE/GE`
  failing on NaN — the value an ML suite most needs to catch.

The same pass closed the concurrency specialist's gaps by wiring the
parallel substrate through the whole update path: commit's delta-apply
fans over `ParallelFor`; evaluation pipelines batches through
`BatchPipeline` like training (and rewinds, so the gate compares identical
sample multisets); checkpoint payloads hash with the parallel
`ContentHash64` (SEKP v3); the plan seal became the chunked-parallel
`PlanSelfHash`, one function across compiler, engine, and dump tool
(`.seeu` v4); and randn adapter initialization moved to a counter-based
splitmix64 + Box–Muller stream, parallel within a tensor, bit-identical at
any thread count, free of `std::normal_distribution`'s
implementation-defined algorithm. The audit closed with a clean
`-Wall -Wextra -Werror` rebuild and all 24 suites — 245 tests — green.

## In one sentence

From a hand-rolled C compiler (SeeC, July 2025), through a C++ rewrite that
pivoted into an ONNX inference compiler (SeeC++, October 2025 – June 2026),
to SeeML, a model-update compiler adversarially audited and hardened in
July 2026.
